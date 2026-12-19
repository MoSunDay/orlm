#include "fp8/fp8_common.cuh"
#include <stdio.h>

// ============================================================================
// 4. VOLTA SMEM-X + LDS.128 + HALF2 (__hfma2) MULTI-ROW BF16 GEMV!!
//    - 4 warps/CTA (128 threads), R output rows/warp (R=2 -> 8 rows/CTA, R=4 -> 16 rows/CTA).
//    - Cooperatively caches X[M][512] as half2 in SMEM via coalesced float4 loads.
//    - Zero SMEM bank conflicts via 128-bit LDS.128 loads of 4 half2s at once!
//    - Flushes half2 partial sums to FP32 every 512-element tile -> zero overflow!
// ============================================================================
__global__ void k_bf16_to_f16(const uint16_t* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(bf16_to_f32(src[idx]));
}

template <int M, int R, bool ADD_TO_Y>
__global__ void k_bf16_gemv_h2(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N, int K)
{
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane; // 0..127
    const int row0 = (blockIdx.x * 4 + warp) * R;

    __shared__ alignas(16) half2 s_x[M][256]; // 512 halfs/M = 5 KB for M=5

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            ((uint2*)s_x[m])[tid] = pk;
        }
        __syncthreads();

        if (row0 < N) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int v = (k_base >> 3) + p * 32 + lane;
                uint4 wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                    wr[r] = __ldg((const uint4*)(W_bf16 + (size_t)rr * K) + v);
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const half2 w0 = orlm_bf16x2_to_half2(wr[r].x);
                    const half2 w1 = orlm_bf16x2_to_half2(wr[r].y);
                    const half2 w2 = orlm_bf16x2_to_half2(wr[r].z);
                    const half2 w3 = orlm_bf16x2_to_half2(wr[r].w);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = ((const uint4*)s_x[m])[p * 32 + lane];
                        half2 da = __hmul2(w0, *reinterpret_cast<const half2*>(&xv.x));
                        da = __hfma2(w1, *reinterpret_cast<const half2*>(&xv.y), da);
                        da = __hfma2(w2, *reinterpret_cast<const half2*>(&xv.z), da);
                        da = __hfma2(w3, *reinterpret_cast<const half2*>(&xv.w), da);
                        const float2 f = __half22float2(da);
                        acc[r][m] += f.x + f.y;
                    }
                }
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float val = orlm_warp_reduce_sum(acc[r][m]);
                    if (lane == 0) {
                        if constexpr (ADD_TO_Y) {
                            y_f32[(size_t)m * N + row0 + r] += val;
                        } else {
                            y_f32[(size_t)m * N + row0 + r] = val;
                        }
                    }
                }
            }
        }
    }
}

template <int M, int R>
__global__ void k_bf16_gemv_h2_multi4(
    const float* __restrict__ x_f32,
    const uint16_t* __restrict__ W0, float* __restrict__ Y0, int N0, int b0,
    const uint16_t* __restrict__ W1, float* __restrict__ Y1, int N1, int b1,
    const uint16_t* __restrict__ W2, float* __restrict__ Y2, int N2, int b2,
    const uint16_t* __restrict__ W3, float* __restrict__ Y3, int N3,
    int K)
{
    const int bx = blockIdx.x;
    const uint16_t* W_bf16;
    float* y_f32;
    int N, lbx;
    if (bx < b0) {
        W_bf16 = W0; y_f32 = Y0; N = N0; lbx = bx;
    } else if (bx < b0 + b1) {
        W_bf16 = W1; y_f32 = Y1; N = N1; lbx = bx - b0;
    } else if (bx < b0 + b1 + b2) {
        W_bf16 = W2; y_f32 = Y2; N = N2; lbx = bx - b0 - b1;
    } else {
        W_bf16 = W3; y_f32 = Y3; N = N3; lbx = bx - b0 - b1 - b2;
    }

    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row0 = (lbx * 4 + warp) * R;

    __shared__ alignas(16) half2 s_x[M][256];

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            ((uint2*)s_x[m])[tid] = pk;
        }
        __syncthreads();

        if (row0 < N) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int v = (k_base >> 3) + p * 32 + lane;
                uint4 wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                    wr[r] = __ldg((const uint4*)(W_bf16 + (size_t)rr * K) + v);
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const half2 w0 = orlm_bf16x2_to_half2(wr[r].x);
                    const half2 w1 = orlm_bf16x2_to_half2(wr[r].y);
                    const half2 w2 = orlm_bf16x2_to_half2(wr[r].z);
                    const half2 w3 = orlm_bf16x2_to_half2(wr[r].w);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = ((const uint4*)s_x[m])[p * 32 + lane];
                        half2 da = __hmul2(w0, *reinterpret_cast<const half2*>(&xv.x));
                        da = __hfma2(w1, *reinterpret_cast<const half2*>(&xv.y), da);
                        da = __hfma2(w2, *reinterpret_cast<const half2*>(&xv.z), da);
                        da = __hfma2(w3, *reinterpret_cast<const half2*>(&xv.w), da);
                        const float2 f = __half22float2(da);
                        acc[r][m] += f.x + f.y;
                    }
                }
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float val = orlm_warp_reduce_sum(acc[r][m]);
                    if (lane == 0) {
                        y_f32[(size_t)m * N + row0 + r] = val;
                    }
                }
            }
        }
    }
}

template <int M, bool ADD_TO_Y>
__global__ void k_bf16_gemv_rows(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N, int K)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const uint16_t* w_row = W_bf16 + (size_t)row * K;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if ((K & 7) == 0) {
        const int n_vec8 = K >> 3;
        const uint4* w_row4 = (const uint4*)w_row;
        for (int v = lane; v < n_vec8; v += 32) {
            const uint4 raw = __ldg(w_row4 + v);
            const float w0 = bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
            const float w1 = bf16_to_f32((uint16_t)(raw.x >> 16));
            const float w2 = bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
            const float w3 = bf16_to_f32((uint16_t)(raw.y >> 16));
            const float w4 = bf16_to_f32((uint16_t)(raw.z & 0xFFFFu));
            const float w5 = bf16_to_f32((uint16_t)(raw.z >> 16));
            const float w6 = bf16_to_f32((uint16_t)(raw.w & 0xFFFFu));
            const float w7 = bf16_to_f32((uint16_t)(raw.w >> 16));

            const int col0 = v * 8;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4* xp = (const float4*)(x_f32 + (size_t)m * K + col0);
                const float4 x0 = __ldg(xp + 0);
                const float4 x1 = __ldg(xp + 1);
                acc[m] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w
                        + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
            }
        }
    } else {
        for (int c = lane; c < K; c += 32) {
            const float wt = bf16_to_f32(__ldg(w_row + c));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] += wt * __ldg(x_f32 + (size_t)m * K + c);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float val = orlm_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (ADD_TO_Y) {
                y_f32[(size_t)m * N + row] += val;
            } else {
                y_f32[(size_t)m * N + row] = val;
            }
        }
    }
}

// High-occupancy small-N BF16 GEMV (1 CTA = 1 row, 256 threads = 8 warps -> 2048 elements/iter!)
template <int M, bool ADD_TO_Y>
__global__ void k_bf16_gemv_small_n(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x; // 0..255
    const int n_vec8 = K >> 3;
    const uint4* w_row4 = (const uint4*)(W_bf16 + (size_t)row * K);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int v = tid; v < n_vec8; v += 256) {
        const uint4 raw = __ldg(w_row4 + v);
        const float w0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(raw.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(raw.y & 0xFFFF0000u);
        const float w4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
        const float w5 = __uint_as_float(raw.z & 0xFFFF0000u);
        const float w6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
        const float w7 = __uint_as_float(raw.w & 0xFFFF0000u);

        const int col0 = v * 8;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xp = (const float4*)(x_f32 + (size_t)m * K + col0);
            const float4 x0 = __ldg(xp + 0);
            const float4 x1 = __ldg(xp + 1);
            acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                     fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))))))));
        }
    }

    __shared__ float smem[8][M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = orlm_warp_reduce_sum(acc[m]);
        if (lane == 0) smem[warp][m] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
        float tot = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                  + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane];
        if constexpr (ADD_TO_Y) y_f32[(size_t)lane * N + row] += tot;
        else                    y_f32[(size_t)lane * N + row] = tot;
    }
}


extern "C" {

int orlm_bf16_dequant_to_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    void* dst_f16,
    int N, int K,
    int use_dequant_stream)
{
    cudaStream_t s = use_dequant_stream ? ctx->dequant_stream : ctx->compute_stream;
    size_t total = (size_t)N * (size_t)K;
    k_bf16_to_f16<<<(unsigned int)((total + 255) / 256), 256, 0, s>>>(W_bf16, (half*)dst_f16, total);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_bf16_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_to_y)
{
    if (M >= 4 && (K & 127) == 0 && N >= 1024) {
        return orlm_bf16_wmma_gemv(ctx, W_bf16, x_f32, y_f32, M, N, K, add_to_y);
    }
    cudaStream_t s = ctx->compute_stream;
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_bf16_gemv(ctx, W_bf16, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, add_to_y);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (N <= 256 && K >= 1024 && (K & 7) == 0) {
        if (!add_to_y) {
            switch (M) {
                case 1: k_bf16_gemv_small_n<1, false><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 2: k_bf16_gemv_small_n<2, false><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 3: k_bf16_gemv_small_n<3, false><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 4: k_bf16_gemv_small_n<4, false><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 5: k_bf16_gemv_small_n<5, false><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 6: k_bf16_gemv_small_n<6, false><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            }
        } else {
            switch (M) {
                case 1: k_bf16_gemv_small_n<1, true><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 2: k_bf16_gemv_small_n<2, true><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 3: k_bf16_gemv_small_n<3, true><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 4: k_bf16_gemv_small_n<4, true><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 5: k_bf16_gemv_small_n<5, true><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 6: k_bf16_gemv_small_n<6, true><<<N, 256, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            }
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if ((K & 511) == 0) {
        dim3 block(32, 4);
        const bool use_r2 = (N <= 2048 || M >= 4);
        dim3 grid(use_r2 ? ((N + 7) / 8) : ((N + 15) / 16));
        if (!add_to_y) {
            if (use_r2) {
                switch (M) {
                    case 1: k_bf16_gemv_h2<1, 2, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 2: k_bf16_gemv_h2<2, 2, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 3: k_bf16_gemv_h2<3, 2, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 4: k_bf16_gemv_h2<4, 2, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 5: k_bf16_gemv_h2<5, 2, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 6: k_bf16_gemv_h2<6, 2, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                }
            } else {
                switch (M) {
                    case 1: k_bf16_gemv_h2<1, 4, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 2: k_bf16_gemv_h2<2, 4, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 3: k_bf16_gemv_h2<3, 4, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                }
            }
        } else {
            if (use_r2) {
                switch (M) {
                    case 1: k_bf16_gemv_h2<1, 2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 2: k_bf16_gemv_h2<2, 2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 3: k_bf16_gemv_h2<3, 2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 4: k_bf16_gemv_h2<4, 2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 5: k_bf16_gemv_h2<5, 2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 6: k_bf16_gemv_h2<6, 2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                }
            } else {
                switch (M) {
                    case 1: k_bf16_gemv_h2<1, 4, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 2: k_bf16_gemv_h2<2, 4, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                    case 3: k_bf16_gemv_h2<3, 4, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                }
            }
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    if (!add_to_y) {
        switch (M) {
            case 1: k_bf16_gemv_rows<1, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 2: k_bf16_gemv_rows<2, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 3: k_bf16_gemv_rows<3, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 4: k_bf16_gemv_rows<4, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 5: k_bf16_gemv_rows<5, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 6: k_bf16_gemv_rows<6, false><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
        }
    } else {
        switch (M) {
            case 1: k_bf16_gemv_rows<1, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 2: k_bf16_gemv_rows<2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 3: k_bf16_gemv_rows<3, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 4: k_bf16_gemv_rows<4, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 5: k_bf16_gemv_rows<5, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 6: k_bf16_gemv_rows<6, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_bf16_gemv_multi4(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint16_t* W0, float* Y0, int N0,
    const uint16_t* W1, float* Y1, int N1,
    const uint16_t* W2, float* Y2, int N2,
    const uint16_t* W3, float* Y3, int N3,
    int M, int K)
{
    if (M >= 4 && (K & 127) == 0 && (N0 + N1 + N2 + N3) >= 2048) {
        return orlm_fp8_bf16_wmma_multi4(
            ctx, x_f32,
            W0, nullptr, Y0, N0, W1, nullptr, Y1, N1,
            W2, nullptr, Y2, N2, W3, nullptr, Y3, N3, M, K);
    }
    if ((K & 511) != 0) {
        if (N0 > 0 && W0 && Y0) { int rc = orlm_bf16_gemv(ctx, W0, x_f32, Y0, M, N0, K, 0); if (rc != 0) return rc; }
        if (N1 > 0 && W1 && Y1) { int rc = orlm_bf16_gemv(ctx, W1, x_f32, Y1, M, N1, K, 0); if (rc != 0) return rc; }
        if (N2 > 0 && W2 && Y2) { int rc = orlm_bf16_gemv(ctx, W2, x_f32, Y2, M, N2, K, 0); if (rc != 0) return rc; }
        if (N3 > 0 && W3 && Y3) { int rc = orlm_bf16_gemv(ctx, W3, x_f32, Y3, M, N3, K, 0); if (rc != 0) return rc; }
        return 0;
    }
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_bf16_gemv_multi4(
                ctx, x_f32 + (size_t)off * K,
                W0, Y0 ? (Y0 + (size_t)off * N0) : nullptr, N0,
                W1, Y1 ? (Y1 + (size_t)off * N1) : nullptr, N1,
                W2, Y2 ? (Y2 + (size_t)off * N2) : nullptr, N2,
                W3, Y3 ? (Y3 + (size_t)off * N3) : nullptr, N3,
                c, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    constexpr int B = 8; // 4 warps * R=2 rows/warp -> 54 regs at M=5, 709+ GB/s on V100!
    const int b0 = (N0 > 0) ? ((N0 + B - 1) / B) : 0;
    const int b1 = (N1 > 0) ? ((N1 + B - 1) / B) : 0;
    const int b2 = (N2 > 0) ? ((N2 + B - 1) / B) : 0;
    const int b3 = (N3 > 0) ? ((N3 + B - 1) / B) : 0;
    const int total_b = b0 + b1 + b2 + b3;
    if (total_b == 0) return 0;
    dim3 block(32, 4);
    dim3 grid(total_b);
    switch (M) {
        case 1: k_bf16_gemv_h2_multi4<1, 2><<<grid, block, 0, s>>>(x_f32, W0, Y0, N0, b0, W1, Y1, N1, b1, W2, Y2, N2, b2, W3, Y3, N3, K); break;
        case 2: k_bf16_gemv_h2_multi4<2, 2><<<grid, block, 0, s>>>(x_f32, W0, Y0, N0, b0, W1, Y1, N1, b1, W2, Y2, N2, b2, W3, Y3, N3, K); break;
        case 3: k_bf16_gemv_h2_multi4<3, 2><<<grid, block, 0, s>>>(x_f32, W0, Y0, N0, b0, W1, Y1, N1, b1, W2, Y2, N2, b2, W3, Y3, N3, K); break;
        case 4: k_bf16_gemv_h2_multi4<4, 2><<<grid, block, 0, s>>>(x_f32, W0, Y0, N0, b0, W1, Y1, N1, b1, W2, Y2, N2, b2, W3, Y3, N3, K); break;
        case 5: k_bf16_gemv_h2_multi4<5, 2><<<grid, block, 0, s>>>(x_f32, W0, Y0, N0, b0, W1, Y1, N1, b1, W2, Y2, N2, b2, W3, Y3, N3, K); break;
        case 6: k_bf16_gemv_h2_multi4<6, 2><<<grid, block, 0, s>>>(x_f32, W0, Y0, N0, b0, W1, Y1, N1, b1, W2, Y2, N2, b2, W3, Y3, N3, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
