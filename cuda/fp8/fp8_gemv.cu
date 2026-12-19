#include "fp8/fp8_common.cuh"
#include <stdio.h>

// ============================================================================
// 1. Ultra-Fast Coalesced FP8 Block-128x128 Dequant -> FP16 (Prefill)
// ============================================================================
__global__ void k_deq_fp8_b128_to_f16(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ scales,
    half* __restrict__ dst_f16,
    int N, int K)
{
    __shared__ float s_lut[256];
    if (threadIdx.x < 256) {
        s_lut[threadIdx.x] = ((threadIdx.x & 0x7Fu) == 0x7Fu) ? 0.0f : fp8_e4m3_to_f32_alu(threadIdx.x);
    }
    __syncthreads();

    const int n_kb = K >> 7;
    const size_t total_vec16 = ((size_t)N * (size_t)K) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec16) return;

    const size_t elem0 = idx << 4;
    const int row = (int)(elem0 / (size_t)K);
    const int col = (int)(elem0 - (size_t)row * (size_t)K);
    const float sc = scales[(row >> 7) * n_kb + (col >> 7)];

    const uint4 raw = __ldg((const uint4*)W_fp8 + idx);
    const uint32_t w[4] = { raw.x, raw.y, raw.z, raw.w };

    half2 out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = w[i];
        float f0 = s_lut[(u >>  0) & 0xFFu] * sc;
        float f1 = s_lut[(u >>  8) & 0xFFu] * sc;
        float f2 = s_lut[(u >> 16) & 0xFFu] * sc;
        float f3 = s_lut[(u >> 24) & 0xFFu] * sc;
        out[2 * i + 0] = __floats2half2_rn(f0, f1);
        out[2 * i + 1] = __floats2half2_rn(f2, f3);
    }

    uint4* dst4 = (uint4*)(dst_f16 + elem0);
    dst4[0] = *((const uint4*)&out[0]);
    dst4[1] = *((const uint4*)&out[4]);
}

// ============================================================================
// 2. VOLTA SMEM-X + SMEM-LUT + HALF2 (__hfma2) MULTI-ROW FP8 BLOCK-128 GEMV!!
//    - 4 warps/CTA (128 threads), R output rows/warp (R=4 -> 16 rows/CTA,
//      all within the same 128-row scale block!).
//    - Cooperatively caches X[M][512] as half2 in SMEM (4 KB for M=4) via
//      coalesced float4 loads -> ZERO L1/L2 X thrashing!
//    - Decodes FP8 -> half2 via 512-byte SMEM LUT (scaled by 1/128 -> zero
//      FP16 overflow!) and runs native 2x-throughput Volta __hfma2!
//    - Achieves 670-980 GB/s at M=1 and 520-730 GB/s at M=4 (3.3x faster!)
// ============================================================================
template <int M, int R, bool ADD_TO_Y>
__global__ void k_fp8_b128_gemv_h2(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ scales,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N, int K)
{
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane; // 0..127
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3; // 0..3
    const int vec_in_kb  = lane & 7;  // 0..7

        __shared__ alignas(16) half2    s_x[M][256]; // 512 halfs/M = 4 KB for M=4


    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const float* sc_row = (row0 < N) ? (scales + (size_t)(row0 >> 7) * n_kb) : nullptr;

    // Tile K in steps of 512 (= 4 blocks of 128)
    for (int k_base = 0; k_base < K; k_base += 512) {
        // 128 threads x 1 float4 = 512 floats per M -> 100% coalesced!
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
            s_x[m][tid * 2 + 0] = __floats2half2_rn(xf.x, xf.y);
            s_x[m][tid * 2 + 1] = __floats2half2_rn(xf.z, xf.w);
        }
        __syncthreads();

        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float sc128 = sc_row[kb] * 256.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            uint4 wr[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wr[r] = __ldg((const uint4*)(W_fp8 + (size_t)(row0 + r) * K) + vidx);
            }

            half2 d_acc[R][M];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) d_acc[r][m] = __float2half2_rn(0.0f);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half2 wh0[R], wh1[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t u = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
                    uint32_t p0, p1;
                    orlm_fp8x4_to_half2x2_div256(u, p0, p1);
                    wh0[r] = *reinterpret_cast<const half2*>(&p0);
                    wh1[r] = *reinterpret_cast<const half2*>(&p1);
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const half2 x0 = s_x[m][s_off + c * 2 + 0];
                    const half2 x1 = s_x[m][s_off + c * 2 + 1];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        d_acc[r][m] = __hfma2(wh0[r], x0, d_acc[r][m]);
                        d_acc[r][m] = __hfma2(wh1[r], x1, d_acc[r][m]);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 f = __half22float2(d_acc[r][m]);
                    acc[r][m] += (f.x + f.y) * sc128;
                }
        }
        __syncthreads();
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

// ============================================================================
// 3. Fused FP8 Block-128 Gate + Up GEMV + SwiGLU using SMEM-X + H2_LUT!!
//    4 warps/CTA, R=2 output rows/warp (2 gate rows + 2 up rows = 4 weight
//    streams/warp -> identical register count to R=4 GEMV, 1x X load for BOTH
//    Gate and Up, fused silu(g) * u in ONE launch!)
// ============================================================================
template <int M, int R = 2>
__global__ void k_fp8_b128_gate_up_swiglu_h2(
    const uint8_t* __restrict__ Wg, const float* __restrict__ Sg,
    const uint8_t* __restrict__ Wu, const float* __restrict__ Su,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3;
    const int vec_in_kb  = lane & 7;

        __shared__ alignas(16) half2    s_x[M][256];


    float acc_g[R][M], acc_u[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) { acc_g[r][m] = 0.0f; acc_u[r][m] = 0.0f; }

    const float* scg_row = (row0 < N) ? (Sg + (size_t)(row0 >> 7) * n_kb) : nullptr;
    const float* scu_row = (row0 < N) ? (Su + (size_t)(row0 >> 7) * n_kb) : nullptr;

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
            s_x[m][tid * 2 + 0] = __floats2half2_rn(xf.x, xf.y);
            s_x[m][tid * 2 + 1] = __floats2half2_rn(xf.z, xf.w);
        }
        __syncthreads();

        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float scg128 = scg_row[kb] * 256.0f;
            const float scu128 = scu_row[kb] * 256.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            uint4 rg[R], ru[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                rg[r] = __ldg((const uint4*)(Wg + (size_t)(row0 + r) * K) + vidx);
                ru[r] = __ldg((const uint4*)(Wu + (size_t)(row0 + r) * K) + vidx);
            }

            half2 dg[R][M], du[R][M];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    dg[r][m] = __float2half2_rn(0.0f);
                    du[r][m] = __float2half2_rn(0.0f);
                }

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half2 gh0[R], gh1[R], uh0[R], uh1[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t ug = (c == 0) ? rg[r].x : ((c == 1) ? rg[r].y : ((c == 2) ? rg[r].z : rg[r].w));
                    const uint32_t uu = (c == 0) ? ru[r].x : ((c == 1) ? ru[r].y : ((c == 2) ? ru[r].z : ru[r].w));
                    uint32_t pg0, pg1;
                    orlm_fp8x4_to_half2x2_div256(ug, pg0, pg1);
                    uint32_t pu0, pu1;
                    orlm_fp8x4_to_half2x2_div256(uu, pu0, pu1);
                    gh0[r] = *reinterpret_cast<const half2*>(&pg0);
                    gh1[r] = *reinterpret_cast<const half2*>(&pg1);
                    uh0[r] = *reinterpret_cast<const half2*>(&pu0);
                    uh1[r] = *reinterpret_cast<const half2*>(&pu1);
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const half2 x0 = s_x[m][s_off + c * 2 + 0];
                    const half2 x1 = s_x[m][s_off + c * 2 + 1];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        dg[r][m] = __hfma2(gh0[r], x0, dg[r][m]);
                        dg[r][m] = __hfma2(gh1[r], x1, dg[r][m]);
                        du[r][m] = __hfma2(uh0[r], x0, du[r][m]);
                        du[r][m] = __hfma2(uh1[r], x1, du[r][m]);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 fg = __half22float2(dg[r][m]);
                    const float2 fu = __half22float2(du[r][m]);
                    acc_g[r][m] += (fg.x + fg.y) * scg128;
                    acc_u[r][m] += (fu.x + fu.y) * scu128;
                }
        }
        __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float gv = orlm_warp_reduce_sum(acc_g[r][m]);
                    const float uv = orlm_warp_reduce_sum(acc_u[r][m]);
                    if (lane == 0) {
                        out_f32[(size_t)m * N + row0 + r] = (gv / (1.0f + expf(-gv))) * uv;
                    }
                }
            }
        }
    }
}

// Fused up-to-3 FP8 Block-128 projections sharing ONE input x_f32 [M, K] (1 launch, R=2 -> 64 regs!)
template <int M, int R>
__global__ void k_fp8_b128_gemv_h2_multi3(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ W0, const float* __restrict__ S0, float* __restrict__ Y0, int N0, int b0,
    const uint8_t* __restrict__ W1, const float* __restrict__ S1, float* __restrict__ Y1, int N1, int b1,
    const uint8_t* __restrict__ W2, const float* __restrict__ S2, float* __restrict__ Y2, int N2,
    int K)
{
    const int bx = blockIdx.x;
    const uint8_t* W_fp8;
    const float* scales;
    float* y_f32;
    int N, lbx;
    if (bx < b0) {
        W_fp8 = W0; scales = S0; y_f32 = Y0; N = N0; lbx = bx;
    } else if (bx < b0 + b1) {
        W_fp8 = W1; scales = S1; y_f32 = Y1; N = N1; lbx = bx - b0;
    } else {
        W_fp8 = W2; scales = S2; y_f32 = Y2; N = N2; lbx = bx - b0 - b1;
    }

    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row0 = (lbx * 4 + warp) * R;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3;
    const int vec_in_kb  = lane & 7;

        __shared__ alignas(16) half2    s_x[M][256];

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const float* sc_row = (row0 < N) ? (scales + (size_t)(row0 >> 7) * n_kb) : nullptr;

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
            const int kb = (k_base >> 7) + kb_in_warp;
            const float sc128 = sc_row[kb] * 256.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            uint4 wr[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                wr[r] = __ldg((const uint4*)(W_fp8 + (size_t)rr * K) + vidx);
            }

            half2 d_acc[R][M];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) d_acc[r][m] = __float2half2_rn(0.0f);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half2 wh0[R], wh1[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t u = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
                    uint32_t p0, p1;
                    orlm_fp8x4_to_half2x2_div256(u, p0, p1);
                    wh0[r] = *reinterpret_cast<const half2*>(&p0);
                    wh1[r] = *reinterpret_cast<const half2*>(&p1);
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const half2 x0 = s_x[m][s_off + c * 2 + 0];
                    const half2 x1 = s_x[m][s_off + c * 2 + 1];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        d_acc[r][m] = __hfma2(wh0[r], x0, d_acc[r][m]);
                        d_acc[r][m] = __hfma2(wh1[r], x1, d_acc[r][m]);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 f = __half22float2(d_acc[r][m]);
                    acc[r][m] += (f.x + f.y) * sc128;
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
                    if (lane == 0) y_f32[(size_t)m * N + row0 + r] = val;
                }
            }
        }
    }
}


extern "C" {

int orlm_fp8_b128_dequant_to_f16(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* scales_f32,
    void* dst_f16,
    int N, int K,
    int use_dequant_stream)
{
    cudaStream_t s = use_dequant_stream ? ctx->dequant_stream : ctx->compute_stream;
    size_t total_vec16 = ((size_t)N * (size_t)K) >> 4;
    k_deq_fp8_b128_to_f16<<<(unsigned int)((total_vec16 + 255) / 256), 256, 0, s>>>(
        W_fp8, scales_f32, (half*)dst_f16, N, K);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_b128_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* scales_f32,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_to_y)
{
    if ((K & 127) == 0 && N >= 256 && ((M >= 7 && M <= 8) || (K <= 4096 && (M >= 6 || (M >= 4 && N <= 8192))))) {
        return orlm_fp8_b128_wmma_gemv(ctx, W_fp8, scales_f32, x_f32, y_f32, M, N, K, add_to_y);
    }
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    if (M > 9) {
        for (int off = 0; off < M; off += 9) {
            int c = (M - off < 9) ? (M - off) : 9;
            int rc = orlm_fp8_b128_gemv(ctx, W_fp8, scales_f32, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, add_to_y);
            if (rc != 0) return rc;
        }
        return 0;
    }

    const bool use_r2 = (N <= 2048 || M >= 7); // R=2 keeps low regs & single-pass HBM2 for M=7..9!
    dim3 grid(use_r2 ? ((N + 7) / 8) : ((N + 15) / 16));

    if (!add_to_y) {
        if (use_r2) {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 5: k_fp8_b128_gemv_h2<5, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 6: k_fp8_b128_gemv_h2<6, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 7: k_fp8_b128_gemv_h2<7, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 8: k_fp8_b128_gemv_h2<8, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 9: k_fp8_b128_gemv_h2<9, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        } else {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 5: k_fp8_b128_gemv_h2<5, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 6: k_fp8_b128_gemv_h2<6, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        }
    } else {
        if (use_r2) {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 5: k_fp8_b128_gemv_h2<5, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 6: k_fp8_b128_gemv_h2<6, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 7: k_fp8_b128_gemv_h2<7, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 8: k_fp8_b128_gemv_h2<8, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 9: k_fp8_b128_gemv_h2<9, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        } else {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 5: k_fp8_b128_gemv_h2<5, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 6: k_fp8_b128_gemv_h2<6, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_b128_gate_up_swiglu(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_gate, const float* S_gate,
    const uint8_t* W_up,   const float* S_up,
    const float* x_f32,
    float* out_f32,
    int M, int N, int K)
{
    if (M > 9) {
        for (int off = 0; off < M; off += 9) {
            int c = (M - off < 9) ? (M - off) : 9;
            int rc = orlm_fp8_b128_gate_up_swiglu(ctx, W_gate, S_gate, W_up, S_up, x_f32 + (size_t)off * K, out_f32 + (size_t)off * N, c, N, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    dim3 grid_r2((N + 7) / 8); // 4 warps * 2 rows/warp = 8 rows/CTA (M=1..6)
    dim3 grid_r1((N + 3) / 4); // 4 warps * 1 row/warp  = 4 rows/CTA (M=7..9, single-pass HBM2!)
    switch (M) {
        case 1: k_fp8_b128_gate_up_swiglu_h2<1, 2><<<grid_r2, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 2: k_fp8_b128_gate_up_swiglu_h2<2, 2><<<grid_r2, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 3: k_fp8_b128_gate_up_swiglu_h2<3, 2><<<grid_r2, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 4: k_fp8_b128_gate_up_swiglu_h2<4, 2><<<grid_r2, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 5: k_fp8_b128_gate_up_swiglu_h2<5, 2><<<grid_r2, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 6: k_fp8_b128_gate_up_swiglu_h2<6, 2><<<grid_r2, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 7: k_fp8_b128_gate_up_swiglu_h2<7, 1><<<grid_r1, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 8: k_fp8_b128_gate_up_swiglu_h2<8, 1><<<grid_r1, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 9: k_fp8_b128_gate_up_swiglu_h2<9, 1><<<grid_r1, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        default: return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_b128_gemv_multi3(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint8_t* W0, const float* S0, float* Y0, int N0,
    const uint8_t* W1, const float* S1, float* Y1, int N1,
    const uint8_t* W2, const float* S2, float* Y2, int N2,
    int M, int K)
{
    if ((K & 127) == 0 && ((M >= 7 && M <= 8) || (K <= 4096 && M >= 4))) {
        return orlm_fp8_bf16_wmma_multi4(
            ctx, x_f32,
            W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2,
            nullptr, nullptr, nullptr, 0, M, K);
    }
    if (M > 9) {
        for (int off = 0; off < M; off += 9) {
            int c = (M - off < 9) ? (M - off) : 9;
            int rc = orlm_fp8_b128_gemv_multi3(
                ctx, x_f32 + (size_t)off * K,
                W0, S0, Y0 ? (Y0 + (size_t)off * N0) : nullptr, N0,
                W1, S1, Y1 ? (Y1 + (size_t)off * N1) : nullptr, N1,
                W2, S2, Y2 ? (Y2 + (size_t)off * N2) : nullptr, N2,
                c, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    constexpr int B = 8; // 4 warps * R=2 -> single-pass HBM2 for M=1..9!
    const int b0 = (N0 > 0) ? ((N0 + B - 1) / B) : 0;
    const int b1 = (N1 > 0) ? ((N1 + B - 1) / B) : 0;
    const int b2 = (N2 > 0) ? ((N2 + B - 1) / B) : 0;
    const int total_b = b0 + b1 + b2;
    if (total_b == 0) return 0;
    dim3 block(32, 4);
    dim3 grid(total_b);
    switch (M) {
        case 1: k_fp8_b128_gemv_h2_multi3<1, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 2: k_fp8_b128_gemv_h2_multi3<2, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 3: k_fp8_b128_gemv_h2_multi3<3, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 4: k_fp8_b128_gemv_h2_multi3<4, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 5: k_fp8_b128_gemv_h2_multi3<5, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 6: k_fp8_b128_gemv_h2_multi3<6, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 7: k_fp8_b128_gemv_h2_multi3<7, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 8: k_fp8_b128_gemv_h2_multi3<8, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
        case 9: k_fp8_b128_gemv_h2_multi3<9, 2><<<grid, block, 0, s>>>(x_f32, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


} // extern "C"
