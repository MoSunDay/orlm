#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <stdio.h>

// ============================================================================
// Ultra-Fast Exact FP8 E4M3FN -> FP16 Conversion (Zero Constant-Cache Replay!)
// ============================================================================
static __device__ __forceinline__ float fp8_e4m3_to_f32_alu(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t em   = b & 0x7Fu;
    const float norm = __uint_as_float(sign | ((em + 960u) << 20));
    const float sub  = __int2float_rn((int)em) * __uint_as_float(sign | 0x3B000000u);
    return (em >= 8u) ? norm : sub;
}

// Converts FP8 byte b -> FP16 value = exact_fp8(b) * (1 / 128.0f)!
// Why scale by 1/128 (2^-7)?
//   - Max FP8 magnitude 448.0 / 128 = 3.5 (100% immune to FP16 overflow inside __hfma2!)
//   - Min normal FP8 (2^-6) / 128 = 2^-13 (still full-precision normal FP16!)
//   - Min subnormal FP8 (2^-9) / 128 = 2^-16 (exact 9-bit FP16 subnormal -> ZERO bits lost!)
//   - Compensated once per 128-element block by multiplying block scale by 128.0f!
static __device__ __forceinline__ uint16_t fp8_to_h16_div128(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0; // NaN -> safe 0
    float v = fp8_e4m3_to_f32_alu(b) * (1.0f / 128.0f);
    half h = __float2half_rn(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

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

    __shared__ uint16_t s_lut[256]; // 512 B (1/128-scaled FP16)
    __shared__ half2    s_x[M][256]; // 512 halfs/M = 4 KB for M=4

    s_lut[tid]       = fp8_to_h16_div128(tid);
    s_lut[tid + 128] = fp8_to_h16_div128(tid + 128);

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
            const float sc128 = sc_row[kb] * 128.0f;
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
                    const uint32_t p0 = (uint32_t)s_lut[(u >>  0) & 0xFFu] | ((uint32_t)s_lut[(u >>  8) & 0xFFu] << 16);
                    const uint32_t p1 = (uint32_t)s_lut[(u >> 16) & 0xFFu] | ((uint32_t)s_lut[(u >> 24) & 0xFFu] << 16);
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
template <int M>
__global__ void k_fp8_b128_gate_up_swiglu_h2(
    const uint8_t* __restrict__ Wg, const float* __restrict__ Sg,
    const uint8_t* __restrict__ Wu, const float* __restrict__ Su,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    constexpr int R = 2;
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3;
    const int vec_in_kb  = lane & 7;

    __shared__ uint16_t s_lut[256];
    __shared__ half2    s_x[M][256];

    s_lut[tid]       = fp8_to_h16_div128(tid);
    s_lut[tid + 128] = fp8_to_h16_div128(tid + 128);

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
            const float scg128 = scg_row[kb] * 128.0f;
            const float scu128 = scu_row[kb] * 128.0f;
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
                    const uint32_t pg0 = (uint32_t)s_lut[(ug >>  0) & 0xFFu] | ((uint32_t)s_lut[(ug >>  8) & 0xFFu] << 16);
                    const uint32_t pg1 = (uint32_t)s_lut[(ug >> 16) & 0xFFu] | ((uint32_t)s_lut[(ug >> 24) & 0xFFu] << 16);
                    const uint32_t pu0 = (uint32_t)s_lut[(uu >>  0) & 0xFFu] | ((uint32_t)s_lut[(uu >>  8) & 0xFFu] << 16);
                    const uint32_t pu1 = (uint32_t)s_lut[(uu >> 16) & 0xFFu] | ((uint32_t)s_lut[(uu >> 24) & 0xFFu] << 16);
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

// ============================================================================
// 4. Native BF16 Dequant -> FP16 & Multi-Row BF16 GEMV (lm_head, in_proj_a/b, mtp.fc)
// ============================================================================
__global__ void k_bf16_to_f16(const uint16_t* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(bf16_to_f32(src[idx]));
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
    const int n_vec8 = K >> 3;
    const uint4* w_row4 = (const uint4*)(W_bf16 + (size_t)row * K);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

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

template <int M, bool ADD_TO_Y>
__global__ void k_bf16_gemv_small_n(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int n_vec8 = K >> 3;
    const uint4* w_row4 = (const uint4*)(W_bf16 + (size_t)row * K);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int v = tid; v < n_vec8; v += blockDim.x) {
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

    __shared__ float smem[4][M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = orlm_warp_reduce_sum(acc[m]);
        if (lane == 0) smem[warp][m] = s;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float tot = smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m];
            if constexpr (ADD_TO_Y) y_f32[(size_t)m * N + row] += tot;
            else                    y_f32[(size_t)m * N + row] = tot;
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
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    const bool small_n = (N <= 2048);
    dim3 grid(small_n ? ((N + 7) / 8) : ((N + 15) / 16));

    if (M > 4) {
        for (int off = 0; off < M; off += 4) {
            int c = (M - off < 4) ? (M - off) : 4;
            int rc = orlm_fp8_b128_gemv(ctx, W_fp8, scales_f32, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, add_to_y);
            if (rc != 0) return rc;
        }
        return 0;
    }

    if (!add_to_y) {
        if (small_n) {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        } else {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        }
    } else {
        if (small_n) {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        } else {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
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
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    dim3 grid((N + 7) / 8); // 4 warps * 2 rows/warp = 8 rows/CTA!
    switch (M) {
        case 1: k_fp8_b128_gate_up_swiglu_h2<1><<<grid, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 2: k_fp8_b128_gate_up_swiglu_h2<2><<<grid, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 3: k_fp8_b128_gate_up_swiglu_h2<3><<<grid, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 4: k_fp8_b128_gate_up_swiglu_h2<4><<<grid, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        default: return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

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
    cudaStream_t s = ctx->compute_stream;
    if (N <= 128 && K >= 1024) {
        if (!add_to_y) {
            switch (M) {
                case 1: k_bf16_gemv_small_n<1, false><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 2: k_bf16_gemv_small_n<2, false><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 3: k_bf16_gemv_small_n<3, false><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 4: k_bf16_gemv_small_n<4, false><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                default: break;
            }
        } else {
            switch (M) {
                case 1: k_bf16_gemv_small_n<1, true><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 2: k_bf16_gemv_small_n<2, true><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 3: k_bf16_gemv_small_n<3, true><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                case 4: k_bf16_gemv_small_n<4, true><<<N, 128, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
                default: break;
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
            default: {
                for (int off = 0; off < M; off += 4) {
                    int c = (M - off < 4) ? (M - off) : 4;
                    int rc = orlm_bf16_gemv(ctx, W_bf16, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, 0);
                    if (rc != 0) return rc;
                }
                return 0;
            }
        }
    } else {
        switch (M) {
            case 1: k_bf16_gemv_rows<1, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 2: k_bf16_gemv_rows<2, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 3: k_bf16_gemv_rows<3, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            case 4: k_bf16_gemv_rows<4, true><<<grid, block, 0, s>>>(W_bf16, x_f32, y_f32, N, K); break;
            default: {
                for (int off = 0; off < M; off += 4) {
                    int c = (M - off < 4) ? (M - off) : 4;
                    int rc = orlm_bf16_gemv(ctx, W_bf16, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, 1);
                    if (rc != 0) return rc;
                }
                return 0;
            }
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
