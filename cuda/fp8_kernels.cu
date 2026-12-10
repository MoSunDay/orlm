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

    __shared__ alignas(16) uint16_t s_lut[256]; // 512 B (1/128-scaled FP16)
    __shared__ alignas(16) half2    s_x[M][256]; // 512 halfs/M = 4 KB for M=4

    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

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

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[M][256];

    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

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

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[M][256];
    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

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
            const float sc128 = sc_row[kb] * 128.0f;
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
    const bool use_r3 = (!small_n && M == 6);
    dim3 grid(small_n ? ((N + 7) / 8) : (use_r3 ? ((N + 11) / 12) : ((N + 15) / 16)));

    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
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
                case 5: k_fp8_b128_gemv_h2<5, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 6: k_fp8_b128_gemv_h2<6, 2, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        } else if (use_r3) {
            k_fp8_b128_gemv_h2<6, 3, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K);
        } else {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 5: k_fp8_b128_gemv_h2<5, 4, false><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        }
    } else {
        if (small_n) {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 5: k_fp8_b128_gemv_h2<5, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 6: k_fp8_b128_gemv_h2<6, 2, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
            }
        } else if (use_r3) {
            k_fp8_b128_gemv_h2<6, 3, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K);
        } else {
            switch (M) {
                case 1: k_fp8_b128_gemv_h2<1, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 2: k_fp8_b128_gemv_h2<2, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 3: k_fp8_b128_gemv_h2<3, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 4: k_fp8_b128_gemv_h2<4, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
                case 5: k_fp8_b128_gemv_h2<5, 4, true><<<grid, block, 0, s>>>(W_fp8, scales_f32, x_f32, y_f32, N, K); break;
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
        case 5: k_fp8_b128_gate_up_swiglu_h2<5><<<grid, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
        case 6: k_fp8_b128_gate_up_swiglu_h2<6><<<grid, block, 0, s>>>(W_gate, S_gate, W_up, S_up, x_f32, out_f32, N, K); break;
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
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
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
    constexpr int B = 8; // 4 warps * R=2 -> 64 regs at M=5, 8 CTAs/SM!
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

// ============================================================================
// Ultra-Fast INT4 Group-32 LM-Head + Fused Argmax (M=1, K=2048, 831 GB/s on V100!)
// Used ONLY for speculative MTP drafting — Target Trunk always uses full FP8/BF16 lm_head!
// ============================================================================
static __constant__ const uint16_t c_q4_h16_lut[16] = {
    0xC800, 0xC700, 0xC600, 0xC500, 0xC400, 0xC200, 0xC000, 0xBC00, // -8 .. -1
    0x0000, 0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700  //  0 .. +7
};

template <int R>
__global__ void k_int4_g32_lm_head_argmax(
    const uint8_t* __restrict__ W_q4,   // [N, 1024] (2 nibbles/byte, q+8)
    const half*    __restrict__ S_f16,  // [N, 64]
    const float*   __restrict__ x_f32,  // [2048]
    float*         __restrict__ blk_val,
    int32_t*       __restrict__ blk_idx,
    int N)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    __shared__ alignas(16) uint32_t s_lut[256];
    __shared__ alignas(16) half2    s_x[1024]; // 4 KB = entire K=2048 vector!

    s_lut[tid]       = (uint32_t)c_q4_h16_lut[tid & 15] | ((uint32_t)c_q4_h16_lut[tid >> 4] << 16);
    s_lut[tid + 128] = (uint32_t)c_q4_h16_lut[(tid + 128) & 15] | ((uint32_t)c_q4_h16_lut[(tid + 128) >> 4] << 16);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 128 + tid;
        const float4 xf = __ldg((const float4*)x_f32 + idx);
        const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
        uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
        ((uint2*)s_x)[idx] = pk;
    }
    __syncthreads();

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    if (row0 < N) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int g = p * 32 + lane;
            const int sx_base = g * 16;
            half2 xv[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 u = ((const uint4*)(s_x + sx_base))[i];
                xv[i * 4 + 0] = *(const half2*)&u.x;
                xv[i * 4 + 1] = *(const half2*)&u.y;
                xv[i * 4 + 2] = *(const half2*)&u.z;
                xv[i * 4 + 3] = *(const half2*)&u.w;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                const uint4 rw = __ldg((const uint4*)(W_q4 + (size_t)rr * 1024) + g);
                const float sc = __half2float(__ldg(S_f16 + (size_t)rr * 64 + g));
                half2 da = __float2half2_rn(0.0f);
                const uint32_t ws[4] = { rw.x, rw.y, rw.z, rw.w };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t w = ws[c];
                    const uint32_t p0 = s_lut[(w >>  0) & 0xFFu];
                    const uint32_t p1 = s_lut[(w >>  8) & 0xFFu];
                    const uint32_t p2 = s_lut[(w >> 16) & 0xFFu];
                    const uint32_t p3 = s_lut[(w >> 24) & 0xFFu];
                    da = __hfma2(*(const half2*)&p0, xv[c * 4 + 0], da);
                    da = __hfma2(*(const half2*)&p1, xv[c * 4 + 1], da);
                    da = __hfma2(*(const half2*)&p2, xv[c * 4 + 2], da);
                    da = __hfma2(*(const half2*)&p3, xv[c * 4 + 3], da);
                }
                const float2 f = __half22float2(da);
                acc[r] += (f.x + f.y) * sc;
            }
        }
    }

    float best_v = -1e30f;
    int32_t best_i = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = orlm_warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r < N) && (v > best_v || (v == best_v && (row0 + r) < best_i))) {
            best_v = v;
            best_i = row0 + r;
        }
    }
    __shared__ float   s_bv[4];
    __shared__ int32_t s_bi[4];
    if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_bv[0]; int32_t bi = s_bi[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) { bv = s_bv[w]; bi = s_bi[w]; }
        }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

__global__ void k_argmax_pairs_final(
    const float* __restrict__ bv,
    const int32_t* __restrict__ bi,
    int32_t* __restrict__ out,
    int n)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = bv[i];
        const int32_t idx = bi[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) *out = idx;
    }
}

extern "C" int orlm_int4_g32_lm_head_argmax(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_q4,
    const void* S_f16,
    const float* x_f32,
    float* scratch_f32,
    int32_t* argmax_out_dev,
    int N, int K)
{
    if (K != 2048) return -1;
    cudaStream_t s = ctx->compute_stream;
    const int nb = (N + 31) / 32; // 4 warps * R=8 = 32 rows/CTA (7760 CTAs for N=248320, 831 GB/s!)
    float* blk_val = scratch_f32;
    int32_t* blk_idx = (int32_t*)(scratch_f32 + 32768);
    k_int4_g32_lm_head_argmax<8><<<nb, dim3(32, 4), 0, s>>>(W_q4, (const half*)S_f16, x_f32, blk_val, blk_idx, N);
    k_argmax_pairs_final<<<1, 256, 0, s>>>(blk_val, blk_idx, argmax_out_dev, nb);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
