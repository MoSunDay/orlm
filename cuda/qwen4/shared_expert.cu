#include "qwen4/qwen4_common.cuh"
#include "fp8/fp8_common.cuh"
#include <stdio.h>

// ============================================================================
// 5. Shared Expert & Fused Router+Shared-Gate Helpers (Volta SMEM-X + LDS.128 + __hfma2!)
// ============================================================================
template <bool ADD>
__global__ void k_shared_expert_apply(
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate_logit,
    float* __restrict__ out_inout,
    int M, int hidden_size)
{
    const size_t total = (size_t)M * hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t m = idx / hidden_size;
    const float g = 1.0f / (1.0f + expf(-shared_gate_logit[m]));
    if constexpr (ADD) out_inout[idx] += shared_out[idx] * g;
    else out_inout[idx] = shared_out[idx] * g;
}

// Fused MoE router_gate [n_experts, K] + shared_expert_gate [1, K] in 1 launch (257 CTAs x 256 threads!)
template <int M>
__global__ void k_moe_router_and_shared_gate(
    const uint16_t* __restrict__ W_router,
    const uint16_t* __restrict__ W_shared_gate,
    const float* __restrict__ x_f32,
    float* __restrict__ router_logits,
    float* __restrict__ shared_gate_logit,
    int n_experts, int K)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int n_vec8 = K >> 3;
    const bool is_router = (row < n_experts);
    const uint4* w_row4 = is_router
        ? (const uint4*)(W_router + (size_t)row * K)
        : (const uint4*)W_shared_gate;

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
        const float tot = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                        + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane];
        if (is_router) {
            router_logits[(size_t)lane * n_experts + row] = tot;
        } else {
            shared_gate_logit[lane] = tot;
        }
    }
}

// Fast Volta SMEM-X + LDS.128 + __hfma2 BF16 Gate+Up+SwiGLU (1 row/warp = 4 rows/CTA -> 128 CTAs for N=512!)
template <int M>
__global__ void k_bf16_gate_up_swiglu_h2(
    const uint16_t* __restrict__ Wg,
    const uint16_t* __restrict__ Wu,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row  = blockIdx.x * 4 + warp;

    __shared__ alignas(16) half2 s_x[M][256];

    float ag[M], au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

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

        if (row < N) {
            half2 dg[M], du[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                dg[m] = __float2half2_rn(0.0f);
                du[m] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int v = (k_base >> 3) + p * 32 + lane;
                const uint4 rg = __ldg((const uint4*)(Wg + (size_t)row * K) + v);
                const uint4 ru = __ldg((const uint4*)(Wu + (size_t)row * K) + v);
                const half2 gh0 = orlm_bf16x2_to_half2(rg.x);
                const half2 gh1 = orlm_bf16x2_to_half2(rg.y);
                const half2 gh2 = orlm_bf16x2_to_half2(rg.z);
                const half2 gh3 = orlm_bf16x2_to_half2(rg.w);
                const half2 uh0 = orlm_bf16x2_to_half2(ru.x);
                const half2 uh1 = orlm_bf16x2_to_half2(ru.y);
                const half2 uh2 = orlm_bf16x2_to_half2(ru.z);
                const half2 uh3 = orlm_bf16x2_to_half2(ru.w);

#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = ((const uint4*)s_x[m])[p * 32 + lane];
                    const half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
                    const half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
                    const half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
                    const half2 x3 = *reinterpret_cast<const half2*>(&xv.w);
                    dg[m] = __hfma2(gh0, x0, dg[m]);
                    dg[m] = __hfma2(gh1, x1, dg[m]);
                    dg[m] = __hfma2(gh2, x2, dg[m]);
                    dg[m] = __hfma2(gh3, x3, dg[m]);
                    du[m] = __hfma2(uh0, x0, du[m]);
                    du[m] = __hfma2(uh1, x1, du[m]);
                    du[m] = __hfma2(uh2, x2, du[m]);
                    du[m] = __hfma2(uh3, x3, du[m]);
                }
            }

#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 fg = __half22float2(dg[m]);
                const float2 fu = __half22float2(du[m]);
                ag[m] += fg.x + fg.y;
                au[m] += fu.x + fu.y;
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float gv = orlm_warp_reduce_sum(ag[m]);
            const float uv = orlm_warp_reduce_sum(au[m]);
            if (lane == 0) {
                out_f32[(size_t)m * N + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
}

// Fused BF16 shared_down [N=2048, K=512] + sigmoid(gate_logit[m]) * val added into y_inout!
template <int M, int R, bool ADD>
__global__ void k_bf16_gemv_h2_gated_add(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    const float* __restrict__ gate_logit,
    float* __restrict__ y_inout,
    int N, int K)
{
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;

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
        float g_m[M];
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                g_m[m] = 1.0f / (1.0f + expf(-gate_logit[m]));
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float val = orlm_warp_reduce_sum(acc[r][m]);
                    if (lane == 0) {
                        if constexpr (ADD) y_inout[(size_t)m * N + row0 + r] += val * g_m[m];
                        else y_inout[(size_t)m * N + row0 + r] = val * g_m[m];
                    }
                }
            }
        }
    }
}

// Fused FP8 Block-128 shared_down [N=2048, K=512] + sigmoid(gate_logit[m]) * val (zero-LUT __byte_perm!)
template <int M, int R, bool ADD>
__global__ void k_fp8_b128_gemv_h2_gated_add(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ scales,
    const float* __restrict__ x_f32,
    const float* __restrict__ gate_logit,
    float* __restrict__ y_inout,
    int N, int K)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int n_kb = K >> 7, kb_in_warp = lane >> 3, vec_in_kb = lane & 7;

    __shared__ alignas(16) half2 s_x[M][256];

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
            const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
            ((uint2*)s_x[m])[tid] = pk;
        }
        __syncthreads();

        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float sc256 = sc_row[kb] * 256.0f;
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
                    wh0[r] = *(const half2*)&p0;
                    wh1[r] = *(const half2*)&p1;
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
                    acc[r][m] += (f.x + f.y) * sc256;
                }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
        float g_m[M];
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) g_m[m] = 1.0f / (1.0f + expf(-gate_logit[m]));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float val = orlm_warp_reduce_sum(acc[r][m]);
                    if (lane == 0) {
                        if constexpr (ADD) y_inout[(size_t)m * N + row0 + r] += val * g_m[m];
                        else y_inout[(size_t)m * N + row0 + r] = val * g_m[m];
                    }
                }
            }
        }
    }
}

template <int M>
__global__ void k_bf16_gate_up_swiglu(
    const uint16_t* __restrict__ Wg,
    const uint16_t* __restrict__ Wu,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int n_vec8 = K >> 3;
    const uint4* wg4 = (const uint4*)(Wg + (size_t)row * K);
    const uint4* wu4 = (const uint4*)(Wu + (size_t)row * K);

    float ag[M], au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int v = lane; v < n_vec8; v += 32) {
        const uint4 rg = __ldg(wg4 + v);
        const uint4 ru = __ldg(wu4 + v);
        const float g0 = q4_bf16_to_f32((uint16_t)(rg.x & 0xFFFFu));
        const float g1 = q4_bf16_to_f32((uint16_t)(rg.x >> 16));
        const float g2 = q4_bf16_to_f32((uint16_t)(rg.y & 0xFFFFu));
        const float g3 = q4_bf16_to_f32((uint16_t)(rg.y >> 16));
        const float g4 = q4_bf16_to_f32((uint16_t)(rg.z & 0xFFFFu));
        const float g5 = q4_bf16_to_f32((uint16_t)(rg.z >> 16));
        const float g6 = q4_bf16_to_f32((uint16_t)(rg.w & 0xFFFFu));
        const float g7 = q4_bf16_to_f32((uint16_t)(rg.w >> 16));

        const float u0 = q4_bf16_to_f32((uint16_t)(ru.x & 0xFFFFu));
        const float u1 = q4_bf16_to_f32((uint16_t)(ru.x >> 16));
        const float u2 = q4_bf16_to_f32((uint16_t)(ru.y & 0xFFFFu));
        const float u3 = q4_bf16_to_f32((uint16_t)(ru.y >> 16));
        const float u4 = q4_bf16_to_f32((uint16_t)(ru.z & 0xFFFFu));
        const float u5 = q4_bf16_to_f32((uint16_t)(ru.z >> 16));
        const float u6 = q4_bf16_to_f32((uint16_t)(ru.w & 0xFFFFu));
        const float u7 = q4_bf16_to_f32((uint16_t)(ru.w >> 16));

        const int col0 = v * 8;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xp = (const float4*)(x_f32 + (size_t)m * K + col0);
            const float4 x0 = __ldg(xp + 0);
            const float4 x1 = __ldg(xp + 1);
            ag[m] += g0 * x0.x + g1 * x0.y + g2 * x0.z + g3 * x0.w
                   + g4 * x1.x + g5 * x1.y + g6 * x1.z + g7 * x1.w;
            au[m] += u0 * x0.x + u1 * x0.y + u2 * x0.z + u3 * x0.w
                   + u4 * x1.x + u5 * x1.y + u6 * x1.z + u7 * x1.w;
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float gv = orlm_warp_reduce_sum(ag[m]);
        float uv = orlm_warp_reduce_sum(au[m]);
        if (lane == 0) {
            out_f32[(size_t)m * N + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}


template <bool ADD>
static int launch_bf16_gemv_gated(
    orlm_cuda_ctx_t* ctx, const uint16_t* W_bf16, const float* x_f32,
    const float* gate_logit, float* y_inout, int M, int N, int K)
{
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = launch_bf16_gemv_gated<ADD>(ctx, W_bf16, x_f32 + (size_t)off * K, gate_logit + off, y_inout + (size_t)off * N, c, N, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4), grid((N + 7) / 8);
    switch (M) {
        case 1: k_bf16_gemv_h2_gated_add<1, 2, ADD><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 2: k_bf16_gemv_h2_gated_add<2, 2, ADD><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 3: k_bf16_gemv_h2_gated_add<3, 2, ADD><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 4: k_bf16_gemv_h2_gated_add<4, 2, ADD><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 5: k_bf16_gemv_h2_gated_add<5, 2, ADD><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 6: k_bf16_gemv_h2_gated_add<6, 2, ADD><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

template <bool ADD>
static int launch_fp8_b128_gemv_gated(
    orlm_cuda_ctx_t* ctx, const uint8_t* W_fp8, const float* S_fp8, const float* x_f32,
    const float* gate_logit, float* y_inout, int M, int N, int K)
{
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = launch_fp8_b128_gemv_gated<ADD>(ctx, W_fp8, S_fp8, x_f32 + (size_t)off * K, gate_logit + off, y_inout + (size_t)off * N, c, N, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4), grid((N + 7) / 8);
    switch (M) {
        case 1: k_fp8_b128_gemv_h2_gated_add<1, 2, ADD><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 2: k_fp8_b128_gemv_h2_gated_add<2, 2, ADD><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 3: k_fp8_b128_gemv_h2_gated_add<3, 2, ADD><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 4: k_fp8_b128_gemv_h2_gated_add<4, 2, ADD><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 5: k_fp8_b128_gemv_h2_gated_add<5, 2, ADD><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 6: k_fp8_b128_gemv_h2_gated_add<6, 2, ADD><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" {

int orlm_shared_expert_add(orlm_cuda_ctx_t* ctx, const float* shared_out, const float* shared_gate_logit, float* out_inout, int M, int hidden_size) {
    size_t total = (size_t)M * hidden_size;
    k_shared_expert_apply<true><<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(shared_out, shared_gate_logit, out_inout, M, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_shared_expert_write(orlm_cuda_ctx_t* ctx, const float* shared_out, const float* shared_gate_logit, float* out_dst, int M, int hidden_size) {
    size_t total = (size_t)M * hidden_size;
    k_shared_expert_apply<false><<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(shared_out, shared_gate_logit, out_dst, M, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_bf16_gate_up_swiglu(orlm_cuda_ctx_t* ctx, const uint16_t* W_gate, const uint16_t* W_up, const float* x_f32, float* out_f32, int M, int N, int K) {
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_bf16_gate_up_swiglu(ctx, W_gate, W_up, x_f32 + (size_t)off * K, out_f32 + (size_t)off * N, c, N, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if ((K & 511) == 0) {
        switch (M) {
            case 1: k_bf16_gate_up_swiglu_h2<1><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 2: k_bf16_gate_up_swiglu_h2<2><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 3: k_bf16_gate_up_swiglu_h2<3><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 4: k_bf16_gate_up_swiglu_h2<4><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 5: k_bf16_gate_up_swiglu_h2<5><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 6: k_bf16_gate_up_swiglu_h2<6><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    switch (M) {
        case 1: k_bf16_gate_up_swiglu<1><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 2: k_bf16_gate_up_swiglu<2><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 3: k_bf16_gate_up_swiglu<3><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 4: k_bf16_gate_up_swiglu<4><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 5: k_bf16_gate_up_swiglu<5><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 6: k_bf16_gate_up_swiglu<6><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_moe_router_and_shared_gate(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_router,
    const uint16_t* W_shared_gate,
    const float* x_f32,
    float* router_logits,
    float* shared_gate_logit,
    int M, int n_experts, int K)
{
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_moe_router_and_shared_gate(
                ctx, W_router, W_shared_gate, x_f32 + (size_t)off * K,
                router_logits + (size_t)off * n_experts, shared_gate_logit + off,
                c, n_experts, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    const int n_total = n_experts + 1;
    switch (M) {
        case 1: k_moe_router_and_shared_gate<1><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 2: k_moe_router_and_shared_gate<2><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 3: k_moe_router_and_shared_gate<3><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 4: k_moe_router_and_shared_gate<4><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 5: k_moe_router_and_shared_gate<5><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 6: k_moe_router_and_shared_gate<6><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_bf16_gemv_gated_add(orlm_cuda_ctx_t* ctx, const uint16_t* W_bf16, const float* x_f32, const float* gate_logit, float* y_inout, int M, int N, int K) {
    return launch_bf16_gemv_gated<true>(ctx, W_bf16, x_f32, gate_logit, y_inout, M, N, K);
}
int orlm_bf16_gemv_gated_write(orlm_cuda_ctx_t* ctx, const uint16_t* W_bf16, const float* x_f32, const float* gate_logit, float* y_out, int M, int N, int K) {
    return launch_bf16_gemv_gated<false>(ctx, W_bf16, x_f32, gate_logit, y_out, M, N, K);
}
int orlm_fp8_b128_gemv_gated_add(orlm_cuda_ctx_t* ctx, const uint8_t* W_fp8, const float* S_fp8, const float* x_f32, const float* gate_logit, float* y_inout, int M, int N, int K) {
    return launch_fp8_b128_gemv_gated<true>(ctx, W_fp8, S_fp8, x_f32, gate_logit, y_inout, M, N, K);
}
int orlm_fp8_b128_gemv_gated_write(orlm_cuda_ctx_t* ctx, const uint8_t* W_fp8, const float* S_fp8, const float* x_f32, const float* gate_logit, float* y_out, int M, int N, int K) {
    return launch_fp8_b128_gemv_gated<false>(ctx, W_fp8, S_fp8, x_f32, gate_logit, y_out, M, N, K);
}

} // extern "C"
