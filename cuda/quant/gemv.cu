#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include "quant/gemv_dot.cuh"
#include <stdio.h>

// ============================================================================
// Standard GEMV kernel: 4 warps/CTA, 1 row per warp (for N > 128)
// ============================================================================
template <int QTYPE, int M, bool ADD_TO_Y>
__global__ void k_qgemv_rows(
    const void* __restrict__ W,
    const block_q8_1* __restrict__ x_q8_1,
    const float* __restrict__ x_f32,
    float* __restrict__ y,
    int N, int K)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int nb_q8 = K / 32;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if constexpr (QTYPE == ORLM_TYPE_Q4_K) {
        int nb = K / 256;
        dot_q4_K_multi<M>((const block_q4_K*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_Q5_K) {
        int nb = K / 256;
        dot_q5_K_multi<M>((const block_q5_K*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_Q6_K) {
        int nb = K / 256;
        dot_q6_K_multi<M>((const block_q6_K*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_Q3_K) {
        int nb = K / 256;
        dot_q3_K_multi<M>((const block_q3_K*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_Q8_0) {
        int nb = K / 32;
        dot_q8_0_multi<M>((const block_q8_0*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_IQ4_NL) {
        int nb = K / 32;
        dot_iq4_nl_multi<M>((const block_iq4_nl*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_IQ4_XS) {
        int nb = K / 256;
        dot_iq4_xs_multi<M>((const block_iq4_xs*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_IQ3_S) {
        int nb = K / 256;
        dot_iq3_s_multi<M>((const block_iq3_s*)W + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc);
    } else if constexpr (QTYPE == ORLM_TYPE_F32) {
        dot_f32_multi<M>((const float*)W + (size_t)row * K, x_f32, K, lane, acc);
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float val = orlm_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (ADD_TO_Y) {
                y[(size_t)m * N + row] += val;
            } else {
                y[(size_t)m * N + row] = val;
            }
        }
    }
}

// ============================================================================
// Small-N GEMV kernel (e.g. ssm_alpha/ssm_beta where N = 48):
// 1 CTA per row, 4 warps collaborating across K!
// ============================================================================
template <int M, bool ADD_TO_Y>
__global__ void k_qgemv_q8_0_small_n(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ y,
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int nb = K / 32;
    const block_q8_0* row_w = W + (size_t)row * nb;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int ib = tid; ib < nb; ib += blockDim.x) {
        const block_q8_0* w = row_w + ib;
        const float dw = __half2float(w->d);
        int v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = orlm_get_int_b2(w->qs, j);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x = x_q8_1 + m * nb + ib;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) sumi = orlm_dp4a(v[j], orlm_get_int_b4(x->qs, j), sumi);
            acc[m] += dw * __low2float(x->ds) * (float)sumi;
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
            float total = smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m];
            if constexpr (ADD_TO_Y) {
                y[(size_t)m * N + row] += total;
            } else {
                y[(size_t)m * N + row] = total;
            }
        }
    }
}

// ============================================================================
// Fused Gate + Up GEMV + SwiGLU (+ optional inline Q8_1 quantization!)
// Each CTA computes 32 output elements (1 complete Q8_1 block!) using 8 warps
// (each warp handles 4 rows -> wait: 32 rows / 8 warps = 4 rows/warp).
// Even better: 1 CTA of 4 warps = 4 rows -> writes out_f32; for Q8_1 we need
// 32 contiguous rows in one CTA! So 1 CTA of 8 warps (256 threads) handles
// 32 consecutive output rows (4 rows per warp), computes gate[r] & up[r],
// silu(gate)*up -> stores to shared[m][32] -> warp 0 quantizes directly to
// block_q8_1! ZERO extra kernel launch or HBM roundtrip for FFN SwiGLU!
// ============================================================================
template <int QT_G, int QT_U, int M>
__global__ void k_qgemv_gate_up_swiglu(
    const void* __restrict__ W_gate,
    const void* __restrict__ W_up,
    const block_q8_1* __restrict__ x_q8_1,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8_1,
    int N, int K)
{
    const int blk_row = blockIdx.x * 32;
    const int warp = threadIdx.y; // 0..7
    const int lane = threadIdx.x; // 0..31
    const int nb_q8 = K / 32;

    __shared__ float s_val[M][32];

    // Each of 8 warps computes 4 consecutive rows in [blk_row, blk_row + 32)
    for (int r = 0; r < 4; ++r) {
        const int local_r = warp * 4 + r;
        const int row = blk_row + local_r;
        if (row >= N) continue;

        float acc_g[M], acc_u[M];
#pragma unroll
        for (int m = 0; m < M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        // Gate dot
        if constexpr (QT_G == ORLM_TYPE_Q4_K) {
            int nb = K / 256;
            dot_q4_K_multi<M>((const block_q4_K*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        } else if constexpr (QT_G == ORLM_TYPE_Q5_K) {
            int nb = K / 256;
            dot_q5_K_multi<M>((const block_q5_K*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        } else if constexpr (QT_G == ORLM_TYPE_Q6_K) {
            int nb = K / 256;
            dot_q6_K_multi<M>((const block_q6_K*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        } else if constexpr (QT_G == ORLM_TYPE_IQ4_XS) {
            int nb = K / 256;
            dot_iq4_xs_multi<M>((const block_iq4_xs*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        } else if constexpr (QT_G == ORLM_TYPE_Q3_K) {
            int nb = K / 256;
            dot_q3_K_multi<M>((const block_q3_K*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        } else if constexpr (QT_G == ORLM_TYPE_IQ4_NL) {
            int nb = K / 32;
            dot_iq4_nl_multi<M>((const block_iq4_nl*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        } else if constexpr (QT_G == ORLM_TYPE_IQ3_S) {
            int nb = K / 256;
            dot_iq3_s_multi<M>((const block_iq3_s*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        } else if constexpr (QT_G == ORLM_TYPE_Q8_0) {
            int nb = K / 32;
            dot_q8_0_multi<M>((const block_q8_0*)W_gate + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_g);
        }

        // Up dot
        if constexpr (QT_U == ORLM_TYPE_Q4_K) {
            int nb = K / 256;
            dot_q4_K_multi<M>((const block_q4_K*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        } else if constexpr (QT_U == ORLM_TYPE_Q5_K) {
            int nb = K / 256;
            dot_q5_K_multi<M>((const block_q5_K*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        } else if constexpr (QT_U == ORLM_TYPE_Q6_K) {
            int nb = K / 256;
            dot_q6_K_multi<M>((const block_q6_K*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        } else if constexpr (QT_U == ORLM_TYPE_IQ4_XS) {
            int nb = K / 256;
            dot_iq4_xs_multi<M>((const block_iq4_xs*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        } else if constexpr (QT_U == ORLM_TYPE_Q3_K) {
            int nb = K / 256;
            dot_q3_K_multi<M>((const block_q3_K*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        } else if constexpr (QT_U == ORLM_TYPE_IQ4_NL) {
            int nb = K / 32;
            dot_iq4_nl_multi<M>((const block_iq4_nl*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        } else if constexpr (QT_U == ORLM_TYPE_IQ3_S) {
            int nb = K / 256;
            dot_iq3_s_multi<M>((const block_iq3_s*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        } else if constexpr (QT_U == ORLM_TYPE_Q8_0) {
            int nb = K / 32;
            dot_q8_0_multi<M>((const block_q8_0*)W_up + (size_t)row * nb, x_q8_1, nb_q8, nb, lane, acc_u);
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            float gv = orlm_warp_reduce_sum(acc_g[m]);
            float uv = orlm_warp_reduce_sum(acc_u[m]);
            if (lane == 0) {
                float act = (gv / (1.0f + expf(-gv))) * uv;
                s_val[m][local_r] = act;
                if (out_f32) out_f32[(size_t)m * N + row] = act;
            }
        }
    }

    if (out_q8_1) {
        __syncthreads();
        // First M warps quantize the 32 elements of s_val[m] into block_q8_1!
        if (warp < M) {
            int m = warp;
            float v = (blk_row + lane < N) ? s_val[m][lane] : 0.0f;
            float amax = orlm_warp_reduce_max(fabsf(v));
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t q = (int8_t)__float2int_rn(v * inv_d);
            float sum_q = orlm_warp_reduce_sum((float)q);
            block_q8_1* dst = out_q8_1 + m * (N / 32) + blockIdx.x;
            dst->qs[lane] = q;
            if (lane == 0) {
                dst->ds = __floats2half2_rn(d, d * sum_q);
            }
        }
    }
}

template <int M, bool ADD>
static int dispatch_qgemv_m(cudaStream_t s, const void* W, int qtype,
                            const block_q8_1* xq, const float* xf, float* y, int N, int K) {
    if (qtype == ORLM_TYPE_Q8_0 && N <= 128 && K >= 1024) {
        k_qgemv_q8_0_small_n<M, ADD><<<N, 128, 0, s>>>((const block_q8_0*)W, xq, y, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    switch (qtype) {
        case ORLM_TYPE_Q4_K:   k_qgemv_rows<ORLM_TYPE_Q4_K,   M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_Q5_K:   k_qgemv_rows<ORLM_TYPE_Q5_K,   M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_Q6_K:   k_qgemv_rows<ORLM_TYPE_Q6_K,   M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_Q3_K:   k_qgemv_rows<ORLM_TYPE_Q3_K,   M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_Q8_0:   k_qgemv_rows<ORLM_TYPE_Q8_0,   M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_IQ4_NL: k_qgemv_rows<ORLM_TYPE_IQ4_NL, M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_IQ4_XS: k_qgemv_rows<ORLM_TYPE_IQ4_XS, M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_IQ3_S:  k_qgemv_rows<ORLM_TYPE_IQ3_S,  M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        case ORLM_TYPE_F32:    k_qgemv_rows<ORLM_TYPE_F32,    M, ADD><<<grid, block, 0, s>>>(W, xq, xf, y, N, K); break;
        default:
            fprintf(stderr, "orlm_qgemv: unsupported qtype %d\n", qtype);
            return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

template <int M>
static int dispatch_gate_up_m(cudaStream_t s, const void* Wg, int qg, const void* Wu, int qu,
                              const block_q8_1* xq, const float* xf, float* out_f32, block_q8_1* out_q8,
                              int N, int K) {
    dim3 block(32, 8);
    dim3 grid((N + 31) / 32);
    // Fast-path common Qwen3.8-27B UD-Q4_K_M pairs (IQ4_XS/Q4_K/Q5_K/Q6_K)
    if (qg == ORLM_TYPE_IQ4_XS && qu == ORLM_TYPE_IQ4_XS) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_IQ4_XS, ORLM_TYPE_IQ4_XS, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_IQ4_XS && qu == ORLM_TYPE_Q4_K) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_IQ4_XS, ORLM_TYPE_Q4_K, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_Q4_K && qu == ORLM_TYPE_Q4_K) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_Q4_K, ORLM_TYPE_Q4_K, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_Q4_K && qu == ORLM_TYPE_IQ4_XS) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_Q4_K, ORLM_TYPE_IQ4_XS, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_Q5_K && qu == ORLM_TYPE_Q5_K) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_Q5_K, ORLM_TYPE_Q5_K, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_Q5_K && qu == ORLM_TYPE_Q6_K) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_Q5_K, ORLM_TYPE_Q6_K, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_Q6_K && qu == ORLM_TYPE_Q6_K) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_Q6_K, ORLM_TYPE_Q6_K, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_Q5_K && qu == ORLM_TYPE_Q4_K) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_Q5_K, ORLM_TYPE_Q4_K, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (qg == ORLM_TYPE_Q4_K && qu == ORLM_TYPE_Q5_K) {
        k_qgemv_gate_up_swiglu<ORLM_TYPE_Q4_K, ORLM_TYPE_Q5_K, M><<<grid, block, 0, s>>>(Wg, Wu, xq, xf, out_f32, out_q8, N, K);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    return 1; // fallback signal
}

extern "C" {

int orlm_qgemv(
    orlm_cuda_ctx_t* ctx,
    const void* W, int qtype,
    const void* x_q8_1, const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_to_y)
{
    cudaStream_t s = ctx->compute_stream;
    const block_q8_1* xq = (const block_q8_1*)x_q8_1;
    if (!add_to_y) {
        switch (M) {
            case 1: return dispatch_qgemv_m<1, false>(s, W, qtype, xq, x_f32, y_f32, N, K);
            case 2: return dispatch_qgemv_m<2, false>(s, W, qtype, xq, x_f32, y_f32, N, K);
            case 3: return dispatch_qgemv_m<3, false>(s, W, qtype, xq, x_f32, y_f32, N, K);
            case 4: return dispatch_qgemv_m<4, false>(s, W, qtype, xq, x_f32, y_f32, N, K);
            default: {
                // Chunk in groups of 4 for M > 4
                int nb_q8 = K / 32;
                for (int off = 0; off < M; off += 4) {
                    int chunk = (M - off < 4) ? (M - off) : 4;
                    int rc = orlm_qgemv(ctx, W, qtype, xq ? xq + (size_t)off * nb_q8 : nullptr,
                                        x_f32 ? x_f32 + (size_t)off * K : nullptr,
                                        y_f32 + (size_t)off * N, chunk, N, K, 0);
                    if (rc != 0) return rc;
                }
                return 0;
            }
        }
    } else {
        switch (M) {
            case 1: return dispatch_qgemv_m<1, true>(s, W, qtype, xq, x_f32, y_f32, N, K);
            case 2: return dispatch_qgemv_m<2, true>(s, W, qtype, xq, x_f32, y_f32, N, K);
            case 3: return dispatch_qgemv_m<3, true>(s, W, qtype, xq, x_f32, y_f32, N, K);
            case 4: return dispatch_qgemv_m<4, true>(s, W, qtype, xq, x_f32, y_f32, N, K);
            default: {
                int nb_q8 = K / 32;
                for (int off = 0; off < M; off += 4) {
                    int chunk = (M - off < 4) ? (M - off) : 4;
                    int rc = orlm_qgemv(ctx, W, qtype, xq ? xq + (size_t)off * nb_q8 : nullptr,
                                        x_f32 ? x_f32 + (size_t)off * K : nullptr,
                                        y_f32 + (size_t)off * N, chunk, N, K, 1);
                    if (rc != 0) return rc;
                }
                return 0;
            }
        }
    }
}

int orlm_qgemv_gate_up_swiglu(
    orlm_cuda_ctx_t* ctx,
    const void* W_gate, int qtype_gate,
    const void* W_up,   int qtype_up,
    const void* x_q8_1, const float* x_f32,
    float* out_f32, void* out_q8_1,
    int M, int N, int K)
{
    cudaStream_t s = ctx->compute_stream;
    const block_q8_1* xq = (const block_q8_1*)x_q8_1;
    block_q8_1* oq = (block_q8_1*)out_q8_1;
    int rc = 1;
    if (M == 1) rc = dispatch_gate_up_m<1>(s, W_gate, qtype_gate, W_up, qtype_up, xq, x_f32, out_f32, oq, N, K);
    else if (M == 2) rc = dispatch_gate_up_m<2>(s, W_gate, qtype_gate, W_up, qtype_up, xq, x_f32, out_f32, oq, N, K);
    else if (M == 3) rc = dispatch_gate_up_m<3>(s, W_gate, qtype_gate, W_up, qtype_up, xq, x_f32, out_f32, oq, N, K);
    else if (M == 4) rc = dispatch_gate_up_m<4>(s, W_gate, qtype_gate, W_up, qtype_up, xq, x_f32, out_f32, oq, N, K);
    return rc; // 0 = done, 1 = caller uses separate fallback, -1 = error
}

} // extern "C"
