#include "qwen4/qwen4_common.cuh"
#include "fp8/fp8_common.cuh"
#include <mma.h>

using namespace nvcuda;

// ============================================================================
// Qwen4 Hyper-Connections v2 (Volta sm_70 Tensor Core wmma m8n32k16):
//  - Branchless BN=32 Split-K=32 HC Down (+ W_inject + free 1-inst zero(sub_out))
//    with L2-coherent __ldcg() self-resetting per-tile reduction (0 extra launch!)
//  - Direct-atomic grid=(D/32, 4)=256-CTA HC Up (0 partials, 0 fence, 0 tail!)
//  - Native BF16 AND FP8-B128 (--fp8-dense=all, zero-LUT __byte_perm) paths
//  - Full M = 1..9 & CUDA Graph capture compatibility (per-GPU self-resetting cnt)
// ============================================================================

static __device__ __forceinline__ void hc_load_x_wmma(
    const float* __restrict__ h_norm, half s_x[8][136], int M, int K, int k_base, int warp, int lane)
{
    for (int m = warp; m < 8; m += 4) {
        const float4 xf = (m < M) ? __ldg((const float4*)(h_norm + (size_t)m * K + k_base) + lane)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
        uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
        ((uint2*)&s_x[m][0])[lane] = pk;
    }
}

static __device__ __forceinline__ void hc_load_bf16_row_128(
    const uint16_t* __restrict__ row_ptr, half* __restrict__ dst_row, int col16)
{
    const uint4 raw = __ldg((const uint4*)row_ptr + col16);
    const half2 h0 = orlm_bf16x2_to_half2(raw.x), h1 = orlm_bf16x2_to_half2(raw.y);
    const half2 h2 = orlm_bf16x2_to_half2(raw.z), h3 = orlm_bf16x2_to_half2(raw.w);
    uint4 pk;
    pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
    pk.z = *(const uint32_t*)&h2; pk.w = *(const uint32_t*)&h3;
    ((uint4*)dst_row)[col16] = pk;
}

static __device__ __forceinline__ void hc_load_fp8_row_128(
    const uint8_t* __restrict__ row_ptr, half* __restrict__ dst_row, int col8)
{
    const uint4 raw = __ldg((const uint4*)row_ptr + col8);
    uint4 p0, p1;
    orlm_fp8x4_to_half2x2_div256(raw.x, p0.x, p0.y);
    orlm_fp8x4_to_half2x2_div256(raw.y, p0.z, p0.w);
    orlm_fp8x4_to_half2x2_div256(raw.z, p1.x, p1.y);
    orlm_fp8x4_to_half2x2_div256(raw.w, p1.z, p1.w);
    uint4* dst = (uint4*)dst_row;
    dst[col8 * 2 + 0] = p0;
    dst[col8 * 2 + 1] = p1;
}

static __device__ __forceinline__ void hc_down_epilogue_reduce(
    wmma::fragment<wmma::accumulator, 8, 32, 16, float>& acc,
    half s_w[32][136], float* __restrict__ partials,
    float* __restrict__ low_out, float* __restrict__ inject_out,
    uint32_t* __restrict__ done_cnt,
    int tile, int sk, int split_k, int M, int n0, int n_down, int hc_count, int n_total,
    int warp, int tid)
{
    float* s_red = (float*)&s_w[0][0];
    wmma::store_matrix_sync(s_red + warp * 256, acc, 32, wmma::mem_row_major);
    __syncthreads();

    float* p_base = partials + ((size_t)tile * split_k + sk) * 256;
    for (int idx = tid; idx < M * 32; idx += 128) {
        p_base[idx] = s_red[0 * 256 + idx] + s_red[1 * 256 + idx]
                    + s_red[2 * 256 + idx] + s_red[3 * 256 + idx];
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&done_cnt[tile], 1u);
        s_is_last = (prev == (uint32_t)(split_k - 1)) ? 1 : 0;
        if (s_is_last) done_cnt[tile] = 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    const float inv_hc = 1.0f / (float)hc_count;
    const float* t_base = partials + (size_t)tile * split_k * 256;
    for (int idx = tid; idx < M * 32; idx += 128) {
        const int m = idx >> 5, c = idx & 31, gr = n0 + c;
        if (gr < n_total) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int k = 0; k < split_k; k += 4) {
                t0 += __ldcg(&t_base[(k + 0) * 256 + idx]);
                t1 += __ldcg(&t_base[(k + 1) * 256 + idx]);
                t2 += __ldcg(&t_base[(k + 2) * 256 + idx]);
                t3 += __ldcg(&t_base[(k + 3) * 256 + idx]);
            }
            const float tot = t0 + t1 + t2 + t3;
            if (gr < n_down) {
                const float v = tot * inv_hc;
                low_out[(size_t)m * n_down + gr] = v / (1.0f + expf(-v));
            } else if (inject_out != nullptr) {
                inject_out[(size_t)m * hc_count + (gr - n_down)] = tot;
            }
        }
    }
}

// ============================================================================
// 1. HC Down + SiLU + Inject (BF16 or FP8-B128), Split-K=32, BN=32
// ============================================================================
template <bool IS_FP8, int SPLIT_K>
__global__ __launch_bounds__(128, 6)
void k_hc_down_wmma_v2(
    const void* __restrict__ W_down_raw, const float* __restrict__ S_down,
    const uint16_t* __restrict__ W_inject,
    const float* __restrict__ h_norm,
    float* __restrict__ partials,
    float* __restrict__ low_out,
    float* __restrict__ inject_out,
    float* __restrict__ sub_out_zero,
    uint32_t* __restrict__ done_cnt,
    int M, int n_down, int hc_count, int n_total, int K, int sub_v4)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int tile = blockIdx.x, n0 = tile * 32, sk = blockIdx.y;

    if (sub_out_zero != nullptr) {
        const int gtid = (sk * gridDim.x + tile) * 128 + tid;
        if (gtid < sub_v4) ((float4*)sub_out_zero)[gtid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int n_kb = K >> 7, kb_chunk = n_kb / SPLIT_K;
    const int kb_beg = sk * kb_chunk, kb_end = kb_beg + kb_chunk;
    const bool is_inj = (n0 >= n_down);

    __shared__ alignas(16) half s_x[8][136];
    __shared__ alignas(16) half s_w[32][136];

    wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int b_col = lane & 15, b_row = lane >> 4;
    const int f_col = lane & 7,  f_row = lane >> 3;
    const uint16_t* W_bf16 = (const uint16_t*)W_down_raw;
    const uint8_t*  W_fp8  = (const uint8_t*)W_down_raw;
    const float* sc_row = (IS_FP8 && !is_inj) ? (S_down + (size_t)(n0 >> 7) * n_kb) : nullptr;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const int k_base = kb << 7;
        hc_load_x_wmma(h_norm, s_x, M, K, k_base, warp, lane);
        if (!is_inj) {
            if constexpr (IS_FP8) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int lr = warp * 8 + rr * 4 + f_row;
                    hc_load_fp8_row_128(W_fp8 + (size_t)(n0 + lr) * K + k_base, &s_w[lr][0], f_col);
                }
            } else {
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int lr = warp * 8 + rr * 2 + b_row;
                    hc_load_bf16_row_128(W_bf16 + (size_t)(n0 + lr) * K + k_base, &s_w[lr][0], b_col);
                }
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int lr = warp * 8 + rr * 2 + b_row;
                if (n0 + lr < n_total) {
                    hc_load_bf16_row_128(W_inject + (size_t)(n0 + lr - n_down) * K + k_base, &s_w[lr][0], b_col);
                } else {
                    ((uint4*)&s_w[lr][0])[b_col] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        const int ks0 = warp * 32;
        if constexpr (IS_FP8) {
            const float sc256 = is_inj ? 1.0f : (sc_row[kb] * 256.0f);
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> blk;
            wmma::fill_fragment(blk, 0.0f);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_x[0][ks0 + step * 16], 136);
                wmma::load_matrix_sync(fb, &s_w[0][ks0 + step * 16], 136);
                wmma::mma_sync(blk, fa, fb, blk);
            }
#pragma unroll
            for (int i = 0; i < acc.num_elements; ++i) acc.x[i] += blk.x[i] * sc256;
        } else {
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_x[0][ks0 + step * 16], 136);
                wmma::load_matrix_sync(fb, &s_w[0][ks0 + step * 16], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    hc_down_epilogue_reduce(acc, s_w, partials, low_out, inject_out, done_cnt,
        tile, sk, SPLIT_K, M, n0, n_down, hc_count, n_total, warp, tid);
}

// ============================================================================
// 2. HC Up + Sigmoid Gate + Coalesced h_norm Reduce (BF16 or FP8-B128)
//    grid = (D / 32, 4) = 256 CTAs -> direct atomicAdd into pre-zeroed sub_out!
// ============================================================================
template <bool IS_FP8>
__global__ __launch_bounds__(128, 8)
void k_hc_up_wmma_v2(
    const void* __restrict__ W_up_raw, const float* __restrict__ S_up,
    const float* __restrict__ low_in,
    const float* __restrict__ h_norm,
    float* __restrict__ sub_out,
    int M, int hidden_size)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int d0 = blockIdx.x * 32, b = blockIdx.y;

    __shared__ alignas(16) half s_low[8][264];
    __shared__ alignas(16) half s_w[32][136];

    for (int m = (tid >> 6); m < 8; m += 2) {
        const int col4 = tid & 63;
        const float4 xf = (m < M) ? __ldg((const float4*)(low_in + (size_t)m * 256) + col4)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
        uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
        ((uint2*)&s_low[m][0])[col4] = pk;
    }

    wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int b_col = lane & 15, b_row = lane >> 4;
    const int f_col = lane & 7,  f_row = lane >> 3;
    const uint16_t* W_bf16 = (const uint16_t*)W_up_raw;
    const uint8_t*  W_fp8  = (const uint8_t*)W_up_raw;
    const int s_row = (b * hidden_size + d0) >> 7;

#pragma unroll 1
    for (int kb_i = 0; kb_i < 2; ++kb_i) {
        const int kb = kb_i * 128;
        if constexpr (IS_FP8) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int lr = warp * 8 + rr * 4 + f_row;
                hc_load_fp8_row_128(W_fp8 + (size_t)((size_t)b * hidden_size + d0 + lr) * 256 + kb, &s_w[lr][0], f_col);
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int lr = warp * 8 + rr * 2 + b_row;
                hc_load_bf16_row_128(W_bf16 + (size_t)((size_t)b * hidden_size + d0 + lr) * 256 + kb, &s_w[lr][0], b_col);
            }
        }
        __syncthreads();

        const int ks0 = warp * 32;
        if constexpr (IS_FP8) {
            const float sc256 = S_up[(size_t)s_row * 2 + kb_i] * 256.0f;
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> blk;
            wmma::fill_fragment(blk, 0.0f);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_low[0][kb + ks0 + step * 16], 264);
                wmma::load_matrix_sync(fb, &s_w[0][ks0 + step * 16], 136);
                wmma::mma_sync(blk, fa, fb, blk);
            }
#pragma unroll
            for (int i = 0; i < acc.num_elements; ++i) acc.x[i] += blk.x[i] * sc256;
        } else {
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_low[0][kb + ks0 + step * 16], 264);
                wmma::load_matrix_sync(fb, &s_w[0][ks0 + step * 16], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    float* s_red = (float*)&s_w[0][0];
    wmma::store_matrix_sync(s_red + warp * 256, acc, 32, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < M * 32; idx += 128) {
        const int m = idx >> 5, c = idx & 31;
        const float dot = s_red[0 * 256 + idx] + s_red[1 * 256 + idx]
                        + s_red[2 * 256 + idx] + s_red[3 * 256 + idx];
        const float sig = 1.0f / (1.0f + expf(-dot));
        const float hv  = __ldg(&h_norm[((size_t)m * 4 + b) * hidden_size + d0 + c]);
        atomicAdd(sub_out + (size_t)m * hidden_size + d0 + c, (sig * hv) * 0.25f);
    }
}

extern "C" {

int orlm_hc_mix_wmma_v2(
    orlm_cuda_ctx_t* ctx,
    const void* W_down, const float* S_down,
    const uint16_t* W_inject,
    const void* W_up,   const float* S_up,
    const float* h_norm,
    float* ws_partials,
    float* low_out,
    float* inject_out,
    float* sub_out,
    int M, int hc_count, int hidden_size, int hc_low,
    int is_fp8)
{
    if (M <= 0) return 0;
    const int K = hc_count * hidden_size;
    if (hc_count != 4 || hc_low != 256 || (hidden_size & 127) != 0 || (K & 4095) != 0) return -1;

    // For BF16 small M <= 2, legacy 0-padding path saturates L1/L2 (~570 GB/s); use WMMA for M >= 3 or FP8!
    if (!is_fp8 && M <= 2) {
        int rc = orlm_hc_down_silu_inject(ctx, (const uint16_t*)W_down, W_inject, h_norm, low_out, inject_out, M, hc_low, hc_count, K);
        if (rc != 0) return rc;
        return orlm_hc_up_gate_reduce(ctx, (const uint16_t*)W_up, low_out, h_norm, sub_out, M, hc_count, hidden_size, hc_low);
    }

    if (M > 8) {
        for (int off = 0; off < M; off += 8) {
            const int c = (M - off < 8) ? (M - off) : 8;
            const int rc = orlm_hc_mix_wmma_v2(
                ctx, W_down, S_down, W_inject, W_up, S_up,
                h_norm + (size_t)off * K, ws_partials,
                low_out + (size_t)off * hc_low,
                inject_out ? (inject_out + (size_t)off * hc_count) : nullptr,
                sub_out + (size_t)off * hidden_size,
                c, hc_count, hidden_size, hc_low, is_fp8);
            if (rc != 0) return rc;
        }
        return 0;
    }

    cudaStream_t s = ctx->compute_stream;
    const int has_inj = (W_inject != nullptr && inject_out != nullptr) ? 1 : 0;
    const int n_total = hc_low + (has_inj ? hc_count : 0);
    const int n_tiles = (n_total + 31) / 32; // 8 (no inject) or 9 (with inject)
    const int sub_v4  = (M * hidden_size) >> 2;
    dim3 block(32, 4);
    dim3 grid_dn(n_tiles, 32);
    dim3 grid_up(hidden_size / 32, 4);

    uint32_t* hc_done = ctx->d_sync_counters + ORLM_CTX_HC_DONE_OFF;
    if (is_fp8) {
        k_hc_down_wmma_v2<true, 32><<<grid_dn, block, 0, s>>>(
            W_down, S_down, W_inject, h_norm, ws_partials, low_out, inject_out, sub_out, hc_done,
            M, hc_low, hc_count, n_total, K, sub_v4);
        k_hc_up_wmma_v2<true><<<grid_up, block, 0, s>>>(
            W_up, S_up, low_out, h_norm, sub_out, M, hidden_size);
    } else {
        k_hc_down_wmma_v2<false, 32><<<grid_dn, block, 0, s>>>(
            W_down, nullptr, W_inject, h_norm, ws_partials, low_out, inject_out, sub_out, hc_done,
            M, hc_low, hc_count, n_total, K, sub_v4);
        k_hc_up_wmma_v2<false><<<grid_up, block, 0, s>>>(
            W_up, nullptr, low_out, h_norm, sub_out, M, hidden_size);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
