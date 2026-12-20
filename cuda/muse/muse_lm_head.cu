#include "muse/q4_g256_common.cuh"
#include "orlm_cuda_internal.cuh"
#include "orlm_muse_cuda.h"
#include <float.h>

// ============================================================================
// Zero-SMEM-W Volta mma.sync.m8n8k4 Fused Q4-G256 LM-Head + Block Argmax
//   - NW=16 (512 threads, BN=128 vocab rows/CTA), double-buffered sx[2]
//     with pre-cast x_f16 + software-pipelined W loads!
//   - Parallel 16-warp argmax reduction (warp m reduces slot m across 128 cols
//     in parallel with ZERO cross-warp barriers!) -> ~1.30 ms for M=16, V=202K!
// ============================================================================

template <int M_TILES, int X_IS_F16>
__global__ void __launch_bounds__(512, 2) k_muse_lm_head_argmax_stage1(
    const uint8_t* __restrict__ W_packed,
    const half2*   __restrict__ W_so,
    const void*    __restrict__ x_ptr,
    float*         __restrict__ blk_val, // [M * gridDim.x]
    int32_t*       __restrict__ blk_idx, // [M * gridDim.x]
    int M, int V, int H)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int r_in8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row0_cta = blockIdx.x * 128;
    const int row0_w = row0_cta + warp * 8;
    const int half_k = H >> 1;
    const int n_grp = H >> 8;

    __shared__ alignas(16) union {
        half sx[2][M_TILES * 8][264];
        float logits[M_TILES * 8][128];
    } s_u;

    float acc[M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[mt][i] = 0.0f;

    const int rg = min(V - 1, row0_w + r_in8);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W_packed + (size_t)rg * half_k);
    const half2* so_ptr = W_so + (size_t)rg * n_grp;

    if constexpr (X_IS_F16) {
        muse_load_x_256_f16<M_TILES, 16>(reinterpret_cast<const half*>(x_ptr), s_u.sx[0], M, H, 0, tid);
    } else {
        muse_load_x_256_f32_to_f16<M_TILES, 16>(reinterpret_cast<const float*>(x_ptr), s_u.sx[0], M, H, 0, tid);
    }
    uint4 w_lo = __ldg(w_ptr + qp);
    uint4 w_hi = __ldg(w_ptr + qp + 4);
    half2 so_v = __ldg(so_ptr);
    __syncthreads();

    int cur = 0;
    for (int g = 0; g < n_grp; ++g) {
        const int nxt = cur ^ 1;
        uint4 nw_lo, nw_hi;
        half2 nso_v;
        if (g + 1 < n_grp) {
            nw_lo = __ldg(w_ptr + ((g + 1) << 3) + qp);
            nw_hi = __ldg(w_ptr + ((g + 1) << 3) + qp + 4);
            nso_v = __ldg(so_ptr + (g + 1));
            if constexpr (X_IS_F16) {
                muse_load_x_256_f16<M_TILES, 16>(reinterpret_cast<const half*>(x_ptr), s_u.sx[nxt], M, H, (g + 1) << 8, tid);
            } else {
                muse_load_x_256_f32_to_f16<M_TILES, 16>(reinterpret_cast<const float*>(x_ptr), s_u.sx[nxt], M, H, (g + 1) << 8, tid);
            }
        }
        muse_mma_q4_group_step<M_TILES>(w_lo, w_hi, so_v, s_u.sx[cur], r_in8, qp, acc);
        if (g + 1 < n_grp) {
            __syncthreads();
            w_lo = nw_lo; w_hi = nw_hi; so_v = nso_v;
            cur = nxt;
        }
    }
    __syncthreads();

    // Scatter [M][128] reduced logits into union SMEM (ZERO extra SMEM!)
    const int r_out = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_out = (lane & 2);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[mt][i];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            if (qp == 0) {
                const int m = mt * 8 + r_out + ((i & 2) ? 2 : 0);
                const int local_r = warp * 8 + c_out + (i & 1) + ((i & 4) ? 4 : 0);
                const int global_r = row0_cta + local_r;
                if (m < M) {
                    s_u.logits[m][local_r] = (global_r < V) ? v : -FLT_MAX;
                }
            }
        }
    }
    __syncthreads();

    // Parallel 16-warp argmax: warp `m` reduces slot `m` across 128 cols with ZERO barriers!
    if (warp < M) {
        float bv = s_u.logits[warp][lane];
        int32_t bi = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            const int32_t ci = j * 32 + lane;
            const float cv = s_u.logits[warp][ci];
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            blk_val[(size_t)warp * gridDim.x + blockIdx.x] = bv;
            blk_idx[(size_t)warp * gridDim.x + blockIdx.x] = row0_cta + bi;
        }
    }
}

__global__ void k_muse_argmax_stage2(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int32_t*       __restrict__ out_argmax,
    int n_blocks)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* vals = blk_val + (size_t)m * n_blocks;
    const int32_t* idxs = blk_idx + (size_t)m * n_blocks;
    float bv = -FLT_MAX; int32_t bi = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        const float v = vals[i];
        const int32_t id = idxs[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const int32_t oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) out_argmax[m] = si[0];
}

extern "C" void orlm_muse_lm_head_argmax_q4_g256_f16(
    orlm_cuda_ctx_t* ctx, const uint8_t* W_packed, const void* W_so_f16x2, const void* x_f16,
    int32_t* d_argmax_out, float* d_scratch_blk_val, int32_t* d_scratch_blk_idx, int M, int vocab_size, int H)
{
    if (M <= 0 || M > 16) return;
    const int n_blocks = (vocab_size + 127) / 128;
    const half2* W_so = reinterpret_cast<const half2*>(W_so_f16x2);
    if (M <= 8) {
        k_muse_lm_head_argmax_stage1<1, 1><<<n_blocks, 512, 0, ctx->compute_stream>>>(
            W_packed, W_so, x_f16, d_scratch_blk_val, d_scratch_blk_idx, M, vocab_size, H);
    } else {
        k_muse_lm_head_argmax_stage1<2, 1><<<n_blocks, 512, 0, ctx->compute_stream>>>(
            W_packed, W_so, x_f16, d_scratch_blk_val, d_scratch_blk_idx, M, vocab_size, H);
    }
    k_muse_argmax_stage2<<<M, 256, 0, ctx->compute_stream>>>(d_scratch_blk_val, d_scratch_blk_idx, d_argmax_out, n_blocks);
}

extern "C" void orlm_muse_lm_head_argmax_q4_g256(
    orlm_cuda_ctx_t* ctx, const uint8_t* W_packed, const void* W_so_f16x2, const float* x_f32,
    int32_t* d_argmax_out, float* d_scratch_blk_val, int32_t* d_scratch_blk_idx, int M, int vocab_size, int H)
{
    if (M <= 0 || M > 16) return;
    const int n_blocks = (vocab_size + 127) / 128;
    const half2* W_so = reinterpret_cast<const half2*>(W_so_f16x2);
    if (M <= 8) {
        k_muse_lm_head_argmax_stage1<1, 0><<<n_blocks, 512, 0, ctx->compute_stream>>>(
            W_packed, W_so, x_f32, d_scratch_blk_val, d_scratch_blk_idx, M, vocab_size, H);
    } else {
        k_muse_lm_head_argmax_stage1<2, 0><<<n_blocks, 512, 0, ctx->compute_stream>>>(
            W_packed, W_so, x_f32, d_scratch_blk_val, d_scratch_blk_idx, M, vocab_size, H);
    }
    k_muse_argmax_stage2<<<M, 256, 0, ctx->compute_stream>>>(d_scratch_blk_val, d_scratch_blk_idx, d_argmax_out, n_blocks);
}
