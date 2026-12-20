#include "muse/q4_g256_common.cuh"
#include "orlm_cuda_internal.cuh"
#include "orlm_muse_cuda.h"
#include <stdio.h>

// ============================================================================
// Zero-SMEM-W Register-Direct Volta sm_70 Tensor Core (mma.sync.m8n8k4)
// fractional_q4 (group_size = 256) GEMM (M=1..16, chunked for M>16)
//   - Unified NW=16 (BN=128, 512t, 2 CTAs/SM = 100% Volta occupancy):
//       * M<=8:  DBUF=1 (63 regs, 8.4 KB SMEM -> 642 GB/s gate_up, 553 GB/s down!)
//       * M>8:   DBUF=0 (51 regs, 8.4 KB SMEM -> 567 GB/s gate_up, 522 GB/s down!)
//   - Zero-tail-wave Split-K: sk = floor(160 / n_blocks) keeps total CTAs <= 160
//     (1 exact wave on 80 V100 SMs!) with deterministic vectorized f32 reduction.
//   - Accepts pre-cast x_f16 directly from fused rmsnorm/swiglu/attn_gate!
// ============================================================================

template <int M_TILES, int N_WARPS, int MIN_CTAS, int STORE_MODE, int X_IS_F16, int DBUF>
__global__ void __launch_bounds__(N_WARPS * 32, MIN_CTAS) k_q4_g256_mma(
    const uint8_t* __restrict__ W_packed,
    const half2*   __restrict__ W_so,
    const void*    __restrict__ x_ptr,
    float*         __restrict__ y_out, // [M, N] or [split_k, M, N] when STORE_MODE == 3
    int M, int N, int K, int split_k)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int r_in8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row0_w = (blockIdx.x * N_WARPS + warp) * 8;
    const int sk_id = blockIdx.y;
    const int half_k = K >> 1;
    const int n_grp = K >> 8;

    const int g_per_split = (n_grp + split_k - 1) / split_k;
    const int g_beg = sk_id * g_per_split;
    const int g_end = min(n_grp, g_beg + g_per_split);
    if (g_beg >= g_end) return;

    __shared__ alignas(16) half sx[DBUF ? 2 : 1][M_TILES * 8][264];

    float acc[M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[mt][i] = 0.0f;

    const int rg = min(N - 1, row0_w + r_in8);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W_packed + (size_t)rg * half_k);
    const half2* so_ptr = W_so + (size_t)rg * n_grp;

    if constexpr (DBUF) {
        if constexpr (X_IS_F16) {
            muse_load_x_256_f16<M_TILES, N_WARPS>(reinterpret_cast<const half*>(x_ptr), sx[0], M, K, g_beg << 8, tid);
        } else {
            muse_load_x_256_f32_to_f16<M_TILES, N_WARPS>(reinterpret_cast<const float*>(x_ptr), sx[0], M, K, g_beg << 8, tid);
        }
        uint4 w_lo = __ldg(w_ptr + (g_beg << 3) + qp);
        uint4 w_hi = __ldg(w_ptr + (g_beg << 3) + qp + 4);
        half2 so_v = __ldg(so_ptr + g_beg);
        __syncthreads();

        int cur = 0;
        for (int g = g_beg; g < g_end; ++g) {
            const int nxt = cur ^ 1;
            uint4 nw_lo, nw_hi;
            half2 nso_v;
            if (g + 1 < g_end) {
                nw_lo = __ldg(w_ptr + ((g + 1) << 3) + qp);
                nw_hi = __ldg(w_ptr + ((g + 1) << 3) + qp + 4);
                nso_v = __ldg(so_ptr + (g + 1));
                if constexpr (X_IS_F16) {
                    muse_load_x_256_f16<M_TILES, N_WARPS>(reinterpret_cast<const half*>(x_ptr), sx[nxt], M, K, (g + 1) << 8, tid);
                } else {
                    muse_load_x_256_f32_to_f16<M_TILES, N_WARPS>(reinterpret_cast<const float*>(x_ptr), sx[nxt], M, K, (g + 1) << 8, tid);
                }
            }
            muse_mma_q4_group_step<M_TILES>(w_lo, w_hi, so_v, sx[cur], r_in8, qp, acc);
            if (g + 1 < g_end) {
                __syncthreads();
                w_lo = nw_lo; w_hi = nw_hi; so_v = nso_v;
                cur = nxt;
            }
        }
    } else {
        for (int g = g_beg; g < g_end; ++g) {
            if constexpr (X_IS_F16) {
                muse_load_x_256_f16<M_TILES, N_WARPS>(reinterpret_cast<const half*>(x_ptr), sx[0], M, K, g << 8, tid);
            } else {
                muse_load_x_256_f32_to_f16<M_TILES, N_WARPS>(reinterpret_cast<const float*>(x_ptr), sx[0], M, K, g << 8, tid);
            }
            const uint4 w_lo = __ldg(w_ptr + (g << 3) + qp);
            const uint4 w_hi = __ldg(w_ptr + (g << 3) + qp + 4);
            const half2 so_v = __ldg(so_ptr + g);
            __syncthreads();
            muse_mma_q4_group_step<M_TILES>(w_lo, w_hi, so_v, sx[0], r_in8, qp, acc);
            if (g + 1 < g_end) __syncthreads();
        }
    }

    const int r_out = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_out = (lane & 2);
    const size_t sk_stride = (STORE_MODE == 3) ? ((size_t)sk_id * (size_t)M * (size_t)N) : 0;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_base = mt * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[mt][i];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            if (qp == 0) {
                const int dm = (i & 2) ? 2 : 0;
                const int dn = (i & 1) + ((i & 4) ? 4 : 0);
                const int m = m_base + r_out + dm;
                const int row = row0_w + c_out + dn;
                if (m < M && row < N) {
                    float* dst = &y_out[sk_stride + (size_t)m * N + row];
                    if constexpr (STORE_MODE == 2) atomicAdd(dst, v);
                    else if constexpr (STORE_MODE == 1) *dst += v;
                    else *dst = v;
                }
            }
        }
    }
}

template <int ADD>
__global__ void k_muse_splitk_reduce_f32(
    const float* __restrict__ part,
    float*       __restrict__ y_out,
    size_t total, int sk)
{
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < total) {
        float4 acc = ADD ? *reinterpret_cast<const float4*>(y_out + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < sk; ++s) {
            const float4 p = __ldg(reinterpret_cast<const float4*>(part + (size_t)s * total + i));
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
        *reinterpret_cast<float4*>(y_out + i) = acc;
    } else {
        for (size_t k = i; k < total && k < i + 4; ++k) {
            float acc = ADD ? y_out[k] : 0.0f;
            for (int s = 0; s < sk; ++s) acc += __ldg(part + (size_t)s * total + k);
            y_out[k] = acc;
        }
    }
}

template <int X_IS_F16>
static inline void launch_q4_mma_nw16(
    cudaStream_t st,
    const uint8_t* W_packed, const half2* W_so,
    const void* xm, float* ym, float* y_part,
    int bm, int N, int K, int sk, int add_residual)
{
    dim3 grid((N + 127) / 128, sk);
    if (sk > 1 && y_part != nullptr) {
        if (bm <= 8) k_q4_g256_mma<1, 16, 2, 3, X_IS_F16, 1><<<grid, 512, 0, st>>>(W_packed, W_so, xm, y_part, bm, N, K, sk);
        else         k_q4_g256_mma<2, 16, 2, 3, X_IS_F16, 0><<<grid, 512, 0, st>>>(W_packed, W_so, xm, y_part, bm, N, K, sk);
        const size_t total = (size_t)bm * N;
        const int rblocks = (int)((total + 1023) / 1024);
        if (add_residual) k_muse_splitk_reduce_f32<1><<<rblocks, 256, 0, st>>>(y_part, ym, total, sk);
        else              k_muse_splitk_reduce_f32<0><<<rblocks, 256, 0, st>>>(y_part, ym, total, sk);
    } else if (sk > 1) {
        if (!add_residual) cudaMemsetAsync(ym, 0, (size_t)bm * N * sizeof(float), st);
        if (bm <= 8) k_q4_g256_mma<1, 16, 2, 2, X_IS_F16, 1><<<grid, 512, 0, st>>>(W_packed, W_so, xm, ym, bm, N, K, sk);
        else         k_q4_g256_mma<2, 16, 2, 2, X_IS_F16, 0><<<grid, 512, 0, st>>>(W_packed, W_so, xm, ym, bm, N, K, sk);
    } else if (add_residual) {
        if (bm <= 8) k_q4_g256_mma<1, 16, 2, 1, X_IS_F16, 1><<<grid, 512, 0, st>>>(W_packed, W_so, xm, ym, bm, N, K, 1);
        else         k_q4_g256_mma<2, 16, 2, 1, X_IS_F16, 0><<<grid, 512, 0, st>>>(W_packed, W_so, xm, ym, bm, N, K, 1);
    } else {
        if (bm <= 8) k_q4_g256_mma<1, 16, 2, 0, X_IS_F16, 1><<<grid, 512, 0, st>>>(W_packed, W_so, xm, ym, bm, N, K, 1);
        else         k_q4_g256_mma<2, 16, 2, 0, X_IS_F16, 0><<<grid, 512, 0, st>>>(W_packed, W_so, xm, ym, bm, N, K, 1);
    }
}

// Floor division against 160 CTAs (1 exact full wave on 80 V100 SMs): ZERO partial tail wave!
static inline int choose_split_k_wave1(int n_blocks, int n_grp) {
    if (n_blocks >= 160 || n_grp < 8) return 1;
    int sk = 160 / n_blocks;
    if (sk < 1) sk = 1;
    if (sk > 6) sk = 6;
    if (sk > n_grp / 4) sk = max(1, n_grp / 4);
    while (sk > 1) {
        const int g_per = (n_grp + sk - 1) / sk;
        if ((sk - 1) * g_per < n_grp) break;
        --sk;
    }
    return sk;
}

extern "C" void orlm_muse_q4_g256_mma_f16x(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    void* x_f16_and_scratch, // x_f16 occupies [0 .. aligned(M*K*2)); Split-K partials placed right after!
    size_t scratch_bytes,
    float* y_f32,
    int M, int N, int K,
    int add_residual)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    cudaStream_t st = ctx->compute_stream;
    const half2* W_so = reinterpret_cast<const half2*>(W_so_f16x2);
    const int n_grp = K >> 8;
    const int n_blocks = (N + 127) / 128;
    const int sk = choose_split_k_wave1(n_blocks, n_grp);

    const size_t x_bytes = ((size_t)M * K * sizeof(half) + 255) & ~(size_t)255;
    const size_t part_bytes = (sk > 1) ? ((size_t)sk * 16 * N * sizeof(float)) : 0;
    float* y_part = (sk > 1 && scratch_bytes >= x_bytes + part_bytes)
        ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(x_f16_and_scratch) + x_bytes)
        : nullptr;

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int bm = min(16, M - m0);
        const half* xm16 = reinterpret_cast<const half*>(x_f16_and_scratch) + (size_t)m0 * K;
        float* ym = y_f32 + (size_t)m0 * N;
        launch_q4_mma_nw16<1>(st, W_packed, W_so, xm16, ym, y_part, bm, N, K, sk, add_residual);
    }
}

extern "C" void orlm_muse_q4_g256_wmma_scratch(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    void* scratch_f16,
    size_t scratch_bytes,
    int M, int N, int K,
    int add_residual)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const size_t x_bytes = ((size_t)M * K * sizeof(half) + 255) & ~(size_t)255;
    if (scratch_f16 != nullptr && scratch_bytes >= x_bytes) {
        orlm_muse_f32_to_f16(ctx, x_f32, scratch_f16, (size_t)M * K);
        orlm_muse_q4_g256_mma_f16x(ctx, W_packed, W_so_f16x2, scratch_f16, scratch_bytes, y_f32, M, N, K, add_residual);
        return;
    }

    cudaStream_t st = ctx->compute_stream;
    const half2* W_so = reinterpret_cast<const half2*>(W_so_f16x2);
    const int n_grp = K >> 8;
    const int sk = choose_split_k_wave1((N + 127) / 128, n_grp);
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int bm = min(16, M - m0);
        launch_q4_mma_nw16<0>(st, W_packed, W_so, x_f32 + (size_t)m0 * K, y_f32 + (size_t)m0 * N, nullptr, bm, N, K, sk, add_residual);
    }
}

extern "C" void orlm_muse_q4_g256_wmma(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_residual)
{
    orlm_muse_q4_g256_wmma_scratch(ctx, W_packed, W_so_f16x2, x_f32, y_f32, nullptr, 0, M, N, K, add_residual);
}
