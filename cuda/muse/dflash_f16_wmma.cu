#include "muse/q4_g256_common.cuh"
#include "orlm_cuda_internal.cuh"
#include "orlm_muse_cuda.h"

// ============================================================================
// Zero-SMEM-W Volta sm_70 mma.sync.m8n8k4 FP16 Weight GEMM for DFlash-2
//   - Used for conv.kernel_projection [1664, 6656] (10x/step) &
//     candidate_selector.hidden_projection [256, 6656] (1x/step).
//   - Register-direct W_f16 uint4 -> mma.sync (ZERO s_w SMEM!), double-buffered
//     sx[2][16][72] (only 4.5 KB SMEM!), pre-cast x_f16 + deterministic Split-K!
// ============================================================================

static constexpr int DF16_LD_K = 72;

template <int M_TILES, int STORE_MODE, int X_IS_F16>
__global__ void __launch_bounds__(256, 4) k_dflash_f16_mma(
    const half* __restrict__ W_f16, // [N, K] (K multiple of 64)
    const void* __restrict__ x_ptr, // [M, K] (half or float)
    float*      __restrict__ y_out, // [M, N] or [sk, M, N] when STORE_MODE == 3
    int M, int N, int K, int split_k)
{
    const int tid = threadIdx.x; // 0..255 (8 warps -> 64 rows/CTA)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int r_in8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row0_w = (blockIdx.x * 8 + warp) * 8;
    const int sk_id = blockIdx.y;
    const int n_tiles = K >> 6;
    const int t_per_split = (n_tiles + split_k - 1) / split_k;
    const int t_beg = sk_id * t_per_split;
    const int t_end = min(n_tiles, t_beg + t_per_split);
    if (t_beg >= t_end) return;

    __shared__ alignas(16) half sx[2][M_TILES * 8][DF16_LD_K];

    float acc[M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[mt][i] = 0.0f;

    const int rg = min(N - 1, row0_w + r_in8);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W_f16 + (size_t)rg * K);

    auto load_sx = [&](int buf, int tile_idx) {
        const int k_base = tile_idx << 6;
        if constexpr (X_IS_F16) {
            constexpr int TOTAL = M_TILES * 8 * 8; // 64 or 128 uint4s
            if (tid < TOTAL) {
                const int m = tid >> 3;
                const int c8 = tid & 7;
                if (m < M) {
                    *reinterpret_cast<uint4*>(&sx[buf][m][c8 << 3]) =
                        __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(x_ptr) + (size_t)m * K + k_base) + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sx[buf][m][c8 << 3]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            constexpr int TOTAL = M_TILES * 8 * 16; // 128 or 256 float4s
            if (tid < TOTAL) {
                const int m = tid >> 4;
                const int c4 = tid & 15;
                if (m < M) {
                    const float4 f = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_ptr) + (size_t)m * K + k_base) + c4);
                    const half2 h0 = __floats2half2_rn(f.x, f.y);
                    const half2 h1 = __floats2half2_rn(f.z, f.w);
                    *reinterpret_cast<uint2*>(&sx[buf][m][c4 << 2]) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                } else {
                    *reinterpret_cast<uint2*>(&sx[buf][m][c4 << 2]) = make_uint2(0u, 0u);
                }
            }
        }
    };

    load_sx(0, t_beg);
    uint4 w_lo = __ldg(w_ptr + (t_beg << 3) + qp);
    uint4 w_hi = __ldg(w_ptr + (t_beg << 3) + qp + 4);
    __syncthreads();

    int cur = 0;
    for (int t = t_beg; t < t_end; ++t) {
        const int nxt = cur ^ 1;
        uint4 nw_lo, nw_hi;
        if (t + 1 < t_end) {
            nw_lo = __ldg(w_ptr + ((t + 1) << 3) + qp);
            nw_hi = __ldg(w_ptr + ((t + 1) << 3) + qp + 4);
            load_sx(nxt, t + 1);
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(&sx[cur][mt * 8 + r_in8][qp << 3]);
            muse_mma_m8n8k4(acc[mt], x0.x, x0.y, w_lo.x, w_lo.y);
            muse_mma_m8n8k4(acc[mt], x0.z, x0.w, w_lo.z, w_lo.w);
            const uint4 x1 = *reinterpret_cast<const uint4*>(&sx[cur][mt * 8 + r_in8][(qp + 4) << 3]);
            muse_mma_m8n8k4(acc[mt], x1.x, x1.y, w_hi.x, w_hi.y);
            muse_mma_m8n8k4(acc[mt], x1.z, x1.w, w_hi.z, w_hi.w);
        }
        if (t + 1 < t_end) {
            __syncthreads();
            w_lo = nw_lo; w_hi = nw_hi;
            cur = nxt;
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
                const int m = m_base + r_out + ((i & 2) ? 2 : 0);
                const int row = row0_w + c_out + (i & 1) + ((i & 4) ? 4 : 0);
                if (m < M && row < N) {
                    float* dst = &y_out[sk_stride + (size_t)m * N + row];
                    if constexpr (STORE_MODE == 2) atomicAdd(dst, v);
                    else *dst = v;
                }
            }
        }
    }
}

__global__ void k_df16_splitk_reduce(const float* __restrict__ part, float* __restrict__ y_out, size_t total, int sk) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < total) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < sk; ++s) {
            const float4 p = __ldg(reinterpret_cast<const float4*>(part + (size_t)s * total + i));
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
        *reinterpret_cast<float4*>(y_out + i) = acc;
    } else {
        for (size_t k = i; k < total && k < i + 4; ++k) {
            float acc = 0.0f;
            for (int s = 0; s < sk; ++s) acc += __ldg(part + (size_t)s * total + k);
            y_out[k] = acc;
        }
    }
}

static inline int choose_df16_split_k(int N, int K) {
    const int n_blocks = (N + 63) / 64;
    const int n_tiles = K >> 6;
    if (n_blocks >= 160 || n_tiles < 8) return 1;
    int sk = (160 + n_blocks - 1) / n_blocks;
    if (sk > 16) sk = 16;
    if (sk > n_tiles / 4) sk = max(1, n_tiles / 4);
    while (sk > 1) {
        const int t_per = (n_tiles + sk - 1) / sk;
        if ((sk - 1) * t_per < n_tiles) break;
        --sk;
    }
    return sk;
}

extern "C" void orlm_dflash_f16_matmul_f32_scratch(
    orlm_cuda_ctx_t* ctx, const void* W_f16, const float* x_f32, float* y_f32,
    void* scratch_f16, size_t scratch_bytes, int M, int N, int K)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    cudaStream_t st = ctx->compute_stream;
    const half* W = reinterpret_cast<const half*>(W_f16);
    const int n_blocks = (N + 63) / 64;
    const int sk = choose_df16_split_k(N, K);
    dim3 grid(n_blocks, sk);

    const size_t x_bytes = ((size_t)M * K * sizeof(half) + 255) & ~(size_t)255;
    const size_t part_bytes = (sk > 1) ? ((size_t)sk * 16 * N * sizeof(float)) : 0;
    const bool has_x16 = (scratch_f16 != nullptr && scratch_bytes >= x_bytes);
    float* y_part = (has_x16 && sk > 1 && scratch_bytes >= x_bytes + part_bytes)
        ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_f16) + x_bytes)
        : nullptr;

    if (has_x16) orlm_muse_f32_to_f16(ctx, x_f32, scratch_f16, (size_t)M * K);

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int bm = min(16, M - m0);
        float* ym = y_f32 + (size_t)m0 * N;
        if (has_x16) {
            const half* xm = reinterpret_cast<const half*>(scratch_f16) + (size_t)m0 * K;
            if (sk > 1 && y_part != nullptr) {
                if (bm <= 8) k_dflash_f16_mma<1, 3, 1><<<grid, 256, 0, st>>>(W, xm, y_part, bm, N, K, sk);
                else         k_dflash_f16_mma<2, 3, 1><<<grid, 256, 0, st>>>(W, xm, y_part, bm, N, K, sk);
                const size_t total = (size_t)bm * N;
                k_df16_splitk_reduce<<<(int)((total + 1023) / 1024), 256, 0, st>>>(y_part, ym, total, sk);
            } else if (sk > 1) {
                cudaMemsetAsync(ym, 0, (size_t)bm * N * sizeof(float), st);
                if (bm <= 8) k_dflash_f16_mma<1, 2, 1><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, sk);
                else         k_dflash_f16_mma<2, 2, 1><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, sk);
            } else {
                if (bm <= 8) k_dflash_f16_mma<1, 0, 1><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, 1);
                else         k_dflash_f16_mma<2, 0, 1><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, 1);
            }
        } else {
            const float* xm = x_f32 + (size_t)m0 * K;
            if (sk > 1) {
                cudaMemsetAsync(ym, 0, (size_t)bm * N * sizeof(float), st);
                if (bm <= 8) k_dflash_f16_mma<1, 2, 0><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, sk);
                else         k_dflash_f16_mma<2, 2, 0><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, sk);
            } else {
                if (bm <= 8) k_dflash_f16_mma<1, 0, 0><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, 1);
                else         k_dflash_f16_mma<2, 0, 0><<<grid, 256, 0, st>>>(W, xm, ym, bm, N, K, 1);
            }
        }
    }
}

extern "C" void orlm_dflash_f16_matmul_f32(
    orlm_cuda_ctx_t* ctx, const void* W_f16, const float* x_f32, float* y_f32, int M, int N, int K)
{
    orlm_dflash_f16_matmul_f32_scratch(ctx, W_f16, x_f32, y_f32, nullptr, 0, M, N, K);
}
