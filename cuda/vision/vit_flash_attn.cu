// cuda/vision/vit_flash_attn.cu
// Volta sm_70 O(N)-VRAM Online-Softmax WMMA Tensor Core FlashAttention for ViT.
// Supports arbitrary bidirectional sequence length (1080p N=8,160; 4K N=32,640)
// with ZERO N*N workspace allocation (< 48 KiB static SMEM/block, 2 blocks/SM on V100).

#include "../orlm_vision_cuda.h"
#include "../orlm_cuda_internal.cuh"
#include "vision_common.cuh"
#include <mma.h>

using namespace nvcuda;

static constexpr int FA_BM = 64;
static constexpr int FA_BN = 32;
static constexpr int FA_D_PAD = 80; // >= 72, multiple of 16 (5 WMMA tiles)

// Fast Volta WMMA path for head_dim <= 80 (Qwen3.8 / Qwen4 ViT uses head_dim = 72).
// Block: 128 threads (4 warps), each warp owns 16 query rows.
// Grid: (ceil(N / 64), num_heads).
// Static SMEM: 48,896 bytes (<= 48 KiB; 2 concurrent blocks/SM on Volta 96 KiB SMEM).
__global__ void k_vision_flash_attn_wmma(
    const __half* __restrict__ d_qkv,
    __half* __restrict__ d_out,
    int N, int num_heads, int head_dim,
    float scale)
{
    const int q_block = blockIdx.x;
    const int head = blockIdx.y;
    const int row_start = q_block * FA_BM;
    if (row_start >= N) return;

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int warp_row = warp * 16;

    __shared__ __align__(16) __half s_Q[FA_BM][FA_D_PAD];
    __shared__ __align__(16) __half s_KV[FA_BN][FA_D_PAD];
    __shared__ __align__(16) float  s_S[FA_BM][FA_BN];
    __shared__ __align__(16) __half s_P[FA_BM][FA_BN];
    __shared__ __align__(16) float  s_O[FA_BM][FA_D_PAD];
    __shared__ float s_m[FA_BM];
    __shared__ float s_l[FA_BM];
    __shared__ float s_alpha[FA_BM];

    const __half zero_h = __float2half_rn(0.0f);
    const size_t qkv_stride = (size_t)3 * num_heads * head_dim;
    const size_t q_head_off = (size_t)head * head_dim;
    const size_t k_head_off = (size_t)(num_heads + head) * head_dim;
    const size_t v_head_off = (size_t)(2 * num_heads + head) * head_dim;

    // 1. Load Q tile [FA_BM, head_dim] into s_Q (pad columns [head_dim..FA_D_PAD) with 0)
    for (int idx = tid; idx < FA_BM * FA_D_PAD; idx += blockDim.x) {
        const int r = idx / FA_D_PAD;
        const int c = idx - r * FA_D_PAD;
        const int gr = row_start + r;
        s_Q[r][c] = (gr < N && c < head_dim)
            ? d_qkv[(size_t)gr * qkv_stride + q_head_off + c]
            : zero_h;
        s_O[r][c] = 0.0f;
    }
    if (tid < FA_BM) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    // 2. Stream over K/V tiles of size FA_BN = 32 (O(N) HBM, zero N*N buffer!)
    for (int j = 0; j < N; j += FA_BN) {
        const int valid_cols = (j + FA_BN <= N) ? FA_BN : (N - j);

        // 2a. Load K tile into s_KV[FA_BN][FA_D_PAD]
        for (int idx = tid; idx < FA_BN * FA_D_PAD; idx += blockDim.x) {
            const int r = idx / FA_D_PAD;
            const int c = idx - r * FA_D_PAD;
            const int gj = j + r;
            s_KV[r][c] = (gj < N && c < head_dim)
                ? d_qkv[(size_t)gj * qkv_stride + k_head_off + c]
                : zero_h;
        }
        __syncthreads();

        // 2b. WMMA S[16, 32] = Q[16, 80] @ K[32, 80]^T (per warp)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 5; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_q;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_k;
                wmma::load_matrix_sync(frag_q, &s_Q[warp_row][kt * 16], FA_D_PAD);
                wmma::load_matrix_sync(frag_k, &s_KV[nt * 16][kt * 16], FA_D_PAD);
                wmma::mma_sync(acc_s, frag_q, frag_k, acc_s);
            }
            wmma::store_matrix_sync(&s_S[warp_row][nt * 16], acc_s, FA_BN, wmma::mem_row_major);
        }
        __syncthreads();

        // 2c. Online softmax update (threads 0..63 handle rows 0..63)
        if (tid < FA_BM) {
            const int r = tid;
            float row_max = -1e30f;
            for (int c = 0; c < valid_cols; ++c) {
                const float v = s_S[r][c] * scale;
                if (v > row_max) row_max = v;
            }
            const float m_old = s_m[r];
            const float m_new = (row_max > m_old) ? row_max : m_old;
            const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;

            float row_sum = 0.0f;
            for (int c = 0; c < valid_cols; ++c) {
                const float p = expf(s_S[r][c] * scale - m_new);
                s_P[r][c] = __float2half_rn(p);
                row_sum += p;
            }
            for (int c = valid_cols; c < FA_BN; ++c) {
                s_P[r][c] = zero_h;
            }
            s_m[r] = m_new;
            s_l[r] = s_l[r] * alpha + row_sum;
            s_alpha[r] = alpha;
        }
        __syncthreads();

        // 2d. Rescale s_O by alpha AND load V tile into s_KV[FA_BN][FA_D_PAD]
        for (int idx = tid; idx < FA_BM * FA_D_PAD; idx += blockDim.x) {
            const int r = idx / FA_D_PAD;
            const int c = idx - r * FA_D_PAD;
            s_O[r][c] *= s_alpha[r];
        }
        for (int idx = tid; idx < FA_BN * FA_D_PAD; idx += blockDim.x) {
            const int r = idx / FA_D_PAD;
            const int c = idx - r * FA_D_PAD;
            const int gj = j + r;
            s_KV[r][c] = (gj < N && c < head_dim)
                ? d_qkv[(size_t)gj * qkv_stride + v_head_off + c]
                : zero_h;
        }
        __syncthreads();

        // 2e. WMMA O[16, 80] += P[16, 32] @ V[32, 80] (per warp)
        #pragma unroll
        for (int dt = 0; dt < 5; ++dt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
            wmma::load_matrix_sync(acc_o, &s_O[warp_row][dt * 16], FA_D_PAD, wmma::mem_row_major);
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_p;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_v;
                wmma::load_matrix_sync(frag_p, &s_P[warp_row][kt * 16], FA_BN);
                wmma::load_matrix_sync(frag_v, &s_KV[kt * 16][dt * 16], FA_D_PAD);
                wmma::mma_sync(acc_o, frag_p, frag_v, acc_o);
            }
            wmma::store_matrix_sync(&s_O[warp_row][dt * 16], acc_o, FA_D_PAD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // 3. Final normalization & writeback to d_out[N, num_heads, head_dim]
    const size_t out_stride = (size_t)num_heads * head_dim;
    for (int idx = tid; idx < FA_BM * head_dim; idx += blockDim.x) {
        const int r = idx / head_dim;
        const int c = idx - r * head_dim;
        const int gr = row_start + r;
        if (gr < N) {
            const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
            d_out[(size_t)gr * out_stride + q_head_off + c] = __float2half_rn(s_O[r][c] * inv_l);
        }
    }
}

// Generic scalar fallback for arbitrary head_dim > 80 (still O(N) VRAM online softmax).
__global__ void k_vision_flash_attn_scalar(
    const __half* __restrict__ d_qkv,
    __half* __restrict__ d_out,
    int N, int num_heads, int head_dim,
    float scale)
{
    const int q_idx = blockIdx.x;
    const int head = blockIdx.y;
    if (q_idx >= N) return;
    const int d = threadIdx.x;

    const size_t qkv_stride = (size_t)3 * num_heads * head_dim;
    const size_t q_off = (size_t)head * head_dim;
    const size_t k_off = (size_t)(num_heads + head) * head_dim;
    const size_t v_off = (size_t)(2 * num_heads + head) * head_dim;

    const float qv = (d < head_dim) ? __half2float(d_qkv[(size_t)q_idx * qkv_stride + q_off + d]) : 0.0f;
    float acc = 0.0f;
    float m_cur = -1e30f;
    float l_cur = 0.0f;

    __shared__ float s_warps[8];
    const int warp = d >> 5;
    const int lane = d & 31;
    const int n_warps = blockDim.x >> 5;

    for (int j = 0; j < N; ++j) {
        const float kv = (d < head_dim) ? __half2float(d_qkv[(size_t)j * qkv_stride + k_off + d]) : 0.0f;
        float dot = vision_warp_sum(qv * kv);
        if (lane == 0) s_warps[warp] = dot;
        __syncthreads();

        __shared__ float s_score;
        if (warp == 0) {
            float v = (lane < n_warps) ? s_warps[lane] : 0.0f;
            v = vision_warp_sum(v);
            if (lane == 0) s_score = v * scale;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = (score > m_cur) ? score : m_cur;
        const float alpha = (m_cur > -1e20f) ? expf(m_cur - m_new) : 0.0f;
        const float p = expf(score - m_new);
        const float vv = (d < head_dim) ? __half2float(d_qkv[(size_t)j * qkv_stride + v_off + d]) : 0.0f;
        acc = acc * alpha + p * vv;
        l_cur = l_cur * alpha + p;
        m_cur = m_new;
    }

    if (d < head_dim) {
        const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        d_out[(size_t)q_idx * (size_t)num_heads * head_dim + q_off + d] = __float2half_rn(acc * inv_l);
    }
}

extern "C" int orlm_cuda_vision_flash_attn_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_qkv,
    uint16_t* d_out,
    int N, int num_heads, int head_dim,
    float scale)
{
    if (!ctx || !d_qkv || !d_out || N <= 0 || num_heads <= 0 || head_dim <= 0) {
        return -1;
    }
    const __half* qkv_h = reinterpret_cast<const __half*>(d_qkv);
    __half* out_h = reinterpret_cast<__half*>(d_out);

    if (head_dim <= FA_D_PAD) {
        // Request max shared memory carveout so Volta V100 (96 KiB SMEM) runs 2 blocks/SM.
        static bool carveout_set = false;
        if (!carveout_set) {
            cudaFuncSetAttribute(
                k_vision_flash_attn_wmma,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            carveout_set = true;
        }
        dim3 grid((N + FA_BM - 1) / FA_BM, num_heads);
        k_vision_flash_attn_wmma<<<grid, 128, 0, ctx->compute_stream>>>(
            qkv_h, out_h, N, num_heads, head_dim, scale);
    } else {
        int threads = 128;
        if (head_dim > 128) threads = 256;
        dim3 grid(N, num_heads);
        k_vision_flash_attn_scalar<<<grid, threads, 0, ctx->compute_stream>>>(
            qkv_h, out_h, N, num_heads, head_dim, scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
