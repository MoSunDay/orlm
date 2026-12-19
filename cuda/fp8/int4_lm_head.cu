#include "fp8/fp8_common.cuh"
#include "orlm_tp_cuda.h"
#include <float.h>
#include <stdio.h>

// ============================================================================
// Ultra-Fast Zero-LUT INT4 Group-32 LM-Head + Fused Argmax (M=1, ANY K%512==0!)
// Used ONLY for speculative MTP drafting — Target Trunk always uses full FP8/BF16!
// ============================================================================

static __device__ __forceinline__ void q4h_unpack8(uint32_t w, half2 out[4]) {
    const uint32_t lo = w & 0x0F0F0F0Fu;
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    const half2 c1032 = __float2half2_rn(1032.0f);
    const uint32_t u0 = (__byte_perm(lo, hi, 0x0400u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u1 = (__byte_perm(lo, hi, 0x0501u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u2 = (__byte_perm(lo, hi, 0x0602u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u3 = (__byte_perm(lo, hi, 0x0703u) & 0x00FF00FFu) | 0x64006400u;
    out[0] = __hsub2(*reinterpret_cast<const half2*>(&u0), c1032);
    out[1] = __hsub2(*reinterpret_cast<const half2*>(&u1), c1032);
    out[2] = __hsub2(*reinterpret_cast<const half2*>(&u2), c1032);
    out[3] = __hsub2(*reinterpret_cast<const half2*>(&u3), c1032);
}

template <int R>
__global__ void k_int4_g32_lm_head_argmax(
    const uint8_t* __restrict__ W_q4,   // [N, K/2] (2 nibbles/byte, q+8)
    const half*    __restrict__ S_f16,  // [N, K/32]
    const float*   __restrict__ x_f32,  // [K]
    float*         __restrict__ blk_val,
    int32_t*       __restrict__ blk_idx,
    int N, int K)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int half_k = K >> 1, n_grp = K >> 5;

    // Conflict-free transposed s_x[4][32] uint4 = 2 KB (1024 elements per K tile)
    __shared__ alignas(16) uint4 s_x[4][32];

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int tile_k = min(1024, K - k0);
        const int n_u4 = tile_k >> 3;
        if (tid < n_u4) {
            const float4* xp = reinterpret_cast<const float4*>(x_f32 + k0);
            const float4 f0 = __ldg(xp + tid * 2 + 0);
            const float4 f1 = __ldg(xp + tid * 2 + 1);
            const half2 h0 = __floats2half2_rn(f0.x, f0.y);
            const half2 h1 = __floats2half2_rn(f0.z, f0.w);
            const half2 h2 = __floats2half2_rn(f1.x, f1.y);
            const half2 h3 = __floats2half2_rn(f1.z, f1.w);
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            u.z = *reinterpret_cast<const uint32_t*>(&h2);
            u.w = *reinterpret_cast<const uint32_t*>(&h3);
            s_x[tid & 3][tid >> 2] = u;
        }
        __syncthreads();

        const int g = (k0 >> 5) + lane;
        if (row0 < N && g < n_grp) {
            const uint4 x0 = s_x[0][lane], x1 = s_x[1][lane], x2 = s_x[2][lane], x3 = s_x[3][lane];
            const uint4 xv[4] = { x0, x1, x2, x3 };
            uint4 wr[R];
            float sc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                wr[r] = __ldg(reinterpret_cast<const uint4*>(W_q4 + (size_t)rr * half_k) + g);
                sc[r] = __half2float(__ldg(S_f16 + (size_t)rr * n_grp + g));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                half2 da = __float2half2_rn(0.0f);
                const uint32_t ws[4] = { wr[r].x, wr[r].y, wr[r].z, wr[r].w };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    half2 wh[4];
                    q4h_unpack8(ws[c], wh);
                    da = __hfma2(wh[0], *reinterpret_cast<const half2*>(&xv[c].x), da);
                    da = __hfma2(wh[1], *reinterpret_cast<const half2*>(&xv[c].y), da);
                    da = __hfma2(wh[2], *reinterpret_cast<const half2*>(&xv[c].z), da);
                    da = __hfma2(wh[3], *reinterpret_cast<const half2*>(&xv[c].w), da);
                }
                const float2 f = __half22float2(da);
                acc[r] += (f.x + f.y) * sc[r];
            }
        }
        if (k0 + 1024 < K) __syncthreads();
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
    if ((K & 31) != 0 || N <= 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    const int nb = (N + 31) / 32; // 4 warps * R=8 = 32 rows/CTA (7760 CTAs for N=248320!)
    float* blk_val = scratch_f32;
    int32_t* blk_idx = (int32_t*)(scratch_f32 + 32768);
    k_int4_g32_lm_head_argmax<8><<<nb, dim3(32, 4), 0, s>>>(W_q4, (const half*)S_f16, x_f32, blk_val, blk_idx, N, K);
    k_argmax_pairs_final<<<1, 256, 0, s>>>(blk_val, blk_idx, argmax_out_dev, nb);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_argmax_pairs_partial(
    const float* __restrict__ bv,
    const int32_t* __restrict__ bi,
    orlm_vocab_probe_partial_t* __restrict__ out_p,
    int n, int32_t vocab_offset)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float best_v = -FLT_MAX;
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
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            out_p[0] = { v, vocab_offset + idx, -FLT_MAX, -FLT_MAX, v, 1.0f, 0.0f, 0 };
        }
    }
}

extern "C" int orlm_int4_g32_lm_head_partial(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_q4,
    const void* S_f16,
    const float* x_f32,
    float* scratch_f32,
    orlm_vocab_probe_partial_t* out_partial_dev,
    int N, int K, int32_t vocab_offset)
{
    if ((K & 31) != 0 || N <= 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    const int nb = (N + 31) / 32;
    float* blk_val = scratch_f32;
    int32_t* blk_idx = (int32_t*)(scratch_f32 + 32768);
    k_int4_g32_lm_head_argmax<8><<<nb, dim3(32, 4), 0, s>>>(W_q4, (const half*)S_f16, x_f32, blk_val, blk_idx, N, K);
    k_argmax_pairs_partial<<<1, 256, 0, s>>>(blk_val, blk_idx, out_partial_dev, nb, vocab_offset);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
