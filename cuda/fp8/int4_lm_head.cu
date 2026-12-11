#include "fp8/fp8_common.cuh"
#include <stdio.h>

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
