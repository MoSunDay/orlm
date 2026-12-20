#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// Common device helpers for Muse Glimmer 1.5 fractional_q4 (group_size = 256)
//   Layout:
//     W_packed: [N, K/2] uint8, low nibble = even col, high nibble = odd col
//     W_so:     [N, K/256] half2 = {weight_scale, weight_offset}
//   Exact dequant: w = (q + offset) * scale = ((q - 8) + (offset + 8)) * scale
// ============================================================================

static __device__ __forceinline__ void q4x8_to_half2x4_centered(uint32_t w, half2 out[4]) {
    const uint32_t lo = w & 0x0F0F0F0Fu;
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t c_u = 0x64086408u;
    const half2 c1032 = *reinterpret_cast<const half2*>(&c_u);
    const uint32_t u0 = (__byte_perm(lo, hi, 0x0400u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u1 = (__byte_perm(lo, hi, 0x0501u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u2 = (__byte_perm(lo, hi, 0x0602u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u3 = (__byte_perm(lo, hi, 0x0703u) & 0x00FF00FFu) | 0x64006400u;
    out[0] = __hsub2(*reinterpret_cast<const half2*>(&u0), c1032);
    out[1] = __hsub2(*reinterpret_cast<const half2*>(&u1), c1032);
    out[2] = __hsub2(*reinterpret_cast<const half2*>(&u2), c1032);
    out[3] = __hsub2(*reinterpret_cast<const half2*>(&u3), c1032);
}

// Native Volta sm_70 Tensor Core MMA: register-direct 8x8x4 FP16 -> FP32 (ZERO SMEM for W!)
static __device__ __forceinline__ void muse_mma_m8n8k4(
    float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
}

// Load [M, 256] FP32 activations directly into padded FP16 SMEM sx[M_TILES*8][264]
template <int M_TILES, int N_WARPS>
static __device__ __forceinline__ void muse_load_x_256_f32_to_f16(
    const float* __restrict__ x_f32,
    half (*sx)[264],
    int M, int K, int k_base, int tid)
{
    constexpr int N_THREADS = N_WARPS * 32;
    const int total = M_TILES * 8 * 64;
    for (int idx = tid; idx < total; idx += N_THREADS) {
        const int m = idx >> 6;
        const int c4 = idx & 63;
        if (m < M) {
            const float4 f = __ldg(reinterpret_cast<const float4*>(x_f32 + (size_t)m * K + k_base) + c4);
            const half2 h0 = __floats2half2_rn(f.x, f.y);
            const half2 h1 = __floats2half2_rn(f.z, f.w);
            *reinterpret_cast<uint2*>(&sx[m][c4 << 2]) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        } else {
            *reinterpret_cast<uint2*>(&sx[m][c4 << 2]) = make_uint2(0u, 0u);
        }
    }
}

// Ultra-fast pre-cast FP16 load: 1 uint4 (8 halfs = 16B) per thread for NW=16, M_TILES=2!
template <int M_TILES, int N_WARPS>
static __device__ __forceinline__ void muse_load_x_256_f16(
    const half* __restrict__ x_f16,
    half (*sx)[264],
    int M, int K, int k_base, int tid)
{
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int TOTAL = M_TILES * 8 * 32;
#pragma unroll
    for (int idx = tid; idx < TOTAL; idx += N_THREADS) {
        const int m = idx >> 5;
        const int c8 = idx & 31;
        if (m < M) {
            *reinterpret_cast<uint4*>(&sx[m][c8 << 3]) =
                __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)m * K + k_base) + c8);
        } else {
            *reinterpret_cast<uint4*>(&sx[m][c8 << 3]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// One group (256 weights) register-direct Q4-G256 -> mma_m8n8k4 step for 8 rows per warp
template <int M_TILES>
static __device__ __forceinline__ void muse_mma_q4_group_step(
    uint4 w_lo, uint4 w_hi, half2 so_v,
    const half (*sx)[264], int r_in8, int qp,
    float acc[M_TILES][8])
{
    const float s = __low2float(so_v);
    const half2 sc2 = __float2half2_rn(s);
    const half2 b2  = __float2half2_rn(s * (__high2float(so_v) + 8.0f));

#pragma unroll
    for (int h_idx = 0; h_idx < 2; ++h_idx) {
        const int k_sub = (qp + h_idx * 4) << 5;
        const uint4 wv = (h_idx == 0) ? w_lo : w_hi;
        const uint32_t ws[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int k_off = k_sub + (c << 3);
            half2 bh[4];
            q4x8_to_half2x4_centered(ws[c], bh);
            bh[0] = __hfma2(bh[0], sc2, b2);
            bh[1] = __hfma2(bh[1], sc2, b2);
            bh[2] = __hfma2(bh[2], sc2, b2);
            bh[3] = __hfma2(bh[3], sc2, b2);
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&bh[0]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&bh[1]);
            const uint32_t b2u = *reinterpret_cast<const uint32_t*>(&bh[2]);
            const uint32_t b3u = *reinterpret_cast<const uint32_t*>(&bh[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&sx[mt * 8 + r_in8][k_off]);
                muse_mma_m8n8k4(acc[mt], xv.x, xv.y, b0, b1);
                muse_mma_m8n8k4(acc[mt], xv.z, xv.w, b2u, b3u);
            }
        }
    }
}

static __device__ __forceinline__ float muse_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float muse_halfwarp_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float muse_sub8_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
    return v;
}

static __device__ __forceinline__ float muse_block_sum(float v, float* s_buf) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    v = muse_warp_sum(v);
    if (lane == 0) s_buf[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < n_warps) ? s_buf[lane] : 0.0f;
        out = muse_warp_sum(out);
        if (lane == 0) s_buf[0] = out;
    }
    __syncthreads();
    return s_buf[0];
}
