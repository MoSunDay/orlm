#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <stdio.h>

// ============================================================================
// Multi-row (M = 1..4) Volta dp4a Quantized GEMV
// Loads and unpacks quantized weights ONCE per superblock, then computes
// M dot products simultaneously against Q8_1 activations!
// Supports ALL 8 GGUF quant types in Qwen3.8-27B + F32!
// ============================================================================

template <int M>
__device__ __forceinline__ void dot_q8_0_multi(
    const block_q8_0* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    // Each lane handles 1 block_q8_0 (32 elements = 8 int32s) at a time!
    for (int ib = lane; ib < nb; ib += 32) {
        const block_q8_0* w = row_w + ib;
        const float dw = __half2float(w->d);
        int v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = orlm_get_int_b2(w->qs, j);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x = x_base + m * nb_x_stride + ib;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sumi = orlm_dp4a(v[j], orlm_get_int_b4(x->qs, j), sumi);
            }
            acc[m] += dw * __low2float(x->ds) * (float)sumi;
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_iq4_nl_multi(
    const block_iq4_nl* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    for (int ib = lane; ib < nb; ib += 32) {
        const block_iq4_nl* w = row_w + ib;
        const float dw = __half2float(w->d);
        int2 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = orlm_iq4nl_lookup(orlm_get_int_b2(w->qs, j));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x = x_base + m * nb_x_stride + ib;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = orlm_dp4a(v[j].x, orlm_get_int_b4(x->qs, j + 0), sumi);
                sumi = orlm_dp4a(v[j].y, orlm_get_int_b4(x->qs, j + 4), sumi);
            }
            acc[m] += dw * __low2float(x->ds) * (float)sumi;
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_q4_K_multi(
    const block_q4_K* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    // 16 lanes per superblock (2 superblocks per warp iteration -> 100% coalesced!)
    // Lane maps: sb_off = lane / 16 (0..1), sub = lane & 15 -> handles 16 bytes of qs = 32 elems (16 low + 16 high)
    // Even simpler & super fast: 8 lanes per superblock (4 superblocks per warp iteration):
    //   each lane handles 1 chunk of 32 bytes? Actually 16 lanes/superblock => 2 chunks of 8 elements each (low & high nibble)!
    //   Wait: in block_q4_K: 4 groups of 64 elems (32 bytes of qs each).
    //   Let sub = lane & 15 (0..15): group = sub >> 2 (0..3), k_off = sub & 3 (0..3 -> 4 bytes = 4 low + 4 high = 8 elems -> 2x dp4a!)
    //   Let's check: 4 groups * 4 k_off = 16 lanes/superblock! 2 superblocks per warp iteration!
    const int sb_in_warp = lane >> 4; // 0 or 1
    const int sub = lane & 15;        // 0..15
    const int grp = sub >> 2;         // 0..3 (each grp covers 64 elems: 32 low + 32 high)
    const int koff = sub & 3;         // 0..3 (each koff is 8 bytes = 2 int32s -> 8 low + 8 high elems!)
    // Wait: 32 bytes / 4 = 8 bytes (2 int32s)! That covers 8 low elems (1/4 of 32) and 8 high elems (1/4 of 32)!

    for (int ib = sb_in_warp; ib < nb; ib += 2) {
        const block_q4_K* w = row_w + ib;
        const float dall = __low2float(w->dm);
        const float dmin = __high2float(w->dm);

        uint8_t sc0, m0, sc1, m1;
        orlm_get_scale_min_k4(2 * grp + 0, w->scales, sc0, m0);
        orlm_get_scale_min_k4(2 * grp + 1, w->scales, sc1, m1);

        const int q0 = orlm_get_int_b4(w->qs + 32 * grp, 2 * koff + 0);
        const int q1 = orlm_get_int_b4(w->qs + 32 * grp, 2 * koff + 1);

        const int vl0 = q0 & 0x0F0F0F0F;
        const int vl1 = q1 & 0x0F0F0F0F;
        const int vh0 = (q0 >> 4) & 0x0F0F0F0F;
        const int vh1 = (q1 >> 4) & 0x0F0F0F0F;

        const float d0_f = dall * (float)sc0;
        const float m0_f = dmin * (float)m0;
        const float d1_f = dall * (float)sc1;
        const float m1_f = dmin * (float)m1;

        const int xb0 = ib * 8 + 2 * grp + 0;
        const int xb1 = ib * 8 + 2 * grp + 1;

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x0 = x_base + m * nb_x_stride + xb0;
            const block_q8_1* x1 = x_base + m * nb_x_stride + xb1;

            const int u00 = orlm_get_int_b4(x0->qs, 2 * koff + 0);
            const int u01 = orlm_get_int_b4(x0->qs, 2 * koff + 1);
            const int u10 = orlm_get_int_b4(x1->qs, 2 * koff + 0);
            const int u11 = orlm_get_int_b4(x1->qs, 2 * koff + 1);

            int dot_l = orlm_dp4a(vl0, u00, orlm_dp4a(vl1, u01, 0));
            int dot_h = orlm_dp4a(vh0, u10, orlm_dp4a(vh1, u11, 0));

            const float2 ds0 = __half22float2(x0->ds);
            const float2 ds1 = __half22float2(x1->ds);

            // ds.y = d8 * sum(all 32 qs); since 4 lanes share each 32-elem block, add 0.25 * ds.y * m_f per lane!
            acc[m] += d0_f * ds0.x * (float)dot_l - 0.25f * m0_f * ds0.y
                    + d1_f * ds1.x * (float)dot_h - 0.25f * m1_f * ds1.y;
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_q5_K_multi(
    const block_q5_K* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    const int sb_in_warp = lane >> 4; // 0 or 1
    const int sub = lane & 15;
    const int grp = sub >> 2;         // 0..3
    const int koff = sub & 3;         // 0..3 (8 bytes = 2 int32s)

    for (int ib = sb_in_warp; ib < nb; ib += 2) {
        const block_q5_K* w = row_w + ib;
        const float dall = __low2float(w->dm);
        const float dmin = __high2float(w->dm);

        uint8_t sc0, m0, sc1, m1;
        orlm_get_scale_min_k4(2 * grp + 0, w->scales, sc0, m0);
        orlm_get_scale_min_k4(2 * grp + 1, w->scales, sc1, m1);

        const int q0 = orlm_get_int_b4(w->qs + 32 * grp, 2 * koff + 0);
        const int q1 = orlm_get_int_b4(w->qs + 32 * grp, 2 * koff + 1);
        const int h0 = orlm_get_int_b4(w->qh, 2 * koff + 0) >> (2 * grp);
        const int h1 = orlm_get_int_b4(w->qh, 2 * koff + 1) >> (2 * grp);

        const int vl0 = (q0 & 0x0F0F0F0F) | ((h0 << 4) & 0x10101010);
        const int vl1 = (q1 & 0x0F0F0F0F) | ((h1 << 4) & 0x10101010);
        const int vh0 = ((q0 >> 4) & 0x0F0F0F0F) | ((h0 << 3) & 0x10101010);
        const int vh1 = ((q1 >> 4) & 0x0F0F0F0F) | ((h1 << 3) & 0x10101010);

        const float d0_f = dall * (float)sc0;
        const float m0_f = dmin * (float)m0;
        const float d1_f = dall * (float)sc1;
        const float m1_f = dmin * (float)m1;

        const int xb0 = ib * 8 + 2 * grp + 0;
        const int xb1 = ib * 8 + 2 * grp + 1;

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x0 = x_base + m * nb_x_stride + xb0;
            const block_q8_1* x1 = x_base + m * nb_x_stride + xb1;

            const int u00 = orlm_get_int_b4(x0->qs, 2 * koff + 0);
            const int u01 = orlm_get_int_b4(x0->qs, 2 * koff + 1);
            const int u10 = orlm_get_int_b4(x1->qs, 2 * koff + 0);
            const int u11 = orlm_get_int_b4(x1->qs, 2 * koff + 1);

            int dot_l = orlm_dp4a(vl0, u00, orlm_dp4a(vl1, u01, 0));
            int dot_h = orlm_dp4a(vh0, u10, orlm_dp4a(vh1, u11, 0));

            const float2 ds0 = __half22float2(x0->ds);
            const float2 ds1 = __half22float2(x1->ds);

            acc[m] += d0_f * ds0.x * (float)dot_l - 0.25f * m0_f * ds0.y
                    + d1_f * ds1.x * (float)dot_h - 0.25f * m1_f * ds1.y;
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_q6_K_multi(
    const block_q6_K* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    // 16 lanes per superblock (2 superblocks per warp iteration)
    // ip = (sub >> 3) in {0,1}; il = (sub & 7) in 0..7 -> covers 4 elems at offset il*4 in each of the 4 quadrants (0, 32, 64, 96)
    const int sb_in_warp = lane >> 4;
    const int sub = lane & 15;
    const int ip  = sub >> 3;        // 0 or 1 (which 128-elem half)
    const int q_idx = sub & 7;       // 0..7 (each is 4 bytes = 1 int32!)
    const int is = 8 * ip + (q_idx >> 2); // scale base (each scale covers 16 elems -> q_idx 0..3 vs 4..7!)

    for (int ib = sb_in_warp; ib < nb; ib += 2) {
        const block_q6_K* w = row_w + ib;
        const float d = __half2float(w->d);

        const int ql0 = orlm_get_int_b2(w->ql + 64 * ip, q_idx);
        const int ql1 = orlm_get_int_b2(w->ql + 64 * ip + 32, q_idx);
        const int qh  = orlm_get_int_b2(w->qh + 32 * ip, q_idx);

        // Extract 4 packed 6-bit values (0..63), then subtract 32 using dp4a with 0xE0E0E0E0 (-32)
        const int v0 = (ql0 & 0x0F0F0F0F)        | (((qh >> 0) << 4) & 0x30303030);
        const int v1 = (ql1 & 0x0F0F0F0F)        | (((qh >> 2) << 4) & 0x30303030);
        const int v2 = ((ql0 >> 4) & 0x0F0F0F0F) | (((qh >> 4) << 4) & 0x30303030);
        const int v3 = ((ql1 >> 4) & 0x0F0F0F0F) | (((qh >> 6) << 4) & 0x30303030);

        const float sc0 = d * (float)w->scales[is + 0];
        const float sc1 = d * (float)w->scales[is + 2];
        const float sc2 = d * (float)w->scales[is + 4];
        const float sc3 = d * (float)w->scales[is + 6];

        const int xb_base = ib * 8 + 4 * ip;

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x0 = x_base + m * nb_x_stride + xb_base + 0;
            const block_q8_1* x1 = x_base + m * nb_x_stride + xb_base + 1;
            const block_q8_1* x2 = x_base + m * nb_x_stride + xb_base + 2;
            const block_q8_1* x3 = x_base + m * nb_x_stride + xb_base + 3;

            const int u0 = orlm_get_int_b4(x0->qs, q_idx);
            const int u1 = orlm_get_int_b4(x1->qs, q_idx);
            const int u2 = orlm_get_int_b4(x2->qs, q_idx);
            const int u3 = orlm_get_int_b4(x3->qs, q_idx);

            int s0 = orlm_dp4a(v0, u0, orlm_dp4a(0xE0E0E0E0, u0, 0));
            int s1 = orlm_dp4a(v1, u1, orlm_dp4a(0xE0E0E0E0, u1, 0));
            int s2 = orlm_dp4a(v2, u2, orlm_dp4a(0xE0E0E0E0, u2, 0));
            int s3 = orlm_dp4a(v3, u3, orlm_dp4a(0xE0E0E0E0, u3, 0));

            acc[m] += sc0 * __low2float(x0->ds) * (float)s0
                    + sc1 * __low2float(x1->ds) * (float)s1
                    + sc2 * __low2float(x2->ds) * (float)s2
                    + sc3 * __low2float(x3->ds) * (float)s3;
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_q3_K_multi(
    const block_q3_K* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    // 16 lanes per superblock (2 superblocks per warp iteration)
    // sub = lane & 15: n = sub >> 3 (0 or 1, each 128 elems), l_grp = sub & 7 (0..7 -> 4 bytes in qs[32*n] & hmask!)
    // Handles all 4 j-quadrants (j=0..3, offsets +0,+32,+64,+96) -> 16 elems/lane!
    const int sb_in_warp = lane >> 4;
    const int sub = lane & 15;
    const int n = sub >> 3;        // 0 or 1
    const int l_grp = sub & 7;     // 0..7 (each is 4 bytes = 1 int32)
    const int is0 = l_grp >> 2;    // 0 or 1 (first 16 vs second 16 elems in each 32-elem block)

    for (int ib = sb_in_warp; ib < nb; ib += 2) {
        const block_q3_K* w = row_w + ib;
        const float d_all = __half2float(w->d);

        const int ql = orlm_get_int_b2(w->qs + 32 * n, l_grp);
        const int hm = orlm_get_int_b2(w->hmask, l_grp);

        int v[4];
        float dl[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int is = 8 * n + 2 * j + is0;
            int8_t us = is <  4 ? (w->scales[is - 0] & 0xF) | (((w->scales[is + 8] >> 0) & 3) << 4) :
                        is <  8 ? (w->scales[is - 0] & 0xF) | (((w->scales[is + 4] >> 2) & 3) << 4) :
                        is < 12 ? (w->scales[is - 8] >>  4) | (((w->scales[is + 0] >> 4) & 3) << 4) :
                                  (w->scales[is - 8] >>  4) | (((w->scales[is - 4] >> 6) & 3) << 4);
            dl[j] = d_all * (float)(us - 32);

            int vil = (ql >> (2 * j)) & 0x03030303;
            int vih = (((hm >> (4 * n + j)) & 0x01010101) << 2);
            v[j] = vil | vih; // unsigned 0..7, subtract 4 with 0xFCFCFCFC
        }

        const int xb_base = ib * 8 + 4 * n;
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const block_q8_1* x = x_base + m * nb_x_stride + xb_base + j;
                const int u = orlm_get_int_b4(x->qs, l_grp);
                int s = orlm_dp4a(v[j], u, orlm_dp4a(0xFCFCFCFC, u, 0));
                acc[m] += dl[j] * __low2float(x->ds) * (float)s;
            }
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_iq4_xs_multi(
    const block_iq4_xs* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    // 8 lanes per superblock (4 superblocks per warp iteration)!
    // Each lane handles 1 sub-block of 32 elements (16 bytes of qs = 4 int32s)!
    const int sb_in_warp = lane >> 3; // 0..3
    const int sub = lane & 7;         // 0..7 (sub-block index inside 256)

    for (int ib = sb_in_warp; ib < nb; ib += 4) {
        const block_iq4_xs* w = row_w + ib;
        const int ls = ((w->scales_l[sub / 2] >> (4 * (sub % 2))) & 0xF) |
                       (((w->scales_h >> (2 * sub)) & 3) << 4);
        const float d = __half2float(w->d) * (float)(ls - 32);

        int2 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = orlm_iq4nl_lookup(orlm_get_int_b4(w->qs + 16 * sub, j));
        }

        const int xb = ib * 8 + sub;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x = x_base + m * nb_x_stride + xb;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = orlm_dp4a(v[j].x, orlm_get_int_b4(x->qs, j + 0), sumi);
                sumi = orlm_dp4a(v[j].y, orlm_get_int_b4(x->qs, j + 4), sumi);
            }
            acc[m] += d * __low2float(x->ds) * (float)sumi;
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_iq3_s_multi(
    const block_iq3_s* __restrict__ row_w,
    const block_q8_1* __restrict__ x_base,
    int nb_x_stride,
    int nb,
    int lane,
    float acc[M])
{
    // 8 lanes per superblock (4 superblocks per warp iteration)
    // Each lane handles 1 sub-block of 32 elements!
    const int sb_in_warp = lane >> 3; // 0..3
    const int sub = lane & 7;         // 0..7

    for (int ib = sb_in_warp; ib < nb; ib += 4) {
        const block_iq3_s* w = row_w + ib;
        const int ls = 1 + 2 * ((w->scales[sub / 2] >> (4 * (sub % 2))) & 0xF);
        const float d = __half2float(w->d) * (float)ls;

        const uint8_t* qs = w->qs + 8 * sub;
        const uint8_t qh = w->qh[sub];
        const uint8_t* signs_p = w->signs + 4 * sub;

        int g_signed[8];
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            uint32_t g1 = c_iq3s_grid[qs[2 * il + 0] | (((uint32_t)qh << (8 - 2 * il)) & 256u)];
            uint32_t g2 = c_iq3s_grid[qs[2 * il + 1] | (((uint32_t)qh << (7 - 2 * il)) & 256u)];
            uint8_t sg = signs_p[il];

            int s0 = __vcmpne4((((uint32_t)sg & 0x03u) << 7) | (((uint32_t)sg & 0x0Cu) << 21), 0u);
            int s1 = __vcmpne4((((uint32_t)sg & 0x30u) << 3) | (((uint32_t)sg & 0xC0u) << 17), 0u);
            g_signed[2 * il + 0] = __vsub4((int)g1 ^ s0, s0);
            g_signed[2 * il + 1] = __vsub4((int)g2 ^ s1, s1);
        }

        const int xb = ib * 8 + sub;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const block_q8_1* x = x_base + m * nb_x_stride + xb;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sumi = orlm_dp4a(g_signed[j], orlm_get_int_b4(x->qs, j), sumi);
            }
            acc[m] += d * __low2float(x->ds) * (float)sumi;
        }
    }
}

template <int M>
__device__ __forceinline__ void dot_f32_multi(
    const float* __restrict__ row_w,
    const float* __restrict__ x_f32,
    int K,
    int lane,
    float acc[M])
{
    for (int k = lane; k < K; k += 32) {
        float wv = row_w[k];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += wv * x_f32[(size_t)m * K + k];
        }
    }
}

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
