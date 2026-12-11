#pragma once
#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"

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
