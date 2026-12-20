#include "attention/kv_common.cuh"
#include "fp8/fp8_common.cuh"
#include "orlm_tp_cuda.h"
#include <stdio.h>

// ============================================================================
// 2. 6-Warp (192-Thread) 64-Register Page-Coalesced FlashDecoding-GQA-MTP!!
//    - 6 warps/CTA = 1 warp per GQA head (g = 0..5) -> ZERO cross-warp reduce!
//    - All 6 warps cooperatively load 1 ENTIRE FP8 KV page (16 tokens = 4KB K
//      + 4KB V) via 512-byte SMEM FP8->FP16 LUT into zero-bank-conflict half2
//      SMEM (s_k[16][128], s_v[16][128])!
//    - Each warp holds Q as compact half2 q_reg[M][4] -> only ~56-64 registers
//      (vs 168 regs before -> 3x higher occupancy on V100!)
//    - 1.0x HBM2 reads for ALL 4 MTP tokens x ALL 6 GQA heads = 24x KV REUSE!
// ============================================================================
static constexpr int MAX_SPLITS = 64;


template <int M, bool HAS_PBIAS = false>
__global__ void k_fp8_paged_decode_smem_stage1(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int kv_len_start_imm, const int32_t* __restrict__ kv_len_dev,
    int n_head, int n_kv_head, int n_splits, float scale,
    const float* __restrict__ prompt_bias = nullptr,
    int prompt_len_imm = 0, const int32_t* __restrict__ prompt_len_dev = nullptr)
{
    const int hkv   = blockIdx.x;
    const int split = blockIdx.y;
    const int gqa   = n_head / n_kv_head; // 6 for Qwen3.8, 8 for Qwen4
    const int g     = threadIdx.y; // 0..gqa-1 (1 warp per GQA head!)
    const int lane  = threadIdx.x; // 0..31
    const int tid   = g * 32 + lane;
    const int n_threads = gqa * 32;
    const int h     = hkv * gqa + g;
    const float h_pbias = (HAS_PBIAS && prompt_bias) ? prompt_bias[h] : 0.0f;
    const int p_len = HAS_PBIAS ? (prompt_len_dev ? *prompt_len_dev : prompt_len_imm) : 0;

    const int kv_len_base = (kv_len_dev ? (*kv_len_dev + kv_len_start_imm) : kv_len_start_imm);
    const int max_kv_len  = kv_len_base + M;
    const int total_pages = (max_kv_len + 15) >> 4;
    const int p_beg = (total_pages <= n_splits) ? split : ((split * total_pages) / n_splits);
    const int p_end = (total_pages <= n_splits) ? min(split + 1, total_pages) : (((split + 1) * total_pages) / n_splits);
    if (p_beg >= p_end) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const size_t idx_base = (((size_t)m * n_head + h) * n_splits + split);
                partial_ml[idx_base * 2 + 0] = -FLT_MAX;
                partial_ml[idx_base * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ half2 s_k[16][128]; // 8 KB
    __shared__ half2 s_v[16][128]; // 8 KB

    half2 q_reg[M][4];
    float o_reg[M][8];
    float m_reg[M];
    float l_reg[M];

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float2* qp2 = (const float2*)(q_in + ((size_t)m * n_head + h) * 256);
        const float2 q0 = qp2[lane +  0];
        const float2 q1 = qp2[lane + 32];
        const float2 q2 = qp2[lane + 64];
        const float2 q3 = qp2[lane + 96];
        q_reg[m][0] = __floats2half2_rn(q0.x * scale, q0.y * scale);
        q_reg[m][1] = __floats2half2_rn(q1.x * scale, q1.y * scale);
        q_reg[m][2] = __floats2half2_rn(q2.x * scale, q2.y * scale);
        q_reg[m][3] = __floats2half2_rn(q3.x * scale, q3.y * scale);
#pragma unroll
        for (int j = 0; j < 8; ++j) o_reg[m][j] = 0.0f;
        m_reg[m] = -FLT_MAX;
        l_reg[m] = 0.0f;
    }
    __syncthreads();

    for (int lpage = p_beg; lpage < p_end; ++lpage) {
        const int32_t ppage = page_table[lpage];
        const uint8_t* layer_base = kv_pool
            + ((size_t)ppage * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv_head);
        const half* ks_ptr = (const half*)(layer_base + kv_ks_off_fn(n_kv_head)) + hkv * 16;
        const half* vs_ptr = (const half*)(layer_base + kv_vs_off_fn(n_kv_head)) + hkv * 16;
        const uint4* k_src4 = (const uint4*)(layer_base + hkv * 16 * 256);
        const uint4* v_src4 = (const uint4*)(layer_base + kv_v_off_fn(n_kv_head) + hkv * 16 * 256);

        // Cooperatively load ALL 256 uint4s (16 slots x 256 dims) across n_threads!
        for (int idx = tid; idx < 256; idx += n_threads) {
            const int slot = idx >> 4;     // 0..15
            const int vec  = idx & 15;     // 0..15
            const half2 ks2 = __float2half2_rn(__half2float(ks_ptr[slot]) * 256.0f);
            const half2 vs2 = __float2half2_rn(__half2float(vs_ptr[slot]) * 256.0f);
            const uint4 kp = __ldg(k_src4 + idx);
            const uint4 vp = __ldg(v_src4 + idx);

            const uint32_t kw[4] = { kp.x, kp.y, kp.z, kp.w };
            const uint32_t vw[4] = { vp.x, vp.y, vp.z, vp.w };
            const int c0 = vec * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t pk0, pk1, pv0, pv1;
                orlm_fp8x4_to_half2x2_div256(kw[i], pk0, pk1);
                s_k[slot][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
                s_k[slot][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

                orlm_fp8x4_to_half2x2_div256(vw[i], pv0, pv1);
                s_v[slot][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pv0), vs2);
                s_v[slot][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pv1), vs2);
            }
        }
        __syncthreads();

        const int t_page = lpage << 4;
        const int max_valid = min(16, max(0, max_kv_len - t_page));
        const bool is_full_page = (t_page + 16 <= kv_len_base + 1);

        for (int slot = 0; slot < max_valid; ++slot) {
            const half2 hk0 = s_k[slot][lane +  0];
            const half2 hk1 = s_k[slot][lane + 32];
            const half2 hk2 = s_k[slot][lane + 64];
            const half2 hk3 = s_k[slot][lane + 96];

            const float2 v0 = __half22float2(s_v[slot][lane +  0]);
            const float2 v1 = __half22float2(s_v[slot][lane + 32]);
            const float2 v2 = __half22float2(s_v[slot][lane + 64]);
            const float2 v3 = __half22float2(s_v[slot][lane + 96]);

            const int t_abs = t_page + slot;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (is_full_page || t_abs <= kv_len_base + m) {
                    // 4x native Volta __hfma2 for Q*K dot product!
                    half2 acc2 = __hmul2(q_reg[m][0], hk0);
                    acc2 = __hfma2(q_reg[m][1], hk1, acc2);
                    acc2 = __hfma2(q_reg[m][2], hk2, acc2);
                    acc2 = __hfma2(q_reg[m][3], hk3, acc2);
                    const float2 df = __half22float2(acc2);
                    const float dot = orlm_warp_reduce_sum(df.x + df.y) + ((HAS_PBIAS && t_abs < p_len) ? h_pbias : 0.0f);

                    const float new_m = fmaxf(m_reg[m], dot);
                    const float exp_old = (m_reg[m] == -FLT_MAX) ? 0.0f : expf(m_reg[m] - new_m);
                    const float exp_cur = expf(dot - new_m);
                    l_reg[m] = l_reg[m] * exp_old + exp_cur;
                    o_reg[m][0] = o_reg[m][0] * exp_old + exp_cur * v0.x;
                    o_reg[m][1] = o_reg[m][1] * exp_old + exp_cur * v0.y;
                    o_reg[m][2] = o_reg[m][2] * exp_old + exp_cur * v1.x;
                    o_reg[m][3] = o_reg[m][3] * exp_old + exp_cur * v1.y;
                    o_reg[m][4] = o_reg[m][4] * exp_old + exp_cur * v2.x;
                    o_reg[m][5] = o_reg[m][5] * exp_old + exp_cur * v2.y;
                    o_reg[m][6] = o_reg[m][6] * exp_old + exp_cur * v3.x;
                    o_reg[m][7] = o_reg[m][7] * exp_old + exp_cur * v3.y;
                    m_reg[m] = new_m;
                }
            }
        }
        __syncthreads();
    }

    // Direct coalesced write per warp (ZERO cross-warp reduction needed!)
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const size_t idx_base = (((size_t)m * n_head + h) * n_splits + split);
        float2* po2 = (float2*)(partial_o + idx_base * 256);
        po2[lane +  0] = make_float2(o_reg[m][0], o_reg[m][1]);
        po2[lane + 32] = make_float2(o_reg[m][2], o_reg[m][3]);
        po2[lane + 64] = make_float2(o_reg[m][4], o_reg[m][5]);
        po2[lane + 96] = make_float2(o_reg[m][6], o_reg[m][7]);
        if (lane == 0) {
            partial_ml[idx_base * 2 + 0] = m_reg[m];
            partial_ml[idx_base * 2 + 1] = l_reg[m];
        }
    }
}

__global__ void k_fp8_paged_decode_batched_stage1(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_tables_base, int pt_stride,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    orlm_batch_meta_t meta, const orlm_batch_meta_t* __restrict__ meta_dev,
    int n_head, int n_kv_head, int n_splits, float scale)
{
    const int hkv   = blockIdx.x;
    const int split = blockIdx.y;
    const int b     = blockIdx.z;
    const int gqa   = n_head / n_kv_head;
    const int g     = threadIdx.y;
    const int lane  = threadIdx.x;
    const int tid   = g * 32 + lane;
    const int n_threads = gqa * 32;
    const int h     = hkv * gqa + g;

    const int kv_len_base = meta_dev ? meta_dev->pos[b] : meta.pos[b];
    const int max_kv_len  = kv_len_base + 1;
    const int total_pages = (max_kv_len + 15) >> 4;
    const int p_beg = (total_pages <= n_splits) ? split : ((split * total_pages) / n_splits);
    const int p_end = (total_pages <= n_splits) ? min(split + 1, total_pages) : (((split + 1) * total_pages) / n_splits);
    if (p_beg >= p_end) {
        if (lane == 0) {
            const size_t idx_base = (((size_t)b * n_head + h) * n_splits + split);
            partial_ml[idx_base * 2 + 0] = -FLT_MAX;
            partial_ml[idx_base * 2 + 1] = 0.0f;
        }
        return;
    }
    const int slot_id = meta_dev ? meta_dev->slot[b] : meta.slot[b];
    const int32_t* page_table = page_tables_base + (size_t)slot_id * pt_stride;

    __shared__ half2 s_k[16][128];
    __shared__ half2 s_v[16][128];

    const float2* qp2 = (const float2*)(q_in + ((size_t)b * n_head + h) * 256);
    const float2 q0 = qp2[lane +  0];
    const float2 q1 = qp2[lane + 32];
    const float2 q2 = qp2[lane + 64];
    const float2 q3 = qp2[lane + 96];
    half2 q_reg[4];
    q_reg[0] = __floats2half2_rn(q0.x * scale, q0.y * scale);
    q_reg[1] = __floats2half2_rn(q1.x * scale, q1.y * scale);
    q_reg[2] = __floats2half2_rn(q2.x * scale, q2.y * scale);
    q_reg[3] = __floats2half2_rn(q3.x * scale, q3.y * scale);

    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_reg = -FLT_MAX;
    float l_reg = 0.0f;
    __syncthreads();

    for (int lpage = p_beg; lpage < p_end; ++lpage) {
        const int32_t ppage = page_table[lpage];
        const uint8_t* layer_base = kv_pool
            + ((size_t)ppage * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv_head);
        const half* ks_ptr = (const half*)(layer_base + kv_ks_off_fn(n_kv_head)) + hkv * 16;
        const half* vs_ptr = (const half*)(layer_base + kv_vs_off_fn(n_kv_head)) + hkv * 16;
        const uint4* k_src4 = (const uint4*)(layer_base + hkv * 16 * 256);
        const uint4* v_src4 = (const uint4*)(layer_base + kv_v_off_fn(n_kv_head) + hkv * 16 * 256);

        for (int idx = tid; idx < 256; idx += n_threads) {
            const int slot = idx >> 4;
            const int vec  = idx & 15;
            const half2 ks2 = __float2half2_rn(__half2float(ks_ptr[slot]) * 256.0f);
            const half2 vs2 = __float2half2_rn(__half2float(vs_ptr[slot]) * 256.0f);
            const uint4 kp = __ldg(k_src4 + idx);
            const uint4 vp = __ldg(v_src4 + idx);

            const uint32_t kw[4] = { kp.x, kp.y, kp.z, kp.w };
            const uint32_t vw[4] = { vp.x, vp.y, vp.z, vp.w };
            const int c0 = vec * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t pk0, pk1, pv0, pv1;
                orlm_fp8x4_to_half2x2_div256(kw[i], pk0, pk1);
                s_k[slot][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
                s_k[slot][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

                orlm_fp8x4_to_half2x2_div256(vw[i], pv0, pv1);
                s_v[slot][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pv0), vs2);
                s_v[slot][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pv1), vs2);
            }
        }
        __syncthreads();

        const int t_page = lpage << 4;
        const int max_valid = min(16, max(0, max_kv_len - t_page));
        for (int slot = 0; slot < max_valid; ++slot) {
            const half2 hk0 = s_k[slot][lane +  0];
            const half2 hk1 = s_k[slot][lane + 32];
            const half2 hk2 = s_k[slot][lane + 64];
            const half2 hk3 = s_k[slot][lane + 96];

            const float2 v0 = __half22float2(s_v[slot][lane +  0]);
            const float2 v1 = __half22float2(s_v[slot][lane + 32]);
            const float2 v2 = __half22float2(s_v[slot][lane + 64]);
            const float2 v3 = __half22float2(s_v[slot][lane + 96]);

            half2 acc2 = __hmul2(q_reg[0], hk0);
            acc2 = __hfma2(q_reg[1], hk1, acc2);
            acc2 = __hfma2(q_reg[2], hk2, acc2);
            acc2 = __hfma2(q_reg[3], hk3, acc2);
            const float2 df = __half22float2(acc2);
            const float dot = orlm_warp_reduce_sum(df.x + df.y);

            const float new_m = fmaxf(m_reg, dot);
            const float exp_old = (m_reg == -FLT_MAX) ? 0.0f : expf(m_reg - new_m);
            const float exp_cur = expf(dot - new_m);
            l_reg = l_reg * exp_old + exp_cur;
            o_reg[0] = o_reg[0] * exp_old + exp_cur * v0.x;
            o_reg[1] = o_reg[1] * exp_old + exp_cur * v0.y;
            o_reg[2] = o_reg[2] * exp_old + exp_cur * v1.x;
            o_reg[3] = o_reg[3] * exp_old + exp_cur * v1.y;
            o_reg[4] = o_reg[4] * exp_old + exp_cur * v2.x;
            o_reg[5] = o_reg[5] * exp_old + exp_cur * v2.y;
            o_reg[6] = o_reg[6] * exp_old + exp_cur * v3.x;
            o_reg[7] = o_reg[7] * exp_old + exp_cur * v3.y;
            m_reg = new_m;
        }
        __syncthreads();
    }

    const size_t idx_base = (((size_t)b * n_head + h) * n_splits + split);
    float2* po2 = (float2*)(partial_o + idx_base * 256);
    po2[lane +  0] = make_float2(o_reg[0], o_reg[1]);
    po2[lane + 32] = make_float2(o_reg[2], o_reg[3]);
    po2[lane + 64] = make_float2(o_reg[4], o_reg[5]);
    po2[lane + 96] = make_float2(o_reg[6], o_reg[7]);
    if (lane == 0) {
        partial_ml[idx_base * 2 + 0] = m_reg;
        partial_ml[idx_base * 2 + 1] = l_reg;
    }
}

__global__ void k_fp8_paged_decode_stage2(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    const float* __restrict__ gate_in,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8_1,
    int n_head, int n_splits)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;

    const size_t head_base = ((size_t)m * n_head + h) * n_splits;
    float m_max = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        m_max = fmaxf(m_max, partial_ml[(head_base + s) * 2 + 0]);
    }

    float l_sum = 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float ms = partial_ml[(head_base + s) * 2 + 0];
        float ls = partial_ml[(head_base + s) * 2 + 1];
        if (ms != -FLT_MAX && ls > 0.0f) {
            float w = expf(ms - m_max);
            l_sum += ls * w;
            o_acc += partial_o[(head_base + s) * 256 + d] * w;
        }
    }

    const size_t out_idx = ((size_t)m * n_head + h) * 256 + d;
    const float g = gate_in[out_idx];
    const float sig_g = 1.0f / (1.0f + expf(-g));
    const float val = (l_sum > 0.0f ? (o_acc / l_sum) : 0.0f) * sig_g;

    out_f32[out_idx] = val;
    if (out_q8_1) {
        const float amax = orlm_warp_reduce_max(fabsf(val));
        const float scale_d = amax / 127.0f;
        const float inv_d = (scale_d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t)__float2int_rn(val * inv_d);
        const float sum_q = orlm_warp_reduce_sum((float)q);
        block_q8_1* dst = out_q8_1 + ((size_t)m * n_head + h) * 8 + warp;
        dst->qs[lane] = q;
        if (lane == 0) {
            dst->ds = __floats2half2_rn(scale_d, scale_d * sum_q);
        }
    }
}



// ============================================================================
// Single-Stage Fused Multi-Warp FlashDecode for Short Contexts (pos + M <= 160)
//   Grid: (n_head, M), Block: (32, 8) = 256 threads (ZERO partial_o, ZERO Stage 2!)
// ============================================================================
__global__ void k_fp8_paged_decode_fused_short(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8_1,
    int kv_len_start_imm, const int32_t* __restrict__ kv_len_dev,
    int n_head, int n_kv_head, float scale)
{
    constexpr int NW = 8;
    const int h    = blockIdx.x;
    const int m    = blockIdx.y;
    const int hkv  = h / (n_head / n_kv_head);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int kv_len_base = (kv_len_dev ? (*kv_len_dev + kv_len_start_imm) : kv_len_start_imm);
    const int kv_len_m    = kv_len_base + m + 1;
    const int total_pages = (kv_len_m + 15) >> 4;

    const float4* qp4 = reinterpret_cast<const float4*>(q_in + ((size_t)m * n_head + h) * 256);
    const float4 qf0 = qp4[lane * 2 + 0];
    const float4 qf1 = qp4[lane * 2 + 1];
    const half2 q0 = __floats2half2_rn(qf0.x * scale, qf0.y * scale);
    const half2 q1 = __floats2half2_rn(qf0.z * scale, qf0.w * scale);
    const half2 q2 = __floats2half2_rn(qf1.x * scale, qf1.y * scale);
    const half2 q3 = __floats2half2_rn(qf1.z * scale, qf1.w * scale);

    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_reg = -FLT_MAX, l_reg = 0.0f;

    const size_t layer_stride = kv_layer_bytes_fn(n_kv_head);
    const size_t v_off  = kv_v_off_fn(n_kv_head);
    const size_t ks_off = kv_ks_off_fn(n_kv_head);
    const size_t vs_off = kv_vs_off_fn(n_kv_head);

    for (int lpage = warp; lpage < total_pages; lpage += NW) {
        const int32_t ppage = page_table[lpage];
        const uint8_t* layer_base = kv_pool + ((size_t)ppage * (size_t)n_layers + (size_t)layer_idx) * layer_stride;
        const half* ks_ptr = (const half*)(layer_base + ks_off) + hkv * 16;
        const half* vs_ptr = (const half*)(layer_base + vs_off) + hkv * 16;
        const uint2* k_src2 = (const uint2*)(layer_base + hkv * 16 * 256);
        const uint2* v_src2 = (const uint2*)(layer_base + v_off + hkv * 16 * 256);

        const int t_page = lpage << 4;
        const int n_valid = min(16, kv_len_m - t_page);
        for (int slot = 0; slot < n_valid; ++slot) {
            const uint2 kp = __ldg(k_src2 + slot * 32 + lane);
            const uint2 vp = __ldg(v_src2 + slot * 32 + lane);
            const float ks = __half2float(ks_ptr[slot]) * 256.0f;
            const float vs = __half2float(vs_ptr[slot]) * 256.0f;

            uint32_t pk0, pk1, pk2, pk3;
            orlm_fp8x4_to_half2x2_div256(kp.x, pk0, pk1);
            orlm_fp8x4_to_half2x2_div256(kp.y, pk2, pk3);
            half2 acc2 = __hmul2(q0, *reinterpret_cast<const half2*>(&pk0));
            acc2 = __hfma2(q1, *reinterpret_cast<const half2*>(&pk1), acc2);
            acc2 = __hfma2(q2, *reinterpret_cast<const half2*>(&pk2), acc2);
            acc2 = __hfma2(q3, *reinterpret_cast<const half2*>(&pk3), acc2);
            const float2 df = __half22float2(acc2);
            const float dot = orlm_warp_reduce_sum(df.x + df.y) * ks;

            const float new_m = fmaxf(m_reg, dot);
            const float exp_old = (m_reg == -FLT_MAX) ? 0.0f : expf(m_reg - new_m);
            const float exp_cur = expf(dot - new_m);
            const float ev = exp_cur * vs;
            l_reg = l_reg * exp_old + exp_cur;

            uint32_t pv0, pv1, pv2, pv3;
            orlm_fp8x4_to_half2x2_div256(vp.x, pv0, pv1);
            orlm_fp8x4_to_half2x2_div256(vp.y, pv2, pv3);
            const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&pv0));
            const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&pv1));
            const float2 v2 = __half22float2(*reinterpret_cast<const half2*>(&pv2));
            const float2 v3 = __half22float2(*reinterpret_cast<const half2*>(&pv3));
            o_reg[0] = o_reg[0] * exp_old + ev * v0.x; o_reg[1] = o_reg[1] * exp_old + ev * v0.y;
            o_reg[2] = o_reg[2] * exp_old + ev * v1.x; o_reg[3] = o_reg[3] * exp_old + ev * v1.y;
            o_reg[4] = o_reg[4] * exp_old + ev * v2.x; o_reg[5] = o_reg[5] * exp_old + ev * v2.y;
            o_reg[6] = o_reg[6] * exp_old + ev * v3.x; o_reg[7] = o_reg[7] * exp_old + ev * v3.y;
            m_reg = new_m;
        }
    }

    __shared__ float s_m[NW], s_l[NW], s_o[NW][256];
    if (lane == 0) { s_m[warp] = m_reg; s_l[warp] = l_reg; }
    const int d0 = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) s_o[warp][d0 + j] = o_reg[j];
    __syncthreads();

    const int d = warp * 32 + lane; // 0..255 (exact 8 warps = 8 Q8_1 blocks!)
    float m_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < NW; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_sum = 0.0f, o_acc = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        if (s_m[w] != -FLT_MAX && s_l[w] > 0.0f) {
            float ww = expf(s_m[w] - m_max);
            l_sum += s_l[w] * ww;
            o_acc += s_o[w][d] * ww;
        }
    }
    const size_t out_idx = ((size_t)m * n_head + h) * 256 + d;
    const float val = (l_sum > 0.0f ? (o_acc / l_sum) : 0.0f) / (1.0f + expf(-gate_in[out_idx]));
    out_f32[out_idx] = val;
    if (out_q8_1) {
        const float amax = orlm_warp_reduce_max(fabsf(val));
        const float sc = amax / 127.0f;
        const float inv_sc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t)__float2int_rn(val * inv_sc);
        const float sum_q = orlm_warp_reduce_sum((float)q);
        block_q8_1* dst = out_q8_1 + ((size_t)m * n_head + h) * 8 + warp;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * sum_q);
    }
}


extern "C" {

int orlm_fp8_paged_attn_decode_tier(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    int attn_tier)
{
    (void)head_dim;
    cudaStream_t s = ctx->compute_stream;
    const bool use_short = (kv_len_dev != nullptr) ? (attn_tier == 0) : ((kv_len_start + M) <= 160);
    if (use_short) {
        k_fp8_paged_decode_fused_short<<<dim3(n_head, M), dim3(32, 8), 0, s>>>(
            q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev,
            out_f32, (block_q8_1*)out_q8_1, kv_len_start, kv_len_dev, n_head, n_kv_head, scale);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    int n_splits = 32;
    if (!kv_len_dev) {
        int est_pages = (kv_len_start + M + 15) >> 4;
        if (est_pages <= 16) n_splits = 16;
        else if (est_pages <= 256) n_splits = 32;
        else n_splits = MAX_SPLITS;
    }

    size_t po_floats = (size_t)M * n_head * n_splits * 256;
    float* partial_o  = scratch;
    float* partial_ml = scratch + po_floats;

    dim3 grid1(n_kv_head, n_splits);
    dim3 block1(32, n_head / n_kv_head);
    switch (M) {
        case 1: k_fp8_paged_decode_smem_stage1<1><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 2: k_fp8_paged_decode_smem_stage1<2><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 3: k_fp8_paged_decode_smem_stage1<3><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 4: k_fp8_paged_decode_smem_stage1<4><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 5: k_fp8_paged_decode_smem_stage1<5><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 6: k_fp8_paged_decode_smem_stage1<6><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 7: k_fp8_paged_decode_smem_stage1<7><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 8: k_fp8_paged_decode_smem_stage1<8><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 9: k_fp8_paged_decode_smem_stage1<9><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        default: return -1;
    }

    k_fp8_paged_decode_stage2<<<dim3(n_head, M), 256, 0, s>>>(
        partial_o, partial_ml, gate_in, out_f32, (block_q8_1*)out_q8_1, n_head, n_splits);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_paged_attn_decode(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale)
{
    return orlm_fp8_paged_attn_decode_tier(
        ctx, q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev,
        out_f32, out_q8_1, scratch, M, kv_len_start, kv_len_dev,
        n_head, n_kv_head, head_dim, scale, 1);
}

int orlm_fp8_paged_attn_decode_pbias(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32,
    float* scratch,
    int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    const float* prompt_bias,
    int prompt_len_imm, const int32_t* prompt_len_dev)
{
    (void)head_dim;
    if (!prompt_bias) {
        return orlm_fp8_paged_attn_decode_tier(
            ctx, q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev,
            out_f32, nullptr, scratch, 1, kv_len_start, kv_len_dev,
            n_head, n_kv_head, head_dim, scale, 1);
    }
    int n_splits = 32;
    if (!kv_len_dev) {
        int est_pages = (kv_len_start + 1 + 15) >> 4;
        if (est_pages <= 16) n_splits = 16;
        else if (est_pages <= 256) n_splits = 32;
        else n_splits = MAX_SPLITS;
    }
    size_t po_floats = (size_t)n_head * n_splits * 256;
    float* partial_o  = scratch;
    float* partial_ml = scratch + po_floats;
    cudaStream_t s = ctx->compute_stream;
    dim3 grid1(n_kv_head, n_splits);
    dim3 block1(32, n_head / n_kv_head);
    k_fp8_paged_decode_smem_stage1<1, true><<<grid1, block1, 0, s>>>(
        q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml,
        kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale,
        prompt_bias, prompt_len_imm, prompt_len_dev);
    k_fp8_paged_decode_stage2<<<dim3(n_head, 1), 256, 0, s>>>(
        partial_o, partial_ml, gate_in, out_f32, nullptr, n_head, n_splits);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


int orlm_fp8_paged_attn_decode_batched(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int B, orlm_batch_meta_t meta,
    int n_head, int n_kv_head, int head_dim, float scale)
{
    (void)head_dim;
    int max_pos = 0;
    for (int b = 0; b < B; ++b) {
        if (meta.pos[b] > max_pos) max_pos = meta.pos[b];
    }
    int est_pages = (max_pos + 1 + 15) >> 4;
    int n_splits = 2;
    if (est_pages <= 4) n_splits = 2;
    else if (est_pages <= 16) n_splits = 8;
    else if (est_pages <= 64) n_splits = 16;
    else n_splits = 32;

    size_t po_floats = (size_t)B * n_head * n_splits * 256;
    float* partial_o  = scratch;
    float* partial_ml = scratch + po_floats;

    cudaStream_t s = ctx->compute_stream;
    dim3 grid1(n_kv_head, n_splits, B);
    dim3 block1(32, n_head / n_kv_head);
    k_fp8_paged_decode_batched_stage1<<<grid1, block1, 0, s>>>(
        q_in, kv_pool, layer_idx, n_layers, page_tables_base, pt_stride,
        partial_o, partial_ml, meta, nullptr, n_head, n_kv_head, n_splits, scale);

    dim3 grid2(n_head, B);
    k_fp8_paged_decode_stage2<<<grid2, 256, 0, s>>>(
        partial_o, partial_ml, gate_in, out_f32, (block_q8_1*)out_q8_1,
        n_head, n_splits);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_paged_attn_decode_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int B, const orlm_batch_meta_t* meta_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    int attn_tier)
{
    (void)head_dim;
    const int n_splits = (attn_tier <= 0) ? 4 : ((attn_tier == 1) ? 16 : 32);
    size_t po_floats = (size_t)B * n_head * n_splits * 256;
    float* partial_o  = scratch;
    float* partial_ml = scratch + po_floats;
    orlm_batch_meta_t dummy = {};
    cudaStream_t s = ctx->compute_stream;
    k_fp8_paged_decode_batched_stage1<<<dim3(n_kv_head, n_splits, B), dim3(32, n_head / n_kv_head), 0, s>>>(
        q_in, kv_pool, layer_idx, n_layers, page_tables_base, pt_stride,
        partial_o, partial_ml, dummy, meta_dev, n_head, n_kv_head, n_splits, scale);
    k_fp8_paged_decode_stage2<<<dim3(n_head, B), 256, 0, s>>>(
        partial_o, partial_ml, gate_in, out_f32, (block_q8_1*)out_q8_1, n_head, n_splits);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


} // extern "C"
