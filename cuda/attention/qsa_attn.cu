#include "attention/kv_common.cuh"
#include "fp8/fp8_common.cuh"
#include "orlm_tp_cuda.h"
#include <stdio.h>

// ============================================================================
// 5. Sparse FP8 Paged FlashDecoding (for long contexts >= 2052 tokens!)
//    Grid: (n_kv_head, n_splits, M), Block: (32, gqa)
//    All gqa=8 warps cooperatively load 4-token blocks from FP8 paged KV into
//    4 KB SMEM (s_k[4][128], s_v[4][128]) -> 8x KV reuse + O(1) cost up to 1M ctx!
// ============================================================================
__global__ void k_fp8_paged_decode_sparse_stage1(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ top_blocks, // [M, block_topk]
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int kv_len_start, const int32_t* __restrict__ kv_len_dev,
    int n_head, int n_kv_head,
    int n_splits, float scale, int block_topk, int compress_ratio)
{
    const int hkv   = blockIdx.x;
    const int split = blockIdx.y;
    const int m     = blockIdx.z;
    const int gqa   = n_head / n_kv_head;
    const int g     = threadIdx.y;
    const int lane  = threadIdx.x;
    const int tid   = g * 32 + lane;
    const int n_threads = gqa * 32;
    const int h     = hkv * gqa + g;

    const int kv0 = kv_len_dev ? (*kv_len_dev + kv_len_start) : kv_len_start;
    const int q_pos = kv0 + m;
    const int n_blocks = (q_pos + 1) / compress_ratio;
    const int tail_start = n_blocks * compress_ratio;
    const int tail_count = (q_pos + 1) - tail_start;
    const int active_blocks = min(n_blocks, block_topk);

    const int b_beg = (active_blocks <= n_splits) ? split : ((split * active_blocks) / n_splits);
    const int b_end = (active_blocks <= n_splits) ? min(split + 1, active_blocks) : (((split + 1) * active_blocks) / n_splits);
    if (b_beg >= b_end && !(split == 0 && tail_count > 0)) {
        if (lane == 0) {
            const size_t idx_base = (((size_t)m * n_head + h) * n_splits + split);
            partial_ml[idx_base * 2 + 0] = -FLT_MAX;
            partial_ml[idx_base * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ half2 s_k[4][128];
    __shared__ half2 s_v[4][128];

    const float2* qp2 = (const float2*)(q_in + ((size_t)m * n_head + h) * 256);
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

    const int32_t* my_blocks = top_blocks + (size_t)m * block_topk;
    const size_t lbytes = qsa_kv_layer_bytes(n_kv_head);
    const size_t v_off  = qsa_kv_v_off(n_kv_head);
    const size_t ks_off = qsa_kv_ks_off(n_kv_head);
    const size_t vs_off = qsa_kv_vs_off(n_kv_head);

    auto attend_block = [&](int t_base, int n_tok) {
        // All 4 tokens of a compressed block (or tail tokens within same 4-aligned group) live in the SAME 16-token page!
        const int lpage = t_base >> 4;
        const int slot0 = t_base & 15;
        const int32_t ppage = page_table[lpage];
        const uint8_t* layer_base = kv_pool + ((size_t)ppage * (size_t)n_layers + (size_t)layer_idx) * lbytes;
        const half* ks_ptr = (const half*)(layer_base + ks_off) + hkv * 16 + slot0;
        const half* vs_ptr = (const half*)(layer_base + vs_off) + hkv * 16 + slot0;
        const uint4* k_src4 = (const uint4*)(layer_base + (hkv * 16 + slot0) * 256);
        const uint4* v_src4 = (const uint4*)(layer_base + v_off + (hkv * 16 + slot0) * 256);

        const int total_vecs = n_tok * 16; // 64 uint4s for 4 tokens!
        for (int idx = tid; idx < total_vecs; idx += n_threads) {
            const int s = idx >> 4;
            const int vec = idx & 15;
            const half2 ks2 = __float2half2_rn(__half2float(ks_ptr[s]) * 256.0f);
            const half2 vs2 = __float2half2_rn(__half2float(vs_ptr[s]) * 256.0f);
            const uint4 kp = __ldg(k_src4 + idx);
            const uint4 vp = __ldg(v_src4 + idx);
            const uint32_t kw[4] = { kp.x, kp.y, kp.z, kp.w };
            const uint32_t vw[4] = { vp.x, vp.y, vp.z, vp.w };
            const int c0 = vec * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t pk0, pk1, pv0, pv1;
                orlm_fp8x4_to_half2x2_div256(kw[i], pk0, pk1);
                s_k[s][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
                s_k[s][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

                orlm_fp8x4_to_half2x2_div256(vw[i], pv0, pv1);
                s_v[s][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pv0), vs2);
                s_v[s][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pv1), vs2);
            }
        }
        __syncthreads();

        for (int s = 0; s < n_tok; ++s) {
            half2 acc2 = __hmul2(q_reg[0], s_k[s][lane +  0]);
            acc2 = __hfma2(q_reg[1], s_k[s][lane + 32], acc2);
            acc2 = __hfma2(q_reg[2], s_k[s][lane + 64], acc2);
            acc2 = __hfma2(q_reg[3], s_k[s][lane + 96], acc2);
            const float2 df = __half22float2(acc2);
            const float dot = orlm_warp_reduce_sum(df.x + df.y);

            const float new_m = fmaxf(m_reg, dot);
            const float exp_old = (m_reg == -FLT_MAX) ? 0.0f : expf(m_reg - new_m);
            const float exp_cur = expf(dot - new_m);
            l_reg = l_reg * exp_old + exp_cur;

            const float2 v0 = __half22float2(s_v[s][lane +  0]);
            const float2 v1 = __half22float2(s_v[s][lane + 32]);
            const float2 v2 = __half22float2(s_v[s][lane + 64]);
            const float2 v3 = __half22float2(s_v[s][lane + 96]);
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
    };

    for (int bi = b_beg; bi < b_end; ++bi) {
        const int32_t blk = my_blocks[bi];
        if (blk >= 0) {
            attend_block(blk * compress_ratio, compress_ratio);
        }
    }
    if (split == 0 && tail_count > 0) {
        attend_block(tail_start, tail_count);
    }

    const size_t idx_base = (((size_t)m * n_head + h) * n_splits + split);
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

__global__ void k_qsa_decode_stage2(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    const float* __restrict__ gate_in,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int n_head, int n_splits)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x; // 0..255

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
    if (out_f32) out_f32[out_idx] = val;
    if (out_f16) out_f16[out_idx] = __float2half(val);
}

// ============================================================================
// 6. Sparse FP8 Paged FlashAttention Prefill (for chunks with q_pos >= 2051!)
//    Grid: (M, n_kv_head), Block: (32, gqa) -> 1 CTA per (query token, kv head)
//    Directly outputs gated F32 + F16 with ZERO extra split scratch!
// ============================================================================
__global__ void k_fp8_paged_prefill_sparse(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ top_blocks, // [M, block_topk]
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int kv_len_start, int n_head, int n_kv_head,
    float scale, int block_topk, int compress_ratio)
{
    const int m     = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int gqa   = n_head / n_kv_head;
    const int g     = threadIdx.y;
    const int lane  = threadIdx.x;
    const int tid   = g * 32 + lane;
    const int n_threads = gqa * 32;
    const int h     = hkv * gqa + g;

    const int q_pos = kv_len_start + m;
    const int n_blocks = (q_pos + 1) / compress_ratio;
    const int tail_start = n_blocks * compress_ratio;
    const int tail_count = (q_pos + 1) - tail_start;
    const int active_blocks = min(n_blocks, block_topk);

    __shared__ uint16_t s_lut[256];
    __shared__ half2    s_k[4][128];
    __shared__ half2    s_v[4][128];

    for (int i = tid; i < 256; i += n_threads) s_lut[i] = qsa_fp8_to_h16_bits(i);

    const float2* qp2 = (const float2*)(q_in + ((size_t)m * n_head + h) * 256);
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

    const int32_t* my_blocks = top_blocks + (size_t)m * block_topk;
    const size_t lbytes = qsa_kv_layer_bytes(n_kv_head);
    const size_t v_off  = qsa_kv_v_off(n_kv_head);
    const size_t ks_off = qsa_kv_ks_off(n_kv_head);
    const size_t vs_off = qsa_kv_vs_off(n_kv_head);

    auto attend_block = [&](int t_base, int n_tok) {
        const int lpage = t_base >> 4;
        const int slot0 = t_base & 15;
        const int32_t ppage = page_table[lpage];
        const uint8_t* layer_base = kv_pool + ((size_t)ppage * (size_t)n_layers + (size_t)layer_idx) * lbytes;
        const half* ks_ptr = (const half*)(layer_base + ks_off) + hkv * 16 + slot0;
        const half* vs_ptr = (const half*)(layer_base + vs_off) + hkv * 16 + slot0;
        const uint4* k_src4 = (const uint4*)(layer_base + (hkv * 16 + slot0) * 256);
        const uint4* v_src4 = (const uint4*)(layer_base + v_off + (hkv * 16 + slot0) * 256);

        const int total_vecs = n_tok * 16;
        for (int idx = tid; idx < total_vecs; idx += n_threads) {
            const int s = idx >> 4;
            const int vec = idx & 15;
            const half2 ks2 = __half2half2(ks_ptr[s]);
            const half2 vs2 = __half2half2(vs_ptr[s]);
            const uint4 kp = __ldg(k_src4 + idx);
            const uint4 vp = __ldg(v_src4 + idx);
            const uint32_t kw[4] = { kp.x, kp.y, kp.z, kp.w };
            const uint32_t vw[4] = { vp.x, vp.y, vp.z, vp.w };
            const int c0 = vec * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t uk = kw[i];
                const uint32_t pk0 = (uint32_t)s_lut[(uk >>  0) & 0xFFu] | ((uint32_t)s_lut[(uk >>  8) & 0xFFu] << 16);
                const uint32_t pk1 = (uint32_t)s_lut[(uk >> 16) & 0xFFu] | ((uint32_t)s_lut[(uk >> 24) & 0xFFu] << 16);
                s_k[s][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
                s_k[s][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

                const uint32_t uv = vw[i];
                const uint32_t pv0 = (uint32_t)s_lut[(uv >>  0) & 0xFFu] | ((uint32_t)s_lut[(uv >>  8) & 0xFFu] << 16);
                const uint32_t pv1 = (uint32_t)s_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_lut[(uv >> 24) & 0xFFu] << 16);
                s_v[s][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pv0), vs2);
                s_v[s][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pv1), vs2);
            }
        }
        __syncthreads();

        for (int s = 0; s < n_tok; ++s) {
            half2 acc2 = __hmul2(q_reg[0], s_k[s][lane +  0]);
            acc2 = __hfma2(q_reg[1], s_k[s][lane + 32], acc2);
            acc2 = __hfma2(q_reg[2], s_k[s][lane + 64], acc2);
            acc2 = __hfma2(q_reg[3], s_k[s][lane + 96], acc2);
            const float2 df = __half22float2(acc2);
            const float dot = orlm_warp_reduce_sum(df.x + df.y);

            const float new_m = fmaxf(m_reg, dot);
            const float exp_old = (m_reg == -FLT_MAX) ? 0.0f : expf(m_reg - new_m);
            const float exp_cur = expf(dot - new_m);
            l_reg = l_reg * exp_old + exp_cur;

            const float2 v0 = __half22float2(s_v[s][lane +  0]);
            const float2 v1 = __half22float2(s_v[s][lane + 32]);
            const float2 v2 = __half22float2(s_v[s][lane + 64]);
            const float2 v3 = __half22float2(s_v[s][lane + 96]);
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
    };

    for (int bi = 0; bi < active_blocks; ++bi) {
        const int32_t blk = my_blocks[bi];
        if (blk >= 0) attend_block(blk * compress_ratio, compress_ratio);
    }
    if (tail_count > 0) attend_block(tail_start, tail_count);

    const float inv_l = (l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
    const size_t base = ((size_t)m * n_head + h) * 256;
    const float2* gp2 = (const float2*)(gate_in + base);
    const int offs[4] = { lane + 0, lane + 32, lane + 64, lane + 96 };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 g2 = gp2[offs[i]];
        const float v0 = o_reg[2 * i + 0] * inv_l / (1.0f + expf(-g2.x));
        const float v1 = o_reg[2 * i + 1] * inv_l / (1.0f + expf(-g2.y));
        if (out_f32) ((float2*)(out_f32 + base))[offs[i]] = make_float2(v0, v1);
        if (out_f16) ((half2*) (out_f16 + base))[offs[i]] = __floats2half2_rn(v0, v1);
    }
}


extern "C" {

int orlm_fp8_paged_attn_decode_sparse_tier(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    const int32_t* top_blocks_dev,
    float* out_f32,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    int block_topk, int compress_ratio, int attn_tier)
{
    (void)head_dim;
    int eff_tier = attn_tier;
    if (kv_len_dev == nullptr) {
        if (((kv_len_start + M) / compress_ratio) > block_topk) eff_tier = 2;
        else eff_tier = ((kv_len_start + M) <= 160) ? 0 : 1;
    }
    if (eff_tier < 2) {
        return orlm_fp8_paged_attn_decode_tier(
            ctx, q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev,
            out_f32, nullptr, scratch, M, kv_len_start, kv_len_dev,
            n_head, n_kv_head, head_dim, scale, eff_tier);
    }

    const int n_splits = 16;
    const size_t po_floats = (size_t)M * n_head * n_splits * 256;
    float* partial_o  = scratch;
    float* partial_ml = scratch + po_floats;

    cudaStream_t s = ctx->compute_stream;
    {
        dim3 grid1(n_kv_head, n_splits, M);
        dim3 block1(32, n_head / n_kv_head);
        k_fp8_paged_decode_sparse_stage1<<<grid1, block1, 0, s>>>(
            q_in, kv_pool, layer_idx, n_layers, page_table_dev, top_blocks_dev,
            partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head,
            n_splits, scale, block_topk, compress_ratio);
    }
    {
        dim3 grid2(n_head, M);
        k_qsa_decode_stage2<<<grid2, 256, 0, s>>>(partial_o, partial_ml, gate_in, out_f32, nullptr, n_head, n_splits);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_paged_attn_decode_sparse(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    const int32_t* top_blocks_dev,
    float* out_f32,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    int block_topk, int compress_ratio, int force_sparse)
{
    return orlm_fp8_paged_attn_decode_sparse_tier(
        ctx, q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev, top_blocks_dev,
        out_f32, scratch, M, kv_len_start, kv_len_dev, n_head, n_kv_head, head_dim, scale,
        block_topk, compress_ratio, force_sparse ? 2 : 1);
}

int orlm_fp8_paged_attn_prefill_sparse(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    const int32_t* top_blocks_dev,
    float* out_f32, void* out_f16,
    void* workspace, size_t workspace_bytes,
    int M, int kv_len_start,
    int n_head, int n_kv_head, int head_dim, float scale,
    int block_topk, int compress_ratio)
{
    const int max_blocks = (kv_len_start + M) / compress_ratio;
    if (max_blocks <= block_topk) {
        return orlm_fp8_paged_attn_prefill(
            ctx, q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev,
            out_f32, out_f16, workspace, workspace_bytes, M, kv_len_start,
            n_head, n_kv_head, head_dim, scale);
    }

    cudaStream_t s = ctx->compute_stream;
    dim3 grid(M, n_kv_head);
    dim3 block(32, n_head / n_kv_head);
    k_fp8_paged_prefill_sparse<<<grid, block, 0, s>>>(
        q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev, top_blocks_dev,
        out_f32, (half*)out_f16, kv_len_start, n_head, n_kv_head,
        scale, block_topk, compress_ratio);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
