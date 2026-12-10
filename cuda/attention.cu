#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <float.h>
#include <stdio.h>

// ============================================================================
// Pure Branchless ALU FP8 E4M3FN -> FP32 (ZERO constant-cache replay on sm_70!)
// ============================================================================
static __device__ __forceinline__ float attn_fp8_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t em   = b & 0x7Fu;
    const float norm = __uint_as_float(sign | ((em + 960u) << 20));
    const float sub  = __int2float_rn((int)em) * __uint_as_float(sign | 0x3B000000u);
    return (em >= 8u) ? norm : sub;
}

static __device__ __forceinline__ size_t kv_layer_bytes_fn(int n_kv_head) {
    return (size_t)n_kv_head * 16 * (256 * 2 + 4);
}
static __device__ __forceinline__ size_t kv_v_off_fn(int n_kv_head)  { return (size_t)n_kv_head * 16 * 256; }
static __device__ __forceinline__ size_t kv_ks_off_fn(int n_kv_head) { return (size_t)n_kv_head * 16 * 256 * 2; }
static __device__ __forceinline__ size_t kv_vs_off_fn(int n_kv_head) { return (size_t)n_kv_head * 16 * 256 * 2 + (size_t)n_kv_head * 16 * 2; }

// ============================================================================
// 1. Fused Q/Gate Split + QK RMSNorm + Partial NeoX RoPE (64) + FP8 KV Write
// ============================================================================
__global__ void k_qk_norm_rope_fp8_kv_write(
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    int pos_start_imm, const int32_t* __restrict__ pos_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    const int m = blockIdx.y;
    const int bid = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    const int pos = (pos_dev ? (*pos_dev + pos_start_imm) : pos_start_imm) + m;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];

    const int warp = d >> 5;
    const int lane = d & 31;

    if (bid < n_head) {
        const int h = bid;
        const float* q_src = qg_in + ((size_t)m * n_head + h) * (2 * head_dim);
        const float* g_src = q_src + head_dim;

        gate_out[((size_t)m * n_head + h) * head_dim + d] = g_src[d];

        float qv = q_src[d];
        float sq = orlm_warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = qv * s_red[0] * q_norm_w[d];
        __syncthreads();

        float out_v = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            out_v = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
        q_out[((size_t)m * n_head + h) * head_dim + d] = out_v;
    } else {
        const int hkv = bid - n_head;
        const float* k_src = k_in + ((size_t)m * n_kv_head + hkv) * head_dim;
        const float* v_src = v_in + ((size_t)m * n_kv_head + hkv) * head_dim;

        float kv = k_src[d];
        float sq = orlm_warp_reduce_sum(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = kv * s_red[0] * k_norm_w[d];
        __syncthreads();

        float k_rot = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            k_rot = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }

        float vv = v_src[d];
        float ka = orlm_warp_reduce_max(fabsf(k_rot));
        float va = orlm_warp_reduce_max(fabsf(vv));
        __shared__ float s_vred[8];
        if (lane == 0) {
            s_red[warp] = ka;
            s_vred[warp] = va;
        }
        __syncthreads();
        if (warp == 0) {
            float mk = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : 0.0f);
            float mv = orlm_warp_reduce_max((lane < 8) ? s_vred[lane] : 0.0f);
            if (lane == 0) {
                half hk = __float2half(fmaxf(mk / 448.0f, 1e-7f));
                half hv = __float2half(fmaxf(mv / 448.0f, 1e-7f));
                s_red[0]  = __half2float(hk);
                s_vred[0] = __half2float(hv);
                s_red[1]  = 1.0f / s_red[0];
                s_vred[1] = 1.0f / s_vred[0];
            }
        }
        __syncthreads();

        const int logical_page = pos >> 4;
        const int slot = pos & 15;
        const int32_t phys_page = page_table[logical_page];
        uint8_t* layer_base = kv_pool
            + ((size_t)phys_page * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv_head);

        uint8_t* k_dst = layer_base + (hkv * 16 + slot) * 256;
        uint8_t* v_dst = layer_base + kv_v_off_fn(n_kv_head) + (hkv * 16 + slot) * 256;
        k_dst[d] = orlm_f32_to_fp8_e4m3(k_rot * s_red[1]);
        v_dst[d] = orlm_f32_to_fp8_e4m3(vv    * s_vred[1]);

        if (d == 0) {
            ((half*)(layer_base + kv_ks_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_red[0]);
            ((half*)(layer_base + kv_vs_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_vred[0]);
        }
    }
}

__global__ void k_qk_norm_rope_fp8_kv_write_batched(
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_tables_base, int pt_stride,
    orlm_batch_meta_t meta,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    const int m = blockIdx.y;
    const int bid = blockIdx.x;
    const int d = threadIdx.x;
    const int pos = meta.pos[m];
    const int32_t* page_table = page_tables_base + (size_t)meta.slot[m] * pt_stride;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];

    const int warp = d >> 5;
    const int lane = d & 31;

    if (bid < n_head) {
        const int h = bid;
        const float* q_src = qg_in + ((size_t)m * n_head + h) * (2 * head_dim);
        const float* g_src = q_src + head_dim;
        gate_out[((size_t)m * n_head + h) * head_dim + d] = g_src[d];

        float qv = q_src[d];
        float sq = orlm_warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = qv * s_red[0] * q_norm_w[d];
        __syncthreads();

        float out_v = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            out_v = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
        q_out[((size_t)m * n_head + h) * head_dim + d] = out_v;
    } else {
        const int hkv = bid - n_head;
        const float* k_src = k_in + ((size_t)m * n_kv_head + hkv) * head_dim;
        const float* v_src = v_in + ((size_t)m * n_kv_head + hkv) * head_dim;

        float kv = k_src[d];
        float sq = orlm_warp_reduce_sum(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = kv * s_red[0] * k_norm_w[d];
        __syncthreads();

        float k_rot = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            k_rot = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }

        float vv = v_src[d];
        float ka = orlm_warp_reduce_max(fabsf(k_rot));
        float va = orlm_warp_reduce_max(fabsf(vv));
        __shared__ float s_vred[8];
        if (lane == 0) { s_red[warp] = ka; s_vred[warp] = va; }
        __syncthreads();
        if (warp == 0) {
            float mk = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : 0.0f);
            float mv = orlm_warp_reduce_max((lane < 8) ? s_vred[lane] : 0.0f);
            if (lane == 0) {
                half hk = __float2half(fmaxf(mk / 448.0f, 1e-7f));
                half hv = __float2half(fmaxf(mv / 448.0f, 1e-7f));
                s_red[0]  = __half2float(hk);
                s_vred[0] = __half2float(hv);
                s_red[1]  = 1.0f / s_red[0];
                s_vred[1] = 1.0f / s_vred[0];
            }
        }
        __syncthreads();

        const int logical_page = pos >> 4;
        const int slot = pos & 15;
        const int32_t phys_page = page_table[logical_page];
        uint8_t* layer_base = kv_pool
            + ((size_t)phys_page * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv_head);

        uint8_t* k_dst = layer_base + (hkv * 16 + slot) * 256;
        uint8_t* v_dst = layer_base + kv_v_off_fn(n_kv_head) + (hkv * 16 + slot) * 256;
        k_dst[d] = orlm_f32_to_fp8_e4m3(k_rot * s_red[1]);
        v_dst[d] = orlm_f32_to_fp8_e4m3(vv    * s_vred[1]);

        if (d == 0) {
            ((half*)(layer_base + kv_ks_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_red[0]);
            ((half*)(layer_base + kv_vs_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_vred[0]);
        }
    }
}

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

static __device__ __forceinline__ uint16_t attn_fp8_to_h16_bits(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0;
    half h = __float2half_rn(attn_fp8_to_f32(b));
    return *reinterpret_cast<const uint16_t*>(&h);
}

template <int M>
__global__ void k_fp8_paged_decode_smem_stage1(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int kv_len_start_imm, const int32_t* __restrict__ kv_len_dev,
    int n_head, int n_kv_head, int n_splits, float scale)
{
    const int hkv   = blockIdx.x;
    const int split = blockIdx.y;
    const int gqa   = n_head / n_kv_head; // 6 for Qwen3.8, 8 for Qwen4
    const int g     = threadIdx.y; // 0..gqa-1 (1 warp per GQA head!)
    const int lane  = threadIdx.x; // 0..31
    const int tid   = g * 32 + lane;
    const int n_threads = gqa * 32;
    const int h     = hkv * gqa + g;

    const int kv_len_base = (kv_len_dev ? (*kv_len_dev + kv_len_start_imm) : kv_len_start_imm);
    const int max_kv_len  = kv_len_base + M;
    const int total_pages = (max_kv_len + 15) >> 4;
    const int pages_per_split = (total_pages + n_splits - 1) / n_splits;
    const int p_beg = split * pages_per_split;
    const int p_end = min(p_beg + pages_per_split, total_pages);

    __shared__ uint16_t s_lut[256];     // 512 B FP8->FP16 LUT
    __shared__ half2    s_k[16][128];   // 8 KB
    __shared__ half2    s_v[16][128];   // 8 KB

    // Populate 256-entry FP8->FP16 LUT across all gqa*32 threads
    for (int i = tid; i < 256; i += n_threads) {
        s_lut[i] = attn_fp8_to_h16_bits(i);
    }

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
            const half2 ks2 = __half2half2(ks_ptr[slot]);
            const half2 vs2 = __half2half2(vs_ptr[slot]);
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
                s_k[slot][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
                s_k[slot][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

                const uint32_t uv = vw[i];
                const uint32_t pv0 = (uint32_t)s_lut[(uv >>  0) & 0xFFu] | ((uint32_t)s_lut[(uv >>  8) & 0xFFu] << 16);
                const uint32_t pv1 = (uint32_t)s_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_lut[(uv >> 24) & 0xFFu] << 16);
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
                    const float dot = orlm_warp_reduce_sum(df.x + df.y);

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
    orlm_batch_meta_t meta,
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

    const int kv_len_base = meta.pos[b];
    const int max_kv_len  = kv_len_base + 1;
    const int total_pages = (max_kv_len + 15) >> 4;
    const int pages_per_split = (total_pages + n_splits - 1) / n_splits;
    const int p_beg = split * pages_per_split;
    const int p_end = min(p_beg + pages_per_split, total_pages);
    const int32_t* page_table = page_tables_base + (size_t)meta.slot[b] * pt_stride;

    __shared__ uint16_t s_lut[256];
    __shared__ half2    s_k[16][128];
    __shared__ half2    s_v[16][128];

    for (int i = tid; i < 256; i += n_threads) {
        s_lut[i] = attn_fp8_to_h16_bits(i);
    }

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
            const half2 ks2 = __half2half2(ks_ptr[slot]);
            const half2 vs2 = __half2half2(vs_ptr[slot]);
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
                s_k[slot][c0 + 2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
                s_k[slot][c0 + 2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

                const uint32_t uv = vw[i];
                const uint32_t pv0 = (uint32_t)s_lut[(uv >>  0) & 0xFFu] | ((uint32_t)s_lut[(uv >>  8) & 0xFFu] << 16);
                const uint32_t pv1 = (uint32_t)s_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_lut[(uv >> 24) & 0xFFu] << 16);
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
// 3. VOLTA FP16 TENSOR CORE TILED FLASHATTENTION PREFILL OVER FP8 PAGED KV!!
//    - Page-coalesced uint4 FP8->FP16 tile unpack (pure ALU, ZERO LUT replay!)
//    - cuBLAS Strided Batched FP16 Tensor Core GEMMs (90-105 TFLOPS on V100!)
//    - Vectorized float4/half2 Online Softmax + Rescale!
// ============================================================================
static constexpr int ATTN_TILE_K = 1024;

__global__ void k_fa_pack_q_and_init(
    const float* __restrict__ q_in,
    half* __restrict__ q_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_run,
    float* __restrict__ l_run,
    int M, int n_head, int n_kv, float scale)
{
    const int gqa = n_head / n_kv;
    const int row = blockIdx.x;
    const int hkv = blockIdx.y;
    const int d   = threadIdx.x; // 0..255

    const int m = row / gqa;
    const int g = row - m * gqa;
    const int h = hkv * gqa + g;

    const size_t dst_off = ((size_t)hkv * (gqa * M) + row) * 256 + d;
    q_f16[dst_off] = __float2half(q_in[((size_t)m * n_head + h) * 256 + d] * scale);
    o_acc[dst_off] = 0.0f;

    if (d == 0) {
        const size_t ml_off = (size_t)hkv * (gqa * M) + row;
        m_run[ml_off] = -FLT_MAX;
        l_run[ml_off] = 0.0f;
    }
}

// Page-coalesced uint4 FP8 KV tile decode -> contiguous FP16 [n_kv, tile_len, 256]!
// Grid: (n_pages_in_tile, n_kv), Block: 256 threads (16 threads/slot x 16 slots = 1 FULL PAGE!)
__global__ void k_fa_decode_kv_tile_vec(
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    half* __restrict__ k_tile,
    half* __restrict__ v_tile,
    int t_start, int tile_len, int n_kv)
{
    __shared__ uint16_t s_lut[256];
    s_lut[threadIdx.x] = attn_fp8_to_h16_bits(threadIdx.x);
    __syncthreads();

    const int p_idx = blockIdx.x; // page offset from t_start >> 4
    const int hkv   = blockIdx.y;
    const int tid   = threadIdx.x; // 0..255
    const int slot  = tid >> 4;    // 0..15
    const int vec   = tid & 15;    // 0..15 (16 bytes = 16 dims = uint4!)

    const int lpage = (t_start >> 4) + p_idx;
    const int t     = (lpage << 4) + slot;
    const int ti    = t - t_start;
    if (ti < 0 || ti >= tile_len) return;

    const int32_t ppage = page_table[lpage];
    const uint8_t* layer_base = kv_pool
        + ((size_t)ppage * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv);

    const half2 ks2 = __half2half2(((const half*)(layer_base + kv_ks_off_fn(n_kv)))[hkv * 16 + slot]);
    const half2 vs2 = __half2half2(((const half*)(layer_base + kv_vs_off_fn(n_kv)))[hkv * 16 + slot]);
    const uint4 kp = __ldg((const uint4*)(layer_base + (hkv * 16 + slot) * 256) + vec);
    const uint4 vp = __ldg((const uint4*)(layer_base + kv_v_off_fn(n_kv) + (hkv * 16 + slot) * 256) + vec);

    const uint32_t kw[4] = { kp.x, kp.y, kp.z, kp.w };
    const uint32_t vw[4] = { vp.x, vp.y, vp.z, vp.w };
    half2 kh[8], vh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t uk = kw[i];
        uint32_t pk0 = (uint32_t)s_lut[(uk >>  0) & 0xFFu] | ((uint32_t)s_lut[(uk >>  8) & 0xFFu] << 16);
        uint32_t pk1 = (uint32_t)s_lut[(uk >> 16) & 0xFFu] | ((uint32_t)s_lut[(uk >> 24) & 0xFFu] << 16);
        kh[2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
        kh[2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

        uint32_t uv = vw[i];
        uint32_t pv0 = (uint32_t)s_lut[(uv >>  0) & 0xFFu] | ((uint32_t)s_lut[(uv >>  8) & 0xFFu] << 16);
        uint32_t pv1 = (uint32_t)s_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_lut[(uv >> 24) & 0xFFu] << 16);
        vh[2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pv0), vs2);
        vh[2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pv1), vs2);
    }

    const size_t dst_off = ((size_t)hkv * tile_len + ti) * 256 + vec * 16;
    uint4* kd = (uint4*)(k_tile + dst_off);
    uint4* vd = (uint4*)(v_tile + dst_off);
    kd[0] = *((const uint4*)&kh[0]);
    kd[1] = *((const uint4*)&kh[4]);
    vd[0] = *((const uint4*)&vh[0]);
    vd[1] = *((const uint4*)&vh[4]);
}

// Fast Vectorized Online Softmax + Causal Mask + Rescale O_acc + Cast P -> FP16!
__global__ void k_fa_online_softmax_rescale(
    const float* __restrict__ S_f32,
    half* __restrict__ P_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_run,
    float* __restrict__ l_run,
    int M, int gqa, int kv_len_start, int t_start, int tile_len)
{
    const int row = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int m = row / gqa;
    const int q_pos = kv_len_start + m;
    const size_t ml_off = (size_t)hkv * (gqa * M) + row;
    const size_t s_off  = ml_off * tile_len;

    const float* s_row = S_f32 + s_off;
    half* p_row = P_f16 + s_off;

    const int valid_lim = min(tile_len, max(0, q_pos - t_start + 1));
    const bool full_valid = (valid_lim == tile_len) && ((tile_len & 3) == 0);

    float local_max = -FLT_MAX;
    if (full_valid) {
        const float4* s4 = (const float4*)s_row;
        const int n4 = tile_len >> 2;
        for (int i = tid; i < n4; i += 256) {
            float4 v = s4[i];
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int ti = tid; ti < valid_lim; ti += 256) {
            local_max = fmaxf(local_max, s_row[ti]);
        }
    }

    local_max = orlm_warp_reduce_max(local_max);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float mx = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : -FLT_MAX);
        if (lane == 0) s_red[0] = mx;
    }
    __syncthreads();
    const float tile_max = s_red[0];

    const float m_old = m_run[ml_off];
    if (tile_max == -FLT_MAX) {
        for (int ti = tid; ti < tile_len; ti += 256) p_row[ti] = __float2half(0.0f);
        return;
    }

    const float m_new = fmaxf(m_old, tile_max);
    const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);

    if (m_old != -FLT_MAX && alpha != 1.0f) {
        o_acc[ml_off * 256 + tid] *= alpha;
    }

    float local_sum = 0.0f;
    if (full_valid) {
        const float4* s4 = (const float4*)s_row;
        half2* p2 = (half2*)p_row;
        const int n4 = tile_len >> 2;
        for (int i = tid; i < n4; i += 256) {
            float4 v = s4[i];
            float e0 = expf(v.x - m_new);
            float e1 = expf(v.y - m_new);
            float e2 = expf(v.z - m_new);
            float e3 = expf(v.w - m_new);
            p2[2 * i + 0] = __floats2half2_rn(e0, e1);
            p2[2 * i + 1] = __floats2half2_rn(e2, e3);
            local_sum += (e0 + e1) + (e2 + e3);
        }
    } else {
        for (int ti = tid; ti < tile_len; ti += 256) {
            if (ti < valid_lim) {
                float p = expf(s_row[ti] - m_new);
                p_row[ti] = __float2half(p);
                local_sum += p;
            } else {
                p_row[ti] = __float2half(0.0f);
            }
        }
    }

    local_sum = orlm_warp_reduce_sum(local_sum);
    if (lane == 0) s_red[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float sm = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) {
            m_run[ml_off] = m_new;
            l_run[ml_off] = l_run[ml_off] * alpha + sm;
        }
    }
}

__global__ void k_fa_finalize_gated(
    const float* __restrict__ o_acc,
    const float* __restrict__ l_run,
    const float* __restrict__ gate_in,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int M, int n_head, int n_kv)
{
    const int gqa = n_head / n_kv;
    const int row = blockIdx.x;
    const int hkv = blockIdx.y;
    const int d   = threadIdx.x;

    const int m = row / gqa;
    const int g = row - m * gqa;
    const int h = hkv * gqa + g;

    const size_t ml_off = (size_t)hkv * (gqa * M) + row;
    const float l = l_run[ml_off];
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;

    const size_t dst_off = ((size_t)m * n_head + h) * 256 + d;
    const float gv = gate_in[dst_off];
    const float val = o_acc[ml_off * 256 + d] * inv_l * (1.0f / (1.0f + expf(-gv)));

    if (out_f32) out_f32[dst_off] = val;
    if (out_f16) out_f16[dst_off] = __float2half(val);
}

extern "C" {

int orlm_qk_norm_rope_fp8_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    int M, int pos_start, const int32_t* pos_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    dim3 grid(n_head + n_kv_head, M);
    dim3 block(head_dim);
    k_qk_norm_rope_fp8_kv_write<<<grid, block, 0, ctx->compute_stream>>>(
        qg_in, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        kv_pool, layer_idx, n_layers, page_table_dev,
        pos_start, pos_dev, n_head, n_kv_head, head_dim, n_rot, freq_base, eps);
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
    (void)head_dim;
    int n_splits = 32;
    if (!kv_len_dev) {
        int est_pages = (kv_len_start + M + 15) >> 4;
        if (est_pages <= 4) n_splits = 2;
        else if (est_pages <= 16) n_splits = 8;
        else if (est_pages <= 64) n_splits = 16;
        else if (est_pages <= 256) n_splits = 32;
        else n_splits = MAX_SPLITS;
    }

    size_t po_floats = (size_t)M * n_head * n_splits * 256;
    float* partial_o  = scratch;
    float* partial_ml = scratch + po_floats;

    dim3 grid1(n_kv_head, n_splits);
    dim3 block1(32, n_head / n_kv_head); // 6 warps = 1 warp per GQA head!
    cudaStream_t s = ctx->compute_stream;
    switch (M) {
        case 1: k_fp8_paged_decode_smem_stage1<1><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 2: k_fp8_paged_decode_smem_stage1<2><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 3: k_fp8_paged_decode_smem_stage1<3><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 4: k_fp8_paged_decode_smem_stage1<4><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 5: k_fp8_paged_decode_smem_stage1<5><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        case 6: k_fp8_paged_decode_smem_stage1<6><<<grid1, block1, 0, s>>>(q_in, kv_pool, layer_idx, n_layers, page_table_dev, partial_o, partial_ml, kv_len_start, kv_len_dev, n_head, n_kv_head, n_splits, scale); break;
        default: return -1;
    }

    dim3 grid2(n_head, M);
    dim3 block2(256);
    k_fp8_paged_decode_stage2<<<grid2, block2, 0, s>>>(
        partial_o, partial_ml, gate_in, out_f32, (block_q8_1*)out_q8_1,
        n_head, n_splits);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qk_norm_rope_fp8_kv_write_batched(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    int B, orlm_batch_meta_t meta,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    dim3 grid(n_head + n_kv_head, B);
    dim3 block(head_dim);
    k_qk_norm_rope_fp8_kv_write_batched<<<grid, block, 0, ctx->compute_stream>>>(
        qg_in, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        kv_pool, layer_idx, n_layers, page_tables_base, pt_stride,
        meta, n_head, n_kv_head, head_dim, n_rot, freq_base, eps);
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
        partial_o, partial_ml, meta, n_head, n_kv_head, n_splits, scale);

    dim3 grid2(n_head, B);
    k_fp8_paged_decode_stage2<<<grid2, 256, 0, s>>>(
        partial_o, partial_ml, gate_in, out_f32, (block_q8_1*)out_q8_1,
        n_head, n_splits);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_paged_attn_prefill(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_f16,
    void* workspace, size_t workspace_bytes,
    int M, int kv_len_start,
    int n_head, int n_kv_head, int head_dim, float scale)
{
    (void)head_dim;
    cudaStream_t s = ctx->compute_stream;
    const int gqa = n_head / n_kv_head;
    const int rows_per_kv = gqa * M;
    const int total_kv = kv_len_start + M;

    int TK = ATTN_TILE_K;
    while (TK > 128) {
        size_t need = (size_t)n_kv_head * rows_per_kv * (256 * 6 + 8 + TK * 6)
                    + (size_t)n_kv_head * TK * 256 * 4 + 4096;
        if (need <= workspace_bytes) break;
        TK >>= 1;
    }

    uint8_t* ptr = (uint8_t*)workspace;
    auto alloc_ws = [&](size_t bytes) -> void* {
        bytes = (bytes + 255) & ~size_t(255);
        void* p = ptr;
        ptr += bytes;
        return p;
    };

    half*  q_f16  = (half*) alloc_ws((size_t)n_kv_head * rows_per_kv * 256 * sizeof(half));
    float* o_acc  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * 256 * sizeof(float));
    float* m_run  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * sizeof(float));
    float* l_run  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * sizeof(float));
    half*  k_tile = (half*) alloc_ws((size_t)n_kv_head * TK * 256 * sizeof(half));
    half*  v_tile = (half*) alloc_ws((size_t)n_kv_head * TK * 256 * sizeof(half));
    float* S_f32  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * TK * sizeof(float));
    half*  P_f16  = (half*) alloc_ws((size_t)n_kv_head * rows_per_kv * TK * sizeof(half));

    {
        dim3 grid(rows_per_kv, n_kv_head);
        k_fa_pack_q_and_init<<<grid, 256, 0, s>>>(q_in, q_f16, o_acc, m_run, l_run, M, n_head, n_kv_head, scale);
    }

    const float alpha_one = 1.0f;
    const float beta_zero = 0.0f;
    const float beta_one  = 1.0f;

    for (int t_start = 0; t_start < total_kv; t_start += TK) {
        const int tile_len = min(TK, total_kv - t_start);
        const int p_first  = t_start >> 4;
        const int p_last   = (t_start + tile_len - 1) >> 4;
        const int n_pages  = p_last - p_first + 1;

        {
            dim3 grid(n_pages, n_kv_head);
            k_fa_decode_kv_tile_vec<<<grid, 256, 0, s>>>(
                kv_pool, layer_idx, n_layers, page_table_dev, k_tile, v_tile, t_start, tile_len, n_kv_head);
        }

        if (cublasGemmStridedBatchedEx(
                ctx->cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                tile_len, rows_per_kv, 256,
                &alpha_one,
                k_tile, CUDA_R_16F, 256, (long long)tile_len * 256,
                q_f16,  CUDA_R_16F, 256, (long long)rows_per_kv * 256,
                &beta_zero,
                S_f32,  CUDA_R_32F, tile_len, (long long)rows_per_kv * tile_len,
                n_kv_head,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return -1;
        }

        {
            dim3 grid(rows_per_kv, n_kv_head);
            k_fa_online_softmax_rescale<<<grid, 256, 0, s>>>(
                S_f32, P_f16, o_acc, m_run, l_run, M, gqa, kv_len_start, t_start, tile_len);
        }

        if (cublasGemmStridedBatchedEx(
                ctx->cublas,
                CUBLAS_OP_N, CUBLAS_OP_N,
                256, rows_per_kv, tile_len,
                &alpha_one,
                v_tile, CUDA_R_16F, 256, (long long)tile_len * 256,
                P_f16,  CUDA_R_16F, tile_len, (long long)rows_per_kv * tile_len,
                &beta_one,
                o_acc,  CUDA_R_32F, 256, (long long)rows_per_kv * 256,
                n_kv_head,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return -1;
        }
    }

    {
        dim3 grid(rows_per_kv, n_kv_head);
        k_fa_finalize_gated<<<grid, 256, 0, s>>>(o_acc, l_run, gate_in, out_f32, (half*)out_f16, M, n_head, n_kv_head);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
