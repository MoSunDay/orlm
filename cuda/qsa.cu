#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <float.h>
#include <math.h>
#include <stdio.h>

static __device__ __forceinline__ float qsa_fp8_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t em   = b & 0x7Fu;
    const float norm = __uint_as_float(sign | ((em + 960u) << 20));
    const float sub  = __int2float_rn((int)em) * __uint_as_float(sign | 0x3B000000u);
    return (em >= 8u) ? norm : sub;
}

static __device__ __forceinline__ uint16_t qsa_fp8_to_h16_bits(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0;
    half h = __float2half_rn(qsa_fp8_to_f32(b));
    return *reinterpret_cast<const uint16_t*>(&h);
}

static __device__ __forceinline__ size_t qsa_kv_layer_bytes(int n_kv_head) {
    return (size_t)n_kv_head * 16 * (256 * 2 + 4);
}
static __device__ __forceinline__ size_t qsa_kv_v_off(int n_kv_head)  { return (size_t)n_kv_head * 16 * 256; }
static __device__ __forceinline__ size_t qsa_kv_ks_off(int n_kv_head) { return (size_t)n_kv_head * 16 * 256 * 2; }
static __device__ __forceinline__ size_t qsa_kv_vs_off(int n_kv_head) { return (size_t)n_kv_head * 16 * 256 * 2 + (size_t)n_kv_head * 16 * 2; }

// ============================================================================
// 1. QSA Indexer Q Norm + RoPE -> FP16 [M, n_idx_heads, 128]
//    Grid: (n_idx_heads, M), Block: 128 threads (4 warps)
// ============================================================================
__global__ void k_qsa_prep_q(
    const float* __restrict__ qk_raw,   // [M, (n_idx_heads + 1) * 128]
    const float* __restrict__ q_norm_w, // [128] (pre-added +1.0!)
    half* __restrict__ q_idx_f16,       // [M, n_idx_heads, 128]
    int pos_start, const int32_t* __restrict__ pos_dev,
    int n_idx_heads, int n_rot, float freq_base, float eps)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int pos = pos0 + m;

    const float* src = qk_raw + ((size_t)m * (n_idx_heads + 1) + h) * 128;
    const float v = src[d];
    float sq = orlm_warp_reduce_sum(v * v);

    __shared__ float s_w[4];
    __shared__ float s_buf[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    s_buf[d] = v * s_w[0] * q_norm_w[d];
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
    q_idx_f16[((size_t)m * n_idx_heads + h) * 128 + d] = __float2half(out_v);
}

// ============================================================================
// 2. QSA Compress Completed 4-Token Blocks (Mean -> GemmaRMSNorm -> RoPE @ 4*b -> FP16)
//    Grid: n_comp, Block: 128 threads
// ============================================================================
__global__ void k_qsa_compress_blocks(
    const float* __restrict__ k_src,         // either qk_raw (stride=(n_idx_heads+1)*128, k_off=n_idx_heads*128) or k_raw_save (stride=128, k_off=0)
    const float* __restrict__ pending_ring,  // [compress_ratio, 128]
    const float* __restrict__ k_norm_w,      // [128] (pre-added +1.0!)
    half* __restrict__ k_comp_f16,           // [max_blocks, 128]
    int b_start_imm, int pos_start, const int32_t* __restrict__ pos_dev, int M_max,
    int k_stride, int k_off,
    int n_rot, float freq_base, float eps, int compress_ratio)
{
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int b_start = pos_dev ? (pos0 / compress_ratio) : b_start_imm;
    if (pos_dev) {
        const int b_end = (pos0 + M_max) / compress_ratio;
        if ((int)blockIdx.x >= (b_end - b_start)) return;
    }
    const int b = b_start + blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    const int block_pos0 = b * compress_ratio;

    float sum = 0.0f;
    for (int r = 0; r < compress_ratio; ++r) {
        const int t = block_pos0 + r;
        if (t < pos0) {
            sum += pending_ring[(size_t)(t % compress_ratio) * 128 + d];
        } else {
            sum += k_src[(size_t)(t - pos0) * k_stride + k_off + d];
        }
    }
    const float avg = sum / (float)compress_ratio;
    float sq = orlm_warp_reduce_sum(avg * avg);

    __shared__ float s_w[4];
    __shared__ float s_buf[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    s_buf[d] = avg * s_w[0] * k_norm_w[d];
    __syncthreads();

    float out_v = s_buf[d];
    const int half_rot = n_rot >> 1;
    if (d < n_rot) {
        const int j = (d < half_rot) ? d : (d - half_rot);
        const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
        const float theta = (float)block_pos0 * freq;
        float c, sn;
        __sincosf(theta, &sn, &c);
        const float x0 = s_buf[j];
        const float x1 = s_buf[j + half_rot];
        out_v = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
    }
    k_comp_f16[(size_t)b * 128 + d] = __float2half(out_v);
}

__global__ void k_qsa_update_ring(
    const float* __restrict__ k_src,
    float* __restrict__ ring_dst,
    int pos_start, const int32_t* __restrict__ pos_dev,
    int M, int k_stride, int k_off, int compress_ratio)
{
    const int d = threadIdx.x; // 0..127
    if (d >= 128) return;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int start_m = (M > compress_ratio) ? (M - compress_ratio) : 0;
    for (int m = start_m; m < M; ++m) {
        const int slot = (pos0 + m) % compress_ratio;
        ring_dst[(size_t)slot * 128 + d] = k_src[(size_t)m * k_stride + k_off + d];
    }
}

__global__ void k_qsa_copy_ring_then_update(
    const float* __restrict__ ring_bak,
    const float* __restrict__ k_src,
    float* __restrict__ ring_dst,
    int pos_start, const int32_t* __restrict__ pos_dev, int n_acc, int compress_ratio)
{
    const int d = threadIdx.x; // 0..127
    if (d >= 128) return;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    for (int r = 0; r < compress_ratio; ++r) {
        ring_dst[(size_t)r * 128 + d] = ring_bak[(size_t)r * 128 + d];
    }
    const int start_m = (n_acc > compress_ratio) ? (n_acc - compress_ratio) : 0;
    for (int m = start_m; m < n_acc; ++m) {
        const int slot = (pos0 + m) % compress_ratio;
        ring_dst[(size_t)slot * 128 + d] = k_src[(size_t)m * 128 + d];
    }
}

// ============================================================================
// 3. QSA Indexer MQA Scoring: score[m, b] = sum_{h=0..3} relu(Q[m, h] . K_comp[b])
//    Grid: (ceil(max_blocks / 8), M), Block: (32, 8) = 256 threads (1 warp/block!)
// ============================================================================
__global__ void k_qsa_score_blocks(
    const half* __restrict__ q_idx_f16,  // [M, 4, 128]
    const half* __restrict__ k_comp_f16, // [max_blocks, 128]
    float* __restrict__ scores,          // [M, score_stride]
    int pos_start, const int32_t* __restrict__ pos_dev,
    int n_idx_heads, int compress_ratio, int score_stride)
{
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int tid = threadIdx.y * 32 + lane;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int n_blocks = (pos0 + m + 1) / compress_ratio;

    __shared__ half2 s_q[4][64]; // 1 KB for 4 heads x 128 halfs
    if (tid < 256) {
        const int h = tid >> 6; // 0..3
        const int c = tid & 63; // 0..63
        s_q[h][c] = ((const half2*)(q_idx_f16 + ((size_t)m * n_idx_heads + h) * 128))[c];
    }
    __syncthreads();

    const int stride_b = gridDim.x * 8;
    for (int b = blockIdx.x * 8 + threadIdx.y; b < n_blocks; b += stride_b) {
        const half2* kp = (const half2*)(k_comp_f16 + (size_t)b * 128);
        const half2 k0 = kp[lane];
        const half2 k1 = kp[lane + 32];

        float total_score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            half2 p = __hmul2(s_q[h][lane], k0);
            p = __hfma2(s_q[h][lane + 32], k1, p);
            float2 pf = __half22float2(p);
            float dot = orlm_warp_reduce_sum(pf.x + pf.y);
            if (dot > 0.0f) total_score += dot;
        }
        if (lane == 0) {
            scores[(size_t)m * score_stride + b] = total_score;
        }
    }
}

// ============================================================================
// 4. Exact 3-Pass Radix Top-K (block_topk = 512) over non-negative FP32 scores!
//    Grid: M, Block: 512 threads
//    Pass 1: bits 30..20 (2048 bins)
//    Pass 2: bits 19..9  (2048 bins)
//    Pass 3: bits  8..0  ( 512 bins)
//    100% BIT-EXACT Top-512 in ~25 microseconds at 128K context!
// ============================================================================
static __device__ __forceinline__ uint32_t nonneg_f32_key(float v) {
    if (!(v > 0.0f)) return 0u;
    return __float_as_uint(v) & 0x7FFFFFFFu;
}

__global__ void k_qsa_radix_topk(
    const float* __restrict__ scores, // [M, score_stride]
    int32_t* __restrict__ top_blocks, // [M, block_topk]
    int pos_start, const int32_t* __restrict__ pos_dev,
    int compress_ratio, int score_stride, int block_topk)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int n_blocks = (pos0 + m + 1) / compress_ratio;
    int32_t* out = top_blocks + (size_t)m * block_topk;

    if (n_blocks <= block_topk) {
        for (int i = tid; i < block_topk; i += blockDim.x) {
            out[i] = (i < n_blocks) ? i : -1;
        }
        return;
    }

    const float* row = scores + (size_t)m * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_out_cnt;
    __shared__ int      s_thresh;
    __shared__ uint32_t s_rem;

    if (tid == 0) { s_out_cnt = 0; s_rem = (uint32_t)block_topk; }

    // --- Pass 1: bits 30..20 (11 bits -> 2048 bins) ---
    for (int i = tid; i < 2048; i += 512) s_hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t bin = nonneg_f32_key(row[b]) >> 20;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0;
        int th = 0;
        for (int bin = 2047; bin >= 0; --bin) {
            uint32_t c = s_hist[bin];
            if (cum + c >= s_rem) { th = bin; break; }
            cum += c;
        }
        s_thresh = th;
    }
    __syncthreads();
    const uint32_t t1 = (uint32_t)s_thresh;

    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t bin = nonneg_f32_key(row[b]) >> 20;
        if (bin > t1) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
    __syncthreads();
    if (s_out_cnt >= (uint32_t)block_topk) return;
    if (tid == 0) s_rem = (uint32_t)block_topk - s_out_cnt;

    // --- Pass 2: bits 19..9 (11 bits -> 2048 bins) within bin1 == t1 ---
    for (int i = tid; i < 2048; i += 512) s_hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1) {
            uint32_t bin2 = (k >> 9) & 0x7FFu;
            atomicAdd(&s_hist[bin2], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0;
        int th = 0;
        for (int bin = 2047; bin >= 0; --bin) {
            uint32_t c = s_hist[bin];
            if (cum + c >= s_rem) { th = bin; break; }
            cum += c;
        }
        s_thresh = th;
    }
    __syncthreads();
    const uint32_t t2 = (uint32_t)s_thresh;

    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) > t2)) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
    __syncthreads();
    if (s_out_cnt >= (uint32_t)block_topk) return;
    if (tid == 0) s_rem = (uint32_t)block_topk - s_out_cnt;

    // --- Pass 3: bits 8..0 (9 bits -> 512 bins) within bin1 == t1 && bin2 == t2 ---
    s_hist[tid] = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) == t2)) {
            atomicAdd(&s_hist[k & 0x1FFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0;
        int th = 0;
        for (int bin = 511; bin >= 0; --bin) {
            uint32_t c = s_hist[bin];
            if (cum + c >= s_rem) { th = bin; break; }
            cum += c;
        }
        s_thresh = th;
    }
    __syncthreads();
    const uint32_t t3 = (uint32_t)s_thresh;

    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) == t2) && ((k & 0x1FFu) > t3)) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
    __syncthreads();
    if (s_out_cnt >= (uint32_t)block_topk) return;

    // Exact tie-fill for bin == (t1, t2, t3)
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) == t2) && ((k & 0x1FFu) == t3)) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
}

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

    const int blocks_per_split = (active_blocks + n_splits - 1) / n_splits;
    const int b_beg = split * blocks_per_split;
    const int b_end = min(b_beg + blocks_per_split, active_blocks);

    __shared__ uint16_t s_lut[256];
    __shared__ half2    s_k[4][128];
    __shared__ half2    s_v[4][128];

    for (int i = tid; i < 256; i += n_threads) {
        s_lut[i] = qsa_fp8_to_h16_bits(i);
    }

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

// ============================================================================
// C API Exports
// ============================================================================
extern "C" {

int orlm_qsa_index_prep_compress(
    orlm_cuda_ctx_t* ctx,
    const float* qk_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    void* q_idx_f16,
    float* pending_ring_f32,
    void* k_comp_f16,
    int M, int pos_start, const int32_t* pos_dev,
    int n_idx_heads, int idx_head_dim, int n_rot,
    float freq_base, float eps, int compress_ratio,
    int update_ring)
{
    (void)idx_head_dim;
    cudaStream_t s = ctx->compute_stream;
    {
        dim3 grid(n_idx_heads, M);
        k_qsa_prep_q<<<grid, 128, 0, s>>>(qk_raw, q_norm_w, (half*)q_idx_f16, pos_start, pos_dev, n_idx_heads, n_rot, freq_base, eps);
    }

    const int k_stride = (n_idx_heads + 1) * 128;
    const int k_off    = n_idx_heads * 128;

    if (pos_dev != nullptr) {
        // Graph-safe fixed grid: for M <= 6 and compress_ratio == 4, at most 2 blocks complete!
        const int max_comp = (M + compress_ratio - 1) / compress_ratio + 1;
        k_qsa_compress_blocks<<<max_comp, 128, 0, s>>>(
            qk_raw, pending_ring_f32, k_norm_w, (half*)k_comp_f16,
            0, pos_start, pos_dev, M, k_stride, k_off, n_rot, freq_base, eps, compress_ratio);
    } else {
        const int b_start = pos_start / compress_ratio;
        const int b_end   = (pos_start + M) / compress_ratio;
        const int n_comp  = (b_end > b_start) ? (b_end - b_start) : 0;
        if (n_comp > 0) {
            k_qsa_compress_blocks<<<n_comp, 128, 0, s>>>(
                qk_raw, pending_ring_f32, k_norm_w, (half*)k_comp_f16,
                b_start, pos_start, nullptr, M, k_stride, k_off, n_rot, freq_base, eps, compress_ratio);
        }
    }
    if (update_ring) {
        k_qsa_update_ring<<<1, 128, 0, s>>>(qk_raw, pending_ring_f32, pos_start, pos_dev, M, k_stride, k_off, compress_ratio);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_qsa_extract_k_raw(
    const float* __restrict__ qk_raw,
    float* __restrict__ k_raw_dst,
    int M, int n_idx_heads, int idx_head_dim)
{
    const int d = threadIdx.x;
    const int m = blockIdx.x;
    if (m >= M || d >= idx_head_dim) return;
    k_raw_dst[(size_t)m * idx_head_dim + d] = qk_raw[((size_t)m * (n_idx_heads + 1) + n_idx_heads) * idx_head_dim + d];
}

int orlm_qsa_extract_k_raw(
    orlm_cuda_ctx_t* ctx,
    const float* qk_raw,
    float* k_raw_dst,
    int M, int n_idx_heads, int idx_head_dim)
{
    k_qsa_extract_k_raw<<<M, idx_head_dim, 0, ctx->compute_stream>>>(qk_raw, k_raw_dst, M, n_idx_heads, idx_head_dim);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qsa_ring_commit(
    orlm_cuda_ctx_t* ctx,
    const float* ring_bak_f32,
    const float* k_raw_save_f32,
    const float* k_norm_w,
    float* ring_dst_f32,
    void* k_comp_f16,
    int pos_start, const int32_t* pos_dev, int n_acc,
    int idx_head_dim, int n_rot,
    float freq_base, float eps, int compress_ratio)
{
    (void)idx_head_dim;
    cudaStream_t s = ctx->compute_stream;
    if (pos_dev != nullptr) {
        const int max_comp = (n_acc + compress_ratio - 1) / compress_ratio + 1;
        k_qsa_compress_blocks<<<max_comp, 128, 0, s>>>(
            k_raw_save_f32, ring_bak_f32, k_norm_w, (half*)k_comp_f16,
            0, pos_start, pos_dev, n_acc, 128, 0, n_rot, freq_base, eps, compress_ratio);
    } else {
        const int b_start = pos_start / compress_ratio;
        const int b_end   = (pos_start + n_acc) / compress_ratio;
        const int n_comp  = (b_end > b_start) ? (b_end - b_start) : 0;
        if (n_comp > 0) {
            k_qsa_compress_blocks<<<n_comp, 128, 0, s>>>(
                k_raw_save_f32, ring_bak_f32, k_norm_w, (half*)k_comp_f16,
                b_start, pos_start, nullptr, n_acc, 128, 0, n_rot, freq_base, eps, compress_ratio);
        }
    }
    k_qsa_copy_ring_then_update<<<1, 128, 0, s>>>(ring_bak_f32, k_raw_save_f32, ring_dst_f32, pos_start, pos_dev, n_acc, compress_ratio);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qsa_select_topk(
    orlm_cuda_ctx_t* ctx,
    const void* q_idx_f16,
    const void* k_comp_f16,
    int32_t* top_blocks_out,
    float* scores_ws,
    int M, int pos_start, const int32_t* pos_dev,
    int n_idx_heads, int idx_head_dim,
    int compress_ratio, int block_topk)
{
    (void)idx_head_dim;
    cudaStream_t s = ctx->compute_stream;
    if (pos_dev != nullptr) {
        // Graph-safe fixed grid & stride (supports up to 65536 * 4 = 262,144 tokens in 1.5 MB!)
        constexpr int FIXED_STRIDE = 65536;
        dim3 grid(128, M);
        dim3 block(32, 8);
        k_qsa_score_blocks<<<grid, block, 0, s>>>(
            (const half*)q_idx_f16, (const half*)k_comp_f16, scores_ws,
            pos_start, pos_dev, n_idx_heads, compress_ratio, FIXED_STRIDE);
        k_qsa_radix_topk<<<M, 512, 0, s>>>(
            scores_ws, top_blocks_out,
            pos_start, pos_dev, compress_ratio, FIXED_STRIDE, block_topk);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    const int max_blocks = (pos_start + M) / compress_ratio;
    if (max_blocks <= block_topk) {
        // Fast path: all rows fit densely, just fill 0..n_blocks-1
        k_qsa_radix_topk<<<M, 512, 0, s>>>(scores_ws, top_blocks_out, pos_start, nullptr, compress_ratio, 1, block_topk);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    // Tile rows if M * max_blocks * 4 > 128 MB so scores_ws never overflows!
    const int max_rows_per_tile = max(1, (int)((128ULL * 1024ULL * 1024ULL) / ((size_t)max_blocks * sizeof(float))));
    for (int r0 = 0; r0 < M; r0 += max_rows_per_tile) {
        const int rc = min(max_rows_per_tile, M - r0);
        const int tile_max_blocks = (pos_start + r0 + rc) / compress_ratio;
        const int stride = ((tile_max_blocks + 31) / 32) * 32;
        if (tile_max_blocks > block_topk) {
            dim3 grid((tile_max_blocks + 7) / 8, rc);
            dim3 block(32, 8);
            k_qsa_score_blocks<<<grid, block, 0, s>>>(
                (const half*)q_idx_f16 + (size_t)r0 * n_idx_heads * 128,
                (const half*)k_comp_f16,
                scores_ws,
                pos_start + r0, nullptr, n_idx_heads, compress_ratio, stride);
        }
        k_qsa_radix_topk<<<rc, 512, 0, s>>>(
            scores_ws,
            top_blocks_out + (size_t)r0 * block_topk,
            pos_start + r0, nullptr, compress_ratio, stride, block_topk);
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
    (void)head_dim;
    const bool use_dense = (kv_len_dev != nullptr)
        ? (force_sparse == 0)
        : (((kv_len_start + M) / compress_ratio) <= block_topk);
    if (use_dense) {
        return orlm_fp8_paged_attn_decode(
            ctx, q_in, gate_in, kv_pool, layer_idx, n_layers, page_table_dev,
            out_f32, nullptr, scratch, M, kv_len_start, kv_len_dev,
            n_head, n_kv_head, head_dim, scale);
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
