#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <stdio.h>
#include <math.h>

// ============================================================================
// 1. Causal Depthwise Conv1D (d_conv = 4) + SiLU + Conv State Update
//    conv_w layout in GGUF: [conv_dim, 4] (row c has 4 contiguous taps)
//    conv_state layout:     [3, conv_dim] (t-3, t-2, t-1)
//    qkv_in / qkv_out:      [M, conv_dim]
// ============================================================================
__global__ void k_gdn_conv1d_silu(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    int M, int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= conv_dim || t >= M) return;

    const float4 w = ((const float4*)conv_w)[c];
    auto get_x = [&](int idx) -> float {
        // idx in [-3, M-1]
        if (idx < 0) return conv_state[(idx + 3) * conv_dim + c];
        return qkv_in[(size_t)idx * conv_dim + c];
    };

    float acc = get_x(t - 3) * w.x
              + get_x(t - 2) * w.y
              + get_x(t - 1) * w.z
              + get_x(t - 0) * w.w;
    qkv_out[(size_t)t * conv_dim + c] = acc / (1.0f + expf(-acc));
}

__global__ void k_gdn_conv_state_update(
    const float* __restrict__ conv_state_prev,
    const float* __restrict__ qkv_in,
    float* __restrict__ conv_state_dst,
    int n_acc, int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    // Last 3 elements of [prev0, prev1, prev2, qkv[0]..qkv[n_acc-1]]
    float s0, s1, s2;
    if (n_acc >= 3) {
        s0 = qkv_in[(size_t)(n_acc - 3) * conv_dim + c];
        s1 = qkv_in[(size_t)(n_acc - 2) * conv_dim + c];
        s2 = qkv_in[(size_t)(n_acc - 1) * conv_dim + c];
    } else if (n_acc == 2) {
        s0 = conv_state_prev[2 * conv_dim + c];
        s1 = qkv_in[0 * conv_dim + c];
        s2 = qkv_in[1 * conv_dim + c];
    } else if (n_acc == 1) {
        s0 = conv_state_prev[1 * conv_dim + c];
        s1 = conv_state_prev[2 * conv_dim + c];
        s2 = qkv_in[0 * conv_dim + c];
    } else {
        s0 = conv_state_prev[0 * conv_dim + c];
        s1 = conv_state_prev[1 * conv_dim + c];
        s2 = conv_state_prev[2 * conv_dim + c];
    }
    conv_state_dst[0 * conv_dim + c] = s0;
    conv_state_dst[1 * conv_dim + c] = s1;
    conv_state_dst[2 * conv_dim + c] = s2;
}

__global__ void k_gdn_conv1d_silu_batched(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    uint8_t* __restrict__ conv_state_slab,
    size_t slot_stride_bytes,
    float* __restrict__ qkv_out,
    int B, int conv_dim, orlm_batch_meta_t meta)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= conv_dim || b >= B) return;

    float* cs = (float*)(conv_state_slab + (size_t)meta.slot[b] * slot_stride_bytes);
    const float s0 = cs[0 * conv_dim + c];
    const float s1 = cs[1 * conv_dim + c];
    const float s2 = cs[2 * conv_dim + c];
    const float x  = qkv_in[(size_t)b * conv_dim + c];
    const float4 w = ((const float4*)conv_w)[c];
    const float acc = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
    qkv_out[(size_t)b * conv_dim + c] = acc / (1.0f + expf(-acc));
    cs[0 * conv_dim + c] = s1;
    cs[1 * conv_dim + c] = s2;
    cs[2 * conv_dim + c] = x;
}

static __device__ __forceinline__ float gdn_l2_inv_norm_128(const float* row, int lane, float eps) {
    // All 32 lanes cooperate on 128 floats (float4 per lane)
    const float4 x = ((const float4*)row)[lane];
    float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    sq = orlm_warp_reduce_sum(sq);
    return rsqrtf(sq + eps);
}

__global__ void k_gdn_decode_core_batched(
    const float* __restrict__ qkv_conv_silu, // [B, conv_dim]
    const float* __restrict__ alpha_raw,     // [B, H_v]
    const float* __restrict__ beta_raw,      // [B, H_v]
    const float* __restrict__ dt_bias,       // [H_v]
    const float* __restrict__ ssm_a,         // [H_v]
    uint8_t* __restrict__ ssm_state_slab,    // slot 0's ssm_state for this layer
    size_t slot_stride_bytes,
    float* __restrict__ raw_out,             // [B, H_v, 128]
    int H_k, int H_v, float eps, int head_grouped,
    orlm_batch_meta_t meta)
{
    constexpr int D = 128;
    constexpr int COLS_PER_WARP = 4;
    constexpr int LANES_PER_COL = 32 / COLS_PER_WARP; // 8
    constexpr int ROWS_PER_LANE = D / LANES_PER_COL;   // 16

    const int h = blockIdx.x;
    const int b = blockIdx.z;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col_in_warp = lane / LANES_PER_COL;
    const int lane_in_col = lane % LANES_PER_COL;
    const int col = (blockIdx.y * blockDim.y + warp) * COLS_PER_WARP + col_in_warp;

    float* ssm_state = (float*)(ssm_state_slab + (size_t)meta.slot[b] * slot_stride_bytes);
    float* state_col = ssm_state + ((size_t)h * D + col) * D;
    float s_reg[ROWS_PER_LANE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        s_reg[r] = state_col[r * LANES_PER_COL + lane_in_col];
    }

    const int conv_dim = H_k * D * 2 + H_v * D;
    const float qk_scale = 0.08838834764831845f;
    const float* row_qkv = qkv_conv_silu + (size_t)b * conv_dim;
    const float* q_ptr = row_qkv + hk * D;
    const float* k_ptr = row_qkv + (H_k + hk) * D;
    const float* v_ptr = row_qkv + (2 * H_k + h) * D;

    const float inv_q = gdn_l2_inv_norm_128(q_ptr, lane, eps);
    const float inv_k = gdn_l2_inv_norm_128(k_ptr, lane, eps);

    float q_reg[ROWS_PER_LANE];
    float k_reg[ROWS_PER_LANE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        int i = r * LANES_PER_COL + lane_in_col;
        q_reg[r] = q_ptr[i] * inv_q;
        k_reg[r] = k_ptr[i] * inv_k;
    }

    const float bv = 1.0f / (1.0f + expf(-beta_raw[(size_t)b * H_v + h]));
    const float al = alpha_raw[(size_t)b * H_v + h] + dt_bias[h];
    const float sp = (al > 20.0f) ? al : log1pf(expf(al));
    const float gv = expf(sp * ssm_a[h]);
    const float vc = v_ptr[col];

    float kv_part = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        kv_part += s_reg[r] * k_reg[r];
    }
    const float kv_col = orlm_subwarp_reduce_sum<LANES_PER_COL>(kv_part);
    const float delta = (vc - gv * kv_col) * bv;

    float out_part = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        s_reg[r] = gv * s_reg[r] + k_reg[r] * delta;
        out_part += s_reg[r] * q_reg[r];
        state_col[r * LANES_PER_COL + lane_in_col] = s_reg[r];
    }
    const float out_col = orlm_subwarp_reduce_sum<LANES_PER_COL>(out_part) * qk_scale;
    if (lane_in_col == 0) {
        raw_out[((size_t)b * H_v + h) * D + col] = out_col;
    }
}

// ============================================================================
// 2. Fused Gated DeltaNet Decode / Verify Kernel (M = 1..4, + rs_replay!)
//    State layout: ssm_state[h][col][i] where col in [0..127], i in [0..127]
//    Grid: (H_v=48, 8) = 384 CTAs; Block: (32, 4) = 128 threads (4 warps)
//    Each warp handles 4 columns (8 lanes/col, 16 rows/lane = 128 rows)
//    => 16 cols/CTA * 8 CTAs/head = 128 cols!
// ============================================================================
__global__ void k_gdn_decode_core(
    const float* __restrict__ qkv_conv_silu, // [M, 10240]: Q[2048], K[2048], V[6144]
    const float* __restrict__ alpha_raw,     // [M, 48]
    const float* __restrict__ beta_raw,      // [M, 48]
    const float* __restrict__ dt_bias,       // [48]
    const float* __restrict__ ssm_a,         // [48]
    float* __restrict__ ssm_state,           // [48, 128, 128]
    float* __restrict__ raw_out,             // [M, 48, 128]
    int M, int H_k, int H_v, float eps, int head_grouped,
    float* __restrict__ pk, float* __restrict__ pv,
    float* __restrict__ pg, float* __restrict__ pb,
    const float* __restrict__ r_pk, const float* __restrict__ r_pv,
    const float* __restrict__ r_pg, const float* __restrict__ r_pb,
    int n_replay_imm, const int32_t* __restrict__ n_replay_dev, int save_pending)
{
    constexpr int D = 128;
    constexpr int COLS_PER_WARP = 4;
    constexpr int LANES_PER_COL = 32 / COLS_PER_WARP; // 8
    constexpr int ROWS_PER_LANE = D / LANES_PER_COL;   // 16
    const int n_replay = n_replay_dev ? *n_replay_dev : n_replay_imm;

    const int h   = blockIdx.x; // 0..47
    const int hk  = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col_in_warp = lane / LANES_PER_COL; // 0..3
    const int lane_in_col = lane % LANES_PER_COL; // 0..7
    const int col = (blockIdx.y * blockDim.y + warp) * COLS_PER_WARP + col_in_warp;

    float* state_col = ssm_state + ((size_t)h * D + col) * D;
    float s_reg[ROWS_PER_LANE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        s_reg[r] = state_col[r * LANES_PER_COL + lane_in_col];
    }

    // Step 1: Optional replay of accepted pending tokens from previous MTP step (reads r_p* — race-free against Step 2 writes to p*!)
    if (n_replay > 0 && r_pk != nullptr) {
        for (int t = 0; t < n_replay; ++t) {
            const float* kt = r_pk + ((size_t)t * H_k + hk) * D;
            const float  vc = r_pv[((size_t)t * H_v + h) * D + col];
            const float  gv = expf(r_pg[(size_t)t * H_v + h]);
            const float  bv = r_pb[(size_t)t * H_v + h];

            float k_reg[ROWS_PER_LANE];
            float kv_part = 0.0f;
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                k_reg[r] = kt[r * LANES_PER_COL + lane_in_col];
                kv_part += s_reg[r] * k_reg[r];
            }
            float kv_col = orlm_subwarp_reduce_sum<LANES_PER_COL>(kv_part);
            float delta = (vc - gv * kv_col) * bv;
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                s_reg[r] = gv * s_reg[r] + k_reg[r] * delta;
            }
        }
        // If we are saving pending (spec verify) or flushing (M == 0), commit replayed state!
        if (save_pending || M == 0) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                state_col[r * LANES_PER_COL + lane_in_col] = s_reg[r];
            }
        }
    }

    if (M == 0) return;

    const int conv_dim = H_k * D * 2 + H_v * D;
    const float qk_scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)
    const float dt_b = dt_bias[h];
    const float a_val = ssm_a[h];

    for (int t = 0; t < M; ++t) {
        const float* row_qkv = qkv_conv_silu + (size_t)t * conv_dim;
        const float* q_ptr = row_qkv + hk * D;
        const float* k_ptr = row_qkv + (H_k + hk) * D;
        const float* v_ptr = row_qkv + (2 * H_k + h) * D;

        // L2-norm of Q and K (computed across full warp of 32 lanes)
        const float inv_q = gdn_l2_inv_norm_128(q_ptr, lane, eps);
        const float inv_k = gdn_l2_inv_norm_128(k_ptr, lane, eps);

        float q_reg[ROWS_PER_LANE];
        float k_reg[ROWS_PER_LANE];
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            int i = r * LANES_PER_COL + lane_in_col;
            q_reg[r] = q_ptr[i] * inv_q;
            k_reg[r] = k_ptr[i] * inv_k;
        }

        const float b_raw = beta_raw[(size_t)t * H_v + h];
        const float bv = 1.0f / (1.0f + expf(-b_raw));
        const float al = alpha_raw[(size_t)t * H_v + h] + dt_b;
        const float sp = (al > 20.0f) ? al : log1pf(expf(al));
        const float g_log = sp * a_val;
        const float gv = expf(g_log);
        const float vc = v_ptr[col];

        // Save pending inputs if requested (for MTP rollback!)
        if (save_pending && pk != nullptr) {
            const bool is_first_for_hk = head_grouped ? ((h % (H_v / H_k)) == 0) : (h < H_k);
            if (blockIdx.y == 0 && warp == 0 && col_in_warp == 0 && is_first_for_hk) {
                float* dk = pk + ((size_t)t * H_k + hk) * D;
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    dk[r * LANES_PER_COL + lane_in_col] = k_reg[r];
                }
            }
            if (lane_in_col == 0) {
                pv[((size_t)t * H_v + h) * D + col] = vc;
                if (blockIdx.y == 0 && warp == 0 && col_in_warp == 0) {
                    pg[(size_t)t * H_v + h] = g_log;
                    pb[(size_t)t * H_v + h] = bv;
                }
            }
        }

        float kv_part = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            kv_part += s_reg[r] * k_reg[r];
        }
        const float kv_col = orlm_subwarp_reduce_sum<LANES_PER_COL>(kv_part);
        const float delta = (vc - gv * kv_col) * bv;

        float out_part = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            s_reg[r] = gv * s_reg[r] + k_reg[r] * delta;
            out_part += s_reg[r] * q_reg[r];
        }
        const float out_col = orlm_subwarp_reduce_sum<LANES_PER_COL>(out_part) * qk_scale;
        if (lane_in_col == 0) {
            raw_out[((size_t)t * H_v + h) * D + col] = out_col;
        }
    }

    if (!save_pending) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            state_col[r * LANES_PER_COL + lane_in_col] = s_reg[r];
        }
    }
}

// ============================================================================
// Fused RMSNormGated: out = rms_norm(raw_out, ssm_norm_w, eps) * silu(z)
// Optionally also outputs F16 and/or Q8_1!
// Grid: (H_v=48, M), Block: 128 threads (4 warps = 4 Q8_1 blocks of 32!)
// ============================================================================
__global__ void k_gdn_norm_gated(
    const float* __restrict__ raw_out,   // [M, H_v, 128]
    const float* __restrict__ z_in,      // [M, H_v, 128]
    const float* __restrict__ norm_w,    // [128]
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    block_q8_1* __restrict__ out_q8_1,
    int H_v, float eps, float extra_scale, int gate_sigmoid)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;   // 0..3
    const int lane = d & 31;

    const size_t idx = ((size_t)m * H_v + h) * 128 + d;
    const float x = raw_out[idx] * extra_scale;

    float sq = orlm_warp_reduce_sum(x * x);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_w[lane] : 0.0f;
        v = orlm_warp_reduce_sum(v);
        if (lane == 0) s_w[0] = rsqrtf(v / 128.0f + eps);
    }
    __syncthreads();

    const float z = z_in[idx];
    const float sig_z = 1.0f / (1.0f + expf(-z));
    const float gate_z = gate_sigmoid ? sig_z : (z * sig_z);
    const float val = x * s_w[0] * norm_w[d] * gate_z;

    if (out_f32) out_f32[idx] = val;
    if (out_f16) out_f16[idx] = __float2half(val);
    if (out_q8_1) {
        const float amax = orlm_warp_reduce_max(fabsf(val));
        const float sc = amax / 127.0f;
        const float inv_sc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t)__float2int_rn(val * inv_sc);
        const float sum_q = orlm_warp_reduce_sum((float)q);
        block_q8_1* dst = out_q8_1 + ((size_t)m * H_v + h) * 4 + warp;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * sum_q);
    }
}

// ============================================================================
// 3. Chunkwise Parallel WY Gated DeltaNet on V100 FP16 Tensor Cores!
//    Chunk size C = 64, head_dim D = 128, H_k = 16, H_v = 48 (hk = h % 16)
//    All chunks' intra-chunk ops run 100% in parallel across chunks & heads!
//    Inter-chunk recurrence runs via cuBLAS FP16 Tensor Core batched GEMMs!
// ============================================================================
static constexpr int CHUNK_C = 64;

// Stage A: Prepare chunked tensors!
//   q_norm_f16 [NC, H_k, 64, 128]
//   k_norm_f16 [NC, H_k, 64, 128]
//   q_dec_f16  [NC, H_v, 64, 128] = q_norm[hk] * exp(G_i)
//   k_dec_f16  [NC, H_v, 64, 128] = k_norm[hk] * exp(G_last - G_i)
//   bk_f16     [NC, H_v, 64, 128] = beta_i * exp(G_i) * k_norm[hk]
//   bv_f16     [NC, H_v, 64, 128] = beta_i * v_i
//   g_cum      [NC, H_v, 64]      F32
//   beta_out   [NC, H_v, 64]      F32
//   g_last_exp [NC, H_v]          F32 = exp(G_last)
__global__ void k_gdn_chunk_prep_qk(
    const float* __restrict__ qkv_conv_silu, // [M, conv_dim]
    half* __restrict__ q_norm_f16,           // [NC, H_k, 64, 128]
    half* __restrict__ k_norm_f16,           // [NC, H_k, 64, 128]
    float* __restrict__ q_norm_f32,          // [NC, H_k, 64, 128]
    float* __restrict__ k_norm_f32,          // [NC, H_k, 64, 128]
    int M, int NC, int H_k, int H_v, float eps)
{
    const int hk = blockIdx.x;
    const int c  = blockIdx.y;
    const int i  = blockIdx.z; // 0..63
    const int d  = threadIdx.x; // 0..127
    const int t  = c * CHUNK_C + i;

    const size_t dst_off = (((size_t)c * H_k + hk) * CHUNK_C + i) * 128 + d;
    if (t >= M) {
        q_norm_f16[dst_off] = __float2half(0.0f);
        k_norm_f16[dst_off] = __float2half(0.0f);
        q_norm_f32[dst_off] = 0.0f;
        k_norm_f32[dst_off] = 0.0f;
        return;
    }

    const int conv_dim = (2 * H_k + H_v) * 128;
    const float* row = qkv_conv_silu + (size_t)t * conv_dim;
    const float qv = row[hk * 128 + d];
    const float kv = row[(H_k + hk) * 128 + d];

    const int warp = d >> 5;
    const int lane = d & 31;
    float sq_q = orlm_warp_reduce_sum(qv * qv);
    float sq_k = orlm_warp_reduce_sum(kv * kv);
    __shared__ float sqs[4], sks[4];
    if (lane == 0) { sqs[warp] = sq_q; sks[warp] = sq_k; }
    __syncthreads();
    if (warp == 0) {
        float tq = orlm_warp_reduce_sum((lane < 4) ? sqs[lane] : 0.0f);
        float tk = orlm_warp_reduce_sum((lane < 4) ? sks[lane] : 0.0f);
        if (lane == 0) {
            sqs[0] = rsqrtf(tq + eps);
            sks[0] = rsqrtf(tk + eps);
        }
    }
    __syncthreads();

    float qn = qv * sqs[0];
    float kn = kv * sks[0];
    q_norm_f32[dst_off] = qn;
    k_norm_f32[dst_off] = kn;
    q_norm_f16[dst_off] = __float2half(qn);
    k_norm_f16[dst_off] = __float2half(kn);
}

// Compute cumsum G[c, h, 0..63], beta[c, h, 0..63], g_last_exp[c, h],
// AND materialize q_dec_f16, k_dec_f16, bk_f16, bv_f16!
// Grid: (H_v=48, NC), Block: 128 threads
__global__ void k_gdn_chunk_prep_hv(
    const float* __restrict__ qkv_conv_silu,
    const float* __restrict__ q_norm_f32, // [NC, H_k, 64, 128]
    const float* __restrict__ k_norm_f32, // [NC, H_k, 64, 128]
    const float* __restrict__ alpha_raw,  // [M, H_v]
    const float* __restrict__ beta_raw,   // [M, H_v]
    const float* __restrict__ dt_bias,    // [H_v]
    const float* __restrict__ ssm_a,      // [H_v]
    float* __restrict__ g_cum,            // [NC, H_v, 64]
    float* __restrict__ beta_out,         // [NC, H_v, 64]
    float* __restrict__ g_last_exp,       // [NC, H_v]
    half* __restrict__ q_dec_f16,         // [NC, H_v, 64, 128]
    half* __restrict__ k_dec_f16,         // [NC, H_v, 64, 128]
    half* __restrict__ bk_f16,            // [NC, H_v, 64, 128]
    half* __restrict__ bv_f16,            // [NC, H_v, 64, 128]
    int M, int H_k, int H_v, int head_grouped)
{
    const int h  = blockIdx.x;
    const int c  = blockIdx.y;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int d  = threadIdx.x; // 0..127

    __shared__ float s_g[CHUNK_C];
    __shared__ float s_b[CHUNK_C];

    if (d < CHUNK_C) {
        int t = c * CHUNK_C + d;
        if (t < M) {
            float al = alpha_raw[(size_t)t * H_v + h] + dt_bias[h];
            float sp = (al > 20.0f) ? al : log1pf(expf(al));
            s_g[d] = sp * ssm_a[h];
            s_b[d] = 1.0f / (1.0f + expf(-beta_raw[(size_t)t * H_v + h]));
        } else {
            s_g[d] = 0.0f;
            s_b[d] = 0.0f;
        }
    }
    __syncthreads();

    // Inclusive prefix sum over 64 elements by thread 0 (64 adds = ~60 cycles, exact FP32!)
    if (d == 0) {
        float acc = 0.0f;
        for (int i = 0; i < CHUNK_C; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
        }
        g_last_exp[(size_t)c * H_v + h] = expf(s_g[CHUNK_C - 1]);
    }
    __syncthreads();

    const size_t ch_idx = (size_t)c * H_v + h;
    if (d < CHUNK_C) {
        g_cum[ch_idx * CHUNK_C + d]    = s_g[d];
        beta_out[ch_idx * CHUNK_C + d] = s_b[d];
    }

    const float g_last = s_g[CHUNK_C - 1];
    const int conv_dim = (2 * H_k + H_v) * 128;
    const float* qn_base = q_norm_f32 + ((size_t)c * H_k + hk) * CHUNK_C * 128;
    const float* kn_base = k_norm_f32 + ((size_t)c * H_k + hk) * CHUNK_C * 128;

    half* qd_base = q_dec_f16 + ch_idx * CHUNK_C * 128;
    half* kd_base = k_dec_f16 + ch_idx * CHUNK_C * 128;
    half* bk_base = bk_f16    + ch_idx * CHUNK_C * 128;
    half* bv_base = bv_f16    + ch_idx * CHUNK_C * 128;

    for (int i = 0; i < CHUNK_C; ++i) {
        int t = c * CHUNK_C + i;
        if (t < M) {
            float eg  = expf(s_g[i]);
            float egd = expf(g_last - s_g[i]);
            float b   = s_b[i];
            float qn  = qn_base[i * 128 + d];
            float kn  = kn_base[i * 128 + d];
            float vv  = qkv_conv_silu[(size_t)t * conv_dim + (2 * H_k + h) * 128 + d];

            qd_base[i * 128 + d] = __float2half(qn * eg);
            kd_base[i * 128 + d] = __float2half(kn * egd);
            bk_base[i * 128 + d] = __float2half(kn * (b * eg));
            bv_base[i * 128 + d] = __float2half(vv * b);
        } else {
            qd_base[i * 128 + d] = __float2half(0.0f);
            kd_base[i * 128 + d] = __float2half(0.0f);
            bk_base[i * 128 + d] = __float2half(0.0f);
            bv_base[i * 128 + d] = __float2half(0.0f);
        }
    }
}

// Stage B: Form A = strictly_lower(beta_i * exp(G_i - G_j) * KK[i,j]),
//          Invert T = (I + A)^-1 in shared memory (FP32!), store T_f16 [NC, H_v, 64, 64]
//          AND form M_attn_f16 [NC, H_v, 64, 64] = (j<=i) ? exp(G_i - G_j) * QK[i,j] : 0
// Grid: (H_v=48, NC), Block: 64 threads (1 thread per column j in 0..63!)
__global__ void k_gdn_chunk_solve_T_and_M(
    const float* __restrict__ kk_raw,   // [NC, H_k, 64, 64] (row-major: kk[i,j] = k_i . k_j)
    const float* __restrict__ qk_raw,   // [NC, H_k, 64, 64] (row-major: qk[i,j] = q_i . k_j)
    const float* __restrict__ g_cum,    // [NC, H_v, 64]
    const float* __restrict__ beta_in,  // [NC, H_v, 64]
    half* __restrict__ T_f16,           // [NC, H_v, 64, 64]
    half* __restrict__ M_attn_f16,      // [NC, H_v, 64, 64]
    int H_k, int H_v, int head_grouped)
{
    const int h  = blockIdx.x;
    const int c  = blockIdx.y;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int j  = threadIdx.x; // 0..63

    const size_t ch_v = (size_t)c * H_v + h;
    const size_t ch_k = (size_t)c * H_k + hk;

    __shared__ float s_g[CHUNK_C];
    __shared__ float s_b[CHUNK_C];
    __shared__ float s_T[CHUNK_C][CHUNK_C + 1]; // +1 padding avoids bank conflicts!

    s_g[j] = g_cum[ch_v * CHUNK_C + j];
    s_b[j] = beta_in[ch_v * CHUNK_C + j];
    __syncthreads();

    const float* kk = kk_raw + ch_k * CHUNK_C * CHUNK_C;
    const float* qk = qk_raw + ch_k * CHUNK_C * CHUNK_C;
    half* M_out = M_attn_f16 + ch_v * CHUNK_C * CHUNK_C;
    half* T_out = T_f16      + ch_v * CHUNK_C * CHUNK_C;

    // 1. Build A into s_T (and emit M_attn_f16 in the same sweep!)
    const float gj = s_g[j];
    for (int i = 0; i < CHUNK_C; ++i) {
        if (j <= i) {
            float decay = expf(fminf(s_g[i] - gj, 0.0f));
            M_out[i * CHUNK_C + j] = __float2half(qk[i * CHUNK_C + j] * decay);
            if (j < i) {
                s_T[i][j] = s_b[i] * decay * kk[i * CHUNK_C + j];
            } else {
                s_T[i][j] = 1.0f;
            }
        } else {
            M_out[i * CHUNK_C + j] = __float2half(0.0f);
            s_T[i][j] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Forward substitution: (I + A) T = I -> for each row i = 1..63:
    //    T[i, j] = -sum_{r=j}^{i-1} A[i, r] * T[r, j]   for j < i
    //    Since we process i = 1..63 sequentially, A[i, r] is still untouched in row i of s_T
    //    while T[r, j] for r < i is already solved in rows 0..i-1 of s_T!
    //    All 64 threads compute columns j = 0..63 in parallel!
    for (int i = 1; i < CHUNK_C; ++i) {
        float acc = 0.0f;
        if (j < i) {
            for (int r = j; r < i; ++r) {
                acc -= s_T[i][r] * s_T[r][j];
            }
        }
        __syncthreads();
        if (j < i) {
            s_T[i][j] = acc;
        }
        __syncthreads();
    }

    for (int i = 0; i < CHUNK_C; ++i) {
        T_out[i * CHUNK_C + j] = __float2half(s_T[i][j]);
    }
}

// Convert H [H_v, 128, 128] (stored transposed as S[h][col][i]) -> H_f16 [H_v, 128, 128] (row-major H[h][i][col]!)
// Note: state in decode is S[h][col][i], where col = V dim, i = K dim!
// For Tensor Core GEMMs:
//   W[64, 128(K)] @ H[128(K), 128(V)] -> Delta[64, 128(V)]
//   Q[64, 128(K)] @ H[128(K), 128(V)] -> O[64, 128(V)]
//   H_new[128(K), 128(V)] = exp(G_last)*H + K_dec[64, 128(K)]^T @ Delta[64, 128(V)]
// Notice that in column-major (or transposed), S[h][col][i] IS literally H[h] stored in COLUMN-MAJOR [128(K), 128(V)] (or row-major [128(V), 128(K)] = H^T)!!
// SO WE DON'T EVEN NEED TO TRANSPOSE H!!
// Let's verify:
//   ssm_state[h] has element (col, i) at offset col*128 + i -> that is H^T [128(V), 128(K)] row-major!
//   Then:
//     (W @ H) = W [64, 128] @ (H^T [128, 128])^T!
//     (Q_dec @ H) = Q_dec [64, 128] @ (H^T [128, 128])^T!
//     (H^T)_new = g_last * (H^T) + Delta^T [128(V), 64] @ K_dec [64, 128(K)]!
//   ZERO TRANSPOSE! 100% COALESCED!
__global__ void k_f32_to_f16_batch(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

__global__ void k_scale_H_and_cast_delta(
    float* __restrict__ ssm_state,         // [H_v, 128*128]
    const float* __restrict__ g_last_exp,  // [H_v] for current chunk
    const float* __restrict__ delta_f32,   // [H_v, 64*128]
    half* __restrict__ delta_f16,          // [H_v, 64*128]
    int H_v)
{
    const int h = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = g_last_exp[h];
    if (idx < 128 * 128) {
        size_t off = (size_t)h * 128 * 128 + idx;
        ssm_state[off] *= g;
    }
    if (idx < CHUNK_C * 128) {
        size_t off = (size_t)h * CHUNK_C * 128 + idx;
        delta_f16[off] = __float2half(delta_f32[off]);
    }
}

// Reorder O [NC, H_v, 64, 128] -> fused RMSNormGated -> out [M, H_v, 128] (f32 + optional f16!)
__global__ void k_gdn_chunk_out_norm_gated(
    const float* __restrict__ O_chunked, // [NC, H_v, 64, 128]
    const float* __restrict__ z_in,      // [M, H_v, 128]
    const float* __restrict__ norm_w,    // [128]
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int M, int H_v, float eps, int gate_sigmoid)
{
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= M) return;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;

    const int c = t / CHUNK_C;
    const int i = t % CHUNK_C;
    const float qk_scale = 0.08838834764831845f; // 1/sqrt(128)
    const float x = O_chunked[(((size_t)c * H_v + h) * CHUNK_C + i) * 128 + d] * qk_scale;

    float sq = orlm_warp_reduce_sum(x * x);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = orlm_warp_reduce_sum((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(v / 128.0f + eps);
    }
    __syncthreads();

    const size_t out_idx = ((size_t)t * H_v + h) * 128 + d;
    const float z = z_in[out_idx];
    const float sig_z = 1.0f / (1.0f + expf(-z));
    const float gate_z = gate_sigmoid ? sig_z : (z * sig_z);
    const float val = x * s_w[0] * norm_w[d] * gate_z;

    if (out_f32) out_f32[out_idx] = val;
    if (out_f16) out_f16[out_idx] = __float2half(val);
}

// Helper for row-major strided batched GEMM via cuBLAS (C = alpha * op(A) @ op(B) + beta * C)
// Row-major A [m, k], B [k, n] -> C [m, n] == Col-major C^T [n, m] = B^T @ A^T
static int batched_gemm_rm(
    cublasHandle_t handle,
    bool transA, bool transB,
    int m, int n, int k,
    float alpha, float beta,
    const void* A, cudaDataType_t typeA, int lda_rm, long long strideA,
    const void* B, cudaDataType_t typeB, int ldb_rm, long long strideB,
    void* C,       cudaDataType_t typeC, int ldc_rm, long long strideC,
    int batch_count)
{
    cublasOperation_t opA_cm = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opB_cm = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle,
        opA_cm, opB_cm,
        n, m, k,
        &alpha,
        B, typeB, ldb_rm, strideB,
        A, typeA, lda_rm, strideA,
        &beta,
        C, typeC, ldc_rm, strideC,
        batch_count,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "batched_gemm_rm failed: st=%d m=%d n=%d k=%d B=%d\n", (int)st, m, n, k, batch_count);
        return -1;
    }
    return 0;
}

extern "C" {

int orlm_gdn_conv1d_silu(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int M, int conv_dim, int d_conv,
    int update_state)
{
    (void)d_conv;
    cudaStream_t s = ctx->compute_stream;
    dim3 grid((conv_dim + 255) / 256, M);
    k_gdn_conv1d_silu<<<grid, 256, 0, s>>>(qkv_in, conv_w, conv_state, qkv_out, M, conv_dim);
    if (update_state) {
        k_gdn_conv_state_update<<<(conv_dim + 255) / 256, 256, 0, s>>>(conv_state, qkv_in, conv_state, M, conv_dim);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_conv_commit(
    orlm_cuda_ctx_t* ctx,
    const float* conv_state_prev,
    const float* qkv_in,
    float* conv_state_dst,
    int n_acc, int conv_dim)
{
    k_gdn_conv_state_update<<<(conv_dim + 255) / 256, 256, 0, ctx->compute_stream>>>(
        conv_state_prev, qkv_in, conv_state_dst, n_acc, conv_dim);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_decode_fused(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu,
    const float* z_in,
    const float* alpha_raw,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float*       ssm_state,
    float*       out_f32,
    void*        out_q8_1,
    int M, int H_k, int H_v, int head_dim, float eps,
    int head_grouped,
    int gate_sigmoid,
    const orlm_gdn_replay_t* replay)
{
    (void)head_dim;
    cudaStream_t s = ctx->compute_stream;
    float* pk = replay ? replay->pk : nullptr;
    float* pv = replay ? replay->pv : nullptr;
    float* pg = replay ? replay->pg : nullptr;
    float* pb = replay ? replay->pb : nullptr;
    const float* r_pk = replay ? (replay->r_pk ? replay->r_pk : replay->pk) : nullptr;
    const float* r_pv = replay ? (replay->r_pv ? replay->r_pv : replay->pv) : nullptr;
    const float* r_pg = replay ? (replay->r_pg ? replay->r_pg : replay->pg) : nullptr;
    const float* r_pb = replay ? (replay->r_pb ? replay->r_pb : replay->pb) : nullptr;
    int n_rep = replay ? replay->n_replay : 0;
    const int32_t* n_rep_dev = replay ? replay->n_replay_dev : nullptr;
    int savep = replay ? replay->save_pending : 0;

    // Raw output written into out_f32 temporarily, then in-place RMSNormGated!
    dim3 grid_core(H_v, 8);
    dim3 block_core(32, 4);
    k_gdn_decode_core<<<grid_core, block_core, 0, s>>>(
        qkv_conv_silu, alpha_raw, beta_raw, dt_bias, ssm_a,
        ssm_state, out_f32, M, H_k, H_v, eps, head_grouped,
        pk, pv, pg, pb, r_pk, r_pv, r_pg, r_pb, n_rep, n_rep_dev, savep);

    dim3 grid_norm(H_v, M);
    k_gdn_norm_gated<<<grid_norm, 128, 0, s>>>(
        out_f32, z_in, ssm_norm_w, out_f32, nullptr, (block_q8_1*)out_q8_1, H_v, eps, 1.0f, gate_sigmoid);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_conv1d_silu_batched(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_in,
    const float* conv_w,
    void* conv_state_slab,
    size_t slot_stride_bytes,
    float* qkv_out,
    int B, int conv_dim, int d_conv,
    orlm_batch_meta_t meta)
{
    (void)d_conv;
    cudaStream_t s = ctx->compute_stream;
    dim3 grid((conv_dim + 255) / 256, B);
    k_gdn_conv1d_silu_batched<<<grid, 256, 0, s>>>(
        qkv_in, conv_w, (uint8_t*)conv_state_slab, slot_stride_bytes, qkv_out, B, conv_dim, meta);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_decode_fused_batched(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu,
    const float* z_in,
    const float* alpha_raw,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    void*        ssm_state_slab,
    size_t       slot_stride_bytes,
    float*       out_f32,
    void*        out_q8_1,
    int B, int H_k, int H_v, int head_dim, float eps,
    int head_grouped,
    int gate_sigmoid,
    orlm_batch_meta_t meta)
{
    (void)head_dim;
    cudaStream_t s = ctx->compute_stream;
    dim3 grid_core(H_v, 8, B);
    dim3 block_core(32, 4);
    k_gdn_decode_core_batched<<<grid_core, block_core, 0, s>>>(
        qkv_conv_silu, alpha_raw, beta_raw, dt_bias, ssm_a,
        (uint8_t*)ssm_state_slab, slot_stride_bytes, out_f32,
        H_k, H_v, eps, head_grouped, meta);

    dim3 grid_norm(H_v, B);
    k_gdn_norm_gated<<<grid_norm, 128, 0, s>>>(
        out_f32, z_in, ssm_norm_w, out_f32, nullptr, (block_q8_1*)out_q8_1, H_v, eps, 1.0f, gate_sigmoid);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_flush_pending(
    orlm_cuda_ctx_t* ctx,
    float* ssm_state,
    const orlm_gdn_replay_t* replay,
    int H_k, int H_v, int head_dim,
    int head_grouped)
{
    (void)head_dim;
    if (!replay || replay->n_replay <= 0) return 0;
    const float* r_pk = replay->r_pk ? replay->r_pk : replay->pk;
    const float* r_pv = replay->r_pv ? replay->r_pv : replay->pv;
    const float* r_pg = replay->r_pg ? replay->r_pg : replay->pg;
    const float* r_pb = replay->r_pb ? replay->r_pb : replay->pb;
    dim3 grid_core(H_v, 8);
    dim3 block_core(32, 4);
    k_gdn_decode_core<<<grid_core, block_core, 0, ctx->compute_stream>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr,
        ssm_state, nullptr, 0, H_k, H_v, 1e-6f, head_grouped,
        nullptr, nullptr, nullptr, nullptr, r_pk, r_pv, r_pg, r_pb, replay->n_replay, nullptr, 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_prefill_chunked(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu,
    const float* z_in,
    const float* alpha_raw,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float*       ssm_state,
    float*       out_f32,
    void*        out_f16,
    void*        workspace,
    size_t       workspace_bytes,
    int M, int H_k, int H_v, int head_dim, float eps,
    int head_grouped,
    int gate_sigmoid)
{
    (void)head_dim;
    // For tiny M < 16, decode kernel is already optimal (<0.1ms) and needs zero workspace!
    if (M < 16) {
        cudaStream_t s = ctx->compute_stream;
        dim3 grid_core(H_v, 8);
        dim3 block_core(32, 4);
        k_gdn_decode_core<<<grid_core, block_core, 0, s>>>(
            qkv_conv_silu, alpha_raw, beta_raw, dt_bias, ssm_a,
            ssm_state, out_f32, M, H_k, H_v, eps, head_grouped,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0);
        dim3 grid_norm(H_v, M);
        k_gdn_norm_gated<<<grid_norm, 128, 0, s>>>(
            out_f32, z_in, ssm_norm_w, out_f32, (half*)out_f16, nullptr, H_v, eps, 1.0f, gate_sigmoid);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    cudaStream_t s = ctx->compute_stream;
    const int NC = (M + CHUNK_C - 1) / CHUNK_C;
    const size_t B_k = (size_t)NC * H_k;
    const size_t B_v = (size_t)NC * H_v;

    // Carve workspace (aligned to 256 bytes)
    uint8_t* ptr = (uint8_t*)workspace;
    auto alloc_ws = [&](size_t bytes) -> void* {
        bytes = (bytes + 255) & ~size_t(255);
        void* p = ptr;
        ptr += bytes;
        return p;
    };

    half*  q_norm_f16 = (half*) alloc_ws(B_k * CHUNK_C * 128 * sizeof(half));
    half*  k_norm_f16 = (half*) alloc_ws(B_k * CHUNK_C * 128 * sizeof(half));
    float* q_norm_f32 = (float*)alloc_ws(B_k * CHUNK_C * 128 * sizeof(float));
    float* k_norm_f32 = (float*)alloc_ws(B_k * CHUNK_C * 128 * sizeof(float));

    float* kk_raw     = (float*)alloc_ws(B_k * CHUNK_C * CHUNK_C * sizeof(float));
    float* qk_raw     = (float*)alloc_ws(B_k * CHUNK_C * CHUNK_C * sizeof(float));

    float* g_cum      = (float*)alloc_ws(B_v * CHUNK_C * sizeof(float));
    float* beta_buf   = (float*)alloc_ws(B_v * CHUNK_C * sizeof(float));
    float* g_last_exp = (float*)alloc_ws(B_v * sizeof(float));

    half*  q_dec_f16  = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    half*  k_dec_f16  = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    half*  bk_f16     = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    half*  bv_f16     = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));

    half*  T_f16      = (half*) alloc_ws(B_v * CHUNK_C * CHUNK_C * sizeof(half));
    half*  M_attn_f16 = (half*) alloc_ws(B_v * CHUNK_C * CHUNK_C * sizeof(half));

    half*  W_f16      = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    float* U_f32      = (float*)alloc_ws(B_v * CHUNK_C * 128 * sizeof(float)); // also holds Delta_f32 in-place!
    half*  Delta_f16  = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    float* O_f32      = (float*)alloc_ws(B_v * CHUNK_C * 128 * sizeof(float));
    half*  H_f16      = (half*) alloc_ws((size_t)H_v * 128 * 128 * sizeof(half));

    size_t used = (size_t)(ptr - (uint8_t*)workspace);
    if (used > workspace_bytes) {
        fprintf(stderr, "orlm_gdn_prefill_chunked: workspace too small! need %zu, have %zu\n", used, workspace_bytes);
        return -1;
    }

    // 1. Prep Q, K normalized (parallel over NC * H_k * 64)
    {
        dim3 grid(H_k, NC, CHUNK_C);
        k_gdn_chunk_prep_qk<<<grid, 128, 0, s>>>(
            qkv_conv_silu, q_norm_f16, k_norm_f16, q_norm_f32, k_norm_f32, M, NC, H_k, H_v, eps);
    }

    // 2. Prep G_cum, beta, q_dec, k_dec, bk, bv (parallel over NC * H_v)
    {
        dim3 grid(H_v, NC);
        k_gdn_chunk_prep_hv<<<grid, 128, 0, s>>>(
            qkv_conv_silu, q_norm_f32, k_norm_f32, alpha_raw, beta_raw, dt_bias, ssm_a,
            g_cum, beta_buf, g_last_exp, q_dec_f16, k_dec_f16, bk_f16, bv_f16, M, H_k, H_v, head_grouped);
    }

    // 3. Batched FP16 Tensor Core GEMMs: KK = K @ K^T and QK = Q @ K^T (only B_k batches!)
    if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, CHUNK_C, 128, 1.0f, 0.0f,
            k_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            k_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            kk_raw, CUDA_R_32F, CHUNK_C, CHUNK_C * CHUNK_C, (int)B_k) != 0) return -1;

    if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, CHUNK_C, 128, 1.0f, 0.0f,
            q_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            k_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            qk_raw, CUDA_R_32F, CHUNK_C, CHUNK_C * CHUNK_C, (int)B_k) != 0) return -1;

    // 4. Solve T = (I + A)^-1 and build causal M_attn (parallel over NC * H_v)
    {
        dim3 grid(H_v, NC);
        k_gdn_chunk_solve_T_and_M<<<grid, CHUNK_C, 0, s>>>(
            kk_raw, qk_raw, g_cum, beta_buf, T_f16, M_attn_f16, H_k, H_v, head_grouped);
    }

    // 5. Batched FP16 Tensor Core GEMMs: W_f16 = T @ B_K and U_f32 = T @ B_V (all B_v chunks in parallel!)
    if (batched_gemm_rm(ctx->cublas, false, false, CHUNK_C, 128, CHUNK_C, 1.0f, 0.0f,
            T_f16,  CUDA_R_16F, CHUNK_C, CHUNK_C * CHUNK_C,
            bk_f16, CUDA_R_16F, 128,     CHUNK_C * 128,
            W_f16,  CUDA_R_16F, 128,     CHUNK_C * 128, (int)B_v) != 0) return -1;

    if (batched_gemm_rm(ctx->cublas, false, false, CHUNK_C, 128, CHUNK_C, 1.0f, 0.0f,
            T_f16,  CUDA_R_16F, CHUNK_C, CHUNK_C * CHUNK_C,
            bv_f16, CUDA_R_16F, 128,     CHUNK_C * 128,
            U_f32,  CUDA_R_32F, 128,     CHUNK_C * 128, (int)B_v) != 0) return -1;

    // 6. Inter-chunk recurrence across c = 0..NC-1 using V100 FP16 Tensor Cores!
    //    Recall: ssm_state[h] stores H^T [128(V), 128(K)] row-major!
    const size_t chunk_elems_hv = (size_t)H_v * CHUNK_C * 128;
    const size_t H_total_elems  = (size_t)H_v * 128 * 128;
    for (int c = 0; c < NC; ++c) {
        // Cast H^T F32 -> FP16
        k_f32_to_f16_batch<<<(unsigned int)((H_total_elems + 255) / 256), 256, 0, s>>>(
            ssm_state, H_f16, H_total_elems);

        half*  Wc  = W_f16     + (size_t)c * chunk_elems_hv;
        float* Uc  = U_f32     + (size_t)c * chunk_elems_hv; // becomes Delta_c in-place!
        half*  Dc  = Delta_f16 + (size_t)c * chunk_elems_hv;
        half*  Qdc = q_dec_f16 + (size_t)c * chunk_elems_hv;
        half*  Kdc = k_dec_f16 + (size_t)c * chunk_elems_hv;
        float* Oc  = O_f32     + (size_t)c * chunk_elems_hv;

        // Delta_c = U_c - W_c @ (H^T)^T   [64, 128] @ [128, 128]^T -> [64, 128]
        if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, 128, 128, -1.0f, 1.0f,
                Wc,    CUDA_R_16F, 128, CHUNK_C * 128,
                H_f16, CUDA_R_16F, 128, 128 * 128,
                Uc,    CUDA_R_32F, 128, CHUNK_C * 128, H_v) != 0) return -1;

        // O_inter_c = Q_dec_c @ (H^T)^T   [64, 128] @ [128, 128]^T -> [64, 128]
        if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, 128, 128, 1.0f, 0.0f,
                Qdc,   CUDA_R_16F, 128, CHUNK_C * 128,
                H_f16, CUDA_R_16F, 128, 128 * 128,
                Oc,    CUDA_R_32F, 128, CHUNK_C * 128, H_v) != 0) return -1;

        // Scale ssm_state *= exp(G_last) and cast Delta_c F32 -> FP16 in one kernel!
        {
            dim3 grid((128 * 128 + 255) / 256, H_v);
            k_scale_H_and_cast_delta<<<grid, 256, 0, s>>>(
                ssm_state, g_last_exp + (size_t)c * H_v, Uc, Dc, H_v);
        }

        // H^T += Delta_c^T [128(V), 64] @ K_dec_c [64, 128(K)] -> [128(V), 128(K)]
        if (batched_gemm_rm(ctx->cublas, true, false, 128, 128, CHUNK_C, 1.0f, 1.0f,
                Dc,        CUDA_R_16F, 128, CHUNK_C * 128,
                Kdc,       CUDA_R_16F, 128, CHUNK_C * 128,
                ssm_state, CUDA_R_32F, 128, 128 * 128, H_v) != 0) return -1;
    }

    // 7. Intra-chunk attention: O_f32 += M_attn_f16 @ Delta_f16 (all B_v chunks in parallel!)
    if (batched_gemm_rm(ctx->cublas, false, false, CHUNK_C, 128, CHUNK_C, 1.0f, 1.0f,
            M_attn_f16, CUDA_R_16F, CHUNK_C, CHUNK_C * CHUNK_C,
            Delta_f16,  CUDA_R_16F, 128,     CHUNK_C * 128,
            O_f32,      CUDA_R_32F, 128,     CHUNK_C * 128, (int)B_v) != 0) return -1;

    // 8. Fused scale(1/sqrt(128)) + RMSNormGated(O, z) -> out_f32 + optional out_f16!
    {
        dim3 grid(H_v, M);
        k_gdn_chunk_out_norm_gated<<<grid, 128, 0, s>>>(
            O_f32, z_in, ssm_norm_w, out_f32, (half*)out_f16, M, H_v, eps, gate_sigmoid);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
