#include "deltanet/deltanet_internal.cuh"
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


int gdn_decode_small_prefill(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu,
    const float* z_in,
    const float* alpha_raw,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float* ssm_state,
    float* out_f32,
    void* out_f16,
    int M, int H_k, int H_v, float eps,
    int head_grouped, int gate_sigmoid)
{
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


} // extern "C"
