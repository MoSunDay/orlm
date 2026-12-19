#include "deltanet/deltanet_internal.cuh"
#include "quant_tables.cuh"
#include <stdio.h>
#include <math.h>

static constexpr int GDN_FUSED_MAX_H = 128;
static constexpr int GDN_FUSED_MAX_B = 16;
static constexpr int GDN_MULTI_MAX_T = 9;

static __device__ __forceinline__ float gdn_f4_dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

static __device__ __forceinline__ float4 gdn_f4_scale(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

static __device__ __forceinline__ void gdn_f4_rank1(float4& s, float4 k, float gv, float delta) {
    s.x = gv * s.x + k.x * delta;
    s.y = gv * s.y + k.y * delta;
    s.z = gv * s.z + k.z * delta;
    s.w = gv * s.w + k.w * delta;
}

static __device__ __forceinline__ float gdn_l2_inv_norm_f4(float4 x, float eps) {
    const float sq = orlm_warp_reduce_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
    return rsqrtf(sq + eps);
}

static __device__ __forceinline__ void gdn_fused_norm_gated_epilogue(
    uint32_t* done_counter, int done_key,
    float* out_f32, half* out_f16, block_q8_1* out_q8_1,
    const float* z_in, const float* norm_w,
    size_t row_base, int warp, int lane, float eps, int gate_sigmoid)
{
    __shared__ int s_is_last;
    __shared__ float s_w[4];
    __threadfence();
    __syncthreads();
    const int tid = warp * 32 + lane;
    if (tid == 0) {
        uint32_t prev = atomicAdd(&done_counter[done_key], 1u);
        if (prev == 7u) { done_counter[done_key] = 0u; s_is_last = 1; }
        else            { s_is_last = 0; }
    }
    __syncthreads();
    if (!s_is_last) return;

    const size_t idx = row_base * 128 + tid;
    const float x = __ldcg(&out_f32[idx]);
    const float sq = orlm_warp_reduce_sum(x * x);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float vv = (lane < 4) ? s_w[lane] : 0.0f;
        vv = orlm_warp_reduce_sum(vv);
        if (lane == 0) s_w[0] = rsqrtf(vv / 128.0f + eps);
    }
    __syncthreads();

    const float z = z_in[idx];
    const float sig_z = 1.0f / (1.0f + expf(-z));
    const float val = x * s_w[0] * norm_w[tid] * (gate_sigmoid ? sig_z : (z * sig_z));
    out_f32[idx] = val;
    if (out_f16) out_f16[idx] = __float2half(val);
    if (out_q8_1) {
        const float amax = orlm_warp_reduce_max(fabsf(val));
        const float sc = amax / 127.0f;
        const float inv_sc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t)__float2int_rn(val * inv_sc);
        const float sum_q = orlm_warp_reduce_sum((float)q);
        block_q8_1* dst = out_q8_1 + row_base * 4 + warp;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * sum_q);
    }
}

// ============================================================================
// 1. Causal Depthwise Conv1D (d_conv = 4) + SiLU + Conv State Update
// ============================================================================
__global__ void k_gdn_conv1d_silu_shift(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ qkv_out,
    int M, int conv_dim, int update_state)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    float s0 = conv_state[0 * conv_dim + c];
    float s1 = conv_state[1 * conv_dim + c];
    float s2 = conv_state[2 * conv_dim + c];
    for (int t = 0; t < M; ++t) {
        const float x = qkv_in[(size_t)t * conv_dim + c];
        const float acc = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
        qkv_out[(size_t)t * conv_dim + c] = acc / (1.0f + expf(-acc));
        s0 = s1; s1 = s2; s2 = x;
    }
    if (update_state) {
        conv_state[0 * conv_dim + c] = s0;
        conv_state[1 * conv_dim + c] = s1;
        conv_state[2 * conv_dim + c] = s2;
    }
}

__global__ void k_gdn_conv1d_silu(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, float* __restrict__ qkv_out,
    int M, int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= conv_dim || t >= M) return;
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    auto get_x = [&](int idx) -> float {
        return (idx < 0) ? conv_state[(idx + 3) * conv_dim + c] : qkv_in[(size_t)idx * conv_dim + c];
    };
    const float acc = get_x(t - 3) * w.x + get_x(t - 2) * w.y + get_x(t - 1) * w.z + get_x(t) * w.w;
    qkv_out[(size_t)t * conv_dim + c] = acc / (1.0f + expf(-acc));
}

__global__ void k_gdn_conv_state_update(
    const float* __restrict__ conv_state_prev, const float* __restrict__ qkv_in,
    float* __restrict__ conv_state_dst, int n_acc, int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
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
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    uint8_t* __restrict__ conv_state_slab, size_t slot_stride_bytes,
    float* __restrict__ qkv_out, int B, int conv_dim, orlm_batch_meta_t meta, const orlm_batch_meta_t* __restrict__ meta_dev)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= conv_dim || b >= B) return;
    const int slot_id = meta_dev ? meta_dev->slot[b] : meta.slot[b];
    float* cs = (float*)(conv_state_slab + (size_t)slot_id * slot_stride_bytes);
    const float s0 = cs[0 * conv_dim + c], s1 = cs[1 * conv_dim + c], s2 = cs[2 * conv_dim + c];
    const float x = qkv_in[(size_t)b * conv_dim + c];
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    const float acc = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
    qkv_out[(size_t)b * conv_dim + c] = acc / (1.0f + expf(-acc));
    cs[0 * conv_dim + c] = s1; cs[1 * conv_dim + c] = s2; cs[2 * conv_dim + c] = x;
}

// ============================================================================
// 2. Batched GDN Decode Core (128-bit float4 coalesced + Fused RMSNormGated)
// ============================================================================
__global__ void k_gdn_decode_core_batched(
    const float* __restrict__ qkv_conv_silu, const float* __restrict__ z_in,
    const float* __restrict__ alpha_raw, const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    uint8_t* __restrict__ ssm_state_slab, size_t slot_stride_bytes,
    float* __restrict__ out_f32, block_q8_1* __restrict__ out_q8_1,
    int H_k, int H_v, float eps, int head_grouped, int gate_sigmoid,
    int fuse_norm, orlm_batch_meta_t meta, const orlm_batch_meta_t* __restrict__ meta_dev, uint32_t* __restrict__ done_cnt)
{
    constexpr int D = 128;
    const int h = blockIdx.x, b = blockIdx.z;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int col_in_warp = lane >> 3, lane_in_col = lane & 7;
    const int col = (blockIdx.y * 4 + warp) * 4 + col_in_warp;

    const int slot_id = meta_dev ? meta_dev->slot[b] : meta.slot[b];
    float* ssm_state = (float*)(ssm_state_slab + (size_t)slot_id * slot_stride_bytes);
    float4* state_col4 = reinterpret_cast<float4*>(ssm_state + ((size_t)h * D + col) * D);
    float4 s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] = state_col4[v * 8 + lane_in_col];

    const int conv_dim = (2 * H_k + H_v) * D;
    const float* row_qkv = qkv_conv_silu + (size_t)b * conv_dim;
    const float4* q_ptr4 = reinterpret_cast<const float4*>(row_qkv + hk * D);
    const float4* k_ptr4 = reinterpret_cast<const float4*>(row_qkv + (H_k + hk) * D);
    const float vc = row_qkv[(2 * H_k + h) * D + col];

    const float inv_k = gdn_l2_inv_norm_f4(k_ptr4[lane], eps);
    float4 k4[4];
    float kv_part = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        k4[v] = gdn_f4_scale(k_ptr4[v * 8 + lane_in_col], inv_k);
        kv_part += gdn_f4_dot(s[v], k4[v]);
    }
    const float bv = 1.0f / (1.0f + expf(-beta_raw[(size_t)b * H_v + h]));
    const float al = alpha_raw[(size_t)b * H_v + h] + dt_bias[h];
    const float sp = (al > 20.0f) ? al : log1pf(expf(al));
    const float gv = expf(sp * ssm_a[h]);
    const float kv_col = orlm_subwarp_reduce_sum<8>(kv_part);
    const float delta = (vc - gv * kv_col) * bv;

    const float inv_q = gdn_l2_inv_norm_f4(q_ptr4[lane], eps) * 0.08838834764831845f;
    float out_part = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        gdn_f4_rank1(s[v], k4[v], gv, delta);
        state_col4[v * 8 + lane_in_col] = s[v];
        out_part += gdn_f4_dot(s[v], q_ptr4[v * 8 + lane_in_col]);
    }
    const float out_col = orlm_subwarp_reduce_sum<8>(out_part) * inv_q;
    if (lane_in_col == 0) out_f32[((size_t)b * H_v + h) * D + col] = out_col;

    if (fuse_norm) {
        gdn_fused_norm_gated_epilogue(
            done_cnt, b * GDN_FUSED_MAX_H + h,
            out_f32, nullptr, out_q8_1, z_in, norm_w,
            (size_t)b * H_v + h, warp, lane, eps, gate_sigmoid);
    }
}

// ============================================================================
// 3A. Lean M=1 (n_replay=0) float4 Coalesced + Fused RMSNormGated (1 launch!)
//     Grid: (H_v, 8), Block: (32, 4) = 128 threads, 64 regs, 0 spills!
// ============================================================================
__global__ void __launch_bounds__(128, 8) k_gdn_decode_m1_f4(
    const float* __restrict__ qkv_conv_silu, const float* __restrict__ z_in,
    const float* __restrict__ alpha_raw, const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w,
    float* __restrict__ ssm_state, float* __restrict__ out_f32,
    half* __restrict__ out_f16, block_q8_1* __restrict__ out_q8_1,
    int H_k, int H_v, float eps, int head_grouped, int gate_sigmoid,
    float* __restrict__ pk, float* __restrict__ pv,
    float* __restrict__ pg, float* __restrict__ pb,
    int save_pending, int fuse_norm, uint32_t* __restrict__ done_cnt)
{
    constexpr int D = 128;
    const int h = blockIdx.x;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int col_in_warp = lane >> 3, lane_in_col = lane & 7;
    const int col = (blockIdx.y * 4 + warp) * 4 + col_in_warp;

    float4* state_col4 = reinterpret_cast<float4*>(ssm_state + ((size_t)h * D + col) * D);
    float4 s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] = state_col4[v * 8 + lane_in_col];

    const float4* q_ptr4 = reinterpret_cast<const float4*>(qkv_conv_silu + hk * D);
    const float4* k_ptr4 = reinterpret_cast<const float4*>(qkv_conv_silu + (H_k + hk) * D);
    const float vc = qkv_conv_silu[(2 * H_k + h) * D + col];

    const float inv_k = gdn_l2_inv_norm_f4(k_ptr4[lane], eps);
    float4 k4[4];
    float kv_part = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        k4[v] = gdn_f4_scale(k_ptr4[v * 8 + lane_in_col], inv_k);
        kv_part += gdn_f4_dot(s[v], k4[v]);
    }
    const float bv = 1.0f / (1.0f + expf(-beta_raw[h]));
    const float al = alpha_raw[h] + dt_bias[h];
    const float sp = (al > 20.0f) ? al : log1pf(expf(al));
    const float g_log = sp * ssm_a[h];
    const float gv = expf(g_log);

    if (save_pending && pk != nullptr) {
        const bool is_first_for_hk = head_grouped ? ((h % (H_v / H_k)) == 0) : (h < H_k);
        if (blockIdx.y == 0 && warp == 0 && col_in_warp == 0 && is_first_for_hk) {
            float4* dk4 = reinterpret_cast<float4*>(pk + (size_t)hk * D);
#pragma unroll
            for (int v = 0; v < 4; ++v) dk4[v * 8 + lane_in_col] = k4[v];
        }
        if (lane_in_col == 0) {
            pv[(size_t)h * D + col] = vc;
            if (blockIdx.y == 0 && warp == 0 && col_in_warp == 0) { pg[h] = g_log; pb[h] = bv; }
        }
    }

    const float kv_col = orlm_subwarp_reduce_sum<8>(kv_part);
    const float delta = (vc - gv * kv_col) * bv;
    const float inv_q = gdn_l2_inv_norm_f4(q_ptr4[lane], eps) * 0.08838834764831845f;
    float out_part = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        gdn_f4_rank1(s[v], k4[v], gv, delta);
        if (!save_pending) state_col4[v * 8 + lane_in_col] = s[v];
        out_part += gdn_f4_dot(s[v], q_ptr4[v * 8 + lane_in_col]);
    }
    const float out_col = orlm_subwarp_reduce_sum<8>(out_part) * inv_q;
    if (lane_in_col == 0) out_f32[(size_t)h * D + col] = out_col;

    if (fuse_norm) {
        gdn_fused_norm_gated_epilogue(
            done_cnt, h, out_f32, out_f16, out_q8_1,
            z_in, norm_w, (size_t)h, warp, lane, eps, gate_sigmoid);
    }
}

// ============================================================================
// 3B. Multi-Token / Replay float4 Coalesced + Cooperative SMEM Preload Kernel
//     Grid: (H_v, 4), Block: (32, 8) = 256 threads (32 cols/CTA, 64 regs, 0 spills)
// ============================================================================
__global__ void k_gdn_decode_multi_f4(
    const float* __restrict__ qkv_conv_silu,
    const float* __restrict__ alpha_raw, const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    float* __restrict__ ssm_state, float* __restrict__ raw_out,
    int M, int H_k, int H_v, float eps, int head_grouped,
    float* __restrict__ pk, float* __restrict__ pv,
    float* __restrict__ pg, float* __restrict__ pb,
    const float* __restrict__ r_pk, const float* __restrict__ r_pv,
    const float* __restrict__ r_pg, const float* __restrict__ r_pb,
    int n_replay_imm, const int32_t* __restrict__ n_replay_dev, int save_pending)
{
    constexpr int D = 128;
    constexpr int N_WARPS = 8;
    const int n_replay = n_replay_dev ? *n_replay_dev : n_replay_imm;
    const int h = blockIdx.x;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int col_in_warp = lane >> 3, lane_in_col = lane & 7;
    const int col = (blockIdx.y * N_WARPS + warp) * 4 + col_in_warp;

    __shared__ float4 s_k[GDN_MULTI_MAX_T][32];
    __shared__ float4 s_q[GDN_MULTI_MAX_T][32];
    __shared__ float  s_gv[GDN_MULTI_MAX_T];
    __shared__ float  s_bv[GDN_MULTI_MAX_T];

    float4* state_col4 = reinterpret_cast<float4*>(ssm_state + ((size_t)h * D + col) * D);
    float4 s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] = state_col4[v * 8 + lane_in_col];

    if (n_replay > 0 && r_pk != nullptr) {
        for (int t = warp; t < n_replay; t += N_WARPS) {
            s_k[t][lane] = reinterpret_cast<const float4*>(r_pk + ((size_t)t * H_k + hk) * D)[lane];
            if (lane == 0) {
                s_gv[t] = expf(r_pg[(size_t)t * H_v + h]);
                s_bv[t] = r_pb[(size_t)t * H_v + h];
            }
        }
        __syncthreads();
        for (int t = 0; t < n_replay; ++t) {
            const float vc = r_pv[((size_t)t * H_v + h) * D + col];
            const float gv = s_gv[t], bv = s_bv[t];
            float4 k4[4];
            float kv_part = 0.0f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                k4[v] = s_k[t][v * 8 + lane_in_col];
                kv_part += gdn_f4_dot(s[v], k4[v]);
            }
            const float delta = (vc - gv * orlm_subwarp_reduce_sum<8>(kv_part)) * bv;
#pragma unroll
            for (int v = 0; v < 4; ++v) gdn_f4_rank1(s[v], k4[v], gv, delta);
        }
        if (save_pending || M == 0) {
#pragma unroll
            for (int v = 0; v < 4; ++v) state_col4[v * 8 + lane_in_col] = s[v];
        }
        if (M > 0) __syncthreads();
    }
    if (M == 0) return;

    const int conv_dim = (2 * H_k + H_v) * D;
    const float qk_scale = 0.08838834764831845f;
    const float dt_b = dt_bias[h], a_val = ssm_a[h];
    const bool is_first_for_hk = head_grouped ? ((h % (H_v / H_k)) == 0) : (h < H_k);

    for (int t = warp; t < M; t += N_WARPS) {
        const float* row_qkv = qkv_conv_silu + (size_t)t * conv_dim;
        const float4 kr = reinterpret_cast<const float4*>(row_qkv + (H_k + hk) * D)[lane];
        const float4 kn = gdn_f4_scale(kr, gdn_l2_inv_norm_f4(kr, eps));
        s_k[t][lane] = kn;

        const float4 qr = reinterpret_cast<const float4*>(row_qkv + hk * D)[lane];
        s_q[t][lane] = gdn_f4_scale(qr, gdn_l2_inv_norm_f4(qr, eps) * qk_scale);

        if (save_pending && pk != nullptr && blockIdx.y == 0 && is_first_for_hk) {
            reinterpret_cast<float4*>(pk + ((size_t)t * H_k + hk) * D)[lane] = kn;
        }
        if (lane == 0) {
            const float bv = 1.0f / (1.0f + expf(-beta_raw[(size_t)t * H_v + h]));
            const float al = alpha_raw[(size_t)t * H_v + h] + dt_b;
            const float sp = (al > 20.0f) ? al : log1pf(expf(al));
            const float g_log = sp * a_val;
            s_gv[t] = expf(g_log);
            s_bv[t] = bv;
            if (save_pending && pk != nullptr && blockIdx.y == 0) {
                pg[(size_t)t * H_v + h] = g_log;
                pb[(size_t)t * H_v + h] = bv;
            }
        }
    }
    __syncthreads();

    for (int t = 0; t < M; ++t) {
        const float vc = qkv_conv_silu[(size_t)t * conv_dim + (2 * H_k + h) * D + col];
        const float gv = s_gv[t], bv = s_bv[t];
        if (save_pending && pk != nullptr && lane_in_col == 0) pv[((size_t)t * H_v + h) * D + col] = vc;
        float4 k4[4];
        float kv_part = 0.0f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            k4[v] = s_k[t][v * 8 + lane_in_col];
            kv_part += gdn_f4_dot(s[v], k4[v]);
        }
        const float delta = (vc - gv * orlm_subwarp_reduce_sum<8>(kv_part)) * bv;
        float out_part = 0.0f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            gdn_f4_rank1(s[v], k4[v], gv, delta);
            out_part += gdn_f4_dot(s[v], s_q[t][v * 8 + lane_in_col]);
        }
        const float out_col = orlm_subwarp_reduce_sum<8>(out_part);
        if (lane_in_col == 0) raw_out[((size_t)t * H_v + h) * D + col] = out_col;
    }

    if (!save_pending) {
#pragma unroll
        for (int v = 0; v < 4; ++v) state_col4[v * 8 + lane_in_col] = s[v];
    }
}

// ============================================================================
// 3C. General float4 Fallback Core (arbitrary M > 9 or n_replay > 9)
// ============================================================================
__global__ void k_gdn_decode_core(
    const float* __restrict__ qkv_conv_silu,
    const float* __restrict__ alpha_raw, const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    float* __restrict__ ssm_state, float* __restrict__ raw_out,
    int M, int H_k, int H_v, float eps, int head_grouped,
    float* __restrict__ pk, float* __restrict__ pv,
    float* __restrict__ pg, float* __restrict__ pb,
    const float* __restrict__ r_pk, const float* __restrict__ r_pv,
    const float* __restrict__ r_pg, const float* __restrict__ r_pb,
    int n_replay_imm, const int32_t* __restrict__ n_replay_dev, int save_pending)
{
    constexpr int D = 128;
    const int n_replay = n_replay_dev ? *n_replay_dev : n_replay_imm;
    const int h = blockIdx.x;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int col_in_warp = lane >> 3, lane_in_col = lane & 7;
    const int col = (blockIdx.y * 4 + warp) * 4 + col_in_warp;

    float4* state_col4 = reinterpret_cast<float4*>(ssm_state + ((size_t)h * D + col) * D);
    float4 s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] = state_col4[v * 8 + lane_in_col];

    if (n_replay > 0 && r_pk != nullptr) {
        for (int t = 0; t < n_replay; ++t) {
            const float4* kt4 = reinterpret_cast<const float4*>(r_pk + ((size_t)t * H_k + hk) * D);
            const float vc = r_pv[((size_t)t * H_v + h) * D + col];
            const float gv = expf(r_pg[(size_t)t * H_v + h]), bv = r_pb[(size_t)t * H_v + h];
            float4 k4[4];
            float kv_part = 0.0f;
#pragma unroll
            for (int v = 0; v < 4; ++v) { k4[v] = kt4[v * 8 + lane_in_col]; kv_part += gdn_f4_dot(s[v], k4[v]); }
            const float delta = (vc - gv * orlm_subwarp_reduce_sum<8>(kv_part)) * bv;
#pragma unroll
            for (int v = 0; v < 4; ++v) gdn_f4_rank1(s[v], k4[v], gv, delta);
        }
        if (save_pending || M == 0) {
#pragma unroll
            for (int v = 0; v < 4; ++v) state_col4[v * 8 + lane_in_col] = s[v];
        }
    }
    if (M == 0) return;

    const int conv_dim = (2 * H_k + H_v) * D;
    const float qk_scale = 0.08838834764831845f;
    const float dt_b = dt_bias[h], a_val = ssm_a[h];
    for (int t = 0; t < M; ++t) {
        const float* row_qkv = qkv_conv_silu + (size_t)t * conv_dim;
        const float4* q_ptr4 = reinterpret_cast<const float4*>(row_qkv + hk * D);
        const float4* k_ptr4 = reinterpret_cast<const float4*>(row_qkv + (H_k + hk) * D);
        const float vc = row_qkv[(2 * H_k + h) * D + col];
        const float inv_k = gdn_l2_inv_norm_f4(k_ptr4[lane], eps);
        float4 k4[4];
        float kv_part = 0.0f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            k4[v] = gdn_f4_scale(k_ptr4[v * 8 + lane_in_col], inv_k);
            kv_part += gdn_f4_dot(s[v], k4[v]);
        }
        const float bv = 1.0f / (1.0f + expf(-beta_raw[(size_t)t * H_v + h]));
        const float al = alpha_raw[(size_t)t * H_v + h] + dt_b;
        const float sp = (al > 20.0f) ? al : log1pf(expf(al));
        const float g_log = sp * a_val, gv = expf(g_log);
        if (save_pending && pk != nullptr) {
            const bool is_first_for_hk = head_grouped ? ((h % (H_v / H_k)) == 0) : (h < H_k);
            if (blockIdx.y == 0 && warp == 0 && col_in_warp == 0 && is_first_for_hk) {
                float4* dk4 = reinterpret_cast<float4*>(pk + ((size_t)t * H_k + hk) * D);
#pragma unroll
                for (int v = 0; v < 4; ++v) dk4[v * 8 + lane_in_col] = k4[v];
            }
            if (lane_in_col == 0) {
                pv[((size_t)t * H_v + h) * D + col] = vc;
                if (blockIdx.y == 0 && warp == 0 && col_in_warp == 0) {
                    pg[(size_t)t * H_v + h] = g_log; pb[(size_t)t * H_v + h] = bv;
                }
            }
        }
        const float delta = (vc - gv * orlm_subwarp_reduce_sum<8>(kv_part)) * bv;
        const float inv_q = gdn_l2_inv_norm_f4(q_ptr4[lane], eps) * qk_scale;
        float out_part = 0.0f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            gdn_f4_rank1(s[v], k4[v], gv, delta);
            out_part += gdn_f4_dot(s[v], q_ptr4[v * 8 + lane_in_col]);
        }
        const float out_col = orlm_subwarp_reduce_sum<8>(out_part) * inv_q;
        if (lane_in_col == 0) raw_out[((size_t)t * H_v + h) * D + col] = out_col;
    }
    if (!save_pending) {
#pragma unroll
        for (int v = 0; v < 4; ++v) state_col4[v * 8 + lane_in_col] = s[v];
    }
}

// ============================================================================
// 4. Fused RMSNormGated: out = rms_norm(raw_out, ssm_norm_w, eps) * gate(z)
// ============================================================================
__global__ void k_gdn_norm_gated(
    const float* __restrict__ raw_out, const float* __restrict__ z_in,
    const float* __restrict__ norm_w, float* __restrict__ out_f32,
    half* __restrict__ out_f16, block_q8_1* __restrict__ out_q8_1,
    int H_v, float eps, float extra_scale, int gate_sigmoid)
{
    const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    const int warp = d >> 5, lane = d & 31;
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
    const float val = x * s_w[0] * norm_w[d] * (gate_sigmoid ? sig_z : (z * sig_z));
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
    const float* qkv_conv_silu, const float* z_in,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm_w,
    float* ssm_state, float* out_f32, void* out_f16,
    int M, int H_k, int H_v, float eps, int head_grouped, int gate_sigmoid)
{
    cudaStream_t s = ctx->compute_stream;
    if (M == 1 && H_v <= GDN_FUSED_MAX_H) {
        k_gdn_decode_m1_f4<<<dim3(H_v, 8), dim3(32, 4), 0, s>>>(
            qkv_conv_silu, z_in, alpha_raw, beta_raw, dt_bias, ssm_a, ssm_norm_w,
            ssm_state, out_f32, (half*)out_f16, nullptr,
            H_k, H_v, eps, head_grouped, gate_sigmoid,
            nullptr, nullptr, nullptr, nullptr, 0, 1, ctx->d_sync_counters + ORLM_CTX_GDN_M1_DONE_OFF);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (M >= 1 && M <= GDN_MULTI_MAX_T) {
        k_gdn_decode_multi_f4<<<dim3(H_v, 4), dim3(32, 8), 0, s>>>(
            qkv_conv_silu, alpha_raw, beta_raw, dt_bias, ssm_a,
            ssm_state, out_f32, M, H_k, H_v, eps, head_grouped,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0);
    } else {
        k_gdn_decode_core<<<dim3(H_v, 8), dim3(32, 4), 0, s>>>(
            qkv_conv_silu, alpha_raw, beta_raw, dt_bias, ssm_a,
            ssm_state, out_f32, M, H_k, H_v, eps, head_grouped,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0);
    }
    k_gdn_norm_gated<<<dim3(H_v, M), 128, 0, s>>>(
        out_f32, z_in, ssm_norm_w, out_f32, (half*)out_f16, nullptr, H_v, eps, 1.0f, gate_sigmoid);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" {

int orlm_gdn_conv1d_silu(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_in, const float* conv_w,
    float* conv_state, float* qkv_out,
    int M, int conv_dim, int d_conv, int update_state)
{
    (void)d_conv;
    cudaStream_t s = ctx->compute_stream;
    if (M <= 16) {
        k_gdn_conv1d_silu_shift<<<(conv_dim + 127) / 128, 128, 0, s>>>(
            qkv_in, conv_w, conv_state, qkv_out, M, conv_dim, update_state);
    } else {
        k_gdn_conv1d_silu<<<dim3((conv_dim + 255) / 256, M), 256, 0, s>>>(qkv_in, conv_w, conv_state, qkv_out, M, conv_dim);
        if (update_state) {
            k_gdn_conv_state_update<<<(conv_dim + 255) / 256, 256, 0, s>>>(conv_state, qkv_in, conv_state, M, conv_dim);
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_conv_commit(
    orlm_cuda_ctx_t* ctx,
    const float* conv_state_prev, const float* qkv_in, float* conv_state_dst,
    int n_acc, int conv_dim)
{
    k_gdn_conv_state_update<<<(conv_dim + 255) / 256, 256, 0, ctx->compute_stream>>>(
        conv_state_prev, qkv_in, conv_state_dst, n_acc, conv_dim);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_decode_fused(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu, const float* z_in,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm_w,
    float* ssm_state, float* out_f32, void* out_q8_1,
    int M, int H_k, int H_v, int head_dim, float eps,
    int head_grouped, int gate_sigmoid, const orlm_gdn_replay_t* replay)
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
    const int n_rep = replay ? replay->n_replay : 0;
    const int32_t* n_rep_dev = replay ? replay->n_replay_dev : nullptr;
    const int savep = replay ? replay->save_pending : 0;

    if (M == 1 && n_rep == 0 && n_rep_dev == nullptr && H_v <= GDN_FUSED_MAX_H) {
        k_gdn_decode_m1_f4<<<dim3(H_v, 8), dim3(32, 4), 0, s>>>(
            qkv_conv_silu, z_in, alpha_raw, beta_raw, dt_bias, ssm_a, ssm_norm_w,
            ssm_state, out_f32, nullptr, (block_q8_1*)out_q8_1,
            H_k, H_v, eps, head_grouped, gate_sigmoid, pk, pv, pg, pb, savep, 1, ctx->d_sync_counters + ORLM_CTX_GDN_M1_DONE_OFF);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    if (M >= 1 && M <= GDN_MULTI_MAX_T && n_rep <= GDN_MULTI_MAX_T) {
        k_gdn_decode_multi_f4<<<dim3(H_v, 4), dim3(32, 8), 0, s>>>(
            qkv_conv_silu, alpha_raw, beta_raw, dt_bias, ssm_a,
            ssm_state, out_f32, M, H_k, H_v, eps, head_grouped,
            pk, pv, pg, pb, r_pk, r_pv, r_pg, r_pb, n_rep, n_rep_dev, savep);
    } else {
        k_gdn_decode_core<<<dim3(H_v, 8), dim3(32, 4), 0, s>>>(
            qkv_conv_silu, alpha_raw, beta_raw, dt_bias, ssm_a,
            ssm_state, out_f32, M, H_k, H_v, eps, head_grouped,
            pk, pv, pg, pb, r_pk, r_pv, r_pg, r_pb, n_rep, n_rep_dev, savep);
    }
    k_gdn_norm_gated<<<dim3(H_v, M), 128, 0, s>>>(
        out_f32, z_in, ssm_norm_w, out_f32, nullptr, (block_q8_1*)out_q8_1, H_v, eps, 1.0f, gate_sigmoid);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_conv1d_silu_batched(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_in, const float* conv_w,
    void* conv_state_slab, size_t slot_stride_bytes, float* qkv_out,
    int B, int conv_dim, int d_conv, orlm_batch_meta_t meta)
{
    (void)d_conv;
    k_gdn_conv1d_silu_batched<<<dim3((conv_dim + 255) / 256, B), 256, 0, ctx->compute_stream>>>(
        qkv_in, conv_w, (uint8_t*)conv_state_slab, slot_stride_bytes, qkv_out, B, conv_dim, meta, nullptr);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_conv1d_silu_batched_dev(
    orlm_cuda_ctx_t* ctx, const float* qkv_in, const float* conv_w,
    void* conv_state_slab, size_t slot_stride_bytes, float* qkv_out,
    int B, int conv_dim, int d_conv, const orlm_batch_meta_t* meta_dev)
{
    (void)d_conv;
    orlm_batch_meta_t dummy = {};
    k_gdn_conv1d_silu_batched<<<dim3((conv_dim + 255) / 256, B), 256, 0, ctx->compute_stream>>>(
        qkv_in, conv_w, (uint8_t*)conv_state_slab, slot_stride_bytes, qkv_out, B, conv_dim, dummy, meta_dev);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_decode_fused_batched(
    orlm_cuda_ctx_t* ctx, const float* qkv_conv_silu, const float* z_in,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm_w,
    void* ssm_state_slab, size_t slot_stride_bytes, float* out_f32, void* out_q8_1,
    int B, int H_k, int H_v, int head_dim, float eps,
    int head_grouped, int gate_sigmoid, orlm_batch_meta_t meta)
{
    (void)head_dim;
    cudaStream_t s = ctx->compute_stream;
    const int fuse_norm = (B <= GDN_FUSED_MAX_B && H_v <= GDN_FUSED_MAX_H) ? 1 : 0;
    k_gdn_decode_core_batched<<<dim3(H_v, 8, B), dim3(32, 4), 0, s>>>(
        qkv_conv_silu, z_in, alpha_raw, beta_raw, dt_bias, ssm_a, ssm_norm_w,
        (uint8_t*)ssm_state_slab, slot_stride_bytes, out_f32, (block_q8_1*)out_q8_1,
        H_k, H_v, eps, head_grouped, gate_sigmoid, fuse_norm, meta, nullptr, ctx->d_sync_counters + ORLM_CTX_GDN_BATCH_DONE_OFF);
    if (!fuse_norm) {
        k_gdn_norm_gated<<<dim3(H_v, B), 128, 0, s>>>(
            out_f32, z_in, ssm_norm_w, out_f32, nullptr, (block_q8_1*)out_q8_1, H_v, eps, 1.0f, gate_sigmoid);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_decode_fused_batched_dev(
    orlm_cuda_ctx_t* ctx, const float* qkv_conv_silu, const float* z_in,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm_w,
    void* ssm_state_slab, size_t slot_stride_bytes, float* out_f32, void* out_q8_1,
    int B, int H_k, int H_v, int head_dim, float eps,
    int head_grouped, int gate_sigmoid, const orlm_batch_meta_t* meta_dev)
{
    (void)head_dim;
    cudaStream_t s = ctx->compute_stream;
    orlm_batch_meta_t dummy = {};
    const int fuse_norm = (B <= GDN_FUSED_MAX_B && H_v <= GDN_FUSED_MAX_H) ? 1 : 0;
    k_gdn_decode_core_batched<<<dim3(H_v, 8, B), dim3(32, 4), 0, s>>>(
        qkv_conv_silu, z_in, alpha_raw, beta_raw, dt_bias, ssm_a, ssm_norm_w,
        (uint8_t*)ssm_state_slab, slot_stride_bytes, out_f32, (block_q8_1*)out_q8_1,
        H_k, H_v, eps, head_grouped, gate_sigmoid, fuse_norm, dummy, meta_dev, ctx->d_sync_counters + ORLM_CTX_GDN_BATCH_DONE_OFF);
    if (!fuse_norm) {
        k_gdn_norm_gated<<<dim3(H_v, B), 128, 0, s>>>(
            out_f32, z_in, ssm_norm_w, out_f32, nullptr, (block_q8_1*)out_q8_1, H_v, eps, 1.0f, gate_sigmoid);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_gdn_flush_pending(
    orlm_cuda_ctx_t* ctx,
    float* ssm_state, const orlm_gdn_replay_t* replay,
    int H_k, int H_v, int head_dim, int head_grouped)
{
    (void)head_dim;
    if (!replay || replay->n_replay <= 0) return 0;
    const float* r_pk = replay->r_pk ? replay->r_pk : replay->pk;
    const float* r_pv = replay->r_pv ? replay->r_pv : replay->pv;
    const float* r_pg = replay->r_pg ? replay->r_pg : replay->pg;
    const float* r_pb = replay->r_pb ? replay->r_pb : replay->pb;
    if (replay->n_replay <= GDN_MULTI_MAX_T) {
        k_gdn_decode_multi_f4<<<dim3(H_v, 4), dim3(32, 8), 0, ctx->compute_stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ssm_state, nullptr, 0, H_k, H_v, 1e-6f, head_grouped,
            nullptr, nullptr, nullptr, nullptr, r_pk, r_pv, r_pg, r_pb, replay->n_replay, nullptr, 0);
    } else {
        k_gdn_decode_core<<<dim3(H_v, 8), dim3(32, 4), 0, ctx->compute_stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ssm_state, nullptr, 0, H_k, H_v, 1e-6f, head_grouped,
            nullptr, nullptr, nullptr, nullptr, r_pk, r_pv, r_pg, r_pb, replay->n_replay, nullptr, 0);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
