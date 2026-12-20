// cuda/dynareason/onto_router.cu
// Dynamic Prototype-Key Router + Null/Abstain Gate + deterministic Top-K (sm_70 / sm_75+).
// Reads bank metadata via device-side `orlm_onto_bank_dev_t` so CUDA Graphs stay valid across reloads.

#include "onto_common.cuh"

__global__ void k_onto_router_topk(
    const float* __restrict__ h_in,
    const float* __restrict__ q_proj,
    const float* __restrict__ null_key,
    float tau, float null_bias, float abstain_threshold,
    const orlm_onto_bank_dev_t* __restrict__ bank,
    int32_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_w,
    float* __restrict__ out_abstain_p,
    int32_t m_tokens, int32_t d_model, int32_t router_dim, int32_t top_k)
{
    const int m = blockIdx.x;
    if (m >= m_tokens) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t m_exp = bank ? bank->num_experts : 0;
    const float* keys = bank ? bank->router_keys : nullptr;
    int32_t* dst_idx = out_topk_idx + (size_t)m * top_k;
    float* dst_w = out_topk_w + (size_t)m * top_k;

    if (m_exp <= 0 || !keys || router_dim <= 0 || router_dim > DR_MAX_DIM_SMEM) {
        if (tid < top_k) { dst_idx[tid] = -1; dst_w[tid] = 0.0f; }
        if (tid == 0 && out_abstain_p) out_abstain_p[m] = 1.0f;
        return;
    }

    __shared__ float s_q[DR_MAX_DIM_SMEM];
    __shared__ float s_warps[4];
    __shared__ float s_top_cos[ORLM_DR_MAX_TOP_K];
    __shared__ int32_t s_top_idx[ORLM_DR_MAX_TOP_K];
    __shared__ float s_w_best_val[4];
    __shared__ int32_t s_w_best_idx[4];

    const float* h_row = h_in + (size_t)m * d_model;

    // 1. Project q = h @ q_proj^T (1 warp per output dim)
    for (int r = warp; r < router_dim; r += 4) {
        const float* qp = q_proj + (size_t)r * d_model;
        float acc = 0.0f;
        for (int d = lane; d < d_model; d += 32) {
            acc = fmaf(h_row[d], __ldg(qp + d), acc);
        }
        acc = dr_warp_sum(acc);
        if (lane == 0) s_q[r] = acc;
    }
    __syncthreads();

    // 2. L2-normalize q & null_key (exact match to PyTorch F.normalize eps=1e-8)
    float q_sq = 0.0f;
    float nk_sq = 0.0f;
    for (int r = tid; r < router_dim; r += 128) {
        const float qv = s_q[r];
        const float nv = __ldg(null_key + r);
        q_sq += qv * qv;
        nk_sq += nv * nv;
    }
    const float q_inv = 1.0f / fmaxf(sqrtf(dr_block_sum(q_sq, s_warps, tid, 4)), 1e-8f);
    const float nk_inv = 1.0f / fmaxf(sqrtf(dr_block_sum(nk_sq, s_warps, tid, 4)), 1e-8f);
    float null_dot = 0.0f;
    for (int r = tid; r < router_dim; r += 128) {
        const float qn = s_q[r] * q_inv;
        s_q[r] = qn;
        null_dot += qn * (__ldg(null_key + r) * nk_inv);
    }
    const float null_score = tau * dr_block_sum(null_dot, s_warps, tid, 4) + null_bias;

    // 3. Deterministic Top-K over arbitrary dynamic M_exp (tie-break: smaller index)
    const int k_eff = (top_k < m_exp) ? top_k : m_exp;
    for (int k_it = 0; k_it < k_eff; ++k_it) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (int e = tid; e < m_exp; e += 128) {
            bool already = false;
            for (int p = 0; p < k_it; ++p) {
                if (s_top_idx[p] == e) { already = true; break; }
            }
            if (already) continue;
            const float* kr = keys + (size_t)e * router_dim;
            float dot = 0.0f;
            float ksq = 0.0f;
            for (int r = 0; r < router_dim; ++r) {
                const float kv = __ldg(kr + r);
                dot = fmaf(s_q[r], kv, dot);
                ksq = fmaf(kv, kv, ksq);
            }
            const float c = dot / fmaxf(sqrtf(ksq), 1e-8f);
            if (c > best_v || (c == best_v && (best_i < 0 || e < best_i))) {
                best_v = c;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) { s_w_best_val[warp] = best_v; s_w_best_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int32_t gi = -1;
            for (int w = 0; w < 4; ++w) {
                const int32_t ci = s_w_best_idx[w];
                const float cv = s_w_best_val[w];
                if (ci >= 0 && (gi < 0 || cv > gv || (cv == gv && ci < gi))) { gv = cv; gi = ci; }
            }
            s_top_cos[k_it] = gv;
            s_top_idx[k_it] = gi;
        }
        __syncthreads();
    }

    // 4. Joint softmax over [tau * topk_cos[0..k_eff-1], null_score] + abstain_threshold gate
    if (tid == 0) {
        float max_l = null_score;
        for (int j = 0; j < k_eff; ++j) {
            const float sc = tau * s_top_cos[j];
            if (sc > max_l) max_l = sc;
        }
        const float null_exp = expf(null_score - max_l);
        float sum_e = null_exp;
        float exps[ORLM_DR_MAX_TOP_K];
        for (int j = 0; j < k_eff; ++j) {
            exps[j] = expf(tau * s_top_cos[j] - max_l);
            sum_e += exps[j];
        }
        const float inv_s = 1.0f / sum_e;
        float active_sum = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            if (j < k_eff) {
                float w = exps[j] * inv_s;
                if (abstain_threshold > 0.0f && s_top_cos[j] < abstain_threshold) w = 0.0f;
                dst_idx[j] = s_top_idx[j];
                dst_w[j] = w;
                active_sum += w;
            } else {
                dst_idx[j] = -1;
                dst_w[j] = 0.0f;
            }
        }
        if (out_abstain_p) {
            out_abstain_p[m] = (abstain_threshold > 0.0f) ? (1.0f - active_sum) : (null_exp * inv_s);
        }
    }
}

extern "C" int orlm_onto_router_topk(
    orlm_cuda_ctx_t* ctx, const float* h_in, const float* q_proj, const float* null_key,
    float tau, float null_bias, float abstain_threshold,
    const orlm_onto_bank_dev_t* bank_dev,
    int32_t* out_topk_idx, float* out_topk_w, float* out_abstain_p,
    int32_t m_tokens, int32_t d_model, int32_t router_dim, int32_t top_k)
{
    if (!ctx || !h_in || !q_proj || !null_key || !out_topk_idx || !out_topk_w) return -1;
    if (m_tokens <= 0 || d_model <= 0 || router_dim <= 0 || router_dim > DR_MAX_DIM_SMEM) return -1;
    if (top_k <= 0 || top_k > ORLM_DR_MAX_TOP_K) return -1;
    const float clamped_tau = fminf(fmaxf(tau, 0.5f), 64.0f);
    k_onto_router_topk<<<(unsigned int)m_tokens, 128, 0, ctx->compute_stream>>>(
        h_in, q_proj, null_key, clamped_tau, null_bias, abstain_threshold,
        bank_dev, out_topk_idx, out_topk_w, out_abstain_p,
        m_tokens, d_model, router_dim, top_k);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
