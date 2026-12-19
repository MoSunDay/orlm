// cuda/dynareason/onto_experts.cu
// Sparse Ontology-MoE E_rule (Low-Rank SwiGLU) and E_fact (Steep min-AND DynFFN) kernels (sm_70 / sm_75+).

#include "onto_common.cuh"

// ============================================================================
// 1. Sparse Low-Rank SwiGLU Rule Expert Residual Accumulation (E_rule)
//    Grid: (m_tokens, top_k), Block: 256 threads (8 warps).
// ============================================================================
__global__ void k_onto_rule_expert_add(
    const float* __restrict__ h_in,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const orlm_onto_bank_dev_t* __restrict__ bank,
    float* __restrict__ delta_inout,
    int32_t m_tokens, int32_t d_model, int32_t hook_layer_idx, int32_t top_k, float gamma_scale)
{
    const int m = blockIdx.x;
    const int k = blockIdx.y;
    if (m >= m_tokens || k >= top_k || !bank || gamma_scale == 0.0f) return;

    const int32_t exp_id = topk_idx[(size_t)m * top_k + k];
    const float w = topk_w[(size_t)m * top_k + k];
    if (exp_id < 0 || exp_id >= bank->num_experts || w <= 0.0f) return;
    if (hook_layer_idx < 0 || hook_layer_idx >= bank->num_hook_layers) return;

    const int32_t rank = bank->rank_rule;
    if (rank <= 0 || rank > DR_MAX_DIM_SMEM || !bank->slots) return;

    const orlm_onto_slot_t slot = bank->slots[exp_id];
    const int32_t dtype = slot.rule_dtype;
    const size_t layer_elems = (size_t)rank * d_model;
    const size_t layer_off = (size_t)hook_layer_idx * layer_elems;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* h_row = h_in + (size_t)m * d_model;

    __shared__ float s_mid[DR_MAX_DIM_SMEM];

    // 1a. mid[r] = silu(dot(h, U_gate[l, r])) * dot(h, U_up[l, r])
    for (int r = warp; r < rank; r += 8) {
        const size_t row_off = layer_off + (size_t)r * d_model;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int d = lane; d < d_model; d += 32) {
            const float hv = h_row[d];
            acc_g = fmaf(hv, dr_load_val(slot.rule_u_gate, row_off + d, dtype), acc_g);
            acc_u = fmaf(hv, dr_load_val(slot.rule_u_up, row_off + d, dtype), acc_u);
        }
        acc_g = dr_warp_sum(acc_g);
        acc_u = dr_warp_sum(acc_u);
        if (lane == 0) {
            const float silu_g = acc_g / (1.0f + expf(-acc_g));
            s_mid[r] = silu_g * acc_u;
        }
    }
    __syncthreads();

    // 1b. Accumulate delta[m, d] += (gamma_scale * w) * dot(V_down[l, d], s_mid)
    const float eff_scale = gamma_scale * w;
    float* dst_row = delta_inout + (size_t)m * d_model;
    for (int d = tid; d < d_model; d += 256) {
        const size_t v_off = layer_off + (size_t)d * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(s_mid[r], dr_load_val(slot.rule_v_down, v_off + r, dtype), acc);
        }
        atomicAdd(&dst_row[d], eff_scale * acc);
    }
}

// ============================================================================
// 2. Sparse Steep min-AND Key-Value Fact Expert Residual Accumulation (E_fact)
//    Grid: (m_tokens, top_k), Block: 256 threads (8 warps).
// ============================================================================
__global__ void k_onto_fact_dynffn_add(
    const float* __restrict__ h_in,
    const float* __restrict__ q_subj,
    const float* __restrict__ q_rel,
    float fact_tau, float fact_bias, float gate_floor,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const orlm_onto_bank_dev_t* __restrict__ bank,
    float* __restrict__ delta_inout,
    int32_t m_tokens, int32_t d_model, int32_t fact_dim, int32_t top_k, float gamma_scale)
{
    const int m = blockIdx.x;
    const int k = blockIdx.y;
    if (m >= m_tokens || k >= top_k || !bank || gamma_scale == 0.0f) return;

    const int32_t exp_id = topk_idx[(size_t)m * top_k + k];
    const float w = topk_w[(size_t)m * top_k + k];
    if (exp_id < 0 || exp_id >= bank->num_experts || w <= 0.0f || !bank->slots) return;

    const orlm_onto_slot_t slot = bank->slots[exp_id];
    const int32_t n_facts = slot.num_facts;
    if (n_facts <= 0 || fact_dim <= 0 || fact_dim > DR_MAX_DIM_SMEM) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* h_row = h_in + (size_t)m * d_model;

    __shared__ float s_qs[DR_MAX_DIM_SMEM];
    __shared__ float s_qr[DR_MAX_DIM_SMEM];
    __shared__ float s_warps[8];
    __shared__ float s_gate[DR_FACT_TILE];

    // 2a. Project & L2-normalize q_s(h) and q_r(h)
    for (int f = warp; f < fact_dim; f += 8) {
        const float* p_s = q_subj + (size_t)f * d_model;
        const float* p_r = q_rel + (size_t)f * d_model;
        float acc_s = 0.0f;
        float acc_r = 0.0f;
        for (int d = lane; d < d_model; d += 32) {
            const float hv = h_row[d];
            acc_s = fmaf(hv, __ldg(p_s + d), acc_s);
            acc_r = fmaf(hv, __ldg(p_r + d), acc_r);
        }
        acc_s = dr_warp_sum(acc_s);
        acc_r = dr_warp_sum(acc_r);
        if (lane == 0) { s_qs[f] = acc_s; s_qr[f] = acc_r; }
    }
    __syncthreads();

    float sq_s = 0.0f, sq_r = 0.0f;
    for (int f = tid; f < fact_dim; f += 256) {
        sq_s += s_qs[f] * s_qs[f];
        sq_r += s_qr[f] * s_qr[f];
    }
    const float inv_s = 1.0f / fmaxf(sqrtf(dr_block_sum(sq_s, s_warps, tid, 8)), 1e-8f);
    const float inv_r = 1.0f / fmaxf(sqrtf(dr_block_sum(sq_r, s_warps, tid, 8)), 1e-8f);
    for (int f = tid; f < fact_dim; f += 256) { s_qs[f] *= inv_s; s_qr[f] *= inv_r; }
    __syncthreads();

    auto eval_gate = [&](int fi) -> float {
        if (slot.fact_mask[fi] == 0) return 0.0f;
        const size_t base = (size_t)fi * fact_dim;
        float ds = 0.0f, dr = 0.0f, ns = 0.0f, nr = 0.0f;
        for (int j = 0; j < fact_dim; ++j) {
            const float ks = dr_load_val(slot.fact_k_subj, base + j, slot.fact_k_dtype);
            const float kr = dr_load_val(slot.fact_k_rel, base + j, slot.fact_k_dtype);
            ds = fmaf(s_qs[j], ks, ds);
            dr = fmaf(s_qr[j], kr, dr);
            ns = fmaf(ks, ks, ns);
            nr = fmaf(kr, kr, nr);
        }
        const float sim_s = ds / fmaxf(sqrtf(ns), 1e-8f);
        const float sim_r = dr / fmaxf(sqrtf(nr), 1e-8f);
        const float conj = fminf(sim_s, sim_r);
        float g = 1.0f / (1.0f + expf(-(fact_tau * conj + fact_bias)));
        if (gate_floor > 0.0f && g < gate_floor) g = 0.0f;
        return g;
    };

    // 2b. Pass 1: sum gates across all facts in shard
    float local_sum = 0.0f;
    for (int fi = tid; fi < n_facts; fi += 256) {
        const float g = eval_gate(fi);
        if (n_facts <= DR_FACT_TILE) s_gate[fi] = g;
        local_sum += g;
    }
    const float sum_g = dr_block_sum(local_sum, s_warps, tid, 8);
    if (sum_g <= 0.0f) return;
    const float norm_scale = (gamma_scale * w) / (sum_g + 1.0f);

    // 2c. Pass 2: weighted sum over V_obj rows into delta_inout[m, d]
    float* dst_row = delta_inout + (size_t)m * d_model;
    if (n_facts <= DR_FACT_TILE) {
        for (int d = tid; d < d_model; d += 256) {
            float acc = 0.0f;
            for (int fi = 0; fi < n_facts; ++fi) {
                const float g = s_gate[fi];
                if (g > 0.0f) acc = fmaf(g, dr_load_val(slot.fact_v_obj, (size_t)fi * d_model + d, slot.fact_v_dtype), acc);
            }
            if (acc != 0.0f) atomicAdd(&dst_row[d], norm_scale * acc);
        }
    } else {
        for (int t0 = 0; t0 < n_facts; t0 += DR_FACT_TILE) {
            const int t_cnt = ((t0 + DR_FACT_TILE) <= n_facts) ? DR_FACT_TILE : (n_facts - t0);
            for (int i = tid; i < t_cnt; i += 256) s_gate[i] = eval_gate(t0 + i);
            __syncthreads();
            for (int d = tid; d < d_model; d += 256) {
                float acc = 0.0f;
                for (int i = 0; i < t_cnt; ++i) {
                    const float g = s_gate[i];
                    if (g > 0.0f) acc = fmaf(g, dr_load_val(slot.fact_v_obj, (size_t)(t0 + i) * d_model + d, slot.fact_v_dtype), acc);
                }
                if (acc != 0.0f) atomicAdd(&dst_row[d], norm_scale * acc);
            }
            __syncthreads();
        }
    }
}

extern "C" {

int orlm_onto_rule_expert_add(
    orlm_cuda_ctx_t* ctx, const float* h_in, const int32_t* topk_idx, const float* topk_w,
    const orlm_onto_bank_dev_t* bank_dev, float* delta_inout,
    int32_t m_tokens, int32_t d_model, int32_t hook_layer_idx, int32_t top_k, float gamma_scale)
{
    if (!ctx || !h_in || !topk_idx || !topk_w || !delta_inout) return -1;
    if (m_tokens <= 0 || d_model <= 0 || top_k <= 0 || top_k > ORLM_DR_MAX_TOP_K) return -1;
    if (gamma_scale == 0.0f || !bank_dev) return 0;
    dim3 grid((unsigned int)m_tokens, (unsigned int)top_k);
    k_onto_rule_expert_add<<<grid, 256, 0, ctx->compute_stream>>>(
        h_in, topk_idx, topk_w, bank_dev, delta_inout,
        m_tokens, d_model, hook_layer_idx, top_k, gamma_scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int orlm_onto_fact_dynffn_add(
    orlm_cuda_ctx_t* ctx, const float* h_in, const float* q_subj, const float* q_rel,
    float fact_tau, float fact_bias, float gate_floor,
    const int32_t* topk_idx, const float* topk_w,
    const orlm_onto_bank_dev_t* bank_dev, float* delta_inout,
    int32_t m_tokens, int32_t d_model, int32_t fact_dim, int32_t top_k, float gamma_scale)
{
    if (!ctx || !h_in || !q_subj || !q_rel || !topk_idx || !topk_w || !delta_inout) return -1;
    if (m_tokens <= 0 || d_model <= 0 || fact_dim <= 0 || fact_dim > DR_MAX_DIM_SMEM) return -1;
    if (top_k <= 0 || top_k > ORLM_DR_MAX_TOP_K) return -1;
    if (gamma_scale == 0.0f || !bank_dev) return 0;
    const float clamped_tau = fminf(fmaxf(fact_tau, 4.0f), 64.0f);
    dim3 grid((unsigned int)m_tokens, (unsigned int)top_k);
    k_onto_fact_dynffn_add<<<grid, 256, 0, ctx->compute_stream>>>(
        h_in, q_subj, q_rel, clamped_tau, fact_bias, gate_floor,
        topk_idx, topk_w, bank_dev, delta_inout,
        m_tokens, d_model, fact_dim, top_k, gamma_scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // extern "C"
