#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct orlm_cuda_ctx;
typedef struct orlm_cuda_ctx orlm_cuda_ctx_t;

static const int32_t ORLM_DR_DTYPE_F32  = 0;
static const int32_t ORLM_DR_DTYPE_BF16 = 1;
static const int32_t ORLM_DR_DTYPE_F16  = 2;
static const int32_t ORLM_DR_MAX_TOP_K  = 8;

/// Device-side descriptor for a single dynamic Ontology-MoE expert shard.
/// Stored in a contiguous device array `d_slot_ptrs` so CUDA Graphs never bake
/// individual shard addresses and hot-reload can swap pointers via CoW slab updates.
typedef struct {
    const void*    rule_u_gate;   // [L, rank_rule, d_model]
    const void*    rule_u_up;     // [L, rank_rule, d_model]
    const void*    rule_v_down;   // [L, d_model, rank_rule]
    const void*    fact_k_subj;   // [F_e, fact_dim]
    const void*    fact_k_rel;    // [F_e, fact_dim]
    const void*    fact_v_obj;    // [F_e, d_model]
    const uint8_t* fact_mask;     // [F_e] U8 (1=active, 0=masked)
    int32_t        num_facts;     // F_e >= 1
    int32_t        rule_dtype;    // ORLM_DR_DTYPE_*
    int32_t        fact_k_dtype;  // ORLM_DR_DTYPE_*
    int32_t        fact_v_dtype;  // ORLM_DR_DTYPE_*
    int32_t        _pad;
} orlm_onto_slot_t;

/// Device-side indirect bank header (pinned device struct swapped atomically on reload).
typedef struct {
    const float*            router_keys;     // [num_experts, router_dim] F32
    const orlm_onto_slot_t* slots;           // [num_experts] device slot table
    int32_t                 num_experts;     // M_experts (0 => empty bank, exact 0.0)
    int32_t                 num_hook_layers; // L
    int32_t                 d_model;
    int32_t                 router_dim;
    int32_t                 rank_rule;
    int32_t                 fact_dim;
} orlm_onto_bank_dev_t;

/// 1. Dynamic Prototype-Key Router with explicit Null/Abstain gate and Top-K selection.
/// Writes `out_topk_idx [M_tok, top_k]`, `out_topk_w [M_tok, top_k]`, and optional
/// `out_abstain_p [M_tok]`. When `bank_dev->num_experts == 0` or similarities fall
/// below `abstain_threshold`, `out_topk_w` is exact 0.0f.
int orlm_onto_router_topk(
    orlm_cuda_ctx_t*            ctx,
    const float*                h_in,
    const float*                q_proj,
    const float*                null_key,
    float                       tau,
    float                       null_bias,
    float                       abstain_threshold,
    const orlm_onto_bank_dev_t* bank_dev,
    int32_t*                    out_topk_idx,
    float*                      out_topk_w,
    float*                      out_abstain_p,
    int32_t                     m_tokens,
    int32_t                     d_model,
    int32_t                     router_dim,
    int32_t                     top_k);

/// 2. Sparse Low-Rank SwiGLU Rule Expert residual accumulation (`E_rule`):
/// `delta_inout += gamma_scale * sum_k w_k * V_down(silu(U_gate(h)) * U_up(h))`.
/// Exact 0.000000 no-op when `w_k <= 0.0f` or `gamma_scale == 0.0f`.
int orlm_onto_rule_expert_add(
    orlm_cuda_ctx_t*            ctx,
    const float*                h_in,
    const int32_t*              topk_idx,
    const float*                topk_w,
    const orlm_onto_bank_dev_t* bank_dev,
    float*                      delta_inout,
    int32_t                     m_tokens,
    int32_t                     d_model,
    int32_t                     hook_layer_idx,
    int32_t                     top_k,
    float                       gamma_scale);

/// 3. Sparse steep `min-AND` Key-Value Fact Expert residual accumulation (`E_fact`):
/// `g_f = sigmoid(tau * min(<q_s, k_s>, <q_r, k_r>) + bias) * mask_f`,
/// `delta_inout += gamma_scale * sum_k w_k * sum_f (g_f / (sum_g + 1)) * v_obj[f]`.
/// Exact 0.000000 no-op when `w_k <= 0.0f` or `gamma_scale == 0.0f`.
int orlm_onto_fact_dynffn_add(
    orlm_cuda_ctx_t*            ctx,
    const float*                h_in,
    const float*                q_subj,
    const float*                q_rel,
    float                       fact_tau,
    float                       fact_bias,
    float                       gate_floor,
    const int32_t*              topk_idx,
    const float*                topk_w,
    const orlm_onto_bank_dev_t* bank_dev,
    float*                      delta_inout,
    int32_t                     m_tokens,
    int32_t                     d_model,
    int32_t                     fact_dim,
    int32_t                     top_k,
    float                       gamma_scale);

#ifdef __cplusplus
}
#endif
