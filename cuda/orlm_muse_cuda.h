#pragma once

#include "orlm_cuda.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Muse Glimmer 1.5 (30B INT4 fractional_q4 gs=256) + DFlash-2 CUDA Kernels
// ============================================================================

// --- 1. fractional_q4 (group_size=256) GEMV / Volta WMMA / Prefill GEMM ---
// W_packed: [N, K/2] uint8 (low nibble = even col, high nibble = odd col, uint4 0..15)
// W_so:     [N, K/256] half2 ({scale, offset}, dequant = (q + offset) * scale)
void orlm_muse_f32_to_f16(
    orlm_cuda_ctx_t* ctx,
    const float* src_f32,
    void* dst_f16,
    size_t n_elems);

void orlm_muse_q4_g256_gemv_m1(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    int N, int K,
    int add_residual);

void orlm_muse_q4_g256_wmma(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_residual);

void orlm_muse_q4_g256_mma_f16x(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    void* x_f16_and_scratch,
    size_t scratch_bytes,
    float* y_f32,
    int M, int N, int K,
    int add_residual);

void orlm_muse_q4_g256_dequant_f16(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    void* out_f16,
    int N, int K);

// Unified matmul dispatcher: M=1 -> gemv_m1, M=2..16 -> Volta WMMA, M>16 -> chunked dequant+cuBLAS FP16
// scratch_f16: reusable FP16 workspace of at least [min(N, 16384), K] halfs + [M, K] halfs
void orlm_muse_q4_g256_matmul(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    void* scratch_f16,
    size_t scratch_bytes,
    int M, int N, int K,
    int add_residual);

// --- 2. Muse Glimmer 1.5 Backbone Ops ---
// Embedding lookup from fractional_q4 [V, H]; optional weightless RMSNorm (apply_norm=1 target, 0 DFlash-2)
void orlm_muse_embed_q4_g256(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const int32_t* d_token_ids,
    float* out_f32,
    int M, int H, int vocab_size,
    int apply_norm, float rms_eps);

// RMSNorm (weight_f32 may be NULL for weightless norm); optional fused residual_in + x -> residual_out
void orlm_muse_rmsnorm_f32(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const float* weight_f32,
    float* out_f32,
    int M, int H, float eps);

void orlm_muse_rmsnorm_to_f16(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const float* weight_f32,
    void* out_f16,
    int M, int H, float eps);

void orlm_muse_swiglu_split_to_f16(
    orlm_cuda_ctx_t* ctx,
    const float* gate_up_f32,
    void* out_f16,
    int M, int I);

void orlm_muse_attn_gate_mul_to_f16(
    orlm_cuda_ctx_t* ctx,
    const float* attn_out_f32,
    const float* qkvg_f32,
    void* out_f16,
    int M, int q_dim, int kv_dim);

void orlm_muse_post_norm_res_add_f32(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const float* weight_f32,
    float* residual_f32,
    int M, int H, float eps);

// Fused SwiGLU on interleaved gate_up output [M, 2*I] -> [M, I]
void orlm_muse_swiglu_split_f32(
    orlm_cuda_ctx_t* ctx,
    const float* gate_up_f32,
    float* out_f32,
    int M, int I);

// Fused qkvg split + weightless QK-Norm (Q *= qk_scale) + optional half-split RoPE + FP16 KV write
// qkvg: [M, Q_dim + KV_dim + KV_dim + Q_dim] (Q=4096, K=256, V=256, G=4096)
// d_pos_meta: if non-null, reads pos_start = d_pos_meta[0] (CUDA Graph safe); else uses pos_start arg.
void orlm_muse_qkvg_prep_and_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* qkvg_f32,
    float* q_out_f32,
    void* k_cache_f16,
    void* v_cache_f16,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int kv_capacity, int is_swa,
    int apply_rope, float rope_theta,
    float rms_eps, float qk_scale,
    int pos_start, const int32_t* d_pos_meta);

// Attention output gating: attn_out[m, i] *= sigmoid(qkvg[m, Q_dim + 2*KV_dim + i])
void orlm_muse_attn_gate_mul_f32(
    orlm_cuda_ctx_t* ctx,
    float* attn_out_f32,
    const float* qkvg_f32,
    int M, int q_dim, int kv_dim);

// Muse causal attention (32Q/2KV, head_dim=128, FP16 KV; supports both SWA-2048 ring and Global linear KV)
void orlm_muse_attn_f32(
    orlm_cuda_ctx_t* ctx,
    const float* q_f32,
    const void* k_cache_f16,
    const void* v_cache_f16,
    float* out_f32,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int kv_capacity, int is_swa, int swa_window,
    int pos_start, const int32_t* d_pos_meta);

// Final logit scaling + tanh softcap (20.0 * tanh(x * mult / 20.0)) and optional per-row argmax
void orlm_muse_logit_softcap_f32(
    orlm_cuda_ctx_t* ctx,
    float* logits_f32,
    int32_t* d_argmax_out, // optional (may be NULL)
    int M, int vocab_size,
    float output_mult, float softcap);

// Fused Q4-G256 LM-Head + Softcap + Greedy Argmax (zero [M, V] HBM logit writeback! M=1..16)
void orlm_muse_lm_head_argmax_q4_g256(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    int32_t* d_argmax_out,
    float* d_scratch_blk_val, // [M * max_blocks]
    int32_t* d_scratch_blk_idx, // [M * max_blocks]
    int M, int vocab_size, int H);

void orlm_muse_lm_head_argmax_q4_g256_f16(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const void* x_f16,
    int32_t* d_argmax_out,
    float* d_scratch_blk_val,
    int32_t* d_scratch_blk_idx,
    int M, int vocab_size, int H);

// Capture layer hidden state [M, H] into slot `cap_idx` of d_capture [M, 5 * H]
void orlm_muse_capture_hidden_f32(
    orlm_cuda_ctx_t* ctx,
    const float* h_f32,
    float* d_capture_f32,
    int M, int H, int cap_idx, int num_caps);

// --- 3. DFlash-2 MTP Drafter Ops ---
// FP16 weight matmul for conv kernel_projection [N=1664, K=6656] and selector hidden_proj [N=256, K=6656]
void orlm_dflash_f16_matmul_f32(
    orlm_cuda_ctx_t* ctx,
    const void* W_f16,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K);

void orlm_dflash_f16_matmul_f32_scratch(
    orlm_cuda_ctx_t* ctx,
    const void* W_f16,
    const float* x_f32,
    float* y_f32,
    void* scratch_f16,
    size_t scratch_bytes,
    int M, int N, int K);

// 2-tap grouped dynamic depthwise conv (group_size=16, side=0 input / side=1 output)
void orlm_dflash_grouped_conv_f32(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const float* delta_f32,     // [B, 2, taps, n_groups]
    const float* base_f32,      // [2, taps, H]
    float* out_f32,
    int B, int H, int taps, int group_size, int side);

// DFlash context KV injection: split kv [M, 2*KV_dim], apply k_norm + RoPE, write to SWA-2048 ring
void orlm_dflash_inject_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* kv_f32,
    const float* k_norm_w_f32,
    void* k_cache_f16,
    void* v_cache_f16,
    int M, int n_kv_heads, int head_dim,
    int swa_capacity, float rope_theta, float rms_eps,
    int pos_start, const int32_t* d_pos_meta);

// DFlash block QKV prep: split qkv [B, Q+K+V], apply q_norm/k_norm + RoPE -> q_out, blk_k_f16, blk_v_f16
void orlm_dflash_block_qkv_prep(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_f32,
    const float* q_norm_w_f32,
    const float* k_norm_w_f32,
    float* q_out_f32,
    void* blk_k_f16,
    void* blk_v_f16,
    int B, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float rms_eps,
    int pos_start, const int32_t* d_pos_meta);

// DFlash non-causal block attention over [cached SWA-2048 KV (0..ctx_len-1) ++ block KV (0..B-1)]
void orlm_dflash_block_attn_f32(
    orlm_cuda_ctx_t* ctx,
    const float* q_f32,
    const void* ctx_k_cache_f16,
    const void* ctx_v_cache_f16,
    const void* blk_k_f16,
    const void* blk_v_f16,
    float* out_f32,
    int B, int n_heads, int n_kv_heads, int head_dim,
    int swa_capacity, int ctx_pos_end, const int32_t* d_pos_meta);

// Fused Q4-G256 LM-Head + Top-16 per slot (slots 1..B-1, no softcap/multiplier for DFlash-2)
void orlm_dflash_lm_head_topk16_q4_g256(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32, // [n_slots, H] (already offset to slot 1)
    int32_t* d_cand_ids,   // [n_slots, 16]
    float* d_unary_logits, // [n_slots, 16]
    float* d_scratch_val,  // [n_slots, max_blocks * 16]
    int32_t* d_scratch_id, // [n_slots, max_blocks * 16]
    int n_slots, int vocab_size, int H);

void orlm_dflash_lm_head_topk16_q4_g256_f16(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const void* x_f16,
    int32_t* d_cand_ids,
    float* d_unary_logits,
    float* d_scratch_val,
    int32_t* d_scratch_id,
    int n_slots, int vocab_size, int H);

// CandidateSelector path walk on GPU (greedy or probabilistic with uniforms + temperature)
void orlm_dflash_select_path(
    orlm_cuda_ctx_t* ctx,
    const void* pred_cb_f16,  // [V, rank]
    const void* succ_cb_f16,  // [V, rank]
    const float* gate_f32,    // [n_slots, rank]
    const int32_t* d_cand_ids,   // [n_slots, top_k]
    const float* d_unary_logits, // [n_slots, top_k]
    const int32_t* d_anchor_id,  // [1]
    const float* d_uniforms,     // [n_slots] (NULL if greedy)
    int32_t* d_draft_tokens,     // [n_slots]
    float* d_q_probs,            // [n_slots, top_k] (optional, NULL if greedy)
    int n_slots, int top_k, int rank, float temperature);

#ifdef __cplusplus
}
#endif
