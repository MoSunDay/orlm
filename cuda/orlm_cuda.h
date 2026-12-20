#ifndef ORLM_CUDA_H
#define ORLM_CUDA_H

#include <stdint.h>
#include <stddef.h>
#include "orlm_tp_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

// Quantization / storage types (GGUF IDs + ORLM native FP8 Block-128 & BF16!)
typedef enum {
    ORLM_TYPE_F32        = 0,
    ORLM_TYPE_F16        = 1,
    ORLM_TYPE_Q4_0       = 2,
    ORLM_TYPE_Q4_1       = 3,
    ORLM_TYPE_Q5_0       = 6,
    ORLM_TYPE_Q5_1       = 7,
    ORLM_TYPE_Q8_0       = 8,
    ORLM_TYPE_Q8_1       = 9,
    ORLM_TYPE_Q2_K       = 10,
    ORLM_TYPE_Q3_K       = 11,
    ORLM_TYPE_Q4_K       = 12,
    ORLM_TYPE_Q5_K       = 13,
    ORLM_TYPE_Q6_K       = 14,
    ORLM_TYPE_Q8_K       = 15,
    ORLM_TYPE_IQ4_NL     = 20,
    ORLM_TYPE_IQ3_S      = 21,
    ORLM_TYPE_IQ4_XS     = 23,
    ORLM_TYPE_BF16       = 30,
    ORLM_TYPE_FP8_B128   = 100,
    ORLM_TYPE_INT4_G32   = 101, // Draft-only INT4 group-32: [N, K/2] u8 + [N, K/32] f16 scales // Official Qwen3.8-27B-FP8: F8_E4M3 [N, K] + F32 scales [N/128, K/128]
} orlm_qtype_t;

typedef struct orlm_cuda_ctx orlm_cuda_ctx_t;
typedef struct orlm_cuda_graph orlm_cuda_graph_t;

// ============================================================================
// Runtime, Device, Memory, Streams, Events, Graphs
// ============================================================================
orlm_cuda_ctx_t* orlm_cuda_init(int device_id);
void             orlm_cuda_bind_thread(orlm_cuda_ctx_t* ctx);
void             orlm_cuda_destroy(orlm_cuda_ctx_t* ctx);
int              orlm_cuda_sync(orlm_cuda_ctx_t* ctx);
int              orlm_cuda_dma_sync(orlm_cuda_ctx_t* ctx);
void             orlm_cuda_get_mem_info(size_t* free_bytes, size_t* total_bytes);

void* orlm_cuda_malloc(size_t bytes);
void  orlm_cuda_free(void* ptr);
void* orlm_cuda_malloc_on(int device_id, size_t bytes);
void  orlm_cuda_free_on(int device_id, void* ptr);
void  orlm_cuda_get_mem_info_on(int device_id, size_t* free_bytes, size_t* total_bytes);
int   orlm_cuda_p2p_copy(orlm_cuda_ctx_t* dst_ctx, void* dst_dev, orlm_cuda_ctx_t* src_ctx, const void* src_dev, size_t bytes);
void* orlm_cuda_host_alloc(size_t bytes);
void  orlm_cuda_host_free(void* ptr);

int orlm_cuda_memset(orlm_cuda_ctx_t* ctx, void* dst, int value, size_t bytes);
int orlm_cuda_h2d(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_host, size_t bytes);
int orlm_cuda_d2h(orlm_cuda_ctx_t* ctx, void* dst_host, const void* src_dev, size_t bytes);
int orlm_cuda_d2d(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_dev, size_t bytes);

int orlm_cuda_dma_d2h_async(orlm_cuda_ctx_t* ctx, void* dst_pinned, const void* src_dev, size_t bytes);
int orlm_cuda_dma_h2d_async(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_pinned, size_t bytes);
int orlm_cuda_h2d_staged(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_host, size_t bytes,
                         void* pinned0, void* pinned1, size_t chunk_bytes);
int orlm_cuda_dma_wait_compute(orlm_cuda_ctx_t* ctx);
int orlm_cuda_compute_wait_dma(orlm_cuda_ctx_t* ctx);

int orlm_cuda_dequant_wait_compute(orlm_cuda_ctx_t* ctx, int slot);
int orlm_cuda_compute_wait_dequant(orlm_cuda_ctx_t* ctx, int slot);

orlm_cuda_graph_t* orlm_cuda_graph_begin(orlm_cuda_ctx_t* ctx);
int                orlm_cuda_graph_end(orlm_cuda_ctx_t* ctx, orlm_cuda_graph_t* g);
int                orlm_cuda_graph_launch(orlm_cuda_ctx_t* ctx, orlm_cuda_graph_t* g);
void               orlm_cuda_graph_destroy(orlm_cuda_graph_t* g);

// ============================================================================
// Embedding & Quantization & Norms & Basic Elementwise Ops
// ============================================================================
int orlm_embed_lookup(
    orlm_cuda_ctx_t* ctx,
    const void* embd_weight, int qtype,
    const int32_t* token_ids_dev,
    float* out_f32,
    int M, int n_embd);

int orlm_quantize_q8_1(orlm_cuda_ctx_t* ctx, const float* x_f32, void* x_q8_1, int M, int K);
int orlm_f32_to_f16(orlm_cuda_ctx_t* ctx, const float* src, void* dst_f16, size_t n);

int orlm_rmsnorm(
    orlm_cuda_ctx_t* ctx,
    const float* x, const float* w,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim, float eps);

int orlm_add_rmsnorm(
    orlm_cuda_ctx_t* ctx,
    float* res_inout, const float* delta, const float* w,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim, float eps);

int orlm_add_inplace(orlm_cuda_ctx_t* ctx, float* dst, const float* src, size_t n);

int orlm_swiglu(
    orlm_cuda_ctx_t* ctx,
    const float* gate, const float* up,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim);

int orlm_mtp_concat_norm(
    orlm_cuda_ctx_t* ctx,
    const float* tok_embd, const float* w_e,
    const float* h_in,     const float* w_h,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim, float eps);

// ============================================================================
// Quantized & Official FP8 Block-128 & BF16 Matrix Multiplication
// ============================================================================
int orlm_qgemv(
    orlm_cuda_ctx_t* ctx,
    const void* W, int qtype,
    const void* x_q8_1, const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_to_y);

int orlm_qgemv_gate_up_swiglu(
    orlm_cuda_ctx_t* ctx,
    const void* W_gate, int qtype_gate,
    const void* W_up,   int qtype_up,
    const void* x_q8_1, const float* x_f32,
    float* out_f32, void* out_q8_1,
    int M, int N, int K);

int orlm_dequant_to_f16(
    orlm_cuda_ctx_t* ctx,
    const void* W, int qtype,
    void* dst_f16,
    int N, int K,
    int use_dequant_stream);

// Native FP8 E4M3 Block-128x128 kernels (Official Qwen3.8-27B-FP8!)
int orlm_fp8_b128_dequant_to_f16(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* scales_f32,
    void* dst_f16,
    int N, int K,
    int use_dequant_stream);

int orlm_fp8_b128_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* scales_f32,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_to_y);

int orlm_fp8_b128_gate_up_swiglu(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_gate, const float* S_gate,
    const uint8_t* W_up,   const float* S_up,
    const float* x_f32,
    float* out_f32,
    int M, int N, int K);

// Fused up-to-3 FP8 Block-128 projections sharing ONE input x_f32 [M, K] (1 launch, 64 regs!)
int orlm_fp8_b128_gemv_multi3(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint8_t* W0, const float* S0, float* Y0, int N0,
    const uint8_t* W1, const float* S1, float* Y1, int N1,
    const uint8_t* W2, const float* S2, float* Y2, int N2,
    int M, int K);

// Native BF16 kernels (lm_head, in_proj_a/b, mtp.fc in Qwen3.8-27B-FP8!)
int orlm_bf16_dequant_to_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    void* dst_f16,
    int N, int K,
    int use_dequant_stream);

int orlm_bf16_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    int add_to_y);

// Fused up-to-4 BF16 projections sharing ONE input x_f32 [M, K] (1 launch, SMEM-X + __hfma2!)
// Pass N_i = 0 (and NULL W_i/Y_i) for unused slots.
int orlm_bf16_gemv_multi4(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint16_t* W0, float* Y0, int N0,
    const uint16_t* W1, float* Y1, int N1,
    const uint16_t* W2, float* Y2, int N2,
    const uint16_t* W3, float* Y3, int N3,
    int M, int K);

// Ultra-fast INT4 Group-32 LM-Head + Fused Argmax (M=1, K=2048) for lossless speculative MTP drafting!
// scratch_f32 must have at least 65536 floats (reuses d_logits). Writes argmax token ID to argmax_out_dev.
int orlm_int4_g32_lm_head_argmax(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_q4,
    const void* S_f16,
    const float* x_f32,
    float* scratch_f32,
    int32_t* argmax_out_dev,
    int N, int K);

int orlm_gemm_f16_tc(
    orlm_cuda_ctx_t* ctx,
    const void* A_f16, const void* B_f16,
    float* C_f32,
    int M, int N, int K,
    int beta_one);

// ============================================================================
// Full Attention + FP8 E4M3 Paged KV Cache (parameterized by n_kv_head!)
// ============================================================================
#define ORLM_KV_BLOCK_SIZE   16
#define ORLM_KV_HEAD_DIM     256
#define ORLM_KV_N_HEADS      4
#define ORLM_KV_LAYER_BYTES_FOR(n_kv) ((size_t)(n_kv) * ORLM_KV_BLOCK_SIZE * (ORLM_KV_HEAD_DIM * 2 + 4))
#define ORLM_KV_LAYER_BYTES  ORLM_KV_LAYER_BYTES_FOR(ORLM_KV_N_HEADS)


int orlm_qk_norm_rope_fp8_kv_write_batched(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    int B, orlm_batch_meta_t meta,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps);

int orlm_fp8_paged_attn_decode_batched(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int B, orlm_batch_meta_t meta,
    int n_head, int n_kv_head, int head_dim, float scale);

int orlm_qk_norm_rope_fp8_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    int M, int pos_start, const int32_t* pos_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps);

int orlm_q_norm_rope_only(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in,
    const float* q_norm_w,
    float* q_out, float* gate_out,
    int M, int pos_start, const int32_t* pos_dev,
    int n_head, int head_dim, int n_rot,
    float freq_base, float eps);

int orlm_fp8_paged_attn_decode(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale);

int orlm_fp8_paged_attn_decode_pbias(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32,
    float* scratch,
    int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    const float* prompt_bias,
    int prompt_len_imm, const int32_t* prompt_len_dev);

// Volta FP16 Tensor Core Tiled Causal FlashAttention Prefill over FP8 Paged KV Cache!
// workspace: at least 48 MB (reuses d_gdn_ws during attention layers!)
int orlm_fp8_paged_attn_prefill(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_f16,
    void* workspace, size_t workspace_bytes,
    int M, int kv_len_start,
    int n_head, int n_kv_head, int head_dim, float scale);

// ============================================================================
// Gated DeltaNet (48 Recurrent Linear Attention Layers)
//   head_grouped: 0 = GGUF (hk = h % H_k), 1 = Official Safetensors (hk = h / (H_v/H_k))
// ============================================================================
int orlm_gdn_conv1d_silu(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int M, int conv_dim, int d_conv,
    int update_state);

int orlm_gdn_conv1d_silu_batched(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_in,
    const float* conv_w,
    void* conv_state_slab,
    size_t slot_stride_bytes,
    float* qkv_out,
    int B, int conv_dim, int d_conv,
    orlm_batch_meta_t meta);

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
    orlm_batch_meta_t meta);

int orlm_gdn_conv_commit(
    orlm_cuda_ctx_t* ctx,
    const float* conv_state_prev,
    const float* qkv_in,
    float* conv_state_dst,
    int n_acc, int conv_dim);

typedef struct {
    float* pk;
    float* pv;
    float* pg;
    float* pb;
    const float* r_pk;
    const float* r_pv;
    const float* r_pg;
    const float* r_pb;
    int    n_replay;
    const int32_t* n_replay_dev; // nullable; if non-null overrides n_replay inside CUDA Graph!
    int    save_pending;
} orlm_gdn_replay_t;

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
    const orlm_gdn_replay_t* replay);

int orlm_gdn_flush_pending(
    orlm_cuda_ctx_t* ctx,
    float* ssm_state,
    const orlm_gdn_replay_t* replay,
    int H_k, int H_v, int head_dim,
    int head_grouped);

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
    int gate_sigmoid);

// ============================================================================
// Qwen4 Architecture Kernels: Hyper-Connections, PLE, MoE FP8, QSA, MTP
// ============================================================================
int orlm_hc_widen(
    orlm_cuda_ctx_t* ctx,
    const float* embd_f32,
    float* hc_out_f32,
    int M, int hc_count, int hidden_size);

int orlm_grouped_rmsnorm(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const float* w_f32,
    float* out_f32,
    void* out_f16,
    int M, int n_groups, int group_dim, float eps);

int orlm_scale_silu(
    orlm_cuda_ctx_t* ctx,
    float* x_inout,
    void* out_f16,
    float scale,
    size_t n);

int orlm_hc_mix_gate_reduce(
    orlm_cuda_ctx_t* ctx,
    const float* h_norm,
    const float* u_logits,
    float* out_f32,
    void* out_f16,
    int M, int hc_count, int hidden_size);

int orlm_hc_combine(
    orlm_cuda_ctx_t* ctx,
    float* h_inout,
    const float* block_out,
    const float* inject_logits,
    int M, int hc_count, int hidden_size);

// Fused Qwen4 HC decode kernels (100% lossless!)
int orlm_hc_down_silu_inject(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_down,
    const uint16_t* W_inject, // nullable (e.g. terminal hyper_connection_mixer)
    const float* h_norm,
    float* low_out,
    float* inject_out,        // nullable if W_inject == NULL
    int M, int n_down, int hc_count, int K);

int orlm_hc_up_gate_reduce(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_up,
    const float* low_in,
    const float* h_norm,
    float* sub_out,
    int M, int hc_count, int hidden_size, int hc_low);

int orlm_hc_combine_grouped_rmsnorm(
    orlm_cuda_ctx_t* ctx,
    float* h_inout,
    const float* block_out,
    const float* inject_logits,
    const float* next_norm_w,
    float* next_h_norm_out,
    int M, int hc_count, int hidden_size, float eps);

int orlm_ple_gate_value(
    orlm_cuda_ctx_t* ctx,
    const float* key_norm,
    const float* query_norm,
    const float* val,
    float* gated_val,
    int M, int hc_count, int hidden_size);

int orlm_ple_dilated_conv1d_silu_add(
    orlm_cuda_ctx_t* ctx,
    const float* gated_val_norm,
    const float* gated_val,
    const float* conv_w,
    float* conv_state,
    float* h_inout,
    int M, int channels, int kernel_size, int dilation,
    int update_state);

int orlm_ple_conv_commit(
    orlm_cuda_ctx_t* ctx,
    const float* conv_state_prev,
    const float* gated_val_norm_save,
    float* conv_state_dst,
    int n_acc, int channels, int state_len);

int orlm_qwen4_mtp_add_embd(
    orlm_cuda_ctx_t* ctx,
    const float* h_proj,
    const float* e_proj,
    float* out_f32,
    int M, int hc_count, int hidden_size);

int orlm_moe_router_topk(
    orlm_cuda_ctx_t* ctx,
    const float* router_logits,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int n_experts, int top_k);

int orlm_moe_fp8_b128_decode(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const int32_t* topk_ids,
    const float* topk_weights,
    float* out_f32,
    float* scratch_inter,
    float* scratch_down,
    int32_t* scratch_meta, // nullable; >= 1024 ints enables GPU expert deduplication for M=2..5!
    int M, int top_k, int n_inter, int n_embd);

int orlm_moe_fp8_b128_prefill(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    float* out_f32,
    void* workspace, size_t workspace_bytes,
    int M, int n_experts, int top_k, int n_inter, int n_embd);

int orlm_shared_expert_add(
    orlm_cuda_ctx_t* ctx,
    const float* shared_out,
    const float* shared_gate_logit,
    float* out_inout,
    int M, int hidden_size);

int orlm_bf16_gate_up_swiglu(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_gate,
    const uint16_t* W_up,
    const float* x_f32,
    float* out_f32,
    int M, int N, int K);

// Fused MoE router_gate [n_exp, K] + shared_expert_gate [1, K] in 1 launch (257 CTAs x 256 threads!)
int orlm_moe_router_and_shared_gate(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_router,
    const uint16_t* W_shared_gate,
    const float* x_f32,
    float* router_logits,
    float* shared_gate_logit,
    int M, int n_experts, int K);

// Fused BF16 shared_down + sigmoid(shared_gate_logit[m]) * val added directly into y_inout!
int orlm_bf16_gemv_gated_add(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    const float* x_f32,
    const float* gate_logit,
    float* y_inout,
    int M, int N, int K);

// Fused FP8 Block-128 shared_down + sigmoid(shared_gate_logit[m]) * val added directly into y_inout!
int orlm_fp8_b128_gemv_gated_add(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* S_fp8,
    const float* x_f32,
    const float* gate_logit,
    float* y_inout,
    int M, int N, int K);

// ============================================================================
// Qwen Sparse Attention (QSA) Indexer & Sparse Paged Attention
// ============================================================================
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
    int update_ring);

int orlm_qsa_prep_q_only(
    orlm_cuda_ctx_t* ctx,
    const float* qk_raw,
    const float* q_norm_w,
    void* q_idx_f16,
    int M, int pos_start, const int32_t* pos_dev,
    int n_idx_heads, int idx_head_dim, int n_rot,
    float freq_base, float eps);

int orlm_qsa_extract_k_raw(
    orlm_cuda_ctx_t* ctx,
    const float* qk_raw,
    float* k_raw_dst,
    int M, int n_idx_heads, int idx_head_dim);

int orlm_qsa_ring_commit(
    orlm_cuda_ctx_t* ctx,
    const float* ring_bak_f32,
    const float* k_raw_save_f32,
    const float* k_norm_w,
    float* ring_dst_f32,
    void* k_comp_f16,
    int pos_start, const int32_t* pos_dev, int n_acc,
    int idx_head_dim, int n_rot,
    float freq_base, float eps, int compress_ratio);

int orlm_qsa_select_topk(
    orlm_cuda_ctx_t* ctx,
    const void* q_idx_f16,
    const void* k_comp_f16,
    int32_t* top_blocks_out,
    float* scores_ws,
    int M, int pos_start, const int32_t* pos_dev,
    int n_idx_heads, int idx_head_dim,
    int compress_ratio, int block_topk);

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
    int block_topk, int compress_ratio, int force_sparse);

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
    int block_topk, int compress_ratio);

// ============================================================================
// Sampling / Argmax
// ============================================================================
int orlm_argmax_f32(
    orlm_cuda_ctx_t* ctx,
    const float* logits,
    int32_t* out_ids_dev,
    int M, int vocab_size);

// Single-pass vocab argmax + thinking-end probe:
// writes out_ids_dev[m] = argmax and out_probe_dev[m*3 + {0:top1, 1:top2, 2:logits[think_end_id]}]
int orlm_argmax_think_probe_f32(
    orlm_cuda_ctx_t* ctx,
    const float* logits,
    int32_t* out_ids_dev,
    float* out_probe_dev,
    int M, int vocab_size, int think_end_id);

// ============================================================================
// GLM-5.4 Loop Transformer Kernels (Gated Progressive Updates + Pass-1 LoRA)
// ============================================================================
int orlm_loop_gated_blend(
    orlm_cuda_ctx_t* ctx,
    const float* h_prev, const float* h_cand,
    const float* gate_logits, const float* gate_bias,
    float* h_out,
    int M, int hc_dim);

int orlm_loop_sub_diff(
    orlm_cuda_ctx_t* ctx,
    const float* h_cand, const float* h_prev,
    float* diff_out, size_t n);

int orlm_loop_add_scaled_silu(
    orlm_cuda_ctx_t* ctx,
    const float* a, const float* b,
    float* out_f32, void* out_f16,
    float scale, size_t n);

int orlm_loop_entry_cond(
    orlm_cuda_ctx_t* ctx,
    const float* h_in, const float* delta,
    const float* stream_scale, float* h_out,
    int M, int hc_count, int hidden_size);

int orlm_loop_hc_combine_scaled(
    orlm_cuda_ctx_t* ctx,
    float* h_inout, const float* block_out,
    const float* inject_logits, const float* stream_scale,
    int M, int hc_count, int hidden_size);

int orlm_loop_lora_add(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint16_t* w_a_bf16,
    const uint16_t* w_b_bf16,
    float* delta_inout,
    float* tmp_mid,
    int M, int D, int rank);

#ifdef __cplusplus
}
#endif

#endif // ORLM_CUDA_H
