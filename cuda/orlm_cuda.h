#ifndef ORLM_CUDA_H
#define ORLM_CUDA_H

#include <stdint.h>
#include <stddef.h>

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
    ORLM_TYPE_FP8_B128   = 100, // Official Qwen3.8-27B-FP8: F8_E4M3 [N, K] + F32 scales [N/128, K/128]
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
void* orlm_cuda_host_alloc(size_t bytes);
void  orlm_cuda_host_free(void* ptr);

int orlm_cuda_memset(orlm_cuda_ctx_t* ctx, void* dst, int value, size_t bytes);
int orlm_cuda_h2d(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_host, size_t bytes);
int orlm_cuda_d2h(orlm_cuda_ctx_t* ctx, void* dst_host, const void* src_dev, size_t bytes);
int orlm_cuda_d2d(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_dev, size_t bytes);

int orlm_cuda_dma_d2h_async(orlm_cuda_ctx_t* ctx, void* dst_pinned, const void* src_dev, size_t bytes);
int orlm_cuda_dma_h2d_async(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_pinned, size_t bytes);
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

int orlm_gemm_f16_tc(
    orlm_cuda_ctx_t* ctx,
    const void* A_f16, const void* B_f16,
    float* C_f32,
    int M, int N, int K,
    int beta_one);

// ============================================================================
// Full Attention + FP8 E4M3 Paged KV Cache
// ============================================================================
#define ORLM_KV_BLOCK_SIZE   16
#define ORLM_KV_HEAD_DIM     256
#define ORLM_KV_N_HEADS      4
#define ORLM_KV_LAYER_BYTES  (ORLM_KV_N_HEADS * ORLM_KV_BLOCK_SIZE * (ORLM_KV_HEAD_DIM * 2 + 4))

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

int orlm_fp8_paged_attn_decode(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale);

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
    int    n_replay;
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
    int head_grouped);

// ============================================================================
// Sampling / Argmax
// ============================================================================
int orlm_argmax_f32(
    orlm_cuda_ctx_t* ctx,
    const float* logits,
    int32_t* out_ids_dev,
    int M, int vocab_size);

#ifdef __cplusplus
}
#endif

#endif // ORLM_CUDA_H
