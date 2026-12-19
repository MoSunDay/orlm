#ifndef ORLM_TP_CUDA_H
#define ORLM_TP_CUDA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct orlm_cuda_ctx orlm_cuda_ctx_t;
typedef struct orlm_tp_comm orlm_tp_comm_t;

// Transport mode for 2-GPU Tensor Parallel AllReduce
typedef enum {
    ORLM_TP_AUTO           = 0, // Auto-probe direct P2P via CRC self-test; fallback to zero-copy host
    ORLM_TP_ZERO_COPY_HOST = 1, // PHB/ACS-safe mapped pinned host memory + device-side seq flags
    ORLM_TP_DIRECT_P2P     = 2, // NVLink / ACS-free PCIe P2P BAR mapped buffers
    ORLM_TP_EVENT_BOUNCE   = 3, // Host-event async bounce fallback (debug / non-graph)
} orlm_tp_transport_t;

// Compact per-row vocab-parallel argmax + think-probe reduction payload (64B aligned)
typedef struct {
    float   top1_val;
    int32_t top1_idx;
    float   top2_val;
    float   think_val;
    float   lse_m;
    float   lse_z;
    float   lse_vz;
    int32_t _pad;
} orlm_vocab_probe_partial_t;


// Volta sm_70 Tensor Core (wmma m8n32k16) FP8-B128 & BF16 Multi-Row Decode GEMV
int orlm_fp8_b128_wmma_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* scales_f32,
    const float* x_f32, float* y_f32,
    int M, int N, int K, int add_to_y);

int orlm_bf16_wmma_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    const float* x_f32, float* y_f32,
    int M, int N, int K, int add_to_y);

int orlm_fp8_bf16_wmma_multi4(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const void* W0, const float* S0, float* Y0, int N0,
    const void* W1, const float* S1, float* Y1, int N1,
    const void* W2, const float* S2, float* Y2, int N2,
    const void* W3, const float* S3, float* Y3, int N3,
    int M, int K);


// MoE FP8 Block-128 Decode v2 (2-Bucket dedup + 2-Stream Fork-Join DAG + fused atomicAdd)
int orlm_moe_fp8_b128_decode_v2(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const int32_t* topk_ids,
    const float* topk_weights,
    float* out_f32,
    float* scratch_inter,
    int32_t* scratch_meta,
    int M, int top_k, int n_inter, int n_embd,
    int add_to_out);

// Shared expert overwrite variants (initialize d_delta directly, zero cudaMemset!)
int orlm_shared_expert_write(
    orlm_cuda_ctx_t* ctx,
    const float* shared_out,
    const float* shared_gate_logit,
    float* out_dst,
    int M, int hidden_size);

int orlm_bf16_gemv_gated_write(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    const float* x_f32,
    const float* gate_logit,
    float* y_out,
    int M, int N, int K);

int orlm_fp8_b128_gemv_gated_write(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* S_fp8,
    const float* x_f32,
    const float* gate_logit,
    float* y_out,
    int M, int N, int K);


// Hyper-Connections v2 (Volta WMMA m8n32k16 Split-K=32 Down + Direct-Atomic Up, BF16 & FP8-B128)
int orlm_hc_mix_wmma_v2(
    orlm_cuda_ctx_t* ctx,
    const void* W_down, const float* S_down,
    const uint16_t* W_inject,
    const void* W_up,   const float* S_up,
    const float* h_norm,
    float* ws_partials,
    float* low_out,
    float* inject_out,
    float* sub_out,
    int M, int hc_count, int hidden_size, int hc_low,
    int is_fp8);


// Paged & QSA Attention 3-Tier Dynamic Split (tier 0: short fused <=160, tier 1: balanced Split-K, tier 2: QSA sparse)
int orlm_fp8_paged_attn_decode_tier(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    int attn_tier);

int orlm_fp8_paged_attn_decode_sparse_tier(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    const int32_t* top_blocks_dev,
    float* out_f32,
    float* scratch,
    int M, int kv_len_start, const int32_t* kv_len_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    int block_topk, int compress_ratio, int attn_tier);


// Trunk LM-Head TC (wmma m8n32k16) + Fused Argmax & Think-Probe Epilogue (TP=2 vocab-parallel ready)
int orlm_lm_head_wmma_argmax_probe(
    orlm_cuda_ctx_t* ctx,
    const void* W_ptr, const float* scales_f32, const float* x_f32,
    void* scratch_partials, int32_t* out_ids_dev, float* out_probe_dev,
    orlm_vocab_probe_partial_t* out_partial_dev,
    int M, int N, int K, int is_fp8, int32_t vocab_offset, int32_t think_end_id, const int32_t* think_end_id_dev);

// General INT4 Group-32 GEMV (M=1..9), Multi-4 Fused, Gate+Up+SwiGLU & Dequant (Draft-Only MTP!)
int orlm_int4_g32_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_q4, const void* S_f16,
    const float* x_f32, float* y_f32,
    int M, int N, int K, int add_to_y);

int orlm_int4_g32_gemv_multi4(
    orlm_cuda_ctx_t* ctx, const float* x_f32,
    const uint8_t* W0, const void* S0, float* Y0, int N0,
    const uint8_t* W1, const void* S1, float* Y1, int N1,
    const uint8_t* W2, const void* S2, float* Y2, int N2,
    const uint8_t* W3, const void* S3, float* Y3, int N3,
    int M, int K);

int orlm_int4_g32_gate_up_swiglu(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* Wg, const void* Sg, const uint8_t* Wu, const void* Su,
    const float* x_f32, float* out_f32, int M, int N, int K);

int orlm_int4_g32_dequant_to_f16(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_q4, const void* S_f16, void* dst_f16,
    int N, int K, int use_deq_stream);

// 2-GPU Tensor Parallel AllReduce & Vocab-Parallel Probe Reduction (cuda/core/tp_allreduce.cu)
orlm_tp_comm_t* orlm_tp_comm_init(orlm_cuda_ctx_t* ctx0, orlm_cuda_ctx_t* ctx1, orlm_tp_transport_t requested_mode, int max_elems);
void orlm_tp_comm_destroy(orlm_tp_comm_t* comm);
orlm_tp_transport_t orlm_tp_comm_mode(const orlm_tp_comm_t* comm);
int orlm_tp_comm_check_timeout(orlm_tp_comm_t* comm);
int orlm_tp2_allreduce_f32(
    orlm_tp_comm_t* comm, orlm_cuda_ctx_t* ctx, int rank,
    const float* src_f32, float* dst_f32,
    int M, int hidden_size, int add_to_dst, int use_fp8);
int orlm_tp2_allreduce_event_bounce(
    orlm_tp_comm_t* comm, orlm_cuda_ctx_t* ctx0, orlm_cuda_ctx_t* ctx1,
    const float* src0, float* dst0, const float* src1, float* dst1,
    int n_elems, int add_to_dst);
int orlm_embed_lookup_sharded(
    orlm_cuda_ctx_t* ctx, const void* embd_bf16, const int32_t* token_ids_dev,
    float* out_f32, int M, int n_embd, int32_t vocab_offset, int32_t local_vocab);
int orlm_int4_g32_lm_head_partial(
    orlm_cuda_ctx_t* ctx, const uint8_t* W_q4, const void* S_f16, const float* x_f32,
    float* scratch_f32, orlm_vocab_probe_partial_t* out_partial_dev,
    int N, int K, int32_t vocab_offset);
int orlm_tp2_reduce_argmax_probe(
    orlm_tp_comm_t* comm, orlm_cuda_ctx_t* ctx, int rank,
    const orlm_vocab_probe_partial_t* local_partial_dev,
    int32_t* out_ids_dev, float* out_probe_dev, int M);

#define ORLM_MAX_BATCH 6

typedef struct {
    int32_t pos[ORLM_MAX_BATCH];
    int32_t slot[ORLM_MAX_BATCH];
} orlm_batch_meta_t;

// Device-meta Batched Decode kernels (reads orlm_batch_meta_t from device memory -> 100% CUDA Graph safe!)
int orlm_qk_norm_rope_fp8_kv_write_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    int B, const orlm_batch_meta_t* meta_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps);

int orlm_fp8_paged_attn_decode_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    float* out_f32, void* out_q8_1,
    float* scratch,
    int B, const orlm_batch_meta_t* meta_dev,
    int n_head, int n_kv_head, int head_dim, float scale,
    int attn_tier);

int orlm_gdn_conv1d_silu_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_in, const float* conv_w,
    void* conv_state_slab, size_t slot_stride_bytes,
    float* qkv_out, int B, int conv_dim, int d_conv,
    const orlm_batch_meta_t* meta_dev);

int orlm_gdn_decode_fused_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu, const float* z_in,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm_w,
    void* ssm_state_slab, size_t slot_stride_bytes,
    float* out_f32, void* out_q8_1,
    int B, int H_k, int H_v, int head_dim, float eps,
    int head_grouped, int gate_sigmoid,
    const orlm_batch_meta_t* meta_dev);

int orlm_ple_dilated_conv1d_silu_add_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* gated_val_norm, const float* gated_val,
    const float* conv_w, void* conv_state_slab, size_t slot_stride_bytes,
    float* h_inout, int B, int channels, int kernel_size, int dilation,
    const orlm_batch_meta_t* meta_dev);

#ifdef __cplusplus
}
#endif

#endif // ORLM_TP_CUDA_H
