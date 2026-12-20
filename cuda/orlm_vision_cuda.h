#ifndef ORLM_VISION_CUDA_H
#define ORLM_VISION_CUDA_H

#include <stdint.h>
#include <stddef.h>
#include "orlm_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// 3D Interleaved M-RoPE (Qwen3.5 / Qwen3.8 / Qwen4) + Decode Delta Support
// ---------------------------------------------------------------------------

// Prefill fused QK-Norm + 3D Interleaved M-RoPE + FP8 KV Write.
// Writes KV cache at sequential slot `kv_start + m`, while computing rotary
// angles from `(pos_t[m], pos_h[m], pos_w[m])` with interleaved sections
// `(mrope_s0, mrope_s1, mrope_s2)` (e.g. 11, 11, 10 for rot_dim=64).
int orlm_cuda_qk_norm_mrope3d_fp8_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* d_qg,
    const float* d_k,
    const float* d_v,
    const float* d_q_norm_w,
    const float* d_k_norm_w,
    float* d_q_out,
    float* d_gate_out,
    uint8_t* d_kv_pool,
    int layer_idx, int n_layers,
    const int32_t* d_page_table,
    int kv_start, int M,
    const int32_t* d_pos_t,
    const int32_t* d_pos_h,
    const int32_t* d_pos_w,
    int mrope_s0, int mrope_s1, int mrope_s2,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps);

// Decode fused QK-Norm + Scalar-Delta RoPE + FP8 KV Write (CUDA-Graph safe!).
// Writes KV cache at sequential slot `kv_pos`, rotates Q/K with `kv_pos + rope_delta`.
int orlm_cuda_qk_norm_rope_delta_fp8_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* d_qg,
    const float* d_k,
    const float* d_v,
    const float* d_q_norm_w,
    const float* d_k_norm_w,
    float* d_q_out,
    float* d_gate_out,
    uint8_t* d_kv_pool,
    int layer_idx, int n_layers,
    const int32_t* d_page_table,
    int pos_start_imm, const int32_t* d_pos_dev, int rope_delta,
    int M, int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps);

// Scatter BF16/FP16 vision merger outputs (`[n_vis, hidden_size]`) into
// F32 prefill embedding buffer (`[M, hidden_size]`) at `[dst_start .. dst_start + n_vis)`.
int orlm_cuda_vision_scatter_f16_to_f32(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_vis_f16,
    float* d_hidden_f32,
    int dst_start, int n_vis, int hidden_size);

// ---------------------------------------------------------------------------
// Native Qwen3.8 / Qwen4 27-Layer ViT CUDA Kernels (Volta sm_70 O(N) FlashAttn)
// ---------------------------------------------------------------------------

// Convert host/device BF16 weights to Volta native FP16 on GPU.
int orlm_cuda_bf16_to_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_bf16,
    uint16_t* d_f16,
    size_t n_elems);

// Convert F32 tensor to FP16 on GPU.
int orlm_cuda_f32_to_f16(
    orlm_cuda_ctx_t* ctx,
    const float* d_f32,
    uint16_t* d_f16,
    size_t n_elems);

// FP16 Tensor Core GEMM (row-major): Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (optional).
int orlm_cuda_vision_gemm_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_x,
    const uint16_t* d_w,
    const float* d_bias,
    uint16_t* d_y,
    int M, int N, int K);

// Add 2D bilinear-interpolated pos_embed[grid_side x grid_side, dim] into
// merged-order hidden[N_patches, dim] (in-place FP16).
int orlm_cuda_vision_add_pos_embed_2d(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_hidden,
    const uint16_t* d_pos_embed,
    int grid_h, int grid_w, int merge_size,
    int grid_side, int dim);

// Compute 2D Vision RoPE cos/sin tables [N_patches, head_dim] in F32 for merged patch order.
int orlm_cuda_vision_build_rope_2d(
    orlm_cuda_ctx_t* ctx,
    float* d_cos,
    float* d_sin,
    int grid_h, int grid_w, int merge_size,
    int head_dim, float theta);

// Apply 2D Vision RoPE in-place to Q and K slices inside packed QKV[N, 3, num_heads, head_dim].
int orlm_cuda_vision_apply_rope_qkv(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_qkv,
    const float* d_cos,
    const float* d_sin,
    int N, int num_heads, int head_dim);

// Volta sm_70 O(N) VRAM Online-Softmax Tiled FlashAttention for ViT (non-causal, head_dim=72).
// Handles 1080p (N=8,160) and native 4K (N=32,640) in < 32 MB workspace (zero N*N allocation!).
int orlm_cuda_vision_flash_attn_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_qkv,
    uint16_t* d_out,
    int N, int num_heads, int head_dim,
    float scale);

// LayerNorm (F32 accumulation, eps=1e-6) on FP16 tensor [N, D] -> FP16 [N, D].
int orlm_cuda_vision_layernorm_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_x,
    const float* d_gamma,
    const float* d_beta,
    uint16_t* d_y,
    int N, int D, float eps);

// In-place GELU (tanh approximation for ViT MLP; exact erf for Merger fc1).
int orlm_cuda_vision_gelu_f16(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_x,
    size_t n_elems,
    int use_tanh);

// In-place residual add: dst[i] += src[i] (FP16).
int orlm_cuda_vision_add_f16(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_dst,
    const uint16_t* d_src,
    size_t n_elems);

#ifdef __cplusplus
}
#endif

#endif // ORLM_VISION_CUDA_H
