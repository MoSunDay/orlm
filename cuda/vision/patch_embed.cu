// cuda/vision/patch_embed.cu
// BF16->FP16 / F32->FP16 converters, 2D bilinear pos_embed interpolation,
// and 2D Vision RoPE (table builder + in-place QKV rotation) for Qwen3.8 / Qwen4 ViT.

#include "../orlm_vision_cuda.h"
#include "../orlm_cuda_internal.cuh"
#include "vision_common.cuh"

__global__ void k_vision_bf16_to_f16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n_elems)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float v = vision_bf16_bits_to_f32(src[i]);
    const __half h = vision_f32_to_f16_clamped(v);
    dst[i] = __half_as_ushort(h);
}

__global__ void k_vision_f32_to_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n_elems)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const __half h = vision_f32_to_f16_clamped(src[i]);
    dst[i] = __half_as_ushort(h);
}

__global__ void k_vision_add_pos_embed_2d(
    __half* __restrict__ hidden,
    const __half* __restrict__ pos_embed,
    int N, int grid_h, int grid_w, int merge_size,
    int grid_side, int dim)
{
    const int n = blockIdx.x;
    if (n >= N) return;

    int row = 0, col = 0;
    vision_decode_patch_rc(n, grid_w, merge_size, &row, &col);

    const float h_idx = (grid_h > 1)
        ? ((float)row * (float)(grid_side - 1) / (float)(grid_h - 1))
        : 0.0f;
    const float w_idx = (grid_w > 1)
        ? ((float)col * (float)(grid_side - 1) / (float)(grid_w - 1))
        : 0.0f;

    const int hf = (int)h_idx;
    const int wf = (int)w_idx;
    const int hc = (hf + 1 < grid_side) ? (hf + 1) : (grid_side - 1);
    const int wc = (wf + 1 < grid_side) ? (wf + 1) : (grid_side - 1);

    const float dh = h_idx - (float)hf;
    const float dw = w_idx - (float)wf;

    const float w00 = (1.0f - dh) * (1.0f - dw);
    const float w01 = (1.0f - dh) * dw;
    const float w10 = dh * (1.0f - dw);
    const float w11 = dh * dw;

    const __half* p00 = pos_embed + (size_t)(hf * grid_side + wf) * dim;
    const __half* p01 = pos_embed + (size_t)(hf * grid_side + wc) * dim;
    const __half* p10 = pos_embed + (size_t)(hc * grid_side + wf) * dim;
    const __half* p11 = pos_embed + (size_t)(hc * grid_side + wc) * dim;
    __half* h_row = hidden + (size_t)n * dim;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float pe = w00 * __half2float(p00[d])
                       + w01 * __half2float(p01[d])
                       + w10 * __half2float(p10[d])
                       + w11 * __half2float(p11[d]);
        h_row[d] = __float2half_rn(__half2float(h_row[d]) + pe);
    }
}

__global__ void k_vision_build_rope_2d(
    float* __restrict__ d_cos,
    float* __restrict__ d_sin,
    int N, int grid_w, int merge_size,
    int head_dim, float theta)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    int row = 0, col = 0;
    vision_decode_patch_rc(n, grid_w, merge_size, &row, &col);

    // HF Qwen3VLVisionRotaryEmbedding(dim = head_dim / 2):
    // half = head_dim / 2 (36), quarter = head_dim / 4 (18).
    // [0..quarter-1] = row * inv_freq, [quarter..half-1] = col * inv_freq,
    // duplicated across [half..head_dim-1].
    const int half = head_dim >> 1;
    const int quarter = half >> 1;
    const int half_d = (d < half) ? d : (d - half);
    const int is_col = (half_d >= quarter) ? 1 : 0;
    const int k = is_col ? (half_d - quarter) : half_d;
    const float inv_freq = 1.0f / powf(theta, (float)(2 * k) / (float)half);
    const float angle = (float)(is_col ? col : row) * inv_freq;

    const size_t idx = (size_t)n * head_dim + d;
    d_cos[idx] = cosf(angle);
    d_sin[idx] = sinf(angle);
}

__global__ void k_vision_apply_rope_qkv(
    __half* __restrict__ d_qkv,
    const float* __restrict__ d_cos,
    const float* __restrict__ d_sin,
    int N, int num_heads, int head_dim)
{
    // Grid: (N, num_heads * 2) -> kind in {0=Q, 1=K}
    const int n = blockIdx.x;
    const int hk = blockIdx.y;
    const int kind = hk / num_heads; // 0 = Q, 1 = K
    const int h = hk - kind * num_heads;
    const int half = head_dim >> 1;
    const int d = threadIdx.x;
    if (n >= N || d >= half) return;

    __half* vec = d_qkv + (((size_t)n * 3 + kind) * num_heads + h) * head_dim;
    const float* c_row = d_cos + (size_t)n * head_dim;
    const float* s_row = d_sin + (size_t)n * head_dim;

    const float x0 = __half2float(vec[d]);
    const float x1 = __half2float(vec[d + half]);
    const float c0 = c_row[d];
    const float s0 = s_row[d];
    const float c1 = c_row[d + half];
    const float s1 = s_row[d + half];

    // HF rotate_half: [-x1, x0] -> y0 = x0*c0 - x1*s0, y1 = x1*c1 + x0*s1
    vec[d]        = __float2half_rn(x0 * c0 - x1 * s0);
    vec[d + half] = __float2half_rn(x1 * c1 + x0 * s1);
}

extern "C" int orlm_cuda_bf16_to_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_bf16,
    uint16_t* d_f16,
    size_t n_elems)
{
    if (!ctx || !d_bf16 || !d_f16) return -1;
    if (n_elems == 0) return 0;
    const int threads = 256;
    const int blocks = (int)((n_elems + threads - 1) / threads);
    k_vision_bf16_to_f16<<<blocks, threads, 0, ctx->compute_stream>>>(d_bf16, d_f16, n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int orlm_cuda_f32_to_f16(
    orlm_cuda_ctx_t* ctx,
    const float* d_f32,
    uint16_t* d_f16,
    size_t n_elems)
{
    if (!ctx || !d_f32 || !d_f16) return -1;
    if (n_elems == 0) return 0;
    const int threads = 256;
    const int blocks = (int)((n_elems + threads - 1) / threads);
    k_vision_f32_to_f16<<<blocks, threads, 0, ctx->compute_stream>>>(d_f32, d_f16, n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int orlm_cuda_vision_add_pos_embed_2d(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_hidden,
    const uint16_t* d_pos_embed,
    int grid_h, int grid_w, int merge_size,
    int grid_side, int dim)
{
    if (!ctx || !d_hidden || !d_pos_embed || grid_h <= 0 || grid_w <= 0 || merge_size <= 0 || grid_side <= 0 || dim <= 0) {
        return -1;
    }
    const int N = grid_h * grid_w;
    const int threads = 256;
    k_vision_add_pos_embed_2d<<<N, threads, 0, ctx->compute_stream>>>(
        reinterpret_cast<__half*>(d_hidden),
        reinterpret_cast<const __half*>(d_pos_embed),
        N, grid_h, grid_w, merge_size, grid_side, dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int orlm_cuda_vision_build_rope_2d(
    orlm_cuda_ctx_t* ctx,
    float* d_cos,
    float* d_sin,
    int grid_h, int grid_w, int merge_size,
    int head_dim, float theta)
{
    if (!ctx || !d_cos || !d_sin || grid_h <= 0 || grid_w <= 0 || merge_size <= 0 || head_dim <= 0) {
        return -1;
    }
    const int N = grid_h * grid_w;
    const int threads = (head_dim <= 128) ? 128 : 256;
    k_vision_build_rope_2d<<<N, threads, 0, ctx->compute_stream>>>(
        d_cos, d_sin, N, grid_w, merge_size, head_dim, theta);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int orlm_cuda_vision_apply_rope_qkv(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_qkv,
    const float* d_cos,
    const float* d_sin,
    int N, int num_heads, int head_dim)
{
    if (!ctx || !d_qkv || !d_cos || !d_sin || N <= 0 || num_heads <= 0 || head_dim <= 0) {
        return -1;
    }
    const int half = head_dim >> 1;
    const int threads = (half <= 64) ? 64 : ((half <= 128) ? 128 : 256);
    dim3 grid(N, num_heads * 2);
    k_vision_apply_rope_qkv<<<grid, threads, 0, ctx->compute_stream>>>(
        reinterpret_cast<__half*>(d_qkv), d_cos, d_sin, N, num_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
