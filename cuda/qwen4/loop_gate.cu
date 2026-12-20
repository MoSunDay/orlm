#include "qwen4/qwen4_common.cuh"
#include <stdio.h>

// ============================================================================
// GLM-5.4 Loop Transformer Kernels:
//   - Gated Progressive Residual Updates (per-token sigmoid gate)
//   - Pass-1 Entry Conditioning
//   - Pass-1 Per-Stream HC Combine
//   - Lightweight Pass-1 LoRA (rank <= 64) BF16 Delta Addition
// ============================================================================

// h_out[i] = h_prev[i] + sigmoid(gate_logits[i] + gate_bias[d]) * (h_cand[i] - h_prev[i])
__global__ void k_loop_gated_blend(
    const float* __restrict__ h_prev,
    const float* __restrict__ h_cand,
    const float* __restrict__ gate_logits,
    const float* __restrict__ gate_bias,
    float* __restrict__ h_out,
    int M, int hc_dim)
{
    const size_t total = (size_t)M * (size_t)hc_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % (size_t)hc_dim);
    const float gl = gate_logits[idx] + gate_bias[d];
    const float g = 1.0f / (1.0f + expf(-gl));
    const float hp = h_prev[idx];
    const float hc = h_cand[idx];
    h_out[idx] = hp + g * (hc - hp);
}

// diff_out[i] = h_cand[i] - h_prev[i]
__global__ void k_loop_sub_diff(
    const float* __restrict__ h_cand,
    const float* __restrict__ h_prev,
    float* __restrict__ diff_out,
    size_t n)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    diff_out[idx] = h_cand[idx] - h_prev[idx];
}

// out[i] = silu((a[i] + b[i]) * scale) (+ optional f16)
__global__ void k_loop_add_scaled_silu(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    float scale, size_t n)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = (a[idx] + b[idx]) * scale;
    const float y = v / (1.0f + expf(-v));
    out_f32[idx] = y;
    if (out_f16) out_f16[idx] = __float2half(y);
}

// h_out[m, b, d] = h_in[m, b, d] * stream_scale[b] + delta[m, b, d]
__global__ void k_loop_entry_cond(
    const float* __restrict__ h_in,
    const float* __restrict__ delta,
    const float* __restrict__ stream_scale,
    float* __restrict__ h_out,
    int M, int hc_count, int hidden_size)
{
    const size_t total = (size_t)M * (size_t)hc_count * (size_t)hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t hc_dim = (size_t)hc_count * (size_t)hidden_size;
    const size_t rem = idx % hc_dim;
    const int b = (int)(rem / (size_t)hidden_size);
    h_out[idx] = h_in[idx] * stream_scale[b] + delta[idx];
}

// Pass-1 HC Combine with learned per-stream scale:
// h_inout[m, b, d] += block_out[m, d] * (2.0 * sigmoid(inject_logits[m, b] / hc_count)) * stream_scale[b]
__global__ void k_loop_hc_combine_scaled(
    float* __restrict__ h_inout,
    const float* __restrict__ block_out,
    const float* __restrict__ inject_logits,
    const float* __restrict__ stream_scale,
    int M, int hc_count, int hidden_size)
{
    const size_t total = (size_t)M * (size_t)hc_count * (size_t)hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t hc_dim = (size_t)hc_count * (size_t)hidden_size;
    const size_t m = idx / hc_dim;
    const size_t rem = idx - m * hc_dim;
    const size_t b = rem / (size_t)hidden_size;
    const size_t d = rem - b * (size_t)hidden_size;

    const float logit = inject_logits[m * hc_count + b] / (float)hc_count;
    const float g = (2.0f / (1.0f + expf(-logit))) * stream_scale[b];
    h_inout[idx] += block_out[m * hidden_size + d] * g;
}

// Pass-1 LoRA step 1: mid[m, r] = dot(x[m, :], W_a[r, :])  (W_a is BF16 [rank, K])
// Grid: (rank, M), Block: 256 threads
__global__ void k_loop_lora_a(
    const float* __restrict__ x_f32,
    const uint16_t* __restrict__ w_a_bf16,
    float* __restrict__ mid_out,
    int K, int rank)
{
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const float* x_row = x_f32 + (size_t)m * K;
    const uint16_t* w_row = w_a_bf16 + (size_t)r * K;

    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const float w = __uint_as_float(((uint32_t)w_row[k]) << 16);
        acc = fmaf(x_row[k], w, acc);
    }
    acc = orlm_warp_reduce_sum(acc);
    __shared__ float s_w[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) mid_out[(size_t)m * rank + r] = tot;
    }
}

// Pass-1 LoRA step 2: delta_inout[m, d] += sum_r mid[m, r] * W_b[d, r]  (W_b is BF16 [D, rank])
// Grid: (ceil(D/256), M), Block: 256 threads
__global__ void k_loop_lora_b_add(
    const float* __restrict__ mid_f32,
    const uint16_t* __restrict__ w_b_bf16,
    float* __restrict__ delta_inout,
    int D, int rank)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= D) return;
    const float* m_row = mid_f32 + (size_t)m * rank;
    const uint16_t* wb_row = w_b_bf16 + (size_t)d * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float w = __uint_as_float(((uint32_t)wb_row[r]) << 16);
        acc = fmaf(m_row[r], w, acc);
    }
    delta_inout[(size_t)m * D + d] += acc;
}

extern "C" {

int orlm_loop_gated_blend(
    orlm_cuda_ctx_t* ctx,
    const float* h_prev, const float* h_cand,
    const float* gate_logits, const float* gate_bias,
    float* h_out,
    int M, int hc_dim)
{
    const size_t n = (size_t)M * (size_t)hc_dim;
    k_loop_gated_blend<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(
        h_prev, h_cand, gate_logits, gate_bias, h_out, M, hc_dim);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_loop_sub_diff(
    orlm_cuda_ctx_t* ctx,
    const float* h_cand, const float* h_prev,
    float* diff_out, size_t n)
{
    k_loop_sub_diff<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(
        h_cand, h_prev, diff_out, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_loop_add_scaled_silu(
    orlm_cuda_ctx_t* ctx,
    const float* a, const float* b,
    float* out_f32, void* out_f16,
    float scale, size_t n)
{
    k_loop_add_scaled_silu<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(
        a, b, out_f32, (half*)out_f16, scale, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_loop_entry_cond(
    orlm_cuda_ctx_t* ctx,
    const float* h_in, const float* delta,
    const float* stream_scale, float* h_out,
    int M, int hc_count, int hidden_size)
{
    const size_t n = (size_t)M * (size_t)hc_count * (size_t)hidden_size;
    k_loop_entry_cond<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(
        h_in, delta, stream_scale, h_out, M, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_loop_hc_combine_scaled(
    orlm_cuda_ctx_t* ctx,
    float* h_inout, const float* block_out,
    const float* inject_logits, const float* stream_scale,
    int M, int hc_count, int hidden_size)
{
    const size_t n = (size_t)M * (size_t)hc_count * (size_t)hidden_size;
    k_loop_hc_combine_scaled<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(
        h_inout, block_out, inject_logits, stream_scale, M, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_loop_lora_add(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint16_t* w_a_bf16,
    const uint16_t* w_b_bf16,
    float* delta_inout,
    float* tmp_mid,
    int M, int D, int rank)
{
    dim3 ga((unsigned int)rank, (unsigned int)M);
    k_loop_lora_a<<<ga, 256, 0, ctx->compute_stream>>>(x_f32, w_a_bf16, tmp_mid, D, rank);
    dim3 gb((unsigned int)((D + 255) / 256), (unsigned int)M);
    k_loop_lora_b_add<<<gb, 256, 0, ctx->compute_stream>>>(tmp_mid, w_b_bf16, delta_inout, D, rank);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
