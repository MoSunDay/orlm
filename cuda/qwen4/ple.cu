#include "qwen4/qwen4_common.cuh"
#include <stdio.h>

// ============================================================================
// 2. PLE (Per-Layer N-gram Embedding) Kernels
// ============================================================================
// For each (m, b):
//   dot = sum_d(key_norm[m,b,d] * query_norm[m,b,d]) / sqrt(D)
//   gate = sigmoid( sign(dot) * sqrt(max(|dot|, 1e-6)) )
//   gated_val[m, b, d] = gate * val[m, d]
// Grid: (hc_count, M), Block: 256 threads
__global__ void k_ple_gate_value(
    const float* __restrict__ key_norm,
    const float* __restrict__ query_norm,
    const float* __restrict__ val,
    float* __restrict__ gated_val,
    int hc_count, int hidden_size)
{
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = ((size_t)m * hc_count + b) * hidden_size;
    float dot = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        dot += key_norm[base + i] * query_norm[base + i];
    }
    dot = orlm_warp_reduce_sum(dot);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) {
            float g = tot * rsqrtf((float)hidden_size);
            float sg = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float scaled = sg * mag;
            s_w[0] = 1.0f / (1.0f + expf(-scaled));
        }
    }
    __syncthreads();
    const float gate = s_w[0];
    const float* v_row = val + (size_t)m * hidden_size;
    float* dst = gated_val + base;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        dst[i] = gate * v_row[i];
    }
}

// Causal dilated depthwise conv1d (kernel_size=4, dilation=3, state_len=9) + SiLU + add gated_val + add into h_inout!
// conv_state: [state_len, channels] holding [t - state_len, ..., t - 1]
// conv_w: [channels, 4] (taps for t-9, t-6, t-3, t)
__global__ void k_ple_dilated_conv1d_silu_add(
    const float* __restrict__ x_norm,
    const float* __restrict__ gated_val,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    float* __restrict__ h_inout,
    int M, int channels, int dilation)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || t >= M) return;

    const int state_len = 3 * dilation; // (4 - 1) * 3 = 9
    const float4 w = ((const float4*)conv_w)[c];
    auto get_x = [&](int idx) -> float {
        if (idx < 0) return conv_state[(size_t)(idx + state_len) * channels + c];
        return x_norm[(size_t)idx * channels + c];
    };

    float acc = get_x(t - 3 * dilation) * w.x
              + get_x(t - 2 * dilation) * w.y
              + get_x(t - 1 * dilation) * w.z
              + get_x(t)                * w.w;
    float conv_out = acc / (1.0f + expf(-acc));
    size_t off = (size_t)t * channels + c;
    h_inout[off] += gated_val[off] + conv_out;
}

__global__ void k_ple_conv_state_update(
    const float* __restrict__ state_prev,
    const float* __restrict__ x_in,
    float* __restrict__ state_dst,
    int n_acc, int channels, int state_len)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    // New state[i] (i in 0..state_len-1) is element (n_acc - state_len + i) of [state_prev, x_in[0..n_acc-1]]
    // Read into registers first so state_prev == state_dst in-place is 100% safe!
    float vals[16]; // state_len <= 16 (9 for Qwen4)
    for (int i = 0; i < state_len; ++i) {
        int pos = n_acc - state_len + i;
        if (pos < 0) {
            vals[i] = state_prev[(size_t)(pos + state_len) * channels + c];
        } else {
            vals[i] = x_in[(size_t)pos * channels + c];
        }
    }
    for (int i = 0; i < state_len; ++i) {
        state_dst[(size_t)i * channels + c] = vals[i];
    }
}

// Qwen4 MTP fusion add: out[m, b, d] = h_proj[m, b, d] + e_proj[m, d]
__global__ void k_qwen4_mtp_add_embd(
    const float* __restrict__ h_proj,
    const float* __restrict__ e_proj,
    float* __restrict__ out_f32,
    int M, int hc_count, int hidden_size)
{
    const size_t total = (size_t)M * hc_count * hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t hc_dim = (size_t)hc_count * hidden_size;
    const size_t m = idx / hc_dim;
    const size_t d = (idx % hc_dim) % hidden_size;
    out_f32[idx] = h_proj[idx] + e_proj[m * hidden_size + d];
}


__global__ void k_ple_dilated_conv1d_silu_add_batched(
    const float* __restrict__ x_norm,
    const float* __restrict__ gated_val,
    const float* __restrict__ conv_w,
    uint8_t* __restrict__ conv_state_slab,
    size_t slot_stride_bytes,
    float* __restrict__ h_inout,
    int B, int channels, int dilation,
    const orlm_batch_meta_t* __restrict__ meta_dev)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= channels || b >= B) return;

    const int state_len = 3 * dilation;
    float* cs = (float*)(conv_state_slab + (size_t)meta_dev->slot[b] * slot_stride_bytes);
    const size_t off = (size_t)b * channels + c;
    const float cur_x = x_norm[off];
    const float4 w = ((const float4*)conv_w)[c];
    const float s0 = cs[(size_t)0 * channels + c];
    const float s1 = cs[(size_t)dilation * channels + c];
    const float s2 = cs[(size_t)(2 * dilation) * channels + c];
    const float acc = s0 * w.x + s1 * w.y + s2 * w.z + cur_x * w.w;
    const float conv_out = acc / (1.0f + expf(-acc));
    h_inout[off] += gated_val[off] + conv_out;

    for (int i = 0; i < state_len - 1; ++i) {
        cs[(size_t)i * channels + c] = cs[(size_t)(i + 1) * channels + c];
    }
    cs[(size_t)(state_len - 1) * channels + c] = cur_x;
}

extern "C" {

int orlm_ple_gate_value(orlm_cuda_ctx_t* ctx, const float* key_norm, const float* query_norm, const float* val, float* gated_val, int M, int hc_count, int hidden_size) {
    dim3 grid(hc_count, M);
    k_ple_gate_value<<<grid, 256, 0, ctx->compute_stream>>>(key_norm, query_norm, val, gated_val, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_ple_dilated_conv1d_silu_add(
    orlm_cuda_ctx_t* ctx,
    const float* gated_val_norm,
    const float* gated_val,
    const float* conv_w,
    float* conv_state,
    float* h_inout,
    int M, int channels, int kernel_size, int dilation,
    int update_state)
{
    (void)kernel_size;
    cudaStream_t s = ctx->compute_stream;
    dim3 grid((channels + 255) / 256, M);
    k_ple_dilated_conv1d_silu_add<<<grid, 256, 0, s>>>(gated_val_norm, gated_val, conv_w, conv_state, h_inout, M, channels, dilation);
    if (update_state) {
        const int state_len = (kernel_size - 1) * dilation;
        k_ple_conv_state_update<<<(channels + 255) / 256, 256, 0, s>>>(conv_state, gated_val_norm, conv_state, M, channels, state_len);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_ple_conv_commit(
    orlm_cuda_ctx_t* ctx,
    const float* conv_state_prev,
    const float* gated_val_norm_save,
    float* conv_state_dst,
    int n_acc, int channels, int state_len)
{
    k_ple_conv_state_update<<<(channels + 255) / 256, 256, 0, ctx->compute_stream>>>(
        conv_state_prev, gated_val_norm_save, conv_state_dst, n_acc, channels, state_len);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qwen4_mtp_add_embd(orlm_cuda_ctx_t* ctx, const float* h_proj, const float* e_proj, float* out_f32, int M, int hc_count, int hidden_size) {
    size_t total = (size_t)M * hc_count * hidden_size;
    k_qwen4_mtp_add_embd<<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(h_proj, e_proj, out_f32, M, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


int orlm_ple_dilated_conv1d_silu_add_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* gated_val_norm, const float* gated_val,
    const float* conv_w, void* conv_state_slab, size_t slot_stride_bytes,
    float* h_inout, int B, int channels, int kernel_size, int dilation,
    const orlm_batch_meta_t* meta_dev)
{
    (void)kernel_size;
    dim3 grid((channels + 255) / 256, B);
    k_ple_dilated_conv1d_silu_add_batched<<<grid, 256, 0, ctx->compute_stream>>>(
        gated_val_norm, gated_val, conv_w, (uint8_t*)conv_state_slab, slot_stride_bytes,
        h_inout, B, channels, dilation, meta_dev);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
