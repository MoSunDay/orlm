#include "qwen4/qwen4_common.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__global__ void k_moe_gather_x_f16(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ perm_tok, // [total_pairs] -> token index m
    half* __restrict__ x_perm_f16,
    int total_pairs, int D)
{
    const size_t total = (size_t)total_pairs * D;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t p = idx / D;
    const size_t d = idx - p * D;
    const int m = perm_tok[p];
    x_perm_f16[idx] = __float2half(x_f32[(size_t)m * D + d]);
}

__global__ void k_moe_scatter_reduce(
    const float* __restrict__ down_perm,    // [total_pairs, D]
    const int32_t* __restrict__ tok_to_pos, // [M, top_k] -> pair index p
    const float* __restrict__ topk_weights, // [M, top_k]
    float* __restrict__ out_f32,            // [M, D]
    int M, int top_k, int D)
{
    const size_t total = (size_t)M * D;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t m = idx / D;
    const size_t d = idx - m * D;

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int p = tok_to_pos[m * top_k + k];
        float w = topk_weights[m * top_k + k];
        acc += w * down_perm[(size_t)p * D + d];
    }
    out_f32[idx] = acc;
}


extern "C" {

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
    int M, int n_experts, int top_k, int n_inter, int n_embd)
{
    cudaStream_t s = ctx->compute_stream;
    const int total_pairs = M * top_k;

    // Fast path for small/medium prefill (M <= 64): single-launch fused decode kernels avoid 256-expert loop & host sync!
    if (M <= 64) {
        size_t inter_bytes = ((size_t)total_pairs * n_inter * sizeof(float) + 255) & ~size_t(255);
        size_t down_bytes  = ((size_t)total_pairs * n_embd  * sizeof(float) + 255) & ~size_t(255);
        if (inter_bytes + down_bytes <= workspace_bytes) {
            float* d_inter = (float*)workspace;
            float* d_down  = (float*)((uint8_t*)workspace + inter_bytes);
            return orlm_moe_fp8_b128_decode(
                ctx, x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all, W_down_all, S_down_all,
                topk_ids_dev, topk_weights_dev, out_f32, d_inter, d_down, nullptr, M, top_k, n_inter, n_embd);
        }
    }

    // 1. Copy topk_ids to host (<= 32 KB for M=1024, top_k=8) and group by expert (pure C, zero STL!)
    int32_t* h_buf = (int32_t*)malloc(((size_t)total_pairs * 3 + (size_t)(n_experts + 1) * 3) * sizeof(int32_t));
    if (!h_buf) return -1;
    int32_t* h_ids        = h_buf;
    int32_t* h_perm_tok   = h_ids + total_pairs;
    int32_t* h_tok_to_pos = h_perm_tok + total_pairs;
    int32_t* counts       = h_tok_to_pos + total_pairs;
    int32_t* offsets      = counts + (n_experts + 1);
    int32_t* cur          = offsets + (n_experts + 1);

    if (cudaMemcpyAsync(h_ids, topk_ids_dev, (size_t)total_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        free(h_buf);
        return -1;
    }

    memset(counts, 0, (size_t)n_experts * sizeof(int32_t));
    for (int i = 0; i < total_pairs; ++i) {
        int e = h_ids[i];
        if (e >= 0 && e < n_experts) counts[e]++;
    }
    offsets[0] = 0;
    for (int e = 0; e < n_experts; ++e) offsets[e + 1] = offsets[e] + counts[e];
    memcpy(cur, offsets, (size_t)(n_experts + 1) * sizeof(int32_t));

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            int mk = m * top_k + k;
            int e = h_ids[mk];
            int p = cur[e]++;
            h_perm_tok[p] = m;
            h_tok_to_pos[mk] = p;
        }
    }

    // 2. Carve workspace on GPU
    uint8_t* ptr = (uint8_t*)workspace;
    auto alloc_ws = [&](size_t bytes) -> void* {
        bytes = (bytes + 255) & ~size_t(255);
        void* p = ptr;
        ptr += bytes;
        return p;
    };

    int32_t* d_perm_tok   = (int32_t*)alloc_ws((size_t)total_pairs * sizeof(int32_t));
    int32_t* d_tok_to_pos = (int32_t*)alloc_ws((size_t)total_pairs * sizeof(int32_t));
    half*    d_x_perm     = (half*)   alloc_ws((size_t)total_pairs * n_embd * sizeof(half));
    float*   d_gate_buf   = (float*)  alloc_ws((size_t)total_pairs * n_inter * sizeof(float));
    float*   d_up_buf     = (float*)  alloc_ws((size_t)total_pairs * n_inter * sizeof(float));
    half*    d_inter_f16  = (half*)   alloc_ws((size_t)total_pairs * n_inter * sizeof(half));
    float*   d_down_perm  = (float*)  alloc_ws((size_t)total_pairs * n_embd * sizeof(float));
    half*    d_w_deq0     = (half*)   alloc_ws((size_t)n_inter * n_embd * sizeof(half));
    half*    d_w_deq1     = (half*)   alloc_ws((size_t)n_inter * n_embd * sizeof(half));

    size_t used = (size_t)(ptr - (uint8_t*)workspace);
    if (used > workspace_bytes) {
        fprintf(stderr, "orlm_moe_fp8_b128_prefill: workspace too small! need %zu have %zu\n", used, workspace_bytes);
        free(h_buf);
        return -1;
    }

    if (cudaMemcpyAsync(d_perm_tok,   h_perm_tok,   (size_t)total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(d_tok_to_pos, h_tok_to_pos, (size_t)total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        free(h_buf);
        return -1;
    }
    // Wait until H2D finishes reading h_perm_tok/h_tok_to_pos before freeing host buffer (or free after loop!)

    // 3. Gather X into expert-grouped FP16 layout
    {
        size_t total = (size_t)total_pairs * n_embd;
        k_moe_gather_x_f16<<<(unsigned int)((total + 255) / 256), 256, 0, s>>>(x_f32, d_perm_tok, d_x_perm, total_pairs, n_embd);
    }

    const size_t w_stride   = (size_t)n_inter * n_embd;
    const size_t sc_stride  = (size_t)(n_inter >> 7) * (n_embd >> 7);

    // 4. Loop over active experts using double-buffered FP8->FP16 dequant + Volta FP16 Tensor Core GEMMs!
    int rc = 0;
    for (int e = 0; e < n_experts; ++e) {
        const int cnt = counts[e];
        if (cnt == 0) continue;
        const int off = offsets[e];

        const uint8_t* Wg = W_gate_all + (size_t)e * w_stride;
        const float*   Sg = S_gate_all + (size_t)e * sc_stride;
        const uint8_t* Wu = W_up_all   + (size_t)e * w_stride;
        const float*   Su = S_up_all   + (size_t)e * sc_stride;
        const uint8_t* Wd = W_down_all + (size_t)e * w_stride;
        const float*   Sd = S_down_all + (size_t)e * sc_stride;

        const half* x_e    = d_x_perm    + (size_t)off * n_embd;
        float*      g_e    = d_gate_buf  + (size_t)off * n_inter;
        float*      u_e    = d_up_buf    + (size_t)off * n_inter;
        half*       int_e  = d_inter_f16 + (size_t)off * n_inter;
        float*      out_e  = d_down_perm + (size_t)off * n_embd;

        // Prefetch W_gate -> slot 0, W_up -> slot 1
        if (orlm_cuda_dequant_wait_compute(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_fp8_b128_dequant_to_f16(ctx, Wg, Sg, d_w_deq0, n_inter, n_embd, 1) != 0) { rc = -1; break; }
        if (orlm_cuda_dequant_wait_compute(ctx, 1) != 0) { rc = -1; break; }
        if (orlm_fp8_b128_dequant_to_f16(ctx, Wu, Su, d_w_deq1, n_inter, n_embd, 1) != 0) { rc = -1; break; }

        if (orlm_cuda_compute_wait_dequant(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_gemm_f16_tc(ctx, x_e, d_w_deq0, g_e, cnt, n_inter, n_embd, 0) != 0) { rc = -1; break; }

        // Overlap W_down dequant into slot 0 while computing W_up GEMM!
        if (orlm_cuda_dequant_wait_compute(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_fp8_b128_dequant_to_f16(ctx, Wd, Sd, d_w_deq0, n_embd, n_inter, 1) != 0) { rc = -1; break; }

        if (orlm_cuda_compute_wait_dequant(ctx, 1) != 0) { rc = -1; break; }
        if (orlm_gemm_f16_tc(ctx, x_e, d_w_deq1, u_e, cnt, n_inter, n_embd, 0) != 0) { rc = -1; break; }

        if (orlm_swiglu(ctx, g_e, u_e, nullptr, int_e, nullptr, cnt, n_inter) != 0) { rc = -1; break; }

        if (orlm_cuda_compute_wait_dequant(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_gemm_f16_tc(ctx, int_e, d_w_deq0, out_e, cnt, n_embd, n_inter, 0) != 0) { rc = -1; break; }
    }

    if (rc == 0) {
        // 5. Deterministic weighted scatter-reduce!
        size_t total = (size_t)M * n_embd;
        k_moe_scatter_reduce<<<(unsigned int)((total + 255) / 256), 256, 0, s>>>(
            d_down_perm, d_tok_to_pos, topk_weights_dev, out_f32, M, top_k, n_embd);
    }
    free(h_buf);
    if (rc != 0) return -1;
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


} // extern "C"
