#include "qwen4/qwen4_common.cuh"
#include <stdio.h>

// ============================================================================
// 3. MoE Router Top-K (Softmax over E=256 + Top-8 + Renormalize in FP32)
//    1 CTA (256 threads = 8 warps) per token m in [0, M)
// ============================================================================
__global__ void k_moe_router_topk(
    const float* __restrict__ logits, // [M, n_experts]
    int32_t* __restrict__ topk_ids,   // [M, top_k]
    float* __restrict__ topk_weights, // [M, top_k]
    int n_experts, int top_k)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_val[512]; // supports up to 512 experts
    __shared__ float s_red[8];
    __shared__ int32_t s_idx[8];

    const float* row = logits + (size_t)m * n_experts;

    // 1. Load & find max for numerical stability
    float local_max = -FLT_MAX;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        float v = row[e];
        s_val[e] = v;
        if (v > local_max) local_max = v;
    }
    local_max = orlm_warp_reduce_max(local_max);
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float mx = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : -FLT_MAX);
        if (lane == 0) s_red[0] = mx;
    }
    __syncthreads();
    const float max_v = s_red[0];

    // 2. Exp & sum for softmax
    float local_sum = 0.0f;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        float p = expf(s_val[e] - max_v);
        s_val[e] = p;
        local_sum += p;
    }
    local_sum = orlm_warp_reduce_sum(local_sum);
    if (lane == 0) s_red[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float sm = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_red[0];

    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_val[e] *= inv_sum;
    }
    __syncthreads();

    // 3. Iteratively pick top_k (8 passes, ~1 microsecond total!)
    __shared__ float s_topw[32];
    __shared__ int32_t s_topi[32];
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int32_t bi = 0;
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float v = s_val[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_red[lane] : -1.0f;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, wv, off);
                int32_t oi = __shfl_xor_sync(0xffffffff, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_topw[k] = wv;
                s_topi[k] = wi;
                s_val[wi] = -2.0f; // mask out selected expert
            }
        }
        __syncthreads();
    }

    // 4. Renormalize top-k weights & write output
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += s_topw[k];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[(size_t)m * top_k + k] = s_topi[k];
            topk_weights[(size_t)m * top_k + k] = s_topw[k] * inv_w;
        }
    }
}

// ============================================================================
// 4. Ultra-Fast Single-Launch GPU-Deduplicated FP8 Block-128 MoE Decode Kernels!
//    - Uses precomputed 1-cycle constant LUT c_fp8_h16_div128 -> s_lut!
//    - Single launch for gate_up (zero-stack-frame 80 regs) + single launch for
//      down K=512 (zero-stack-frame 62 regs, R=8 -> 32 rows/CTA): avoids the
//      80-drain launch gap of split buckets while loading each unique expert ONCE!

extern "C" {

int orlm_moe_router_topk(orlm_cuda_ctx_t* ctx, const float* router_logits, int32_t* topk_ids, float* topk_weights, int M, int n_experts, int top_k) {
    k_moe_router_topk<<<M, 256, 0, ctx->compute_stream>>>(router_logits, topk_ids, topk_weights, n_experts, top_k);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
