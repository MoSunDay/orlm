#pragma once
#include "qwen4/qwen4_common.cuh"
#include "fp8/fp8_common.cuh"

// ============================================================================
// Shared Volta sm_70 device helpers for Qwen4 MoE FP8 Block-128 Decode v2
// ============================================================================

static __device__ __forceinline__ float hw16_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

static __device__ __forceinline__ void load_f32_to_sx(const float* src, half2* dst, int tid) {
    const float4 xf = __ldg((const float4*)src + tid);
    const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
    uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
    ((uint2*)dst)[tid] = pk;
}

// Streaming 16-elem FP8 dot (0 LUT, 0 h[8] array -> ultra-low register pressure for c1!)
static __device__ __forceinline__ float fp8_u4_dot_xv_lean(uint4 w, uint4 xv0, uint4 xv1) {
    uint32_t p0, p1;
    orlm_fp8x4_to_half2x2_div256(w.x, p0, p1);
    half2 d = __hmul2(*(const half2*)&p0, *(const half2*)&xv0.x);
    d = __hfma2(*(const half2*)&p1, *(const half2*)&xv0.y, d);
    orlm_fp8x4_to_half2x2_div256(w.y, p0, p1);
    d = __hfma2(*(const half2*)&p0, *(const half2*)&xv0.z, d);
    d = __hfma2(*(const half2*)&p1, *(const half2*)&xv0.w, d);
    orlm_fp8x4_to_half2x2_div256(w.z, p0, p1);
    d = __hfma2(*(const half2*)&p0, *(const half2*)&xv1.x, d);
    d = __hfma2(*(const half2*)&p1, *(const half2*)&xv1.y, d);
    orlm_fp8x4_to_half2x2_div256(w.w, p0, p1);
    d = __hfma2(*(const half2*)&p0, *(const half2*)&xv1.z, d);
    d = __hfma2(*(const half2*)&p1, *(const half2*)&xv1.w, d);
    const float2 f = __half22float2(d);
    return f.x + f.y;
}

// Decode-once 16-elem FP8 -> 8x half2 (reused across cnt >= 2 tokens in cm bucket!)
static __device__ __forceinline__ void fp8_u4_to_h8(uint4 w, half2 h[8]) {
    uint32_t p0, p1;
    orlm_fp8x4_to_half2x2_div256(w.x, p0, p1); h[0] = *(const half2*)&p0; h[1] = *(const half2*)&p1;
    orlm_fp8x4_to_half2x2_div256(w.y, p0, p1); h[2] = *(const half2*)&p0; h[3] = *(const half2*)&p1;
    orlm_fp8x4_to_half2x2_div256(w.z, p0, p1); h[4] = *(const half2*)&p0; h[5] = *(const half2*)&p1;
    orlm_fp8x4_to_half2x2_div256(w.w, p0, p1); h[6] = *(const half2*)&p0; h[7] = *(const half2*)&p1;
}

static __device__ __forceinline__ float h8_dot_xv(const half2 h[8], uint4 xv0, uint4 xv1) {
    half2 d = __hmul2(h[0], *(const half2*)&xv0.x);
    d = __hfma2(h[1], *(const half2*)&xv0.y, d);
    d = __hfma2(h[2], *(const half2*)&xv0.z, d);
    d = __hfma2(h[3], *(const half2*)&xv0.w, d);
    d = __hfma2(h[4], *(const half2*)&xv1.x, d);
    d = __hfma2(h[5], *(const half2*)&xv1.y, d);
    d = __hfma2(h[6], *(const half2*)&xv1.z, d);
    d = __hfma2(h[7], *(const half2*)&xv1.w, d);
    const float2 f = __half22float2(d);
    return f.x + f.y;
}

// Internal launcher for Bucket 2 (cnt >= 2) implemented in moe_decode_v2_cm.cu
void orlm_launch_moe_v2_cm(
    cudaStream_t stream,
    const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const float* topk_weights,
    const int32_t* d_cnt, const int32_t* d_cme,
    const int32_t* d_cmc, const int32_t* d_cmm,
    float* scratch_inter, float* out_f32,
    int max_cm, int top_k, int n_inter, int n_embd);
