#pragma once

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// Decode merged-order patch token index `n` into full-resolution (row, col) patch coordinates.
// Matches HuggingFace Qwen3VLVisionModel: (merged_h, merged_w, merge_size, merge_size).
__device__ __forceinline__ void vision_decode_patch_rc(
    int n, int grid_w, int merge_size, int* out_row, int* out_col)
{
    const int merged_w = grid_w / merge_size;
    const int ms2 = merge_size * merge_size;
    const int blk = n / ms2;
    const int intra = n - blk * ms2;
    const int br = blk / merged_w;
    const int bc = blk - br * merged_w;
    const int ir = intra / merge_size;
    const int ic = intra - ir * merge_size;
    *out_row = br * merge_size + ir;
    *out_col = bc * merge_size + ic;
}

__device__ __forceinline__ float vision_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ __half vision_f32_to_f16_clamped(float v) {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    return __float2half_rn(v);
}

__device__ __forceinline__ float vision_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float vision_gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f; // sqrt(2 / pi)
    const float k1 = 0.044715f;
    float inner = k0 * (x + k1 * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float vision_gelu_exact(float x) {
    const float inv_sqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
}
