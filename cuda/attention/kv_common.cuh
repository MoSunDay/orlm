#pragma once
#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <float.h>
#include <math.h>

// ============================================================================
// Pure Branchless ALU FP8 E4M3FN -> FP32 (ZERO constant-cache replay on sm_70!)
// ============================================================================
static __device__ __forceinline__ float attn_fp8_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t em   = b & 0x7Fu;
    const float norm = __uint_as_float(sign | ((em + 960u) << 20));
    const float sub  = __int2float_rn((int)em) * __uint_as_float(sign | 0x3B000000u);
    return (em >= 8u) ? norm : sub;
}

static __device__ __forceinline__ size_t kv_layer_bytes_fn(int n_kv_head) {
    return (size_t)n_kv_head * 16 * (256 * 2 + 4);
}
static __device__ __forceinline__ size_t kv_v_off_fn(int n_kv_head)  { return (size_t)n_kv_head * 16 * 256; }
static __device__ __forceinline__ size_t kv_ks_off_fn(int n_kv_head) { return (size_t)n_kv_head * 16 * 256 * 2; }
static __device__ __forceinline__ size_t kv_vs_off_fn(int n_kv_head) { return (size_t)n_kv_head * 16 * 256 * 2 + (size_t)n_kv_head * 16 * 2; }


static __device__ __forceinline__ uint16_t attn_fp8_to_h16_bits(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0;
    half h = __float2half_rn(attn_fp8_to_f32(b));
    return *reinterpret_cast<const uint16_t*>(&h);
}

static __device__ __forceinline__ float qsa_fp8_to_f32(uint32_t b) { return attn_fp8_to_f32(b); }
static __device__ __forceinline__ uint16_t qsa_fp8_to_h16_bits(uint32_t b) { return attn_fp8_to_h16_bits(b); }
static __device__ __forceinline__ size_t qsa_kv_layer_bytes(int n_kv_head) { return kv_layer_bytes_fn(n_kv_head); }
static __device__ __forceinline__ size_t qsa_kv_v_off(int n_kv_head) { return kv_v_off_fn(n_kv_head); }
static __device__ __forceinline__ size_t qsa_kv_ks_off(int n_kv_head) { return kv_ks_off_fn(n_kv_head); }
static __device__ __forceinline__ size_t qsa_kv_vs_off(int n_kv_head) { return kv_vs_off_fn(n_kv_head); }
