#pragma once
#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"

// ============================================================================
// Ultra-Fast Exact FP8 E4M3FN -> FP16 Conversion (Zero Constant-Cache Replay!)
// ============================================================================
static __device__ __forceinline__ float fp8_e4m3_to_f32_alu(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t em   = b & 0x7Fu;
    const float norm = __uint_as_float(sign | ((em + 960u) << 20));
    const float sub  = __int2float_rn((int)em) * __uint_as_float(sign | 0x3B000000u);
    return (em >= 8u) ? norm : sub;
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}


// Bit-exact 4x FP8 E4M3FN -> 2x half2 scaled by 1/256 (0 SMEM reads, exact for normals & subnormals)
static __device__ __forceinline__ void orlm_fp8x4_to_half2x2_div256(
    uint32_t u, uint32_t& out0, uint32_t& out1)
{
    const uint32_t lo = __byte_perm(u, 0u, 0x4140u);
    const uint32_t hi = __byte_perm(u, 0u, 0x4342u);
    out0 = ((lo & 0x00800080u) << 8) | ((lo & 0x007F007Fu) << 7);
    out1 = ((hi & 0x00800080u) << 8) | ((hi & 0x007F007Fu) << 7);
}
