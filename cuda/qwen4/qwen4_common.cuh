#pragma once
#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <float.h>
#include <math.h>

static __device__ __forceinline__ float q4_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

