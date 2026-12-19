// cuda/dynareason/onto_common.cuh
// Shared device helpers for ORLM Hybrid Ontology-MoE CUDA kernels (sm_70 / sm_75+).

#pragma once

#include "../orlm_dynareason_cuda.h"
#include "../orlm_cuda_internal.cuh"
#include <cuda_fp16.h>
#include <math.h>

static constexpr int DR_MAX_DIM_SMEM = 256;
static constexpr int DR_FACT_TILE    = 512;

static __device__ __forceinline__ float dr_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float dr_block_sum(float v, float* s_warps, int tid, int n_warps) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = dr_warp_sum(v);
    if (lane == 0) s_warps[warp] = v;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < n_warps) ? s_warps[lane] : 0.0f;
        tot = dr_warp_sum(tot);
        if (lane == 0) s_warps[0] = tot;
    }
    __syncthreads();
    return s_warps[0];
}

static __device__ __forceinline__ float dr_load_val(const void* ptr, size_t idx, int32_t dtype) {
    if (dtype == ORLM_DR_DTYPE_F32) {
        return __ldg(reinterpret_cast<const float*>(ptr) + idx);
    }
    if (dtype == ORLM_DR_DTYPE_BF16) {
        const uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(ptr) + idx);
        return __uint_as_float((uint32_t)b << 16);
    }
    const __half h = __ldg(reinterpret_cast<const __half*>(ptr) + idx);
    return __half2float(h);
}
