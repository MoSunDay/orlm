#pragma once
#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"

int gdn_decode_small_prefill(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu,
    const float* z_in,
    const float* alpha_raw,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float* ssm_state,
    float* out_f32,
    void* out_f16,
    int M, int H_k, int H_v, float eps,
    int head_grouped, int gate_sigmoid);
