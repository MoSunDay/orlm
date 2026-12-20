// cuda/vision/vit_blocks.cu
// ViT building blocks: cuBLAS FP16 Tensor Core GEMM + F32 bias, F32-accum LayerNorm,
// GELU (tanh & exact erf), and FP16 residual add.

#include "../orlm_vision_cuda.h"
#include "../orlm_cuda_internal.cuh"
#include "vision_common.cuh"

__global__ void k_vision_add_bias_f16(
    __half* __restrict__ y,
    const float* __restrict__ bias,
    int M, int N)
{
    const size_t total = (size_t)M * N;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)N);
    y[idx] = __float2half_rn(__half2float(y[idx]) + bias[col]);
}

__global__ void k_vision_layernorm_f16(
    const __half* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half* __restrict__ y,
    int N, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const __half* xr = x + (size_t)row * D;
    __half* yr = y + (size_t)row * D;

    __shared__ float s_warps[8];
    __shared__ float s_mean;
    __shared__ float s_rstd;

    // Pass 1: mean
    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        sum += __half2float(xr[d]);
    }
    sum = vision_warp_sum(sum);
    if (lane == 0) s_warps[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < n_warps) ? s_warps[lane] : 0.0f;
        v = vision_warp_sum(v);
        if (lane == 0) s_mean = v / (float)D;
    }
    __syncthreads();

    const float mean = s_mean;

    // Pass 2: variance (centered for numerical stability in F32)
    float var_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float diff = __half2float(xr[d]) - mean;
        var_sum += diff * diff;
    }
    var_sum = vision_warp_sum(var_sum);
    if (lane == 0) s_warps[warp] = var_sum;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < n_warps) ? s_warps[lane] : 0.0f;
        v = vision_warp_sum(v);
        if (lane == 0) s_rstd = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    const float rstd = s_rstd;

    // Pass 3: normalize + affine
    for (int d = tid; d < D; d += blockDim.x) {
        const float norm = (__half2float(xr[d]) - mean) * rstd;
        yr[d] = __float2half_rn(norm * gamma[d] + beta[d]);
    }
}

__global__ void k_vision_gelu_f16(
    __half* __restrict__ x,
    size_t n_elems,
    int use_tanh)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float v = __half2float(x[i]);
    const float out = use_tanh ? vision_gelu_tanh(v) : vision_gelu_exact(v);
    x[i] = __float2half_rn(out);
}

__global__ void k_vision_add_f16(
    __half* __restrict__ dst,
    const __half* __restrict__ src,
    size_t n_elems)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    dst[i] = __float2half_rn(__half2float(dst[i]) + __half2float(src[i]));
}

extern "C" int orlm_cuda_vision_gemm_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_x,
    const uint16_t* d_w,
    const float* d_bias,
    uint16_t* d_y,
    int M, int N, int K)
{
    if (!ctx || !d_x || !d_w || !d_y || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        ctx->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_w, CUDA_R_16F, K,
        d_x, CUDA_R_16F, K,
        &beta,
        d_y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return -1;

    if (d_bias) {
        const size_t total = (size_t)M * N;
        const int threads = 256;
        const int blocks = (int)((total + threads - 1) / threads);
        k_vision_add_bias_f16<<<blocks, threads, 0, ctx->compute_stream>>>(
            reinterpret_cast<__half*>(d_y), d_bias, M, N);
        if (cudaGetLastError() != cudaSuccess) return -1;
    }
    return 0;
}

extern "C" int orlm_cuda_vision_layernorm_f16(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_x,
    const float* d_gamma,
    const float* d_beta,
    uint16_t* d_y,
    int N, int D, float eps)
{
    if (!ctx || !d_x || !d_gamma || !d_beta || !d_y || N <= 0 || D <= 0) {
        return -1;
    }
    const int threads = 256;
    k_vision_layernorm_f16<<<N, threads, 0, ctx->compute_stream>>>(
        reinterpret_cast<const __half*>(d_x),
        d_gamma, d_beta,
        reinterpret_cast<__half*>(d_y),
        N, D, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int orlm_cuda_vision_gelu_f16(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_x,
    size_t n_elems,
    int use_tanh)
{
    if (!ctx || !d_x) return -1;
    if (n_elems == 0) return 0;
    const int threads = 256;
    const int blocks = (int)((n_elems + threads - 1) / threads);
    k_vision_gelu_f16<<<blocks, threads, 0, ctx->compute_stream>>>(
        reinterpret_cast<__half*>(d_x), n_elems, use_tanh);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int orlm_cuda_vision_add_f16(
    orlm_cuda_ctx_t* ctx,
    uint16_t* d_dst,
    const uint16_t* d_src,
    size_t n_elems)
{
    if (!ctx || !d_dst || !d_src) return -1;
    if (n_elems == 0) return 0;
    const int threads = 256;
    const int blocks = (int)((n_elems + threads - 1) / threads);
    k_vision_add_f16<<<blocks, threads, 0, ctx->compute_stream>>>(
        reinterpret_cast<__half*>(d_dst),
        reinterpret_cast<const __half*>(d_src),
        n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
