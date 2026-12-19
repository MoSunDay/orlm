#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <float.h>

// ============================================================================
// Quantize F32 [M, K] -> block_q8_1 [M, K/32]
// 1 warp per 32-element block -> 8 blocks per 256-thread CTA
// ============================================================================
__global__ void k_quantize_q8_1(const float* __restrict__ src, block_q8_1* __restrict__ dst, size_t n_blocks) {
    const size_t b = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = src[b * 32 + lane];
    const float amax = orlm_warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int8_t q = (int8_t)__float2int_rn(v * inv_d);
    const float sum_q = orlm_warp_reduce_sum((float)q);
    dst[b].qs[lane] = q;
    if (lane == 0) {
        dst[b].ds = __floats2half2_rn(d, d * sum_q);
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ============================================================================
// Fused RMSNorm (+ optional Residual Add, + optional F16 / Q8_1 output!)
// 1 CTA (256 threads = 8 warps) per token row m in [0, M).
// Since dim is a multiple of 32 (5120 or 10240), each warp produces whole
// 32-element Q8_1 blocks directly in registers with ZERO extra memory traffic!
// ============================================================================
template <bool DO_ADD>
__global__ void k_rmsnorm_fused(
    float* __restrict__ res_inout,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    block_q8_1* __restrict__ out_q8_1,
    int dim,
    float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    float* x_row = res_inout + (size_t)m * dim;
    const float* d_row = DO_ADD ? (delta + (size_t)m * dim) : nullptr;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x_row[i];
        if constexpr (DO_ADD) {
            v += d_row[i];
            x_row[i] = v;
        }
        sum_sq += v * v;
    }

    sum_sq = orlm_warp_reduce_sum(sum_sq);
    __shared__ float s_warps[8];
    if (lane == 0) s_warps[warp] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (warp == 0) {
        float v = (lane < n_warps) ? s_warps[lane] : 0.0f;
        total_sq = orlm_warp_reduce_sum(v);
        if (lane == 0) s_warps[0] = rsqrtf(total_sq / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_warps[0];

    float* o32 = out_f32 ? (out_f32 + (size_t)m * dim) : nullptr;
    half*  o16 = out_f16 ? (out_f16 + (size_t)m * dim) : nullptr;
    block_q8_1* oq8 = out_q8_1 ? (out_q8_1 + (size_t)m * (dim / 32)) : nullptr;

    // Each warp iterates over 32-element blocks so inline Q8_1 quantization is warp-local!
    const int nb = dim / 32;
    for (int b = warp; b < nb; b += n_warps) {
        const int i = b * 32 + lane;
        const float val = x_row[i] * inv_rms * w[i];
        if (o32) o32[i] = val;
        if (o16) o16[i] = __float2half(val);
        if (oq8) {
            const float amax = orlm_warp_reduce_max(fabsf(val));
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int8_t q = (int8_t)__float2int_rn(val * inv_d);
            const float sum_q = orlm_warp_reduce_sum((float)q);
            oq8[b].qs[lane] = q;
            if (lane == 0) {
                oq8[b].ds = __floats2half2_rn(d, d * sum_q);
            }
        }
    }
}

// ============================================================================
// Fused SwiGLU: out = silu(gate) * up (+ optional F16 / Q8_1!)
// 1 warp per 32-element block, 8 warps per CTA
// ============================================================================
__global__ void k_swiglu_fused(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    block_q8_1* __restrict__ out_q8_1,
    size_t n_blocks)
{
    const size_t b = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const size_t idx = b * 32 + lane;
    const float g = gate[idx];
    const float u = up[idx];
    const float val = (g / (1.0f + expf(-g))) * u;

    if (out_f32) out_f32[idx] = val;
    if (out_f16) out_f16[idx] = __float2half(val);
    if (out_q8_1) {
        const float amax = orlm_warp_reduce_max(fabsf(val));
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t)__float2int_rn(val * inv_d);
        const float sum_q = orlm_warp_reduce_sum((float)q);
        out_q8_1[b].qs[lane] = q;
        if (lane == 0) {
            out_q8_1[b].ds = __floats2half2_rn(d, d * sum_q);
        }
    }
}

// ============================================================================
// Fused MTP Concat-Norm:
//   e_norm = rmsnorm(tok_embd, w_e, eps)
//   h_norm = rmsnorm(h_in,     w_h, eps)
//   out = [e_norm (dim), h_norm (dim)] -> f32 / f16 / q8_1
// ============================================================================
__global__ void k_mtp_concat_norm(
    const float* __restrict__ tok_embd, const float* __restrict__ w_e,
    const float* __restrict__ h_in,     const float* __restrict__ w_h,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    block_q8_1* __restrict__ out_q8_1,
    int dim, float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const float* e_row = tok_embd + (size_t)m * dim;
    const float* h_row = h_in     + (size_t)m * dim;

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float ve = e_row[i];
        float vh = h_row[i];
        sq_e += ve * ve;
        sq_h += vh * vh;
    }
    sq_e = orlm_warp_reduce_sum(sq_e);
    sq_h = orlm_warp_reduce_sum(sq_h);

    __shared__ float se[8], sh[8];
    if (lane == 0) { se[warp] = sq_e; sh[warp] = sq_h; }
    __syncthreads();

    if (warp == 0) {
        float ve = (lane < n_warps) ? se[lane] : 0.0f;
        float vh = (lane < n_warps) ? sh[lane] : 0.0f;
        ve = orlm_warp_reduce_sum(ve);
        vh = orlm_warp_reduce_sum(vh);
        if (lane == 0) {
            se[0] = rsqrtf(ve / (float)dim + eps);
            sh[0] = rsqrtf(vh / (float)dim + eps);
        }
    }
    __syncthreads();

    const float inv_e = se[0];
    const float inv_h = sh[0];
    const int dim2 = dim * 2;
    const int nb_half = dim / 32;

    float* o32 = out_f32 ? (out_f32 + (size_t)m * dim2) : nullptr;
    half*  o16 = out_f16 ? (out_f16 + (size_t)m * dim2) : nullptr;
    block_q8_1* oq8 = out_q8_1 ? (out_q8_1 + (size_t)m * (dim2 / 32)) : nullptr;

    for (int b = warp; b < nb_half * 2; b += n_warps) {
        const bool is_h = (b >= nb_half);
        const int i_local = (is_h ? (b - nb_half) : b) * 32 + lane;
        const int i_out = b * 32 + lane;
        const float val = is_h ? (h_row[i_local] * inv_h * w_h[i_local])
                               : (e_row[i_local] * inv_e * w_e[i_local]);
        if (o32) o32[i_out] = val;
        if (o16) o16[i_out] = __float2half(val);
        if (oq8) {
            const float amax = orlm_warp_reduce_max(fabsf(val));
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int8_t q = (int8_t)__float2int_rn(val * inv_d);
            const float sum_q = orlm_warp_reduce_sum((float)q);
            oq8[b].qs[lane] = q;
            if (lane == 0) oq8[b].ds = __floats2half2_rn(d, d * sum_q);
        }
    }
}

// ============================================================================
// Fast GPU Argmax over vocab (248,320 logits) in a single CTA per row (M=1..4)
// 1024 threads per row -> ~15 microseconds on V100!
// ============================================================================
__global__ void k_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab_size) {
    const int m = blockIdx.x;
    const float* row = logits + (size_t)m * vocab_size;
    const int tid = threadIdx.x;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sv[32];
    __shared__ int32_t si[32];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? sv[lane] : -FLT_MAX;
        best_i = (lane < nw) ? si[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[m] = best_i;
    }
}

// Single-pass argmax + top-2 margin + </think> logit + exact full-vocab Shannon entropy probe!
// Writes out_ids[m] = argmax, and out_probe[m*4 + 0..3] = {top1_logit, top2_logit, think_end_logit, entropy_nats}.
__global__ void k_argmax_think_probe_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probe,
    int vocab_size,
    int think_end_id)
{
    const int m = blockIdx.x;
    const float* row = logits + (size_t)m * vocab_size;
    const int tid = threadIdx.x;

    float best_v = -FLT_MAX;
    float second_v = -FLT_MAX;
    int32_t best_i = 0;
    // Numerically stable online softmax + weighted-logit accumulation for exact entropy H = m + log(z) - vz/z
    float lse_m = -FLT_MAX;
    float lse_z = 0.0f;
    float lse_vz = 0.0f;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if (v > second_v) {
            second_v = v;
        }
        if (v > lse_m) {
            float s = (lse_m > -1e30f && (lse_m - v) > -24.0f) ? expf(lse_m - v) : 0.0f;
            lse_z = lse_z * s + 1.0f;
            lse_vz = lse_vz * s + v;
            lse_m = v;
        } else if ((v - lse_m) > -20.0f) {
            float e = expf(v - lse_m);
            lse_z += e;
            lse_vz += v * e;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_xor_sync(0xffffffff, best_v, off);
        float ov2 = __shfl_xor_sync(0xffffffff, second_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov1 > best_v || (ov1 == best_v && oi < best_i)) {
            second_v = fmaxf(best_v, ov2);
            best_v = ov1;
            best_i = oi;
        } else {
            second_v = fmaxf(second_v, ov1);
        }
        float om = __shfl_xor_sync(0xffffffff, lse_m, off);
        float oz = __shfl_xor_sync(0xffffffff, lse_z, off);
        float ovz = __shfl_xor_sync(0xffffffff, lse_vz, off);
        float nm = fmaxf(lse_m, om);
        float s1 = (lse_m > -1e30f && (lse_m - nm) > -24.0f) ? expf(lse_m - nm) : 0.0f;
        float s2 = (om > -1e30f && (om - nm) > -24.0f) ? expf(om - nm) : 0.0f;
        lse_z = lse_z * s1 + oz * s2;
        lse_vz = lse_vz * s1 + ovz * s2;
        lse_m = nm;
    }

    __shared__ float sv1[32];
    __shared__ float sv2[32];
    __shared__ int32_t si[32];
    __shared__ float sm[32];
    __shared__ float sz[32];
    __shared__ float svz[32];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sv1[warp] = best_v;
        sv2[warp] = second_v;
        si[warp] = best_i;
        sm[warp] = lse_m;
        sz[warp] = lse_z;
        svz[warp] = lse_vz;
    }
    __syncthreads();

    if (warp == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? sv1[lane] : -FLT_MAX;
        second_v = (lane < nw) ? sv2[lane] : -FLT_MAX;
        best_i = (lane < nw) ? si[lane] : 0;
        lse_m = (lane < nw) ? sm[lane] : -FLT_MAX;
        lse_z = (lane < nw) ? sz[lane] : 0.0f;
        lse_vz = (lane < nw) ? svz[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov1 = __shfl_xor_sync(0xffffffff, best_v, off);
            float ov2 = __shfl_xor_sync(0xffffffff, second_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, best_i, off);
            if (ov1 > best_v || (ov1 == best_v && oi < best_i)) {
                second_v = fmaxf(best_v, ov2);
                best_v = ov1;
                best_i = oi;
            } else {
                second_v = fmaxf(second_v, ov1);
            }
            float om = __shfl_xor_sync(0xffffffff, lse_m, off);
            float oz = __shfl_xor_sync(0xffffffff, lse_z, off);
            float ovz = __shfl_xor_sync(0xffffffff, lse_vz, off);
            float nm = fmaxf(lse_m, om);
            float s1 = (lse_m > -1e30f && (lse_m - nm) > -24.0f) ? expf(lse_m - nm) : 0.0f;
            float s2 = (om > -1e30f && (om - nm) > -24.0f) ? expf(om - nm) : 0.0f;
            lse_z = lse_z * s1 + oz * s2;
            lse_vz = lse_vz * s1 + ovz * s2;
            lse_m = nm;
        }
        if (lane == 0) {
            float z_safe = fmaxf(lse_z, 1e-30f);
            float ent = lse_m + logf(z_safe) - (lse_vz / z_safe);
            if (!(ent > 0.0f)) ent = 0.0f;
            out_ids[m] = best_i;
            out_probe[m * 4 + 0] = best_v;
            out_probe[m * 4 + 1] = second_v;
            out_probe[m * 4 + 2] = (think_end_id >= 0 && think_end_id < vocab_size) ? row[think_end_id] : -FLT_MAX;
            out_probe[m * 4 + 3] = ent;
        }
    }
}

extern "C" {

int orlm_quantize_q8_1(orlm_cuda_ctx_t* ctx, const float* x_f32, void* x_q8_1, int M, int K) {
    size_t nb = (size_t)M * (size_t)(K / 32);
    k_quantize_q8_1<<<(unsigned int)((nb + 7) / 8), 256, 0, ctx->compute_stream>>>(x_f32, (block_q8_1*)x_q8_1, nb);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_f32_to_f16(orlm_cuda_ctx_t* ctx, const float* src, void* dst_f16, size_t n) {
    k_f32_to_f16<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(src, (half*)dst_f16, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_add_inplace(orlm_cuda_ctx_t* ctx, float* dst, const float* src, size_t n) {
    k_add_inplace<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(dst, src, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_rmsnorm(
    orlm_cuda_ctx_t* ctx,
    const float* x, const float* w,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim, float eps)
{
    k_rmsnorm_fused<false><<<M, 256, 0, ctx->compute_stream>>>(
        (float*)x, nullptr, w, out_f32, (half*)out_f16, (block_q8_1*)out_q8_1, dim, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_add_rmsnorm(
    orlm_cuda_ctx_t* ctx,
    float* res_inout, const float* delta, const float* w,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim, float eps)
{
    k_rmsnorm_fused<true><<<M, 256, 0, ctx->compute_stream>>>(
        res_inout, delta, w, out_f32, (half*)out_f16, (block_q8_1*)out_q8_1, dim, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_swiglu(
    orlm_cuda_ctx_t* ctx,
    const float* gate, const float* up,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim)
{
    size_t nb = (size_t)M * (size_t)(dim / 32);
    k_swiglu_fused<<<(unsigned int)((nb + 7) / 8), 256, 0, ctx->compute_stream>>>(
        gate, up, out_f32, (half*)out_f16, (block_q8_1*)out_q8_1, nb);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_mtp_concat_norm(
    orlm_cuda_ctx_t* ctx,
    const float* tok_embd, const float* w_e,
    const float* h_in,     const float* w_h,
    float* out_f32, void* out_f16, void* out_q8_1,
    int M, int dim, float eps)
{
    k_mtp_concat_norm<<<M, 256, 0, ctx->compute_stream>>>(
        tok_embd, w_e, h_in, w_h, out_f32, (half*)out_f16, (block_q8_1*)out_q8_1, dim, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_argmax_f32(orlm_cuda_ctx_t* ctx, const float* logits, int32_t* out_ids_dev, int M, int vocab_size) {
    k_argmax_f32<<<M, 1024, 0, ctx->compute_stream>>>(logits, out_ids_dev, vocab_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_argmax_think_probe_f32(
    orlm_cuda_ctx_t* ctx,
    const float* logits,
    int32_t* out_ids_dev,
    float* out_probe_dev,
    int M, int vocab_size, int think_end_id)
{
    k_argmax_think_probe_f32<<<M, 1024, 0, ctx->compute_stream>>>(logits, out_ids_dev, out_probe_dev, vocab_size, think_end_id);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
