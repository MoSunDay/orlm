#include "muse/q4_g256_common.cuh"
#include "orlm_cuda_internal.cuh"
#include "orlm_muse_cuda.h"
#include <float.h>
#include <math.h>

// ============================================================================
// Muse Glimmer 1.5 Backbone Ops (F32 + Fused Direct-FP16 Activation Writers)
//   - Q4-G256 embedding lookup (optional weightless RMSNorm)
//   - RMSNorm (F32 or direct F16 output) & fused post-norm residual add
//   - Vectorized SwiGLU split (F32 or direct F16 output)
//   - Fused qkvg split + weightless QK-Norm (*3.87 on Q) + half-split RoPE + KV write
//   - Vectorized attention output sigmoid gating (F32 in-place or direct F16 output)
//   - Logit output_multiplier + tanh softcap + optional argmax
// ============================================================================

__global__ void k_muse_embed_q4_g256(
    const uint8_t* __restrict__ W_packed,
    const half2*   __restrict__ W_so,
    const int32_t* __restrict__ d_token_ids,
    float*         __restrict__ out_f32,
    int H, int vocab_size, int apply_norm, float rms_eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    int tok = d_token_ids[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const int half_h = H >> 1;
    const int n_grp = H >> 8;
    const uint8_t* row_p = W_packed + (size_t)tok * half_h;
    const half2* row_so = W_so + (size_t)tok * n_grp;
    float* dst = out_f32 + (size_t)m * H;

    float local_ss = 0.0f;
    for (int col = tid * 2; col < H; col += blockDim.x * 2) {
        const uint8_t b = __ldg(row_p + (col >> 1));
        const half2 so = __ldg(row_so + (col >> 8));
        const float sc = __low2float(so);
        const float off = __high2float(so);
        const float v0 = ((float)(b & 0x0Fu) + off) * sc;
        const float v1 = ((float)(b >> 4) + off) * sc;
        dst[col + 0] = v0;
        dst[col + 1] = v1;
        local_ss += v0 * v0 + v1 * v1;
    }

    if (apply_norm) {
        __shared__ float s_red[32];
        const float total_ss = muse_block_sum(local_ss, s_red);
        const float inv_rms = rsqrtf(total_ss / (float)H + rms_eps);
        for (int col = tid * 2; col < H; col += blockDim.x * 2) {
            dst[col + 0] *= inv_rms;
            dst[col + 1] *= inv_rms;
        }
    }
}

template <int OUT_F16, int RES_ADD>
__global__ void k_muse_rmsnorm(
    const float* __restrict__ x_f32,
    const float* __restrict__ w_f32,
    void*        __restrict__ out_ptr,
    int H, float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x = x_f32 + (size_t)m * H;

    float ss = 0.0f;
    for (int i = tid * 4; i < H; i += blockDim.x * 4) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(x + i));
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float s_red[32];
    const float inv_rms = rsqrtf(muse_block_sum(ss, s_red) / (float)H + eps);

    for (int i = tid * 4; i < H; i += blockDim.x * 4) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x + i));
        float4 ov = make_float4(xv.x * inv_rms, xv.y * inv_rms, xv.z * inv_rms, xv.w * inv_rms);
        if (w_f32 != nullptr) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(w_f32 + i));
            ov.x *= wv.x; ov.y *= wv.y; ov.z *= wv.z; ov.w *= wv.w;
        }
        if constexpr (OUT_F16) {
            half* y16 = reinterpret_cast<half*>(out_ptr) + (size_t)m * H;
            const half2 h0 = __floats2half2_rn(ov.x, ov.y);
            const half2 h1 = __floats2half2_rn(ov.z, ov.w);
            *reinterpret_cast<uint2*>(y16 + i) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        } else {
            float* y32 = reinterpret_cast<float*>(out_ptr) + (size_t)m * H;
            if constexpr (RES_ADD) {
                const float4 rv = *reinterpret_cast<const float4*>(y32 + i);
                ov.x += rv.x; ov.y += rv.y; ov.z += rv.z; ov.w += rv.w;
            }
            *reinterpret_cast<float4*>(y32 + i) = ov;
        }
    }
}

template <int OUT_F16>
__global__ void k_muse_swiglu_split(
    const float* __restrict__ gate_up,
    void*        __restrict__ out_ptr,
    int M, int I)
{
    const int i4 = I >> 2;
    const size_t total4 = (size_t)M * i4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int m = (int)(idx / i4);
    const int c4 = (int)(idx - (size_t)m * i4);
    const float* row = gate_up + (size_t)m * (2 * I);
    const float4 g = __ldg(reinterpret_cast<const float4*>(row) + c4);
    const float4 u = __ldg(reinterpret_cast<const float4*>(row + I) + c4);
    const float r0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
    const float r1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
    const float r2 = (g.z / (1.0f + __expf(-g.z))) * u.z;
    const float r3 = (g.w / (1.0f + __expf(-g.w))) * u.w;
    if constexpr (OUT_F16) {
        const half2 h0 = __floats2half2_rn(r0, r1);
        const half2 h1 = __floats2half2_rn(r2, r3);
        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(out_ptr) + idx * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + idx * 4) = make_float4(r0, r1, r2, r3);
    }
}

__global__ void k_muse_qkvg_prep_and_kv_write(
    const float*   __restrict__ qkvg,
    float*         __restrict__ q_out,
    half*          __restrict__ k_cache,
    half*          __restrict__ v_cache,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int kv_capacity, int is_swa, int apply_rope, float rope_theta,
    float rms_eps, float qk_scale, int pos_start, const int32_t* __restrict__ d_pos_meta)
{
    const int total_h = n_heads + n_kv_heads * 2;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= M * total_h) return;

    const int m = warp_global / total_h;
    const int h_idx = warp_global - m * total_h;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int qkvg_stride = q_dim + 2 * kv_dim + q_dim;
    const int p0 = (d_pos_meta != nullptr) ? d_pos_meta[0] : pos_start;
    const int pos = p0 + m;
    const int kv_slot = is_swa ? (pos % kv_capacity) : pos;
    const int half_d = head_dim >> 1;
    const float* row = qkvg + (size_t)m * qkvg_stride;

    if (h_idx >= n_heads + n_kv_heads) {
        const int vh = h_idx - n_heads - n_kv_heads;
        const float* src = row + q_dim + kv_dim + vh * head_dim;
        half* dst = v_cache + (size_t)kv_slot * kv_dim + vh * head_dim;
        for (int d = lane; d < head_dim; d += 32) dst[d] = __float2half_rn(__ldg(src + d));
        return;
    }

    const bool is_q = (h_idx < n_heads);
    const int kh = is_q ? h_idx : (h_idx - n_heads);
    const float* src = is_q ? (row + kh * head_dim) : (row + q_dim + kh * head_dim);

    float x0[2], x1[2];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = lane + p * 32;
        if (d < half_d) {
            x0[p] = __ldg(src + d);
            x1[p] = __ldg(src + d + half_d);
            ss += x0[p] * x0[p] + x1[p] * x1[p];
        } else {
            x0[p] = 0.0f; x1[p] = 0.0f;
        }
    }
    const float inv_rms = rsqrtf(muse_warp_sum(ss) / (float)head_dim + rms_eps) * (is_q ? qk_scale : 1.0f);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = lane + p * 32;
        if (d < half_d) {
            float a = x0[p] * inv_rms;
            float b = x1[p] * inv_rms;
            if (apply_rope) {
                const float inv_freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
                float s, c;
                __sincosf((float)pos * inv_freq, &s, &c);
                const float na = a * c - b * s;
                const float nb = b * c + a * s;
                a = na; b = nb;
            }
            if (is_q) {
                float* dst = q_out + (size_t)m * q_dim + kh * head_dim;
                dst[d] = a; dst[d + half_d] = b;
            } else {
                half* dst = k_cache + (size_t)kv_slot * kv_dim + kh * head_dim;
                dst[d] = __float2half_rn(a); dst[d + half_d] = __float2half_rn(b);
            }
        }
    }
}

template <int OUT_F16>
__global__ void k_muse_attn_gate_mul(
    const float* __restrict__ attn_in,
    const float* __restrict__ qkvg,
    void*        __restrict__ out_ptr,
    int M, int q_dim, int kv_dim)
{
    const int q4 = q_dim >> 2;
    const size_t total4 = (size_t)M * q4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int m = (int)(idx / q4);
    const int c4 = (int)(idx - (size_t)m * q4);
    const int qkvg_stride = q_dim + 2 * kv_dim + q_dim;
    const float4 g = __ldg(reinterpret_cast<const float4*>(qkvg + (size_t)m * qkvg_stride + q_dim + 2 * kv_dim) + c4);
    const float4 a = __ldg(reinterpret_cast<const float4*>(attn_in + idx * 4));
    const float r0 = a.x / (1.0f + __expf(-g.x));
    const float r1 = a.y / (1.0f + __expf(-g.y));
    const float r2 = a.z / (1.0f + __expf(-g.z));
    const float r3 = a.w / (1.0f + __expf(-g.w));
    if constexpr (OUT_F16) {
        const half2 h0 = __floats2half2_rn(r0, r1);
        const half2 h1 = __floats2half2_rn(r2, r3);
        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(out_ptr) + idx * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + idx * 4) = make_float4(r0, r1, r2, r3);
    }
}

__global__ void k_muse_logit_softcap_f32(
    float*   __restrict__ logits,
    int32_t* __restrict__ d_argmax,
    int vocab_size, float output_mult, float softcap)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = logits + (size_t)m * vocab_size;
    const float inv_cap = (softcap > 0.0f) ? (output_mult / softcap) : output_mult;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * output_mult);
        row[i] = v;
        if (v > best_v) { best_v = v; best_i = i; }
    }

    if (d_argmax != nullptr) {
        __shared__ float s_v[256];
        __shared__ int32_t s_i[256];
        s_v[tid] = best_v; s_i[tid] = best_i;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s && (s_v[tid + s] > s_v[tid] || (s_v[tid + s] == s_v[tid] && s_i[tid + s] < s_i[tid]))) {
                s_v[tid] = s_v[tid + s]; s_i[tid] = s_i[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) d_argmax[m] = s_i[0];
    }
}

__global__ void k_muse_capture_hidden_f32(
    const float* __restrict__ h_f32,
    float*       __restrict__ d_cap,
    int M, int H, int cap_idx, int num_caps)
{
    const size_t total = (size_t)M * H;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = (int)(idx / H);
    const int c = (int)(idx - (size_t)m * H);
    d_cap[(size_t)m * (num_caps * H) + (size_t)cap_idx * H + c] = h_f32[idx];
}

// --- C ABI wrappers ---
extern "C" void orlm_muse_embed_q4_g256(
    orlm_cuda_ctx_t* ctx, const uint8_t* W_packed, const void* W_so_f16x2,
    const int32_t* d_token_ids, float* out_f32, int M, int H, int vocab_size, int apply_norm, float rms_eps)
{
    if (M <= 0) return;
    k_muse_embed_q4_g256<<<M, 256, 0, ctx->compute_stream>>>(
        W_packed, reinterpret_cast<const half2*>(W_so_f16x2), d_token_ids, out_f32, H, vocab_size, apply_norm, rms_eps);
}

extern "C" void orlm_muse_rmsnorm_f32(
    orlm_cuda_ctx_t* ctx, const float* x_f32, const float* weight_f32, float* out_f32, int M, int H, float eps)
{
    if (M <= 0) return;
    k_muse_rmsnorm<0, 0><<<M, 256, 0, ctx->compute_stream>>>(x_f32, weight_f32, out_f32, H, eps);
}

extern "C" void orlm_muse_rmsnorm_to_f16(
    orlm_cuda_ctx_t* ctx, const float* x_f32, const float* weight_f32, void* out_f16, int M, int H, float eps)
{
    if (M <= 0) return;
    k_muse_rmsnorm<1, 0><<<M, 256, 0, ctx->compute_stream>>>(x_f32, weight_f32, out_f16, H, eps);
}

extern "C" void orlm_muse_post_norm_res_add_f32(
    orlm_cuda_ctx_t* ctx, const float* x_f32, const float* weight_f32, float* residual_f32, int M, int H, float eps)
{
    if (M <= 0) return;
    k_muse_rmsnorm<0, 1><<<M, 256, 0, ctx->compute_stream>>>(x_f32, weight_f32, residual_f32, H, eps);
}

extern "C" void orlm_muse_swiglu_split_f32(
    orlm_cuda_ctx_t* ctx, const float* gate_up_f32, float* out_f32, int M, int I)
{
    const size_t total4 = (size_t)M * (size_t)(I >> 2);
    if (total4 == 0) return;
    k_muse_swiglu_split<0><<<(int)((total4 + 255) / 256), 256, 0, ctx->compute_stream>>>(gate_up_f32, out_f32, M, I);
}

extern "C" void orlm_muse_swiglu_split_to_f16(
    orlm_cuda_ctx_t* ctx, const float* gate_up_f32, void* out_f16, int M, int I)
{
    const size_t total4 = (size_t)M * (size_t)(I >> 2);
    if (total4 == 0) return;
    k_muse_swiglu_split<1><<<(int)((total4 + 255) / 256), 256, 0, ctx->compute_stream>>>(gate_up_f32, out_f16, M, I);
}

extern "C" void orlm_muse_qkvg_prep_and_kv_write(
    orlm_cuda_ctx_t* ctx, const float* qkvg_f32, float* q_out_f32, void* k_cache_f16, void* v_cache_f16,
    int M, int n_heads, int n_kv_heads, int head_dim, int kv_capacity, int is_swa,
    int apply_rope, float rope_theta, float rms_eps, float qk_scale, int pos_start, const int32_t* d_pos_meta)
{
    if (M <= 0) return;
    const int n_warps = M * (n_heads + 2 * n_kv_heads);
    const int blocks = (n_warps + 3) / 4;
    k_muse_qkvg_prep_and_kv_write<<<blocks, 128, 0, ctx->compute_stream>>>(
        qkvg_f32, q_out_f32, reinterpret_cast<half*>(k_cache_f16), reinterpret_cast<half*>(v_cache_f16),
        M, n_heads, n_kv_heads, head_dim, kv_capacity, is_swa, apply_rope, rope_theta, rms_eps, qk_scale,
        pos_start, d_pos_meta);
}

extern "C" void orlm_muse_attn_gate_mul_f32(
    orlm_cuda_ctx_t* ctx, float* attn_out_f32, const float* qkvg_f32, int M, int q_dim, int kv_dim)
{
    const size_t total4 = (size_t)M * (size_t)(q_dim >> 2);
    if (total4 == 0) return;
    k_muse_attn_gate_mul<0><<<(int)((total4 + 255) / 256), 256, 0, ctx->compute_stream>>>(
        attn_out_f32, qkvg_f32, attn_out_f32, M, q_dim, kv_dim);
}

extern "C" void orlm_muse_attn_gate_mul_to_f16(
    orlm_cuda_ctx_t* ctx, const float* attn_out_f32, const float* qkvg_f32, void* out_f16, int M, int q_dim, int kv_dim)
{
    const size_t total4 = (size_t)M * (size_t)(q_dim >> 2);
    if (total4 == 0) return;
    k_muse_attn_gate_mul<1><<<(int)((total4 + 255) / 256), 256, 0, ctx->compute_stream>>>(
        attn_out_f32, qkvg_f32, out_f16, M, q_dim, kv_dim);
}

extern "C" void orlm_muse_logit_softcap_f32(
    orlm_cuda_ctx_t* ctx, float* logits_f32, int32_t* d_argmax_out, int M, int vocab_size, float output_mult, float softcap)
{
    if (M <= 0) return;
    k_muse_logit_softcap_f32<<<M, 256, 0, ctx->compute_stream>>>(logits_f32, d_argmax_out, vocab_size, output_mult, softcap);
}

extern "C" void orlm_muse_capture_hidden_f32(
    orlm_cuda_ctx_t* ctx, const float* h_f32, float* d_capture_f32, int M, int H, int cap_idx, int num_caps)
{
    const size_t total = (size_t)M * H;
    if (total == 0) return;
    k_muse_capture_hidden_f32<<<(int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(
        h_f32, d_capture_f32, M, H, cap_idx, num_caps);
}
