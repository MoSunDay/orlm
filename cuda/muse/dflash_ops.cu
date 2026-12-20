#include "muse/q4_g256_common.cuh"
#include "orlm_cuda_internal.cuh"
#include "orlm_muse_cuda.h"
#include <cublas_v2.h>
#include <float.h>
#include <math.h>

// ============================================================================
// DFlash-2 MTP Drafter Ops:
//   - Grouped 2-tap dynamic depthwise convolution (side=0 input, side=1 output)
//   - Context KV injection (k_norm + RoPE -> SWA-2048 ring buffer)
//   - Block QKV prep (q_norm/k_norm + RoPE -> q_out, blk_k, blk_v)
//   - Non-causal GQA-4 shared block attention with hardware exp2f
// ============================================================================

__global__ void k_dflash_grouped_conv_f32(
    const float* __restrict__ x_f32,     // [B, H]
    const float* __restrict__ delta_f32, // [B, 2, taps, n_groups]
    const float* __restrict__ base_f32,  // [2, taps, H]
    float*       __restrict__ out_f32,   // [B, H]
    int B, int H, int taps, int group_size, int side)
{
    const size_t total = (size_t)B * H;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = (int)(idx / H);
    const int c = (int)(idx - (size_t)b * H);
    const int n_groups = H / group_size;
    const int g = c / group_size;

    const int delta_base = (b * 2 + side) * taps * n_groups + g;
    const int base_off = side * taps * H + c;

    float acc = 0.0f;
    for (int tap = 0; tap < taps; ++tap) {
        if (b >= tap) {
            const float coeff = __ldg(base_f32 + base_off + tap * H) +
                                __ldg(delta_f32 + delta_base + tap * n_groups);
            acc = fmaf(coeff, __ldg(x_f32 + (size_t)(b - tap) * H + c), acc);
        }
    }
    out_f32[idx] = acc;
}

__global__ void k_dflash_inject_kv_write(
    const float*   __restrict__ kv_f32,
    const float*   __restrict__ k_norm_w,
    half*          __restrict__ k_cache,
    half*          __restrict__ v_cache,
    int M, int n_kv_heads, int head_dim, int swa_capacity,
    float rope_theta, float rms_eps, int pos_start, const int32_t* __restrict__ d_pos_meta)
{
    const int total_h = 2 * n_kv_heads;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_g >= M * total_h) return;

    const int m = warp_g / total_h;
    const int h_idx = warp_g - m * total_h;
    const int kv_dim = n_kv_heads * head_dim;
    const int p0 = (d_pos_meta != nullptr) ? d_pos_meta[0] : pos_start;
    const int pos = p0 + m;
    const int slot = pos % swa_capacity;
    const float* row = kv_f32 + (size_t)m * (2 * kv_dim);

    if (h_idx >= n_kv_heads) {
        const int vh = h_idx - n_kv_heads;
        const float* src = row + kv_dim + vh * head_dim;
        half* dst = v_cache + (size_t)slot * kv_dim + vh * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            dst[d] = __float2half_rn(__ldg(src + d));
        }
        return;
    }

    const int kh = h_idx;
    const int half_d = head_dim >> 1;
    const float* src = row + kh * head_dim;
    half* dst = k_cache + (size_t)slot * kv_dim + kh * head_dim;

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
    const float inv_rms = rsqrtf(muse_warp_sum(ss) / (float)head_dim + rms_eps);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = lane + p * 32;
        if (d < half_d) {
            const float a = x0[p] * inv_rms * __ldg(k_norm_w + d);
            const float b = x1[p] * inv_rms * __ldg(k_norm_w + d + half_d);
            const float inv_freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
            float s, c;
            __sincosf((float)pos * inv_freq, &s, &c);
            dst[d] = __float2half_rn(a * c - b * s);
            dst[d + half_d] = __float2half_rn(b * c + a * s);
        }
    }
}

__global__ void k_dflash_block_qkv_prep(
    const float*   __restrict__ qkv_f32,
    const float*   __restrict__ q_norm_w,
    const float*   __restrict__ k_norm_w,
    float*         __restrict__ q_out_f32,
    half*          __restrict__ blk_k_f16,
    half*          __restrict__ blk_v_f16,
    int B, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float rms_eps, int pos_start, const int32_t* __restrict__ d_pos_meta)
{
    const int total_h = n_heads + 2 * n_kv_heads;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_g >= B * total_h) return;

    const int b = warp_g / total_h;
    const int h_idx = warp_g - b * total_h;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    const int p0 = (d_pos_meta != nullptr) ? d_pos_meta[0] : pos_start;
    const int pos = p0 + b;
    const float* row = qkv_f32 + (size_t)b * stride;

    if (h_idx >= n_heads + n_kv_heads) {
        const int vh = h_idx - n_heads - n_kv_heads;
        const float* src = row + q_dim + kv_dim + vh * head_dim;
        half* dst = blk_v_f16 + (size_t)b * kv_dim + vh * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            dst[d] = __float2half_rn(__ldg(src + d));
        }
        return;
    }

    const bool is_q = (h_idx < n_heads);
    const int kh = is_q ? h_idx : (h_idx - n_heads);
    const float* src = is_q ? (row + kh * head_dim) : (row + q_dim + kh * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;
    const int half_d = head_dim >> 1;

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
    const float inv_rms = rsqrtf(muse_warp_sum(ss) / (float)head_dim + rms_eps);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = lane + p * 32;
        if (d < half_d) {
            const float a = x0[p] * inv_rms * __ldg(nw + d);
            const float b_val = x1[p] * inv_rms * __ldg(nw + d + half_d);
            const float inv_freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
            float s, c;
            __sincosf((float)pos * inv_freq, &s, &c);
            const float na = a * c - b_val * s;
            const float nb = b_val * c + a * s;
            if (is_q) {
                float* dst = q_out_f32 + (size_t)b * q_dim + kh * head_dim;
                dst[d] = na;
                dst[d + half_d] = nb;
            } else {
                half* dst = blk_k_f16 + (size_t)b * kv_dim + kh * head_dim;
                dst[d] = __float2half_rn(na);
                dst[d + half_d] = __float2half_rn(nb);
            }
        }
    }
}

// Non-causal GQA-shared block attention over [committed SWA-2048 ctx KV ++ ALL B block KV]
template <int QH>
__global__ void __launch_bounds__(128) k_dflash_block_attn_hd128(
    const float*   __restrict__ q_f32,     // [B, n_heads * 128]
    const half*    __restrict__ ctx_k_f16, // [swa_cap, n_kv_heads * 128]
    const half*    __restrict__ ctx_v_f16, // [swa_cap, n_kv_heads * 128]
    const half*    __restrict__ blk_k_f16, // [B, n_kv_heads * 128]
    const half*    __restrict__ blk_v_f16, // [B, n_kv_heads * 128]
    float*         __restrict__ out_f32,   // [B, n_heads * 128]
    int B, int n_heads, int n_kv_heads, int swa_capacity,
    int ctx_pos_end, const int32_t* __restrict__ d_pos_meta)
{
    const int h_groups = n_heads / QH;
    const int bid = blockIdx.x;
    const int b = bid / h_groups;
    const int hg = bid - b * h_groups;
    if (b >= B) return;

    const int h0 = hg * QH;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = h0 / (n_heads / n_kv_heads);
    const int kv_dim = n_kv_heads * 128;
    const int q_dim = n_heads * 128;
    const int ctx_end = (d_pos_meta != nullptr) ? d_pos_meta[0] : ctx_pos_end;
    const int pos_q = ctx_end + b;
    const int start_t = (pos_q + 1 > 2048) ? (pos_q + 1 - 2048) : 0;
    const int n_ctx = (ctx_end > start_t) ? (ctx_end - start_t) : 0;
    const int total_kv = n_ctx + B;
    const int cap_mask = ((swa_capacity & (swa_capacity - 1)) == 0) ? (swa_capacity - 1) : -1;

    const float scale_log2 = 0.12751743515133088f;
    float q0[QH], q1[QH], q2[QH], q3[QH];
    float max_s[QH], sum_e[QH];
    float o0[QH], o1[QH], o2[QH], o3[QH];
#pragma unroll
    for (int qh = 0; qh < QH; ++qh) {
        const float4 qv = __ldg(reinterpret_cast<const float4*>(q_f32 + (size_t)b * q_dim + (h0 + qh) * 128) + lane);
        q0[qh] = qv.x * scale_log2; q1[qh] = qv.y * scale_log2;
        q2[qh] = qv.z * scale_log2; q3[qh] = qv.w * scale_log2;
        max_s[qh] = -FLT_MAX; sum_e[qh] = 0.0f;
        o0[qh] = 0.0f; o1[qh] = 0.0f; o2[qh] = 0.0f; o3[qh] = 0.0f;
    }

    for (int idx = warp; idx < total_kv; idx += 4) {
        const half* kp;
        const half* vp;
        if (idx < n_ctx) {
            const int t = start_t + idx;
            const int slot = (cap_mask >= 0) ? (t & cap_mask) : (t % swa_capacity);
            const size_t base = (size_t)slot * kv_dim + kh * 128;
            kp = ctx_k_f16 + base;
            vp = ctx_v_f16 + base;
        } else {
            const int j = idx - n_ctx;
            const size_t base = (size_t)j * kv_dim + kh * 128;
            kp = blk_k_f16 + base;
            vp = blk_v_f16 + base;
        }
        const uint2 k_u2 = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
        const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k_u2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k_u2.y));
        const uint2 v_u2 = __ldg(reinterpret_cast<const uint2*>(vp) + lane);
        const float2 vf0 = __half22float2(*reinterpret_cast<const half2*>(&v_u2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const half2*>(&v_u2.y));

#pragma unroll
        for (int qh = 0; qh < QH; ++qh) {
            float dot = q0[qh] * kf0.x + q1[qh] * kf0.y + q2[qh] * kf1.x + q3[qh] * kf1.y;
            dot = muse_warp_sum(dot);
            if (dot > max_s[qh]) {
                const float alpha = (sum_e[qh] > 0.0f) ? exp2f(max_s[qh] - dot) : 0.0f;
                o0[qh] = fmaf(o0[qh], alpha, vf0.x);
                o1[qh] = fmaf(o1[qh], alpha, vf0.y);
                o2[qh] = fmaf(o2[qh], alpha, vf1.x);
                o3[qh] = fmaf(o3[qh], alpha, vf1.y);
                sum_e[qh] = fmaf(sum_e[qh], alpha, 1.0f);
                max_s[qh] = dot;
            } else {
                const float beta = exp2f(dot - max_s[qh]);
                o0[qh] = fmaf(vf0.x, beta, o0[qh]);
                o1[qh] = fmaf(vf0.y, beta, o1[qh]);
                o2[qh] = fmaf(vf1.x, beta, o2[qh]);
                o3[qh] = fmaf(vf1.y, beta, o3[qh]);
                sum_e[qh] += beta;
            }
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_o[4][128];
#pragma unroll
    for (int qh = 0; qh < QH; ++qh) {
        if (lane == 0) { s_max[warp] = max_s[qh]; s_sum[warp] = sum_e[qh]; }
        s_o[warp][lane * 4 + 0] = o0[qh];
        s_o[warp][lane * 4 + 1] = o1[qh];
        s_o[warp][lane * 4 + 2] = o2[qh];
        s_o[warp][lane * 4 + 3] = o3[qh];
        __syncthreads();

        if (warp == 0) {
            float g_max = -FLT_MAX;
#pragma unroll
            for (int w = 0; w < 4; ++w) if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
            float g_sum = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_sum[w] > 0.0f) {
                    const float fac = exp2f(s_max[w] - g_max);
                    g_sum += s_sum[w] * fac;
                    r0 = fmaf(s_o[w][lane * 4 + 0], fac, r0);
                    r1 = fmaf(s_o[w][lane * 4 + 1], fac, r1);
                    r2 = fmaf(s_o[w][lane * 4 + 2], fac, r2);
                    r3 = fmaf(s_o[w][lane * 4 + 3], fac, r3);
                }
            }
            const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            *reinterpret_cast<float4*>(out_f32 + (size_t)b * q_dim + (h0 + qh) * 128 + lane * 4) =
                make_float4(r0 * inv, r1 * inv, r2 * inv, r3 * inv);
        }
        if (qh + 1 < QH) __syncthreads();
    }
}

extern "C" void orlm_dflash_grouped_conv_f32(
    orlm_cuda_ctx_t* ctx, const float* x_f32, const float* delta_f32, const float* base_f32,
    float* out_f32, int B, int H, int taps, int group_size, int side)
{
    const size_t total = (size_t)B * H;
    if (total == 0) return;
    k_dflash_grouped_conv_f32<<<(int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(
        x_f32, delta_f32, base_f32, out_f32, B, H, taps, group_size, side);
}

extern "C" void orlm_dflash_inject_kv_write(
    orlm_cuda_ctx_t* ctx, const float* kv_f32, const float* k_norm_w_f32,
    void* k_cache_f16, void* v_cache_f16, int M, int n_kv_heads, int head_dim,
    int swa_capacity, float rope_theta, float rms_eps, int pos_start, const int32_t* d_pos_meta)
{
    if (M <= 0) return;
    const int n_warps = M * 2 * n_kv_heads;
    const int blocks = (n_warps + 3) / 4;
    k_dflash_inject_kv_write<<<blocks, 128, 0, ctx->compute_stream>>>(
        kv_f32, k_norm_w_f32, reinterpret_cast<half*>(k_cache_f16), reinterpret_cast<half*>(v_cache_f16),
        M, n_kv_heads, head_dim, swa_capacity, rope_theta, rms_eps, pos_start, d_pos_meta);
}

extern "C" void orlm_dflash_block_qkv_prep(
    orlm_cuda_ctx_t* ctx, const float* qkv_f32, const float* q_norm_w_f32, const float* k_norm_w_f32,
    float* q_out_f32, void* blk_k_f16, void* blk_v_f16,
    int B, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float rms_eps, int pos_start, const int32_t* d_pos_meta)
{
    if (B <= 0) return;
    const int n_warps = B * (n_heads + 2 * n_kv_heads);
    const int blocks = (n_warps + 3) / 4;
    k_dflash_block_qkv_prep<<<blocks, 128, 0, ctx->compute_stream>>>(
        qkv_f32, q_norm_w_f32, k_norm_w_f32, q_out_f32,
        reinterpret_cast<half*>(blk_k_f16), reinterpret_cast<half*>(blk_v_f16),
        B, n_heads, n_kv_heads, head_dim, rope_theta, rms_eps, pos_start, d_pos_meta);
}

extern "C" void orlm_dflash_block_attn_f32(
    orlm_cuda_ctx_t* ctx, const float* q_f32,
    const void* ctx_k_cache_f16, const void* ctx_v_cache_f16,
    const void* blk_k_f16, const void* blk_v_f16,
    float* out_f32, int B, int n_heads, int n_kv_heads, int head_dim,
    int swa_capacity, int ctx_pos_end, const int32_t* d_pos_meta)
{
    if (B <= 0 || head_dim != 128) return;
    const int gqa_ratio = n_heads / n_kv_heads;
    if (B >= 4 && (gqa_ratio % 2 == 0)) {
        k_dflash_block_attn_hd128<2><<<B * (n_heads / 2), 128, 0, ctx->compute_stream>>>(
            q_f32,
            reinterpret_cast<const half*>(ctx_k_cache_f16),
            reinterpret_cast<const half*>(ctx_v_cache_f16),
            reinterpret_cast<const half*>(blk_k_f16),
            reinterpret_cast<const half*>(blk_v_f16),
            out_f32, B, n_heads, n_kv_heads, swa_capacity, ctx_pos_end, d_pos_meta);
    } else {
        k_dflash_block_attn_hd128<1><<<B * n_heads, 128, 0, ctx->compute_stream>>>(
            q_f32,
            reinterpret_cast<const half*>(ctx_k_cache_f16),
            reinterpret_cast<const half*>(ctx_v_cache_f16),
            reinterpret_cast<const half*>(blk_k_f16),
            reinterpret_cast<const half*>(blk_v_f16),
            out_f32, B, n_heads, n_kv_heads, swa_capacity, ctx_pos_end, d_pos_meta);
    }
}
