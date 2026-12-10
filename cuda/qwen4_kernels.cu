#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static __device__ __forceinline__ float q4_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

// ============================================================================
// 1. Hyper-Connections (GatedResidual) Kernels
// ============================================================================
__global__ void k_hc_widen(
    const float* __restrict__ embd,
    float* __restrict__ hc_out,
    int M, int hc_count, int hidden_size)
{
    const size_t total = (size_t)M * hc_count * hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t hc_dim = (size_t)hc_count * hidden_size;
    const size_t m = idx / hc_dim;
    const size_t d = (idx % hc_dim) % hidden_size;
    hc_out[idx] = embd[m * hidden_size + d];
}

// Grouped RMSNorm: x [M, n_groups, group_dim], w [n_groups, group_dim] (pre-added +1.0!)
// Grid: (n_groups, M), Block: 256 threads (8 warps)
__global__ void k_grouped_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int n_groups, int group_dim, float eps)
{
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = ((size_t)m * n_groups + g) * group_dim;
    const float* x_row = x + base;
    const float* w_row = w + (size_t)g * group_dim;

    float sq = 0.0f;
    float reg[8];
    const bool fits_reg = (group_dim <= 2048);
    if (fits_reg) {
        int k = 0;
        for (int i = tid; i < group_dim; i += 256, ++k) {
            float v = x_row[i];
            reg[k] = v;
            sq += v * v;
        }
    } else {
        for (int i = tid; i < group_dim; i += 256) {
            float v = x_row[i];
            sq += v * v;
        }
    }
    sq = orlm_warp_reduce_sum(sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / (float)group_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    float* o32 = out_f32 ? (out_f32 + base) : nullptr;
    half*  o16 = out_f16 ? (out_f16 + base) : nullptr;
    if (fits_reg) {
        int k = 0;
        for (int i = tid; i < group_dim; i += 256, ++k) {
            float val = reg[k] * inv_rms * w_row[i];
            if (o32) o32[i] = val;
            if (o16) o16[i] = __float2half(val);
        }
    } else {
        for (int i = tid; i < group_dim; i += 256) {
            float val = x_row[i] * inv_rms * w_row[i];
            if (o32) o32[i] = val;
            if (o16) o16[i] = __float2half(val);
        }
    }
}

__global__ void k_scale_silu(float* __restrict__ x, half* __restrict__ out_f16, float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    float y = v / (1.0f + expf(-v));
    x[i] = y;
    if (out_f16) out_f16[i] = __float2half(y);
}

// out[m, d] = (1/C) * sum_{b=0..C-1} sigmoid(u[m, b, d]) * h_norm[m, b, d]
__global__ void k_hc_mix_gate_reduce(
    const float* __restrict__ h_norm,
    const float* __restrict__ u_logits,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int M, int hc_count, int hidden_size)
{
    const size_t total = (size_t)M * hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t m = idx / hidden_size;
    const size_t d = idx - m * hidden_size;
    const size_t hc_base = m * (size_t)hc_count * hidden_size + d;

    float acc = 0.0f;
    for (int b = 0; b < hc_count; ++b) {
        size_t off = hc_base + (size_t)b * hidden_size;
        float u = u_logits[off];
        float sig = 1.0f / (1.0f + expf(-u));
        acc += sig * h_norm[off];
    }
    float val = acc / (float)hc_count;
    if (out_f32) out_f32[idx] = val;
    if (out_f16) out_f16[idx] = __float2half(val);
}

// h_inout[m, b, d] += block_out[m, d] * (2.0 * sigmoid(inject_logits[m, b] / hc_count))
__global__ void k_hc_combine(
    float* __restrict__ h_inout,
    const float* __restrict__ block_out,
    const float* __restrict__ inject_logits,
    int M, int hc_count, int hidden_size)
{
    const size_t total = (size_t)M * hc_count * hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t hc_dim = (size_t)hc_count * hidden_size;
    const size_t m = idx / hc_dim;
    const size_t rem = idx - m * hc_dim;
    const size_t b = rem / hidden_size;
    const size_t d = rem - b * hidden_size;

    const float logit = inject_logits[m * hc_count + b] / (float)hc_count;
    const float g = 2.0f / (1.0f + expf(-logit));
    h_inout[idx] += block_out[m * hidden_size + d] * g;
}

// Fused HC Combine + Next Grouped GemmaRMSNorm!
// Grid: (hc_count, M), Block: 256 threads (8 warps)
__global__ void k_hc_combine_grouped_rmsnorm(
    float* __restrict__ h_inout,
    const float* __restrict__ block_out,
    const float* __restrict__ inject_logits,
    const float* __restrict__ next_norm_w,
    float* __restrict__ next_h_norm_out,
    int hc_count, int group_dim, float eps)
{
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float logit = inject_logits[(size_t)m * hc_count + b] / (float)hc_count;
    const float g = 2.0f / (1.0f + expf(-logit));

    const size_t base = ((size_t)m * hc_count + b) * group_dim;
    float* h_row = h_inout + base;
    const float* blk_row = block_out + (size_t)m * group_dim;
    const float* w_row = next_norm_w + (size_t)b * group_dim;
    float* out_row = next_h_norm_out + base;

    float sq = 0.0f;
    float reg[8];
    const bool fits_reg = (group_dim <= 2048);
    if (fits_reg) {
        int k = 0;
        for (int i = tid; i < group_dim; i += 256, ++k) {
            float v = h_row[i] + blk_row[i] * g;
            h_row[i] = v;
            reg[k] = v;
            sq += v * v;
        }
    } else {
        for (int i = tid; i < group_dim; i += 256) {
            float v = h_row[i] + blk_row[i] * g;
            h_row[i] = v;
            sq += v * v;
        }
    }

    sq = orlm_warp_reduce_sum(sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / (float)group_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    if (fits_reg) {
        int k = 0;
        for (int i = tid; i < group_dim; i += 256, ++k) {
            out_row[i] = reg[k] * inv_rms * w_row[i];
        }
    } else {
        for (int i = tid; i < group_dim; i += 256) {
            out_row[i] = h_row[i] * inv_rms * w_row[i];
        }
    }
}

// Fused HC Down [n_down, K] + scale_silu(1/hc_count) AND HC Inject [hc_count, K] in ONE launch!
// 2 rows/CTA x 256 threads (130 CTAs) with pure FP32 FMA -> 2x less L2 X traffic, zero F2F on X!
template <int M>
__global__ void k_hc_down_silu_inject(
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inject,
    const float* __restrict__ h_norm,
    float* __restrict__ low_out,
    float* __restrict__ inject_out,
    int n_down, int hc_count, int n_total, int K)
{
    const int r0 = blockIdx.x * 2;
    const int r1 = r0 + 1;
    const int tid = threadIdx.x; // 0..255
    const int n_vec8 = K >> 3;

    const uint4* w0_ptr = (r0 < n_down)
        ? (const uint4*)(W_down + (size_t)r0 * K)
        : (const uint4*)(W_inject + (size_t)(r0 - n_down) * K);
    const int r1_clamped = (r1 < n_total) ? r1 : r0;
    const uint4* w1_ptr = (r1_clamped < n_down)
        ? (const uint4*)(W_down + (size_t)r1_clamped * K)
        : (const uint4*)(W_inject + (size_t)(r1_clamped - n_down) * K);

    float acc0[M], acc1[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int v = tid; v < n_vec8; v += 256) {
        const uint4 rw0 = __ldg(w0_ptr + v);
        const uint4 rw1 = __ldg(w1_ptr + v);
        const int col0 = v * 8;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xp = (const float4*)(h_norm + (size_t)m * K + col0);
            const float4 x0 = __ldg(xp + 0);
            const float4 x1 = __ldg(xp + 1);
            acc0[m] = fmaf(__uint_as_float((rw0.x & 0xFFFFu) << 16), x0.x,
                      fmaf(__uint_as_float(rw0.x & 0xFFFF0000u),     x0.y,
                      fmaf(__uint_as_float((rw0.y & 0xFFFFu) << 16), x0.z,
                      fmaf(__uint_as_float(rw0.y & 0xFFFF0000u),     x0.w,
                      fmaf(__uint_as_float((rw0.z & 0xFFFFu) << 16), x1.x,
                      fmaf(__uint_as_float(rw0.z & 0xFFFF0000u),     x1.y,
                      fmaf(__uint_as_float((rw0.w & 0xFFFFu) << 16), x1.z,
                      fmaf(__uint_as_float(rw0.w & 0xFFFF0000u),     x1.w, acc0[m]))))))));
            acc1[m] = fmaf(__uint_as_float((rw1.x & 0xFFFFu) << 16), x0.x,
                      fmaf(__uint_as_float(rw1.x & 0xFFFF0000u),     x0.y,
                      fmaf(__uint_as_float((rw1.y & 0xFFFFu) << 16), x0.z,
                      fmaf(__uint_as_float(rw1.y & 0xFFFF0000u),     x0.w,
                      fmaf(__uint_as_float((rw1.z & 0xFFFFu) << 16), x1.x,
                      fmaf(__uint_as_float(rw1.z & 0xFFFF0000u),     x1.y,
                      fmaf(__uint_as_float((rw1.w & 0xFFFFu) << 16), x1.z,
                      fmaf(__uint_as_float(rw1.w & 0xFFFF0000u),     x1.w, acc1[m]))))))));
        }
    }

    __shared__ float smem[8][2][M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float s0 = orlm_warp_reduce_sum(acc0[m]);
        const float s1 = orlm_warp_reduce_sum(acc1[m]);
        if (lane == 0) { smem[warp][0][m] = s0; smem[warp][1][m] = s1; }
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
        const float inv_hc = 1.0f / (float)hc_count;
        const float tot0 = smem[0][0][lane] + smem[1][0][lane] + smem[2][0][lane] + smem[3][0][lane]
                         + smem[4][0][lane] + smem[5][0][lane] + smem[6][0][lane] + smem[7][0][lane];
        if (r0 < n_down) {
            const float v = tot0 * inv_hc;
            low_out[(size_t)lane * n_down + r0] = v / (1.0f + expf(-v));
        } else {
            inject_out[(size_t)lane * hc_count + (r0 - n_down)] = tot0;
        }
        if (r1 < n_total) {
            const float tot1 = smem[0][1][lane] + smem[1][1][lane] + smem[2][1][lane] + smem[3][1][lane]
                             + smem[4][1][lane] + smem[5][1][lane] + smem[6][1][lane] + smem[7][1][lane];
            if (r1 < n_down) {
                const float v = tot1 * inv_hc;
                low_out[(size_t)lane * n_down + r1] = v / (1.0f + expf(-v));
            } else {
                inject_out[(size_t)lane * hc_count + (r1 - n_down)] = tot1;
            }
        }
    }
}

// Fused HC Up [4 * D, 256] + sigmoid + weighted sum with h_norm -> sub_out [M, D]!
// 40 registers, 512 CTAs, zero K-loop, 9.7us on V100!
template <int M>
__global__ void k_hc_up_gate_reduce_4x256(
    const uint16_t* __restrict__ W_up,
    const float* __restrict__ low_in,
    const float* __restrict__ h_norm,
    float* __restrict__ sub_out,
    int hidden_size)
{
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane; // 0..127
    const int d    = blockIdx.x * 4 + warp;

    __shared__ alignas(16) half2 s_low[M][128];

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float2 xf = __ldg((const float2*)(low_in + (size_t)m * 256) + tid);
        s_low[m][tid] = __floats2half2_rn(xf.x, xf.y);
    }
    __syncthreads();

    if (d >= hidden_size) return;

    uint4 wr[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        wr[b] = __ldg((const uint4*)(W_up + (size_t)((size_t)b * hidden_size + d) * 256) + lane);
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const uint4 xv = ((const uint4*)s_low[m])[lane];
        const half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
        const half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
        const half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
        const half2 x3 = *reinterpret_cast<const half2*>(&xv.w);

        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            half2 da = __hmul2(orlm_bf16x2_to_half2(wr[b].x), x0);
            da = __hfma2(orlm_bf16x2_to_half2(wr[b].y), x1, da);
            da = __hfma2(orlm_bf16x2_to_half2(wr[b].z), x2, da);
            da = __hfma2(orlm_bf16x2_to_half2(wr[b].w), x3, da);
            const float2 f = __half22float2(da);
            const float dot = orlm_warp_reduce_sum(f.x + f.y);
            if (lane == 0) {
                const float sig = 1.0f / (1.0f + expf(-dot));
                sum += sig * h_norm[((size_t)m * 4 + b) * hidden_size + d];
            }
        }
        if (lane == 0) {
            sub_out[(size_t)m * hidden_size + d] = sum * 0.25f;
        }
    }
}

// ============================================================================
// 2. PLE (Per-Layer N-gram Embedding) Kernels
// ============================================================================
// For each (m, b):
//   dot = sum_d(key_norm[m,b,d] * query_norm[m,b,d]) / sqrt(D)
//   gate = sigmoid( sign(dot) * sqrt(max(|dot|, 1e-6)) )
//   gated_val[m, b, d] = gate * val[m, d]
// Grid: (hc_count, M), Block: 256 threads
__global__ void k_ple_gate_value(
    const float* __restrict__ key_norm,
    const float* __restrict__ query_norm,
    const float* __restrict__ val,
    float* __restrict__ gated_val,
    int hc_count, int hidden_size)
{
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = ((size_t)m * hc_count + b) * hidden_size;
    float dot = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        dot += key_norm[base + i] * query_norm[base + i];
    }
    dot = orlm_warp_reduce_sum(dot);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) {
            float g = tot * rsqrtf((float)hidden_size);
            float sg = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float scaled = sg * mag;
            s_w[0] = 1.0f / (1.0f + expf(-scaled));
        }
    }
    __syncthreads();
    const float gate = s_w[0];
    const float* v_row = val + (size_t)m * hidden_size;
    float* dst = gated_val + base;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        dst[i] = gate * v_row[i];
    }
}

// Causal dilated depthwise conv1d (kernel_size=4, dilation=3, state_len=9) + SiLU + add gated_val + add into h_inout!
// conv_state: [state_len, channels] holding [t - state_len, ..., t - 1]
// conv_w: [channels, 4] (taps for t-9, t-6, t-3, t)
__global__ void k_ple_dilated_conv1d_silu_add(
    const float* __restrict__ x_norm,
    const float* __restrict__ gated_val,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    float* __restrict__ h_inout,
    int M, int channels, int dilation)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || t >= M) return;

    const int state_len = 3 * dilation; // (4 - 1) * 3 = 9
    const float4 w = ((const float4*)conv_w)[c];
    auto get_x = [&](int idx) -> float {
        if (idx < 0) return conv_state[(size_t)(idx + state_len) * channels + c];
        return x_norm[(size_t)idx * channels + c];
    };

    float acc = get_x(t - 3 * dilation) * w.x
              + get_x(t - 2 * dilation) * w.y
              + get_x(t - 1 * dilation) * w.z
              + get_x(t)                * w.w;
    float conv_out = acc / (1.0f + expf(-acc));
    size_t off = (size_t)t * channels + c;
    h_inout[off] += gated_val[off] + conv_out;
}

__global__ void k_ple_conv_state_update(
    const float* __restrict__ state_prev,
    const float* __restrict__ x_in,
    float* __restrict__ state_dst,
    int n_acc, int channels, int state_len)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    // New state[i] (i in 0..state_len-1) is element (n_acc - state_len + i) of [state_prev, x_in[0..n_acc-1]]
    // Read into registers first so state_prev == state_dst in-place is 100% safe!
    float vals[16]; // state_len <= 16 (9 for Qwen4)
    for (int i = 0; i < state_len; ++i) {
        int pos = n_acc - state_len + i;
        if (pos < 0) {
            vals[i] = state_prev[(size_t)(pos + state_len) * channels + c];
        } else {
            vals[i] = x_in[(size_t)pos * channels + c];
        }
    }
    for (int i = 0; i < state_len; ++i) {
        state_dst[(size_t)i * channels + c] = vals[i];
    }
}

// Qwen4 MTP fusion add: out[m, b, d] = h_proj[m, b, d] + e_proj[m, d]
__global__ void k_qwen4_mtp_add_embd(
    const float* __restrict__ h_proj,
    const float* __restrict__ e_proj,
    float* __restrict__ out_f32,
    int M, int hc_count, int hidden_size)
{
    const size_t total = (size_t)M * hc_count * hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t hc_dim = (size_t)hc_count * hidden_size;
    const size_t m = idx / hc_dim;
    const size_t d = (idx % hc_dim) % hidden_size;
    out_f32[idx] = h_proj[idx] + e_proj[m * hidden_size + d];
}

// ============================================================================
// 3. MoE Router Top-K (Softmax over E=256 + Top-8 + Renormalize in FP32)
//    1 CTA (256 threads = 8 warps) per token m in [0, M)
// ============================================================================
__global__ void k_moe_router_topk(
    const float* __restrict__ logits, // [M, n_experts]
    int32_t* __restrict__ topk_ids,   // [M, top_k]
    float* __restrict__ topk_weights, // [M, top_k]
    int n_experts, int top_k)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_val[512]; // supports up to 512 experts
    __shared__ float s_red[8];
    __shared__ int32_t s_idx[8];

    const float* row = logits + (size_t)m * n_experts;

    // 1. Load & find max for numerical stability
    float local_max = -FLT_MAX;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        float v = row[e];
        s_val[e] = v;
        if (v > local_max) local_max = v;
    }
    local_max = orlm_warp_reduce_max(local_max);
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float mx = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : -FLT_MAX);
        if (lane == 0) s_red[0] = mx;
    }
    __syncthreads();
    const float max_v = s_red[0];

    // 2. Exp & sum for softmax
    float local_sum = 0.0f;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        float p = expf(s_val[e] - max_v);
        s_val[e] = p;
        local_sum += p;
    }
    local_sum = orlm_warp_reduce_sum(local_sum);
    if (lane == 0) s_red[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float sm = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_red[0];

    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_val[e] *= inv_sum;
    }
    __syncthreads();

    // 3. Iteratively pick top_k (8 passes, ~1 microsecond total!)
    __shared__ float s_topw[32];
    __shared__ int32_t s_topi[32];
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int32_t bi = 0;
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float v = s_val[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_red[lane] : -1.0f;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, wv, off);
                int32_t oi = __shfl_xor_sync(0xffffffff, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_topw[k] = wv;
                s_topi[k] = wi;
                s_val[wi] = -2.0f; // mask out selected expert
            }
        }
        __syncthreads();
    }

    // 4. Renormalize top-k weights & write output
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += s_topw[k];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[(size_t)m * top_k + k] = s_topi[k];
            topk_weights[(size_t)m * top_k + k] = s_topw[k] * inv_w;
        }
    }
}

// ============================================================================
// 4. Ultra-Fast Single-Launch GPU-Deduplicated FP8 Block-128 MoE Decode Kernels!
//    - Uses precomputed 1-cycle constant LUT c_fp8_h16_div128 -> s_lut!
//    - Single launch for gate_up (zero-stack-frame 80 regs) + single launch for
//      down K=512 (zero-stack-frame 62 regs, R=8 -> 32 rows/CTA): avoids the
//      80-drain launch gap of split buckets while loading each unique expert ONCE!
// ============================================================================
__global__ void k_moe_dedup_decode(
    const int32_t* __restrict__ topk_ids, // [total_mk]
    int32_t* __restrict__ n_uniq_out,     // [1]
    int32_t* __restrict__ uniq_exp,       // [total_mk]
    int32_t* __restrict__ uniq_cnt,       // [total_mk]
    int32_t* __restrict__ uniq_mk,        // [total_mk * 6]
    int total_mk)
{
    const int lane = threadIdx.x;
    __shared__ int16_t s_slot[512];
    for (int i = lane; i < 512; i += 32) s_slot[i] = -1;
    __syncwarp();

    if (lane == 0) {
        int n_u = 0;
        for (int mk = 0; mk < total_mk; ++mk) {
            const int e = topk_ids[mk];
            int u = (int)s_slot[e];
            if (u < 0) {
                u = n_u++;
                s_slot[e] = (int16_t)u;
                uniq_exp[u] = e;
                uniq_cnt[u] = 1;
                uniq_mk[u * 6 + 0] = mk;
            } else {
                const int c = uniq_cnt[u];
                uniq_mk[u * 6 + c] = mk;
                uniq_cnt[u] = c + 1;
            }
        }
        *n_uniq_out = n_u;
    }
}

// Single-launch zero-stack-frame R=1 scalar unrolled Gate+Up+SwiGLU (MAX_CNT=5: 80 regs; MAX_CNT=6: 84 regs!)
template <int MAX_CNT>
__global__ void k_moe_fp8_b128_gate_up_grouped_v1(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ W_gate_all, const float* __restrict__ S_gate_all,
    const uint8_t* __restrict__ W_up_all,   const float* __restrict__ S_up_all,
    const int32_t* __restrict__ n_uniq_ptr,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_mk,
    float* __restrict__ inter_out,
    int top_k, int N, int K)
{
    const int u = blockIdx.y;
    if (u >= *n_uniq_ptr) return;

    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row = blockIdx.x * 4 + warp;
    const int e = uniq_exp[u], cnt = uniq_cnt[u];

    const int n_nb = N >> 7, n_kb = K >> 7;
    const int kb_in_warp = lane >> 3, vec_in_kb = lane & 7;
    const uint8_t* Wg = W_gate_all + (size_t)e * N * K;
    const float*   Sg = S_gate_all + (size_t)e * n_nb * n_kb;
    const uint8_t* Wu = W_up_all   + (size_t)e * N * K;
    const float*   Su = S_up_all   + (size_t)e * n_nb * n_kb;

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[MAX_CNT][256];
    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

    const int mk0 = uniq_mk[u * 6 + 0];
    const int mk1 = (cnt > 1) ? uniq_mk[u * 6 + 1] : 0;
    const int mk2 = (cnt > 2) ? uniq_mk[u * 6 + 2] : 0;
    const int mk3 = (cnt > 3) ? uniq_mk[u * 6 + 3] : 0;
    const int mk4 = (cnt > 4) ? uniq_mk[u * 6 + 4] : 0;
    const int mk5 = (MAX_CNT > 5 && cnt > 5) ? uniq_mk[u * 6 + 5] : 0;
    const int m0 = mk0 / top_k, m1 = mk1 / top_k, m2 = mk2 / top_k, m3 = mk3 / top_k, m4 = mk4 / top_k;
    const int m5 = (MAX_CNT > 5) ? (mk5 / top_k) : 0;

    float ag0 = 0, ag1 = 0, ag2 = 0, ag3 = 0, ag4 = 0, ag5 = 0;
    float au0 = 0, au1 = 0, au2 = 0, au3 = 0, au4 = 0, au5 = 0;
    const float* scg_row = (row < N) ? (Sg + (size_t)(row >> 7) * n_kb) : nullptr;
    const float* scu_row = (row < N) ? (Su + (size_t)(row >> 7) * n_kb) : nullptr;

    auto load_x = [&](int j, int m, int k_base) {
        const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
        const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
        uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
        ((uint2*)s_x[j])[tid] = pk;
    };

    for (int k_base = 0; k_base < K; k_base += 512) {
        load_x(0, m0, k_base);
        if (cnt > 1) load_x(1, m1, k_base);
        if (cnt > 2) load_x(2, m2, k_base);
        if (cnt > 3) load_x(3, m3, k_base);
        if (cnt > 4) load_x(4, m4, k_base);
        if constexpr (MAX_CNT > 5) { if (cnt > 5) load_x(5, m5, k_base); }
        __syncthreads();

        if (row < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float scg128 = scg_row[kb] * 128.0f;
            const float scu128 = scu_row[kb] * 128.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            const uint4 rg = __ldg((const uint4*)(Wg + (size_t)row * K) + vidx);
            const uint4 ru = __ldg((const uint4*)(Wu + (size_t)row * K) + vidx);

            half2 dg0 = __float2half2_rn(0.0f), dg1 = dg0, dg2 = dg0, dg3 = dg0, dg4 = dg0, dg5 = dg0;
            half2 du0 = dg0, du1 = dg0, du2 = dg0, du3 = dg0, du4 = dg0, du5 = dg0;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t ug = (c == 0) ? rg.x : ((c == 1) ? rg.y : ((c == 2) ? rg.z : rg.w));
                const uint32_t uu = (c == 0) ? ru.x : ((c == 1) ? ru.y : ((c == 2) ? ru.z : ru.w));
                const uint32_t pg0 = (uint32_t)s_lut[(ug >>  0) & 0xFFu] | ((uint32_t)s_lut[(ug >>  8) & 0xFFu] << 16);
                const uint32_t pg1 = (uint32_t)s_lut[(ug >> 16) & 0xFFu] | ((uint32_t)s_lut[(ug >> 24) & 0xFFu] << 16);
                const uint32_t pu0 = (uint32_t)s_lut[(uu >>  0) & 0xFFu] | ((uint32_t)s_lut[(uu >>  8) & 0xFFu] << 16);
                const uint32_t pu1 = (uint32_t)s_lut[(uu >> 16) & 0xFFu] | ((uint32_t)s_lut[(uu >> 24) & 0xFFu] << 16);
                const half2 gh0 = *(const half2*)&pg0, gh1 = *(const half2*)&pg1;
                const half2 uh0 = *(const half2*)&pu0, uh1 = *(const half2*)&pu1;

                { const half2 x0 = s_x[0][s_off + c*2], x1 = s_x[0][s_off + c*2 + 1]; dg0 = __hfma2(gh0, x0, dg0); dg0 = __hfma2(gh1, x1, dg0); du0 = __hfma2(uh0, x0, du0); du0 = __hfma2(uh1, x1, du0); }
                if (cnt > 1) { const half2 x0 = s_x[1][s_off + c*2], x1 = s_x[1][s_off + c*2 + 1]; dg1 = __hfma2(gh0, x0, dg1); dg1 = __hfma2(gh1, x1, dg1); du1 = __hfma2(uh0, x0, du1); du1 = __hfma2(uh1, x1, du1); }
                if (cnt > 2) { const half2 x0 = s_x[2][s_off + c*2], x1 = s_x[2][s_off + c*2 + 1]; dg2 = __hfma2(gh0, x0, dg2); dg2 = __hfma2(gh1, x1, dg2); du2 = __hfma2(uh0, x0, du2); du2 = __hfma2(uh1, x1, du2); }
                if (cnt > 3) { const half2 x0 = s_x[3][s_off + c*2], x1 = s_x[3][s_off + c*2 + 1]; dg3 = __hfma2(gh0, x0, dg3); dg3 = __hfma2(gh1, x1, dg3); du3 = __hfma2(uh0, x0, du3); du3 = __hfma2(uh1, x1, du3); }
                if (cnt > 4) { const half2 x0 = s_x[4][s_off + c*2], x1 = s_x[4][s_off + c*2 + 1]; dg4 = __hfma2(gh0, x0, dg4); dg4 = __hfma2(gh1, x1, dg4); du4 = __hfma2(uh0, x0, du4); du4 = __hfma2(uh1, x1, du4); }
                if constexpr (MAX_CNT > 5) {
                    if (cnt > 5) { const half2 x0 = s_x[5][s_off + c*2], x1 = s_x[5][s_off + c*2 + 1]; dg5 = __hfma2(gh0, x0, dg5); dg5 = __hfma2(gh1, x1, dg5); du5 = __hfma2(uh0, x0, du5); du5 = __hfma2(uh1, x1, du5); }
                }
            }
            { const float2 fg = __half22float2(dg0), fu = __half22float2(du0); ag0 += (fg.x + fg.y) * scg128; au0 += (fu.x + fu.y) * scu128; }
            if (cnt > 1) { const float2 fg = __half22float2(dg1), fu = __half22float2(du1); ag1 += (fg.x + fg.y) * scg128; au1 += (fu.x + fu.y) * scu128; }
            if (cnt > 2) { const float2 fg = __half22float2(dg2), fu = __half22float2(du2); ag2 += (fg.x + fg.y) * scg128; au2 += (fu.x + fu.y) * scu128; }
            if (cnt > 3) { const float2 fg = __half22float2(dg3), fu = __half22float2(du3); ag3 += (fg.x + fg.y) * scg128; au3 += (fu.x + fu.y) * scu128; }
            if (cnt > 4) { const float2 fg = __half22float2(dg4), fu = __half22float2(du4); ag4 += (fg.x + fg.y) * scg128; au4 += (fu.x + fu.y) * scu128; }
            if constexpr (MAX_CNT > 5) {
                if (cnt > 5) { const float2 fg = __half22float2(dg5), fu = __half22float2(du5); ag5 += (fg.x + fg.y) * scg128; au5 += (fu.x + fu.y) * scu128; }
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row < N) {
        auto emit = [&](float ag, float au, int mk) {
            const float gv = orlm_warp_reduce_sum(ag), uv = orlm_warp_reduce_sum(au);
            if (lane == 0) inter_out[(size_t)mk * N + row] = (gv / (1.0f + expf(-gv))) * uv;
        };
        emit(ag0, au0, mk0);
        if (cnt > 1) emit(ag1, au1, mk1);
        if (cnt > 2) emit(ag2, au2, mk2);
        if (cnt > 3) emit(ag3, au3, mk3);
        if (cnt > 4) emit(ag4, au4, mk4);
        if constexpr (MAX_CNT > 5) { if (cnt > 5) emit(ag5, au5, mk5); }
    }
}

// Shared helper for cnt == 1 K=512 down proj (40 regs, 1.5KB SMEM, R_TOTAL=8 as 2 passes of 4!)
static __device__ __forceinline__ void d_moe_down_k512_cnt1_body(
    const float* __restrict__ inter_in,
    const uint8_t* __restrict__ Wd, const float* __restrict__ Sd,
    const uint16_t* __restrict__ s_lut,
    half2* __restrict__ s_x,
    float* __restrict__ down_out,
    int mk, int row0, int lane, int tid, int N)
{
    const float4 xf = __ldg((const float4*)(inter_in + (size_t)mk * 512) + tid);
    const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
    uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
    ((uint2*)s_x)[tid] = pk;
    __syncthreads();
    if (row0 >= N) return;

    const int kb_in_warp = lane >> 3, vec_in_kb = lane & 7;
    const int vidx = kb_in_warp * 8 + vec_in_kb;
    const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;
    const float sc128 = Sd[(size_t)(row0 >> 7) * 4 + kb_in_warp] * 128.0f;

#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const int rg0 = row0 + grp * 4;
        if (rg0 >= N) break;
        uint4 wr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int rr = (rg0 + r < N) ? (rg0 + r) : (N - 1);
            wr[r] = __ldg((const uint4*)(Wd + (size_t)rr * 512) + vidx);
        }
        half2 da[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) da[r] = __float2half2_rn(0.0f);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const half2 x0 = s_x[s_off + c * 2 + 0];
            const half2 x1 = s_x[s_off + c * 2 + 1];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t u = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
                const uint32_t p0 = (uint32_t)s_lut[(u >>  0) & 0xFFu] | ((uint32_t)s_lut[(u >>  8) & 0xFFu] << 16);
                const uint32_t p1 = (uint32_t)s_lut[(u >> 16) & 0xFFu] | ((uint32_t)s_lut[(u >> 24) & 0xFFu] << 16);
                da[r] = __hfma2(*(const half2*)&p0, x0, da[r]);
                da[r] = __hfma2(*(const half2*)&p1, x1, da[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (rg0 + r < N) {
                const float2 f = __half22float2(da[r]);
                const float val = orlm_warp_reduce_sum((f.x + f.y) * sc128);
                if (lane == 0) down_out[(size_t)mk * N + rg0 + r] = val;
            }
        }
    }
}

// Single-launch zero-stack-frame K=512 down proj (MAX_CNT=5: 62 regs; MAX_CNT=6: 71 regs!)
template <int MAX_CNT>
__global__ void k_moe_fp8_b128_down_k512_grouped_v1(
    const float* __restrict__ inter_in,
    const uint8_t* __restrict__ W_down_all, const float* __restrict__ S_down_all,
    const int32_t* __restrict__ n_uniq_ptr,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_mk,
    float* __restrict__ down_out,
    int N)
{
    const int u = blockIdx.y;
    if (u >= *n_uniq_ptr) return;
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * 8;
    const int e = uniq_exp[u], cnt = uniq_cnt[u];

    const uint8_t* Wd = W_down_all + (size_t)e * N * 512;
    const float*   Sd = S_down_all + (size_t)e * (N >> 7) * 4;

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[MAX_CNT][256];
    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

    const int mk0 = uniq_mk[u * 6 + 0];
    const int mk1 = (cnt > 1) ? uniq_mk[u * 6 + 1] : 0;
    const int mk2 = (cnt > 2) ? uniq_mk[u * 6 + 2] : 0;
    const int mk3 = (cnt > 3) ? uniq_mk[u * 6 + 3] : 0;
    const int mk4 = (cnt > 4) ? uniq_mk[u * 6 + 4] : 0;
    const int mk5 = (MAX_CNT > 5 && cnt > 5) ? uniq_mk[u * 6 + 5] : 0;

    auto load_i = [&](int j, int mk) {
        const float4 xf = __ldg((const float4*)(inter_in + (size_t)mk * 512) + tid);
        const half2 h0 = __floats2half2_rn(xf.x, xf.y), h1 = __floats2half2_rn(xf.z, xf.w);
        uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
        ((uint2*)s_x[j])[tid] = pk;
    };
    load_i(0, mk0);
    if (cnt > 1) load_i(1, mk1);
    if (cnt > 2) load_i(2, mk2);
    if (cnt > 3) load_i(3, mk3);
    if (cnt > 4) load_i(4, mk4);
    if constexpr (MAX_CNT > 5) { if (cnt > 5) load_i(5, mk5); }
    __syncthreads();
    if (row0 >= N) return;

    const int kb_in_warp = lane >> 3, vec_in_kb = lane & 7;
    const int vidx = kb_in_warp * 8 + vec_in_kb;
    const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;
    const float sc128 = Sd[(size_t)(row0 >> 7) * 4 + kb_in_warp] * 128.0f;

#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        const int r0 = row0 + grp * 2;
        if (r0 >= N) break;
        const int r1 = (r0 + 1 < N) ? (r0 + 1) : (N - 1);
        const uint4 w0 = __ldg((const uint4*)(Wd + (size_t)r0 * 512) + vidx);
        const uint4 w1 = __ldg((const uint4*)(Wd + (size_t)r1 * 512) + vidx);
        half2 a0 = __float2half2_rn(0.0f), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
        half2 b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0, b5 = a0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t u0 = (c == 0) ? w0.x : ((c == 1) ? w0.y : ((c == 2) ? w0.z : w0.w));
            const uint32_t u1 = (c == 0) ? w1.x : ((c == 1) ? w1.y : ((c == 2) ? w1.z : w1.w));
            const uint32_t p00 = (uint32_t)s_lut[(u0 >>  0) & 0xFFu] | ((uint32_t)s_lut[(u0 >>  8) & 0xFFu] << 16);
            const uint32_t p01 = (uint32_t)s_lut[(u0 >> 16) & 0xFFu] | ((uint32_t)s_lut[(u0 >> 24) & 0xFFu] << 16);
            const uint32_t p10 = (uint32_t)s_lut[(u1 >>  0) & 0xFFu] | ((uint32_t)s_lut[(u1 >>  8) & 0xFFu] << 16);
            const uint32_t p11 = (uint32_t)s_lut[(u1 >> 16) & 0xFFu] | ((uint32_t)s_lut[(u1 >> 24) & 0xFFu] << 16);
            const half2 h00 = *(const half2*)&p00, h01 = *(const half2*)&p01;
            const half2 h10 = *(const half2*)&p10, h11 = *(const half2*)&p11;
            { const half2 x0 = s_x[0][s_off + c*2], x1 = s_x[0][s_off + c*2 + 1]; a0 = __hfma2(h00, x0, a0); a0 = __hfma2(h01, x1, a0); b0 = __hfma2(h10, x0, b0); b0 = __hfma2(h11, x1, b0); }
            if (cnt > 1) { const half2 x0 = s_x[1][s_off + c*2], x1 = s_x[1][s_off + c*2 + 1]; a1 = __hfma2(h00, x0, a1); a1 = __hfma2(h01, x1, a1); b1 = __hfma2(h10, x0, b1); b1 = __hfma2(h11, x1, b1); }
            if (cnt > 2) { const half2 x0 = s_x[2][s_off + c*2], x1 = s_x[2][s_off + c*2 + 1]; a2 = __hfma2(h00, x0, a2); a2 = __hfma2(h01, x1, a2); b2 = __hfma2(h10, x0, b2); b2 = __hfma2(h11, x1, b2); }
            if (cnt > 3) { const half2 x0 = s_x[3][s_off + c*2], x1 = s_x[3][s_off + c*2 + 1]; a3 = __hfma2(h00, x0, a3); a3 = __hfma2(h01, x1, a3); b3 = __hfma2(h10, x0, b3); b3 = __hfma2(h11, x1, b3); }
            if (cnt > 4) { const half2 x0 = s_x[4][s_off + c*2], x1 = s_x[4][s_off + c*2 + 1]; a4 = __hfma2(h00, x0, a4); a4 = __hfma2(h01, x1, a4); b4 = __hfma2(h10, x0, b4); b4 = __hfma2(h11, x1, b4); }
            if constexpr (MAX_CNT > 5) {
                if (cnt > 5) { const half2 x0 = s_x[5][s_off + c*2], x1 = s_x[5][s_off + c*2 + 1]; a5 = __hfma2(h00, x0, a5); a5 = __hfma2(h01, x1, a5); b5 = __hfma2(h10, x0, b5); b5 = __hfma2(h11, x1, b5); }
            }
        }
        auto emit = [&](half2 a, half2 b, int mk) {
            const float2 fa = __half22float2(a), fb = __half22float2(b);
            const float va = orlm_warp_reduce_sum((fa.x + fa.y) * sc128);
            const float vb = orlm_warp_reduce_sum((fb.x + fb.y) * sc128);
            if (lane == 0) {
                down_out[(size_t)mk * N + r0 + 0] = va;
                if (r0 + 1 < N) down_out[(size_t)mk * N + r0 + 1] = vb;
            }
        };
        emit(a0, b0, mk0);
        if (cnt > 1) emit(a1, b1, mk1);
        if (cnt > 2) emit(a2, b2, mk2);
        if (cnt > 3) emit(a3, b3, mk3);
        if (cnt > 4) emit(a4, b4, mk4);
        if constexpr (MAX_CNT > 5) { if (cnt > 5) emit(a5, b5, mk5); }
    }
}

__global__ void k_moe_fp8_b128_gate_up_swiglu_decode(
    const float* __restrict__ x_f32,         // [M, K]
    const uint8_t* __restrict__ W_gate_all,  // [E, N, K]
    const float* __restrict__ S_gate_all,    // [E, N/128, K/128]
    const uint8_t* __restrict__ W_up_all,    // [E, N, K]
    const float* __restrict__ S_up_all,      // [E, N/128, K/128]
    const int32_t* __restrict__ topk_ids,    // [M * top_k]
    float* __restrict__ inter_out,           // [M * top_k, N]
    int top_k, int N, int K)
{
    constexpr int R = 2;
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int mk   = blockIdx.y; // 0 .. M*top_k - 1
    const int m    = mk / top_k;
    const int e    = topk_ids[mk];

    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3; // 0..3
    const int vec_in_kb  = lane & 7;  // 0..7

    const uint8_t* Wg = W_gate_all + (size_t)e * N * K;
    const float*   Sg = S_gate_all + (size_t)e * n_nb * n_kb;
    const uint8_t* Wu = W_up_all   + (size_t)e * N * K;
    const float*   Su = S_up_all   + (size_t)e * n_nb * n_kb;
    const float*   xr = x_f32 + (size_t)m * K;

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[256]; // 512 halfs = 1 KB!

    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

    float acc_g[R] = {0.0f, 0.0f};
    float acc_u[R] = {0.0f, 0.0f};

    const float* scg_row = (row0 < N) ? (Sg + (size_t)(row0 >> 7) * n_kb) : nullptr;
    const float* scu_row = (row0 < N) ? (Su + (size_t)(row0 >> 7) * n_kb) : nullptr;

    for (int k_base = 0; k_base < K; k_base += 512) {
        const float4 xf = __ldg((const float4*)(xr + k_base) + tid);
        const half2 h0 = __floats2half2_rn(xf.x, xf.y);
        const half2 h1 = __floats2half2_rn(xf.z, xf.w);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&h0);
        pk.y = *reinterpret_cast<const uint32_t*>(&h1);
        ((uint2*)s_x)[tid] = pk;
        __syncthreads();

        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float scg128 = scg_row[kb] * 128.0f;
            const float scu128 = scu_row[kb] * 128.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            uint4 rg[R], ru[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                rg[r] = __ldg((const uint4*)(Wg + (size_t)(row0 + r) * K) + vidx);
                ru[r] = __ldg((const uint4*)(Wu + (size_t)(row0 + r) * K) + vidx);
            }

            half2 dg[R], du[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                dg[r] = __float2half2_rn(0.0f);
                du[r] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const half2 x0 = s_x[s_off + c * 2 + 0];
                const half2 x1 = s_x[s_off + c * 2 + 1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t ug = (c == 0) ? rg[r].x : ((c == 1) ? rg[r].y : ((c == 2) ? rg[r].z : rg[r].w));
                    const uint32_t uu = (c == 0) ? ru[r].x : ((c == 1) ? ru[r].y : ((c == 2) ? ru[r].z : ru[r].w));
                    const uint32_t pg0 = (uint32_t)s_lut[(ug >>  0) & 0xFFu] | ((uint32_t)s_lut[(ug >>  8) & 0xFFu] << 16);
                    const uint32_t pg1 = (uint32_t)s_lut[(ug >> 16) & 0xFFu] | ((uint32_t)s_lut[(ug >> 24) & 0xFFu] << 16);
                    const uint32_t pu0 = (uint32_t)s_lut[(uu >>  0) & 0xFFu] | ((uint32_t)s_lut[(uu >>  8) & 0xFFu] << 16);
                    const uint32_t pu1 = (uint32_t)s_lut[(uu >> 16) & 0xFFu] | ((uint32_t)s_lut[(uu >> 24) & 0xFFu] << 16);
                    dg[r] = __hfma2(*reinterpret_cast<const half2*>(&pg0), x0, dg[r]);
                    dg[r] = __hfma2(*reinterpret_cast<const half2*>(&pg1), x1, dg[r]);
                    du[r] = __hfma2(*reinterpret_cast<const half2*>(&pu0), x0, du[r]);
                    du[r] = __hfma2(*reinterpret_cast<const half2*>(&pu1), x1, du[r]);
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float2 fg = __half22float2(dg[r]);
                const float2 fu = __half22float2(du[r]);
                acc_g[r] += (fg.x + fg.y) * scg128;
                acc_u[r] += (fu.x + fu.y) * scu128;
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
                const float gv = orlm_warp_reduce_sum(acc_g[r]);
                const float uv = orlm_warp_reduce_sum(acc_u[r]);
                if (lane == 0) {
                    inter_out[(size_t)mk * N + row0 + r] = (gv / (1.0f + expf(-gv))) * uv;
                }
            }
        }
    }
}

// Fast R=8 (2 passes of 4) K=512 down proj for M=1 or small prefill (32 rows/CTA, 1-cycle s_lut!)
__global__ void k_moe_fp8_b128_down_k512_decode(
    const float* __restrict__ inter_in,
    const uint8_t* __restrict__ W_down_all,
    const float* __restrict__ S_down_all,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ down_out,
    int N)
{
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * 8;
    const int mk   = blockIdx.y;
    const int e    = topk_ids[mk];

    const int n_nb = N >> 7;
    const uint8_t* Wd = W_down_all + (size_t)e * N * 512;
    const float*   Sd = S_down_all + (size_t)e * n_nb * 4;

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[256];
    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

    d_moe_down_k512_cnt1_body(inter_in, Wd, Sd, s_lut, s_x, down_out, mk, row0, lane, tid, N);
}

__global__ void k_moe_fp8_b128_down_decode(
    const float* __restrict__ inter_in,      // [M * top_k, K]
    const uint8_t* __restrict__ W_down_all,  // [E, N, K]
    const float* __restrict__ S_down_all,    // [E, N/128, K/128]
    const int32_t* __restrict__ topk_ids,    // [M * top_k]
    float* __restrict__ down_out,            // [M * top_k, N]
    int N, int K)
{
    constexpr int R = 4;
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int mk   = blockIdx.y;
    const int e    = topk_ids[mk];

    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3;
    const int vec_in_kb  = lane & 7;

    const uint8_t* Wd = W_down_all + (size_t)e * N * K;
    const float*   Sd = S_down_all + (size_t)e * n_nb * n_kb;
    const float*   xr = inter_in   + (size_t)mk * K;

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[256];

    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

    float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* sc_row = (row0 < N) ? (Sd + (size_t)(row0 >> 7) * n_kb) : nullptr;

    for (int k_base = 0; k_base < K; k_base += 512) {
        const float4 xf = __ldg((const float4*)(xr + k_base) + tid);
        const half2 h0 = __floats2half2_rn(xf.x, xf.y);
        const half2 h1 = __floats2half2_rn(xf.z, xf.w);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&h0);
        pk.y = *reinterpret_cast<const uint32_t*>(&h1);
        ((uint2*)s_x)[tid] = pk;
        __syncthreads();

        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float sc128 = sc_row[kb] * 128.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            uint4 wr[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wr[r] = __ldg((const uint4*)(Wd + (size_t)(row0 + r) * K) + vidx);
            }

            half2 d_acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) d_acc[r] = __float2half2_rn(0.0f);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const half2 x0 = s_x[s_off + c * 2 + 0];
                const half2 x1 = s_x[s_off + c * 2 + 1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t u = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
                    const uint32_t p0 = (uint32_t)s_lut[(u >>  0) & 0xFFu] | ((uint32_t)s_lut[(u >>  8) & 0xFFu] << 16);
                    const uint32_t p1 = (uint32_t)s_lut[(u >> 16) & 0xFFu] | ((uint32_t)s_lut[(u >> 24) & 0xFFu] << 16);
                    d_acc[r] = __hfma2(*reinterpret_cast<const half2*>(&p0), x0, d_acc[r]);
                    d_acc[r] = __hfma2(*reinterpret_cast<const half2*>(&p1), x1, d_acc[r]);
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float2 f = __half22float2(d_acc[r]);
                acc[r] += (f.x + f.y) * sc128;
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
                float val = orlm_warp_reduce_sum(acc[r]);
                if (lane == 0) down_out[(size_t)mk * N + row0 + r] = val;
            }
        }
    }
}

__global__ void k_moe_weighted_reduce(
    const float* __restrict__ down_out,     // [M * top_k, D]
    const float* __restrict__ topk_weights, // [M, top_k]
    float* __restrict__ out_f32,            // [M, D]
    int M, int top_k, int D)
{
    const size_t total = (size_t)M * D;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t m = idx / D;
    const size_t d = idx - m * D;

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float w = topk_weights[m * top_k + k];
        acc += w * down_out[(m * top_k + k) * D + d];
    }
    out_f32[idx] = acc;
}

// Prefill helpers: gather X_f32 -> X_perm_f16, scatter-reduce down_perm_f32 -> out_f32
__global__ void k_moe_gather_x_f16(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ perm_tok, // [total_pairs] -> token index m
    half* __restrict__ x_perm_f16,
    int total_pairs, int D)
{
    const size_t total = (size_t)total_pairs * D;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t p = idx / D;
    const size_t d = idx - p * D;
    const int m = perm_tok[p];
    x_perm_f16[idx] = __float2half(x_f32[(size_t)m * D + d]);
}

__global__ void k_moe_scatter_reduce(
    const float* __restrict__ down_perm,    // [total_pairs, D]
    const int32_t* __restrict__ tok_to_pos, // [M, top_k] -> pair index p
    const float* __restrict__ topk_weights, // [M, top_k]
    float* __restrict__ out_f32,            // [M, D]
    int M, int top_k, int D)
{
    const size_t total = (size_t)M * D;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t m = idx / D;
    const size_t d = idx - m * D;

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int p = tok_to_pos[m * top_k + k];
        float w = topk_weights[m * top_k + k];
        acc += w * down_perm[(size_t)p * D + d];
    }
    out_f32[idx] = acc;
}

// ============================================================================
// 5. Shared Expert & Fused Router+Shared-Gate Helpers (Volta SMEM-X + LDS.128 + __hfma2!)
// ============================================================================
__global__ void k_shared_expert_add(
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate_logit,
    float* __restrict__ out_inout,
    int M, int hidden_size)
{
    const size_t total = (size_t)M * hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t m = idx / hidden_size;
    const float g = 1.0f / (1.0f + expf(-shared_gate_logit[m]));
    out_inout[idx] += shared_out[idx] * g;
}

// Fused MoE router_gate [n_experts, K] + shared_expert_gate [1, K] in 1 launch (257 CTAs x 256 threads!)
template <int M>
__global__ void k_moe_router_and_shared_gate(
    const uint16_t* __restrict__ W_router,
    const uint16_t* __restrict__ W_shared_gate,
    const float* __restrict__ x_f32,
    float* __restrict__ router_logits,
    float* __restrict__ shared_gate_logit,
    int n_experts, int K)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int n_vec8 = K >> 3;
    const bool is_router = (row < n_experts);
    const uint4* w_row4 = is_router
        ? (const uint4*)(W_router + (size_t)row * K)
        : (const uint4*)W_shared_gate;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int v = tid; v < n_vec8; v += 256) {
        const uint4 raw = __ldg(w_row4 + v);
        const float w0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(raw.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(raw.y & 0xFFFF0000u);
        const float w4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
        const float w5 = __uint_as_float(raw.z & 0xFFFF0000u);
        const float w6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
        const float w7 = __uint_as_float(raw.w & 0xFFFF0000u);

        const int col0 = v * 8;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xp = (const float4*)(x_f32 + (size_t)m * K + col0);
            const float4 x0 = __ldg(xp + 0);
            const float4 x1 = __ldg(xp + 1);
            acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                     fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))))))));
        }
    }

    __shared__ float smem[8][M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = orlm_warp_reduce_sum(acc[m]);
        if (lane == 0) smem[warp][m] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
        const float tot = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                        + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane];
        if (is_router) {
            router_logits[(size_t)lane * n_experts + row] = tot;
        } else {
            shared_gate_logit[lane] = tot;
        }
    }
}

// Fast Volta SMEM-X + LDS.128 + __hfma2 BF16 Gate+Up+SwiGLU (1 row/warp = 4 rows/CTA -> 128 CTAs for N=512!)
template <int M>
__global__ void k_bf16_gate_up_swiglu_h2(
    const uint16_t* __restrict__ Wg,
    const uint16_t* __restrict__ Wu,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int tid  = warp * 32 + lane;
    const int row  = blockIdx.x * 4 + warp;

    __shared__ alignas(16) half2 s_x[M][256];

    float ag[M], au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            ((uint2*)s_x[m])[tid] = pk;
        }
        __syncthreads();

        if (row < N) {
            half2 dg[M], du[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                dg[m] = __float2half2_rn(0.0f);
                du[m] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int v = (k_base >> 3) + p * 32 + lane;
                const uint4 rg = __ldg((const uint4*)(Wg + (size_t)row * K) + v);
                const uint4 ru = __ldg((const uint4*)(Wu + (size_t)row * K) + v);
                const half2 gh0 = orlm_bf16x2_to_half2(rg.x);
                const half2 gh1 = orlm_bf16x2_to_half2(rg.y);
                const half2 gh2 = orlm_bf16x2_to_half2(rg.z);
                const half2 gh3 = orlm_bf16x2_to_half2(rg.w);
                const half2 uh0 = orlm_bf16x2_to_half2(ru.x);
                const half2 uh1 = orlm_bf16x2_to_half2(ru.y);
                const half2 uh2 = orlm_bf16x2_to_half2(ru.z);
                const half2 uh3 = orlm_bf16x2_to_half2(ru.w);

#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = ((const uint4*)s_x[m])[p * 32 + lane];
                    const half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
                    const half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
                    const half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
                    const half2 x3 = *reinterpret_cast<const half2*>(&xv.w);
                    dg[m] = __hfma2(gh0, x0, dg[m]);
                    dg[m] = __hfma2(gh1, x1, dg[m]);
                    dg[m] = __hfma2(gh2, x2, dg[m]);
                    dg[m] = __hfma2(gh3, x3, dg[m]);
                    du[m] = __hfma2(uh0, x0, du[m]);
                    du[m] = __hfma2(uh1, x1, du[m]);
                    du[m] = __hfma2(uh2, x2, du[m]);
                    du[m] = __hfma2(uh3, x3, du[m]);
                }
            }

#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 fg = __half22float2(dg[m]);
                const float2 fu = __half22float2(du[m]);
                ag[m] += fg.x + fg.y;
                au[m] += fu.x + fu.y;
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float gv = orlm_warp_reduce_sum(ag[m]);
            const float uv = orlm_warp_reduce_sum(au[m]);
            if (lane == 0) {
                out_f32[(size_t)m * N + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
}

// Fused BF16 shared_down [N=2048, K=512] + sigmoid(gate_logit[m]) * val added into y_inout!
template <int M, int R>
__global__ void k_bf16_gemv_h2_gated_add(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    const float* __restrict__ gate_logit,
    float* __restrict__ y_inout,
    int N, int K)
{
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;

    __shared__ alignas(16) half2 s_x[M][256];

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            ((uint2*)s_x[m])[tid] = pk;
        }
        __syncthreads();

        if (row0 < N) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int v = (k_base >> 3) + p * 32 + lane;
                uint4 wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                    wr[r] = __ldg((const uint4*)(W_bf16 + (size_t)rr * K) + v);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const half2 w0 = orlm_bf16x2_to_half2(wr[r].x);
                    const half2 w1 = orlm_bf16x2_to_half2(wr[r].y);
                    const half2 w2 = orlm_bf16x2_to_half2(wr[r].z);
                    const half2 w3 = orlm_bf16x2_to_half2(wr[r].w);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = ((const uint4*)s_x[m])[p * 32 + lane];
                        half2 da = __hmul2(w0, *reinterpret_cast<const half2*>(&xv.x));
                        da = __hfma2(w1, *reinterpret_cast<const half2*>(&xv.y), da);
                        da = __hfma2(w2, *reinterpret_cast<const half2*>(&xv.z), da);
                        da = __hfma2(w3, *reinterpret_cast<const half2*>(&xv.w), da);
                        const float2 f = __half22float2(da);
                        acc[r][m] += f.x + f.y;
                    }
                }
            }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
        float g_m[M];
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                g_m[m] = 1.0f / (1.0f + expf(-gate_logit[m]));
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float val = orlm_warp_reduce_sum(acc[r][m]);
                    if (lane == 0) {
                        y_inout[(size_t)m * N + row0 + r] += val * g_m[m];
                    }
                }
            }
        }
    }
}

// Fused FP8 Block-128 shared_down [N=2048, K=512] + sigmoid(gate_logit[m]) * val added into y_inout!
template <int M, int R>
__global__ void k_fp8_b128_gemv_h2_gated_add(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ scales,
    const float* __restrict__ x_f32,
    const float* __restrict__ gate_logit,
    float* __restrict__ y_inout,
    int N, int K)
{
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3;
    const int vec_in_kb  = lane & 7;

    __shared__ alignas(16) uint16_t s_lut[256];
    __shared__ alignas(16) half2    s_x[M][256];
    ((uint32_t*)s_lut)[tid] = ((const uint32_t*)c_fp8_h16_div128)[tid];

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const float* sc_row = (row0 < N) ? (scales + (size_t)(row0 >> 7) * n_kb) : nullptr;

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + tid);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk; pk.x = *(const uint32_t*)&h0; pk.y = *(const uint32_t*)&h1;
            ((uint2*)s_x[m])[tid] = pk;
        }
        __syncthreads();

        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float sc128 = sc_row[kb] * 128.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            uint4 wr[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                wr[r] = __ldg((const uint4*)(W_fp8 + (size_t)rr * K) + vidx);
            }
            half2 d_acc[R][M];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) d_acc[r][m] = __float2half2_rn(0.0f);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half2 wh0[R], wh1[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t u = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
                    const uint32_t p0 = (uint32_t)s_lut[(u >>  0) & 0xFFu] | ((uint32_t)s_lut[(u >>  8) & 0xFFu] << 16);
                    const uint32_t p1 = (uint32_t)s_lut[(u >> 16) & 0xFFu] | ((uint32_t)s_lut[(u >> 24) & 0xFFu] << 16);
                    wh0[r] = *(const half2*)&p0;
                    wh1[r] = *(const half2*)&p1;
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const half2 x0 = s_x[m][s_off + c * 2 + 0];
                    const half2 x1 = s_x[m][s_off + c * 2 + 1];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        d_acc[r][m] = __hfma2(wh0[r], x0, d_acc[r][m]);
                        d_acc[r][m] = __hfma2(wh1[r], x1, d_acc[r][m]);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 f = __half22float2(d_acc[r][m]);
                    acc[r][m] += (f.x + f.y) * sc128;
                }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
        float g_m[M];
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) g_m[m] = 1.0f / (1.0f + expf(-gate_logit[m]));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float val = orlm_warp_reduce_sum(acc[r][m]);
                    if (lane == 0) y_inout[(size_t)m * N + row0 + r] += val * g_m[m];
                }
            }
        }
    }
}

template <int M>
__global__ void k_bf16_gate_up_swiglu(
    const uint16_t* __restrict__ Wg,
    const uint16_t* __restrict__ Wu,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int n_vec8 = K >> 3;
    const uint4* wg4 = (const uint4*)(Wg + (size_t)row * K);
    const uint4* wu4 = (const uint4*)(Wu + (size_t)row * K);

    float ag[M], au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int v = lane; v < n_vec8; v += 32) {
        const uint4 rg = __ldg(wg4 + v);
        const uint4 ru = __ldg(wu4 + v);
        const float g0 = q4_bf16_to_f32((uint16_t)(rg.x & 0xFFFFu));
        const float g1 = q4_bf16_to_f32((uint16_t)(rg.x >> 16));
        const float g2 = q4_bf16_to_f32((uint16_t)(rg.y & 0xFFFFu));
        const float g3 = q4_bf16_to_f32((uint16_t)(rg.y >> 16));
        const float g4 = q4_bf16_to_f32((uint16_t)(rg.z & 0xFFFFu));
        const float g5 = q4_bf16_to_f32((uint16_t)(rg.z >> 16));
        const float g6 = q4_bf16_to_f32((uint16_t)(rg.w & 0xFFFFu));
        const float g7 = q4_bf16_to_f32((uint16_t)(rg.w >> 16));

        const float u0 = q4_bf16_to_f32((uint16_t)(ru.x & 0xFFFFu));
        const float u1 = q4_bf16_to_f32((uint16_t)(ru.x >> 16));
        const float u2 = q4_bf16_to_f32((uint16_t)(ru.y & 0xFFFFu));
        const float u3 = q4_bf16_to_f32((uint16_t)(ru.y >> 16));
        const float u4 = q4_bf16_to_f32((uint16_t)(ru.z & 0xFFFFu));
        const float u5 = q4_bf16_to_f32((uint16_t)(ru.z >> 16));
        const float u6 = q4_bf16_to_f32((uint16_t)(ru.w & 0xFFFFu));
        const float u7 = q4_bf16_to_f32((uint16_t)(ru.w >> 16));

        const int col0 = v * 8;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xp = (const float4*)(x_f32 + (size_t)m * K + col0);
            const float4 x0 = __ldg(xp + 0);
            const float4 x1 = __ldg(xp + 1);
            ag[m] += g0 * x0.x + g1 * x0.y + g2 * x0.z + g3 * x0.w
                   + g4 * x1.x + g5 * x1.y + g6 * x1.z + g7 * x1.w;
            au[m] += u0 * x0.x + u1 * x0.y + u2 * x0.z + u3 * x0.w
                   + u4 * x1.x + u5 * x1.y + u6 * x1.z + u7 * x1.w;
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float gv = orlm_warp_reduce_sum(ag[m]);
        float uv = orlm_warp_reduce_sum(au[m]);
        if (lane == 0) {
            out_f32[(size_t)m * N + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

// ============================================================================
// C API Exports
// ============================================================================
extern "C" {

int orlm_hc_widen(orlm_cuda_ctx_t* ctx, const float* embd_f32, float* hc_out_f32, int M, int hc_count, int hidden_size) {
    size_t total = (size_t)M * hc_count * hidden_size;
    k_hc_widen<<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(embd_f32, hc_out_f32, M, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_grouped_rmsnorm(orlm_cuda_ctx_t* ctx, const float* x_f32, const float* w_f32, float* out_f32, void* out_f16, int M, int n_groups, int group_dim, float eps) {
    dim3 grid(n_groups, M);
    k_grouped_rmsnorm<<<grid, 256, 0, ctx->compute_stream>>>(x_f32, w_f32, out_f32, (half*)out_f16, n_groups, group_dim, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_scale_silu(orlm_cuda_ctx_t* ctx, float* x_inout, void* out_f16, float scale, size_t n) {
    k_scale_silu<<<(unsigned int)((n + 255) / 256), 256, 0, ctx->compute_stream>>>(x_inout, (half*)out_f16, scale, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_hc_mix_gate_reduce(orlm_cuda_ctx_t* ctx, const float* h_norm, const float* u_logits, float* out_f32, void* out_f16, int M, int hc_count, int hidden_size) {
    size_t total = (size_t)M * hidden_size;
    k_hc_mix_gate_reduce<<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(h_norm, u_logits, out_f32, (half*)out_f16, M, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_hc_combine(orlm_cuda_ctx_t* ctx, float* h_inout, const float* block_out, const float* inject_logits, int M, int hc_count, int hidden_size) {
    size_t total = (size_t)M * hc_count * hidden_size;
    k_hc_combine<<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(h_inout, block_out, inject_logits, M, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_hc_down_silu_inject(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_down,
    const uint16_t* W_inject,
    const float* h_norm,
    float* low_out,
    float* inject_out,
    int M, int n_down, int hc_count, int K)
{
    cudaStream_t s = ctx->compute_stream;
    const int n_total = n_down + ((W_inject != nullptr && inject_out != nullptr) ? hc_count : 0);
    const int n_blocks = (n_total + 1) / 2;
    switch (M) {
        case 1: k_hc_down_silu_inject<1><<<n_blocks, 256, 0, s>>>(W_down, W_inject, h_norm, low_out, inject_out, n_down, hc_count, n_total, K); break;
        case 2: k_hc_down_silu_inject<2><<<n_blocks, 256, 0, s>>>(W_down, W_inject, h_norm, low_out, inject_out, n_down, hc_count, n_total, K); break;
        case 3: k_hc_down_silu_inject<3><<<n_blocks, 256, 0, s>>>(W_down, W_inject, h_norm, low_out, inject_out, n_down, hc_count, n_total, K); break;
        case 4: k_hc_down_silu_inject<4><<<n_blocks, 256, 0, s>>>(W_down, W_inject, h_norm, low_out, inject_out, n_down, hc_count, n_total, K); break;
        case 5: k_hc_down_silu_inject<5><<<n_blocks, 256, 0, s>>>(W_down, W_inject, h_norm, low_out, inject_out, n_down, hc_count, n_total, K); break;
        case 6: k_hc_down_silu_inject<6><<<n_blocks, 256, 0, s>>>(W_down, W_inject, h_norm, low_out, inject_out, n_down, hc_count, n_total, K); break;
        default: {
            for (int off = 0; off < M; off += 6) {
                int c = (M - off < 6) ? (M - off) : 6;
                int rc = orlm_hc_down_silu_inject(
                    ctx, W_down, W_inject, h_norm + (size_t)off * K,
                    low_out + (size_t)off * n_down,
                    inject_out ? (inject_out + (size_t)off * hc_count) : nullptr,
                    c, n_down, hc_count, K);
                if (rc != 0) return rc;
            }
            return 0;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_hc_up_gate_reduce(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_up,
    const float* low_in,
    const float* h_norm,
    float* sub_out,
    int M, int hc_count, int hidden_size, int hc_low)
{
    if (hc_count != 4 || hc_low != 256) return -1;
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    dim3 grid((hidden_size + 3) / 4);
    switch (M) {
        case 1: k_hc_up_gate_reduce_4x256<1><<<grid, block, 0, s>>>(W_up, low_in, h_norm, sub_out, hidden_size); break;
        case 2: k_hc_up_gate_reduce_4x256<2><<<grid, block, 0, s>>>(W_up, low_in, h_norm, sub_out, hidden_size); break;
        case 3: k_hc_up_gate_reduce_4x256<3><<<grid, block, 0, s>>>(W_up, low_in, h_norm, sub_out, hidden_size); break;
        case 4: k_hc_up_gate_reduce_4x256<4><<<grid, block, 0, s>>>(W_up, low_in, h_norm, sub_out, hidden_size); break;
        case 5: k_hc_up_gate_reduce_4x256<5><<<grid, block, 0, s>>>(W_up, low_in, h_norm, sub_out, hidden_size); break;
        case 6: k_hc_up_gate_reduce_4x256<6><<<grid, block, 0, s>>>(W_up, low_in, h_norm, sub_out, hidden_size); break;
        default: {
            for (int off = 0; off < M; off += 6) {
                int c = (M - off < 6) ? (M - off) : 6;
                int rc = orlm_hc_up_gate_reduce(
                    ctx, W_up, low_in + (size_t)off * 256,
                    h_norm + (size_t)off * 4 * hidden_size,
                    sub_out + (size_t)off * hidden_size,
                    c, hc_count, hidden_size, hc_low);
                if (rc != 0) return rc;
            }
            return 0;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_hc_combine_grouped_rmsnorm(
    orlm_cuda_ctx_t* ctx,
    float* h_inout,
    const float* block_out,
    const float* inject_logits,
    const float* next_norm_w,
    float* next_h_norm_out,
    int M, int hc_count, int hidden_size, float eps)
{
    dim3 grid(hc_count, M);
    k_hc_combine_grouped_rmsnorm<<<grid, 256, 0, ctx->compute_stream>>>(
        h_inout, block_out, inject_logits, next_norm_w, next_h_norm_out, hc_count, hidden_size, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_ple_gate_value(orlm_cuda_ctx_t* ctx, const float* key_norm, const float* query_norm, const float* val, float* gated_val, int M, int hc_count, int hidden_size) {
    dim3 grid(hc_count, M);
    k_ple_gate_value<<<grid, 256, 0, ctx->compute_stream>>>(key_norm, query_norm, val, gated_val, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_ple_dilated_conv1d_silu_add(
    orlm_cuda_ctx_t* ctx,
    const float* gated_val_norm,
    const float* gated_val,
    const float* conv_w,
    float* conv_state,
    float* h_inout,
    int M, int channels, int kernel_size, int dilation,
    int update_state)
{
    (void)kernel_size;
    cudaStream_t s = ctx->compute_stream;
    dim3 grid((channels + 255) / 256, M);
    k_ple_dilated_conv1d_silu_add<<<grid, 256, 0, s>>>(gated_val_norm, gated_val, conv_w, conv_state, h_inout, M, channels, dilation);
    if (update_state) {
        const int state_len = (kernel_size - 1) * dilation;
        k_ple_conv_state_update<<<(channels + 255) / 256, 256, 0, s>>>(conv_state, gated_val_norm, conv_state, M, channels, state_len);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_ple_conv_commit(
    orlm_cuda_ctx_t* ctx,
    const float* conv_state_prev,
    const float* gated_val_norm_save,
    float* conv_state_dst,
    int n_acc, int channels, int state_len)
{
    k_ple_conv_state_update<<<(channels + 255) / 256, 256, 0, ctx->compute_stream>>>(
        conv_state_prev, gated_val_norm_save, conv_state_dst, n_acc, channels, state_len);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qwen4_mtp_add_embd(orlm_cuda_ctx_t* ctx, const float* h_proj, const float* e_proj, float* out_f32, int M, int hc_count, int hidden_size) {
    size_t total = (size_t)M * hc_count * hidden_size;
    k_qwen4_mtp_add_embd<<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(h_proj, e_proj, out_f32, M, hc_count, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_moe_router_topk(orlm_cuda_ctx_t* ctx, const float* router_logits, int32_t* topk_ids, float* topk_weights, int M, int n_experts, int top_k) {
    k_moe_router_topk<<<M, 256, 0, ctx->compute_stream>>>(router_logits, topk_ids, topk_weights, n_experts, top_k);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_moe_fp8_b128_decode(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const int32_t* topk_ids,
    const float* topk_weights,
    float* out_f32,
    float* scratch_inter,
    float* scratch_down,
    int32_t* scratch_meta,
    int M, int top_k, int n_inter, int n_embd)
{
    cudaStream_t s = ctx->compute_stream;
    const int total_mk = M * top_k;

    // Fast Single-Launch GPU-deduplicated path for MTP verify (M = 2..6, total_mk <= 64, n_inter == 512):
    // Zero-stack-frame scalar unrolled kernels avoid split-bucket drain overhead while loading each unique expert ONCE!
    if (scratch_meta != nullptr && M >= 2 && M <= 6 && total_mk <= 64 && n_inter == 512) {
        int32_t* d_n_uniq   = scratch_meta + 0;
        int32_t* d_uniq_exp = scratch_meta + 16;
        int32_t* d_uniq_cnt = scratch_meta + 80;
        int32_t* d_uniq_mk  = scratch_meta + 144;

        k_moe_dedup_decode<<<1, 32, 0, s>>>(topk_ids, d_n_uniq, d_uniq_exp, d_uniq_cnt, d_uniq_mk, total_mk);
        if (M <= 5) {
            dim3 block(32, 4);
            dim3 grid_g((n_inter + 3) / 4, total_mk);
            k_moe_fp8_b128_gate_up_grouped_v1<5><<<grid_g, block, 0, s>>>(
                x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all,
                d_n_uniq, d_uniq_exp, d_uniq_cnt, d_uniq_mk,
                scratch_inter, top_k, n_inter, n_embd);
            dim3 grid_d((n_embd + 31) / 32, total_mk);
            k_moe_fp8_b128_down_k512_grouped_v1<5><<<grid_d, block, 0, s>>>(
                scratch_inter, W_down_all, S_down_all,
                d_n_uniq, d_uniq_exp, d_uniq_cnt, d_uniq_mk,
                scratch_down, n_embd);
        } else {
            dim3 block(32, 4);
            dim3 grid_g((n_inter + 3) / 4, total_mk);
            k_moe_fp8_b128_gate_up_grouped_v1<6><<<grid_g, block, 0, s>>>(
                x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all,
                d_n_uniq, d_uniq_exp, d_uniq_cnt, d_uniq_mk,
                scratch_inter, top_k, n_inter, n_embd);
            dim3 grid_d((n_embd + 31) / 32, total_mk);
            k_moe_fp8_b128_down_k512_grouped_v1<6><<<grid_d, block, 0, s>>>(
                scratch_inter, W_down_all, S_down_all,
                d_n_uniq, d_uniq_exp, d_uniq_cnt, d_uniq_mk,
                scratch_down, n_embd);
        }
        {
            size_t total = (size_t)M * n_embd;
            k_moe_weighted_reduce<<<(unsigned int)((total + 255) / 256), 256, 0, s>>>(
                scratch_down, topk_weights, out_f32, M, top_k, n_embd);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    {
        dim3 block(32, 4);
        dim3 grid((n_inter + 7) / 8, total_mk);
        k_moe_fp8_b128_gate_up_swiglu_decode<<<grid, block, 0, s>>>(
            x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all, topk_ids, scratch_inter, top_k, n_inter, n_embd);
    }
    if (n_inter == 512) {
        dim3 block(32, 4);
        dim3 grid((n_embd + 31) / 32, total_mk);
        k_moe_fp8_b128_down_k512_decode<<<grid, block, 0, s>>>(
            scratch_inter, W_down_all, S_down_all, topk_ids, scratch_down, n_embd);
    } else {
        dim3 block(32, 4);
        dim3 grid((n_embd + 15) / 16, total_mk);
        k_moe_fp8_b128_down_decode<<<grid, block, 0, s>>>(
            scratch_inter, W_down_all, S_down_all, topk_ids, scratch_down, n_embd, n_inter);
    }
    {
        size_t total = (size_t)M * n_embd;
        k_moe_weighted_reduce<<<(unsigned int)((total + 255) / 256), 256, 0, s>>>(
            scratch_down, topk_weights, out_f32, M, top_k, n_embd);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_moe_fp8_b128_prefill(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    float* out_f32,
    void* workspace, size_t workspace_bytes,
    int M, int n_experts, int top_k, int n_inter, int n_embd)
{
    cudaStream_t s = ctx->compute_stream;
    const int total_pairs = M * top_k;

    // Fast path for small/medium prefill (M <= 64): single-launch fused decode kernels avoid 256-expert loop & host sync!
    if (M <= 64) {
        size_t inter_bytes = ((size_t)total_pairs * n_inter * sizeof(float) + 255) & ~size_t(255);
        size_t down_bytes  = ((size_t)total_pairs * n_embd  * sizeof(float) + 255) & ~size_t(255);
        if (inter_bytes + down_bytes <= workspace_bytes) {
            float* d_inter = (float*)workspace;
            float* d_down  = (float*)((uint8_t*)workspace + inter_bytes);
            return orlm_moe_fp8_b128_decode(
                ctx, x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all, W_down_all, S_down_all,
                topk_ids_dev, topk_weights_dev, out_f32, d_inter, d_down, nullptr, M, top_k, n_inter, n_embd);
        }
    }

    // 1. Copy topk_ids to host (<= 32 KB for M=1024, top_k=8) and group by expert (pure C, zero STL!)
    int32_t* h_buf = (int32_t*)malloc(((size_t)total_pairs * 3 + (size_t)(n_experts + 1) * 3) * sizeof(int32_t));
    if (!h_buf) return -1;
    int32_t* h_ids        = h_buf;
    int32_t* h_perm_tok   = h_ids + total_pairs;
    int32_t* h_tok_to_pos = h_perm_tok + total_pairs;
    int32_t* counts       = h_tok_to_pos + total_pairs;
    int32_t* offsets      = counts + (n_experts + 1);
    int32_t* cur          = offsets + (n_experts + 1);

    if (cudaMemcpyAsync(h_ids, topk_ids_dev, (size_t)total_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        free(h_buf);
        return -1;
    }

    memset(counts, 0, (size_t)n_experts * sizeof(int32_t));
    for (int i = 0; i < total_pairs; ++i) {
        int e = h_ids[i];
        if (e >= 0 && e < n_experts) counts[e]++;
    }
    offsets[0] = 0;
    for (int e = 0; e < n_experts; ++e) offsets[e + 1] = offsets[e] + counts[e];
    memcpy(cur, offsets, (size_t)(n_experts + 1) * sizeof(int32_t));

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            int mk = m * top_k + k;
            int e = h_ids[mk];
            int p = cur[e]++;
            h_perm_tok[p] = m;
            h_tok_to_pos[mk] = p;
        }
    }

    // 2. Carve workspace on GPU
    uint8_t* ptr = (uint8_t*)workspace;
    auto alloc_ws = [&](size_t bytes) -> void* {
        bytes = (bytes + 255) & ~size_t(255);
        void* p = ptr;
        ptr += bytes;
        return p;
    };

    int32_t* d_perm_tok   = (int32_t*)alloc_ws((size_t)total_pairs * sizeof(int32_t));
    int32_t* d_tok_to_pos = (int32_t*)alloc_ws((size_t)total_pairs * sizeof(int32_t));
    half*    d_x_perm     = (half*)   alloc_ws((size_t)total_pairs * n_embd * sizeof(half));
    float*   d_gate_buf   = (float*)  alloc_ws((size_t)total_pairs * n_inter * sizeof(float));
    float*   d_up_buf     = (float*)  alloc_ws((size_t)total_pairs * n_inter * sizeof(float));
    half*    d_inter_f16  = (half*)   alloc_ws((size_t)total_pairs * n_inter * sizeof(half));
    float*   d_down_perm  = (float*)  alloc_ws((size_t)total_pairs * n_embd * sizeof(float));
    half*    d_w_deq0     = (half*)   alloc_ws((size_t)n_inter * n_embd * sizeof(half));
    half*    d_w_deq1     = (half*)   alloc_ws((size_t)n_inter * n_embd * sizeof(half));

    size_t used = (size_t)(ptr - (uint8_t*)workspace);
    if (used > workspace_bytes) {
        fprintf(stderr, "orlm_moe_fp8_b128_prefill: workspace too small! need %zu have %zu\n", used, workspace_bytes);
        free(h_buf);
        return -1;
    }

    if (cudaMemcpyAsync(d_perm_tok,   h_perm_tok,   (size_t)total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(d_tok_to_pos, h_tok_to_pos, (size_t)total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        free(h_buf);
        return -1;
    }
    // Wait until H2D finishes reading h_perm_tok/h_tok_to_pos before freeing host buffer (or free after loop!)

    // 3. Gather X into expert-grouped FP16 layout
    {
        size_t total = (size_t)total_pairs * n_embd;
        k_moe_gather_x_f16<<<(unsigned int)((total + 255) / 256), 256, 0, s>>>(x_f32, d_perm_tok, d_x_perm, total_pairs, n_embd);
    }

    const size_t w_stride   = (size_t)n_inter * n_embd;
    const size_t sc_stride  = (size_t)(n_inter >> 7) * (n_embd >> 7);

    // 4. Loop over active experts using double-buffered FP8->FP16 dequant + Volta FP16 Tensor Core GEMMs!
    int rc = 0;
    for (int e = 0; e < n_experts; ++e) {
        const int cnt = counts[e];
        if (cnt == 0) continue;
        const int off = offsets[e];

        const uint8_t* Wg = W_gate_all + (size_t)e * w_stride;
        const float*   Sg = S_gate_all + (size_t)e * sc_stride;
        const uint8_t* Wu = W_up_all   + (size_t)e * w_stride;
        const float*   Su = S_up_all   + (size_t)e * sc_stride;
        const uint8_t* Wd = W_down_all + (size_t)e * w_stride;
        const float*   Sd = S_down_all + (size_t)e * sc_stride;

        const half* x_e    = d_x_perm    + (size_t)off * n_embd;
        float*      g_e    = d_gate_buf  + (size_t)off * n_inter;
        float*      u_e    = d_up_buf    + (size_t)off * n_inter;
        half*       int_e  = d_inter_f16 + (size_t)off * n_inter;
        float*      out_e  = d_down_perm + (size_t)off * n_embd;

        // Prefetch W_gate -> slot 0, W_up -> slot 1
        if (orlm_cuda_dequant_wait_compute(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_fp8_b128_dequant_to_f16(ctx, Wg, Sg, d_w_deq0, n_inter, n_embd, 1) != 0) { rc = -1; break; }
        if (orlm_cuda_dequant_wait_compute(ctx, 1) != 0) { rc = -1; break; }
        if (orlm_fp8_b128_dequant_to_f16(ctx, Wu, Su, d_w_deq1, n_inter, n_embd, 1) != 0) { rc = -1; break; }

        if (orlm_cuda_compute_wait_dequant(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_gemm_f16_tc(ctx, x_e, d_w_deq0, g_e, cnt, n_inter, n_embd, 0) != 0) { rc = -1; break; }

        // Overlap W_down dequant into slot 0 while computing W_up GEMM!
        if (orlm_cuda_dequant_wait_compute(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_fp8_b128_dequant_to_f16(ctx, Wd, Sd, d_w_deq0, n_embd, n_inter, 1) != 0) { rc = -1; break; }

        if (orlm_cuda_compute_wait_dequant(ctx, 1) != 0) { rc = -1; break; }
        if (orlm_gemm_f16_tc(ctx, x_e, d_w_deq1, u_e, cnt, n_inter, n_embd, 0) != 0) { rc = -1; break; }

        if (orlm_swiglu(ctx, g_e, u_e, nullptr, int_e, nullptr, cnt, n_inter) != 0) { rc = -1; break; }

        if (orlm_cuda_compute_wait_dequant(ctx, 0) != 0) { rc = -1; break; }
        if (orlm_gemm_f16_tc(ctx, int_e, d_w_deq0, out_e, cnt, n_embd, n_inter, 0) != 0) { rc = -1; break; }
    }

    if (rc == 0) {
        // 5. Deterministic weighted scatter-reduce!
        size_t total = (size_t)M * n_embd;
        k_moe_scatter_reduce<<<(unsigned int)((total + 255) / 256), 256, 0, s>>>(
            d_down_perm, d_tok_to_pos, topk_weights_dev, out_f32, M, top_k, n_embd);
    }
    free(h_buf);
    if (rc != 0) return -1;
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_shared_expert_add(orlm_cuda_ctx_t* ctx, const float* shared_out, const float* shared_gate_logit, float* out_inout, int M, int hidden_size) {
    size_t total = (size_t)M * hidden_size;
    k_shared_expert_add<<<(unsigned int)((total + 255) / 256), 256, 0, ctx->compute_stream>>>(shared_out, shared_gate_logit, out_inout, M, hidden_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_bf16_gate_up_swiglu(orlm_cuda_ctx_t* ctx, const uint16_t* W_gate, const uint16_t* W_up, const float* x_f32, float* out_f32, int M, int N, int K) {
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_bf16_gate_up_swiglu(ctx, W_gate, W_up, x_f32 + (size_t)off * K, out_f32 + (size_t)off * N, c, N, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if ((K & 511) == 0) {
        switch (M) {
            case 1: k_bf16_gate_up_swiglu_h2<1><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 2: k_bf16_gate_up_swiglu_h2<2><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 3: k_bf16_gate_up_swiglu_h2<3><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 4: k_bf16_gate_up_swiglu_h2<4><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 5: k_bf16_gate_up_swiglu_h2<5><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
            case 6: k_bf16_gate_up_swiglu_h2<6><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    switch (M) {
        case 1: k_bf16_gate_up_swiglu<1><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 2: k_bf16_gate_up_swiglu<2><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 3: k_bf16_gate_up_swiglu<3><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 4: k_bf16_gate_up_swiglu<4><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 5: k_bf16_gate_up_swiglu<5><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
        case 6: k_bf16_gate_up_swiglu<6><<<grid, block, 0, s>>>(W_gate, W_up, x_f32, out_f32, N, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_moe_router_and_shared_gate(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_router,
    const uint16_t* W_shared_gate,
    const float* x_f32,
    float* router_logits,
    float* shared_gate_logit,
    int M, int n_experts, int K)
{
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_moe_router_and_shared_gate(
                ctx, W_router, W_shared_gate, x_f32 + (size_t)off * K,
                router_logits + (size_t)off * n_experts, shared_gate_logit + off,
                c, n_experts, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    const int n_total = n_experts + 1;
    switch (M) {
        case 1: k_moe_router_and_shared_gate<1><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 2: k_moe_router_and_shared_gate<2><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 3: k_moe_router_and_shared_gate<3><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 4: k_moe_router_and_shared_gate<4><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 5: k_moe_router_and_shared_gate<5><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
        case 6: k_moe_router_and_shared_gate<6><<<n_total, 256, 0, s>>>(W_router, W_shared_gate, x_f32, router_logits, shared_gate_logit, n_experts, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_bf16_gemv_gated_add(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    const float* x_f32,
    const float* gate_logit,
    float* y_inout,
    int M, int N, int K)
{
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_bf16_gemv_gated_add(
                ctx, W_bf16, x_f32 + (size_t)off * K, gate_logit + off,
                y_inout + (size_t)off * N, c, N, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    dim3 grid((N + 7) / 8); // R=2 -> 8 rows/CTA -> 256 CTAs for N=2048!
    switch (M) {
        case 1: k_bf16_gemv_h2_gated_add<1, 2><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 2: k_bf16_gemv_h2_gated_add<2, 2><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 3: k_bf16_gemv_h2_gated_add<3, 2><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 4: k_bf16_gemv_h2_gated_add<4, 2><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 5: k_bf16_gemv_h2_gated_add<5, 2><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
        case 6: k_bf16_gemv_h2_gated_add<6, 2><<<grid, block, 0, s>>>(W_bf16, x_f32, gate_logit, y_inout, N, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_b128_gemv_gated_add(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* S_fp8,
    const float* x_f32,
    const float* gate_logit,
    float* y_inout,
    int M, int N, int K)
{
    if (M > 6) {
        for (int off = 0; off < M; off += 6) {
            int c = (M - off < 6) ? (M - off) : 6;
            int rc = orlm_fp8_b128_gemv_gated_add(
                ctx, W_fp8, S_fp8, x_f32 + (size_t)off * K, gate_logit + off,
                y_inout + (size_t)off * N, c, N, K);
            if (rc != 0) return rc;
        }
        return 0;
    }
    cudaStream_t s = ctx->compute_stream;
    dim3 block(32, 4);
    dim3 grid((N + 7) / 8); // R=2 -> 256 CTAs for N=2048!
    switch (M) {
        case 1: k_fp8_b128_gemv_h2_gated_add<1, 2><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 2: k_fp8_b128_gemv_h2_gated_add<2, 2><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 3: k_fp8_b128_gemv_h2_gated_add<3, 2><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 4: k_fp8_b128_gemv_h2_gated_add<4, 2><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 5: k_fp8_b128_gemv_h2_gated_add<5, 2><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
        case 6: k_fp8_b128_gemv_h2_gated_add<6, 2><<<grid, block, 0, s>>>(W_fp8, S_fp8, x_f32, gate_logit, y_inout, N, K); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
