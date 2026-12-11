#include "qwen4/qwen4_common.cuh"
#include <stdio.h>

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


} // extern "C"
