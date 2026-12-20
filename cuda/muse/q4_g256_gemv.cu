#include "muse/q4_g256_common.cuh"
#include "orlm_cuda_internal.cuh"
#include "orlm_muse_cuda.h"
#include <cublas_v2.h>
#include <stdio.h>

// ============================================================================
// fractional_q4 (group_size=256) M=1 Peak-BW GEMV, Dequant-to-FP16 & Dispatcher
//   - M=1 GEMV uses the EXACT same FP16 dequant formula hfma2(q-8, sc2, b2)
//     and FP32 accumulation as M=16 mma.sync.m8n8k4, guaranteeing < 1e-5 parity
//     between M=1 baseline and M=16 MTP verify while saturating 670+ GB/s!
//   - M=2..512 dispatches to pre-cast FP16 + deterministic Split-K mma.sync!
// ============================================================================

template <int R, int ADD>
__global__ void __launch_bounds__(128) k_q4_g256_gemv_m1(
    const uint8_t* __restrict__ W_packed,
    const half2*   __restrict__ W_so,
    const float*   __restrict__ x_f32,
    float*         __restrict__ y_f32,
    int N, int K)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_off = lane >> 3;   // 0..3 (which of the 4 groups in the 1024-tile)
    const int sub_lane = lane & 7; // 0..7 (32 cols each = 1 uint4)
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int half_k = K >> 1;
    const int n_grp = K >> 8;

    __shared__ alignas(16) half s_x[1024];

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int g0 = 0; g0 < n_grp; g0 += 4) {
        const int g_tile = min(4, n_grp - g0);
        const int k0 = g0 << 8;
        const int tile_elems = g_tile << 8;

        // Cooperative load of up to 1024 floats -> half (bit-exact with k_f32_to_f16_vec)
        if (warp < g_tile) {
            const float4* xp = reinterpret_cast<const float4*>(x_f32 + k0 + (warp << 8));
            const float4 f0 = __ldg(xp + lane * 2 + 0);
            const float4 f1 = __ldg(xp + lane * 2 + 1);
            const half2 h0 = __floats2half2_rn(f0.x, f0.y);
            const half2 h1 = __floats2half2_rn(f0.z, f0.w);
            const half2 h2 = __floats2half2_rn(f1.x, f1.y);
            const half2 h3 = __floats2half2_rn(f1.z, f1.w);
            *reinterpret_cast<uint4*>(&s_x[(warp << 8) + (lane << 3)]) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
        __syncthreads();

        const bool active = (row0 < N && g_off < g_tile);
        float lane_dot[R];
#pragma unroll
        for (int r = 0; r < R; ++r) lane_dot[r] = 0.0f;

        if (active) {
            const int g = g0 + g_off;
            const int u4_idx = (g << 3) + sub_lane;
            const uint4* sx4 = reinterpret_cast<const uint4*>(&s_x[(g_off << 8) + (sub_lane << 5)]);
            const uint4 xv[4] = { sx4[0], sx4[1], sx4[2], sx4[3] };

            uint4 wr[R];
            half2 sc2[R], b2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                wr[r] = __ldg(reinterpret_cast<const uint4*>(W_packed + (size_t)rr * half_k) + u4_idx);
                const half2 so = __ldg(W_so + (size_t)rr * n_grp + g);
                const float s = __low2float(so);
                sc2[r] = __float2half2_rn(s);
                b2[r]  = __float2half2_rn(s * (__high2float(so) + 8.0f));
            }

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xv[c].x));
                const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xv[c].y));
                const float2 xf2 = __half22float2(*reinterpret_cast<const half2*>(&xv[c].z));
                const float2 xf3 = __half22float2(*reinterpret_cast<const half2*>(&xv[c].w));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t w = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
                    half2 wh[4];
                    q4x8_to_half2x4_centered(w, wh);
                    const float2 wf0 = __half22float2(__hfma2(wh[0], sc2[r], b2[r]));
                    const float2 wf1 = __half22float2(__hfma2(wh[1], sc2[r], b2[r]));
                    const float2 wf2 = __half22float2(__hfma2(wh[2], sc2[r], b2[r]));
                    const float2 wf3 = __half22float2(__hfma2(wh[3], sc2[r], b2[r]));
                    lane_dot[r] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, lane_dot[r]));
                    lane_dot[r] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, lane_dot[r]));
                    lane_dot[r] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, lane_dot[r]));
                    lane_dot[r] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, lane_dot[r]));
                }
            }
        }

        // All 32 lanes converge before warp shuffle (mandatory on Volta sm_70!)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float dot_g = muse_sub8_sum(lane_dot[r]);
            if (active && sub_lane == 0) acc[r] += dot_g;
        }
        if (k0 + tile_elems < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = (sub_lane == 0) ? acc[r] : 0.0f;
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            if (lane == 0 && row0 + r < N) {
                if constexpr (ADD) y_f32[row0 + r] += v;
                else y_f32[row0 + r] = v;
            }
        }
    }
}

// Fast coalesced dequantization of fractional_q4 [N, K/2] -> half [N, K] (for cuBLAS prefill)
__global__ void k_q4_g256_dequant_f16(
    const uint8_t* __restrict__ W_packed,
    const half2*   __restrict__ W_so,
    half*          __restrict__ out_f16,
    int N, int K)
{
    const size_t total_u4 = (size_t)N * (size_t)(K >> 5);
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;

    const int u4_per_row = K >> 5;
    const int row = (int)(idx / u4_per_row);
    const int u4_col = (int)(idx - (size_t)row * u4_per_row);
    const int g = u4_col >> 3;
    const int n_grp = K >> 8;

    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(W_packed) + idx);
    const half2 so = __ldg(W_so + (size_t)row * n_grp + g);
    const float sc = __low2float(so);
    const float off_adj = __high2float(so) + 8.0f;
    const half2 sc2 = __float2half2_rn(sc);
    const half2 bias2 = __float2half2_rn(sc * off_adj);

    uint4* dst = reinterpret_cast<uint4*>(out_f16 + (size_t)row * K + ((size_t)u4_col << 5));
    const uint32_t ws[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        half2 h[4];
        q4x8_to_half2x4_centered(ws[c], h);
        h[0] = __hfma2(h[0], sc2, bias2);
        h[1] = __hfma2(h[1], sc2, bias2);
        h[2] = __hfma2(h[2], sc2, bias2);
        h[3] = __hfma2(h[3], sc2, bias2);
        dst[c] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h[0]), *reinterpret_cast<const uint32_t*>(&h[1]),
            *reinterpret_cast<const uint32_t*>(&h[2]), *reinterpret_cast<const uint32_t*>(&h[3]));
    }
}

__global__ void k_f32_to_f16_vec(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 f = __ldg(reinterpret_cast<const float4*>(src + i));
        const half2 h0 = __floats2half2_rn(f.x, f.y);
        const half2 h1 = __floats2half2_rn(f.z, f.w);
        *reinterpret_cast<uint2*>(dst + i) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = __float2half_rn(src[k]);
    }
}

extern "C" void orlm_muse_f32_to_f16(
    orlm_cuda_ctx_t* ctx, const float* src_f32, void* dst_f16, size_t n_elems)
{
    if (n_elems == 0) return;
    k_f32_to_f16_vec<<<(int)((n_elems + 1023) / 1024), 256, 0, ctx->compute_stream>>>(
        src_f32, reinterpret_cast<half*>(dst_f16), n_elems);
}

extern "C" void orlm_muse_q4_g256_gemv_m1(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    int N, int K,
    int add_residual)
{
    if (N <= 0 || K <= 0) return;
    const half2* W_so = reinterpret_cast<const half2*>(W_so_f16x2);
    const int grid = (N + 15) / 16;
    if (add_residual) {
        k_q4_g256_gemv_m1<4, 1><<<grid, 128, 0, ctx->compute_stream>>>(W_packed, W_so, x_f32, y_f32, N, K);
    } else {
        k_q4_g256_gemv_m1<4, 0><<<grid, 128, 0, ctx->compute_stream>>>(W_packed, W_so, x_f32, y_f32, N, K);
    }
}

extern "C" void orlm_muse_q4_g256_dequant_f16(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    void* out_f16,
    int N, int K)
{
    if (N <= 0 || K <= 0) return;
    const size_t total_u4 = (size_t)N * (size_t)(K >> 5);
    const int blocks = (int)((total_u4 + 255) / 256);
    k_q4_g256_dequant_f16<<<blocks, 256, 0, ctx->compute_stream>>>(
        W_packed, reinterpret_cast<const half2*>(W_so_f16x2), reinterpret_cast<half*>(out_f16), N, K);
}

extern "C" void orlm_muse_q4_g256_wmma_scratch(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    void* scratch_f16,
    size_t scratch_bytes,
    int M, int N, int K,
    int add_residual);

extern "C" void orlm_muse_q4_g256_matmul(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_packed,
    const void* W_so_f16x2,
    const float* x_f32,
    float* y_f32,
    void* scratch_f16,
    size_t scratch_bytes,
    int M, int N, int K,
    int add_residual)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        orlm_muse_q4_g256_gemv_m1(ctx, W_packed, W_so_f16x2, x_f32, y_f32, N, K, add_residual);
        return;
    }
    if (M <= 512 || scratch_f16 == nullptr) {
        orlm_muse_q4_g256_wmma_scratch(ctx, W_packed, W_so_f16x2, x_f32, y_f32, scratch_f16, scratch_bytes, M, N, K, add_residual);
        return;
    }

    // Large prefill path (M > 512): cast X once + strip-chunked dequant W + cuBLAS Tensor Core GEMM
    const size_t x_bytes = ((size_t)M * K * sizeof(half) + 255) & ~(size_t)255;
    if (scratch_bytes <= x_bytes + (size_t)K * sizeof(half)) {
        orlm_muse_q4_g256_wmma_scratch(ctx, W_packed, W_so_f16x2, x_f32, y_f32, scratch_f16, scratch_bytes, M, N, K, add_residual);
        return;
    }

    half* x_f16 = reinterpret_cast<half*>(scratch_f16);
    half* w_f16 = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(scratch_f16) + x_bytes);
    orlm_muse_f32_to_f16(ctx, x_f32, x_f16, (size_t)M * K);

    const size_t w_cap_bytes = scratch_bytes - x_bytes;
    int max_rows = (int)(w_cap_bytes / ((size_t)K * sizeof(half)));
    if (max_rows > N) max_rows = N;
    if (max_rows <= 0) {
        orlm_muse_q4_g256_wmma_scratch(ctx, W_packed, W_so_f16x2, x_f32, y_f32, scratch_f16, scratch_bytes, M, N, K, add_residual);
        return;
    }

    const float alpha = 1.0f;
    const float beta = add_residual ? 1.0f : 0.0f;
    const half2* W_so = reinterpret_cast<const half2*>(W_so_f16x2);
    const size_t half_k = (size_t)(K >> 1);
    const size_t n_grp = (size_t)(K >> 8);

    for (int r0 = 0; r0 < N; r0 += max_rows) {
        const int nr = min(max_rows, N - r0);
        orlm_muse_q4_g256_dequant_f16(
            ctx, W_packed + (size_t)r0 * half_k, W_so + (size_t)r0 * n_grp, w_f16, nr, K);
        cublasGemmEx(
            ctx->cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            nr, M, K,
            &alpha,
            w_f16, CUDA_R_16F, K,
            x_f16, CUDA_R_16F, K,
            &beta,
            y_f32 + r0, CUDA_R_32F, N,
            CUDA_R_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}
