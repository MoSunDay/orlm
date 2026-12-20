#include "fp8/fp8_common.cuh"
#include "orlm_tp_cuda.h"
#include <math.h>
#include <stdio.h>

// ============================================================================
// General INT4 Group-32 GEMV (M=1..9), Multi-4 Fused, Gate+Up+SwiGLU & Dequant
//   Zero-LUT PRMT+LOP3+HSUB2 nibble unpack + pre-issued uint4 wr[R] +
//   outer-M inner-R conflict-free s_x reuse -> peak HBM2 BW on Volta sm_70!
//   Layout: W_q4 [N, K/2] u8 (lo=q0+8, hi=q1+8), S_f16 [N, K/32] half.
// ============================================================================

static __device__ __forceinline__ void q4x8_to_half2x4(uint32_t w, half2 out[4]) {
    const uint32_t lo = w & 0x0F0F0F0Fu;
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    const half2 c1032 = __float2half2_rn(1032.0f);
    const uint32_t u0 = (__byte_perm(lo, hi, 0x0400u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u1 = (__byte_perm(lo, hi, 0x0501u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u2 = (__byte_perm(lo, hi, 0x0602u) & 0x00FF00FFu) | 0x64006400u;
    const uint32_t u3 = (__byte_perm(lo, hi, 0x0703u) & 0x00FF00FFu) | 0x64006400u;
    out[0] = __hsub2(*reinterpret_cast<const half2*>(&u0), c1032);
    out[1] = __hsub2(*reinterpret_cast<const half2*>(&u1), c1032);
    out[2] = __hsub2(*reinterpret_cast<const half2*>(&u2), c1032);
    out[3] = __hsub2(*reinterpret_cast<const half2*>(&u3), c1032);
}

// Load up to 1024 elements/row into transposed s_x[M_VAL][4][32] uint4 (0 bank conflicts)
template <int M_VAL>
static __device__ __forceinline__ void q4_load_x_tile(
    const float* __restrict__ x_f32, uint4 s_x[M_VAL][4][32],
    int K, int k0, int tile_k, int tid)
{
    const int n_u4 = tile_k >> 3;
    const int total = M_VAL * n_u4;
    for (int idx = tid; idx < total; idx += 128) {
        const int m = idx / n_u4;
        const int i = idx - m * n_u4;
        const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)m * K + k0);
        const float4 f0 = __ldg(xp + i * 2 + 0);
        const float4 f1 = __ldg(xp + i * 2 + 1);
        const half2 h0 = __floats2half2_rn(f0.x, f0.y);
        const half2 h1 = __floats2half2_rn(f0.z, f0.w);
        const half2 h2 = __floats2half2_rn(f1.x, f1.y);
        const half2 h3 = __floats2half2_rn(f1.z, f1.w);
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        u.z = *reinterpret_cast<const uint32_t*>(&h2);
        u.w = *reinterpret_cast<const uint32_t*>(&h3);
        s_x[m][i & 3][i >> 2] = u;
    }
}

// Pre-issued R-row parallel load + outer-M inner-R LDS sharing (R x fewer SMEM reads!)
template <int M_VAL, int R>
static __device__ __forceinline__ void q4_rows_accum(
    const uint8_t* __restrict__ W_q4, const half* __restrict__ S_f16,
    const uint4 s_x[M_VAL][4][32], int row0, int N, int half_k, int n_grp,
    int g, int lane, float acc[R][M_VAL])
{
    uint4 wr[R];
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = __ldg(reinterpret_cast<const uint4*>(W_q4 + (size_t)rr * half_k) + g);
        sc[r] = __half2float(__ldg(S_f16 + (size_t)rr * n_grp + g));
    }

    half2 da[R][M_VAL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) da[r][m] = __float2half2_rn(0.0f);

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        half2 wh[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t w = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
            q4x8_to_half2x4(w, wh[r]);
        }
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4 u = s_x[m][c][lane];
            const half2 x0 = *reinterpret_cast<const half2*>(&u.x);
            const half2 x1 = *reinterpret_cast<const half2*>(&u.y);
            const half2 x2 = *reinterpret_cast<const half2*>(&u.z);
            const half2 x3 = *reinterpret_cast<const half2*>(&u.w);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                da[r][m] = __hfma2(wh[r][0], x0, da[r][m]);
                da[r][m] = __hfma2(wh[r][1], x1, da[r][m]);
                da[r][m] = __hfma2(wh[r][2], x2, da[r][m]);
                da[r][m] = __hfma2(wh[r][3], x3, da[r][m]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const float2 f = __half22float2(da[r][m]);
            acc[r][m] += (f.x + f.y) * sc[r];
        }
}

template <int M_VAL, int R, int ADD>
__global__ void k_int4_g32_gemv(
    const uint8_t* __restrict__ W_q4, const half* __restrict__ S_f16,
    const float* __restrict__ x_f32, float* __restrict__ y_f32, int N, int K)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int half_k = K >> 1, n_grp = K >> 5;

    __shared__ alignas(16) uint4 s_x[M_VAL][4][32];
    float acc[R][M_VAL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int tile_k = min(1024, K - k0);
        q4_load_x_tile<M_VAL>(x_f32, s_x, K, k0, tile_k, tid);
        __syncthreads();

        const int g = (k0 >> 5) + lane;
        if (row0 < N && g < n_grp) {
            q4_rows_accum<M_VAL, R>(W_q4, S_f16, s_x, row0, N, half_k, n_grp, g, lane, acc);
        }
        if (k0 + 1024 < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                const float v = orlm_warp_reduce_sum(acc[r][m]);
                if (lane == 0 && (row0 + r < N)) {
                    const size_t idx = (size_t)m * N + (row0 + r);
                    if constexpr (ADD != 0) y_f32[idx] += v;
                    else                    y_f32[idx] = v;
                }
            }
        }
    }
}

template <int M_VAL, int R>
__global__ void k_int4_g32_gemv_multi4(
    const float* __restrict__ x_f32,
    const uint8_t* W0, const half* S0, float* Y0, int N0, int b0,
    const uint8_t* W1, const half* S1, float* Y1, int N1, int b1,
    const uint8_t* W2, const half* S2, float* Y2, int N2, int b2,
    const uint8_t* W3, const half* S3, float* Y3, int N3, int K)
{
    const int bx = blockIdx.x;
    const uint8_t* W; const half* S; float* Y; int N, lbx;
    if (bx < b0)                { W = W0; S = S0; Y = Y0; N = N0; lbx = bx; }
    else if (bx < b0 + b1)      { W = W1; S = S1; Y = Y1; N = N1; lbx = bx - b0; }
    else if (bx < b0 + b1 + b2) { W = W2; S = S2; Y = Y2; N = N2; lbx = bx - b0 - b1; }
    else                        { W = W3; S = S3; Y = Y3; N = N3; lbx = bx - b0 - b1 - b2; }

    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (lbx * 4 + warp) * R;
    const int half_k = K >> 1, n_grp = K >> 5;

    __shared__ alignas(16) uint4 s_x[M_VAL][4][32];
    float acc[R][M_VAL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int tile_k = min(1024, K - k0);
        q4_load_x_tile<M_VAL>(x_f32, s_x, K, k0, tile_k, tid);
        __syncthreads();

        const int g = (k0 >> 5) + lane;
        if (row0 < N && g < n_grp) {
            q4_rows_accum<M_VAL, R>(W, S, s_x, row0, N, half_k, n_grp, g, lane, acc);
        }
        if (k0 + 1024 < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                const float v = orlm_warp_reduce_sum(acc[r][m]);
                if (lane == 0 && (row0 + r < N)) Y[(size_t)m * N + (row0 + r)] = v;
            }
        }
    }
}

template <int M_VAL, int R>
__global__ void k_int4_g32_gate_up_swiglu(
    const uint8_t* __restrict__ Wg, const half* __restrict__ Sg,
    const uint8_t* __restrict__ Wu, const half* __restrict__ Su,
    const float* __restrict__ x_f32, float* __restrict__ out_f32, int N, int K)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int half_k = K >> 1, n_grp = K >> 5;

    __shared__ alignas(16) uint4 s_x[M_VAL][4][32];
    float ag[R][M_VAL], au[R][M_VAL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) { ag[r][m] = 0.0f; au[r][m] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int tile_k = min(1024, K - k0);
        q4_load_x_tile<M_VAL>(x_f32, s_x, K, k0, tile_k, tid);
        __syncthreads();

        const int g = (k0 >> 5) + lane;
        if (row0 < N && g < n_grp) {
            q4_rows_accum<M_VAL, R>(Wg, Sg, s_x, row0, N, half_k, n_grp, g, lane, ag);
            q4_rows_accum<M_VAL, R>(Wu, Su, s_x, row0, N, half_k, n_grp, g, lane, au);
        }
        if (k0 + 1024 < K) __syncthreads();
    }

    if (row0 < N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                const float gv = orlm_warp_reduce_sum(ag[r][m]);
                const float uv = orlm_warp_reduce_sum(au[r][m]);
                if (lane == 0 && (row0 + r < N)) {
                    out_f32[(size_t)m * N + (row0 + r)] = (gv / (1.0f + expf(-gv))) * uv;
                }
            }
        }
    }
}

__global__ void k_int4_g32_dequant_to_f16(
    const uint8_t* __restrict__ W_q4, const half* __restrict__ S_f16,
    half* __restrict__ dst_f16, int N, int K)
{
    const size_t total_g = (size_t)N * (size_t)(K >> 5);
    const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const uint4 rw = __ldg(reinterpret_cast<const uint4*>(W_q4) + gid);
    const half2 sc2 = __half2half2(__ldg(S_f16 + gid));
    half2* out = reinterpret_cast<half2*>(dst_f16 + gid * 32);
    const uint32_t ws[4] = { rw.x, rw.y, rw.z, rw.w };
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        half2 wh[4];
        q4x8_to_half2x4(ws[c], wh);
        out[c * 4 + 0] = __hmul2(wh[0], sc2);
        out[c * 4 + 1] = __hmul2(wh[1], sc2);
        out[c * 4 + 2] = __hmul2(wh[2], sc2);
        out[c * 4 + 3] = __hmul2(wh[3], sc2);
    }
}

template <int M_VAL, int R>
static inline void launch_i4_gemv(
    cudaStream_t s, const uint8_t* W, const half* S, const float* x, float* y, int N, int K, int add)
{
    const int nb = (N + (4 * R) - 1) / (4 * R);
    if (add) k_int4_g32_gemv<M_VAL, R, 1><<<nb, dim3(32, 4), 0, s>>>(W, S, x, y, N, K);
    else     k_int4_g32_gemv<M_VAL, R, 0><<<nb, dim3(32, 4), 0, s>>>(W, S, x, y, N, K);
}

template <int M_VAL, int R>
static inline void launch_i4_m4(
    cudaStream_t s, const float* x,
    const uint8_t* W0, const half* S0, float* Y0, int N0,
    const uint8_t* W1, const half* S1, float* Y1, int N1,
    const uint8_t* W2, const half* S2, float* Y2, int N2,
    const uint8_t* W3, const half* S3, float* Y3, int N3, int K)
{
    const int rpb = 4 * R;
    const int b0 = (N0 + rpb - 1) / rpb;
    const int b1 = N1 > 0 ? (N1 + rpb - 1) / rpb : 0;
    const int b2 = N2 > 0 ? (N2 + rpb - 1) / rpb : 0;
    const int b3 = N3 > 0 ? (N3 + rpb - 1) / rpb : 0;
    k_int4_g32_gemv_multi4<M_VAL, R><<<b0 + b1 + b2 + b3, dim3(32, 4), 0, s>>>(
        x, W0, S0, Y0, N0, b0, W1, S1, Y1, N1, b1, W2, S2, Y2, N2, b2, W3, S3, Y3, N3, K);
}

template <int M_VAL, int R>
static inline void launch_i4_sw(
    cudaStream_t s, const uint8_t* Wg, const half* Sg, const uint8_t* Wu, const half* Su,
    const float* x, float* out, int N, int K)
{
    const int nb = (N + (4 * R) - 1) / (4 * R);
    k_int4_g32_gate_up_swiglu<M_VAL, R><<<nb, dim3(32, 4), 0, s>>>(Wg, Sg, Wu, Su, x, out, N, K);
}

extern "C" int orlm_int4_g32_gemv(
    orlm_cuda_ctx_t* ctx, const uint8_t* W_q4, const void* S_f16,
    const float* x_f32, float* y_f32, int M, int N, int K, int add_to_y)
{
    if ((K & 31) != 0 || M <= 0 || N <= 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    const half* sh = (const half*)S_f16;
    for (int off = 0; off < M; ) {
        const int c = (M - off > 6) ? 6 : (M - off);
        const float* xp = x_f32 + (size_t)off * K;
        float* yp = y_f32 + (size_t)off * N;
        switch (c) {
            case 1: launch_i4_gemv<1, 4>(s, W_q4, sh, xp, yp, N, K, add_to_y); break;
            case 2: launch_i4_gemv<2, 4>(s, W_q4, sh, xp, yp, N, K, add_to_y); break;
            case 3: launch_i4_gemv<3, 2>(s, W_q4, sh, xp, yp, N, K, add_to_y); break;
            case 4: launch_i4_gemv<4, 2>(s, W_q4, sh, xp, yp, N, K, add_to_y); break;
            case 5: launch_i4_gemv<5, 2>(s, W_q4, sh, xp, yp, N, K, add_to_y); break;
            default: launch_i4_gemv<6, 2>(s, W_q4, sh, xp, yp, N, K, add_to_y); break;
        }
        off += c;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int orlm_int4_g32_gemv_multi4(
    orlm_cuda_ctx_t* ctx, const float* x_f32,
    const uint8_t* W0, const void* S0, float* Y0, int N0,
    const uint8_t* W1, const void* S1, float* Y1, int N1,
    const uint8_t* W2, const void* S2, float* Y2, int N2,
    const uint8_t* W3, const void* S3, float* Y3, int N3, int M, int K)
{
    if ((K & 31) != 0 || M <= 0 || N0 <= 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    for (int off = 0; off < M; ) {
        const int c = (M - off > 6) ? 6 : (M - off);
        const float* xp = x_f32 + (size_t)off * K;
        float* y0 = Y0 + (size_t)off * N0;
        float* y1 = Y1 ? (Y1 + (size_t)off * N1) : nullptr;
        float* y2 = Y2 ? (Y2 + (size_t)off * N2) : nullptr;
        float* y3 = Y3 ? (Y3 + (size_t)off * N3) : nullptr;
        switch (c) {
            case 1: launch_i4_m4<1, 4>(s, xp, W0, (const half*)S0, y0, N0, W1, (const half*)S1, y1, N1, W2, (const half*)S2, y2, N2, W3, (const half*)S3, y3, N3, K); break;
            case 2: launch_i4_m4<2, 4>(s, xp, W0, (const half*)S0, y0, N0, W1, (const half*)S1, y1, N1, W2, (const half*)S2, y2, N2, W3, (const half*)S3, y3, N3, K); break;
            case 3: launch_i4_m4<3, 2>(s, xp, W0, (const half*)S0, y0, N0, W1, (const half*)S1, y1, N1, W2, (const half*)S2, y2, N2, W3, (const half*)S3, y3, N3, K); break;
            case 4: launch_i4_m4<4, 2>(s, xp, W0, (const half*)S0, y0, N0, W1, (const half*)S1, y1, N1, W2, (const half*)S2, y2, N2, W3, (const half*)S3, y3, N3, K); break;
            case 5: launch_i4_m4<5, 2>(s, xp, W0, (const half*)S0, y0, N0, W1, (const half*)S1, y1, N1, W2, (const half*)S2, y2, N2, W3, (const half*)S3, y3, N3, K); break;
            default: launch_i4_m4<6, 2>(s, xp, W0, (const half*)S0, y0, N0, W1, (const half*)S1, y1, N1, W2, (const half*)S2, y2, N2, W3, (const half*)S3, y3, N3, K); break;
        }
        off += c;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int orlm_int4_g32_gate_up_swiglu(
    orlm_cuda_ctx_t* ctx, const uint8_t* Wg, const void* Sg,
    const uint8_t* Wu, const void* Su, const float* x_f32, float* out_f32, int M, int N, int K)
{
    if ((K & 31) != 0 || M <= 0 || N <= 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    for (int off = 0; off < M; ) {
        const int c = (M - off > 6) ? 6 : (M - off);
        const float* xp = x_f32 + (size_t)off * K;
        float* op = out_f32 + (size_t)off * N;
        switch (c) {
            case 1: launch_i4_sw<1, 2>(s, Wg, (const half*)Sg, Wu, (const half*)Su, xp, op, N, K); break;
            case 2: launch_i4_sw<2, 2>(s, Wg, (const half*)Sg, Wu, (const half*)Su, xp, op, N, K); break;
            case 3: launch_i4_sw<3, 2>(s, Wg, (const half*)Sg, Wu, (const half*)Su, xp, op, N, K); break;
            case 4: launch_i4_sw<4, 2>(s, Wg, (const half*)Sg, Wu, (const half*)Su, xp, op, N, K); break;
            case 5: launch_i4_sw<5, 1>(s, Wg, (const half*)Sg, Wu, (const half*)Su, xp, op, N, K); break;
            default: launch_i4_sw<6, 1>(s, Wg, (const half*)Sg, Wu, (const half*)Su, xp, op, N, K); break;
        }
        off += c;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int orlm_int4_g32_dequant_to_f16(
    orlm_cuda_ctx_t* ctx, const uint8_t* W_q4, const void* S_f16, void* dst_f16,
    int N, int K, int use_deq_stream)
{
    if ((K & 31) != 0 || N <= 0) return -1;
    cudaStream_t s = use_deq_stream ? ctx->dequant_stream : ctx->compute_stream;
    const size_t total_g = (size_t)N * (size_t)(K >> 5);
    k_int4_g32_dequant_to_f16<<<(unsigned int)((total_g + 255) / 256), 256, 0, s>>>(
        W_q4, (const half*)S_f16, (half*)dst_f16, N, K);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
