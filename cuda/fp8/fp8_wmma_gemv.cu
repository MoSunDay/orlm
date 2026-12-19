#include "fp8/fp8_common.cuh"
#include <mma.h>
#include <stdio.h>

using namespace nvcuda;

// ============================================================================
// Volta sm_70 Tensor Core (wmma m8n32k16) FP8-B128 & BF16 Multi-Row Decode GEMV
//   - Zero-LUT bit-exact FP8 E4M3FN -> FP16*(1/256) via __byte_perm + shift.
//   - Vectorized float4 cooperative X load (2 loads/thread for M<=8).
//   - FP8 uses BN=64, BK=128 (8 KB/tile, 1 Block-128 scale/tile);
//     BF16 uses BN=32, BK=128 (8 KB/tile, 10.9 KB SMEM, 56 regs -> 1,148 GB/s).
//   - Auto Grid Split-K keeps >= 160-256 CTAs active on 80 SMs for N<=4096.
// ============================================================================

static constexpr int WMMA_LD = 136; // +8 half padding eliminates SMEM bank conflicts


static __device__ __forceinline__ void load_x_tile_128_v4(
    const float* __restrict__ x_f32,
    half (*s_x)[WMMA_LD],
    int M, int K, int k_base, int warp, int lane)
{
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int m = p * 4 + warp;
        if (m < M) {
            const float4 xf = __ldg((const float4*)(x_f32 + (size_t)m * K + k_base) + lane);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            *(uint2*)(&s_x[m][lane * 4]) = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
        } else {
            *(uint2*)(&s_x[m][lane * 4]) = make_uint2(0u, 0u);
        }
    }
}

static __device__ __forceinline__ void load_w_fp8_tile_64x128(
    const uint8_t* __restrict__ W_fp8,
    half (*s_w)[WMMA_LD],
    int row0, int N, int K, int k_base, int tid)
{
    const int r_in = tid >> 3, v_in = tid & 7;
    const int k_vec = (k_base >> 4) + v_in, c0 = v_in << 4;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int rl = r_in + pass * 16;
        const int rg = (row0 + rl < N) ? (row0 + rl) : (N - 1);
        const uint4 raw = __ldg((const uint4*)(W_fp8 + (size_t)rg * K) + k_vec);
        uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
        orlm_fp8x4_to_half2x2_div256(raw.x, d0, d1);
        orlm_fp8x4_to_half2x2_div256(raw.y, d2, d3);
        orlm_fp8x4_to_half2x2_div256(raw.z, d4, d5);
        orlm_fp8x4_to_half2x2_div256(raw.w, d6, d7);
        uint4* dst4 = (uint4*)(&s_w[rl][c0]);
        dst4[0] = make_uint4(d0, d1, d2, d3);
        dst4[1] = make_uint4(d4, d5, d6, d7);
    }
}

static __device__ __forceinline__ void load_w_bf16_tile_32x128(
    const uint16_t* __restrict__ W_bf16,
    half (*s_w)[WMMA_LD],
    int row0, int N, int K, int k_base, int tid)
{
    const int r_in = tid >> 4, v_in = tid & 15;
    const int k_vec = (k_base >> 3) + v_in, c0 = v_in << 3;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int rl = r_in + pass * 8;
        const int rg = (row0 + rl < N) ? (row0 + rl) : (N - 1);
        const uint4 raw = __ldg((const uint4*)(W_bf16 + (size_t)rg * K) + k_vec);
        const half2 h0 = orlm_bf16x2_to_half2(raw.x);
        const half2 h1 = orlm_bf16x2_to_half2(raw.y);
        const half2 h2 = orlm_bf16x2_to_half2(raw.z);
        const half2 h3 = orlm_bf16x2_to_half2(raw.w);
        *(uint4*)(&s_w[rl][c0]) = make_uint4(
            *(const uint32_t*)&h0, *(const uint32_t*)&h1,
            *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    }
}

template <int STORE_MODE>
static __device__ __forceinline__ void store_val(float* dst, float val) {
    if constexpr (STORE_MODE == 2) atomicAdd(dst, val);
    else if constexpr (STORE_MODE == 1) *dst += val;
    else *dst = val;
}

template <int STORE_MODE>
static __device__ __forceinline__ void reduce4_and_store_32(
    const wmma::fragment<wmma::accumulator, 8, 32, 16, float>& c_acc,
    float* __restrict__ s_red, float* __restrict__ y_f32,
    int row0, int M, int N, int warp, int tid)
{
    wmma::store_matrix_sync(s_red + warp * 256, c_acc, 32, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < M * 32; idx += 128) {
        const int m = idx >> 5, row = row0 + (idx & 31);
        if (row < N) {
            store_val<STORE_MODE>(&y_f32[(size_t)m * N + row],
                s_red[idx] + s_red[256 + idx] + s_red[512 + idx] + s_red[768 + idx]);
        }
    }
}

template <int STORE_MODE>
static __device__ __forceinline__ void reduce2_and_store_64(
    const wmma::fragment<wmma::accumulator, 8, 32, 16, float>& c_acc,
    float* __restrict__ s_red, float* __restrict__ y_f32,
    int row0, int M, int N, int warp, int tid)
{
    wmma::store_matrix_sync(s_red + warp * 256, c_acc, 32, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < M * 64; idx += 128) {
        const int m = idx >> 6, c = idx & 63, row = row0 + c;
        if (row < N) {
            const int sub = (m << 5) | (c & 31);
            const int base = (c >> 5) * 512;
            store_val<STORE_MODE>(&y_f32[(size_t)m * N + row],
                s_red[base + sub] + s_red[base + 256 + sub]);
        }
    }
}

static __device__ __forceinline__ void run_fp8_bn64_loop(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ scales,
    const float* __restrict__ x_f32, half (*s_x)[WMMA_LD], half (*s_w)[WMMA_LD],
    wmma::fragment<wmma::accumulator, 8, 32, 16, float>& c_acc,
    int row0, int M, int N, int K, int kb_start, int kb_end, int tid, int warp, int lane)
{
    const float* sc_row = scales + (size_t)(row0 >> 7) * (K >> 7);
    const int w_row_off = (warp >> 1) * 32;
    const int w_k_off   = (warp & 1) * 64;
    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int k_base = kb << 7;
        load_x_tile_128_v4(x_f32, s_x, M, K, k_base, warp, lane);
        load_w_fp8_tile_64x128(W_fp8, s_w, row0, N, K, k_base, tid);
        __syncthreads();
        const float sc256 = sc_row[kb] * 256.0f;
        wmma::fragment<wmma::accumulator, 8, 32, 16, float> c_tile;
        wmma::fill_fragment(c_tile, 0.0f);
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &s_x[0][w_k_off + ks], WMMA_LD);
            wmma::load_matrix_sync(bf, &s_w[w_row_off][w_k_off + ks], WMMA_LD);
            wmma::mma_sync(c_tile, af, bf, c_tile);
        }
#pragma unroll
        for (int i = 0; i < c_acc.num_elements; ++i) c_acc.x[i] += c_tile.x[i] * sc256;
        __syncthreads();
    }
}

static __device__ __forceinline__ void run_bf16_bn32_loop(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32, half (*s_x)[WMMA_LD], half (*s_w)[WMMA_LD],
    wmma::fragment<wmma::accumulator, 8, 32, 16, float>& c_acc,
    int row0, int M, int N, int K, int kb_start, int kb_end, int tid, int warp, int lane)
{
    const int kw = warp * 32;
    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int k_base = kb << 7;
        load_x_tile_128_v4(x_f32, s_x, M, K, k_base, warp, lane);
        load_w_bf16_tile_32x128(W_bf16, s_w, row0, N, K, k_base, tid);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &s_x[0][kw + ks], WMMA_LD);
            wmma::load_matrix_sync(bf, &s_w[0][kw + ks], WMMA_LD);
            wmma::mma_sync(c_acc, af, bf, c_acc);
        }
        __syncthreads();
    }
}

template <int STORE_MODE>
__global__ void k_fp8_b128_wmma_bn64(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ scales,
    const float* __restrict__ x_f32, float* __restrict__ y_f32,
    int M, int N, int K, int kb_per_split)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * 64;
    const int n_kb = K >> 7, kb0 = (int)blockIdx.y * kb_per_split, kb1 = min(n_kb, kb0 + kb_per_split);
    if (row0 >= N || kb0 >= kb1) return;
    __shared__ alignas(16) half s_x[8][WMMA_LD];
    __shared__ alignas(16) half s_w[64][WMMA_LD];
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> c_acc;
    wmma::fill_fragment(c_acc, 0.0f);
    run_fp8_bn64_loop(W_fp8, scales, x_f32, s_x, s_w, c_acc, row0, M, N, K, kb0, kb1, tid, warp, lane);
    reduce2_and_store_64<STORE_MODE>(c_acc, reinterpret_cast<float*>(&s_w[0][0]), y_f32, row0, M, N, warp, tid);
}

template <int STORE_MODE>
__global__ void k_bf16_wmma_bn32(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32, float* __restrict__ y_f32,
    int M, int N, int K, int kb_per_split)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * 32;
    const int n_kb = K >> 7, kb0 = (int)blockIdx.y * kb_per_split, kb1 = min(n_kb, kb0 + kb_per_split);
    if (row0 >= N || kb0 >= kb1) return;
    __shared__ alignas(16) half s_x[8][WMMA_LD];
    __shared__ alignas(16) half s_w[32][WMMA_LD];
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> c_acc;
    wmma::fill_fragment(c_acc, 0.0f);
    run_bf16_bn32_loop(W_bf16, x_f32, s_x, s_w, c_acc, row0, M, N, K, kb0, kb1, tid, warp, lane);
    reduce4_and_store_32<STORE_MODE>(c_acc, reinterpret_cast<float*>(&s_w[0][0]), y_f32, row0, M, N, warp, tid);
}

// Pure BF16 4-matrix WMMA (10.9 KB SMEM, 56 regs -> 8 CTAs/SM -> 1,148 GB/s!)
__global__ void k_bf16_wmma_multi4(
    const float* __restrict__ x_f32,
    const uint16_t* W0, float* Y0, int N0, int b0,
    const uint16_t* W1, float* Y1, int N1, int b1,
    const uint16_t* W2, float* Y2, int N2, int b2,
    const uint16_t* W3, float* Y3, int N3,
    int M, int K)
{
    const int bx = blockIdx.x;
    const uint16_t* W; float* Y; int N, lbx;
    if (bx < b0)                { W = W0; Y = Y0; N = N0; lbx = bx; }
    else if (bx < b0 + b1)      { W = W1; Y = Y1; N = N1; lbx = bx - b0; }
    else if (bx < b0 + b1 + b2) { W = W2; Y = Y2; N = N2; lbx = bx - b0 - b1; }
    else                        { W = W3; Y = Y3; N = N3; lbx = bx - b0 - b1 - b2; }
    const int row0 = lbx * 32;
    if (row0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ alignas(16) half s_x[8][WMMA_LD];
    __shared__ alignas(16) half s_w[32][WMMA_LD];
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> c_acc;
    wmma::fill_fragment(c_acc, 0.0f);
    run_bf16_bn32_loop(W, x_f32, s_x, s_w, c_acc, row0, M, N, K, 0, K >> 7, tid, warp, lane);
    reduce4_and_store_32<0>(c_acc, reinterpret_cast<float*>(&s_w[0][0]), Y, row0, M, N, warp, tid);
}

// Mixed FP8-B128 (BN=64) + BF16 (BN=32) 4-matrix WMMA in ONE launch!
__global__ void k_mixed_wmma_multi4(
    const float* __restrict__ x_f32,
    const void* W0, const float* S0, float* Y0, int N0, int b0,
    const void* W1, const float* S1, float* Y1, int N1, int b1,
    const void* W2, const float* S2, float* Y2, int N2, int b2,
    const void* W3, const float* S3, float* Y3, int N3,
    int M, int K)
{
    const int bx = blockIdx.x;
    const void* W; const float* S; float* Y; int N, lbx;
    if (bx < b0)                { W = W0; S = S0; Y = Y0; N = N0; lbx = bx; }
    else if (bx < b0 + b1)      { W = W1; S = S1; Y = Y1; N = N1; lbx = bx - b0; }
    else if (bx < b0 + b1 + b2) { W = W2; S = S2; Y = Y2; N = N2; lbx = bx - b0 - b1; }
    else                        { W = W3; S = S3; Y = Y3; N = N3; lbx = bx - b0 - b1 - b2; }
    const bool is_fp8 = (S != nullptr);
    const int row0 = lbx * (is_fp8 ? 64 : 32);
    if (row0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ alignas(16) half s_x[8][WMMA_LD];
    __shared__ alignas(16) half s_w[64][WMMA_LD];
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> c_acc;
    wmma::fill_fragment(c_acc, 0.0f);
    if (is_fp8) {
        run_fp8_bn64_loop((const uint8_t*)W, S, x_f32, s_x, s_w, c_acc, row0, M, N, K, 0, K >> 7, tid, warp, lane);
        reduce2_and_store_64<0>(c_acc, reinterpret_cast<float*>(&s_w[0][0]), Y, row0, M, N, warp, tid);
    } else {
        run_bf16_bn32_loop((const uint16_t*)W, x_f32, s_x, s_w, c_acc, row0, M, N, K, 0, K >> 7, tid, warp, lane);
        reduce4_and_store_32<0>(c_acc, reinterpret_cast<float*>(&s_w[0][0]), Y, row0, M, N, warp, tid);
    }
}

static inline int choose_split_k(int nb, int n_kb) {
    if (nb >= 200 || n_kb < 8) return 1;
    if (nb >= 100) return (n_kb >= 8) ? 2 : 1;
    if (nb >= 48)  return (n_kb >= 16) ? 4 : 2;
    return (n_kb >= 16) ? 8 : 4;
}

extern "C" {

int orlm_fp8_b128_wmma_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint8_t* W_fp8, const float* scales_f32,
    const float* x_f32, float* y_f32,
    int M, int N, int K, int add_to_y)
{
    if ((K & 127) != 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    const int nb = (N + 63) / 64, n_kb = K >> 7;
    const int split_k = choose_split_k(nb, n_kb);
    const int kb_per = (n_kb + split_k - 1) / split_k;
    dim3 grid(nb, split_k);
    if (split_k > 1 && !add_to_y) cudaMemsetAsync(y_f32, 0, (size_t)M * N * sizeof(float), s);
    for (int off = 0; off < M; off += 8) {
        const int c = (M - off < 8) ? (M - off) : 8;
        if (split_k > 1) k_fp8_b128_wmma_bn64<2><<<grid, 128, 0, s>>>(W_fp8, scales_f32, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, kb_per);
        else if (add_to_y) k_fp8_b128_wmma_bn64<1><<<grid, 128, 0, s>>>(W_fp8, scales_f32, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, kb_per);
        else k_fp8_b128_wmma_bn64<0><<<grid, 128, 0, s>>>(W_fp8, scales_f32, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, kb_per);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_bf16_wmma_gemv(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* W_bf16,
    const float* x_f32, float* y_f32,
    int M, int N, int K, int add_to_y)
{
    if ((K & 127) != 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    const int nb = (N + 31) / 32, n_kb = K >> 7;
    const int split_k = choose_split_k(nb, n_kb);
    const int kb_per = (n_kb + split_k - 1) / split_k;
    dim3 grid(nb, split_k);
    if (split_k > 1 && !add_to_y) cudaMemsetAsync(y_f32, 0, (size_t)M * N * sizeof(float), s);
    for (int off = 0; off < M; off += 8) {
        const int c = (M - off < 8) ? (M - off) : 8;
        if (split_k > 1) k_bf16_wmma_bn32<2><<<grid, 128, 0, s>>>(W_bf16, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, kb_per);
        else if (add_to_y) k_bf16_wmma_bn32<1><<<grid, 128, 0, s>>>(W_bf16, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, kb_per);
        else k_bf16_wmma_bn32<0><<<grid, 128, 0, s>>>(W_bf16, x_f32 + (size_t)off * K, y_f32 + (size_t)off * N, c, N, K, kb_per);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_fp8_bf16_wmma_multi4(
    orlm_cuda_ctx_t* ctx,
    const float* x_f32,
    const void* W0, const float* S0, float* Y0, int N0,
    const void* W1, const float* S1, float* Y1, int N1,
    const void* W2, const float* S2, float* Y2, int N2,
    const void* W3, const float* S3, float* Y3, int N3,
    int M, int K)
{
    if ((K & 127) != 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    const bool any_fp8 = (S0 != nullptr) || (S1 != nullptr) || (S2 != nullptr) || (S3 != nullptr);
    if (!any_fp8) {
        const int b0 = (N0 > 0) ? ((N0 + 31) / 32) : 0;
        const int b1 = (N1 > 0) ? ((N1 + 31) / 32) : 0;
        const int b2 = (N2 > 0) ? ((N2 + 31) / 32) : 0;
        const int b3 = (N3 > 0) ? ((N3 + 31) / 32) : 0;
        const int total_b = b0 + b1 + b2 + b3;
        if (total_b == 0) return 0;
        for (int off = 0; off < M; off += 8) {
            const int c = (M - off < 8) ? (M - off) : 8;
            k_bf16_wmma_multi4<<<total_b, 128, 0, s>>>(
                x_f32 + (size_t)off * K,
                (const uint16_t*)W0, Y0 ? (Y0 + (size_t)off * N0) : nullptr, N0, b0,
                (const uint16_t*)W1, Y1 ? (Y1 + (size_t)off * N1) : nullptr, N1, b1,
                (const uint16_t*)W2, Y2 ? (Y2 + (size_t)off * N2) : nullptr, N2, b2,
                (const uint16_t*)W3, Y3 ? (Y3 + (size_t)off * N3) : nullptr, N3, c, K);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    const int b0 = (N0 > 0) ? ((N0 + (S0 ? 63 : 31)) / (S0 ? 64 : 32)) : 0;
    const int b1 = (N1 > 0) ? ((N1 + (S1 ? 63 : 31)) / (S1 ? 64 : 32)) : 0;
    const int b2 = (N2 > 0) ? ((N2 + (S2 ? 63 : 31)) / (S2 ? 64 : 32)) : 0;
    const int b3 = (N3 > 0) ? ((N3 + (S3 ? 63 : 31)) / (S3 ? 64 : 32)) : 0;
    const int total_b = b0 + b1 + b2 + b3;
    if (total_b == 0) return 0;
    for (int off = 0; off < M; off += 8) {
        const int c = (M - off < 8) ? (M - off) : 8;
        k_mixed_wmma_multi4<<<total_b, 128, 0, s>>>(
            x_f32 + (size_t)off * K,
            W0, S0, Y0 ? (Y0 + (size_t)off * N0) : nullptr, N0, b0,
            W1, S1, Y1 ? (Y1 + (size_t)off * N1) : nullptr, N1, b1,
            W2, S2, Y2 ? (Y2 + (size_t)off * N2) : nullptr, N2, b2,
            W3, S3, Y3 ? (Y3 + (size_t)off * N3) : nullptr, N3, c, K);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
