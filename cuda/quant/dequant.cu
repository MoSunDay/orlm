#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include "quant_tables.cuh"
#include <stdio.h>

// ============================================================================
// Fast coalesced dequantization kernels -> FP16 (for Volta Tensor Core GEMM)
// Each block/warp unpacks contiguous superblocks (256 elems) or 32-elem blocks.
// ============================================================================

template <typename DST_T>
__device__ __forceinline__ DST_T cast_f32(float v);

template <>
__device__ __forceinline__ half cast_f32<half>(float v) { return __float2half(v); }

template <>
__device__ __forceinline__ float cast_f32<float>(float v) { return v; }

template <typename DST_T>
__device__ __forceinline__ void deq_block_q8_0(const block_q8_0* blk, DST_T* out, int tid) {
    // 32 threads per block of 32 elements
    float d = __half2float(blk->d);
    out[tid] = cast_f32<DST_T>(d * (float)blk->qs[tid]);
}

template <typename DST_T>
__device__ __forceinline__ void deq_block_q3_K(const block_q3_K* blk, DST_T* out, int tid) {
    // 64 threads per superblock of 256 elements (4 elems/thread)
    const int r = tid / 4;
    const int t = r / 2;
    const int is0 = r % 2;
    const int l0 = 16 * is0 + 4 * (tid % 4);
    const int n = t / 4;
    const int j = t - 4 * n;

    uint8_t m = 1u << (4 * n + j);
    int is = 8 * n + 2 * j + is0;
    int shift = 2 * j;

    int8_t us = is <  4 ? (blk->scales[is - 0] & 0xF) | (((blk->scales[is + 8] >> 0) & 3) << 4) :
                is <  8 ? (blk->scales[is - 0] & 0xF) | (((blk->scales[is + 4] >> 2) & 3) << 4) :
                is < 12 ? (blk->scales[is - 8] >>  4) | (((blk->scales[is + 0] >> 4) & 3) << 4) :
                          (blk->scales[is - 8] >>  4) | (((blk->scales[is - 4] >> 6) & 3) << 4);
    float dl = __half2float(blk->d) * (float)(us - 32);

    DST_T* y = out + 128 * n + 32 * j;
    const uint8_t* q = blk->qs + 32 * n;
    const uint8_t* hm = blk->hmask;

#pragma unroll
    for (int l = l0; l < l0 + 4; ++l) {
        y[l] = cast_f32<DST_T>(dl * (float)((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}

template <typename DST_T>
__device__ __forceinline__ void deq_block_q4_K(const block_q4_K* blk, DST_T* out, int tid) {
    // 32 threads per superblock of 256 elements (8 elems/thread)
    const int il = tid / 8; // 0..3
    const int ir = tid % 8; // 0..7
    const int is = 2 * il;
    DST_T* y = out + 64 * il + 4 * ir;

    const float dall = __low2float(blk->dm);
    const float dmin = __high2float(blk->dm);
    const uint8_t* q = blk->qs + 32 * il + 4 * ir;

    uint8_t sc1, m1_u, sc2, m2_u;
    orlm_get_scale_min_k4(is + 0, blk->scales, sc1, m1_u);
    orlm_get_scale_min_k4(is + 1, blk->scales, sc2, m2_u);
    const float d1 = dall * sc1, m1 = dmin * m1_u;
    const float d2 = dall * sc2, m2 = dmin * m2_u;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint8_t b = q[l];
        y[l +  0] = cast_f32<DST_T>(d1 * (float)(b & 0xF) - m1);
        y[l + 32] = cast_f32<DST_T>(d2 * (float)(b >>  4) - m2);
    }
}

template <typename DST_T>
__device__ __forceinline__ void deq_block_q5_K(const block_q5_K* blk, DST_T* out, int tid) {
    // 64 threads per superblock of 256 elements (4 elems/thread)
    const int il = tid / 16; // 0..3
    const int ir = tid % 16; // 0..15
    const int is = 2 * il;
    DST_T* y = out + 64 * il + 2 * ir;

    const float dall = __low2float(blk->dm);
    const float dmin = __high2float(blk->dm);
    const uint8_t* ql = blk->qs + 32 * il + 2 * ir;
    const uint8_t* qh = blk->qh + 2 * ir;

    uint8_t sc1, m1_u, sc2, m2_u;
    orlm_get_scale_min_k4(is + 0, blk->scales, sc1, m1_u);
    orlm_get_scale_min_k4(is + 1, blk->scales, sc2, m2_u);
    const float d1 = dall * sc1, m1 = dmin * m1_u;
    const float d2 = dall * sc2, m2 = dmin * m2_u;

    uint8_t hm = 1u << (2 * il);
    y[ 0] = cast_f32<DST_T>(d1 * (float)((ql[0] & 0xF) + ((qh[0] & hm) ? 16 : 0)) - m1);
    y[ 1] = cast_f32<DST_T>(d1 * (float)((ql[1] & 0xF) + ((qh[1] & hm) ? 16 : 0)) - m1);
    hm <<= 1;
    y[32] = cast_f32<DST_T>(d2 * (float)((ql[0] >>  4) + ((qh[0] & hm) ? 16 : 0)) - m2);
    y[33] = cast_f32<DST_T>(d2 * (float)((ql[1] >>  4) + ((qh[1] & hm) ? 16 : 0)) - m2);
}

template <typename DST_T>
__device__ __forceinline__ void deq_block_q6_K(const block_q6_K* blk, DST_T* out, int tid) {
    // 64 threads per superblock of 256 elements (4 elems/thread)
    const int ip = tid / 32;
    const int il = tid - 32 * ip;
    const int is = 8 * ip + il / 16;

    DST_T* y = out + 128 * ip + il;
    const float d = __half2float(blk->d);
    const uint8_t* ql = blk->ql + 64 * ip + il;
    const uint8_t  qh = blk->qh[32 * ip + il];
    const int8_t*  sc = blk->scales + is;

    y[ 0] = cast_f32<DST_T>(d * (float)sc[0] * (float)((int8_t)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
    y[32] = cast_f32<DST_T>(d * (float)sc[2] * (float)((int8_t)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
    y[64] = cast_f32<DST_T>(d * (float)sc[4] * (float)((int8_t)((ql[ 0] >>  4) | (((qh >> 4) & 3) << 4)) - 32));
    y[96] = cast_f32<DST_T>(d * (float)sc[6] * (float)((int8_t)((ql[32] >>  4) | (((qh >> 6) & 3) << 4)) - 32));
}

template <typename DST_T>
__device__ __forceinline__ void deq_block_iq4_nl(const block_iq4_nl* blk, DST_T* out, int tid) {
    // 16 threads per 32-elem block (2 elems/thread)
    const float d = __half2float(blk->d);
    uint8_t b = blk->qs[tid];
    out[tid +  0] = cast_f32<DST_T>(d * (float)c_kvalues_iq4nl[b & 0xF]);
    out[tid + 16] = cast_f32<DST_T>(d * (float)c_kvalues_iq4nl[b >>  4]);
}

template <typename DST_T>
__device__ __forceinline__ void deq_block_iq4_xs(const block_iq4_xs* blk, DST_T* out, int tid) {
    // 32 threads per 256-elem superblock (8 elems/thread)
    const int il = tid / 8; // 0..3
    const int ib = tid % 8; // 0..7
    DST_T* y = out + 32 * ib + 4 * il;
    const uint8_t* q4 = blk->qs + 16 * ib + 4 * il;
    const int ls = ((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                   (((blk->scales_h >> (2 * ib)) & 3) << 4);
    const float d = __half2float(blk->d) * (float)(ls - 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j +  0] = cast_f32<DST_T>(d * (float)c_kvalues_iq4nl[q4[j] & 0xF]);
        y[j + 16] = cast_f32<DST_T>(d * (float)c_kvalues_iq4nl[q4[j] >>  4]);
    }
}

template <typename DST_T>
__device__ __forceinline__ void deq_block_iq3_s(const block_iq3_s* blk, DST_T* out, int tid) {
    // 32 threads per 256-elem superblock (8 elems/thread)
    const int il = tid / 8; // 0..3
    const int ib = tid % 8; // 0..7
    DST_T* y = out + 32 * ib + 8 * il;
    const uint8_t* qs = blk->qs + 8 * ib;
    const uint32_t g1 = c_iq3s_grid[qs[2 * il + 0] | ((blk->qh[ib] << (8 - 2 * il)) & 256)];
    const uint32_t g2 = c_iq3s_grid[qs[2 * il + 1] | ((blk->qh[ib] << (7 - 2 * il)) & 256)];
    const uint8_t* grid1 = (const uint8_t*)&g1;
    const uint8_t* grid2 = (const uint8_t*)&g2;
    const float d = __half2float(blk->d) * (float)(1 + 2 * ((blk->scales[ib / 2] >> (4 * (ib % 2))) & 0xF));
    const uint8_t signs = blk->signs[4 * ib + il];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cast_f32<DST_T>(d * (float)grid1[j] * ((signs & c_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f));
        y[j + 4] = cast_f32<DST_T>(d * (float)grid2[j] * ((signs & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f));
    }
}

// Generic global dequant kernels (256 threads/CTA)
__global__ void k_deq_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

__global__ void k_deq_q8_0_to_f16(const block_q8_0* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b < n_blocks) deq_block_q8_0<half>(src + b, dst + b * 32, threadIdx.x & 31);
}

__global__ void k_deq_iq4_nl_to_f16(const block_iq4_nl* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 16 + (threadIdx.x >> 4);
    if (b < n_blocks) deq_block_iq4_nl<half>(src + b, dst + b * 32, threadIdx.x & 15);
}

__global__ void k_deq_q3_K_to_f16(const block_q3_K* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 6);
    if (b < n_blocks) deq_block_q3_K<half>(src + b, dst + b * 256, threadIdx.x & 63);
}

__global__ void k_deq_q4_K_to_f16(const block_q4_K* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b < n_blocks) deq_block_q4_K<half>(src + b, dst + b * 256, threadIdx.x & 31);
}

__global__ void k_deq_q5_K_to_f16(const block_q5_K* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 6);
    if (b < n_blocks) deq_block_q5_K<half>(src + b, dst + b * 256, threadIdx.x & 63);
}

__global__ void k_deq_q6_K_to_f16(const block_q6_K* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 4 + (threadIdx.x >> 6);
    if (b < n_blocks) deq_block_q6_K<half>(src + b, dst + b * 256, threadIdx.x & 63);
}

__global__ void k_deq_iq4_xs_to_f16(const block_iq4_xs* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b < n_blocks) deq_block_iq4_xs<half>(src + b, dst + b * 256, threadIdx.x & 31);
}

__global__ void k_deq_iq3_s_to_f16(const block_iq3_s* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b < n_blocks) deq_block_iq3_s<half>(src + b, dst + b * 256, threadIdx.x & 31);
}

// ============================================================================
// Quantized Embedding Lookup (supports Q4_K, Q5_K, Q6_K, Q8_0, F16, F32)
// Grid: (M, blocks_per_row), Block: 256 threads
// ============================================================================
__global__ void k_embed_q4_K(const block_q4_K* __restrict__ embd, const int32_t* __restrict__ ids,
                             float* __restrict__ out, int M, int n_embd) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = ids[m];
    int nb_row = n_embd / 256;
    const block_q4_K* row = embd + (size_t)tok * nb_row;
    float* dst = out + (size_t)m * n_embd;

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    for (int b = warp_id; b < nb_row; b += n_warps) {
        deq_block_q4_K<float>(row + b, dst + b * 256, lane);
    }
}

__global__ void k_embed_q6_K(const block_q6_K* __restrict__ embd, const int32_t* __restrict__ ids,
                             float* __restrict__ out, int M, int n_embd) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = ids[m];
    int nb_row = n_embd / 256;
    const block_q6_K* row = embd + (size_t)tok * nb_row;
    float* dst = out + (size_t)m * n_embd;

    int grp = threadIdx.x >> 6;
    int tid = threadIdx.x & 63;
    int n_grp = blockDim.x >> 6;
    for (int b = grp; b < nb_row; b += n_grp) {
        deq_block_q6_K<float>(row + b, dst + b * 256, tid);
    }
}

__global__ void k_embed_q8_0(const block_q8_0* __restrict__ embd, const int32_t* __restrict__ ids,
                             float* __restrict__ out, int M, int n_embd) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = ids[m];
    int nb_row = n_embd / 32;
    const block_q8_0* row = embd + (size_t)tok * nb_row;
    float* dst = out + (size_t)m * n_embd;

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    for (int b = warp_id; b < nb_row; b += n_warps) {
        deq_block_q8_0<float>(row + b, dst + b * 32, lane);
    }
}

__global__ void k_embed_f32(const float* __restrict__ embd, const int32_t* __restrict__ ids,
                            float* __restrict__ out, int M, int n_embd) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = ids[m];
    const float* row = embd + (size_t)tok * n_embd;
    float* dst = out + (size_t)m * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dst[i] = row[i];
    }
}

__global__ void k_embed_f16(const half* __restrict__ embd, const int32_t* __restrict__ ids,
                            float* __restrict__ out, int M, int n_embd) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = ids[m];
    const half* row = embd + (size_t)tok * n_embd;
    float* dst = out + (size_t)m * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dst[i] = __half2float(row[i]);
    }
}

__global__ void k_embed_bf16_sharded(
    const uint16_t* __restrict__ embd, const int32_t* __restrict__ ids,
    float* __restrict__ out, int M, int n_embd, int32_t vocab_offset, int32_t local_vocab) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t local_tok = ids[m] - vocab_offset;
    float* dst = out + (size_t)m * n_embd;
    if (local_tok >= 0 && local_tok < local_vocab) {
        const uint16_t* row = embd + (size_t)local_tok * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = __uint_as_float(((uint32_t)row[i]) << 16);
        }
    } else {
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = 0.0f;
        }
    }
}

__global__ void k_embed_bf16(const uint16_t* __restrict__ embd, const int32_t* __restrict__ ids,
                             float* __restrict__ out, int M, int n_embd) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = ids[m];
    const uint16_t* row = embd + (size_t)tok * n_embd;
    float* dst = out + (size_t)m * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dst[i] = __uint_as_float(((uint32_t)row[i]) << 16);
    }
}

extern "C" {

int orlm_embed_lookup(
    orlm_cuda_ctx_t* ctx,
    const void* embd_weight, int qtype,
    const int32_t* token_ids_dev,
    float* out_f32,
    int M, int n_embd)
{
    if (M <= 0) return 0;
    cudaStream_t s = ctx->compute_stream;
    switch (qtype) {
        case ORLM_TYPE_Q4_K:
            k_embed_q4_K<<<M, 256, 0, s>>>((const block_q4_K*)embd_weight, token_ids_dev, out_f32, M, n_embd);
            break;
        case ORLM_TYPE_Q6_K:
            k_embed_q6_K<<<M, 256, 0, s>>>((const block_q6_K*)embd_weight, token_ids_dev, out_f32, M, n_embd);
            break;
        case ORLM_TYPE_Q8_0:
            k_embed_q8_0<<<M, 256, 0, s>>>((const block_q8_0*)embd_weight, token_ids_dev, out_f32, M, n_embd);
            break;
        case ORLM_TYPE_F32:
            k_embed_f32<<<M, 256, 0, s>>>((const float*)embd_weight, token_ids_dev, out_f32, M, n_embd);
            break;
        case ORLM_TYPE_F16:
            k_embed_f16<<<M, 256, 0, s>>>((const half*)embd_weight, token_ids_dev, out_f32, M, n_embd);
            break;
        case ORLM_TYPE_BF16:
            k_embed_bf16<<<M, 256, 0, s>>>((const uint16_t*)embd_weight, token_ids_dev, out_f32, M, n_embd);
            break;
        default:
            fprintf(stderr, "orlm_embed_lookup: unsupported qtype %d\n", qtype);
            return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_embed_lookup_sharded(
    orlm_cuda_ctx_t* ctx,
    const void* embd_bf16,
    const int32_t* token_ids_dev,
    float* out_f32,
    int M, int n_embd,
    int32_t vocab_offset, int32_t local_vocab)
{
    if (M <= 0) return 0;
    k_embed_bf16_sharded<<<M, 256, 0, ctx->compute_stream>>>(
        (const uint16_t*)embd_bf16, token_ids_dev, out_f32, M, n_embd, vocab_offset, local_vocab);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_dequant_to_f16(
    orlm_cuda_ctx_t* ctx,
    const void* W, int qtype,
    void* dst_f16,
    int N, int K,
    int use_dequant_stream)
{
    cudaStream_t s = use_dequant_stream ? ctx->dequant_stream : ctx->compute_stream;
    size_t total = (size_t)N * (size_t)K;
    half* dst = (half*)dst_f16;

    switch (qtype) {
        case ORLM_TYPE_F32: {
            size_t grid = (total + 255) / 256;
            k_deq_f32_to_f16<<<(unsigned int)grid, 256, 0, s>>>((const float*)W, dst, total);
            break;
        }
        case ORLM_TYPE_F16: {
            if (cudaMemcpyAsync(dst, W, total * sizeof(half), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
            break;
        }
        case ORLM_TYPE_Q8_0: {
            size_t nb = total / 32;
            k_deq_q8_0_to_f16<<<(unsigned int)((nb + 7) / 8), 256, 0, s>>>((const block_q8_0*)W, dst, nb);
            break;
        }
        case ORLM_TYPE_IQ4_NL: {
            size_t nb = total / 32;
            k_deq_iq4_nl_to_f16<<<(unsigned int)((nb + 15) / 16), 256, 0, s>>>((const block_iq4_nl*)W, dst, nb);
            break;
        }
        case ORLM_TYPE_Q3_K: {
            size_t nb = total / 256;
            k_deq_q3_K_to_f16<<<(unsigned int)((nb + 3) / 4), 256, 0, s>>>((const block_q3_K*)W, dst, nb);
            break;
        }
        case ORLM_TYPE_Q4_K: {
            size_t nb = total / 256;
            k_deq_q4_K_to_f16<<<(unsigned int)((nb + 7) / 8), 256, 0, s>>>((const block_q4_K*)W, dst, nb);
            break;
        }
        case ORLM_TYPE_Q5_K: {
            size_t nb = total / 256;
            k_deq_q5_K_to_f16<<<(unsigned int)((nb + 3) / 4), 256, 0, s>>>((const block_q5_K*)W, dst, nb);
            break;
        }
        case ORLM_TYPE_Q6_K: {
            size_t nb = total / 256;
            k_deq_q6_K_to_f16<<<(unsigned int)((nb + 3) / 4), 256, 0, s>>>((const block_q6_K*)W, dst, nb);
            break;
        }
        case ORLM_TYPE_IQ4_XS: {
            size_t nb = total / 256;
            k_deq_iq4_xs_to_f16<<<(unsigned int)((nb + 7) / 8), 256, 0, s>>>((const block_iq4_xs*)W, dst, nb);
            break;
        }
        case ORLM_TYPE_IQ3_S: {
            size_t nb = total / 256;
            k_deq_iq3_s_to_f16<<<(unsigned int)((nb + 7) / 8), 256, 0, s>>>((const block_iq3_s*)W, dst, nb);
            break;
        }
        default:
            fprintf(stderr, "orlm_dequant_to_f16: unsupported qtype %d\n", qtype);
            return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Volta FP16 Tensor Core GEMM:
//   Row-major: A [M, K] (half), B [N, K] (half) -> C [M, N] (float)
//   Compute C = A @ B^T (+ C if beta_one)
//   In column-major cuBLAS terms: C^T [N, M] = B [K, N]^T @ A [K, M]
int orlm_gemm_f16_tc(
    orlm_cuda_ctx_t* ctx,
    const void* A_f16, const void* B_f16,
    float* C_f32,
    int M, int N, int K,
    int beta_one)
{
    const float alpha = 1.0f;
    const float beta  = beta_one ? 1.0f : 0.0f;
    cublasStatus_t st = cublasGemmEx(
        ctx->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B_f16, CUDA_R_16F, K,
        A_f16, CUDA_R_16F, K,
        &beta,
        C_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "orlm_gemm_f16_tc failed: status=%d M=%d N=%d K=%d\n", (int)st, M, N, K);
        return -1;
    }
    return 0;
}

} // extern "C"
