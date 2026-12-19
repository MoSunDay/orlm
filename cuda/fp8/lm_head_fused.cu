#include "fp8/fp8_common.cuh"
#include "orlm_tp_cuda.h"
#include <float.h>
#include <math.h>
#include <stdio.h>

// ============================================================================
// Volta sm_70 Fused LM-Head (FP8-B128 & BF16) + Exact Argmax & Think-Probe
// Uses proven 4-warp x R=4 (16 rows/CTA) pre-issued uint4 + outer-M inner-R
// half2 FMA inner loop -> beats unfused GEMV + argmax_think_probe at ALL M!
// ============================================================================

struct LmProbeAcc {
    float top1_v; int32_t top1_i; float top2_v, think_v, lse_m, lse_z, lse_vz;
};

static __device__ __forceinline__ LmProbeAcc lm_probe_init() {
    return { -FLT_MAX, 0, -FLT_MAX, -FLT_MAX, -FLT_MAX, 0.0f, 0.0f };
}

static __device__ __forceinline__ void lm_probe_push(LmProbeAcc& a, float v, int32_t g_idx, int32_t te_id) {
    if (v > a.top1_v || (v == a.top1_v && g_idx < a.top1_i)) {
        a.top2_v = a.top1_v; a.top1_v = v; a.top1_i = g_idx;
    } else if (v > a.top2_v) {
        a.top2_v = v;
    }
    if (g_idx == te_id) a.think_v = v;
    const float nm = fmaxf(a.lse_m, v);
    const float s1 = (a.lse_m > -1e30f && (a.lse_m - nm) > -24.0f) ? expf(a.lse_m - nm) : 0.0f;
    const float s2 = ((v - nm) > -24.0f) ? expf(v - nm) : 0.0f;
    a.lse_z = a.lse_z * s1 + s2;
    a.lse_vz = a.lse_vz * s1 + v * s2;
    a.lse_m = nm;
}

static __device__ __forceinline__ LmProbeAcc lm_probe_merge(LmProbeAcc a, LmProbeAcc b) {
    if (b.top1_v > a.top1_v || (b.top1_v == a.top1_v && b.top1_i < a.top1_i)) {
        a.top2_v = fmaxf(a.top1_v, b.top2_v); a.top1_v = b.top1_v; a.top1_i = b.top1_i;
    } else {
        a.top2_v = fmaxf(a.top2_v, b.top1_v);
    }
    a.think_v = fmaxf(a.think_v, b.think_v);
    const float nm = fmaxf(a.lse_m, b.lse_m);
    const float s1 = (a.lse_m > -1e30f && (a.lse_m - nm) > -24.0f) ? expf(a.lse_m - nm) : 0.0f;
    const float s2 = (b.lse_m > -1e30f && (b.lse_m - nm) > -24.0f) ? expf(b.lse_m - nm) : 0.0f;
    a.lse_z = a.lse_z * s1 + b.lse_z * s2;
    a.lse_vz = a.lse_vz * s1 + b.lse_vz * s2;
    a.lse_m = nm;
    return a;
}

static __device__ __forceinline__ LmProbeAcc lm_probe_warp_reduce(LmProbeAcc a, int start_off = 16) {
#pragma unroll
    for (int off = start_off; off > 0; off >>= 1) {
        LmProbeAcc b;
        b.top1_v  = __shfl_xor_sync(0xffffffff, a.top1_v, off);
        b.top1_i  = __shfl_xor_sync(0xffffffff, a.top1_i, off);
        b.top2_v  = __shfl_xor_sync(0xffffffff, a.top2_v, off);
        b.think_v = __shfl_xor_sync(0xffffffff, a.think_v, off);
        b.lse_m   = __shfl_xor_sync(0xffffffff, a.lse_m, off);
        b.lse_z   = __shfl_xor_sync(0xffffffff, a.lse_z, off);
        b.lse_vz  = __shfl_xor_sync(0xffffffff, a.lse_vz, off);
        a = lm_probe_merge(a, b);
    }
    return a;
}

// Shared block epilogue: reduce 4*R rows per CTA -> 1 orlm_vocab_probe_partial_t per row M
template <int M_VAL, int R>
static __device__ __forceinline__ void lm_block_epilogue(
    float acc[R][M_VAL], orlm_vocab_probe_partial_t* __restrict__ block_out,
    int warp, int lane, int N, int n_blocks, int32_t vocab_offset, int32_t te_id)
{
    constexpr int RPB = 4 * R;
    __shared__ float s_y[M_VAL][RPB];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const float v = orlm_warp_reduce_sum(acc[r][m]);
            if (lane == 0) s_y[m][warp * R + r] = v;
        }
    }
    __syncthreads();

    const int base_r = blockIdx.x * RPB;
    for (int m = warp; m < M_VAL; m += 4) {
        LmProbeAcc pa = lm_probe_init();
        if (lane < RPB && (base_r + lane) < N) {
            lm_probe_push(pa, s_y[m][lane], vocab_offset + base_r + lane, te_id);
        }
        pa = lm_probe_warp_reduce(pa, RPB >> 1);
        if (lane == 0) {
            block_out[(size_t)m * n_blocks + blockIdx.x] = {
                pa.top1_v, pa.top1_i, pa.top2_v, pa.think_v, pa.lse_m, pa.lse_z, pa.lse_vz, 0
            };
        }
    }
}

template <int M_VAL, int R>
__global__ void k_lm_head_fp8_block_probe(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ scales,
    const float* __restrict__ x_f32, orlm_vocab_probe_partial_t* __restrict__ block_out,
    int N, int K, int n_blocks, int32_t vocab_offset, int32_t te_scalar, const int32_t* te_dev)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int n_kb = K >> 7;
    const int kb_in_warp = lane >> 3, vec_in_kb = lane & 7;
    const int32_t te_id = te_dev ? __ldg(te_dev) : te_scalar;

    __shared__ alignas(16) half2 s_x[M_VAL][256];
    float acc[R][M_VAL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;

    const float* sc_row = (row0 < N) ? (scales + (size_t)(row0 >> 7) * n_kb) : nullptr;

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const float4 xf = __ldg(reinterpret_cast<const float4*>(x_f32 + (size_t)m * K + k_base) + tid);
            s_x[m][tid * 2 + 0] = __floats2half2_rn(xf.x, xf.y);
            s_x[m][tid * 2 + 1] = __floats2half2_rn(xf.z, xf.w);
        }
        __syncthreads();

        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const float sc128 = sc_row[kb] * 256.0f;
            const int vidx = kb * 8 + vec_in_kb;
            const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;

            uint4 wr[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                wr[r] = __ldg(reinterpret_cast<const uint4*>(W_fp8 + (size_t)rr * K) + vidx);
            }

            half2 d_acc[R][M_VAL];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M_VAL; ++m) d_acc[r][m] = __float2half2_rn(0.0f);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half2 wh0[R], wh1[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t u = (c == 0) ? wr[r].x : ((c == 1) ? wr[r].y : ((c == 2) ? wr[r].z : wr[r].w));
                    uint32_t p0, p1;
                    orlm_fp8x4_to_half2x2_div256(u, p0, p1);
                    wh0[r] = *reinterpret_cast<const half2*>(&p0);
                    wh1[r] = *reinterpret_cast<const half2*>(&p1);
                }
#pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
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
                for (int m = 0; m < M_VAL; ++m) {
                    const float2 f = __half22float2(d_acc[r][m]);
                    acc[r][m] += (f.x + f.y) * sc128;
                }
        }
        if (k_base + 512 < K) __syncthreads();
    }

    lm_block_epilogue<M_VAL, R>(acc, block_out, warp, lane, N, n_blocks, vocab_offset, te_id);
}

template <int M_VAL, int R>
__global__ void k_lm_head_bf16_block_probe(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32, orlm_vocab_probe_partial_t* __restrict__ block_out,
    int N, int K, int n_blocks, int32_t vocab_offset, int32_t te_scalar, const int32_t* te_dev)
{
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int32_t te_id = te_dev ? __ldg(te_dev) : te_scalar;

    __shared__ alignas(16) half2 s_x[M_VAL][256];
    float acc[R][M_VAL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 512) {
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const float4 xf = __ldg(reinterpret_cast<const float4*>(x_f32 + (size_t)m * K + k_base) + tid);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            reinterpret_cast<uint2*>(s_x[m])[tid] = pk;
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
                    wr[r] = __ldg(reinterpret_cast<const uint4*>(W_bf16 + (size_t)rr * K) + v);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const half2 w0 = orlm_bf16x2_to_half2(wr[r].x);
                    const half2 w1 = orlm_bf16x2_to_half2(wr[r].y);
                    const half2 w2 = orlm_bf16x2_to_half2(wr[r].z);
                    const half2 w3 = orlm_bf16x2_to_half2(wr[r].w);
#pragma unroll
                    for (int m = 0; m < M_VAL; ++m) {
                        const uint4 xv = reinterpret_cast<const uint4*>(s_x[m])[p * 32 + lane];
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

    lm_block_epilogue<M_VAL, R>(acc, block_out, warp, lane, N, n_blocks, vocab_offset, te_id);
}

__global__ void k_lm_head_probe_final(
    const orlm_vocab_probe_partial_t* __restrict__ block_in,
    int32_t* __restrict__ out_ids, float* __restrict__ out_probe,
    orlm_vocab_probe_partial_t* __restrict__ out_partial, int n_blocks)
{
    const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const orlm_vocab_probe_partial_t* row = block_in + (size_t)m * n_blocks;

    LmProbeAcc acc = lm_probe_init();
    for (int i = tid; i < n_blocks; i += 256) {
        const orlm_vocab_probe_partial_t p = row[i];
        acc = lm_probe_merge(acc, { p.top1_val, p.top1_idx, p.top2_val, p.think_val, p.lse_m, p.lse_z, p.lse_vz });
    }
    acc = lm_probe_warp_reduce(acc, 16);

    __shared__ orlm_vocab_probe_partial_t s_w[8];
    if (lane == 0) s_w[warp] = { acc.top1_v, acc.top1_i, acc.top2_v, acc.think_v, acc.lse_m, acc.lse_z, acc.lse_vz, 0 };
    __syncthreads();

    if (warp == 0) {
        LmProbeAcc f = lm_probe_init();
        if (lane < 8) {
            const orlm_vocab_probe_partial_t p = s_w[lane];
            f = { p.top1_val, p.top1_idx, p.top2_val, p.think_val, p.lse_m, p.lse_z, p.lse_vz };
        }
        f = lm_probe_warp_reduce(f, 4);
        if (lane == 0) {
            if (out_partial) out_partial[m] = { f.top1_v, f.top1_i, f.top2_v, f.think_v, f.lse_m, f.lse_z, f.lse_vz, 0 };
            if (out_ids) out_ids[m] = f.top1_i;
            if (out_probe) {
                const float z_safe = fmaxf(f.lse_z, 1e-30f);
                float ent = f.lse_m + logf(z_safe) - (f.lse_vz / z_safe);
                if (!(ent > 0.0f)) ent = 0.0f;
                out_probe[m * 4 + 0] = f.top1_v;
                out_probe[m * 4 + 1] = f.top2_v;
                out_probe[m * 4 + 2] = f.think_v;
                out_probe[m * 4 + 3] = ent;
            }
        }
    }
}

template <int M_VAL, int R>
static inline void launch_lm_chunk(
    cudaStream_t s, const void* W_ptr, const float* scales_f32, const float* x_f32,
    orlm_vocab_probe_partial_t* blk, int N, int K, int nb, int is_fp8,
    int32_t vocab_offset, int32_t te_scalar, const int32_t* te_dev)
{
    if (is_fp8) {
        k_lm_head_fp8_block_probe<M_VAL, R><<<nb, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_ptr, scales_f32, x_f32, blk, N, K, nb, vocab_offset, te_scalar, te_dev);
    } else {
        k_lm_head_bf16_block_probe<M_VAL, R><<<nb, dim3(32, 4), 0, s>>>(
            (const uint16_t*)W_ptr, x_f32, blk, N, K, nb, vocab_offset, te_scalar, te_dev);
    }
}

extern "C" int orlm_lm_head_wmma_argmax_probe(
    orlm_cuda_ctx_t* ctx,
    const void* W_ptr, const float* scales_f32, const float* x_f32,
    void* scratch_partials, int32_t* out_ids_dev, float* out_probe_dev,
    orlm_vocab_probe_partial_t* out_partial_dev,
    int M, int N, int K, int is_fp8, int32_t vocab_offset,
    int32_t think_end_id, const int32_t* think_end_id_dev)
{
    if ((K & 511) != 0 || M <= 0 || N <= 0) return -1;
    cudaStream_t s = ctx->compute_stream;
    orlm_vocab_probe_partial_t* blk = (orlm_vocab_probe_partial_t*)scratch_partials;
    const int max_c = ((N & 7) == 0) ? 9 : 6; // R=2 (8 rows/CTA) fits in M*N*4B scratch when N%8==0

    for (int off = 0; off < M; ) {
        const int rem = M - off;
        const int c = (rem > max_c) ? max_c : rem;
        const int nb = (c <= 6) ? ((N + 15) / 16) : (N >> 3);
        const float* xp = x_f32 + (size_t)off * K;
        switch (c) {
            case 1: launch_lm_chunk<1, 4>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            case 2: launch_lm_chunk<2, 4>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            case 3: launch_lm_chunk<3, 4>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            case 4: launch_lm_chunk<4, 4>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            case 5: launch_lm_chunk<5, 4>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            case 6: launch_lm_chunk<6, 4>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            case 7: launch_lm_chunk<7, 2>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            case 8: launch_lm_chunk<8, 2>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
            default: launch_lm_chunk<9, 2>(s, W_ptr, scales_f32, xp, blk, N, K, nb, is_fp8, vocab_offset, think_end_id, think_end_id_dev); break;
        }
        k_lm_head_probe_final<<<c, 256, 0, s>>>(
            blk, out_ids_dev ? (out_ids_dev + off) : nullptr,
            out_probe_dev ? (out_probe_dev + (size_t)off * 4) : nullptr,
            out_partial_dev ? (out_partial_dev + off) : nullptr, nb);
        off += c;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
