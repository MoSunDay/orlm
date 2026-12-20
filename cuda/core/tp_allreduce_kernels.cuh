#ifndef ORLM_TP_ALLREDUCE_KERNELS_CUH
#define ORLM_TP_ALLREDUCE_KERNELS_CUH

#include "orlm_tp_cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

static constexpr int TP_FP16_CTAS   = 2;     // Fixed 2 CTAs x 256T = 512T (0 cross-slot drift!)
static constexpr int TP_FLAG_STRIDE = 4;     // [0..1] FP16 CTAs, [2] FP8 CTA, [3] Vocab Probe CTA
static constexpr int TP_MAX_ELEMS   = 65536; // 128 KB FP16/slot (handles M=9 H=5120 & Prefill chunks)
static constexpr int TP_MAX_M       = 16;
static constexpr uint64_t TP_WATCHDOG_CYCLES = 8000000000ULL; // ~5s @ 1.53 GHz

struct alignas(128) TpFlagLine {
    uint32_t seq;
    uint32_t _pad[31];
};

static __device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

static __device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ uint4 ld_cv_u4(const uint4* addr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ orlm_vocab_probe_partial_t ld_cv_probe(const orlm_vocab_probe_partial_t* addr) {
    orlm_vocab_probe_partial_t out;
    const uint4* p4 = reinterpret_cast<const uint4*>(addr);
    uint4* o4 = reinterpret_cast<uint4*>(&out);
    o4[0] = ld_cv_u4(p4 + 0);
    o4[1] = ld_cv_u4(p4 + 1);
    return out;
}

static __device__ __forceinline__ void st_wt_u4(uint4* addr, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ void st_wt_probe(orlm_vocab_probe_partial_t* addr, const orlm_vocab_probe_partial_t& val) {
    const uint4* s4 = reinterpret_cast<const uint4*>(&val);
    uint4* d4 = reinterpret_cast<uint4*>(addr);
    st_wt_u4(d4 + 0, s4[0]);
    st_wt_u4(d4 + 1, s4[1]);
}

static __device__ __forceinline__ void tp_wait_flag(const uint32_t* flag_ptr, uint32_t target, uint32_t* timeout_out) {
    const uint64_t t0 = clock64();
    while (ld_acquire_sys_u32(flag_ptr) < target) {
        if ((clock64() - t0) > TP_WATCHDOG_CYCLES) {
            if (timeout_out) *timeout_out = 1u;
            break;
        }
    }
}

static __device__ __forceinline__ uint8_t f32_to_fp8_e4m3_fast(float v) {
    const uint32_t sign = (v < 0.0f) ? 0x80u : 0u;
    float av = fabsf(v);
    if (av > 448.0f) av = 448.0f;
    if (av < 1.953125e-3f) return (uint8_t)sign;
    const uint32_t bits = __float_as_uint(av);
    const int exp = (int)((bits >> 23) & 0xFFu) - 120;
    const uint32_t mant = (bits >> 20) & 7u;
    if (exp <= 0) {
        const int sh = 1 - exp;
        const uint32_t sub = ((8u | mant) + (1u << (sh - 1))) >> sh;
        return (uint8_t)(sign | (sub & 7u));
    }
    if (exp > 15) return (uint8_t)(sign | 0x7Eu);
    uint32_t code = ((uint32_t)exp << 3) | mant;
    if (((bits >> 19) & 1u) && code < 0x7Eu) code++;
    if (code > 0x7Eu) code = 0x7Eu;
    return (uint8_t)(sign | code);
}

static __device__ __forceinline__ uint32_t pack_f4_to_fp8x4(float4 f, float inv_sc) {
    const uint32_t b0 = f32_to_fp8_e4m3_fast(f.x * inv_sc);
    const uint32_t b1 = f32_to_fp8_e4m3_fast(f.y * inv_sc);
    const uint32_t b2 = f32_to_fp8_e4m3_fast(f.z * inv_sc);
    const uint32_t b3 = f32_to_fp8_e4m3_fast(f.w * inv_sc);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ float fp8_e4m3_to_f32_fast(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        const float mag = ldexpf((float)mant, -9);
        return sign ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

static __device__ __forceinline__ float4 unpack_fp8x4_to_f4(uint32_t p, float sc) {
    return make_float4(
        fp8_e4m3_to_f32_fast((uint8_t)(p & 0xFFu)) * sc,
        fp8_e4m3_to_f32_fast((uint8_t)((p >> 8) & 0xFFu)) * sc,
        fp8_e4m3_to_f32_fast((uint8_t)((p >> 16) & 0xFFu)) * sc,
        fp8_e4m3_to_f32_fast((uint8_t)((p >> 24) & 0xFFu)) * sc);
}

// 128-bit uint4 PCIe-burst FP16 AllReduce (8 elems/thread/iter, 0 cross-CTA barrier, CUDA-Graph safe!)
__global__ void k_tp2_allreduce_fp16(
    const float* __restrict__ src, float* __restrict__ dst,
    half* __restrict__ tx0, half* __restrict__ tx1,
    const half* __restrict__ rx0, const half* __restrict__ rx1,
    TpFlagLine* __restrict__ tx_flags, const TpFlagLine* __restrict__ rx_flags,
    uint32_t* __restrict__ d_seq, uint32_t* __restrict__ d_timeout,
    int n_elems, int add_to_dst)
{
    const int cta = blockIdx.x, n_ctas = gridDim.x, tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        const uint32_t seq = d_seq[cta] + 1u;
        d_seq[cta] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq, slot = seq & 1u;
    uint4* tx4 = reinterpret_cast<uint4*>(slot ? tx1 : tx0);
    const uint4* rx4 = reinterpret_cast<const uint4*>(slot ? rx1 : rx0);

    const int n_vec8 = n_elems >> 3; // 8 half = 16B uint4 per unit
    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int v_beg = cta * chunk;
    const int v_end = min(v_beg + chunk, n_vec8);

    const float4* src4 = reinterpret_cast<const float4*>(src);
    for (int i = v_beg + tid; i < v_end; i += blockDim.x) {
        const float4 f0 = src4[i * 2 + 0];
        const float4 f1 = src4[i * 2 + 1];
        const half2 h0 = __floats2half2_rn(f0.x, f0.y);
        const half2 h1 = __floats2half2_rn(f0.z, f0.w);
        const half2 h2 = __floats2half2_rn(f1.x, f1.y);
        const half2 h3 = __floats2half2_rn(f1.z, f1.w);
        st_wt_u4(tx4 + i, make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)));
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&tx_flags[slot * TP_FLAG_STRIDE + cta].seq, seq);
        tp_wait_flag(&rx_flags[slot * TP_FLAG_STRIDE + cta].seq, seq, d_timeout);
    }
    __syncthreads();

    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = v_beg + tid; i < v_end; i += blockDim.x) {
        const uint4 r = ld_cv_u4(rx4 + i);
        const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&r.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&r.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&r.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&r.w));
        const float4 s0 = src4[i * 2 + 0];
        const float4 s1 = src4[i * 2 + 1];
        if (add_to_dst) {
            const float4 d0 = dst4[i * 2 + 0], d1 = dst4[i * 2 + 1];
            dst4[i * 2 + 0] = make_float4(d0.x + s0.x + p0.x, d0.y + s0.y + p0.y, d0.z + s0.z + p1.x, d0.w + s0.w + p1.y);
            dst4[i * 2 + 1] = make_float4(d1.x + s1.x + p2.x, d1.y + s1.y + p2.y, d1.z + s1.z + p3.x, d1.w + s1.w + p3.y);
        } else {
            dst4[i * 2 + 0] = make_float4(s0.x + p0.x, s0.y + p0.y, s0.z + p1.x, s0.w + p1.y);
            dst4[i * 2 + 1] = make_float4(s1.x + p2.x, s1.y + p2.y, s1.z + p3.x, s1.w + p3.y);
        }
    }
}

// 128-bit uint4 PCIe-burst FP8-E4M3 AllReduce (16 elems/thread/iter, 12 KB @ M=6, hidden=2048!)
__global__ void k_tp2_allreduce_fp8(
    const float* __restrict__ src, float* __restrict__ dst,
    uint8_t* __restrict__ tx0, uint8_t* __restrict__ tx1,
    const uint8_t* __restrict__ rx0, const uint8_t* __restrict__ rx1,
    float* __restrict__ txs0, float* __restrict__ txs1,
    const float* __restrict__ rxs0, const float* __restrict__ rxs1,
    TpFlagLine* __restrict__ tx_flags, const TpFlagLine* __restrict__ rx_flags,
    uint32_t* __restrict__ d_seq, uint32_t* __restrict__ d_timeout,
    int M, int hidden, int add_to_dst)
{
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    __shared__ float s_red[8];
    __shared__ float s_inv[TP_MAX_M];
    __shared__ float s_psc[TP_MAX_M];
    if (tid == 0) {
        const uint32_t seq = d_seq[2] + 1u;
        d_seq[2] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq, slot = seq & 1u;
    uint4* tx4 = reinterpret_cast<uint4*>(slot ? tx1 : tx0);
    const uint4* rx4 = reinterpret_cast<const uint4*>(slot ? rx1 : rx0);
    float* txs = slot ? txs1 : txs0;
    const float* rxs = slot ? rxs1 : rxs0;

    const int h4 = hidden >> 2;
    for (int m = 0; m < M; ++m) {
        const float4* srow4 = reinterpret_cast<const float4*>(src + (size_t)m * hidden);
        float amax = 0.0f;
        for (int i = tid; i < h4; i += blockDim.x) {
            const float4 v = srow4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((tid & 31) == 0) s_red[tid >> 5] = amax;
        __syncthreads();
        if (tid < 8) {
            float v = s_red[tid];
            for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFu, v, off));
            if (tid == 0) {
                const float sc = fmaxf(v / 448.0f, 1e-12f);
                txs[m] = sc;
                s_inv[m] = 1.0f / sc;
            }
        }
        __syncthreads();
    }

    const int h16 = hidden >> 4;
    const int tot16 = M * h16;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    for (int i = tid; i < tot16; i += blockDim.x) {
        const float inv_sc = s_inv[i / h16];
        const int b = i * 4;
        st_wt_u4(tx4 + i, make_uint4(
            pack_f4_to_fp8x4(src4[b + 0], inv_sc), pack_f4_to_fp8x4(src4[b + 1], inv_sc),
            pack_f4_to_fp8x4(src4[b + 2], inv_sc), pack_f4_to_fp8x4(src4[b + 3], inv_sc)));
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&tx_flags[slot * TP_FLAG_STRIDE + 2].seq, seq);
        tp_wait_flag(&rx_flags[slot * TP_FLAG_STRIDE + 2].seq, seq, d_timeout);
    }
    __syncthreads();
    if (tid < M) s_psc[tid] = __uint_as_float(ld_cv_u32(reinterpret_cast<const uint32_t*>(rxs + tid)));
    __syncthreads();

    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < tot16; i += blockDim.x) {
        const float psc = s_psc[i / h16];
        const uint4 r = ld_cv_u4(rx4 + i);
        const int b = i * 4;
        const float4 p0 = unpack_fp8x4_to_f4(r.x, psc);
        const float4 p1 = unpack_fp8x4_to_f4(r.y, psc);
        const float4 p2 = unpack_fp8x4_to_f4(r.z, psc);
        const float4 p3 = unpack_fp8x4_to_f4(r.w, psc);
        const float4 s0 = src4[b + 0], s1 = src4[b + 1], s2 = src4[b + 2], s3 = src4[b + 3];
        if (add_to_dst) {
            const float4 d0 = dst4[b + 0], d1 = dst4[b + 1], d2 = dst4[b + 2], d3 = dst4[b + 3];
            dst4[b + 0] = make_float4(d0.x + s0.x + p0.x, d0.y + s0.y + p0.y, d0.z + s0.z + p0.z, d0.w + s0.w + p0.w);
            dst4[b + 1] = make_float4(d1.x + s1.x + p1.x, d1.y + s1.y + p1.y, d1.z + s1.z + p1.z, d1.w + s1.w + p1.w);
            dst4[b + 2] = make_float4(d2.x + s2.x + p2.x, d2.y + s2.y + p2.y, d2.z + s2.z + p2.z, d2.w + s2.w + p2.w);
            dst4[b + 3] = make_float4(d3.x + s3.x + p3.x, d3.y + s3.y + p3.y, d3.z + s3.z + p3.z, d3.w + s3.w + p3.w);
        } else {
            dst4[b + 0] = make_float4(s0.x + p0.x, s0.y + p0.y, s0.z + p0.z, s0.w + p0.w);
            dst4[b + 1] = make_float4(s1.x + p1.x, s1.y + p1.y, s1.z + p1.z, s1.w + p1.w);
            dst4[b + 2] = make_float4(s2.x + p2.x, s2.y + p2.y, s2.z + p2.z, s2.w + p2.w);
            dst4[b + 3] = make_float4(s3.x + p3.x, s3.y + p3.y, s3.z + p3.z, s3.w + p3.w);
        }
    }
}

__global__ void k_tp2_pack_fp16(const float* __restrict__ src, half* __restrict__ out_h, int n_elems) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (n_elems >> 3)) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        const float4 f0 = s4[i * 2 + 0], f1 = s4[i * 2 + 1];
        const half2 h0 = __floats2half2_rn(f0.x, f0.y), h1 = __floats2half2_rn(f0.z, f0.w);
        const half2 h2 = __floats2half2_rn(f1.x, f1.y), h3 = __floats2half2_rn(f1.z, f1.w);
        reinterpret_cast<uint4*>(out_h)[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    }
}

__global__ void k_tp2_unpack_add_fp16(
    const float* __restrict__ src, const half* __restrict__ peer_h, float* __restrict__ dst, int n_elems, int add_to_dst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (n_elems >> 3)) {
        const uint4 r = reinterpret_cast<const uint4*>(peer_h)[i];
        const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&r.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&r.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&r.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&r.w));
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4 s0 = s4[i * 2 + 0], s1 = s4[i * 2 + 1];
        if (add_to_dst) {
            const float4 d0 = d4[i * 2 + 0], d1 = d4[i * 2 + 1];
            d4[i * 2 + 0] = make_float4(d0.x + s0.x + p0.x, d0.y + s0.y + p0.y, d0.z + s0.z + p1.x, d0.w + s0.w + p1.y);
            d4[i * 2 + 1] = make_float4(d1.x + s1.x + p2.x, d1.y + s1.y + p2.y, d1.z + s1.z + p3.x, d1.w + s1.w + p3.y);
        } else {
            d4[i * 2 + 0] = make_float4(s0.x + p0.x, s0.y + p0.y, s0.z + p1.x, s0.w + p1.y);
            d4[i * 2 + 1] = make_float4(s1.x + p2.x, s1.y + p2.y, s1.z + p3.x, s1.w + p3.y);
        }
    }
}

// Vocab-Parallel exact Argmax + Think-Probe reduction (32B/row, 100% CUDA-Graph safe, seq slot [3])
__global__ void k_tp2_reduce_vocab_probe(
    const orlm_vocab_probe_partial_t* __restrict__ local_p,
    orlm_vocab_probe_partial_t* __restrict__ tx0, orlm_vocab_probe_partial_t* __restrict__ tx1,
    const orlm_vocab_probe_partial_t* __restrict__ rx0, const orlm_vocab_probe_partial_t* __restrict__ rx1,
    TpFlagLine* __restrict__ tx_flags, const TpFlagLine* __restrict__ rx_flags,
    uint32_t* __restrict__ d_seq, uint32_t* __restrict__ d_timeout,
    int32_t* __restrict__ out_ids, float* __restrict__ out_probe, int M)
{
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        const uint32_t seq = d_seq[3] + 1u;
        d_seq[3] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq, slot = seq & 1u;
    orlm_vocab_probe_partial_t* tx = slot ? tx1 : tx0;
    const orlm_vocab_probe_partial_t* rx = slot ? rx1 : rx0;

    if (tid < M) st_wt_probe(tx + tid, local_p[tid]);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&tx_flags[slot * TP_FLAG_STRIDE + 3].seq, seq);
        tp_wait_flag(&rx_flags[slot * TP_FLAG_STRIDE + 3].seq, seq, d_timeout);
    }
    __syncthreads();

    if (tid < M) {
        orlm_vocab_probe_partial_t a = local_p[tid], b = ld_cv_probe(rx + tid);
        if (b.top1_val > a.top1_val || (b.top1_val == a.top1_val && b.top1_idx < a.top1_idx)) {
            a.top2_val = fmaxf(a.top1_val, b.top2_val);
            a.top1_val = b.top1_val;
            a.top1_idx = b.top1_idx;
        } else {
            a.top2_val = fmaxf(a.top2_val, b.top1_val);
        }
        a.think_val = fmaxf(a.think_val, b.think_val);
        const float nm = fmaxf(a.lse_m, b.lse_m);
        const float s1 = (a.lse_m > -1e30f && (a.lse_m - nm) > -24.0f) ? expf(a.lse_m - nm) : 0.0f;
        const float s2 = (b.lse_m > -1e30f && (b.lse_m - nm) > -24.0f) ? expf(b.lse_m - nm) : 0.0f;
        const float z  = a.lse_z * s1 + b.lse_z * s2;
        const float vz = a.lse_vz * s1 + b.lse_vz * s2;
        if (out_ids) out_ids[tid] = a.top1_idx;
        if (out_probe) {
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            const float entropy = fmaxf(0.0f, nm + logf(fmaxf(z, 1e-30f)) - vz * inv_z);
            out_probe[tid * 4 + 0] = a.top1_val;
            out_probe[tid * 4 + 1] = a.top2_val;
            out_probe[tid * 4 + 2] = a.think_val;
            out_probe[tid * 4 + 3] = entropy;
        }
    }
}

#endif // ORLM_TP_ALLREDUCE_KERNELS_CUH
