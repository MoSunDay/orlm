#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#define QK8_0 32
#define QK8_1 32
#define QK4_NL 32
#define QK_K 256
#define K_SCALE_SIZE 12
#define IQ3S_N_SCALE (QK_K / 64)

typedef struct {
    half   d;
    int8_t qs[QK8_0];
} block_q8_0;
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size");

typedef struct {
    half2  ds; // x = d, y = s = d * sum(qs)
    int8_t qs[QK8_1];
} block_q8_1;
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 size");

typedef struct {
    uint8_t hmask[QK_K / 8];
    uint8_t qs[QK_K / 4];
    uint8_t scales[12];
    half    d;
} block_q3_K;
static_assert(sizeof(block_q3_K) == 110, "block_q3_K size");

typedef struct {
    half2   dm; // x = d, y = dmin
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
} block_q4_K;
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");

typedef struct {
    half2   dm;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
} block_q5_K;
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size");

typedef struct {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    half    d;
} block_q6_K;
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");

typedef struct {
    half    d;
    uint8_t qs[QK4_NL / 2];
} block_iq4_nl;
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl size");

typedef struct {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
} block_iq4_xs;
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs size");

typedef struct {
    half    d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[IQ3S_N_SCALE];
} block_iq3_s;
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s size");

// Constant lookup tables (device-side in constant/L1 cache)
__device__ static const int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ static const uint8_t c_kmask_iq2xs[8] = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
};

__device__ static const uint32_t c_iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101
};

// ============================================================================
// Device helpers: unaligned loads, dp4a, warp reductions, FP8 E4M3FN
// ============================================================================

static __device__ __forceinline__ int orlm_get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    int x32  = x16[2 * i32 + 0];
    x32     |= ((int)x16[2 * i32 + 1]) << 16;
    return x32;
}

static __device__ __forceinline__ int orlm_get_int_b4(const void* x, int i32) {
    return ((const int*)x)[i32];
}

static __device__ __forceinline__ int orlm_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}

static __device__ __forceinline__ float orlm_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float orlm_warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

template <int WIDTH>
static __device__ __forceinline__ float orlm_subwarp_reduce_sum(float v) {
#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset, WIDTH);
    }
    return v;
}

static __device__ __forceinline__ void orlm_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j] >> 6) << 4);
    }
}

// Fast 16-entry int8 table lookup for 8 packed 4-bit nibbles -> int2 (4 low bytes, 4 high bytes)
static __device__ __forceinline__ int2 orlm_iq4nl_lookup(int aux_q4) {
    int lo = 0, hi = 0;
    const uint32_t u = (uint32_t)aux_q4;
    lo |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >>  0) & 0xF]) <<  0;
    lo |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >>  8) & 0xF]) <<  8;
    lo |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >> 16) & 0xF]) << 16;
    lo |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >> 24) & 0xF]) << 24;

    hi |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >>  4) & 0xF]) <<  0;
    hi |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >> 12) & 0xF]) <<  8;
    hi |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >> 20) & 0xF]) << 16;
    hi |= ((uint32_t)(uint8_t)c_kvalues_iq4nl[(u >> 28) & 0xF]) << 24;
    return make_int2(lo, hi);
}

// ============================================================================
// FP8 E4M3FN Fast Conversion (Volta sm_70 compatible, branch-minimal!)
// Range: [-448.0, +448.0], bias = 7, 3 mantissa bits
// ============================================================================

static __device__ __forceinline__ uint8_t orlm_f32_to_fp8_e4m3(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = (bits >> 24) & 0x80u;
    uint32_t abs_bits = bits & 0x7FFFFFFFu;

    // Clamp to max finite E4M3FN = 448.0f (0x43E00000)
    if (abs_bits >= 0x43E00000u) {
        return sign | 0x7Eu;
    }
    // Underflow to zero (< 2^-10 = 0x3A800000 -> half of min subnormal 2^-9)
    if (abs_bits < 0x3A800000u) {
        return sign;
    }

    int exp = (int)((abs_bits >> 23) & 0xFFu) - 127;
    uint32_t mant = abs_bits & 0x7FFFFFu;

    if (exp < -6) {
        // Subnormal: value = (1.mant) * 2^exp = ((8 + mant>>20) >> (-6 - exp)) * 2^-9
        int shift = -6 - exp; // 1..4
        uint32_t full_m = 0x800000u | mant;
        uint32_t rshift = 20 + shift;
        uint32_t round_bit = 1u << (rshift - 1);
        uint32_t sticky = full_m & (round_bit - 1);
        uint32_t q = full_m >> rshift;
        if ((full_m & round_bit) && (sticky || (q & 1u))) q++;
        if (q >= 8u) return sign | 0x08u; // rounded up to min normal
        return sign | (uint8_t)q;
    }

    // Normal: exp in [-6, 8] -> biased_exp in [1, 15]
    uint32_t biased_exp = (uint32_t)(exp + 7);
    // Round 23-bit mantissa to 3 bits (round to nearest even)
    uint32_t q = mant >> 20;
    uint32_t rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) {
        q++;
        if (q == 8u) {
            q = 0;
            biased_exp++;
        }
    }
    if (biased_exp >= 15u && q >= 7u) {
        return sign | 0x7Eu; // avoid NaN (0x7F)
    }
    return sign | (uint8_t)((biased_exp << 3) | q);
}

static __device__ __forceinline__ float orlm_fp8_e4m3_to_f32(uint8_t v) {
    uint32_t sign = (uint32_t)(v & 0x80u) << 24;
    uint32_t exp  = (v >> 3) & 0x0Fu;
    uint32_t mant = v & 0x07u;
    if (exp == 0) {
        // Subnormal: mant * 2^-9
        float f = (float)mant * (1.0f / 512.0f);
        return (v & 0x80u) ? -f : f;
    }
    uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

// Fast batched 4x FP8 -> float4 decode from packed uint32_t
static __device__ __forceinline__ float4 orlm_fp8x4_to_f32x4(uint32_t packed) {
    float4 out;
    out.x = orlm_fp8_e4m3_to_f32((uint8_t)(packed & 0xFFu));
    out.y = orlm_fp8_e4m3_to_f32((uint8_t)((packed >> 8) & 0xFFu));
    out.z = orlm_fp8_e4m3_to_f32((uint8_t)((packed >> 16) & 0xFFu));
    out.w = orlm_fp8_e4m3_to_f32((uint8_t)((packed >> 24) & 0xFFu));
    return out;
}

// Precomputed exact FP8 E4M3FN -> FP16 * (1/128) LUT (512 bytes, 16-byte aligned).
// Loaded into SMEM by 128 threads in 1 single uint32_t instruction per thread!
alignas(16) __device__ static const uint16_t c_fp8_h16_div128[256] = {
    0x0000u, 0x0100u, 0x0200u, 0x0300u, 0x0400u, 0x0500u, 0x0600u, 0x0700u, 0x0800u, 0x0880u, 0x0900u, 0x0980u, 0x0A00u, 0x0A80u, 0x0B00u, 0x0B80u,
    0x0C00u, 0x0C80u, 0x0D00u, 0x0D80u, 0x0E00u, 0x0E80u, 0x0F00u, 0x0F80u, 0x1000u, 0x1080u, 0x1100u, 0x1180u, 0x1200u, 0x1280u, 0x1300u, 0x1380u,
    0x1400u, 0x1480u, 0x1500u, 0x1580u, 0x1600u, 0x1680u, 0x1700u, 0x1780u, 0x1800u, 0x1880u, 0x1900u, 0x1980u, 0x1A00u, 0x1A80u, 0x1B00u, 0x1B80u,
    0x1C00u, 0x1C80u, 0x1D00u, 0x1D80u, 0x1E00u, 0x1E80u, 0x1F00u, 0x1F80u, 0x2000u, 0x2080u, 0x2100u, 0x2180u, 0x2200u, 0x2280u, 0x2300u, 0x2380u,
    0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u, 0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u,
    0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u, 0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u,
    0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u, 0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u,
    0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u, 0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x0000u,
    0x8000u, 0x8100u, 0x8200u, 0x8300u, 0x8400u, 0x8500u, 0x8600u, 0x8700u, 0x8800u, 0x8880u, 0x8900u, 0x8980u, 0x8A00u, 0x8A80u, 0x8B00u, 0x8B80u,
    0x8C00u, 0x8C80u, 0x8D00u, 0x8D80u, 0x8E00u, 0x8E80u, 0x8F00u, 0x8F80u, 0x9000u, 0x9080u, 0x9100u, 0x9180u, 0x9200u, 0x9280u, 0x9300u, 0x9380u,
    0x9400u, 0x9480u, 0x9500u, 0x9580u, 0x9600u, 0x9680u, 0x9700u, 0x9780u, 0x9800u, 0x9880u, 0x9900u, 0x9980u, 0x9A00u, 0x9A80u, 0x9B00u, 0x9B80u,
    0x9C00u, 0x9C80u, 0x9D00u, 0x9D80u, 0x9E00u, 0x9E80u, 0x9F00u, 0x9F80u, 0xA000u, 0xA080u, 0xA100u, 0xA180u, 0xA200u, 0xA280u, 0xA300u, 0xA380u,
    0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u, 0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u,
    0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u, 0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u,
    0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u, 0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u,
    0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u, 0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0x0000u,
};

static __device__ __forceinline__ half2 orlm_bf16x2_to_half2(uint32_t u) {
    const float f0 = __uint_as_float((u & 0xFFFFu) << 16);
    const float f1 = __uint_as_float(u & 0xFFFF0000u);
    return __floats2half2_rn(f0, f1);
}
