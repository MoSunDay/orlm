#include "qwen4/qwen4_common.cuh"
#include <stdio.h>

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
        if (k_base + tid * 4 < K) {
            const float4 xf = __ldg((const float4*)(xr + k_base) + tid);
            const half2 h0 = __floats2half2_rn(xf.x, xf.y);
            const half2 h1 = __floats2half2_rn(xf.z, xf.w);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            ((uint2*)s_x)[tid] = pk;
        }
        __syncthreads();

        const int kb = (k_base >> 7) + kb_in_warp;
        if (row0 < N && kb < n_kb) {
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

extern "C" {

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


} // extern "C"
