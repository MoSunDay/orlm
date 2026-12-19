#include "qwen4/moe_decode_v2_common.cuh"

// ============================================================================
// Qwen4 MoE FP8 Block-128 Decode v2 (Volta sm_70):
//  - Parallel 128-thread 2-Bucket GPU dedup (0 stack frame, 32 regs)
//  - Bucket 1 (cnt == 1): ultra-lean <= 40 regs, 12 CTAs/SM, 1KB/512B SMEM
//  - Bucket 2 (cnt >= 2): moe_decode_v2_cm.cu running concurrently via
//    2-Stream Fork-Join DAG (compute_stream || dequant_stream), CUDA Graph safe
//  - Fused weighted atomicAdd directly into out_f32 (eliminates scratch_down!)
// ============================================================================

// scratch_meta layout (880 <= 1024 int32s):
// [0..1]: counts[2]={n_c1, n_cm}, [16..95]: c1_exp[80], [96..175]: c1_mk[80],
// [176..239]: cm_exp[64], [240..303]: cm_cnt[64], [304..879]: cm_mk[64*9]
__global__ void k_moe_dedup_2bucket(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts,
    int32_t* __restrict__ c1_exp, int32_t* __restrict__ c1_mk,
    int32_t* __restrict__ cm_exp, int32_t* __restrict__ cm_cnt,
    int32_t* __restrict__ cm_mk, int total_mk)
{
    const int tid = threadIdx.x;
    __shared__ uint32_t s_cnt[512];
    __shared__ int16_t  s_uniq[80];
    __shared__ int8_t   s_mk[512 * 9];
    __shared__ uint32_t s_hdr[4]; // [0]=n_u, [1]=n_c1, [2]=n_cm, [3]=overflow

#pragma unroll
    for (int i = 0; i < 4; ++i) s_cnt[tid + i * 128] = 0;
    if (tid < 4) s_hdr[tid] = 0;
    __syncthreads();

    if (tid < total_mk) {
        const int e = topk_ids[tid];
        const uint32_t pos = atomicAdd(&s_cnt[e], 1u);
        if (pos == 0u) {
            const uint32_t u = atomicAdd(&s_hdr[0], 1u);
            s_uniq[u] = (int16_t)e;
        }
        if (pos < 9u) s_mk[e * 9 + pos] = (int8_t)tid;
        else s_hdr[3] = 1u;
    }
    __syncthreads();

    if (s_hdr[3] == 0u) {
        if (tid < (int)s_hdr[0]) {
            const int e = (int)s_uniq[tid];
            const int c = (int)s_cnt[e];
            if (c == 1) {
                const uint32_t idx = atomicAdd(&s_hdr[1], 1u);
                c1_exp[idx] = e;
                c1_mk[idx]  = (int32_t)s_mk[e * 9];
            } else {
                const uint32_t idx = atomicAdd(&s_hdr[2], 1u);
                cm_exp[idx] = e;
                cm_cnt[idx] = c;
                for (int j = 0; j < c; ++j) cm_mk[idx * 9 + j] = (int32_t)s_mk[e * 9 + j];
            }
        }
        __syncthreads();
        if (tid == 0) { counts[0] = (int32_t)s_hdr[1]; counts[1] = (int32_t)s_hdr[2]; }
        return;
    }

    // Rare synthetic overflow fallback (cnt > 9 for one expert): reuse s_mk[0..8], 0 stack!
    if (tid == 0) {
        int n_c1 = 0, n_cm = 0;
        for (int u = 0; u < (int)s_hdr[0]; ++u) {
            const int e = (int)s_uniq[u];
            int collected = 0;
            for (int mk = 0; mk < total_mk; ++mk) {
                if (topk_ids[mk] == e) {
                    s_mk[collected++] = (int8_t)mk;
                    if (collected == 9) {
                        cm_exp[n_cm] = e; cm_cnt[n_cm] = 9;
                        for (int j = 0; j < 9; ++j) cm_mk[n_cm * 9 + j] = (int32_t)s_mk[j];
                        ++n_cm; collected = 0;
                    }
                }
            }
            if (collected == 1) {
                c1_exp[n_c1] = e; c1_mk[n_c1++] = (int32_t)s_mk[0];
            } else if (collected > 1) {
                cm_exp[n_cm] = e; cm_cnt[n_cm] = collected;
                for (int j = 0; j < collected; ++j) cm_mk[n_cm * 9 + j] = (int32_t)s_mk[j];
                ++n_cm;
            }
        }
        counts[0] = n_c1; counts[1] = n_cm;
    }
}

// Bucket 1 (cnt == 1): Ultra-lean Gate+Up+SwiGLU (<= 40 regs, 12 CTAs/SM, 1KB SMEM)
__global__ __launch_bounds__(128, 12)
void k_moe_fp8_gate_up_c1(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ W_gate_all, const float* __restrict__ S_gate_all,
    const uint8_t* __restrict__ W_up_all,   const float* __restrict__ S_up_all,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ c1_exp,
    const int32_t* __restrict__ c1_mk, float* __restrict__ inter_out,
    int top_k, int N, int K)
{
    const int u = blockIdx.y;
    if (counts != nullptr && u >= counts[0]) return;
    const int e  = c1_exp[u];
    const int mk = (counts != nullptr) ? c1_mk[u] : u;

    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    const int m = mk / top_k, n_nb = N >> 7, n_kb = K >> 7;
    const int kb_in_warp = lane >> 3, vec_in_kb = lane & 7;
    const uint8_t* Wg = W_gate_all + (size_t)e * N * K;
    const float*   Sg = S_gate_all + (size_t)e * n_nb * n_kb;
    const uint8_t* Wu = W_up_all   + (size_t)e * N * K;
    const float*   Su = S_up_all   + (size_t)e * n_nb * n_kb;
    const float*   xr = x_f32      + (size_t)m * K;

    __shared__ alignas(16) half2 s_x[256];
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    const int srow = (row0 < N) ? (row0 >> 7) : 0;
    const int r1 = (row0 + 1 < N) ? (row0 + 1) : (N - 1);

    for (int k_base = 0; k_base < K; k_base += 512) {
        load_f32_to_sx(xr + k_base, s_x, tid);
        __syncthreads();
        if (row0 < N) {
            const int kb = (k_base >> 7) + kb_in_warp;
            const int vidx = kb * 8 + vec_in_kb;
            const uint4* sx4 = (const uint4*)(s_x + ((kb_in_warp * 128 + vec_in_kb * 16) >> 1));
            const uint4 xv0 = sx4[0], xv1 = sx4[1];

            const float scg = Sg[(size_t)srow * n_kb + kb] * 256.0f;
            const uint4 rg0 = __ldg((const uint4*)(Wg + (size_t)row0 * K) + vidx);
            const uint4 rg1 = __ldg((const uint4*)(Wg + (size_t)r1   * K) + vidx);
            ag0 += fp8_u4_dot_xv_lean(rg0, xv0, xv1) * scg;
            ag1 += fp8_u4_dot_xv_lean(rg1, xv0, xv1) * scg;

            const float scu = Su[(size_t)srow * n_kb + kb] * 256.0f;
            const uint4 ru0 = __ldg((const uint4*)(Wu + (size_t)row0 * K) + vidx);
            const uint4 ru1 = __ldg((const uint4*)(Wu + (size_t)r1   * K) + vidx);
            au0 += fp8_u4_dot_xv_lean(ru0, xv0, xv1) * scu;
            au1 += fp8_u4_dot_xv_lean(ru1, xv0, xv1) * scu;
        }
        if (k_base + 512 < K) __syncthreads();
    }

    if (row0 < N) {
        const float gv0 = orlm_warp_reduce_sum(ag0), uv0 = orlm_warp_reduce_sum(au0);
        const float gv1 = orlm_warp_reduce_sum(ag1), uv1 = orlm_warp_reduce_sum(au1);
        if (lane == 0) {
            inter_out[(size_t)mk * N + row0] = (gv0 / (1.0f + expf(-gv0))) * uv0;
            if (row0 + 1 < N) {
                inter_out[(size_t)mk * N + row0 + 1] = (gv1 / (1.0f + expf(-gv1))) * uv1;
            }
        }
    }
}

// Bucket 1 (cnt == 1): Ultra-lean Down + Fused Weighted atomicAdd (<= 40 regs, K=512 or 256)
template <int K_INTER>
__global__ __launch_bounds__(128, 12)
void k_moe_fp8_down_c1_atomic(
    const float* __restrict__ inter_in,
    const uint8_t* __restrict__ W_down_all, const float* __restrict__ S_down_all,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ c1_exp, const int32_t* __restrict__ c1_mk,
    float* __restrict__ out_f32, int top_k, int N)
{
    constexpr bool IS_K256 = (K_INTER == 256);
    const int u = blockIdx.y;
    if (counts != nullptr && u >= counts[0]) return;
    const int e  = c1_exp[u];
    const int mk = (counts != nullptr) ? c1_mk[u] : u;

    const int tid = threadIdx.y * 32 + threadIdx.x;
    __shared__ alignas(16) half2 s_x[K_INTER / 2];
    if (!IS_K256 || tid < 64) load_f32_to_sx(inter_in + (size_t)mk * K_INTER, s_x, tid);
    __syncthreads();

    const int grp_id = IS_K256 ? (tid >> 4) : threadIdx.y;
    const int gl     = IS_K256 ? (tid & 15) : threadIdx.x;
    const int row0   = IS_K256 ? ((blockIdx.x * 8 + grp_id) * 4) : ((blockIdx.x * 4 + grp_id) * 8);
    if (row0 >= N) return;

    const int kb = gl >> 3, vec = gl & 7, n_kb = K_INTER >> 7;
    const int vidx = kb * 8 + vec;
    const uint4* sx4 = (const uint4*)(s_x + ((kb * 128 + vec * 16) >> 1));
    const uint4 xv0 = sx4[0], xv1 = sx4[1];

    const uint8_t* Wd = W_down_all + (size_t)e * N * K_INTER;
    const float sc256 = S_down_all[(size_t)e * (N >> 7) * n_kb + (size_t)(row0 >> 7) * n_kb + kb] * 256.0f;
    const float w_tok = topk_weights[mk];
    float* out_row = out_f32 + (size_t)(mk / top_k) * N;

    constexpr int PASSES = IS_K256 ? 1 : 2;
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int rg0 = row0 + p * 4;
        if (rg0 >= N) break;
        uint4 wr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int rr = (rg0 + r < N) ? (rg0 + r) : (N - 1);
            wr[r] = __ldg((const uint4*)(Wd + (size_t)rr * K_INTER) + vidx);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (rg0 + r < N) {
                const float part = fp8_u4_dot_xv_lean(wr[r], xv0, xv1) * sc256;
                const float val = IS_K256 ? hw16_reduce_sum(part) : orlm_warp_reduce_sum(part);
                if (gl == 0) atomicAdd(out_row + rg0 + r, val * w_tok);
            }
        }
    }
}

extern "C" {

int orlm_moe_fp8_b128_decode_v2(
    orlm_cuda_ctx_t* ctx, const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const int32_t* topk_ids, const float* topk_weights,
    float* out_f32, float* scratch_inter, int32_t* scratch_meta,
    int M, int top_k, int n_inter, int n_embd, int add_to_out)
{
    if (M <= 0 || top_k <= 0) return 0;
    if (!scratch_meta || (n_inter != 512 && n_inter != 256) || (n_embd & 511) != 0) return -1;
    int max_m = 80 / top_k;
    if (max_m > 9) max_m = 9;
    if (max_m < 1) max_m = 1;
    if (M > max_m) {
        for (int off = 0; off < M; off += max_m) {
            const int c = (M - off < max_m) ? (M - off) : max_m;
            const int rc = orlm_moe_fp8_b128_decode_v2(
                ctx, x_f32 + (size_t)off * n_embd, W_gate_all, S_gate_all, W_up_all, S_up_all,
                W_down_all, S_down_all, topk_ids + (size_t)off * top_k, topk_weights + (size_t)off * top_k,
                out_f32 + (size_t)off * n_embd, scratch_inter, scratch_meta, c, top_k, n_inter, n_embd, add_to_out);
            if (rc != 0) return rc;
        }
        return 0;
    }

    cudaStream_t s = ctx->compute_stream, s2 = ctx->dequant_stream;
    const int total_mk = M * top_k;
    if (!add_to_out) cudaMemsetAsync(out_f32, 0, (size_t)M * n_embd * sizeof(float), s);

    dim3 block(32, 4);
    dim3 gg1((n_inter + 7) / 8, total_mk);
    dim3 gd1((n_embd + 31) / 32, total_mk);
    if (M == 1) {
        k_moe_fp8_gate_up_c1<<<gg1, block, 0, s>>>(x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all,
            nullptr, topk_ids, nullptr, scratch_inter, top_k, n_inter, n_embd);
        if (n_inter == 256) {
            k_moe_fp8_down_c1_atomic<256><<<gd1, block, 0, s>>>(scratch_inter, W_down_all, S_down_all,
                topk_weights, nullptr, topk_ids, nullptr, out_f32, top_k, n_embd);
        } else {
            k_moe_fp8_down_c1_atomic<512><<<gd1, block, 0, s>>>(scratch_inter, W_down_all, S_down_all,
                topk_weights, nullptr, topk_ids, nullptr, out_f32, top_k, n_embd);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    int32_t *d_cnt = scratch_meta, *d_c1e = scratch_meta + 16, *d_c1m = scratch_meta + 96;
    int32_t *d_cme = scratch_meta + 176, *d_cmc = scratch_meta + 240, *d_cmm = scratch_meta + 304;
    k_moe_dedup_2bucket<<<1, 128, 0, s>>>(topk_ids, d_cnt, d_c1e, d_c1m, d_cme, d_cmc, d_cmm, total_mk);

    // 2-Stream Fork-Join DAG: c1 on compute_stream || cm concurrently on dequant_stream!
    cudaEventRecord(ctx->ev_comp_done[0], s);
    cudaStreamWaitEvent(s2, ctx->ev_comp_done[0], 0);

    k_moe_fp8_gate_up_c1<<<gg1, block, 0, s>>>(
        x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all, d_cnt, d_c1e, d_c1m, scratch_inter, top_k, n_inter, n_embd);
    if (n_inter == 256) {
        k_moe_fp8_down_c1_atomic<256><<<gd1, block, 0, s>>>(
            scratch_inter, W_down_all, S_down_all, topk_weights, d_cnt, d_c1e, d_c1m, out_f32, top_k, n_embd);
    } else {
        k_moe_fp8_down_c1_atomic<512><<<gd1, block, 0, s>>>(
            scratch_inter, W_down_all, S_down_all, topk_weights, d_cnt, d_c1e, d_c1m, out_f32, top_k, n_embd);
    }
    orlm_launch_moe_v2_cm(s2, x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all, W_down_all, S_down_all,
        topk_weights, d_cnt, d_cme, d_cmc, d_cmm, scratch_inter, out_f32, total_mk / 2, top_k, n_inter, n_embd);

    cudaEventRecord(ctx->ev_deq_done[0], s2);
    cudaStreamWaitEvent(s, ctx->ev_deq_done[0], 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
