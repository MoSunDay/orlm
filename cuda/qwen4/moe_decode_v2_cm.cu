#include "qwen4/moe_decode_v2_common.cuh"

// ============================================================================
// Bucket 2 (cnt >= 2): Grouped Gate+Up+SwiGLU (dual-prefetch rg+ru, <= 56 regs)
// ============================================================================
__global__ __launch_bounds__(128, 6)
void k_moe_fp8_gate_up_cm(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ W_gate_all, const float* __restrict__ S_gate_all,
    const uint8_t* __restrict__ W_up_all,   const float* __restrict__ S_up_all,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ cm_exp,
    const int32_t* __restrict__ cm_cnt, const int32_t* __restrict__ cm_mk,
    float* __restrict__ inter_out, int top_k, int N, int K)
{
    const int u = blockIdx.y;
    if (u >= counts[1]) return;
    const int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    const int row = blockIdx.x * 4 + warp;
    const int e = cm_exp[u], cnt = cm_cnt[u];
    const int n_nb = N >> 7, n_kb = K >> 7, kb_in_warp = lane >> 3, vec_in_kb = lane & 7;
    const uint8_t* Wg = W_gate_all + (size_t)e * N * K;
    const float*   Sg = S_gate_all + (size_t)e * n_nb * n_kb;
    const uint8_t* Wu = W_up_all   + (size_t)e * N * K;
    const float*   Su = S_up_all   + (size_t)e * n_nb * n_kb;
    const int srow = (row < N) ? (row >> 7) : 0;

    __shared__ alignas(16) half2 s_x[6][256];
    __shared__ int32_t s_mk[6], s_m[6];

    for (int cb = 0; cb < cnt; cb += 6) {
        const int n_tok = (cnt - cb < 6) ? (cnt - cb) : 6;
        if (tid < n_tok) {
            const int mk = cm_mk[u * 9 + cb + tid];
            s_mk[tid] = mk; s_m[tid] = mk / top_k;
        }
        __syncthreads();

        float ag[6] = {0, 0, 0, 0, 0, 0}, au[6] = {0, 0, 0, 0, 0, 0};
        for (int k_base = 0; k_base < K; k_base += 512) {
            for (int j = 0; j < n_tok; ++j) {
                load_f32_to_sx(x_f32 + (size_t)s_m[j] * K + k_base, s_x[j], tid);
            }
            __syncthreads();
            if (row < N) {
                const int kb = (k_base >> 7) + kb_in_warp;
                const int vidx = kb * 8 + vec_in_kb;
                const int s_off = (kb_in_warp * 128 + vec_in_kb * 16) >> 1;
                const uint4 rg = __ldg((const uint4*)(Wg + (size_t)row * K) + vidx);
                const uint4 ru = __ldg((const uint4*)(Wu + (size_t)row * K) + vidx);
                const float scg = Sg[(size_t)srow * n_kb + kb] * 256.0f;
                const float scu = Su[(size_t)srow * n_kb + kb] * 256.0f;

                half2 h[8];
                fp8_u4_to_h8(rg, h);
#pragma unroll
                for (int j = 0; j < 6; ++j) if (j < n_tok) {
                    const uint4* sx4 = (const uint4*)(s_x[j] + s_off);
                    ag[j] += h8_dot_xv(h, sx4[0], sx4[1]) * scg;
                }
                fp8_u4_to_h8(ru, h);
#pragma unroll
                for (int j = 0; j < 6; ++j) if (j < n_tok) {
                    const uint4* sx4 = (const uint4*)(s_x[j] + s_off);
                    au[j] += h8_dot_xv(h, sx4[0], sx4[1]) * scu;
                }
            }
            if (k_base + 512 < K) __syncthreads();
        }
        if (row < N) {
#pragma unroll
            for (int j = 0; j < 6; ++j) if (j < n_tok) {
                const float gv = orlm_warp_reduce_sum(ag[j]);
                const float uv = orlm_warp_reduce_sum(au[j]);
                if (lane == 0) {
                    inter_out[(size_t)s_mk[j] * N + row] = (gv / (1.0f + expf(-gv))) * uv;
                }
            }
        }
        if (cb + 6 < cnt) __syncthreads();
    }
}

// ============================================================================
// Bucket 2 (cnt >= 2): Pipelined Down + Fused Weighted atomicAdd (<= 56 regs)
// ============================================================================
template <int K_INTER>
__global__ __launch_bounds__(128, 6)
void k_moe_fp8_down_cm_atomic(
    const float* __restrict__ inter_in,
    const uint8_t* __restrict__ W_down_all, const float* __restrict__ S_down_all,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ cm_exp, const int32_t* __restrict__ cm_cnt,
    const int32_t* __restrict__ cm_mk, float* __restrict__ out_f32,
    int top_k, int N)
{
    constexpr bool IS_K256 = (K_INTER == 256);
    const int u = blockIdx.y;
    if (u >= counts[1]) return;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int e = cm_exp[u], cnt = cm_cnt[u];

    __shared__ alignas(16) half2 s_x[9][K_INTER / 2];
    __shared__ int32_t s_m[9];
    __shared__ float   s_w[9];
    if (tid < cnt) {
        const int mk = cm_mk[u * 9 + tid];
        s_m[tid] = mk / top_k; s_w[tid] = topk_weights[mk];
    }
    for (int j = 0; j < cnt; ++j) {
        if (!IS_K256 || tid < 64) {
            load_f32_to_sx(inter_in + (size_t)cm_mk[u * 9 + j] * K_INTER, s_x[j], tid);
        }
    }
    __syncthreads();

    const int grp_id = IS_K256 ? (tid >> 4) : threadIdx.y;
    const int gl     = IS_K256 ? (tid & 15) : threadIdx.x;
    const int row0   = IS_K256 ? ((blockIdx.x * 8 + grp_id) * 2) : ((blockIdx.x * 4 + grp_id) * 8);
    if (row0 >= N) return;

    const int kb = gl >> 3, vec = gl & 7, n_kb = K_INTER >> 7;
    const int vidx = kb * 8 + vec, s_off = (kb * 128 + vec * 16) >> 1;
    const uint8_t* Wd = W_down_all + (size_t)e * N * K_INTER;
    const float sc256 = S_down_all[(size_t)e * (N >> 7) * n_kb + (size_t)(row0 >> 7) * n_kb + kb] * 256.0f;

    constexpr int PAIRS = IS_K256 ? 1 : 4;
    uint4 w0 = __ldg((const uint4*)(Wd + (size_t)row0 * K_INTER) + vidx);
    uint4 w1 = __ldg((const uint4*)(Wd + (size_t)((row0 + 1 < N) ? (row0 + 1) : (N - 1)) * K_INTER) + vidx);

#pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        const int r0 = row0 + p * 2;
        if (r0 >= N) break;
        half2 a[8], b[8];
        fp8_u4_to_h8(w0, a); fp8_u4_to_h8(w1, b);
        if constexpr (PAIRS > 1) {
            if (p + 1 < PAIRS && r0 + 2 < N) {
                const int nr0 = r0 + 2, nr1 = (r0 + 3 < N) ? (r0 + 3) : (N - 1);
                w0 = __ldg((const uint4*)(Wd + (size_t)nr0 * K_INTER) + vidx);
                w1 = __ldg((const uint4*)(Wd + (size_t)nr1 * K_INTER) + vidx);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const uint4* sx4 = (const uint4*)(s_x[j] + s_off);
            const uint4 xv0 = sx4[0], xv1 = sx4[1];
            const float p0 = h8_dot_xv(a, xv0, xv1) * sc256;
            const float p1 = h8_dot_xv(b, xv0, xv1) * sc256;
            const float v0 = IS_K256 ? hw16_reduce_sum(p0) : orlm_warp_reduce_sum(p0);
            const float v1 = IS_K256 ? hw16_reduce_sum(p1) : orlm_warp_reduce_sum(p1);
            if (gl == 0) {
                const float wt = s_w[j];
                float* dst = out_f32 + (size_t)s_m[j] * N + r0;
                atomicAdd(dst, v0 * wt);
                if (r0 + 1 < N) atomicAdd(dst + 1, v1 * wt);
            }
        }
    }
}

void orlm_launch_moe_v2_cm(
    cudaStream_t stream,
    const float* x_f32,
    const uint8_t* W_gate_all, const float* S_gate_all,
    const uint8_t* W_up_all,   const float* S_up_all,
    const uint8_t* W_down_all, const float* S_down_all,
    const float* topk_weights,
    const int32_t* d_cnt, const int32_t* d_cme,
    const int32_t* d_cmc, const int32_t* d_cmm,
    float* scratch_inter, float* out_f32,
    int max_cm, int top_k, int n_inter, int n_embd)
{
    dim3 block(32, 4);
    k_moe_fp8_gate_up_cm<<<dim3((n_inter + 3) / 4, max_cm), block, 0, stream>>>(
        x_f32, W_gate_all, S_gate_all, W_up_all, S_up_all,
        d_cnt, d_cme, d_cmc, d_cmm, scratch_inter, top_k, n_inter, n_embd);
    if (n_inter == 256) {
        k_moe_fp8_down_cm_atomic<256><<<dim3((n_embd + 15) / 16, max_cm), block, 0, stream>>>(
            scratch_inter, W_down_all, S_down_all, topk_weights,
            d_cnt, d_cme, d_cmc, d_cmm, out_f32, top_k, n_embd);
    } else {
        k_moe_fp8_down_cm_atomic<512><<<dim3((n_embd + 31) / 32, max_cm), block, 0, stream>>>(
            scratch_inter, W_down_all, S_down_all, topk_weights,
            d_cnt, d_cme, d_cmc, d_cmm, out_f32, top_k, n_embd);
    }
}
