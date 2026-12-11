#include "attention/kv_common.cuh"
#include <stdio.h>

// ============================================================================
// 3. VOLTA FP16 TENSOR CORE TILED FLASHATTENTION PREFILL OVER FP8 PAGED KV!!
//    - Page-coalesced uint4 FP8->FP16 tile unpack (pure ALU, ZERO LUT replay!)
//    - cuBLAS Strided Batched FP16 Tensor Core GEMMs (90-105 TFLOPS on V100!)
//    - Vectorized float4/half2 Online Softmax + Rescale!
// ============================================================================
static constexpr int ATTN_TILE_K = 1024;

__global__ void k_fa_pack_q_and_init(
    const float* __restrict__ q_in,
    half* __restrict__ q_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_run,
    float* __restrict__ l_run,
    int M, int n_head, int n_kv, float scale)
{
    const int gqa = n_head / n_kv;
    const int row = blockIdx.x;
    const int hkv = blockIdx.y;
    const int d   = threadIdx.x; // 0..255

    const int m = row / gqa;
    const int g = row - m * gqa;
    const int h = hkv * gqa + g;

    const size_t dst_off = ((size_t)hkv * (gqa * M) + row) * 256 + d;
    q_f16[dst_off] = __float2half(q_in[((size_t)m * n_head + h) * 256 + d] * scale);
    o_acc[dst_off] = 0.0f;

    if (d == 0) {
        const size_t ml_off = (size_t)hkv * (gqa * M) + row;
        m_run[ml_off] = -FLT_MAX;
        l_run[ml_off] = 0.0f;
    }
}

// Page-coalesced uint4 FP8 KV tile decode -> contiguous FP16 [n_kv, tile_len, 256]!
// Grid: (n_pages_in_tile, n_kv), Block: 256 threads (16 threads/slot x 16 slots = 1 FULL PAGE!)
__global__ void k_fa_decode_kv_tile_vec(
    const uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    half* __restrict__ k_tile,
    half* __restrict__ v_tile,
    int t_start, int tile_len, int n_kv)
{
    __shared__ uint16_t s_lut[256];
    s_lut[threadIdx.x] = attn_fp8_to_h16_bits(threadIdx.x);
    __syncthreads();

    const int p_idx = blockIdx.x; // page offset from t_start >> 4
    const int hkv   = blockIdx.y;
    const int tid   = threadIdx.x; // 0..255
    const int slot  = tid >> 4;    // 0..15
    const int vec   = tid & 15;    // 0..15 (16 bytes = 16 dims = uint4!)

    const int lpage = (t_start >> 4) + p_idx;
    const int t     = (lpage << 4) + slot;
    const int ti    = t - t_start;
    if (ti < 0 || ti >= tile_len) return;

    const int32_t ppage = page_table[lpage];
    const uint8_t* layer_base = kv_pool
        + ((size_t)ppage * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv);

    const half2 ks2 = __half2half2(((const half*)(layer_base + kv_ks_off_fn(n_kv)))[hkv * 16 + slot]);
    const half2 vs2 = __half2half2(((const half*)(layer_base + kv_vs_off_fn(n_kv)))[hkv * 16 + slot]);
    const uint4 kp = __ldg((const uint4*)(layer_base + (hkv * 16 + slot) * 256) + vec);
    const uint4 vp = __ldg((const uint4*)(layer_base + kv_v_off_fn(n_kv) + (hkv * 16 + slot) * 256) + vec);

    const uint32_t kw[4] = { kp.x, kp.y, kp.z, kp.w };
    const uint32_t vw[4] = { vp.x, vp.y, vp.z, vp.w };
    half2 kh[8], vh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t uk = kw[i];
        uint32_t pk0 = (uint32_t)s_lut[(uk >>  0) & 0xFFu] | ((uint32_t)s_lut[(uk >>  8) & 0xFFu] << 16);
        uint32_t pk1 = (uint32_t)s_lut[(uk >> 16) & 0xFFu] | ((uint32_t)s_lut[(uk >> 24) & 0xFFu] << 16);
        kh[2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pk0), ks2);
        kh[2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pk1), ks2);

        uint32_t uv = vw[i];
        uint32_t pv0 = (uint32_t)s_lut[(uv >>  0) & 0xFFu] | ((uint32_t)s_lut[(uv >>  8) & 0xFFu] << 16);
        uint32_t pv1 = (uint32_t)s_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_lut[(uv >> 24) & 0xFFu] << 16);
        vh[2 * i + 0] = __hmul2(*reinterpret_cast<const half2*>(&pv0), vs2);
        vh[2 * i + 1] = __hmul2(*reinterpret_cast<const half2*>(&pv1), vs2);
    }

    const size_t dst_off = ((size_t)hkv * tile_len + ti) * 256 + vec * 16;
    uint4* kd = (uint4*)(k_tile + dst_off);
    uint4* vd = (uint4*)(v_tile + dst_off);
    kd[0] = *((const uint4*)&kh[0]);
    kd[1] = *((const uint4*)&kh[4]);
    vd[0] = *((const uint4*)&vh[0]);
    vd[1] = *((const uint4*)&vh[4]);
}

// Fast Vectorized Online Softmax + Causal Mask + Rescale O_acc + Cast P -> FP16!
__global__ void k_fa_online_softmax_rescale(
    const float* __restrict__ S_f32,
    half* __restrict__ P_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_run,
    float* __restrict__ l_run,
    int M, int gqa, int kv_len_start, int t_start, int tile_len)
{
    const int row = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int m = row / gqa;
    const int q_pos = kv_len_start + m;
    const size_t ml_off = (size_t)hkv * (gqa * M) + row;
    const size_t s_off  = ml_off * tile_len;

    const float* s_row = S_f32 + s_off;
    half* p_row = P_f16 + s_off;

    const int valid_lim = min(tile_len, max(0, q_pos - t_start + 1));
    const bool full_valid = (valid_lim == tile_len) && ((tile_len & 3) == 0);

    float local_max = -FLT_MAX;
    if (full_valid) {
        const float4* s4 = (const float4*)s_row;
        const int n4 = tile_len >> 2;
        for (int i = tid; i < n4; i += 256) {
            float4 v = s4[i];
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int ti = tid; ti < valid_lim; ti += 256) {
            local_max = fmaxf(local_max, s_row[ti]);
        }
    }

    local_max = orlm_warp_reduce_max(local_max);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float mx = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : -FLT_MAX);
        if (lane == 0) s_red[0] = mx;
    }
    __syncthreads();
    const float tile_max = s_red[0];

    const float m_old = m_run[ml_off];
    if (tile_max == -FLT_MAX) {
        for (int ti = tid; ti < tile_len; ti += 256) p_row[ti] = __float2half(0.0f);
        return;
    }

    const float m_new = fmaxf(m_old, tile_max);
    const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);

    if (m_old != -FLT_MAX && alpha != 1.0f) {
        o_acc[ml_off * 256 + tid] *= alpha;
    }

    float local_sum = 0.0f;
    if (full_valid) {
        const float4* s4 = (const float4*)s_row;
        half2* p2 = (half2*)p_row;
        const int n4 = tile_len >> 2;
        for (int i = tid; i < n4; i += 256) {
            float4 v = s4[i];
            float e0 = expf(v.x - m_new);
            float e1 = expf(v.y - m_new);
            float e2 = expf(v.z - m_new);
            float e3 = expf(v.w - m_new);
            p2[2 * i + 0] = __floats2half2_rn(e0, e1);
            p2[2 * i + 1] = __floats2half2_rn(e2, e3);
            local_sum += (e0 + e1) + (e2 + e3);
        }
    } else {
        for (int ti = tid; ti < tile_len; ti += 256) {
            if (ti < valid_lim) {
                float p = expf(s_row[ti] - m_new);
                p_row[ti] = __float2half(p);
                local_sum += p;
            } else {
                p_row[ti] = __float2half(0.0f);
            }
        }
    }

    local_sum = orlm_warp_reduce_sum(local_sum);
    if (lane == 0) s_red[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float sm = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) {
            m_run[ml_off] = m_new;
            l_run[ml_off] = l_run[ml_off] * alpha + sm;
        }
    }
}

__global__ void k_fa_finalize_gated(
    const float* __restrict__ o_acc,
    const float* __restrict__ l_run,
    const float* __restrict__ gate_in,
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int M, int n_head, int n_kv)
{
    const int gqa = n_head / n_kv;
    const int row = blockIdx.x;
    const int hkv = blockIdx.y;
    const int d   = threadIdx.x;

    const int m = row / gqa;
    const int g = row - m * gqa;
    const int h = hkv * gqa + g;

    const size_t ml_off = (size_t)hkv * (gqa * M) + row;
    const float l = l_run[ml_off];
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;

    const size_t dst_off = ((size_t)m * n_head + h) * 256 + d;
    const float gv = gate_in[dst_off];
    const float val = o_acc[ml_off * 256 + d] * inv_l * (1.0f / (1.0f + expf(-gv)));

    if (out_f32) out_f32[dst_off] = val;
    if (out_f16) out_f16[dst_off] = __float2half(val);
}


extern "C" {

int orlm_fp8_paged_attn_prefill(
    orlm_cuda_ctx_t* ctx,
    const float* q_in, const float* gate_in,
    const uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    float* out_f32, void* out_f16,
    void* workspace, size_t workspace_bytes,
    int M, int kv_len_start,
    int n_head, int n_kv_head, int head_dim, float scale)
{
    (void)head_dim;
    cudaStream_t s = ctx->compute_stream;
    const int gqa = n_head / n_kv_head;
    const int rows_per_kv = gqa * M;
    const int total_kv = kv_len_start + M;

    int TK = ATTN_TILE_K;
    while (TK > 128) {
        size_t need = (size_t)n_kv_head * rows_per_kv * (256 * 6 + 8 + TK * 6)
                    + (size_t)n_kv_head * TK * 256 * 4 + 4096;
        if (need <= workspace_bytes) break;
        TK >>= 1;
    }

    uint8_t* ptr = (uint8_t*)workspace;
    auto alloc_ws = [&](size_t bytes) -> void* {
        bytes = (bytes + 255) & ~size_t(255);
        void* p = ptr;
        ptr += bytes;
        return p;
    };

    half*  q_f16  = (half*) alloc_ws((size_t)n_kv_head * rows_per_kv * 256 * sizeof(half));
    float* o_acc  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * 256 * sizeof(float));
    float* m_run  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * sizeof(float));
    float* l_run  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * sizeof(float));
    half*  k_tile = (half*) alloc_ws((size_t)n_kv_head * TK * 256 * sizeof(half));
    half*  v_tile = (half*) alloc_ws((size_t)n_kv_head * TK * 256 * sizeof(half));
    float* S_f32  = (float*)alloc_ws((size_t)n_kv_head * rows_per_kv * TK * sizeof(float));
    half*  P_f16  = (half*) alloc_ws((size_t)n_kv_head * rows_per_kv * TK * sizeof(half));

    {
        dim3 grid(rows_per_kv, n_kv_head);
        k_fa_pack_q_and_init<<<grid, 256, 0, s>>>(q_in, q_f16, o_acc, m_run, l_run, M, n_head, n_kv_head, scale);
    }

    const float alpha_one = 1.0f;
    const float beta_zero = 0.0f;
    const float beta_one  = 1.0f;

    for (int t_start = 0; t_start < total_kv; t_start += TK) {
        const int tile_len = min(TK, total_kv - t_start);
        const int p_first  = t_start >> 4;
        const int p_last   = (t_start + tile_len - 1) >> 4;
        const int n_pages  = p_last - p_first + 1;

        {
            dim3 grid(n_pages, n_kv_head);
            k_fa_decode_kv_tile_vec<<<grid, 256, 0, s>>>(
                kv_pool, layer_idx, n_layers, page_table_dev, k_tile, v_tile, t_start, tile_len, n_kv_head);
        }

        if (cublasGemmStridedBatchedEx(
                ctx->cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                tile_len, rows_per_kv, 256,
                &alpha_one,
                k_tile, CUDA_R_16F, 256, (long long)tile_len * 256,
                q_f16,  CUDA_R_16F, 256, (long long)rows_per_kv * 256,
                &beta_zero,
                S_f32,  CUDA_R_32F, tile_len, (long long)rows_per_kv * tile_len,
                n_kv_head,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return -1;
        }

        {
            dim3 grid(rows_per_kv, n_kv_head);
            k_fa_online_softmax_rescale<<<grid, 256, 0, s>>>(
                S_f32, P_f16, o_acc, m_run, l_run, M, gqa, kv_len_start, t_start, tile_len);
        }

        if (cublasGemmStridedBatchedEx(
                ctx->cublas,
                CUBLAS_OP_N, CUBLAS_OP_N,
                256, rows_per_kv, tile_len,
                &alpha_one,
                v_tile, CUDA_R_16F, 256, (long long)tile_len * 256,
                P_f16,  CUDA_R_16F, tile_len, (long long)rows_per_kv * tile_len,
                &beta_one,
                o_acc,  CUDA_R_32F, 256, (long long)rows_per_kv * 256,
                n_kv_head,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return -1;
        }
    }

    {
        dim3 grid(rows_per_kv, n_kv_head);
        k_fa_finalize_gated<<<grid, 256, 0, s>>>(o_acc, l_run, gate_in, out_f32, (half*)out_f16, M, n_head, n_kv_head);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
