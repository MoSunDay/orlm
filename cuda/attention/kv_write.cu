#include "attention/kv_common.cuh"
#include <stdio.h>

// ============================================================================
// 1. Fused Q/Gate Split + QK RMSNorm + Partial NeoX RoPE (64) + FP8 KV Write
// ============================================================================
__global__ void k_qk_norm_rope_fp8_kv_write(
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_table,
    int pos_start_imm, const int32_t* __restrict__ pos_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    const int m = blockIdx.y;
    const int bid = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    const int pos = (pos_dev ? (*pos_dev + pos_start_imm) : pos_start_imm) + m;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];

    const int warp = d >> 5;
    const int lane = d & 31;

    if (bid < n_head) {
        const int h = bid;
        const float* q_src = qg_in + ((size_t)m * n_head + h) * (2 * head_dim);
        const float* g_src = q_src + head_dim;

        gate_out[((size_t)m * n_head + h) * head_dim + d] = g_src[d];

        float qv = q_src[d];
        float sq = orlm_warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = qv * s_red[0] * q_norm_w[d];
        __syncthreads();

        float out_v = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            out_v = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
        q_out[((size_t)m * n_head + h) * head_dim + d] = out_v;
    } else {
        const int hkv = bid - n_head;
        const float* k_src = k_in + ((size_t)m * n_kv_head + hkv) * head_dim;
        const float* v_src = v_in + ((size_t)m * n_kv_head + hkv) * head_dim;

        float kv = k_src[d];
        float sq = orlm_warp_reduce_sum(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = kv * s_red[0] * k_norm_w[d];
        __syncthreads();

        float k_rot = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            k_rot = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }

        float vv = v_src[d];
        float ka = orlm_warp_reduce_max(fabsf(k_rot));
        float va = orlm_warp_reduce_max(fabsf(vv));
        __shared__ float s_vred[8];
        if (lane == 0) {
            s_red[warp] = ka;
            s_vred[warp] = va;
        }
        __syncthreads();
        if (warp == 0) {
            float mk = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : 0.0f);
            float mv = orlm_warp_reduce_max((lane < 8) ? s_vred[lane] : 0.0f);
            if (lane == 0) {
                half hk = __float2half(fmaxf(mk / 448.0f, 1e-7f));
                half hv = __float2half(fmaxf(mv / 448.0f, 1e-7f));
                s_red[0]  = __half2float(hk);
                s_vred[0] = __half2float(hv);
                s_red[1]  = 1.0f / s_red[0];
                s_vred[1] = 1.0f / s_vred[0];
            }
        }
        __syncthreads();

        const int logical_page = pos >> 4;
        const int slot = pos & 15;
        const int32_t phys_page = page_table[logical_page];
        uint8_t* layer_base = kv_pool
            + ((size_t)phys_page * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv_head);

        uint8_t* k_dst = layer_base + (hkv * 16 + slot) * 256;
        uint8_t* v_dst = layer_base + kv_v_off_fn(n_kv_head) + (hkv * 16 + slot) * 256;
        k_dst[d] = orlm_f32_to_fp8_e4m3(k_rot * s_red[1]);
        v_dst[d] = orlm_f32_to_fp8_e4m3(vv    * s_vred[1]);

        if (d == 0) {
            ((half*)(layer_base + kv_ks_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_red[0]);
            ((half*)(layer_base + kv_vs_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_vred[0]);
        }
    }
}

__global__ void k_qk_norm_rope_fp8_kv_write_batched(
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ kv_pool,
    int layer_idx, int n_layers,
    const int32_t* __restrict__ page_tables_base, int pt_stride,
    orlm_batch_meta_t meta, const orlm_batch_meta_t* __restrict__ meta_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    const int m = blockIdx.y;
    const int bid = blockIdx.x;
    const int d = threadIdx.x;
    const int pos = meta_dev ? meta_dev->pos[m] : meta.pos[m];
    const int slot_id = meta_dev ? meta_dev->slot[m] : meta.slot[m];
    const int32_t* page_table = page_tables_base + (size_t)slot_id * pt_stride;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];

    const int warp = d >> 5;
    const int lane = d & 31;

    if (bid < n_head) {
        const int h = bid;
        const float* q_src = qg_in + ((size_t)m * n_head + h) * (2 * head_dim);
        const float* g_src = q_src + head_dim;
        gate_out[((size_t)m * n_head + h) * head_dim + d] = g_src[d];

        float qv = q_src[d];
        float sq = orlm_warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = qv * s_red[0] * q_norm_w[d];
        __syncthreads();

        float out_v = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            out_v = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
        q_out[((size_t)m * n_head + h) * head_dim + d] = out_v;
    } else {
        const int hkv = bid - n_head;
        const float* k_src = k_in + ((size_t)m * n_kv_head + hkv) * head_dim;
        const float* v_src = v_in + ((size_t)m * n_kv_head + hkv) * head_dim;

        float kv = k_src[d];
        float sq = orlm_warp_reduce_sum(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = orlm_warp_reduce_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + eps);
        }
        __syncthreads();
        s_buf[d] = kv * s_red[0] * k_norm_w[d];
        __syncthreads();

        float k_rot = s_buf[d];
        const int half_rot = n_rot >> 1;
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            const float theta = (float)pos * freq;
            float c, sn;
            __sincosf(theta, &sn, &c);
            const float x0 = s_buf[j];
            const float x1 = s_buf[j + half_rot];
            k_rot = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }

        float vv = v_src[d];
        float ka = orlm_warp_reduce_max(fabsf(k_rot));
        float va = orlm_warp_reduce_max(fabsf(vv));
        __shared__ float s_vred[8];
        if (lane == 0) { s_red[warp] = ka; s_vred[warp] = va; }
        __syncthreads();
        if (warp == 0) {
            float mk = orlm_warp_reduce_max((lane < 8) ? s_red[lane] : 0.0f);
            float mv = orlm_warp_reduce_max((lane < 8) ? s_vred[lane] : 0.0f);
            if (lane == 0) {
                half hk = __float2half(fmaxf(mk / 448.0f, 1e-7f));
                half hv = __float2half(fmaxf(mv / 448.0f, 1e-7f));
                s_red[0]  = __half2float(hk);
                s_vred[0] = __half2float(hv);
                s_red[1]  = 1.0f / s_red[0];
                s_vred[1] = 1.0f / s_vred[0];
            }
        }
        __syncthreads();

        const int logical_page = pos >> 4;
        const int slot = pos & 15;
        const int32_t phys_page = page_table[logical_page];
        uint8_t* layer_base = kv_pool
            + ((size_t)phys_page * (size_t)n_layers + (size_t)layer_idx) * kv_layer_bytes_fn(n_kv_head);

        uint8_t* k_dst = layer_base + (hkv * 16 + slot) * 256;
        uint8_t* v_dst = layer_base + kv_v_off_fn(n_kv_head) + (hkv * 16 + slot) * 256;
        k_dst[d] = orlm_f32_to_fp8_e4m3(k_rot * s_red[1]);
        v_dst[d] = orlm_f32_to_fp8_e4m3(vv    * s_vred[1]);

        if (d == 0) {
            ((half*)(layer_base + kv_ks_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_red[0]);
            ((half*)(layer_base + kv_vs_off_fn(n_kv_head)))[hkv * 16 + slot] = __float2half(s_vred[0]);
        }
    }
}


extern "C" {

int orlm_qk_norm_rope_fp8_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_table_dev,
    int M, int pos_start, const int32_t* pos_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    dim3 grid(n_head + n_kv_head, M);
    dim3 block(head_dim);
    k_qk_norm_rope_fp8_kv_write<<<grid, block, 0, ctx->compute_stream>>>(
        qg_in, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        kv_pool, layer_idx, n_layers, page_table_dev,
        pos_start, pos_dev, n_head, n_kv_head, head_dim, n_rot, freq_base, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_q_norm_rope_only(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in,
    const float* q_norm_w,
    float* q_out, float* gate_out,
    int M, int pos_start, const int32_t* pos_dev,
    int n_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    // Only launch bid < n_head -> computes gate_out & Q-norm+RoPE with ZERO KV writes!
    dim3 grid(n_head, M);
    dim3 block(head_dim);
    k_qk_norm_rope_fp8_kv_write<<<grid, block, 0, ctx->compute_stream>>>(
        qg_in, nullptr, nullptr, q_norm_w, nullptr, q_out, gate_out,
        nullptr, 0, 0, nullptr,
        pos_start, pos_dev, n_head, 0, head_dim, n_rot, freq_base, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


int orlm_qk_norm_rope_fp8_kv_write_batched(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    int B, orlm_batch_meta_t meta,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    dim3 grid(n_head + n_kv_head, B);
    dim3 block(head_dim);
    k_qk_norm_rope_fp8_kv_write_batched<<<grid, block, 0, ctx->compute_stream>>>(
        qg_in, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        kv_pool, layer_idx, n_layers, page_tables_base, pt_stride,
        meta, nullptr, n_head, n_kv_head, head_dim, n_rot, freq_base, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qk_norm_rope_fp8_kv_write_batched_dev(
    orlm_cuda_ctx_t* ctx,
    const float* qg_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    uint8_t* kv_pool, int layer_idx, int n_layers,
    const int32_t* page_tables_base, int pt_stride,
    int B, const orlm_batch_meta_t* meta_dev,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    orlm_batch_meta_t dummy = {};
    dim3 grid(n_head + n_kv_head, B);
    dim3 block(head_dim);
    k_qk_norm_rope_fp8_kv_write_batched<<<grid, block, 0, ctx->compute_stream>>>(
        qg_in, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        kv_pool, layer_idx, n_layers, page_tables_base, pt_stride,
        dummy, meta_dev, n_head, n_kv_head, head_dim, n_rot, freq_base, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


} // extern "C"
