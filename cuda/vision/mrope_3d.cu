// cuda/vision/mrope_3d.cu
// Fused QK-Norm + 3D Interleaved M-RoPE + FP8 KV Write (Prefill) &
// Scalar-Delta Decode RoPE + Vision Embedding Scatter for Qwen3.8 / Qwen4.

#include "../orlm_vision_cuda.h"
#include "../orlm_cuda_internal.cuh"
#include "../attention/kv_common.cuh"
#include <cuda_fp16.h>
#include <math.h>

__device__ __forceinline__ int mrope_select_pos(
    int j, int pt, int ph, int pw, int s1, int s2)
{
    const int rem = j % 3;
    if (rem == 1 && j < s1 * 3) return ph;
    if (rem == 2 && j < s2 * 3) return pw;
    return pt;
}

__global__ void k_qk_norm_mrope3d_fp8_kv_write(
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
    int kv_start,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    int s1, int s2,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    const int m = blockIdx.y;
    const int bid = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    const int kv_pos = kv_start + m;
    const int pt = pos_t[m];
    const int ph = pos_h[m];
    const int pw = pos_w[m];

    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    const int warp = d >> 5;
    const int lane = d & 31;
    const int half_rot = n_rot >> 1;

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
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const int rpos = mrope_select_pos(j, pt, ph, pw, s1, s2);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            float c, sn;
            __sincosf((float)rpos * freq, &sn, &c);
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
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const int rpos = mrope_select_pos(j, pt, ph, pw, s1, s2);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            float c, sn;
            __sincosf((float)rpos * freq, &sn, &c);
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

        const int logical_page = kv_pos >> 4;
        const int slot = kv_pos & 15;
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

__global__ void k_qk_norm_rope_delta_fp8_kv_write(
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
    int pos_start_imm, const int32_t* __restrict__ pos_dev, int rope_delta,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    const int m = blockIdx.y;
    const int bid = blockIdx.x;
    const int d = threadIdx.x;
    const int kv_pos = (pos_dev ? (*pos_dev + pos_start_imm) : pos_start_imm) + m;
    const int rpos = kv_pos + rope_delta;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    const int warp = d >> 5;
    const int lane = d & 31;
    const int half_rot = n_rot >> 1;

    if (bid < n_head) {
        const int h = bid;
        const float* q_src = qg_in + ((size_t)m * n_head + h) * (2 * head_dim);
        gate_out[((size_t)m * n_head + h) * head_dim + d] = (q_src + head_dim)[d];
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
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            float c, sn;
            __sincosf((float)rpos * freq, &sn, &c);
            out_v = (d < half_rot) ? (s_buf[j] * c - s_buf[j + half_rot] * sn)
                                   : (s_buf[j] * sn + s_buf[j + half_rot] * c);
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
        if (d < n_rot) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
            float c, sn;
            __sincosf((float)rpos * freq, &sn, &c);
            k_rot = (d < half_rot) ? (s_buf[j] * c - s_buf[j + half_rot] * sn)
                                   : (s_buf[j] * sn + s_buf[j + half_rot] * c);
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
        const int logical_page = kv_pos >> 4;
        const int slot = kv_pos & 15;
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

__global__ void k_vision_scatter_f16_to_f32(
    const half* __restrict__ src,
    float* __restrict__ dst,
    int dst_start, int n_vis, int hidden_size)
{
    const size_t total = (size_t)n_vis * (size_t)hidden_size;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        dst[(size_t)dst_start * (size_t)hidden_size + idx] = __half2float(src[idx]);
    }
}

extern "C" {

int orlm_cuda_qk_norm_mrope3d_fp8_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* d_qg, const float* d_k, const float* d_v,
    const float* d_q_norm_w, const float* d_k_norm_w,
    float* d_q_out, float* d_gate_out, uint8_t* d_kv_pool,
    int layer_idx, int n_layers, const int32_t* d_page_table,
    int kv_start, int M,
    const int32_t* d_pos_t, const int32_t* d_pos_h, const int32_t* d_pos_w,
    int mrope_s0, int mrope_s1, int mrope_s2,
    int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    (void)mrope_s0;
    if (M <= 0) return 0;
    dim3 grid(n_head + n_kv_head, M);
    k_qk_norm_mrope3d_fp8_kv_write<<<grid, head_dim, 0, ctx->compute_stream>>>(
        d_qg, d_k, d_v, d_q_norm_w, d_k_norm_w, d_q_out, d_gate_out, d_kv_pool,
        layer_idx, n_layers, d_page_table, kv_start, d_pos_t, d_pos_h, d_pos_w,
        mrope_s1, mrope_s2, n_head, n_kv_head, head_dim, n_rot, freq_base, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int orlm_cuda_qk_norm_rope_delta_fp8_kv_write(
    orlm_cuda_ctx_t* ctx,
    const float* d_qg, const float* d_k, const float* d_v,
    const float* d_q_norm_w, const float* d_k_norm_w,
    float* d_q_out, float* d_gate_out, uint8_t* d_kv_pool,
    int layer_idx, int n_layers, const int32_t* d_page_table,
    int pos_start_imm, const int32_t* d_pos_dev, int rope_delta,
    int M, int n_head, int n_kv_head, int head_dim, int n_rot,
    float freq_base, float eps)
{
    if (M <= 0) return 0;
    dim3 grid(n_head + n_kv_head, M);
    k_qk_norm_rope_delta_fp8_kv_write<<<grid, head_dim, 0, ctx->compute_stream>>>(
        d_qg, d_k, d_v, d_q_norm_w, d_k_norm_w, d_q_out, d_gate_out, d_kv_pool,
        layer_idx, n_layers, d_page_table, pos_start_imm, d_pos_dev, rope_delta,
        n_head, n_kv_head, head_dim, n_rot, freq_base, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int orlm_cuda_vision_scatter_f16_to_f32(
    orlm_cuda_ctx_t* ctx,
    const uint16_t* d_vis_f16, float* d_hidden_f32,
    int dst_start, int n_vis, int hidden_size)
{
    const size_t total = (size_t)n_vis * (size_t)hidden_size;
    if (total == 0) return 0;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    k_vision_scatter_f16_to_f32<<<blocks, threads, 0, ctx->compute_stream>>>(
        (const half*)d_vis_f16, d_hidden_f32, dst_start, n_vis, hidden_size);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // extern "C"
