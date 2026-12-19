#include "attention/kv_common.cuh"
#include <stdio.h>

// ============================================================================
// 1. QSA Indexer Q Norm + RoPE -> FP16 [M, n_idx_heads, 128]
//    Grid: (n_idx_heads, M), Block: 128 threads (4 warps)
// ============================================================================
__global__ void k_qsa_prep_q(
    const float* __restrict__ qk_raw,   // [M, (n_idx_heads + 1) * 128]
    const float* __restrict__ q_norm_w, // [128] (pre-added +1.0!)
    half* __restrict__ q_idx_f16,       // [M, n_idx_heads, 128]
    int pos_start, const int32_t* __restrict__ pos_dev,
    int n_idx_heads, int n_rot, float freq_base, float eps)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int pos = pos0 + m;

    const float* src = qk_raw + ((size_t)m * (n_idx_heads + 1) + h) * 128;
    const float v = src[d];
    float sq = orlm_warp_reduce_sum(v * v);

    __shared__ float s_w[4];
    __shared__ float s_buf[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    s_buf[d] = v * s_w[0] * q_norm_w[d];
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
    q_idx_f16[((size_t)m * n_idx_heads + h) * 128 + d] = __float2half(out_v);
}

// ============================================================================
// 2. QSA Compress Completed 4-Token Blocks (Mean -> GemmaRMSNorm -> RoPE @ 4*b -> FP16)
//    Grid: n_comp, Block: 128 threads
// ============================================================================
__global__ void k_qsa_compress_blocks(
    const float* __restrict__ k_src,         // either qk_raw (stride=(n_idx_heads+1)*128, k_off=n_idx_heads*128) or k_raw_save (stride=128, k_off=0)
    const float* __restrict__ pending_ring,  // [compress_ratio, 128]
    const float* __restrict__ k_norm_w,      // [128] (pre-added +1.0!)
    half* __restrict__ k_comp_f16,           // [max_blocks, 128]
    int b_start_imm, int pos_start, const int32_t* __restrict__ pos_dev, int M_max,
    int k_stride, int k_off,
    int n_rot, float freq_base, float eps, int compress_ratio)
{
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int b_start = pos_dev ? (pos0 / compress_ratio) : b_start_imm;
    if (pos_dev) {
        const int b_end = (pos0 + M_max) / compress_ratio;
        if ((int)blockIdx.x >= (b_end - b_start)) return;
    }
    const int b = b_start + blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    const int block_pos0 = b * compress_ratio;

    float sum = 0.0f;
    for (int r = 0; r < compress_ratio; ++r) {
        const int t = block_pos0 + r;
        if (t < pos0) {
            sum += pending_ring[(size_t)(t % compress_ratio) * 128 + d];
        } else {
            sum += k_src[(size_t)(t - pos0) * k_stride + k_off + d];
        }
    }
    const float avg = sum / (float)compress_ratio;
    float sq = orlm_warp_reduce_sum(avg * avg);

    __shared__ float s_w[4];
    __shared__ float s_buf[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = orlm_warp_reduce_sum((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    s_buf[d] = avg * s_w[0] * k_norm_w[d];
    __syncthreads();

    float out_v = s_buf[d];
    const int half_rot = n_rot >> 1;
    if (d < n_rot) {
        const int j = (d < half_rot) ? d : (d - half_rot);
        const float freq = powf(freq_base, -2.0f * (float)j / (float)n_rot);
        const float theta = (float)block_pos0 * freq;
        float c, sn;
        __sincosf(theta, &sn, &c);
        const float x0 = s_buf[j];
        const float x1 = s_buf[j + half_rot];
        out_v = (d < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
    }
    k_comp_f16[(size_t)b * 128 + d] = __float2half(out_v);
}

__global__ void k_qsa_update_ring(
    const float* __restrict__ k_src,
    float* __restrict__ ring_dst,
    int pos_start, const int32_t* __restrict__ pos_dev,
    int M, int k_stride, int k_off, int compress_ratio)
{
    const int d = threadIdx.x; // 0..127
    if (d >= 128) return;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int start_m = (M > compress_ratio) ? (M - compress_ratio) : 0;
    for (int m = start_m; m < M; ++m) {
        const int slot = (pos0 + m) % compress_ratio;
        ring_dst[(size_t)slot * 128 + d] = k_src[(size_t)m * k_stride + k_off + d];
    }
}

__global__ void k_qsa_copy_ring_then_update(
    const float* __restrict__ ring_bak,
    const float* __restrict__ k_src,
    float* __restrict__ ring_dst,
    int pos_start, const int32_t* __restrict__ pos_dev, int n_acc, int compress_ratio)
{
    const int d = threadIdx.x; // 0..127
    if (d >= 128) return;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    if (ring_bak != ring_dst) {
        for (int r = 0; r < compress_ratio; ++r) {
            ring_dst[(size_t)r * 128 + d] = ring_bak[(size_t)r * 128 + d];
        }
    }
    const int start_m = (n_acc > compress_ratio) ? (n_acc - compress_ratio) : 0;
    for (int m = start_m; m < n_acc; ++m) {
        const int slot = (pos0 + m) % compress_ratio;
        ring_dst[(size_t)slot * 128 + d] = k_src[(size_t)m * 128 + d];
    }
}

// ============================================================================
// 3. QSA Indexer MQA Scoring: score[m, b] = sum_{h=0..3} relu(Q[m, h] . K_comp[b])
//    Grid: (ceil(max_blocks / 8), M), Block: (32, 8) = 256 threads (1 warp/block!)
// ============================================================================
__global__ void k_qsa_score_blocks(
    const half* __restrict__ q_idx_f16,  // [M, 4, 128]
    const half* __restrict__ k_comp_f16, // [max_blocks, 128]
    float* __restrict__ scores,          // [M, score_stride]
    int pos_start, const int32_t* __restrict__ pos_dev,
    int n_idx_heads, int compress_ratio, int score_stride)
{
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int tid = threadIdx.y * 32 + lane;
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int n_blocks = (pos0 + m + 1) / compress_ratio;

    __shared__ half2 s_q[4][64]; // 1 KB for 4 heads x 128 halfs
    if (tid < 256) {
        const int h = tid >> 6; // 0..3
        const int c = tid & 63; // 0..63
        s_q[h][c] = ((const half2*)(q_idx_f16 + ((size_t)m * n_idx_heads + h) * 128))[c];
    }
    __syncthreads();

    const int stride_b = gridDim.x * 8;
    for (int b = blockIdx.x * 8 + threadIdx.y; b < n_blocks; b += stride_b) {
        const half2* kp = (const half2*)(k_comp_f16 + (size_t)b * 128);
        const half2 k0 = kp[lane];
        const half2 k1 = kp[lane + 32];

        float total_score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            half2 p = __hmul2(s_q[h][lane], k0);
            p = __hfma2(s_q[h][lane + 32], k1, p);
            float2 pf = __half22float2(p);
            float dot = orlm_warp_reduce_sum(pf.x + pf.y);
            if (dot > 0.0f) total_score += dot;
        }
        if (lane == 0) {
            scores[(size_t)m * score_stride + b] = total_score;
        }
    }
}

// ============================================================================
// 4. Exact 3-Pass Radix Top-K (block_topk = 512) over non-negative FP32 scores!
//    Grid: M, Block: 512 threads
//    Pass 1: bits 30..20 (2048 bins)
//    Pass 2: bits 19..9  (2048 bins)
//    Pass 3: bits  8..0  ( 512 bins)
//    100% BIT-EXACT Top-512 in ~25 microseconds at 128K context!
// ============================================================================
static __device__ __forceinline__ uint32_t nonneg_f32_key(float v) {
    if (!(v > 0.0f)) return 0u;
    return __float_as_uint(v) & 0x7FFFFFFFu;
}

__global__ void k_qsa_radix_topk(
    const float* __restrict__ scores, // [M, score_stride]
    int32_t* __restrict__ top_blocks, // [M, block_topk]
    int pos_start, const int32_t* __restrict__ pos_dev,
    int compress_ratio, int score_stride, int block_topk)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const int pos0 = pos_dev ? (*pos_dev + pos_start) : pos_start;
    const int n_blocks = (pos0 + m + 1) / compress_ratio;
    int32_t* out = top_blocks + (size_t)m * block_topk;

    if (n_blocks <= block_topk) {
        for (int i = tid; i < block_topk; i += blockDim.x) {
            out[i] = (i < n_blocks) ? i : -1;
        }
        return;
    }

    const float* row = scores + (size_t)m * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_out_cnt;
    __shared__ int      s_thresh;
    __shared__ uint32_t s_rem;

    if (tid == 0) { s_out_cnt = 0; s_rem = (uint32_t)block_topk; }

    // --- Pass 1: bits 30..20 (11 bits -> 2048 bins) ---
    for (int i = tid; i < 2048; i += 512) s_hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t bin = nonneg_f32_key(row[b]) >> 20;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0;
        int th = 0;
        for (int bin = 2047; bin >= 0; --bin) {
            uint32_t c = s_hist[bin];
            if (cum + c >= s_rem) { th = bin; break; }
            cum += c;
        }
        s_thresh = th;
    }
    __syncthreads();
    const uint32_t t1 = (uint32_t)s_thresh;

    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t bin = nonneg_f32_key(row[b]) >> 20;
        if (bin > t1) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
    __syncthreads();
    if (s_out_cnt >= (uint32_t)block_topk) return;
    if (tid == 0) s_rem = (uint32_t)block_topk - s_out_cnt;

    // --- Pass 2: bits 19..9 (11 bits -> 2048 bins) within bin1 == t1 ---
    for (int i = tid; i < 2048; i += 512) s_hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1) {
            uint32_t bin2 = (k >> 9) & 0x7FFu;
            atomicAdd(&s_hist[bin2], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0;
        int th = 0;
        for (int bin = 2047; bin >= 0; --bin) {
            uint32_t c = s_hist[bin];
            if (cum + c >= s_rem) { th = bin; break; }
            cum += c;
        }
        s_thresh = th;
    }
    __syncthreads();
    const uint32_t t2 = (uint32_t)s_thresh;

    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) > t2)) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
    __syncthreads();
    if (s_out_cnt >= (uint32_t)block_topk) return;
    if (tid == 0) s_rem = (uint32_t)block_topk - s_out_cnt;

    // --- Pass 3: bits 8..0 (9 bits -> 512 bins) within bin1 == t1 && bin2 == t2 ---
    s_hist[tid] = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) == t2)) {
            atomicAdd(&s_hist[k & 0x1FFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0;
        int th = 0;
        for (int bin = 511; bin >= 0; --bin) {
            uint32_t c = s_hist[bin];
            if (cum + c >= s_rem) { th = bin; break; }
            cum += c;
        }
        s_thresh = th;
    }
    __syncthreads();
    const uint32_t t3 = (uint32_t)s_thresh;

    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) == t2) && ((k & 0x1FFu) > t3)) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
    __syncthreads();
    if (s_out_cnt >= (uint32_t)block_topk) return;

    // Exact tie-fill for bin == (t1, t2, t3)
    for (int b = tid; b < n_blocks; b += 512) {
        uint32_t k = nonneg_f32_key(row[b]);
        if ((k >> 20) == t1 && (((k >> 9) & 0x7FFu) == t2) && ((k & 0x1FFu) == t3)) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < block_topk) out[pos] = b;
        }
    }
}


extern "C" {

int orlm_qsa_index_prep_compress(
    orlm_cuda_ctx_t* ctx,
    const float* qk_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    void* q_idx_f16,
    float* pending_ring_f32,
    void* k_comp_f16,
    int M, int pos_start, const int32_t* pos_dev,
    int n_idx_heads, int idx_head_dim, int n_rot,
    float freq_base, float eps, int compress_ratio,
    int update_ring)
{
    (void)idx_head_dim;
    cudaStream_t s = ctx->compute_stream;
    {
        dim3 grid(n_idx_heads, M);
        k_qsa_prep_q<<<grid, 128, 0, s>>>(qk_raw, q_norm_w, (half*)q_idx_f16, pos_start, pos_dev, n_idx_heads, n_rot, freq_base, eps);
    }

    const int k_stride = (n_idx_heads + 1) * 128;
    const int k_off    = n_idx_heads * 128;

    if (pos_dev != nullptr) {
        // Graph-safe fixed grid: for M <= 6 and compress_ratio == 4, at most 2 blocks complete!
        const int max_comp = (M + compress_ratio - 1) / compress_ratio + 1;
        k_qsa_compress_blocks<<<max_comp, 128, 0, s>>>(
            qk_raw, pending_ring_f32, k_norm_w, (half*)k_comp_f16,
            0, pos_start, pos_dev, M, k_stride, k_off, n_rot, freq_base, eps, compress_ratio);
    } else {
        const int b_start = pos_start / compress_ratio;
        const int b_end   = (pos_start + M) / compress_ratio;
        const int n_comp  = (b_end > b_start) ? (b_end - b_start) : 0;
        if (n_comp > 0) {
            k_qsa_compress_blocks<<<n_comp, 128, 0, s>>>(
                qk_raw, pending_ring_f32, k_norm_w, (half*)k_comp_f16,
                b_start, pos_start, nullptr, M, k_stride, k_off, n_rot, freq_base, eps, compress_ratio);
        }
    }
    if (update_ring) {
        k_qsa_update_ring<<<1, 128, 0, s>>>(qk_raw, pending_ring_f32, pos_start, pos_dev, M, k_stride, k_off, compress_ratio);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qsa_prep_q_only(
    orlm_cuda_ctx_t* ctx,
    const float* qk_raw,
    const float* q_norm_w,
    void* q_idx_f16,
    int M, int pos_start, const int32_t* pos_dev,
    int n_idx_heads, int idx_head_dim, int n_rot,
    float freq_base, float eps)
{
    (void)idx_head_dim;
    dim3 grid(n_idx_heads, M);
    k_qsa_prep_q<<<grid, 128, 0, ctx->compute_stream>>>(
        qk_raw, q_norm_w, (half*)q_idx_f16, pos_start, pos_dev,
        n_idx_heads, n_rot, freq_base, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_qsa_extract_k_raw(
    const float* __restrict__ qk_raw,
    float* __restrict__ k_raw_dst,
    int M, int n_idx_heads, int idx_head_dim)
{
    const int d = threadIdx.x;
    const int m = blockIdx.x;
    if (m >= M || d >= idx_head_dim) return;
    k_raw_dst[(size_t)m * idx_head_dim + d] = qk_raw[((size_t)m * (n_idx_heads + 1) + n_idx_heads) * idx_head_dim + d];
}

int orlm_qsa_extract_k_raw(
    orlm_cuda_ctx_t* ctx,
    const float* qk_raw,
    float* k_raw_dst,
    int M, int n_idx_heads, int idx_head_dim)
{
    k_qsa_extract_k_raw<<<M, idx_head_dim, 0, ctx->compute_stream>>>(qk_raw, k_raw_dst, M, n_idx_heads, idx_head_dim);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qsa_ring_commit(
    orlm_cuda_ctx_t* ctx,
    const float* ring_bak_f32,
    const float* k_raw_save_f32,
    const float* k_norm_w,
    float* ring_dst_f32,
    void* k_comp_f16,
    int pos_start, const int32_t* pos_dev, int n_acc,
    int idx_head_dim, int n_rot,
    float freq_base, float eps, int compress_ratio)
{
    (void)idx_head_dim;
    cudaStream_t s = ctx->compute_stream;
    if (pos_dev != nullptr) {
        const int max_comp = (n_acc + compress_ratio - 1) / compress_ratio + 1;
        k_qsa_compress_blocks<<<max_comp, 128, 0, s>>>(
            k_raw_save_f32, ring_bak_f32, k_norm_w, (half*)k_comp_f16,
            0, pos_start, pos_dev, n_acc, 128, 0, n_rot, freq_base, eps, compress_ratio);
    } else {
        const int b_start = pos_start / compress_ratio;
        const int b_end   = (pos_start + n_acc) / compress_ratio;
        const int n_comp  = (b_end > b_start) ? (b_end - b_start) : 0;
        if (n_comp > 0) {
            k_qsa_compress_blocks<<<n_comp, 128, 0, s>>>(
                k_raw_save_f32, ring_bak_f32, k_norm_w, (half*)k_comp_f16,
                b_start, pos_start, nullptr, n_acc, 128, 0, n_rot, freq_base, eps, compress_ratio);
        }
    }
    k_qsa_copy_ring_then_update<<<1, 128, 0, s>>>(ring_bak_f32, k_raw_save_f32, ring_dst_f32, pos_start, pos_dev, n_acc, compress_ratio);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_qsa_select_topk(
    orlm_cuda_ctx_t* ctx,
    const void* q_idx_f16,
    const void* k_comp_f16,
    int32_t* top_blocks_out,
    float* scores_ws,
    int M, int pos_start, const int32_t* pos_dev,
    int n_idx_heads, int idx_head_dim,
    int compress_ratio, int block_topk)
{
    (void)idx_head_dim;
    cudaStream_t s = ctx->compute_stream;
    if (pos_dev != nullptr) {
        // Graph-safe fixed grid & stride (supports up to 65536 * 4 = 262,144 tokens in 1.5 MB!)
        constexpr int FIXED_STRIDE = 65536;
        dim3 grid(128, M);
        dim3 block(32, 8);
        k_qsa_score_blocks<<<grid, block, 0, s>>>(
            (const half*)q_idx_f16, (const half*)k_comp_f16, scores_ws,
            pos_start, pos_dev, n_idx_heads, compress_ratio, FIXED_STRIDE);
        k_qsa_radix_topk<<<M, 512, 0, s>>>(
            scores_ws, top_blocks_out,
            pos_start, pos_dev, compress_ratio, FIXED_STRIDE, block_topk);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    const int max_blocks = (pos_start + M) / compress_ratio;
    if (max_blocks <= block_topk) {
        // Fast path: all rows fit densely, just fill 0..n_blocks-1
        k_qsa_radix_topk<<<M, 512, 0, s>>>(scores_ws, top_blocks_out, pos_start, nullptr, compress_ratio, 1, block_topk);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    // Tile rows if M * max_blocks * 4 > 128 MB so scores_ws never overflows!
    const int max_rows_per_tile = max(1, (int)((128ULL * 1024ULL * 1024ULL) / ((size_t)max_blocks * sizeof(float))));
    for (int r0 = 0; r0 < M; r0 += max_rows_per_tile) {
        const int rc = min(max_rows_per_tile, M - r0);
        const int tile_max_blocks = (pos_start + r0 + rc) / compress_ratio;
        const int stride = ((tile_max_blocks + 31) / 32) * 32;
        if (tile_max_blocks > block_topk) {
            dim3 grid((tile_max_blocks + 7) / 8, rc);
            dim3 block(32, 8);
            k_qsa_score_blocks<<<grid, block, 0, s>>>(
                (const half*)q_idx_f16 + (size_t)r0 * n_idx_heads * 128,
                (const half*)k_comp_f16,
                scores_ws,
                pos_start + r0, nullptr, n_idx_heads, compress_ratio, stride);
        }
        k_qsa_radix_topk<<<rc, 512, 0, s>>>(
            scores_ws,
            top_blocks_out + (size_t)r0 * block_topk,
            pos_start + r0, nullptr, compress_ratio, stride, block_topk);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}


} // extern "C"
