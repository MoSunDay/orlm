#include "deltanet/deltanet_internal.cuh"
#include "quant_tables.cuh"
#include <stdio.h>
#include <math.h>

// ============================================================================
// 3. Chunkwise Parallel WY Gated DeltaNet on V100 FP16 Tensor Cores!
//    Chunk size C = 64, head_dim D = 128, H_k = 16, H_v = 48 (hk = h % 16)
//    All chunks' intra-chunk ops run 100% in parallel across chunks & heads!
//    Inter-chunk recurrence runs via cuBLAS FP16 Tensor Core batched GEMMs!
// ============================================================================
static constexpr int CHUNK_C = 64;

// Stage A: Prepare chunked tensors!
//   q_norm_f16 [NC, H_k, 64, 128]
//   k_norm_f16 [NC, H_k, 64, 128]
//   q_dec_f16  [NC, H_v, 64, 128] = q_norm[hk] * exp(G_i)
//   k_dec_f16  [NC, H_v, 64, 128] = k_norm[hk] * exp(G_last - G_i)
//   bk_f16     [NC, H_v, 64, 128] = beta_i * exp(G_i) * k_norm[hk]
//   bv_f16     [NC, H_v, 64, 128] = beta_i * v_i
//   g_cum      [NC, H_v, 64]      F32
//   beta_out   [NC, H_v, 64]      F32
//   g_last_exp [NC, H_v]          F32 = exp(G_last)
__global__ void k_gdn_chunk_prep_qk(
    const float* __restrict__ qkv_conv_silu, // [M, conv_dim]
    half* __restrict__ q_norm_f16,           // [NC, H_k, 64, 128]
    half* __restrict__ k_norm_f16,           // [NC, H_k, 64, 128]
    float* __restrict__ q_norm_f32,          // [NC, H_k, 64, 128]
    float* __restrict__ k_norm_f32,          // [NC, H_k, 64, 128]
    int M, int NC, int H_k, int H_v, float eps)
{
    const int hk = blockIdx.x;
    const int c  = blockIdx.y;
    const int i  = blockIdx.z; // 0..63
    const int d  = threadIdx.x; // 0..127
    const int t  = c * CHUNK_C + i;

    const size_t dst_off = (((size_t)c * H_k + hk) * CHUNK_C + i) * 128 + d;
    if (t >= M) {
        q_norm_f16[dst_off] = __float2half(0.0f);
        k_norm_f16[dst_off] = __float2half(0.0f);
        q_norm_f32[dst_off] = 0.0f;
        k_norm_f32[dst_off] = 0.0f;
        return;
    }

    const int conv_dim = (2 * H_k + H_v) * 128;
    const float* row = qkv_conv_silu + (size_t)t * conv_dim;
    const float qv = row[hk * 128 + d];
    const float kv = row[(H_k + hk) * 128 + d];

    const int warp = d >> 5;
    const int lane = d & 31;
    float sq_q = orlm_warp_reduce_sum(qv * qv);
    float sq_k = orlm_warp_reduce_sum(kv * kv);
    __shared__ float sqs[4], sks[4];
    if (lane == 0) { sqs[warp] = sq_q; sks[warp] = sq_k; }
    __syncthreads();
    if (warp == 0) {
        float tq = orlm_warp_reduce_sum((lane < 4) ? sqs[lane] : 0.0f);
        float tk = orlm_warp_reduce_sum((lane < 4) ? sks[lane] : 0.0f);
        if (lane == 0) {
            sqs[0] = rsqrtf(tq + eps);
            sks[0] = rsqrtf(tk + eps);
        }
    }
    __syncthreads();

    float qn = qv * sqs[0];
    float kn = kv * sks[0];
    q_norm_f32[dst_off] = qn;
    k_norm_f32[dst_off] = kn;
    q_norm_f16[dst_off] = __float2half(qn);
    k_norm_f16[dst_off] = __float2half(kn);
}

// Compute cumsum G[c, h, 0..63], beta[c, h, 0..63], g_last_exp[c, h],
// AND materialize q_dec_f16, k_dec_f16, bk_f16, bv_f16!
// Grid: (H_v=48, NC), Block: 128 threads
__global__ void k_gdn_chunk_prep_hv(
    const float* __restrict__ qkv_conv_silu,
    const float* __restrict__ q_norm_f32, // [NC, H_k, 64, 128]
    const float* __restrict__ k_norm_f32, // [NC, H_k, 64, 128]
    const float* __restrict__ alpha_raw,  // [M, H_v]
    const float* __restrict__ beta_raw,   // [M, H_v]
    const float* __restrict__ dt_bias,    // [H_v]
    const float* __restrict__ ssm_a,      // [H_v]
    float* __restrict__ g_cum,            // [NC, H_v, 64]
    float* __restrict__ beta_out,         // [NC, H_v, 64]
    float* __restrict__ g_last_exp,       // [NC, H_v]
    half* __restrict__ q_dec_f16,         // [NC, H_v, 64, 128]
    half* __restrict__ k_dec_f16,         // [NC, H_v, 64, 128]
    half* __restrict__ bk_f16,            // [NC, H_v, 64, 128]
    half* __restrict__ bv_f16,            // [NC, H_v, 64, 128]
    int M, int H_k, int H_v, int head_grouped)
{
    const int h  = blockIdx.x;
    const int c  = blockIdx.y;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int d  = threadIdx.x; // 0..127

    __shared__ float s_g[CHUNK_C];
    __shared__ float s_b[CHUNK_C];

    if (d < CHUNK_C) {
        int t = c * CHUNK_C + d;
        if (t < M) {
            float al = alpha_raw[(size_t)t * H_v + h] + dt_bias[h];
            float sp = (al > 20.0f) ? al : log1pf(expf(al));
            s_g[d] = sp * ssm_a[h];
            s_b[d] = 1.0f / (1.0f + expf(-beta_raw[(size_t)t * H_v + h]));
        } else {
            s_g[d] = 0.0f;
            s_b[d] = 0.0f;
        }
    }
    __syncthreads();

    // Inclusive prefix sum over 64 elements by thread 0 (64 adds = ~60 cycles, exact FP32!)
    if (d == 0) {
        float acc = 0.0f;
        for (int i = 0; i < CHUNK_C; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
        }
        g_last_exp[(size_t)c * H_v + h] = expf(s_g[CHUNK_C - 1]);
    }
    __syncthreads();

    const size_t ch_idx = (size_t)c * H_v + h;
    if (d < CHUNK_C) {
        g_cum[ch_idx * CHUNK_C + d]    = s_g[d];
        beta_out[ch_idx * CHUNK_C + d] = s_b[d];
    }

    const float g_last = s_g[CHUNK_C - 1];
    const int conv_dim = (2 * H_k + H_v) * 128;
    const float* qn_base = q_norm_f32 + ((size_t)c * H_k + hk) * CHUNK_C * 128;
    const float* kn_base = k_norm_f32 + ((size_t)c * H_k + hk) * CHUNK_C * 128;

    half* qd_base = q_dec_f16 + ch_idx * CHUNK_C * 128;
    half* kd_base = k_dec_f16 + ch_idx * CHUNK_C * 128;
    half* bk_base = bk_f16    + ch_idx * CHUNK_C * 128;
    half* bv_base = bv_f16    + ch_idx * CHUNK_C * 128;

    for (int i = 0; i < CHUNK_C; ++i) {
        int t = c * CHUNK_C + i;
        if (t < M) {
            float eg  = expf(s_g[i]);
            float egd = expf(g_last - s_g[i]);
            float b   = s_b[i];
            float qn  = qn_base[i * 128 + d];
            float kn  = kn_base[i * 128 + d];
            float vv  = qkv_conv_silu[(size_t)t * conv_dim + (2 * H_k + h) * 128 + d];

            qd_base[i * 128 + d] = __float2half(qn * eg);
            kd_base[i * 128 + d] = __float2half(kn * egd);
            bk_base[i * 128 + d] = __float2half(kn * (b * eg));
            bv_base[i * 128 + d] = __float2half(vv * b);
        } else {
            qd_base[i * 128 + d] = __float2half(0.0f);
            kd_base[i * 128 + d] = __float2half(0.0f);
            bk_base[i * 128 + d] = __float2half(0.0f);
            bv_base[i * 128 + d] = __float2half(0.0f);
        }
    }
}

// Stage B: Form A = strictly_lower(beta_i * exp(G_i - G_j) * KK[i,j]),
//          Invert T = (I + A)^-1 in shared memory (FP32!), store T_f16 [NC, H_v, 64, 64]
//          AND form M_attn_f16 [NC, H_v, 64, 64] = (j<=i) ? exp(G_i - G_j) * QK[i,j] : 0
// Grid: (H_v=48, NC), Block: 64 threads (1 thread per column j in 0..63!)
__global__ void k_gdn_chunk_solve_T_and_M(
    const float* __restrict__ kk_raw,   // [NC, H_k, 64, 64] (row-major: kk[i,j] = k_i . k_j)
    const float* __restrict__ qk_raw,   // [NC, H_k, 64, 64] (row-major: qk[i,j] = q_i . k_j)
    const float* __restrict__ g_cum,    // [NC, H_v, 64]
    const float* __restrict__ beta_in,  // [NC, H_v, 64]
    half* __restrict__ T_f16,           // [NC, H_v, 64, 64]
    half* __restrict__ M_attn_f16,      // [NC, H_v, 64, 64]
    int H_k, int H_v, int head_grouped)
{
    const int h  = blockIdx.x;
    const int c  = blockIdx.y;
    const int hk = head_grouped ? (h / (H_v / H_k)) : (h % H_k);
    const int j  = threadIdx.x; // 0..63

    const size_t ch_v = (size_t)c * H_v + h;
    const size_t ch_k = (size_t)c * H_k + hk;

    __shared__ float s_g[CHUNK_C];
    __shared__ float s_b[CHUNK_C];
    __shared__ float s_T[CHUNK_C][CHUNK_C + 1]; // +1 padding avoids bank conflicts!

    s_g[j] = g_cum[ch_v * CHUNK_C + j];
    s_b[j] = beta_in[ch_v * CHUNK_C + j];
    __syncthreads();

    const float* kk = kk_raw + ch_k * CHUNK_C * CHUNK_C;
    const float* qk = qk_raw + ch_k * CHUNK_C * CHUNK_C;
    half* M_out = M_attn_f16 + ch_v * CHUNK_C * CHUNK_C;
    half* T_out = T_f16      + ch_v * CHUNK_C * CHUNK_C;

    // 1. Build A into s_T (and emit M_attn_f16 in the same sweep!)
    const float gj = s_g[j];
    for (int i = 0; i < CHUNK_C; ++i) {
        if (j <= i) {
            float decay = expf(fminf(s_g[i] - gj, 0.0f));
            M_out[i * CHUNK_C + j] = __float2half(qk[i * CHUNK_C + j] * decay);
            if (j < i) {
                s_T[i][j] = s_b[i] * decay * kk[i * CHUNK_C + j];
            } else {
                s_T[i][j] = 1.0f;
            }
        } else {
            M_out[i * CHUNK_C + j] = __float2half(0.0f);
            s_T[i][j] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Forward substitution: (I + A) T = I -> for each row i = 1..63:
    //    T[i, j] = -sum_{r=j}^{i-1} A[i, r] * T[r, j]   for j < i
    //    Since we process i = 1..63 sequentially, A[i, r] is still untouched in row i of s_T
    //    while T[r, j] for r < i is already solved in rows 0..i-1 of s_T!
    //    All 64 threads compute columns j = 0..63 in parallel!
    for (int i = 1; i < CHUNK_C; ++i) {
        float acc = 0.0f;
        if (j < i) {
            for (int r = j; r < i; ++r) {
                acc -= s_T[i][r] * s_T[r][j];
            }
        }
        __syncthreads();
        if (j < i) {
            s_T[i][j] = acc;
        }
        __syncthreads();
    }

    for (int i = 0; i < CHUNK_C; ++i) {
        T_out[i * CHUNK_C + j] = __float2half(s_T[i][j]);
    }
}

// Convert H [H_v, 128, 128] (stored transposed as S[h][col][i]) -> H_f16 [H_v, 128, 128] (row-major H[h][i][col]!)
// Note: state in decode is S[h][col][i], where col = V dim, i = K dim!
// For Tensor Core GEMMs:
//   W[64, 128(K)] @ H[128(K), 128(V)] -> Delta[64, 128(V)]
//   Q[64, 128(K)] @ H[128(K), 128(V)] -> O[64, 128(V)]
//   H_new[128(K), 128(V)] = exp(G_last)*H + K_dec[64, 128(K)]^T @ Delta[64, 128(V)]
// Notice that in column-major (or transposed), S[h][col][i] IS literally H[h] stored in COLUMN-MAJOR [128(K), 128(V)] (or row-major [128(V), 128(K)] = H^T)!!
// SO WE DON'T EVEN NEED TO TRANSPOSE H!!
// Let's verify:
//   ssm_state[h] has element (col, i) at offset col*128 + i -> that is H^T [128(V), 128(K)] row-major!
//   Then:
//     (W @ H) = W [64, 128] @ (H^T [128, 128])^T!
//     (Q_dec @ H) = Q_dec [64, 128] @ (H^T [128, 128])^T!
//     (H^T)_new = g_last * (H^T) + Delta^T [128(V), 64] @ K_dec [64, 128(K)]!
//   ZERO TRANSPOSE! 100% COALESCED!
__global__ void k_f32_to_f16_batch(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

__global__ void k_scale_H_and_cast_delta(
    float* __restrict__ ssm_state,         // [H_v, 128*128]
    const float* __restrict__ g_last_exp,  // [H_v] for current chunk
    const float* __restrict__ delta_f32,   // [H_v, 64*128]
    half* __restrict__ delta_f16,          // [H_v, 64*128]
    int H_v)
{
    const int h = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = g_last_exp[h];
    if (idx < 128 * 128) {
        size_t off = (size_t)h * 128 * 128 + idx;
        ssm_state[off] *= g;
    }
    if (idx < CHUNK_C * 128) {
        size_t off = (size_t)h * CHUNK_C * 128 + idx;
        delta_f16[off] = __float2half(delta_f32[off]);
    }
}

// Reorder O [NC, H_v, 64, 128] -> fused RMSNormGated -> out [M, H_v, 128] (f32 + optional f16!)
__global__ void k_gdn_chunk_out_norm_gated(
    const float* __restrict__ O_chunked, // [NC, H_v, 64, 128]
    const float* __restrict__ z_in,      // [M, H_v, 128]
    const float* __restrict__ norm_w,    // [128]
    float* __restrict__ out_f32,
    half* __restrict__ out_f16,
    int M, int H_v, float eps, int gate_sigmoid)
{
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= M) return;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;

    const int c = t / CHUNK_C;
    const int i = t % CHUNK_C;
    const float qk_scale = 0.08838834764831845f; // 1/sqrt(128)
    const float x = O_chunked[(((size_t)c * H_v + h) * CHUNK_C + i) * 128 + d] * qk_scale;

    float sq = orlm_warp_reduce_sum(x * x);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = orlm_warp_reduce_sum((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(v / 128.0f + eps);
    }
    __syncthreads();

    const size_t out_idx = ((size_t)t * H_v + h) * 128 + d;
    const float z = z_in[out_idx];
    const float sig_z = 1.0f / (1.0f + expf(-z));
    const float gate_z = gate_sigmoid ? sig_z : (z * sig_z);
    const float val = x * s_w[0] * norm_w[d] * gate_z;

    if (out_f32) out_f32[out_idx] = val;
    if (out_f16) out_f16[out_idx] = __float2half(val);
}

// Helper for row-major strided batched GEMM via cuBLAS (C = alpha * op(A) @ op(B) + beta * C)
// Row-major A [m, k], B [k, n] -> C [m, n] == Col-major C^T [n, m] = B^T @ A^T
static int batched_gemm_rm(
    cublasHandle_t handle,
    bool transA, bool transB,
    int m, int n, int k,
    float alpha, float beta,
    const void* A, cudaDataType_t typeA, int lda_rm, long long strideA,
    const void* B, cudaDataType_t typeB, int ldb_rm, long long strideB,
    void* C,       cudaDataType_t typeC, int ldc_rm, long long strideC,
    int batch_count)
{
    cublasOperation_t opA_cm = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opB_cm = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle,
        opA_cm, opB_cm,
        n, m, k,
        &alpha,
        B, typeB, ldb_rm, strideB,
        A, typeA, lda_rm, strideA,
        &beta,
        C, typeC, ldc_rm, strideC,
        batch_count,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "batched_gemm_rm failed: st=%d m=%d n=%d k=%d B=%d\n", (int)st, m, n, k, batch_count);
        return -1;
    }
    return 0;
}


extern "C" {

int orlm_gdn_prefill_chunked(
    orlm_cuda_ctx_t* ctx,
    const float* qkv_conv_silu,
    const float* z_in,
    const float* alpha_raw,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float*       ssm_state,
    float*       out_f32,
    void*        out_f16,
    void*        workspace,
    size_t       workspace_bytes,
    int M, int H_k, int H_v, int head_dim, float eps,
    int head_grouped,
    int gate_sigmoid)
{
    (void)head_dim;
    // For tiny M < 16, decode kernel is already optimal (<0.1ms) and needs zero workspace!
    if (M < 16) {
        return gdn_decode_small_prefill(
            ctx, qkv_conv_silu, z_in, alpha_raw, beta_raw, dt_bias, ssm_a, ssm_norm_w,
            ssm_state, out_f32, out_f16, M, H_k, H_v, eps, head_grouped, gate_sigmoid);
    }

    cudaStream_t s = ctx->compute_stream;
    const int NC = (M + CHUNK_C - 1) / CHUNK_C;
    const size_t B_k = (size_t)NC * H_k;
    const size_t B_v = (size_t)NC * H_v;

    // Carve workspace (aligned to 256 bytes)
    uint8_t* ptr = (uint8_t*)workspace;
    auto alloc_ws = [&](size_t bytes) -> void* {
        bytes = (bytes + 255) & ~size_t(255);
        void* p = ptr;
        ptr += bytes;
        return p;
    };

    half*  q_norm_f16 = (half*) alloc_ws(B_k * CHUNK_C * 128 * sizeof(half));
    half*  k_norm_f16 = (half*) alloc_ws(B_k * CHUNK_C * 128 * sizeof(half));
    float* q_norm_f32 = (float*)alloc_ws(B_k * CHUNK_C * 128 * sizeof(float));
    float* k_norm_f32 = (float*)alloc_ws(B_k * CHUNK_C * 128 * sizeof(float));

    float* kk_raw     = (float*)alloc_ws(B_k * CHUNK_C * CHUNK_C * sizeof(float));
    float* qk_raw     = (float*)alloc_ws(B_k * CHUNK_C * CHUNK_C * sizeof(float));

    float* g_cum      = (float*)alloc_ws(B_v * CHUNK_C * sizeof(float));
    float* beta_buf   = (float*)alloc_ws(B_v * CHUNK_C * sizeof(float));
    float* g_last_exp = (float*)alloc_ws(B_v * sizeof(float));

    half*  q_dec_f16  = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    half*  k_dec_f16  = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    half*  bk_f16     = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    half*  bv_f16     = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));

    half*  T_f16      = (half*) alloc_ws(B_v * CHUNK_C * CHUNK_C * sizeof(half));
    half*  M_attn_f16 = (half*) alloc_ws(B_v * CHUNK_C * CHUNK_C * sizeof(half));

    half*  W_f16      = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    float* U_f32      = (float*)alloc_ws(B_v * CHUNK_C * 128 * sizeof(float)); // also holds Delta_f32 in-place!
    half*  Delta_f16  = (half*) alloc_ws(B_v * CHUNK_C * 128 * sizeof(half));
    float* O_f32      = (float*)alloc_ws(B_v * CHUNK_C * 128 * sizeof(float));
    half*  H_f16      = (half*) alloc_ws((size_t)H_v * 128 * 128 * sizeof(half));

    size_t used = (size_t)(ptr - (uint8_t*)workspace);
    if (used > workspace_bytes) {
        fprintf(stderr, "orlm_gdn_prefill_chunked: workspace too small! need %zu, have %zu\n", used, workspace_bytes);
        return -1;
    }

    // 1. Prep Q, K normalized (parallel over NC * H_k * 64)
    {
        dim3 grid(H_k, NC, CHUNK_C);
        k_gdn_chunk_prep_qk<<<grid, 128, 0, s>>>(
            qkv_conv_silu, q_norm_f16, k_norm_f16, q_norm_f32, k_norm_f32, M, NC, H_k, H_v, eps);
    }

    // 2. Prep G_cum, beta, q_dec, k_dec, bk, bv (parallel over NC * H_v)
    {
        dim3 grid(H_v, NC);
        k_gdn_chunk_prep_hv<<<grid, 128, 0, s>>>(
            qkv_conv_silu, q_norm_f32, k_norm_f32, alpha_raw, beta_raw, dt_bias, ssm_a,
            g_cum, beta_buf, g_last_exp, q_dec_f16, k_dec_f16, bk_f16, bv_f16, M, H_k, H_v, head_grouped);
    }

    // 3. Batched FP16 Tensor Core GEMMs: KK = K @ K^T and QK = Q @ K^T (only B_k batches!)
    if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, CHUNK_C, 128, 1.0f, 0.0f,
            k_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            k_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            kk_raw, CUDA_R_32F, CHUNK_C, CHUNK_C * CHUNK_C, (int)B_k) != 0) return -1;

    if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, CHUNK_C, 128, 1.0f, 0.0f,
            q_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            k_norm_f16, CUDA_R_16F, 128, CHUNK_C * 128,
            qk_raw, CUDA_R_32F, CHUNK_C, CHUNK_C * CHUNK_C, (int)B_k) != 0) return -1;

    // 4. Solve T = (I + A)^-1 and build causal M_attn (parallel over NC * H_v)
    {
        dim3 grid(H_v, NC);
        k_gdn_chunk_solve_T_and_M<<<grid, CHUNK_C, 0, s>>>(
            kk_raw, qk_raw, g_cum, beta_buf, T_f16, M_attn_f16, H_k, H_v, head_grouped);
    }

    // 5. Batched FP16 Tensor Core GEMMs: W_f16 = T @ B_K and U_f32 = T @ B_V (all B_v chunks in parallel!)
    if (batched_gemm_rm(ctx->cublas, false, false, CHUNK_C, 128, CHUNK_C, 1.0f, 0.0f,
            T_f16,  CUDA_R_16F, CHUNK_C, CHUNK_C * CHUNK_C,
            bk_f16, CUDA_R_16F, 128,     CHUNK_C * 128,
            W_f16,  CUDA_R_16F, 128,     CHUNK_C * 128, (int)B_v) != 0) return -1;

    if (batched_gemm_rm(ctx->cublas, false, false, CHUNK_C, 128, CHUNK_C, 1.0f, 0.0f,
            T_f16,  CUDA_R_16F, CHUNK_C, CHUNK_C * CHUNK_C,
            bv_f16, CUDA_R_16F, 128,     CHUNK_C * 128,
            U_f32,  CUDA_R_32F, 128,     CHUNK_C * 128, (int)B_v) != 0) return -1;

    // 6. Inter-chunk recurrence across c = 0..NC-1 using V100 FP16 Tensor Cores!
    //    Recall: ssm_state[h] stores H^T [128(V), 128(K)] row-major!
    const size_t chunk_elems_hv = (size_t)H_v * CHUNK_C * 128;
    const size_t H_total_elems  = (size_t)H_v * 128 * 128;
    for (int c = 0; c < NC; ++c) {
        // Cast H^T F32 -> FP16
        k_f32_to_f16_batch<<<(unsigned int)((H_total_elems + 255) / 256), 256, 0, s>>>(
            ssm_state, H_f16, H_total_elems);

        half*  Wc  = W_f16     + (size_t)c * chunk_elems_hv;
        float* Uc  = U_f32     + (size_t)c * chunk_elems_hv; // becomes Delta_c in-place!
        half*  Dc  = Delta_f16 + (size_t)c * chunk_elems_hv;
        half*  Qdc = q_dec_f16 + (size_t)c * chunk_elems_hv;
        half*  Kdc = k_dec_f16 + (size_t)c * chunk_elems_hv;
        float* Oc  = O_f32     + (size_t)c * chunk_elems_hv;

        // Delta_c = U_c - W_c @ (H^T)^T   [64, 128] @ [128, 128]^T -> [64, 128]
        if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, 128, 128, -1.0f, 1.0f,
                Wc,    CUDA_R_16F, 128, CHUNK_C * 128,
                H_f16, CUDA_R_16F, 128, 128 * 128,
                Uc,    CUDA_R_32F, 128, CHUNK_C * 128, H_v) != 0) return -1;

        // O_inter_c = Q_dec_c @ (H^T)^T   [64, 128] @ [128, 128]^T -> [64, 128]
        if (batched_gemm_rm(ctx->cublas, false, true, CHUNK_C, 128, 128, 1.0f, 0.0f,
                Qdc,   CUDA_R_16F, 128, CHUNK_C * 128,
                H_f16, CUDA_R_16F, 128, 128 * 128,
                Oc,    CUDA_R_32F, 128, CHUNK_C * 128, H_v) != 0) return -1;

        // Scale ssm_state *= exp(G_last) and cast Delta_c F32 -> FP16 in one kernel!
        {
            dim3 grid((128 * 128 + 255) / 256, H_v);
            k_scale_H_and_cast_delta<<<grid, 256, 0, s>>>(
                ssm_state, g_last_exp + (size_t)c * H_v, Uc, Dc, H_v);
        }

        // H^T += Delta_c^T [128(V), 64] @ K_dec_c [64, 128(K)] -> [128(V), 128(K)]
        if (batched_gemm_rm(ctx->cublas, true, false, 128, 128, CHUNK_C, 1.0f, 1.0f,
                Dc,        CUDA_R_16F, 128, CHUNK_C * 128,
                Kdc,       CUDA_R_16F, 128, CHUNK_C * 128,
                ssm_state, CUDA_R_32F, 128, 128 * 128, H_v) != 0) return -1;
    }

    // 7. Intra-chunk attention: O_f32 += M_attn_f16 @ Delta_f16 (all B_v chunks in parallel!)
    if (batched_gemm_rm(ctx->cublas, false, false, CHUNK_C, 128, CHUNK_C, 1.0f, 1.0f,
            M_attn_f16, CUDA_R_16F, CHUNK_C, CHUNK_C * CHUNK_C,
            Delta_f16,  CUDA_R_16F, 128,     CHUNK_C * 128,
            O_f32,      CUDA_R_32F, 128,     CHUNK_C * 128, (int)B_v) != 0) return -1;

    // 8. Fused scale(1/sqrt(128)) + RMSNormGated(O, z) -> out_f32 + optional out_f16!
    {
        dim3 grid(H_v, M);
        k_gdn_chunk_out_norm_gated<<<grid, 128, 0, s>>>(
            O_f32, z_in, ssm_norm_w, out_f32, (half*)out_f16, M, H_v, eps, gate_sigmoid);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
