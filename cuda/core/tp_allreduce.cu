#include "orlm_cuda_internal.cuh"
#include "core/tp_allreduce_kernels.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct orlm_tp_comm {
    int dev[2];
    orlm_tp_transport_t mode;
    int max_elems;
    // Mapped pinned host memory (ZERO_COPY_HOST, EVENT_BOUNCE, and Vocab Probe)
    half*        h_buf[2][2];
    float*       h_fp8_scale[2][2];
    TpFlagLine*  h_flags; // [2 ranks][2 slots][TP_FLAG_STRIDE]
    orlm_vocab_probe_partial_t* h_probe[2][2];
    // Per-rank device pointers (mapped host in Mode A/C, peer device BAR in Mode B)
    half*        d_tx_buf[2][2];
    half*        d_rx_buf[2][2];
    float*       d_tx_scale[2][2];
    float*       d_rx_scale[2][2];
    TpFlagLine*  d_tx_flags[2];
    TpFlagLine*  d_rx_flags[2];
    orlm_vocab_probe_partial_t* d_tx_probe[2][2];
    orlm_vocab_probe_partial_t* d_rx_probe[2][2];
    TpFlagLine*  d_tx_hflags[2]; // always mapped-host flags for Vocab Probe
    TpFlagLine*  d_rx_hflags[2];
    // Device-owned P2P allocations (Mode B) & per-CTA monotonic seq counters
    half*        p2p_dev_buf[2][2];
    float*       p2p_dev_scale[2][2];
    TpFlagLine*  p2p_dev_flags[2];
    uint32_t*    d_seq[2];     // [TP_FLAG_STRIDE]
    uint32_t*    d_timeout[2]; // [1]
    // Mode C event bounce state
    cudaEvent_t  ev_tx[2][2];
    cudaEvent_t  ev_rx[2][2];
    uint32_t     ev_step;
};

static bool is_p2p_safe_for_auto(int dev0, int dev1) {
    if (dev0 == dev1) return true; // Same-GPU loopback always safe
    // Never probe PCIe Direct P2P over PHB/IOMMU (Intel VT-d DMAR faults with Xid 31/154!).
    // Require genuine hardware NVLink / native P2P atomic fabric on both directions.
    int atom01 = 0, atom10 = 0;
    if (cudaDeviceGetP2PAttribute(&atom01, cudaDevP2PAttrNativeAtomicSupported, dev0, dev1) != cudaSuccess ||
        cudaDeviceGetP2PAttribute(&atom10, cudaDevP2PAttrNativeAtomicSupported, dev1, dev0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!atom01 || !atom10) return false;
    if (access("/sys/kernel/iommu_groups/0", F_OK) == 0) return false;
    return true;
}

static bool probe_direct_p2p_crc(orlm_tp_comm_t* c, orlm_cuda_ctx_t* ctx0, orlm_cuda_ctx_t* ctx1) {
    if (c->dev[0] == c->dev[1]) return true; // Same-GPU loopback always safe
    int a01 = 0, a10 = 0;
    cudaDeviceCanAccessPeer(&a01, c->dev[0], c->dev[1]);
    cudaDeviceCanAccessPeer(&a10, c->dev[1], c->dev[0]);
    if (!a01 || !a10) return false;
    cudaSetDevice(c->dev[0]);
    cudaError_t e0 = cudaDeviceEnablePeerAccess(c->dev[1], 0);
    if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return false; }
    cudaSetDevice(c->dev[1]);
    cudaError_t e1 = cudaDeviceEnablePeerAccess(c->dev[0], 0);
    if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return false; }

    // 1000-iter random-payload bit-exact CRC check (catches PHB/ACS silent corruption!)
    const int N = 4096;
    const size_t bytes = N * sizeof(uint32_t);
    uint32_t *h_src = nullptr, *h_dst = nullptr, *d0 = nullptr, *d1 = nullptr;
    cudaHostAlloc(&h_src, bytes, cudaHostAllocPortable);
    cudaHostAlloc(&h_dst, bytes, cudaHostAllocPortable);
    cudaSetDevice(c->dev[0]); cudaMalloc(&d0, bytes);
    cudaSetDevice(c->dev[1]); cudaMalloc(&d1, bytes);
    bool ok = (h_src && h_dst && d0 && d1);
    uint32_t rng = 0x9E3779B9u;
    for (int it = 0; ok && it < 1000; ++it) {
        for (int i = 0; i < N; ++i) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; h_src[i] = rng; }
        cudaSetDevice(c->dev[0]);
        cudaMemcpyAsync(d0, h_src, bytes, cudaMemcpyHostToDevice, ctx0->compute_stream);
        cudaStreamSynchronize(ctx0->compute_stream);
        if (cudaMemcpyPeerAsync(d1, c->dev[1], d0, c->dev[0], bytes, ctx1->compute_stream) != cudaSuccess) { ok = false; break; }
        cudaSetDevice(c->dev[1]);
        cudaMemcpyAsync(h_dst, d1, bytes, cudaMemcpyDeviceToHost, ctx1->compute_stream);
        cudaStreamSynchronize(ctx1->compute_stream);
        if (memcmp(h_src, h_dst, bytes) != 0) { ok = false; break; }
    }
    if (d0) { cudaSetDevice(c->dev[0]); cudaFree(d0); }
    if (d1) { cudaSetDevice(c->dev[1]); cudaFree(d1); }
    if (h_src) cudaFreeHost(h_src);
    if (h_dst) cudaFreeHost(h_dst);
    return ok;
}

extern "C" {

orlm_tp_comm_t* orlm_tp_comm_init(
    orlm_cuda_ctx_t* ctx0, orlm_cuda_ctx_t* ctx1,
    orlm_tp_transport_t requested_mode, int max_elems)
{
    if (!ctx0 || !ctx1) return nullptr;
    orlm_tp_comm_t* c = (orlm_tp_comm_t*)calloc(1, sizeof(orlm_tp_comm_t));
    if (!c) return nullptr;
    c->dev[0] = ctx0->device_id;
    c->dev[1] = ctx1->device_id;
    c->max_elems = (max_elems > 0 && max_elems <= TP_MAX_ELEMS) ? max_elems : TP_MAX_ELEMS;

    const size_t buf_b = (size_t)c->max_elems * sizeof(half);
    const unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable;
    for (int r = 0; r < 2; ++r) {
        for (int s = 0; s < 2; ++s) {
            if (cudaHostAlloc(&c->h_buf[r][s], buf_b, flags) != cudaSuccess) goto fail;
            if (cudaHostAlloc(&c->h_fp8_scale[r][s], TP_MAX_M * sizeof(float), flags) != cudaSuccess) goto fail;
            if (cudaHostAlloc(&c->h_probe[r][s], TP_MAX_M * sizeof(orlm_vocab_probe_partial_t), flags) != cudaSuccess) goto fail;
        }
    }
    if (cudaHostAlloc(&c->h_flags, 2 * 2 * TP_FLAG_STRIDE * sizeof(TpFlagLine), flags) != cudaSuccess) goto fail;
    memset(c->h_flags, 0, 2 * 2 * TP_FLAG_STRIDE * sizeof(TpFlagLine));

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(c->dev[r]);
        if (cudaMalloc(&c->d_seq[r], TP_FLAG_STRIDE * sizeof(uint32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&c->d_timeout[r], sizeof(uint32_t)) != cudaSuccess) goto fail;
        cudaMemset(c->d_seq[r], 0, TP_FLAG_STRIDE * sizeof(uint32_t));
        cudaMemset(c->d_timeout[r], 0, sizeof(uint32_t));
        for (int s = 0; s < 2; ++s) {
            cudaEventCreateWithFlags(&c->ev_tx[r][s], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&c->ev_rx[r][s], cudaEventDisableTiming);
        }
    }

    if (requested_mode == ORLM_TP_AUTO) {
        if (is_p2p_safe_for_auto(c->dev[0], c->dev[1]) && probe_direct_p2p_crc(c, ctx0, ctx1)) {
            c->mode = ORLM_TP_DIRECT_P2P;
        } else {
            fprintf(stderr, "[ORLM-TP] Using ZERO_COPY_HOST on GPUs %d,%d (IOMMU/PHB safe, NVLink-free fast path)\n", c->dev[0], c->dev[1]);
            c->mode = ORLM_TP_ZERO_COPY_HOST;
        }
    } else if (requested_mode == ORLM_TP_DIRECT_P2P) {
        if (probe_direct_p2p_crc(c, ctx0, ctx1)) {
            c->mode = ORLM_TP_DIRECT_P2P;
        } else {
            fprintf(stderr, "[ORLM-TP] Direct P2P 1000x CRC unavailable/failed on GPUs %d,%d -> using ZERO_COPY_HOST\n", c->dev[0], c->dev[1]);
            c->mode = ORLM_TP_ZERO_COPY_HOST;
        }
    } else {
        c->mode = requested_mode;
    }

    if (c->mode == ORLM_TP_DIRECT_P2P) {
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(c->dev[r]);
            for (int s = 0; s < 2; ++s) {
                if (cudaMalloc(&c->p2p_dev_buf[r][s], buf_b) != cudaSuccess) goto fail;
                if (cudaMalloc(&c->p2p_dev_scale[r][s], TP_MAX_M * sizeof(float)) != cudaSuccess) goto fail;
            }
            if (cudaMalloc(&c->p2p_dev_flags[r], 2 * TP_FLAG_STRIDE * sizeof(TpFlagLine)) != cudaSuccess) goto fail;
            cudaMemset(c->p2p_dev_flags[r], 0, 2 * TP_FLAG_STRIDE * sizeof(TpFlagLine));
        }
        for (int r = 0; r < 2; ++r) {
            for (int s = 0; s < 2; ++s) {
                c->d_tx_buf[r][s] = c->p2p_dev_buf[r][s];
                c->d_rx_buf[r][s] = c->p2p_dev_buf[1 - r][s];
                c->d_tx_scale[r][s] = c->p2p_dev_scale[r][s];
                c->d_rx_scale[r][s] = c->p2p_dev_scale[1 - r][s];
            }
            c->d_tx_flags[r] = c->p2p_dev_flags[r];
            c->d_rx_flags[r] = c->p2p_dev_flags[1 - r];
        }
    } else {
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(c->dev[r]);
            for (int s = 0; s < 2; ++s) {
                cudaHostGetDevicePointer(&c->d_tx_buf[r][s], c->h_buf[r][s], 0);
                cudaHostGetDevicePointer(&c->d_rx_buf[r][s], c->h_buf[1 - r][s], 0);
                cudaHostGetDevicePointer(&c->d_tx_scale[r][s], c->h_fp8_scale[r][s], 0);
                cudaHostGetDevicePointer(&c->d_rx_scale[r][s], c->h_fp8_scale[1 - r][s], 0);
            }
            cudaHostGetDevicePointer(&c->d_tx_flags[r], c->h_flags + r * 2 * TP_FLAG_STRIDE, 0);
            cudaHostGetDevicePointer(&c->d_rx_flags[r], c->h_flags + (1 - r) * 2 * TP_FLAG_STRIDE, 0);
        }
    }
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(c->dev[r]);
        for (int s = 0; s < 2; ++s) {
            cudaHostGetDevicePointer(&c->d_tx_probe[r][s], c->h_probe[r][s], 0);
            cudaHostGetDevicePointer(&c->d_rx_probe[r][s], c->h_probe[1 - r][s], 0);
        }
        cudaHostGetDevicePointer(&c->d_tx_hflags[r], c->h_flags + r * 2 * TP_FLAG_STRIDE, 0);
        cudaHostGetDevicePointer(&c->d_rx_hflags[r], c->h_flags + (1 - r) * 2 * TP_FLAG_STRIDE, 0);
    }
    return c;
fail:
    orlm_tp_comm_destroy(c);
    return nullptr;
}

void orlm_tp_comm_destroy(orlm_tp_comm_t* c) {
    if (!c) return;
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(c->dev[r]);
        for (int s = 0; s < 2; ++s) {
            if (c->p2p_dev_buf[r][s]) cudaFree(c->p2p_dev_buf[r][s]);
            if (c->p2p_dev_scale[r][s]) cudaFree(c->p2p_dev_scale[r][s]);
            if (c->ev_tx[r][s]) cudaEventDestroy(c->ev_tx[r][s]);
            if (c->ev_rx[r][s]) cudaEventDestroy(c->ev_rx[r][s]);
            if (c->h_buf[r][s]) cudaFreeHost(c->h_buf[r][s]);
            if (c->h_fp8_scale[r][s]) cudaFreeHost(c->h_fp8_scale[r][s]);
            if (c->h_probe[r][s]) cudaFreeHost(c->h_probe[r][s]);
        }
        if (c->p2p_dev_flags[r]) cudaFree(c->p2p_dev_flags[r]);
        if (c->d_seq[r]) cudaFree(c->d_seq[r]);
        if (c->d_timeout[r]) cudaFree(c->d_timeout[r]);
    }
    if (c->h_flags) cudaFreeHost(c->h_flags);
    free(c);
}

orlm_tp_transport_t orlm_tp_comm_mode(const orlm_tp_comm_t* c) { return c ? c->mode : ORLM_TP_ZERO_COPY_HOST; }

int orlm_tp2_allreduce_f32(
    orlm_tp_comm_t* c, orlm_cuda_ctx_t* ctx, int rank,
    const float* src_f32, float* dst_f32,
    int M, int hidden_size, int add_to_dst, int use_fp8)
{
    if (!c || !ctx || (rank != 0 && rank != 1) || M <= 0 || hidden_size <= 0) return -1;
    const int n_elems = M * hidden_size;
    if (n_elems > c->max_elems || (n_elems & 7) != 0) return -1;
    cudaSetDevice(ctx->device_id);
    cudaStream_t s = ctx->compute_stream;
    if (use_fp8) {
        if (M > TP_MAX_M || (hidden_size & 15) != 0) return -1;
        k_tp2_allreduce_fp8<<<1, 256, 0, s>>>(
            src_f32, dst_f32,
            (uint8_t*)c->d_tx_buf[rank][0], (uint8_t*)c->d_tx_buf[rank][1],
            (const uint8_t*)c->d_rx_buf[rank][0], (const uint8_t*)c->d_rx_buf[rank][1],
            c->d_tx_scale[rank][0], c->d_tx_scale[rank][1],
            c->d_rx_scale[rank][0], c->d_rx_scale[rank][1],
            c->d_tx_flags[rank], c->d_rx_flags[rank],
            c->d_seq[rank], c->d_timeout[rank], M, hidden_size, add_to_dst);
    } else {
        k_tp2_allreduce_fp16<<<TP_FP16_CTAS, 256, 0, s>>>(
            src_f32, dst_f32,
            c->d_tx_buf[rank][0], c->d_tx_buf[rank][1],
            c->d_rx_buf[rank][0], c->d_rx_buf[rank][1],
            c->d_tx_flags[rank], c->d_rx_flags[rank],
            c->d_seq[rank], c->d_timeout[rank], n_elems, add_to_dst);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_tp2_allreduce_event_bounce(
    orlm_tp_comm_t* c, orlm_cuda_ctx_t* ctx0, orlm_cuda_ctx_t* ctx1,
    const float* src0, float* dst0, const float* src1, float* dst1,
    int n_elems, int add_to_dst)
{
    if (!c || !ctx0 || !ctx1 || n_elems <= 0 || n_elems > c->max_elems || (n_elems & 7) != 0) return -1;
    const uint32_t slot = (c->ev_step++) & 1u;
    const int grid = ((n_elems >> 3) + 255) / 256;
    cudaSetDevice(ctx0->device_id);
    cudaStreamWaitEvent(ctx0->compute_stream, c->ev_rx[1][slot], 0);
    k_tp2_pack_fp16<<<grid, 256, 0, ctx0->compute_stream>>>(src0, c->d_tx_buf[0][slot], n_elems);
    cudaEventRecord(c->ev_tx[0][slot], ctx0->compute_stream);

    cudaSetDevice(ctx1->device_id);
    cudaStreamWaitEvent(ctx1->compute_stream, c->ev_rx[0][slot], 0);
    k_tp2_pack_fp16<<<grid, 256, 0, ctx1->compute_stream>>>(src1, c->d_tx_buf[1][slot], n_elems);
    cudaEventRecord(c->ev_tx[1][slot], ctx1->compute_stream);

    cudaSetDevice(ctx0->device_id);
    cudaStreamWaitEvent(ctx0->compute_stream, c->ev_tx[1][slot], 0);
    k_tp2_unpack_add_fp16<<<grid, 256, 0, ctx0->compute_stream>>>(src0, c->d_rx_buf[0][slot], dst0, n_elems, add_to_dst);
    cudaEventRecord(c->ev_rx[0][slot], ctx0->compute_stream);

    cudaSetDevice(ctx1->device_id);
    cudaStreamWaitEvent(ctx1->compute_stream, c->ev_tx[0][slot], 0);
    k_tp2_unpack_add_fp16<<<grid, 256, 0, ctx1->compute_stream>>>(src1, c->d_rx_buf[1][slot], dst1, n_elems, add_to_dst);
    cudaEventRecord(c->ev_rx[1][slot], ctx1->compute_stream);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_tp2_reduce_argmax_probe(
    orlm_tp_comm_t* c, orlm_cuda_ctx_t* ctx, int rank,
    const orlm_vocab_probe_partial_t* local_partial_dev,
    int32_t* out_ids_dev, float* out_probe_dev, int M)
{
    if (!c || !ctx || (rank != 0 && rank != 1) || M <= 0 || M > TP_MAX_M) return -1;
    cudaSetDevice(ctx->device_id);
    k_tp2_reduce_vocab_probe<<<1, 32, 0, ctx->compute_stream>>>(
        local_partial_dev,
        c->d_tx_probe[rank][0], c->d_tx_probe[rank][1],
        c->d_rx_probe[rank][0], c->d_rx_probe[rank][1],
        c->d_tx_hflags[rank], c->d_rx_hflags[rank],
        c->d_seq[rank], c->d_timeout[rank],
        out_ids_dev, out_probe_dev, M);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int orlm_tp_comm_check_timeout(orlm_tp_comm_t* c) {
    if (!c) return 0;
    uint32_t f0 = 0, f1 = 0;
    cudaSetDevice(c->dev[0]); cudaMemcpy(&f0, c->d_timeout[0], sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaSetDevice(c->dev[1]); cudaMemcpy(&f1, c->d_timeout[1], sizeof(uint32_t), cudaMemcpyDeviceToHost);
    return (int)(f0 | f1);
}

} // extern "C"
