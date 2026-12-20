#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>

struct orlm_cuda_ctx {
    int            device_id;
    cudaStream_t   compute_stream;
    cudaStream_t   dequant_stream;
    cudaStream_t   dma_stream;
    cublasHandle_t cublas;
    cudaEvent_t    ev_compute_done;
    cudaEvent_t    ev_dma_done;
    cudaEvent_t    ev_deq_done[2];
    cudaEvent_t    ev_comp_done[2];
    cudaEvent_t    ev_p2p_src_done;
    cudaEvent_t    ev_p2p_dst_done;
    void*          p2p_bounce_host;
    size_t         p2p_bounce_cap;
    unsigned int*  d_sync_counters; // [0..15] hc_v2, [16..143] gdn_m1, [144..2191] gdn_batched
};
static constexpr int ORLM_CTX_HC_DONE_OFF        = 0;
static constexpr int ORLM_CTX_GDN_M1_DONE_OFF    = 16;
static constexpr int ORLM_CTX_GDN_BATCH_DONE_OFF = 144;
static constexpr int ORLM_CTX_SYNC_CNT_ELEMS     = 144 + 16 * 128;
