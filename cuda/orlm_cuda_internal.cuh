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
};
