#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include <stdio.h>
#include <stdlib.h>

extern "C" {

orlm_cuda_ctx_t* orlm_cuda_init(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_init: cudaSetDevice(%d) failed: %s\n",
                device_id, cudaGetErrorString(cudaGetLastError()));
        return nullptr;
    }

    orlm_cuda_ctx_t* ctx = (orlm_cuda_ctx_t*)calloc(1, sizeof(orlm_cuda_ctx_t));
    if (!ctx) return nullptr;
    ctx->device_id = device_id;

    if (cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking) != cudaSuccess) goto fail;
    if (cudaStreamCreateWithFlags(&ctx->dequant_stream, cudaStreamNonBlocking) != cudaSuccess) goto fail;
    if (cudaStreamCreateWithFlags(&ctx->dma_stream,     cudaStreamNonBlocking) != cudaSuccess) goto fail;

    if (cudaEventCreateWithFlags(&ctx->ev_compute_done, cudaEventDisableTiming) != cudaSuccess) goto fail;
    if (cudaEventCreateWithFlags(&ctx->ev_dma_done,     cudaEventDisableTiming) != cudaSuccess) goto fail;
    for (int i = 0; i < 2; ++i) {
        if (cudaEventCreateWithFlags(&ctx->ev_deq_done[i],  cudaEventDisableTiming) != cudaSuccess) goto fail;
        if (cudaEventCreateWithFlags(&ctx->ev_comp_done[i], cudaEventDisableTiming) != cudaSuccess) goto fail;
    }

    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (cublasSetStream(ctx->cublas, ctx->compute_stream) != CUBLAS_STATUS_SUCCESS) goto fail;
    // Enable Volta FP16 Tensor Cores (125 TFLOPS on V100 sm_70!)
    cublasSetMathMode(ctx->cublas, CUBLAS_TENSOR_OP_MATH);

    return ctx;

fail:
    orlm_cuda_destroy(ctx);
    return nullptr;
}

void orlm_cuda_bind_thread(orlm_cuda_ctx_t* ctx) {
    if (ctx) cudaSetDevice(ctx->device_id);
}

void orlm_cuda_destroy(orlm_cuda_ctx_t* ctx) {
    if (!ctx) return;
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    for (int i = 0; i < 2; ++i) {
        if (ctx->ev_deq_done[i])  cudaEventDestroy(ctx->ev_deq_done[i]);
        if (ctx->ev_comp_done[i]) cudaEventDestroy(ctx->ev_comp_done[i]);
    }
    if (ctx->ev_dma_done)     cudaEventDestroy(ctx->ev_dma_done);
    if (ctx->ev_compute_done) cudaEventDestroy(ctx->ev_compute_done);
    if (ctx->dma_stream)      cudaStreamDestroy(ctx->dma_stream);
    if (ctx->dequant_stream)  cudaStreamDestroy(ctx->dequant_stream);
    if (ctx->compute_stream)  cudaStreamDestroy(ctx->compute_stream);
    free(ctx);
}

int orlm_cuda_sync(orlm_cuda_ctx_t* ctx) {
    cudaError_t e = cudaStreamSynchronize(ctx->compute_stream);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_sync failed: %s\n", cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

int orlm_cuda_dma_sync(orlm_cuda_ctx_t* ctx) {
    cudaError_t e = cudaStreamSynchronize(ctx->dma_stream);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_dma_sync failed: %s\n", cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

void orlm_cuda_get_mem_info(size_t* free_bytes, size_t* total_bytes) {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    if (free_bytes)  *free_bytes = f;
    if (total_bytes) *total_bytes = t;
}

void* orlm_cuda_malloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_malloc(%zu) failed: %s\n", bytes, cudaGetErrorString(cudaGetLastError()));
        return nullptr;
    }
    return p;
}

void orlm_cuda_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

void* orlm_cuda_host_alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_host_alloc(%zu) failed: %s\n", bytes, cudaGetErrorString(cudaGetLastError()));
        return nullptr;
    }
    return p;
}

void orlm_cuda_host_free(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

int orlm_cuda_memset(orlm_cuda_ctx_t* ctx, void* dst, int value, size_t bytes) {
    return cudaMemsetAsync(dst, value, bytes, ctx->compute_stream) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_h2d(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, ctx->compute_stream) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_d2h(orlm_cuda_ctx_t* ctx, void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    if (cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, ctx->compute_stream) != cudaSuccess) return -1;
    return cudaStreamSynchronize(ctx->compute_stream) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_d2d(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice, ctx->compute_stream) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_dma_d2h_async(orlm_cuda_ctx_t* ctx, void* dst_pinned, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(dst_pinned, src_dev, bytes, cudaMemcpyDeviceToHost, ctx->dma_stream) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_dma_h2d_async(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_pinned, size_t bytes) {
    if (bytes == 0) return 0;
    return cudaMemcpyAsync(dst_dev, src_pinned, bytes, cudaMemcpyHostToDevice, ctx->dma_stream) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_dma_wait_compute(orlm_cuda_ctx_t* ctx) {
    if (cudaEventRecord(ctx->ev_compute_done, ctx->compute_stream) != cudaSuccess) return -1;
    return cudaStreamWaitEvent(ctx->dma_stream, ctx->ev_compute_done, 0) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_compute_wait_dma(orlm_cuda_ctx_t* ctx) {
    if (cudaEventRecord(ctx->ev_dma_done, ctx->dma_stream) != cudaSuccess) return -1;
    return cudaStreamWaitEvent(ctx->compute_stream, ctx->ev_dma_done, 0) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_dequant_wait_compute(orlm_cuda_ctx_t* ctx, int slot) {
    int s = slot & 1;
    if (cudaEventRecord(ctx->ev_comp_done[s], ctx->compute_stream) != cudaSuccess) return -1;
    return cudaStreamWaitEvent(ctx->dequant_stream, ctx->ev_comp_done[s], 0) == cudaSuccess ? 0 : -1;
}

int orlm_cuda_compute_wait_dequant(orlm_cuda_ctx_t* ctx, int slot) {
    int s = slot & 1;
    if (cudaEventRecord(ctx->ev_deq_done[s], ctx->dequant_stream) != cudaSuccess) return -1;
    return cudaStreamWaitEvent(ctx->compute_stream, ctx->ev_deq_done[s], 0) == cudaSuccess ? 0 : -1;
}

struct orlm_cuda_graph {
    cudaGraph_t     graph;
    cudaGraphExec_t exec;
};

orlm_cuda_graph_t* orlm_cuda_graph_begin(orlm_cuda_ctx_t* ctx) {
    orlm_cuda_graph_t* g = (orlm_cuda_graph_t*)calloc(1, sizeof(orlm_cuda_graph_t));
    if (!g) return nullptr;
    if (cudaStreamBeginCapture(ctx->compute_stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        free(g);
        return nullptr;
    }
    return g;
}

int orlm_cuda_graph_end(orlm_cuda_ctx_t* ctx, orlm_cuda_graph_t* g) {
    if (cudaStreamEndCapture(ctx->compute_stream, &g->graph) != cudaSuccess) return -1;
    if (cudaGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0) != cudaSuccess) return -1;
    return 0;
}

int orlm_cuda_graph_launch(orlm_cuda_ctx_t* ctx, orlm_cuda_graph_t* g) {
    return cudaGraphLaunch(g->exec, ctx->compute_stream) == cudaSuccess ? 0 : -1;
}

void orlm_cuda_graph_destroy(orlm_cuda_graph_t* g) {
    if (!g) return;
    if (g->exec)  cudaGraphExecDestroy(g->exec);
    if (g->graph) cudaGraphDestroy(g->graph);
    free(g);
}

} // extern "C"
