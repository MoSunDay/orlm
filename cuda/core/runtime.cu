#include "orlm_cuda.h"
#include "orlm_cuda_internal.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (cudaEventCreateWithFlags(&ctx->ev_p2p_src_done, cudaEventDisableTiming) != cudaSuccess) goto fail;
    if (cudaEventCreateWithFlags(&ctx->ev_p2p_dst_done, cudaEventDisableTiming) != cudaSuccess) goto fail;
    for (int i = 0; i < 2; ++i) {
        if (cudaEventCreateWithFlags(&ctx->ev_deq_done[i],  cudaEventDisableTiming) != cudaSuccess) goto fail;
        if (cudaEventCreateWithFlags(&ctx->ev_comp_done[i], cudaEventDisableTiming) != cudaSuccess) goto fail;
    }

    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (cublasSetStream(ctx->cublas, ctx->compute_stream) != CUBLAS_STATUS_SUCCESS) goto fail;
    // Enable Volta FP16 Tensor Cores (125 TFLOPS on V100 sm_70!)
    cublasSetMathMode(ctx->cublas, CUBLAS_TENSOR_OP_MATH);
    if (cudaMalloc(&ctx->d_sync_counters, (size_t)ORLM_CTX_SYNC_CNT_ELEMS * sizeof(unsigned int)) != cudaSuccess) goto fail;
    if (cudaMemset(ctx->d_sync_counters, 0, (size_t)ORLM_CTX_SYNC_CNT_ELEMS * sizeof(unsigned int)) != cudaSuccess) goto fail;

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
    cudaSetDevice(ctx->device_id);
    if (ctx->d_sync_counters) cudaFree(ctx->d_sync_counters);
    if (ctx->p2p_bounce_host) cudaFreeHost(ctx->p2p_bounce_host);
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    for (int i = 0; i < 2; ++i) {
        if (ctx->ev_deq_done[i])  cudaEventDestroy(ctx->ev_deq_done[i]);
        if (ctx->ev_comp_done[i]) cudaEventDestroy(ctx->ev_comp_done[i]);
    }
    if (ctx->ev_p2p_dst_done) cudaEventDestroy(ctx->ev_p2p_dst_done);
    if (ctx->ev_p2p_src_done) cudaEventDestroy(ctx->ev_p2p_src_done);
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

void orlm_cuda_get_mem_info_on(int device_id, size_t* free_bytes, size_t* total_bytes) {
    cudaSetDevice(device_id);
    orlm_cuda_get_mem_info(free_bytes, total_bytes);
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

void* orlm_cuda_malloc_on(int device_id, size_t bytes) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    return orlm_cuda_malloc(bytes);
}

void orlm_cuda_free_on(int device_id, void* ptr) {
    if (!ptr) return;
    cudaSetDevice(device_id);
    cudaFree(ptr);
}

int orlm_cuda_p2p_copy(orlm_cuda_ctx_t* dst_ctx, void* dst_dev, orlm_cuda_ctx_t* src_ctx, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    if (dst_ctx->device_id == src_ctx->device_id) {
        cudaSetDevice(dst_ctx->device_id);
        return cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice, dst_ctx->compute_stream) == cudaSuccess ? 0 : -1;
    }
    // Always use pinned host bounce buffer for cross-GPU PP handoff!
    // (PCIe PHB systems with ACS/IOMMU can report canAccessPeer=1 yet silently corrupt cudaMemcpyPeerAsync!)
    // Use cross-GPU events so CPU never stalls between stages — GPU 1 launches overlap with GPU 0 execution!
    if (dst_ctx->p2p_bounce_cap < bytes) {
        if (dst_ctx->p2p_bounce_host) {
            cudaSetDevice(dst_ctx->device_id);
            cudaStreamSynchronize(dst_ctx->compute_stream);
            cudaFreeHost(dst_ctx->p2p_bounce_host);
        }
        size_t alloc_sz = bytes < (4 * 1024 * 1024) ? (4 * 1024 * 1024) : bytes;
        if (cudaHostAlloc(&dst_ctx->p2p_bounce_host, alloc_sz, cudaHostAllocPortable) != cudaSuccess) {
            dst_ctx->p2p_bounce_host = nullptr;
            dst_ctx->p2p_bounce_cap = 0;
            return -1;
        }
        dst_ctx->p2p_bounce_cap = alloc_sz;
    }
    cudaSetDevice(src_ctx->device_id);
    if (cudaStreamWaitEvent(src_ctx->compute_stream, dst_ctx->ev_p2p_dst_done, 0) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(dst_ctx->p2p_bounce_host, src_dev, bytes, cudaMemcpyDeviceToHost, src_ctx->compute_stream) != cudaSuccess) return -1;
    if (cudaEventRecord(src_ctx->ev_p2p_src_done, src_ctx->compute_stream) != cudaSuccess) return -1;

    cudaSetDevice(dst_ctx->device_id);
    if (cudaStreamWaitEvent(dst_ctx->compute_stream, src_ctx->ev_p2p_src_done, 0) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(dst_dev, dst_ctx->p2p_bounce_host, bytes, cudaMemcpyHostToDevice, dst_ctx->compute_stream) != cudaSuccess) return -1;
    if (cudaEventRecord(dst_ctx->ev_p2p_dst_done, dst_ctx->compute_stream) != cudaSuccess) return -1;
    return 0;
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
    cudaError_t e = cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, ctx->compute_stream);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_h2d failed (dev=%d dst=%p src=%p bytes=%zu): %s\n", ctx->device_id, dst_dev, src_host, bytes, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

int orlm_cuda_d2h(orlm_cuda_ctx_t* ctx, void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    cudaError_t e = cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, ctx->compute_stream);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_d2h memcpy failed (dev=%d dst=%p src=%p bytes=%zu): %s\n", ctx->device_id, dst_host, src_dev, bytes, cudaGetErrorString(e));
        return -1;
    }
    e = cudaStreamSynchronize(ctx->compute_stream);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_d2h sync failed (dev=%d dst=%p src=%p bytes=%zu): %s\n", ctx->device_id, dst_host, src_dev, bytes, cudaGetErrorString(e));
        return -1;
    }
    return 0;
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

int orlm_cuda_h2d_staged(orlm_cuda_ctx_t* ctx, void* dst_dev, const void* src_host, size_t bytes,
                         void* pinned0, void* pinned1, size_t chunk_bytes) {
    if (bytes == 0) return 0;
    if (!pinned0 || !pinned1 || chunk_bytes == 0) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;
    cudaEvent_t ev[2] = { nullptr, nullptr };
    if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess) return -1;
    if (cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaEventDestroy(ev[0]);
        return -1;
    }
    void* bufs[2] = { pinned0, pinned1 };
    bool in_flight[2] = { false, false };
    const uint8_t* src = (const uint8_t*)src_host;
    uint8_t* dst = (uint8_t*)dst_dev;
    int slot = 0;
    int rc = 0;
    for (size_t off = 0; off < bytes; off += chunk_bytes) {
        size_t len = bytes - off;
        if (len > chunk_bytes) len = chunk_bytes;
        if (in_flight[slot]) {
            if (cudaEventSynchronize(ev[slot]) != cudaSuccess) { rc = -1; break; }
        }
        memcpy(bufs[slot], src + off, len);
        if (cudaMemcpyAsync(dst + off, bufs[slot], len, cudaMemcpyHostToDevice, ctx->dma_stream) != cudaSuccess) {
            rc = -1;
            break;
        }
        if (cudaEventRecord(ev[slot], ctx->dma_stream) != cudaSuccess) { rc = -1; break; }
        in_flight[slot] = true;
        slot ^= 1;
    }
    if ((in_flight[0] || in_flight[1]) && cudaStreamSynchronize(ctx->dma_stream) != cudaSuccess) rc = -1;
    cudaEventDestroy(ev[0]);
    cudaEventDestroy(ev[1]);
    return rc;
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
    int             device_id;
    cudaGraph_t     graph;
    cudaGraphExec_t exec;
};

orlm_cuda_graph_t* orlm_cuda_graph_begin(orlm_cuda_ctx_t* ctx) {
    cudaSetDevice(ctx->device_id);
    orlm_cuda_graph_t* g = (orlm_cuda_graph_t*)calloc(1, sizeof(orlm_cuda_graph_t));
    if (!g) return nullptr;
    g->device_id = ctx->device_id;
    cudaError_t e = cudaStreamBeginCapture(ctx->compute_stream, cudaStreamCaptureModeRelaxed);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_graph_begin failed (dev=%d): %s\n", ctx->device_id, cudaGetErrorString(e));
        free(g);
        return nullptr;
    }
    return g;
}

int orlm_cuda_graph_end(orlm_cuda_ctx_t* ctx, orlm_cuda_graph_t* g) {
    cudaSetDevice(ctx->device_id);
    cudaError_t e = cudaStreamEndCapture(ctx->compute_stream, &g->graph);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_graph_end EndCapture failed (dev=%d): %s\n", ctx->device_id, cudaGetErrorString(e));
        return -1;
    }
    e = cudaGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_graph_end Instantiate failed (dev=%d): %s\n", ctx->device_id, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

int orlm_cuda_graph_launch(orlm_cuda_ctx_t* ctx, orlm_cuda_graph_t* g) {
    cudaSetDevice(ctx->device_id);
    cudaError_t e = cudaGraphLaunch(g->exec, ctx->compute_stream);
    if (e != cudaSuccess) {
        fprintf(stderr, "orlm_cuda_graph_launch failed (dev=%d): %s\n", ctx->device_id, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

void orlm_cuda_graph_destroy(orlm_cuda_graph_t* g) {
    if (!g) return;
    cudaSetDevice(g->device_id);
    if (g->exec)  cudaGraphExecDestroy(g->exec);
    if (g->graph) cudaGraphDestroy(g->graph);
    free(g);
}

} // extern "C"
