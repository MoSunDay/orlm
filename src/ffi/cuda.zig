const build_options = @import("build_options");

pub const c = @cImport({
    @cInclude("orlm_cuda.h");
});

pub const CudaCtx = c.orlm_cuda_ctx_t;
pub const CudaGraph = c.orlm_cuda_graph_t;
pub const GdnReplay = c.orlm_gdn_replay_t;

pub const KV_BLOCK_SIZE: usize = c.ORLM_KV_BLOCK_SIZE;
pub const KV_HEAD_DIM: usize = c.ORLM_KV_HEAD_DIM;
pub const KV_N_HEADS: usize = c.ORLM_KV_N_HEADS;
pub const KV_LAYER_BYTES: usize = c.ORLM_KV_LAYER_BYTES;

pub fn kvLayerBytes(n_kv_head: usize) usize {
    return n_kv_head * KV_BLOCK_SIZE * (KV_HEAD_DIM * 2 + 4);
}

pub const CudaError = error{
    CudaInitFailed,
    CudaAllocFailed,
    CudaHostAllocFailed,
    CudaOpFailed,
    CudaGraphFailed,
};

pub fn check(rc: c_int) CudaError!void {
    if (rc != 0) return error.CudaOpFailed;
}

pub fn init(device_id: i32) CudaError!*CudaCtx {
    return c.orlm_cuda_init(device_id) orelse error.CudaInitFailed;
}

pub fn bindThread(ctx: *CudaCtx) void {
    c.orlm_cuda_bind_thread(ctx);
}

pub fn destroy(ctx: *CudaCtx) void {
    c.orlm_cuda_destroy(ctx);
}

pub fn sync(ctx: *CudaCtx) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_sync(ctx));
}

pub fn dmaSync(ctx: *CudaCtx) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_dma_sync(ctx));
}

pub fn malloc(bytes: usize) CudaError!*anyopaque {
    return c.orlm_cuda_malloc(bytes) orelse error.CudaAllocFailed;
}

pub fn free(ptr: *anyopaque) void {
    c.orlm_cuda_free(ptr);
}

pub fn mallocOn(device_id: i32, bytes: usize) CudaError!*anyopaque {
    return c.orlm_cuda_malloc_on(device_id, bytes) orelse error.CudaAllocFailed;
}

pub fn freeOn(device_id: i32, ptr: *anyopaque) void {
    c.orlm_cuda_free_on(device_id, ptr);
}

pub fn getMemInfoOn(device_id: i32, free_bytes: *usize, total_bytes: *usize) void {
    c.orlm_cuda_get_mem_info_on(device_id, free_bytes, total_bytes);
}

pub fn p2pCopy(dst_ctx: *CudaCtx, dst_dev: *anyopaque, src_ctx: *CudaCtx, src_dev: *const anyopaque, bytes: usize) CudaError!void {
    try check(c.orlm_cuda_p2p_copy(dst_ctx, dst_dev, src_ctx, src_dev, bytes));
}

pub fn hostAlloc(bytes: usize) CudaError!*anyopaque {
    return c.orlm_cuda_host_alloc(bytes) orelse error.CudaHostAllocFailed;
}

pub fn hostFree(ptr: *anyopaque) void {
    c.orlm_cuda_host_free(ptr);
}

pub fn memset(ctx: *CudaCtx, dst: *anyopaque, value: i32, bytes: usize) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_memset(ctx, dst, value, bytes));
}

pub fn h2d(ctx: *CudaCtx, dst_dev: *anyopaque, src_host: *const anyopaque, bytes: usize) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_h2d(ctx, dst_dev, src_host, bytes));
}

pub fn d2h(ctx: *CudaCtx, dst_host: *anyopaque, src_dev: *const anyopaque, bytes: usize) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_d2h(ctx, dst_host, src_dev, bytes));
}

pub fn d2d(ctx: *CudaCtx, dst_dev: *anyopaque, src_dev: *const anyopaque, bytes: usize) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_d2d(ctx, dst_dev, src_dev, bytes));
}

pub fn dmaD2HAsync(ctx: *CudaCtx, dst_pinned: *anyopaque, src_dev: *const anyopaque, bytes: usize) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_dma_d2h_async(ctx, dst_pinned, src_dev, bytes));
}

pub fn dmaH2DAsync(ctx: *CudaCtx, dst_dev: *anyopaque, src_pinned: *const anyopaque, bytes: usize) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_dma_h2d_async(ctx, dst_dev, src_pinned, bytes));
}

pub fn h2dStaged(
    ctx: *CudaCtx,
    dst_dev: *anyopaque,
    src_host: *const anyopaque,
    bytes: usize,
    pinned0: *anyopaque,
    pinned1: *anyopaque,
    chunk_bytes: usize,
) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_h2d_staged(ctx, dst_dev, src_host, bytes, pinned0, pinned1, chunk_bytes));
}

pub fn dmaWaitCompute(ctx: *CudaCtx) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_dma_wait_compute(ctx));
}

pub fn computeWaitDma(ctx: *CudaCtx) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    try check(c.orlm_cuda_compute_wait_dma(ctx));
}

pub fn graphBegin(ctx: *CudaCtx) CudaError!*CudaGraph {
    c.orlm_cuda_bind_thread(ctx);
    return c.orlm_cuda_graph_begin(ctx) orelse error.CudaGraphFailed;
}

pub fn graphEnd(ctx: *CudaCtx, g: *CudaGraph) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    if (c.orlm_cuda_graph_end(ctx, g) != 0) return error.CudaGraphFailed;
}

pub fn graphLaunch(ctx: *CudaCtx, g: *CudaGraph) CudaError!void {
    c.orlm_cuda_bind_thread(ctx);
    if (c.orlm_cuda_graph_launch(ctx, g) != 0) return error.CudaGraphFailed;
}

pub fn graphDestroy(g: *CudaGraph) void {
    c.orlm_cuda_graph_destroy(g);
}
