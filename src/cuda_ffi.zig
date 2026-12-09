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

pub fn destroy(ctx: *CudaCtx) void {
    c.orlm_cuda_destroy(ctx);
}

pub fn sync(ctx: *CudaCtx) CudaError!void {
    try check(c.orlm_cuda_sync(ctx));
}

pub fn dmaSync(ctx: *CudaCtx) CudaError!void {
    try check(c.orlm_cuda_dma_sync(ctx));
}

pub fn malloc(bytes: usize) CudaError!*anyopaque {
    return c.orlm_cuda_malloc(bytes) orelse error.CudaAllocFailed;
}

pub fn free(ptr: *anyopaque) void {
    c.orlm_cuda_free(ptr);
}

pub fn hostAlloc(bytes: usize) CudaError!*anyopaque {
    return c.orlm_cuda_host_alloc(bytes) orelse error.CudaHostAllocFailed;
}

pub fn hostFree(ptr: *anyopaque) void {
    c.orlm_cuda_host_free(ptr);
}

pub fn memset(ctx: *CudaCtx, dst: *anyopaque, value: i32, bytes: usize) CudaError!void {
    try check(c.orlm_cuda_memset(ctx, dst, value, bytes));
}

pub fn h2d(ctx: *CudaCtx, dst_dev: *anyopaque, src_host: *const anyopaque, bytes: usize) CudaError!void {
    try check(c.orlm_cuda_h2d(ctx, dst_dev, src_host, bytes));
}

pub fn d2h(ctx: *CudaCtx, dst_host: *anyopaque, src_dev: *const anyopaque, bytes: usize) CudaError!void {
    try check(c.orlm_cuda_d2h(ctx, dst_host, src_dev, bytes));
}

pub fn d2d(ctx: *CudaCtx, dst_dev: *anyopaque, src_dev: *const anyopaque, bytes: usize) CudaError!void {
    try check(c.orlm_cuda_d2d(ctx, dst_dev, src_dev, bytes));
}

pub fn dmaD2HAsync(ctx: *CudaCtx, dst_pinned: *anyopaque, src_dev: *const anyopaque, bytes: usize) CudaError!void {
    try check(c.orlm_cuda_dma_d2h_async(ctx, dst_pinned, src_dev, bytes));
}

pub fn dmaH2DAsync(ctx: *CudaCtx, dst_dev: *anyopaque, src_pinned: *const anyopaque, bytes: usize) CudaError!void {
    try check(c.orlm_cuda_dma_h2d_async(ctx, dst_dev, src_pinned, bytes));
}

pub fn dmaWaitCompute(ctx: *CudaCtx) CudaError!void {
    try check(c.orlm_cuda_dma_wait_compute(ctx));
}

pub fn computeWaitDma(ctx: *CudaCtx) CudaError!void {
    try check(c.orlm_cuda_compute_wait_dma(ctx));
}
