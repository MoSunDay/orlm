const std = @import("std");
const cuda = @import("../ffi/cuda.zig");

/// GPU-resident FP8 E4M3 Paged KV Cache Pool (16 tokens per page), parameterized by n_kv_head & device_id.
pub const PagedKvPool = struct {
    allocator: std.mem.Allocator,
    device_id: i32,
    dev_ptr: [*]u8,
    n_layers: usize,
    n_kv_head: usize,
    max_pages: usize,
    page_bytes: usize,
    free_stack: []i32,
    free_top: usize,
};

pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_pages: usize) !PagedKvPool {
    return initOn(allocator, 0, n_layers, cuda.KV_N_HEADS, max_pages);
}

pub fn initOn(allocator: std.mem.Allocator, device_id: i32, n_layers: usize, n_kv_head: usize, max_pages: usize) !PagedKvPool {
    const page_bytes = n_layers * cuda.kvLayerBytes(n_kv_head);
    const total_bytes = @max(page_bytes * max_pages, 4096);
    const raw = try cuda.mallocOn(device_id, total_bytes);
    errdefer cuda.freeOn(device_id, raw);

    const free_stack = try allocator.alloc(i32, max_pages);
    errdefer allocator.free(free_stack);

    // Push in reverse so page 0 is allocated first (maximizes contiguous DMA runs).
    for (0..max_pages) |i| {
        free_stack[i] = @intCast(max_pages - 1 - i);
    }

    return PagedKvPool{
        .allocator = allocator,
        .device_id = device_id,
        .dev_ptr = @ptrCast(raw),
        .n_layers = n_layers,
        .n_kv_head = n_kv_head,
        .max_pages = max_pages,
        .page_bytes = page_bytes,
        .free_stack = free_stack,
        .free_top = max_pages,
    };
}

pub fn deinit(pool: *PagedKvPool) void {
    cuda.freeOn(pool.device_id, @ptrCast(pool.dev_ptr));
    pool.allocator.free(pool.free_stack);
}

pub fn freeCount(pool: *const PagedKvPool) usize {
    return pool.free_top;
}

pub fn usedCount(pool: *const PagedKvPool) usize {
    return pool.max_pages - pool.free_top;
}

pub fn allocPage(pool: *PagedKvPool) !i32 {
    if (pool.free_top == 0) return error.OutOfKvPages;
    pool.free_top -= 1;
    return pool.free_stack[pool.free_top];
}

pub fn freePage(pool: *PagedKvPool, page_id: i32) void {
    if (pool.free_top < pool.max_pages) {
        pool.free_stack[pool.free_top] = page_id;
        pool.free_top += 1;
    }
}

pub fn freePages(pool: *PagedKvPool, pages: []const i32) void {
    var i = pages.len;
    while (i > 0) {
        i -= 1;
        freePage(pool, pages[i]);
    }
}

pub fn pageDevPtr(pool: *const PagedKvPool, page_id: i32) [*]u8 {
    return pool.dev_ptr + @as(usize, @intCast(page_id)) * pool.page_bytes;
}
