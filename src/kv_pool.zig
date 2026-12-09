const std = @import("std");
const cuda = @import("cuda_ffi.zig");
const gguf = @import("gguf.zig");

/// GPU-resident FP8 E4M3 Paged KV Cache Pool (16 tokens per page).
pub const PagedKvPool = struct {
    allocator: std.mem.Allocator,
    dev_ptr: [*]u8,
    n_layers: usize,
    max_pages: usize,
    page_bytes: usize,
    free_stack: []i32,
    free_top: usize,

    pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_pages: usize) !PagedKvPool {
        const page_bytes = n_layers * cuda.KV_LAYER_BYTES;
        const total_bytes = max_pages * page_bytes;
        const raw = try cuda.malloc(total_bytes);
        errdefer cuda.free(raw);

        const free_stack = try allocator.alloc(i32, max_pages);
        errdefer allocator.free(free_stack);

        // Push in reverse so page 0 is allocated first (maximizes contiguous DMA runs!)
        for (0..max_pages) |i| {
            free_stack[i] = @intCast(max_pages - 1 - i);
        }

        return PagedKvPool{
            .allocator = allocator,
            .dev_ptr = @ptrCast(raw),
            .n_layers = n_layers,
            .max_pages = max_pages,
            .page_bytes = page_bytes,
            .free_stack = free_stack,
            .free_top = max_pages,
        };
    }

    pub fn deinit(self: *PagedKvPool) void {
        cuda.free(@ptrCast(self.dev_ptr));
        self.allocator.free(self.free_stack);
    }

    pub fn freeCount(self: *const PagedKvPool) usize {
        return self.free_top;
    }

    pub fn usedCount(self: *const PagedKvPool) usize {
        return self.max_pages - self.free_top;
    }

    pub fn allocPage(self: *PagedKvPool) !i32 {
        if (self.free_top == 0) return error.OutOfKvPages;
        self.free_top -= 1;
        return self.free_stack[self.free_top];
    }

    pub fn freePage(self: *PagedKvPool, page_id: i32) void {
        if (self.free_top < self.max_pages) {
            self.free_stack[self.free_top] = page_id;
            self.free_top += 1;
        }
    }

    pub fn freePages(self: *PagedKvPool, pages: []const i32) void {
        // Push in reverse order so subsequent allocPage() pops ascending contiguous runs
        // -> single coalesced PCIe DMA transfer on salt context evict/restore!
        var i = pages.len;
        while (i > 0) {
            i -= 1;
            self.freePage(pages[i]);
        }
    }

    pub fn pageDevPtr(self: *const PagedKvPool, page_id: i32) [*]u8 {
        return self.dev_ptr + @as(usize, @intCast(page_id)) * self.page_bytes;
    }
};

/// One GPU-resident recurrent state slot for all 48 Gated DeltaNet layers + MTP pending_h!
/// Stored in ONE contiguous GPU allocation per slot so GPU <-> Pinned Host RAM eviction is a
/// SINGLE 150 MiB async PCIe DMA transfer (~12 ms at 12 GB/s)!!
pub const RecurrentSlot = struct {
    dev_base: [*]u8,
    total_bytes: usize,
    n_recr_layers: usize,
    ssm_layer_bytes: usize,  // H_v * 128 * 128 * 4 = 3,145,728 B (3 MiB/layer -> 144 MiB total)
    conv_layer_bytes: usize, // 3 * 10240 * 4       = 122,880 B   (5.625 MiB total)
    h_nextn_bytes: usize,    // 5120 * 4            = 20,480 B
    // Offsets inside dev_base
    conv_offset: usize,
    h_nextn_offset: usize,

    // MTP rollback scratch (NOT evicted to Host RAM — always flushed before eviction!)
    pend_base: [*]u8,
    pend_bytes: usize,
    conv_bak_base: [*]u8,
    conv_bak_bytes: usize,
    pk_layer_floats: usize,
    pv_layer_floats: usize,
    pg_layer_floats: usize,
    pb_layer_floats: usize,
    max_pend: usize,

    pub fn init(cfg: gguf.ModelConfig, max_pend: usize) !RecurrentSlot {
        const n_recr = cfg.numRecrLayers();
        const d_state = cfg.ssm_state_size;
        const h_v = cfg.ssm_time_step_rank;
        const h_k = cfg.ssm_group_count;
        const conv_dim = 2 * h_k * d_state + h_v * d_state;

        const ssm_layer_bytes = @as(usize, h_v) * d_state * d_state * @sizeOf(f32);
        const conv_layer_bytes = @as(usize, cfg.ssm_conv_kernel - 1) * conv_dim * @sizeOf(f32);
        const h_nextn_bytes = @as(usize, cfg.embedding_length) * @sizeOf(f32);

        const ssm_total = n_recr * ssm_layer_bytes;
        const conv_total = n_recr * conv_layer_bytes;
        const total_bytes = ssm_total + conv_total + h_nextn_bytes;

        const dev_raw = try cuda.malloc(total_bytes);
        errdefer cuda.free(dev_raw);

        // MTP pending replay buffers across all 48 recurrent layers
        const pk_lf = max_pend * @as(usize, h_k) * d_state;
        const pv_lf = max_pend * @as(usize, h_v) * d_state;
        const pg_lf = max_pend * @as(usize, h_v);
        const pb_lf = max_pend * @as(usize, h_v);
        const pend_layer_bytes = (pk_lf + pv_lf + pg_lf + pb_lf) * @sizeOf(f32);
        const pend_bytes = n_recr * pend_layer_bytes;
        const pend_raw = try cuda.malloc(pend_bytes);
        errdefer cuda.free(pend_raw);

        const conv_bak_raw = try cuda.malloc(conv_total);
        errdefer cuda.free(conv_bak_raw);

        return RecurrentSlot{
            .dev_base = @ptrCast(dev_raw),
            .total_bytes = total_bytes,
            .n_recr_layers = n_recr,
            .ssm_layer_bytes = ssm_layer_bytes,
            .conv_layer_bytes = conv_layer_bytes,
            .h_nextn_bytes = h_nextn_bytes,
            .conv_offset = ssm_total,
            .h_nextn_offset = ssm_total + conv_total,
            .pend_base = @ptrCast(pend_raw),
            .pend_bytes = pend_bytes,
            .conv_bak_base = @ptrCast(conv_bak_raw),
            .conv_bak_bytes = conv_total,
            .pk_layer_floats = pk_lf,
            .pv_layer_floats = pv_lf,
            .pg_layer_floats = pg_lf,
            .pb_layer_floats = pb_lf,
            .max_pend = max_pend,
        };
    }

    pub fn deinit(self: *RecurrentSlot) void {
        cuda.free(@ptrCast(self.conv_bak_base));
        cuda.free(@ptrCast(self.pend_base));
        cuda.free(@ptrCast(self.dev_base));
    }

    pub fn resetZero(self: *RecurrentSlot, ctx: *cuda.CudaCtx) !void {
        try cuda.memset(ctx, @ptrCast(self.dev_base), 0, self.total_bytes);
    }

    pub fn ssmPtr(self: *const RecurrentSlot, recr_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.dev_base + recr_idx * self.ssm_layer_bytes));
    }

    pub fn convPtr(self: *const RecurrentSlot, recr_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.dev_base + self.conv_offset + recr_idx * self.conv_layer_bytes));
    }

    pub fn convBakPtr(self: *const RecurrentSlot, recr_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.conv_bak_base + recr_idx * self.conv_layer_bytes));
    }

    pub fn hNextnPtr(self: *const RecurrentSlot) [*]f32 {
        return @ptrCast(@alignCast(self.dev_base + self.h_nextn_offset));
    }

    pub fn replayArgs(self: *const RecurrentSlot, recr_idx: usize, n_replay: i32, save_pending: i32) cuda.GdnReplay {
        const layer_floats = self.pk_layer_floats + self.pv_layer_floats + self.pg_layer_floats + self.pb_layer_floats;
        const base: [*]f32 = @ptrCast(@alignCast(self.pend_base + recr_idx * layer_floats * @sizeOf(f32)));
        return .{
            .pk = base,
            .pv = base + self.pk_layer_floats,
            .pg = base + self.pk_layer_floats + self.pv_layer_floats,
            .pb = base + self.pk_layer_floats + self.pv_layer_floats + self.pg_layer_floats,
            .n_replay = n_replay,
            .save_pending = save_pending,
        };
    }
};
