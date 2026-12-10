const std = @import("std");
const cuda = @import("cuda_ffi.zig");
const gguf = @import("gguf.zig");

/// GPU-resident FP8 E4M3 Paged KV Cache Pool (16 tokens per page), parameterized by n_kv_head & device_id!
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

        // Push in reverse so page 0 is allocated first (maximizes contiguous DMA runs!)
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

    pub fn deinit(self: *PagedKvPool) void {
        cuda.freeOn(self.device_id, @ptrCast(self.dev_ptr));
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

/// Contiguous GPU-resident QSA Compressed-K Cache for a stage's full-attention layers.
/// Layout: [n_slots, n_qsa_layers, max_blocks, idx_head_dim] FP16 (only 256 bytes per 4 tokens/layer!)
pub const QsaCompressedKPool = struct {
    device_id: i32,
    dev_ptr: [*]u8,
    n_slots: usize,
    n_layers: usize,
    max_blocks: usize,
    idx_head_dim: usize,
    layer_bytes: usize,
    slot_stride: usize,
    total_bytes: usize,

    pub fn initOn(device_id: i32, n_layers: usize, max_blocks: usize, idx_head_dim: usize) !QsaCompressedKPool {
        return initOnSlots(device_id, 1, n_layers, max_blocks, idx_head_dim);
    }

    pub fn initOnSlots(device_id: i32, n_slots: usize, n_layers: usize, max_blocks: usize, idx_head_dim: usize) !QsaCompressedKPool {
        const eff_slots = @max(n_slots, 1);
        const layer_bytes = max_blocks * idx_head_dim * 2; // FP16
        const slot_stride = std.mem.alignForward(usize, @max(n_layers * layer_bytes, 256), 256);
        const total_bytes = @max(eff_slots * slot_stride, 4096);
        const raw = try cuda.mallocOn(device_id, total_bytes);
        return QsaCompressedKPool{
            .device_id = device_id,
            .dev_ptr = @ptrCast(raw),
            .n_slots = eff_slots,
            .n_layers = n_layers,
            .max_blocks = max_blocks,
            .idx_head_dim = idx_head_dim,
            .layer_bytes = layer_bytes,
            .slot_stride = slot_stride,
            .total_bytes = total_bytes,
        };
    }

    pub fn deinit(self: *QsaCompressedKPool) void {
        cuda.freeOn(self.device_id, @ptrCast(self.dev_ptr));
    }

    pub fn layerPtr(self: *const QsaCompressedKPool, layer_idx: usize) *anyopaque {
        return self.layerPtrSlot(0, layer_idx);
    }

    pub fn layerPtrSlot(self: *const QsaCompressedKPool, slot_idx: usize, layer_idx: usize) *anyopaque {
        return @ptrCast(self.dev_ptr + slot_idx * self.slot_stride + layer_idx * self.layer_bytes);
    }
};

/// Contiguous GPU-resident multi-slot recurrent state slab for a stage's GDN + PLE + QSA rings + MTP h_nextn!
/// Each slot `s` in `0..n_slots-1` occupies `[s * slot_stride .. s * slot_stride + total_bytes)` so
/// GPU <-> Pinned Host RAM eviction is a SINGLE async PCIe DMA transfer AND batched kernels index slots by stride!
pub const RecurrentSlot = struct {
    device_id: i32,
    dev_base: [*]u8,
    n_slots: usize,
    slot_stride: usize,
    total_bytes: usize,
    n_recr_layers: usize,
    ssm_layer_bytes: usize,
    conv_layer_bytes: usize,
    ple_conv_bytes: usize,
    ple_channels: usize,
    ple_state_len: usize,
    n_qsa_layers: usize,
    qsa_ring_layer_bytes: usize,
    h_nextn_bytes: usize,

    // Offsets inside dev_base (contiguous persistent state)
    conv_offset: usize,
    ple_conv_offset: usize,
    qsa_ring_offset: usize,
    h_nextn_offset: usize,

    // MTP rollback scratch (NOT evicted to Host RAM — always flushed before eviction!)
    pend_base: ?[*]u8,
    pend_bytes: usize,
    conv_bak_base: ?[*]u8,
    conv_bak_bytes: usize,
    ple_conv_bak: ?[*]f32,
    ple_conv_save: ?[*]f32,
    qsa_ring_bak: ?[*]f32,
    qsa_k_raw_save: ?[*]f32,
    pk_layer_floats: usize,
    pv_layer_floats: usize,
    pg_layer_floats: usize,
    pb_layer_floats: usize,
    max_pend: usize,

    pub fn init(cfg: gguf.ModelConfig, max_pend: usize) !RecurrentSlot {
        return initStage(cfg, 0, cfg.numRecrLayers(), cfg.ple_layer_id >= 0, if (cfg.hasQsa()) cfg.numAttnLayers() + 1 else 0, cfg.hcDim(), max_pend);
    }

    pub fn initStage(
        cfg: gguf.ModelConfig,
        device_id: i32,
        n_recr_layers: usize,
        has_ple: bool,
        n_qsa_layers: usize,
        h_nextn_dim: usize,
        max_pend: usize,
    ) !RecurrentSlot {
        return initStageSlots(cfg, device_id, 1, n_recr_layers, has_ple, n_qsa_layers, h_nextn_dim, max_pend);
    }

    pub fn initStageSlots(
        cfg: gguf.ModelConfig,
        device_id: i32,
        n_slots: usize,
        n_recr_layers: usize,
        has_ple: bool,
        n_qsa_layers: usize,
        h_nextn_dim: usize,
        max_pend: usize,
    ) !RecurrentSlot {
        const eff_slots = @max(n_slots, 1);
        const d_state = cfg.ssm_state_size;
        const h_v = cfg.ssm_time_step_rank;
        const h_k = cfg.ssm_group_count;
        const conv_dim = 2 * h_k * d_state + h_v * d_state;

        const ssm_layer_bytes = @as(usize, h_v) * d_state * d_state * @sizeOf(f32);
        const conv_layer_bytes = @as(usize, cfg.ssm_conv_kernel - 1) * conv_dim * @sizeOf(f32);
        const ple_channels: usize = if (has_ple) cfg.hcDim() else 0;
        const ple_state_len: usize = if (has_ple) @as(usize, cfg.ple_conv_kernel_size - 1) * cfg.ngram_size else 0;
        const ple_conv_bytes: usize = ple_channels * ple_state_len * @sizeOf(f32);
        const qsa_ring_layer_bytes: usize = if (n_qsa_layers > 0) @as(usize, cfg.indexer_compress_ratio) * cfg.indexer_head_dim * @sizeOf(f32) else 0;
        const h_nextn_bytes = h_nextn_dim * @sizeOf(f32);

        const ssm_total = n_recr_layers * ssm_layer_bytes;
        const conv_total = n_recr_layers * conv_layer_bytes;
        const qsa_ring_total = n_qsa_layers * qsa_ring_layer_bytes;

        const conv_offset = ssm_total;
        const ple_conv_offset = conv_offset + conv_total;
        const qsa_ring_offset = ple_conv_offset + ple_conv_bytes;
        const h_nextn_offset = qsa_ring_offset + qsa_ring_total;
        const total_bytes = @max(h_nextn_offset + h_nextn_bytes, 256);
        const slot_stride = std.mem.alignForward(usize, total_bytes, 256);

        const dev_raw = try cuda.mallocOn(device_id, eff_slots * slot_stride);
        errdefer cuda.freeOn(device_id, dev_raw);

        // Double-buffered (ping-pong) MTP pending replay buffers across local recurrent layers
        // Eliminates cross-CTA read-after-write race when n_replay > 0 && save_pending != 0!
        const pk_lf = max_pend * @as(usize, h_k) * d_state;
        const pv_lf = max_pend * @as(usize, h_v) * d_state;
        const pg_lf = max_pend * @as(usize, h_v);
        const pb_lf = max_pend * @as(usize, h_v);
        const pend_layer_bytes = (pk_lf + pv_lf + pg_lf + pb_lf) * @sizeOf(f32);
        const pend_bytes = n_recr_layers * pend_layer_bytes; // per half-buffer
        const pend_base: ?[*]u8 = if (pend_bytes > 0) @ptrCast(try cuda.mallocOn(device_id, pend_bytes * 2)) else null;
        errdefer if (pend_base) |p| cuda.freeOn(device_id, @ptrCast(p));

        const conv_bak_base: ?[*]u8 = if (conv_total > 0) @ptrCast(try cuda.mallocOn(device_id, conv_total)) else null;
        errdefer if (conv_bak_base) |p| cuda.freeOn(device_id, @ptrCast(p));

        const ple_conv_bak: ?[*]f32 = if (ple_conv_bytes > 0) @ptrCast(@alignCast(try cuda.mallocOn(device_id, ple_conv_bytes))) else null;
        errdefer if (ple_conv_bak) |p| cuda.freeOn(device_id, @ptrCast(p));

        const ple_conv_save: ?[*]f32 = if (has_ple) @ptrCast(@alignCast(try cuda.mallocOn(device_id, max_pend * ple_channels * @sizeOf(f32)))) else null;
        errdefer if (ple_conv_save) |p| cuda.freeOn(device_id, @ptrCast(p));

        const qsa_ring_bak: ?[*]f32 = if (qsa_ring_total > 0) @ptrCast(@alignCast(try cuda.mallocOn(device_id, qsa_ring_total))) else null;
        errdefer if (qsa_ring_bak) |p| cuda.freeOn(device_id, @ptrCast(p));

        const qsa_k_raw_save: ?[*]f32 = if (n_qsa_layers > 0)
            @ptrCast(@alignCast(try cuda.mallocOn(device_id, n_qsa_layers * max_pend * cfg.indexer_head_dim * @sizeOf(f32))))
        else
            null;
        errdefer if (qsa_k_raw_save) |p| cuda.freeOn(device_id, @ptrCast(p));

        return RecurrentSlot{
            .device_id = device_id,
            .dev_base = @ptrCast(dev_raw),
            .n_slots = eff_slots,
            .slot_stride = slot_stride,
            .total_bytes = total_bytes,
            .n_recr_layers = n_recr_layers,
            .ssm_layer_bytes = ssm_layer_bytes,
            .conv_layer_bytes = conv_layer_bytes,
            .ple_conv_bytes = ple_conv_bytes,
            .ple_channels = ple_channels,
            .ple_state_len = ple_state_len,
            .n_qsa_layers = n_qsa_layers,
            .qsa_ring_layer_bytes = qsa_ring_layer_bytes,
            .h_nextn_bytes = h_nextn_bytes,
            .conv_offset = conv_offset,
            .ple_conv_offset = ple_conv_offset,
            .qsa_ring_offset = qsa_ring_offset,
            .h_nextn_offset = h_nextn_offset,
            .pend_base = pend_base,
            .pend_bytes = pend_bytes,
            .conv_bak_base = conv_bak_base,
            .conv_bak_bytes = conv_total,
            .ple_conv_bak = ple_conv_bak,
            .ple_conv_save = ple_conv_save,
            .qsa_ring_bak = qsa_ring_bak,
            .qsa_k_raw_save = qsa_k_raw_save,
            .pk_layer_floats = pk_lf,
            .pv_layer_floats = pv_lf,
            .pg_layer_floats = pg_lf,
            .pb_layer_floats = pb_lf,
            .max_pend = max_pend,
        };
    }

    pub fn deinit(self: *RecurrentSlot) void {
        if (self.qsa_k_raw_save) |p| cuda.freeOn(self.device_id, @ptrCast(p));
        if (self.qsa_ring_bak) |p| cuda.freeOn(self.device_id, @ptrCast(p));
        if (self.ple_conv_save) |p| cuda.freeOn(self.device_id, @ptrCast(p));
        if (self.ple_conv_bak) |p| cuda.freeOn(self.device_id, @ptrCast(p));
        if (self.conv_bak_base) |p| cuda.freeOn(self.device_id, @ptrCast(p));
        if (self.pend_base) |p| cuda.freeOn(self.device_id, @ptrCast(p));
        cuda.freeOn(self.device_id, @ptrCast(self.dev_base));
    }

    pub fn slotBase(self: *const RecurrentSlot, slot_idx: usize) [*]u8 {
        return self.dev_base + slot_idx * self.slot_stride;
    }

    pub fn resetZero(self: *RecurrentSlot, ctx: *cuda.CudaCtx) !void {
        try self.resetSlotZero(0, ctx);
    }

    pub fn resetSlotZero(self: *RecurrentSlot, slot_idx: usize, ctx: *cuda.CudaCtx) !void {
        try cuda.memset(ctx, @ptrCast(self.slotBase(slot_idx)), 0, self.total_bytes);
    }

    pub fn ssmPtr(self: *const RecurrentSlot, recr_idx: usize) [*]f32 {
        return self.ssmPtrSlot(0, recr_idx);
    }

    pub fn ssmPtrSlot(self: *const RecurrentSlot, slot_idx: usize, recr_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.slotBase(slot_idx) + recr_idx * self.ssm_layer_bytes));
    }

    pub fn convPtr(self: *const RecurrentSlot, recr_idx: usize) [*]f32 {
        return self.convPtrSlot(0, recr_idx);
    }

    pub fn convPtrSlot(self: *const RecurrentSlot, slot_idx: usize, recr_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.slotBase(slot_idx) + self.conv_offset + recr_idx * self.conv_layer_bytes));
    }

    pub fn convBakPtr(self: *const RecurrentSlot, recr_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.conv_bak_base.? + recr_idx * self.conv_layer_bytes));
    }

    pub fn pleConvPtr(self: *const RecurrentSlot) [*]f32 {
        return self.pleConvPtrSlot(0);
    }

    pub fn pleConvPtrSlot(self: *const RecurrentSlot, slot_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.slotBase(slot_idx) + self.ple_conv_offset));
    }

    pub fn qsaRingPtr(self: *const RecurrentSlot, qsa_idx: usize) [*]f32 {
        return self.qsaRingPtrSlot(0, qsa_idx);
    }

    pub fn qsaRingPtrSlot(self: *const RecurrentSlot, slot_idx: usize, qsa_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.slotBase(slot_idx) + self.qsa_ring_offset + qsa_idx * self.qsa_ring_layer_bytes));
    }

    pub fn qsaRingBakPtr(self: *const RecurrentSlot, qsa_idx: usize) [*]f32 {
        return self.qsa_ring_bak.? + qsa_idx * (self.qsa_ring_layer_bytes / @sizeOf(f32));
    }

    pub fn qsaKRawSavePtr(self: *const RecurrentSlot, qsa_idx: usize, idx_head_dim: usize) [*]f32 {
        return self.qsa_k_raw_save.? + qsa_idx * self.max_pend * idx_head_dim;
    }

    pub fn hNextnPtr(self: *const RecurrentSlot) [*]f32 {
        return self.hNextnPtrSlot(0);
    }

    pub fn hNextnPtrSlot(self: *const RecurrentSlot, slot_idx: usize) [*]f32 {
        return @ptrCast(@alignCast(self.slotBase(slot_idx) + self.h_nextn_offset));
    }

    pub fn replayArgs(self: *const RecurrentSlot, recr_idx: usize, n_replay: i32, save_pending: i32) cuda.GdnReplay {
        return self.replayArgsPingPong(recr_idx, n_replay, save_pending, 0);
    }

    pub fn replayArgsPingPong(self: *const RecurrentSlot, recr_idx: usize, n_replay: i32, save_pending: i32, read_phase: usize) cuda.GdnReplay {
        const layer_floats = self.pk_layer_floats + self.pv_layer_floats + self.pg_layer_floats + self.pb_layer_floats;
        const rp = read_phase & 1;
        const wp = 1 - rp;
        const r_base: [*]const f32 = @ptrCast(@alignCast(self.pend_base.? + rp * self.pend_bytes + recr_idx * layer_floats * @sizeOf(f32)));
        const w_base: [*]f32 = @ptrCast(@alignCast(self.pend_base.? + wp * self.pend_bytes + recr_idx * layer_floats * @sizeOf(f32)));
        return .{
            .pk = w_base,
            .pv = w_base + self.pk_layer_floats,
            .pg = w_base + self.pk_layer_floats + self.pv_layer_floats,
            .pb = w_base + self.pk_layer_floats + self.pv_layer_floats + self.pg_layer_floats,
            .r_pk = r_base,
            .r_pv = r_base + self.pk_layer_floats,
            .r_pg = r_base + self.pk_layer_floats + self.pv_layer_floats,
            .r_pb = r_base + self.pk_layer_floats + self.pv_layer_floats + self.pg_layer_floats,
            .n_replay = n_replay,
            .n_replay_dev = null,
            .save_pending = save_pending,
        };
    }
};
