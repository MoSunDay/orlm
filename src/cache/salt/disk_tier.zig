const std = @import("std");
const cuda = @import("../../ffi/cuda.zig");
const kv_pool = @import("../kv_pool.zig");
const qsa_pool = @import("../qsa_pool.zig");
const recurrent_slot = @import("../recurrent_slot.zig");
const arena = @import("arena.zig");
const session = @import("session.zig");
const types = @import("types.zig");
const host_tier = @import("host_tier.zig");

pub fn deleteDiskFileLocked(store: *session.SharedSaltStore, ctx: *types.SaltContext) void {
    session.deleteContextDiskFileLocked(store, ctx);
}

fn makeSpillPathLocked(store: *session.SharedSaltStore, model_id: []const u8, salt: []const u8) ![]u8 {
    var h = std.hash.Wyhash.init(0);
    h.update(model_id);
    h.update(&.{0});
    h.update(salt);
    const seq = store.next_file_seq;
    store.next_file_seq += 1;
    return std.fmt.allocPrint(store.allocator, "{s}/ctx_{x:0>16}_{d}.orlmctx", .{ store.spill_dir, h.final(), seq });
}

fn writeAllFile(file: std.fs.File, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const chunk = @min(data.len - off, 128 * 1024 * 1024);
        try file.writeAll(data[off .. off + chunk]);
        off += chunk;
    }
}

fn preadAllFile(file: std.fs.File, dst: []u8, file_offset: u64) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const want = @min(dst.len - off, 128 * 1024 * 1024);
        const n = try file.pread(dst[off .. off + want], file_offset + off);
        if (n == 0) return error.UnexpectedEof;
        off += n;
    }
}

/// Global cross-model LRU spill: spills the oldest `.host_evicted` context across ALL models to NVMe disk!
/// Caller must hold `store.mu`.
pub fn spillOldestHostContextToDiskLocked(store: *session.SharedSaltStore, exclude: *types.SaltContext) !bool {
    var oldest: ?*types.SaltContext = null;
    var oldest_tick: u64 = std.math.maxInt(u64);
    var sit = store.sessions.valueIterator();
    while (sit.next()) |sp| {
        var cit = sp.*.model_ctxs.valueIterator();
        while (cit.next()) |cp| {
            const c = cp.*;
            if (c == exclude or c.location != .host_evicted) continue;
            if (c.last_access_tick < oldest_tick) {
                oldest_tick = c.last_access_tick;
                oldest = c;
            }
        }
    }
    const victim = oldest orelse return false;

    const t0 = std.time.microTimestamp();
    const path = try makeSpillPathLocked(store, victim.model_id, victim.salt);
    errdefer store.allocator.free(path);

    var file = try std.fs.cwd().createFile(path, .{ .truncate = true });
    errdefer {
        file.close();
        std.fs.cwd().deleteFile(path) catch {};
    }

    const live_sz = if (victim.host_live_bytes > 0) victim.host_live_bytes else victim.host_span.size;
    const host_ptr = arena.slicePtr(&store.host_arena, victim.host_span);
    try writeAllFile(file, host_ptr[0..live_sz]);

    const ckpt_sz = victim.ckpt_span.size;
    if (ckpt_sz > 0) {
        const ckpt_ptr = arena.slicePtr(&store.host_arena, victim.ckpt_span);
        try writeAllFile(file, ckpt_ptr[0..ckpt_sz]);
    }
    file.close();

    arena.free(&store.host_arena, victim.host_span);
    victim.host_span = .{ .offset = 0, .size = 0 };
    victim.host_live_bytes = 0;
    if (victim.ckpt_span.size > 0) {
        arena.free(&store.host_arena, victim.ckpt_span);
        victim.ckpt_span = .{ .offset = 0, .size = 0 };
    }

    victim.disk_path = path;
    victim.disk_host_size = live_sz;
    victim.disk_ckpt_size = ckpt_sz;
    victim.disk_bytes = live_sz + ckpt_sz;
    victim.location = .disk_evicted;
    victim.disk_evict_count += 1;
    store.disk_used_bytes += victim.disk_bytes;

    const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
    store.stats.total_disk_spills += 1;
    store.stats.total_disk_spill_bytes += victim.disk_bytes;
    store.stats.total_disk_spill_us += dt_us;
    return true;
}

fn streamPagesD2Disk(cuda_ctx: *cuda.CudaCtx, pool: *const kv_pool.PagedKvPool, pages: []const i32, bptr: [*]u8, bcap: usize, file: std.fs.File) !void {
    if (pool.page_bytes == 0 or pages.len == 0) return;
    const max_pages_batch = @max(1, bcap / pool.page_bytes);
    var i: usize = 0;
    while (i < pages.len) {
        const batch_end = @min(pages.len, i + max_pages_batch);
        const slice = pages[i..batch_end];
        try types.copyPagesD2HCoalesced(cuda_ctx, pool, slice, bptr);
        try cuda.dmaSync(cuda_ctx);
        try writeAllFile(file, bptr[0 .. slice.len * pool.page_bytes]);
        i = batch_end;
    }
}

fn streamPagesDisk2Gpu(cuda_ctx: *cuda.CudaCtx, pool: *const kv_pool.PagedKvPool, pages: []const i32, bptr: [*]u8, bcap: usize, file: std.fs.File, start_file_off: u64) !void {
    if (pool.page_bytes == 0 or pages.len == 0) return;
    const max_pages_batch = @max(1, bcap / pool.page_bytes);
    var i: usize = 0;
    var foff = start_file_off;
    while (i < pages.len) {
        const batch_end = @min(pages.len, i + max_pages_batch);
        const slice = pages[i..batch_end];
        const bytes = slice.len * pool.page_bytes;
        try preadAllFile(file, bptr[0..bytes], foff);
        try types.copyPagesH2DCoalesced(cuda_ctx, pool, slice, bptr);
        try cuda.dmaSync(cuda_ctx);
        foff += bytes;
        i = batch_end;
    }
}

fn streamRawD2Disk(cuda_ctx: *cuda.CudaCtx, src_dev: [*]const u8, bytes: usize, bptr: [*]u8, bcap: usize, file: std.fs.File) !void {
    var off: usize = 0;
    while (off < bytes) {
        const c = @min(bcap, bytes - off);
        try cuda.dmaD2HAsync(cuda_ctx, bptr, @ptrCast(src_dev + off), c);
        try cuda.dmaSync(cuda_ctx);
        try writeAllFile(file, bptr[0..c]);
        off += c;
    }
}

fn streamRawDisk2Gpu(cuda_ctx: *cuda.CudaCtx, dst_dev: [*]u8, bytes: usize, bptr: [*]u8, bcap: usize, file: std.fs.File, start_file_off: u64) !void {
    var off: usize = 0;
    while (off < bytes) {
        const c = @min(bcap, bytes - off);
        try preadAllFile(file, bptr[0..c], start_file_off + off);
        try cuda.dmaH2DAsync(cuda_ctx, @ptrCast(dst_dev + off), bptr, c);
        try cuda.dmaSync(cuda_ctx);
        off += c;
    }
}

fn allocBounceSpanLocked(store: *session.SharedSaltStore, ctx: *types.SaltContext, rs_bytes: usize) !?arena.Span {
    const bounce_want = @min(store.host_arena.capacity, @max(rs_bytes, 64 * 1024 * 1024));
    var span = arena.alloc(&store.host_arena, bounce_want);
    while (span == null) {
        if (!(try spillOldestHostContextToDiskLocked(store, ctx))) break;
        span = arena.alloc(&store.host_arena, bounce_want);
    }
    if (span == null) {
        span = arena.alloc(&store.host_arena, @min(store.host_arena.capacity, 16 * 1024 * 1024));
    }
    return span;
}

/// Caller must hold `mgr.store.mu`.
pub fn evictGpuDirectToDiskLocked(mgr: *types.SaltContextManager, ctx: *types.SaltContext) !void {
    const slot_idx = ctx.rs_slot_idx orelse return;
    const store = mgr.store;
    const t0 = std.time.microTimestamp();

    const n_pages = ctx.main_pages.items.len;
    const n_blocks = n_pages * (cuda.KV_BLOCK_SIZE / 4);
    const has_mtp = (mgr.mtp_kv != null and ctx.mtp_pages.items.len > 0 and ctx.mtp_valid and slot_idx == 0);
    const rs_bytes = types.totalRsBytes(mgr);
    const main_bytes = n_pages * types.totalMainKvPageBytes(mgr);
    const mtp_bytes = if (has_mtp) n_pages * types.totalMtpKvPageBytes(mgr) else 0;
    const qsa_bytes = types.totalQsaBytes(mgr, n_blocks, has_mtp);
    const live_bytes = rs_bytes + main_bytes + mtp_bytes + qsa_bytes;

    const bounce_span = try allocBounceSpanLocked(store, ctx, rs_bytes);
    if (bounce_span == null) {
        types.releaseGpuResources(mgr, ctx);
        if (ctx.ckpt_span.size > 0) {
            arena.free(&store.host_arena, ctx.ckpt_span);
            ctx.ckpt_span = .{ .offset = 0, .size = 0 };
            ctx.ckpt_token_len = 0;
        }
        ctx.tokens.clearRetainingCapacity();
        ctx.vision_spans.clearRetainingCapacity();
        ctx.mrope_delta = 0;
        ctx.location = .empty;
        return;
    }
    defer arena.free(&store.host_arena, bounce_span.?);
    const bptr = arena.slicePtr(&store.host_arena, bounce_span.?);
    const bcap = bounce_span.?.size;

    const path = try makeSpillPathLocked(store, ctx.model_id, ctx.salt);
    errdefer store.allocator.free(path);
    var file = try std.fs.cwd().createFile(path, .{ .truncate = true });
    errdefer {
        file.close();
        std.fs.cwd().deleteFile(path) catch {};
    }

    for (mgr.stages) |st| try cuda.dmaWaitCompute(st.cuda_ctx);

    for (mgr.stages) |st| {
        try streamRawD2Disk(st.cuda_ctx, recurrent_slot.slotBase(st.rs_slot, slot_idx), st.rs_slot.total_bytes, bptr, bcap, file);
    }
    for (mgr.stages) |st| {
        try streamPagesD2Disk(st.cuda_ctx, st.main_kv, ctx.main_pages.items, bptr, bcap, file);
    }
    if (has_mtp) {
        var any_m = false;
        for (mgr.stages) |st| if (st.mtp_kv) |mkv| {
            try streamPagesD2Disk(st.cuda_ctx, mkv, ctx.mtp_pages.items, bptr, bcap, file);
            any_m = true;
        };
        if (!any_m) if (mgr.mtp_kv) |mkv| try streamPagesD2Disk(mgr.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, bptr, bcap, file);
    }
    for (mgr.stages) |st| {
        if (st.qsa_k_comp) |qk| {
            const layer_live = n_blocks * qk.idx_head_dim * 2;
            for (0..qk.n_layers) |l| {
                try streamRawD2Disk(st.cuda_ctx, @ptrCast(qsa_pool.layerPtrSlot(qk, slot_idx, l)), layer_live, bptr, bcap, file);
            }
        }
    }
    if (has_mtp) {
        var any_q = false;
        for (mgr.stages) |st| if (st.mtp_qsa_k_comp) |mqk| {
            const layer_live = n_blocks * mqk.idx_head_dim * 2;
            for (0..mqk.n_layers) |l| try streamRawD2Disk(st.cuda_ctx, @ptrCast(qsa_pool.layerPtr(mqk, l)), layer_live, bptr, bcap, file);
            any_q = true;
        };
        if (!any_q) if (mgr.mtp_qsa_k_comp) |mqk| {
            const layer_live = n_blocks * mqk.idx_head_dim * 2;
            for (0..mqk.n_layers) |l| try streamRawD2Disk(mgr.mtp_cuda_ctx, @ptrCast(qsa_pool.layerPtr(mqk, l)), layer_live, bptr, bcap, file);
        };
    }

    const ckpt_sz = ctx.ckpt_span.size;
    if (ckpt_sz > 0) {
        const ckpt_ptr = arena.slicePtr(&store.host_arena, ctx.ckpt_span);
        try writeAllFile(file, ckpt_ptr[0..ckpt_sz]);
        arena.free(&store.host_arena, ctx.ckpt_span);
        ctx.ckpt_span = .{ .offset = 0, .size = 0 };
    }
    file.close();

    types.releaseGpuResources(mgr, ctx);

    ctx.layout_hash = mgr.layout_hash;
    ctx.host_num_pages = n_pages;
    ctx.host_num_qsa_blocks = n_blocks;
    ctx.host_has_mtp = has_mtp;
    ctx.disk_path = path;
    ctx.disk_host_size = live_bytes;
    ctx.disk_ckpt_size = ckpt_sz;
    ctx.disk_bytes = live_bytes + ckpt_sz;
    ctx.location = .disk_evicted;
    ctx.evict_count += 1;
    ctx.disk_evict_count += 1;
    store.disk_used_bytes += ctx.disk_bytes;

    const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
    store.stats.total_evictions += 1;
    store.stats.total_evict_bytes += live_bytes;
    store.stats.total_evict_us += dt_us;
    store.stats.total_disk_spills += 1;
    store.stats.total_disk_spill_bytes += ctx.disk_bytes;
    store.stats.total_disk_spill_us += dt_us;
}

/// Caller must hold `mgr.store.mu`.
pub fn restoreFromDiskLocked(
    mgr: *types.SaltContextManager,
    ctx: *types.SaltContext,
    prompt_tokens: []const i32,
    incoming_spans: []const session.CachedVisionSpan,
) !void {
    if (ctx.location != .disk_evicted) return;
    const store = mgr.store;

    const layout_ok = (ctx.layout_hash == 0 or ctx.layout_hash == mgr.layout_hash);
    const exact_match = layout_ok and (ctx.tokens.items.len > 0 and prompt_tokens.len > ctx.tokens.items.len and
        std.mem.eql(i32, ctx.tokens.items, prompt_tokens[0..ctx.tokens.items.len]) and
        session.visionSpansMatchPrefix(ctx.vision_spans.items, incoming_spans, ctx.tokens.items.len));
    const ckpt_match = layout_ok and (!exact_match and ctx.ckpt_token_len > 0 and ctx.disk_ckpt_size > 0 and
        prompt_tokens.len > ctx.ckpt_token_len and ctx.tokens.items.len >= ctx.ckpt_token_len and
        std.mem.eql(i32, ctx.tokens.items[0..ctx.ckpt_token_len], prompt_tokens[0..ctx.ckpt_token_len]) and
        session.visionSpansMatchPrefix(ctx.vision_spans.items, incoming_spans, ctx.ckpt_token_len));

    if (!exact_match and !ckpt_match) {
        deleteDiskFileLocked(store, ctx);
        ctx.ckpt_token_len = 0;
        ctx.tokens.clearRetainingCapacity();
        ctx.vision_spans.clearRetainingCapacity();
        ctx.mrope_delta = 0;
        const slot_idx = try types.allocRsSlot(mgr);
        errdefer types.freeRsSlot(mgr, slot_idx);
        try types.resetSlotRsZero(mgr, slot_idx);
        ctx.rs_slot_idx = slot_idx;
        ctx.mtp_valid = (slot_idx == 0);
        ctx.layout_hash = mgr.layout_hash;
        ctx.location = .gpu_resident;
        return;
    }

    const t0 = std.time.microTimestamp();
    const restore_tokens = if (exact_match) ctx.tokens.items.len else ctx.ckpt_token_len;
    const n_pages = @min(ctx.host_num_pages, (restore_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE);
    const n_blocks = @min(ctx.host_num_qsa_blocks, n_pages * (cuda.KV_BLOCK_SIZE / 4));

    while (kv_pool.freeCount(mgr.main_kv) < n_pages) {
        if (!(try host_tier.evictLruUnpinnedLocked(mgr, ctx.salt))) return error.OutOfKvPages;
    }
    const slot_idx = try types.allocRsSlot(mgr);
    errdefer types.freeRsSlot(mgr, slot_idx);
    const restore_mtp = ctx.host_has_mtp and (slot_idx == 0);

    const path = ctx.disk_path orelse return error.MissingSpillFile;
    var file = try std.fs.cwd().openFile(path, .{});
    defer file.close();

    const rs_bytes = types.totalRsBytes(mgr);
    const bspan = (try allocBounceSpanLocked(store, ctx, rs_bytes)) orelse return error.OutOfMemory;
    defer arena.free(&store.host_arena, bspan);
    const bptr = arena.slicePtr(&store.host_arena, bspan);
    const bcap = bspan.size;

    try types.allocRestoredPages(mgr, ctx, n_pages, restore_mtp);

    var rs_foff: u64 = if (exact_match) 0 else @intCast(ctx.disk_host_size);
    for (mgr.stages) |st| {
        try streamRawDisk2Gpu(st.cuda_ctx, recurrent_slot.slotBase(st.rs_slot, slot_idx), st.rs_slot.total_bytes, bptr, bcap, file, rs_foff);
        rs_foff += st.rs_slot.total_bytes;
    }

    var foff: u64 = @intCast(rs_bytes);
    for (mgr.stages) |st| {
        if (st.main_kv.page_bytes > 0) {
            if (n_pages > 0) {
                try streamPagesDisk2Gpu(st.cuda_ctx, st.main_kv, ctx.main_pages.items, bptr, bcap, file, foff);
            }
            foff += ctx.host_num_pages * st.main_kv.page_bytes;
        }
    }
    if (ctx.host_has_mtp) {
        var any_m = false;
        for (mgr.stages) |st| if (st.mtp_kv) |mkv| {
            if (restore_mtp and ctx.mtp_pages.items.len > 0) try streamPagesDisk2Gpu(st.cuda_ctx, mkv, ctx.mtp_pages.items, bptr, bcap, file, foff);
            foff += ctx.host_num_pages * mkv.page_bytes;
            any_m = true;
        };
        if (!any_m) if (mgr.mtp_kv) |mkv| {
            if (restore_mtp and ctx.mtp_pages.items.len > 0) try streamPagesDisk2Gpu(mgr.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, bptr, bcap, file, foff);
            foff += ctx.host_num_pages * mkv.page_bytes;
        };
    }
    for (mgr.stages) |st| {
        if (st.qsa_k_comp) |qk| {
            const stored_layer_bytes = ctx.host_num_qsa_blocks * qk.idx_head_dim * 2;
            const live_layer_bytes = n_blocks * qk.idx_head_dim * 2;
            for (0..qk.n_layers) |l| {
                if (live_layer_bytes > 0) {
                    try streamRawDisk2Gpu(st.cuda_ctx, @ptrCast(qsa_pool.layerPtrSlot(qk, slot_idx, l)), live_layer_bytes, bptr, bcap, file, foff);
                }
                foff += stored_layer_bytes;
            }
        }
    }
    if (ctx.host_has_mtp) {
        var any_q = false;
        for (mgr.stages) |st| if (st.mtp_qsa_k_comp) |mqk| {
            const stored_layer_bytes = ctx.host_num_qsa_blocks * mqk.idx_head_dim * 2;
            const live_layer_bytes = n_blocks * mqk.idx_head_dim * 2;
            for (0..mqk.n_layers) |l| {
                if (restore_mtp and live_layer_bytes > 0) try streamRawDisk2Gpu(st.cuda_ctx, @ptrCast(qsa_pool.layerPtr(mqk, l)), live_layer_bytes, bptr, bcap, file, foff);
                foff += stored_layer_bytes;
            }
            any_q = true;
        };
        if (!any_q) if (mgr.mtp_qsa_k_comp) |mqk| {
            const stored_layer_bytes = ctx.host_num_qsa_blocks * mqk.idx_head_dim * 2;
            const live_layer_bytes = n_blocks * mqk.idx_head_dim * 2;
            for (0..mqk.n_layers) |l| {
                if (restore_mtp and live_layer_bytes > 0) try streamRawDisk2Gpu(mgr.mtp_cuda_ctx, @ptrCast(qsa_pool.layerPtr(mqk, l)), live_layer_bytes, bptr, bcap, file, foff);
                foff += stored_layer_bytes;
            }
        };
    }

    const total_bytes = rs_bytes + n_pages * types.totalMainKvPageBytes(mgr) +
        (if (restore_mtp) n_pages * types.totalMtpKvPageBytes(mgr) else 0) +
        types.totalQsaBytes(mgr, n_blocks, restore_mtp);

    if (ckpt_match) {
        ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        session.trimVisionSpans(&ctx.vision_spans, ctx.ckpt_token_len);
    }
    deleteDiskFileLocked(store, ctx);
    ctx.ckpt_token_len = 0;
    ctx.rs_slot_idx = slot_idx;
    ctx.mtp_valid = restore_mtp;
    ctx.location = .gpu_resident;
    ctx.restore_count += 1;
    ctx.disk_restore_count += 1;

    const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
    store.stats.total_restores += 1;
    store.stats.total_restore_bytes += total_bytes;
    store.stats.total_restore_us += dt_us;
    store.stats.total_disk_restores += 1;
    store.stats.total_disk_restore_bytes += total_bytes;
    store.stats.total_disk_restore_us += dt_us;
}
