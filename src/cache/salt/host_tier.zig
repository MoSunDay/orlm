const std = @import("std");
const cuda = @import("../../ffi/cuda.zig");
const kv_pool = @import("../kv_pool.zig");
const qsa_pool = @import("../qsa_pool.zig");
const recurrent_slot = @import("../recurrent_slot.zig");
const arena = @import("arena.zig");
const session = @import("session.zig");
const types = @import("types.zig");
const disk_tier = @import("disk_tier.zig");

/// Caller must hold `mgr.store.mu`.
pub fn evictLruUnpinnedLocked(mgr: *types.SaltContextManager, exclude_salt: []const u8) !bool {
    var oldest: ?*types.SaltContext = null;
    var oldest_tick: u64 = std.math.maxInt(u64);
    var sit = mgr.store.sessions.valueIterator();
    while (sit.next()) |sp| {
        const c = sp.*.model_ctxs.get(mgr.model_id) orelse continue;
        if (c.location != .gpu_resident) continue;
        const si = c.rs_slot_idx orelse continue;
        if (mgr.rs_pinned[si]) continue;
        if (exclude_salt.len > 0 and std.mem.eql(u8, c.salt, exclude_salt)) continue;
        if (c.last_access_tick < oldest_tick) {
            oldest_tick = c.last_access_tick;
            oldest = c;
        }
    }
    const victim = oldest orelse return false;
    try evictToHostLocked(mgr, victim);
    return true;
}

/// Caller must hold `mgr.store.mu`.
pub fn evictUnpinnedSlotLocked(mgr: *types.SaltContextManager, target_slot: usize) !bool {
    if (target_slot >= mgr.n_slots or !mgr.rs_in_use[target_slot] or mgr.rs_pinned[target_slot]) return false;
    var sit = mgr.store.sessions.valueIterator();
    while (sit.next()) |sp| {
        const c = sp.*.model_ctxs.get(mgr.model_id) orelse continue;
        if (c.location == .gpu_resident and c.rs_slot_idx == target_slot) {
            try evictToHostLocked(mgr, c);
            return true;
        }
    }
    return false;
}

pub fn evictToHost(mgr: *types.SaltContextManager, ctx: *types.SaltContext) !void {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();
    try evictToHostLocked(mgr, ctx);
}

/// Caller must hold `mgr.store.mu`.
pub fn evictToHostLocked(mgr: *types.SaltContextManager, ctx: *types.SaltContext) !void {
    if (ctx.location != .gpu_resident) return;
    const slot_idx = ctx.rs_slot_idx orelse return;
    const store = mgr.store;

    const t0 = std.time.microTimestamp();

    const used_pages = (ctx.tokens.items.len + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
    if (ctx.main_pages.items.len > used_pages) {
        for (mgr.stages) |st| kv_pool.freePages(st.main_kv, ctx.main_pages.items[used_pages..]);
        ctx.main_pages.shrinkRetainingCapacity(used_pages);
    }
    if (mgr.mtp_kv != null and ctx.mtp_pages.items.len > used_pages) {
        types.freeMtpPagesAll(mgr, ctx.mtp_pages.items[used_pages..]);
        ctx.mtp_pages.shrinkRetainingCapacity(used_pages);
    }

    const n_pages = ctx.main_pages.items.len;
    const n_blocks = n_pages * (cuda.KV_BLOCK_SIZE / 4);
    const has_mtp = (mgr.mtp_kv != null and ctx.mtp_pages.items.len > 0 and ctx.mtp_valid and slot_idx == 0);
    const rs_bytes = types.totalRsBytes(mgr);
    const main_bytes = n_pages * types.totalMainKvPageBytes(mgr);
    const mtp_bytes = if (has_mtp) n_pages * types.totalMtpKvPageBytes(mgr) else 0;
    const qsa_bytes = types.totalQsaBytes(mgr, n_blocks, has_mtp);
    const total_bytes = rs_bytes + main_bytes + mtp_bytes + qsa_bytes;

    var span = arena.alloc(&store.host_arena, total_bytes);
    while (span == null) {
        if (!(try disk_tier.spillOldestHostContextToDiskLocked(store, ctx))) {
            try disk_tier.evictGpuDirectToDiskLocked(mgr, ctx);
            return;
        }
        span = arena.alloc(&store.host_arena, total_bytes);
    }

    const host_ptr = arena.slicePtr(&store.host_arena, span.?);
    for (mgr.stages) |st| try cuda.dmaWaitCompute(st.cuda_ctx);

    var dst_off: usize = 0;
    for (mgr.stages) |st| {
        try cuda.dmaD2HAsync(st.cuda_ctx, host_ptr + dst_off, recurrent_slot.slotBase(st.rs_slot, slot_idx), st.rs_slot.total_bytes);
        dst_off += st.rs_slot.total_bytes;
    }
    for (mgr.stages) |st| {
        if (st.main_kv.page_bytes > 0 and n_pages > 0) {
            try types.copyPagesD2HCoalesced(st.cuda_ctx, st.main_kv, ctx.main_pages.items, host_ptr + dst_off);
            dst_off += n_pages * st.main_kv.page_bytes;
        }
    }
    if (has_mtp) {
        var any_m = false;
        for (mgr.stages) |st| {
            if (st.mtp_kv) |mkv| {
                try types.copyPagesD2HCoalesced(st.cuda_ctx, mkv, ctx.mtp_pages.items, host_ptr + dst_off);
                dst_off += n_pages * mkv.page_bytes;
                any_m = true;
            }
        }
        if (!any_m) if (mgr.mtp_kv) |mkv| {
            try types.copyPagesD2HCoalesced(mgr.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, host_ptr + dst_off);
            dst_off += n_pages * mkv.page_bytes;
        };
    }
    for (mgr.stages) |st| {
        if (st.qsa_k_comp) |qk| {
            const layer_live = n_blocks * qk.idx_head_dim * 2;
            for (0..qk.n_layers) |l| {
                if (layer_live > 0) {
                    try cuda.dmaD2HAsync(st.cuda_ctx, host_ptr + dst_off, qsa_pool.layerPtrSlot(qk, slot_idx, l), layer_live);
                    dst_off += layer_live;
                }
            }
        }
    }
    if (has_mtp) {
        var any_q = false;
        for (mgr.stages) |st| {
            if (st.mtp_qsa_k_comp) |mqk| {
                const layer_live = n_blocks * mqk.idx_head_dim * 2;
                for (0..mqk.n_layers) |l| if (layer_live > 0) {
                    try cuda.dmaD2HAsync(st.cuda_ctx, host_ptr + dst_off, qsa_pool.layerPtr(mqk, l), layer_live);
                    dst_off += layer_live;
                };
                any_q = true;
            }
        }
        if (!any_q) if (mgr.mtp_qsa_k_comp) |mqk| {
            const layer_live = n_blocks * mqk.idx_head_dim * 2;
            for (0..mqk.n_layers) |l| if (layer_live > 0) {
                try cuda.dmaD2HAsync(mgr.mtp_cuda_ctx, host_ptr + dst_off, qsa_pool.layerPtr(mqk, l), layer_live);
                dst_off += layer_live;
            };
        };
    }
    for (mgr.stages) |st| try cuda.dmaSync(st.cuda_ctx);

    types.releaseGpuResources(mgr, ctx);

    ctx.layout_hash = mgr.layout_hash;
    ctx.host_span = span.?;
    ctx.host_live_bytes = total_bytes;
    ctx.host_num_pages = n_pages;
    ctx.host_num_qsa_blocks = n_blocks;
    ctx.host_has_mtp = has_mtp;
    ctx.location = .host_evicted;
    ctx.evict_count += 1;

    const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
    store.stats.total_evictions += 1;
    store.stats.total_evict_bytes += total_bytes;
    store.stats.total_evict_us += dt_us;
}

pub fn saveRecurrentCheckpoint(mgr: *types.SaltContextManager, ctx: *types.SaltContext, token_len: usize) !void {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();
    try saveRecurrentCheckpointLocked(mgr, ctx, token_len);
}

/// Caller must hold `mgr.store.mu`.
pub fn saveRecurrentCheckpointLocked(mgr: *types.SaltContextManager, ctx: *types.SaltContext, token_len: usize) !void {
    if (ctx.is_ephemeral or ctx.location != .gpu_resident) return;
    const slot_idx = ctx.rs_slot_idx orelse return;
    const store = mgr.store;

    if (ctx.ckpt_span.size > 0) {
        arena.free(&store.host_arena, ctx.ckpt_span);
        ctx.ckpt_span = .{ .offset = 0, .size = 0 };
        ctx.ckpt_token_len = 0;
    }

    const rs_bytes = types.totalRsBytes(mgr);
    var span = arena.alloc(&store.host_arena, rs_bytes);
    while (span == null) {
        if (!(try disk_tier.spillOldestHostContextToDiskLocked(store, ctx))) return;
        span = arena.alloc(&store.host_arena, rs_bytes);
    }

    const host_ptr = arena.slicePtr(&store.host_arena, span.?);
    var off: usize = 0;
    for (mgr.stages) |st| {
        try cuda.dmaWaitCompute(st.cuda_ctx);
        try cuda.dmaD2HAsync(st.cuda_ctx, host_ptr + off, recurrent_slot.slotBase(st.rs_slot, slot_idx), st.rs_slot.total_bytes);
        try cuda.computeWaitDma(st.cuda_ctx);
        off += st.rs_slot.total_bytes;
    }

    ctx.layout_hash = mgr.layout_hash;
    ctx.ckpt_span = span.?;
    ctx.ckpt_token_len = token_len;
}

/// Caller must hold `mgr.store.mu`.
pub fn restoreToGpuLocked(
    mgr: *types.SaltContextManager,
    ctx: *types.SaltContext,
    prompt_tokens: []const i32,
    incoming_spans: []const session.CachedVisionSpan,
) !void {
    if (ctx.location != .host_evicted) return;
    const store = mgr.store;

    const layout_ok = (ctx.layout_hash == 0 or ctx.layout_hash == mgr.layout_hash);
    const exact_match = layout_ok and (ctx.tokens.items.len > 0 and prompt_tokens.len > ctx.tokens.items.len and
        std.mem.eql(i32, ctx.tokens.items, prompt_tokens[0..ctx.tokens.items.len]) and
        session.visionSpansMatchPrefix(ctx.vision_spans.items, incoming_spans, ctx.tokens.items.len));
    const ckpt_match = layout_ok and (!exact_match and ctx.ckpt_token_len > 0 and ctx.ckpt_span.size > 0 and
        prompt_tokens.len > ctx.ckpt_token_len and ctx.tokens.items.len >= ctx.ckpt_token_len and
        std.mem.eql(i32, ctx.tokens.items[0..ctx.ckpt_token_len], prompt_tokens[0..ctx.ckpt_token_len]) and
        session.visionSpansMatchPrefix(ctx.vision_spans.items, incoming_spans, ctx.ckpt_token_len));

    if (!exact_match and !ckpt_match) {
        arena.free(&store.host_arena, ctx.host_span);
        ctx.host_span = .{ .offset = 0, .size = 0 };
        ctx.host_live_bytes = 0;
        if (ctx.ckpt_span.size > 0) {
            arena.free(&store.host_arena, ctx.ckpt_span);
            ctx.ckpt_span = .{ .offset = 0, .size = 0 };
            ctx.ckpt_token_len = 0;
        }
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
        if (!(try evictLruUnpinnedLocked(mgr, ctx.salt))) return error.OutOfKvPages;
    }
    const slot_idx = try types.allocRsSlot(mgr);
    errdefer types.freeRsSlot(mgr, slot_idx);
    const restore_mtp = ctx.host_has_mtp and (slot_idx == 0);

    try types.allocRestoredPages(mgr, ctx, n_pages, restore_mtp);

    const host_ptr = arena.slicePtr(&store.host_arena, ctx.host_span);
    const rs_src = if (exact_match) host_ptr else arena.slicePtr(&store.host_arena, ctx.ckpt_span);
    var rs_off: usize = 0;
    for (mgr.stages) |st| {
        try cuda.dmaH2DAsync(st.cuda_ctx, recurrent_slot.slotBase(st.rs_slot, slot_idx), rs_src + rs_off, st.rs_slot.total_bytes);
        rs_off += st.rs_slot.total_bytes;
    }

    var src_off: usize = types.totalRsBytes(mgr);
    for (mgr.stages) |st| {
        if (st.main_kv.page_bytes > 0) {
            if (n_pages > 0) {
                try types.copyPagesH2DCoalesced(st.cuda_ctx, st.main_kv, ctx.main_pages.items, host_ptr + src_off);
            }
            src_off += ctx.host_num_pages * st.main_kv.page_bytes;
        }
    }
    if (ctx.host_has_mtp) {
        var any_m = false;
        for (mgr.stages) |st| {
            if (st.mtp_kv) |mkv| {
                if (restore_mtp and ctx.mtp_pages.items.len > 0) {
                    try types.copyPagesH2DCoalesced(st.cuda_ctx, mkv, ctx.mtp_pages.items, host_ptr + src_off);
                }
                src_off += ctx.host_num_pages * mkv.page_bytes;
                any_m = true;
            }
        }
        if (!any_m) if (mgr.mtp_kv) |mkv| {
            if (restore_mtp and ctx.mtp_pages.items.len > 0) {
                try types.copyPagesH2DCoalesced(mgr.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, host_ptr + src_off);
            }
            src_off += ctx.host_num_pages * mkv.page_bytes;
        };
    }
    for (mgr.stages) |st| {
        if (st.qsa_k_comp) |qk| {
            const stored_layer_bytes = ctx.host_num_qsa_blocks * qk.idx_head_dim * 2;
            const live_layer_bytes = n_blocks * qk.idx_head_dim * 2;
            for (0..qk.n_layers) |l| {
                if (live_layer_bytes > 0) {
                    try cuda.dmaH2DAsync(st.cuda_ctx, qsa_pool.layerPtrSlot(qk, slot_idx, l), host_ptr + src_off, live_layer_bytes);
                }
                src_off += stored_layer_bytes;
            }
        }
    }
    if (ctx.host_has_mtp) {
        var any_q = false;
        for (mgr.stages) |st| {
            if (st.mtp_qsa_k_comp) |mqk| {
                const stored_layer_bytes = ctx.host_num_qsa_blocks * mqk.idx_head_dim * 2;
                const live_layer_bytes = n_blocks * mqk.idx_head_dim * 2;
                for (0..mqk.n_layers) |l| {
                    if (restore_mtp and live_layer_bytes > 0) try cuda.dmaH2DAsync(st.cuda_ctx, qsa_pool.layerPtr(mqk, l), host_ptr + src_off, live_layer_bytes);
                    src_off += stored_layer_bytes;
                }
                any_q = true;
            }
        }
        if (!any_q) if (mgr.mtp_qsa_k_comp) |mqk| {
            const stored_layer_bytes = ctx.host_num_qsa_blocks * mqk.idx_head_dim * 2;
            const live_layer_bytes = n_blocks * mqk.idx_head_dim * 2;
            for (0..mqk.n_layers) |l| {
                if (restore_mtp and live_layer_bytes > 0) try cuda.dmaH2DAsync(mgr.mtp_cuda_ctx, qsa_pool.layerPtr(mqk, l), host_ptr + src_off, live_layer_bytes);
                src_off += stored_layer_bytes;
            }
        };
    }

    for (mgr.stages) |st| try cuda.dmaSync(st.cuda_ctx);

    const total_bytes = types.totalRsBytes(mgr) + n_pages * types.totalMainKvPageBytes(mgr) +
        (if (restore_mtp) n_pages * types.totalMtpKvPageBytes(mgr) else 0) +
        types.totalQsaBytes(mgr, n_blocks, restore_mtp);
    arena.free(&store.host_arena, ctx.host_span);
    ctx.host_span = .{ .offset = 0, .size = 0 };
    ctx.host_live_bytes = 0;
    if (ckpt_match) {
        ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        session.trimVisionSpans(&ctx.vision_spans, ctx.ckpt_token_len);
    }
    ctx.rs_slot_idx = slot_idx;
    ctx.mtp_valid = restore_mtp;
    ctx.location = .gpu_resident;
    ctx.restore_count += 1;

    const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
    store.stats.total_restores += 1;
    store.stats.total_restore_bytes += total_bytes;
    store.stats.total_restore_us += dt_us;
}
