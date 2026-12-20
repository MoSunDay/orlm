const std = @import("std");
const cuda = @import("../../ffi/cuda.zig");
const kv_pool = @import("../kv_pool.zig");
const qsa_pool = @import("../qsa_pool.zig");
const recurrent_slot = @import("../recurrent_slot.zig");
const arena = @import("arena.zig");
const session = @import("session.zig");
const types = @import("types.zig");
const host_tier = @import("host_tier.zig");
const disk_tier = @import("disk_tier.zig");

/// Attach a GPU-loaded model's KV/Recurrent pools to an existing global cross-model SharedSaltStore.
pub fn attachToStore(
    allocator: std.mem.Allocator,
    store: *session.SharedSaltStore,
    owns_store: bool,
    model_id: []const u8,
    stages_in: []const types.StageCacheHandle,
    mtp_kv: ?*kv_pool.PagedKvPool,
    mtp_qsa_k_comp: ?*qsa_pool.QsaCompressedKPool,
) !types.SaltContextManager {
    const stages = try allocator.dupe(types.StageCacheHandle, stages_in);
    errdefer allocator.free(stages);

    const model_copy = try allocator.dupe(u8, model_id);
    errdefer allocator.free(model_copy);

    const n_slots: usize = @min(types.MAX_RS_SLOTS, @max(@as(usize, 1), stages[0].rs_slot.n_slots));
    var ephemerals: [types.MAX_RS_SLOTS]?*types.SaltContext = .{null} ** types.MAX_RS_SLOTS;
    errdefer {
        for (ephemerals) |ep_opt| {
            if (ep_opt) |eph| {
                eph.tokens.deinit();
                eph.vision_spans.deinit();
                eph.main_pages.deinit();
                eph.mtp_pages.deinit();
                allocator.free(eph.salt);
                allocator.free(eph.model_id);
                allocator.destroy(eph);
            }
        }
    }
    for (0..n_slots) |s| {
        const eph = try allocator.create(types.SaltContext);
        errdefer allocator.destroy(eph);
        const es = try allocator.dupe(u8, "");
        errdefer allocator.free(es);
        const em = try allocator.dupe(u8, model_id);
        eph.* = .{
            .salt = es,
            .model_id = em,
            .tokens = std.ArrayList(i32).init(allocator),
            .vision_spans = std.ArrayList(session.CachedVisionSpan).init(allocator),
            .main_pages = std.ArrayList(i32).init(allocator),
            .mtp_pages = std.ArrayList(i32).init(allocator),
            .is_ephemeral = true,
        };
        ephemerals[s] = eph;
    }

    return types.SaltContextManager{
        .allocator = allocator,
        .store = store,
        .owns_store = owns_store,
        .model_id = model_copy,
        .layout_hash = types.computeLayoutHash(stages, mtp_kv, mtp_qsa_k_comp),
        .stages = stages,
        .cuda_ctx = stages[0].cuda_ctx,
        .main_kv = stages[0].main_kv,
        .mtp_cuda_ctx = stages[stages.len - 1].cuda_ctx,
        .mtp_kv = mtp_kv,
        .mtp_qsa_k_comp = mtp_qsa_k_comp,
        .n_slots = n_slots,
        .ephemerals = ephemerals,
    };
}

/// Standalone single-model init (creates an owned SharedSaltStore).
pub fn init(
    allocator: std.mem.Allocator,
    model_id: []const u8,
    stages_in: []const types.StageCacheHandle,
    mtp_kv: ?*kv_pool.PagedKvPool,
    mtp_qsa_k_comp: ?*qsa_pool.QsaCompressedKPool,
    host_ram_bytes: usize,
    max_contexts: usize,
    spill_dir: []const u8,
) !types.SaltContextManager {
    const store = try session.initStore(allocator, host_ram_bytes, max_contexts, spill_dir, true);
    errdefer session.deinitStore(store);
    return try attachToStore(allocator, store, true, model_id, stages_in, mtp_kv, mtp_qsa_k_comp);
}

pub fn deinit(mgr: *types.SaltContextManager) void {
    for (mgr.ephemerals) |ep_opt| {
        if (ep_opt) |eph| {
            eph.tokens.deinit();
            eph.vision_spans.deinit();
            eph.main_pages.deinit();
            eph.mtp_pages.deinit();
            mgr.allocator.free(eph.salt);
            mgr.allocator.free(eph.model_id);
            mgr.allocator.destroy(eph);
        }
    }
    if (mgr.owns_store) {
        session.deinitStore(mgr.store);
    }
    mgr.allocator.free(mgr.model_id);
    mgr.allocator.free(mgr.stages);
}

/// Evict ALL GPU-resident SaltContexts owned by `mgr.model_id` into the shared Host RAM Arena (or Disk spill)
/// before unloading this model from GPU! Returns how many contexts were preserved.
pub fn evictAllGpuContexts(mgr: *types.SaltContextManager) !usize {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();

    for (0..mgr.n_slots) |s| {
        if (mgr.ephemerals[s]) |eph| {
            if (eph.location == .gpu_resident) {
                types.releaseGpuResources(mgr, eph);
                eph.tokens.clearRetainingCapacity();
                eph.vision_spans.clearRetainingCapacity();
                eph.mrope_delta = 0;
                eph.location = .empty;
            }
        }
    }

    var evicted: usize = 0;
    var sit = mgr.store.sessions.valueIterator();
    while (sit.next()) |sp| {
        const ctx = sp.*.model_ctxs.get(mgr.model_id) orelse continue;
        if (ctx.location == .gpu_resident) {
            try host_tier.evictToHostLocked(mgr, ctx);
            evicted += 1;
        }
    }
    return evicted;
}

fn ensureSlotAvailableLocked(mgr: *types.SaltContextManager, prefer_slot0: bool, exclude_salt: []const u8) !void {
    if (prefer_slot0 and mgr.rs_in_use[0] and !mgr.rs_pinned[0]) {
        _ = try host_tier.evictUnpinnedSlotLocked(mgr, 0);
    }
    if (!types.hasFreeRsSlot(mgr)) {
        if (!(try host_tier.evictLruUnpinnedLocked(mgr, exclude_salt))) return error.NoFreeRecurrentSlot;
    }
}

pub fn acquireForRequest(mgr: *types.SaltContextManager, salt_opt: ?[]const u8, prompt_tokens: []const i32) !*types.SaltContext {
    return acquireForRequestWithVision(mgr, salt_opt, prompt_tokens, &.{});
}

pub fn acquireForRequestWithVision(
    mgr: *types.SaltContextManager,
    salt_opt: ?[]const u8,
    prompt_tokens: []const i32,
    incoming_spans: []const session.CachedVisionSpan,
) !*types.SaltContext {
    const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
    {
        mgr.store.mu.lock();
        defer mgr.store.mu.unlock();
        var sit = mgr.store.sessions.valueIterator();
        while (sit.next()) |sp| {
            const c = sp.*.model_ctxs.get(mgr.model_id) orelse continue;
            if (c.location == .gpu_resident) {
                const si = c.rs_slot_idx orelse continue;
                if (!mgr.rs_pinned[si] and (salt.len == 0 or !std.mem.eql(u8, c.salt, salt))) {
                    try host_tier.evictToHostLocked(mgr, c);
                }
            }
        }
    }
    return acquireForBatchWithVision(mgr, salt_opt, prompt_tokens, incoming_spans, true);
}

pub fn acquireForBatch(mgr: *types.SaltContextManager, salt_opt: ?[]const u8, prompt_tokens: []const i32, prefer_slot0: bool) !*types.SaltContext {
    return acquireForBatchWithVision(mgr, salt_opt, prompt_tokens, &.{}, prefer_slot0);
}

pub fn acquireForBatchWithVision(
    mgr: *types.SaltContextManager,
    salt_opt: ?[]const u8,
    prompt_tokens: []const i32,
    incoming_spans: []const session.CachedVisionSpan,
    prefer_slot0: bool,
) !*types.SaltContext {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();

    const store = mgr.store;
    store.tick += 1;
    const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";

    for (0..mgr.n_slots) |s| {
        if (mgr.ephemerals[s]) |eph| {
            if (eph.location == .gpu_resident and !mgr.rs_pinned[s]) {
                types.releaseGpuResources(mgr, eph);
                eph.tokens.clearRetainingCapacity();
                eph.vision_spans.clearRetainingCapacity();
                eph.mrope_delta = 0;
                eph.location = .empty;
            }
        }
    }

    if (salt.len == 0) {
        try ensureSlotAvailableLocked(mgr, prefer_slot0, "");
        const slot_idx = try types.allocRsSlot(mgr);
        errdefer types.freeRsSlot(mgr, slot_idx);
        try types.resetSlotRsZero(mgr, slot_idx);
        const eph = mgr.ephemerals[slot_idx].?;
        eph.rs_slot_idx = slot_idx;
        eph.location = .gpu_resident;
        eph.last_access_tick = store.tick;
        eph.mtp_valid = (slot_idx == 0);
        eph.tokens.clearRetainingCapacity();
        eph.vision_spans.clearRetainingCapacity();
        eph.mrope_delta = 0;
        mgr.rs_pinned[slot_idx] = true;
        return eph;
    }

    const sess = try session.getOrCreateSessionLocked(store, salt);
    _ = try session.touchSessionModelLocked(store, sess, mgr.model_id);
    const ctx = try session.getOrCreateModelContextLocked(store, sess, mgr.model_id);
    ctx.last_access_tick = store.tick;

    switch (ctx.location) {
        .gpu_resident => {
            const si = ctx.rs_slot_idx.?;
            if (mgr.rs_pinned[si]) return error.SaltBusy;
            mgr.rs_pinned[si] = true;
        },
        .host_evicted => {
            try ensureSlotAvailableLocked(mgr, prefer_slot0, ctx.salt);
            try host_tier.restoreToGpuLocked(mgr, ctx, prompt_tokens, incoming_spans);
            mgr.rs_pinned[ctx.rs_slot_idx.?] = true;
        },
        .disk_evicted => {
            try ensureSlotAvailableLocked(mgr, prefer_slot0, ctx.salt);
            try disk_tier.restoreFromDiskLocked(mgr, ctx, prompt_tokens, incoming_spans);
            mgr.rs_pinned[ctx.rs_slot_idx.?] = true;
        },
        .empty => {
            try ensureSlotAvailableLocked(mgr, prefer_slot0, ctx.salt);
            const slot_idx = try types.allocRsSlot(mgr);
            errdefer types.freeRsSlot(mgr, slot_idx);
            try types.resetSlotRsZero(mgr, slot_idx);
            ctx.rs_slot_idx = slot_idx;
            ctx.mtp_valid = (slot_idx == 0);
            ctx.layout_hash = mgr.layout_hash;
            ctx.location = .gpu_resident;
            mgr.rs_pinned[slot_idx] = true;
        },
    }
    return ctx;
}

pub fn ensurePagesForTokens(mgr: *types.SaltContextManager, ctx: *types.SaltContext, total_tokens: usize) !void {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();

    const needed = (total_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
    while (ctx.main_pages.items.len < needed) {
        if (kv_pool.freeCount(mgr.stages[0].main_kv) == 0) {
            if (!(try host_tier.evictLruUnpinnedLocked(mgr, ctx.salt))) return error.OutOfKvPages;
        }
        const p0 = try kv_pool.allocPage(mgr.stages[0].main_kv);
        for (mgr.stages[1..]) |st| {
            const ps = try kv_pool.allocPage(st.main_kv);
            std.debug.assert(ps == p0);
        }
        try ctx.main_pages.append(p0);
    }
    if (mgr.mtp_kv) |mkv| {
        if (ctx.mtp_valid and ctx.rs_slot_idx == 0) {
            while (ctx.mtp_pages.items.len < needed) {
                if (kv_pool.freeCount(mkv) == 0) {
                    if (!(try host_tier.evictLruUnpinnedLocked(mgr, ctx.salt))) return error.OutOfKvPages;
                }
                try ctx.mtp_pages.append(try types.allocMtpPageAll(mgr));
            }
        }
    }
}

pub fn resetContext(mgr: *types.SaltContextManager, ctx: *types.SaltContext) !void {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();
    try resetContextLocked(mgr, ctx);
}

fn resetContextLocked(mgr: *types.SaltContextManager, ctx: *types.SaltContext) !void {
    if (ctx.main_pages.items.len > 0) {
        for (mgr.stages) |st| kv_pool.freePages(st.main_kv, ctx.main_pages.items);
        ctx.main_pages.clearRetainingCapacity();
    }
    if (mgr.mtp_kv != null) {
        if (ctx.mtp_pages.items.len > 0) {
            types.freeMtpPagesAll(mgr, ctx.mtp_pages.items);
            ctx.mtp_pages.clearRetainingCapacity();
        }
    }
    if (ctx.rs_slot_idx) |si| {
        try types.resetSlotRsZero(mgr, si);
        ctx.mtp_valid = (si == 0);
    }
    ctx.tokens.clearRetainingCapacity();
    ctx.vision_spans.clearRetainingCapacity();
    ctx.mrope_delta = 0;
    ctx.has_pinned_kb = false;
    if (ctx.ckpt_span.size > 0) {
        arena.free(&mgr.store.host_arena, ctx.ckpt_span);
        ctx.ckpt_span = .{ .offset = 0, .size = 0 };
        ctx.ckpt_token_len = 0;
    }
    disk_tier.deleteDiskFileLocked(mgr.store, ctx);
    ctx.last_h_valid = false;
}

pub fn matchPrefixOrReset(mgr: *types.SaltContextManager, ctx: *types.SaltContext, prompt_tokens: []const i32) !usize {
    return matchPrefixOrResetWithVision(mgr, ctx, prompt_tokens, &.{});
}

pub fn matchPrefixOrResetWithVision(
    mgr: *types.SaltContextManager,
    ctx: *types.SaltContext,
    prompt_tokens: []const i32,
    incoming_spans: []const session.CachedVisionSpan,
) !usize {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();
    const store = mgr.store;

    if (ctx.tokens.items.len > 0 and prompt_tokens.len > ctx.tokens.items.len) {
        if (std.mem.eql(i32, ctx.tokens.items, prompt_tokens[0..ctx.tokens.items.len]) and
            session.visionSpansMatchPrefix(ctx.vision_spans.items, incoming_spans, ctx.tokens.items.len))
        {
            const hit = ctx.tokens.items.len;
            store.stats.salt_prefix_hits += 1;
            store.stats.salt_prefix_tokens_saved += hit;
            return hit;
        }
    }
    if (ctx.ckpt_token_len > 0 and ctx.ckpt_span.size > 0 and
        prompt_tokens.len > ctx.ckpt_token_len and ctx.tokens.items.len >= ctx.ckpt_token_len and
        std.mem.eql(i32, ctx.tokens.items[0..ctx.ckpt_token_len], prompt_tokens[0..ctx.ckpt_token_len]) and
        session.visionSpansMatchPrefix(ctx.vision_spans.items, incoming_spans, ctx.ckpt_token_len))
    {
        if (ctx.rs_slot_idx) |si| {
            const ckpt_ptr = arena.slicePtr(&store.host_arena, ctx.ckpt_span);
            var off: usize = 0;
            for (mgr.stages) |st| {
                try cuda.dmaWaitCompute(st.cuda_ctx);
                try cuda.dmaH2DAsync(st.cuda_ctx, recurrent_slot.slotBase(st.rs_slot, si), ckpt_ptr + off, st.rs_slot.total_bytes);
                try cuda.computeWaitDma(st.cuda_ctx);
                off += st.rs_slot.total_bytes;
            }
        }
        const keep_pages = (ctx.ckpt_token_len + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
        if (ctx.main_pages.items.len > keep_pages) {
            for (mgr.stages) |st| kv_pool.freePages(st.main_kv, ctx.main_pages.items[keep_pages..]);
            ctx.main_pages.shrinkRetainingCapacity(keep_pages);
        }
        if (mgr.mtp_kv != null) {
            if (ctx.mtp_pages.items.len > keep_pages) {
                types.freeMtpPagesAll(mgr, ctx.mtp_pages.items[keep_pages..]);
                ctx.mtp_pages.shrinkRetainingCapacity(keep_pages);
            }
        }
        ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        session.trimVisionSpans(&ctx.vision_spans, ctx.ckpt_token_len);
        const hit = ctx.ckpt_token_len;
        store.stats.salt_prefix_hits += 1;
        store.stats.salt_prefix_tokens_saved += hit;
        return hit;
    }
    try resetContextLocked(mgr, ctx);
    return 0;
}

pub fn finishRequest(mgr: *types.SaltContextManager, ctx: *types.SaltContext) void {
    mgr.store.mu.lock();
    defer mgr.store.mu.unlock();
    if (ctx.rs_slot_idx) |si| {
        if (si < mgr.n_slots) mgr.rs_pinned[si] = false;
    }
    if (ctx.is_ephemeral) {
        types.releaseGpuResources(mgr, ctx);
        ctx.tokens.clearRetainingCapacity();
        ctx.vision_spans.clearRetainingCapacity();
        ctx.mrope_delta = 0;
        ctx.location = .empty;
    }
}
