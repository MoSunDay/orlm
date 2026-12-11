const std = @import("std");
const cuda = @import("../../ffi/cuda.zig");
const kv_pool = @import("../kv_pool.zig");
const qsa_pool = @import("../qsa_pool.zig");
const recurrent_slot = @import("../recurrent_slot.zig");
const arena = @import("arena.zig");
const types = @import("types.zig");
const host_tier = @import("host_tier.zig");
const disk_tier = @import("disk_tier.zig");

pub fn init(
    allocator: std.mem.Allocator,
    stages_in: []const types.StageCacheHandle,
    mtp_kv: ?*kv_pool.PagedKvPool,
    mtp_qsa_k_comp: ?*qsa_pool.QsaCompressedKPool,
    host_ram_bytes: usize,
    max_contexts: usize,
    spill_dir: []const u8,
) !types.SaltContextManager {
    const stages = try allocator.dupe(types.StageCacheHandle, stages_in);
    errdefer allocator.free(stages);

    var host_arena = try arena.init(allocator, host_ram_bytes, true);
    errdefer arena.deinit(&host_arena);

    const spill_copy = try allocator.dupe(u8, spill_dir);
    errdefer allocator.free(spill_copy);

    std.fs.cwd().makePath(spill_copy) catch {};
    if (std.fs.cwd().openDir(spill_copy, .{ .iterate = true })) |d_val| {
        var dir = d_val;
        defer dir.close();
        var it = dir.iterate();
        while (it.next() catch null) |ent| {
            if (ent.kind == .file and std.mem.endsWith(u8, ent.name, ".orlmctx")) {
                dir.deleteFile(ent.name) catch {};
            }
        }
    } else |_| {}

    const n_slots: usize = @min(types.MAX_RS_SLOTS, @max(@as(usize, 1), stages[0].rs_slot.n_slots));
    var ephemerals: [types.MAX_RS_SLOTS]?*types.SaltContext = .{null} ** types.MAX_RS_SLOTS;
    errdefer {
        for (ephemerals) |ep_opt| {
            if (ep_opt) |eph| {
                eph.tokens.deinit();
                eph.main_pages.deinit();
                eph.mtp_pages.deinit();
                allocator.free(eph.salt);
                allocator.destroy(eph);
            }
        }
    }
    for (0..n_slots) |s| {
        const eph = try allocator.create(types.SaltContext);
        eph.* = .{
            .salt = try allocator.dupe(u8, ""),
            .tokens = std.ArrayList(i32).init(allocator),
            .main_pages = std.ArrayList(i32).init(allocator),
            .mtp_pages = std.ArrayList(i32).init(allocator),
            .is_ephemeral = true,
        };
        ephemerals[s] = eph;
    }

    return types.SaltContextManager{
        .allocator = allocator,
        .stages = stages,
        .cuda_ctx = stages[0].cuda_ctx,
        .main_kv = stages[0].main_kv,
        .mtp_cuda_ctx = stages[stages.len - 1].cuda_ctx,
        .mtp_kv = mtp_kv,
        .mtp_qsa_k_comp = mtp_qsa_k_comp,
        .n_slots = n_slots,
        .host_arena = host_arena,
        .contexts = std.StringHashMap(*types.SaltContext).init(allocator),
        .max_contexts = @max(1, max_contexts),
        .spill_dir = spill_copy,
        .ephemerals = ephemerals,
    };
}

pub fn deinit(mgr: *types.SaltContextManager) void {
    var it = mgr.contexts.valueIterator();
    while (it.next()) |ctx_ptr| {
        const ctx = ctx_ptr.*;
        disk_tier.deleteDiskFile(mgr, ctx);
        ctx.tokens.deinit();
        ctx.main_pages.deinit();
        ctx.mtp_pages.deinit();
        mgr.allocator.free(ctx.salt);
        mgr.allocator.destroy(ctx);
    }
    mgr.contexts.deinit();

    for (mgr.ephemerals) |ep_opt| {
        if (ep_opt) |eph| {
            eph.tokens.deinit();
            eph.main_pages.deinit();
            eph.mtp_pages.deinit();
            mgr.allocator.free(eph.salt);
            mgr.allocator.destroy(eph);
        }
    }

    arena.deinit(&mgr.host_arena);
    mgr.allocator.free(mgr.spill_dir);
    mgr.allocator.free(mgr.stages);
}

fn purgeOldestIdleContext(mgr: *types.SaltContextManager) bool {
    var oldest: ?*types.SaltContext = null;
    var oldest_tick: u64 = std.math.maxInt(u64);
    var it = mgr.contexts.valueIterator();
    while (it.next()) |cp| {
        const c = cp.*;
        if (c.location == .gpu_resident) continue;
        if (c.last_access_tick < oldest_tick) {
            oldest_tick = c.last_access_tick;
            oldest = c;
        }
    }
    const victim = oldest orelse return false;

    if (victim.host_span.size > 0) {
        arena.free(&mgr.host_arena, victim.host_span);
        victim.host_span = .{ .offset = 0, .size = 0 };
    }
    if (victim.ckpt_span.size > 0) {
        arena.free(&mgr.host_arena, victim.ckpt_span);
        victim.ckpt_span = .{ .offset = 0, .size = 0 };
    }
    disk_tier.deleteDiskFile(mgr, victim);

    _ = mgr.contexts.remove(victim.salt);
    victim.tokens.deinit();
    victim.main_pages.deinit();
    victim.mtp_pages.deinit();
    mgr.allocator.free(victim.salt);
    mgr.allocator.destroy(victim);
    mgr.stats.total_context_lru_purges += 1;
    return true;
}

fn ensureSlotAvailable(mgr: *types.SaltContextManager, prefer_slot0: bool, exclude_salt: []const u8) !void {
    if (prefer_slot0 and mgr.rs_in_use[0] and !mgr.rs_pinned[0]) {
        _ = try host_tier.evictUnpinnedSlot(mgr, 0);
    }
    if (!types.hasFreeRsSlot(mgr)) {
        if (!(try host_tier.evictLruUnpinned(mgr, exclude_salt))) return error.NoFreeRecurrentSlot;
    }
}

pub fn acquireForRequest(mgr: *types.SaltContextManager, salt_opt: ?[]const u8, prompt_tokens: []const i32) !*types.SaltContext {
    const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
    var it = mgr.contexts.valueIterator();
    while (it.next()) |cp| {
        const c = cp.*;
        if (c.location == .gpu_resident) {
            const si = c.rs_slot_idx orelse continue;
            if (!mgr.rs_pinned[si] and (salt.len == 0 or !std.mem.eql(u8, c.salt, salt))) {
                try host_tier.evictToHost(mgr, c);
            }
        }
    }
    return acquireForBatch(mgr, salt_opt, prompt_tokens, true);
}

pub fn acquireForBatch(mgr: *types.SaltContextManager, salt_opt: ?[]const u8, prompt_tokens: []const i32, prefer_slot0: bool) !*types.SaltContext {
    mgr.tick += 1;
    const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";

    for (0..mgr.n_slots) |s| {
        if (mgr.ephemerals[s]) |eph| {
            if (eph.location == .gpu_resident and !mgr.rs_pinned[s]) {
                types.releaseGpuResources(mgr, eph);
                eph.tokens.clearRetainingCapacity();
                eph.location = .empty;
            }
        }
    }

    if (salt.len == 0) {
        try ensureSlotAvailable(mgr, prefer_slot0, "");
        const slot_idx = try types.allocRsSlot(mgr);
        errdefer types.freeRsSlot(mgr, slot_idx);
        try types.resetSlotRsZero(mgr, slot_idx);
        const eph = mgr.ephemerals[slot_idx].?;
        eph.rs_slot_idx = slot_idx;
        eph.location = .gpu_resident;
        eph.last_access_tick = mgr.tick;
        eph.mtp_valid = (slot_idx == 0);
        eph.tokens.clearRetainingCapacity();
        mgr.rs_pinned[slot_idx] = true;
        return eph;
    }

    var ctx = mgr.contexts.get(salt) orelse blk: {
        while (mgr.contexts.count() >= mgr.max_contexts) {
            if (!purgeOldestIdleContext(mgr)) break;
        }
        const nc = try mgr.allocator.create(types.SaltContext);
        const key_copy = try mgr.allocator.dupe(u8, salt);
        nc.* = .{
            .salt = key_copy,
            .tokens = std.ArrayList(i32).init(mgr.allocator),
            .main_pages = std.ArrayList(i32).init(mgr.allocator),
            .mtp_pages = std.ArrayList(i32).init(mgr.allocator),
        };
        try mgr.contexts.put(key_copy, nc);
        break :blk nc;
    };

    ctx.last_access_tick = mgr.tick;

    switch (ctx.location) {
        .gpu_resident => {
            const si = ctx.rs_slot_idx.?;
            if (mgr.rs_pinned[si]) return error.SaltBusy;
            mgr.rs_pinned[si] = true;
        },
        .host_evicted => {
            try ensureSlotAvailable(mgr, prefer_slot0, ctx.salt);
            try host_tier.restoreToGpu(mgr, ctx, prompt_tokens);
            mgr.rs_pinned[ctx.rs_slot_idx.?] = true;
        },
        .disk_evicted => {
            try ensureSlotAvailable(mgr, prefer_slot0, ctx.salt);
            try disk_tier.restoreFromDisk(mgr, ctx, prompt_tokens);
            mgr.rs_pinned[ctx.rs_slot_idx.?] = true;
        },
        .empty => {
            try ensureSlotAvailable(mgr, prefer_slot0, ctx.salt);
            const slot_idx = try types.allocRsSlot(mgr);
            errdefer types.freeRsSlot(mgr, slot_idx);
            try types.resetSlotRsZero(mgr, slot_idx);
            ctx.rs_slot_idx = slot_idx;
            ctx.mtp_valid = (slot_idx == 0);
            ctx.location = .gpu_resident;
            mgr.rs_pinned[slot_idx] = true;
        },
    }
    return ctx;
}

pub fn ensurePagesForTokens(mgr: *types.SaltContextManager, ctx: *types.SaltContext, total_tokens: usize) !void {
    const needed = (total_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
    while (ctx.main_pages.items.len < needed) {
        if (kv_pool.freeCount(mgr.stages[0].main_kv) == 0) {
            if (!(try host_tier.evictLruUnpinned(mgr, ctx.salt))) return error.OutOfKvPages;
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
                    if (!(try host_tier.evictLruUnpinned(mgr, ctx.salt))) return error.OutOfKvPages;
                }
                try ctx.mtp_pages.append(try kv_pool.allocPage(mkv));
            }
        }
    }
}

pub fn resetContext(mgr: *types.SaltContextManager, ctx: *types.SaltContext) !void {
    if (ctx.main_pages.items.len > 0) {
        for (mgr.stages) |st| kv_pool.freePages(st.main_kv, ctx.main_pages.items);
        ctx.main_pages.clearRetainingCapacity();
    }
    if (mgr.mtp_kv) |mkv| {
        if (ctx.mtp_pages.items.len > 0) {
            kv_pool.freePages(mkv, ctx.mtp_pages.items);
            ctx.mtp_pages.clearRetainingCapacity();
        }
    }
    if (ctx.rs_slot_idx) |si| {
        try types.resetSlotRsZero(mgr, si);
        ctx.mtp_valid = (si == 0);
    }
    ctx.tokens.clearRetainingCapacity();
    if (ctx.ckpt_span.size > 0) {
        arena.free(&mgr.host_arena, ctx.ckpt_span);
        ctx.ckpt_span = .{ .offset = 0, .size = 0 };
        ctx.ckpt_token_len = 0;
    }
    disk_tier.deleteDiskFile(mgr, ctx);
    ctx.last_h_valid = false;
}

pub fn matchPrefixOrReset(mgr: *types.SaltContextManager, ctx: *types.SaltContext, prompt_tokens: []const i32) !usize {
    if (ctx.tokens.items.len > 0 and prompt_tokens.len > ctx.tokens.items.len) {
        if (std.mem.eql(i32, ctx.tokens.items, prompt_tokens[0..ctx.tokens.items.len])) {
            const hit = ctx.tokens.items.len;
            mgr.stats.salt_prefix_hits += 1;
            mgr.stats.salt_prefix_tokens_saved += hit;
            return hit;
        }
    }
    if (ctx.ckpt_token_len > 0 and ctx.ckpt_span.size > 0 and
        prompt_tokens.len > ctx.ckpt_token_len and ctx.tokens.items.len >= ctx.ckpt_token_len and
        std.mem.eql(i32, ctx.tokens.items[0..ctx.ckpt_token_len], prompt_tokens[0..ctx.ckpt_token_len]))
    {
        if (ctx.rs_slot_idx) |si| {
            const ckpt_ptr = arena.slicePtr(&mgr.host_arena, ctx.ckpt_span);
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
        if (mgr.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > keep_pages) {
                kv_pool.freePages(mkv, ctx.mtp_pages.items[keep_pages..]);
                ctx.mtp_pages.shrinkRetainingCapacity(keep_pages);
            }
        }
        ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        const hit = ctx.ckpt_token_len;
        mgr.stats.salt_prefix_hits += 1;
        mgr.stats.salt_prefix_tokens_saved += hit;
        return hit;
    }
    try resetContext(mgr, ctx);
    return 0;
}

pub fn finishRequest(mgr: *types.SaltContextManager, ctx: *types.SaltContext) void {
    if (ctx.rs_slot_idx) |si| {
        if (si < mgr.n_slots) mgr.rs_pinned[si] = false;
    }
    if (ctx.is_ephemeral) {
        types.releaseGpuResources(mgr, ctx);
        ctx.tokens.clearRetainingCapacity();
        ctx.location = .empty;
    }
}
