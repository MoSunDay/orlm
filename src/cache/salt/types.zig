const std = @import("std");
const cuda = @import("../../ffi/cuda.zig");
const kv_pool = @import("../kv_pool.zig");
const qsa_pool = @import("../qsa_pool.zig");
const recurrent_slot = @import("../recurrent_slot.zig");
const arena = @import("arena.zig");

pub const ContextLocation = enum {
    empty,
    gpu_resident,
    host_evicted,
    disk_evicted,
};

pub const StageCacheHandle = struct {
    cuda_ctx: *cuda.CudaCtx,
    main_kv: *kv_pool.PagedKvPool,
    rs_slot: *recurrent_slot.RecurrentSlot,
    qsa_k_comp: ?*qsa_pool.QsaCompressedKPool = null,
};

/// One isolated OpenCoder `cache_salt` session context across 1..N pipeline stages.
pub const SaltContext = struct {
    salt: []u8,
    location: ContextLocation = .empty,
    last_access_tick: u64 = 0,
    tokens: std.ArrayList(i32),

    main_pages: std.ArrayList(i32),
    mtp_pages: std.ArrayList(i32),
    rs_slot_idx: ?usize = null,

    host_span: arena.Span = .{ .offset = 0, .size = 0 },
    host_live_bytes: usize = 0,
    host_num_pages: usize = 0,
    host_num_qsa_blocks: usize = 0,
    host_has_mtp: bool = false,

    ckpt_span: arena.Span = .{ .offset = 0, .size = 0 },
    ckpt_token_len: usize = 0,

    disk_path: ?[]u8 = null,
    disk_bytes: usize = 0,
    disk_host_size: usize = 0,
    disk_ckpt_size: usize = 0,

    last_h_valid: bool = false,
    mtp_valid: bool = true,
    is_ephemeral: bool = false,
    evict_count: u64 = 0,
    restore_count: u64 = 0,
    disk_evict_count: u64 = 0,
    disk_restore_count: u64 = 0,
};

pub const SaltStats = struct {
    total_evictions: u64 = 0,
    total_restores: u64 = 0,
    total_disk_spills: u64 = 0,
    total_disk_restores: u64 = 0,
    total_context_lru_purges: u64 = 0,
    total_evict_bytes: u64 = 0,
    total_restore_bytes: u64 = 0,
    total_disk_spill_bytes: u64 = 0,
    total_disk_restore_bytes: u64 = 0,
    total_evict_us: u64 = 0,
    total_restore_us: u64 = 0,
    total_disk_spill_us: u64 = 0,
    total_disk_restore_us: u64 = 0,
    salt_prefix_hits: u64 = 0,
    salt_prefix_tokens_saved: u64 = 0,
};

pub const MAX_RS_SLOTS: usize = 6;

/// 3-Tier OpenCoder `cache_salt` Multi-Slot Session Manager state.
pub const SaltContextManager = struct {
    allocator: std.mem.Allocator,
    stages: []StageCacheHandle,
    cuda_ctx: *cuda.CudaCtx,
    main_kv: *kv_pool.PagedKvPool,
    mtp_cuda_ctx: *cuda.CudaCtx,
    mtp_kv: ?*kv_pool.PagedKvPool,
    mtp_qsa_k_comp: ?*qsa_pool.QsaCompressedKPool,
    n_slots: usize = 1,
    rs_in_use: [MAX_RS_SLOTS]bool = .{false} ** MAX_RS_SLOTS,
    rs_pinned: [MAX_RS_SLOTS]bool = .{false} ** MAX_RS_SLOTS,
    host_arena: arena.PinnedHostArena,
    contexts: std.StringHashMap(*SaltContext),
    max_contexts: usize,
    spill_dir: []u8,
    disk_used_bytes: usize = 0,
    next_file_seq: u64 = 1,
    tick: u64 = 0,
    stats: SaltStats = .{},
    ephemerals: [MAX_RS_SLOTS]?*SaltContext = .{null} ** MAX_RS_SLOTS,
};

pub fn totalRsBytes(mgr: *const SaltContextManager) usize {
    var tot: usize = 0;
    for (mgr.stages) |st| tot += st.rs_slot.total_bytes;
    return tot;
}

pub fn totalMainKvPageBytes(mgr: *const SaltContextManager) usize {
    var tot: usize = 0;
    for (mgr.stages) |st| tot += st.main_kv.page_bytes;
    return tot;
}

pub fn totalQsaBytes(mgr: *const SaltContextManager, n_blocks: usize, has_mtp: bool) usize {
    var tot: usize = 0;
    for (mgr.stages) |st| {
        if (st.qsa_k_comp) |qk| {
            tot += qk.n_layers * n_blocks * qk.idx_head_dim * 2;
        }
    }
    if (has_mtp) {
        if (mgr.mtp_qsa_k_comp) |mqk| {
            tot += mqk.n_layers * n_blocks * mqk.idx_head_dim * 2;
        }
    }
    return tot;
}

pub fn resetSlotRsZero(mgr: *SaltContextManager, slot_idx: usize) !void {
    for (mgr.stages) |st| {
        try recurrent_slot.resetSlotZero(st.rs_slot, slot_idx, st.cuda_ctx);
    }
}

pub fn allocRsSlot(mgr: *SaltContextManager) !usize {
    for (0..mgr.n_slots) |s| {
        if (!mgr.rs_in_use[s]) {
            mgr.rs_in_use[s] = true;
            return s;
        }
    }
    return error.NoFreeRecurrentSlot;
}

pub fn freeRsSlot(mgr: *SaltContextManager, slot_idx: usize) void {
    if (slot_idx < mgr.n_slots) {
        mgr.rs_in_use[slot_idx] = false;
        mgr.rs_pinned[slot_idx] = false;
    }
}

pub fn hasFreeRsSlot(mgr: *const SaltContextManager) bool {
    for (0..mgr.n_slots) |s| {
        if (!mgr.rs_in_use[s]) return true;
    }
    return false;
}

pub fn releaseGpuResources(mgr: *SaltContextManager, ctx: *SaltContext) void {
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
    if (ctx.rs_slot_idx) |idx| {
        freeRsSlot(mgr, idx);
        ctx.rs_slot_idx = null;
    }
}

pub fn allocRestoredPages(mgr: *SaltContextManager, ctx: *SaltContext, n_pages: usize, restore_mtp: bool) !void {
    ctx.main_pages.clearRetainingCapacity();
    try ctx.main_pages.ensureTotalCapacity(n_pages);
    for (0..n_pages) |_| {
        const p0 = try kv_pool.allocPage(mgr.stages[0].main_kv);
        for (mgr.stages[1..]) |st| {
            const ps = try kv_pool.allocPage(st.main_kv);
            std.debug.assert(ps == p0);
        }
        try ctx.main_pages.append(p0);
    }
    std.mem.sort(i32, ctx.main_pages.items, {}, std.sort.asc(i32));

    ctx.mtp_pages.clearRetainingCapacity();
    if (mgr.mtp_kv) |mkv| {
        if (restore_mtp) {
            try ctx.mtp_pages.ensureTotalCapacity(n_pages);
            for (0..n_pages) |_| {
                try ctx.mtp_pages.append(try kv_pool.allocPage(mkv));
            }
            std.mem.sort(i32, ctx.mtp_pages.items, {}, std.sort.asc(i32));
        }
    }
}

pub fn copyPagesD2HCoalesced(cuda_ctx: *cuda.CudaCtx, pool: *const kv_pool.PagedKvPool, pages: []const i32, host_dst: [*]u8) !void {
    var i: usize = 0;
    var off: usize = 0;
    while (i < pages.len) {
        var run: usize = 1;
        while (i + run < pages.len and pages[i + run] == pages[i + run - 1] + 1) {
            run += 1;
        }
        const bytes = run * pool.page_bytes;
        try cuda.dmaD2HAsync(cuda_ctx, host_dst + off, kv_pool.pageDevPtr(pool, pages[i]), bytes);
        off += bytes;
        i += run;
    }
}

pub fn copyPagesH2DCoalesced(cuda_ctx: *cuda.CudaCtx, pool: *const kv_pool.PagedKvPool, pages: []const i32, host_src: [*]u8) !void {
    var i: usize = 0;
    var off: usize = 0;
    while (i < pages.len) {
        var run: usize = 1;
        while (i + run < pages.len and pages[i + run] == pages[i + run - 1] + 1) {
            run += 1;
        }
        const bytes = run * pool.page_bytes;
        try cuda.dmaH2DAsync(cuda_ctx, kv_pool.pageDevPtr(pool, pages[i]), host_src + off, bytes);
        off += bytes;
        i += run;
    }
}
