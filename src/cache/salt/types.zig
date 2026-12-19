const std = @import("std");
const cuda = @import("../../ffi/cuda.zig");
const kv_pool = @import("../kv_pool.zig");
const qsa_pool = @import("../qsa_pool.zig");
const recurrent_slot = @import("../recurrent_slot.zig");
const session = @import("session.zig");

pub const ContextLocation = session.ContextLocation;
pub const CachedVisionSpan = session.CachedVisionSpan;
pub const SaltContext = session.SaltContext;
pub const SaltStats = session.SaltStats;
pub const SessionMessage = session.SessionMessage;
pub const ModelSwitchEvent = session.ModelSwitchEvent;
pub const SaltSession = session.SaltSession;
pub const SharedSaltStore = session.SharedSaltStore;

pub const StageCacheHandle = struct {
    cuda_ctx: *cuda.CudaCtx,
    main_kv: *kv_pool.PagedKvPool,
    rs_slot: *recurrent_slot.RecurrentSlot,
    qsa_k_comp: ?*qsa_pool.QsaCompressedKPool = null,
    mtp_kv: ?*kv_pool.PagedKvPool = null,
    mtp_qsa_k_comp: ?*qsa_pool.QsaCompressedKPool = null,
};

pub const MAX_RS_SLOTS: usize = 6;

/// Per-GPU-loaded-model attachment to the global cross-model SharedSaltStore.
pub const SaltContextManager = struct {
    allocator: std.mem.Allocator,
    store: *SharedSaltStore,
    owns_store: bool = false,
    model_id: []u8,
    layout_hash: u64,
    stages: []StageCacheHandle,
    cuda_ctx: *cuda.CudaCtx,
    main_kv: *kv_pool.PagedKvPool,
    mtp_cuda_ctx: *cuda.CudaCtx,
    mtp_kv: ?*kv_pool.PagedKvPool,
    mtp_qsa_k_comp: ?*qsa_pool.QsaCompressedKPool,
    n_slots: usize = 1,
    rs_in_use: [MAX_RS_SLOTS]bool = .{false} ** MAX_RS_SLOTS,
    rs_pinned: [MAX_RS_SLOTS]bool = .{false} ** MAX_RS_SLOTS,
    ephemerals: [MAX_RS_SLOTS]?*SaltContext = .{null} ** MAX_RS_SLOTS,
};

pub fn computeLayoutHash(
    stages: []const StageCacheHandle,
    mtp_kv: ?*kv_pool.PagedKvPool,
    mtp_qsa_k_comp: ?*qsa_pool.QsaCompressedKPool,
) u64 {
    var h = std.hash.Wyhash.init(0x4F524C4D_53414C54);
    const ns: u64 = stages.len;
    h.update(std.mem.asBytes(&ns));
    for (stages) |st| {
        const rs_b: u64 = st.rs_slot.total_bytes;
        const kv_b: u64 = st.main_kv.page_bytes;
        const qsa_l: u64 = if (st.qsa_k_comp) |qk| qk.n_layers else 0;
        const qsa_d: u64 = if (st.qsa_k_comp) |qk| qk.idx_head_dim else 0;
        h.update(std.mem.asBytes(&rs_b));
        h.update(std.mem.asBytes(&kv_b));
        h.update(std.mem.asBytes(&qsa_l));
        h.update(std.mem.asBytes(&qsa_d));
        const st_mb: u64 = if (st.mtp_kv) |mk| mk.page_bytes else 0;
        h.update(std.mem.asBytes(&st_mb));
    }
    const mtp_b: u64 = if (mtp_kv) |mk| mk.page_bytes else 0;
    const mqsa_l: u64 = if (mtp_qsa_k_comp) |mq| mq.n_layers else 0;
    const mqsa_d: u64 = if (mtp_qsa_k_comp) |mq| mq.idx_head_dim else 0;
    h.update(std.mem.asBytes(&mtp_b));
    h.update(std.mem.asBytes(&mqsa_l));
    h.update(std.mem.asBytes(&mqsa_d));
    return h.final();
}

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

pub fn totalMtpKvPageBytes(mgr: *const SaltContextManager) usize {
    var tot: usize = 0;
    for (mgr.stages) |st| {
        if (st.mtp_kv) |mk| tot += mk.page_bytes;
    }
    if (tot == 0) {
        if (mgr.mtp_kv) |mk| tot = mk.page_bytes;
    }
    return tot;
}

pub fn totalQsaBytes(mgr: *const SaltContextManager, n_blocks: usize, has_mtp: bool) usize {
    var tot: usize = 0;
    for (mgr.stages) |st| {
        if (st.qsa_k_comp) |qk| tot += qk.n_layers * n_blocks * qk.idx_head_dim * 2;
    }
    if (has_mtp) {
        var any_st = false;
        for (mgr.stages) |st| {
            if (st.mtp_qsa_k_comp) |mqk| {
                tot += mqk.n_layers * n_blocks * mqk.idx_head_dim * 2;
                any_st = true;
            }
        }
        if (!any_st) {
            if (mgr.mtp_qsa_k_comp) |mqk| tot += mqk.n_layers * n_blocks * mqk.idx_head_dim * 2;
        }
    }
    return tot;
}

pub fn freeMtpPagesAll(mgr: *SaltContextManager, pages: []const i32) void {
    var any_st = false;
    for (mgr.stages) |st| {
        if (st.mtp_kv) |mkv| {
            kv_pool.freePages(mkv, pages);
            any_st = true;
        }
    }
    if (!any_st) {
        if (mgr.mtp_kv) |mkv| kv_pool.freePages(mkv, pages);
    }
}

pub fn allocMtpPageAll(mgr: *SaltContextManager) !i32 {
    var first_p: ?i32 = null;
    for (mgr.stages) |st| {
        if (st.mtp_kv) |mkv| {
            const p = try kv_pool.allocPage(mkv);
            if (first_p) |fp| std.debug.assert(p == fp) else first_p = p;
        }
    }
    if (first_p) |fp| return fp;
    return kv_pool.allocPage(mgr.mtp_kv.?);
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
    if (mgr.mtp_kv != null and ctx.mtp_pages.items.len > 0) {
        freeMtpPagesAll(mgr, ctx.mtp_pages.items);
        ctx.mtp_pages.clearRetainingCapacity();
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
    if (mgr.mtp_kv != null and restore_mtp) {
        try ctx.mtp_pages.ensureTotalCapacity(n_pages);
        for (0..n_pages) |_| {
            try ctx.mtp_pages.append(try allocMtpPageAll(mgr));
        }
        std.mem.sort(i32, ctx.mtp_pages.items, {}, std.sort.asc(i32));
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
