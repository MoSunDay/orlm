const std = @import("std");
const cuda = @import("cuda_ffi.zig");
const kv_pool = @import("kv_pool.zig");
const gguf = @import("gguf.zig");

/// Pinned Host RAM Coalescing Slab Arena (inspired by MoSunDay's server_kv_arena + SGLang HiCache).
pub const PinnedHostArena = struct {
    allocator: std.mem.Allocator,
    base: [*]u8,
    capacity: usize,
    committed_tail: usize,
    used_bytes: usize,
    free_list: std.ArrayList(Span),
    use_cuda_pinned: bool,

    pub const Span = struct {
        offset: usize,
        size: usize,
    };

    pub fn init(allocator: std.mem.Allocator, capacity: usize, use_cuda_pinned: bool) !PinnedHostArena {
        const base: [*]u8 = if (use_cuda_pinned) blk: {
            const p = try cuda.hostAlloc(capacity);
            break :blk @ptrCast(p);
        } else blk: {
            const slice = try allocator.alloc(u8, capacity);
            break :blk slice.ptr;
        };
        return PinnedHostArena{
            .allocator = allocator,
            .base = base,
            .capacity = capacity,
            .committed_tail = 0,
            .used_bytes = 0,
            .free_list = std.ArrayList(Span).init(allocator),
            .use_cuda_pinned = use_cuda_pinned,
        };
    }

    pub fn deinit(self: *PinnedHostArena) void {
        self.free_list.deinit();
        if (self.use_cuda_pinned) {
            cuda.hostFree(@ptrCast(self.base));
        } else {
            self.allocator.free(self.base[0..self.capacity]);
        }
    }

    pub fn alloc(self: *PinnedHostArena, raw_size: usize) ?Span {
        const size = std.mem.alignForward(usize, raw_size, 4096);
        var best_idx: ?usize = null;
        var best_size: usize = std.math.maxInt(usize);
        for (self.free_list.items, 0..) |sp, idx| {
            if (sp.size >= size and sp.size < best_size) {
                best_size = sp.size;
                best_idx = idx;
            }
        }
        if (best_idx) |idx| {
            const sp = self.free_list.items[idx];
            if (sp.size == size) {
                _ = self.free_list.orderedRemove(idx);
            } else {
                self.free_list.items[idx] = .{
                    .offset = sp.offset + size,
                    .size = sp.size - size,
                };
            }
            self.used_bytes += size;
            return .{ .offset = sp.offset, .size = size };
        }
        if (self.committed_tail + size > self.capacity) return null;
        const off = self.committed_tail;
        self.committed_tail += size;
        self.used_bytes += size;
        return .{ .offset = off, .size = size };
    }

    pub fn free(self: *PinnedHostArena, span: Span) void {
        if (span.size == 0) return;
        self.used_bytes -|= span.size;

        var insert_idx: usize = 0;
        while (insert_idx < self.free_list.items.len and self.free_list.items[insert_idx].offset < span.offset) {
            insert_idx += 1;
        }
        self.free_list.insert(insert_idx, span) catch return;

        if (insert_idx + 1 < self.free_list.items.len) {
            const cur = self.free_list.items[insert_idx];
            const nxt = self.free_list.items[insert_idx + 1];
            if (cur.offset + cur.size == nxt.offset) {
                self.free_list.items[insert_idx].size += nxt.size;
                _ = self.free_list.orderedRemove(insert_idx + 1);
            }
        }
        if (insert_idx > 0) {
            const prev = self.free_list.items[insert_idx - 1];
            const cur = self.free_list.items[insert_idx];
            if (prev.offset + prev.size == cur.offset) {
                self.free_list.items[insert_idx - 1].size += cur.size;
                _ = self.free_list.orderedRemove(insert_idx);
            }
        }
        if (self.free_list.items.len > 0) {
            const last = self.free_list.items[self.free_list.items.len - 1];
            if (last.offset + last.size == self.committed_tail) {
                self.committed_tail = last.offset;
                _ = self.free_list.pop();
            }
        }
    }

    pub fn slicePtr(self: *const PinnedHostArena, span: Span) [*]u8 {
        return self.base + span.offset;
    }
};

pub const ContextLocation = enum {
    empty,
    gpu_resident,
    host_evicted,
    disk_evicted,
};

pub const StageCacheHandle = struct {
    cuda_ctx: *cuda.CudaCtx,
    main_kv: *kv_pool.PagedKvPool,
    rs_slot: *kv_pool.RecurrentSlot,
    qsa_k_comp: ?*kv_pool.QsaCompressedKPool = null,
};

/// One isolated OpenCoder `cache_salt` Session Context across 1..N pipeline stages.
pub const SaltContext = struct {
    salt: []u8,
    location: ContextLocation = .empty,
    last_access_tick: u64 = 0,
    tokens: std.ArrayList(i32),

    // GPU-resident state (valid when location == .gpu_resident)
    main_pages: std.ArrayList(i32),
    mtp_pages: std.ArrayList(i32),
    rs_slot_idx: ?usize = null,

    // Host-evicted state (valid when location == .host_evicted)
    host_span: PinnedHostArena.Span = .{ .offset = 0, .size = 0 },
    host_live_bytes: usize = 0,
    host_num_pages: usize = 0,
    host_num_qsa_blocks: usize = 0,
    host_has_mtp: bool = false,

    // Hybrid DeltaNet + PLE multi-turn checkpoint (saved at last <|im_end|> boundary in Pinned Host RAM!)
    ckpt_span: PinnedHostArena.Span = .{ .offset = 0, .size = 0 },
    ckpt_token_len: usize = 0,

    // Disk-spilled state (valid when location == .disk_evicted)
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

/// 3-Tier OpenCoder `cache_salt` Multi-Slot Session Manager (Single-GPU & Multi-GPU PP):
///   GPU VRAM (up to `n_slots` concurrent active sessions across 1..N GPUs) -> Pinned Host RAM -> NVMe/SSD Disk Spill
pub const SaltContextManager = struct {
    allocator: std.mem.Allocator,
    stages: []StageCacheHandle,
    cuda_ctx: *cuda.CudaCtx, // stage 0 (legacy convenience)
    main_kv: *kv_pool.PagedKvPool, // stage 0 (legacy convenience for metrics)
    mtp_cuda_ctx: *cuda.CudaCtx, // last stage
    mtp_kv: ?*kv_pool.PagedKvPool,
    mtp_qsa_k_comp: ?*kv_pool.QsaCompressedKPool,
    n_slots: usize = 1,
    rs_in_use: [MAX_RS_SLOTS]bool = .{false} ** MAX_RS_SLOTS,
    rs_pinned: [MAX_RS_SLOTS]bool = .{false} ** MAX_RS_SLOTS,
    host_arena: PinnedHostArena,
    contexts: std.StringHashMap(*SaltContext),
    max_contexts: usize,
    spill_dir: []u8,
    disk_used_bytes: usize = 0,
    next_file_seq: u64 = 1,
    tick: u64 = 0,
    stats: SaltStats = .{},

    ephemerals: [MAX_RS_SLOTS]?*SaltContext = .{null} ** MAX_RS_SLOTS,

    pub fn init(
        allocator: std.mem.Allocator,
        stages_in: []const StageCacheHandle,
        mtp_kv: ?*kv_pool.PagedKvPool,
        mtp_qsa_k_comp: ?*kv_pool.QsaCompressedKPool,
        host_ram_bytes: usize,
        max_contexts: usize,
        spill_dir: []const u8,
    ) !SaltContextManager {
        const stages = try allocator.dupe(StageCacheHandle, stages_in);
        errdefer allocator.free(stages);

        var host_arena = try PinnedHostArena.init(allocator, host_ram_bytes, true);
        errdefer host_arena.deinit();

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

        const n_slots: usize = @min(MAX_RS_SLOTS, @max(@as(usize, 1), stages[0].rs_slot.n_slots));
        var ephemerals: [MAX_RS_SLOTS]?*SaltContext = .{null} ** MAX_RS_SLOTS;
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
            const eph = try allocator.create(SaltContext);
            eph.* = .{
                .salt = try allocator.dupe(u8, ""),
                .tokens = std.ArrayList(i32).init(allocator),
                .main_pages = std.ArrayList(i32).init(allocator),
                .mtp_pages = std.ArrayList(i32).init(allocator),
                .is_ephemeral = true,
            };
            ephemerals[s] = eph;
        }

        return SaltContextManager{
            .allocator = allocator,
            .stages = stages,
            .cuda_ctx = stages[0].cuda_ctx,
            .main_kv = stages[0].main_kv,
            .mtp_cuda_ctx = stages[stages.len - 1].cuda_ctx,
            .mtp_kv = mtp_kv,
            .mtp_qsa_k_comp = mtp_qsa_k_comp,
            .n_slots = n_slots,
            .host_arena = host_arena,
            .contexts = std.StringHashMap(*SaltContext).init(allocator),
            .max_contexts = @max(1, max_contexts),
            .spill_dir = spill_copy,
            .ephemerals = ephemerals,
        };
    }

    pub fn deinit(self: *SaltContextManager) void {
        var it = self.contexts.valueIterator();
        while (it.next()) |ctx_ptr| {
            const ctx = ctx_ptr.*;
            self.deleteDiskFile(ctx);
            ctx.tokens.deinit();
            ctx.main_pages.deinit();
            ctx.mtp_pages.deinit();
            self.allocator.free(ctx.salt);
            self.allocator.destroy(ctx);
        }
        self.contexts.deinit();

        for (self.ephemerals) |ep_opt| {
            if (ep_opt) |eph| {
                eph.tokens.deinit();
                eph.main_pages.deinit();
                eph.mtp_pages.deinit();
                self.allocator.free(eph.salt);
                self.allocator.destroy(eph);
            }
        }

        self.host_arena.deinit();
        self.allocator.free(self.spill_dir);
        self.allocator.free(self.stages);
    }

    fn totalRsBytes(self: *const SaltContextManager) usize {
        var tot: usize = 0;
        for (self.stages) |st| tot += st.rs_slot.total_bytes;
        return tot;
    }

    fn totalMainKvPageBytes(self: *const SaltContextManager) usize {
        var tot: usize = 0;
        for (self.stages) |st| tot += st.main_kv.page_bytes;
        return tot;
    }

    fn totalQsaBytes(self: *const SaltContextManager, n_blocks: usize, has_mtp: bool) usize {
        var tot: usize = 0;
        for (self.stages) |st| {
            if (st.qsa_k_comp) |qk| {
                tot += qk.n_layers * n_blocks * qk.idx_head_dim * 2;
            }
        }
        if (has_mtp) {
            if (self.mtp_qsa_k_comp) |mqk| {
                tot += mqk.n_layers * n_blocks * mqk.idx_head_dim * 2;
            }
        }
        return tot;
    }

    fn resetSlotRsZero(self: *SaltContextManager, slot_idx: usize) !void {
        for (self.stages) |st| {
            try st.rs_slot.resetSlotZero(slot_idx, st.cuda_ctx);
        }
    }

    fn allocRsSlot(self: *SaltContextManager) !usize {
        for (0..self.n_slots) |s| {
            if (!self.rs_in_use[s]) {
                self.rs_in_use[s] = true;
                return s;
            }
        }
        return error.NoFreeRecurrentSlot;
    }

    fn freeRsSlot(self: *SaltContextManager, slot_idx: usize) void {
        if (slot_idx < self.n_slots) {
            self.rs_in_use[slot_idx] = false;
            self.rs_pinned[slot_idx] = false;
        }
    }

    fn evictLruUnpinned(self: *SaltContextManager, exclude_salt: []const u8) !bool {
        var oldest: ?*SaltContext = null;
        var oldest_tick: u64 = std.math.maxInt(u64);
        var it = self.contexts.valueIterator();
        while (it.next()) |cp| {
            const c = cp.*;
            if (c.location != .gpu_resident) continue;
            const si = c.rs_slot_idx orelse continue;
            if (self.rs_pinned[si]) continue;
            if (exclude_salt.len > 0 and std.mem.eql(u8, c.salt, exclude_salt)) continue;
            if (c.last_access_tick < oldest_tick) {
                oldest_tick = c.last_access_tick;
                oldest = c;
            }
        }
        const victim = oldest orelse return false;
        try self.evictToHost(victim);
        return true;
    }

    fn evictUnpinnedSlot(self: *SaltContextManager, target_slot: usize) !bool {
        if (target_slot >= self.n_slots or !self.rs_in_use[target_slot] or self.rs_pinned[target_slot]) return false;
        var it = self.contexts.valueIterator();
        while (it.next()) |cp| {
            const c = cp.*;
            if (c.location == .gpu_resident and c.rs_slot_idx == target_slot) {
                try self.evictToHost(c);
                return true;
            }
        }
        return false;
    }

    fn hasFreeRsSlot(self: *const SaltContextManager) bool {
        for (0..self.n_slots) |s| {
            if (!self.rs_in_use[s]) return true;
        }
        return false;
    }

    fn deleteDiskFile(self: *SaltContextManager, ctx: *SaltContext) void {
        if (ctx.disk_path) |p| {
            std.fs.cwd().deleteFile(p) catch {};
            self.allocator.free(p);
            ctx.disk_path = null;
        }
        self.disk_used_bytes -|= ctx.disk_bytes;
        ctx.disk_bytes = 0;
        ctx.disk_host_size = 0;
        ctx.disk_ckpt_size = 0;
    }

    fn makeSpillPath(self: *SaltContextManager, salt: []const u8) ![]u8 {
        const h = std.hash.Wyhash.hash(0, salt);
        const seq = self.next_file_seq;
        self.next_file_seq += 1;
        return std.fmt.allocPrint(self.allocator, "{s}/ctx_{x:0>16}_{d}.orlmctx", .{ self.spill_dir, h, seq });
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

    fn spillOldestHostContextToDisk(self: *SaltContextManager, exclude: *SaltContext) !bool {
        var oldest: ?*SaltContext = null;
        var oldest_tick: u64 = std.math.maxInt(u64);
        var it = self.contexts.valueIterator();
        while (it.next()) |cp| {
            const c = cp.*;
            if (c == exclude or c.location != .host_evicted) continue;
            if (c.last_access_tick < oldest_tick) {
                oldest_tick = c.last_access_tick;
                oldest = c;
            }
        }
        const victim = oldest orelse return false;

        const t0 = std.time.microTimestamp();
        const path = try self.makeSpillPath(victim.salt);
        errdefer self.allocator.free(path);

        var file = try std.fs.cwd().createFile(path, .{ .truncate = true });
        errdefer {
            file.close();
            std.fs.cwd().deleteFile(path) catch {};
        }

        const live_sz = if (victim.host_live_bytes > 0) victim.host_live_bytes else victim.host_span.size;
        const host_ptr = self.host_arena.slicePtr(victim.host_span);
        try writeAllFile(file, host_ptr[0..live_sz]);

        const ckpt_sz = victim.ckpt_span.size;
        if (ckpt_sz > 0) {
            const ckpt_ptr = self.host_arena.slicePtr(victim.ckpt_span);
            try writeAllFile(file, ckpt_ptr[0..ckpt_sz]);
        }
        file.close();

        self.host_arena.free(victim.host_span);
        victim.host_span = .{ .offset = 0, .size = 0 };
        victim.host_live_bytes = 0;
        if (victim.ckpt_span.size > 0) {
            self.host_arena.free(victim.ckpt_span);
            victim.ckpt_span = .{ .offset = 0, .size = 0 };
        }

        victim.disk_path = path;
        victim.disk_host_size = live_sz;
        victim.disk_ckpt_size = ckpt_sz;
        victim.disk_bytes = live_sz + ckpt_sz;
        victim.location = .disk_evicted;
        victim.disk_evict_count += 1;
        self.disk_used_bytes += victim.disk_bytes;

        const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
        self.stats.total_disk_spills += 1;
        self.stats.total_disk_spill_bytes += victim.disk_bytes;
        self.stats.total_disk_spill_us += dt_us;
        return true;
    }

    fn streamPagesD2Disk(cuda_ctx: *cuda.CudaCtx, pool: *const kv_pool.PagedKvPool, pages: []const i32, bptr: [*]u8, bcap: usize, file: std.fs.File) !void {
        if (pool.page_bytes == 0 or pages.len == 0) return;
        const max_pages_batch = @max(1, bcap / pool.page_bytes);
        var i: usize = 0;
        while (i < pages.len) {
            const batch_end = @min(pages.len, i + max_pages_batch);
            const slice = pages[i..batch_end];
            try copyPagesD2HCoalesced(cuda_ctx, pool, slice, bptr);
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
            try copyPagesH2DCoalesced(cuda_ctx, pool, slice, bptr);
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

    /// Layout of serialized context blob (in Host RAM or Disk):
    ///   [stage 0..S-1 rs_slot]
    ///   [stage 0..S-1 main_kv pages (n_pages * st.main_kv.page_bytes)]
    ///   [mtp_kv pages (n_pages * mtp_kv.page_bytes)]
    ///   [stage 0..S-1 qsa_k_comp (n_layers * n_blocks * 256)]
    ///   [mtp_qsa_k_comp (n_layers * n_blocks * 256)]
    fn evictGpuDirectToDisk(self: *SaltContextManager, ctx: *SaltContext) !void {
        const slot_idx = ctx.rs_slot_idx orelse return;
        const t0 = std.time.microTimestamp();

        const n_pages = ctx.main_pages.items.len;
        const n_blocks = n_pages * (cuda.KV_BLOCK_SIZE / 4);
        const has_mtp = (self.mtp_kv != null and ctx.mtp_pages.items.len > 0 and ctx.mtp_valid and slot_idx == 0);
        const rs_bytes = self.totalRsBytes();
        const main_bytes = n_pages * self.totalMainKvPageBytes();
        const mtp_bytes = if (self.mtp_kv) |mkv| (if (has_mtp) n_pages * mkv.page_bytes else 0) else 0;
        const qsa_bytes = self.totalQsaBytes(n_blocks, has_mtp);
        const live_bytes = rs_bytes + main_bytes + mtp_bytes + qsa_bytes;

        const bounce_want = @min(self.host_arena.capacity, @max(rs_bytes, 64 * 1024 * 1024));
        var bounce_span = self.host_arena.alloc(bounce_want);
        while (bounce_span == null) {
            if (!(try self.spillOldestHostContextToDisk(ctx))) break;
            bounce_span = self.host_arena.alloc(bounce_want);
        }
        if (bounce_span == null) {
            bounce_span = self.host_arena.alloc(@min(self.host_arena.capacity, 16 * 1024 * 1024));
        }
        if (bounce_span == null) {
            self.releaseGpuResources(ctx);
            if (ctx.ckpt_span.size > 0) {
                self.host_arena.free(ctx.ckpt_span);
                ctx.ckpt_span = .{ .offset = 0, .size = 0 };
                ctx.ckpt_token_len = 0;
            }
            ctx.tokens.clearRetainingCapacity();
            ctx.location = .empty;
            return;
        }
        defer self.host_arena.free(bounce_span.?);
        const bptr = self.host_arena.slicePtr(bounce_span.?);
        const bcap = bounce_span.?.size;

        const path = try self.makeSpillPath(ctx.salt);
        errdefer self.allocator.free(path);
        var file = try std.fs.cwd().createFile(path, .{ .truncate = true });
        errdefer {
            file.close();
            std.fs.cwd().deleteFile(path) catch {};
        }

        for (self.stages) |st| try cuda.dmaWaitCompute(st.cuda_ctx);

        for (self.stages) |st| {
            try streamRawD2Disk(st.cuda_ctx, st.rs_slot.slotBase(slot_idx), st.rs_slot.total_bytes, bptr, bcap, file);
        }
        for (self.stages) |st| {
            try streamPagesD2Disk(st.cuda_ctx, st.main_kv, ctx.main_pages.items, bptr, bcap, file);
        }
        if (self.mtp_kv) |mkv| {
            if (has_mtp) {
                try streamPagesD2Disk(self.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, bptr, bcap, file);
            }
        }
        for (self.stages) |st| {
            if (st.qsa_k_comp) |qk| {
                const layer_live = n_blocks * qk.idx_head_dim * 2;
                for (0..qk.n_layers) |l| {
                    try streamRawD2Disk(st.cuda_ctx, @ptrCast(qk.layerPtrSlot(slot_idx, l)), layer_live, bptr, bcap, file);
                }
            }
        }
        if (has_mtp) {
            if (self.mtp_qsa_k_comp) |mqk| {
                const layer_live = n_blocks * mqk.idx_head_dim * 2;
                for (0..mqk.n_layers) |l| {
                    try streamRawD2Disk(self.mtp_cuda_ctx, @ptrCast(mqk.layerPtr(l)), layer_live, bptr, bcap, file);
                }
            }
        }

        const ckpt_sz = ctx.ckpt_span.size;
        if (ckpt_sz > 0) {
            const ckpt_ptr = self.host_arena.slicePtr(ctx.ckpt_span);
            try writeAllFile(file, ckpt_ptr[0..ckpt_sz]);
            self.host_arena.free(ctx.ckpt_span);
            ctx.ckpt_span = .{ .offset = 0, .size = 0 };
        }
        file.close();

        self.releaseGpuResources(ctx);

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
        self.disk_used_bytes += ctx.disk_bytes;

        const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
        self.stats.total_evictions += 1;
        self.stats.total_evict_bytes += live_bytes;
        self.stats.total_evict_us += dt_us;
        self.stats.total_disk_spills += 1;
        self.stats.total_disk_spill_bytes += ctx.disk_bytes;
        self.stats.total_disk_spill_us += dt_us;
    }

    pub fn evictToHost(self: *SaltContextManager, ctx: *SaltContext) !void {
        if (ctx.location != .gpu_resident) return;
        const slot_idx = ctx.rs_slot_idx orelse return;

        const t0 = std.time.microTimestamp();

        const used_pages = (ctx.tokens.items.len + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
        if (ctx.main_pages.items.len > used_pages) {
            for (self.stages) |st| st.main_kv.freePages(ctx.main_pages.items[used_pages..]);
            ctx.main_pages.shrinkRetainingCapacity(used_pages);
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > used_pages) {
                mkv.freePages(ctx.mtp_pages.items[used_pages..]);
                ctx.mtp_pages.shrinkRetainingCapacity(used_pages);
            }
        }

        const n_pages = ctx.main_pages.items.len;
        const n_blocks = n_pages * (cuda.KV_BLOCK_SIZE / 4);
        const has_mtp = (self.mtp_kv != null and ctx.mtp_pages.items.len > 0 and ctx.mtp_valid and slot_idx == 0);
        const rs_bytes = self.totalRsBytes();
        const main_bytes = n_pages * self.totalMainKvPageBytes();
        const mtp_bytes = if (self.mtp_kv) |mkv| (if (has_mtp) n_pages * mkv.page_bytes else 0) else 0;
        const qsa_bytes = self.totalQsaBytes(n_blocks, has_mtp);
        const total_bytes = rs_bytes + main_bytes + mtp_bytes + qsa_bytes;

        var span = self.host_arena.alloc(total_bytes);
        while (span == null) {
            if (!(try self.spillOldestHostContextToDisk(ctx))) {
                try self.evictGpuDirectToDisk(ctx);
                return;
            }
            span = self.host_arena.alloc(total_bytes);
        }

        const host_ptr = self.host_arena.slicePtr(span.?);
        for (self.stages) |st| try cuda.dmaWaitCompute(st.cuda_ctx);

        var dst_off: usize = 0;
        for (self.stages) |st| {
            try cuda.dmaD2HAsync(st.cuda_ctx, host_ptr + dst_off, st.rs_slot.slotBase(slot_idx), st.rs_slot.total_bytes);
            dst_off += st.rs_slot.total_bytes;
        }
        for (self.stages) |st| {
            if (st.main_kv.page_bytes > 0 and n_pages > 0) {
                try copyPagesD2HCoalesced(st.cuda_ctx, st.main_kv, ctx.main_pages.items, host_ptr + dst_off);
                dst_off += n_pages * st.main_kv.page_bytes;
            }
        }
        if (self.mtp_kv) |mkv| {
            if (has_mtp) {
                try copyPagesD2HCoalesced(self.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, host_ptr + dst_off);
                dst_off += n_pages * mkv.page_bytes;
            }
        }
        for (self.stages) |st| {
            if (st.qsa_k_comp) |qk| {
                const layer_live = n_blocks * qk.idx_head_dim * 2;
                for (0..qk.n_layers) |l| {
                    if (layer_live > 0) {
                        try cuda.dmaD2HAsync(st.cuda_ctx, host_ptr + dst_off, qk.layerPtrSlot(slot_idx, l), layer_live);
                        dst_off += layer_live;
                    }
                }
            }
        }
        if (has_mtp) {
            if (self.mtp_qsa_k_comp) |mqk| {
                const layer_live = n_blocks * mqk.idx_head_dim * 2;
                for (0..mqk.n_layers) |l| {
                    if (layer_live > 0) {
                        try cuda.dmaD2HAsync(self.mtp_cuda_ctx, host_ptr + dst_off, mqk.layerPtr(l), layer_live);
                        dst_off += layer_live;
                    }
                }
            }
        }
        for (self.stages) |st| try cuda.dmaSync(st.cuda_ctx);

        self.releaseGpuResources(ctx);

        ctx.host_span = span.?;
        ctx.host_live_bytes = total_bytes;
        ctx.host_num_pages = n_pages;
        ctx.host_num_qsa_blocks = n_blocks;
        ctx.host_has_mtp = has_mtp;
        ctx.location = .host_evicted;
        ctx.evict_count += 1;

        const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
        self.stats.total_evictions += 1;
        self.stats.total_evict_bytes += total_bytes;
        self.stats.total_evict_us += dt_us;
    }

    pub fn saveRecurrentCheckpoint(self: *SaltContextManager, ctx: *SaltContext, token_len: usize) !void {
        if (ctx.is_ephemeral or ctx.location != .gpu_resident) return;
        const slot_idx = ctx.rs_slot_idx orelse return;

        if (ctx.ckpt_span.size > 0) {
            self.host_arena.free(ctx.ckpt_span);
            ctx.ckpt_span = .{ .offset = 0, .size = 0 };
            ctx.ckpt_token_len = 0;
        }

        const rs_bytes = self.totalRsBytes();
        var span = self.host_arena.alloc(rs_bytes);
        while (span == null) {
            if (!(try self.spillOldestHostContextToDisk(ctx))) return;
            span = self.host_arena.alloc(rs_bytes);
        }

        const host_ptr = self.host_arena.slicePtr(span.?);
        var off: usize = 0;
        for (self.stages) |st| {
            try cuda.dmaWaitCompute(st.cuda_ctx);
            try cuda.dmaD2HAsync(st.cuda_ctx, host_ptr + off, st.rs_slot.slotBase(slot_idx), st.rs_slot.total_bytes);
            try cuda.computeWaitDma(st.cuda_ctx);
            off += st.rs_slot.total_bytes;
        }

        ctx.ckpt_span = span.?;
        ctx.ckpt_token_len = token_len;
    }

    pub fn restoreToGpu(self: *SaltContextManager, ctx: *SaltContext, prompt_tokens: []const i32) !void {
        if (ctx.location != .host_evicted) return;

        const exact_match = (ctx.tokens.items.len > 0 and prompt_tokens.len > ctx.tokens.items.len and
            std.mem.eql(i32, ctx.tokens.items, prompt_tokens[0..ctx.tokens.items.len]));
        const ckpt_match = (!exact_match and ctx.ckpt_token_len > 0 and ctx.ckpt_span.size > 0 and
            prompt_tokens.len > ctx.ckpt_token_len and ctx.tokens.items.len >= ctx.ckpt_token_len and
            std.mem.eql(i32, ctx.tokens.items[0..ctx.ckpt_token_len], prompt_tokens[0..ctx.ckpt_token_len]));

        if (!exact_match and !ckpt_match) {
            self.host_arena.free(ctx.host_span);
            ctx.host_span = .{ .offset = 0, .size = 0 };
            ctx.host_live_bytes = 0;
            if (ctx.ckpt_span.size > 0) {
                self.host_arena.free(ctx.ckpt_span);
                ctx.ckpt_span = .{ .offset = 0, .size = 0 };
                ctx.ckpt_token_len = 0;
            }
            ctx.tokens.clearRetainingCapacity();
            const slot_idx = try self.allocRsSlot();
            errdefer self.freeRsSlot(slot_idx);
            try self.resetSlotRsZero(slot_idx);
            ctx.rs_slot_idx = slot_idx;
            ctx.mtp_valid = (slot_idx == 0);
            ctx.location = .gpu_resident;
            return;
        }

        const t0 = std.time.microTimestamp();
        const restore_tokens = if (exact_match) ctx.tokens.items.len else ctx.ckpt_token_len;
        const n_pages = @min(ctx.host_num_pages, (restore_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE);
        const n_blocks = @min(ctx.host_num_qsa_blocks, n_pages * (cuda.KV_BLOCK_SIZE / 4));

        while (self.main_kv.freeCount() < n_pages) {
            if (!(try self.evictLruUnpinned(ctx.salt))) return error.OutOfKvPages;
        }
        const slot_idx = try self.allocRsSlot();
        errdefer self.freeRsSlot(slot_idx);
        const restore_mtp = ctx.host_has_mtp and (slot_idx == 0);

        ctx.main_pages.clearRetainingCapacity();
        try ctx.main_pages.ensureTotalCapacity(n_pages);
        for (0..n_pages) |_| {
            const p0 = try self.stages[0].main_kv.allocPage();
            for (self.stages[1..]) |st| {
                const ps = try st.main_kv.allocPage();
                std.debug.assert(ps == p0);
            }
            try ctx.main_pages.append(p0);
        }
        std.mem.sort(i32, ctx.main_pages.items, {}, std.sort.asc(i32));

        ctx.mtp_pages.clearRetainingCapacity();
        if (self.mtp_kv) |mkv| {
            if (restore_mtp) {
                try ctx.mtp_pages.ensureTotalCapacity(n_pages);
                for (0..n_pages) |_| {
                    try ctx.mtp_pages.append(try mkv.allocPage());
                }
                std.mem.sort(i32, ctx.mtp_pages.items, {}, std.sort.asc(i32));
            }
        }

        const host_ptr = self.host_arena.slicePtr(ctx.host_span);
        const rs_src = if (exact_match) host_ptr else self.host_arena.slicePtr(ctx.ckpt_span);
        var rs_off: usize = 0;
        for (self.stages) |st| {
            try cuda.dmaH2DAsync(st.cuda_ctx, st.rs_slot.slotBase(slot_idx), rs_src + rs_off, st.rs_slot.total_bytes);
            rs_off += st.rs_slot.total_bytes;
        }

        var src_off: usize = self.totalRsBytes();
        for (self.stages) |st| {
            if (st.main_kv.page_bytes > 0) {
                if (n_pages > 0) {
                    try copyPagesH2DCoalesced(st.cuda_ctx, st.main_kv, ctx.main_pages.items, host_ptr + src_off);
                }
                src_off += ctx.host_num_pages * st.main_kv.page_bytes;
            }
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.host_has_mtp) {
                if (restore_mtp and ctx.mtp_pages.items.len > 0) {
                    try copyPagesH2DCoalesced(self.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, host_ptr + src_off);
                }
                src_off += ctx.host_num_pages * mkv.page_bytes;
            }
        }
        for (self.stages) |st| {
            if (st.qsa_k_comp) |qk| {
                const stored_layer_bytes = ctx.host_num_qsa_blocks * qk.idx_head_dim * 2;
                const live_layer_bytes = n_blocks * qk.idx_head_dim * 2;
                for (0..qk.n_layers) |l| {
                    if (live_layer_bytes > 0) {
                        try cuda.dmaH2DAsync(st.cuda_ctx, qk.layerPtrSlot(slot_idx, l), host_ptr + src_off, live_layer_bytes);
                    }
                    src_off += stored_layer_bytes;
                }
            }
        }
        if (ctx.host_has_mtp) {
            if (self.mtp_qsa_k_comp) |mqk| {
                const stored_layer_bytes = ctx.host_num_qsa_blocks * mqk.idx_head_dim * 2;
                const live_layer_bytes = n_blocks * mqk.idx_head_dim * 2;
                for (0..mqk.n_layers) |l| {
                    if (restore_mtp and live_layer_bytes > 0) {
                        try cuda.dmaH2DAsync(self.mtp_cuda_ctx, mqk.layerPtr(l), host_ptr + src_off, live_layer_bytes);
                    }
                    src_off += stored_layer_bytes;
                }
            }
        }

        for (self.stages) |st| try cuda.dmaSync(st.cuda_ctx);

        const total_bytes = self.totalRsBytes() + n_pages * self.totalMainKvPageBytes() +
            (if (self.mtp_kv) |mkv| (if (restore_mtp) n_pages * mkv.page_bytes else 0) else 0) +
            self.totalQsaBytes(n_blocks, restore_mtp);
        self.host_arena.free(ctx.host_span);
        ctx.host_span = .{ .offset = 0, .size = 0 };
        ctx.host_live_bytes = 0;
        if (ckpt_match) {
            ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        }
        ctx.rs_slot_idx = slot_idx;
        ctx.mtp_valid = restore_mtp;
        ctx.location = .gpu_resident;
        ctx.restore_count += 1;

        const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
        self.stats.total_restores += 1;
        self.stats.total_restore_bytes += total_bytes;
        self.stats.total_restore_us += dt_us;
    }

    pub fn restoreFromDisk(self: *SaltContextManager, ctx: *SaltContext, prompt_tokens: []const i32) !void {
        if (ctx.location != .disk_evicted) return;

        const exact_match = (ctx.tokens.items.len > 0 and prompt_tokens.len > ctx.tokens.items.len and
            std.mem.eql(i32, ctx.tokens.items, prompt_tokens[0..ctx.tokens.items.len]));
        const ckpt_match = (!exact_match and ctx.ckpt_token_len > 0 and ctx.disk_ckpt_size > 0 and
            prompt_tokens.len > ctx.ckpt_token_len and ctx.tokens.items.len >= ctx.ckpt_token_len and
            std.mem.eql(i32, ctx.tokens.items[0..ctx.ckpt_token_len], prompt_tokens[0..ctx.ckpt_token_len]));

        if (!exact_match and !ckpt_match) {
            self.deleteDiskFile(ctx);
            ctx.ckpt_token_len = 0;
            ctx.tokens.clearRetainingCapacity();
            const slot_idx = try self.allocRsSlot();
            errdefer self.freeRsSlot(slot_idx);
            try self.resetSlotRsZero(slot_idx);
            ctx.rs_slot_idx = slot_idx;
            ctx.mtp_valid = (slot_idx == 0);
            ctx.location = .gpu_resident;
            return;
        }

        const t0 = std.time.microTimestamp();
        const restore_tokens = if (exact_match) ctx.tokens.items.len else ctx.ckpt_token_len;
        const n_pages = @min(ctx.host_num_pages, (restore_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE);
        const n_blocks = @min(ctx.host_num_qsa_blocks, n_pages * (cuda.KV_BLOCK_SIZE / 4));

        while (self.main_kv.freeCount() < n_pages) {
            if (!(try self.evictLruUnpinned(ctx.salt))) return error.OutOfKvPages;
        }
        const slot_idx = try self.allocRsSlot();
        errdefer self.freeRsSlot(slot_idx);
        const restore_mtp = ctx.host_has_mtp and (slot_idx == 0);

        const path = ctx.disk_path orelse return error.MissingSpillFile;
        var file = try std.fs.cwd().openFile(path, .{});
        defer file.close();

        const rs_bytes = self.totalRsBytes();
        const bounce_want = @min(self.host_arena.capacity, @max(rs_bytes, 64 * 1024 * 1024));
        var bounce_span = self.host_arena.alloc(bounce_want);
        while (bounce_span == null) {
            if (!(try self.spillOldestHostContextToDisk(ctx))) break;
            bounce_span = self.host_arena.alloc(bounce_want);
        }
        if (bounce_span == null) {
            bounce_span = self.host_arena.alloc(@min(self.host_arena.capacity, 16 * 1024 * 1024));
        }
        const bspan = bounce_span orelse return error.OutOfMemory;
        defer self.host_arena.free(bspan);
        const bptr = self.host_arena.slicePtr(bspan);
        const bcap = bspan.size;

        ctx.main_pages.clearRetainingCapacity();
        try ctx.main_pages.ensureTotalCapacity(n_pages);
        for (0..n_pages) |_| {
            const p0 = try self.stages[0].main_kv.allocPage();
            for (self.stages[1..]) |st| {
                const ps = try st.main_kv.allocPage();
                std.debug.assert(ps == p0);
            }
            try ctx.main_pages.append(p0);
        }
        std.mem.sort(i32, ctx.main_pages.items, {}, std.sort.asc(i32));

        ctx.mtp_pages.clearRetainingCapacity();
        if (self.mtp_kv) |mkv| {
            if (restore_mtp) {
                try ctx.mtp_pages.ensureTotalCapacity(n_pages);
                for (0..n_pages) |_| {
                    try ctx.mtp_pages.append(try mkv.allocPage());
                }
                std.mem.sort(i32, ctx.mtp_pages.items, {}, std.sort.asc(i32));
            }
        }

        var rs_foff: u64 = if (exact_match) 0 else @intCast(ctx.disk_host_size);
        for (self.stages) |st| {
            try streamRawDisk2Gpu(st.cuda_ctx, st.rs_slot.slotBase(slot_idx), st.rs_slot.total_bytes, bptr, bcap, file, rs_foff);
            rs_foff += st.rs_slot.total_bytes;
        }

        var foff: u64 = @intCast(rs_bytes);
        for (self.stages) |st| {
            if (st.main_kv.page_bytes > 0) {
                if (n_pages > 0) {
                    try streamPagesDisk2Gpu(st.cuda_ctx, st.main_kv, ctx.main_pages.items, bptr, bcap, file, foff);
                }
                foff += ctx.host_num_pages * st.main_kv.page_bytes;
            }
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.host_has_mtp) {
                if (restore_mtp and ctx.mtp_pages.items.len > 0) {
                    try streamPagesDisk2Gpu(self.mtp_cuda_ctx, mkv, ctx.mtp_pages.items, bptr, bcap, file, foff);
                }
                foff += ctx.host_num_pages * mkv.page_bytes;
            }
        }
        for (self.stages) |st| {
            if (st.qsa_k_comp) |qk| {
                const stored_layer_bytes = ctx.host_num_qsa_blocks * qk.idx_head_dim * 2;
                const live_layer_bytes = n_blocks * qk.idx_head_dim * 2;
                for (0..qk.n_layers) |l| {
                    if (live_layer_bytes > 0) {
                        try streamRawDisk2Gpu(st.cuda_ctx, @ptrCast(qk.layerPtrSlot(slot_idx, l)), live_layer_bytes, bptr, bcap, file, foff);
                    }
                    foff += stored_layer_bytes;
                }
            }
        }
        if (ctx.host_has_mtp) {
            if (self.mtp_qsa_k_comp) |mqk| {
                const stored_layer_bytes = ctx.host_num_qsa_blocks * mqk.idx_head_dim * 2;
                const live_layer_bytes = n_blocks * mqk.idx_head_dim * 2;
                for (0..mqk.n_layers) |l| {
                    if (restore_mtp and live_layer_bytes > 0) {
                        try streamRawDisk2Gpu(self.mtp_cuda_ctx, @ptrCast(mqk.layerPtr(l)), live_layer_bytes, bptr, bcap, file, foff);
                    }
                    foff += stored_layer_bytes;
                }
            }
        }

        const total_bytes = rs_bytes + n_pages * self.totalMainKvPageBytes() +
            (if (self.mtp_kv) |mkv| (if (restore_mtp) n_pages * mkv.page_bytes else 0) else 0) +
            self.totalQsaBytes(n_blocks, restore_mtp);

        if (ckpt_match) {
            ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        }
        self.deleteDiskFile(ctx);
        ctx.ckpt_token_len = 0;
        ctx.rs_slot_idx = slot_idx;
        ctx.mtp_valid = restore_mtp;
        ctx.location = .gpu_resident;
        ctx.restore_count += 1;
        ctx.disk_restore_count += 1;

        const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
        self.stats.total_restores += 1;
        self.stats.total_restore_bytes += total_bytes;
        self.stats.total_restore_us += dt_us;
        self.stats.total_disk_restores += 1;
        self.stats.total_disk_restore_bytes += total_bytes;
        self.stats.total_disk_restore_us += dt_us;
    }

    fn copyPagesD2HCoalesced(cuda_ctx: *cuda.CudaCtx, pool: *const kv_pool.PagedKvPool, pages: []const i32, host_dst: [*]u8) !void {
        var i: usize = 0;
        var off: usize = 0;
        while (i < pages.len) {
            var run: usize = 1;
            while (i + run < pages.len and pages[i + run] == pages[i + run - 1] + 1) {
                run += 1;
            }
            const bytes = run * pool.page_bytes;
            try cuda.dmaD2HAsync(cuda_ctx, host_dst + off, pool.pageDevPtr(pages[i]), bytes);
            off += bytes;
            i += run;
        }
    }

    fn copyPagesH2DCoalesced(cuda_ctx: *cuda.CudaCtx, pool: *const kv_pool.PagedKvPool, pages: []const i32, host_src: [*]u8) !void {
        var i: usize = 0;
        var off: usize = 0;
        while (i < pages.len) {
            var run: usize = 1;
            while (i + run < pages.len and pages[i + run] == pages[i + run - 1] + 1) {
                run += 1;
            }
            const bytes = run * pool.page_bytes;
            try cuda.dmaH2DAsync(cuda_ctx, pool.pageDevPtr(pages[i]), host_src + off, bytes);
            off += bytes;
            i += run;
        }
    }

    pub fn releaseGpuResources(self: *SaltContextManager, ctx: *SaltContext) void {
        if (ctx.main_pages.items.len > 0) {
            for (self.stages) |st| st.main_kv.freePages(ctx.main_pages.items);
            ctx.main_pages.clearRetainingCapacity();
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > 0) {
                mkv.freePages(ctx.mtp_pages.items);
                ctx.mtp_pages.clearRetainingCapacity();
            }
        }
        if (ctx.rs_slot_idx) |idx| {
            self.freeRsSlot(idx);
            ctx.rs_slot_idx = null;
        }
    }

    fn purgeOldestIdleContext(self: *SaltContextManager) bool {
        var oldest: ?*SaltContext = null;
        var oldest_tick: u64 = std.math.maxInt(u64);
        var it = self.contexts.valueIterator();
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
            self.host_arena.free(victim.host_span);
            victim.host_span = .{ .offset = 0, .size = 0 };
        }
        if (victim.ckpt_span.size > 0) {
            self.host_arena.free(victim.ckpt_span);
            victim.ckpt_span = .{ .offset = 0, .size = 0 };
        }
        self.deleteDiskFile(victim);

        _ = self.contexts.remove(victim.salt);
        victim.tokens.deinit();
        victim.main_pages.deinit();
        victim.mtp_pages.deinit();
        self.allocator.free(victim.salt);
        self.allocator.destroy(victim);
        self.stats.total_context_lru_purges += 1;
        return true;
    }

    /// Single-stream acquire (evicts other idle GPU-resident contexts to guarantee Slot 0 for MTP+Graph).
    pub fn acquireForRequest(self: *SaltContextManager, salt_opt: ?[]const u8, prompt_tokens: []const i32) !*SaltContext {
        const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
        var it = self.contexts.valueIterator();
        while (it.next()) |cp| {
            const c = cp.*;
            if (c.location == .gpu_resident) {
                const si = c.rs_slot_idx orelse continue;
                if (!self.rs_pinned[si] and (salt.len == 0 or !std.mem.eql(u8, c.salt, salt))) {
                    try self.evictToHost(c);
                }
            }
        }
        return self.acquireForBatch(salt_opt, prompt_tokens, true);
    }

    /// Multi-slot continuous-batching acquire: keeps up to `n_slots` concurrent active sessions GPU-resident!
    /// When `prefer_slot0` is true (batch == 1), evicts an idle Slot-0 occupant so single-stream hits CUDA Graphs + MTP.
    pub fn acquireForBatch(self: *SaltContextManager, salt_opt: ?[]const u8, prompt_tokens: []const i32, prefer_slot0: bool) !*SaltContext {
        self.tick += 1;
        const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";

        // Reclaim any stale unpinned ephemerals
        for (0..self.n_slots) |s| {
            if (self.ephemerals[s]) |eph| {
                if (eph.location == .gpu_resident and !self.rs_pinned[s]) {
                    self.releaseGpuResources(eph);
                    eph.tokens.clearRetainingCapacity();
                    eph.location = .empty;
                }
            }
        }

        if (salt.len == 0) {
            if (prefer_slot0 and self.rs_in_use[0] and !self.rs_pinned[0]) {
                _ = try self.evictUnpinnedSlot(0);
            }
            if (!self.hasFreeRsSlot()) {
                if (!(try self.evictLruUnpinned(""))) return error.NoFreeRecurrentSlot;
            }
            const slot_idx = try self.allocRsSlot();
            errdefer self.freeRsSlot(slot_idx);
            try self.resetSlotRsZero(slot_idx);
            const eph = self.ephemerals[slot_idx].?;
            eph.rs_slot_idx = slot_idx;
            eph.location = .gpu_resident;
            eph.last_access_tick = self.tick;
            eph.mtp_valid = (slot_idx == 0);
            eph.tokens.clearRetainingCapacity();
            self.rs_pinned[slot_idx] = true;
            return eph;
        }

        var ctx = self.contexts.get(salt) orelse blk: {
            while (self.contexts.count() >= self.max_contexts) {
                if (!self.purgeOldestIdleContext()) break;
            }
            const nc = try self.allocator.create(SaltContext);
            const key_copy = try self.allocator.dupe(u8, salt);
            nc.* = .{
                .salt = key_copy,
                .tokens = std.ArrayList(i32).init(self.allocator),
                .main_pages = std.ArrayList(i32).init(self.allocator),
                .mtp_pages = std.ArrayList(i32).init(self.allocator),
            };
            try self.contexts.put(key_copy, nc);
            break :blk nc;
        };

        ctx.last_access_tick = self.tick;

        switch (ctx.location) {
            .gpu_resident => {
                const si = ctx.rs_slot_idx.?;
                if (self.rs_pinned[si]) return error.SaltBusy;
                self.rs_pinned[si] = true;
            },
            .host_evicted => {
                if (prefer_slot0 and self.rs_in_use[0] and !self.rs_pinned[0]) {
                    _ = try self.evictUnpinnedSlot(0);
                }
                if (!self.hasFreeRsSlot()) {
                    if (!(try self.evictLruUnpinned(ctx.salt))) return error.NoFreeRecurrentSlot;
                }
                try self.restoreToGpu(ctx, prompt_tokens);
                self.rs_pinned[ctx.rs_slot_idx.?] = true;
            },
            .disk_evicted => {
                if (prefer_slot0 and self.rs_in_use[0] and !self.rs_pinned[0]) {
                    _ = try self.evictUnpinnedSlot(0);
                }
                if (!self.hasFreeRsSlot()) {
                    if (!(try self.evictLruUnpinned(ctx.salt))) return error.NoFreeRecurrentSlot;
                }
                try self.restoreFromDisk(ctx, prompt_tokens);
                self.rs_pinned[ctx.rs_slot_idx.?] = true;
            },
            .empty => {
                if (prefer_slot0 and self.rs_in_use[0] and !self.rs_pinned[0]) {
                    _ = try self.evictUnpinnedSlot(0);
                }
                if (!self.hasFreeRsSlot()) {
                    if (!(try self.evictLruUnpinned(ctx.salt))) return error.NoFreeRecurrentSlot;
                }
                const slot_idx = try self.allocRsSlot();
                errdefer self.freeRsSlot(slot_idx);
                try self.resetSlotRsZero(slot_idx);
                ctx.rs_slot_idx = slot_idx;
                ctx.mtp_valid = (slot_idx == 0);
                ctx.location = .gpu_resident;
                self.rs_pinned[slot_idx] = true;
            },
        }
        return ctx;
    }

    pub fn ensurePagesForTokens(self: *SaltContextManager, ctx: *SaltContext, total_tokens: usize) !void {
        const needed = (total_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
        while (ctx.main_pages.items.len < needed) {
            if (self.stages[0].main_kv.freeCount() == 0) {
                if (!(try self.evictLruUnpinned(ctx.salt))) return error.OutOfKvPages;
            }
            const p0 = try self.stages[0].main_kv.allocPage();
            for (self.stages[1..]) |st| {
                const ps = try st.main_kv.allocPage();
                std.debug.assert(ps == p0);
            }
            try ctx.main_pages.append(p0);
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_valid and ctx.rs_slot_idx == 0) {
                while (ctx.mtp_pages.items.len < needed) {
                    if (mkv.freeCount() == 0) {
                        if (!(try self.evictLruUnpinned(ctx.salt))) return error.OutOfKvPages;
                    }
                    try ctx.mtp_pages.append(try mkv.allocPage());
                }
            }
        }
    }

    pub fn resetContext(self: *SaltContextManager, ctx: *SaltContext) !void {
        if (ctx.main_pages.items.len > 0) {
            for (self.stages) |st| st.main_kv.freePages(ctx.main_pages.items);
            ctx.main_pages.clearRetainingCapacity();
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > 0) {
                mkv.freePages(ctx.mtp_pages.items);
                ctx.mtp_pages.clearRetainingCapacity();
            }
        }
        if (ctx.rs_slot_idx) |si| {
            try self.resetSlotRsZero(si);
            ctx.mtp_valid = (si == 0);
        }
        ctx.tokens.clearRetainingCapacity();
        if (ctx.ckpt_span.size > 0) {
            self.host_arena.free(ctx.ckpt_span);
            ctx.ckpt_span = .{ .offset = 0, .size = 0 };
            ctx.ckpt_token_len = 0;
        }
        self.deleteDiskFile(ctx);
        ctx.last_h_valid = false;
    }

    pub fn matchPrefixOrReset(self: *SaltContextManager, ctx: *SaltContext, prompt_tokens: []const i32) !usize {
        if (ctx.tokens.items.len > 0 and prompt_tokens.len > ctx.tokens.items.len) {
            if (std.mem.eql(i32, ctx.tokens.items, prompt_tokens[0..ctx.tokens.items.len])) {
                const hit = ctx.tokens.items.len;
                self.stats.salt_prefix_hits += 1;
                self.stats.salt_prefix_tokens_saved += hit;
                return hit;
            }
        }
        if (ctx.ckpt_token_len > 0 and ctx.ckpt_span.size > 0 and
            prompt_tokens.len > ctx.ckpt_token_len and ctx.tokens.items.len >= ctx.ckpt_token_len and
            std.mem.eql(i32, ctx.tokens.items[0..ctx.ckpt_token_len], prompt_tokens[0..ctx.ckpt_token_len]))
        {
            if (ctx.rs_slot_idx) |si| {
                const ckpt_ptr = self.host_arena.slicePtr(ctx.ckpt_span);
                var off: usize = 0;
                for (self.stages) |st| {
                    try cuda.dmaWaitCompute(st.cuda_ctx);
                    try cuda.dmaH2DAsync(st.cuda_ctx, st.rs_slot.slotBase(si), ckpt_ptr + off, st.rs_slot.total_bytes);
                    try cuda.computeWaitDma(st.cuda_ctx);
                    off += st.rs_slot.total_bytes;
                }
            }
            const keep_pages = (ctx.ckpt_token_len + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
            if (ctx.main_pages.items.len > keep_pages) {
                for (self.stages) |st| st.main_kv.freePages(ctx.main_pages.items[keep_pages..]);
                ctx.main_pages.shrinkRetainingCapacity(keep_pages);
            }
            if (self.mtp_kv) |mkv| {
                if (ctx.mtp_pages.items.len > keep_pages) {
                    mkv.freePages(ctx.mtp_pages.items[keep_pages..]);
                    ctx.mtp_pages.shrinkRetainingCapacity(keep_pages);
                }
            }
            ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
            const hit = ctx.ckpt_token_len;
            self.stats.salt_prefix_hits += 1;
            self.stats.salt_prefix_tokens_saved += hit;
            return hit;
        }
        try self.resetContext(ctx);
        return 0;
    }

    pub fn finishRequest(self: *SaltContextManager, ctx: *SaltContext) void {
        if (ctx.rs_slot_idx) |si| {
            if (si < self.n_slots) self.rs_pinned[si] = false;
        }
        if (ctx.is_ephemeral) {
            self.releaseGpuResources(ctx);
            ctx.tokens.clearRetainingCapacity();
            ctx.location = .empty;
        }
    }
};
