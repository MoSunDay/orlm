const std = @import("std");
const cuda = @import("cuda_ffi.zig");
const kv_pool = @import("kv_pool.zig");
const gguf = @import("gguf.zig");

/// Pinned Host RAM Coalescing Slab Arena (inspired by MoSunDay's server_kv_arena + SGLang HiCache).
/// Allocates a single large pinned host memory pool via `cudaHostAlloc` so GPU <-> System Memory
/// eviction/restore runs at full PCIe DMA speed with ZERO fragmentation!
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

/// One isolated OpenCoder `cache_salt` Session Context.
/// Holds its own token history, FP8 KV page table, MTP KV page table, and
/// 48-layer Gated DeltaNet recurrent+conv state across a 3-tier hierarchy:
///   Tier 0: GPU VRAM (`gpu_resident`) — strictly 1 active session at a time
///   Tier 1: Pinned Host System Memory (`host_evicted`)
///   Tier 2: NVMe/SSD Disk Spill (`disk_evicted`) — automatic spillover when Host RAM fills up!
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
    host_has_mtp: bool = false,

    // Hybrid DeltaNet multi-turn checkpoint (saved at last <|im_end|> boundary in Pinned Host RAM!)
    ckpt_span: PinnedHostArena.Span = .{ .offset = 0, .size = 0 },
    ckpt_token_len: usize = 0,

    // Disk-spilled state (valid when location == .disk_evicted)
    disk_path: ?[]u8 = null,
    disk_bytes: usize = 0,
    disk_host_size: usize = 0, // [rs | main_kv | mtp_kv] at file offset 0
    disk_ckpt_size: usize = 0, // [ckpt_rs] at file offset disk_host_size

    last_h_valid: bool = false,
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

/// 3-Tier OpenCoder `cache_salt` Single-Stream Session Manager:
///   GPU VRAM (1 active session) -> Pinned Host RAM -> NVMe/SSD Disk Spill
/// Enforces a hard per-node cap of `max_contexts` (default: 10) active salted sessions!
pub const SaltContextManager = struct {
    allocator: std.mem.Allocator,
    cuda_ctx: *cuda.CudaCtx,
    main_kv: *kv_pool.PagedKvPool,
    mtp_kv: ?*kv_pool.PagedKvPool,
    rs_slots: []kv_pool.RecurrentSlot,
    rs_in_use: []bool,
    host_arena: PinnedHostArena,
    contexts: std.StringHashMap(*SaltContext),
    max_contexts: usize,
    spill_dir: []u8,
    disk_used_bytes: usize = 0,
    next_file_seq: u64 = 1,
    tick: u64 = 0,
    stats: SaltStats = .{},

    // Ephemeral scratch context for unsalted single requests
    ephemeral: *SaltContext,

    pub fn init(
        allocator: std.mem.Allocator,
        cuda_ctx: *cuda.CudaCtx,
        main_kv: *kv_pool.PagedKvPool,
        mtp_kv: ?*kv_pool.PagedKvPool,
        rs_slots: []kv_pool.RecurrentSlot,
        host_ram_bytes: usize,
        max_contexts: usize,
        spill_dir: []const u8,
    ) !SaltContextManager {
        const rs_in_use = try allocator.alloc(bool, rs_slots.len);
        @memset(rs_in_use, false);
        errdefer allocator.free(rs_in_use);

        var host_arena = try PinnedHostArena.init(allocator, host_ram_bytes, true);
        errdefer host_arena.deinit();

        const spill_copy = try allocator.dupe(u8, spill_dir);
        errdefer allocator.free(spill_copy);

        // Create spill directory and clean up any stale .orlmctx files from previous runs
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

        const eph = try allocator.create(SaltContext);
        eph.* = .{
            .salt = try allocator.dupe(u8, ""),
            .tokens = std.ArrayList(i32).init(allocator),
            .main_pages = std.ArrayList(i32).init(allocator),
            .mtp_pages = std.ArrayList(i32).init(allocator),
        };

        return SaltContextManager{
            .allocator = allocator,
            .cuda_ctx = cuda_ctx,
            .main_kv = main_kv,
            .mtp_kv = mtp_kv,
            .rs_slots = rs_slots,
            .rs_in_use = rs_in_use,
            .host_arena = host_arena,
            .contexts = std.StringHashMap(*SaltContext).init(allocator),
            .max_contexts = @max(1, max_contexts),
            .spill_dir = spill_copy,
            .ephemeral = eph,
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

        self.ephemeral.tokens.deinit();
        self.ephemeral.main_pages.deinit();
        self.ephemeral.mtp_pages.deinit();
        self.allocator.free(self.ephemeral.salt);
        self.allocator.destroy(self.ephemeral);

        self.host_arena.deinit();
        self.allocator.free(self.spill_dir);
        self.allocator.free(self.rs_in_use);
    }

    fn allocRsSlot(self: *SaltContextManager) !usize {
        for (self.rs_in_use, 0..) |used, i| {
            if (!used) {
                self.rs_in_use[i] = true;
                return i;
            }
        }
        return error.NoFreeRecurrentSlot;
    }

    fn freeRsSlot(self: *SaltContextManager, idx: usize) void {
        self.rs_in_use[idx] = false;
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

    /// Demote the oldest `host_evicted` context from Pinned Host RAM -> Disk (`spill_dir`)!
    /// Frees BOTH its `host_span` and `ckpt_span` from Host RAM while keeping the session warm on Disk!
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

        // Free Host RAM immediately!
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

    /// Stream a GPU-resident context directly to Disk when the single context is larger than
    /// total Pinned Host RAM capacity (uses a small pinned bounce buffer inside `host_arena`).
    fn evictGpuDirectToDisk(self: *SaltContextManager, ctx: *SaltContext) !void {
        const slot_idx = ctx.rs_slot_idx orelse return;
        const slot = &self.rs_slots[slot_idx];
        const t0 = std.time.microTimestamp();

        const n_pages = ctx.main_pages.items.len;
        const main_bytes = n_pages * self.main_kv.page_bytes;
        const mtp_bytes = if (self.mtp_kv) |mkv| (ctx.mtp_pages.items.len * mkv.page_bytes) else 0;
        const live_bytes = slot.total_bytes + main_bytes + mtp_bytes;

        // Allocate a bounce buffer (at least 64 MiB or half arena)
        const bounce_want = @min(self.host_arena.capacity, @max(slot.total_bytes, 64 * 1024 * 1024));
        var bounce_span = self.host_arena.alloc(bounce_want);
        while (bounce_span == null) {
            if (!(try self.spillOldestHostContextToDisk(ctx))) break;
            bounce_span = self.host_arena.alloc(bounce_want);
        }
        if (bounce_span == null) {
            // Even smaller bounce: 16 MiB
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

        try cuda.dmaWaitCompute(self.cuda_ctx);

        // 1. Stream RS slot in bounce-sized chunks
        var off: usize = 0;
        while (off < slot.total_bytes) {
            const c = @min(bcap, slot.total_bytes - off);
            try cuda.dmaD2HAsync(self.cuda_ctx, bptr, slot.dev_base + off, c);
            try cuda.dmaSync(self.cuda_ctx);
            try writeAllFile(file, bptr[0..c]);
            off += c;
        }

        // 2. Stream main KV pages
        try self.streamPagesD2Disk(self.main_kv, ctx.main_pages.items, bptr, bcap, file);

        // 3. Stream MTP KV pages
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > 0) {
                try self.streamPagesD2Disk(mkv, ctx.mtp_pages.items, bptr, bcap, file);
            }
        }

        // 4. Append ckpt_span if present in Host RAM and free it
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
        ctx.host_has_mtp = (mtp_bytes > 0);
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

    fn streamPagesD2Disk(self: *SaltContextManager, pool: *const kv_pool.PagedKvPool, pages: []const i32, bptr: [*]u8, bcap: usize, file: std.fs.File) !void {
        const max_pages_batch = @max(1, bcap / pool.page_bytes);
        var i: usize = 0;
        while (i < pages.len) {
            const batch_end = @min(pages.len, i + max_pages_batch);
            const slice = pages[i..batch_end];
            try self.copyPagesD2HCoalesced(pool, slice, bptr);
            try cuda.dmaSync(self.cuda_ctx);
            try writeAllFile(file, bptr[0 .. slice.len * pool.page_bytes]);
            i = batch_end;
        }
    }

    fn streamPagesDisk2Gpu(self: *SaltContextManager, pool: *const kv_pool.PagedKvPool, pages: []const i32, bptr: [*]u8, bcap: usize, file: std.fs.File, start_file_off: u64) !void {
        const max_pages_batch = @max(1, bcap / pool.page_bytes);
        var i: usize = 0;
        var foff = start_file_off;
        while (i < pages.len) {
            const batch_end = @min(pages.len, i + max_pages_batch);
            const slice = pages[i..batch_end];
            const bytes = slice.len * pool.page_bytes;
            try preadAllFile(file, bptr[0..bytes], foff);
            try self.copyPagesH2DCoalesced(pool, slice, bptr);
            try cuda.dmaSync(self.cuda_ctx);
            foff += bytes;
            i = batch_end;
        }
    }

    /// Evict a GPU-resident salted context to Pinned System Memory (spilling oldest Host-RAM
    /// contexts to Disk automatically if Host RAM is full!).
    pub fn evictToHost(self: *SaltContextManager, ctx: *SaltContext) !void {
        if (ctx.location != .gpu_resident) return;
        const slot_idx = ctx.rs_slot_idx orelse return;
        const slot = &self.rs_slots[slot_idx];

        const t0 = std.time.microTimestamp();

        // Trim unused trailing pages beyond actual ctx.tokens length before evicting!
        const used_pages = (ctx.tokens.items.len + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
        if (ctx.main_pages.items.len > used_pages) {
            self.main_kv.freePages(ctx.main_pages.items[used_pages..]);
            ctx.main_pages.shrinkRetainingCapacity(used_pages);
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > used_pages) {
                mkv.freePages(ctx.mtp_pages.items[used_pages..]);
                ctx.mtp_pages.shrinkRetainingCapacity(used_pages);
            }
        }

        const n_pages = ctx.main_pages.items.len;
        const main_bytes = n_pages * self.main_kv.page_bytes;
        const mtp_bytes = if (self.mtp_kv) |mkv| (ctx.mtp_pages.items.len * mkv.page_bytes) else 0;
        const total_bytes = slot.total_bytes + main_bytes + mtp_bytes;

        // Allocate space in pinned host RAM arena (spilling oldest Host-RAM sessions to Disk if full!)
        var span = self.host_arena.alloc(total_bytes);
        while (span == null) {
            if (!(try self.spillOldestHostContextToDisk(ctx))) {
                // Host RAM cannot fit this single context -> stream directly GPU -> Disk!
                try self.evictGpuDirectToDisk(ctx);
                return;
            }
            span = self.host_arena.alloc(total_bytes);
        }

        const host_ptr = self.host_arena.slicePtr(span.?);

        try cuda.dmaWaitCompute(self.cuda_ctx);

        // 1. Async D2H copy of entire 48-layer DeltaNet RS + Conv + h_nextn
        try cuda.dmaD2HAsync(self.cuda_ctx, host_ptr, slot.dev_base, slot.total_bytes);

        // 2. Async D2H copy of main FP8 KV pages (coalesced!)
        var dst_off: usize = slot.total_bytes;
        try self.copyPagesD2HCoalesced(self.main_kv, ctx.main_pages.items, host_ptr + dst_off);
        dst_off += main_bytes;

        // 3. Async D2H copy of MTP FP8 KV pages
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > 0) {
                try self.copyPagesD2HCoalesced(mkv, ctx.mtp_pages.items, host_ptr + dst_off);
            }
        }

        try cuda.dmaSync(self.cuda_ctx);

        // Release GPU VRAM resources immediately!
        self.releaseGpuResources(ctx);

        ctx.host_span = span.?;
        ctx.host_live_bytes = total_bytes;
        ctx.host_num_pages = n_pages;
        ctx.host_has_mtp = (mtp_bytes > 0);
        ctx.location = .host_evicted;
        ctx.evict_count += 1;

        const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
        self.stats.total_evictions += 1;
        self.stats.total_evict_bytes += total_bytes;
        self.stats.total_evict_us += dt_us;
    }

    /// Save a DeltaNet recurrent+conv state checkpoint at `token_len` (last <|im_end|> boundary)
    /// into Pinned Host RAM (spilling oldest Host-RAM session to Disk if Host RAM is full!).
    pub fn saveRecurrentCheckpoint(self: *SaltContextManager, ctx: *SaltContext, token_len: usize) !void {
        if (ctx == self.ephemeral or ctx.location != .gpu_resident) return;
        const slot_idx = ctx.rs_slot_idx orelse return;
        const slot = &self.rs_slots[slot_idx];

        if (ctx.ckpt_span.size > 0) {
            self.host_arena.free(ctx.ckpt_span);
            ctx.ckpt_span = .{ .offset = 0, .size = 0 };
            ctx.ckpt_token_len = 0;
        }

        var span = self.host_arena.alloc(slot.total_bytes);
        while (span == null) {
            if (!(try self.spillOldestHostContextToDisk(ctx))) return;
            span = self.host_arena.alloc(slot.total_bytes);
        }

        const host_ptr = self.host_arena.slicePtr(span.?);
        try cuda.dmaWaitCompute(self.cuda_ctx);
        try cuda.dmaD2HAsync(self.cuda_ctx, host_ptr, slot.dev_base, slot.total_bytes);
        try cuda.computeWaitDma(self.cuda_ctx);

        ctx.ckpt_span = span.?;
        ctx.ckpt_token_len = token_len;
    }

    /// Restore a host-evicted salted context back to GPU VRAM via async DMA!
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
            try self.rs_slots[slot_idx].resetZero(self.cuda_ctx);
            ctx.rs_slot_idx = slot_idx;
            ctx.location = .gpu_resident;
            return;
        }

        const t0 = std.time.microTimestamp();
        const restore_tokens = if (exact_match) ctx.tokens.items.len else ctx.ckpt_token_len;
        const n_pages = @min(ctx.host_num_pages, (restore_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE);

        if (self.main_kv.freeCount() < n_pages) {
            return error.OutOfKvPages;
        }
        const slot_idx = try self.allocRsSlot();
        errdefer self.freeRsSlot(slot_idx);
        const slot = &self.rs_slots[slot_idx];

        ctx.main_pages.clearRetainingCapacity();
        try ctx.main_pages.ensureTotalCapacity(n_pages);
        for (0..n_pages) |_| {
            try ctx.main_pages.append(try self.main_kv.allocPage());
        }
        std.mem.sort(i32, ctx.main_pages.items, {}, std.sort.asc(i32));

        ctx.mtp_pages.clearRetainingCapacity();
        if (self.mtp_kv) |mkv| {
            if (ctx.host_has_mtp) {
                try ctx.mtp_pages.ensureTotalCapacity(n_pages);
                for (0..n_pages) |_| {
                    try ctx.mtp_pages.append(try mkv.allocPage());
                }
                std.mem.sort(i32, ctx.mtp_pages.items, {}, std.sort.asc(i32));
            }
        }

        const host_ptr = self.host_arena.slicePtr(ctx.host_span);
        const rs_src = if (exact_match) host_ptr else self.host_arena.slicePtr(ctx.ckpt_span);
        try cuda.dmaH2DAsync(self.cuda_ctx, slot.dev_base, rs_src, slot.total_bytes);

        const main_src_off: usize = slot.total_bytes;
        try self.copyPagesH2DCoalesced(self.main_kv, ctx.main_pages.items, host_ptr + main_src_off);

        if (self.mtp_kv) |mkv| {
            if (ctx.host_has_mtp and ctx.mtp_pages.items.len > 0) {
                const mtp_src_off = slot.total_bytes + ctx.host_num_pages * self.main_kv.page_bytes;
                try self.copyPagesH2DCoalesced(mkv, ctx.mtp_pages.items, host_ptr + mtp_src_off);
            }
        }

        try cuda.dmaSync(self.cuda_ctx);

        const total_bytes = slot.total_bytes + n_pages * self.main_kv.page_bytes +
            (if (self.mtp_kv) |mkv| (if (ctx.host_has_mtp) n_pages * mkv.page_bytes else 0) else 0);
        self.host_arena.free(ctx.host_span);
        ctx.host_span = .{ .offset = 0, .size = 0 };
        ctx.host_live_bytes = 0;
        if (ckpt_match) {
            ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        }
        ctx.rs_slot_idx = slot_idx;
        ctx.location = .gpu_resident;
        ctx.restore_count += 1;

        const dt_us: u64 = @intCast(@max(0, std.time.microTimestamp() - t0));
        self.stats.total_restores += 1;
        self.stats.total_restore_bytes += total_bytes;
        self.stats.total_restore_us += dt_us;
    }

    /// Restore a disk-spilled salted context from NVMe/SSD directly back into GPU VRAM!
    /// Uses a pinned bounce buffer in `host_arena` so even a 128K context restores cleanly
    /// regardless of current Host RAM occupancy, and skips disk I/O completely on diverged prompts!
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
            try self.rs_slots[slot_idx].resetZero(self.cuda_ctx);
            ctx.rs_slot_idx = slot_idx;
            ctx.location = .gpu_resident;
            return;
        }

        const t0 = std.time.microTimestamp();
        const restore_tokens = if (exact_match) ctx.tokens.items.len else ctx.ckpt_token_len;
        const n_pages = @min(ctx.host_num_pages, (restore_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE);

        if (self.main_kv.freeCount() < n_pages) {
            return error.OutOfKvPages;
        }
        const slot_idx = try self.allocRsSlot();
        errdefer self.freeRsSlot(slot_idx);
        const slot = &self.rs_slots[slot_idx];

        const path = ctx.disk_path orelse return error.MissingSpillFile;
        var file = try std.fs.cwd().openFile(path, .{});
        defer file.close();

        // Allocate a pinned staging buffer (64 MiB or up to RS size; spill oldest host ctx if needed!)
        const bounce_want = @min(self.host_arena.capacity, @max(slot.total_bytes, 64 * 1024 * 1024));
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
            try ctx.main_pages.append(try self.main_kv.allocPage());
        }
        std.mem.sort(i32, ctx.main_pages.items, {}, std.sort.asc(i32));

        ctx.mtp_pages.clearRetainingCapacity();
        if (self.mtp_kv) |mkv| {
            if (ctx.host_has_mtp) {
                try ctx.mtp_pages.ensureTotalCapacity(n_pages);
                for (0..n_pages) |_| {
                    try ctx.mtp_pages.append(try mkv.allocPage());
                }
                std.mem.sort(i32, ctx.mtp_pages.items, {}, std.sort.asc(i32));
            }
        }

        // 1. Stream DeltaNet RS + Conv + h_nextn from Disk -> GPU (live OR checkpoint!)
        const rs_file_off: u64 = if (exact_match) 0 else @intCast(ctx.disk_host_size);
        var roff: usize = 0;
        while (roff < slot.total_bytes) {
            const c = @min(bcap, slot.total_bytes - roff);
            try preadAllFile(file, bptr[0..c], rs_file_off + roff);
            try cuda.dmaH2DAsync(self.cuda_ctx, slot.dev_base + roff, bptr, c);
            try cuda.dmaSync(self.cuda_ctx);
            roff += c;
        }

        // 2. Stream Main FP8 KV pages [0..n_pages) from Disk -> GPU
        const main_file_off: u64 = @intCast(slot.total_bytes);
        try self.streamPagesDisk2Gpu(self.main_kv, ctx.main_pages.items, bptr, bcap, file, main_file_off);

        // 3. Stream MTP FP8 KV pages [0..n_pages) from Disk -> GPU
        if (self.mtp_kv) |mkv| {
            if (ctx.host_has_mtp and ctx.mtp_pages.items.len > 0) {
                const mtp_file_off: u64 = @intCast(slot.total_bytes + ctx.host_num_pages * self.main_kv.page_bytes);
                try self.streamPagesDisk2Gpu(mkv, ctx.mtp_pages.items, bptr, bcap, file, mtp_file_off);
            }
        }

        const total_bytes = slot.total_bytes + n_pages * self.main_kv.page_bytes +
            (if (self.mtp_kv) |mkv| (if (ctx.host_has_mtp) n_pages * mkv.page_bytes else 0) else 0);

        if (ckpt_match) {
            ctx.tokens.shrinkRetainingCapacity(ctx.ckpt_token_len);
        }
        self.deleteDiskFile(ctx);
        ctx.ckpt_token_len = 0; // Fresh checkpoint will be saved on the current turn's prefill!
        ctx.rs_slot_idx = slot_idx;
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

    fn copyPagesD2HCoalesced(self: *SaltContextManager, pool: *const kv_pool.PagedKvPool, pages: []const i32, host_dst: [*]u8) !void {
        var i: usize = 0;
        var off: usize = 0;
        while (i < pages.len) {
            var run: usize = 1;
            while (i + run < pages.len and pages[i + run] == pages[i + run - 1] + 1) {
                run += 1;
            }
            const bytes = run * pool.page_bytes;
            try cuda.dmaD2HAsync(self.cuda_ctx, host_dst + off, pool.pageDevPtr(pages[i]), bytes);
            off += bytes;
            i += run;
        }
    }

    fn copyPagesH2DCoalesced(self: *SaltContextManager, pool: *const kv_pool.PagedKvPool, pages: []const i32, host_src: [*]u8) !void {
        var i: usize = 0;
        var off: usize = 0;
        while (i < pages.len) {
            var run: usize = 1;
            while (i + run < pages.len and pages[i + run] == pages[i + run - 1] + 1) {
                run += 1;
            }
            const bytes = run * pool.page_bytes;
            try cuda.dmaH2DAsync(self.cuda_ctx, pool.pageDevPtr(pages[i]), host_src + off, bytes);
            off += bytes;
            i += run;
        }
    }

    pub fn releaseGpuResources(self: *SaltContextManager, ctx: *SaltContext) void {
        if (ctx.main_pages.items.len > 0) {
            self.main_kv.freePages(ctx.main_pages.items);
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

    /// Purge the LRU idle salted context completely when `contexts.count() >= max_contexts`!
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

    /// Acquire the active GPU-resident context for an incoming single-stream request!
    /// - Strictly 1 session active on GPU at a time (`salt` identifies the session).
    /// - Evicts ANY other GPU-resident session -> Pinned Host RAM (and spills Host RAM -> Disk if full!).
    /// - Enforces per-node cap of `max_contexts` (default 10) via LRU purge.
    /// - Restores target `salt` from Host RAM or Disk if previously evicted!
    pub fn acquireForRequest(self: *SaltContextManager, salt_opt: ?[]const u8, prompt_tokens: []const i32) !*SaltContext {
        self.tick += 1;
        const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";

        // 1. Evict ALL OTHER currently GPU-resident salted sessions -> Host RAM (or Disk if Host RAM full!)
        var it = self.contexts.valueIterator();
        while (it.next()) |cp| {
            const c = cp.*;
            if (c.location == .gpu_resident) {
                if (salt.len == 0 or !std.mem.eql(u8, c.salt, salt)) {
                    try self.evictToHost(c);
                }
            }
        }

        // Release ephemeral GPU state if present
        if (self.ephemeral.location == .gpu_resident) {
            self.releaseGpuResources(self.ephemeral);
            self.ephemeral.tokens.clearRetainingCapacity();
            self.ephemeral.location = .empty;
        }

        // 2. Unsalted request -> isolated ephemeral session (freed immediately after request finishes)
        if (salt.len == 0) {
            const slot_idx = try self.allocRsSlot();
            errdefer self.freeRsSlot(slot_idx);
            try self.rs_slots[slot_idx].resetZero(self.cuda_ctx);
            self.ephemeral.rs_slot_idx = slot_idx;
            self.ephemeral.location = .gpu_resident;
            self.ephemeral.last_access_tick = self.tick;
            self.ephemeral.tokens.clearRetainingCapacity();
            return self.ephemeral;
        }

        // 3. Salted session -> lookup or create (enforcing `max_contexts` cap!)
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
            .gpu_resident => {},
            .host_evicted => {
                try self.restoreToGpu(ctx, prompt_tokens);
            },
            .disk_evicted => {
                try self.restoreFromDisk(ctx, prompt_tokens);
            },
            .empty => {
                const slot_idx = try self.allocRsSlot();
                errdefer self.freeRsSlot(slot_idx);
                try self.rs_slots[slot_idx].resetZero(self.cuda_ctx);
                ctx.rs_slot_idx = slot_idx;
                ctx.location = .gpu_resident;
            },
        }
        return ctx;
    }

    pub fn ensurePagesForTokens(self: *SaltContextManager, ctx: *SaltContext, total_tokens: usize) !void {
        const needed = (total_tokens + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
        while (ctx.main_pages.items.len < needed) {
            try ctx.main_pages.append(try self.main_kv.allocPage());
        }
        if (self.mtp_kv) |mkv| {
            while (ctx.mtp_pages.items.len < needed) {
                try ctx.mtp_pages.append(try mkv.allocPage());
            }
        }
    }

    pub fn resetContext(self: *SaltContextManager, ctx: *SaltContext) !void {
        if (ctx.main_pages.items.len > 0) {
            self.main_kv.freePages(ctx.main_pages.items);
            ctx.main_pages.clearRetainingCapacity();
        }
        if (self.mtp_kv) |mkv| {
            if (ctx.mtp_pages.items.len > 0) {
                mkv.freePages(ctx.mtp_pages.items);
                ctx.mtp_pages.clearRetainingCapacity();
            }
        }
        if (ctx.rs_slot_idx) |idx| {
            try self.rs_slots[idx].resetZero(self.cuda_ctx);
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
            if (ctx.rs_slot_idx) |slot_idx| {
                const slot = &self.rs_slots[slot_idx];
                const ckpt_ptr = self.host_arena.slicePtr(ctx.ckpt_span);
                try cuda.dmaWaitCompute(self.cuda_ctx);
                try cuda.dmaH2DAsync(self.cuda_ctx, slot.dev_base, ckpt_ptr, slot.total_bytes);
                try cuda.computeWaitDma(self.cuda_ctx);
            }
            const keep_pages = (ctx.ckpt_token_len + cuda.KV_BLOCK_SIZE - 1) / cuda.KV_BLOCK_SIZE;
            if (ctx.main_pages.items.len > keep_pages) {
                self.main_kv.freePages(ctx.main_pages.items[keep_pages..]);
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
        if (ctx == self.ephemeral) {
            self.releaseGpuResources(ctx);
            ctx.tokens.clearRetainingCapacity();
            ctx.location = .empty;
        }
    }
};
