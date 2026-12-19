const std = @import("std");
const arena = @import("arena.zig");

pub const MAX_SWITCH_EVENTS: usize = 64;

pub const ContextLocation = enum {
    empty,
    gpu_resident,
    host_evicted,
    disk_evicted,
};

/// One visual token span bound to a content SHA-256 hash (`mm_hash`).
/// Prevents silent KV corruption when two different images of the same resolution
/// produce identical `<|image_pad|>` token IDs, while enabling 100% prefix reuse
/// on multi-turn follow-ups for the same image.
pub const CachedVisionSpan = struct {
    start_pos: u32,
    len: u32,
    mm_hash: u64,
};

/// One model-scoped KV + Recurrent cache entry inside a cross-model SaltSession.
pub const SaltContext = struct {
    salt: []u8,
    model_id: []u8,
    layout_hash: u64 = 0,
    location: ContextLocation = .empty,
    last_access_tick: u64 = 0,
    tokens: std.ArrayList(i32),
    vision_spans: std.ArrayList(CachedVisionSpan),
    mrope_delta: i32 = 0,
    pinned_kb_sha256: [64]u8 = .{'0'} ** 64,
    has_pinned_kb: bool = false,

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
    total_cross_model_switches: u64 = 0,
};

pub const SessionMessage = struct {
    role: []u8,
    content: []u8,
    reasoning_content: ?[]u8 = null,
    model_id: ?[]u8 = null,
    timestamp_ms: i64 = 0,
};

pub const ModelSwitchEvent = struct {
    from_model: []u8,
    to_model: []u8,
    turn_index: u64,
    timestamp_ms: i64,
};

/// Logical cross-model session keyed by `cache_salt` / `prompt_cache_key`.
/// Persists across model swaps, holding model-agnostic transcript + per-model KV/SSM contexts.
pub const SaltSession = struct {
    salt: []u8,
    created_at_ms: i64,
    last_access_ms: i64,
    last_access_tick: u64 = 0,
    last_model: ?[]u8 = null,
    model_switches: u64 = 0,
    total_turns: u64 = 0,
    messages: std.ArrayList(SessionMessage),
    switches: std.ArrayList(ModelSwitchEvent),
    model_ctxs: std.StringHashMap(*SaltContext),
};

/// Global cross-model Salt Context Store shared by ALL loaded & RAM-cached models in a server.
pub const SharedSaltStore = struct {
    allocator: std.mem.Allocator,
    mu: std.Thread.Mutex = .{},
    host_arena: arena.PinnedHostArena,
    sessions: std.StringHashMap(*SaltSession),
    max_contexts: usize,
    spill_dir: []u8,
    disk_used_bytes: usize = 0,
    next_file_seq: u64 = 1,
    tick: u64 = 0,
    stats: SaltStats = .{},
};

pub const DeleteStatus = enum { deleted, not_found, busy };

pub fn initStore(
    allocator: std.mem.Allocator,
    host_ram_bytes: usize,
    max_contexts: usize,
    spill_dir: []const u8,
    use_cuda_pinned: bool,
) !*SharedSaltStore {
    const store = try allocator.create(SharedSaltStore);
    errdefer allocator.destroy(store);

    var host_arena = try arena.init(allocator, host_ram_bytes, use_cuda_pinned);
    errdefer arena.deinit(&host_arena);

    const spill_copy = try allocator.dupe(u8, spill_dir);
    errdefer allocator.free(spill_copy);

    if (spill_copy.len > 0) {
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
    }

    store.* = .{
        .allocator = allocator,
        .host_arena = host_arena,
        .sessions = std.StringHashMap(*SaltSession).init(allocator),
        .max_contexts = @max(1, max_contexts),
        .spill_dir = spill_copy,
    };
    return store;
}

pub fn deinitStore(store: *SharedSaltStore) void {
    var it = store.sessions.valueIterator();
    while (it.next()) |sp| {
        freeSessionLocked(store, sp.*);
    }
    store.sessions.deinit();
    arena.deinit(&store.host_arena);
    store.allocator.free(store.spill_dir);
    store.allocator.destroy(store);
}

pub fn deleteContextDiskFileLocked(store: *SharedSaltStore, ctx: *SaltContext) void {
    if (ctx.disk_path) |p| {
        std.fs.cwd().deleteFile(p) catch {};
        store.allocator.free(p);
        ctx.disk_path = null;
    }
    store.disk_used_bytes -|= ctx.disk_bytes;
    ctx.disk_bytes = 0;
    ctx.disk_host_size = 0;
    ctx.disk_ckpt_size = 0;
}

pub fn freeMessage(allocator: std.mem.Allocator, msg: SessionMessage) void {
    allocator.free(msg.role);
    allocator.free(msg.content);
    if (msg.reasoning_content) |rc| allocator.free(rc);
    if (msg.model_id) |m| allocator.free(m);
}

fn freeSwitchEvent(allocator: std.mem.Allocator, ev: ModelSwitchEvent) void {
    allocator.free(ev.from_model);
    allocator.free(ev.to_model);
}

pub fn freeContextLocked(store: *SharedSaltStore, ctx: *SaltContext) void {
    if (ctx.host_span.size > 0) {
        arena.free(&store.host_arena, ctx.host_span);
        ctx.host_span = .{ .offset = 0, .size = 0 };
    }
    if (ctx.ckpt_span.size > 0) {
        arena.free(&store.host_arena, ctx.ckpt_span);
        ctx.ckpt_span = .{ .offset = 0, .size = 0 };
    }
    deleteContextDiskFileLocked(store, ctx);
    ctx.tokens.deinit();
    ctx.vision_spans.deinit();
    ctx.main_pages.deinit();
    ctx.mtp_pages.deinit();
    store.allocator.free(ctx.salt);
    store.allocator.free(ctx.model_id);
    store.allocator.destroy(ctx);
}

pub fn freeSessionLocked(store: *SharedSaltStore, sess: *SaltSession) void {
    var cit = sess.model_ctxs.valueIterator();
    while (cit.next()) |cp| {
        freeContextLocked(store, cp.*);
    }
    sess.model_ctxs.deinit();
    for (sess.messages.items) |m| freeMessage(store.allocator, m);
    sess.messages.deinit();
    for (sess.switches.items) |ev| freeSwitchEvent(store.allocator, ev);
    sess.switches.deinit();
    if (sess.last_model) |lm| store.allocator.free(lm);
    store.allocator.free(sess.salt);
    store.allocator.destroy(sess);
}

pub fn sessionHasGpuResident(sess: *const SaltSession) bool {
    var cit = sess.model_ctxs.valueIterator();
    while (cit.next()) |cp| {
        if (cp.*.location == .gpu_resident) return true;
    }
    return false;
}

pub fn purgeOldestIdleSessionLocked(store: *SharedSaltStore) bool {
    var oldest: ?*SaltSession = null;
    var oldest_tick: u64 = std.math.maxInt(u64);
    var it = store.sessions.valueIterator();
    while (it.next()) |sp| {
        const s = sp.*;
        if (sessionHasGpuResident(s)) continue;
        if (s.last_access_tick < oldest_tick) {
            oldest_tick = s.last_access_tick;
            oldest = s;
        }
    }
    const victim = oldest orelse return false;
    _ = store.sessions.remove(victim.salt);
    freeSessionLocked(store, victim);
    store.stats.total_context_lru_purges += 1;
    return true;
}

pub fn getOrCreateSessionLocked(store: *SharedSaltStore, salt: []const u8) !*SaltSession {
    if (store.sessions.get(salt)) |existing| {
        return existing;
    }
    while (store.sessions.count() >= store.max_contexts) {
        if (!purgeOldestIdleSessionLocked(store)) break;
    }
    const now = std.time.milliTimestamp();
    const sess = try store.allocator.create(SaltSession);
    errdefer store.allocator.destroy(sess);
    const key_copy = try store.allocator.dupe(u8, salt);
    errdefer store.allocator.free(key_copy);

    sess.* = .{
        .salt = key_copy,
        .created_at_ms = now,
        .last_access_ms = now,
        .last_access_tick = store.tick,
        .messages = std.ArrayList(SessionMessage).init(store.allocator),
        .switches = std.ArrayList(ModelSwitchEvent).init(store.allocator),
        .model_ctxs = std.StringHashMap(*SaltContext).init(store.allocator),
    };
    try store.sessions.put(key_copy, sess);
    return sess;
}

pub fn touchSessionModelLocked(store: *SharedSaltStore, sess: *SaltSession, model_id: []const u8) !bool {
    const now = std.time.milliTimestamp();
    sess.last_access_ms = now;
    sess.last_access_tick = store.tick;
    if (model_id.len == 0) return false;

    if (sess.last_model) |prev| {
        if (std.mem.eql(u8, prev, model_id)) return false;
        const from_copy = try store.allocator.dupe(u8, prev);
        errdefer store.allocator.free(from_copy);
        const to_copy = try store.allocator.dupe(u8, model_id);
        errdefer store.allocator.free(to_copy);
        const next_lm = try store.allocator.dupe(u8, model_id);

        if (sess.switches.items.len >= MAX_SWITCH_EVENTS) {
            const dropped = sess.switches.orderedRemove(0);
            freeSwitchEvent(store.allocator, dropped);
        }
        try sess.switches.append(.{
            .from_model = from_copy,
            .to_model = to_copy,
            .turn_index = sess.total_turns,
            .timestamp_ms = now,
        });
        store.allocator.free(prev);
        sess.last_model = next_lm;
        sess.model_switches += 1;
        store.stats.total_cross_model_switches += 1;
        return true;
    } else {
        sess.last_model = try store.allocator.dupe(u8, model_id);
        return false;
    }
}

pub fn getOrCreateModelContextLocked(
    store: *SharedSaltStore,
    sess: *SaltSession,
    model_id: []const u8,
) !*SaltContext {
    if (sess.model_ctxs.get(model_id)) |existing| {
        return existing;
    }
    const ctx = try store.allocator.create(SaltContext);
    errdefer store.allocator.destroy(ctx);
    const salt_copy = try store.allocator.dupe(u8, sess.salt);
    errdefer store.allocator.free(salt_copy);
    const model_copy = try store.allocator.dupe(u8, model_id);
    errdefer store.allocator.free(model_copy);

    ctx.* = .{
        .salt = salt_copy,
        .model_id = model_copy,
        .tokens = std.ArrayList(i32).init(store.allocator),
        .vision_spans = std.ArrayList(CachedVisionSpan).init(store.allocator),
        .main_pages = std.ArrayList(i32).init(store.allocator),
        .mtp_pages = std.ArrayList(i32).init(store.allocator),
    };
    try sess.model_ctxs.put(model_copy, ctx);
    return ctx;
}

pub fn getSessionLastModel(store: *SharedSaltStore, salt_opt: ?[]const u8, out_buf: []u8) ?[]const u8 {
    const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
    if (salt.len == 0) return null;
    store.mu.lock();
    defer store.mu.unlock();
    const sess = store.sessions.get(salt) orelse return null;
    const lm = sess.last_model orelse return null;
    if (lm.len > out_buf.len) return null;
    @memcpy(out_buf[0..lm.len], lm);
    return out_buf[0..lm.len];
}

pub fn deleteSession(store: *SharedSaltStore, salt: []const u8) DeleteStatus {
    store.mu.lock();
    defer store.mu.unlock();
    const sess = store.sessions.get(salt) orelse return .not_found;
    if (sessionHasGpuResident(sess)) return .busy;
    _ = store.sessions.remove(sess.salt);
    freeSessionLocked(store, sess);
    return .deleted;
}

pub fn countModelContextsLocked(store: *const SharedSaltStore) usize {
    var tot: usize = 0;
    var it = store.sessions.valueIterator();
    while (it.next()) |sp| {
        tot += sp.*.model_ctxs.count();
    }
    return tot;
}

/// Pure predicate verifying that all vision spans overlapping `[0 .. prefix_len)`
/// match identically in `(start_pos, len, mm_hash)` between cached and incoming requests.
/// Fast-path O(1) for pure-text requests (`cached.len == 0 and incoming.len == 0`).
pub fn visionSpansMatchPrefix(
    cached: []const CachedVisionSpan,
    incoming: []const CachedVisionSpan,
    prefix_len: usize,
) bool {
    if (cached.len == 0 and incoming.len == 0) return true;
    var ci: usize = 0;
    var ii: usize = 0;
    while (ci < cached.len or ii < incoming.len) {
        const c_in = (ci < cached.len) and (@as(usize, cached[ci].start_pos) < prefix_len);
        const i_in = (ii < incoming.len) and (@as(usize, incoming[ii].start_pos) < prefix_len);
        if (!c_in and !i_in) return true;
        if (c_in != i_in) return false;
        const cs = cached[ci];
        const is = incoming[ii];
        if (cs.start_pos != is.start_pos or cs.len != is.len or cs.mm_hash != is.mm_hash) return false;
        // Reject partial overlap cut across the middle of an image span
        if (@as(usize, cs.start_pos) + @as(usize, cs.len) > prefix_len) return false;
        ci += 1;
        ii += 1;
    }
    return true;
}

/// Drop any vision spans starting at or after `max_len` (used on checkpoint rollback).
pub fn trimVisionSpans(spans: *std.ArrayList(CachedVisionSpan), max_len: usize) void {
    var keep: usize = 0;
    for (spans.items) |sp| {
        if (@as(usize, sp.start_pos) + @as(usize, sp.len) <= max_len) {
            spans.items[keep] = sp;
            keep += 1;
        }
    }
    spans.shrinkRetainingCapacity(keep);
}

/// Record the prompt's multimodal vision spans and M-RoPE decode delta on a SaltContext.
pub fn setContextVisionMeta(
    ctx: *SaltContext,
    spans: []const CachedVisionSpan,
    mrope_delta: i32,
) !void {
    ctx.vision_spans.clearRetainingCapacity();
    if (spans.len > 0) {
        try ctx.vision_spans.appendSlice(spans);
    }
    ctx.mrope_delta = mrope_delta;
}
