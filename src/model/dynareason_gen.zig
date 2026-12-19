const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const dkw = @import("dynareason_dkw.zig");
const slab = @import("dynareason_slab.zig");

pub const MAX_GEN_HISTORY = slab.MAX_GEN_HISTORY;
pub const DEFAULT_ARCH_VERSION = slab.DEFAULT_ARCH_VERSION;
pub const SessionKbPolicy = slab.SessionKbPolicy;
pub const GenDims = slab.GenDims;
pub const SharedGpuShard = slab.SharedGpuShard;
pub const ExpertGeneration = slab.ExpertGeneration;
pub const ValidationReport = slab.ValidationReport;
pub const ReloadReport = slab.ReloadReport;
pub const RollbackReport = slab.RollbackReport;
pub const acquireSharedShard = slab.acquireSharedShard;
pub const releaseSharedShard = slab.releaseSharedShard;
pub const acquireGen = slab.acquireGen;
pub const releaseGen = slab.releaseGen;
pub const inflightCount = slab.inflightCount;

pub const GenerationManager = struct {
    allocator: std.mem.Allocator,
    device_id: i32,
    ctx: ?*cuda.CudaCtx,
    dims: GenDims,
    expected_core_sha: ?[64]u8 = null,
    admin_mu: std.Thread.Mutex = .{},
    pin_mu: std.Thread.Mutex = .{},
    active_gen: ?*ExpertGeneration = null,
    ring: [MAX_GEN_HISTORY]?*ExpertGeneration = .{null} ** MAX_GEN_HISTORY,
    ring_len: usize = 0,
    next_gen_id: u64 = 1,
    session_policy: SessionKbPolicy = .sticky,
    watch_dir: ?[]u8 = null,
    last_dkw_path: ?[]u8 = null,
    reload_ok_total: u64 = 0,
    reload_fail_total: u64 = 0,
    rollback_total: u64 = 0,
    sighup_reloads_total: u64 = 0,
    last_dma_ms: f64 = 0.0,
    last_switch_ms: f64 = 0.0,
    last_cow_reuse_ratio: f64 = 0.0,
};

pub fn initManager(allocator: std.mem.Allocator, ctx_opt: ?*cuda.CudaCtx, device_id: i32, dims: GenDims) !*GenerationManager {
    const mgr = try allocator.create(GenerationManager);
    errdefer allocator.destroy(mgr);
    mgr.* = .{ .allocator = allocator, .device_id = device_id, .ctx = ctx_opt, .dims = dims };
    const empty_g = try slab.createGeneration(
        allocator,
        ctx_opt,
        device_id,
        dims,
        0,
        DEFAULT_ARCH_VERSION,
        "F32",
        .{'0'} ** 64,
        .{'0'} ** 64,
        false,
        &.{},
        0,
        0,
    );
    mgr.ring[0] = empty_g;
    mgr.ring_len = 1;
    mgr.active_gen = empty_g;
    return mgr;
}

pub fn deinitManager(mgr: *GenerationManager) void {
    const a = mgr.allocator;
    for (0..mgr.ring_len) |i| {
        if (mgr.ring[i]) |g| {
            g.in_ring.store(false, .release);
            releaseGen(g);
            mgr.ring[i] = null;
        }
    }
    if (mgr.watch_dir) |wd| a.free(wd);
    if (mgr.last_dkw_path) |lp| a.free(lp);
    a.destroy(mgr);
}

pub fn setWatchConfig(mgr: *GenerationManager, watch_dir: ?[]const u8, dkw_path: ?[]const u8, policy: SessionKbPolicy) !void {
    mgr.admin_mu.lock();
    defer mgr.admin_mu.unlock();
    mgr.session_policy = policy;
    if (watch_dir) |wd| {
        if (mgr.watch_dir) |old| mgr.allocator.free(old);
        mgr.watch_dir = try mgr.allocator.dupe(u8, wd);
    }
    if (dkw_path) |dp| {
        if (mgr.last_dkw_path) |old| mgr.allocator.free(old);
        mgr.last_dkw_path = try mgr.allocator.dupe(u8, dp);
    }
}

pub fn acquireActiveGen(mgr: *GenerationManager) *ExpertGeneration {
    mgr.pin_mu.lock();
    defer mgr.pin_mu.unlock();
    const g = mgr.active_gen.?;
    acquireGen(g);
    return g;
}

pub fn acquireGenByKbSha(mgr: *GenerationManager, kb_sha: []const u8) ?*ExpertGeneration {
    mgr.pin_mu.lock();
    defer mgr.pin_mu.unlock();
    var i: usize = mgr.ring_len;
    while (i > 0) {
        i -= 1;
        if (mgr.ring[i]) |g| {
            if (g.has_kb and std.mem.eql(u8, g.kb_sha256[0..], kb_sha)) {
                acquireGen(g);
                return g;
            }
        }
    }
    return null;
}

fn checkDeltaAndCount(
    a: std.mem.Allocator,
    base_g: *const ExpertGeneration,
    pkg: *const dkw.ParsedPackage,
) !struct { total: usize, reused: usize, tombstoned: usize } {
    var tomb = std.StringHashMap(void).init(a);
    defer tomb.deinit();
    for (pkg.tombstone_shard_ids) |tid| try tomb.put(tid, {});
    var dirty = std.StringHashMap(void).init(a);
    defer dirty.deinit();
    for (pkg.shards) |ps| try dirty.put(ps.shard_id, {});

    var metas = std.ArrayList(dkw.ShardMetaSummary).init(a);
    defer metas.deinit();
    var reused: usize = 0;
    var tomb_hit: usize = 0;
    for (base_g.shards) |s| {
        if (tomb.contains(s.shard_id)) {
            tomb_hit += 1;
            continue;
        }
        if (dirty.contains(s.shard_id)) continue;
        reused += 1;
        try metas.append(.{ .shard_id = s.shard_id, .shard_sha256 = s.shard_sha256, .tensor_sha256 = s.tensor_sha256, .num_facts = s.num_facts });
    }
    for (pkg.shards) |ps| {
        try metas.append(.{ .shard_id = ps.shard_id, .shard_sha256 = ps.shard_sha256, .tensor_sha256 = ps.tensor_sha256, .num_facts = ps.num_facts });
    }
    const calc = try dkw.computeKbSha256(
        a,
        pkg.arch_version,
        pkg.compatible_core_sha256[0..],
        pkg.hook_layers,
        pkg.d_model,
        pkg.router_dim,
        pkg.rank_rule,
        pkg.fact_dim,
        pkg.weight_dtype,
        metas.items,
    );
    if (!std.mem.eql(u8, calc[0..], pkg.target_kb_sha256[0..])) return error.TargetKbShaMismatch;
    return .{ .total = metas.items.len, .reused = reused, .tombstoned = tomb_hit };
}

/// Dry-run `nginx -t` validation without modifying `active_gen` or GPU slab state.
pub fn validatePackageBytes(mgr: *GenerationManager, raw_bytes: []const u8, core_override: ?[]const u8) !ValidationReport {
    const base_g = acquireActiveGen(mgr);
    defer releaseGen(base_g);
    const exp_core: ?[]const u8 = core_override orelse (if (mgr.expected_core_sha) |*c| c[0..] else null);
    const exp_base: ?[]const u8 = if (base_g.has_kb) base_g.kb_sha256[0..] else null;
    var pkg = try dkw.parseAndValidatePackage(mgr.allocator, raw_bytes, DEFAULT_ARCH_VERSION, exp_core, exp_base);
    defer dkw.deinitParsedPackage(&pkg);
    if (pkg.d_model != mgr.dims.d_model or pkg.router_dim != mgr.dims.router_dim or pkg.rank_rule != mgr.dims.rank_rule or pkg.fact_dim != mgr.dims.fact_dim) {
        return error.DimensionMismatch;
    }
    if (pkg.kind == .delta_patch) {
        if (!base_g.has_kb) return error.NoActiveKbBase;
        const c = try checkDeltaAndCount(mgr.allocator, base_g, &pkg);
        const ratio = if (c.total > 0) @as(f64, @floatFromInt(c.reused)) / @as(f64, @floatFromInt(c.total)) else 0.0;
        return .{
            .kind = .delta_patch,
            .kb_sha256 = pkg.target_kb_sha256,
            .base_kb_sha256 = pkg.base_kb_sha256,
            .total_shards = c.total,
            .dirty_shards = pkg.shards.len,
            .reused_shards = c.reused,
            .tombstoned_shards = c.tombstoned,
            .cow_reuse_ratio = ratio,
            .router_collision_max_cos = pkg.router_collision_max_cos,
            .probe_ok = true,
        };
    }
    return .{
        .kind = .full,
        .kb_sha256 = pkg.kb_sha256,
        .base_kb_sha256 = .{'0'} ** 64,
        .total_shards = pkg.shards.len,
        .dirty_shards = pkg.shards.len,
        .reused_shards = 0,
        .tombstoned_shards = 0,
        .cow_reuse_ratio = 0.0,
        .router_collision_max_cos = pkg.router_collision_max_cos,
        .probe_ok = true,
    };
}

/// Fail-closed Staging CoW DMA upload + lock-free atomic generation switch (`nginx reload`).
pub fn reloadPackageBytes(mgr: *GenerationManager, raw_bytes: []const u8, core_override: ?[]const u8) !ReloadReport {
    mgr.admin_mu.lock();
    defer mgr.admin_mu.unlock();
    errdefer mgr.reload_fail_total += 1;

    const base_g = acquireActiveGen(mgr);
    defer releaseGen(base_g);
    const exp_core: ?[]const u8 = core_override orelse (if (mgr.expected_core_sha) |*c| c[0..] else null);
    const exp_base: ?[]const u8 = if (base_g.has_kb) base_g.kb_sha256[0..] else null;
    var pkg = try dkw.parseAndValidatePackage(mgr.allocator, raw_bytes, DEFAULT_ARCH_VERSION, exp_core, exp_base);
    defer dkw.deinitParsedPackage(&pkg);
    if (pkg.d_model != mgr.dims.d_model or pkg.router_dim != mgr.dims.router_dim or pkg.rank_rule != mgr.dims.rank_rule or pkg.fact_dim != mgr.dims.fact_dim) {
        return error.DimensionMismatch;
    }
    if (pkg.kind == .delta_patch) {
        if (!base_g.has_kb) return error.NoActiveKbBase;
        _ = try checkDeltaAndCount(mgr.allocator, base_g, &pkg);
    }

    const t_dma0 = std.time.microTimestamp();
    var next_list = std.ArrayList(*SharedGpuShard).init(mgr.allocator);
    errdefer {
        for (next_list.items) |s| releaseSharedShard(s);
        next_list.deinit();
    }
    var reused_cnt: usize = 0;
    if (pkg.kind == .delta_patch) {
        var tomb = std.StringHashMap(void).init(mgr.allocator);
        defer tomb.deinit();
        for (pkg.tombstone_shard_ids) |tid| try tomb.put(tid, {});
        var dirty = std.StringHashMap(void).init(mgr.allocator);
        defer dirty.deinit();
        for (pkg.shards) |ps| try dirty.put(ps.shard_id, {});
        for (base_g.shards) |old_s| {
            if (tomb.contains(old_s.shard_id) or dirty.contains(old_s.shard_id)) continue;
            acquireSharedShard(old_s);
            try next_list.append(old_s);
            reused_cnt += 1;
        }
    }
    for (pkg.shards) |ps| try next_list.append(try slab.uploadSharedShardDma(mgr.allocator, mgr.ctx, mgr.device_id, ps));
    std.mem.sort(*SharedGpuShard, next_list.items, {}, slab.lessShardPtr);
    const owned_shards = try next_list.toOwnedSlice();
    errdefer {
        for (owned_shards) |s| releaseSharedShard(s);
        mgr.allocator.free(owned_shards);
    }

    const new_id = mgr.next_gen_id;
    const new_kb = if (pkg.kind == .full) pkg.kb_sha256 else pkg.target_kb_sha256;
    const new_g = try slab.createGeneration(
        mgr.allocator,
        mgr.ctx,
        mgr.device_id,
        mgr.dims,
        new_id,
        pkg.arch_version,
        pkg.weight_dtype,
        pkg.compatible_core_sha256,
        new_kb,
        true,
        owned_shards,
        pkg.shards.len,
        reused_cnt,
    );
    const dma_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t_dma0)) / 1000.0;

    const t_sw0 = std.time.microTimestamp();
    var evicted: ?*ExpertGeneration = null;
    var old_inflight: u32 = 0;
    {
        mgr.pin_mu.lock();
        defer mgr.pin_mu.unlock();
        if (mgr.ring_len >= MAX_GEN_HISTORY) {
            evicted = mgr.ring[0];
            for (1..MAX_GEN_HISTORY) |k| mgr.ring[k - 1] = mgr.ring[k];
            mgr.ring[MAX_GEN_HISTORY - 1] = new_g;
        } else {
            mgr.ring[mgr.ring_len] = new_g;
            mgr.ring_len += 1;
        }
        mgr.active_gen = new_g;
        mgr.next_gen_id = new_id + 1;
        const base_rc = base_g.refcount.load(.acquire);
        const base_ring: u32 = if (base_g.in_ring.load(.acquire)) 1 else 0;
        old_inflight = if (base_rc > base_ring + 1) base_rc - base_ring - 1 else 0;
    }
    const switch_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t_sw0)) / 1000.0;
    if (evicted) |eg| {
        eg.in_ring.store(false, .release);
        releaseGen(eg);
    }

    mgr.reload_ok_total += 1;
    mgr.last_dma_ms = dma_ms;
    mgr.last_switch_ms = switch_ms;
    mgr.last_cow_reuse_ratio = new_g.cow_reuse_ratio;
    return .{
        .old_gen_id = base_g.gen_id,
        .new_gen_id = new_g.gen_id,
        .old_kb_sha256 = base_g.kb_sha256,
        .new_kb_sha256 = new_g.kb_sha256,
        .kind = pkg.kind,
        .total_shards = new_g.total_shards,
        .dirty_shards = new_g.dirty_shards,
        .reused_shards = new_g.reused_shards,
        .cow_reuse_ratio = new_g.cow_reuse_ratio,
        .dma_ms = dma_ms,
        .switch_ms = switch_ms,
        .old_gen_inflight = old_inflight,
    };
}

/// O(1) atomic rollback to a specific `gen_id`, `kb_sha256`, or previous generation in the 16-gen ring.
pub fn rollbackToGen(mgr: *GenerationManager, target_gen_id: ?u64, target_kb_sha: ?[]const u8) !RollbackReport {
    mgr.admin_mu.lock();
    defer mgr.admin_mu.unlock();
    const t0 = std.time.microTimestamp();

    mgr.pin_mu.lock();
    defer mgr.pin_mu.unlock();
    const cur = mgr.active_gen orelse return error.NoActiveGeneration;
    var found: ?*ExpertGeneration = null;
    if (target_gen_id) |gid| {
        for (0..mgr.ring_len) |i| {
            if (mgr.ring[i]) |g| if (g.gen_id == gid) {
                found = g;
                break;
            };
        }
    } else if (target_kb_sha) |sha| {
        var i: usize = mgr.ring_len;
        while (i > 0) {
            i -= 1;
            if (mgr.ring[i]) |g| if (g.has_kb and std.mem.eql(u8, g.kb_sha256[0..], sha)) {
                found = g;
                break;
            };
        }
    } else {
        var i: usize = mgr.ring_len;
        while (i > 0) {
            i -= 1;
            if (mgr.ring[i]) |g| if (g.gen_id != cur.gen_id and g.has_kb) {
                found = g;
                break;
            };
        }
    }
    const dst = found orelse return error.GenerationNotFound;
    mgr.active_gen = dst;
    mgr.rollback_total += 1;
    const rb_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t0)) / 1000.0;
    return .{ .old_gen_id = cur.gen_id, .new_gen_id = dst.gen_id, .kb_sha256 = dst.kb_sha256, .rollback_ms = rb_ms };
}
