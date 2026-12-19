const std = @import("std");
const build_options = @import("build_options");
const cuda = @import("../ffi/cuda.zig");
const dr_cuda = @import("../ffi/dynareason_cuda.zig");
const dkw = @import("dynareason_dkw.zig");

pub const MAX_GEN_HISTORY: usize = 16;
pub const DEFAULT_ARCH_VERSION = "dynareason-v2-onto-moe-v1";

pub const SessionKbPolicy = enum { sticky, latest };

pub const GenDims = struct {
    d_model: u32,
    router_dim: u32,
    rank_rule: u32,
    fact_dim: u32,
    num_hook_layers: usize,
};

pub const SharedGpuShard = struct {
    refcount: std.atomic.Value(u32),
    allocator: std.mem.Allocator,
    device_id: i32,
    shard_id: []u8,
    shard_sha256: [64]u8,
    tensor_sha256: [64]u8,
    num_facts: usize,
    router_key_host: []f32,
    dev_slab: ?*anyopaque,
    slab_bytes: usize,
    slot: dr_cuda.OntoSlot,
};

pub const ExpertGeneration = struct {
    gen_id: u64,
    refcount: std.atomic.Value(u32),
    in_ring: std.atomic.Value(bool),
    allocator: std.mem.Allocator,
    device_id: i32,
    arch_version: []u8,
    weight_dtype: []u8,
    core_sha256: [64]u8,
    kb_sha256: [64]u8,
    has_kb: bool,
    created_at_ms: i64,
    total_shards: usize,
    dirty_shards: usize,
    reused_shards: usize,
    cow_reuse_ratio: f64,
    shards: []*SharedGpuShard,
    d_router_keys: ?[*]f32,
    d_slots: ?[*]dr_cuda.OntoSlot,
    host_desc: dr_cuda.OntoBankDev,
};

pub const ValidationReport = struct {
    kind: dkw.PackageKind,
    kb_sha256: [64]u8,
    base_kb_sha256: [64]u8,
    total_shards: usize,
    dirty_shards: usize,
    reused_shards: usize,
    tombstoned_shards: usize,
    cow_reuse_ratio: f64,
    router_collision_max_cos: f64,
    probe_ok: bool,
};

pub const ReloadReport = struct {
    old_gen_id: u64,
    new_gen_id: u64,
    old_kb_sha256: [64]u8,
    new_kb_sha256: [64]u8,
    kind: dkw.PackageKind,
    total_shards: usize,
    dirty_shards: usize,
    reused_shards: usize,
    cow_reuse_ratio: f64,
    dma_ms: f64,
    switch_ms: f64,
    old_gen_inflight: u32,
};

pub const RollbackReport = struct {
    old_gen_id: u64,
    new_gen_id: u64,
    kb_sha256: [64]u8,
    rollback_ms: f64,
};

fn align256(v: usize) usize {
    return std.mem.alignForward(usize, v, 256);
}

pub fn lessShardPtr(_: void, a: *SharedGpuShard, b: *SharedGpuShard) bool {
    return std.mem.lessThan(u8, a.shard_id, b.shard_id);
}

pub fn acquireSharedShard(s: *SharedGpuShard) void {
    _ = s.refcount.fetchAdd(1, .monotonic);
}

pub fn releaseSharedShard(s: *SharedGpuShard) void {
    if (s.refcount.fetchSub(1, .acq_rel) != 1) return;
    if (!build_options.cpu_only) {
        if (s.dev_slab) |p| cuda.freeOn(s.device_id, p);
    }
    const a = s.allocator;
    a.free(s.shard_id);
    a.free(s.router_key_host);
    a.destroy(s);
}

pub fn acquireGen(g: *ExpertGeneration) void {
    _ = g.refcount.fetchAdd(1, .monotonic);
}

pub fn inflightCount(g: *const ExpertGeneration) u32 {
    const rc = g.refcount.load(.acquire);
    const ring_ref: u32 = if (g.in_ring.load(.acquire)) 1 else 0;
    return if (rc > ring_ref) rc - ring_ref else 0;
}

pub fn releaseGen(g: *ExpertGeneration) void {
    if (g.refcount.fetchSub(1, .acq_rel) != 1) return;
    if (!build_options.cpu_only) {
        if (g.d_router_keys) |p| cuda.freeOn(g.device_id, @ptrCast(p));
        if (g.d_slots) |p| cuda.freeOn(g.device_id, @ptrCast(p));
    }
    for (g.shards) |s| releaseSharedShard(s);
    const a = g.allocator;
    if (g.shards.len > 0) a.free(g.shards);
    if (g.arch_version.len > 0) a.free(g.arch_version);
    if (g.weight_dtype.len > 0) a.free(g.weight_dtype);
    a.destroy(g);
}

pub fn uploadSharedShardDma(a: std.mem.Allocator, ctx_opt: ?*cuda.CudaCtx, dev: i32, ps: dkw.ParsedShard) !*SharedGpuShard {
    var total: usize = 0;
    var offs: [7]usize = undefined;
    for (1..dkw.ROLES.len) |ri| {
        total = align256(total);
        offs[ri - 1] = total;
        total += @max(ps.tensors[ri].bytes.len, 1);
    }
    total = align256(@max(total, 256));

    var dev_slab: ?*anyopaque = null;
    var slot: dr_cuda.OntoSlot = std.mem.zeroes(dr_cuda.OntoSlot);
    slot.num_facts = @intCast(ps.num_facts);
    slot.rule_dtype = ps.tensors[1].dtype.toCudaId();
    slot.fact_k_dtype = ps.tensors[4].dtype.toCudaId();
    slot.fact_v_dtype = ps.tensors[6].dtype.toCudaId();

    if (!build_options.cpu_only and ctx_opt != null) {
        const ctx = ctx_opt.?;
        const raw = try cuda.mallocOn(dev, total);
        errdefer cuda.freeOn(dev, raw);
        const base: [*]u8 = @ptrCast(raw);
        for (1..dkw.ROLES.len) |ri| {
            const b = ps.tensors[ri].bytes;
            if (b.len > 0) try cuda.dmaH2DAsync(ctx, @ptrCast(base + offs[ri - 1]), @ptrCast(b.ptr), b.len);
        }
        dev_slab = raw;
        slot.rule_u_gate = @ptrCast(base + offs[0]);
        slot.rule_u_up = @ptrCast(base + offs[1]);
        slot.rule_v_down = @ptrCast(base + offs[2]);
        slot.fact_k_subj = @ptrCast(base + offs[3]);
        slot.fact_k_rel = @ptrCast(base + offs[4]);
        slot.fact_v_obj = @ptrCast(base + offs[5]);
        slot.fact_mask = @ptrCast(base + offs[6]);
    }
    errdefer if (!build_options.cpu_only and dev_slab != null) cuda.freeOn(dev, dev_slab.?);

    const rk_b = ps.tensors[0].bytes;
    const rk = try a.alloc(f32, rk_b.len / @sizeOf(f32));
    errdefer a.free(rk);
    @memcpy(std.mem.sliceAsBytes(rk), rk_b);
    const sid = try a.dupe(u8, ps.shard_id);
    errdefer a.free(sid);
    const node = try a.create(SharedGpuShard);
    node.* = .{
        .refcount = std.atomic.Value(u32).init(1),
        .allocator = a,
        .device_id = dev,
        .shard_id = sid,
        .shard_sha256 = ps.shard_sha256,
        .tensor_sha256 = ps.tensor_sha256,
        .num_facts = ps.num_facts,
        .router_key_host = rk,
        .dev_slab = dev_slab,
        .slab_bytes = total,
        .slot = slot,
    };
    return node;
}

pub fn createGeneration(
    a: std.mem.Allocator,
    ctx_opt: ?*cuda.CudaCtx,
    device_id: i32,
    dims: GenDims,
    gen_id: u64,
    arch_s: []const u8,
    dtype_s: []const u8,
    core_sha: [64]u8,
    kb_sha: [64]u8,
    has_kb: bool,
    shards: []*SharedGpuShard,
    dirty_cnt: usize,
    reused_cnt: usize,
) !*ExpertGeneration {
    var d_rk: ?[*]f32 = null;
    var d_sl: ?[*]dr_cuda.OntoSlot = null;
    if (!build_options.cpu_only and ctx_opt != null and shards.len > 0) {
        const ctx = ctx_opt.?;
        const rdim: usize = dims.router_dim;
        const h_rk = try a.alloc(f32, shards.len * rdim);
        defer a.free(h_rk);
        const h_sl = try a.alloc(dr_cuda.OntoSlot, shards.len);
        defer a.free(h_sl);
        for (shards, 0..) |s, i| {
            @memcpy(h_rk[i * rdim .. (i + 1) * rdim], s.router_key_host[0..rdim]);
            h_sl[i] = s.slot;
        }
        const rk_raw = try cuda.mallocOn(device_id, h_rk.len * @sizeOf(f32));
        errdefer cuda.freeOn(device_id, rk_raw);
        const sl_raw = try cuda.mallocOn(device_id, h_sl.len * @sizeOf(dr_cuda.OntoSlot));
        errdefer cuda.freeOn(device_id, sl_raw);
        try cuda.dmaH2DAsync(ctx, rk_raw, @ptrCast(h_rk.ptr), h_rk.len * @sizeOf(f32));
        try cuda.dmaH2DAsync(ctx, sl_raw, @ptrCast(h_sl.ptr), h_sl.len * @sizeOf(dr_cuda.OntoSlot));
        try cuda.dmaSync(ctx);
        d_rk = @ptrCast(@alignCast(rk_raw));
        d_sl = @ptrCast(@alignCast(sl_raw));
    }
    errdefer if (!build_options.cpu_only) {
        if (d_rk) |p| cuda.freeOn(device_id, @ptrCast(p));
        if (d_sl) |p| cuda.freeOn(device_id, @ptrCast(p));
    };

    const g = try a.create(ExpertGeneration);
    errdefer a.destroy(g);
    const arch_d: []u8 = if (arch_s.len > 0) try a.dupe(u8, arch_s) else try a.alloc(u8, 0);
    errdefer a.free(arch_d);
    const dt_d: []u8 = if (dtype_s.len > 0) try a.dupe(u8, dtype_s) else try a.alloc(u8, 0);
    errdefer a.free(dt_d);

    const ratio: f64 = if (shards.len > 0) @as(f64, @floatFromInt(reused_cnt)) / @as(f64, @floatFromInt(shards.len)) else 0.0;
    g.* = .{
        .gen_id = gen_id,
        .refcount = std.atomic.Value(u32).init(1),
        .in_ring = std.atomic.Value(bool).init(true),
        .allocator = a,
        .device_id = device_id,
        .arch_version = arch_d,
        .weight_dtype = dt_d,
        .core_sha256 = core_sha,
        .kb_sha256 = kb_sha,
        .has_kb = has_kb,
        .created_at_ms = std.time.milliTimestamp(),
        .total_shards = shards.len,
        .dirty_shards = dirty_cnt,
        .reused_shards = reused_cnt,
        .cow_reuse_ratio = ratio,
        .shards = shards,
        .d_router_keys = d_rk,
        .d_slots = d_sl,
        .host_desc = .{
            .router_keys = d_rk,
            .slots = d_sl,
            .num_experts = @intCast(shards.len),
            .num_hook_layers = @intCast(dims.num_hook_layers),
            .d_model = @intCast(dims.d_model),
            .router_dim = @intCast(dims.router_dim),
            .rank_rule = @intCast(dims.rank_rule),
            .fact_dim = @intCast(dims.fact_dim),
        },
    };
    return g;
}
