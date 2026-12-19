const std = @import("std");
const build_options = @import("build_options");
const cuda = @import("../ffi/cuda.zig");
const dr_cuda = @import("../ffi/dynareason_cuda.zig");
const dkw = @import("dynareason_dkw.zig");
const gen_mod = @import("dynareason_gen.zig");

pub const MAX_MODEL_LAYERS: usize = 128;
pub const MAX_PREFILL_TOKENS: usize = 1024;
pub const DEFAULT_ARCH_VERSION = gen_mod.DEFAULT_ARCH_VERSION;

pub const HookLayerParams = struct {
    layer_idx: u32,
    hook_idx: u32,
    d_q_proj: [*]const f32,
    d_null_key: [*]const f32,
    tau: f32,
    null_bias: f32,
    d_q_subj: [*]const f32,
    d_q_rel: [*]const f32,
    fact_tau: f32,
    fact_bias: f32,
    gamma_scale: f32,
};

pub const HostHookParamSpec = struct {
    layer_idx: u32,
    q_proj: []const f32,
    null_key: []const f32,
    tau: f32,
    null_bias: f32,
    q_subj: []const f32,
    q_rel: []const f32,
    fact_tau: f32,
    fact_bias: f32,
    gamma: f32,
};

pub const BankConfig = struct {
    d_model: u32,
    router_dim: u32,
    rank_rule: u32,
    fact_dim: u32,
    top_k: u32 = 2,
    abstain_threshold: f32 = 0.0,
    fact_gate_floor: f32 = 0.0,
};

pub const DynareasonBank = struct {
    allocator: std.mem.Allocator,
    device_id: i32,
    ctx: *cuda.CudaCtx,
    cfg: BankConfig,
    hooks_slab: ?*anyopaque = null,
    hooks: []HookLayerParams = &.{},
    layer_to_hook: [MAX_MODEL_LAYERS]i16 = .{-1} ** MAX_MODEL_LAYERS,
    gen_mgr: *gen_mod.GenerationManager,
    bound_gen_id: u64 = std.math.maxInt(u64),
    d_bank_dev: *dr_cuda.OntoBankDev,
    scratch_base: *anyopaque,
    d_topk_idx: [*]i32,
    d_topk_w: [*]f32,
    d_abstain_p: [*]f32,
};

fn align256(v: usize) usize {
    return std.mem.alignForward(usize, v, 256);
}

fn uploadF32Slice(ctx: *cuda.CudaCtx, base: [*]u8, off: *usize, src: []const f32) ![*]const f32 {
    off.* = align256(off.*);
    const p: [*]const f32 = @ptrCast(@alignCast(base + off.*));
    const nbytes = src.len * @sizeOf(f32);
    if (nbytes > 0) try cuda.h2d(ctx, @ptrCast(base + off.*), @ptrCast(src.ptr), nbytes);
    off.* += nbytes;
    return p;
}

pub fn initEmpty(
    allocator: std.mem.Allocator,
    ctx: *cuda.CudaCtx,
    device_id: i32,
    cfg_in: BankConfig,
    hook_specs: []const HostHookParamSpec,
) !*DynareasonBank {
    const bank = try allocator.create(DynareasonBank);
    errdefer allocator.destroy(bank);
    var cfg = cfg_in;
    cfg.top_k = @max(@as(u32, 1), @min(@as(u32, @intCast(dr_cuda.MAX_TOP_K)), cfg.top_k));

    const idx_b = align256(MAX_PREFILL_TOKENS * dr_cuda.MAX_TOP_K * @sizeOf(i32));
    const w_b = align256(MAX_PREFILL_TOKENS * dr_cuda.MAX_TOP_K * @sizeOf(f32));
    const abs_b = align256(MAX_PREFILL_TOKENS * @sizeOf(f32));
    const desc_b = align256(@sizeOf(dr_cuda.OntoBankDev));

    const scr_raw = try cuda.mallocOn(device_id, idx_b + w_b + abs_b + desc_b);
    errdefer cuda.freeOn(device_id, scr_raw);
    const sb: [*]u8 = @ptrCast(scr_raw);
    const d_bank_dev: *dr_cuda.OntoBankDev = @ptrCast(@alignCast(sb + idx_b + w_b + abs_b));

    const gen_mgr = try gen_mod.initManager(allocator, ctx, device_id, .{
        .d_model = cfg.d_model,
        .router_dim = cfg.router_dim,
        .rank_rule = cfg.rank_rule,
        .fact_dim = cfg.fact_dim,
        .num_hook_layers = hook_specs.len,
    });
    errdefer gen_mod.deinitManager(gen_mgr);

    const g0 = gen_mod.acquireActiveGen(gen_mgr);
    defer gen_mod.releaseGen(g0);
    try cuda.h2d(ctx, @ptrCast(d_bank_dev), @ptrCast(&g0.host_desc), @sizeOf(dr_cuda.OntoBankDev));

    var hooks_total: usize = 0;
    for (hook_specs) |hs| {
        hooks_total = align256(hooks_total) + hs.q_proj.len * @sizeOf(f32);
        hooks_total = align256(hooks_total) + hs.null_key.len * @sizeOf(f32);
        hooks_total = align256(hooks_total) + hs.q_subj.len * @sizeOf(f32);
        hooks_total = align256(hooks_total) + hs.q_rel.len * @sizeOf(f32);
    }
    var hooks_slab: ?*anyopaque = null;
    errdefer if (hooks_slab) |p| cuda.freeOn(device_id, p);
    const hooks = try allocator.alloc(HookLayerParams, hook_specs.len);
    errdefer allocator.free(hooks);
    var l2h: [MAX_MODEL_LAYERS]i16 = .{-1} ** MAX_MODEL_LAYERS;

    if (hooks_total > 0) {
        hooks_slab = try cuda.mallocOn(device_id, align256(hooks_total));
        const hb: [*]u8 = @ptrCast(hooks_slab.?);
        var off: usize = 0;
        for (hook_specs, 0..) |hs, hi| {
            const qp_p = try uploadF32Slice(ctx, hb, &off, hs.q_proj);
            const nk_p = try uploadF32Slice(ctx, hb, &off, hs.null_key);
            const qs_p = try uploadF32Slice(ctx, hb, &off, hs.q_subj);
            const qr_p = try uploadF32Slice(ctx, hb, &off, hs.q_rel);
            hooks[hi] = .{
                .layer_idx = hs.layer_idx,
                .hook_idx = @intCast(hi),
                .d_q_proj = qp_p,
                .d_null_key = nk_p,
                .tau = hs.tau,
                .null_bias = hs.null_bias,
                .d_q_subj = qs_p,
                .d_q_rel = qr_p,
                .fact_tau = hs.fact_tau,
                .fact_bias = hs.fact_bias,
                .gamma_scale = std.math.tanh(hs.gamma),
            };
            if (hs.layer_idx < MAX_MODEL_LAYERS) l2h[hs.layer_idx] = @intCast(hi);
        }
    }
    try cuda.sync(ctx);

    bank.* = .{
        .allocator = allocator,
        .device_id = device_id,
        .ctx = ctx,
        .cfg = cfg,
        .hooks_slab = hooks_slab,
        .hooks = hooks,
        .layer_to_hook = l2h,
        .gen_mgr = gen_mgr,
        .bound_gen_id = g0.gen_id,
        .d_bank_dev = d_bank_dev,
        .scratch_base = scr_raw,
        .d_topk_idx = @ptrCast(@alignCast(sb)),
        .d_topk_w = @ptrCast(@alignCast(sb + idx_b)),
        .d_abstain_p = @ptrCast(@alignCast(sb + idx_b + w_b)),
    };
    return bank;
}

/// Stream-ordered 48B descriptor bind onto fixed `d_bank_dev` (zero sync, CUDA-Graph-safe!).
pub fn bindGeneration(bank: *DynareasonBank, gen: *const gen_mod.ExpertGeneration) !void {
    if (bank.bound_gen_id == gen.gen_id) return;
    try cuda.h2d(bank.ctx, @ptrCast(bank.d_bank_dev), @ptrCast(&gen.host_desc), @sizeOf(dr_cuda.OntoBankDev));
    bank.bound_gen_id = gen.gen_id;
}

pub fn bindActiveGeneration(bank: *DynareasonBank) !void {
    const g = gen_mod.acquireActiveGen(bank.gen_mgr);
    defer gen_mod.releaseGen(g);
    try bindGeneration(bank, g);
}

pub fn mountFullDkw(bank: *DynareasonBank, raw_bytes: []const u8, expected_core_sha: ?[]const u8) !void {
    const rep = try gen_mod.reloadPackageBytes(bank.gen_mgr, raw_bytes, expected_core_sha);
    if (rep.kind != .full) return error.ExpectedFullDkw;
    try bindActiveGeneration(bank);
    try cuda.sync(bank.ctx);
}

pub fn applyDeltaDkwp(bank: *DynareasonBank, raw_bytes: []const u8, expected_core_sha: ?[]const u8) !usize {
    const rep = try gen_mod.reloadPackageBytes(bank.gen_mgr, raw_bytes, expected_core_sha);
    if (rep.kind != .delta_patch) return error.ExpectedDeltaDkwp;
    try bindActiveGeneration(bank);
    try cuda.sync(bank.ctx);
    return rep.reused_shards;
}

pub fn activeNumExperts(bank: *DynareasonBank) usize {
    const g = gen_mod.acquireActiveGen(bank.gen_mgr);
    defer gen_mod.releaseGen(g);
    return g.total_shards;
}

pub fn activeKbSha(bank: *DynareasonBank) [64]u8 {
    const g = gen_mod.acquireActiveGen(bank.gen_mgr);
    defer gen_mod.releaseGen(g);
    return g.kb_sha256;
}

/// Hot-path per-layer Ontology-MoE hook (zero alloc, lock-free, CUDA-Graph-safe across 0<->N reloads).
pub fn applyLayerHook(
    bank: *const DynareasonBank,
    ctx: *cuda.CudaCtx,
    layer_idx: usize,
    h_in_dev: [*]const f32,
    x_cur_inout: [*]f32,
    m_tokens: i32,
) !void {
    if (layer_idx >= MAX_MODEL_LAYERS) return;
    const hidx = bank.layer_to_hook[layer_idx];
    if (hidx < 0) return;
    const hp = bank.hooks[@intCast(hidx)];
    if (hp.gamma_scale == 0.0) return;

    try dr_cuda.routerTopK(
        ctx,
        h_in_dev,
        hp.d_q_proj,
        hp.d_null_key,
        hp.tau,
        hp.null_bias,
        bank.cfg.abstain_threshold,
        bank.d_bank_dev,
        bank.d_topk_idx,
        bank.d_topk_w,
        bank.d_abstain_p,
        m_tokens,
        @intCast(bank.cfg.d_model),
        @intCast(bank.cfg.router_dim),
        @intCast(bank.cfg.top_k),
    );
    try dr_cuda.ruleExpertAdd(
        ctx,
        h_in_dev,
        bank.d_topk_idx,
        bank.d_topk_w,
        bank.d_bank_dev,
        x_cur_inout,
        m_tokens,
        @intCast(bank.cfg.d_model),
        @intCast(hp.hook_idx),
        @intCast(bank.cfg.top_k),
        hp.gamma_scale,
    );
    try dr_cuda.factDynFfnAdd(
        ctx,
        h_in_dev,
        hp.d_q_subj,
        hp.d_q_rel,
        hp.fact_tau,
        hp.fact_bias,
        bank.cfg.fact_gate_floor,
        bank.d_topk_idx,
        bank.d_topk_w,
        bank.d_bank_dev,
        x_cur_inout,
        m_tokens,
        @intCast(bank.cfg.d_model),
        @intCast(bank.cfg.fact_dim),
        @intCast(bank.cfg.top_k),
        hp.gamma_scale,
    );
}

pub fn deinit(bank: *DynareasonBank) void {
    const a = bank.allocator;
    gen_mod.deinitManager(bank.gen_mgr);
    if (!build_options.cpu_only) {
        if (bank.hooks_slab) |p| cuda.freeOn(bank.device_id, p);
        cuda.freeOn(bank.device_id, bank.scratch_base);
    }
    if (bank.hooks.len > 0) a.free(bank.hooks);
    a.destroy(bank);
}
