const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const gguf = @import("../format/gguf.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");

pub const MAX_LOOP_LAYERS: usize = 32;

pub const LoopMeta = struct {
    loop_start: usize = 0,
    loop_end: usize = 0,
    gate_rank: usize = 128,
    lora_rank: usize = 16,
};

pub const LoopGateWeights = struct {
    norm: [*]const f32 = undefined, // [hc_dim] F32 (pre-added +1.0)
    down: types.GpuTensor = undefined, // [gate_rank, hc_dim] BF16
    up: types.GpuTensor = undefined, // [hc_dim, gate_rank] BF16
    bias: [*]const f32 = undefined, // [hc_dim] F32
};

pub const LoopEntryWeights = struct {
    norm: [*]const f32 = undefined, // [hc_dim] F32
    down: types.GpuTensor = undefined, // [gate_rank, hc_dim] BF16
    up: types.GpuTensor = undefined, // [hc_dim, gate_rank] BF16
    stream_scale: [*]const f32 = undefined, // [hc_count] F32
};

pub const LoopPass1GateWeights = struct {
    norm_h: [*]const f32 = undefined, // [hc_dim] F32
    norm_d: [*]const f32 = undefined, // [hc_dim] F32
    down_h: types.GpuTensor = undefined, // [gate_rank, hc_dim] BF16
    down_d: types.GpuTensor = undefined, // [gate_rank, hc_dim] BF16
    up: types.GpuTensor = undefined, // [hc_dim, gate_rank] BF16
    bias: [*]const f32 = undefined, // [hc_dim] F32
};

pub const LoopLayerAdapter = struct {
    attn_lora_a: [*]const u16 = undefined, // [lora_rank, hidden_size] BF16
    attn_lora_b: [*]const u16 = undefined, // [hidden_size, lora_rank] BF16
    mlp_lora_a: [*]const u16 = undefined, // [lora_rank, hidden_size] BF16
    mlp_lora_b: [*]const u16 = undefined, // [hidden_size, lora_rank] BF16
    attn_scale: [*]const f32 = undefined, // [hc_count] F32
    mlp_scale: [*]const f32 = undefined, // [hc_count] F32
    prompt_bias: ?[*]const f32 = null, // optional [n_head] F32 Prompt-Span Attention Boost (Round 5!)
};

pub const LoopBlockWeights = struct {
    present: bool = false,
    device_id: i32 = 0,
    stage_idx: usize = 0,
    loop_start: usize = 0,
    loop_end: usize = 0,
    gate_rank: usize = 128,
    lora_rank: usize = 16,
    n_loop_gdn: usize = 0,
    n_loop_attn: usize = 0,
    dev_slab: ?[*]u8 = null,
    slab_bytes: usize = 0,

    pass0_gate: LoopGateWeights = .{},
    pass1_entry: LoopEntryWeights = .{},
    pass1_gate: LoopPass1GateWeights = .{},
    adapters: [MAX_LOOP_LAYERS]LoopLayerAdapter = [_]LoopLayerAdapter{.{}} ** MAX_LOOP_LAYERS,
    loop_recr_idx: [MAX_LOOP_LAYERS]usize = .{0} ** MAX_LOOP_LAYERS,
    loop_attn_idx: [MAX_LOOP_LAYERS]usize = .{0} ** MAX_LOOP_LAYERS,
    loop_qsa_idx: [MAX_LOOP_LAYERS]usize = .{0} ** MAX_LOOP_LAYERS,
};

pub const SingleStTensor = struct {
    dtype_str: []const u8,
    shape: [4]usize,
    n_dims: usize,
    start: usize,
    end: usize,
};

pub const SingleStFile = struct {
    raw: []u8,
    data_offset: usize,
    meta: LoopMeta,
    tensors: std.StringHashMap(SingleStTensor),
    arena: std.heap.ArenaAllocator,
};

pub fn parseUsizeMeta(obj: std.json.ObjectMap, key: []const u8, def: usize) usize {
    if (obj.get(key)) |v| {
        if (v == .string) return std.fmt.parseInt(usize, v.string, 10) catch def;
        if (v == .integer and v.integer >= 0) return @intCast(v.integer);
    }
    return def;
}

pub fn openSingleSafetensors(allocator: std.mem.Allocator, path: []const u8) !SingleStFile {
    const raw = try std.fs.cwd().readFileAlloc(allocator, path, 512 * 1024 * 1024);
    errdefer allocator.free(raw);
    if (raw.len < 8) return error.InvalidSafetensors;
    const hdr_len: usize = @intCast(std.mem.readInt(u64, raw[0..8], .little));
    if (8 + hdr_len > raw.len) return error.InvalidSafetensors;

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();

    const parsed = try std.json.parseFromSlice(std.json.Value, aa, raw[8 .. 8 + hdr_len], .{});
    const root = parsed.value.object;
    var meta = LoopMeta{};
    if (root.get("__metadata__")) |mv| {
        if (mv == .object) {
            meta.loop_start = parseUsizeMeta(mv.object, "review_start", parseUsizeMeta(mv.object, "loop_start", 16));
            meta.loop_end = parseUsizeMeta(mv.object, "review_end", parseUsizeMeta(mv.object, "loop_end", 28));
            meta.gate_rank = parseUsizeMeta(mv.object, "gate_rank", 128);
            meta.lora_rank = parseUsizeMeta(mv.object, "lora_rank", 16);
        }
    }

    var map = std.StringHashMap(SingleStTensor).init(allocator);
    errdefer map.deinit();
    var it = root.iterator();
    while (it.next()) |ent| {
        if (std.mem.eql(u8, ent.key_ptr.*, "__metadata__")) continue;
        if (ent.value_ptr.* != .object) continue;
        const to = ent.value_ptr.object;
        const dt = to.get("dtype").?.string;
        const offs = to.get("data_offsets").?.array;
        const shp_arr = to.get("shape").?.array;
        var shp: [4]usize = .{ 1, 1, 1, 1 };
        for (shp_arr.items, 0..) |sv, d| {
            if (d < 4) shp[d] = @intCast(sv.integer);
        }
        try map.put(try aa.dupe(u8, ent.key_ptr.*), .{
            .dtype_str = try aa.dupe(u8, dt),
            .shape = shp,
            .n_dims = shp_arr.items.len,
            .start = @intCast(offs.items[0].integer),
            .end = @intCast(offs.items[1].integer),
        });
    }

    return .{
        .raw = raw,
        .data_offset = 8 + hdr_len,
        .meta = meta,
        .tensors = map,
        .arena = arena,
    };
}

pub fn closeSingleSafetensors(allocator: std.mem.Allocator, sf: *SingleStFile) void {
    sf.tensors.deinit();
    sf.arena.deinit();
    allocator.free(sf.raw);
}

pub fn peekMeta(allocator: std.mem.Allocator, path: []const u8) !LoopMeta {
    var sf = try openSingleSafetensors(allocator, path);
    defer closeSingleSafetensors(allocator, &sf);
    return sf.meta;
}

fn pushSlice(ctx: *cuda.CudaCtx, dev: [*]u8, off: *usize, cap: usize, bytes: []const u8) !*anyopaque {
    const a = std.mem.alignForward(usize, off.*, 256);
    if (a + bytes.len > cap) return error.LoopSlabOverflow;
    try cuda.h2d(ctx, @ptrCast(dev + a), @ptrCast(bytes.ptr), bytes.len);
    off.* = a + bytes.len;
    return @ptrCast(dev + a);
}

pub fn pushF32(sf: *const SingleStFile, ctx: *cuda.CudaCtx, dev: [*]u8, off: *usize, cap: usize, name: []const u8) ![*]const f32 {
    const t = sf.tensors.get(name) orelse {
        std.debug.print("[ORLM Loop] Missing F32 tensor: {s}\n", .{name});
        return error.MissingLoopTensor;
    };
    if (!std.mem.eql(u8, t.dtype_str, "F32")) return error.UnexpectedLoopDtype;
    const bytes = sf.raw[sf.data_offset + t.start .. sf.data_offset + t.end];
    const p = try pushSlice(ctx, dev, off, cap, bytes);
    return @ptrCast(@alignCast(p));
}

pub fn pushBf16Tensor(sf: *const SingleStFile, ctx: *cuda.CudaCtx, dev: [*]u8, off: *usize, cap: usize, name: []const u8) !types.GpuTensor {
    const t = sf.tensors.get(name) orelse {
        std.debug.print("[ORLM Loop] Missing BF16 tensor: {s}\n", .{name});
        return error.MissingLoopTensor;
    };
    if (!std.mem.eql(u8, t.dtype_str, "BF16")) return error.UnexpectedLoopDtype;
    const bytes = sf.raw[sf.data_offset + t.start .. sf.data_offset + t.end];
    const p = try pushSlice(ctx, dev, off, cap, bytes);
    return .{
        .ptr = p,
        .scales_ptr = null,
        .qtype = cuda.c.ORLM_TYPE_BF16,
        .n_rows = @intCast(t.shape[0]),
        .n_cols = @intCast(t.shape[1]),
    };
}

pub fn pushBf16Ptr(sf: *const SingleStFile, ctx: *cuda.CudaCtx, dev: [*]u8, off: *usize, cap: usize, name: []const u8) ![*]const u16 {
    const gt = try pushBf16Tensor(sf, ctx, dev, off, cap, name);
    return @ptrCast(@alignCast(gt.ptr));
}

pub fn loadLoopWeights(
    allocator: std.mem.Allocator,
    cfg: gguf.ModelConfig,
    stage_idx: usize,
    device_id: i32,
    cuda_ctx: *cuda.CudaCtx,
    stage_range: types.StageRange,
    base_recr_cnt: usize,
    base_attn_cnt: usize,
    path: []const u8,
) !LoopBlockWeights {
    var sf = try openSingleSafetensors(allocator, path);
    defer closeSingleSafetensors(allocator, &sf);

    const ls = sf.meta.loop_start;
    const le = sf.meta.loop_end;
    if (le <= ls or le - ls > MAX_LOOP_LAYERS) return error.InvalidLoopRange;
    if (ls < stage_range.start or le > stage_range.end) return error.LoopSpansMultipleStages;

    var total_bytes: usize = 4096;
    var tit = sf.tensors.valueIterator();
    while (tit.next()) |tv| {
        total_bytes += (tv.end - tv.start) + 256;
    }
    total_bytes = std.mem.alignForward(usize, total_bytes, 4096);

    cuda.bindThread(cuda_ctx);
    const dev_raw = try cuda.mallocOn(device_id, total_bytes);
    errdefer cuda.freeOn(device_id, dev_raw);
    const dev: [*]u8 = @ptrCast(dev_raw);
    var off: usize = 0;

    var lb = LoopBlockWeights{
        .present = true,
        .device_id = device_id,
        .stage_idx = stage_idx,
        .loop_start = ls,
        .loop_end = le,
        .gate_rank = sf.meta.gate_rank,
        .lora_rank = sf.meta.lora_rank,
        .dev_slab = dev,
        .slab_bytes = total_bytes,
    };

    lb.pass0_gate = .{
        .norm = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "pass0_gate.norm.weight"),
        .down = try pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "pass0_gate.down.weight"),
        .up = try pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "pass0_gate.up.weight"),
        .bias = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "pass0_gate.bias"),
    };
    lb.pass1_entry = .{
        .norm = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_entry.norm.weight"),
        .down = try pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_entry.down.weight"),
        .up = try pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_entry.up.weight"),
        .stream_scale = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_entry.stream_scale"),
    };
    lb.pass1_gate = .{
        .norm_h = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_gate.norm_h.weight"),
        .norm_d = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_gate.norm_d.weight"),
        .down_h = try pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_gate.down_h.weight"),
        .down_d = try pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_gate.down_d.weight"),
        .up = try pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_gate.up.weight"),
        .bias = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "pass1_gate.bias"),
    };

    var gdn_k: usize = 0;
    var attn_k: usize = 0;
    var nb: [128]u8 = undefined;
    for (ls..le) |il| {
        const k = il - ls;
        if (gguf.isRecurrent(cfg, @intCast(il))) {
            lb.loop_recr_idx[k] = base_recr_cnt + gdn_k;
            gdn_k += 1;
        } else {
            lb.loop_attn_idx[k] = base_attn_cnt + attn_k;
            lb.loop_qsa_idx[k] = attn_k;
            attn_k += 1;
        }
        lb.adapters[k] = .{
            .attn_lora_a = try pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_lora_a", .{il})),
            .attn_lora_b = try pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_lora_b", .{il})),
            .mlp_lora_a = try pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_lora_a", .{il})),
            .mlp_lora_b = try pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_lora_b", .{il})),
            .attn_scale = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_scale", .{il})),
            .mlp_scale = try pushF32(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_scale", .{il})),
        };
    }
    lb.n_loop_gdn = gdn_k;
    lb.n_loop_attn = attn_k;

    std.debug.print(
        "[ORLM Loop] Loaded GLM-5.4 Loop FT weights ({s}): layers=[{d}..{d}) ({d} GDN + {d} QSA), gate_r={d}, lora_r={d}, VRAM={d:.2}MB on GPU {d}\n",
        .{ path, ls, le, gdn_k, attn_k, lb.gate_rank, lb.lora_rank, @as(f64, @floatFromInt(off)) / (1024.0 * 1024.0), device_id },
    );
    return lb;
}

pub fn deinitLoopWeights(lb: *LoopBlockWeights) void {
    if (lb.dev_slab) |p| {
        cuda.freeOn(lb.device_id, @ptrCast(p));
        lb.dev_slab = null;
    }
    lb.present = false;
}

fn runBottleneckProj(st: *types.GpuStage, w_dn: types.GpuTensor, w_up: types.GpuTensor, norm_in: [*]const f32, out_f32: [*]f32, M: i32, hc_count: i32, is_prefill: bool) !void {
    const rank: usize = @intCast(w_dn.n_rows);
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_count));
    if (is_prefill) {
        const hc_dim: usize = @intCast(w_dn.n_cols);
        try cuda.check(cuda.c.orlm_f32_to_f16(st.cuda_ctx, norm_in, st.d_x_f16, @as(usize, @intCast(M)) * hc_dim));
        try ops.linearPrefillSync(st, w_dn, st.d_x_f16, st.d_hc_low, M, 0);
        try cuda.check(cuda.c.orlm_scale_silu(st.cuda_ctx, st.d_hc_low, st.d_hc_low_f16, inv_hc, @as(usize, @intCast(M)) * rank));
        try ops.linearPrefillSync(st, w_up, st.d_hc_low_f16, out_f32, M, 0);
    } else {
        try ops.linearDecode(st, w_dn, null, norm_in, st.d_hc_low, M, 0);
        try cuda.check(cuda.c.orlm_scale_silu(st.cuda_ctx, st.d_hc_low, null, inv_hc, @as(usize, @intCast(M)) * rank));
        try ops.linearDecode(st, w_up, null, st.d_hc_low, out_f32, M, 0);
    }
}

/// GLM-5.4 Pass-0 Gated Progressive Update: h1_out = h0 + sigmoid(gate(norm(h_cand)) + bias) * (h_cand - h0)
pub fn applyPass0Gate(self: *const types.Engine, st: *types.GpuStage, h0: [*]const f32, h_cand: [*]const f32, h1_out: [*]f32, M: i32, is_prefill: bool) !void {
    const g = self.loop.pass0_gate;
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: i32 = @intCast(gguf.hcDim(self.cfg));

    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, h_cand, g.norm, st.d_x_norm, null, M, hc_count, n_embd, self.cfg.rms_eps));
    try runBottleneckProj(st, g.down, g.up, st.d_x_norm, st.d_hc_mid, M, hc_count, is_prefill);
    try cuda.check(cuda.c.orlm_loop_gated_blend(st.cuda_ctx, h0, h_cand, st.d_hc_mid, g.bias, h1_out, M, hc_dim));
}

/// Pass-1 Entry Conditioning: h_out = h1 * stream_scale + up(silu(down(norm(h1))/4))
pub fn applyPass1Entry(self: *const types.Engine, st: *types.GpuStage, h1: [*]const f32, h_out: [*]f32, M: i32, is_prefill: bool) !void {
    const e = self.loop.pass1_entry;
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);

    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, h1, e.norm, st.d_x_norm, null, M, hc_count, n_embd, self.cfg.rms_eps));
    try runBottleneckProj(st, e.down, e.up, st.d_x_norm, st.d_hc_mid, M, hc_count, is_prefill);
    try cuda.check(cuda.c.orlm_loop_entry_cond(st.cuda_ctx, h1, st.d_hc_mid, e.stream_scale, h_out, M, hc_count, n_embd));
}

/// GLM-5.4 Pass-1 Per-Token Gated Progressive Update:
///   diff = h_cand - h1
///   z = silu((down_h(norm_h(h1)) + down_d(norm_d(diff))) / 4)
///   h_out = h1 + sigmoid(up(z) + bias) * diff
pub fn applyPass1Gate(self: *const types.Engine, st: *types.GpuStage, h1: [*]const f32, h_cand: [*]const f32, h_out: [*]f32, M: i32, is_prefill: bool) !void {
    const g = self.loop.pass1_gate;
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const rank: usize = @intCast(g.down_h.n_rows);
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_count));

    try cuda.check(cuda.c.orlm_loop_sub_diff(st.cuda_ctx, h_cand, h1, st.d_loop_diff, @as(usize, @intCast(M)) * hc_dim));
    // Branch 1: down_h(norm_h(h1)) -> st.d_hc_low
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, h1, g.norm_h, st.d_x_norm, null, M, hc_count, n_embd, self.cfg.rms_eps));
    if (is_prefill) {
        try cuda.check(cuda.c.orlm_f32_to_f16(st.cuda_ctx, st.d_x_norm, st.d_x_f16, @as(usize, @intCast(M)) * hc_dim));
        try ops.linearPrefillSync(st, g.down_h, st.d_x_f16, st.d_hc_low, M, 0);
    } else {
        try ops.linearDecode(st, g.down_h, null, st.d_x_norm, st.d_hc_low, M, 0);
    }
    // Branch 2: down_d(norm_d(diff)) -> st.d_loop_low_b
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_loop_diff, g.norm_d, st.d_x_norm, null, M, hc_count, n_embd, self.cfg.rms_eps));
    if (is_prefill) {
        try cuda.check(cuda.c.orlm_f32_to_f16(st.cuda_ctx, st.d_x_norm, st.d_x_f16, @as(usize, @intCast(M)) * hc_dim));
        try ops.linearPrefillSync(st, g.down_d, st.d_x_f16, st.d_loop_low_b, M, 0);
        try cuda.check(cuda.c.orlm_loop_add_scaled_silu(st.cuda_ctx, st.d_hc_low, st.d_loop_low_b, st.d_hc_low, st.d_hc_low_f16, inv_hc, @as(usize, @intCast(M)) * rank));
        try ops.linearPrefillSync(st, g.up, st.d_hc_low_f16, st.d_hc_mid, M, 0);
    } else {
        try ops.linearDecode(st, g.down_d, null, st.d_x_norm, st.d_loop_low_b, M, 0);
        try cuda.check(cuda.c.orlm_loop_add_scaled_silu(st.cuda_ctx, st.d_hc_low, st.d_loop_low_b, st.d_hc_low, null, inv_hc, @as(usize, @intCast(M)) * rank));
        try ops.linearDecode(st, g.up, null, st.d_hc_low, st.d_hc_mid, M, 0);
    }
    try cuda.check(cuda.c.orlm_loop_gated_blend(st.cuda_ctx, h1, h_cand, st.d_hc_mid, g.bias, h_out, M, @intCast(hc_dim)));
}

pub fn applyPass1Lora(st: *types.GpuStage, x_sub: [*]const f32, w_a: [*]const u16, w_b: [*]const u16, delta_inout: [*]f32, M: i32, hidden_size: i32, rank: i32) !void {
    try cuda.check(cuda.c.orlm_loop_lora_add(st.cuda_ctx, x_sub, w_a, w_b, delta_inout, st.d_loop_lora_mid, M, hidden_size, rank));
}
