const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const bank_mod = @import("dynareason_bank.zig");
const dkw = @import("dynareason_dkw.zig");
const gen_mod = @import("dynareason_gen.zig");

const StEntry = struct {
    dtype: dkw.TensorDtype,
    bytes: []const u8,
};

fn readFileAlloc(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fs.cwd().readFileAlloc(allocator, path, 1024 * 1024 * 1024);
}

fn decodeToF32Alloc(allocator: std.mem.Allocator, e: StEntry) ![]f32 {
    switch (e.dtype) {
        .f32 => {
            const n = e.bytes.len / @sizeOf(f32);
            const out = try allocator.alloc(f32, n);
            @memcpy(std.mem.sliceAsBytes(out), e.bytes[0 .. n * @sizeOf(f32)]);
            return out;
        },
        .bf16 => {
            const n = e.bytes.len / 2;
            const out = try allocator.alloc(f32, n);
            for (0..n) |i| {
                const bits: u16 = std.mem.readInt(u16, e.bytes[i * 2 ..][0..2], .little);
                out[i] = @bitCast(@as(u32, bits) << 16);
            }
            return out;
        },
        .f16 => {
            const n = e.bytes.len / 2;
            const out = try allocator.alloc(f32, n);
            for (0..n) |i| {
                const bits: u16 = std.mem.readInt(u16, e.bytes[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                out[i] = @floatCast(h);
            }
            return out;
        },
        .u8 => return error.UnsupportedHookDtype,
    }
}

fn readScalarF32(e: StEntry) !f32 {
    switch (e.dtype) {
        .f32 => return @bitCast(std.mem.readInt(u32, e.bytes[0..4], .little)),
        .bf16 => return @bitCast(@as(u32, std.mem.readInt(u16, e.bytes[0..2], .little)) << 16),
        .f16 => {
            const h: f16 = @bitCast(std.mem.readInt(u16, e.bytes[0..2], .little));
            return @floatCast(h);
        },
        .u8 => return error.UnsupportedHookDtype,
    }
}

fn parseMetaU32(meta: std.json.ObjectMap, k: []const u8) !u32 {
    const v = meta.get(k) orelse return error.MissingHookMetadata;
    return switch (v) {
        .string => |s| try std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t"), 10),
        .integer => |n| @intCast(n),
        else => error.InvalidHookMetadata,
    };
}

fn parseHookLayers(allocator: std.mem.Allocator, meta: std.json.ObjectMap) ![]u32 {
    const v = meta.get("hook_layers") orelse return error.MissingHookMetadata;
    var out = std.ArrayList(u32).init(allocator);
    errdefer out.deinit();
    if (v == .string) {
        const trimmed = std.mem.trim(u8, v.string, " []\t\n");
        var it = std.mem.splitScalar(u8, trimmed, ',');
        while (it.next()) |tok| {
            const t = std.mem.trim(u8, tok, " \t");
            if (t.len > 0) try out.append(try std.fmt.parseInt(u32, t, 10));
        }
    } else if (v == .array) {
        for (v.array.items) |it| try out.append(@intCast(it.integer));
    } else {
        return error.InvalidHookMetadata;
    }
    if (out.items.len == 0) return error.EmptyHookLayers;
    return out.toOwnedSlice();
}

/// Load frozen Hook Layer parameters (Safetensors) and optional `.dkw v2` bank onto GPU.
pub fn loadBankFromFiles(
    allocator: std.mem.Allocator,
    ctx: *cuda.CudaCtx,
    device_id: i32,
    hooks_path: []const u8,
    dkw_path: ?[]const u8,
    top_k: u32,
    abstain_threshold: f32,
    fact_gate_floor: f32,
) !*bank_mod.DynareasonBank {
    const raw_hooks = try readFileAlloc(allocator, hooks_path);
    defer allocator.free(raw_hooks);
    if (raw_hooks.len < 8) return error.TruncatedSafetensors;
    const st_hdr_len: usize = @intCast(std.mem.readInt(u64, raw_hooks[0..8], .little));
    const data_base = 8 + st_hdr_len;
    if (data_base > raw_hooks.len) return error.TruncatedSafetensors;

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw_hooks[8..data_base], .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const meta = (root.get("__metadata__") orelse return error.MissingHookMetadata).object;

    const d_model = try parseMetaU32(meta, "d_model");
    const router_dim = try parseMetaU32(meta, "router_dim");
    const rank_rule = try parseMetaU32(meta, "rank_rule");
    const fact_dim = try parseMetaU32(meta, "fact_dim");
    const core_sha_opt: ?[]const u8 = if (meta.get("compatible_core_sha256")) |v| (if (v == .string and v.string.len == 64) v.string else null) else null;

    const hook_layers = try parseHookLayers(allocator, meta);
    defer allocator.free(hook_layers);

    var tmap = std.StringHashMap(StEntry).init(allocator);
    defer tmap.deinit();
    var it = root.iterator();
    while (it.next()) |ent| {
        const k = ent.key_ptr.*;
        if (std.mem.eql(u8, k, "__metadata__")) continue;
        const tobj = ent.value_ptr.*.object;
        const offs = tobj.get("data_offsets").?.array;
        const d0: usize = @intCast(offs.items[0].integer);
        const d1: usize = @intCast(offs.items[1].integer);
        if (d1 < d0 or data_base + d1 > raw_hooks.len) return error.InvalidTensorOffsets;
        const dt_str = tobj.get("dtype").?.string;
        const dt: dkw.TensorDtype = if (std.mem.eql(u8, dt_str, "F32")) .f32 else if (std.mem.eql(u8, dt_str, "BF16")) .bf16 else if (std.mem.eql(u8, dt_str, "F16")) .f16 else return error.UnsupportedHookDtype;
        try tmap.put(k, .{ .dtype = dt, .bytes = raw_hooks[data_base + d0 .. data_base + d1] });
    }

    var specs = try allocator.alloc(bank_mod.HostHookParamSpec, hook_layers.len);
    var built: usize = 0;
    defer {
        for (0..built) |k| {
            allocator.free(specs[k].q_proj);
            allocator.free(specs[k].null_key);
            allocator.free(specs[k].q_subj);
            allocator.free(specs[k].q_rel);
        }
        allocator.free(specs);
    }

    var kb: [128]u8 = undefined;
    for (hook_layers, 0..) |lid, hi| {
        const qp = try decodeToF32Alloc(allocator, tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.router.q_proj", .{lid})) orelse return error.MissingHookTensor);
        errdefer allocator.free(qp);
        const nk = try decodeToF32Alloc(allocator, tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.router.null_key", .{lid})) orelse return error.MissingHookTensor);
        errdefer allocator.free(nk);
        const qs = try decodeToF32Alloc(allocator, tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.fact_query.q_subj", .{lid})) orelse return error.MissingHookTensor);
        errdefer allocator.free(qs);
        const qr = try decodeToF32Alloc(allocator, tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.fact_query.q_rel", .{lid})) orelse return error.MissingHookTensor);
        errdefer allocator.free(qr);

        const log_tau = try readScalarF32(tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.router.log_tau", .{lid})) orelse return error.MissingHookTensor);
        const null_bias = try readScalarF32(tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.router.null_bias", .{lid})) orelse return error.MissingHookTensor);
        const f_log_tau = try readScalarF32(tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.fact_query.log_tau", .{lid})) orelse return error.MissingHookTensor);
        const f_bias = try readScalarF32(tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.fact_query.bias", .{lid})) orelse return error.MissingHookTensor);
        const gamma = try readScalarF32(tmap.get(try std.fmt.bufPrint(&kb, "hook.{d}.gamma", .{lid})) orelse return error.MissingHookTensor);

        specs[hi] = .{
            .layer_idx = lid,
            .q_proj = qp,
            .null_key = nk,
            .tau = std.math.clamp(@exp(log_tau), @as(f32, 0.5), @as(f32, 64.0)),
            .null_bias = null_bias,
            .q_subj = qs,
            .q_rel = qr,
            .fact_tau = std.math.clamp(@exp(f_log_tau), @as(f32, 4.0), @as(f32, 64.0)),
            .fact_bias = f_bias,
            .gamma = gamma,
        };
        built = hi + 1;
    }

    const bank = try bank_mod.initEmpty(allocator, ctx, device_id, .{
        .d_model = d_model,
        .router_dim = router_dim,
        .rank_rule = rank_rule,
        .fact_dim = fact_dim,
        .top_k = top_k,
        .abstain_threshold = abstain_threshold,
        .fact_gate_floor = fact_gate_floor,
    }, specs);
    errdefer bank_mod.deinit(bank);
    if (core_sha_opt) |cs| {
        var arr: [64]u8 = undefined;
        @memcpy(&arr, cs[0..64]);
        bank.gen_mgr.expected_core_sha = arr;
    }

    if (dkw_path) |dp| {
        const raw_dkw = try readFileAlloc(allocator, dp);
        defer allocator.free(raw_dkw);
        try bank_mod.mountFullDkw(bank, raw_dkw, core_sha_opt);
    }
    return bank;
}

pub const OntoParityArgs = struct {
    device_id: i32,
    hooks_path: []const u8,
    dkw_path: ?[]const u8,
    dkwp_path: ?[]const u8,
    h_in_path: []const u8,
    out_path: []const u8,
    layer_idx: usize,
    top_k: u32,
    abstain_threshold: f32,
    fact_gate_floor: f32,
};

/// Standalone CLI harness (`orlm onto-parity`) executing GPU Ontology-MoE hook on raw FP32 h_in.
pub fn runOntoParityCli(allocator: std.mem.Allocator, a: OntoParityArgs) !void {
    const ctx = try cuda.init(a.device_id);
    defer cuda.destroy(ctx);
    cuda.bindThread(ctx);

    const bank = try loadBankFromFiles(
        allocator,
        ctx,
        a.device_id,
        a.hooks_path,
        a.dkw_path,
        a.top_k,
        a.abstain_threshold,
        a.fact_gate_floor,
    );
    defer bank_mod.deinit(bank);

    var reused: usize = 0;
    if (a.dkwp_path) |pp| {
        const raw_p = try readFileAlloc(allocator, pp);
        defer allocator.free(raw_p);
        reused = try bank_mod.applyDeltaDkwp(bank, raw_p, null);
    }

    const h_bytes = try readFileAlloc(allocator, a.h_in_path);
    defer allocator.free(h_bytes);
    const row_bytes = @as(usize, bank.cfg.d_model) * @sizeOf(f32);
    if (h_bytes.len == 0 or (h_bytes.len % row_bytes) != 0) return error.InvalidHiddenInputSize;
    const m_tokens: usize = h_bytes.len / row_bytes;
    if (m_tokens > bank_mod.MAX_PREFILL_TOKENS) return error.TooManyTokens;

    const d_in_raw = try cuda.mallocOn(a.device_id, h_bytes.len);
    defer cuda.freeOn(a.device_id, d_in_raw);
    const d_out_raw = try cuda.mallocOn(a.device_id, h_bytes.len);
    defer cuda.freeOn(a.device_id, d_out_raw);
    const zeros = try allocator.alloc(u8, h_bytes.len);
    defer allocator.free(zeros);
    @memset(zeros, 0);

    try cuda.h2d(ctx, d_in_raw, @ptrCast(h_bytes.ptr), h_bytes.len);
    try cuda.h2d(ctx, d_out_raw, @ptrCast(zeros.ptr), h_bytes.len);
    try cuda.sync(ctx);

    const t0 = std.time.microTimestamp();
    try bank_mod.applyLayerHook(bank, ctx, a.layer_idx, @ptrCast(@alignCast(d_in_raw)), @ptrCast(@alignCast(d_out_raw)), @intCast(m_tokens));
    try cuda.sync(ctx);
    const us = std.time.microTimestamp() - t0;

    const out_bytes = try allocator.alloc(u8, h_bytes.len);
    defer allocator.free(out_bytes);
    try cuda.d2h(ctx, @ptrCast(out_bytes.ptr), d_out_raw, h_bytes.len);
    const f = try std.fs.cwd().createFile(a.out_path, .{ .truncate = true });
    defer f.close();
    try f.writeAll(out_bytes);

    const kb_sha = bank_mod.activeKbSha(bank);
    std.debug.print(
        "[ORLM-OntoParity] layer={d} M={d} experts={d} reused={d} kb_sha={s} elapsed_us={d}\n",
        .{ a.layer_idx, m_tokens, bank_mod.activeNumExperts(bank), reused, kb_sha[0..], us },
    );
}
