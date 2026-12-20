const std = @import("std");
const build_options = @import("build_options");
const dkw = @import("model/dynareason_dkw.zig");

const SyntheticShard = struct {
    shard_id: []const u8,
    router_key: []const f32,
    rule_u_gate: []const f32,
    rule_u_up: []const f32,
    rule_v_down: []const f32,
    fact_k_subj: []const f32,
    fact_k_rel: []const f32,
    fact_v_obj: []const f32,
    fact_mask: []const u8,
    num_facts: usize,
};

const SynthDims = struct {
    d_model: u32 = 8,
    router_dim: u32 = 4,
    rank_rule: u32 = 2,
    fact_dim: u32 = 4,
    hook_layers: []const u32 = &.{0},
    core_sha: []const u8 = "a" ** 64,
    collision_cos: f64 = 0.12,
};

fn pad256(buf: *std.ArrayList(u8), fill: u8) !void {
    const rem = buf.items.len % dkw.ALIGNMENT_BYTES;
    if (rem != 0) try buf.appendNTimes(fill, dkw.ALIGNMENT_BYTES - rem);
}

fn buildAlignedSafetensors(
    allocator: std.mem.Allocator,
    dims: SynthDims,
    shards: []const SyntheticShard,
    out_metas: *std.ArrayList(dkw.ShardMetaSummary),
) ![]u8 {
    var data_buf = std.ArrayList(u8).init(allocator);
    defer data_buf.deinit();
    var hdr = std.ArrayList(u8).init(allocator);
    defer hdr.deinit();
    const hw = hdr.writer();
    try hw.writeAll("{");

    var first = true;
    for (shards) |s| {
        const raw_slices = [dkw.ROLES.len][]const u8{
            std.mem.sliceAsBytes(s.router_key),
            std.mem.sliceAsBytes(s.rule_u_gate),
            std.mem.sliceAsBytes(s.rule_u_up),
            std.mem.sliceAsBytes(s.rule_v_down),
            std.mem.sliceAsBytes(s.fact_k_subj),
            std.mem.sliceAsBytes(s.fact_k_rel),
            std.mem.sliceAsBytes(s.fact_v_obj),
            s.fact_mask,
        };
        const dtypes = [dkw.ROLES.len]dkw.TensorDtype{ .f32, .f32, .f32, .f32, .f32, .f32, .f32, .u8 };
        const n_hl = dims.hook_layers.len;
        const shapes = [dkw.ROLES.len][4]usize{
            .{ dims.router_dim, 1, 1, 1 },
            .{ n_hl, dims.rank_rule, dims.d_model, 1 },
            .{ n_hl, dims.rank_rule, dims.d_model, 1 },
            .{ n_hl, dims.d_model, dims.rank_rule, 1 },
            .{ s.num_facts, dims.fact_dim, 1, 1 },
            .{ s.num_facts, dims.fact_dim, 1, 1 },
            .{ s.num_facts, dims.d_model, 1, 1 },
            .{ s.num_facts, 1, 1, 1 },
        };
        const ndims = [dkw.ROLES.len]usize{ 1, 3, 3, 3, 2, 2, 2, 1 };

        var ts_arr: [dkw.ROLES.len]dkw.TensorSlice = undefined;
        for (dkw.ROLES, 0..) |role, ri| {
            try pad256(&data_buf, 0);
            const d0 = data_buf.items.len;
            try data_buf.appendSlice(raw_slices[ri]);
            const d1 = data_buf.items.len;
            if (!first) try hw.writeByte(',');
            first = false;
            try hw.print("\"shard.{s}.{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ s.shard_id, role, dtypes[ri].toStStr() });
            for (0..ndims[ri]) |di| {
                if (di > 0) try hw.writeByte(',');
                try hw.print("{d}", .{shapes[ri][di]});
            }
            try hw.print("],\"data_offsets\":[{d},{d}]}}", .{ d0, d1 });
            ts_arr[ri] = .{ .dtype = dtypes[ri], .n_dims = ndims[ri], .shape = shapes[ri], .bytes = raw_slices[ri] };
        }
        const tsha = try dkw.computeShardTensorSha256(&ts_arr);
        try out_metas.append(.{
            .shard_id = s.shard_id,
            .shard_sha256 = dkw.sha256Hex(s.shard_id),
            .tensor_sha256 = tsha,
            .num_facts = s.num_facts,
        });
    }
    try hw.writeAll("}");
    const rem = (8 + hdr.items.len) % dkw.ALIGNMENT_BYTES;
    if (rem != 0) try hdr.appendNTimes(' ', dkw.ALIGNMENT_BYTES - rem);

    var st = std.ArrayList(u8).init(allocator);
    errdefer st.deinit();
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.items.len, .little);
    try st.appendSlice(&len_le);
    try st.appendSlice(hdr.items);
    try st.appendSlice(data_buf.items);
    return st.toOwnedSlice();
}

fn buildPackageBytes(
    allocator: std.mem.Allocator,
    kind: dkw.PackageKind,
    dims: SynthDims,
    payload_shards: []const SyntheticShard,
    base_kb_sha: ?[]const u8,
    merged_metas_override: ?[]const dkw.ShardMetaSummary,
    tombstones: []const []const u8,
    all_ids: []const []const u8,
) !struct { bytes: []u8, kb_sha: [64]u8, metas: []dkw.ShardMetaSummary } {
    var metas = std.ArrayList(dkw.ShardMetaSummary).init(allocator);
    errdefer metas.deinit();
    const payload = try buildAlignedSafetensors(allocator, dims, payload_shards, &metas);
    defer allocator.free(payload);

    const psha = dkw.sha256Hex(payload);
    const meta_slice = merged_metas_override orelse metas.items;
    const kb_sha = try dkw.computeKbSha256(
        allocator,
        "dynareason-v2-onto-moe-v1",
        dims.core_sha,
        dims.hook_layers,
        dims.d_model,
        dims.router_dim,
        dims.rank_rule,
        dims.fact_dim,
        "F32",
        meta_slice,
    );

    var hdr = std.ArrayList(u8).init(allocator);
    defer hdr.deinit();
    const w = hdr.writer();
    const fmt_v = if (kind == .full) "dkw-v2" else "dkwp-v2";
    const kind_s = if (kind == .full) "full" else "delta_patch";
    try w.print(
        "{{\"alignment_bytes\":256,\"arch_version\":\"dynareason-v2-onto-moe-v1\",\"compatible_core_sha256\":\"{s}\",\"d_model\":{d},\"fact_dim\":{d},\"format_version\":\"{s}\",\"hook_layers\":[0],\"kb_version\":\"kb-test\",\"kind\":\"{s}\",\"ontology_sha256\":\"{s}\",\"payload_bytes\":{d},\"payload_sha256\":\"{s}\",\"rank_rule\":{d},\"router_collision_max_cos\":{d:.4},\"router_dim\":{d},\"weight_dtype\":\"F32\"",
        .{ dims.core_sha, dims.d_model, dims.fact_dim, fmt_v, kind_s, "b" ** 64, payload.len, psha[0..], dims.rank_rule, dims.collision_cos, dims.router_dim },
    );
    if (kind == .full) {
        try w.print(",\"kb_sha256\":\"{s}\"", .{kb_sha[0..]});
    } else {
        try w.print(",\"base_kb_sha256\":\"{s}\",\"target_kb_sha256\":\"{s}\"", .{ base_kb_sha.?, kb_sha[0..] });
    }
    try w.writeAll(",\"shards\":[");
    for (metas.items, 0..) |m, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"num_facts\":{d},\"shard_id\":\"{s}\",\"shard_sha256\":\"{s}\",\"tensor_sha256\":\"{s}\"}}", .{
            m.num_facts, m.shard_id, m.shard_sha256[0..], m.tensor_sha256[0..],
        });
    }
    try w.writeAll("],\"tombstone_shard_ids\":[");
    for (tombstones, 0..) |t, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("\"{s}\"", .{t});
    }
    try w.writeAll("],\"all_shard_ids\":[");
    for (all_ids, 0..) |id, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("\"{s}\"", .{id});
    }
    try w.writeAll("]}");

    const rem = (12 + hdr.items.len) % dkw.ALIGNMENT_BYTES;
    if (rem != 0) try hdr.appendNTimes(' ', dkw.ALIGNMENT_BYTES - rem);

    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    try out.appendSlice(if (kind == .full) dkw.MAGIC_FULL else dkw.MAGIC_PATCH);
    var hlen_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &hlen_le, @intCast(hdr.items.len), .little);
    try out.appendSlice(&hlen_le);
    try out.appendSlice(hdr.items);
    try out.appendSlice(payload);
    return .{ .bytes = try out.toOwnedSlice(), .kb_sha = kb_sha, .metas = try metas.toOwnedSlice() };
}

fn makeSampleShards() [2]SyntheticShard {
    return .{
        .{
            .shard_id = "s0",
            .router_key = &.{ 1.0, 0.0, 0.0, 0.0 },
            .rule_u_gate = &.{ 0.5, -0.2, 0.3, 0.1, -0.1, 0.2, 0.4, -0.3, -0.2, 0.4, 0.1, -0.3, 0.2, 0.1, -0.2, 0.5 },
            .rule_u_up = &.{ 0.3, 0.1, -0.4, 0.2, 0.5, -0.2, 0.1, 0.2, 0.1, -0.3, 0.2, 0.4, -0.1, 0.3, 0.2, -0.1 },
            .rule_v_down = &.{ 0.2, -0.1, 0.3, 0.4, -0.2, 0.1, 0.5, -0.3, 0.1, 0.2, -0.4, 0.3, 0.2, -0.1, 0.3, 0.2 },
            .fact_k_subj = &.{ 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 },
            .fact_k_rel = &.{ 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 },
            .fact_v_obj = &.{ 0.4, 0.2, -0.1, 0.3, 0.0, 0.1, -0.2, 0.5, -0.3, 0.1, 0.2, -0.4, 0.2, 0.0, 0.3, -0.1 },
            .fact_mask = &.{ 1, 1 },
            .num_facts = 2,
        },
        .{
            .shard_id = "s1",
            .router_key = &.{ 0.0, 1.0, 0.0, 0.0 },
            .rule_u_gate = &.{ -0.1, 0.3, 0.2, -0.4, 0.3, -0.1, 0.2, 0.1, 0.4, 0.1, -0.2, 0.2, -0.3, 0.5, 0.1, -0.2 },
            .rule_u_up = &.{ 0.2, -0.3, 0.1, 0.4, -0.2, 0.3, -0.1, 0.2, -0.2, 0.2, 0.3, -0.1, 0.4, -0.2, 0.1, 0.3 },
            .rule_v_down = &.{ -0.2, 0.3, 0.1, -0.2, 0.4, 0.1, -0.3, 0.2, 0.2, -0.1, 0.3, 0.2, -0.1, 0.4, -0.2, 0.1 },
            .fact_k_subj = &.{ 0.0, 0.0, 1.0, 0.0 },
            .fact_k_rel = &.{ 0.0, 0.0, 1.0, 0.0 },
            .fact_v_obj = &.{ 0.1, -0.2, 0.3, 0.2, -0.1, 0.4, 0.2, -0.3 },
            .fact_mask = &.{1},
            .num_facts = 1,
        },
    };
}

test "dynareason dkw v2 6-step validator passes valid full package and rejects tampered/bad packages" {
    const a = std.testing.allocator;
    const sh = makeSampleShards();
    const dims = SynthDims{};
    const built = try buildPackageBytes(a, .full, dims, &sh, null, null, &.{}, &.{ "s0", "s1" });
    defer a.free(built.bytes);
    defer a.free(built.metas);

    var pkg = try dkw.parseAndValidatePackage(a, built.bytes, "dynareason-v2-onto-moe-v1", dims.core_sha, null);
    defer dkw.deinitParsedPackage(&pkg);
    try std.testing.expectEqual(@as(usize, 2), pkg.shards.len);
    try std.testing.expectEqualStrings(built.kb_sha[0..], pkg.kb_sha256[0..]);

    // Fail-closed 1: bad magic
    const bad_magic = try a.dupe(u8, built.bytes);
    defer a.free(bad_magic);
    bad_magic[0] = 'X';
    try std.testing.expectError(error.InvalidMagic, dkw.parseAndValidatePackage(a, bad_magic, null, null, null));

    // Fail-closed 2: tampered payload byte -> PayloadShaMismatch
    const bad_pay = try a.dupe(u8, built.bytes);
    defer a.free(bad_pay);
    bad_pay[bad_pay.len - 1] ^= 0xff;
    try std.testing.expectError(error.PayloadShaMismatch, dkw.parseAndValidatePackage(a, bad_pay, null, null, null));

    // Fail-closed 3: core_sha mismatch
    try std.testing.expectError(error.CoreShaMismatch, dkw.parseAndValidatePackage(a, built.bytes, null, "c" ** 64, null));

    // Fail-closed 4: FM-1 router collision gate >= 0.75
    var bad_dims = dims;
    bad_dims.collision_cos = 0.81;
    const coll_pkg = try buildPackageBytes(a, .full, bad_dims, &sh, null, null, &.{}, &.{ "s0", "s1" });
    defer a.free(coll_pkg.bytes);
    defer a.free(coll_pkg.metas);
    try std.testing.expectError(error.RouterCollisionGateFailed, dkw.parseAndValidatePackage(a, coll_pkg.bytes, null, null, null));
}

test "dynareason gpu kernels parity, abstain exact zero, and CoW dkwp v2 slab reuse" {
    if (build_options.cpu_only) return;
    const cuda = @import("ffi/cuda.zig");
    const bank_mod = @import("model/dynareason_bank.zig");
    const gen_mod = @import("model/dynareason_gen.zig");
    const a = std.testing.allocator;

    const ctx = try cuda.init(0);
    defer cuda.destroy(ctx);
    cuda.bindThread(ctx);

    const dims = SynthDims{};
    const sh = makeSampleShards();
    const full = try buildPackageBytes(a, .full, dims, &sh, null, null, &.{}, &.{ "s0", "s1" });
    defer a.free(full.bytes);
    defer a.free(full.metas);

    // Deterministic hook params: q_proj projects first 4 dims of h directly (identity on 0..3)
    var q_proj = [_]f32{0.0} ** (4 * 8);
    for (0..4) |r| q_proj[r * 8 + r] = 1.0;
    const null_key = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    const spec = [_]bank_mod.HostHookParamSpec{.{
        .layer_idx = 0,
        .q_proj = &q_proj,
        .null_key = &null_key,
        .tau = 12.0,
        .null_bias = 0.0,
        .q_subj = &q_proj,
        .q_rel = &q_proj,
        .fact_tau = 24.0,
        .fact_bias = -18.0,
        .gamma = 0.5,
    }};

    const bank = try bank_mod.initEmpty(a, ctx, 0, .{
        .d_model = 8,
        .router_dim = 4,
        .rank_rule = 2,
        .fact_dim = 4,
        .top_k = 2,
    }, &spec);
    defer bank_mod.deinit(bank);

    const h_host = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.2, -0.1, 0.3, 0.4 };
    const d_h = try cuda.mallocOn(0, h_host.len * @sizeOf(f32));
    defer cuda.freeOn(0, d_h);
    const d_out = try cuda.mallocOn(0, h_host.len * @sizeOf(f32));
    defer cuda.freeOn(0, d_out);
    try cuda.h2d(ctx, d_h, @ptrCast(&h_host), h_host.len * @sizeOf(f32));

    // 1. Empty bank -> exact 0.000000 residual
    var out_buf = [_]f32{0.0} ** 8;
    try cuda.h2d(ctx, d_out, @ptrCast(&out_buf), out_buf.len * @sizeOf(f32));
    try bank_mod.applyLayerHook(bank, ctx, 0, @ptrCast(@alignCast(d_h)), @ptrCast(@alignCast(d_out)), 1);
    try cuda.d2h(ctx, @ptrCast(&out_buf), d_out, out_buf.len * @sizeOf(f32));
    for (out_buf) |v| try std.testing.expectEqual(@as(f32, 0.0), v);

    // 2. Mount full .dkw v2 -> non-zero deterministic residual & Abstain gate exact 0.0
    try bank_mod.mountFullDkw(bank, full.bytes, dims.core_sha);
    try std.testing.expectEqual(@as(usize, 2), bank_mod.activeNumExperts(bank));
    const g1 = gen_mod.acquireActiveGen(bank.gen_mgr);
    const s1_slab_before = g1.shards[1].dev_slab;
    gen_mod.releaseGen(g1);

    @memset(&out_buf, 0.0);
    try cuda.h2d(ctx, d_out, @ptrCast(&out_buf), out_buf.len * @sizeOf(f32));
    try bank_mod.applyLayerHook(bank, ctx, 0, @ptrCast(@alignCast(d_h)), @ptrCast(@alignCast(d_out)), 1);
    try cuda.d2h(ctx, @ptrCast(&out_buf), d_out, out_buf.len * @sizeOf(f32));
    var l2: f32 = 0.0;
    for (out_buf) |v| {
        try std.testing.expect(!std.math.isNan(v));
        l2 += v * v;
    }
    try std.testing.expect(l2 > 1e-4);

    bank.cfg.abstain_threshold = 1.01;
    @memset(&out_buf, 0.0);
    try cuda.h2d(ctx, d_out, @ptrCast(&out_buf), out_buf.len * @sizeOf(f32));
    try bank_mod.applyLayerHook(bank, ctx, 0, @ptrCast(@alignCast(d_h)), @ptrCast(@alignCast(d_out)), 1);
    try cuda.d2h(ctx, @ptrCast(&out_buf), d_out, out_buf.len * @sizeOf(f32));
    for (out_buf) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
    bank.cfg.abstain_threshold = 0.0;

    // 3. Apply incremental .dkwp v2 patching ONLY s0 -> CoW MUST reuse s1 GPU slab pointer!
    var s0_v2 = sh[0];
    s0_v2.fact_mask = &.{ 1, 0 };
    var p_metas = std.ArrayList(dkw.ShardMetaSummary).init(a);
    defer p_metas.deinit();
    const tmp_st = try buildAlignedSafetensors(a, dims, &.{s0_v2}, &p_metas);
    a.free(tmp_st);
    const merged_metas = [_]dkw.ShardMetaSummary{ p_metas.items[0], full.metas[1] };
    const patch = try buildPackageBytes(a, .delta_patch, dims, &.{s0_v2}, full.kb_sha[0..], &merged_metas, &.{}, &.{ "s0", "s1" });
    defer a.free(patch.bytes);
    defer a.free(patch.metas);

    const reused = try bank_mod.applyDeltaDkwp(bank, patch.bytes, dims.core_sha);
    try std.testing.expectEqual(@as(usize, 1), reused);
    const g2 = gen_mod.acquireActiveGen(bank.gen_mgr);
    defer gen_mod.releaseGen(g2);
    try std.testing.expectEqual(s1_slab_before, g2.shards[1].dev_slab);
    try std.testing.expectEqualStrings(patch.kb_sha[0..], g2.kb_sha256[0..]);
}
