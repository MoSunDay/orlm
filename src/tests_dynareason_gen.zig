const std = @import("std");
const build_options = @import("build_options");
const dkw = @import("model/dynareason_dkw.zig");
const gen_mod = @import("model/dynareason_gen.zig");

const CORE_SHA = "a" ** 64;
const DIMS = gen_mod.GenDims{ .d_model = 8, .router_dim = 4, .rank_rule = 2, .fact_dim = 4, .num_hook_layers = 1 };

fn pad256(buf: *std.ArrayList(u8), fill: u8) !void {
    const rem = buf.items.len % dkw.ALIGNMENT_BYTES;
    if (rem != 0) try buf.appendNTimes(fill, dkw.ALIGNMENT_BYTES - rem);
}

fn buildNShardPkg(
    a: std.mem.Allocator,
    kind: dkw.PackageKind,
    shard_ids: []const []const u8,
    seeds: []const u32,
    base_kb_sha: ?[]const u8,
    merged_metas_opt: ?[]const dkw.ShardMetaSummary,
    all_ids: []const []const u8,
) !struct { bytes: []u8, kb_sha: [64]u8, metas: []dkw.ShardMetaSummary } {
    var data_buf = std.ArrayList(u8).init(a);
    defer data_buf.deinit();
    var hdr = std.ArrayList(u8).init(a);
    defer hdr.deinit();
    var metas = std.ArrayList(dkw.ShardMetaSummary).init(a);
    errdefer metas.deinit();

    const hw = hdr.writer();
    try hw.writeByte('{');
    var first = true;
    for (shard_ids, 0..) |sid, si| {
        const sd: f32 = @floatFromInt(seeds[si]);
        const rk = [_]f32{ 1.0, sd * 0.01, 0.0, 0.0 };
        const rg = [_]f32{0.1} ** 16;
        const ru = [_]f32{0.2} ** 16;
        const rv = [_]f32{0.1} ** 16;
        const ks = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const kr = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const vo = [_]f32{ sd * 0.001, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        const fm = [_]u8{1};
        const raws = [dkw.ROLES.len][]const u8{
            std.mem.sliceAsBytes(&rk), std.mem.sliceAsBytes(&rg), std.mem.sliceAsBytes(&ru), std.mem.sliceAsBytes(&rv),
            std.mem.sliceAsBytes(&ks), std.mem.sliceAsBytes(&kr), std.mem.sliceAsBytes(&vo), &fm,
        };
        const dtypes = [dkw.ROLES.len]dkw.TensorDtype{ .f32, .f32, .f32, .f32, .f32, .f32, .f32, .u8 };
        const shapes = [dkw.ROLES.len][4]usize{
            .{ 4, 1, 1, 1 }, .{ 1, 2, 8, 1 }, .{ 1, 2, 8, 1 }, .{ 1, 8, 2, 1 },
            .{ 1, 4, 1, 1 }, .{ 1, 4, 1, 1 }, .{ 1, 8, 1, 1 }, .{ 1, 1, 1, 1 },
        };
        const ndims = [dkw.ROLES.len]usize{ 1, 3, 3, 3, 2, 2, 2, 1 };
        var ts: [dkw.ROLES.len]dkw.TensorSlice = undefined;
        for (dkw.ROLES, 0..) |role, ri| {
            try pad256(&data_buf, 0);
            const d0 = data_buf.items.len;
            try data_buf.appendSlice(raws[ri]);
            const d1 = data_buf.items.len;
            if (!first) try hw.writeByte(',');
            first = false;
            try hw.print("\"shard.{s}.{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ sid, role, dtypes[ri].toStStr() });
            for (0..ndims[ri]) |di| {
                if (di > 0) try hw.writeByte(',');
                try hw.print("{d}", .{shapes[ri][di]});
            }
            try hw.print("],\"data_offsets\":[{d},{d}]}}", .{ d0, d1 });
            ts[ri] = .{ .dtype = dtypes[ri], .n_dims = ndims[ri], .shape = shapes[ri], .bytes = raws[ri] };
        }
        try metas.append(.{
            .shard_id = sid,
            .shard_sha256 = dkw.sha256Hex(sid),
            .tensor_sha256 = try dkw.computeShardTensorSha256(&ts),
            .num_facts = 1,
        });
    }
    try hw.writeByte('}');
    const st_rem = (8 + hdr.items.len) % dkw.ALIGNMENT_BYTES;
    if (st_rem != 0) try hdr.appendNTimes(' ', dkw.ALIGNMENT_BYTES - st_rem);

    var payload = std.ArrayList(u8).init(a);
    defer payload.deinit();
    var st_len: [8]u8 = undefined;
    std.mem.writeInt(u64, &st_len, hdr.items.len, .little);
    try payload.appendSlice(&st_len);
    try payload.appendSlice(hdr.items);
    try payload.appendSlice(data_buf.items);

    const psha = dkw.sha256Hex(payload.items);
    const eff_metas = merged_metas_opt orelse metas.items;
    const kb_sha = try dkw.computeKbSha256(a, gen_mod.DEFAULT_ARCH_VERSION, CORE_SHA, &.{0}, 8, 4, 2, 4, "F32", eff_metas);

    var oh = std.ArrayList(u8).init(a);
    defer oh.deinit();
    const ow = oh.writer();
    try ow.print(
        "{{\"alignment_bytes\":256,\"arch_version\":\"{s}\",\"compatible_core_sha256\":\"{s}\",\"d_model\":8,\"fact_dim\":4,\"format_version\":\"{s}\",\"hook_layers\":[0],\"kb_version\":\"kb-gen\",\"kind\":\"{s}\",\"ontology_sha256\":\"{s}\",\"payload_bytes\":{d},\"payload_sha256\":\"{s}\",\"rank_rule\":2,\"router_collision_max_cos\":0.15,\"router_dim\":4,\"weight_dtype\":\"F32\"",
        .{ gen_mod.DEFAULT_ARCH_VERSION, CORE_SHA, if (kind == .full) "dkw-v2" else "dkwp-v2", if (kind == .full) "full" else "delta_patch", "b" ** 64, payload.items.len, psha[0..] },
    );
    if (kind == .full) {
        try ow.print(",\"kb_sha256\":\"{s}\"", .{kb_sha[0..]});
    } else {
        try ow.print(",\"base_kb_sha256\":\"{s}\",\"target_kb_sha256\":\"{s}\"", .{ base_kb_sha.?, kb_sha[0..] });
    }
    try ow.writeAll(",\"shards\":[");
    for (metas.items, 0..) |m, i| {
        if (i > 0) try ow.writeByte(',');
        try ow.print("{{\"num_facts\":{d},\"shard_id\":\"{s}\",\"shard_sha256\":\"{s}\",\"tensor_sha256\":\"{s}\"}}", .{
            m.num_facts, m.shard_id, m.shard_sha256[0..], m.tensor_sha256[0..],
        });
    }
    try ow.writeAll("],\"tombstone_shard_ids\":[],\"all_shard_ids\":[");
    for (all_ids, 0..) |id, i| {
        if (i > 0) try ow.writeByte(',');
        try ow.print("\"{s}\"", .{id});
    }
    try ow.writeAll("]}");
    const o_rem = (12 + oh.items.len) % dkw.ALIGNMENT_BYTES;
    if (o_rem != 0) try oh.appendNTimes(' ', dkw.ALIGNMENT_BYTES - o_rem);

    var pkg = std.ArrayList(u8).init(a);
    errdefer pkg.deinit();
    try pkg.appendSlice(if (kind == .full) dkw.MAGIC_FULL else dkw.MAGIC_PATCH);
    var hl_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &hl_le, @intCast(oh.items.len), .little);
    try pkg.appendSlice(&hl_le);
    try pkg.appendSlice(oh.items);
    try pkg.appendSlice(payload.items);
    return .{ .bytes = try pkg.toOwnedSlice(), .kb_sha = kb_sha, .metas = try metas.toOwnedSlice() };
}

fn makePatchFor2Dirty(
    a: std.mem.Allocator,
    all_ids: []const []const u8,
    base_metas: []const dkw.ShardMetaSummary,
    base_kb_sha: []const u8,
    seed0: u32,
    seed1: u32,
) !struct { bytes: []u8, kb_sha: [64]u8, merged_metas: []dkw.ShardMetaSummary } {
    const dirty_ids = [_][]const u8{ all_ids[0], all_ids[1] };
    const dirty_seeds = [_]u32{ seed0, seed1 };
    const probe = try buildNShardPkg(a, .full, &dirty_ids, &dirty_seeds, null, null, &dirty_ids);
    defer a.free(probe.bytes);
    defer a.free(probe.metas);

    const merged = try a.dupe(dkw.ShardMetaSummary, base_metas);
    errdefer a.free(merged);
    merged[0] = probe.metas[0];
    merged[1] = probe.metas[1];
    const p = try buildNShardPkg(a, .delta_patch, &dirty_ids, &dirty_seeds, base_kb_sha, merged, all_ids);
    a.free(p.metas);
    return .{ .bytes = p.bytes, .kb_sha = p.kb_sha, .merged_metas = merged };
}

test "dynareason_gen 128-shard CoW >= 98%, switch < 5ms, O(1) rollback < 0.5ms, and fail-closed" {
    const a = std.testing.allocator;
    const N: usize = 128;
    var ids = try a.alloc([]u8, N);
    var id_views = try a.alloc([]const u8, N);
    var seeds = try a.alloc(u32, N);
    defer {
        for (ids) |s| a.free(s);
        a.free(ids);
        a.free(id_views);
        a.free(seeds);
    }
    for (0..N) |i| {
        ids[i] = try std.fmt.allocPrint(a, "sh_{d:0>3}", .{i});
        id_views[i] = ids[i];
        seeds[i] = @intCast(i + 1);
    }

    const full = try buildNShardPkg(a, .full, id_views, seeds, null, null, id_views);
    defer a.free(full.bytes);
    defer a.free(full.metas);

    const cuda = @import("ffi/cuda.zig");
    var ctx_opt: ?*cuda.CudaCtx = null;
    if (!build_options.cpu_only) ctx_opt = try cuda.init(0);
    defer if (!build_options.cpu_only and ctx_opt != null) cuda.destroy(ctx_opt.?);

    const mgr = try gen_mod.initManager(a, ctx_opt, 0, DIMS);
    defer gen_mod.deinitManager(mgr);

    const r1 = try gen_mod.reloadPackageBytes(mgr, full.bytes, CORE_SHA);
    try std.testing.expectEqual(@as(u64, 1), r1.new_gen_id);
    try std.testing.expectEqual(@as(usize, N), r1.total_shards);

    const g1 = gen_mod.acquireActiveGen(mgr);
    defer gen_mod.releaseGen(g1);
    const untouched_ptr = g1.shards[42];

    // Incremental .dkwp v2 modifying ONLY 2 of 128 shards
    const p1 = try makePatchFor2Dirty(a, id_views, full.metas, full.kb_sha[0..], 9001, 9002);
    defer a.free(p1.bytes);
    defer a.free(p1.merged_metas);

    // Dry-run nginx -t validate must NOT alter active_gen
    const val = try gen_mod.validatePackageBytes(mgr, p1.bytes, CORE_SHA);
    try std.testing.expect(val.probe_ok);
    try std.testing.expectEqual(@as(usize, 2), val.dirty_shards);
    try std.testing.expectEqual(@as(usize, 126), val.reused_shards);
    try std.testing.expect(val.cow_reuse_ratio >= 0.98);
    const check_g = gen_mod.acquireActiveGen(mgr);
    try std.testing.expectEqual(@as(u64, 1), check_g.gen_id);
    gen_mod.releaseGen(check_g);

    // Fail-closed: tampered patch leaves active_gen untouched
    const bad = try a.dupe(u8, p1.bytes);
    defer a.free(bad);
    bad[bad.len - 1] ^= 0xff;
    try std.testing.expectError(error.PayloadShaMismatch, gen_mod.reloadPackageBytes(mgr, bad, CORE_SHA));
    try std.testing.expectEqual(@as(u64, 1), mgr.reload_fail_total);

    // Real incremental reload: CoW >= 98%, exact SharedGpuShard pointer reuse, switch < 5ms!
    const r2 = try gen_mod.reloadPackageBytes(mgr, p1.bytes, CORE_SHA);
    try std.testing.expectEqual(@as(u64, 2), r2.new_gen_id);
    try std.testing.expectEqual(@as(usize, 2), r2.dirty_shards);
    try std.testing.expectEqual(@as(usize, 126), r2.reused_shards);
    try std.testing.expect(r2.cow_reuse_ratio >= 0.98);
    try std.testing.expect(r2.switch_ms < 5.0);
    try std.testing.expectEqual(@as(u32, 1), r2.old_gen_inflight); // g1 still pinned above!

    const g2 = gen_mod.acquireActiveGen(mgr);
    try std.testing.expectEqual(untouched_ptr, g2.shards[42]);
    try std.testing.expectEqual(untouched_ptr.dev_slab, g2.shards[42].dev_slab);
    gen_mod.releaseGen(g2);

    // O(1) rollback < 0.5 ms
    const rb = try gen_mod.rollbackToGen(mgr, 1, null);
    try std.testing.expectEqual(@as(u64, 1), rb.new_gen_id);
    try std.testing.expect(rb.rollback_ms < 0.5);
}

const ReaderCtx = struct {
    mgr: *gen_mod.GenerationManager,
    stop: *std.atomic.Value(bool),
    reads: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
};

fn readerWorker(rc: *ReaderCtx) void {
    while (!rc.stop.load(.acquire)) {
        const g = gen_mod.acquireActiveGen(rc.mgr);
        std.mem.doNotOptimizeAway(g.total_shards);
        if (g.shards.len > 0) std.mem.doNotOptimizeAway(g.shards[0].shard_id.len);
        _ = rc.reads.fetchAdd(1, .monotonic);
        gen_mod.releaseGen(g);
    }
}

test "dynareason_gen ring eviction deferred drain & concurrent multi-thread reload stress" {
    const a = std.testing.allocator;
    const ids = [_][]const u8{ "s0", "s1", "s2", "s3" };
    const seeds = [_]u32{ 1, 2, 3, 4 };
    const full = try buildNShardPkg(a, .full, &ids, &seeds, null, null, &ids);
    defer a.free(full.bytes);
    defer a.free(full.metas);

    const mgr = try gen_mod.initManager(a, null, 0, DIMS);
    defer gen_mod.deinitManager(mgr);
    _ = try gen_mod.reloadPackageBytes(mgr, full.bytes, CORE_SHA);

    // Pin G_1 simulating a long-lived streaming request
    const pinned_g1 = gen_mod.acquireActiveGen(mgr);
    try std.testing.expectEqual(@as(u64, 1), pinned_g1.gen_id);

    var stop = std.atomic.Value(bool).init(false);
    var rctx = ReaderCtx{ .mgr = mgr, .stop = &stop };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, readerWorker, .{&rctx});

    var cur_metas = try a.dupe(dkw.ShardMetaSummary, full.metas);
    defer a.free(cur_metas);
    var cur_kb = full.kb_sha;

    // Push 20 incremental reloads -> forces G_1 eviction out of 16-gen ring while pinned_g1 is live!
    for (0..20) |step| {
        const p = try makePatchFor2Dirty(a, &ids, cur_metas, cur_kb[0..], @intCast(100 + step * 2), @intCast(101 + step * 2));
        defer a.free(p.bytes);
        _ = try gen_mod.reloadPackageBytes(mgr, p.bytes, CORE_SHA);
        a.free(cur_metas);
        cur_metas = p.merged_metas;
        cur_kb = p.kb_sha;
    }

    stop.store(true, .release);
    for (threads) |t| t.join();
    try std.testing.expect(rctx.reads.load(.acquire) > 0);
    try std.testing.expectEqual(@as(usize, gen_mod.MAX_GEN_HISTORY), mgr.ring_len);
    // G_1 was evicted from ring (in_ring=false), yet remains safely alive until pinned_g1 releases!
    try std.testing.expect(!pinned_g1.in_ring.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), pinned_g1.refcount.load(.acquire));
    gen_mod.releaseGen(pinned_g1);
}
