const std = @import("std");
const model = @import("../model/root.zig");
const gen_mod = model.dynareason_gen;
const http = @import("http.zig");
const model_pool = @import("model_pool.zig");
const scheduler = @import("scheduler.zig");

var g_sighup_count = std.atomic.Value(u32).init(0);

fn onSighup(_: i32) callconv(.C) void {
    _ = g_sighup_count.fetchAdd(1, .release);
}

fn resolveBank(srv: *scheduler.Server, model_name_opt: ?[]const u8) !*model.dynareason_bank.DynareasonBank {
    const midx = model_pool.resolveModel(srv.pool, model_name_opt, null) catch srv.pool.default_model_idx;
    const eng = srv.pool.models[midx].engine orelse return error.ModelNotLoaded;
    return eng.dynareason orelse return error.DynareasonNotEnabled;
}

fn resolveFirstBank(srv: *scheduler.Server) ?*model.dynareason_bank.DynareasonBank {
    for (srv.pool.models) |m| {
        if (m.engine) |e| {
            if (e.dynareason) |dr| return dr;
        }
    }
    return null;
}

fn jsonOptStr(obj: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    if (obj.get(k)) |v| {
        if (v == .string and v.string.len > 0) return v.string;
    }
    return null;
}

fn extractPkgPath(obj: std.json.ObjectMap) ?[]const u8 {
    return jsonOptStr(obj, "path") orelse jsonOptStr(obj, "dkw_path") orelse jsonOptStr(obj, "dkwp_path");
}

fn readPkgBytes(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fs.cwd().readFileAlloc(allocator, path, 1024 * 1024 * 1024);
}

pub fn handleValidate(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"valid\":false,\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const bank = resolveBank(srv, http.extractModel(obj)) catch |err| {
        const msg = try std.fmt.allocPrint(aa, "{{\"valid\":false,\"error\":\"{s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, "400 Bad Request", msg);
        return;
    };
    const path = extractPkgPath(obj) orelse {
        try http.sendJson(stream, "400 Bad Request", "{\"valid\":false,\"error\":\"missing path\"}");
        return;
    };
    const core_ov = jsonOptStr(obj, "compatible_core_sha256");
    const raw = readPkgBytes(aa, path) catch |err| {
        const msg = try std.fmt.allocPrint(aa, "{{\"valid\":false,\"error\":\"read failed: {s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, "400 Bad Request", msg);
        return;
    };
    const rep = gen_mod.validatePackageBytes(bank.gen_mgr, raw, core_ov) catch |err| {
        const msg = try std.fmt.allocPrint(aa, "{{\"valid\":false,\"error\":\"{s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, "400 Bad Request", msg);
        return;
    };

    var out = std.ArrayList(u8).init(aa);
    try out.writer().print(
        "{{\"valid\":true,\"kind\":\"{s}\",\"kb_sha256\":\"{s}\",\"base_kb_sha256\":\"{s}\",\"total_shards\":{d},\"dirty_shards\":{d},\"reused_shards\":{d},\"tombstoned_shards\":{d},\"cow_reuse_ratio\":{d:.6},\"router_collision_max_cos\":{d:.6},\"probe_ok\":{}}}",
        .{
            @tagName(rep.kind),    rep.kb_sha256[0..],  rep.base_kb_sha256[0..],
            rep.total_shards,      rep.dirty_shards,    rep.reused_shards,
            rep.tombstoned_shards, rep.cow_reuse_ratio, rep.router_collision_max_cos,
            rep.probe_ok,
        },
    );
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn handleReload(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const bank = resolveBank(srv, http.extractModel(obj)) catch |err| {
        const msg = try std.fmt.allocPrint(aa, "{{\"error\":\"{s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, "400 Bad Request", msg);
        return;
    };
    const path = extractPkgPath(obj) orelse {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"missing path\"}");
        return;
    };
    const core_ov = jsonOptStr(obj, "compatible_core_sha256");
    const raw = readPkgBytes(aa, path) catch |err| {
        const msg = try std.fmt.allocPrint(aa, "{{\"error\":\"read failed: {s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, "400 Bad Request", msg);
        return;
    };
    const rep = gen_mod.reloadPackageBytes(bank.gen_mgr, raw, core_ov) catch |err| {
        const status = if (err == error.CudaAllocFailed or err == error.OutOfMemory) "500 Internal Server Error" else "400 Bad Request";
        const msg = try std.fmt.allocPrint(aa, "{{\"status\":\"rejected\",\"error\":\"{s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, status, msg);
        return;
    };

    var out = std.ArrayList(u8).init(aa);
    try out.writer().print(
        "{{\"status\":\"reloaded\",\"kind\":\"{s}\",\"old_gen_id\":{d},\"new_gen_id\":{d},\"old_kb_sha256\":\"{s}\",\"new_kb_sha256\":\"{s}\",\"total_shards\":{d},\"dirty_shards\":{d},\"reused_shards\":{d},\"cow_reuse_ratio\":{d:.6},\"dma_ms\":{d:.3},\"switch_ms\":{d:.4},\"old_gen_inflight\":{d}}}",
        .{
            @tagName(rep.kind),     rep.old_gen_id,         rep.new_gen_id,
            rep.old_kb_sha256[0..], rep.new_kb_sha256[0..], rep.total_shards,
            rep.dirty_shards,       rep.reused_shards,      rep.cow_reuse_ratio,
            rep.dma_ms,             rep.switch_ms,          rep.old_gen_inflight,
        },
    );
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn handleRollback(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
    var target_gen: ?u64 = null;
    var target_sha: ?[]const u8 = null;
    var req_model: ?[]const u8 = null;
    if (body.len > 0) {
        const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
            try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
            return;
        };
        if (parsed.value == .object) {
            const obj = parsed.value.object;
            req_model = http.extractModel(obj);
            if (obj.get("gen_id")) |v| {
                if (v == .integer and v.integer >= 0) target_gen = @intCast(v.integer);
            }
            target_sha = jsonOptStr(obj, "kb_sha256");
        }
    }
    const bank = resolveBank(srv, req_model) catch |err| {
        const msg = try std.fmt.allocPrint(aa, "{{\"error\":\"{s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, "400 Bad Request", msg);
        return;
    };
    const rep = gen_mod.rollbackToGen(bank.gen_mgr, target_gen, target_sha) catch |err| {
        const status = if (err == error.GenerationNotFound) "404 Not Found" else "400 Bad Request";
        const msg = try std.fmt.allocPrint(aa, "{{\"error\":\"{s}\"}}", .{@errorName(err)});
        try http.sendJson(stream, status, msg);
        return;
    };

    var out = std.ArrayList(u8).init(aa);
    try out.writer().print(
        "{{\"status\":\"rolled_back\",\"old_gen_id\":{d},\"new_gen_id\":{d},\"kb_sha256\":\"{s}\",\"rollback_ms\":{d:.4}}}",
        .{ rep.old_gen_id, rep.new_gen_id, rep.kb_sha256[0..], rep.rollback_ms },
    );
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn handleStatus(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    const bank_opt = resolveFirstBank(srv);
    if (bank_opt == null) {
        try http.sendJson(stream, "200 OK", "{\"enabled\":false,\"active_gen_id\":0,\"history\":[]}");
        return;
    }
    const mgr = bank_opt.?.gen_mgr;
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();

    mgr.pin_mu.lock();
    defer mgr.pin_mu.unlock();
    const cur = mgr.active_gen.?;
    try w.print(
        "{{\"enabled\":true,\"active_gen_id\":{d},\"active_kb_sha256\":\"{s}\",\"active_experts\":{d},\"active_inflight\":{d},\"session_policy\":\"{s}\",\"reload_ok_total\":{d},\"reload_fail_total\":{d},\"rollback_total\":{d},\"sighup_reloads_total\":{d},\"last_dma_ms\":{d:.3},\"last_switch_ms\":{d:.4},\"last_cow_reuse_ratio\":{d:.6},\"watch_dir\":",
        .{
            cur.gen_id,                   cur.kb_sha256[0..],  cur.total_shards,      gen_mod.inflightCount(cur),
            @tagName(mgr.session_policy), mgr.reload_ok_total, mgr.reload_fail_total, mgr.rollback_total,
            mgr.sighup_reloads_total,     mgr.last_dma_ms,     mgr.last_switch_ms,    mgr.last_cow_reuse_ratio,
        },
    );
    if (mgr.watch_dir) |wd| try std.json.stringify(wd, .{}, w) else try w.writeAll("null");
    try w.writeAll(",\"history\":[");
    for (0..mgr.ring_len) |i| {
        const g = mgr.ring[i].?;
        if (i > 0) try w.writeByte(',');
        try w.print(
            "{{\"gen_id\":{d},\"kb_sha256\":\"{s}\",\"num_experts\":{d},\"dirty_shards\":{d},\"reused_shards\":{d},\"cow_reuse_ratio\":{d:.6},\"refcount\":{d},\"inflight\":{d},\"created_at_ms\":{d}}}",
            .{
                g.gen_id,          g.kb_sha256[0..],          g.total_shards,           g.dirty_shards,  g.reused_shards,
                g.cow_reuse_ratio, g.refcount.load(.acquire), gen_mod.inflightCount(g), g.created_at_ms,
            },
        );
    }
    try w.writeAll("]}");
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn appendPrometheusMetrics(srv: *scheduler.Server, w: anytype) !void {
    const bank = resolveFirstBank(srv) orelse return;
    const mgr = bank.gen_mgr;
    mgr.pin_mu.lock();
    const cur = mgr.active_gen.?;
    const active_id = cur.gen_id;
    const active_exp = cur.total_shards;
    const active_inf = gen_mod.inflightCount(cur);
    const ring_n = mgr.ring_len;
    const ok_n = mgr.reload_ok_total;
    const err_n = mgr.reload_fail_total;
    const rb_n = mgr.rollback_total;
    const hup_n = mgr.sighup_reloads_total;
    const cow_r = mgr.last_cow_reuse_ratio;
    const dma_ms = mgr.last_dma_ms;
    const sw_ms = mgr.last_switch_ms;
    mgr.pin_mu.unlock();

    try w.print(
        \\# HELP orlm_dynareason_active_gen_id Active Ontology-MoE expert generation ID.
        \\# TYPE orlm_dynareason_active_gen_id gauge
        \\orlm_dynareason_active_gen_id {d}
        \\# HELP orlm_dynareason_active_experts Active mounted Ontology-MoE expert shard count.
        \\# TYPE orlm_dynareason_active_experts gauge
        \\orlm_dynareason_active_experts {d}
        \\# HELP orlm_dynareason_active_inflight In-flight requests pinned to active generation.
        \\# TYPE orlm_dynareason_active_inflight gauge
        \\orlm_dynareason_active_inflight {d}
        \\# HELP orlm_dynareason_ring_generations Live generations retained in rollback ring.
        \\# TYPE orlm_dynareason_ring_generations gauge
        \\orlm_dynareason_ring_generations {d}
        \\# HELP orlm_dynareason_reloads_total Total DynaReason hot reload attempts by status.
        \\# TYPE orlm_dynareason_reloads_total counter
        \\orlm_dynareason_reloads_total{{status="ok"}} {d}
        \\orlm_dynareason_reloads_total{{status="error"}} {d}
        \\# HELP orlm_dynareason_rollbacks_total Total O(1) DynaReason rollbacks.
        \\# TYPE orlm_dynareason_rollbacks_total counter
        \\orlm_dynareason_rollbacks_total {d}
        \\# HELP orlm_dynareason_sighup_reloads_total Total SIGHUP-triggered hot reloads.
        \\# TYPE orlm_dynareason_sighup_reloads_total counter
        \\orlm_dynareason_sighup_reloads_total {d}
        \\# HELP orlm_dynareason_last_cow_reuse_ratio CoW GPU shard reuse ratio of most recent reload.
        \\# TYPE orlm_dynareason_last_cow_reuse_ratio gauge
        \\orlm_dynareason_last_cow_reuse_ratio {d:.6}
        \\# HELP orlm_dynareason_last_dma_ms DMA upload duration in milliseconds of most recent reload.
        \\# TYPE orlm_dynareason_last_dma_ms gauge
        \\orlm_dynareason_last_dma_ms {d:.4}
        \\# HELP orlm_dynareason_last_switch_ms Atomic pointer switch duration in milliseconds.
        \\# TYPE orlm_dynareason_last_switch_ms gauge
        \\orlm_dynareason_last_switch_ms {d:.4}
        \\
    , .{ active_id, active_exp, active_inf, ring_n, ok_n, err_n, rb_n, hup_n, cow_r, dma_ms, sw_ms });
}

fn findNewestCandidateInDir(allocator: std.mem.Allocator, dir_path: []const u8) !?[]u8 {
    var dir = std.fs.cwd().openDir(dir_path, .{ .iterate = true }) catch return null;
    defer dir.close();
    var best_name: ?[]u8 = null;
    errdefer if (best_name) |b| allocator.free(b);
    var best_mtime: i128 = std.math.minInt(i128);
    var it = dir.iterate();
    while (try it.next()) |ent| {
        if (ent.kind != .file) continue;
        const is_dkw = std.mem.endsWith(u8, ent.name, ".dkw") or std.mem.endsWith(u8, ent.name, ".dkwp");
        if (!is_dkw) continue;
        const st = dir.statFile(ent.name) catch continue;
        if (st.mtime > best_mtime or (st.mtime == best_mtime and (best_name == null or std.mem.lessThan(u8, best_name.?, ent.name)))) {
            best_mtime = st.mtime;
            if (best_name) |old| allocator.free(old);
            best_name = try allocator.dupe(u8, ent.name);
        }
    }
    const bn = best_name orelse return null;
    defer allocator.free(bn);
    return try std.fs.path.join(allocator, &.{ dir_path, bn });
}

fn runSighupReload(srv: *scheduler.Server) void {
    const bank = resolveFirstBank(srv) orelse return;
    const mgr = bank.gen_mgr;
    const a = srv.allocator;
    const cand: ?[]u8 = if (mgr.watch_dir) |wd|
        (findNewestCandidateInDir(a, wd) catch null)
    else if (mgr.last_dkw_path) |lp|
        (a.dupe(u8, lp) catch null)
    else
        null;
    const path = cand orelse {
        std.debug.print("[ORLM-DynaReason] SIGHUP received but no watch_dir/dkw candidate found\n", .{});
        return;
    };
    defer a.free(path);
    const raw = readPkgBytes(a, path) catch |err| {
        std.debug.print("[ORLM-DynaReason] SIGHUP read failed ({s}): {s}\n", .{ path, @errorName(err) });
        return;
    };
    defer a.free(raw);
    const rep = gen_mod.reloadPackageBytes(mgr, raw, null) catch |err| {
        std.debug.print("[ORLM-DynaReason] SIGHUP reload rejected ({s}): {s} (active gen untouched)\n", .{ path, @errorName(err) });
        return;
    };
    mgr.sighup_reloads_total += 1;
    std.debug.print("[ORLM-DynaReason] SIGHUP reloaded {s}: gen {d}->{d} reused={d}/{d} ({d:.2}%) dma={d:.2}ms switch={d:.3}ms\n", .{
        path,                        rep.old_gen_id, rep.new_gen_id, rep.reused_shards, rep.total_shards,
        rep.cow_reuse_ratio * 100.0, rep.dma_ms,     rep.switch_ms,
    });
}

fn sighupWatcherThread(srv: *scheduler.Server) void {
    var seen: u32 = g_sighup_count.load(.acquire);
    while (true) {
        std.time.sleep(50 * std.time.ns_per_ms);
        const now = g_sighup_count.load(.acquire);
        if (now != seen) {
            seen = now;
            runSighupReload(srv);
        }
    }
}

pub fn installSighupWatcher(srv: *scheduler.Server) void {
    const act = std.posix.Sigaction{
        .handler = .{ .handler = onSighup },
        .mask = std.posix.empty_sigset,
        .flags = std.posix.SA.RESTART,
    };
    std.posix.sigaction(std.posix.SIG.HUP, &act, null);
    const th = std.Thread.spawn(.{}, sighupWatcherThread, .{srv}) catch return;
    th.detach();
}
