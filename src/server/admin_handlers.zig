const std = @import("std");
const salt_cache = @import("../cache/salt/root.zig");
const metrics = @import("metrics.zig");
const http = @import("http.zig");
const model_pool = @import("model_pool.zig");
const scheduler = @import("scheduler.zig");
const dynareason_handlers = @import("dynareason_handlers.zig");

fn locToStr(loc: salt_cache.ContextLocation) []const u8 {
    return switch (loc) {
        .empty => "empty",
        .gpu_resident => "gpu_resident",
        .host_evicted => "host_evicted",
        .disk_evicted => "disk_evicted",
    };
}

pub fn handleHealth(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    const snap = model_pool.capturePoolSnapshot(srv.pool);
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();

    {
        srv.pool.meta_mu.lock();
        defer srv.pool.meta_mu.unlock();

        var active_model: []const u8 = srv.pool.models[srv.pool.default_model_idx].id;
        for (srv.pool.models) |m| {
            if (m.residency == .gpu_resident) {
                active_model = m.id;
                break;
            }
        }

        try w.print("{{\"status\":\"ok\",\"max_context_tokens\":{d},\"active_model\":", .{snap.max_context_tokens});
        try std.json.stringify(active_model, .{}, w);
        try w.writeAll(",\"loaded_models\":[");
        var first_l = true;
        for (srv.pool.models) |m| {
            if (m.residency == .gpu_resident) {
                if (!first_l) try w.writeByte(',');
                first_l = false;
                try std.json.stringify(m.id, .{}, w);
            }
        }
        try w.writeAll("],\"ram_models\":[");
        var first_r = true;
        for (srv.pool.models) |m| {
            if (m.residency == .ram_cached) {
                if (!first_r) try w.writeByte(',');
                first_r = false;
                try std.json.stringify(m.id, .{}, w);
            }
        }
        try w.print("],\"total_models\":{d},\"active_sessions\":{d}}}", .{ srv.pool.models.len, snap.cross_model_sessions });
    }
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn handleModelsList(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();

    {
        srv.pool.meta_mu.lock();
        defer srv.pool.meta_mu.unlock();

        try w.writeAll("{\"object\":\"list\",\"data\":[");
        for (srv.pool.models, 0..) |m, idx| {
            if (idx > 0) try w.writeByte(',');
            const st_str = if (m.residency == .gpu_resident) "gpu_resident" else "ram_cached";
            try w.writeAll("{\"id\":");
            try std.json.stringify(m.id, .{}, w);
            try w.print(",\"object\":\"model\",\"owned_by\":\"orlm\",\"max_model_len\":{d},\"status\":\"{s}\",\"arch\":", .{
                m.max_context_tokens, st_str,
            });
            try std.json.stringify(m.cfg.arch, .{}, w);
            try w.print(",\"weight_bytes\":{d},\"in_host_ram\":{},\"load_count\":{d},\"last_load_ms\":{d:.2},\"last_dma_ms\":{d:.2},\"gpus\":[", .{
                m.weight_bytes, m.image != null, m.load_count, m.last_load_ms, m.last_dma_ms,
            });
            for (m.gpu_ids[0..m.n_gpus], 0..) |gid, gi| {
                if (gi > 0) try w.writeByte(',');
                try w.print("{d}", .{gid});
            }
            try w.writeAll("]}");
        }
        try w.writeAll("]}");
    }
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn handleModelAdmin(
    srv: *scheduler.Server,
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    body: []const u8,
    action: scheduler.AdminAction,
) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const req_model = http.extractModel(obj) orelse {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"missing model field\"}");
        return;
    };
    const model_idx = model_pool.resolveModel(srv.pool, req_model, null) catch {
        try sendModelNotFound(srv, aa, stream, req_model);
        return;
    };

    const res = scheduler.runAdminBlocking(srv, action, model_idx) catch |err| {
        const status = if (err == error.ModelNotSwappable) "400 Bad Request" else "500 Internal Server Error";
        const msg = try std.fmt.allocPrint(aa, "{{\"error\":\"model admin action failed: {}\"}}", .{err});
        try http.sendJson(stream, status, msg);
        return;
    };

    const m = &srv.pool.models[model_idx];
    srv.pool.meta_mu.lock();
    const max_ctx = m.max_context_tokens;
    srv.pool.meta_mu.unlock();
    const act_str = if (action == .load_model) "gpu_resident" else "ram_cached";
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"status\":\"");
    try w.writeAll(act_str);
    try w.writeAll("\",\"model\":");
    try std.json.stringify(m.id, .{}, w);
    try w.print(",\"switch_ms\":{d:.2},\"evicted_salt_contexts\":{d},\"max_context_tokens\":{d}}}", .{
        res.switch_ms, res.evicted, max_ctx,
    });
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn sendModelNotFound(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, requested: []const u8) !void {
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"error\":\"model not found\",\"requested\":");
    try std.json.stringify(requested, .{}, w);
    try w.writeAll(",\"available_models\":[");
    for (srv.pool.models, 0..) |m, idx| {
        if (idx > 0) try w.writeByte(',');
        try std.json.stringify(m.id, .{}, w);
    }
    try w.writeAll("]}");
    try http.sendJson(stream, "404 Not Found", out.items);
}

pub fn handleContexts(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    const snap = model_pool.capturePoolSnapshot(srv.pool);
    const store = srv.pool.salt_store;

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();

    {
        store.mu.lock();
        defer store.mu.unlock();

        try w.print(
            "{{\"max_context_tokens\":{d},\"max_contexts\":{d},\"active_contexts\":{d},\"active_sessions\":{d},\"cross_model_switches\":{d},\"gpu_kv_pages_used\":{d},\"gpu_kv_pages_total\":{d},\"host_ram_used_bytes\":{d},\"host_ram_capacity_bytes\":{d},\"disk_used_bytes\":{d},\"total_evictions\":{d},\"total_restores\":{d},\"total_disk_spills\":{d},\"total_disk_restores\":{d},\"total_context_lru_purges\":{d},\"salt_prefix_hits\":{d},\"salt_prefix_tokens_saved\":{d},\"contexts\":[",
            .{
                snap.max_context_tokens,
                store.max_contexts,
                salt_cache.session.countModelContextsLocked(store),
                store.sessions.count(),
                store.stats.total_cross_model_switches,
                snap.gpu_kv_pages_used,
                snap.gpu_kv_pages_total,
                store.host_arena.used_bytes,
                store.host_arena.capacity,
                store.disk_used_bytes,
                store.stats.total_evictions,
                store.stats.total_restores,
                store.stats.total_disk_spills,
                store.stats.total_disk_restores,
                store.stats.total_context_lru_purges,
                store.stats.salt_prefix_hits,
                store.stats.salt_prefix_tokens_saved,
            },
        );
        var first = true;
        var sit = store.sessions.valueIterator();
        while (sit.next()) |sp| {
            const sess = sp.*;
            var cit = sess.model_ctxs.valueIterator();
            while (cit.next()) |cp| {
                const c = cp.*;
                if (!first) try w.writeByte(',');
                first = false;
                try w.writeAll("{\"salt\":");
                try std.json.stringify(c.salt, .{}, w);
                try w.writeAll(",\"model\":");
                try std.json.stringify(c.model_id, .{}, w);
                try w.print(
                    ",\"location\":\"{s}\",\"tokens\":{d},\"gpu_pages\":{d},\"host_bytes\":{d},\"disk_bytes\":{d},\"evict_count\":{d},\"restore_count\":{d},\"disk_evict_count\":{d},\"disk_restore_count\":{d}}}",
                    .{ locToStr(c.location), c.tokens.items.len, c.main_pages.items.len, c.host_span.size + c.ckpt_span.size, c.disk_bytes, c.evict_count, c.restore_count, c.disk_evict_count, c.disk_restore_count },
                );
            }
        }
        try w.writeAll("],\"sessions\":[");
        var first_s = true;
        var sit2 = store.sessions.valueIterator();
        while (sit2.next()) |sp| {
            const sess = sp.*;
            if (!first_s) try w.writeByte(',');
            first_s = false;
            try writeSessionSummaryJson(w, sess, false);
        }
        try w.writeAll("]}");
    }
    try http.sendJson(stream, "200 OK", out.items);
}

fn writeSessionSummaryJson(w: anytype, sess: *const salt_cache.SaltSession, include_messages: bool) !void {
    try w.writeAll("{\"salt\":");
    try std.json.stringify(sess.salt, .{}, w);
    try w.writeAll(",\"last_model\":");
    if (sess.last_model) |lm| try std.json.stringify(lm, .{}, w) else try w.writeAll("null");
    try w.print(",\"model_switches\":{d},\"total_turns\":{d},\"message_count\":{d},\"created_at_ms\":{d},\"last_access_ms\":{d},\"models\":[", .{
        sess.model_switches, sess.total_turns, sess.messages.items.len, sess.created_at_ms, sess.last_access_ms,
    });
    var first_m = true;
    var cit = sess.model_ctxs.valueIterator();
    while (cit.next()) |cp| {
        const c = cp.*;
        if (!first_m) try w.writeByte(',');
        first_m = false;
        try w.writeAll("{\"model\":");
        try std.json.stringify(c.model_id, .{}, w);
        try w.print(",\"location\":\"{s}\",\"tokens\":{d},\"host_bytes\":{d},\"disk_bytes\":{d},\"evict_count\":{d},\"restore_count\":{d}}}", .{
            locToStr(c.location), c.tokens.items.len, c.host_span.size + c.ckpt_span.size, c.disk_bytes, c.evict_count, c.restore_count,
        });
    }
    try w.writeAll("]");
    if (include_messages) {
        try w.writeAll(",\"switches\":[");
        for (sess.switches.items, 0..) |sw, idx| {
            if (idx > 0) try w.writeByte(',');
            try w.writeAll("{\"from_model\":");
            try std.json.stringify(sw.from_model, .{}, w);
            try w.writeAll(",\"to_model\":");
            try std.json.stringify(sw.to_model, .{}, w);
            try w.print(",\"turn_index\":{d},\"timestamp_ms\":{d}}}", .{ sw.turn_index, sw.timestamp_ms });
        }
        try w.writeAll("],\"messages\":[");
        for (sess.messages.items, 0..) |msg, idx| {
            if (idx > 0) try w.writeByte(',');
            try w.writeAll("{\"role\":");
            try std.json.stringify(msg.role, .{}, w);
            try w.writeAll(",\"content\":");
            try std.json.stringify(msg.content, .{}, w);
            if (msg.reasoning_content) |rc| {
                try w.writeAll(",\"reasoning_content\":");
                try std.json.stringify(rc, .{}, w);
            }
            if (msg.model_id) |mid| {
                try w.writeAll(",\"model\":");
                try std.json.stringify(mid, .{}, w);
            }
            try w.print(",\"timestamp_ms\":{d}}}", .{msg.timestamp_ms});
        }
        try w.writeAll("]");
    }
    try w.writeByte('}');
}

pub fn handleSessionsList(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    const store = srv.pool.salt_store;
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();

    {
        store.mu.lock();
        defer store.mu.unlock();

        try w.print("{{\"total_sessions\":{d},\"total_cross_model_switches\":{d},\"sessions\":[", .{
            store.sessions.count(), store.stats.total_cross_model_switches,
        });
        var first = true;
        var it = store.sessions.valueIterator();
        while (it.next()) |sp| {
            if (!first) try w.writeByte(',');
            first = false;
            try writeSessionSummaryJson(w, sp.*, false);
        }
        try w.writeAll("]}");
    }
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn handleSessionDetail(
    srv: *scheduler.Server,
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    method: []const u8,
    salt_raw: []const u8,
) !void {
    const store = srv.pool.salt_store;
    if (std.mem.eql(u8, method, "DELETE")) {
        const res = salt_cache.deleteSession(store, salt_raw);
        switch (res) {
            .deleted => try http.sendJson(stream, "200 OK", "{\"status\":\"deleted\"}"),
            .not_found => try http.sendJson(stream, "404 Not Found", "{\"error\":\"session not found\"}"),
            .busy => try http.sendJson(stream, "409 Conflict", "{\"error\":\"session has gpu_resident context; unload model or wait first\"}"),
        }
        return;
    }

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    var found = false;
    {
        store.mu.lock();
        defer store.mu.unlock();
        if (store.sessions.get(salt_raw)) |sess| {
            try writeSessionSummaryJson(w, sess, true);
            found = true;
        }
    }
    if (!found) {
        try http.sendJson(stream, "404 Not Found", "{\"error\":\"session not found\"}");
        return;
    }
    try http.sendJson(stream, "200 OK", out.items);
}

pub fn handleMetrics(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    metrics.updateSnapshot(&srv.reg, model_pool.capturePoolSnapshot(srv.pool));
    const base_body = try metrics.formatPrometheus(&srv.reg, aa);
    var full = std.ArrayList(u8).init(aa);
    try full.appendSlice(base_body);
    try dynareason_handlers.appendPrometheusMetrics(srv, full.writer());
    const body = full.items;
    var hdr_buf: [256]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len});
    try stream.writeAll(hdr);
    try stream.writeAll(body);
}
