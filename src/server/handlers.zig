const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const chat_template = @import("../text/chat_template.zig");
const kv_pool = @import("../cache/kv_pool.zig");
const model = @import("../model/root.zig");
const metrics = @import("metrics.zig");
const http = @import("http.zig");
const scheduler = @import("scheduler.zig");

pub fn handleConnThread(srv: *scheduler.Server, conn: std.net.Server.Connection) void {
    defer conn.stream.close();
    handleConnection(srv, conn.stream) catch |err| {
        if (err != error.EndOfStream and err != error.ConnectionResetByPeer and err != error.BrokenPipe) {
            std.debug.print("[ORLM] conn error: {}\n", .{err});
        }
    };
}

pub fn handleConnection(srv: *scheduler.Server, stream: std.net.Stream) !void {
    var arena = std.heap.ArenaAllocator.init(srv.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const req = try http.readHttpRequest(aa, stream);

    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        try stream.writeAll("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Cache-Salt\r\nConnection: close\r\n\r\n");
        return;
    }

    if (std.mem.eql(u8, req.path, "/health")) {
        const resp = try std.fmt.allocPrint(aa, "{{\"status\":\"ok\",\"max_context_tokens\":{d}}}", .{model.maxContextTokens(srv.engine)});
        try http.sendJson(stream, "200 OK", resp);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/models")) {
        const resp = try std.fmt.allocPrint(aa, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"orlm\",\"max_model_len\":{d}}}]}}", .{
            srv.model_name, model.maxContextTokens(srv.engine),
        });
        try http.sendJson(stream, "200 OK", resp);
        return;
    }
    if (std.mem.eql(u8, req.path, "/contexts")) {
        try handleContexts(srv, aa, stream);
        return;
    }
    if (std.mem.eql(u8, req.path, "/metrics")) {
        try handleMetrics(srv, aa, stream);
        return;
    }
    if (std.mem.eql(u8, req.path, "/tokenize")) {
        try handleTokenize(srv, aa, stream, req.body);
        return;
    }
    if (std.mem.eql(u8, req.path, "/completion") or std.mem.eql(u8, req.path, "/v1/completions")) {
        try handleCompletion(srv, aa, stream, req.body, req.header_salt, std.mem.eql(u8, req.path, "/v1/completions"));
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
        try handleChatCompletions(srv, aa, stream, req.body, req.header_salt);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/responses")) {
        try handleResponses(srv, aa, stream, req.body, req.header_salt);
        return;
    }

    try http.sendJson(stream, "404 Not Found", "{\"error\":\"not found\"}");
}

fn handleContexts(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    srv.engine_mu.lock();
    defer srv.engine_mu.unlock();

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    const sm = &srv.engine.salt_mgr;
    try w.print(
        "{{\"max_context_tokens\":{d},\"max_contexts\":{d},\"active_contexts\":{d},\"gpu_kv_pages_used\":{d},\"gpu_kv_pages_total\":{d},\"host_ram_used_bytes\":{d},\"host_ram_capacity_bytes\":{d},\"disk_used_bytes\":{d},\"total_evictions\":{d},\"total_restores\":{d},\"total_disk_spills\":{d},\"total_disk_restores\":{d},\"total_context_lru_purges\":{d},\"salt_prefix_hits\":{d},\"salt_prefix_tokens_saved\":{d},\"contexts\":[",
        .{
            model.maxContextTokens(srv.engine),
            sm.max_contexts,
            sm.contexts.count(),
            kv_pool.usedCount(sm.main_kv),
            sm.main_kv.max_pages,
            sm.host_arena.used_bytes,
            sm.host_arena.capacity,
            sm.disk_used_bytes,
            sm.stats.total_evictions,
            sm.stats.total_restores,
            sm.stats.total_disk_spills,
            sm.stats.total_disk_restores,
            sm.stats.total_context_lru_purges,
            sm.stats.salt_prefix_hits,
            sm.stats.salt_prefix_tokens_saved,
        },
    );
    var first = true;
    var it = sm.contexts.valueIterator();
    while (it.next()) |cp| {
        const c = cp.*;
        if (!first) try w.writeByte(',');
        first = false;
        const loc_str = switch (c.location) {
            .empty => "empty",
            .gpu_resident => "gpu_resident",
            .host_evicted => "host_evicted",
            .disk_evicted => "disk_evicted",
        };
        try w.print("{{\"salt\":", .{});
        try std.json.stringify(c.salt, .{}, w);
        try w.print(
            ",\"location\":\"{s}\",\"tokens\":{d},\"gpu_pages\":{d},\"host_bytes\":{d},\"disk_bytes\":{d},\"evict_count\":{d},\"restore_count\":{d},\"disk_evict_count\":{d},\"disk_restore_count\":{d}}}",
            .{ loc_str, c.tokens.items.len, c.main_pages.items.len, c.host_span.size + c.ckpt_span.size, c.disk_bytes, c.evict_count, c.restore_count, c.disk_evict_count, c.disk_restore_count },
        );
    }
    try w.writeAll("]}");
    try http.sendJson(stream, "200 OK", out.items);
}

fn handleMetrics(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    const body = try metrics.formatPrometheus(&srv.reg, aa);
    var hdr_buf: [256]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len});
    try stream.writeAll(hdr);
    try stream.writeAll(body);
}

fn handleTokenize(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const content = if (obj.get("content")) |v| (if (v == .string) v.string else "") else "";
    const parse_spec = if (obj.get("parse_special")) |v| (if (v == .bool) v.bool else true) else true;

    const ids = try tokenizer.encode(srv.tok, aa, content, parse_spec);
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"tokens\":[");
    for (ids, 0..) |id, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{d}", .{id});
    }
    try w.writeAll("]}");
    try http.sendJson(stream, "200 OK", out.items);
}

fn handleCompletion(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8, openai_fmt: bool) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const salt = http.extractSalt(obj, header_salt);
    const sp = http.extractSampling(obj);

    var prompt_ids: []i32 = &.{};
    if (obj.get("prompt")) |pv| {
        switch (pv) {
            .string => |s| prompt_ids = try tokenizer.encode(srv.tok, aa, s, true),
            .array => |arr| {
                prompt_ids = try aa.alloc(i32, arr.items.len);
                for (arr.items, 0..) |it, idx| prompt_ids[idx] = @intCast(it.integer);
            },
            else => {},
        }
    }
    if (prompt_ids.len == 0) {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"empty prompt\"}");
        return;
    }

    const stops = [_]i32{ srv.tok.eos_id, srv.tok.im_end_id };
    var gen_ids = std.ArrayList(i32).init(srv.allocator);
    defer gen_ids.deinit();

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .prompt_ids = prompt_ids,
        .salt = salt,
        .sp = sp,
        .stops = &stops,
        .endpoint = .completion,
        .out_tokens = &gen_ids,
    };
    const st = scheduler.runRequestBlocking(srv, &breq) catch |err| {
        const status = if (err == error.ContextLengthExceeded) "400 Bad Request" else "500 Internal Server Error";
        const em = try std.fmt.allocPrint(aa, "{{\"error\":\"generation failed: {}\",\"max_context_tokens\":{d}}}", .{ err, model.maxContextTokens(srv.engine) });
        try http.sendJson(stream, status, em);
        return;
    };

    var emit_len = gen_ids.items.len;
    if (emit_len > 0 and (gen_ids.items[emit_len - 1] == srv.tok.eos_id or gen_ids.items[emit_len - 1] == srv.tok.im_end_id)) {
        emit_len -= 1;
    }
    const text = try tokenizer.decode(srv.tok, aa, gen_ids.items[0..emit_len]);

    const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / st.prefill_ms else 0.0;
    const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms else 0.0;

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    if (openai_fmt) {
        try w.writeAll("{\"id\":\"cmpl-orlm\",\"object\":\"text_completion\",\"model\":");
        try std.json.stringify(srv.model_name, .{}, w);
        try w.writeAll(",\"choices\":[{\"index\":0,\"text\":");
        try std.json.stringify(text, .{}, w);
        try w.writeAll(",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":");
        try w.print("{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"draft_n\":{d},\"draft_n_accepted\":{d}}}}}", .{
            st.prompt_tokens,    st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens,
            st.prefill_tokens,   st.cached_tokens,    st.prefill_ms,                          pre_tps,
            st.generated_tokens, st.decode_ms,        dec_tps,                                st.evict_restore_ms,
            st.draft_total,      st.draft_accepted,
        });
    } else {
        try w.writeAll("{\"content\":");
        try std.json.stringify(text, .{}, w);
        try w.print(",\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"draft_n\":{d},\"draft_n_accepted\":{d}}}}}", .{
            st.prefill_tokens,   st.cached_tokens, st.prefill_ms,     pre_tps, st.generated_tokens, st.decode_ms, dec_tps,
            st.evict_restore_ms, st.draft_total,   st.draft_accepted,
        });
    }
    try http.sendJson(stream, "200 OK", out.items);
}

fn parseMessageContent(aa: std.mem.Allocator, cv: std.json.Value) ![]const u8 {
    return switch (cv) {
        .string => |s| s,
        .array => |parts| blk: {
            var cbuf = std.ArrayList(u8).init(aa);
            for (parts.items) |p| {
                if (p == .object) {
                    if (p.object.get("text")) |tv| {
                        if (tv == .string) try cbuf.appendSlice(tv.string);
                    }
                }
            }
            break :blk cbuf.items;
        },
        else => "",
    };
}

fn handleChatCompletions(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const salt = http.extractSalt(obj, header_salt);
    const sp = http.extractSampling(obj);
    const do_stream = if (obj.get("stream")) |v| (if (v == .bool) v.bool else false) else false;
    const enable_thinking = if (obj.get("enable_thinking")) |v| (if (v == .bool) v.bool else true) else true;
    const default_effort: []const u8 = if (srv.engine.cfg.is_qwen4) "high" else "medium";
    const reasoning_effort = if (obj.get("reasoning_effort")) |v| (if (v == .string) v.string else default_effort) else default_effort;
    const thinking_active = enable_thinking and !std.mem.eql(u8, reasoning_effort, "off");

    var msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
    if (obj.get("messages")) |mv| {
        if (mv == .array) {
            for (mv.array.items) |item| {
                if (item != .object) continue;
                const mo = item.object;
                const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                const content = if (mo.get("content")) |cv| try parseMessageContent(aa, cv) else "";
                const rc: ?[]const u8 = if (mo.get("reasoning_content")) |rv| (if (rv == .string) rv.string else null) else null;
                try msgs.append(.{ .role = role, .content = content, .reasoning_content = rc });
            }
        }
    }

    var tools_raw = std.ArrayList([]const u8).init(aa);
    if (obj.get("tools")) |tv| {
        if (tv == .array) {
            for (tv.array.items) |titem| {
                var tb = std.ArrayList(u8).init(aa);
                try std.json.stringify(titem, .{}, tb.writer());
                try tools_raw.append(tb.items);
            }
        }
    }

    const rendered = try chat_template.applyChatTemplate(aa, msgs.items, .{
        .enable_thinking = enable_thinking,
        .reasoning_effort = reasoning_effort,
        .tools_raw_json = if (tools_raw.items.len > 0) tools_raw.items else null,
        .add_generation_prompt = true,
        .is_qwen4 = srv.engine.cfg.is_qwen4,
    });
    const prompt_ids = try tokenizer.encode(srv.tok, aa, rendered, true);
    const stops = [_]i32{ srv.tok.eos_id, srv.tok.im_end_id };
    var gen_ids = std.ArrayList(i32).init(srv.allocator);
    defer gen_ids.deinit();

    if (do_stream) {
        try streamChatSse(srv, aa, stream, prompt_ids, salt, sp, &stops, &gen_ids, thinking_active);
        return;
    }

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .prompt_ids = prompt_ids,
        .salt = salt,
        .sp = sp,
        .stops = &stops,
        .endpoint = .chat,
        .out_tokens = &gen_ids,
    };
    const st = scheduler.runRequestBlocking(srv, &breq) catch |err| {
        const status = if (err == error.ContextLengthExceeded) "400 Bad Request" else "500 Internal Server Error";
        const em = try std.fmt.allocPrint(aa, "{{\"error\":\"generation failed: {}\",\"max_context_tokens\":{d}}}", .{ err, model.maxContextTokens(srv.engine) });
        try http.sendJson(stream, status, em);
        return;
    };

    var emit_len = gen_ids.items.len;
    if (emit_len > 0 and (gen_ids.items[emit_len - 1] == srv.tok.eos_id or gen_ids.items[emit_len - 1] == srv.tok.im_end_id)) {
        emit_len -= 1;
    }
    const full_text = try tokenizer.decode(srv.tok, aa, gen_ids.items[0..emit_len]);

    var reasoning_str: []const u8 = "";
    var content_str: []const u8 = full_text;
    if (thinking_active) {
        if (std.mem.indexOf(u8, full_text, "</think>")) |idx| {
            reasoning_str = std.mem.trim(u8, full_text[0..idx], " \t\r\n");
            content_str = std.mem.trim(u8, full_text[idx + "</think>".len ..], " \t\r\n");
        }
    }

    const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / st.prefill_ms else 0.0;
    const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms else 0.0;

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion\",\"model\":");
    try std.json.stringify(srv.model_name, .{}, w);
    try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try std.json.stringify(content_str, .{}, w);
    if (reasoning_str.len > 0) {
        try w.writeAll(",\"reasoning_content\":");
        try std.json.stringify(reasoning_str, .{}, w);
    }
    try w.print(
        "}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"salt_evicted_other\":{},\"salt_restored_from_host\":{},\"salt_restored_from_disk\":{},\"draft_n\":{d},\"draft_n_accepted\":{d},\"avg_draft_len\":{d:.2}}}}}",
        .{
            st.prompt_tokens,      st.generated_tokens,        st.prompt_tokens + st.generated_tokens, st.cached_tokens,
            st.prefill_tokens,     st.cached_tokens,           st.prefill_ms,                          pre_tps,
            st.generated_tokens,   st.decode_ms,               dec_tps,                                st.evict_restore_ms,
            st.salt_evicted_other, st.salt_restored_from_host, st.salt_restored_from_disk,             st.draft_total,
            st.draft_accepted,     st.avg_mtp_draft,
        },
    );
    try http.sendJson(stream, "200 OK", out.items);
}

fn streamChatSse(
    srv: *scheduler.Server,
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    prompt_ids: []const i32,
    salt: ?[]const u8,
    sp: @import("../sampling/sampler.zig").SamplingParams,
    stops: []const i32,
    gen_ids: *std.ArrayList(i32),
    thinking_active: bool,
) !void {
    try stream.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n");

    var stream_q = std.ArrayList(i32).init(srv.allocator);
    defer stream_q.deinit();
    var piece_buf = std.ArrayList(u8).init(aa);
    var ev_buf = std.ArrayList(u8).init(aa);
    var in_think = thinking_active;

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .prompt_ids = prompt_ids,
        .salt = salt,
        .sp = sp,
        .stops = stops,
        .endpoint = .chat,
        .out_tokens = gen_ids,
        .stream_q = &stream_q,
    };
    try scheduler.submitRequest(srv, &breq);

    var sent_idx: usize = 0;
    var write_failed = false;
    var drain_buf = std.ArrayList(i32).init(aa);
    while (true) {
        drain_buf.clearRetainingCapacity();
        breq.mu.lock();
        while (sent_idx >= stream_q.items.len and !breq.done) {
            breq.cond.wait(&breq.mu);
        }
        if (sent_idx < stream_q.items.len) {
            drain_buf.appendSlice(stream_q.items[sent_idx..]) catch {};
            sent_idx = stream_q.items.len;
        }
        const is_done = breq.done;
        breq.mu.unlock();

        if (!write_failed) {
            for (drain_buf.items) |tid| {
                if (tid == srv.tok.eos_id or tid == srv.tok.im_end_id) continue;
                if (tid == srv.tok.think_end_id) {
                    in_think = false;
                    continue;
                }
                piece_buf.clearRetainingCapacity();
                tokenizer.decodeOneInto(srv.tok, tid, &piece_buf) catch {
                    write_failed = true;
                    break;
                };
                if (piece_buf.items.len == 0) continue;

                ev_buf.clearRetainingCapacity();
                const ew = ev_buf.writer();
                const field = if (in_think) "reasoning_content" else "content";
                ew.print("data: {{\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":", .{ srv.model_name, field }) catch {
                    write_failed = true;
                    break;
                };
                std.json.stringify(piece_buf.items, .{}, ew) catch {
                    write_failed = true;
                    break;
                };
                ew.writeAll("},\"finish_reason\":null}]}\n\n") catch {
                    write_failed = true;
                    break;
                };
                stream.writeAll(ev_buf.items) catch {
                    write_failed = true;
                    break;
                };
            }
            if (write_failed) {
                breq.mu.lock();
                breq.cancelled = true;
                breq.mu.unlock();
            }
        }
        if (is_done) break;
    }

    if (breq.err != null) {
        stream.writeAll("data: [DONE]\n\n") catch {};
        return;
    }
    if (!write_failed) {
        const st = breq.stats;
        const final_chunk = try std.fmt.allocPrint(
            aa,
            "data: {{\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
            .{ srv.model_name, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens },
        );
        try stream.writeAll(final_chunk);
    }
}

fn handleResponses(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const salt = http.extractSalt(obj, header_salt);
    const sp = http.extractSampling(obj);

    var msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
    if (obj.get("input")) |iv| {
        switch (iv) {
            .string => |s| try msgs.append(.{ .role = "user", .content = s }),
            .array => |arr| {
                for (arr.items) |it| {
                    if (it != .object) continue;
                    const ro = it.object;
                    const role = if (ro.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                    const text = if (ro.get("content")) |cv| try parseMessageContent(aa, cv) else "";
                    try msgs.append(.{ .role = role, .content = text });
                }
            },
            else => {},
        }
    }
    const rendered = try chat_template.applyChatTemplate(aa, msgs.items, .{
        .is_qwen4 = srv.engine.cfg.is_qwen4,
    });
    const prompt_ids = try tokenizer.encode(srv.tok, aa, rendered, true);
    const stops = [_]i32{ srv.tok.eos_id, srv.tok.im_end_id };
    var gen_ids = std.ArrayList(i32).init(srv.allocator);
    defer gen_ids.deinit();

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .prompt_ids = prompt_ids,
        .salt = salt,
        .sp = sp,
        .stops = &stops,
        .endpoint = .responses,
        .out_tokens = &gen_ids,
    };
    const st = scheduler.runRequestBlocking(srv, &breq) catch |err| {
        const em = try std.fmt.allocPrint(aa, "{{\"error\":\"{}\"}}", .{err});
        try http.sendJson(stream, "500 Internal Server Error", em);
        return;
    };

    var emit_len = gen_ids.items.len;
    if (emit_len > 0 and (gen_ids.items[emit_len - 1] == srv.tok.eos_id or gen_ids.items[emit_len - 1] == srv.tok.im_end_id)) emit_len -= 1;
    const text = try tokenizer.decode(srv.tok, aa, gen_ids.items[0..emit_len]);

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"id\":\"resp-orlm\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
    try std.json.stringify(text, .{}, w);
    try w.print("}}]}}],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}}}}}}", .{
        st.prompt_tokens, st.generated_tokens, st.cached_tokens,
    });
    try http.sendJson(stream, "200 OK", out.items);
}
