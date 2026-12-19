const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const chat_template = @import("../text/chat_template.zig");
const tool_call = @import("../text/tool_call.zig");
const think_suppressor = @import("../sampling/think_suppressor.zig");
const salt_cache = @import("../cache/salt/root.zig");
const model = @import("../model/root.zig");
const vision_mod = @import("../vision/root.zig");
const metrics = @import("metrics.zig");
const http = @import("http.zig");
const model_pool = @import("model_pool.zig");
const scheduler = @import("scheduler.zig");
const admin_handlers = @import("admin_handlers.zig");
const dynareason_handlers = @import("dynareason_handlers.zig");
const global_review_pass = @import("global_review_pass.zig");

fn parseKbPolicy(s_opt: ?[]const u8) ?model.dynareason_gen.SessionKbPolicy {
    const s = s_opt orelse return null;
    if (std.mem.eql(u8, s, "sticky")) return .sticky;
    if (std.mem.eql(u8, s, "latest")) return .latest;
    return null;
}

pub fn handleConnThread(srv: *scheduler.Server, conn: std.net.Server.Connection) void {
    defer conn.stream.close();
    handleConnection(srv, conn.stream) catch |err| {
        if (err != error.EndOfStream and err != error.ConnectionResetByPeer and err != error.BrokenPipe) {
            std.debug.print("[ORLM] conn error: {}\n", .{err});
        }
    };
}

fn hexVal(ch: u8) ?u8 {
    if (ch >= '0' and ch <= '9') return ch - '0';
    if (ch >= 'a' and ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' and ch <= 'F') return ch - 'A' + 10;
    return null;
}

fn urlDecode(aa: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).init(aa);
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '%' and i + 2 < raw.len) {
            if (hexVal(raw[i + 1])) |hi| {
                if (hexVal(raw[i + 2])) |lo| {
                    try out.append((hi << 4) | lo);
                    i += 3;
                    continue;
                }
            }
        }
        try out.append(raw[i]);
        i += 1;
    }
    return out.items;
}

pub fn handleConnection(srv: *scheduler.Server, stream: std.net.Stream) !void {
    var arena = std.heap.ArenaAllocator.init(srv.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const req = try http.readHttpRequest(aa, stream);

    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        try stream.writeAll("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Cache-Salt, X-Session-Id\r\nConnection: close\r\n\r\n");
        return;
    }

    if (std.mem.eql(u8, req.path, "/health")) {
        try admin_handlers.handleHealth(srv, aa, stream);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/models")) {
        try admin_handlers.handleModelsList(srv, aa, stream);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/models/load")) {
        try admin_handlers.handleModelAdmin(srv, aa, stream, req.body, .load_model);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/models/unload")) {
        try admin_handlers.handleModelAdmin(srv, aa, stream, req.body, .unload_model);
        return;
    }
    if (std.mem.eql(u8, req.path, "/contexts")) {
        try admin_handlers.handleContexts(srv, aa, stream);
        return;
    }
    if (std.mem.eql(u8, req.path, "/sessions")) {
        try admin_handlers.handleSessionsList(srv, aa, stream);
        return;
    }
    if (std.mem.startsWith(u8, req.path, "/sessions/")) {
        const raw_salt = req.path["/sessions/".len..];
        const dec_salt = try urlDecode(aa, raw_salt);
        try admin_handlers.handleSessionDetail(srv, aa, stream, req.method, dec_salt);
        return;
    }
    if (std.mem.eql(u8, req.path, "/metrics")) {
        try admin_handlers.handleMetrics(srv, aa, stream);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/dynareason/validate")) {
        try dynareason_handlers.handleValidate(srv, aa, stream, req.body);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/dynareason/reload")) {
        try dynareason_handlers.handleReload(srv, aa, stream, req.body);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/dynareason/rollback")) {
        try dynareason_handlers.handleRollback(srv, aa, stream, req.body);
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/dynareason/status")) {
        try dynareason_handlers.handleStatus(srv, aa, stream);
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

fn handleTokenize(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const req_model = http.extractModel(obj);
    const model_idx = model_pool.resolveModel(srv.pool, req_model, null) catch {
        try admin_handlers.sendModelNotFound(srv, aa, stream, req_model orelse "");
        return;
    };
    const entry = &srv.pool.models[model_idx];

    const content = if (obj.get("content")) |v| (if (v == .string) v.string else "") else "";
    const parse_spec = if (obj.get("parse_special")) |v| (if (v == .bool) v.bool else true) else true;

    const ids = try tokenizer.encode(entry.tok, aa, content, parse_spec);
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"model\":");
    try std.json.stringify(entry.id, .{}, w);
    try w.writeAll(",\"tokens\":[");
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
    var sp = http.extractSampling(obj);
    if (obj.get("max_tokens") == null and obj.get("max_completion_tokens") == null and obj.get("n_predict") == null and obj.get("max_output_tokens") == null) {
        sp.max_tokens = 16384;
    }
    const req_model = http.extractModel(obj);
    const model_idx = model_pool.resolveModel(srv.pool, req_model, salt) catch {
        try admin_handlers.sendModelNotFound(srv, aa, stream, req_model orelse "");
        return;
    };
    const entry = &srv.pool.models[model_idx];

    var prompt_ids: []i32 = &.{};
    if (obj.get("prompt")) |pv| {
        switch (pv) {
            .string => |s| prompt_ids = try tokenizer.encode(entry.tok, aa, s, true),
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

    const stops = [_]i32{ entry.tok.eos_id, entry.tok.im_end_id };
    var gen_ids = std.ArrayList(i32).init(srv.allocator);
    defer gen_ids.deinit();

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .model_idx = model_idx,
        .prompt_ids = prompt_ids,
        .salt = salt,
        .sp = sp,
        .stops = &stops,
        .endpoint = .completion,
        .out_tokens = &gen_ids,
        .kb_policy_override = parseKbPolicy(http.extractDynareasonPolicy(obj)),
    };
    const st = scheduler.runRequestBlocking(srv, &breq) catch |err| {
        const status = if (err == error.ContextLengthExceeded) "400 Bad Request" else "500 Internal Server Error";
        const em = try std.fmt.allocPrint(aa, "{{\"error\":\"generation failed: {}\",\"max_context_tokens\":{d}}}", .{ err, entry.max_context_tokens });
        try http.sendJson(stream, status, em);
        return;
    };

    var emit_len = gen_ids.items.len;
    if (emit_len > 0 and (gen_ids.items[emit_len - 1] == entry.tok.eos_id or gen_ids.items[emit_len - 1] == entry.tok.im_end_id)) {
        emit_len -= 1;
    }
    const text = try tokenizer.decode(entry.tok, aa, gen_ids.items[0..emit_len]);

    const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / st.prefill_ms else 0.0;
    const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms else 0.0;

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    if (openai_fmt) {
        try w.writeAll("{\"id\":\"cmpl-orlm\",\"object\":\"text_completion\",\"model\":");
        try std.json.stringify(entry.id, .{}, w);
        try w.writeAll(",\"choices\":[{\"index\":0,\"text\":");
        try std.json.stringify(text, .{}, w);
        try w.writeAll(",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":");
        try w.print("{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"model_switch_ms\":{d:.2},\"draft_n\":{d},\"draft_n_accepted\":{d}}}}}", .{
            st.prompt_tokens,     st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens,
            st.prefill_tokens,    st.cached_tokens,    st.prefill_ms,                          pre_tps,
            st.generated_tokens,  st.decode_ms,        dec_tps,                                st.evict_restore_ms,
            breq.model_switch_ms, st.draft_total,      st.draft_accepted,
        });
    } else {
        try w.writeAll("{\"content\":");
        try std.json.stringify(text, .{}, w);
        try w.print(",\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"model_switch_ms\":{d:.2},\"draft_n\":{d},\"draft_n_accepted\":{d}}}}}", .{
            st.prefill_tokens,   st.cached_tokens,     st.prefill_ms,  pre_tps,           st.generated_tokens, st.decode_ms, dec_tps,
            st.evict_restore_ms, breq.model_switch_ms, st.draft_total, st.draft_accepted,
        });
    }
    try http.sendJson(stream, "200 OK", out.items);
}

fn splitThinking(full_text: []const u8, thinking_active: bool) struct { reasoning: []const u8, content: []const u8 } {
    if (thinking_active) {
        if (std.mem.indexOf(u8, full_text, "</think>")) |idx| {
            return .{
                .reasoning = std.mem.trim(u8, full_text[0..idx], " \t\r\n"),
                .content = std.mem.trim(u8, full_text[idx + "</think>".len ..], " \t\r\n"),
            };
        }
    }
    return .{ .reasoning = "", .content = full_text };
}

fn handleChatCompletions(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const salt = http.extractSalt(obj, header_salt);
    var sp = http.extractSampling(obj);
    if (obj.get("max_tokens") == null and obj.get("max_completion_tokens") == null and obj.get("n_predict") == null and obj.get("max_output_tokens") == null) {
        sp.max_tokens = 16384;
    }
    const req_model = http.extractModel(obj);
    const model_idx = model_pool.resolveModel(srv.pool, req_model, salt) catch {
        try admin_handlers.sendModelNotFound(srv, aa, stream, req_model orelse "");
        return;
    };
    const entry = &srv.pool.models[model_idx];

    const do_stream = if (obj.get("stream")) |v| (if (v == .bool) v.bool else false) else false;
    const continue_session = http.extractContinueSession(obj);
    const enable_thinking = if (obj.get("enable_thinking")) |v| (if (v == .bool) v.bool else true) else true;
    const default_effort: []const u8 = if (entry.cfg.is_qwen4) "high" else "medium";
    const reasoning_effort = if (obj.get("reasoning_effort")) |v| (if (v == .string) v.string else default_effort) else default_effort;
    const thinking_active = enable_thinking and !std.mem.eql(u8, reasoning_effort, "off");

    var incoming_msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
    var images_list = std.ArrayList(vision_mod.ImageInput).init(aa);
    if (obj.get("messages")) |mv| {
        if (mv == .array) {
            for (mv.array.items) |item| {
                if (item != .object) continue;
                const mo = item.object;
                const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                const content = if (mo.get("content")) |cv| try vision_mod.openai_mm.parseMessageContent(aa, cv, &images_list) else "";
                const rc: ?[]const u8 = if (mo.get("reasoning_content")) |rv| (if (rv == .string) rv.string else null) else null;
                var tc_json: ?[]const u8 = null;
                if (mo.get("tool_calls")) |tcv| {
                    if (tcv == .array and tcv.array.items.len > 0) {
                        var tcb = std.ArrayList(u8).init(aa);
                        try std.json.stringify(tcv, .{}, tcb.writer());
                        tc_json = tcb.items;
                    }
                }
                try incoming_msgs.append(.{ .role = role, .content = content, .reasoning_content = rc, .tool_calls_json = tc_json });
            }
        }
    }

    const effective_msgs: []const chat_template.ChatMessage = if (continue_session)
        try salt_cache.buildContinuedMessages(srv.pool.salt_store, aa, salt, incoming_msgs.items)
    else
        incoming_msgs.items;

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

    const rendered = try chat_template.applyChatTemplate(aa, effective_msgs, .{
        .enable_thinking = enable_thinking,
        .reasoning_effort = reasoning_effort,
        .tools_raw_json = if (tools_raw.items.len > 0) tools_raw.items else null,
        .add_generation_prompt = true,
        .is_qwen4 = entry.cfg.is_qwen4,
    });
    const prompt_ids = try tokenizer.encode(entry.tok, aa, rendered, true);
    const stops = [_]i32{ entry.tok.eos_id, entry.tok.im_end_id };
    var gen_ids = std.ArrayList(i32).init(srv.allocator);
    defer gen_ids.deinit();

    const kb_pol = parseKbPolicy(http.extractDynareasonPolicy(obj));
    if (do_stream) {
        try streamChatSse(srv, model_idx, entry, aa, stream, prompt_ids, images_list.items, salt, sp, &stops, &gen_ids, thinking_active, incoming_msgs.items, continue_session, kb_pol, tools_raw.items);
        return;
    }

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .model_idx = model_idx,
        .prompt_ids = prompt_ids,
        .images = images_list.items,
        .salt = salt,
        .sp = sp,
        .stops = &stops,
        .endpoint = .chat,
        .out_tokens = &gen_ids,
        .kb_policy_override = kb_pol,
    };
    var st = scheduler.runRequestBlocking(srv, &breq) catch |err| {
        const status = if (err == error.ContextLengthExceeded) "400 Bad Request" else "500 Internal Server Error";
        const em = try std.fmt.allocPrint(aa, "{{\"error\":\"generation failed: {}\",\"max_context_tokens\":{d}}}", .{ err, entry.max_context_tokens });
        try http.sendJson(stream, status, em);
        return;
    };

    var emit_len = gen_ids.items.len;
    if (emit_len > 0 and (gen_ids.items[emit_len - 1] == entry.tok.eos_id or gen_ids.items[emit_len - 1] == entry.tok.im_end_id)) {
        emit_len -= 1;
    }
    const full_text_raw = try tokenizer.decode(entry.tok, aa, gen_ids.items[0..emit_len]);
    const full_text = try global_review_pass.sanitizeUtf8(aa, full_text_raw);
    var parts = splitThinking(full_text, thinking_active);

    const audit = global_review_pass.maybeRunCleanKvAudit(
        srv,
        model_idx,
        entry,
        aa,
        effective_msgs,
        tools_raw.items,
        prompt_ids,
        enable_thinking,
        reasoning_effort,
        sp,
        &stops,
        full_text,
        parts.content,
        st,
    ) catch global_review_pass.AuditResult{};
    if (audit.ran) {
        parts = splitThinking(audit.full_text, thinking_active);
        st = audit.stats;
    }

    salt_cache.recordSessionTurn(
        srv.pool.salt_store,
        salt,
        entry.id,
        incoming_msgs.items,
        parts.content,
        if (parts.reasoning.len > 0) parts.reasoning else null,
        continue_session,
    ) catch {};

    const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / st.prefill_ms else 0.0;
    const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms else 0.0;

    const parsed_tc = if (tools_raw.items.len > 0)
        try tool_call.parseModelToolCalls(aa, parts.content, tools_raw.items)
    else
        tool_call.ParsedOutput{ .clean_content = parts.content, .calls = &.{} };
    const finish_reason: []const u8 = if (parsed_tc.calls.len > 0) "tool_calls" else if (st.generated_tokens >= sp.max_tokens) "length" else "stop";

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion\",\"model\":");
    try std.json.stringify(entry.id, .{}, w);
    try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try std.json.stringify(parsed_tc.clean_content, .{}, w);
    if (parts.reasoning.len > 0) {
        try w.writeAll(",\"reasoning_content\":");
        try std.json.stringify(parts.reasoning, .{}, w);
    }
    if (parsed_tc.calls.len > 0) {
        try w.writeAll(",\"tool_calls\":");
        try tool_call.writeOpenAiToolCallsJson(w, parsed_tc.calls);
    }
    try w.print(
        "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"vision_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d},\"vision_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"vision_n\":{d},\"vision_encode_ms\":{d:.2},\"vision_cache_hits\":{d},\"vision_cache_misses\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},",
        .{
            finish_reason,
            st.prompt_tokens,
            st.generated_tokens,
            st.prompt_tokens + st.generated_tokens,
            st.vision_tokens,
            st.cached_tokens,
            st.vision_tokens,
            st.prefill_tokens,
            st.cached_tokens,
            st.vision_tokens,
            st.vision_encode_ms,
            st.vision_cache_hits,
            st.vision_cache_misses,
            st.prefill_ms,
            pre_tps,
            st.generated_tokens,
            st.decode_ms,
            dec_tps,
        },
    );
    try w.print(
        "\"evict_restore_ms\":{d:.2},\"model_switch_ms\":{d:.2},\"salt_evicted_other\":{},\"salt_restored_from_host\":{},\"salt_restored_from_disk\":{},\"draft_n\":{d},\"draft_n_accepted\":{d},\"avg_draft_len\":{d:.2},\"think_tokens\":{d},\"think_suppressed\":{},\"think_suppress_reason\":\"{s}\",\"loop_triggered_tokens\":{d},\"loop_total_tokens\":{d},\"loop_k2_tokens\":{d},\"loop_struct_tokens\":{d},\"avg_token_margin\":{d:.3},\"avg_token_entropy\":{d:.4},\"dynareason_gen_id\":{d},\"dynareason_kb_sha256\":\"{s}\"}}}}",
        .{
            st.evict_restore_ms,        breq.model_switch_ms, st.salt_evicted_other,                                 st.salt_restored_from_host,
            st.salt_restored_from_disk, st.draft_total,       st.draft_accepted,                                     st.avg_mtp_draft,
            st.think_tokens,            st.think_suppressed,  think_suppressor.reasonName(st.think_suppress_reason), st.loop_triggered_tokens,
            st.loop_total_tokens,       st.loop_k2_tokens,    st.loop_struct_tokens,                                 st.avg_token_margin,
            st.avg_token_entropy,       breq.served_gen_id,   breq.served_kb_sha256[0..],
        },
    );
    try http.sendJson(stream, "200 OK", out.items);
}

fn completeUtf8PrefixLen(buf: []const u8) usize {
    const n = buf.len;
    if (n == 0) return 0;
    const start = if (n > 3) n - 3 else 0;
    var i: usize = n;
    while (i > start) {
        i -= 1;
        const b = buf[i];
        if ((b & 0xC0) != 0x80) {
            const seq_len: usize = if (b < 0x80) 1 else if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
            return if (i + seq_len <= n) n else i;
        }
    }
    return n;
}

fn emitSseDelta(stream: std.net.Stream, ev_buf: *std.ArrayList(u8), model_id: []const u8, field: []const u8, text: []const u8) bool {
    if (text.len == 0) return true;
    ev_buf.clearRetainingCapacity();
    const ew = ev_buf.writer();
    ew.writeAll("data: {\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion.chunk\",\"model\":") catch return false;
    std.json.stringify(model_id, .{}, ew) catch return false;
    ew.print(",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":", .{field}) catch return false;
    std.json.stringify(text, .{}, ew) catch return false;
    ew.writeAll("},\"finish_reason\":null}]}\n\n") catch return false;
    stream.writeAll(ev_buf.items) catch return false;
    return true;
}

fn streamChatSse(
    srv: *scheduler.Server,
    model_idx: usize,
    entry: *const model_pool.ModelEntry,
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    prompt_ids: []const i32,
    images: []const vision_mod.ImageInput,
    salt: ?[]const u8,
    sp: @import("../sampling/sampler.zig").SamplingParams,
    stops: []const i32,
    gen_ids: *std.ArrayList(i32),
    thinking_active: bool,
    incoming_msgs: []const chat_template.ChatMessage,
    continue_session: bool,
    kb_policy_override: ?model.dynareason_gen.SessionKbPolicy,
    tools_raw_json: []const []const u8,
) !void {
    try stream.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n");

    var stream_q = std.ArrayList(i32).init(srv.allocator);
    defer stream_q.deinit();
    var piece_buf = std.ArrayList(u8).init(aa);
    var utf8_pend = std.ArrayList(u8).init(aa);
    var emit_buf = std.ArrayList(u8).init(aa);
    var ev_buf = std.ArrayList(u8).init(aa);
    var tc_filter = tool_call.initStreamFilter(aa);
    const has_tools = tools_raw_json.len > 0;
    var in_think = thinking_active;

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .model_idx = model_idx,
        .prompt_ids = prompt_ids,
        .images = images,
        .salt = salt,
        .sp = sp,
        .stops = stops,
        .endpoint = .chat,
        .out_tokens = gen_ids,
        .stream_q = &stream_q,
        .kb_policy_override = kb_policy_override,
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
                if (tid == entry.tok.eos_id or tid == entry.tok.im_end_id) continue;
                if (tid == entry.tok.think_end_id) {
                    if (utf8_pend.items.len > 0) {
                        const clean = global_review_pass.sanitizeUtf8(aa, utf8_pend.items) catch utf8_pend.items;
                        _ = emitSseDelta(stream, &ev_buf, entry.id, "reasoning_content", clean);
                        utf8_pend.clearRetainingCapacity();
                    }
                    in_think = false;
                    continue;
                }
                piece_buf.clearRetainingCapacity();
                tokenizer.decodeOneInto(entry.tok, tid, &piece_buf) catch {
                    write_failed = true;
                    break;
                };
                if (piece_buf.items.len == 0) continue;
                utf8_pend.appendSlice(piece_buf.items) catch {
                    write_failed = true;
                    break;
                };
                const ready = completeUtf8PrefixLen(utf8_pend.items);
                if (ready == 0) continue;
                const chunk = utf8_pend.items[0..ready];

                if (in_think) {
                    if (!emitSseDelta(stream, &ev_buf, entry.id, "reasoning_content", chunk)) {
                        write_failed = true;
                        break;
                    }
                } else if (has_tools) {
                    tool_call.pushStreamPiece(&tc_filter, chunk, &emit_buf) catch {
                        write_failed = true;
                        break;
                    };
                    if (!emitSseDelta(stream, &ev_buf, entry.id, "content", emit_buf.items)) {
                        write_failed = true;
                        break;
                    }
                } else {
                    if (!emitSseDelta(stream, &ev_buf, entry.id, "content", chunk)) {
                        write_failed = true;
                        break;
                    }
                }
                const rem = utf8_pend.items.len - ready;
                if (rem > 0) std.mem.copyForwards(u8, utf8_pend.items[0..rem], utf8_pend.items[ready..]);
                utf8_pend.shrinkRetainingCapacity(rem);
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

    // Record completed SSE turn into cross-model SaltSession transcript!
    var emit_len = gen_ids.items.len;
    if (emit_len > 0 and (gen_ids.items[emit_len - 1] == entry.tok.eos_id or gen_ids.items[emit_len - 1] == entry.tok.im_end_id)) {
        emit_len -= 1;
    }
    var decoded_content: []const u8 = "";
    if (tokenizer.decode(entry.tok, aa, gen_ids.items[0..emit_len])) |full_text| {
        const parts = splitThinking(full_text, thinking_active);
        decoded_content = parts.content;
        salt_cache.recordSessionTurn(
            srv.pool.salt_store,
            salt,
            entry.id,
            incoming_msgs,
            parts.content,
            if (parts.reasoning.len > 0) parts.reasoning else null,
            continue_session,
        ) catch {};
    } else |_| {}

    if (!write_failed) {
        if (utf8_pend.items.len > 0) {
            const clean = global_review_pass.sanitizeUtf8(aa, utf8_pend.items) catch utf8_pend.items;
            if (in_think) {
                _ = emitSseDelta(stream, &ev_buf, entry.id, "reasoning_content", clean);
            } else if (has_tools) {
                tool_call.pushStreamPiece(&tc_filter, clean, &emit_buf) catch {};
                _ = emitSseDelta(stream, &ev_buf, entry.id, "content", emit_buf.items);
            } else {
                _ = emitSseDelta(stream, &ev_buf, entry.id, "content", clean);
            }
            utf8_pend.clearRetainingCapacity();
        }
        const st = breq.stats;
        var finish_reason: []const u8 = if (st.generated_tokens >= sp.max_tokens) "length" else "stop";
        if (has_tools) {
            if (tc_filter.hold.items.len > 0) {
                _ = emitSseDelta(stream, &ev_buf, entry.id, "content", tc_filter.hold.items);
            }
            if (tc_filter.captured.items.len > 0) {
                const parsed_tc = tool_call.parseModelToolCalls(aa, tc_filter.captured.items, tools_raw_json) catch tool_call.ParsedOutput{ .clean_content = "", .calls = &.{} };
                if (parsed_tc.calls.len > 0) {
                    if (parsed_tc.clean_content.len > 0) {
                        _ = emitSseDelta(stream, &ev_buf, entry.id, "content", parsed_tc.clean_content);
                    }
                    var tbuf = std.ArrayList(u8).init(aa);
                    try tool_call.writeSseToolCallChunks(tbuf.writer(), entry.id, parsed_tc.calls);
                    try stream.writeAll(tbuf.items);
                    finish_reason = "tool_calls";
                } else {
                    _ = emitSseDelta(stream, &ev_buf, entry.id, "content", tc_filter.captured.items);
                }
            } else if (decoded_content.len > 0) {
                const parsed_tc = tool_call.parseModelToolCalls(aa, decoded_content, tools_raw_json) catch tool_call.ParsedOutput{ .clean_content = "", .calls = &.{} };
                if (parsed_tc.calls.len > 0) {
                    var tbuf = std.ArrayList(u8).init(aa);
                    try tool_call.writeSseToolCallChunks(tbuf.writer(), entry.id, parsed_tc.calls);
                    try stream.writeAll(tbuf.items);
                    finish_reason = "tool_calls";
                }
            }
        }
        var fbuf = std.ArrayList(u8).init(aa);
        const fw = fbuf.writer();
        try fw.writeAll("data: {\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion.chunk\",\"model\":");
        try std.json.stringify(entry.id, .{}, fw);
        try fw.print(
            ",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"vision_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d},\"vision_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
            .{ finish_reason, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.vision_tokens, st.cached_tokens, st.vision_tokens },
        );
        try stream.writeAll(fbuf.items);
    }
}

fn handleResponses(srv: *scheduler.Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    const obj = parsed.value.object;
    const prev_id: ?[]const u8 = if (obj.get("previous_response_id")) |v| (if (v == .string and v.string.len > 0) v.string else null) else null;
    const salt = http.extractSalt(obj, header_salt) orelse prev_id;
    const continue_session = http.extractContinueSession(obj) or (prev_id != null);
    var sp = http.extractSampling(obj);
    if (obj.get("max_tokens") == null and obj.get("max_completion_tokens") == null and obj.get("n_predict") == null and obj.get("max_output_tokens") == null) {
        sp.max_tokens = 16384;
    }
    const req_model = http.extractModel(obj);
    const model_idx = model_pool.resolveModel(srv.pool, req_model, salt) catch {
        try admin_handlers.sendModelNotFound(srv, aa, stream, req_model orelse "");
        return;
    };
    const entry = &srv.pool.models[model_idx];

    var incoming_msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
    var images_list = std.ArrayList(vision_mod.ImageInput).init(aa);
    if (obj.get("input")) |iv| {
        switch (iv) {
            .string => |s| try incoming_msgs.append(.{ .role = "user", .content = s }),
            .array => |arr| {
                for (arr.items) |it| {
                    if (it != .object) continue;
                    const ro = it.object;
                    const role = if (ro.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                    const text = if (ro.get("content")) |cv| try vision_mod.openai_mm.parseMessageContent(aa, cv, &images_list) else "";
                    try incoming_msgs.append(.{ .role = role, .content = text });
                }
            },
            else => {},
        }
    }
    const effective_msgs: []const chat_template.ChatMessage = if (continue_session)
        try salt_cache.buildContinuedMessages(srv.pool.salt_store, aa, salt, incoming_msgs.items)
    else
        incoming_msgs.items;

    const rendered = try chat_template.applyChatTemplate(aa, effective_msgs, .{
        .is_qwen4 = entry.cfg.is_qwen4,
    });
    const prompt_ids = try tokenizer.encode(entry.tok, aa, rendered, true);
    const stops = [_]i32{ entry.tok.eos_id, entry.tok.im_end_id };
    var gen_ids = std.ArrayList(i32).init(srv.allocator);
    defer gen_ids.deinit();

    metrics.incInflight(&srv.reg);
    defer metrics.decInflight(&srv.reg);

    var breq = scheduler.BatchRequest{
        .model_idx = model_idx,
        .prompt_ids = prompt_ids,
        .images = images_list.items,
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
    if (emit_len > 0 and (gen_ids.items[emit_len - 1] == entry.tok.eos_id or gen_ids.items[emit_len - 1] == entry.tok.im_end_id)) emit_len -= 1;
    const text = try tokenizer.decode(entry.tok, aa, gen_ids.items[0..emit_len]);

    salt_cache.recordSessionTurn(srv.pool.salt_store, salt, entry.id, incoming_msgs.items, text, null, continue_session) catch {};

    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    try w.writeAll("{\"id\":");
    try std.json.stringify(salt orelse "resp-orlm", .{}, w);
    try w.writeAll(",\"object\":\"response\",\"status\":\"completed\",\"model\":");
    try std.json.stringify(entry.id, .{}, w);
    try w.writeAll(",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
    try std.json.stringify(text, .{}, w);
    try w.print("}}]}}],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"vision_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d},\"vision_tokens\":{d}}}}},\"timings\":{{\"vision_encode_ms\":{d:.2},\"model_switch_ms\":{d:.2},\"evict_restore_ms\":{d:.2}}}}}", .{
        st.prompt_tokens, st.generated_tokens, st.vision_tokens, st.cached_tokens, st.vision_tokens, st.vision_encode_ms, breq.model_switch_ms, st.evict_restore_ms,
    });
    try http.sendJson(stream, "200 OK", out.items);
}
