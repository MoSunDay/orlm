const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const http = @import("../server/http.zig");
const types = @import("types.zig");
const muse_ct = @import("chat_template.zig");
const mtp_loop = @import("mtp_loop.zig");
const global_review = @import("global_review.zig");
const tool_protocol = @import("tool_protocol.zig");
const server_io = @import("server_io.zig");

const MuseServerState = struct {
    allocator: std.mem.Allocator,
    eng: *types.MuseEngine,
    tok: *const tokenizer.Tokenizer,
    model_id: []const u8,
    mu: std.Thread.Mutex = .{},
};

fn jsonF32Field(obj: std.json.ObjectMap, k: []const u8, def: f32) f32 {
    if (obj.get(k)) |v| {
        return switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => def,
        };
    }
    return def;
}

fn jsonUsizeField(obj: std.json.ObjectMap, k: []const u8, def: usize) usize {
    if (obj.get(k)) |v| {
        if (v == .integer and v.integer >= 0) return @intCast(v.integer);
    }
    return def;
}

fn jsonBoolField(obj: std.json.ObjectMap, k: []const u8, def: bool) bool {
    if (obj.get(k)) |v| {
        if (v == .bool) return v.bool;
    }
    return def;
}

fn extractMaxTokens(obj: std.json.ObjectMap) usize {
    if (obj.get("max_tokens")) |v| if (v == .integer and v.integer > 0) return @intCast(v.integer);
    if (obj.get("max_completion_tokens")) |v| if (v == .integer and v.integer > 0) return @intCast(v.integer);
    if (obj.get("max_output_tokens")) |v| if (v == .integer and v.integer > 0) return @intCast(v.integer);
    return 8192;
}

fn handleHealth(srv: *MuseServerState, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    const body = try std.fmt.allocPrint(
        aa,
        "{{\"status\":\"ok\",\"engine\":\"orlm-muse\",\"model\":\"{s}\",\"gpu\":{d},\"mtp_active\":{s},\"mtp_draft\":{d},\"cuda_graph\":{s},\"think_suppress\":{s},\"global_context_review\":{s},\"atem_tools\":true,\"kv_global_cap\":{d}}}",
        .{
            srv.model_id,
            srv.eng.gpu_id,
            if (srv.eng.enable_mtp) "true" else "false",
            srv.eng.mtp_draft_n,
            if (srv.eng.use_cuda_graph) "true" else "false",
            if (srv.eng.enable_think_suppress) "true" else "false",
            if (srv.eng.enable_global_context_review) "true" else "false",
            srv.eng.global_kv_cap,
        },
    );
    try http.sendJson(stream, "200 OK", body);
}

fn handleModels(srv: *MuseServerState, aa: std.mem.Allocator, stream: std.net.Stream) !void {
    const body = try std.fmt.allocPrint(
        aa,
        "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"orlm-muse\"}}]}}",
        .{srv.model_id},
    );
    try http.sendJson(stream, "200 OK", body);
}

fn handleChatCompletions(srv: *MuseServerState, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid JSON\"}");
        return;
    };
    const obj = parsed.value.object;
    const req_data = server_io.parseOpenAiRequestMessages(aa, obj) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid or missing messages\"}");
        return;
    };

    const effort = if (obj.get("reasoning_effort")) |ev| (if (ev == .string) ev.string else "medium") else "medium";
    const req_max_tokens = extractMaxTokens(obj);
    const temp = jsonF32Field(obj, "temperature", 0.0);
    const top_p = jsonF32Field(obj, "top_p", 0.95);
    const top_k = jsonUsizeField(obj, "top_k", 64);
    const do_stream = jsonBoolField(obj, "stream", false);
    const use_mtp = jsonBoolField(obj, "use_mtp", srv.eng.enable_mtp);
    var do_review = jsonBoolField(obj, "global_context_review", srv.eng.enable_global_context_review);
    var do_think_sup = jsonBoolField(obj, "think_suppress", srv.eng.enable_think_suppress);
    var req_think_budget = jsonUsizeField(obj, "think_budget", srv.eng.think_budget);
    if (obj.get("extra_body")) |eb| {
        if (eb == .object) {
            do_review = jsonBoolField(eb.object, "global_context_review", do_review);
            do_think_sup = jsonBoolField(eb.object, "think_suppress", do_think_sup);
            req_think_budget = jsonUsizeField(eb.object, "think_budget", req_think_budget);
        }
    }
    const has_tools = req_data.tools_raw_json.len > 0;

    const rendered = try muse_ct.applyMuseChatTemplate(aa, req_data.msgs, .{
        .reasoning_effort = effort,
        .cutoff_date = "2026-02-28",
        .current_date = null,
        .add_generation_prompt = true,
        .tools_raw_json = if (has_tools) req_data.tools_raw_json else null,
        .tool_names = req_data.tool_names,
    });
    const prompt_ids = try tokenizer.encode(srv.tok, aa, rendered, true);
    if (prompt_ids.len + types.MAX_DFLASH_BLOCK + 32 >= srv.eng.global_kv_cap) {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"prompt exceeds kv_global_cap\"}");
        return;
    }
    const max_tokens = @min(req_max_tokens, srv.eng.global_kv_cap - prompt_ids.len - types.MAX_DFLASH_BLOCK - 16);
    std.debug.print("[MUSE-IN] sse={} prompt={d} max={d} temp={d:.2} tools={d} ts={} rev={}\n", .{
        @intFromBool(do_stream), prompt_ids.len, max_tokens, temp, req_data.tools_raw_json.len, do_think_sup, do_review,
    });

    const created = std.time.timestamp();
    const req_id = try std.fmt.allocPrint(aa, "chatcmpl-muse-{d}", .{std.time.milliTimestamp()});

    srv.mu.lock();
    defer srv.mu.unlock();

    if (do_stream) {
        try stream.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n");
        var sctx = server_io.initSse(aa, stream, srv.tok, srv.model_id, req_id, created, req_data.tools_raw_json);
        const res = try mtp_loop.generateMuse(srv.eng, aa, prompt_ids, .{
            .max_tokens = max_tokens,
            .temperature = temp,
            .top_p = top_p,
            .top_k = top_k,
            .use_mtp = use_mtp,
            .mtp_draft_n = srv.eng.mtp_draft_n,
            .collect_telemetry = do_review,
            .think_suppress = do_think_sup,
            .think_budget = req_think_budget,
            .think_early_gap = srv.eng.think_early_gap,
            .tokenizer = srv.tok,
        }, server_io.sseTokenCallback, &sctx);
        const n_calls = try server_io.finishSse(&sctx, res.stats);
        std.debug.print("[MUSE-REQ] sse=1 prompt={d} ({d:.1}t/s) gen={d} ({d:.2}t/s) thk={d} sup={s} calls={d}\n", .{
            res.stats.prompt_tokens, res.stats.prefillTokPerSec(),                                                                        res.stats.generated_tokens, res.stats.decodeTokPerSec(),
            res.stats.think_tokens,  if (res.stats.think_suppressed) types.suppressReasonName(res.stats.think_suppress_reason) else "no", n_calls,
        });
        return;
    }

    const res = try mtp_loop.generateMuse(srv.eng, aa, prompt_ids, .{
        .max_tokens = max_tokens,
        .temperature = temp,
        .top_p = top_p,
        .top_k = top_k,
        .use_mtp = use_mtp,
        .mtp_draft_n = srv.eng.mtp_draft_n,
        .collect_telemetry = do_review,
        .think_suppress = do_think_sup,
        .think_budget = req_think_budget,
        .think_early_gap = srv.eng.think_early_gap,
        .tokenizer = srv.tok,
    }, null, null);
    var raw_text = try global_review.sanitizeUtf8(aa, try tokenizer.decode(srv.tok, aa, res.tokens));
    var turn = try tool_protocol.parseMuseOutput(aa, raw_text, req_data.tools_raw_json);
    var final_stats = res.stats;
    if (final_stats.think_tokens == 0 and turn.content.len == 0 and turn.calls.len == 0 and turn.reasoning.len > 0) {
        final_stats.think_tokens = res.tokens.len;
    }
    if (do_review) {
        const eff_content = if (turn.calls.len > 0) raw_text else turn.content;
        const rres = try global_review.maybeRunMuseCleanKvReview(srv.eng, srv.tok, aa, .{
            .msgs = req_data.msgs,
            .effort = effort,
            .max_tokens = max_tokens,
            .top_p = top_p,
            .top_k = top_k,
            .use_mtp = use_mtp,
            .has_tools = has_tools,
            .pass1_tokens = res.tokens,
            .pass1_raw = raw_text,
            .pass1_content = eff_content,
            .pass1_stats = final_stats,
            .cfg = .{ .enabled = true },
        });
        if (rres.ran) {
            raw_text = rres.raw_text;
            turn = try tool_protocol.parseMuseOutput(aa, raw_text, req_data.tools_raw_json);
            final_stats = rres.stats;
        }
    }

    std.debug.print("[MUSE-REQ] sse=0 prompt={d} ({d:.1}t/s) gen={d} ({d:.2}t/s) thk={d} sup={s} calls={d} rev={s}\n", .{
        final_stats.prompt_tokens, final_stats.prefillTokPerSec(),                                                                          final_stats.generated_tokens, final_stats.decodeTokPerSec(),
        final_stats.think_tokens,  if (final_stats.think_suppressed) types.suppressReasonName(final_stats.think_suppress_reason) else "no", turn.calls.len,               if (final_stats.review_ran) final_stats.review_kind else "off",
    });
    const out_json = try server_io.writeChatCompletionJson(aa, req_id, created, srv.model_id, turn, final_stats);
    try http.sendJson(stream, "200 OK", out_json);
}

fn handleCompletions(srv: *MuseServerState, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
        try http.sendJson(stream, "400 Bad Request", "{\"error\":\"invalid JSON\"}");
        return;
    };
    const obj = parsed.value.object;
    const prompt_s = if (obj.get("prompt")) |pv| (if (pv == .string) pv.string else "") else "";
    const max_tokens = jsonUsizeField(obj, "max_tokens", 256);
    const temp = jsonF32Field(obj, "temperature", 0.0);
    const use_mtp = jsonBoolField(obj, "use_mtp", srv.eng.enable_mtp);
    const prompt_ids = try tokenizer.encode(srv.tok, aa, prompt_s, true);

    srv.mu.lock();
    defer srv.mu.unlock();
    const res = try mtp_loop.generateMuse(srv.eng, aa, prompt_ids, .{
        .max_tokens = max_tokens,
        .temperature = temp,
        .use_mtp = use_mtp,
        .mtp_draft_n = srv.eng.mtp_draft_n,
    }, null, null);
    const text = try tokenizer.decode(srv.tok, aa, res.tokens);

    var out_buf = std.ArrayList(u8).init(aa);
    var jw = std.json.writeStream(out_buf.writer(), .{});
    try jw.beginObject();
    try jw.objectField("object");
    try jw.write("text_completion");
    try jw.objectField("model");
    try jw.write(srv.model_id);
    try jw.objectField("choices");
    try jw.beginArray();
    try jw.beginObject();
    try jw.objectField("text");
    try jw.write(text);
    try jw.objectField("index");
    try jw.write(@as(u32, 0));
    try jw.endObject();
    try jw.endArray();
    try jw.objectField("timings");
    try jw.write(.{ .predicted_per_second = res.stats.decodeTokPerSec(), .avg_tokens_per_step = res.stats.avgTokensPerStep() });
    try jw.endObject();
    try http.sendJson(stream, "200 OK", out_buf.items);
}

fn handleConnection(srv: *MuseServerState, stream: std.net.Stream) !void {
    defer stream.close();
    var arena = std.heap.ArenaAllocator.init(srv.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const req = try http.readHttpRequest(aa, stream);
    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        try stream.writeAll("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, req.path, "/health")) return handleHealth(srv, aa, stream);
    if (std.mem.eql(u8, req.path, "/v1/models")) return handleModels(srv, aa, stream);
    if (std.mem.eql(u8, req.path, "/v1/chat/completions")) return handleChatCompletions(srv, aa, stream, req.body);
    if (std.mem.eql(u8, req.path, "/v1/completions")) return handleCompletions(srv, aa, stream, req.body);
    try http.sendJson(stream, "404 Not Found", "{\"error\":\"not found\"}");
}

pub fn runMuseServe(
    allocator: std.mem.Allocator,
    eng: *types.MuseEngine,
    tok: *const tokenizer.Tokenizer,
    model_id: []const u8,
    host: []const u8,
    port: u16,
) !void {
    var srv = MuseServerState{ .allocator = allocator, .eng = eng, .tok = tok, .model_id = model_id };
    const addr = try std.net.Address.parseIp4(host, port);
    var listener = try addr.listen(.{ .reuse_address = true });
    defer listener.deinit();
    std.debug.print("[ORLM-MUSE] Listening on http://{s}:{d} (model={s}, mtp={s}, draft={d}, cg={s}, ts={s}, rev={s}, atem=on)\n", .{
        host,
        port,
        model_id,
        if (eng.enable_mtp) "dflash2" else "off",
        eng.mtp_draft_n,
        if (eng.use_cuda_graph) "on" else "off",
        if (eng.enable_think_suppress) "on" else "off",
        if (eng.enable_global_context_review) "on" else "off",
    });
    while (true) {
        const conn = listener.accept() catch continue;
        handleConnection(&srv, conn.stream) catch |err| {
            if (err != error.EndOfStream and err != error.ConnectionResetByPeer and err != error.BrokenPipe) {
                std.debug.print("[ORLM-MUSE] conn error: {}\n", .{err});
            }
        };
    }
}
