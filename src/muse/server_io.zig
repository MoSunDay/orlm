const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const ct = @import("../text/chat_template.zig");
const tool_call = @import("../text/tool_call.zig");
const types = @import("types.zig");
const tool_protocol = @import("tool_protocol.zig");
const global_review = @import("global_review.zig");

pub const ParsedChatReq = struct {
    msgs: []ct.ChatMessage,
    tool_names: []?[]const u8,
    tools_raw_json: [][]const u8,
};

fn extractMessageText(aa: std.mem.Allocator, content_val: std.json.Value) ![]const u8 {
    switch (content_val) {
        .string => |s| return s,
        .array => |arr| {
            var out = std.ArrayList(u8).init(aa);
            for (arr.items) |part| {
                if (part == .object) {
                    if (part.object.get("text")) |tv| {
                        if (tv == .string) try out.appendSlice(tv.string);
                    }
                }
            }
            return out.items;
        },
        else => return "",
    }
}

pub fn parseOpenAiRequestMessages(aa: std.mem.Allocator, obj: std.json.ObjectMap) !ParsedChatReq {
    const msgs_val = obj.get("messages") orelse return error.MissingMessages;
    if (msgs_val != .array) return error.InvalidMessages;
    const n = msgs_val.array.items.len;

    var msgs = try aa.alloc(ct.ChatMessage, n);
    var tool_names = try aa.alloc(?[]const u8, n);
    var tc_id_map = std.StringHashMap([]const u8).init(aa);

    for (msgs_val.array.items, 0..) |mv, idx| {
        const mo = mv.object;
        const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        const content = if (mo.get("content")) |cv| try extractMessageText(aa, cv) else "";
        const reasoning = if (mo.get("reasoning_content")) |rc|
            (if (rc == .string) rc.string else null)
        else if (mo.get("reasoning")) |rc2|
            (if (rc2 == .string) rc2.string else null)
        else
            null;

        var tc_json: ?[]const u8 = null;
        if (mo.get("tool_calls")) |tcv| {
            if (tcv == .array and tcv.array.items.len > 0) {
                var jbuf = std.ArrayList(u8).init(aa);
                try std.json.stringify(tcv, .{}, jbuf.writer());
                tc_json = jbuf.items;
                for (tcv.array.items) |it| {
                    if (it != .object) continue;
                    const cid = if (it.object.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                    const fn_o = if (it.object.get("function")) |fv| (if (fv == .object) fv.object else it.object) else it.object;
                    const fname = if (fn_o.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    if (cid.len > 0 and fname.len > 0) try tc_id_map.put(cid, fname);
                }
            }
        }

        var tname: ?[]const u8 = null;
        if (std.mem.eql(u8, role, "tool")) {
            if (mo.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) tname = nv.string;
            }
            if (tname == null) {
                if (mo.get("tool_call_id")) |cidv| {
                    if (cidv == .string and cidv.string.len > 0) {
                        tname = tc_id_map.get(cidv.string) orelse cidv.string;
                    }
                }
            }
        }

        msgs[idx] = .{ .role = role, .content = content, .reasoning_content = reasoning, .tool_calls_json = tc_json };
        tool_names[idx] = tname;
    }

    var tools_list = std.ArrayList([]const u8).init(aa);
    if (obj.get("tools")) |tv| {
        if (tv == .array) {
            for (tv.array.items) |it| {
                var jbuf = std.ArrayList(u8).init(aa);
                try std.json.stringify(it, .{}, jbuf.writer());
                try tools_list.append(jbuf.items);
            }
        }
    }

    return .{ .msgs = msgs, .tool_names = tool_names, .tools_raw_json = tools_list.items };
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

const ATEM_OPEN = "<atem:function_calls>";

fn trailingAtemPrefixLen(buf: []const u8) usize {
    const max_len = @min(buf.len, ATEM_OPEN.len - 1);
    var n: usize = max_len;
    while (n > 0) : (n -= 1) {
        if (std.mem.eql(u8, buf[buf.len - n ..], ATEM_OPEN[0..n])) return n;
    }
    return 0;
}

const SsePhase = enum(u8) { header, self_think, content, tool_capture };

pub const MuseSseState = struct {
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    tok: *const tokenizer.Tokenizer,
    model_id: []const u8,
    req_id: []const u8,
    created: i64,
    tools_raw_json: []const []const u8,
    eom_id: i32 = 200007,
    eot_id: i32 = 200008,
    start_id: i32 = 200022,
    msg_id: i32 = 200023,
    phase: SsePhase = .header,
    hdr_buf: std.ArrayList(u8),
    utf8_pend: std.ArrayList(u8),
    hold: std.ArrayList(u8),
    tool_raw: std.ArrayList(u8),
    ev_buf: std.ArrayList(u8),
    failed: bool = false,
};

pub fn initSse(
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    tok: *const tokenizer.Tokenizer,
    model_id: []const u8,
    req_id: []const u8,
    created: i64,
    tools_raw_json: []const []const u8,
) MuseSseState {
    return .{
        .aa = aa,
        .stream = stream,
        .tok = tok,
        .model_id = model_id,
        .req_id = req_id,
        .created = created,
        .tools_raw_json = tools_raw_json,
        .hdr_buf = std.ArrayList(u8).init(aa),
        .utf8_pend = std.ArrayList(u8).init(aa),
        .hold = std.ArrayList(u8).init(aa),
        .tool_raw = std.ArrayList(u8).init(aa),
        .ev_buf = std.ArrayList(u8).init(aa),
    };
}

fn emitSseDelta(s: *MuseSseState, field: []const u8, text: []const u8) void {
    if (s.failed or text.len == 0) return;
    s.ev_buf.clearRetainingCapacity();
    const w = s.ev_buf.writer();
    w.print("data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{ s.req_id, s.created }) catch {
        s.failed = true;
        return;
    };
    std.json.stringify(s.model_id, .{}, w) catch {
        s.failed = true;
        return;
    };
    w.print(",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":", .{field}) catch {
        s.failed = true;
        return;
    };
    std.json.stringify(text, .{}, w) catch {
        s.failed = true;
        return;
    };
    w.writeAll("},\"finish_reason\":null}]}\n\n") catch {
        s.failed = true;
        return;
    };
    s.stream.writeAll(s.ev_buf.items) catch {
        s.failed = true;
    };
}

fn flushContentHold(s: *MuseSseState, flush_all: bool) void {
    if (s.hold.items.len == 0) return;
    if (s.tools_raw_json.len > 0) {
        if (std.mem.indexOf(u8, s.hold.items, ATEM_OPEN)) |idx| {
            emitSseDelta(s, "content", s.hold.items[0..idx]);
            s.tool_raw.appendSlice("<|start|>assistant to=tool<|message|>") catch {};
            s.tool_raw.appendSlice(s.hold.items[idx..]) catch {};
            s.hold.clearRetainingCapacity();
            s.phase = .tool_capture;
            return;
        }
        const keep = if (flush_all) @as(usize, 0) else trailingAtemPrefixLen(s.hold.items);
        const safe_len = s.hold.items.len - keep;
        if (safe_len > 0) {
            emitSseDelta(s, "content", s.hold.items[0..safe_len]);
            if (keep > 0) std.mem.copyForwards(u8, s.hold.items[0..keep], s.hold.items[safe_len..]);
            s.hold.shrinkRetainingCapacity(keep);
        }
    } else {
        emitSseDelta(s, "content", s.hold.items);
        s.hold.clearRetainingCapacity();
    }
}

fn flushPendingChannel(s: *MuseSseState) void {
    if (s.utf8_pend.items.len > 0) {
        const clean = global_review.sanitizeUtf8(s.aa, s.utf8_pend.items) catch s.utf8_pend.items;
        if (s.phase == .self_think) {
            emitSseDelta(s, "reasoning_content", clean);
        } else if (s.phase == .content) {
            s.hold.appendSlice(clean) catch {};
        } else if (s.phase == .tool_capture) {
            s.tool_raw.appendSlice(clean) catch {};
        }
        s.utf8_pend.clearRetainingCapacity();
    }
    if (s.phase == .content) flushContentHold(s, true);
}

pub fn sseTokenCallback(ctx_ptr: ?*anyopaque, tok_id: i32) void {
    const s: *MuseSseState = @ptrCast(@alignCast(ctx_ptr.?));
    if (s.failed or tok_id == s.eot_id or tok_id == 200001) return;

    if (tok_id == s.eom_id) {
        flushPendingChannel(s);
        if (s.phase == .tool_capture) s.tool_raw.appendSlice("<|eom|>") catch {};
        s.phase = .header;
        s.hdr_buf.clearRetainingCapacity();
        return;
    }
    if (s.phase == .header) {
        if (tok_id == s.start_id) {
            s.hdr_buf.clearRetainingCapacity();
            return;
        }
        if (tok_id == s.msg_id) {
            const hdr = std.mem.trim(u8, s.hdr_buf.items, " \t\r\n");
            const recip = if (std.mem.indexOf(u8, hdr, "to=")) |ti| std.mem.trim(u8, hdr[ti + 3 ..], " \t\r\n") else "user";
            s.hdr_buf.clearRetainingCapacity();
            if (std.mem.eql(u8, recip, "self")) {
                s.phase = .self_think;
            } else if (s.tools_raw_json.len > 0 and !std.mem.eql(u8, recip, "user") and !std.mem.eql(u8, recip, "commentary")) {
                s.phase = .tool_capture;
                s.tool_raw.appendSlice("<|start|>assistant to=") catch {};
                s.tool_raw.appendSlice(recip) catch {};
                s.tool_raw.appendSlice("<|message|>") catch {};
            } else {
                s.phase = .content;
            }
            return;
        }
        tokenizer.decodeOneInto(s.tok, tok_id, &s.hdr_buf) catch {};
        return;
    }

    var piece = std.ArrayList(u8).init(s.aa);
    tokenizer.decodeOneInto(s.tok, tok_id, &piece) catch {
        s.failed = true;
        return;
    };
    if (piece.items.len == 0) return;
    s.utf8_pend.appendSlice(piece.items) catch {
        s.failed = true;
        return;
    };
    const ready = completeUtf8PrefixLen(s.utf8_pend.items);
    if (ready == 0) return;
    const chunk = s.utf8_pend.items[0..ready];
    if (s.phase == .self_think) {
        emitSseDelta(s, "reasoning_content", chunk);
    } else if (s.phase == .tool_capture) {
        s.tool_raw.appendSlice(chunk) catch {};
    } else {
        s.hold.appendSlice(chunk) catch {};
        flushContentHold(s, false);
    }
    const rem = s.utf8_pend.items.len - ready;
    if (rem > 0) std.mem.copyForwards(u8, s.utf8_pend.items[0..rem], s.utf8_pend.items[ready..]);
    s.utf8_pend.shrinkRetainingCapacity(rem);
}

pub fn finishSse(s: *MuseSseState, stats: types.MuseGenStats) !usize {
    if (s.failed) return 0;
    flushPendingChannel(s);
    var finish_reason: []const u8 = if (stats.hit_max_tokens) "length" else "stop";
    var n_calls: usize = 0;
    if (s.tool_raw.items.len > 0) {
        const clean_raw = try global_review.sanitizeUtf8(s.aa, s.tool_raw.items);
        const parsed = try tool_protocol.parseMuseOutput(s.aa, clean_raw, s.tools_raw_json);
        if (parsed.calls.len > 0) {
            var tbuf = std.ArrayList(u8).init(s.aa);
            try tool_call.writeSseToolCallChunks(tbuf.writer(), s.model_id, parsed.calls);
            try s.stream.writeAll(tbuf.items);
            finish_reason = "tool_calls";
            n_calls = parsed.calls.len;
        } else if (parsed.content.len > 0) {
            emitSseDelta(s, "content", parsed.content);
        }
    }
    const done_chunk = try std.fmt.allocPrint(
        s.aa,
        "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_n\":{d},\"predicted_n\":{d},\"prompt_per_second\":{d:.2},\"predicted_per_second\":{d:.2},\"mtp_active\":{s},\"mtp_accept_rate\":{d:.4},\"avg_tokens_per_step\":{d:.2},\"think_tokens\":{d},\"think_suppressed\":{s},\"think_suppress_reason\":\"{s}\"}}}}\n\ndata: [DONE]\n\n",
        .{
            s.req_id,
            s.created,
            s.model_id,
            finish_reason,
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prompt_tokens + stats.generated_tokens,
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prefillTokPerSec(),
            stats.decodeTokPerSec(),
            if (stats.mtp_active) "true" else "false",
            stats.acceptRate(),
            stats.avgTokensPerStep(),
            stats.think_tokens,
            if (stats.think_suppressed) "true" else "false",
            types.suppressReasonName(stats.think_suppress_reason),
        },
    );
    s.stream.writeAll(done_chunk) catch {};
    return n_calls;
}

pub fn writeChatCompletionJson(
    aa: std.mem.Allocator,
    req_id: []const u8,
    created: i64,
    model_id: []const u8,
    turn: tool_protocol.MuseParsedTurn,
    stats: types.MuseGenStats,
) ![]u8 {
    var out = std.ArrayList(u8).init(aa);
    const w = out.writer();
    const finish_reason: []const u8 = if (turn.calls.len > 0) "tool_calls" else if (stats.hit_max_tokens) "length" else "stop";
    try w.print("{{\"id\":\"{s}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{ req_id, created });
    try std.json.stringify(model_id, .{}, w);
    try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try std.json.stringify(turn.content, .{}, w);
    if (turn.reasoning.len > 0) {
        try w.writeAll(",\"reasoning_content\":");
        try std.json.stringify(turn.reasoning, .{}, w);
    }
    if (turn.calls.len > 0) {
        try w.writeAll(",\"tool_calls\":");
        try tool_call.writeOpenAiToolCallsJson(w, turn.calls);
    }
    try w.print(
        "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_n\":{d},\"predicted_n\":{d},\"prompt_ms\":{d:.2},\"predicted_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_per_second\":{d:.2},\"mtp_active\":{s},\"mtp_accept_rate\":{d:.4},\"avg_tokens_per_step\":{d:.2},\"think_tokens\":{d},\"think_suppressed\":{s},\"think_suppress_reason\":\"{s}\",\"avg_token_entropy\":{d:.4},\"avg_token_margin\":{d:.3},\"review_ran\":{s},\"review_kind\":\"{s}\"}}}}",
        .{
            finish_reason,
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prompt_tokens + stats.generated_tokens,
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prefill_ms,
            stats.decode_ms,
            stats.prefillTokPerSec(),
            stats.decodeTokPerSec(),
            if (stats.mtp_active) "true" else "false",
            stats.acceptRate(),
            stats.avgTokensPerStep(),
            stats.think_tokens,
            if (stats.think_suppressed) "true" else "false",
            types.suppressReasonName(stats.think_suppress_reason),
            stats.avg_token_entropy,
            stats.avg_token_margin,
            if (stats.review_ran) "true" else "false",
            stats.review_kind,
        },
    );
    return out.toOwnedSlice();
}
