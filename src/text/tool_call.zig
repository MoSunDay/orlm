const std = @import("std");

pub const ParsedToolCall = struct {
    id: []const u8,
    name: []const u8,
    arguments_json: []const u8,
};

pub const ParsedOutput = struct {
    clean_content: []const u8,
    calls: []const ParsedToolCall,
};

const OPEN_TAG = "<tool_call>";
const CLOSE_TAG = "</tool_call>";

var global_call_seq = std.atomic.Value(u64).init(1);

fn nextCallId(allocator: std.mem.Allocator) ![]const u8 {
    const seq = global_call_seq.fetchAdd(1, .monotonic);
    return std.fmt.allocPrint(allocator, "call_orlm_{d}", .{seq});
}

/// Format an incoming OpenAI `message.tool_calls` JSON array into Qwen3.8/Qwen4 native XML.
pub fn formatAssistantToolCalls(
    allocator: std.mem.Allocator,
    tool_calls_json: []const u8,
    has_preceding_content: bool,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, tool_calls_json, .{}) catch {
        return out.toOwnedSlice();
    };
    defer parsed.deinit();
    if (parsed.value != .array) return out.toOwnedSlice();

    const w = out.writer();
    for (parsed.value.array.items, 0..) |item, idx| {
        if (item != .object) continue;
        const fn_obj = if (item.object.get("function")) |fv|
            (if (fv == .object) fv.object else item.object)
        else
            item.object;
        const name_v = fn_obj.get("name") orelse continue;
        if (name_v != .string or name_v.string.len == 0) continue;

        if (idx == 0) {
            if (has_preceding_content) try w.writeAll("\n\n");
        } else {
            try w.writeByte('\n');
        }
        try w.writeAll("<tool_call>\n<function=");
        try w.writeAll(name_v.string);
        try w.writeAll(">\n");

        if (fn_obj.get("arguments")) |arg_v| {
            switch (arg_v) {
                .string => |s| {
                    const trimmed = std.mem.trim(u8, s, " \t\r\n");
                    if (trimmed.len > 0) {
                        if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{})) |ap| {
                            defer ap.deinit();
                            if (ap.value == .object) try writeXmlParams(w, ap.value.object);
                        } else |_| {}
                    }
                },
                .object => |ao| try writeXmlParams(w, ao),
                else => {},
            }
        }
        try w.writeAll("</function>\n</tool_call>");
    }
    return out.toOwnedSlice();
}

fn writeXmlParams(w: anytype, obj: std.json.ObjectMap) !void {
    var it = obj.iterator();
    while (it.next()) |ent| {
        try w.writeAll("<parameter=");
        try w.writeAll(ent.key_ptr.*);
        try w.writeAll(">\n");
        switch (ent.value_ptr.*) {
            .string => |s| try w.writeAll(s),
            else => |v| try std.json.stringify(v, .{}, w),
        }
        try w.writeAll("\n</parameter>\n");
    }
}

const ParamKind = enum { string, boolean, number, structured, unknown };

fn lookupParamKind(allocator: std.mem.Allocator, tools_raw_json: []const []const u8, fn_name: []const u8, param_name: []const u8) ParamKind {
    for (tools_raw_json) |raw| {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const fn_obj = if (parsed.value.object.get("function")) |fv|
            (if (fv == .object) fv.object else parsed.value.object)
        else
            parsed.value.object;
        const nm = fn_obj.get("name") orelse continue;
        if (nm != .string or !std.mem.eql(u8, nm.string, fn_name)) continue;
        const params = fn_obj.get("parameters") orelse return .unknown;
        if (params != .object) return .unknown;
        const props = params.object.get("properties") orelse return .unknown;
        if (props != .object) return .unknown;
        const pdef = props.object.get(param_name) orelse return .unknown;
        if (pdef != .object) return .unknown;
        const tval = pdef.object.get("type") orelse return .unknown;
        if (tval != .string) return .unknown;
        if (std.mem.eql(u8, tval.string, "string")) return .string;
        if (std.mem.eql(u8, tval.string, "boolean")) return .boolean;
        if (std.mem.eql(u8, tval.string, "integer") or std.mem.eql(u8, tval.string, "number")) return .number;
        if (std.mem.eql(u8, tval.string, "object") or std.mem.eql(u8, tval.string, "array")) return .structured;
        return .unknown;
    }
    return .unknown;
}

fn stripSingleBoundaryNewlines(raw: []const u8) []const u8 {
    var s = raw;
    if (s.len > 0 and s[0] == '\r') s = s[1..];
    if (s.len > 0 and s[0] == '\n') s = s[1..];
    if (s.len > 0 and s[s.len - 1] == '\n') s = s[0 .. s.len - 1];
    if (s.len > 0 and s[s.len - 1] == '\r') s = s[0 .. s.len - 1];
    return s;
}

fn writeTypedJsonValue(allocator: std.mem.Allocator, w: anytype, val: []const u8, kind: ParamKind) !void {
    const t = std.mem.trim(u8, val, " \t\r\n");
    switch (kind) {
        .string => try std.json.stringify(val, .{}, w),
        .boolean => if (std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "false")) try w.writeAll(t) else try std.json.stringify(val, .{}, w),
        .number => if (t.len > 0 and (std.fmt.parseInt(i64, t, 10) catch null != null or std.fmt.parseFloat(f64, t) catch null != null)) try w.writeAll(t) else try std.json.stringify(val, .{}, w),
        .structured => {
            if (t.len > 0) if (std.json.parseFromSlice(std.json.Value, allocator, t, .{})) |p| {
                defer p.deinit();
                try w.writeAll(t);
                return;
            } else |_| {};
            try std.json.stringify(val, .{}, w);
        },
        .unknown => if (std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "false") or std.mem.eql(u8, t, "null")) try w.writeAll(t) else try std.json.stringify(val, .{}, w),
    }
}

fn parseOneXmlBlock(allocator: std.mem.Allocator, inner: []const u8, tools_raw_json: []const []const u8) !?ParsedToolCall {
    const fn_tag = "<function=";
    const fn_pos = std.mem.indexOf(u8, inner, fn_tag) orelse return null;
    const name_start = fn_pos + fn_tag.len;
    const name_end_rel = std.mem.indexOfScalar(u8, inner[name_start..], '>') orelse return null;
    const fn_name = std.mem.trim(u8, inner[name_start .. name_start + name_end_rel], " \t\r\n");
    if (fn_name.len == 0) return null;

    const body_start = name_start + name_end_rel + 1;
    const body_end = std.mem.indexOfPos(u8, inner, body_start, "</function>") orelse inner.len;
    const body = inner[body_start..body_end];

    var args = std.ArrayList(u8).init(allocator);
    errdefer args.deinit();
    const w = args.writer();
    try w.writeByte('{');

    var cur: usize = 0;
    var count: usize = 0;
    const p_open = "<parameter=";
    const p_close = "</parameter>";
    while (std.mem.indexOfPos(u8, body, cur, p_open)) |p_pos| {
        const k_start = p_pos + p_open.len;
        const k_end_rel = std.mem.indexOfScalar(u8, body[k_start..], '>') orelse break;
        const key = std.mem.trim(u8, body[k_start .. k_start + k_end_rel], " \t\r\n");
        const v_start = k_start + k_end_rel + 1;
        const v_end = std.mem.indexOfPos(u8, body, v_start, p_close) orelse body.len;
        const raw_val = stripSingleBoundaryNewlines(body[v_start..v_end]);
        cur = if (v_end + p_close.len <= body.len) v_end + p_close.len else body.len;
        if (key.len == 0) continue;

        if (count > 0) try w.writeByte(',');
        try std.json.stringify(key, .{}, w);
        try w.writeByte(':');
        const kind = lookupParamKind(allocator, tools_raw_json, fn_name, key);
        try writeTypedJsonValue(allocator, w, raw_val, kind);
        count += 1;
    }
    try w.writeByte('}');

    return .{
        .id = try nextCallId(allocator),
        .name = try allocator.dupe(u8, fn_name),
        .arguments_json = try args.toOwnedSlice(),
    };
}

fn parseOneJsonBlock(allocator: std.mem.Allocator, inner: []const u8) !?ParsedToolCall {
    const trimmed = std.mem.trim(u8, inner, " \t\r\n");
    if (trimmed.len == 0 or trimmed[0] != '{') return null;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const nv = parsed.value.object.get("name") orelse return null;
    if (nv != .string or nv.string.len == 0) return null;
    var abuf = std.ArrayList(u8).init(allocator);
    errdefer abuf.deinit();
    if (parsed.value.object.get("arguments")) |av| {
        switch (av) {
            .string => |s| try abuf.appendSlice(s),
            else => try std.json.stringify(av, .{}, abuf.writer()),
        }
    } else {
        try abuf.appendSlice("{}");
    }
    return .{
        .id = try nextCallId(allocator),
        .name = try allocator.dupe(u8, nv.string),
        .arguments_json = try abuf.toOwnedSlice(),
    };
}

/// Extract Qwen3.8/Qwen4 `<tool_call>...</tool_call>` blocks from model output.
pub fn parseModelToolCalls(
    allocator: std.mem.Allocator,
    text: []const u8,
    tools_raw_json: []const []const u8,
) !ParsedOutput {
    const first_open = std.mem.indexOf(u8, text, OPEN_TAG) orelse {
        return .{ .clean_content = text, .calls = &.{} };
    };
    const clean = std.mem.trimRight(u8, text[0..first_open], " \t\r\n");
    var calls = std.ArrayList(ParsedToolCall).init(allocator);
    errdefer calls.deinit();

    var pos: usize = first_open;
    while (std.mem.indexOfPos(u8, text, pos, OPEN_TAG)) |open_idx| {
        const inner_start = open_idx + OPEN_TAG.len;
        const close_idx = std.mem.indexOfPos(u8, text, inner_start, CLOSE_TAG) orelse text.len;
        const inner = text[inner_start..close_idx];
        pos = if (close_idx + CLOSE_TAG.len <= text.len) close_idx + CLOSE_TAG.len else text.len;

        if (try parseOneXmlBlock(allocator, inner, tools_raw_json)) |tc| {
            try calls.append(tc);
        } else if (try parseOneJsonBlock(allocator, inner)) |tc| {
            try calls.append(tc);
        }
    }
    if (calls.items.len == 0) {
        return .{ .clean_content = text, .calls = &.{} };
    }
    return .{ .clean_content = clean, .calls = try calls.toOwnedSlice() };
}

pub fn writeOpenAiToolCallsJson(w: anytype, calls: []const ParsedToolCall) !void {
    try w.writeByte('[');
    for (calls, 0..) |tc, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.writeAll("{\"id\":");
        try std.json.stringify(tc.id, .{}, w);
        try w.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
        try std.json.stringify(tc.name, .{}, w);
        try w.writeAll(",\"arguments\":");
        try std.json.stringify(tc.arguments_json, .{}, w);
        try w.writeAll("}}");
    }
    try w.writeByte(']');
}

pub fn writeSseToolCallChunks(w: anytype, model_id: []const u8, calls: []const ParsedToolCall) !void {
    for (calls, 0..) |tc, idx| {
        try w.writeAll("data: {\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion.chunk\",\"model\":");
        try std.json.stringify(model_id, .{}, w);
        try w.print(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":", .{idx});
        try std.json.stringify(tc.id, .{}, w);
        try w.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
        try std.json.stringify(tc.name, .{}, w);
        try w.writeAll(",\"arguments\":");
        try std.json.stringify(tc.arguments_json, .{}, w);
        try w.writeAll("}}]},\"finish_reason\":null}]}\n\n");
    }
}

pub const StreamingToolFilter = struct {
    capturing: bool = false,
    hold: std.ArrayList(u8),
    captured: std.ArrayList(u8),
};

pub fn initStreamFilter(allocator: std.mem.Allocator) StreamingToolFilter {
    return .{
        .capturing = false,
        .hold = std.ArrayList(u8).init(allocator),
        .captured = std.ArrayList(u8).init(allocator),
    };
}

fn trailingTagPrefixLen(buf: []const u8) usize {
    const max_len = @min(buf.len, OPEN_TAG.len - 1);
    var n: usize = max_len;
    while (n > 0) : (n -= 1) {
        if (std.mem.eql(u8, buf[buf.len - n ..], OPEN_TAG[0..n])) return n;
    }
    return 0;
}

/// Feed a non-thinking text piece; returns the safe slice to emit to `delta.content` (owned by `emit_out`).
pub fn pushStreamPiece(f: *StreamingToolFilter, piece: []const u8, emit_out: *std.ArrayList(u8)) !void {
    emit_out.clearRetainingCapacity();
    if (f.capturing) {
        try f.captured.appendSlice(piece);
        return;
    }
    try f.hold.appendSlice(piece);
    if (std.mem.indexOf(u8, f.hold.items, OPEN_TAG)) |idx| {
        try emit_out.appendSlice(f.hold.items[0..idx]);
        try f.captured.appendSlice(f.hold.items[idx..]);
        f.hold.clearRetainingCapacity();
        f.capturing = true;
        return;
    }
    const keep = trailingTagPrefixLen(f.hold.items);
    const safe_len = f.hold.items.len - keep;
    if (safe_len > 0) {
        try emit_out.appendSlice(f.hold.items[0..safe_len]);
        if (keep > 0) {
            std.mem.copyForwards(u8, f.hold.items[0..keep], f.hold.items[safe_len..]);
        }
        f.hold.shrinkRetainingCapacity(keep);
    }
}

test "parse Qwen3.8 XML tool_call with schema types and multiline script" {
    const alloc = std.testing.allocator;
    const tools = [_][]const u8{
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},\"background\":{\"type\":\"boolean\"},\"timeout\":{\"type\":\"integer\"}}}}}",
        "{\"type\":\"function\",\"function\":{\"name\":\"view_image\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}",
    };
    const raw = "Inspecting image now.\n<tool_call>\n<function=bash>\n<parameter=command>\necho \"hi\"\nls -la\n</parameter>\n<parameter=background>\nfalse\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=view_image>\n<parameter=path>\nshot.png\n</parameter>\n</function>\n</tool_call>";
    const out = try parseModelToolCalls(alloc, raw, &tools);
    defer {
        for (out.calls) |c| {
            alloc.free(c.id);
            alloc.free(c.name);
            alloc.free(c.arguments_json);
        }
        alloc.free(out.calls);
    }
    try std.testing.expectEqualStrings("Inspecting image now.", out.clean_content);
    try std.testing.expectEqual(@as(usize, 2), out.calls.len);
    try std.testing.expectEqualStrings("bash", out.calls[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"echo \\\"hi\\\"\\nls -la\",\"background\":false,\"timeout\":30}", out.calls[0].arguments_json);
    try std.testing.expectEqualStrings("view_image", out.calls[1].name);
    try std.testing.expectEqualStrings("{\"path\":\"shot.png\"}", out.calls[1].arguments_json);

    // Roundtrip formatting back to Qwen3.8 XML history
    var tc_json = std.ArrayList(u8).init(alloc);
    defer tc_json.deinit();
    try writeOpenAiToolCallsJson(tc_json.writer(), out.calls);
    const xml = try formatAssistantToolCalls(alloc, tc_json.items, true);
    defer alloc.free(xml);
    try std.testing.expect(std.mem.indexOf(u8, xml, "<function=view_image>\n<parameter=path>\nshot.png\n</parameter>") != null);

    var sse = std.ArrayList(u8).init(alloc);
    defer sse.deinit();
    try writeSseToolCallChunks(sse.writer(), "Qwen3.8-27B-FP8", out.calls);
    var lines = std.mem.splitSequence(u8, sse.items, "\n\n");
    var parsed_chunks: usize = 0;
    while (lines.next()) |ln| {
        if (ln.len == 0) continue;
        try std.testing.expect(std.mem.startsWith(u8, ln, "data: "));
        var p = try std.json.parseFromSlice(std.json.Value, alloc, ln["data: ".len..], .{});
        defer p.deinit();
        parsed_chunks += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), parsed_chunks);
}

test "streaming tool filter holds partial tag and captures tool_call cleanly" {
    const alloc = std.testing.allocator;
    var f = initStreamFilter(alloc);
    defer f.hold.deinit();
    defer f.captured.deinit();
    var emit = std.ArrayList(u8).init(alloc);
    defer emit.deinit();
    var emitted = std.ArrayList(u8).init(alloc);
    defer emitted.deinit();

    const pieces = [_][]const u8{ "Let me check ", "<tool", "_call>\n<function=view_image>\n<parameter=path>\na.png\n</parameter>\n</function>\n</tool_call>" };
    for (pieces) |p| {
        try pushStreamPiece(&f, p, &emit);
        try emitted.appendSlice(emit.items);
    }
    try std.testing.expectEqualStrings("Let me check ", emitted.items);
    try std.testing.expect(f.capturing);
    try std.testing.expect(std.mem.startsWith(u8, f.captured.items, "<tool_call>"));
}
