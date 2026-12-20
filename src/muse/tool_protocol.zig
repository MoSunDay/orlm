const std = @import("std");
const tool_call = @import("../text/tool_call.zig");

pub const MuseParsedTurn = struct {
    reasoning: []const u8,
    content: []const u8,
    calls: []const tool_call.ParsedToolCall,
};

var muse_call_seq = std.atomic.Value(u64).init(1);

fn nextMuseCallId(allocator: std.mem.Allocator) ![]const u8 {
    const seq = muse_call_seq.fetchAdd(1, .monotonic);
    return std.fmt.allocPrint(allocator, "call_muse_{d}", .{seq});
}

pub fn appendEscaped(out: *std.ArrayList(u8), text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        if (i + 2 <= text.len and text[i] == '<' and text[i + 1] == '|') {
            try out.appendSlice("< |");
            i += 2;
        } else if (i + 7 <= text.len and std.mem.eql(u8, text[i .. i + 7], "<image>")) {
            try out.appendSlice("< image>");
            i += 7;
        } else if (i + 7 <= text.len and std.mem.eql(u8, text[i .. i + 7], "<video>")) {
            try out.appendSlice("< video>");
            i += 7;
        } else {
            try out.append(text[i]);
            i += 1;
        }
    }
}

pub fn appendEscHeader(out: *std.ArrayList(u8), text: []const u8) !void {
    var tmp = std.ArrayList(u8).init(out.allocator);
    defer tmp.deinit();
    try appendEscaped(&tmp, text);
    for (tmp.items) |ch| try out.append(if (ch == '\r' or ch == '\n') ' ' else ch);
}

pub fn appendEscAttr(out: *std.ArrayList(u8), text: []const u8) !void {
    var tmp = std.ArrayList(u8).init(out.allocator);
    defer tmp.deinit();
    try appendEscHeader(&tmp, text);
    for (tmp.items) |ch| {
        switch (ch) {
            '&' => try out.appendSlice("&amp;"),
            '"' => try out.appendSlice("&quot;"),
            '\'' => try out.appendSlice("&#39;"),
            '<' => try out.appendSlice("&lt;"),
            '>' => try out.appendSlice("&gt;"),
            else => try out.append(ch),
        }
    }
}

fn unescapeXmlAttr(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    const ents = [_]struct { k: []const u8, v: u8 }{
        .{ .k = "&quot;", .v = '"' }, .{ .k = "&amp;", .v = '&' },  .{ .k = "&lt;", .v = '<' },
        .{ .k = "&gt;", .v = '>' },   .{ .k = "&#39;", .v = '\'' },
    };
    var i: usize = 0;
    outer: while (i < text.len) {
        for (ents) |e| if (std.mem.startsWith(u8, text[i..], e.k)) {
            try out.append(e.v);
            i += e.k.len;
            continue :outer;
        };
        try out.append(text[i]);
        i += 1;
    }
    return out.toOwnedSlice();
}

fn appendJsonStrEscaped(out: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    var jbuf = std.ArrayList(u8).init(allocator);
    defer jbuf.deinit();
    try std.json.stringify(s, .{}, jbuf.writer());
    try appendEscaped(out, jbuf.items);
}

fn unwrapFnObj(obj: std.json.ObjectMap) std.json.ObjectMap {
    return if (obj.get("function")) |fv| (if (fv == .object) fv.object else obj) else obj;
}

fn appendFnLine(out: *std.ArrayList(u8), allocator: std.mem.Allocator, fn_obj: std.json.ObjectMap) !void {
    const name = if (fn_obj.get("name")) |v| (if (v == .string) v.string else "") else "";
    if (name.len == 0) return;
    const desc = if (fn_obj.get("description")) |v| (if (v == .string) v.string else "") else "";
    try out.appendSlice("\n{\"name\": ");
    try appendJsonStrEscaped(out, allocator, name);
    try out.appendSlice(", \"description\": ");
    try appendJsonStrEscaped(out, allocator, desc);
    try out.appendSlice(", \"parameters\": ");
    var p_buf = std.ArrayList(u8).init(allocator);
    defer p_buf.deinit();
    const empty_schema = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    if (fn_obj.get("parameters")) |pv| {
        if (pv == .object and pv.object.count() > 0) {
            try std.json.stringify(pv, .{}, p_buf.writer());
            if (pv.object.get("additionalProperties") == null and p_buf.items.len > 1 and p_buf.items[p_buf.items.len - 1] == '}') {
                p_buf.shrinkRetainingCapacity(p_buf.items.len - 1);
                try p_buf.appendSlice(", \"additionalProperties\": false}");
            }
        } else try p_buf.appendSlice(empty_schema);
    } else try p_buf.appendSlice(empty_schema);
    try appendEscaped(out, p_buf.items);
    try out.append('}');
}

/// Exact Muse Glimmer 1.5 `render_tool_defs` matching `chat_template.jinja`.
pub fn renderToolDefs(out: *std.ArrayList(u8), allocator: std.mem.Allocator, tools_raw_json: []const []const u8) !void {
    try out.appendSlice(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n" ++
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" ++
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n" ++
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n" ++
            "</atem:invoke>\n</atem:function_calls>\n\n" ++
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. " ++
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" ++
            "Here are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas",
    );
    for (tools_raw_json) |raw| {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const fn_obj = unwrapFnObj(parsed.value.object);
        try appendFnLine(out, allocator, fn_obj);
    }
    try out.appendSlice(
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" ++
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" ++
            "to=example_tool_name_1.example_function_name_1\n\n" ++
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" ++
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n" ++
            "to=example_tool_name_2.example_function_name_2\n\n" ++
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" ++
            "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" ++
            "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n" ++
            "Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
}

/// Exact Muse `render_valid_recipients` matching `chat_template.jinja`.
pub fn renderValidRecipients(out: *std.ArrayList(u8), allocator: std.mem.Allocator, tools_raw_json: ?[]const []const u8) !void {
    try out.appendSlice(
        "Use the appropriate recipient for each message:\n\n" ++
            "- \"self\": private reasoning and tool planning.\n" ++
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    var first_tool: ?[]u8 = null;
    defer if (first_tool) |ft| allocator.free(ft);
    if (tools_raw_json) |tools| {
        if (tools.len > 0) {
            for (tools) |raw| {
                var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch continue;
                defer parsed.deinit();
                if (parsed.value != .object) continue;
                const fn_obj = if (parsed.value.object.get("function")) |fv|
                    (if (fv == .object) fv.object else parsed.value.object)
                else
                    parsed.value.object;
                if (fn_obj.get("name")) |nv| {
                    if (nv == .string and nv.string.len > 0) {
                        first_tool = try allocator.dupe(u8, nv.string);
                        break;
                    }
                }
            }
            try out.appendSlice("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }
    try out.appendSlice(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
            "# Valid recipients: \"self\", \"commentary\"",
    );
    if (first_tool) |ft| {
        try out.appendSlice(", \"[func_name] (e.g., ");
        try appendEscHeader(out, ft);
        try out.appendSlice(")\"");
    }
    try out.appendSlice(", \"user\".");
}

fn appendAtemParamValue(out: *std.ArrayList(u8), allocator: std.mem.Allocator, val: std.json.Value) !void {
    switch (val) {
        .bool => |b| try out.appendSlice(if (b) "true" else "false"),
        .null => try out.appendSlice("null"),
        .string => |s| try appendEscaped(out, s),
        else => {
            var jbuf = std.ArrayList(u8).init(allocator);
            defer jbuf.deinit();
            try std.json.stringify(val, .{}, jbuf.writer());
            try appendEscaped(out, jbuf.items);
        },
    }
}

/// Renders assistant history `tool_calls` JSON array into Muse ATEM messages.
pub fn renderAtemCalls(out: *std.ArrayList(u8), allocator: std.mem.Allocator, tool_calls_json: []const u8, end_token: []const u8) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, tool_calls_json, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .array) return;
    const items = parsed.value.array.items;
    for (items, 0..) |item, idx| {
        if (item != .object) continue;
        const fn_obj = unwrapFnObj(item.object);
        const name_v = fn_obj.get("name") orelse continue;
        if (name_v != .string or name_v.string.len == 0) continue;

        try out.appendSlice("<|start|>assistant to=");
        try appendEscHeader(out, name_v.string);
        try out.appendSlice("<|message|><atem:function_calls>\n<atem:invoke name=\"");
        try appendEscAttr(out, name_v.string);
        try out.appendSlice("\">\n");

        if (fn_obj.get("arguments")) |av| {
            var arg_parsed: ?std.json.Parsed(std.json.Value) = null;
            defer if (arg_parsed) |p| p.deinit();
            const map_opt: ?std.json.ObjectMap = switch (av) {
                .object => |ao| ao,
                .string => |s| blk: {
                    const tr = std.mem.trim(u8, s, " \t\r\n");
                    if (tr.len == 0) break :blk null;
                    arg_parsed = std.json.parseFromSlice(std.json.Value, allocator, tr, .{}) catch break :blk null;
                    break :blk if (arg_parsed.?.value == .object) arg_parsed.?.value.object else null;
                },
                else => null,
            };
            if (map_opt) |mo| {
                var it = mo.iterator();
                while (it.next()) |ent| {
                    try out.appendSlice("<atem:parameter name=\"");
                    try appendEscAttr(out, ent.key_ptr.*);
                    try out.appendSlice("\">");
                    try appendAtemParamValue(out, allocator, ent.value_ptr.*);
                    try out.appendSlice("</atem:parameter>\n");
                }
            }
        }
        try out.appendSlice("</atem:invoke>\n</atem:function_calls>");
        try out.appendSlice(if (idx + 1 == items.len) end_token else "<|eom|>");
    }
}

pub fn renderToolMessage(out: *std.ArrayList(u8), tool_name: []const u8, content: []const u8) !void {
    const tname = if (tool_name.len > 0) tool_name else "tool";
    try out.appendSlice("<|start|>tool ");
    try appendEscHeader(out, tname);
    try out.appendSlice("<|message|><tool_output name=\"");
    try appendEscAttr(out, tname);
    try out.appendSlice("\">\n");
    try appendEscaped(out, content);
    try out.appendSlice("\n</tool_output><|eot|>");
}

const ParamKind = enum { string, boolean, number, structured, unknown };

fn lookupParamKind(allocator: std.mem.Allocator, tools_raw_json: []const []const u8, fn_name: []const u8, param_name: []const u8) ParamKind {
    for (tools_raw_json) |raw| {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const fn_obj = unwrapFnObj(parsed.value.object);
        const nv = fn_obj.get("name") orelse continue;
        if (nv != .string or !std.mem.eql(u8, nv.string, fn_name)) continue;
        const params = fn_obj.get("parameters") orelse return .unknown;
        if (params != .object) return .unknown;
        const props = params.object.get("properties") orelse return .unknown;
        if (props != .object) return .unknown;
        const pdef = props.object.get(param_name) orelse return .unknown;
        if (pdef != .object) return .unknown;
        const tv = pdef.object.get("type") orelse return .unknown;
        if (tv != .string) return .unknown;
        if (std.mem.eql(u8, tv.string, "string")) return .string;
        if (std.mem.eql(u8, tv.string, "boolean")) return .boolean;
        if (std.mem.eql(u8, tv.string, "integer") or std.mem.eql(u8, tv.string, "number")) return .number;
        if (std.mem.eql(u8, tv.string, "array") or std.mem.eql(u8, tv.string, "object")) return .structured;
        return .unknown;
    }
    return .unknown;
}

fn writeTypedParamJson(w: anytype, allocator: std.mem.Allocator, val: []const u8, kind: ParamKind) !void {
    if (kind == .string) {
        try std.json.stringify(val, .{}, w);
        return;
    }
    const tr = std.mem.trim(u8, val, " \t\r\n");
    const try_raw = (kind == .boolean or kind == .number or kind == .structured) or
        (kind == .unknown and tr.len > 0 and (tr[0] == '{' or tr[0] == '[' or std.mem.eql(u8, tr, "true") or std.mem.eql(u8, tr, "false") or std.mem.eql(u8, tr, "null")));
    if (try_raw and tr.len > 0) {
        if (std.json.parseFromSlice(std.json.Value, allocator, tr, .{})) |p| {
            defer p.deinit();
            try w.writeAll(tr);
            return;
        } else |_| {}
    }
    try std.json.stringify(val, .{}, w);
}

fn parseAtemInvokes(
    allocator: std.mem.Allocator,
    payload: []const u8,
    tools_raw_json: []const []const u8,
    calls_out: *std.ArrayList(tool_call.ParsedToolCall),
) !void {
    const inv_open = "<atem:invoke name=\"";
    const inv_close = "</atem:invoke>";
    const par_open = "<atem:parameter name=\"";
    const par_close = "</atem:parameter>";
    var cur: usize = 0;
    while (std.mem.indexOfPos(u8, payload, cur, inv_open)) |inv_pos| {
        const name_start = inv_pos + inv_open.len;
        const name_end = std.mem.indexOfPos(u8, payload, name_start, "\">") orelse break;
        const fn_name = try unescapeXmlAttr(allocator, payload[name_start..name_end]);
        const body_start = name_end + 2;
        const body_end = std.mem.indexOfPos(u8, payload, body_start, inv_close) orelse payload.len;
        const body = payload[body_start..body_end];

        var args = std.ArrayList(u8).init(allocator);
        const aw = args.writer();
        try aw.writeByte('{');
        var p_pos: usize = 0;
        var p_count: usize = 0;
        while (std.mem.indexOfPos(u8, body, p_pos, par_open)) |p0| {
            const ks = p0 + par_open.len;
            const ke = std.mem.indexOfPos(u8, body, ks, "\">") orelse break;
            const pname = try unescapeXmlAttr(allocator, body[ks..ke]);
            defer allocator.free(pname);
            const vs = ke + 2;
            const ve = std.mem.indexOfPos(u8, body, vs, par_close) orelse body.len;
            const pval = body[vs..ve];
            if (p_count > 0) try aw.writeByte(',');
            try std.json.stringify(pname, .{}, aw);
            try aw.writeByte(':');
            try writeTypedParamJson(aw, allocator, pval, lookupParamKind(allocator, tools_raw_json, fn_name, pname));
            p_count += 1;
            p_pos = if (ve + par_close.len <= body.len) (ve + par_close.len) else body.len;
        }
        try aw.writeByte('}');
        try calls_out.append(.{
            .id = try nextMuseCallId(allocator),
            .name = fn_name,
            .arguments_json = try args.toOwnedSlice(),
        });
        cur = if (body_end + inv_close.len <= payload.len) (body_end + inv_close.len) else payload.len;
    }
}

fn appendJoined(out: *std.ArrayList(u8), text: []const u8) !void {
    const tr = std.mem.trim(u8, text, "\r\n");
    if (tr.len == 0) return;
    if (out.items.len > 0) try out.appendSlice("\n\n");
    try out.appendSlice(tr);
}

pub fn parseMuseOutput(allocator: std.mem.Allocator, raw: []const u8, tools_raw_json: []const []const u8) !MuseParsedTurn {
    const end_pos = std.mem.indexOf(u8, raw, "<|eot|>") orelse (std.mem.indexOf(u8, raw, "<|end_of_text|>") orelse raw.len);
    var reasoning = std.ArrayList(u8).init(allocator);
    var content = std.ArrayList(u8).init(allocator);
    var calls = std.ArrayList(tool_call.ParsedToolCall).init(allocator);

    var segs = std.mem.splitSequence(u8, raw[0..end_pos], "<|eom|>");
    while (segs.next()) |seg_raw| {
        var seg = seg_raw;
        if (std.mem.indexOf(u8, seg, "<|start|>assistant")) |si| seg = seg[si + "<|start|>assistant".len ..];
        const msg_idx = std.mem.indexOf(u8, seg, "<|message|>") orelse {
            try appendJoined(&content, std.mem.trim(u8, seg, " \t\r\n"));
            continue;
        };
        const hdr = std.mem.trim(u8, seg[0..msg_idx], " \t\r\n");
        const payload = seg[msg_idx + "<|message|>".len ..];
        const recip = if (std.mem.indexOf(u8, hdr, "to=")) |ti| std.mem.trim(u8, hdr[ti + 3 ..], " \t\r\n") else "";

        if (std.mem.eql(u8, recip, "self")) {
            try appendJoined(&reasoning, payload);
        } else if (std.mem.indexOf(u8, payload, "<atem:invoke name=\"") != null) {
            try parseAtemInvokes(allocator, payload, tools_raw_json, &calls);
        } else {
            try appendJoined(&content, payload);
        }
    }
    return .{ .reasoning = try reasoning.toOwnedSlice(), .content = try content.toOwnedSlice(), .calls = try calls.toOwnedSlice() };
}
