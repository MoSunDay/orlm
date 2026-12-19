const std = @import("std");

pub const RawToolCall = struct {
    name: []const u8,
    arguments_json: []const u8,
};

pub const BareParseResult = struct {
    clean_content: []const u8,
    calls: []const RawToolCall,
};

fn collectDeclaredToolNames(
    allocator: std.mem.Allocator,
    tools_raw_json: []const []const u8,
    out: *std.ArrayList([]const u8),
) !void {
    for (tools_raw_json) |raw| {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const fn_obj = if (parsed.value.object.get("function")) |fv|
            (if (fv == .object) fv.object else parsed.value.object)
        else
            parsed.value.object;
        const nm = fn_obj.get("name") orelse continue;
        if (nm == .string and nm.string.len > 0) {
            try out.append(try allocator.dupe(u8, nm.string));
        }
    }
}

fn isDeclaredTool(allowed: []const []const u8, name: []const u8) bool {
    for (allowed) |a| {
        if (std.mem.eql(u8, a, name)) return true;
    }
    return false;
}

fn extractArgsJson(allocator: std.mem.Allocator, obj: std.json.ObjectMap) ![]u8 {
    const arg_val = obj.get("arguments") orelse
        obj.get("parameters") orelse
        obj.get("args") orelse
        obj.get("input");
    var abuf = std.ArrayList(u8).init(allocator);
    errdefer abuf.deinit();
    if (arg_val) |av| {
        switch (av) {
            .string => |s| {
                const tr = std.mem.trim(u8, s, " \t\r\n");
                if (tr.len > 0) {
                    try abuf.appendSlice(tr);
                } else {
                    try abuf.appendSlice("{}");
                }
            },
            .object, .array => try std.json.stringify(av, .{}, abuf.writer()),
            else => try abuf.appendSlice("{}"),
        }
    } else {
        try abuf.appendSlice("{}");
    }
    return abuf.toOwnedSlice();
}

fn extractCallFromObject(
    allocator: std.mem.Allocator,
    obj: std.json.ObjectMap,
    allowed: []const []const u8,
) !?RawToolCall {
    const target = if (obj.get("function")) |fv|
        (if (fv == .object) fv.object else obj)
    else
        obj;

    const nv = target.get("name") orelse target.get("tool") orelse target.get("tool_name") orelse return null;
    if (nv != .string or nv.string.len == 0) return null;
    if (!isDeclaredTool(allowed, nv.string)) return null;

    // Require either an explicit argument field or an empty tool call object (<= 3 keys)
    const has_arg_key = target.get("arguments") != null or
        target.get("parameters") != null or
        target.get("args") != null or
        target.get("input") != null;
    if (!has_arg_key and target.count() > 2) return null;

    return .{
        .name = try allocator.dupe(u8, nv.string),
        .arguments_json = try extractArgsJson(allocator, target),
    };
}

fn extractCallsFromJsonValue(
    allocator: std.mem.Allocator,
    val: std.json.Value,
    allowed: []const []const u8,
    calls: *std.ArrayList(RawToolCall),
) !usize {
    var added: usize = 0;
    switch (val) {
        .object => |obj| {
            if (try extractCallFromObject(allocator, obj, allowed)) |tc| {
                try calls.append(tc);
                added += 1;
            }
        },
        .array => |arr| {
            for (arr.items) |it| {
                if (it != .object) continue;
                if (try extractCallFromObject(allocator, it.object, allowed)) |tc| {
                    try calls.append(tc);
                    added += 1;
                }
            }
        },
        else => {},
    }
    return added;
}

fn findBalancedJsonEnd(text: []const u8, start: usize) ?usize {
    if (start >= text.len) return null;
    const open_ch = text[start];
    const close_ch: u8 = if (open_ch == '{') '}' else if (open_ch == '[') ']' else return null;
    var depth: usize = 0;
    var in_str = false;
    var escaped = false;
    var i: usize = start;
    while (i < text.len) : (i += 1) {
        const ch = text[i];
        if (in_str) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == open_ch) {
            depth += 1;
        } else if (ch == close_ch) {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i + 1;
        }
    }
    return null;
}

fn findPrefixTrimStart(text: []const u8, match_start: usize) usize {
    // If preceded immediately by a markdown code fence like ```json\n, trim the fence too.
    const prefix = std.mem.trimRight(u8, text[0..match_start], " \t\r\n");
    if (std.mem.endsWith(u8, prefix, "```json")) return prefix.len - 7;
    if (std.mem.endsWith(u8, prefix, "```JSON")) return prefix.len - 7;
    if (std.mem.endsWith(u8, prefix, "```")) return prefix.len - 3;
    return match_start;
}

/// Fallback parser for bare or markdown-fenced JSON tool calls whose tool name
/// strictly matches one of the declared `tools_raw_json` entries.
pub fn parseBareJsonToolCalls(
    allocator: std.mem.Allocator,
    text: []const u8,
    tools_raw_json: []const []const u8,
) !BareParseResult {
    if (tools_raw_json.len == 0 or text.len == 0) {
        return .{ .clean_content = text, .calls = &.{} };
    }
    var allowed = std.ArrayList([]const u8).init(allocator);
    defer {
        for (allowed.items) |nm| allocator.free(nm);
        allowed.deinit();
    }
    try collectDeclaredToolNames(allocator, tools_raw_json, &allowed);
    if (allowed.items.len == 0) {
        return .{ .clean_content = text, .calls = &.{} };
    }

    var calls = std.ArrayList(RawToolCall).init(allocator);
    errdefer {
        for (calls.items) |c| {
            allocator.free(c.name);
            allocator.free(c.arguments_json);
        }
        calls.deinit();
    }

    var first_match: ?usize = null;
    var pos: usize = 0;
    while (pos < text.len) {
        if (text[pos] != '{' and text[pos] != '[') {
            pos += 1;
            continue;
        }
        const end = findBalancedJsonEnd(text, pos) orelse {
            pos += 1;
            continue;
        };
        const candidate = text[pos..end];
        if (std.json.parseFromSlice(std.json.Value, allocator, candidate, .{})) |parsed| {
            defer parsed.deinit();
            const n_added = try extractCallsFromJsonValue(allocator, parsed.value, allowed.items, &calls);
            if (n_added > 0) {
                if (first_match == null) first_match = findPrefixTrimStart(text, pos);
                pos = end;
                continue;
            }
        } else |_| {}
        pos += 1;
    }

    if (calls.items.len == 0) {
        return .{ .clean_content = text, .calls = &.{} };
    }
    const clean = std.mem.trimRight(u8, text[0..first_match.?], " \t\r\n");
    return .{ .clean_content = clean, .calls = try calls.toOwnedSlice() };
}

test "parseBareJsonToolCalls handles bare, fenced, and aliased JSON while blocking false positives" {
    const alloc = std.testing.allocator;
    const tools = [_][]const u8{
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}}",
        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}",
    };

    // 1. Bare JSON with preamble
    const s1 = "Checking files.\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}";
    const r1 = try parseBareJsonToolCalls(alloc, s1, &tools);
    defer {
        for (r1.calls) |c| {
            alloc.free(c.name);
            alloc.free(c.arguments_json);
        }
        alloc.free(r1.calls);
    }
    try std.testing.expectEqualStrings("Checking files.", r1.clean_content);
    try std.testing.expectEqual(@as(usize, 1), r1.calls.len);
    try std.testing.expectEqualStrings("bash", r1.calls[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", r1.calls[0].arguments_json);

    // 2. Markdown-fenced array with tool/args alias
    const s2 = "Let me run both:\n```json\n[{\"tool\":\"bash\",\"args\":{\"command\":\"pwd\"}},{\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}}]\n```";
    const r2 = try parseBareJsonToolCalls(alloc, s2, &tools);
    defer {
        for (r2.calls) |c| {
            alloc.free(c.name);
            alloc.free(c.arguments_json);
        }
        alloc.free(r2.calls);
    }
    try std.testing.expectEqualStrings("Let me run both:", r2.clean_content);
    try std.testing.expectEqual(@as(usize, 2), r2.calls.len);
    try std.testing.expectEqualStrings("bash", r2.calls[0].name);
    try std.testing.expectEqualStrings("read_file", r2.calls[1].name);

    // 3. Negative tests: undeclared tool or normal JSON must NOT trigger tool_calls
    const s3 = "{\"name\": \"not_a_tool\", \"arguments\": {\"x\": 1}}";
    const r3 = try parseBareJsonToolCalls(alloc, s3, &tools);
    try std.testing.expectEqual(@as(usize, 0), r3.calls.len);

    const s4 = "{\"status\": \"ok\", \"count\": 42}";
    const r4 = try parseBareJsonToolCalls(alloc, s4, &tools);
    try std.testing.expectEqual(@as(usize, 0), r4.calls.len);
}
