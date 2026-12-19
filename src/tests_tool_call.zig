const std = @import("std");
const tool_call = @import("text/tool_call.zig");
const fallback = @import("text/tool_call_fallback.zig");
const chat_template = @import("text/chat_template.zig");

test {
    _ = fallback;
}

test "parse Qwen3.5/3.8 XML tool_call with schema types and multiline script" {
    const alloc = std.testing.allocator;
    const tools = [_][]const u8{
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},\"background\":{\"type\":\"boolean\"},\"timeout\":{\"type\":\"integer\"}}}}}",
        "{\"type\":\"function\",\"function\":{\"name\":\"view_image\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}",
    };
    const raw = "Inspecting image now.\n<tool_call>\n<function=bash>\n<parameter=command>\necho \"hi\"\nls -la\n</parameter>\n<parameter=background>\nfalse\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=view_image>\n<parameter=path>\nshot.png\n</parameter>\n</function>\n</tool_call>";
    const out = try tool_call.parseModelToolCalls(alloc, raw, &tools);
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

    var tc_json = std.ArrayList(u8).init(alloc);
    defer tc_json.deinit();
    try tool_call.writeOpenAiToolCallsJson(tc_json.writer(), out.calls);
    const xml = try tool_call.formatAssistantToolCalls(alloc, tc_json.items, true);
    defer alloc.free(xml);
    try std.testing.expect(std.mem.indexOf(u8, xml, "<function=view_image>\n<parameter=path>\nshot.png\n</parameter>") != null);

    var sse = std.ArrayList(u8).init(alloc);
    defer sse.deinit();
    try tool_call.writeSseToolCallChunks(sse.writer(), "orlm_export", out.calls);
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

test "parseModelToolCalls handles JSON inside <tool_call> and bare JSON fallback" {
    const alloc = std.testing.allocator;
    const tools = [_][]const u8{
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}}",
    };

    const raw_tag_json = "<tool_call>\n{\"name\":\"bash\",\"arguments\":{\"command\":\"uname -a\"}}\n</tool_call>";
    const out1 = try tool_call.parseModelToolCalls(alloc, raw_tag_json, &tools);
    defer {
        for (out1.calls) |c| {
            alloc.free(c.id);
            alloc.free(c.name);
            alloc.free(c.arguments_json);
        }
        alloc.free(out1.calls);
    }
    try std.testing.expectEqual(@as(usize, 1), out1.calls.len);
    try std.testing.expectEqualStrings("bash", out1.calls[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"uname -a\"}", out1.calls[0].arguments_json);

    const raw_bare = "{\"name\":\"bash\",\"arguments\":{\"command\":\"ls -1\"}}";
    const out2 = try tool_call.parseModelToolCalls(alloc, raw_bare, &tools);
    defer {
        for (out2.calls) |c| {
            alloc.free(c.id);
            alloc.free(c.name);
            alloc.free(c.arguments_json);
        }
        alloc.free(out2.calls);
    }
    try std.testing.expectEqual(@as(usize, 1), out2.calls.len);
    try std.testing.expectEqualStrings("bash", out2.calls[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"ls -1\"}", out2.calls[0].arguments_json);
}

test "streaming tool filter captures partial <tool_call> and leading bare JSON cleanly" {
    const alloc = std.testing.allocator;

    // 1. Partial XML <tool_call>
    var f = tool_call.initStreamFilter(alloc);
    defer f.hold.deinit();
    defer f.captured.deinit();
    var emit = std.ArrayList(u8).init(alloc);
    defer emit.deinit();
    var emitted = std.ArrayList(u8).init(alloc);
    defer emitted.deinit();

    const pieces = [_][]const u8{ "Let me check ", "<tool", "_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>" };
    for (pieces) |p| {
        try tool_call.pushStreamPiece(&f, p, &emit);
        try emitted.appendSlice(emit.items);
    }
    try std.testing.expectEqualStrings("Let me check ", emitted.items);
    try std.testing.expect(f.capturing);
    try std.testing.expect(std.mem.startsWith(u8, f.captured.items, "<tool_call>"));

    // 2. Leading bare JSON tool call held cleanly with zero leaked content
    var f2 = tool_call.initStreamFilter(alloc);
    defer f2.hold.deinit();
    defer f2.captured.deinit();
    emitted.clearRetainingCapacity();
    const bare_pieces = [_][]const u8{ " \n", "{\"name\":\"bash\",", "\"arguments\":{\"command\":\"id\"}}" };
    for (bare_pieces) |p| {
        try tool_call.pushStreamPiece(&f2, p, &emit);
        try emitted.appendSlice(emit.items);
    }
    try std.testing.expectEqualStrings("", emitted.items);
    try std.testing.expect(f2.capturing);
    try std.testing.expect(std.mem.indexOf(u8, f2.captured.items, "\"bash\"") != null);
}

test "chat_template renders assistant tool_calls history as XML" {
    const alloc = std.testing.allocator;
    const msgs = [_]chat_template.ChatMessage{
        .{ .role = "user", .content = "Check directory" },
        .{
            .role = "assistant",
            .content = "Running ls.",
            .tool_calls_json = "[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]",
        },
        .{ .role = "tool", .content = "README.md" },
    };
    const rendered = try chat_template.applyChatTemplate(alloc, &msgs, .{ .enable_thinking = false });
    defer alloc.free(rendered);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<tool_response>\nREADME.md\n</tool_response>") != null);
}
