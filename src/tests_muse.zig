const std = @import("std");
const pretok = @import("muse/pretokenize.zig");
const muse_ct = @import("muse/chat_template.zig");
const ct = @import("text/chat_template.zig");
const sampling = @import("muse/sampling.zig");
const muse_types = @import("muse/types.zig");
const global_review = @import("muse/global_review.zig");
const think_suppress = @import("muse/think_suppress.zig");
const tool_protocol = @import("muse/tool_protocol.zig");

test "muse o200k pretokenize numbers, camelCase, contractions, CJK, whitespace" {
    const allocator = std.testing.allocator;
    const cases = [_]struct {
        input: []const u8,
        expected: []const []const u8,
    }{
        .{ .input = "1234567", .expected = &.{ "123", "456", "7" } },
        .{ .input = "camelCase HTTPServer don't DON'T", .expected = &.{ "camel", "Case", " HTTPServer", " don't", " DON'T" } },
        .{ .input = "foo_bar  hello\n\nworld://\n", .expected = &.{ "foo", "_bar", " ", " hello", "\n\n", "world", "://\n" } },
        .{ .input = "你好世界 2026年", .expected = &.{ "你好世界", " ", "202", "6", "年" } },
    };

    for (cases) |c| {
        var ranges = std.ArrayList([2]usize).init(allocator);
        defer ranges.deinit();
        try pretok.splitO200k(allocator, c.input, &ranges);
        try std.testing.expectEqual(c.expected.len, ranges.items.len);
        for (c.expected, 0..) |exp, idx| {
            const got = c.input[ranges.items[idx][0]..ranges.items[idx][1]];
            try std.testing.expectEqualStrings(exp, got);
        }
    }
}

test "muse chat template formatting and output split" {
    const allocator = std.testing.allocator;
    const msgs = [_]ct.ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Compute 2+2" },
    };
    const rendered = try muse_ct.applyMuseChatTemplate(allocator, &msgs, .{
        .reasoning_effort = "low",
        .cutoff_date = "2026-02-28",
        .current_date = null,
        .add_generation_prompt = true,
    });
    defer allocator.free(rendered);

    try std.testing.expect(std.mem.startsWith(u8, rendered, "<|begin_of_text|><|start|>system<|message|>"));
    try std.testing.expect(std.mem.indexOf(u8, rendered, "Reasoning strength: 8.") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>user<|message|>Compute 2+2<|eot|>") != null);
    try std.testing.expect(std.mem.endsWith(u8, rendered, "<|start|>assistant"));

    const raw_out = " to=self<|message|>2+2=4.<|eom|><|start|>assistant to=user<|message|>4<|eot|>";
    const split = muse_ct.splitMuseAssistantOutput(raw_out);
    try std.testing.expectEqualStrings("2+2=4.", split.reasoning);
    try std.testing.expectEqualStrings("4", split.content);
}

test "muse top-k/top-p sampling and lossless residual sampling" {
    var logits = [_]f32{ 0.0, 1.0, 4.0, 3.0, -2.0, 0.5, 2.0, -1.0 };
    var probs = [_]f32{0.0} ** 8;
    var rng: u64 = 12345;
    const tok = sampling.computeTargetProbsAndSample(&logits, &probs, 1.0, 4, 0.95, &rng);
    try std.testing.expect(tok >= 0 and tok < 8);

    var sum_p: f32 = 0.0;
    for (probs) |p| sum_p += p;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_p, 1e-4);

    // Suppose draft put 100% probability mass on token 2 -> residual must NEVER pick token 2!
    const cand_ids = [_]i32{ 2, 3 };
    const q_probs = [_]f32{ 1.0, 0.0 };
    for (0..32) |_| {
        const res_tok = sampling.sampleResidual(&probs, &cand_ids, &q_probs, &rng);
        try std.testing.expect(res_tok != 2);
        try std.testing.expect(probs[@intCast(res_tok)] > 0.0);
    }
}

test "muse global review escalation gate skips easy queries and catches broken/high-entropy stalls" {
    const cfg = global_review.MuseReviewConfig{ .enabled = true };

    // 1. Confident Easy query -> 0% extra compute (.none)
    const st_easy = muse_types.MuseGenStats{
        .generated_tokens = 96,
        .think_tokens = 42,
        .avg_token_entropy = 0.22,
        .avg_token_margin = 4.5,
    };
    try std.testing.expectEqual(global_review.MuseReviewKind.none, global_review.classifyMuseEscalation(cfg, st_easy, false, 180, false));

    // 2. Disabled config -> always .none
    try std.testing.expectEqual(global_review.MuseReviewKind.none, global_review.classifyMuseEscalation(.{ .enabled = false }, st_easy, false, 0, true));

    // 3. Repetition loop or truncated empty answer -> hard_branch_judge (or tool_schema_audit if tools)
    try std.testing.expectEqual(global_review.MuseReviewKind.hard_branch_judge, global_review.classifyMuseEscalation(cfg, st_easy, false, 180, true));
    try std.testing.expectEqual(global_review.MuseReviewKind.tool_schema_audit, global_review.classifyMuseEscalation(cfg, st_easy, true, 180, true));
    const st_trunc = muse_types.MuseGenStats{ .generated_tokens = 256, .hit_max_tokens = true };
    try std.testing.expectEqual(global_review.MuseReviewKind.hard_branch_judge, global_review.classifyMuseEscalation(cfg, st_trunc, false, 0, false));

    // 4. Ambiguous tool call -> tool_schema_audit
    const st_tool = muse_types.MuseGenStats{ .generated_tokens = 120, .think_tokens = 60, .avg_token_entropy = 0.42 };
    try std.testing.expectEqual(global_review.MuseReviewKind.tool_schema_audit, global_review.classifyMuseEscalation(cfg, st_tool, true, 100, false));

    // 5. Moderate vs very high entropy long reasoning -> lightweight_audit vs hard_branch_judge
    const st_mid = muse_types.MuseGenStats{ .generated_tokens = 900, .think_tokens = 500, .avg_token_entropy = 0.52 };
    try std.testing.expectEqual(global_review.MuseReviewKind.lightweight_audit, global_review.classifyMuseEscalation(cfg, st_mid, false, 400, false));
    const st_hi = muse_types.MuseGenStats{ .generated_tokens = 1200, .think_tokens = 700, .avg_token_entropy = 0.68 };
    try std.testing.expectEqual(global_review.MuseReviewKind.hard_branch_judge, global_review.classifyMuseEscalation(cfg, st_hi, false, 400, false));
}

test "muse global review repetition loop detector, signature extractor, and utf8 safety" {
    const allocator = std.testing.allocator;

    // 1. Clean distinct tokens -> no loop
    var clean: [256]i32 = undefined;
    for (0..256) |i| clean[i] = @intCast(100 + i);
    try std.testing.expect(!global_review.detectRepetitionLoop(&clean));

    // 2. Repeating 32-token cycle x 8 -> detected loop
    var looped: [256]i32 = undefined;
    for (0..256) |i| looped[i] = @intCast(500 + (i % 32));
    try std.testing.expect(global_review.detectRepetitionLoop(&looped));

    // 3. Signature extraction: boxed math vs code/SVG bypass vs ATEM invokes
    const sig_math = global_review.extractMuseSignature(allocator, "Therefore the result is \\boxed{323}.", false);
    try std.testing.expectEqualStrings("323", sig_math);

    const sig_code = global_review.extractMuseSignature(allocator, "```python\ndef f(): return 1\n``` \\boxed{1}", false);
    try std.testing.expectEqualStrings("", sig_code);

    const sig_svg = global_review.extractMuseSignature(allocator, "<svg viewBox=\"0 0 100 100\"></svg>", false);
    try std.testing.expectEqualStrings("", sig_svg);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const atem_out = "<atem:function_calls>\n<atem:invoke name=\"write\"><atem:parameter name=\"path\">a.html</atem:parameter></atem:invoke>\n</atem:function_calls>";
    const sig_tool = global_review.extractMuseSignature(arena.allocator(), atem_out, true);
    try std.testing.expect(std.mem.indexOf(u8, sig_tool, "<atem:invoke name=\"write\">") != null);

    // 4. UTF-8 safe truncation never splits a 3-byte Chinese character
    const zh = "鹈鹕骑车测试";
    const pref = global_review.safeUtf8Prefix(zh, 5);
    try std.testing.expect(std.unicode.utf8ValidateSlice(pref));
    try std.testing.expectEqualStrings("鹈", pref);
}

test "muse think suppressor header->to=self->eom->to=user transitions, eom_gap, and early/meta/reverify exits" {
    // 1. computeEomGap exact & absent behavior
    const cands = [_]i32{ 10, 200007, 30, 40 };
    const unary = [_]f32{ 9.5, 6.2, 5.0, 2.0 };
    try std.testing.expectApproxEqAbs(@as(f32, 3.3), think_suppress.computeEomGap(&cands, &unary, 200007), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 99.0), think_suppress.computeEomGap(&cands, &unary, 200008), 1e-4);

    // 2. Meta-chatter + conclusion triggers clean <|eom|> exit
    var st = think_suppress.init(.{ .enabled = true }, 512);
    try std.testing.expectEqual(think_suppress.MusePhase.header, st.phase);
    _ = think_suppress.observePieceForTest(&st, 100, " to=self", 99.0);
    _ = think_suppress.observePieceForTest(&st, 200023, "<|message|>", 99.0);
    try std.testing.expectEqual(think_suppress.MusePhase.in_think, st.phase);

    const think_pieces = [_][]const u8{
        "Simple ",         "request",           ". ",    "17*19=", "323", ". ", "The answer is ", "323.\n\n",
        "Keep it concise", " and use markdown", ".\n\n",
    };
    for (think_pieces, 0..) |p, idx| {
        const out = think_suppress.observePieceForTest(&st, @intCast(500 + idx), p, 12.0);
        try std.testing.expectEqual(@as(i32, @intCast(500 + idx)), out);
    }
    const forced = think_suppress.observePieceForTest(&st, 999, "Next", 4.0);
    try std.testing.expectEqual(@as(i32, 200007), forced);
    try std.testing.expect(st.suppressed);
    try std.testing.expectEqual(muse_types.MuseSuppressReason.meta_chatter_exit, st.reason);
    try std.testing.expectEqual(think_suppress.MusePhase.header, st.phase);

    // 3. Re-verification exit after conclusion
    var st_rev = think_suppress.init(.{ .enabled = true }, 512);
    _ = think_suppress.observePieceForTest(&st_rev, 100, " to=self", 99.0);
    _ = think_suppress.observePieceForTest(&st_rev, 200023, "<|message|>", 99.0);
    _ = think_suppress.observePieceForTest(&st_rev, 1, "Compute 37*43=1591. ", 99.0);
    _ = think_suppress.observePieceForTest(&st_rev, 2, "The answer is 1591.\n\n", 99.0);
    for (0..15) |k| _ = think_suppress.observePieceForTest(&st_rev, @intCast(20 + k), "step ", 99.0);
    _ = think_suppress.observePieceForTest(&st_rev, 40, "Let me double check: ", 99.0);
    for (0..15) |k| _ = think_suppress.observePieceForTest(&st_rev, @intCast(50 + k), "calc ", 99.0);
    _ = think_suppress.observePieceForTest(&st_rev, 70, "Wait, let me verify again.\n", 99.0);
    const rev_out = think_suppress.observePieceForTest(&st_rev, 71, "More", 6.2);
    try std.testing.expectEqual(@as(i32, 200007), rev_out);
    try std.testing.expectEqual(muse_types.MuseSuppressReason.reverify_loop_exit, st_rev.reason);
}

test "muse think suppressor protects ATEM tool calls and large SVG/code while catching 24-gram think loops" {
    // 1. 24-gram repetition loop in to=self -> forced <|eom|>
    var st_loop = think_suppress.init(.{ .enabled = true }, 4096);
    _ = think_suppress.observePieceForTest(&st_loop, 100, " to=self", 99.0);
    _ = think_suppress.observePieceForTest(&st_loop, 200023, "<|message|>", 99.0);
    var broke_loop = false;
    for (0..400) |step| {
        const tid: i32 = @intCast(1000 + (step % 24));
        const out = think_suppress.observePieceForTest(&st_loop, tid, "x", 99.0);
        if (out == 200007) {
            broke_loop = true;
            break;
        }
    }
    try std.testing.expect(broke_loop);
    try std.testing.expectEqual(muse_types.MuseSuppressReason.ngram_loop_break, st_loop.reason);

    // 2. Active <atem:function_calls> tool call or high-budget (>8192) SVG output is NEVER killed by post-suppression tail cap
    var st_tool = think_suppress.init(.{ .enabled = true, .max_think_tokens = 12 }, 1024);
    _ = think_suppress.observePieceForTest(&st_tool, 100, " to=self", 99.0);
    _ = think_suppress.observePieceForTest(&st_tool, 200023, "<|message|>", 99.0);
    for (0..12) |k| _ = think_suppress.observePieceForTest(&st_tool, @intCast(10 + k), "a ", 99.0);
    try std.testing.expectEqual(@as(i32, 200007), think_suppress.observePieceForTest(&st_tool, 99, "b", 99.0));
    try std.testing.expectEqual(muse_types.MuseSuppressReason.hard_budget_cap, st_tool.reason);

    // Transition to assistant tool call channel
    _ = think_suppress.observePieceForTest(&st_tool, 200022, "<|start|>", 99.0);
    _ = think_suppress.observePieceForTest(&st_tool, 101, "assistant to=user", 99.0);
    _ = think_suppress.observePieceForTest(&st_tool, 200023, "<|message|>", 99.0);
    _ = think_suppress.observePieceForTest(&st_tool, 102, "<atem:function_calls><atem:invoke name=\"write\">", 99.0);
    try std.testing.expect(st_tool.in_tool_call);
    for (0..2200) |k| {
        const tid: i32 = @intCast(5000 + k);
        try std.testing.expectEqual(tid, think_suppress.observePieceForTest(&st_tool, tid, "p", 99.0));
    }

    // 3. Disabled mode is 100% identity pass-through
    var st_off = think_suppress.init(.{ .enabled = false, .max_think_tokens = 4 }, 64);
    _ = think_suppress.observePieceForTest(&st_off, 100, " to=self", 99.0);
    _ = think_suppress.observePieceForTest(&st_off, 200023, "<|message|>", 99.0);
    for (0..32) |k| {
        const tid: i32 = @intCast(300 + k);
        try std.testing.expectEqual(tid, think_suppress.observePieceForTest(&st_off, tid, "t ", 0.1));
    }
    try std.testing.expect(!st_off.suppressed);

    // 4. High-budget (>2048) tasks require higher token floor & meta_hits>=4 so creative SVG/code plans are never cut early
    var st_big = think_suppress.init(.{ .enabled = true }, 8192);
    _ = think_suppress.observePieceForTest(&st_big, 100, " to=self", 99.0);
    _ = think_suppress.observePieceForTest(&st_big, 200023, "<|message|>", 99.0);
    for (0..70) |k| _ = think_suppress.observePieceForTest(&st_big, @intCast(700 + k), "plan ", 99.0);
    _ = think_suppress.observePieceForTest(&st_big, 800, "Answer in Chinese. ", 99.0);
    for (0..8) |k| _ = think_suppress.observePieceForTest(&st_big, @intCast(810 + k), "svg ", 99.0);
    _ = think_suppress.observePieceForTest(&st_big, 820, "Ensure clarity.\n", 99.0);
    try std.testing.expectEqual(@as(i32, 821), think_suppress.observePieceForTest(&st_big, 821, "Draw", 99.0));
    try std.testing.expect(!st_big.suppressed);
}

test "muse ATEM tool template rendering, multiline HTML/SVG parsing, and multi-turn tool_output roundtrip" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const tools = [_][]const u8{
        "{\"type\":\"function\",\"function\":{\"name\":\"write\",\"description\":\"Write file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"file_path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"file_path\",\"content\"]}}}",
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Run shell\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},\"timeout\":{\"type\":\"integer\"},\"background\":{\"type\":\"boolean\"}}}}}",
    };

    // 1. Template rendering with tools + assistant tool_calls + tool output message
    const msgs = [_]ct.ChatMessage{
        .{ .role = "user", .content = "html+svg鹈鹕骑车" },
        .{
            .role = "assistant",
            .content = "Creating file.",
            .reasoning_content = "Design SVG layers.",
            .tool_calls_json = "[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"file_path\\\":\\\"pelican.html\\\",\\\"content\\\":\\\"<svg></svg>\\\"}\"}}]",
        },
        .{ .role = "tool", .content = "Wrote pelican.html successfully." },
    };
    const tnames = [_]?[]const u8{ null, null, "write" };
    const rendered = try muse_ct.applyMuseChatTemplate(aa, &msgs, .{
        .reasoning_effort = "medium",
        .tools_raw_json = &tools,
        .tool_names = &tnames,
    });
    try std.testing.expect(std.mem.indexOf(u8, rendered, "\"additionalProperties\": false") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., write)\", \"user\".") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>assistant to=commentary<|message|>Creating file.<|eom|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>assistant to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>tool write<|message|><tool_output name=\"write\">\nWrote pelican.html successfully.\n</tool_output><|eot|>") != null);

    // 2. Multi-segment ATEM parsing with multiline HTML+SVG & schema-typed bash args
    const raw_out =
        " to=self<|message|>Plan pelican bicycle SVG.<|eom|>" ++
        "<|start|>assistant to=commentary<|message|>Writing pelican.html.<|eom|>" ++
        "<|start|>assistant to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n" ++
        "<atem:parameter name=\"file_path\">pelican.html</atem:parameter>\n" ++
        "<atem:parameter name=\"content\"><!DOCTYPE html>\n<html><body><svg viewBox=\"0 0 800 600\"><title>鹈鹕骑车</title></svg></body></html></atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls><|eom|>" ++
        "<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n" ++
        "<atem:parameter name=\"command\">ls -la pelican.html</atem:parameter>\n" ++
        "<atem:parameter name=\"timeout\">30</atem:parameter>\n" ++
        "<atem:parameter name=\"background\">false</atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls><|eot|>";

    const turn = try tool_protocol.parseMuseOutput(aa, raw_out, &tools);
    try std.testing.expectEqualStrings("Plan pelican bicycle SVG.", turn.reasoning);
    try std.testing.expectEqualStrings("Writing pelican.html.", turn.content);
    try std.testing.expectEqual(@as(usize, 2), turn.calls.len);
    try std.testing.expectEqualStrings("write", turn.calls[0].name);
    var p0 = try std.json.parseFromSlice(std.json.Value, aa, turn.calls[0].arguments_json, .{});
    try std.testing.expectEqualStrings("pelican.html", p0.value.object.get("file_path").?.string);
    try std.testing.expect(std.mem.indexOf(u8, p0.value.object.get("content").?.string, "<svg viewBox=\"0 0 800 600\"><title>鹈鹕骑车</title></svg>") != null);
    try std.testing.expectEqualStrings("bash", turn.calls[1].name);
    var p1 = try std.json.parseFromSlice(std.json.Value, aa, turn.calls[1].arguments_json, .{});
    try std.testing.expectEqual(@as(i64, 30), p1.value.object.get("timeout").?.integer);
    try std.testing.expectEqual(false, p1.value.object.get("background").?.bool);
}
