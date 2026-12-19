const std = @import("std");
const model_types = @import("model/types.zig");
const think_suppressor = @import("sampling/think_suppressor.zig");
const global_branch_judge = @import("server/global_branch_judge.zig");
const global_review_pass = @import("server/global_review_pass.zig");

test "think_suppressor answer-phase 32-gram loop guard breaks infinite repetition without false triggers" {
    const prompt_think = [_]i32{ 10, 248068 };
    var ts = think_suppressor.init(.{ .enabled = true, .answer_stop_id = 248046 }, &prompt_think, 16384);
    try std.testing.expectEqual(@as(i32, 248069), think_suppressor.decideToken(&ts, 248069, 0.0, null));
    try std.testing.expect(!ts.in_think);

    for (0..250) |k| {
        const tok: i32 = @intCast(1000 + k);
        try std.testing.expectEqual(tok, think_suppressor.decideToken(&ts, tok, std.math.inf(f32), null));
    }
    try std.testing.expectEqual(think_suppressor.SuppressReason.none, ts.reason);

    for (0..4) |_| {
        for (0..40) |k| {
            const tok: i32 = @intCast(500 + k);
            try std.testing.expectEqual(tok, think_suppressor.decideToken(&ts, tok, std.math.inf(f32), null));
        }
    }
    try std.testing.expectEqual(think_suppressor.SuppressReason.none, ts.reason);

    var broke = false;
    for (0..600) |k| {
        const tok: i32 = @intCast(500 + (k % 40));
        const out = think_suppressor.decideToken(&ts, tok, std.math.inf(f32), null);
        if (out == 248046) {
            broke = true;
            break;
        }
    }
    try std.testing.expect(broke);
    try std.testing.expect(ts.suppressed);
    try std.testing.expectEqual(think_suppressor.SuppressReason.answer_loop_break, ts.reason);
}

test "global_branch_judge escalation gate protects Easy-50 and c=4 inflight while catching Hard failures" {
    const st_easy = model_types.GenerateStats{
        .think_tokens = 56,
        .loop_triggered_tokens = 0,
        .avg_token_entropy = 0.08,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.none,
        global_branch_judge.classifyEscalation(true, st_easy, false, 120, 1),
    );

    const st_easy_long = model_types.GenerateStats{
        .think_tokens = 3981,
        .loop_triggered_tokens = 157,
        .avg_token_entropy = 0.15,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.none,
        global_branch_judge.classifyEscalation(true, st_easy_long, false, 1100, 1),
    );

    const st_loop = model_types.GenerateStats{
        .think_tokens = 4055,
        .think_suppressed = true,
        .think_suppress_reason = .answer_loop_break,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.hard_parallel_judge,
        global_branch_judge.classifyEscalation(true, st_loop, false, 300, 1),
    );
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.lightweight_audit,
        global_branch_judge.classifyEscalation(true, st_loop, false, 300, 4),
    );

    const st_cap = model_types.GenerateStats{
        .think_tokens = 14336,
        .loop_triggered_tokens = 440,
        .think_suppressed = true,
        .think_suppress_reason = .hard_budget_cap,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.hard_parallel_judge,
        global_branch_judge.classifyEscalation(true, st_cap, false, 700, 1),
    );
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.none,
        global_branch_judge.classifyEscalation(true, st_cap, false, 700, 2),
    );
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.none,
        global_branch_judge.classifyEscalation(true, st_cap, false, 700, 4),
    );

    const st_hi_ent = model_types.GenerateStats{
        .think_tokens = 3588,
        .loop_triggered_tokens = 159,
        .avg_token_entropy = 0.348,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.hard_parallel_judge,
        global_branch_judge.classifyEscalation(true, st_hi_ent, false, 1500, 1),
    );

    const st_bfcl_ok = model_types.GenerateStats{ .think_tokens = 15, .loop_triggered_tokens = 0, .avg_token_entropy = 0.06 };
    const st_bfcl_amb = model_types.GenerateStats{ .think_tokens = 28, .loop_triggered_tokens = 2, .avg_token_entropy = 0.19 };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.none,
        global_branch_judge.classifyEscalation(true, st_bfcl_ok, true, 60, 1),
    );
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.lightweight_audit,
        global_branch_judge.classifyEscalation(true, st_bfcl_amb, true, 60, 1),
    );
}

test "global_branch_judge extractFinalSignature handles nested boxed, tool calls, and code fallback" {
    var arena_st = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_st.deinit();
    const aa = arena_st.allocator();

    const s_math = global_branch_judge.extractFinalSignature(aa, "First guess \\boxed{0}. Final: \\boxed{\\frac{-1+\\sqrt{17}}{2}}.", false);
    try std.testing.expectEqualStrings("\\frac{-1+\\sqrt{17}}{2}", s_math);

    const s_code = global_branch_judge.extractFinalSignature(aa, "```python\ndef solve():\n    return 1\n```", false);
    try std.testing.expectEqualStrings("", s_code);

    const t1 = global_branch_judge.extractFinalSignature(aa, "Sure!\n<tool_call>\n<function=foo></function>\n</tool_call>", true);
    const t2 = global_branch_judge.extractFinalSignature(aa, "Calling now:<tool_call>\n<function=foo></function>\n</tool_call>", true);
    try std.testing.expectEqualStrings(t1, t2);
    try std.testing.expectEqualStrings("__NO_TOOL__", global_branch_judge.extractFinalSignature(aa, "No available tool fits.", true));

    const utf8_s = "abc\xC4\xA0def";
    try std.testing.expectEqualStrings("abc", global_review_pass.safeUtf8Prefix(utf8_s, 4));
    const bad = "ok\xFFend";
    const clean = try global_review_pass.sanitizeUtf8(aa, bad);
    try std.testing.expect(std.unicode.utf8ValidateSlice(clean));
    try std.testing.expectEqualStrings("ok end", clean);
}
