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
        .generated_tokens = 16384,
        .loop_triggered_tokens = 440,
        .think_suppressed = true,
        .think_suppress_reason = .hard_budget_cap,
    };
    const st_cap_confident = model_types.GenerateStats{
        .think_tokens = 10240,
        .generated_tokens = 10766,
        .avg_token_entropy = 0.43,
        .think_suppressed = true,
        .think_suppress_reason = .hard_budget_cap,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.none,
        global_branch_judge.classifyEscalation(true, st_cap_confident, false, 700, 1),
    );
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
        .avg_token_entropy = 0.512,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.hard_parallel_judge,
        global_branch_judge.classifyEscalation(true, st_hi_ent, false, 1500, 1),
    );

    const st_bfcl_ok = model_types.GenerateStats{ .think_tokens = 15, .loop_triggered_tokens = 0, .avg_token_entropy = 0.35 };
    const st_bfcl_amb = model_types.GenerateStats{ .think_tokens = 28, .loop_triggered_tokens = 2, .avg_token_entropy = 0.45 };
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

test "think_suppressor Round-4 stall_early_pivot aborts stalled tunnels without cutting healthy derivations" {
    const prompt_think = [_]i32{ 10, 248068 };
    // Unconstrained 16384 mode -> smart auto hard_budget caps at 10,240t (0 unclosed truncations!)
    var ts = think_suppressor.init(.{ .enabled = true }, &prompt_think, 16384);
    try std.testing.expectEqual(@as(usize, 10240), ts.hard_budget);

    // Simulate healthy 4500-token reasoning with only 3 stall cues -> MUST NOT cut!
    ts.think_tokens = 4500;
    ts.stall_cues = 3;
    ts.at_sentence_end = true;
    try std.testing.expectEqual(@as(i32, 1234), think_suppressor.decideToken(&ts, 1234, 9.0, null));
    try std.testing.expectEqual(think_suppressor.SuppressReason.none, ts.reason);

    // Mid-tunnel 6700t with 18 stall cues -> clean .stall_early_pivot!
    ts.think_tokens = 6700;
    ts.stall_cues = 18;
    ts.at_sentence_end = true;
    try std.testing.expectEqual(@as(i32, 248069), think_suppressor.decideToken(&ts, 1234, 9.0, null));
    try std.testing.expect(ts.suppressed);
    try std.testing.expectEqual(think_suppressor.SuppressReason.stall_early_pivot, ts.reason);

    // Deep dead-end 8800t with no conclusion + backtracking stalls -> clean .stall_early_pivot!
    var ts2 = think_suppressor.init(.{ .enabled = true }, &prompt_think, 16384);
    ts2.think_tokens = 8800;
    ts2.stall_cues = 8;
    ts2.has_conclusion = false;
    ts2.at_para_end = true;
    try std.testing.expectEqual(@as(i32, 248069), think_suppressor.decideToken(&ts2, 1234, 9.0, null));
    try std.testing.expectEqual(think_suppressor.SuppressReason.stall_early_pivot, ts2.reason);

    // Regression guard: coding transition "let me write a clean" at 122t MUST NOT kill unconcluded problem!
    var ts_code = think_suppressor.init(.{ .enabled = true }, &prompt_think, 16384);
    ts_code.think_tokens = 122;
    _ = think_suppressor.observePieceForTest(&ts_code, 55, "Let me write a clean DP solution.", 8.0);
    try std.testing.expect(ts_code.in_think);
    try std.testing.expectEqual(think_suppressor.SuppressReason.none, ts_code.reason);

    // Verify global_branch_judge routes high-entropy .stall_early_pivot while skipping confident Pass-1 pivots!
    const st_pivot = model_types.GenerateStats{
        .think_tokens = 6700,
        .avg_token_entropy = 0.52,
        .think_suppressed = true,
        .think_suppress_reason = .stall_early_pivot,
    };
    const st_pivot_confident = model_types.GenerateStats{
        .think_tokens = 6059,
        .generated_tokens = 6500,
        .avg_token_entropy = 0.41,
        .think_suppressed = true,
        .think_suppress_reason = .stall_early_pivot,
    };
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.none,
        global_branch_judge.classifyEscalation(true, st_pivot_confident, false, 500, 1),
    );
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.hard_parallel_judge,
        global_branch_judge.classifyEscalation(true, st_pivot, false, 300, 1),
    );
    try std.testing.expectEqual(
        global_branch_judge.EscalationKind.lightweight_audit,
        global_branch_judge.classifyEscalation(true, st_pivot, false, 300, 4),
    );
}

test "goal_anchor extracts domain and compact UTF-8-safe goal constraints from ChatML" {
    const ga = @import("sampling/goal_anchor.zig");
    const math_p = "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nFind the remainder when 2^100 is divided by 7. Put answer in \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n";
    const a_math = ga.extractAnchorFromText(math_p, false);
    try std.testing.expectEqual(ga.DomainKind.math, a_math.domain);
    try std.testing.expect(std.mem.indexOf(u8, a_math.slice(), "2^100") != null);

    const tool_p = "<|im_start|>system\n<tools>\n{\"name\":\"f\"}\n</tools><|im_end|>\n<|im_start|>user\nBook a flight.<|im_end|>\n";
    const a_tool = ga.extractAnchorFromText(tool_p, false);
    try std.testing.expectEqual(ga.DomainKind.tool, a_tool.domain);
    try std.testing.expectEqualStrings("Book a flight.", a_tool.slice());

    const mm_p = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is the angle x?<|im_end|>\n";
    const a_mm = ga.extractAnchorFromText(mm_p, true);
    try std.testing.expectEqual(ga.DomainKind.multimodal, a_mm.domain);
    try std.testing.expectEqualStrings("What is the angle x?", a_mm.slice());
}

test "think_suppressor preserves long agentic/tool_call outputs past 2048t while keeping 16K prose cap" {
    const prompt_think = [_]i32{ 10, 248068 };
    // High-budget agentic session (65535) must NOT truncate SVG/code tool_call at 2048t after stall_early_pivot!
    var ts_long = think_suppressor.init(.{ .enabled = true }, &prompt_think, 65535);
    ts_long.in_think = false;
    ts_long.suppressed = true;
    ts_long.reason = .stall_early_pivot;
    ts_long.ans_tokens = 2048;
    const tok_long = think_suppressor.decideToken(&ts_long, 1234, 0.0, null);
    try std.testing.expectEqual(@as(i32, 1234), tok_long);

    // Active <tool_call> even at 16384 budget must NOT truncate at 2048t!
    var ts_tc = think_suppressor.init(.{ .enabled = true }, &prompt_think, 16384);
    ts_tc.in_think = false;
    ts_tc.suppressed = true;
    ts_tc.reason = .stall_early_pivot;
    ts_tc.ans_hash_cleared = true;
    ts_tc.in_tool_call = true;
    ts_tc.ans_tokens = 2048;
    const tok_tc = think_suppressor.decideToken(&ts_tc, 1234, 0.0, null);
    try std.testing.expectEqual(@as(i32, 1234), tok_tc);

    // Non-tool 16K prose eval retains 2048t tail cap
    var ts_prose = think_suppressor.init(.{ .enabled = true }, &prompt_think, 16384);
    ts_prose.in_think = false;
    ts_prose.suppressed = true;
    ts_prose.reason = .stall_early_pivot;
    ts_prose.ans_hash_cleared = true;
    ts_prose.ans_tokens = 2048;
    const tok_prose = think_suppressor.decideToken(&ts_prose, 1234, 0.0, null);
    try std.testing.expectEqual(ts_prose.cfg.answer_stop_id, tok_prose);
}
