const std = @import("std");
const gguf = @import("gguf.zig");
const tokenizer = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");
const metrics = @import("metrics.zig");
const adaptive_mtp = @import("adaptive_mtp.zig");
const batch_policy = @import("batch_policy.zig");

test "adaptive_mtp controller adapts smoothly across acceptance regimes" {
    // 1. High acceptance stays pinned at max_draft = 5
    var hi = adaptive_mtp.AdaptiveMtpController.init(true, 5, true);
    try std.testing.expectEqual(@as(usize, 5), hi.nextDraft(100));
    for (0..5) |_| hi.observe(5, 5);
    try std.testing.expectEqual(@as(usize, 5), hi.cur_draft);

    // 2. Low acceptance (1/5 repeatedly) drops from 5 -> 3 (or 2) quickly
    var lo = adaptive_mtp.AdaptiveMtpController.init(true, 5, true);
    for (0..6) |_| {
        const d = lo.nextDraft(100);
        lo.observe(d, 1);
    }
    try std.testing.expect(lo.cur_draft <= 3);

    // 3. Phase transition: after low regime, consecutive full accepts ramp back up to 5!
    for (0..6) |_| {
        const d = lo.nextDraft(100);
        lo.observe(d, d);
    }
    try std.testing.expectEqual(@as(usize, 5), lo.cur_draft);

    // 4. Disabled mode pins strictly to max_draft
    var fixed = adaptive_mtp.AdaptiveMtpController.init(false, 5, true);
    for (0..5) |_| fixed.observe(5, 0);
    try std.testing.expectEqual(@as(usize, 5), fixed.nextDraft(100));
}

test "prometheus metrics registry formatting and histograms" {
    const allocator = std.testing.allocator;
    var reg = metrics.MetricsRegistry.init("Qwen4-35B-A3B-FP8", true, 5, 2, .{
        .max_context_tokens = 312000,
        .max_contexts = 10,
        .gpu_kv_pages_total = 19500,
        .gpu_kv_pages_used = 195,
    });
    reg.incInflight();
    reg.recordRequest(.{
        .endpoint = .chat,
        .ok = true,
        .prompt_tokens = 100,
        .cached_tokens = 40,
        .prefill_tokens = 60,
        .generated_tokens = 120,
        .prefill_ms = 80.0,
        .decode_ms = 600.0,
        .evict_restore_ms = 10.0,
        .draft_total = 100,
        .draft_accepted = 85,
        .effective_mtp_draft = 5,
    }, .{
        .max_context_tokens = 312000,
        .max_contexts = 10,
        .active_contexts = 1,
        .gpu_kv_pages_total = 19500,
        .gpu_kv_pages_used = 390,
        .salt_prefix_hits_total = 1,
        .salt_prefix_tokens_saved_total = 40,
    });
    reg.decInflight();

    const text = try reg.formatPrometheus(allocator);
    defer allocator.free(text);

    try std.testing.expect(std.mem.indexOf(u8, text, "# TYPE orlm_ttft_seconds histogram") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_requests_total{endpoint=\"chat\",status=\"ok\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_ttft_seconds_bucket{le=\"0.10\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_ttft_seconds_bucket{le=\"0.05\"} 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_mtp_acceptance_ratio 0.8500") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_last_decode_tokens_per_second 200.00") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_gpu_kv_utilization_ratio 0.0200") != null);
}

test "chat_template basic formatting" {
    const allocator = std.testing.allocator;
    const msgs = [_]chat_template.ChatMessage{
        .{ .role = "system", .content = "You are a helpful assistant." },
        .{ .role = "user", .content = "Write a quicksort in Zig." },
    };
    const rendered = try chat_template.applyChatTemplate(allocator, &msgs, .{
        .enable_thinking = true,
        .reasoning_effort = "medium",
    });
    defer allocator.free(rendered);

    const expected = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a quicksort in Zig.<|im_end|>\n<|im_start|>assistant\n<think>\n";
    try std.testing.expectEqualStrings(expected, rendered);
}

test "qwen4 chat_template formatting" {
    const allocator = std.testing.allocator;
    const msgs = [_]chat_template.ChatMessage{
        .{ .role = "user", .content = "What is 2+2?" },
    };
    const rendered_hi = try chat_template.applyChatTemplate(allocator, &msgs, .{
        .enable_thinking = true,
        .reasoning_effort = "high",
        .is_qwen4 = true,
    });
    defer allocator.free(rendered_hi);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>",
        rendered_hi,
    );

    const rendered_off = try chat_template.applyChatTemplate(allocator, &msgs, .{
        .enable_thinking = false,
        .is_qwen4 = true,
    });
    defer allocator.free(rendered_off);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>",
        rendered_off,
    );
}

test "gguf and tokenizer golden vectors if model present" {
    const allocator = std.testing.allocator;
    const model_path = "/opt/models/Qwen3.8-27B-UD-Q4_K_M.gguf";
    var gf = gguf.GgufFile.open(allocator, model_path) catch |err| {
        if (err == error.FileNotFound) return; // local dev box without model
        return err;
    };
    defer gf.close();

    try std.testing.expectEqual(@as(u32, 64), gf.config.block_count);
    try std.testing.expectEqual(@as(u32, 1), gf.config.nextn_predict_layers);
    try std.testing.expectEqual(@as(u32, 5120), gf.config.embedding_length);
    try std.testing.expectEqual(@as(u32, 16), gf.config.numAttnLayers());
    try std.testing.expectEqual(@as(u32, 48), gf.config.numRecrLayers());

    var tok = try tokenizer.Tokenizer.init(allocator, &gf);
    defer tok.deinit();

    const Case = struct { text: []const u8, expected: []const i32 };
    const cases = [_]Case{
        .{
            .text = "The capital of France is",
            .expected = &.{ 760, 6511, 314, 9338, 369 },
        },
        .{
            .text = "Hello, world! 1234567890",
            .expected = &.{ 9419, 11, 1814, 0, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 15 },
        },
        .{
            .text = "你好世界！这是一个测试。Zig + CUDA 推理引擎。",
            .expected = &.{ 109266, 96748, 6115, 109455, 99449, 1710, 57, 339, 478, 52965, 220, 111892, 104170, 1710 },
        },
        .{
            .text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a quicksort in Zig.<|im_end|>\n<|im_start|>assistant\n<think>\n",
            .expected = &.{ 248045, 8678, 198, 2523, 513, 264, 10631, 17313, 13, 248046, 198, 248045, 846, 198, 7734, 264, 3841, 6646, 303, 71253, 13, 248046, 198, 248045, 74455, 198, 248068, 198 },
        },
        .{
            .text = "def fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n",
            .expected = &.{ 727, 15336, 1393, 1590, 198, 262, 460, 307, 413, 307, 2564, 220, 16, 745, 15336, 1393, 12, 16, 8, 478, 15336, 1393, 12, 17, 8, 198 },
        },
    };

    for (cases) |tc| {
        const ids = try tok.encode(allocator, tc.text, true);
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(i32, tc.expected, ids);

        const decoded = try tok.decode(allocator, ids);
        defer allocator.free(decoded);
        try std.testing.expectEqualStrings(tc.text, decoded);
    }
}

test "continuous batching policy handles salt isolation, FIFO admission, and MTP gating" {
    try std.testing.expectEqual(@as(usize, 1), batch_policy.clampMaxBatch(0));
    try std.testing.expectEqual(@as(usize, 4), batch_policy.clampMaxBatch(4));
    try std.testing.expectEqual(batch_policy.MAX_BATCH, batch_policy.clampMaxBatch(99));

    // Un-salted requests never conflict and batch up to max_batch
    const active_empty: []const []const u8 = &.{};
    const pend_unsalted = [_]?[]const u8{ null, null, null, null };
    try std.testing.expectEqual(@as(?usize, 0), batch_policy.pickNextAdmissible(&pend_unsalted, active_empty, 4));
    // With 3 more unsalted requests waiting, single-stream MTP is disabled so all 4 enter batched decode immediately
    try std.testing.expect(!batch_policy.shouldAllowMtpOnAdmit(true, 0, pend_unsalted[1..], null, 4));

    // Single request alone enables MTP fast path!
    const pend_empty: []const ?[]const u8 = &.{};
    try std.testing.expect(batch_policy.shouldAllowMtpOnAdmit(true, 0, pend_empty, "sess-A", 4));
    try std.testing.expect(!batch_policy.shouldAllowMtpOnAdmit(false, 0, pend_empty, "sess-A", 4));
    try std.testing.expect(!batch_policy.shouldAllowMtpOnAdmit(true, 1, pend_empty, "sess-B", 4));

    // Same-salt conflict skips colliding request and admits non-colliding request behind it!
    const active_a = [_][]const u8{"sess-A"};
    const pend_mixed = [_]?[]const u8{ "sess-A", "sess-B", null };
    try std.testing.expect(batch_policy.saltConflictsWithActive(" sess-A ", &active_a));
    try std.testing.expect(!batch_policy.saltConflictsWithActive("sess-B", &active_a));
    try std.testing.expect(!batch_policy.saltConflictsWithActive(null, &active_a));
    try std.testing.expectEqual(@as(?usize, 1), batch_policy.pickNextAdmissible(&pend_mixed, &active_a, 4));

    // When ONLY same-salt request is behind sess-A, sess-A still gets full single-stream MTP!
    const pend_same = [_]?[]const u8{"sess-A"};
    try std.testing.expect(batch_policy.shouldAllowMtpOnAdmit(true, 0, &pend_same, "sess-A", 4));

    // Capacity limit enforced
    const active_full = [_][]const u8{ "", "", "", "" };
    try std.testing.expectEqual(@as(?usize, null), batch_policy.pickNextAdmissible(&pend_unsalted, &active_full, 4));
}
