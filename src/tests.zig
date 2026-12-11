const std = @import("std");
const gguf = @import("format/gguf.zig");
const tokenizer = @import("text/tokenizer.zig");
const chat_template = @import("text/chat_template.zig");
const sampler = @import("sampling/sampler.zig");
const adaptive_mtp = @import("sampling/adaptive_mtp.zig");
const arena = @import("cache/salt/arena.zig");
const stage_plan = @import("model/stage_plan.zig");
const metrics = @import("server/metrics.zig");
const batch_policy = @import("server/batch_policy.zig");

test "adaptive_mtp controller adapts smoothly across acceptance regimes" {
    var hi = adaptive_mtp.init(true, 5, true);
    try std.testing.expectEqual(@as(usize, 5), adaptive_mtp.nextDraft(&hi, 100));
    for (0..5) |_| adaptive_mtp.observe(&hi, 5, 5);
    try std.testing.expectEqual(@as(usize, 5), hi.cur_draft);

    var lo = adaptive_mtp.init(true, 5, true);
    for (0..6) |_| {
        const d = adaptive_mtp.nextDraft(&lo, 100);
        adaptive_mtp.observe(&lo, d, 1);
    }
    try std.testing.expect(lo.cur_draft <= 3);

    for (0..6) |_| {
        const d = adaptive_mtp.nextDraft(&lo, 100);
        adaptive_mtp.observe(&lo, d, d);
    }
    try std.testing.expectEqual(@as(usize, 5), lo.cur_draft);

    var fixed = adaptive_mtp.init(false, 5, true);
    for (0..5) |_| adaptive_mtp.observe(&fixed, 5, 0);
    try std.testing.expectEqual(@as(usize, 5), fixed.cur_draft);
}

test "prometheus metrics registry formatting and histograms" {
    const allocator = std.testing.allocator;
    var reg = metrics.init("Qwen4-35B-A3B-FP8", true, 5, 2, .{
        .max_context_tokens = 312000,
        .max_contexts = 10,
        .gpu_kv_pages_total = 19500,
        .gpu_kv_pages_used = 195,
    });
    metrics.incInflight(&reg);
    metrics.recordRequest(&reg, .{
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
    metrics.decInflight(&reg);

    const text = try metrics.formatPrometheus(&reg, allocator);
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
    var gf = gguf.open(allocator, model_path) catch |err| {
        if (err == error.FileNotFound) return;
        return err;
    };
    defer gguf.close(&gf);

    try std.testing.expectEqual(@as(u32, 64), gf.config.block_count);
    try std.testing.expectEqual(@as(u32, 1), gf.config.nextn_predict_layers);
    try std.testing.expectEqual(@as(u32, 5120), gf.config.embedding_length);
    try std.testing.expectEqual(@as(u32, 16), gguf.numAttnLayers(gf.config));
    try std.testing.expectEqual(@as(u32, 48), gguf.numRecrLayers(gf.config));

    var tok = try tokenizer.init(allocator, &gf);
    defer tokenizer.deinit(&tok);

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
        const ids = try tokenizer.encode(&tok, allocator, tc.text, true);
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(i32, tc.expected, ids);

        const decoded = try tokenizer.decode(&tok, allocator, ids);
        defer allocator.free(decoded);
        try std.testing.expectEqualStrings(tc.text, decoded);
    }
}

test "continuous batching policy handles salt isolation, FIFO admission, and MTP gating" {
    try std.testing.expectEqual(@as(usize, 1), batch_policy.clampMaxBatch(0));
    try std.testing.expectEqual(@as(usize, 4), batch_policy.clampMaxBatch(4));
    try std.testing.expectEqual(batch_policy.MAX_BATCH, batch_policy.clampMaxBatch(99));

    const active_empty: []const []const u8 = &.{};
    const pend_unsalted = [_]?[]const u8{ null, null, null, null };
    try std.testing.expectEqual(@as(?usize, 0), batch_policy.pickNextAdmissible(&pend_unsalted, active_empty, 4));
    try std.testing.expect(!batch_policy.shouldAllowMtpOnAdmit(true, 0, pend_unsalted[1..], null, 4));

    const pend_empty: []const ?[]const u8 = &.{};
    try std.testing.expect(batch_policy.shouldAllowMtpOnAdmit(true, 0, pend_empty, "sess-A", 4));
    try std.testing.expect(!batch_policy.shouldAllowMtpOnAdmit(false, 0, pend_empty, "sess-A", 4));
    try std.testing.expect(!batch_policy.shouldAllowMtpOnAdmit(true, 1, pend_empty, "sess-B", 4));

    const active_a = [_][]const u8{"sess-A"};
    const pend_mixed = [_]?[]const u8{ "sess-A", "sess-B", null };
    try std.testing.expect(batch_policy.saltConflictsWithActive(" sess-A ", &active_a));
    try std.testing.expect(!batch_policy.saltConflictsWithActive("sess-B", &active_a));
    try std.testing.expect(!batch_policy.saltConflictsWithActive(null, &active_a));
    try std.testing.expectEqual(@as(?usize, 1), batch_policy.pickNextAdmissible(&pend_mixed, &active_a, 4));

    const pend_same = [_]?[]const u8{"sess-A"};
    try std.testing.expect(batch_policy.shouldAllowMtpOnAdmit(true, 0, &pend_same, "sess-A", 4));

    const active_full = [_][]const u8{ "", "", "", "" };
    try std.testing.expectEqual(@as(?usize, null), batch_policy.pickNextAdmissible(&pend_unsalted, &active_full, 4));
}

test "pinned host arena coalesces adjacent freed spans and reclaims tail" {
    const allocator = std.testing.allocator;
    var a = try arena.init(allocator, 64 * 1024, false);
    defer arena.deinit(&a);

    const s1 = arena.alloc(&a, 4096).?;
    const s2 = arena.alloc(&a, 8192).?;
    const s3 = arena.alloc(&a, 4096).?;
    try std.testing.expectEqual(@as(usize, 16384), a.used_bytes);

    arena.free(&a, s2);
    arena.free(&a, s1);
    arena.free(&a, s3);
    try std.testing.expectEqual(@as(usize, 0), a.used_bytes);
    try std.testing.expectEqual(@as(usize, 0), a.committed_tail);
}

test "pipeline stage range partitioning balances 2-GPU Qwen4 layers" {
    const r = stage_plan.computeStageRanges(40, 2, true, true);
    try std.testing.expectEqual(@as(usize, 0), r[0].start);
    try std.testing.expectEqual(@as(usize, 21), r[0].end);
    try std.testing.expectEqual(@as(usize, 21), r[1].start);
    try std.testing.expectEqual(@as(usize, 40), r[1].end);
    try std.testing.expectEqual(@as(?usize, 0), stage_plan.tensorOwnerStage("model.language_model.layers.0.self_attn.q_proj.weight", r[0..2], true));
    try std.testing.expectEqual(@as(?usize, 1), stage_plan.tensorOwnerStage("model.language_model.layers.25.mlp.gate.weight", r[0..2], true));
    try std.testing.expectEqual(@as(?usize, 1), stage_plan.tensorOwnerStage("mtp.layers.0.mlp.gate.weight", r[0..2], true));
    try std.testing.expectEqual(@as(?usize, null), stage_plan.tensorOwnerStage("model.language_model.embed_tokens.weight", r[0..2], true));
}

test "sampler greedy and speculative rejection sampling" {
    const allocator = std.testing.allocator;
    const logits = [_]f32{ 0.1, 3.5, -1.0, 2.0 };
    try std.testing.expectEqual(@as(i32, 1), sampler.argmax(&logits));

    var smpl = sampler.init(12345);
    const greedy_tok = try sampler.sample(&smpl, allocator, &logits, .{ .temperature = 0.0 });
    try std.testing.expectEqual(@as(i32, 1), greedy_tok);

    const v_ok = try sampler.verifyDraftOrResample(&smpl, allocator, &logits, 1, .{ .temperature = 0.0 });
    try std.testing.expect(v_ok.accepted);
    try std.testing.expectEqual(@as(i32, 1), v_ok.token);

    const v_rej = try sampler.verifyDraftOrResample(&smpl, allocator, &logits, 0, .{ .temperature = 0.0 });
    try std.testing.expect(!v_rej.accepted);
    try std.testing.expectEqual(@as(i32, 1), v_rej.token);
}
