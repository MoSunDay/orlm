const std = @import("std");
const gguf = @import("format/gguf.zig");
const tokenizer = @import("text/tokenizer.zig");
const chat_template = @import("text/chat_template.zig");
comptime {
    _ = @import("text/tool_call.zig");
}
const sampler = @import("sampling/sampler.zig");
const adaptive_mtp = @import("sampling/adaptive_mtp.zig");
const think_suppressor = @import("sampling/think_suppressor.zig");
const loop_trigger = @import("sampling/loop_trigger.zig");
const context_review = @import("sampling/context_review.zig");
const arena = @import("cache/salt/arena.zig");
const salt_session = @import("cache/salt/session.zig");
const salt_transcript = @import("cache/salt/transcript.zig");
const stage_plan = @import("model/stage_plan.zig");
const model_spec = @import("model/model_spec.zig");
const host_slab = @import("model/host_slab.zig");
const host_relocate = @import("model/host_relocate.zig");
const model_types = @import("model/types.zig");
const metrics = @import("server/metrics.zig");
const batch_policy = @import("server/batch_policy.zig");
const server_http = @import("server/http.zig");
const model_pool = @import("server/model_pool.zig");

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

test "model_spec parses aliases, per-model GPU/MTP overrides, and computes GPU partitions" {
    const allocator = std.testing.allocator;
    const def_gpus = [_]i32{ 0, 1 };

    const s1 = try model_spec.parseModelSpec("/opt/models/Qwen4-35B-A3B-FP8", &def_gpus);
    try std.testing.expectEqualStrings("Qwen4-35B-A3B-FP8", s1.id);
    try std.testing.expectEqual(@as(usize, 2), s1.gpu_count);
    try std.testing.expectEqual(@as(u32, 0b11), model_spec.gpuMask(model_spec.gpuIdsSlice(&s1)));

    const s2 = try model_spec.parseModelSpec("qwen38=/opt/models/Qwen3.8-27B-FP8@gpu=2,mtp=3,fp8_dense=true", &def_gpus);
    try std.testing.expectEqualStrings("qwen38", s2.id);
    try std.testing.expectEqualStrings("/opt/models/Qwen3.8-27B-FP8", s2.path);
    try std.testing.expectEqual(@as(usize, 1), s2.gpu_count);
    try std.testing.expectEqual(@as(i32, 2), s2.gpu_ids[0]);
    try std.testing.expectEqual(@as(?usize, 3), s2.mtp_draft_override);
    try std.testing.expectEqual(@as(?bool, true), s2.fp8_dense_override);

    const s3 = try model_spec.parseModelSpec("/opt/models/Qwen3.8-27B-UD-Q4_K_M.gguf@gpus=2;no-mtp", &def_gpus);
    try std.testing.expectEqualStrings("Qwen3.8-27B-UD-Q4_K_M", s3.id);
    try std.testing.expectEqual(@as(usize, 1), s3.gpu_count);
    try std.testing.expectEqual(@as(?bool, false), s3.enable_mtp_override);

    // Hybrid topology: model 0 on GPUs {0,1}, models 1 & 2 sharing GPU {2} -> 2 independent partitions!
    const masks = [_]u32{
        model_spec.gpuMask(model_spec.gpuIdsSlice(&s1)),
        model_spec.gpuMask(model_spec.gpuIdsSlice(&s2)),
        model_spec.gpuMask(model_spec.gpuIdsSlice(&s3)),
    };
    var layout = try model_spec.computeGpuPartitions(allocator, &masks);
    defer model_spec.freePartitionLayout(allocator, &layout);

    try std.testing.expectEqual(@as(usize, 2), layout.partitions.len);
    try std.testing.expectEqual(@as(usize, 0), layout.model_to_part[0]);
    try std.testing.expectEqual(@as(usize, 1), layout.model_to_part[1]);
    try std.testing.expectEqual(@as(usize, 1), layout.model_to_part[2]);
    try std.testing.expectEqual(@as(u32, 0b011), layout.partitions[0].gpu_mask);
    try std.testing.expectEqual(@as(u32, 0b100), layout.partitions[1].gpu_mask);
}

test "host_slab allocation and pure-function weight pointer relocation preserve exact offsets" {
    var slab = try host_slab.allocSlab(64 * 1024, false);
    defer host_slab.freeSlab(&slab);
    slab.used = 32 * 1024;

    const host_base = @intFromPtr(slab.ptr);
    const dev_base: usize = 0x7F00_1000_0000;

    const w_off: usize = 512;
    const s_off: usize = 4096;
    const n_off: usize = 8192;

    const orig_t = model_types.GpuTensor{
        .ptr = @ptrFromInt(host_base + w_off),
        .scales_ptr = @ptrFromInt(host_base + s_off),
        .qtype = 100,
        .n_rows = 2048,
        .n_cols = 2048,
    };
    const rel_t = host_relocate.relocateTensor(orig_t, host_base, slab.used, dev_base);
    try std.testing.expectEqual(dev_base + w_off, @intFromPtr(rel_t.ptr));
    try std.testing.expectEqual(dev_base + s_off, @intFromPtr(rel_t.scales_ptr.?));
    try std.testing.expectEqual(@as(i32, 2048), rel_t.n_rows);

    var fake_shard_data = [_]u8{ 1, 2, 3, 4 };
    var fake_shards = [_][]const u8{&fake_shard_data};
    const orig_ple = model_types.PleWeights{
        .present = true,
        .shards = &fake_shards,
        .key_proj = orig_t,
        .value_proj = orig_t,
        .norm_key = @ptrFromInt(host_base + n_off),
        .norm_query = @ptrFromInt(host_base + n_off + 256),
        .norm_conv = @ptrFromInt(host_base + n_off + 512),
        .conv1d = @ptrFromInt(host_base + n_off + 768),
    };
    const rel_ple = host_relocate.relocatePle(orig_ple, host_base, slab.used, dev_base);
    try std.testing.expectEqual(dev_base + n_off, @intFromPtr(rel_ple.norm_key));
    try std.testing.expectEqual(dev_base + n_off + 768, @intFromPtr(rel_ple.conv1d));
    // Host-RAM mmap shards MUST stay untouched at host address
    try std.testing.expectEqual(@intFromPtr(&fake_shard_data), @intFromPtr(rel_ple.shards[0].ptr));
}

test "cross-model SharedSaltStore tracks model switches, isolates per-model caches, and continues transcripts" {
    const allocator = std.testing.allocator;
    const store = try salt_session.initStore(allocator, 64 * 1024, 2, "", false);
    defer salt_session.deinitStore(store);

    // Turn 1 on Qwen4
    const t1_in = [_]chat_template.ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Codename is NOVA-7." },
    };
    try salt_transcript.recordSessionTurn(store, "sess-1", "Qwen4-35B-A3B-FP8", &t1_in, "Noted NOVA-7.", null, false);

    var lm_buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("Qwen4-35B-A3B-FP8", salt_session.getSessionLastModel(store, "sess-1", &lm_buf).?);

    // Attach per-model KV context for Qwen4
    {
        store.mu.lock();
        defer store.mu.unlock();
        const sess = store.sessions.get("sess-1").?;
        const c4 = try salt_session.getOrCreateModelContextLocked(store, sess, "Qwen4-35B-A3B-FP8");
        try c4.tokens.appendSlice(&.{ 10, 20, 30 });
        c4.location = .host_evicted;
        c4.host_span = arena.alloc(&store.host_arena, 4096).?;
    }

    // Turn 2 switches to Qwen3.8 using continue_session=true (incremental user message!)
    var req_arena = std.heap.ArenaAllocator.init(allocator);
    defer req_arena.deinit();
    const t2_inc = [_]chat_template.ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Repeat the codename." },
    };
    const combined = try salt_transcript.buildContinuedMessages(store, req_arena.allocator(), "sess-1", &t2_inc);
    try std.testing.expectEqual(@as(usize, 4), combined.len);
    try std.testing.expectEqualStrings("system", combined[0].role);
    try std.testing.expectEqualStrings("Codename is NOVA-7.", combined[1].content);
    try std.testing.expectEqualStrings("Noted NOVA-7.", combined[2].content);
    try std.testing.expectEqualStrings("Repeat the codename.", combined[3].content);

    try salt_transcript.recordSessionTurn(store, "sess-1", "Qwen3.8-27B-FP8", &t2_inc, "NOVA-7", null, true);
    try std.testing.expectEqualStrings("Qwen3.8-27B-FP8", salt_session.getSessionLastModel(store, "sess-1", &lm_buf).?);

    // Switch back to Qwen4 -> Qwen4 context & tokens MUST still be intact!
    {
        store.mu.lock();
        defer store.mu.unlock();
        const sess = store.sessions.get("sess-1").?;
        try std.testing.expectEqual(@as(u64, 1), sess.model_switches);
        try std.testing.expectEqual(@as(usize, 5), sess.messages.items.len);
        const switched = try salt_session.touchSessionModelLocked(store, sess, "Qwen4-35B-A3B-FP8");
        try std.testing.expect(switched);
        try std.testing.expectEqual(@as(u64, 2), sess.model_switches);
        try std.testing.expectEqual(@as(u64, 2), store.stats.total_cross_model_switches);

        const c4_again = sess.model_ctxs.get("Qwen4-35B-A3B-FP8").?;
        try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30 }, c4_again.tokens.items);
        try std.testing.expectEqual(salt_session.ContextLocation.host_evicted, c4_again.location);
    }

    // Create 2 more sessions -> max_contexts=2 purges oldest idle session and frees its arena span!
    const u_msg = [_]chat_template.ChatMessage{.{ .role = "user", .content = "hi" }};
    try salt_transcript.recordSessionTurn(store, "sess-2", "Qwen4-35B-A3B-FP8", &u_msg, "ok", null, false);
    try salt_transcript.recordSessionTurn(store, "sess-3", "Qwen4-35B-A3B-FP8", &u_msg, "ok", null, false);
    try std.testing.expectEqual(@as(usize, 2), store.sessions.count());
    try std.testing.expectEqual(@as(usize, 0), store.host_arena.used_bytes);
    try std.testing.expectEqual(salt_session.DeleteStatus.deleted, salt_session.deleteSession(store, "sess-2"));
    try std.testing.expectEqual(salt_session.DeleteStatus.not_found, salt_session.deleteSession(store, "sess-2"));
}

test "prometheus metrics include multi-model residency and cross-model switch gauges" {
    const allocator = std.testing.allocator;
    var reg = metrics.init("Qwen4-35B-A3B-FP8", true, 5, 2, .{
        .models_registered = 3,
        .models_gpu_resident = 2,
        .models_ram_cached = 1,
        .cross_model_sessions = 4,
        .cross_model_session_switches_total = 7,
    });
    metrics.recordModelSwitch(&reg, 4250.0, "Qwen3.8-27B-FP8", null);
    const text = try metrics.formatPrometheus(&reg, allocator);
    defer allocator.free(text);

    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_models_registered 3") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_models_ram_cached 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_model_switches_total 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_last_model_switch_seconds 4.250000") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_cross_model_sessions 4") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "orlm_cross_model_session_switches_total 7") != null);
}

test "model_pool resolves aliases, sticky auto routing via SharedSaltStore, and 404 errors" {
    const allocator = std.testing.allocator;
    const store = try salt_session.initStore(allocator, 16 * 1024, 4, "", false);
    defer salt_session.deinitStore(store);

    var dummy_tok: tokenizer.Tokenizer = undefined;
    var entries = [_]model_pool.ModelEntry{
        .{
            .id = "q4",
            .alias_basename = "Qwen4-35B-A3B-FP8",
            .path = "/opt/models/Qwen4-35B-A3B-FP8",
            .cfg = .{ .name = "Qwen4-35B-A3B-FP8" },
            .tok = &dummy_tok,
            .residency = .gpu_resident,
        },
        .{
            .id = "q38",
            .alias_basename = "Qwen3.8-27B-FP8",
            .path = "/opt/models/Qwen3.8-27B-FP8",
            .cfg = .{ .name = "Qwen3.8-27B-FP8" },
            .tok = &dummy_tok,
            .residency = .ram_cached,
        },
    };
    var pool = model_pool.ModelPool{
        .allocator = allocator,
        .salt_store = store,
        .models = &entries,
        .default_model_idx = 0,
    };

    try std.testing.expectEqual(@as(usize, 0), try model_pool.resolveModel(&pool, "q4", null));
    try std.testing.expectEqual(@as(usize, 1), try model_pool.resolveModel(&pool, "Qwen3.8-27B-FP8", null));
    try std.testing.expectEqual(@as(usize, 1), try model_pool.resolveModel(&pool, "qwen3.8-27b-fp8", null));
    try std.testing.expectEqual(@as(usize, 1), try model_pool.resolveModel(&pool, "/opt/models/Qwen3.8-27B-FP8", null));
    try std.testing.expectError(error.ModelNotFound, model_pool.resolveModel(&pool, "nonexistent", null));

    // Record session turn on q38 -> "auto" / omitted model should stick to q38!
    const u_msg = [_]chat_template.ChatMessage{.{ .role = "user", .content = "hi" }};
    try salt_transcript.recordSessionTurn(store, "sticky-1", "q38", &u_msg, "ok", null, false);
    try std.testing.expectEqual(@as(usize, 1), try model_pool.resolveModel(&pool, "auto", "sticky-1"));
    try std.testing.expectEqual(@as(usize, 1), try model_pool.resolveModel(&pool, null, "sticky-1"));
    // Unseen salt with "auto" falls back to GPU-resident model (index 0)
    try std.testing.expectEqual(@as(usize, 0), try model_pool.resolveModel(&pool, "auto", "brand-new"));

    // HTTP helper extraction checks
    const body = "{\"model\":\"q38\",\"extra_body\":{\"cache_salt\":\"s-9\",\"continue_session\":true}}";
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("q38", server_http.extractModel(parsed.value.object).?);
    try std.testing.expectEqualStrings("s-9", server_http.extractSalt(parsed.value.object, "hdr-salt").?);
    try std.testing.expect(server_http.extractContinueSession(parsed.value.object));
}

test "think_suppressor exits early on meta-chatter, loops, and budget without hurting active derivation" {
    const prompt_think = [_]i32{ 248045, 74455, 198, 248068 };

    // 1. High-gap active math derivation should NOT be interrupted early
    var st1 = think_suppressor.init(.{ .enabled = true, .max_think_tokens = 200 }, &prompt_think, 1024);
    try std.testing.expect(st1.in_think);
    for (0..30) |k| {
        const tok = think_suppressor.observePieceForTest(&st1, @intCast(100 + k), " x + 1 = 2.", 9.5);
        try std.testing.expectEqual(@as(i32, @intCast(100 + k)), tok);
    }
    try std.testing.expect(st1.in_think);
    try std.testing.expect(!st1.suppressed);

    // 2. Meta-chatter after conclusion at sentence boundary exits cleanly (never kills unconcluded coding!)
    var st2 = think_suppressor.init(.{ .enabled = true, .min_think_tokens = 4, .max_think_tokens = 200 }, &prompt_think, 1024);
    const meta_pieces = [_][]const u8{ "Therefore", " the", " answer", " is", " 4.", " Simple", " factual", " question", ".", " Answer", " in", " Chinese", "." };
    var exited_meta = false;
    for (meta_pieces, 0..) |p, k| {
        const out = think_suppressor.observePieceForTest(&st2, @intCast(200 + k), p, 5.0);
        if (out == 248069) {
            exited_meta = true;
            break;
        }
    }
    try std.testing.expect(exited_meta);
    try std.testing.expectEqual(think_suppressor.SuppressReason.meta_chatter_exit, st2.reason);

    // 3. Exact 24-gram repetition loop breaks immediately (repeat >= limit)
    var st3 = think_suppressor.init(.{ .enabled = true, .max_think_tokens = 200, .ngram_repeat_limit = 5 }, &prompt_think, 1024);
    var broke_loop = false;
    for (0..120) |k| {
        const tid: i32 = @intCast(500 + (k % 24));
        const out = think_suppressor.observePieceForTest(&st3, tid, " step", 12.0);
        if (out == 248069) {
            broke_loop = true;
            break;
        }
    }
    try std.testing.expect(broke_loop);
    try std.testing.expectEqual(think_suppressor.SuppressReason.ngram_loop_break, st3.reason);

    // 4. Hard budget guarantees answer reserve
    var st4 = think_suppressor.init(.{ .enabled = true, .max_think_tokens = 12 }, &prompt_think, 256);
    var hit_cap = false;
    for (0..20) |k| {
        const out = think_suppressor.observePieceForTest(&st4, @intCast(900 + k), " eq", 15.0);
        if (out == 248069) {
            hit_cap = true;
            break;
        }
    }
    try std.testing.expect(hit_cap);
    try std.testing.expectEqual(think_suppressor.SuppressReason.hard_budget_cap, st4.reason);

    // 5. Sampler penalties & HTTP extraction
    var logits = [_]f32{ 2.0, -1.0, 5.0, 3.0 };
    const hist = [_]i32{ 0, 1, 0 };
    sampler.applyPenalties(&logits, &hist, .{ .presence_penalty = 0.5, .repetition_penalty = 2.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), logits[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -2.5), logits[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), logits[2], 1e-5);

    // 6. GLM-5.4 Loop stage planner keeps [16..28) single-GPU on Stage 1
    const r2 = stage_plan.computeStageRangesWithLoop(40, 2, true, true, 16, 28);
    try std.testing.expectEqual(@as(usize, 0), r2[0].start);
    try std.testing.expectEqual(@as(usize, 16), r2[0].end);
    try std.testing.expectEqual(@as(usize, 16), r2[1].start);
    try std.testing.expectEqual(@as(usize, 40), r2[1].end);
}

test "loop_trigger high-confidence skip, ambiguity/missing-path triggers, CPU entropy, and ratio guardrail" {
    const peaked = [_]f32{ 20.0, 0.0, -5.0, -5.0 };
    const p_peak = loop_trigger.computeProbeCpu(&peaked, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), p_peak.margin(), 1e-4);
    try std.testing.expect(p_peak.entropy < 1e-4);

    const split2 = [_]f32{ 10.0, 10.0, -30.0, -30.0 };
    const p_split = loop_trigger.computeProbeCpu(&split2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), p_split.margin(), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, @log(@as(f32, 2.0))), p_split.entropy, 1e-4);

    var st = loop_trigger.init(.{
        .enabled = true,
        .tau_margin = 1.6,
        .tau_entropy = 0.55,
        .tau_struct_margin = 3.2,
        .tau_deep_margin = 0.45,
        .max_k = 2,
        .max_trigger_ratio = 0.25,
        .min_tokens_for_cap = 20,
        .struct_window_ent_min = 0.20,
    });
    const d_skip = loop_trigger.decideWithPiece(&st, .{ .top1_logit = 12.0, .top2_logit = 6.0, .entropy = 0.02 }, 10, " the", true, 248069);
    try std.testing.expectEqual(loop_trigger.TriggerKind.skip, d_skip.kind);
    try std.testing.expectEqual(@as(u8, 0), d_skip.k_iters);

    // Non-trivial reasoning depth -> ambiguity and structural cues activate cleanly
    st.think_tokens = 150;
    const d_k1 = loop_trigger.decideWithPiece(&st, .{ .top1_logit = 8.0, .top2_logit = 7.0, .entropy = 0.65 }, 11, " Case", true, 248069);
    try std.testing.expectEqual(loop_trigger.TriggerKind.ambig_k1, d_k1.kind);
    try std.testing.expectEqual(@as(u8, 1), d_k1.k_iters);

    const d_k2 = loop_trigger.decideWithPiece(&st, .{ .top1_logit = 8.0, .top2_logit = 7.8, .entropy = 1.40 }, 12, " 1", true, 248069);
    try std.testing.expectEqual(loop_trigger.TriggerKind.deep_ambig_k2, d_k2.kind);
    try std.testing.expectEqual(@as(u8, 2), d_k2.k_iters);

    const d_struct = loop_trigger.decideWithPiece(&st, .{ .top1_logit = 10.0, .top2_logit = 7.6, .entropy = 0.62 }, 248069, "</think>", true, 248069);
    try std.testing.expectEqual(loop_trigger.TriggerKind.struct_missing_path_k1, d_struct.kind);
    try std.testing.expectEqual(@as(u32, 1), st.struct_triggered_tokens);

    for (0..22) |k| {
        _ = loop_trigger.decideWithPiece(&st, .{ .top1_logit = 10.0, .top2_logit = 9.0, .entropy = 0.70 }, @intCast(50 + k), " x", true, 248069);
    }
    const d_cap = loop_trigger.decideWithPiece(&st, .{ .top1_logit = 10.0, .top2_logit = 9.0, .entropy = 0.70 }, 99, " y", true, 248069);
    try std.testing.expectEqual(loop_trigger.TriggerKind.skip, d_cap.kind);
}

test "loop_trigger force_all and Round-2 [20..40) single-stage placement" {
    var st1 = loop_trigger.init(.{ .enabled = true, .force_all = true, .max_k = 1 });
    for (0..40) |k| {
        const dec = loop_trigger.decideWithPiece(&st1, .{ .top1_logit = 30.0, .top2_logit = 0.0, .entropy = 0.0 }, @intCast(k), " ok", false, 248069);
        try std.testing.expectEqual(@as(u8, 1), dec.k_iters);
    }
    try std.testing.expectEqual(@as(u32, 40), st1.triggered_tokens);

    var st2 = loop_trigger.init(.{ .enabled = true, .force_all = true, .max_k = 2 });
    const dec2 = loop_trigger.decideWithPiece(&st2, .{ .top1_logit = 30.0, .top2_logit = 0.0, .entropy = 0.0 }, 1, " ok", false, 248069);
    try std.testing.expectEqual(@as(u8, 2), dec2.k_iters);
    try std.testing.expectEqual(@as(u32, 1), st2.k2_tokens);

    const r_gl = stage_plan.computeStageRangesWithLoop(40, 2, true, true, 20, 40);
    try std.testing.expectEqual(@as(usize, 0), r_gl[0].start);
    try std.testing.expectEqual(@as(usize, 20), r_gl[0].end);
    try std.testing.expectEqual(@as(usize, 20), r_gl[1].start);
    try std.testing.expectEqual(@as(usize, 40), r_gl[1].end);
}

test "context_review skips confident easy queries and fires 1-shot missing_path, verify, and stall_pivot" {
    const prompt_think = [_]i32{ 10, 248068 };
    var cr = context_review.init(.{ .enabled = true });
    var ts = think_suppressor.init(.{ .enabled = true }, &prompt_think, 16384);
    var lt = loop_trigger.init(.{ .enabled = true });
    ts.think_tokens = 45;
    lt.total_tokens = 45;
    lt.entropy_sum = 1.5; // avg_ent = 0.033 (high confidence easy!)
    try std.testing.expectEqual(context_review.ReviewKind.none, context_review.checkCloseReview(&cr, &ts, &lt, 120, 16000));

    // Complex multi-constraint prompt with short rushed think + Qwen3.8 calibrated ambiguity -> missing_path
    lt.entropy_sum = 21.0; // avg_ent = 0.467
    try std.testing.expectEqual(context_review.ReviewKind.missing_path, context_review.checkCloseReview(&cr, &ts, &lt, 420, 16000));

    // Hard uncertain conclusion -> verify_conclusion
    ts.think_tokens = 1200;
    lt.total_tokens = 1200;
    lt.entropy_sum = 560.0; // avg_ent = 0.467
    lt.margin_sum = 6000.0; // avg_margin = 5.0
    try std.testing.expectEqual(context_review.ReviewKind.verify_conclusion, context_review.checkCloseReview(&cr, &ts, &lt, 180, 14000));

    // Mid-trajectory dead-end stall -> stall_pivot, then 1-shot cap prevents second activation!
    ts.think_tokens = 3600;
    ts.stall_cues = 18;
    try std.testing.expectEqual(context_review.ReviewKind.stall_pivot, context_review.checkStallPivot(&cr, &ts, &lt, 12000));
    context_review.markActivated(&cr, &ts, .stall_pivot, false);
    try std.testing.expectEqual(context_review.ReviewKind.none, context_review.checkStallPivot(&cr, &ts, &lt, 12000));
    try std.testing.expectEqual(@as(usize, 3600 + 1024), ts.grace_until_tok);
}

test "attnTier 3-tier dynamic split selection" {
    const types = @import("model/types.zig");
    const dense_cfg = gguf.ModelConfig{};
    try std.testing.expectEqual(@as(usize, 0), types.attnTier(dense_cfg, 32));
    try std.testing.expectEqual(@as(usize, 0), types.attnTier(dense_cfg, types.SHORT_ATTN_MAX_POS));
    try std.testing.expectEqual(@as(usize, 1), types.attnTier(dense_cfg, types.SHORT_ATTN_MAX_POS + 1));
    try std.testing.expectEqual(@as(usize, 1), types.attnTier(dense_cfg, 4096));

    var qsa_cfg = gguf.ModelConfig{};
    qsa_cfg.indexer_n_heads = 4;
    qsa_cfg.indexer_head_dim = 128;
    qsa_cfg.indexer_compress_ratio = 4;
    qsa_cfg.indexer_budget = 2048;
    try std.testing.expectEqual(@as(usize, 0), types.attnTier(qsa_cfg, 128));
    try std.testing.expectEqual(@as(usize, 1), types.attnTier(qsa_cfg, 512));
    try std.testing.expectEqual(@as(usize, 1), types.attnTier(qsa_cfg, 2048));
    try std.testing.expectEqual(@as(usize, 2), types.attnTier(qsa_cfg, 2052));
}

test "fp8E4M3ToF32 and quantizeFp8B128ToInt4G32 roundtrip" {
    const safetensors = @import("format/safetensors.zig");
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), safetensors.fp8E4M3ToF32(0x00), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), safetensors.fp8E4M3ToF32(0x7F), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), safetensors.fp8E4M3ToF32(safetensors.f32ToFp8E4M3(1.0)), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -3.5), safetensors.fp8E4M3ToF32(safetensors.f32ToFp8E4M3(-3.5)), 1e-4);

    const N: usize = 128;
    const K: usize = 128;
    var fp8_buf: [N * K]u8 = undefined;
    var scales = [_]f32{0.05};
    for (0..N) |r| {
        for (0..K) |c| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r + c) % 15)) - 7)) * 1.0;
            fp8_buf[r * K + c] = safetensors.f32ToFp8E4M3(v);
        }
    }
    const q4 = try safetensors.quantizeFp8B128ToInt4G32(std.testing.allocator, &fp8_buf, &scales, N, K);
    defer std.testing.allocator.free(q4.q4);
    defer std.testing.allocator.free(q4.scales_f16);
    try std.testing.expectEqual(N * (K / 2), q4.q4.len);
    try std.testing.expectEqual(N * (K / 32), q4.scales_f16.len);
    for (0..32) |c| {
        const b = q4.q4[c / 2];
        const nib: i32 = if ((c & 1) == 0) @as(i32, b & 0xF) - 8 else @as(i32, b >> 4) - 8;
        const sc: f32 = @floatCast(@as(f16, @bitCast(q4.scales_f16[0])));
        const got = @as(f32, @floatFromInt(nib)) * sc;
        const exp_v = safetensors.fp8E4M3ToF32(fp8_buf[c]) * scales[0];
        try std.testing.expectApproxEqAbs(exp_v, got, 0.06);
    }
}

test "adaptive_mtp d=1..8 online EMA cost calibration and escalation/contraction" {

    // 1. Bounds & exact geometric expectedTokens(p, d)
    try std.testing.expectEqual(@as(usize, 8), adaptive_mtp.MAX_DRAFT);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 + 0.9 + 0.81 + 0.729), adaptive_mtp.expectedTokens(0.9, 3), 1e-6);

    // 2. First observation auto-scales entire prior to true hardware (e.g. fast TP=2 ~11ms)
    var ctrl = adaptive_mtp.init(true, 8, true);
    try std.testing.expectEqual(@as(usize, 8), ctrl.max_draft);
    try std.testing.expectEqual(@as(usize, 2), ctrl.min_draft);
    try std.testing.expect(!ctrl.calibrated);

    // Simulate fast TP=2 curve (~10 + 0.65*d ms) with high acceptance (p ~ 0.95) -> should escalate to d=7..8
    for (0..25) |_| {
        const d = adaptive_mtp.nextDraft(&ctrl, 64);
        const sim_ms = 9.5 + 0.65 * @as(f64, @floatFromInt(d));
        adaptive_mtp.observeWithLatency(&ctrl, d, d, sim_ms);
    }
    try std.testing.expect(ctrl.calibrated);
    try std.testing.expect(ctrl.cur_draft >= 7);
    try std.testing.expect(adaptive_mtp.observedStepCost(&ctrl, ctrl.cur_draft) < 18.0);

    // 3. Outlier spike rejection (e.g. 300ms pause must be clamped and not ruin calibration)
    const before_spike = adaptive_mtp.observedStepCost(&ctrl, ctrl.cur_draft);
    adaptive_mtp.updateStepCost(&ctrl, ctrl.cur_draft, 300.0);
    const after_spike = adaptive_mtp.observedStepCost(&ctrl, ctrl.cur_draft);
    try std.testing.expect(after_spike < before_spike * 1.30);

    // 4. Low acceptance regime (p ~ 0.35) -> must contract cleanly to d=2..3
    for (0..20) |_| {
        const d = adaptive_mtp.nextDraft(&ctrl, 64);
        const sim_ms = 9.5 + 0.8 * @as(f64, @floatFromInt(d));
        adaptive_mtp.observeWithLatency(&ctrl, d, if (d >= 2) 1 else 0, sim_ms);
    }
    try std.testing.expect(ctrl.cur_draft <= 3);
}

test "profile_json countMoeHistogram exact unique & bucket distribution" {
    const pj = @import("model/profile_json.zig");
    const routing = [_]i32{
        7,  7,  7,  7,  12, 12, 12, 99, 99, 99,
        20, 20, 21, 21, 22, 22, 23, 23, 1,  2,
        3,  4,  5,  6,  8,  9,  10, 11,
    };
    const h = pj.countMoeHistogram(&routing);
    try std.testing.expectEqual(@as(usize, 17), h.n_uniq);
    try std.testing.expectEqual(@as(usize, 10), h.c1);
    try std.testing.expectEqual(@as(usize, 4), h.c2);
    try std.testing.expectEqual(@as(usize, 3), h.c3p);
    try std.testing.expectEqual(h.n_uniq, h.c1 + h.c2 + h.c3p);
}

test {
    _ = @import("tp_tests.zig");
    _ = @import("tests_global_review.zig");
    _ = @import("tests_qwen35.zig");
    _ = @import("tests_dynareason.zig");
    _ = @import("tests_dynareason_gen.zig");
    _ = @import("tests_muse.zig");
    _ = @import("vision/root.zig");
}
