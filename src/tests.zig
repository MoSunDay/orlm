const std = @import("std");
const gguf = @import("format/gguf.zig");
const tokenizer = @import("text/tokenizer.zig");
const chat_template = @import("text/chat_template.zig");
const sampler = @import("sampling/sampler.zig");
const adaptive_mtp = @import("sampling/adaptive_mtp.zig");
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
