const std = @import("std");
const build_options = @import("build_options");
const gguf = @import("format/gguf.zig");
const safetensors = @import("format/safetensors.zig");
const stage_plan = @import("model/stage_plan.zig");

fn writeMinimalShard(dir: std.fs.Dir, filename: []const u8, header_json: []const u8, payload_len: usize) !void {
    const f = try dir.createFile(filename, .{ .truncate = true });
    defer f.close();
    var hlen_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hlen_buf, @intCast(header_json.len), .little);
    try f.writeAll(&hlen_buf);
    try f.writeAll(header_json);
    if (payload_len > 0) {
        const zeros = try std.testing.allocator.alloc(u8, payload_len);
        defer std.testing.allocator.free(zeros);
        @memset(zeros, 0);
        try f.writeAll(zeros);
    }
}

test "safetensors parses Qwen3.5-0.8B config with tie_word_embeddings and resolves tied lm_head" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{
        \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
        \\  "model_type": "qwen3_5",
        \\  "tie_word_embeddings": true,
        \\  "text_config": {
        \\    "model_type": "qwen3_5_text",
        \\    "num_hidden_layers": 24,
        \\    "hidden_size": 1024,
        \\    "intermediate_size": 3584,
        \\    "num_attention_heads": 8,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "full_attention_interval": 4,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 16,
        \\    "vocab_size": 248320,
        \\    "tie_word_embeddings": true,
        \\    "mtp_num_hidden_layers": 1,
        \\    "rms_norm_eps": 1e-6,
        \\    "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25 }
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = cfg_json });

    const header =
        \\{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[8,1024],"data_offsets":[0,16384]}}
    ;
    try writeMinimalShard(tmp.dir, "model-00001-of-00001.safetensors", header, 16384);

    const dir_path = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(dir_path);

    var st = try safetensors.open(allocator, dir_path);
    defer safetensors.close(&st);

    try std.testing.expectEqualStrings("qwen35", st.config.arch);
    try std.testing.expect(!st.config.is_qwen4);
    try std.testing.expect(st.config.tie_word_embeddings);
    try std.testing.expectEqual(@as(u32, 24), st.config.block_count);
    try std.testing.expectEqual(@as(u32, 1024), st.config.embedding_length);
    try std.testing.expectEqual(@as(u32, 3584), st.config.feed_forward_length);
    try std.testing.expectEqual(@as(u32, 8), st.config.head_count);
    try std.testing.expectEqual(@as(u32, 2), st.config.head_count_kv);
    try std.testing.expectEqual(@as(u32, 16), st.config.ssm_group_count);
    try std.testing.expectEqual(@as(u32, 16), st.config.ssm_time_step_rank);
    try std.testing.expectEqual(@as(u32, 2048), st.config.ssm_inner_size);
    try std.testing.expectEqual(@as(u32, 6), gguf.numAttnLayers(st.config));
    try std.testing.expectEqual(@as(u32, 18), gguf.numRecrLayers(st.config));

    try std.testing.expect(safetensors.get(&st, "lm_head.weight") == null);
    try std.testing.expect(safetensors.isTiedLmHead(&st));
    try std.testing.expectEqualStrings("model.language_model.embed_tokens", safetensors.lmHeadBaseName(&st));
    const lm = safetensors.resolveLmHead(&st).?;
    const emb = safetensors.get(&st, "model.language_model.embed_tokens.weight").?;
    try std.testing.expectEqual(emb.data_start, lm.data_start);
    try std.testing.expectEqual(emb.data_end, lm.data_end);
}

test "safetensors parses non-512 hidden dim and rejects missing lm_head when untied" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{
        \\  "model_type": "qwen3_5",
        \\  "tie_word_embeddings": false,
        \\  "text_config": {
        \\    "model_type": "qwen3_5_text",
        \\    "num_hidden_layers": 16,
        \\    "hidden_size": 768,
        \\    "intermediate_size": 2304,
        \\    "num_attention_heads": 6,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_key_heads": 8,
        \\    "linear_num_value_heads": 16,
        \\    "vocab_size": 32768
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = cfg_json });
    const header =
        \\{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[4,768],"data_offsets":[0,6144]}}
    ;
    try writeMinimalShard(tmp.dir, "model-00001-of-00001.safetensors", header, 6144);

    const dir_path = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(dir_path);

    var st = try safetensors.open(allocator, dir_path);
    defer safetensors.close(&st);

    try std.testing.expect(!st.config.tie_word_embeddings);
    try std.testing.expect(!safetensors.isTiedLmHead(&st));
    try std.testing.expectEqual(@as(?safetensors.StTensor, null), safetensors.resolveLmHead(&st));
    try std.testing.expectEqual(@as(u32, 768), st.config.embedding_length);
    try std.testing.expectEqual(@as(u32, 2304), st.config.feed_forward_length);
    try std.testing.expectEqual(@as(u32, 2048), st.config.ssm_inner_size);

    const r = stage_plan.computeStageRanges(st.config.block_count, 1, false, false);
    try std.testing.expectEqual(@as(usize, 0), r[0].start);
    try std.testing.expectEqual(@as(usize, 16), r[0].end);
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @intCast(bits >> 16);
}

test "cuda bf16_gemv and multi4 handle non-512 and non-8 aligned hidden dims with < 1e-4 error" {
    if (build_options.cpu_only) return;
    const cuda = @import("ffi/cuda.zig");
    const allocator = std.testing.allocator;
    const ctx = try cuda.init(0);
    defer cuda.destroy(ctx);

    const dims = [_]usize{ 768, 771 };
    for (dims) |K| {
        const N: usize = 32;
        const M: usize = 2;
        const h_w = try allocator.alloc(u16, N * K);
        defer allocator.free(h_w);
        const h_x = try allocator.alloc(f32, M * K);
        defer allocator.free(h_x);
        const h_y = try allocator.alloc(f32, M * N);
        defer allocator.free(h_y);

        for (0..N) |r| {
            for (0..K) |c| {
                const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 17 + c * 31) % 19)) - 9)) * 0.05;
                h_w[r * K + c] = f32ToBf16(val);
            }
        }
        for (0..M) |m| {
            for (0..K) |c| {
                h_x[m * K + c] = @as(f32, @floatFromInt(@as(i32, @intCast((m * 13 + c * 7) % 15)) - 7)) * 0.03;
            }
        }

        const d_w = try cuda.mallocOn(0, h_w.len * @sizeOf(u16));
        defer cuda.freeOn(0, d_w);
        const d_x = try cuda.mallocOn(0, h_x.len * @sizeOf(f32));
        defer cuda.freeOn(0, d_x);
        const d_y = try cuda.mallocOn(0, h_y.len * @sizeOf(f32));
        defer cuda.freeOn(0, d_y);

        try cuda.h2d(ctx, d_w, @ptrCast(h_w.ptr), h_w.len * @sizeOf(u16));
        try cuda.h2d(ctx, d_x, @ptrCast(h_x.ptr), h_x.len * @sizeOf(f32));
        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
            ctx,
            @ptrCast(@alignCast(d_x)),
            @ptrCast(@alignCast(d_w)),
            @ptrCast(@alignCast(d_y)),
            @intCast(N),
            null,
            null,
            0,
            null,
            null,
            0,
            null,
            null,
            0,
            @intCast(M),
            @intCast(K),
        ));
        try cuda.d2h(ctx, @ptrCast(h_y.ptr), d_y, h_y.len * @sizeOf(f32));

        var max_err: f32 = 0.0;
        for (0..M) |m| {
            for (0..N) |r| {
                var acc: f32 = 0.0;
                for (0..K) |c| acc += safetensors.bf16ToF32(h_w[r * K + c]) * h_x[m * K + c];
                const err = @abs(acc - h_y[m * N + r]);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 1e-4);
    }
}

test "vision Qwen3.5-0.8B config, pure-text zero-overhead, and whitelist path security" {
    const alloc = std.testing.allocator;
    const vision_mod = @import("vision/root.zig");

    // 1. Qwen3.5-0.8B ViT dimensions (depth=12, dim=768, heads=12 -> head_dim=64, out=1024)
    const q35_vis = vision_mod.VisionConfig{
        .present = true,
        .depth = 12,
        .hidden_size = 768,
        .num_heads = 12,
        .intermediate_size = 3072,
        .out_hidden_size = 1024,
    };
    try std.testing.expectEqual(@as(u32, 64), vision_mod.config.headDim(q35_vis));
    try std.testing.expectEqual(@as(usize, 153), vision_mod.loader.expectedVisionTensorCount(12));
    try std.testing.expect(vision_mod.encoder.computeVitWorkspaceBytes(q35_vis, 12, 30) < 16 * 1024 * 1024);

    // 2. Pure-text model (0 visual.* tensors) reserves 0 bytes and stays disabled
    var st = safetensors.SafetensorsDir{
        .allocator = alloc,
        .dir_path = try alloc.dupe(u8, "."),
        .config = .{},
        .shards = std.ArrayList(safetensors.ShardMap).init(alloc),
        .tensors = std.StringHashMap(safetensors.StTensor).init(alloc),
        .arena = std.heap.ArenaAllocator.init(alloc),
    };
    defer safetensors.close(&st);
    const empty_est = vision_mod.loader.estimateVisionSlabBytes(&st, q35_vis);
    try std.testing.expect(!empty_est.present);
    try std.testing.expectEqual(@as(usize, 0), empty_est.slab_bytes);

    // 3. Canonical local whitelist blocks traversal and allows files strictly inside allow_dir
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(.{ .sub_path = "ok.png", .data = "dummy" });
    const allow_dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(allow_dir);
    const ok_path = try std.fs.path.join(alloc, &.{ allow_dir, "ok.png" });
    defer alloc.free(ok_path);
    const esc_path = try std.fs.path.join(alloc, &.{ allow_dir, "..", "etc", "passwd" });
    defer alloc.free(esc_path);
    try std.testing.expect(vision_mod.image_decode.isPathWithinWhitelist(alloc, ok_path, allow_dir));
    try std.testing.expect(!vision_mod.image_decode.isPathWithinWhitelist(alloc, "/etc/passwd", allow_dir));
    try std.testing.expect(!vision_mod.image_decode.isPathWithinWhitelist(alloc, esc_path, allow_dir));
    try std.testing.expect(!vision_mod.image_decode.isPathWithinWhitelist(alloc, allow_dir, allow_dir));
}
