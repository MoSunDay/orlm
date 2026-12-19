const std = @import("std");
const gguf = @import("format/gguf.zig");
const safetensors = @import("format/safetensors.zig");
const tp_plan = @import("model/tp_plan.zig");
const tp_batch = @import("model/tp_batch.zig");
const global_loop = @import("model/global_loop.zig");
const types = @import("model/types.zig");

fn makeQwen4Config() gguf.ModelConfig {
    var cfg = gguf.ModelConfig{};
    cfg.is_qwen4 = true;
    cfg.block_count = 40;
    cfg.embedding_length = 2048;
    cfg.head_count = 16;
    cfg.head_count_kv = 2;
    cfg.key_length = 256;
    cfg.value_length = 256;
    cfg.rope_dim_count = 64;
    cfg.ssm_state_size = 128;
    cfg.ssm_group_count = 16;
    cfg.ssm_time_step_rank = 32;
    cfg.ssm_inner_size = 4096;
    cfg.num_experts = 256;
    cfg.num_experts_per_tok = 8;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 512;
    cfg.vocab_size = 248320;
    return cfg;
}

test "tp_plan computeTpLocalConfig Qwen4-35B-A3B exact TP=2 dimensions & error checks" {
    const cfg = makeQwen4Config();
    const loc = try tp_plan.computeTpLocalConfig(cfg, 2);
    try std.testing.expectEqual(@as(u32, 8), loc.head_count);
    try std.testing.expectEqual(@as(u32, 1), loc.head_count_kv);
    try std.testing.expectEqual(@as(u32, 8), loc.ssm_group_count);
    try std.testing.expectEqual(@as(u32, 16), loc.ssm_time_step_rank);
    try std.testing.expectEqual(@as(u32, 2048), loc.ssm_inner_size);
    try std.testing.expectEqual(@as(u32, 256), loc.moe_intermediate_size);
    try std.testing.expectEqual(@as(u32, 256), loc.shared_expert_intermediate_size);
    try std.testing.expectEqual(@as(u32, 124160), loc.vocab_size);
    try std.testing.expectEqual(@as(usize, 0), tp_plan.vocabOffset(cfg, .{ .rank = 0, .world_size = 2 }));
    try std.testing.expectEqual(@as(usize, 124160), tp_plan.vocabOffset(cfg, .{ .rank = 1, .world_size = 2 }));

    try std.testing.expectEqual(tp_plan.ParallelMode.tp, try tp_plan.parseParallelMode("tp"));
    try std.testing.expectEqual(tp_plan.ParallelMode.pp, try tp_plan.parseParallelMode("pp"));
    try std.testing.expectError(error.InvalidParallelMode, tp_plan.parseParallelMode("ep"));

    var bad_kv = cfg;
    bad_kv.head_count_kv = 1;
    try std.testing.expectError(error.TpKvHeadNotDivisible, tp_plan.computeTpLocalConfig(bad_kv, 2));

    var bad_moe = cfg;
    bad_moe.moe_intermediate_size = 192;
    try std.testing.expectError(error.TpMoeNotBlock128Aligned, tp_plan.computeTpLocalConfig(bad_moe, 2));
}

test "tp_plan row_shard + col_shard FP8-B128 GEMV sum matches full matrix" {
    const alloc = std.testing.allocator;
    const N_inter: usize = 256;
    const K: usize = 256;
    const Out: usize = 256;

    // Build deterministic FP8-B128 gate [256, 256] and down [256, 256]
    const w_gate = try alloc.alloc(u8, N_inter * K);
    defer alloc.free(w_gate);
    const s_gate = try alloc.alloc(f32, (N_inter / 128) * (K / 128));
    defer alloc.free(s_gate);
    const w_down = try alloc.alloc(u8, Out * N_inter);
    defer alloc.free(w_down);
    const s_down = try alloc.alloc(f32, (Out / 128) * (N_inter / 128));
    defer alloc.free(s_down);

    for (0..w_gate.len) |i| w_gate[i] = safetensors.f32ToFp8E4M3(@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.125);
    for (0..s_gate.len) |i| s_gate[i] = 0.5 + 0.25 * @as(f32, @floatFromInt(i));
    for (0..w_down.len) |i| w_down[i] = safetensors.f32ToFp8E4M3(@as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 11)) - 5)) * 0.125);
    for (0..s_down.len) |i| s_down[i] = 0.75 + 0.125 * @as(f32, @floatFromInt(i));

    var x: [K]f32 = undefined;
    for (0..K) |k| x[k] = @as(f32, @floatFromInt(@as(i32, @intCast(k % 9)) - 4)) * 0.2;

    // Reference full: h = silu(W_gate @ x), y_full = W_down @ h
    var h_full: [N_inter]f32 = undefined;
    for (0..N_inter) |r| {
        var acc: f32 = 0.0;
        for (0..K) |c| {
            const sc = s_gate[(r / 128) * (K / 128) + (c / 128)];
            acc += safetensors.fp8E4M3ToF32(w_gate[r * K + c]) * sc * x[c];
        }
        h_full[r] = acc / (1.0 + @exp(-acc));
    }
    var y_full: [Out]f32 = undefined;
    for (0..Out) |r| {
        var acc: f32 = 0.0;
        for (0..N_inter) |c| {
            const sc = s_down[(r / 128) * (N_inter / 128) + (c / 128)];
            acc += safetensors.fp8E4M3ToF32(w_down[r * N_inter + c]) * sc * h_full[c];
        }
        y_full[r] = acc;
    }

    // Sharded TP=2: gate row_shard + down col_shard + AllReduce sum
    var y_tp: [Out]f32 = .{0.0} ** Out;
    for (0..2) |rank| {
        const rs = tp_plan.TpRankSpec{ .rank = rank, .world_size = 2 };
        const wg_r = try tp_plan.sliceMatrixBytes(alloc, w_gate, N_inter, K, 1, tp_plan.specRow(rs));
        defer alloc.free(wg_r);
        const sg_r = try tp_plan.sliceFp8Scales(alloc, s_gate, N_inter, K, tp_plan.specRow(rs));
        defer alloc.free(sg_r);
        const wd_r = try tp_plan.sliceMatrixBytes(alloc, w_down, Out, N_inter, 1, tp_plan.specCol(rs));
        defer alloc.free(wd_r);
        const sd_r = try tp_plan.sliceFp8Scales(alloc, s_down, Out, N_inter, tp_plan.specCol(rs));
        defer alloc.free(sd_r);

        const l_inter = N_inter / 2;
        var h_loc: [N_inter / 2]f32 = undefined;
        for (0..l_inter) |r| {
            var acc: f32 = 0.0;
            for (0..K) |c| {
                const sc = sg_r[(r / 128) * (K / 128) + (c / 128)];
                acc += safetensors.fp8E4M3ToF32(wg_r[r * K + c]) * sc * x[c];
            }
            h_loc[r] = acc / (1.0 + @exp(-acc));
        }
        for (0..Out) |r| {
            var acc: f32 = 0.0;
            for (0..l_inter) |c| {
                const sc = sd_r[(r / 128) * (l_inter / 128) + (c / 128)];
                acc += safetensors.fp8E4M3ToF32(wd_r[r * l_inter + c]) * sc * h_loc[c];
            }
            y_tp[r] += acc;
        }
    }
    for (0..Out) |r| {
        try std.testing.expectApproxEqAbs(y_full[r], y_tp[r], 1e-4);
    }
}

test "tp_plan gdn_qkv_head_shard exact 3-segment Q/K/V, conv1d, and FP8 scales alignment" {
    const alloc = std.testing.allocator;
    const cfg = makeQwen4Config();
    const H_k: usize = cfg.ssm_group_count; // 16
    const H_v: usize = cfg.ssm_time_step_rank; // 32
    const D: usize = cfg.ssm_state_size; // 128
    const conv_dim: usize = (2 * H_k + H_v) * D; // 8192

    // 1. Verify conv1d.weight [8192, 4] F32 3-segment Q/K/V head slicing
    const conv_full = try alloc.alloc(f32, conv_dim * 4);
    defer alloc.free(conv_full);
    for (0..conv_dim) |ch| {
        for (0..4) |tap| {
            conv_full[ch * 4 + tap] = @as(f32, @floatFromInt(ch * 10 + tap));
        }
    }

    const l_hk = H_k / 2; // 8
    const l_hv = H_v / 2; // 16
    const l_conv = (2 * l_hk + l_hv) * D; // 4096
    for (0..2) |rank| {
        const sp = tp_plan.specGdnQkv(.{ .rank = rank, .world_size = 2 }, cfg);
        const conv_loc = try tp_plan.sliceF32Vec(alloc, conv_full, sp);
        defer alloc.free(conv_loc);
        try std.testing.expectEqual(l_conv * 4, conv_loc.len);

        // Verify decode.cu:185,198-200 grouped head mapping: hk_loc = h_loc / (l_hv / l_hk)
        for (0..l_hv) |h_loc| {
            const hk_loc = h_loc / (l_hv / l_hk);
            const g_hk = rank * l_hk + hk_loc;
            const g_hv = rank * l_hv + h_loc;
            for (0..D) |d| {
                const q_loc_ch = hk_loc * D + d;
                const k_loc_ch = (l_hk + hk_loc) * D + d;
                const v_loc_ch = (2 * l_hk + h_loc) * D + d;
                const q_glob_ch = g_hk * D + d;
                const k_glob_ch = (H_k + g_hk) * D + d;
                const v_glob_ch = (2 * H_k + g_hv) * D + d;
                for (0..4) |tap| {
                    try std.testing.expectEqual(conv_full[q_glob_ch * 4 + tap], conv_loc[q_loc_ch * 4 + tap]);
                    try std.testing.expectEqual(conv_full[k_glob_ch * 4 + tap], conv_loc[k_loc_ch * 4 + tap]);
                    try std.testing.expectEqual(conv_full[v_glob_ch * 4 + tap], conv_loc[v_loc_ch * 4 + tap]);
                }
            }
        }
    }

    // 2. Verify FP8 Block-128 scale slicing for in_proj_qkv [8192, 2048] -> scales [64, 16] -> [32, 16]
    const sc_full = try alloc.alloc(f32, 64 * 16);
    defer alloc.free(sc_full);
    for (0..64) |br| {
        for (0..16) |bc| sc_full[br * 16 + bc] = @as(f32, @floatFromInt(br * 100 + bc));
    }
    for (0..2) |rank| {
        const sp = tp_plan.specGdnQkv(.{ .rank = rank, .world_size = 2 }, cfg);
        const sc_loc = try tp_plan.sliceFp8Scales(alloc, sc_full, 8192, 2048, sp);
        defer alloc.free(sc_loc);
        try std.testing.expectEqual(@as(usize, 32 * 16), sc_loc.len);
        // Q blocks: rank*8 .. rank*8+8 -> local [0..8)
        for (0..8) |b| try std.testing.expectEqual(sc_full[(rank * 8 + b) * 16 + 5], sc_loc[b * 16 + 5]);
        // K blocks: 16 + rank*8 .. -> local [8..16)
        for (0..8) |b| try std.testing.expectEqual(sc_full[(16 + rank * 8 + b) * 16 + 7], sc_loc[(8 + b) * 16 + 7]);
        // V blocks: 32 + rank*16 .. -> local [16..32)
        for (0..16) |b| try std.testing.expectEqual(sc_full[(32 + rank * 16 + b) * 16 + 9], sc_loc[(16 + b) * 16 + 9]);
    }
}

test "tp_plan qsa_q_gate_shard exact per-head interleaved Q+gate alignment (kv_write.cu)" {
    const alloc = std.testing.allocator;
    const cfg = makeQwen4Config();
    const n_head: usize = cfg.head_count; // 16
    const hd: usize = cfg.key_length; // 256
    const full_rows: usize = n_head * 2 * hd; // 8192
    const cols: usize = 4; // compact column count for exhaustive check of all 8192 rows

    // Encode row marker as u16 BF16 raw payload: row index directly!
    const w_full = try alloc.alloc(u16, full_rows * cols);
    defer alloc.free(w_full);
    for (0..full_rows) |r| {
        for (0..cols) |c| w_full[r * cols + c] = @intCast((r * 7 + c) & 0xFFFF);
    }

    const l_heads = n_head / 2; // 8
    for (0..2) |rank| {
        const sp = tp_plan.specQsaQGate(.{ .rank = rank, .world_size = 2 }, cfg);
        const w_loc_b = try tp_plan.sliceMatrixBytes(alloc, std.mem.sliceAsBytes(w_full), full_rows, cols, 2, sp);
        defer alloc.free(w_loc_b);
        const w_loc: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, w_loc_b));
        try std.testing.expectEqual(l_heads * 2 * hd * cols, w_loc.len);

        // Verify kv_write.cu:35-36: q_src = h_loc * 2 * hd, g_src = q_src + hd
        for (0..l_heads) |h_loc| {
            const g_head = rank * l_heads + h_loc;
            for (0..hd) |d| {
                const q_row_loc = h_loc * 2 * hd + d;
                const g_row_loc = h_loc * 2 * hd + hd + d;
                const q_row_glob = g_head * 2 * hd + d;
                const g_row_glob = g_head * 2 * hd + hd + d;
                for (0..cols) |c| {
                    try std.testing.expectEqual(w_full[q_row_glob * cols + c], w_loc[q_row_loc * cols + c]);
                    try std.testing.expectEqual(w_full[g_row_glob * cols + c], w_loc[g_row_loc * cols + c]);
                }
            }
        }
    }
}

test "tp_plan tensor classification & real Qwen4-35B-A3B slab byte budget" {
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, null), tp_plan.classifyTensorSlice("model.visual.blocks.0.attn.qkv.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, null), tp_plan.classifyTensorSlice("model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .vocab_shard), tp_plan.classifyTensorSlice("lm_head.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .vocab_shard), tp_plan.classifyTensorSlice("model.language_model.embed_tokens.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .gdn_qkv_head_shard), tp_plan.classifyTensorSlice("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .gdn_qkv_head_shard), tp_plan.classifyTensorSlice("model.language_model.layers.0.linear_attn.conv1d.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .col_shard), tp_plan.classifyTensorSlice("model.language_model.layers.0.linear_attn.out_proj.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .qsa_q_gate_shard), tp_plan.classifyTensorSlice("model.language_model.layers.3.self_attn.q_proj.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .replicate), tp_plan.classifyTensorSlice("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .replicate), tp_plan.classifyTensorSlice("model.language_model.layers.0.mlp.gate.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .replicate), tp_plan.classifyTensorSlice("model.language_model.layers.0.mlp.shared_expert_gate.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .row_shard), tp_plan.classifyTensorSlice("model.language_model.layers.0.mlp.experts.0.gate_proj.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .col_shard), tp_plan.classifyTensorSlice("model.language_model.layers.0.mlp.experts.0.down_proj.weight"));
    try std.testing.expectEqual(@as(?tp_plan.SliceKind, .col_shard), tp_plan.classifyTensorSlice("model.language_model.layers.0.mlp.shared_expert.down_proj.weight"));

    // If real Qwen4-35B-A3B-FP8 exists on host, verify exact TP=2 slab budget directly from real headers!
    if (safetensors.open(std.testing.allocator, "/opt/models/Qwen4-35B-A3B-FP8")) |*st_dir| {
        var st = st_dir.*;
        defer safetensors.close(&st);
        const slab_b = try tp_plan.computeTpSlabBytes(&st, 2, true, true, true, true);
        const slab_gb = @as(f64, @floatFromInt(slab_b)) / (1024.0 * 1024.0 * 1024.0);
        try std.testing.expect(slab_gb >= 17.8 and slab_gb <= 18.8);
    } else |_| {}
}

test "tp_batch canonical slots and attention tier selection" {
    var dummy_ctx: @import("cache/salt/root.zig").SaltContext = undefined;
    const seq_canon = [_]types.BatchedSeqInput{
        .{ .ctx = &dummy_ctx, .slot_idx = 0, .token = 1, .pos = 100 },
        .{ .ctx = &dummy_ctx, .slot_idx = 1, .token = 2, .pos = 159 },
    };
    const seq_gap = [_]types.BatchedSeqInput{
        .{ .ctx = &dummy_ctx, .slot_idx = 0, .token = 1, .pos = 100 },
        .{ .ctx = &dummy_ctx, .slot_idx = 2, .token = 2, .pos = 300 },
    };
    const seq_long = [_]types.BatchedSeqInput{
        .{ .ctx = &dummy_ctx, .slot_idx = 0, .token = 1, .pos = 40 },
        .{ .ctx = &dummy_ctx, .slot_idx = 1, .token = 2, .pos = 2100 },
    };
    try std.testing.expect(tp_batch.isCanonicalSlots(&seq_canon));
    try std.testing.expect(!tp_batch.isCanonicalSlots(&seq_gap));

    var eng: types.Engine = undefined;
    eng.cfg = std.mem.zeroes(gguf.ModelConfig);
    eng.cfg.indexer_n_heads = 0;
    try std.testing.expectEqual(@as(usize, 0), tp_batch.batchAttnTier(&eng, &seq_canon));
    try std.testing.expectEqual(@as(usize, 1), tp_batch.batchAttnTier(&eng, &seq_gap));
    try std.testing.expectEqual(@as(usize, 2), tp_batch.batchAttnTier(&eng, &seq_long));

    eng.cfg.indexer_n_heads = 4;
    eng.cfg.indexer_budget = 2048;
    eng.cfg.indexer_compress_ratio = 4;
    try std.testing.expectEqual(@as(usize, 0), tp_batch.batchAttnTier(&eng, &seq_canon));
    try std.testing.expectEqual(@as(usize, 1), tp_batch.batchAttnTier(&eng, &seq_gap));
    try std.testing.expectEqual(@as(usize, 2), tp_batch.batchAttnTier(&eng, &seq_long));
}

test "global_loop metadata peek on real Round-2 weights" {
    const p = "/root/orlm/weights/qwen4_glm54_global_loop20_40_r2.safetensors";
    if (global_loop.peekMeta(std.testing.allocator, p)) |meta| {
        try std.testing.expectEqual(@as(usize, 20), meta.loop_start);
        try std.testing.expectEqual(@as(usize, 40), meta.loop_end);
        try std.testing.expectEqual(@as(usize, 64), meta.gate_rank);
        try std.testing.expectEqual(@as(usize, 32), meta.lora_rank);
    } else |_| {}
}
