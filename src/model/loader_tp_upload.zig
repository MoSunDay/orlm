const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const types = @import("types.zig");
const tp_plan = @import("tp_plan.zig");
const uploader = @import("uploader.zig");

pub fn loadPleHostMeta(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsDir,
    cfg: gguf.ModelConfig,
) !types.PleWeights {
    var ple = types.PleWeights{};
    if (!cfg.is_qwen4 or cfg.ple_layer_id < 0) return ple;
    const ple_il: usize = @intCast(cfg.ple_layer_id);
    const n_parts: usize = cfg.split_ngram_parts;
    const shards = try allocator.alloc([]const u8, n_parts);
    errdefer allocator.free(shards);

    var nb: [220]u8 = undefined;
    var shard_rows: usize = 0;
    var head_dim: usize = 128;
    for (0..n_parts) |sh| {
        const sn = try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_il, sh });
        const t = safetensors.get(st, sn) orelse return error.MissingTensor;
        shards[sh] = safetensors.getBytes(st, t);
        if (sh == 0) {
            shard_rows = t.shape[0];
            head_dim = t.shape[1];
        }
    }
    const ws_vec = try safetensors.readAsF32(st, allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.weight_scale", .{ple_il}), false, false);
    defer allocator.free(ws_vec);
    const mults = try safetensors.readAsI64(st, allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.layer_multipliers", .{ple_il}));
    defer allocator.free(mults);
    const vsizes = try safetensors.readAsI64(st, allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{ple_il}));
    defer allocator.free(vsizes);
    const offs = try safetensors.readAsI64(st, allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{ple_il}));
    defer allocator.free(offs);

    ple.present = true;
    ple.shards = shards;
    ple.shard_size = shard_rows;
    ple.head_dim = head_dim;
    ple.weight_scale = ws_vec[0];
    for (0..256) |b| ple.fp8_lut[b] = safetensors.fp8E4M3ToF32(@intCast(b)) * ws_vec[0];
    @memcpy(&ple.layer_multipliers, mults[0..3]);
    @memcpy(&ple.vocab_sizes, vsizes[0..16]);
    @memcpy(&ple.offsets, offs[0..16]);
    return ple;
}

pub fn pushPleGpuReplicated(u: *uploader.StageUploader, base_ple: types.PleWeights, ple_il: usize) !types.PleWeights {
    var ple = base_ple;
    var nb: [220]u8 = undefined;
    ple.key_proj = try uploader.pushProj(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj", .{ple_il}));
    ple.value_proj = try uploader.pushProj(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj", .{ple_il}));
    ple.norm_key = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{ple_il}), true, false);
    ple.norm_query = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{ple_il}), true, false);
    ple.norm_conv = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{ple_il}), true, false);
    ple.conv1d = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{ple_il}), false, false);
    return ple;
}

pub fn uploadLayerTp(
    u: *uploader.StageUploader,
    cfg: gguf.ModelConfig,
    il: usize,
    attn_idx: usize,
    recr_idx: usize,
    qsa_idx: usize,
    rs: tp_plan.TpRankSpec,
) !types.LayerWeights {
    const is_recr = gguf.isRecurrent(cfg, @intCast(il));
    var lw = types.LayerWeights{ .is_recurrent = is_recr, .attn_idx = attn_idx, .recr_idx = recr_idx };
    var nb: [220]u8 = undefined;

    if (cfg.is_qwen4) {
        lw.attn_hc = try uploader.pushHyperConn(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection", .{il}), true);
        lw.mlp_hc = try uploader.pushHyperConn(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection", .{il}), true);
    } else {
        lw.attn_norm = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{il}), true, false);
        lw.post_attn_norm = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{il}), true, false);
    }

    const row_sp = tp_plan.specRow(rs);
    const col_sp = tp_plan.specCol(rs);
    if (is_recr) {
        const gdn_sp = tp_plan.specGdnQkv(rs, cfg);
        lw.attn_qkv = try uploader.pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{il}), gdn_sp);
        lw.attn_gate = try uploader.pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{il}), row_sp);
        lw.ssm_alpha = try uploader.pushProjSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a", .{il}), row_sp, false, false);
        lw.ssm_beta = try uploader.pushProjSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b", .{il}), row_sp, false, false);
        lw.ssm_conv1d = try uploader.pushF32VecSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{il}), false, false, gdn_sp);
        lw.ssm_dt_bias = try uploader.pushF32VecSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{il}), false, false, row_sp);
        lw.ssm_a = try uploader.pushF32VecSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{il}), false, true, row_sp);
        lw.ssm_norm = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{il}), false, false);
        lw.ssm_out = try uploader.pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj", .{il}), col_sp);
    } else {
        lw.attn_q = try uploader.pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{il}), tp_plan.specQsaQGate(rs, cfg));
        lw.attn_k = try uploader.pushProjDenseAllSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{il}), row_sp);
        lw.attn_v = try uploader.pushProjDenseAllSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{il}), row_sp);
        lw.attn_output = try uploader.pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{il}), col_sp);
        lw.attn_q_norm = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{il}), true, false);
        lw.attn_k_norm = try uploader.pushF32Vec(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{il}), true, false);
        if (gguf.hasQsa(cfg)) {
            lw.qsa = try uploader.pushQsa(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn", .{il}), qsa_idx);
        }
    }

    if (gguf.isMoe(cfg)) {
        lw.moe = try uploader.pushMoeSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp", .{il}), cfg, rs, false);
    } else {
        lw.ffn_gate = try uploader.pushProjSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{il}), row_sp, false, false);
        lw.ffn_up = try uploader.pushProjSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{il}), row_sp, false, false);
        lw.ffn_down = try uploader.pushProjSliced(u, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{il}), col_sp, false, false);
    }
    return lw;
}

pub fn uploadMtpTp(
    u: *uploader.StageUploader,
    cfg: gguf.ModelConfig,
    qsa_idx: usize,
    rs: tp_plan.TpRankSpec,
) !types.MtpWeights {
    var mtp = types.MtpWeights{ .present = true, .is_qwen4 = cfg.is_qwen4 };
    mtp.enorm = try uploader.pushF32Vec(u, "mtp.pre_fc_norm_embedding.weight", true, false);
    mtp.hnorm = try uploader.pushF32Vec(u, "mtp.pre_fc_norm_hidden.weight", true, false);
    const row_sp = tp_plan.specRow(rs);
    const col_sp = tp_plan.specCol(rs);
    const q_sp = tp_plan.specQsaQGate(rs, cfg);

    if (cfg.is_qwen4) {
        mtp.fc_embedding = try uploader.pushProjMtp(u, "mtp.fc_embedding");
        mtp.fc_hidden = try uploader.pushProjMtp(u, "mtp.fc_hidden");
        mtp.hc_mixer = try uploader.pushHyperConnMtp(u, "mtp.hyper_connection_mixer", false);
        var ml = types.LayerWeights{
            .is_recurrent = false,
            .attn_idx = 0,
            .recr_idx = 0,
            .attn_hc = try uploader.pushHyperConnMtp(u, "mtp.layers.0.attn_hyper_connection", true),
            .mlp_hc = try uploader.pushHyperConnMtp(u, "mtp.layers.0.mlp_hyper_connection", true),
            .attn_q = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.q_proj", q_sp),
            .attn_k = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.k_proj", row_sp),
            .attn_v = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.v_proj", row_sp),
            .attn_output = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.o_proj", col_sp),
            .attn_q_norm = try uploader.pushF32Vec(u, "mtp.layers.0.self_attn.q_norm.weight", true, false),
            .attn_k_norm = try uploader.pushF32Vec(u, "mtp.layers.0.self_attn.k_norm.weight", true, false),
        };
        if (gguf.hasQsa(cfg)) ml.qsa = try uploader.pushQsaMtp(u, "mtp.layers.0.self_attn", qsa_idx);
        ml.moe = try uploader.pushMoeSliced(u, "mtp.layers.0.mlp", cfg, rs, true);
        mtp.layer = ml;
    } else {
        mtp.eh_proj = try uploader.pushProjMtp(u, "mtp.fc");
        mtp.shared_head_norm = try uploader.pushF32Vec(u, "mtp.norm.weight", true, false);
        mtp.layer = types.LayerWeights{
            .is_recurrent = false,
            .attn_idx = 0,
            .recr_idx = 0,
            .attn_norm = try uploader.pushF32Vec(u, "mtp.layers.0.input_layernorm.weight", true, false),
            .post_attn_norm = try uploader.pushF32Vec(u, "mtp.layers.0.post_attention_layernorm.weight", true, false),
            .attn_q = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.q_proj", q_sp),
            .attn_k = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.k_proj", row_sp),
            .attn_v = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.v_proj", row_sp),
            .attn_output = try uploader.pushProjMtpSliced(u, "mtp.layers.0.self_attn.o_proj", col_sp),
            .attn_q_norm = try uploader.pushF32Vec(u, "mtp.layers.0.self_attn.q_norm.weight", true, false),
            .attn_k_norm = try uploader.pushF32Vec(u, "mtp.layers.0.self_attn.k_norm.weight", true, false),
            .ffn_gate = try uploader.pushProjMtpSliced(u, "mtp.layers.0.mlp.gate_proj", row_sp),
            .ffn_up = try uploader.pushProjMtpSliced(u, "mtp.layers.0.mlp.up_proj", row_sp),
            .ffn_down = try uploader.pushProjMtpSliced(u, "mtp.layers.0.mlp.down_proj", col_sp),
        };
    }
    return mtp;
}
