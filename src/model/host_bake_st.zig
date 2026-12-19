const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const stage_plan = @import("stage_plan.zig");
const host_slab = @import("host_slab.zig");
const host_bake_util = @import("host_bake_util.zig");

pub const BakedSafetensors = struct {
    n_stages: usize,
    stage_ranges: [types.MAX_GPUS]types.StageRange,
    stage_attn_cnt: [types.MAX_GPUS]usize,
    stage_recr_cnt: [types.MAX_GPUS]usize,
    stage_qsa_cnt: [types.MAX_GPUS]usize,
    host_slabs: [types.MAX_GPUS]host_slab.HostWeightSlab,
    ple_stage: usize,
    host_embed_bf16: []const u8,
    mtp_token_embd: ?types.GpuTensor,
    output_norm: ?[*]const f32,
    trunk_hc_mixer: types.HyperConnWeights,
    output_lm_head: types.GpuTensor,
    mtp_lm_head_q4: ?types.Int4G32Head,
    ple: types.PleWeights,
    layers: []types.LayerWeights,
    mtp: types.MtpWeights,
    total_weight_bytes: usize,
};

/// Pre-bake an entire FP8/BF16 Safetensors model into contiguous Host-RAM per-stage weight slabs.
/// All quantization (FP8 lm_head, INT4 MTP head), F32 norm transforms, and 256-expert MoE stacking
/// happen ONCE here so subsequent GPU loads are pure parallel DMA transfers!
pub fn bakeSafetensors(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsDir,
    n_stages: usize,
    opts: types.InitOptions,
    pin_weights: bool,
) !BakedSafetensors {
    if (n_stages == 0 or n_stages > types.MAX_GPUS) return error.InvalidGpuCount;
    if (opts.parallel_mode == .tp and n_stages >= 2) {
        std.debug.print("[ORLM] Note: TP={d} uses direct GPU loading (host-RAM pre-bake reserved for --parallel pp)\n", .{n_stages});
        return error.TpHostBakeUnsupported;
    }

    const cfg = st.config;
    const n_embd: usize = cfg.embedding_length;
    const vocab_size: usize = cfg.vocab_size;

    const embed_t = safetensors.get(st, "model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
    const lm_head_t = safetensors.resolveLmHead(st) orelse return error.MissingTensor;
    const use_fp8_lm_head = opts.fp8_lm_head and lm_head_t.dtype == .bf16 and (vocab_size % 128) == 0 and (n_embd % 128) == 0;
    const host_embed_bf16 = safetensors.getBytes(st, embed_t);

    const has_mtp = opts.enable_mtp and (if (cfg.is_qwen4)
        (safetensors.get(st, "mtp.fc_embedding.weight") != null)
    else
        (safetensors.get(st, "mtp.fc.weight") != null));
    const upload_mtp_embd = has_mtp and cfg.is_qwen4 and embed_t.dtype == .bf16;
    const upload_mtp_q4_head = has_mtp and lm_head_t.dtype == .bf16 and (n_embd & 511) == 0 and (cfg.is_qwen4 or opts.mtp_draft_quant == .int4);

    const stage_ranges_arr = stage_plan.computeStageRanges(cfg.block_count, n_stages, has_mtp, cfg.is_qwen4);
    const stage_ranges = stage_ranges_arr[0..n_stages];
    const est_bytes = host_bake_util.estimateStageBytes(st, stage_ranges, has_mtp, upload_mtp_embd, upload_mtp_q4_head, embed_t, opts.fp8_lm_head);

    var host_slabs: [types.MAX_GPUS]host_slab.HostWeightSlab = undefined;
    for (0..types.MAX_GPUS) |s| host_slabs[s] = .{ .ptr = undefined, .cap = 0, .used = 0, .pinned = false };
    var n_slabs: usize = 0;
    errdefer {
        for (0..n_slabs) |s| host_slab.freeSlab(&host_slabs[s]);
    }
    for (0..n_stages) |s| {
        host_slabs[s] = try host_slab.allocSlab(est_bytes[s], pin_weights);
        n_slabs = s + 1;
    }

    var w_offs: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var bakers: [types.MAX_GPUS]host_slab.StageHostBaker = undefined;
    for (0..n_stages) |s| {
        bakers[s] = .{
            .buf = host_slabs[s].ptr,
            .off = &w_offs[s],
            .cap = host_slabs[s].cap,
            .alloc = allocator,
            .st_dir = st,
            .fp8_dense = opts.fp8_dense or (opts.fp8_dense_mode != .off),
            .fp8_dense_all = (opts.fp8_dense_mode == .all),
            .mtp_draft_quant = opts.mtp_draft_quant,
        };
    }

    const last_s = n_stages - 1;
    var output_norm: ?[*]const f32 = null;
    var trunk_hc_mixer = types.HyperConnWeights{};
    if (cfg.is_qwen4) {
        trunk_hc_mixer = try host_slab.pushHyperConn(&bakers[last_s], "model.language_model.hyper_connection_mixer", false);
    } else {
        output_norm = try host_slab.pushF32Vec(&bakers[last_s], "model.language_model.norm.weight", true, false);
    }

    const output_lm_head: types.GpuTensor = if (use_fp8_lm_head) blk: {
        const q = try safetensors.quantizeBf16ToFp8B128(allocator, safetensors.getBytes(st, lm_head_t), vocab_size, n_embd);
        defer allocator.free(q.fp8);
        defer allocator.free(q.scales);
        const wp = try host_slab.pushBytes(&bakers[last_s], q.fp8);
        const sp = try host_slab.pushBytes(&bakers[last_s], std.mem.sliceAsBytes(q.scales));
        break :blk .{
            .ptr = wp,
            .scales_ptr = @ptrCast(@alignCast(sp)),
            .qtype = cuda.c.ORLM_TYPE_FP8_B128,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    } else blk: {
        const wp = try host_slab.pushBytes(&bakers[last_s], safetensors.getBytes(st, lm_head_t));
        break :blk .{
            .ptr = wp,
            .scales_ptr = null,
            .qtype = cuda.c.ORLM_TYPE_BF16,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    };

    var mtp_token_embd: ?types.GpuTensor = null;
    if (upload_mtp_embd) {
        const ep = try host_slab.pushBytes(&bakers[last_s], safetensors.getBytes(st, embed_t));
        mtp_token_embd = .{
            .ptr = ep,
            .scales_ptr = null,
            .qtype = cuda.c.ORLM_TYPE_BF16,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    }

    var mtp_lm_head_q4: ?types.Int4G32Head = null;
    if (upload_mtp_q4_head) {
        const q4 = try safetensors.quantizeBf16ToInt4G32(allocator, safetensors.getBytes(st, lm_head_t), vocab_size, n_embd);
        defer allocator.free(q4.q4);
        defer allocator.free(q4.scales_f16);
        const wp = try host_slab.pushBytes(&bakers[last_s], q4.q4);
        const sp = try host_slab.pushBytes(&bakers[last_s], std.mem.sliceAsBytes(q4.scales_f16));
        mtp_lm_head_q4 = .{
            .w = @ptrCast(wp),
            .s = sp,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    }

    var ple = types.PleWeights{};
    var ple_stage: usize = 0;
    errdefer if (ple.shards.len > 0) allocator.free(ple.shards);
    if (cfg.is_qwen4 and cfg.ple_layer_id >= 0) {
        const ple_il: usize = @intCast(cfg.ple_layer_id);
        for (stage_ranges, 0..) |r, s| {
            if (ple_il >= r.start and ple_il < r.end) {
                ple_stage = s;
                break;
            }
        }
        var nb: [220]u8 = undefined;
        const n_parts: usize = cfg.split_ngram_parts;
        const shards = try allocator.alloc([]const u8, n_parts);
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
        for (0..256) |b| {
            ple.fp8_lut[b] = safetensors.fp8E4M3ToF32(@intCast(b)) * ple.weight_scale;
        }
        @memcpy(&ple.layer_multipliers, mults[0..3]);
        @memcpy(&ple.vocab_sizes, vsizes[0..16]);
        @memcpy(&ple.offsets, offs[0..16]);

        ple.key_proj = try host_slab.pushProj(&bakers[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj", .{ple_il}));
        ple.value_proj = try host_slab.pushProj(&bakers[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj", .{ple_il}));
        ple.norm_key = try host_slab.pushF32Vec(&bakers[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{ple_il}), true, false);
        ple.norm_query = try host_slab.pushF32Vec(&bakers[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{ple_il}), true, false);
        ple.norm_conv = try host_slab.pushF32Vec(&bakers[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{ple_il}), true, false);
        ple.conv1d = try host_slab.pushF32Vec(&bakers[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{ple_il}), false, false);
    }

    const layers = try allocator.alloc(types.LayerWeights, cfg.block_count);
    errdefer allocator.free(layers);

    var stage_attn_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var stage_recr_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var stage_qsa_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;

    var nb: [220]u8 = undefined;
    for (0..n_stages) |s| {
        const r = stage_ranges[s];
        for (r.start..r.end) |il| {
            const is_recr = gguf.isRecurrent(cfg, @intCast(il));
            var lw = types.LayerWeights{
                .is_recurrent = is_recr,
                .attn_idx = stage_attn_cnt[s],
                .recr_idx = stage_recr_cnt[s],
            };
            if (cfg.is_qwen4) {
                lw.attn_hc = try host_slab.pushHyperConn(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection", .{il}), true);
                lw.mlp_hc = try host_slab.pushHyperConn(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection", .{il}), true);
            } else {
                lw.attn_norm = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{il}), true, false);
                lw.post_attn_norm = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{il}), true, false);
            }
            if (is_recr) {
                stage_recr_cnt[s] += 1;
                lw.attn_qkv = try host_slab.pushProjDense(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{il}));
                lw.attn_gate = try host_slab.pushProjDense(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{il}));
                lw.ssm_alpha = try host_slab.pushProj(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a", .{il}));
                lw.ssm_beta = try host_slab.pushProj(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b", .{il}));
                lw.ssm_conv1d = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{il}), false, false);
                lw.ssm_dt_bias = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{il}), false, false);
                lw.ssm_a = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{il}), false, true);
                lw.ssm_norm = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{il}), false, false);
                lw.ssm_out = try host_slab.pushProjDense(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj", .{il}));
            } else {
                stage_attn_cnt[s] += 1;
                lw.attn_q = try host_slab.pushProjDense(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{il}));
                lw.attn_k = try host_slab.pushProjDenseAll(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{il}));
                lw.attn_v = try host_slab.pushProjDenseAll(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{il}));
                lw.attn_output = try host_slab.pushProjDense(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{il}));
                lw.attn_q_norm = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{il}), true, false);
                lw.attn_k_norm = try host_slab.pushF32Vec(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{il}), true, false);
                if (gguf.hasQsa(cfg)) {
                    lw.qsa = try host_slab.pushQsa(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn", .{il}), stage_qsa_cnt[s]);
                    stage_qsa_cnt[s] += 1;
                }
            }
            if (gguf.isMoe(cfg)) {
                lw.moe = try host_slab.pushMoe(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp", .{il}), cfg);
            } else {
                lw.ffn_gate = try host_slab.pushProj(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{il}));
                lw.ffn_up = try host_slab.pushProj(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{il}));
                lw.ffn_down = try host_slab.pushProj(&bakers[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{il}));
            }
            layers[il] = lw;
        }
    }

    var mtp = types.MtpWeights{};
    if (has_mtp) {
        mtp.present = true;
        mtp.is_qwen4 = cfg.is_qwen4;
        mtp.enorm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.pre_fc_norm_embedding.weight", true, false);
        mtp.hnorm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.pre_fc_norm_hidden.weight", true, false);
        if (cfg.is_qwen4) {
            mtp.fc_embedding = try host_slab.pushProjMtp(&bakers[last_s], "mtp.fc_embedding");
            mtp.fc_hidden = try host_slab.pushProjMtp(&bakers[last_s], "mtp.fc_hidden");
            mtp.hc_mixer = try host_slab.pushHyperConnMtp(&bakers[last_s], "mtp.hyper_connection_mixer", false);
            var ml = types.LayerWeights{
                .is_recurrent = false,
                .attn_idx = 0,
                .recr_idx = 0,
                .attn_hc = try host_slab.pushHyperConnMtp(&bakers[last_s], "mtp.layers.0.attn_hyper_connection", true),
                .mlp_hc = try host_slab.pushHyperConnMtp(&bakers[last_s], "mtp.layers.0.mlp_hyper_connection", true),
                .attn_q = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.q_proj"),
                .attn_k = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.k_proj"),
                .attn_v = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.v_proj"),
                .attn_output = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.o_proj"),
                .attn_q_norm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.layers.0.self_attn.q_norm.weight", true, false),
                .attn_k_norm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.layers.0.self_attn.k_norm.weight", true, false),
            };
            if (gguf.hasQsa(cfg)) {
                ml.qsa = try host_slab.pushQsaMtp(&bakers[last_s], "mtp.layers.0.self_attn", stage_qsa_cnt[last_s]);
            }
            ml.moe = try host_slab.pushMoeMtp(&bakers[last_s], "mtp.layers.0.mlp", cfg);
            mtp.layer = ml;
        } else {
            mtp.eh_proj = try host_slab.pushProjMtp(&bakers[last_s], "mtp.fc");
            mtp.shared_head_norm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.norm.weight", true, false);
            mtp.layer = types.LayerWeights{
                .is_recurrent = false,
                .attn_idx = 0,
                .recr_idx = 0,
                .attn_norm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.layers.0.input_layernorm.weight", true, false),
                .post_attn_norm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.layers.0.post_attention_layernorm.weight", true, false),
                .attn_q = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.q_proj"),
                .attn_k = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.k_proj"),
                .attn_v = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.v_proj"),
                .attn_output = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.self_attn.o_proj"),
                .attn_q_norm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.layers.0.self_attn.q_norm.weight", true, false),
                .attn_k_norm = try host_slab.pushF32Vec(&bakers[last_s], "mtp.layers.0.self_attn.k_norm.weight", true, false),
                .ffn_gate = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.mlp.gate_proj"),
                .ffn_up = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.mlp.up_proj"),
                .ffn_down = try host_slab.pushProjMtp(&bakers[last_s], "mtp.layers.0.mlp.down_proj"),
            };
        }
    }

    var total_w: usize = 0;
    for (0..n_stages) |s| {
        host_slabs[s].used = w_offs[s];
        total_w += w_offs[s];
    }

    // Drop duplicate OS page cache for raw safetensors shards, then selectively pre-fault host embed & PLE!
    host_bake_util.releaseRawShardsAndPrefaultHostTables(st, host_embed_bf16, ple.shards, opts.host_ram_gb);

    return .{
        .n_stages = n_stages,
        .stage_ranges = stage_ranges_arr,
        .stage_attn_cnt = stage_attn_cnt,
        .stage_recr_cnt = stage_recr_cnt,
        .stage_qsa_cnt = stage_qsa_cnt,
        .host_slabs = host_slabs,
        .ple_stage = ple_stage,
        .host_embed_bf16 = host_embed_bf16,
        .mtp_token_embd = mtp_token_embd,
        .output_norm = output_norm,
        .trunk_hc_mixer = trunk_hc_mixer,
        .output_lm_head = output_lm_head,
        .mtp_lm_head_q4 = mtp_lm_head_q4,
        .ple = ple,
        .layers = layers,
        .mtp = mtp,
        .total_weight_bytes = total_w,
    };
}
