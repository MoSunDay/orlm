const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const tp_plan = @import("tp_plan.zig");
const uploader = @import("uploader.zig");
const init_runtime = @import("init_runtime.zig");
const tp_comm = @import("tp_comm.zig");
const cuda_graphs = @import("cuda_graphs.zig");
const loop_block = @import("loop_block.zig");
const global_loop_mod = @import("global_loop.zig");
const tp_upload = @import("loader_tp_upload.zig");
const vision_mod = @import("../vision/root.zig");

/// Load a Safetensors model across `gpu_ids` in symmetric Tensor Parallel mode (`--parallel tp`).
/// Every rank holds ALL layers with sharded heads/experts/vocab and halves KV/GDN state per GPU.
pub fn initFromSafetensorsTp(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsDir,
    gpu_ids: []const i32,
    opts: types.InitOptions,
) !*types.Engine {
    const world_size = gpu_ids.len;
    if (world_size < 2 or world_size > types.MAX_GPUS) return error.InvalidGpuCount;

    const cfg = st.config;
    const local_cfg = try tp_plan.computeTpLocalConfig(cfg, world_size);
    const n_embd: usize = cfg.embedding_length;
    const vocab_size: usize = cfg.vocab_size;
    const local_vocab: usize = local_cfg.vocab_size;

    const embed_t = safetensors.get(st, "model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
    const lm_head_t = safetensors.resolveLmHead(st) orelse return error.MissingTensor;
    const tied_lm_head = safetensors.isTiedLmHead(st);
    const use_fp8_lm_head = opts.fp8_lm_head and lm_head_t.dtype == .bf16 and (local_vocab % 128) == 0 and (n_embd % 128) == 0;
    const host_embed_bf16 = safetensors.getBytes(st, embed_t);

    const has_mtp = opts.enable_mtp and (if (cfg.is_qwen4)
        (safetensors.get(st, "mtp.fc_embedding.weight") != null)
    else
        (safetensors.get(st, "mtp.fc.weight") != null));
    const upload_mtp_q4_head = has_mtp and lm_head_t.dtype == .bf16 and (n_embd & 511) == 0 and (cfg.is_qwen4 or opts.mtp_draft_quant == .int4);

    const self = try allocator.create(types.Engine);
    errdefer allocator.destroy(self);

    var cuda_ctxs: [types.MAX_GPUS]*cuda.CudaCtx = undefined;
    var w_devs: [types.MAX_GPUS][*]u8 = undefined;
    var w_offs: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var n_inited_ctxs: usize = 0;
    var n_inited_slabs: usize = 0;
    errdefer {
        for (0..n_inited_slabs) |r| cuda.freeOn(gpu_ids[r], @ptrCast(w_devs[r]));
        for (0..n_inited_ctxs) |r| cuda.destroy(cuda_ctxs[r]);
    }
    for (0..world_size) |r| {
        cuda_ctxs[r] = try cuda.init(gpu_ids[r]);
        n_inited_ctxs = r + 1;
    }

    // Decide GPU-resident vocab-sharded BF16 embed_tokens based on per-GPU free VRAM headroom
    const vis_cfg = if (!opts.disable_vision)
        vision_mod.config.loadVisionConfigFromDir(allocator, st.dir_path)
    else
        vision_mod.VisionConfig{};
    const vis_est = vision_mod.loader.estimateVisionSlabBytes(st, vis_cfg);
    const vis_reserve: usize = if (vis_est.present)
        vis_est.slab_bytes + vision_mod.loader.VISION_WORKSPACE_HEADROOM_BYTES
    else
        0;
    const base_slab_bytes = try tp_plan.computeTpSlabBytes(st, world_size, has_mtp, false, upload_mtp_q4_head, opts.fp8_lm_head);
    const emb_shard_bytes = local_vocab * n_embd * 2;
    var min_headroom: usize = std.math.maxInt(usize);
    for (0..world_size) |r| {
        var free_b: usize = 0;
        var tot_b: usize = 0;
        cuda.getMemInfoOn(gpu_ids[r], &free_b, &tot_b);
        var same_dev: usize = 0;
        for (0..world_size) |j| if (gpu_ids[j] == gpu_ids[r]) {
            same_dev += 1;
        };
        const rank_vis: usize = if (gpu_ids[r] == gpu_ids[0]) vis_reserve else 0;
        const need = (base_slab_bytes + emb_shard_bytes) * same_dev + rank_vis;
        min_headroom = @min(min_headroom, if (free_b > need) free_b - need else 0);
    }
    const upload_embed_shard = (embed_t.dtype == .bf16 and min_headroom >= 2200 * 1024 * 1024);
    const slab_bytes = try tp_plan.computeTpSlabBytes(st, world_size, has_mtp, upload_embed_shard, upload_mtp_q4_head, opts.fp8_lm_head);

    var ups: [types.MAX_GPUS]uploader.StageUploader = undefined;
    for (0..world_size) |r| {
        const raw = try cuda.mallocOn(gpu_ids[r], slab_bytes);
        w_devs[r] = @ptrCast(raw);
        n_inited_slabs = r + 1;
        ups[r] = .{
            .ctx = cuda_ctxs[r],
            .dev = w_devs[r],
            .off = &w_offs[r],
            .cap = slab_bytes,
            .alloc = allocator,
            .st_dir = st,
            .fp8_dense = opts.fp8_dense or (opts.fp8_dense_mode != .off),
            .fp8_dense_all = (opts.fp8_dense_mode == .all),
            .mtp_draft_quant = opts.mtp_draft_quant,
        };
    }

    const base_ple = try tp_upload.loadPleHostMeta(allocator, st, cfg);
    errdefer if (base_ple.shards.len > 0) allocator.free(base_ple.shards);

    var rank_weights: [types.MAX_GPUS]types.TpStageWeights = undefined;
    var n_rank_layers: usize = 0;
    errdefer {
        for (0..n_rank_layers) |r| allocator.free(rank_weights[r].layers);
    }

    var stage_ranges: [types.MAX_GPUS]types.StageRange = undefined;
    var stage_attn_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var stage_recr_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var stage_qsa_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;

    for (0..world_size) |r| {
        const rs = tp_plan.TpRankSpec{ .rank = r, .world_size = world_size };
        const vocab_sp = tp_plan.specVocab(rs);
        stage_ranges[r] = .{ .start = 0, .end = cfg.block_count };

        const r_layers = try allocator.alloc(types.LayerWeights, cfg.block_count);
        rank_weights[r] = .{ .layers = r_layers };
        n_rank_layers = r + 1;

        if (cfg.is_qwen4) {
            rank_weights[r].trunk_hc_mixer = try uploader.pushHyperConn(&ups[r], "model.language_model.hyper_connection_mixer", false);
        } else {
            rank_weights[r].output_norm = try uploader.pushF32Vec(&ups[r], "model.language_model.norm.weight", true, false);
        }

        if (upload_embed_shard) {
            const emb_s = try tp_plan.sliceMatrixBytes(allocator, host_embed_bf16, vocab_size, n_embd, 2, vocab_sp);
            defer allocator.free(emb_s);
            const ep = try uploader.pushBytes(&ups[r], emb_s);
            rank_weights[r].token_embd = .{
                .ptr = ep,
                .scales_ptr = null,
                .qtype = cuda.c.ORLM_TYPE_BF16,
                .n_rows = @intCast(local_vocab),
                .n_cols = @intCast(n_embd),
            };
        }

        if (tied_lm_head and upload_embed_shard and !use_fp8_lm_head) {
            rank_weights[r].output_lm_head = rank_weights[r].token_embd.?;
        } else {
            rank_weights[r].output_lm_head = try uploader.pushProjSliced(&ups[r], safetensors.lmHeadBaseName(st), vocab_sp, use_fp8_lm_head, false);
        }

        if (upload_mtp_q4_head) {
            const lm_s = try tp_plan.sliceMatrixBytes(allocator, safetensors.getBytes(st, lm_head_t), vocab_size, n_embd, 2, vocab_sp);
            defer allocator.free(lm_s);
            const q4 = try safetensors.quantizeBf16ToInt4G32(allocator, lm_s, local_vocab, n_embd);
            defer allocator.free(q4.q4);
            defer allocator.free(q4.scales_f16);
            const wp = try uploader.pushBytes(&ups[r], q4.q4);
            const sp = try uploader.pushBytes(&ups[r], std.mem.sliceAsBytes(q4.scales_f16));
            rank_weights[r].mtp_lm_head_q4 = .{ .w = @ptrCast(wp), .s = sp, .n_rows = @intCast(local_vocab), .n_cols = @intCast(n_embd) };
        }

        if (base_ple.present) {
            rank_weights[r].ple = try tp_upload.pushPleGpuReplicated(&ups[r], base_ple, @intCast(cfg.ple_layer_id));
        }

        for (0..cfg.block_count) |il| {
            const is_recr = gguf.isRecurrent(cfg, @intCast(il));
            r_layers[il] = try tp_upload.uploadLayerTp(&ups[r], cfg, il, stage_attn_cnt[r], stage_recr_cnt[r], stage_qsa_cnt[r], rs);
            if (is_recr) {
                stage_recr_cnt[r] += 1;
            } else {
                stage_attn_cnt[r] += 1;
                if (gguf.hasQsa(cfg)) stage_qsa_cnt[r] += 1;
            }
        }

        if (has_mtp) {
            rank_weights[r].mtp = try tp_upload.uploadMtpTp(&ups[r], cfg, stage_qsa_cnt[r], rs);
        }
        try cuda.sync(cuda_ctxs[r]);
    }
    var gl_loaded: usize = 0;
    errdefer for (0..gl_loaded) |r| global_loop_mod.deinitGlobalLoopWeights(&rank_weights[r].global_loop);
    if (opts.global_loop_weights_path) |glp| {
        for (0..world_size) |r| {
            rank_weights[r].global_loop = try global_loop_mod.loadGlobalLoopWeights(allocator, cfg, r, gpu_ids[r], cuda_ctxs[r], stage_ranges[r], glp);
            gl_loaded = r + 1;
        }
    }

    var vision_w = vision_mod.VisionWeights{};
    errdefer if (vision_w.present) vision_mod.loader.deinitVisionWeights(&vision_w);
    if (vis_est.present) {
        vision_w = vision_mod.loader.loadVisionWeights(allocator, st, cuda_ctxs[0], gpu_ids[0], vis_cfg) catch |err| blk: {
            std.debug.print("[ORLM-Vision] Warning: vision weight load failed ({s}); continuing in pure-text mode\n", .{@errorName(err)});
            break :blk vision_mod.VisionWeights{};
        };
    }

    const eng = try init_runtime.finishInit(
        self,
        allocator,
        cfg,
        gpu_ids,
        cuda_ctxs[0..world_size],
        stage_ranges[0..world_size],
        w_devs[0..world_size],
        w_offs[0..world_size],
        stage_attn_cnt[0..world_size],
        stage_recr_cnt[0..world_size],
        stage_qsa_cnt[0..world_size],
        rank_weights[0].token_embd,
        rank_weights[0].token_embd,
        host_embed_bf16,
        rank_weights[0].output_norm,
        rank_weights[0].trunk_hc_mixer,
        rank_weights[0].output_lm_head,
        rank_weights[0].mtp_lm_head_q4,
        rank_weights[0].ple,
        loop_block.LoopBlockWeights{},
        rank_weights[0].global_loop,
        vision_w,
        rank_weights[0].layers,
        rank_weights[0].mtp,
        1,
        true,
        opts,
    );
    for (0..world_size) |r| eng.stages[r].tp_weights = rank_weights[r];
    gl_loaded = 0;
    if (world_size == 2) {
        eng.tp_ctx = try tp_comm.init(&eng.stages[0], &eng.stages[1], opts.tp_allreduce_mode, cfg.embedding_length);
    }
    if (eng.use_cuda_graph and !eng.prof_enabled) {
        cuda_graphs.warmupGraphs(eng) catch |err| {
            std.debug.print("[ORLM] Warning: TP CUDA Graph pre-warm failed ({s}), falling back to lazy capture\n", .{@errorName(err)});
        };
    }
    return eng;
}
