const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const loop_block = @import("loop_block.zig");
const global_loop_mod = @import("global_loop.zig");
const stage_plan = @import("stage_plan.zig");
const uploader = @import("uploader.zig");
const init_runtime = @import("init_runtime.zig");
const loader_tp_st = @import("loader_tp_st.zig");
const vision_mod = @import("../vision/root.zig");

fn memAvailableBytes() usize {
    const file = std.fs.openFileAbsolute("/proc/meminfo", .{}) catch return 0;
    defer file.close();
    var buf: [4096]u8 = undefined;
    const n = file.readAll(&buf) catch return 0;
    var it = std.mem.splitScalar(u8, buf[0..n], '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var tok_it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
            if (tok_it.next()) |num_s| {
                const kb = std.fmt.parseInt(usize, num_s, 10) catch return 0;
                return kb * 1024;
            }
        }
    }
    return 0;
}

fn adviseSlice(slice: []const u8, advice: u32) void {
    if (slice.len == 0) return;
    const pg: usize = std.heap.page_size_min;
    const raw_addr = @intFromPtr(slice.ptr);
    const start = raw_addr & ~(pg - 1);
    const end = std.mem.alignForward(usize, raw_addr + slice.len, pg);
    const ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(start);
    std.posix.madvise(ptr, end - start, advice) catch {};
}

fn touchSlice(slice: []const u8) void {
    const pg: usize = 4096;
    var sink: u8 = 0;
    var i: usize = 0;
    while (i < slice.len) : (i += pg) {
        sink ^= slice[i];
    }
    if (slice.len > 0) sink ^= slice[slice.len - 1];
    std.mem.doNotOptimizeAway(sink);
}

fn prefaultWorker(shards: []const []const u8, embed: []const u8, tid: usize, n_thr: usize) void {
    if (tid == 0) {
        adviseSlice(embed, std.posix.MADV.WILLNEED);
        touchSlice(embed);
    }
    var idx: usize = tid;
    while (idx < shards.len) : (idx += n_thr) {
        adviseSlice(shards[idx], std.posix.MADV.WILLNEED);
        touchSlice(shards[idx]);
        adviseSlice(shards[idx], std.posix.MADV.RANDOM);
    }
}

/// Initialize types.Engine from Official HuggingFace / ModelScope FP8 Safetensors directory
/// Supports BOTH `Qwen3.8-27B-FP8` (single-GPU dense) AND `Qwen4-35B-A3B-FP8` (1..4 GPU PP, HC+PLE+QSA+MoE+MTP)!
pub fn initFromSafetensors(allocator: std.mem.Allocator, st: *const safetensors.SafetensorsDir, opts: types.InitOptions) !*types.Engine {
    var default_gpu_chk = [_]i32{opts.device_id};
    const gpu_ids_chk: []const i32 = if (opts.gpu_ids.len > 0) opts.gpu_ids else &default_gpu_chk;
    if (opts.parallel_mode == .tp) {
        if (gpu_ids_chk.len >= 2) {
            return loader_tp_st.initFromSafetensorsTp(allocator, st, gpu_ids_chk, opts);
        }
        std.debug.print("[ORLM] --parallel tp requested with 1 GPU -> running single-GPU layout\n", .{});
    }
    const self = try allocator.create(types.Engine);
    errdefer allocator.destroy(self);

    const cfg = st.config;
    const n_embd: usize = cfg.embedding_length;
    const vocab_size: usize = cfg.vocab_size;

    var default_gpu = [_]i32{opts.device_id};
    const gpu_ids: []const i32 = if (opts.gpu_ids.len > 0) opts.gpu_ids else &default_gpu;
    if (gpu_ids.len == 0 or gpu_ids.len > types.MAX_GPUS) return error.InvalidGpuCount;
    const n_stages = gpu_ids.len;

    const embed_t = safetensors.get(st, "model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
    const lm_head_t = safetensors.resolveLmHead(st) orelse return error.MissingTensor;
    const tied_lm_head = safetensors.isTiedLmHead(st);
    const use_fp8_lm_head = opts.fp8_lm_head and lm_head_t.dtype == .bf16 and (vocab_size % 128) == 0 and (n_embd % 128) == 0;
    const lm_head_bytes: usize = if (use_fp8_lm_head)
        (vocab_size * n_embd + (vocab_size / 128) * (n_embd / 128) * 4 + 512)
    else
        (safetensors.nBytes(lm_head_t) + 256);
    const host_embed_bf16 = safetensors.getBytes(st, embed_t);

    const has_mtp = opts.enable_mtp and (if (cfg.is_qwen4)
        (safetensors.get(st, "mtp.fc_embedding.weight") != null)
    else
        (safetensors.get(st, "mtp.fc.weight") != null));
    const upload_mtp_embd = has_mtp and cfg.is_qwen4 and embed_t.dtype == .bf16;
    const upload_mtp_q4_head = has_mtp and lm_head_t.dtype == .bf16 and (n_embd & 511) == 0 and (cfg.is_qwen4 or opts.mtp_draft_quant == .int4);

    var loop_meta = loop_block.LoopMeta{};
    if (opts.loop_weights_path) |lp| {
        loop_meta = try loop_block.peekMeta(allocator, lp);
    } else if (opts.global_loop_weights_path) |glp| {
        loop_meta = try global_loop_mod.peekMeta(allocator, glp);
    } else if (opts.stage0_end_override > 0) {
        loop_meta.loop_start = opts.stage0_end_override;
        loop_meta.loop_end = opts.stage0_end_override + 1;
    }
    const stage_ranges_arr = stage_plan.computeStageRangesWithLoop(cfg.block_count, n_stages, has_mtp, cfg.is_qwen4, loop_meta.loop_start, loop_meta.loop_end);
    const stage_ranges = stage_ranges_arr[0..n_stages];

    // Estimate exact GPU weight slab size per stage! (embed_t added after checking GPU 0 free VRAM)
    var est_bytes: [types.MAX_GPUS]usize = .{8 * 1024 * 1024} ** types.MAX_GPUS;
    if (upload_mtp_q4_head) {
        est_bytes[n_stages - 1] += vocab_size * (n_embd / 2) + vocab_size * (n_embd / 32) * 2 + 1024;
    }
    var tit = st.tensors.iterator();
    while (tit.next()) |ent| {
        const name = ent.key_ptr.*;
        const t = ent.value_ptr.*;
        const owner = stage_plan.tensorOwnerStage(name, stage_ranges, has_mtp) orelse continue;
        if (std.mem.eql(u8, name, "lm_head.weight")) {
            est_bytes[owner] += lm_head_bytes;
            continue;
        }
        if (t.dtype == .bf16 and (std.mem.endsWith(u8, name, "weight_scale_inv") or
            std.mem.endsWith(u8, name, "layernorm.weight") or
            std.mem.endsWith(u8, name, "norm.weight") or
            std.mem.endsWith(u8, name, "norm_key.weight") or
            std.mem.endsWith(u8, name, "norm_query.weight") or
            std.mem.endsWith(u8, name, "norm_conv.weight") or
            std.mem.endsWith(u8, name, "A_log") or
            std.mem.endsWith(u8, name, "dt_bias") or
            std.mem.endsWith(u8, name, "conv1d.weight") or
            std.mem.startsWith(u8, name, "mtp.pre_fc_norm")))
        {
            est_bytes[owner] += safetensors.nElems(t) * @sizeOf(f32) + 256;
        } else if (opts.fp8_dense_mode == .all and t.dtype == .bf16 and t.n_dims == 2 and
            (t.shape[0] % 128) == 0 and (t.shape[1] % 128) == 0 and
            !std.mem.endsWith(u8, name, "embed_tokens.weight"))
        {
            est_bytes[owner] += t.shape[0] * t.shape[1] + (t.shape[0] / 128) * (t.shape[1] / 128) * 4 + 512;
        } else {
            est_bytes[owner] += safetensors.nBytes(t) + 256;
        }
    }
    for (0..n_stages) |s| {
        est_bytes[s] = std.mem.alignForward(usize, est_bytes[s], 4096);
    }

    // Init CUDA contexts & weight slabs for every stage
    var cuda_ctxs: [types.MAX_GPUS]*cuda.CudaCtx = undefined;
    var w_devs: [types.MAX_GPUS][*]u8 = undefined;
    var w_offs: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var n_inited_ctxs: usize = 0;
    var n_inited_slabs: usize = 0;
    errdefer {
        for (0..n_inited_slabs) |s| cuda.freeOn(gpu_ids[s], @ptrCast(w_devs[s]));
        for (0..n_inited_ctxs) |s| cuda.destroy(cuda_ctxs[s]);
    }

    for (0..n_stages) |s| {
        cuda_ctxs[s] = try cuda.init(gpu_ids[s]);
        n_inited_ctxs = s + 1;
    }

    // Dynamically keep lossless BF16 embed_tokens GPU-resident on Stage 0 when VRAM permits
    // (>= 2.2 GiB left for scratch + KV pool, plus ViT weights & 4K workspace when present).
    const vis_cfg = if (!opts.disable_vision)
        vision_mod.config.loadVisionConfigFromDir(allocator, st.dir_path)
    else
        vision_mod.VisionConfig{};
    const vis_est = vision_mod.loader.estimateVisionSlabBytes(st, vis_cfg);
    const vis_reserve: usize = if (vis_est.present)
        vis_est.slab_bytes + vision_mod.loader.VISION_WORKSPACE_HEADROOM_BYTES
    else
        0;
    const embed_bytes = safetensors.nBytes(embed_t) + 256;
    const share_tied_lm_head = tied_lm_head and (n_stages == 1) and !use_fp8_lm_head and (embed_t.dtype == .bf16);
    if (tied_lm_head and !share_tied_lm_head) {
        est_bytes[n_stages - 1] = std.mem.alignForward(usize, est_bytes[n_stages - 1] + lm_head_bytes, 4096);
    }
    var free0: usize = 0;
    var tot0: usize = 0;
    cuda.getMemInfoOn(gpu_ids[0], &free0, &tot0);
    // When Vision is enabled on a tight single-GPU 32GB card (e.g. Qwen3.8-27B-FP8),
    // guarantee >= 4.2 GiB headroom beyond weights+ViT so the FP8 KV pool holds >= 40K+
    // tokens (multiple full 4K images @ 8,160 tok each) instead of spending 2.54 GB on GPU embed_tokens.
    const base_stage0_headroom: usize = if (vis_est.present) 4200 * 1024 * 1024 else 2200 * 1024 * 1024;
    const min_stage0_headroom: usize = base_stage0_headroom + vis_reserve;
    const upload_trunk_embd = share_tied_lm_head or
        ((embed_t.dtype == .bf16) and (free0 > est_bytes[0] + embed_bytes + min_stage0_headroom));
    if (upload_trunk_embd) {
        est_bytes[0] = std.mem.alignForward(usize, est_bytes[0] + embed_bytes, 4096);
    }
    const upload_mtp_embd_sep = upload_mtp_embd and !(n_stages == 1 and upload_trunk_embd);
    if (upload_mtp_embd_sep) {
        est_bytes[n_stages - 1] = std.mem.alignForward(usize, est_bytes[n_stages - 1] + embed_bytes, 4096);
    }

    for (0..n_stages) |s| {
        const raw = try cuda.mallocOn(gpu_ids[s], est_bytes[s]);
        w_devs[s] = @ptrCast(raw);
        n_inited_slabs = s + 1;
    }

    var ups: [types.MAX_GPUS]uploader.StageUploader = undefined;
    for (0..n_stages) |s| {
        ups[s] = .{
            .ctx = cuda_ctxs[s],
            .dev = w_devs[s],
            .off = &w_offs[s],
            .cap = est_bytes[s],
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
        trunk_hc_mixer = try uploader.pushHyperConn(&ups[last_s], "model.language_model.hyper_connection_mixer", false);
    } else {
        output_norm = try uploader.pushF32Vec(&ups[last_s], "model.language_model.norm.weight", true, false);
    }

    var token_embd: ?types.GpuTensor = null;
    if (upload_trunk_embd) {
        const ep = try uploader.pushBytes(&ups[0], safetensors.getBytes(st, embed_t));
        token_embd = .{
            .ptr = ep,
            .scales_ptr = null,
            .qtype = cuda.c.ORLM_TYPE_BF16,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    }

    const output_lm_head: types.GpuTensor = if (share_tied_lm_head)
        token_embd.?
    else if (use_fp8_lm_head) blk: {
        const q = try safetensors.quantizeBf16ToFp8B128(allocator, safetensors.getBytes(st, lm_head_t), vocab_size, n_embd);
        defer allocator.free(q.fp8);
        defer allocator.free(q.scales);
        const wp = try uploader.pushBytes(&ups[last_s], q.fp8);
        const sp = try uploader.pushBytes(&ups[last_s], std.mem.sliceAsBytes(q.scales));
        break :blk .{
            .ptr = wp,
            .scales_ptr = @ptrCast(@alignCast(sp)),
            .qtype = cuda.c.ORLM_TYPE_FP8_B128,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    } else blk: {
        const wp = try uploader.pushBytes(&ups[last_s], safetensors.getBytes(st, lm_head_t));
        break :blk .{
            .ptr = wp,
            .scales_ptr = null,
            .qtype = cuda.c.ORLM_TYPE_BF16,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    };

    var mtp_token_embd: ?types.GpuTensor = null;
    if (has_mtp and n_stages == 1 and token_embd != null) {
        // Single-GPU: share GPU-resident BF16 embed_tokens between Trunk & MTP (0 extra VRAM)!
        mtp_token_embd = token_embd;
    } else if (upload_mtp_embd_sep) {
        const ep = try uploader.pushBytes(&ups[last_s], safetensors.getBytes(st, embed_t));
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
        const wp = try uploader.pushBytes(&ups[last_s], q4.q4);
        const sp = try uploader.pushBytes(&ups[last_s], std.mem.sliceAsBytes(q4.scales_f16));
        mtp_lm_head_q4 = .{
            .w = @ptrCast(wp),
            .s = sp,
            .n_rows = @intCast(vocab_size),
            .n_cols = @intCast(n_embd),
        };
    }

    // Upload PLE (if Qwen4 & ple_layer_id >= 0)
    var ple = types.PleWeights{};
    errdefer if (ple.shards.len > 0) allocator.free(ple.shards);
    if (cfg.is_qwen4 and cfg.ple_layer_id >= 0) {
        const ple_il: usize = @intCast(cfg.ple_layer_id);
        var ple_stage: usize = 0;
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
            const t = safetensors.get(st, sn) orelse {
                std.debug.print("Missing PLE shard: {s}\n", .{sn});
                return error.MissingTensor;
            };
            shards[sh] = safetensors.getBytes(st, t);
            if (sh == 0) {
                shard_rows = t.shape[0];
                head_dim = t.shape[1];
            }
        }
        const ws_vec = try safetensors.readAsF32(st, allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.weight_scale", .{ple_il}), false, false);
        defer allocator.free(ws_vec);
        const wscale = ws_vec[0];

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
        ple.weight_scale = wscale;
        for (0..256) |b| {
            ple.fp8_lut[b] = safetensors.fp8E4M3ToF32(@intCast(b)) * wscale;
        }
        @memcpy(&ple.layer_multipliers, mults[0..3]);
        @memcpy(&ple.vocab_sizes, vsizes[0..16]);
        @memcpy(&ple.offsets, offs[0..16]);

        ple.key_proj = try uploader.pushProj(&ups[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj", .{ple_il}));
        ple.value_proj = try uploader.pushProj(&ups[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj", .{ple_il}));
        ple.norm_key = try uploader.pushF32Vec(&ups[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{ple_il}), true, false);
        ple.norm_query = try uploader.pushF32Vec(&ups[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{ple_il}), true, false);
        ple.norm_conv = try uploader.pushF32Vec(&ups[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{ple_il}), true, false);
        ple.conv1d = try uploader.pushF32Vec(&ups[ple_stage], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{ple_il}), false, false);
    }

    // Background pre-fault of host_embed_bf16 & PLE mmap shards into RAM overlapped with GPU weight upload!
    // Prevents catastrophic ~120us/row NVMe major page faults during decode (was 9.6ms/step when cold!).
    const pf_embed_slice: []const u8 = if (token_embd != null and (!has_mtp or mtp_token_embd != null)) &.{} else host_embed_bf16;
    var prefault_threads: [4]?std.Thread = .{null} ** 4;
    defer for (prefault_threads) |th| if (th) |h| h.join();
    if (pf_embed_slice.len > 0 or ple.shards.len > 0) {
        var ple_bytes: usize = pf_embed_slice.len;
        for (ple.shards) |sh| ple_bytes += sh.len;
        const avail = memAvailableBytes();
        const need_headroom = opts.host_ram_gb * 1024 * 1024 * 1024 + 4 * 1024 * 1024 * 1024;
        if (avail >= ple_bytes + need_headroom) {
            for (0..prefault_threads.len) |ti| {
                prefault_threads[ti] = std.Thread.spawn(.{}, prefaultWorker, .{
                    ple.shards,
                    pf_embed_slice,
                    ti,
                    prefault_threads.len,
                }) catch null;
            }
        } else {
            if (pf_embed_slice.len > 0) {
                adviseSlice(pf_embed_slice, std.posix.MADV.WILLNEED);
                touchSlice(pf_embed_slice);
            }
            for (ple.shards) |sh| adviseSlice(sh, std.posix.MADV.RANDOM);
        }
    }

    // Upload trunk layers partitioned across stages!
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
                lw.attn_hc = try uploader.pushHyperConn(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection", .{il}), true);
                lw.mlp_hc = try uploader.pushHyperConn(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection", .{il}), true);
            } else {
                lw.attn_norm = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{il}), true, false);
                lw.post_attn_norm = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{il}), true, false);
            }

            if (is_recr) {
                stage_recr_cnt[s] += 1;
                lw.attn_qkv = try uploader.pushProjDense(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{il}));
                lw.attn_gate = try uploader.pushProjDense(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{il}));
                lw.ssm_alpha = try uploader.pushProj(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a", .{il}));
                lw.ssm_beta = try uploader.pushProj(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b", .{il}));
                lw.ssm_conv1d = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{il}), false, false);
                lw.ssm_dt_bias = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{il}), false, false);
                lw.ssm_a = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{il}), false, true);
                // linear_attn.norm is standard RMSNormGated (NO +1.0!)
                lw.ssm_norm = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{il}), false, false);
                lw.ssm_out = try uploader.pushProjDense(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj", .{il}));
            } else {
                stage_attn_cnt[s] += 1;
                lw.attn_q = try uploader.pushProjDense(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{il}));
                lw.attn_k = try uploader.pushProjDenseAll(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{il}));
                lw.attn_v = try uploader.pushProjDenseAll(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{il}));
                lw.attn_output = try uploader.pushProjDense(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{il}));
                lw.attn_q_norm = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{il}), true, false);
                lw.attn_k_norm = try uploader.pushF32Vec(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{il}), true, false);
                if (gguf.hasQsa(cfg)) {
                    lw.qsa = try uploader.pushQsa(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn", .{il}), stage_qsa_cnt[s]);
                    stage_qsa_cnt[s] += 1;
                }
            }

            if (gguf.isMoe(cfg)) {
                lw.moe = try uploader.pushMoe(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp", .{il}), cfg);
            } else {
                lw.ffn_gate = try uploader.pushProjDenseAll(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{il}));
                lw.ffn_up = try uploader.pushProjDenseAll(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{il}));
                lw.ffn_down = try uploader.pushProjDenseAll(&ups[s], try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{il}));
            }
            layers[il] = lw;
        }
    }

    // Upload MTP layer onto last stage if enabled
    var mtp = types.MtpWeights{};
    if (has_mtp) {
        mtp.present = true;
        mtp.is_qwen4 = cfg.is_qwen4;
        mtp.enorm = try uploader.pushF32Vec(&ups[last_s], "mtp.pre_fc_norm_embedding.weight", true, false);
        mtp.hnorm = try uploader.pushF32Vec(&ups[last_s], "mtp.pre_fc_norm_hidden.weight", true, false);
        if (cfg.is_qwen4) {
            mtp.fc_embedding = try uploader.pushProjMtp(&ups[last_s], "mtp.fc_embedding");
            mtp.fc_hidden = try uploader.pushProjMtp(&ups[last_s], "mtp.fc_hidden");
            mtp.hc_mixer = try uploader.pushHyperConnMtp(&ups[last_s], "mtp.hyper_connection_mixer", false);
            var ml = types.LayerWeights{
                .is_recurrent = false,
                .attn_idx = 0,
                .recr_idx = 0,
                .attn_hc = try uploader.pushHyperConnMtp(&ups[last_s], "mtp.layers.0.attn_hyper_connection", true),
                .mlp_hc = try uploader.pushHyperConnMtp(&ups[last_s], "mtp.layers.0.mlp_hyper_connection", true),
                .attn_q = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.q_proj"),
                .attn_k = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.k_proj"),
                .attn_v = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.v_proj"),
                .attn_output = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.o_proj"),
                .attn_q_norm = try uploader.pushF32Vec(&ups[last_s], "mtp.layers.0.self_attn.q_norm.weight", true, false),
                .attn_k_norm = try uploader.pushF32Vec(&ups[last_s], "mtp.layers.0.self_attn.k_norm.weight", true, false),
            };
            if (gguf.hasQsa(cfg)) {
                ml.qsa = try uploader.pushQsaMtp(&ups[last_s], "mtp.layers.0.self_attn", stage_qsa_cnt[last_s]);
            }
            ml.moe = try uploader.pushMoeMtp(&ups[last_s], "mtp.layers.0.mlp", cfg);
            mtp.layer = ml;
        } else {
            mtp.eh_proj = try uploader.pushProjMtp(&ups[last_s], "mtp.fc");
            mtp.shared_head_norm = try uploader.pushF32Vec(&ups[last_s], "mtp.norm.weight", true, false);
            mtp.layer = types.LayerWeights{
                .is_recurrent = false,
                .attn_idx = 0,
                .recr_idx = 0,
                .attn_norm = try uploader.pushF32Vec(&ups[last_s], "mtp.layers.0.input_layernorm.weight", true, false),
                .post_attn_norm = try uploader.pushF32Vec(&ups[last_s], "mtp.layers.0.post_attention_layernorm.weight", true, false),
                .attn_q = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.q_proj"),
                .attn_k = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.k_proj"),
                .attn_v = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.v_proj"),
                .attn_output = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.self_attn.o_proj"),
                .attn_q_norm = try uploader.pushF32Vec(&ups[last_s], "mtp.layers.0.self_attn.q_norm.weight", true, false),
                .attn_k_norm = try uploader.pushF32Vec(&ups[last_s], "mtp.layers.0.self_attn.k_norm.weight", true, false),
                .ffn_gate = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.mlp.gate_proj"),
                .ffn_up = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.mlp.up_proj"),
                .ffn_down = try uploader.pushProjMtp(&ups[last_s], "mtp.layers.0.mlp.down_proj"),
            };
        }
    }

    var loop = loop_block.LoopBlockWeights{};
    errdefer if (loop.present) loop_block.deinitLoopWeights(&loop);
    if (opts.loop_weights_path) |lp| {
        var loop_s: usize = n_stages - 1;
        for (stage_ranges, 0..) |r, s| {
            if (loop_meta.loop_start >= r.start and loop_meta.loop_end <= r.end) {
                loop_s = s;
                break;
            }
        }
        loop = try loop_block.loadLoopWeights(
            allocator,
            cfg,
            loop_s,
            gpu_ids[loop_s],
            cuda_ctxs[loop_s],
            stage_ranges[loop_s],
            stage_recr_cnt[loop_s],
            stage_attn_cnt[loop_s],
            lp,
        );
        // Reserve Pass-1 dedicated GDN recurrent slots + Pass-1 KV layers on the loop stage!
        stage_recr_cnt[loop_s] += loop.n_loop_gdn;
        stage_attn_cnt[loop_s] += loop.n_loop_attn;
    }

    var global_loop = global_loop_mod.GlobalLoopWeights{};
    errdefer if (global_loop.present) global_loop_mod.deinitGlobalLoopWeights(&global_loop);
    if (opts.global_loop_weights_path) |glp| {
        const gmeta = try global_loop_mod.peekMeta(allocator, glp);
        var gl_s: usize = n_stages - 1;
        for (stage_ranges, 0..) |r, s| {
            if (gmeta.loop_start >= r.start and gmeta.loop_end <= r.end) {
                gl_s = s;
                break;
            }
        }
        // Zero extra KV/GDN cache slots: Round-2 Global Review is 100% read-only over Pass-1 caches!
        global_loop = try global_loop_mod.loadGlobalLoopWeights(
            allocator,
            cfg,
            gl_s,
            gpu_ids[gl_s],
            cuda_ctxs[gl_s],
            stage_ranges[gl_s],
            glp,
        );
    }

    var vision_w = vision_mod.VisionWeights{};
    errdefer if (vision_w.present) vision_mod.loader.deinitVisionWeights(&vision_w);
    if (vis_est.present) {
        vision_w = vision_mod.loader.loadVisionWeights(allocator, st, cuda_ctxs[0], gpu_ids[0], vis_cfg) catch |err| blk: {
            std.debug.print("[ORLM-Vision] Warning: vision weight load failed ({s}); continuing in pure-text mode\n", .{@errorName(err)});
            break :blk vision_mod.VisionWeights{};
        };
    }

    for (0..n_stages) |s| try cuda.sync(cuda_ctxs[s]);

    return try init_runtime.finishInit(
        self,
        allocator,
        cfg,
        gpu_ids,
        cuda_ctxs[0..n_stages],
        stage_ranges,
        w_devs[0..n_stages],
        w_offs[0..n_stages],
        stage_attn_cnt[0..n_stages],
        stage_recr_cnt[0..n_stages],
        stage_qsa_cnt[0..n_stages],
        token_embd,
        mtp_token_embd,
        host_embed_bf16,
        output_norm,
        trunk_hc_mixer,
        output_lm_head,
        mtp_lm_head_q4,
        ple,
        loop,
        global_loop,
        vision_w,
        layers,
        mtp,
        1,
        true,
        opts,
    );
}
