const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const tokenizer = @import("../text/tokenizer.zig");
const types = @import("types.zig");
const host_slab = @import("host_slab.zig");
const host_bake_st = @import("host_bake_st.zig");

/// Complete model image pre-baked into System RAM for rapid GPU swapping!
/// Owns tokenizer, config, mmap handles (for host embed / PLE), and per-stage contiguous weight slabs.
pub const HostModelImage = struct {
    allocator: std.mem.Allocator,
    id: []u8,
    path: []u8,
    is_gguf: bool,
    gf_opt: ?gguf.GgufFile = null,
    st_opt: ?safetensors.SafetensorsDir = null,
    tok: tokenizer.Tokenizer,
    cfg: gguf.ModelConfig,
    opts: types.InitOptions,
    gpu_ids: [types.MAX_GPUS]i32 = .{ 0, 0, 0, 0 },
    n_stages: usize = 1,
    stage_ranges: [types.MAX_GPUS]types.StageRange = [_]types.StageRange{.{ .start = 0, .end = 0 }} ** types.MAX_GPUS,
    stage_attn_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS,
    stage_recr_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS,
    stage_qsa_cnt: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS,
    host_slabs: [types.MAX_GPUS]host_slab.HostWeightSlab = undefined,
    ple_stage: usize = 0,
    host_embed_bf16: ?[]const u8 = null,
    token_embd: ?types.GpuTensor = null,
    mtp_token_embd: ?types.GpuTensor = null,
    output_norm: ?[*]const f32 = null,
    trunk_hc_mixer: types.HyperConnWeights = .{},
    output_lm_head: types.GpuTensor = undefined,
    mtp_lm_head_q4: ?types.Int4G32Head = null,
    ple: types.PleWeights = .{},
    layers: []types.LayerWeights = &.{},
    mtp: types.MtpWeights = .{},
    gdn_head_grouped: c_int = 1,
    is_fp8_model: bool = true,
    total_weight_bytes: usize = 0,
    bake_ms: f64 = 0.0,
};

fn requireTensor(m: *const std.StringHashMap(types.GpuTensor), name: []const u8) !types.GpuTensor {
    return m.get(name) orelse {
        std.debug.print("Missing required GGUF tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
}

fn requireF32Ptr(m: *const std.StringHashMap(types.GpuTensor), name: []const u8) ![*]const f32 {
    const t = try requireTensor(m, name);
    return @ptrCast(@alignCast(t.ptr));
}

pub fn bakeModel(
    allocator: std.mem.Allocator,
    model_id: []const u8,
    model_path: []const u8,
    gpu_ids_in: []const i32,
    opts_in: types.InitOptions,
    pin_weights: bool,
) !*HostModelImage {
    const t0 = std.time.microTimestamp();
    const img = try allocator.create(HostModelImage);
    errdefer allocator.destroy(img);

    const id_copy = try allocator.dupe(u8, model_id);
    errdefer allocator.free(id_copy);
    const path_copy = try allocator.dupe(u8, model_path);
    errdefer allocator.free(path_copy);

    const is_gguf = std.mem.endsWith(u8, model_path, ".gguf");
    var gpu_ids: [types.MAX_GPUS]i32 = .{ 0, 0, 0, 0 };
    var n_stages: usize = if (gpu_ids_in.len > 0) @min(gpu_ids_in.len, types.MAX_GPUS) else 1;
    if (gpu_ids_in.len > 0) {
        for (0..n_stages) |s| gpu_ids[s] = gpu_ids_in[s];
    } else {
        gpu_ids[0] = opts_in.device_id;
    }
    if (is_gguf) n_stages = 1;

    var opts = opts_in;
    opts.device_id = gpu_ids[0];
    opts.model_id = id_copy;

    var empty_slabs: [types.MAX_GPUS]host_slab.HostWeightSlab = undefined;
    for (0..types.MAX_GPUS) |s| empty_slabs[s] = .{ .ptr = undefined, .cap = 0, .used = 0, .pinned = false };

    if (!is_gguf) {
        var st = try safetensors.open(allocator, model_path);
        errdefer safetensors.close(&st);
        var tok = try tokenizer.initFromHfDir(allocator, model_path);
        errdefer tokenizer.deinit(&tok);

        const baked = try host_bake_st.bakeSafetensors(allocator, &st, n_stages, opts, pin_weights);
        const dt_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t0)) / 1000.0;

        img.* = .{
            .allocator = allocator,
            .id = id_copy,
            .path = path_copy,
            .is_gguf = false,
            .gf_opt = null,
            .st_opt = st,
            .tok = tok,
            .cfg = st.config,
            .opts = opts,
            .gpu_ids = gpu_ids,
            .n_stages = baked.n_stages,
            .stage_ranges = baked.stage_ranges,
            .stage_attn_cnt = baked.stage_attn_cnt,
            .stage_recr_cnt = baked.stage_recr_cnt,
            .stage_qsa_cnt = baked.stage_qsa_cnt,
            .host_slabs = baked.host_slabs,
            .ple_stage = baked.ple_stage,
            .host_embed_bf16 = baked.host_embed_bf16,
            .token_embd = null,
            .mtp_token_embd = baked.mtp_token_embd,
            .output_norm = baked.output_norm,
            .trunk_hc_mixer = baked.trunk_hc_mixer,
            .output_lm_head = baked.output_lm_head,
            .mtp_lm_head_q4 = baked.mtp_lm_head_q4,
            .ple = baked.ple,
            .layers = baked.layers,
            .mtp = baked.mtp,
            .gdn_head_grouped = 1,
            .is_fp8_model = true,
            .total_weight_bytes = baked.total_weight_bytes,
            .bake_ms = dt_ms,
        };
        img.cfg.name = img.id;
        return img;
    }

    // GGUF Host-RAM baking
    var gf = try gguf.open(allocator, model_path);
    errdefer gguf.close(&gf);
    var tok = try tokenizer.init(allocator, &gf);
    errdefer tokenizer.deinit(&tok);

    const cfg = gf.config;
    var total_w_bytes: usize = 0;
    var t_it = gf.tensors.valueIterator();
    while (t_it.next()) |ti| {
        total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);
        total_w_bytes += ti.n_bytes;
    }
    total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);

    var slab0 = try host_slab.allocSlab(total_w_bytes, pin_weights);
    errdefer host_slab.freeSlab(&slab0);

    var host_map = std.StringHashMap(types.GpuTensor).init(allocator);
    defer host_map.deinit();
    try host_map.ensureTotalCapacity(gf.tensors.count());

    var cur_off: usize = 0;
    var upload_it = gf.tensors.iterator();
    while (upload_it.next()) |entry| {
        const name = entry.key_ptr.*;
        const ti = entry.value_ptr.*;
        cur_off = std.mem.alignForward(usize, cur_off, 256);
        const src_bytes = gguf.getTensorBytes(&gf, ti);
        @memcpy(slab0.ptr[cur_off .. cur_off + ti.n_bytes], src_bytes);
        try host_map.put(name, .{
            .ptr = @ptrCast(slab0.ptr + cur_off),
            .qtype = @intCast(@intFromEnum(ti.ggml_type)),
            .n_cols = @intCast(ti.dims[0]),
            .n_rows = @intCast(if (ti.n_dims > 1) ti.dims[1] else 1),
        });
        cur_off += ti.n_bytes;
    }
    slab0.used = total_w_bytes;

    // Release raw tensor pages from OS page cache (keep [0..data_offset) header/tokenizer resident!)
    if (gf.mapped.len > gf.data_offset) {
        host_slab.dropFilePageCache(gf.fd, gf.data_offset, gf.mapped.len - gf.data_offset);
    }

    const token_embd = try requireTensor(&host_map, "token_embd.weight");
    const output_norm = try requireF32Ptr(&host_map, "output_norm.weight");
    const output_lm_head = host_map.get("output.weight") orelse token_embd;

    const layers = try allocator.alloc(types.LayerWeights, cfg.block_count);
    errdefer allocator.free(layers);

    var name_buf: [128]u8 = undefined;
    var attn_cnt: usize = 0;
    var recr_cnt: usize = 0;
    for (0..cfg.block_count) |il| {
        const is_recr = gguf.isRecurrent(cfg, @intCast(il));
        var lw = types.LayerWeights{
            .is_recurrent = is_recr,
            .attn_idx = attn_cnt,
            .recr_idx = recr_cnt,
            .attn_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{il})),
            .post_attn_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.post_attention_norm.weight", .{il})),
        };
        if (is_recr) {
            recr_cnt += 1;
            lw.attn_qkv = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_qkv.weight", .{il}));
            lw.attn_gate = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_gate.weight", .{il}));
            lw.ssm_alpha = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_alpha.weight", .{il}));
            lw.ssm_beta = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_beta.weight", .{il}));
            lw.ssm_conv1d = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_conv1d.weight", .{il}));
            lw.ssm_dt_bias = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_dt.bias", .{il}));
            lw.ssm_a = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_a", .{il}));
            lw.ssm_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_norm.weight", .{il}));
            lw.ssm_out = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_out.weight", .{il}));
        } else {
            attn_cnt += 1;
            lw.attn_q = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{il}));
            lw.attn_k = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{il}));
            lw.attn_v = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{il}));
            lw.attn_output = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{il}));
            lw.attn_q_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{il}));
            lw.attn_k_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{il}));
        }
        lw.ffn_gate = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{il}));
        lw.ffn_up = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{il}));
        lw.ffn_down = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{il}));
        layers[il] = lw;
    }

    var mtp = types.MtpWeights{};
    if (opts.enable_mtp and cfg.nextn_predict_layers > 0) {
        const il = cfg.block_count;
        if (host_map.get(try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.eh_proj.weight", .{il}))) |eh_proj| {
            mtp.present = true;
            mtp.eh_proj = eh_proj;
            mtp.enorm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.enorm.weight", .{il}));
            mtp.hnorm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.hnorm.weight", .{il}));
            mtp.shared_head_norm = if (host_map.get(try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.shared_head_norm.weight", .{il}))) |t|
                @ptrCast(@alignCast(t.ptr))
            else
                output_norm;
            mtp.layer = types.LayerWeights{
                .is_recurrent = false,
                .attn_idx = 0,
                .recr_idx = 0,
                .attn_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{il})),
                .post_attn_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.post_attention_norm.weight", .{il})),
                .attn_q = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{il})),
                .attn_k = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{il})),
                .attn_v = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{il})),
                .attn_output = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{il})),
                .attn_q_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{il})),
                .attn_k_norm = try requireF32Ptr(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{il})),
                .ffn_gate = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{il})),
                .ffn_up = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{il})),
                .ffn_down = try requireTensor(&host_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{il})),
            };
        }
    }

    empty_slabs[0] = slab0;
    const dt_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t0)) / 1000.0;

    img.* = .{
        .allocator = allocator,
        .id = id_copy,
        .path = path_copy,
        .is_gguf = true,
        .gf_opt = gf,
        .st_opt = null,
        .tok = tok,
        .cfg = cfg,
        .opts = opts,
        .gpu_ids = gpu_ids,
        .n_stages = 1,
        .stage_ranges = .{ .{ .start = 0, .end = cfg.block_count }, .{ .start = 0, .end = 0 }, .{ .start = 0, .end = 0 }, .{ .start = 0, .end = 0 } },
        .stage_attn_cnt = .{ attn_cnt, 0, 0, 0 },
        .stage_recr_cnt = .{ recr_cnt, 0, 0, 0 },
        .stage_qsa_cnt = .{ 0, 0, 0, 0 },
        .host_slabs = empty_slabs,
        .ple_stage = 0,
        .host_embed_bf16 = null,
        .token_embd = token_embd,
        .mtp_token_embd = null,
        .output_norm = output_norm,
        .trunk_hc_mixer = .{},
        .output_lm_head = output_lm_head,
        .mtp_lm_head_q4 = null,
        .ple = .{},
        .layers = layers,
        .mtp = mtp,
        .gdn_head_grouped = 0,
        .is_fp8_model = false,
        .total_weight_bytes = total_w_bytes,
        .bake_ms = dt_ms,
    };
    img.cfg.name = img.id;
    return img;
}

pub fn deinitImage(img: *HostModelImage) void {
    for (0..img.n_stages) |s| host_slab.freeSlab(&img.host_slabs[s]);
    if (img.ple.shards.len > 0) img.allocator.free(img.ple.shards);
    if (img.layers.len > 0) img.allocator.free(img.layers);
    tokenizer.deinit(&img.tok);
    if (img.gf_opt) |*g| gguf.close(g);
    if (img.st_opt) |*s| safetensors.close(s);
    img.allocator.free(img.path);
    img.allocator.free(img.id);
    img.allocator.destroy(img);
}
