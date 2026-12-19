const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const init_runtime = @import("init_runtime.zig");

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

/// Initialize types.Engine from GGUF file (`Qwen3.8-27B-UD-Q4_K_M.gguf`)!
pub fn initFromGguf(allocator: std.mem.Allocator, gf: *const gguf.GgufFile, opts: types.InitOptions) !*types.Engine {
    const self = try allocator.create(types.Engine);
    errdefer allocator.destroy(self);

    const cfg = gf.config;
    const dev_id: i32 = if (opts.gpu_ids.len > 0) opts.gpu_ids[0] else opts.device_id;
    const cuda_ctx = try cuda.init(dev_id);
    errdefer cuda.destroy(cuda_ctx);

    var total_w_bytes: usize = 0;
    var t_it = gf.tensors.valueIterator();
    while (t_it.next()) |ti| {
        total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);
        total_w_bytes += ti.n_bytes;
    }
    total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);

    const weights_raw = try cuda.mallocOn(dev_id, total_w_bytes);
    errdefer cuda.freeOn(dev_id, weights_raw);
    const weights_dev: [*]u8 = @ptrCast(weights_raw);

    var gpu_map = std.StringHashMap(types.GpuTensor).init(allocator);
    defer gpu_map.deinit();
    try gpu_map.ensureTotalCapacity(gf.tensors.count());

    var cur_off: usize = 0;
    var upload_it = gf.tensors.iterator();
    while (upload_it.next()) |entry| {
        const name = entry.key_ptr.*;
        const ti = entry.value_ptr.*;
        cur_off = std.mem.alignForward(usize, cur_off, 256);
        const host_bytes = gguf.getTensorBytes(gf, ti);
        try cuda.h2d(cuda_ctx, @ptrCast(weights_dev + cur_off), @ptrCast(host_bytes.ptr), ti.n_bytes);
        try gpu_map.put(name, .{
            .ptr = @ptrCast(weights_dev + cur_off),
            .qtype = @intCast(@intFromEnum(ti.ggml_type)),
            .n_cols = @intCast(ti.dims[0]),
            .n_rows = @intCast(if (ti.n_dims > 1) ti.dims[1] else 1),
        });
        cur_off += ti.n_bytes;
    }
    try cuda.sync(cuda_ctx);

    const token_embd = try requireTensor(&gpu_map, "token_embd.weight");
    const output_norm = try requireF32Ptr(&gpu_map, "output_norm.weight");
    const output_lm_head = gpu_map.get("output.weight") orelse token_embd;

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
            .attn_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{il})),
            .post_attn_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.post_attention_norm.weight", .{il})),
        };
        if (is_recr) {
            recr_cnt += 1;
            lw.attn_qkv = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_qkv.weight", .{il}));
            lw.attn_gate = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_gate.weight", .{il}));
            lw.ssm_alpha = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_alpha.weight", .{il}));
            lw.ssm_beta = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_beta.weight", .{il}));
            lw.ssm_conv1d = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_conv1d.weight", .{il}));
            lw.ssm_dt_bias = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_dt.bias", .{il}));
            lw.ssm_a = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_a", .{il}));
            lw.ssm_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_norm.weight", .{il}));
            lw.ssm_out = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_out.weight", .{il}));
        } else {
            attn_cnt += 1;
            lw.attn_q = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{il}));
            lw.attn_k = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{il}));
            lw.attn_v = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{il}));
            lw.attn_output = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{il}));
            lw.attn_q_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{il}));
            lw.attn_k_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{il}));
        }
        lw.ffn_gate = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{il}));
        lw.ffn_up = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{il}));
        lw.ffn_down = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{il}));
        layers[il] = lw;
    }

    var mtp = types.MtpWeights{};
    if (opts.enable_mtp and cfg.nextn_predict_layers > 0) {
        const il = cfg.block_count;
        if (gpu_map.get(try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.eh_proj.weight", .{il}))) |eh_proj| {
            mtp.present = true;
            mtp.eh_proj = eh_proj;
            mtp.enorm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.enorm.weight", .{il}));
            mtp.hnorm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.hnorm.weight", .{il}));
            mtp.shared_head_norm = if (gpu_map.get(try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.shared_head_norm.weight", .{il}))) |t|
                @ptrCast(@alignCast(t.ptr))
            else
                output_norm;
            mtp.layer = types.LayerWeights{
                .is_recurrent = false,
                .attn_idx = 0,
                .recr_idx = 0,
                .attn_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{il})),
                .post_attn_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.post_attention_norm.weight", .{il})),
                .attn_q = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{il})),
                .attn_k = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{il})),
                .attn_v = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{il})),
                .attn_output = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{il})),
                .attn_q_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{il})),
                .attn_k_norm = try requireF32Ptr(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{il})),
                .ffn_gate = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{il})),
                .ffn_up = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{il})),
                .ffn_down = try requireTensor(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{il})),
            };
        }
    }

    const g_arr = [_]i32{dev_id};
    const c_arr = [_]*cuda.CudaCtx{cuda_ctx};
    const r_arr = [_]types.StageRange{.{ .start = 0, .end = cfg.block_count }};
    const wd_arr = [_][*]u8{weights_dev};
    const wb_arr = [_]usize{total_w_bytes};
    const ac_arr = [_]usize{attn_cnt};
    const rc_arr = [_]usize{recr_cnt};
    const qc_arr = [_]usize{0};

    return try init_runtime.finishInit(
        self,
        allocator,
        cfg,
        &g_arr,
        &c_arr,
        &r_arr,
        &wd_arr,
        &wb_arr,
        &ac_arr,
        &rc_arr,
        &qc_arr,
        token_embd,
        null,
        null,
        output_norm,
        .{},
        output_lm_head,
        null,
        .{},
        .{},
        .{},
        .{},
        layers,
        mtp,
        0,
        false,
        opts,
    );
}
