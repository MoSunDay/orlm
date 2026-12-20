const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const gguf = @import("../format/gguf.zig");
const types = @import("types.zig");
const loop_block = @import("loop_block.zig");

/// Weight structs and Safetensors loader for Round-2/5 Read-Only Global Context Review Loop.
pub const GlobalFeedbackWeights = struct {
    norm_start: [*]const f32 = undefined,
    norm_end: [*]const f32 = undefined,
    down_start: types.GpuTensor = undefined,
    down_end: types.GpuTensor = undefined,
    up: types.GpuTensor = undefined,
    stream_scale: [*]const f32 = undefined,
};

pub const GlobalLoopWeights = struct {
    present: bool = false,
    device_id: i32 = 0,
    stage_idx: usize = 0,
    review_start: usize = 20,
    review_end: usize = 40,
    gate_rank: usize = 64,
    lora_rank: usize = 32,
    dev_slab: ?[*]u8 = null,
    slab_bytes: usize = 0,
    fb_cond: GlobalFeedbackWeights = .{},
    out_gate: loop_block.LoopPass1GateWeights = .{},
    adapters: [loop_block.MAX_LOOP_LAYERS]loop_block.LoopLayerAdapter = [_]loop_block.LoopLayerAdapter{.{}} ** loop_block.MAX_LOOP_LAYERS,
};

pub fn peekMeta(allocator: std.mem.Allocator, path: []const u8) !loop_block.LoopMeta {
    return loop_block.peekMeta(allocator, path);
}

pub fn loadGlobalLoopWeights(
    allocator: std.mem.Allocator,
    cfg: gguf.ModelConfig,
    stage_idx: usize,
    device_id: i32,
    cuda_ctx: *cuda.CudaCtx,
    stage_range: types.StageRange,
    path: []const u8,
) !GlobalLoopWeights {
    var sf = try loop_block.openSingleSafetensors(allocator, path);
    defer loop_block.closeSingleSafetensors(allocator, &sf);

    const rs = sf.meta.loop_start;
    const re = sf.meta.loop_end;
    if (re <= rs or re - rs > loop_block.MAX_LOOP_LAYERS) return error.InvalidLoopRange;
    if (rs < stage_range.start or re != stage_range.end or re != cfg.block_count) return error.GlobalLoopRangeMismatch;

    var total_bytes: usize = 4096;
    var tit = sf.tensors.valueIterator();
    while (tit.next()) |tv| total_bytes += (tv.end - tv.start) + 256;
    total_bytes = std.mem.alignForward(usize, total_bytes, 4096);

    cuda.bindThread(cuda_ctx);
    const dev_raw = try cuda.mallocOn(device_id, total_bytes);
    errdefer cuda.freeOn(device_id, dev_raw);
    const dev: [*]u8 = @ptrCast(dev_raw);
    var off: usize = 0;

    var gl = GlobalLoopWeights{
        .present = true,
        .device_id = device_id,
        .stage_idx = stage_idx,
        .review_start = rs,
        .review_end = re,
        .gate_rank = sf.meta.gate_rank,
        .lora_rank = sf.meta.lora_rank,
        .dev_slab = dev,
        .slab_bytes = total_bytes,
    };

    gl.fb_cond = .{
        .norm_start = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.norm_start.weight"),
        .norm_end = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.norm_end.weight"),
        .down_start = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.down_start.weight"),
        .down_end = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.down_end.weight"),
        .up = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.up.weight"),
        .stream_scale = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.stream_scale"),
    };
    gl.out_gate = .{
        .norm_h = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.norm_h.weight"),
        .norm_d = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.norm_d.weight"),
        .down_h = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.down_h.weight"),
        .down_d = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.down_d.weight"),
        .up = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.up.weight"),
        .bias = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.bias"),
    };

    var gdn_k: usize = 0;
    var attn_k: usize = 0;
    var pbias_k: usize = 0;
    var nb: [128]u8 = undefined;
    for (rs..re) |il| {
        const k = il - rs;
        const is_recr = gguf.isRecurrent(cfg, @intCast(il));
        if (is_recr) gdn_k += 1 else attn_k += 1;
        const pb_name = try std.fmt.bufPrint(&nb, "layers.{d}.prompt_bias", .{il});
        const pb_ptr: ?[*]const f32 = if (!is_recr and sf.tensors.contains(pb_name)) blk: {
            pbias_k += 1;
            break :blk try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, pb_name);
        } else null;
        gl.adapters[k] = .{
            .attn_lora_a = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_lora_a", .{il})),
            .attn_lora_b = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_lora_b", .{il})),
            .mlp_lora_a = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_lora_a", .{il})),
            .mlp_lora_b = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_lora_b", .{il})),
            .attn_scale = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_scale", .{il})),
            .mlp_scale = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_scale", .{il})),
            .prompt_bias = pb_ptr,
        };
    }

    std.debug.print(
        "[ORLM GlobalLoop] Loaded Round-2/5 Read-Only Global Review ({s}): layers=[{d}..{d}) ({d} GDN + {d} FullAttn, prompt_bias={d}), gate_r={d}, lora_r={d}, VRAM={d:.2}MB on GPU {d} (stage={d})\n",
        .{ path, rs, re, gdn_k, attn_k, pbias_k, gl.gate_rank, gl.lora_rank, @as(f64, @floatFromInt(off)) / (1024.0 * 1024.0), device_id, stage_idx },
    );
    return gl;
}

pub fn deinitGlobalLoopWeights(gl: *GlobalLoopWeights) void {
    if (gl.dev_slab) |p| {
        cuda.freeOn(gl.device_id, @ptrCast(p));
        gl.dev_slab = null;
    }
    gl.present = false;
}
