const std = @import("std");
const build_options = @import("build_options");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const vision_cuda = @import("../ffi/vision_cuda.zig");
const config = @import("config.zig");

pub const MAX_VIT_BLOCKS: usize = 32;
pub const VISION_WORKSPACE_HEADROOM_BYTES: usize = 512 * 1024 * 1024;

pub const VitBlockWeights = struct {
    norm1_w: [*]const f32 = undefined,
    norm1_b: [*]const f32 = undefined,
    norm2_w: [*]const f32 = undefined,
    norm2_b: [*]const f32 = undefined,
    qkv_w: [*]const u16 = undefined, // [3 * dim, dim] FP16
    qkv_b: [*]const f32 = undefined, // [3 * dim] F32
    proj_w: [*]const u16 = undefined, // [dim, dim] FP16
    proj_b: [*]const f32 = undefined, // [dim] F32
    fc1_w: [*]const u16 = undefined, // [mlp_dim, dim] FP16
    fc1_b: [*]const f32 = undefined, // [mlp_dim] F32
    fc2_w: [*]const u16 = undefined, // [dim, mlp_dim] FP16
    fc2_b: [*]const f32 = undefined, // [dim] F32
};

pub const VisionWeights = struct {
    present: bool = false,
    device_id: i32 = 0,
    cfg: config.VisionConfig = .{},
    slab_dev: ?[*]u8 = null,
    slab_bytes: usize = 0,
    tensor_count: usize = 0,

    patch_embed_w: [*]const u16 = undefined, // [dim, patch_dim] FP16
    patch_embed_b: [*]const f32 = undefined, // [dim] F32
    pos_embed: [*]const u16 = undefined, // [num_pos, dim] FP16

    n_blocks: usize = 0,
    blocks: [MAX_VIT_BLOCKS]VitBlockWeights = [_]VitBlockWeights{.{}} ** MAX_VIT_BLOCKS,

    merger_norm_w: [*]const f32 = undefined, // [dim] F32
    merger_norm_b: [*]const f32 = undefined, // [dim] F32
    merger_fc1_w: [*]const u16 = undefined, // [dim*merge^2, dim*merge^2] FP16
    merger_fc1_b: [*]const f32 = undefined, // [dim*merge^2] F32
    merger_fc2_w: [*]const u16 = undefined, // [out_hidden, dim*merge^2] FP16
    merger_fc2_b: [*]const f32 = undefined, // [out_hidden] F32
};

pub const VisionSlabEstimate = struct {
    present: bool = false,
    slab_bytes: usize = 0,
    tensor_count: usize = 0,
};

fn align256(v: usize) usize {
    return std.mem.alignForward(usize, v, 256);
}

fn isVisualTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "visual.");
}

fn isF32VectorTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".bias") or
        std.mem.endsWith(u8, name, "norm1.weight") or
        std.mem.endsWith(u8, name, "norm2.weight") or
        std.mem.endsWith(u8, name, "merger.norm.weight");
}

/// Pure function: computes exact FP16-weight + F32-norm/bias VRAM slab bytes for `model.visual.*`.
pub fn estimateVisionSlabBytes(st: *const safetensors.SafetensorsDir, vis_cfg: config.VisionConfig) VisionSlabEstimate {
    if (!vis_cfg.present or vis_cfg.depth == 0 or vis_cfg.depth > MAX_VIT_BLOCKS) return .{};
    var total: usize = 0;
    var count: usize = 0;
    var it = st.tensors.iterator();
    while (it.next()) |ent| {
        const name = ent.key_ptr.*;
        if (!isVisualTensor(name)) continue;
        const elems = safetensors.nElems(ent.value_ptr.*);
        const bytes = if (isF32VectorTensor(name)) elems * @sizeOf(f32) else elems * @sizeOf(u16);
        total = align256(total) + bytes;
        count += 1;
    }
    if (count == 0) return .{};
    return .{
        .present = true,
        .slab_bytes = std.mem.alignForward(usize, total + 4096, 4096),
        .tensor_count = count,
    };
}

/// Pure formula: expected tensor count for standard Qwen3.8 / Qwen4 ViT (`2 + 1 + 12*depth + 6`).
pub fn expectedVisionTensorCount(depth: usize) usize {
    return 2 + 1 + depth * 12 + 6;
}

const VisionUploader = struct {
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsDir,
    ctx: *cuda.CudaCtx,
    slab: [*]u8,
    off: usize = 0,
    cap: usize = 0,
    loaded: usize = 0,
};

fn reserveSlab(u: *VisionUploader, bytes: usize) !usize {
    const start = align256(u.off);
    if (start + bytes > u.cap) return error.VisionSlabOverflow;
    u.off = start + bytes;
    return start;
}

fn findVisualTensor(st: *const safetensors.SafetensorsDir, suffix: []const u8) ?struct { name: []const u8, tensor: safetensors.StTensor } {
    var buf: [160]u8 = undefined;
    const p1 = std.fmt.bufPrint(&buf, "model.visual.{s}", .{suffix}) catch return null;
    if (safetensors.get(st, p1)) |t| return .{ .name = p1, .tensor = t };
    const p2 = std.fmt.bufPrint(&buf, "visual.{s}", .{suffix}) catch return null;
    if (safetensors.get(st, p2)) |t| return .{ .name = p2, .tensor = t };
    return null;
}

fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn f32ToF16Clamped(v: f32) u16 {
    const c = @max(-65504.0, @min(65504.0, v));
    return @bitCast(@as(f16, @floatCast(c)));
}

fn pushVecF32(u: *VisionUploader, suffix: []const u8) ![*]const f32 {
    const found = findVisualTensor(u.st, suffix) orelse {
        std.debug.print("[ORLM-Vision] Missing F32 vector tensor: model.visual.{s}\n", .{suffix});
        return error.MissingVisionTensor;
    };
    const t = found.tensor;
    const n = safetensors.nElems(t);
    const raw = safetensors.getBytes(u.st, t);
    const tmp = try u.allocator.alloc(f32, n);
    defer u.allocator.free(tmp);

    switch (t.dtype) {
        .bf16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                tmp[i] = safetensors.bf16ToF32(bits);
            }
        },
        .f16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                tmp[i] = f16ToF32(bits);
            }
        },
        .f32 => {
            for (0..n) |i| {
                tmp[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            }
        },
        else => return error.UnsupportedDtype,
    }

    const bytes = n * @sizeOf(f32);
    const dst_off = try reserveSlab(u, bytes);
    const dst_ptr: *anyopaque = @ptrCast(u.slab + dst_off);
    try cuda.h2d(u.ctx, dst_ptr, @ptrCast(tmp.ptr), bytes);
    u.loaded += 1;
    return @ptrCast(@alignCast(dst_ptr));
}

fn pushMatF16(u: *VisionUploader, suffix: []const u8) ![*]const u16 {
    const found = findVisualTensor(u.st, suffix) orelse {
        std.debug.print("[ORLM-Vision] Missing FP16 matrix tensor: model.visual.{s}\n", .{suffix});
        return error.MissingVisionTensor;
    };
    const t = found.tensor;
    const n = safetensors.nElems(t);
    const raw = safetensors.getBytes(u.st, t);
    const bytes = n * @sizeOf(u16);
    const dst_off = try reserveSlab(u, bytes);
    const dst_ptr: *anyopaque = @ptrCast(u.slab + dst_off);
    const dst_u16: [*]u16 = @ptrCast(@alignCast(dst_ptr));

    switch (t.dtype) {
        .bf16 => {
            // Upload raw BF16 bytes into destination slot and convert in-place to Volta native FP16 on GPU!
            try cuda.h2d(u.ctx, dst_ptr, @ptrCast(raw.ptr), bytes);
            try vision_cuda.bf16ToF16(u.ctx, dst_u16, dst_u16, n);
        },
        .f16 => {
            try cuda.h2d(u.ctx, dst_ptr, @ptrCast(raw.ptr), bytes);
        },
        .f32 => {
            const tmp = try u.allocator.alloc(u16, n);
            defer u.allocator.free(tmp);
            for (0..n) |i| {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                tmp[i] = f32ToF16Clamped(v);
            }
            try cuda.h2d(u.ctx, dst_ptr, @ptrCast(tmp.ptr), bytes);
        },
        else => return error.UnsupportedDtype,
    }
    u.loaded += 1;
    return dst_u16;
}

/// Load all Qwen3.8 / Qwen4 ViT weights (`model.visual.*`, 333 tensors for depth=27) onto `device_id`.
/// Weights are converted to Volta native FP16 (~0.90 GB VRAM); norms & biases are stored in F32.
pub fn loadVisionWeights(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsDir,
    ctx: *cuda.CudaCtx,
    device_id: i32,
    vis_cfg: config.VisionConfig,
) !VisionWeights {
    if (build_options.cpu_only) return .{};
    const est = estimateVisionSlabBytes(st, vis_cfg);
    if (!est.present) return .{};

    const raw_slab = try cuda.mallocOn(device_id, est.slab_bytes);
    errdefer cuda.freeOn(device_id, raw_slab);
    const slab_ptr: [*]u8 = @ptrCast(raw_slab);

    var u = VisionUploader{
        .allocator = allocator,
        .st = st,
        .ctx = ctx,
        .slab = slab_ptr,
        .off = 0,
        .cap = est.slab_bytes,
    };

    var w = VisionWeights{
        .present = true,
        .device_id = device_id,
        .cfg = vis_cfg,
        .slab_dev = slab_ptr,
        .slab_bytes = est.slab_bytes,
        .n_blocks = vis_cfg.depth,
    };

    w.patch_embed_w = try pushMatF16(&u, "patch_embed.proj.weight");
    w.patch_embed_b = try pushVecF32(&u, "patch_embed.proj.bias");
    w.pos_embed = try pushMatF16(&u, "pos_embed.weight");

    var nb: [128]u8 = undefined;
    for (0..vis_cfg.depth) |bi| {
        var blk = VitBlockWeights{};
        blk.norm1_w = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.norm1.weight", .{bi}));
        blk.norm1_b = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.norm1.bias", .{bi}));
        blk.norm2_w = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.norm2.weight", .{bi}));
        blk.norm2_b = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.norm2.bias", .{bi}));
        blk.qkv_w = try pushMatF16(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.attn.qkv.weight", .{bi}));
        blk.qkv_b = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.attn.qkv.bias", .{bi}));
        blk.proj_w = try pushMatF16(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.attn.proj.weight", .{bi}));
        blk.proj_b = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.attn.proj.bias", .{bi}));
        blk.fc1_w = try pushMatF16(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.mlp.linear_fc1.weight", .{bi}));
        blk.fc1_b = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.mlp.linear_fc1.bias", .{bi}));
        blk.fc2_w = try pushMatF16(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.mlp.linear_fc2.weight", .{bi}));
        blk.fc2_b = try pushVecF32(&u, try std.fmt.bufPrint(&nb, "blocks.{d}.mlp.linear_fc2.bias", .{bi}));
        w.blocks[bi] = blk;
    }

    w.merger_norm_w = try pushVecF32(&u, "merger.norm.weight");
    w.merger_norm_b = try pushVecF32(&u, "merger.norm.bias");
    w.merger_fc1_w = try pushMatF16(&u, "merger.linear_fc1.weight");
    w.merger_fc1_b = try pushVecF32(&u, "merger.linear_fc1.bias");
    w.merger_fc2_w = try pushMatF16(&u, "merger.linear_fc2.weight");
    w.merger_fc2_b = try pushVecF32(&u, "merger.linear_fc2.bias");

    try cuda.sync(ctx);
    w.tensor_count = u.loaded;
    w.slab_bytes = u.off;

    std.debug.print(
        "[ORLM-Vision] Loaded {d}/{d} ViT tensors on GPU {d} (depth={d}, dim={d}, heads={d}, out={d}, FP16 slab={d:.1} MiB)\n",
        .{
            w.tensor_count,
            expectedVisionTensorCount(vis_cfg.depth),
            device_id,
            vis_cfg.depth,
            vis_cfg.hidden_size,
            vis_cfg.num_heads,
            vis_cfg.out_hidden_size,
            @as(f64, @floatFromInt(w.slab_bytes)) / (1024.0 * 1024.0),
        },
    );
    return w;
}

pub fn deinitVisionWeights(w: *VisionWeights) void {
    if (!build_options.cpu_only) {
        if (w.slab_dev) |ptr| {
            cuda.freeOn(w.device_id, @ptrCast(ptr));
        }
    }
    w.* = .{};
}

test "expectedVisionTensorCount and estimateVisionSlabBytes on synthetic 27-layer ViT" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 333), expectedVisionTensorCount(27));

    var st = safetensors.SafetensorsDir{
        .allocator = alloc,
        .dir_path = try alloc.dupe(u8, "."),
        .config = .{},
        .shards = std.ArrayList(safetensors.ShardMap).init(alloc),
        .tensors = std.StringHashMap(safetensors.StTensor).init(alloc),
        .arena = std.heap.ArenaAllocator.init(alloc),
    };
    defer safetensors.close(&st);

    const aa = st.arena.allocator();
    try st.tensors.put(try aa.dupe(u8, "model.visual.patch_embed.proj.weight"), .{
        .shard_idx = 0,
        .dtype = .bf16,
        .n_dims = 5,
        .shape = .{ 1152, 3, 2, 16, 16 },
        .data_start = 0,
        .data_end = 1152 * 1536 * 2,
    });
    try st.tensors.put(try aa.dupe(u8, "model.visual.patch_embed.proj.bias"), .{
        .shard_idx = 0,
        .dtype = .bf16,
        .n_dims = 1,
        .shape = .{ 1152, 1, 1, 1, 1 },
        .data_start = 0,
        .data_end = 1152 * 2,
    });
    try st.tensors.put(try aa.dupe(u8, "model.visual.pos_embed.weight"), .{
        .shard_idx = 0,
        .dtype = .bf16,
        .n_dims = 2,
        .shape = .{ 2304, 1152, 1, 1, 1 },
        .data_start = 0,
        .data_end = 2304 * 1152 * 2,
    });
    // Non-visual tensor must be ignored
    try st.tensors.put(try aa.dupe(u8, "lm_head.weight"), .{
        .shard_idx = 0,
        .dtype = .bf16,
        .n_dims = 2,
        .shape = .{ 248320, 5120, 1, 1, 1 },
        .data_start = 0,
        .data_end = 248320 * 5120 * 2,
    });

    const vis_cfg = config.VisionConfig{ .present = true, .depth = 27 };
    const est = estimateVisionSlabBytes(&st, vis_cfg);
    try std.testing.expect(est.present);
    try std.testing.expectEqual(@as(usize, 3), est.tensor_count);
    const expected_min = 1152 * 1536 * 2 + 1152 * 4 + 2304 * 1152 * 2;
    try std.testing.expect(est.slab_bytes >= expected_min);
    try std.testing.expect(est.slab_bytes < expected_min + 16384);
}
