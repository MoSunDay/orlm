const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const tp_plan = @import("tp_plan.zig");

pub const StageUploader = struct {
    ctx: *cuda.CudaCtx,
    dev: [*]u8,
    off: *usize,
    cap: usize,
    alloc: std.mem.Allocator,
    st_dir: *const safetensors.SafetensorsDir,
    fp8_dense: bool = false,
    fp8_dense_all: bool = false,
    mtp_draft_quant: types.MtpDraftQuant = .bf16,
};

pub const StackedMoeProj = struct {
    w: [*]const u8,
    s: [*]const f32,
};

pub fn alignOff(u: *StageUploader, alignment: usize) !usize {
    const a = std.mem.alignForward(usize, u.off.*, alignment);
    if (a > u.cap) return error.WeightSlabOverflow;
    u.off.* = a;
    return a;
}

pub fn pushBytes(u: *StageUploader, bytes: []const u8) !*anyopaque {
    const a = std.mem.alignForward(usize, u.off.*, 256);
    if (a + bytes.len > u.cap) return error.WeightSlabOverflow;
    try cuda.h2d(u.ctx, @ptrCast(u.dev + a), @ptrCast(bytes.ptr), bytes.len);
    u.off.* = a + bytes.len;
    return @ptrCast(u.dev + a);
}

pub fn pushBytesTight(u: *StageUploader, bytes: []const u8) !*anyopaque {
    const a = u.off.*;
    if (a + bytes.len > u.cap) return error.WeightSlabOverflow;
    try cuda.h2d(u.ctx, @ptrCast(u.dev + a), @ptrCast(bytes.ptr), bytes.len);
    u.off.* = a + bytes.len;
    return @ptrCast(u.dev + a);
}

pub fn pushF32Vec(u: *StageUploader, name: []const u8, add_one: bool, neg_exp: bool) ![*]const f32 {
    const vec = try safetensors.readAsF32(u.st_dir, u.alloc, name, add_one, neg_exp);
    defer u.alloc.free(vec);
    const p = try pushBytes(u, std.mem.sliceAsBytes(vec));
    return @ptrCast(@alignCast(p));
}

pub fn pushProj(u: *StageUploader, base_name: []const u8) !types.GpuTensor {
    return pushProjOptFp8(u, base_name, false);
}

pub fn pushProjDense(u: *StageUploader, base_name: []const u8) !types.GpuTensor {
    return pushProjOptFp8(u, base_name, u.fp8_dense);
}

pub fn pushProjDenseAll(u: *StageUploader, base_name: []const u8) !types.GpuTensor {
    return pushProjOptFp8(u, base_name, u.fp8_dense_all);
}

pub fn pushProjOptFp8(u: *StageUploader, base_name: []const u8, quant_fp8: bool) !types.GpuTensor {
    var wname: [200]u8 = undefined;
    var sname: [200]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wname, "{s}.weight", .{base_name});
    const sn = try std.fmt.bufPrint(&sname, "{s}.weight_scale_inv", .{base_name});
    const wt = safetensors.get(u.st_dir, wn) orelse {
        std.debug.print("Missing tensor: {s}\n", .{wn});
        return error.MissingTensor;
    };
    if (wt.dtype == .f8_e4m3) {
        const wp = try pushBytes(u, safetensors.getBytes(u.st_dir, wt));
        const sp = try pushF32Vec(u, sn, false, false);
        return .{
            .ptr = wp,
            .scales_ptr = sp,
            .qtype = cuda.c.ORLM_TYPE_FP8_B128,
            .n_rows = @intCast(wt.shape[0]),
            .n_cols = @intCast(wt.shape[1]),
        };
    } else if (wt.dtype == .bf16) {
        const n_rows = wt.shape[0];
        const n_cols = wt.shape[1];
        if (quant_fp8 and (n_rows % 128) == 0 and (n_cols % 128) == 0) {
            const q = try safetensors.quantizeBf16ToFp8B128(u.alloc, safetensors.getBytes(u.st_dir, wt), n_rows, n_cols);
            defer u.alloc.free(q.fp8);
            defer u.alloc.free(q.scales);
            const wp = try pushBytes(u, q.fp8);
            const sp = try pushBytes(u, std.mem.sliceAsBytes(q.scales));
            return .{
                .ptr = wp,
                .scales_ptr = @ptrCast(@alignCast(sp)),
                .qtype = cuda.c.ORLM_TYPE_FP8_B128,
                .n_rows = @intCast(n_rows),
                .n_cols = @intCast(n_cols),
            };
        }
        const wp = try pushBytes(u, safetensors.getBytes(u.st_dir, wt));
        return .{
            .ptr = wp,
            .scales_ptr = null,
            .qtype = cuda.c.ORLM_TYPE_BF16,
            .n_rows = @intCast(n_rows),
            .n_cols = @intCast(n_cols),
        };
    }
    return error.UnsupportedDtype;
}

pub fn pushHyperConn(u: *StageUploader, base_name: []const u8, has_inject: bool) !types.HyperConnWeights {
    var nb: [200]u8 = undefined;
    var hc = types.HyperConnWeights{
        .hc_norm = try pushF32Vec(u, try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base_name}), true, false),
        .down = try pushProjDenseAll(u, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base_name})),
        .up = try pushProjDenseAll(u, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base_name})),
        .inject = null,
    };
    if (has_inject) {
        hc.inject = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base_name}));
    }
    return hc;
}

pub fn pushQsa(u: *StageUploader, attn_prefix: []const u8, qsa_idx: usize) !types.QsaWeights {
    var nb: [200]u8 = undefined;
    return types.QsaWeights{
        .present = true,
        .qsa_idx = qsa_idx,
        .index_qk_proj = try pushProjDenseAll(u, try std.fmt.bufPrint(&nb, "{s}.indexer.index_qk_proj", .{attn_prefix})),
        .q_layernorm = try pushF32Vec(u, try std.fmt.bufPrint(&nb, "{s}.indexer.q_layernorm.weight", .{attn_prefix}), true, false),
        .k_layernorm = try pushF32Vec(u, try std.fmt.bufPrint(&nb, "{s}.indexer.k_layernorm.weight", .{attn_prefix}), true, false),
    };
}

pub fn pushStackedMoeProj(
    u: *StageUploader,
    mlp_prefix: []const u8,
    proj_name: []const u8,
    n_experts: usize,
    n_rows: usize,
    n_cols: usize,
) !StackedMoeProj {
    const w_per = n_rows * n_cols;
    const s_per = (n_rows / 128) * (n_cols / 128);
    const w_off0 = try alignOff(u, 256);
    const w_ptr: [*]const u8 = @ptrCast(u.dev + w_off0);

    const all_scales = try u.alloc.alloc(f32, n_experts * s_per);
    defer u.alloc.free(all_scales);

    var nb: [220]u8 = undefined;
    for (0..n_experts) |e| {
        const wn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight", .{ mlp_prefix, e, proj_name });
        const wt = safetensors.get(u.st_dir, wn) orelse {
            std.debug.print("Missing MoE weight: {s}\n", .{wn});
            return error.MissingTensor;
        };
        if (wt.dtype != .f8_e4m3 or safetensors.nBytes(wt) != w_per) return error.UnexpectedExpertShape;
        _ = try pushBytesTight(u, safetensors.getBytes(u.st_dir, wt));

        const sn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight_scale_inv", .{ mlp_prefix, e, proj_name });
        const sc = try safetensors.readAsF32(u.st_dir, u.alloc, sn, false, false);
        defer u.alloc.free(sc);
        if (sc.len != s_per) return error.UnexpectedExpertShape;
        @memcpy(all_scales[e * s_per .. (e + 1) * s_per], sc);
    }
    const sp = try pushBytes(u, std.mem.sliceAsBytes(all_scales));
    return .{ .w = w_ptr, .s = @ptrCast(@alignCast(sp)) };
}

pub fn pushMoe(u: *StageUploader, mlp_prefix: []const u8, cfg: gguf.ModelConfig) !types.MoeWeights {
    const n_exp: usize = cfg.num_experts;
    const n_inter: usize = cfg.moe_intermediate_size;
    const n_embd: usize = cfg.embedding_length;
    var nb: [200]u8 = undefined;

    const gate_s = try pushStackedMoeProj(u, mlp_prefix, "gate_proj", n_exp, n_inter, n_embd);
    const up_s = try pushStackedMoeProj(u, mlp_prefix, "up_proj", n_exp, n_inter, n_embd);
    const down_s = try pushStackedMoeProj(u, mlp_prefix, "down_proj", n_exp, n_embd, n_inter);

    return types.MoeWeights{
        .present = true,
        .router_gate = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.gate", .{mlp_prefix})),
        .w_gate_all = gate_s.w,
        .s_gate_all = gate_s.s,
        .w_up_all = up_s.w,
        .s_up_all = up_s.s,
        .w_down_all = down_s.w,
        .s_down_all = down_s.s,
        .shared_gate = try pushProjDense(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.gate_proj", .{mlp_prefix})),
        .shared_up = try pushProjDense(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.up_proj", .{mlp_prefix})),
        .shared_down = try pushProjDense(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.down_proj", .{mlp_prefix})),
        .shared_expert_gate = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert_gate", .{mlp_prefix})),
    };
}

pub fn pushProjMtp(u: *StageUploader, base_name: []const u8) !types.GpuTensor {
    if (u.mtp_draft_quant == .bf16) return pushProj(u, base_name);
    if (u.mtp_draft_quant == .fp8) return pushProjOptFp8(u, base_name, true);

    var wname: [200]u8 = undefined;
    var sname: [200]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wname, "{s}.weight", .{base_name});
    const sn = try std.fmt.bufPrint(&sname, "{s}.weight_scale_inv", .{base_name});
    const wt = safetensors.get(u.st_dir, wn) orelse {
        std.debug.print("Missing tensor: {s}\n", .{wn});
        return error.MissingTensor;
    };
    const n_rows = wt.shape[0];
    const n_cols = wt.shape[1];
    if ((n_cols & 31) != 0) return pushProjOptFp8(u, base_name, true);
    const q4 = if (wt.dtype == .bf16)
        try safetensors.quantizeBf16ToInt4G32(u.alloc, safetensors.getBytes(u.st_dir, wt), n_rows, n_cols)
    else if (wt.dtype == .f8_e4m3) blk: {
        const sc = try safetensors.readAsF32(u.st_dir, u.alloc, sn, false, false);
        defer u.alloc.free(sc);
        break :blk try safetensors.quantizeFp8B128ToInt4G32(u.alloc, safetensors.getBytes(u.st_dir, wt), sc, n_rows, n_cols);
    } else return pushProj(u, base_name);
    defer u.alloc.free(q4.q4);
    defer u.alloc.free(q4.scales_f16);
    const wp = try pushBytes(u, q4.q4);
    const sp = try pushBytes(u, std.mem.sliceAsBytes(q4.scales_f16));
    return .{
        .ptr = wp,
        .scales_ptr = @ptrCast(@alignCast(sp)),
        .qtype = cuda.c.ORLM_TYPE_INT4_G32,
        .n_rows = @intCast(n_rows),
        .n_cols = @intCast(n_cols),
    };
}

pub fn pushHyperConnMtp(u: *StageUploader, base_name: []const u8, has_inject: bool) !types.HyperConnWeights {
    const q_fp8 = (u.mtp_draft_quant != .bf16);
    var nb: [200]u8 = undefined;
    var hc = types.HyperConnWeights{
        .hc_norm = try pushF32Vec(u, try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base_name}), true, false),
        .down = try pushProjOptFp8(u, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base_name}), q_fp8),
        .up = try pushProjOptFp8(u, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base_name}), q_fp8),
        .inject = null,
    };
    if (has_inject) {
        hc.inject = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base_name}));
    }
    return hc;
}

pub fn pushQsaMtp(u: *StageUploader, attn_prefix: []const u8, qsa_idx: usize) !types.QsaWeights {
    var nb: [200]u8 = undefined;
    return types.QsaWeights{
        .present = true,
        .qsa_idx = qsa_idx,
        .index_qk_proj = try pushProjMtp(u, try std.fmt.bufPrint(&nb, "{s}.indexer.index_qk_proj", .{attn_prefix})),
        .q_layernorm = try pushF32Vec(u, try std.fmt.bufPrint(&nb, "{s}.indexer.q_layernorm.weight", .{attn_prefix}), true, false),
        .k_layernorm = try pushF32Vec(u, try std.fmt.bufPrint(&nb, "{s}.indexer.k_layernorm.weight", .{attn_prefix}), true, false),
    };
}

pub fn pushMoeMtp(u: *StageUploader, mlp_prefix: []const u8, cfg: gguf.ModelConfig) !types.MoeWeights {
    const n_exp: usize = cfg.num_experts;
    const n_inter: usize = cfg.moe_intermediate_size;
    const n_embd: usize = cfg.embedding_length;
    var nb: [200]u8 = undefined;

    const gate_s = try pushStackedMoeProj(u, mlp_prefix, "gate_proj", n_exp, n_inter, n_embd);
    const up_s = try pushStackedMoeProj(u, mlp_prefix, "up_proj", n_exp, n_inter, n_embd);
    const down_s = try pushStackedMoeProj(u, mlp_prefix, "down_proj", n_exp, n_embd, n_inter);

    return types.MoeWeights{
        .present = true,
        .router_gate = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.gate", .{mlp_prefix})),
        .w_gate_all = gate_s.w,
        .s_gate_all = gate_s.s,
        .w_up_all = up_s.w,
        .s_up_all = up_s.s,
        .w_down_all = down_s.w,
        .s_down_all = down_s.s,
        .shared_gate = try pushProjMtp(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.gate_proj", .{mlp_prefix})),
        .shared_up = try pushProjMtp(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.up_proj", .{mlp_prefix})),
        .shared_down = try pushProjMtp(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.down_proj", .{mlp_prefix})),
        .shared_expert_gate = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert_gate", .{mlp_prefix})),
    };
}

pub fn pushF32VecSliced(
    u: *StageUploader,
    name: []const u8,
    add_one: bool,
    neg_exp: bool,
    spec: tp_plan.TensorSliceSpec,
) ![*]const f32 {
    const vec = try safetensors.readAsF32(u.st_dir, u.alloc, name, add_one, neg_exp);
    defer u.alloc.free(vec);
    const sliced = try tp_plan.sliceF32Vec(u.alloc, vec, spec);
    defer u.alloc.free(sliced);
    const p = try pushBytes(u, std.mem.sliceAsBytes(sliced));
    return @ptrCast(@alignCast(p));
}

pub fn pushProjSliced(
    u: *StageUploader,
    base_name: []const u8,
    spec: tp_plan.TensorSliceSpec,
    quant_fp8: bool,
    quant_int4: bool,
) !types.GpuTensor {
    if (spec.world_size <= 1 or spec.kind == .replicate) {
        if (!quant_int4) return pushProjOptFp8(u, base_name, quant_fp8);
    }
    var wname: [200]u8 = undefined;
    var sname: [200]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wname, "{s}.weight", .{base_name});
    const sn = try std.fmt.bufPrint(&sname, "{s}.weight_scale_inv", .{base_name});
    const wt = safetensors.get(u.st_dir, wn) orelse {
        std.debug.print("Missing tensor: {s}\n", .{wn});
        return error.MissingTensor;
    };
    const full_rows = wt.shape[0];
    const full_cols = wt.shape[1];
    const info = try tp_plan.computeLocalShape(full_rows, full_cols, spec);

    if (wt.dtype == .f8_e4m3) {
        const sw = try tp_plan.sliceMatrixBytes(u.alloc, safetensors.getBytes(u.st_dir, wt), full_rows, full_cols, 1, spec);
        defer u.alloc.free(sw);
        const raw_sc = try safetensors.readAsF32(u.st_dir, u.alloc, sn, false, false);
        defer u.alloc.free(raw_sc);
        const sc = try tp_plan.sliceFp8Scales(u.alloc, raw_sc, full_rows, full_cols, spec);
        defer u.alloc.free(sc);
        if (quant_int4 and (info.local_cols & 31) == 0) {
            const q4 = try safetensors.quantizeFp8B128ToInt4G32(u.alloc, sw, sc, info.local_rows, info.local_cols);
            defer u.alloc.free(q4.q4);
            defer u.alloc.free(q4.scales_f16);
            const wp = try pushBytes(u, q4.q4);
            const sp = try pushBytes(u, std.mem.sliceAsBytes(q4.scales_f16));
            return .{ .ptr = wp, .scales_ptr = @ptrCast(@alignCast(sp)), .qtype = cuda.c.ORLM_TYPE_INT4_G32, .n_rows = @intCast(info.local_rows), .n_cols = @intCast(info.local_cols) };
        }
        const wp = try pushBytes(u, sw);
        const sp = try pushBytes(u, std.mem.sliceAsBytes(sc));
        return .{ .ptr = wp, .scales_ptr = @ptrCast(@alignCast(sp)), .qtype = cuda.c.ORLM_TYPE_FP8_B128, .n_rows = @intCast(info.local_rows), .n_cols = @intCast(info.local_cols) };
    } else if (wt.dtype == .bf16) {
        const sw = try tp_plan.sliceMatrixBytes(u.alloc, safetensors.getBytes(u.st_dir, wt), full_rows, full_cols, 2, spec);
        defer u.alloc.free(sw);
        if (quant_int4 and (info.local_cols & 31) == 0) {
            const q4 = try safetensors.quantizeBf16ToInt4G32(u.alloc, sw, info.local_rows, info.local_cols);
            defer u.alloc.free(q4.q4);
            defer u.alloc.free(q4.scales_f16);
            const wp = try pushBytes(u, q4.q4);
            const sp = try pushBytes(u, std.mem.sliceAsBytes(q4.scales_f16));
            return .{ .ptr = wp, .scales_ptr = @ptrCast(@alignCast(sp)), .qtype = cuda.c.ORLM_TYPE_INT4_G32, .n_rows = @intCast(info.local_rows), .n_cols = @intCast(info.local_cols) };
        }
        if (quant_fp8 and (info.local_rows % 128) == 0 and (info.local_cols % 128) == 0) {
            const q = try safetensors.quantizeBf16ToFp8B128(u.alloc, sw, info.local_rows, info.local_cols);
            defer u.alloc.free(q.fp8);
            defer u.alloc.free(q.scales);
            const wp = try pushBytes(u, q.fp8);
            const sp = try pushBytes(u, std.mem.sliceAsBytes(q.scales));
            return .{ .ptr = wp, .scales_ptr = @ptrCast(@alignCast(sp)), .qtype = cuda.c.ORLM_TYPE_FP8_B128, .n_rows = @intCast(info.local_rows), .n_cols = @intCast(info.local_cols) };
        }
        const wp = try pushBytes(u, sw);
        return .{ .ptr = wp, .scales_ptr = null, .qtype = cuda.c.ORLM_TYPE_BF16, .n_rows = @intCast(info.local_rows), .n_cols = @intCast(info.local_cols) };
    }
    return error.UnsupportedDtype;
}

pub fn pushProjDenseSliced(u: *StageUploader, base_name: []const u8, spec: tp_plan.TensorSliceSpec) !types.GpuTensor {
    return pushProjSliced(u, base_name, spec, u.fp8_dense, false);
}

pub fn pushProjDenseAllSliced(u: *StageUploader, base_name: []const u8, spec: tp_plan.TensorSliceSpec) !types.GpuTensor {
    return pushProjSliced(u, base_name, spec, u.fp8_dense_all, false);
}

pub fn pushProjMtpSliced(u: *StageUploader, base_name: []const u8, spec: tp_plan.TensorSliceSpec) !types.GpuTensor {
    return switch (u.mtp_draft_quant) {
        .bf16 => pushProjSliced(u, base_name, spec, false, false),
        .fp8 => pushProjSliced(u, base_name, spec, true, false),
        .int4 => pushProjSliced(u, base_name, spec, true, true),
    };
}

pub fn pushStackedMoeProjSliced(
    u: *StageUploader,
    mlp_prefix: []const u8,
    proj_name: []const u8,
    n_experts: usize,
    full_rows: usize,
    full_cols: usize,
    spec: tp_plan.TensorSliceSpec,
) !StackedMoeProj {
    const info = try tp_plan.computeLocalShape(full_rows, full_cols, spec);
    if ((info.local_rows % 128) != 0 or (info.local_cols % 128) != 0) return error.TpScaleNotBlock128Aligned;
    const full_w_per = full_rows * full_cols;
    const local_w_per = info.local_rows * info.local_cols;
    const s_per = (info.local_rows / 128) * (info.local_cols / 128);

    const w_off0 = try alignOff(u, 256);
    const w_ptr: [*]const u8 = @ptrCast(u.dev + w_off0);

    const tmp_w = try u.alloc.alloc(u8, local_w_per);
    defer u.alloc.free(tmp_w);
    const all_scales = try u.alloc.alloc(f32, n_experts * s_per);
    defer u.alloc.free(all_scales);

    var nb: [220]u8 = undefined;
    for (0..n_experts) |e| {
        const wn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight", .{ mlp_prefix, e, proj_name });
        const wt = safetensors.get(u.st_dir, wn) orelse {
            std.debug.print("Missing MoE weight: {s}\n", .{wn});
            return error.MissingTensor;
        };
        if (wt.dtype != .f8_e4m3 or safetensors.nBytes(wt) != full_w_per) return error.UnexpectedExpertShape;
        _ = try tp_plan.sliceMatrixBytesInto(tmp_w, safetensors.getBytes(u.st_dir, wt), full_rows, full_cols, 1, spec);
        _ = try pushBytesTight(u, tmp_w);

        const sn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight_scale_inv", .{ mlp_prefix, e, proj_name });
        const sc = try safetensors.readAsF32(u.st_dir, u.alloc, sn, false, false);
        defer u.alloc.free(sc);
        _ = try tp_plan.sliceFp8ScalesInto(all_scales[e * s_per .. (e + 1) * s_per], sc, full_rows, full_cols, spec);
    }
    const sp = try pushBytes(u, std.mem.sliceAsBytes(all_scales));
    return .{ .w = w_ptr, .s = @ptrCast(@alignCast(sp)) };
}

pub fn pushMoeSliced(
    u: *StageUploader,
    mlp_prefix: []const u8,
    cfg: gguf.ModelConfig,
    rs: tp_plan.TpRankSpec,
    is_mtp: bool,
) !types.MoeWeights {
    const n_exp: usize = cfg.num_experts;
    const n_inter: usize = cfg.moe_intermediate_size;
    const n_embd: usize = cfg.embedding_length;
    var nb: [200]u8 = undefined;

    const row_sp = tp_plan.specRow(rs);
    const col_sp = tp_plan.specCol(rs);
    const gate_s = try pushStackedMoeProjSliced(u, mlp_prefix, "gate_proj", n_exp, n_inter, n_embd, row_sp);
    const up_s = try pushStackedMoeProjSliced(u, mlp_prefix, "up_proj", n_exp, n_inter, n_embd, row_sp);
    const down_s = try pushStackedMoeProjSliced(u, mlp_prefix, "down_proj", n_exp, n_embd, n_inter, col_sp);

    return types.MoeWeights{
        .present = true,
        .router_gate = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.gate", .{mlp_prefix})),
        .w_gate_all = gate_s.w,
        .s_gate_all = gate_s.s,
        .w_up_all = up_s.w,
        .s_up_all = up_s.s,
        .w_down_all = down_s.w,
        .s_down_all = down_s.s,
        .shared_gate = if (is_mtp) try pushProjMtpSliced(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.gate_proj", .{mlp_prefix}), row_sp) else try pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.gate_proj", .{mlp_prefix}), row_sp),
        .shared_up = if (is_mtp) try pushProjMtpSliced(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.up_proj", .{mlp_prefix}), row_sp) else try pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.up_proj", .{mlp_prefix}), row_sp),
        .shared_down = if (is_mtp) try pushProjMtpSliced(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.down_proj", .{mlp_prefix}), col_sp) else try pushProjDenseSliced(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert.down_proj", .{mlp_prefix}), col_sp),
        .shared_expert_gate = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.shared_expert_gate", .{mlp_prefix})),
    };
}
