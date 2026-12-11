const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");

pub const StageUploader = struct {
    ctx: *cuda.CudaCtx,
    dev: [*]u8,
    off: *usize,
    cap: usize,
    alloc: std.mem.Allocator,
    st_dir: *const safetensors.SafetensorsDir,
    fp8_dense: bool = false,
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
        .down = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base_name})),
        .up = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base_name})),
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
        .index_qk_proj = try pushProj(u, try std.fmt.bufPrint(&nb, "{s}.indexer.index_qk_proj", .{attn_prefix})),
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
