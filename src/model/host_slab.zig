const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");

const c_fcntl = @cImport({
    @cInclude("fcntl.h");
});

pub const HostWeightSlab = struct {
    ptr: [*]align(std.heap.page_size_min) u8,
    cap: usize,
    used: usize = 0,
    pinned: bool = false,
};

pub fn allocSlab(bytes: usize, pinned: bool) !HostWeightSlab {
    const cap = std.mem.alignForward(usize, @max(bytes, 4096), std.heap.page_size_min);
    if (!build_options.cpu_only and pinned) {
        const raw = try cuda.hostAlloc(cap);
        return .{
            .ptr = @ptrCast(@alignCast(raw)),
            .cap = cap,
            .used = 0,
            .pinned = true,
        };
    }
    const mapped = try std.posix.mmap(
        null,
        cap,
        std.posix.PROT.READ | std.posix.PROT.WRITE,
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (builtin.os.tag == .linux) {
        std.posix.madvise(mapped.ptr, mapped.len, std.posix.MADV.HUGEPAGE) catch {};
    }
    return .{
        .ptr = mapped.ptr,
        .cap = mapped.len,
        .used = 0,
        .pinned = false,
    };
}

pub fn freeSlab(slab: *HostWeightSlab) void {
    if (slab.cap == 0) return;
    if (!build_options.cpu_only and slab.pinned) {
        cuda.hostFree(@ptrCast(slab.ptr));
    } else {
        std.posix.munmap(slab.ptr[0..slab.cap]);
    }
    slab.cap = 0;
    slab.used = 0;
}

/// Drops clean file-backed OS page cache pages for tensors already baked into anonymous Host RAM,
/// avoiding 2x RAM duplication across multiple resident models!
pub fn dropFilePageCache(fd: std.posix.fd_t, offset: usize, len: usize) void {
    if (builtin.os.tag != .linux or fd < 0 or len == 0) return;
    _ = c_fcntl.posix_fadvise(fd, @intCast(offset), @intCast(len), c_fcntl.POSIX_FADV_DONTNEED);
}

pub fn adviseSlice(slice: []const u8, advice: u32) void {
    if (slice.len == 0) return;
    const pg: usize = std.heap.page_size_min;
    const raw_addr = @intFromPtr(slice.ptr);
    const start = raw_addr & ~(pg - 1);
    const end = std.mem.alignForward(usize, raw_addr + slice.len, pg);
    const ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(start);
    std.posix.madvise(ptr, end - start, advice) catch {};
}

pub fn touchSlice(slice: []const u8) void {
    const pg: usize = 4096;
    var sink: u8 = 0;
    var i: usize = 0;
    while (i < slice.len) : (i += pg) {
        sink ^= slice[i];
    }
    if (slice.len > 0) sink ^= slice[slice.len - 1];
    std.mem.doNotOptimizeAway(sink);
}

pub const StageHostBaker = struct {
    buf: [*]u8,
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

pub fn alignOff(b: *StageHostBaker, alignment: usize) !usize {
    const a = std.mem.alignForward(usize, b.off.*, alignment);
    if (a > b.cap) return error.WeightSlabOverflow;
    b.off.* = a;
    return a;
}

pub fn pushBytes(b: *StageHostBaker, bytes: []const u8) !*anyopaque {
    const a = std.mem.alignForward(usize, b.off.*, 256);
    if (a + bytes.len > b.cap) return error.WeightSlabOverflow;
    @memcpy(b.buf[a .. a + bytes.len], bytes);
    b.off.* = a + bytes.len;
    return @ptrCast(b.buf + a);
}

pub fn pushBytesTight(b: *StageHostBaker, bytes: []const u8) !*anyopaque {
    const a = b.off.*;
    if (a + bytes.len > b.cap) return error.WeightSlabOverflow;
    @memcpy(b.buf[a .. a + bytes.len], bytes);
    b.off.* = a + bytes.len;
    return @ptrCast(b.buf + a);
}

pub fn pushF32Vec(b: *StageHostBaker, name: []const u8, add_one: bool, neg_exp: bool) ![*]const f32 {
    const vec = try safetensors.readAsF32(b.st_dir, b.alloc, name, add_one, neg_exp);
    defer b.alloc.free(vec);
    const p = try pushBytes(b, std.mem.sliceAsBytes(vec));
    return @ptrCast(@alignCast(p));
}

pub fn pushProj(b: *StageHostBaker, base_name: []const u8) !types.GpuTensor {
    return pushProjOptFp8(b, base_name, false);
}

pub fn pushProjDense(b: *StageHostBaker, base_name: []const u8) !types.GpuTensor {
    return pushProjOptFp8(b, base_name, b.fp8_dense);
}

pub fn pushProjDenseAll(b: *StageHostBaker, base_name: []const u8) !types.GpuTensor {
    return pushProjOptFp8(b, base_name, b.fp8_dense_all);
}

pub fn pushProjOptFp8(b: *StageHostBaker, base_name: []const u8, quant_fp8: bool) !types.GpuTensor {
    var wname: [200]u8 = undefined;
    var sname: [200]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wname, "{s}.weight", .{base_name});
    const sn = try std.fmt.bufPrint(&sname, "{s}.weight_scale_inv", .{base_name});
    const wt = safetensors.get(b.st_dir, wn) orelse {
        std.debug.print("Missing tensor: {s}\n", .{wn});
        return error.MissingTensor;
    };
    if (wt.dtype == .f8_e4m3) {
        const wp = try pushBytes(b, safetensors.getBytes(b.st_dir, wt));
        const sp = try pushF32Vec(b, sn, false, false);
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
            const q = try safetensors.quantizeBf16ToFp8B128(b.alloc, safetensors.getBytes(b.st_dir, wt), n_rows, n_cols);
            defer b.alloc.free(q.fp8);
            defer b.alloc.free(q.scales);
            const wp = try pushBytes(b, q.fp8);
            const sp = try pushBytes(b, std.mem.sliceAsBytes(q.scales));
            return .{
                .ptr = wp,
                .scales_ptr = @ptrCast(@alignCast(sp)),
                .qtype = cuda.c.ORLM_TYPE_FP8_B128,
                .n_rows = @intCast(n_rows),
                .n_cols = @intCast(n_cols),
            };
        }
        const wp = try pushBytes(b, safetensors.getBytes(b.st_dir, wt));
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

pub fn pushHyperConn(b: *StageHostBaker, base_name: []const u8, has_inject: bool) !types.HyperConnWeights {
    var nb: [200]u8 = undefined;
    var hc = types.HyperConnWeights{
        .hc_norm = try pushF32Vec(b, try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base_name}), true, false),
        .down = try pushProjDenseAll(b, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base_name})),
        .up = try pushProjDenseAll(b, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base_name})),
        .inject = null,
    };
    if (has_inject) {
        hc.inject = try pushProj(b, try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base_name}));
    }
    return hc;
}

pub fn pushQsa(b: *StageHostBaker, attn_prefix: []const u8, qsa_idx: usize) !types.QsaWeights {
    var nb: [200]u8 = undefined;
    return types.QsaWeights{
        .present = true,
        .qsa_idx = qsa_idx,
        .index_qk_proj = try pushProjDenseAll(b, try std.fmt.bufPrint(&nb, "{s}.indexer.index_qk_proj", .{attn_prefix})),
        .q_layernorm = try pushF32Vec(b, try std.fmt.bufPrint(&nb, "{s}.indexer.q_layernorm.weight", .{attn_prefix}), true, false),
        .k_layernorm = try pushF32Vec(b, try std.fmt.bufPrint(&nb, "{s}.indexer.k_layernorm.weight", .{attn_prefix}), true, false),
    };
}

pub fn pushStackedMoeProj(
    b: *StageHostBaker,
    mlp_prefix: []const u8,
    proj_name: []const u8,
    n_experts: usize,
    n_rows: usize,
    n_cols: usize,
) !StackedMoeProj {
    const w_per = n_rows * n_cols;
    const s_per = (n_rows / 128) * (n_cols / 128);
    const w_off0 = try alignOff(b, 256);
    const w_ptr: [*]const u8 = @ptrCast(b.buf + w_off0);

    const all_scales = try b.alloc.alloc(f32, n_experts * s_per);
    defer b.alloc.free(all_scales);

    var nb: [220]u8 = undefined;
    for (0..n_experts) |e| {
        const wn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight", .{ mlp_prefix, e, proj_name });
        const wt = safetensors.get(b.st_dir, wn) orelse {
            std.debug.print("Missing MoE weight: {s}\n", .{wn});
            return error.MissingTensor;
        };
        if (wt.dtype != .f8_e4m3 or safetensors.nBytes(wt) != w_per) return error.UnexpectedExpertShape;
        _ = try pushBytesTight(b, safetensors.getBytes(b.st_dir, wt));

        const sn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight_scale_inv", .{ mlp_prefix, e, proj_name });
        const sc = try safetensors.readAsF32(b.st_dir, b.alloc, sn, false, false);
        defer b.alloc.free(sc);
        if (sc.len != s_per) return error.UnexpectedExpertShape;
        @memcpy(all_scales[e * s_per .. (e + 1) * s_per], sc);
    }
    const sp = try pushBytes(b, std.mem.sliceAsBytes(all_scales));
    return .{ .w = w_ptr, .s = @ptrCast(@alignCast(sp)) };
}

pub fn pushMoe(b: *StageHostBaker, mlp_prefix: []const u8, cfg: gguf.ModelConfig) !types.MoeWeights {
    const n_exp: usize = cfg.num_experts;
    const n_inter: usize = cfg.moe_intermediate_size;
    const n_embd: usize = cfg.embedding_length;
    var nb: [200]u8 = undefined;

    const gate_s = try pushStackedMoeProj(b, mlp_prefix, "gate_proj", n_exp, n_inter, n_embd);
    const up_s = try pushStackedMoeProj(b, mlp_prefix, "up_proj", n_exp, n_inter, n_embd);
    const down_s = try pushStackedMoeProj(b, mlp_prefix, "down_proj", n_exp, n_embd, n_inter);

    return types.MoeWeights{
        .present = true,
        .router_gate = try pushProj(b, try std.fmt.bufPrint(&nb, "{s}.gate", .{mlp_prefix})),
        .w_gate_all = gate_s.w,
        .s_gate_all = gate_s.s,
        .w_up_all = up_s.w,
        .s_up_all = up_s.s,
        .w_down_all = down_s.w,
        .s_down_all = down_s.s,
        .shared_gate = try pushProjDense(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert.gate_proj", .{mlp_prefix})),
        .shared_up = try pushProjDense(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert.up_proj", .{mlp_prefix})),
        .shared_down = try pushProjDense(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert.down_proj", .{mlp_prefix})),
        .shared_expert_gate = try pushProj(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert_gate", .{mlp_prefix})),
    };
}

pub fn pushProjMtp(b: *StageHostBaker, base_name: []const u8) !types.GpuTensor {
    if (b.mtp_draft_quant == .bf16) return pushProj(b, base_name);
    if (b.mtp_draft_quant == .fp8) return pushProjOptFp8(b, base_name, true);

    var wname: [200]u8 = undefined;
    var sname: [200]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wname, "{s}.weight", .{base_name});
    const sn = try std.fmt.bufPrint(&sname, "{s}.weight_scale_inv", .{base_name});
    const wt = safetensors.get(b.st_dir, wn) orelse {
        std.debug.print("Missing tensor: {s}\n", .{wn});
        return error.MissingTensor;
    };
    const n_rows = wt.shape[0];
    const n_cols = wt.shape[1];
    if ((n_cols & 31) != 0) return pushProjOptFp8(b, base_name, true);
    const q4 = if (wt.dtype == .bf16)
        try safetensors.quantizeBf16ToInt4G32(b.alloc, safetensors.getBytes(b.st_dir, wt), n_rows, n_cols)
    else if (wt.dtype == .f8_e4m3) blk: {
        const sc = try safetensors.readAsF32(b.st_dir, b.alloc, sn, false, false);
        defer b.alloc.free(sc);
        break :blk try safetensors.quantizeFp8B128ToInt4G32(b.alloc, safetensors.getBytes(b.st_dir, wt), sc, n_rows, n_cols);
    } else return pushProj(b, base_name);
    defer b.alloc.free(q4.q4);
    defer b.alloc.free(q4.scales_f16);
    const wp = try pushBytes(b, q4.q4);
    const sp = try pushBytes(b, std.mem.sliceAsBytes(q4.scales_f16));
    return .{
        .ptr = wp,
        .scales_ptr = @ptrCast(@alignCast(sp)),
        .qtype = cuda.c.ORLM_TYPE_INT4_G32,
        .n_rows = @intCast(n_rows),
        .n_cols = @intCast(n_cols),
    };
}

pub fn pushHyperConnMtp(b: *StageHostBaker, base_name: []const u8, has_inject: bool) !types.HyperConnWeights {
    const q_fp8 = (b.mtp_draft_quant != .bf16);
    var nb: [200]u8 = undefined;
    var hc = types.HyperConnWeights{
        .hc_norm = try pushF32Vec(b, try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base_name}), true, false),
        .down = try pushProjOptFp8(b, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base_name}), q_fp8),
        .up = try pushProjOptFp8(b, try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base_name}), q_fp8),
        .inject = null,
    };
    if (has_inject) {
        hc.inject = try pushProj(b, try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base_name}));
    }
    return hc;
}

pub fn pushQsaMtp(b: *StageHostBaker, attn_prefix: []const u8, qsa_idx: usize) !types.QsaWeights {
    var nb: [200]u8 = undefined;
    return types.QsaWeights{
        .present = true,
        .qsa_idx = qsa_idx,
        .index_qk_proj = try pushProjMtp(b, try std.fmt.bufPrint(&nb, "{s}.indexer.index_qk_proj", .{attn_prefix})),
        .q_layernorm = try pushF32Vec(b, try std.fmt.bufPrint(&nb, "{s}.indexer.q_layernorm.weight", .{attn_prefix}), true, false),
        .k_layernorm = try pushF32Vec(b, try std.fmt.bufPrint(&nb, "{s}.indexer.k_layernorm.weight", .{attn_prefix}), true, false),
    };
}

pub fn pushMoeMtp(b: *StageHostBaker, mlp_prefix: []const u8, cfg: gguf.ModelConfig) !types.MoeWeights {
    const n_exp: usize = cfg.num_experts;
    const n_inter: usize = cfg.moe_intermediate_size;
    const n_embd: usize = cfg.embedding_length;
    var nb: [200]u8 = undefined;

    const gate_s = try pushStackedMoeProj(b, mlp_prefix, "gate_proj", n_exp, n_inter, n_embd);
    const up_s = try pushStackedMoeProj(b, mlp_prefix, "up_proj", n_exp, n_inter, n_embd);
    const down_s = try pushStackedMoeProj(b, mlp_prefix, "down_proj", n_exp, n_embd, n_inter);

    return types.MoeWeights{
        .present = true,
        .router_gate = try pushProj(b, try std.fmt.bufPrint(&nb, "{s}.gate", .{mlp_prefix})),
        .w_gate_all = gate_s.w,
        .s_gate_all = gate_s.s,
        .w_up_all = up_s.w,
        .s_up_all = up_s.s,
        .w_down_all = down_s.w,
        .s_down_all = down_s.s,
        .shared_gate = try pushProjMtp(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert.gate_proj", .{mlp_prefix})),
        .shared_up = try pushProjMtp(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert.up_proj", .{mlp_prefix})),
        .shared_down = try pushProjMtp(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert.down_proj", .{mlp_prefix})),
        .shared_expert_gate = try pushProj(b, try std.fmt.bufPrint(&nb, "{s}.shared_expert_gate", .{mlp_prefix})),
    };
}
