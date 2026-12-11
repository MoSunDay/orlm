const std = @import("std");
const types = @import("types.zig");

pub fn relocateAddr(addr: usize, host_base: usize, slab_used: usize, dev_base: usize) usize {
    std.debug.assert(addr >= host_base and addr < host_base + slab_used);
    return dev_base + (addr - host_base);
}

pub fn relocateOpaque(p: *anyopaque, host_base: usize, slab_used: usize, dev_base: usize) *anyopaque {
    return @ptrFromInt(relocateAddr(@intFromPtr(p), host_base, slab_used, dev_base));
}

pub fn relocateConstOpaque(p: *const anyopaque, host_base: usize, slab_used: usize, dev_base: usize) *const anyopaque {
    return @ptrFromInt(relocateAddr(@intFromPtr(p), host_base, slab_used, dev_base));
}

pub fn relocateF32(p: [*]const f32, host_base: usize, slab_used: usize, dev_base: usize) [*]const f32 {
    return @ptrFromInt(relocateAddr(@intFromPtr(p), host_base, slab_used, dev_base));
}

pub fn relocateU8(p: [*]const u8, host_base: usize, slab_used: usize, dev_base: usize) [*]const u8 {
    return @ptrFromInt(relocateAddr(@intFromPtr(p), host_base, slab_used, dev_base));
}

pub fn relocateTensor(t: types.GpuTensor, host_base: usize, slab_used: usize, dev_base: usize) types.GpuTensor {
    return .{
        .ptr = relocateOpaque(t.ptr, host_base, slab_used, dev_base),
        .scales_ptr = if (t.scales_ptr) |sp| relocateF32(sp, host_base, slab_used, dev_base) else null,
        .qtype = t.qtype,
        .n_rows = t.n_rows,
        .n_cols = t.n_cols,
    };
}

pub fn relocateInt4Head(h: types.Int4G32Head, host_base: usize, slab_used: usize, dev_base: usize) types.Int4G32Head {
    return .{
        .w = relocateU8(h.w, host_base, slab_used, dev_base),
        .s = relocateConstOpaque(h.s, host_base, slab_used, dev_base),
        .n_rows = h.n_rows,
        .n_cols = h.n_cols,
    };
}

pub fn relocateHyperConn(hc: types.HyperConnWeights, host_base: usize, slab_used: usize, dev_base: usize) types.HyperConnWeights {
    return .{
        .hc_norm = relocateF32(hc.hc_norm, host_base, slab_used, dev_base),
        .down = relocateTensor(hc.down, host_base, slab_used, dev_base),
        .up = relocateTensor(hc.up, host_base, slab_used, dev_base),
        .inject = if (hc.inject) |inj| relocateTensor(inj, host_base, slab_used, dev_base) else null,
    };
}

pub fn relocateQsa(q: types.QsaWeights, host_base: usize, slab_used: usize, dev_base: usize) types.QsaWeights {
    if (!q.present) return q;
    return .{
        .present = true,
        .qsa_idx = q.qsa_idx,
        .index_qk_proj = relocateTensor(q.index_qk_proj, host_base, slab_used, dev_base),
        .q_layernorm = relocateF32(q.q_layernorm, host_base, slab_used, dev_base),
        .k_layernorm = relocateF32(q.k_layernorm, host_base, slab_used, dev_base),
    };
}

pub fn relocateMoe(m: types.MoeWeights, host_base: usize, slab_used: usize, dev_base: usize) types.MoeWeights {
    if (!m.present) return m;
    return .{
        .present = true,
        .router_gate = relocateTensor(m.router_gate, host_base, slab_used, dev_base),
        .w_gate_all = relocateU8(m.w_gate_all, host_base, slab_used, dev_base),
        .s_gate_all = relocateF32(m.s_gate_all, host_base, slab_used, dev_base),
        .w_up_all = relocateU8(m.w_up_all, host_base, slab_used, dev_base),
        .s_up_all = relocateF32(m.s_up_all, host_base, slab_used, dev_base),
        .w_down_all = relocateU8(m.w_down_all, host_base, slab_used, dev_base),
        .s_down_all = relocateF32(m.s_down_all, host_base, slab_used, dev_base),
        .shared_gate = relocateTensor(m.shared_gate, host_base, slab_used, dev_base),
        .shared_up = relocateTensor(m.shared_up, host_base, slab_used, dev_base),
        .shared_down = relocateTensor(m.shared_down, host_base, slab_used, dev_base),
        .shared_expert_gate = relocateTensor(m.shared_expert_gate, host_base, slab_used, dev_base),
    };
}

pub fn relocatePle(ple: types.PleWeights, host_base: usize, slab_used: usize, dev_base: usize) types.PleWeights {
    if (!ple.present) return ple;
    var out = ple;
    out.key_proj = relocateTensor(ple.key_proj, host_base, slab_used, dev_base);
    out.value_proj = relocateTensor(ple.value_proj, host_base, slab_used, dev_base);
    out.norm_key = relocateF32(ple.norm_key, host_base, slab_used, dev_base);
    out.norm_query = relocateF32(ple.norm_query, host_base, slab_used, dev_base);
    out.norm_conv = relocateF32(ple.norm_conv, host_base, slab_used, dev_base);
    out.conv1d = relocateF32(ple.conv1d, host_base, slab_used, dev_base);
    return out;
}

pub fn relocateLayer(lw: types.LayerWeights, is_qwen4: bool, host_base: usize, slab_used: usize, dev_base: usize) types.LayerWeights {
    var out = lw;
    if (is_qwen4) {
        out.attn_hc = relocateHyperConn(lw.attn_hc, host_base, slab_used, dev_base);
        out.mlp_hc = relocateHyperConn(lw.mlp_hc, host_base, slab_used, dev_base);
    } else {
        out.attn_norm = relocateF32(lw.attn_norm, host_base, slab_used, dev_base);
        out.post_attn_norm = relocateF32(lw.post_attn_norm, host_base, slab_used, dev_base);
    }
    if (lw.is_recurrent) {
        out.attn_qkv = relocateTensor(lw.attn_qkv, host_base, slab_used, dev_base);
        out.attn_gate = relocateTensor(lw.attn_gate, host_base, slab_used, dev_base);
        out.ssm_alpha = relocateTensor(lw.ssm_alpha, host_base, slab_used, dev_base);
        out.ssm_beta = relocateTensor(lw.ssm_beta, host_base, slab_used, dev_base);
        out.ssm_conv1d = relocateF32(lw.ssm_conv1d, host_base, slab_used, dev_base);
        out.ssm_dt_bias = relocateF32(lw.ssm_dt_bias, host_base, slab_used, dev_base);
        out.ssm_a = relocateF32(lw.ssm_a, host_base, slab_used, dev_base);
        out.ssm_norm = relocateF32(lw.ssm_norm, host_base, slab_used, dev_base);
        out.ssm_out = relocateTensor(lw.ssm_out, host_base, slab_used, dev_base);
    } else {
        out.attn_q = relocateTensor(lw.attn_q, host_base, slab_used, dev_base);
        out.attn_k = relocateTensor(lw.attn_k, host_base, slab_used, dev_base);
        out.attn_v = relocateTensor(lw.attn_v, host_base, slab_used, dev_base);
        out.attn_output = relocateTensor(lw.attn_output, host_base, slab_used, dev_base);
        out.attn_q_norm = relocateF32(lw.attn_q_norm, host_base, slab_used, dev_base);
        out.attn_k_norm = relocateF32(lw.attn_k_norm, host_base, slab_used, dev_base);
        out.qsa = relocateQsa(lw.qsa, host_base, slab_used, dev_base);
    }
    if (lw.moe.present) {
        out.moe = relocateMoe(lw.moe, host_base, slab_used, dev_base);
    } else {
        out.ffn_gate = relocateTensor(lw.ffn_gate, host_base, slab_used, dev_base);
        out.ffn_up = relocateTensor(lw.ffn_up, host_base, slab_used, dev_base);
        out.ffn_down = relocateTensor(lw.ffn_down, host_base, slab_used, dev_base);
    }
    return out;
}

pub fn relocateMtp(mtp: types.MtpWeights, host_base: usize, slab_used: usize, dev_base: usize) types.MtpWeights {
    if (!mtp.present) return mtp;
    var out = mtp;
    out.enorm = relocateF32(mtp.enorm, host_base, slab_used, dev_base);
    out.hnorm = relocateF32(mtp.hnorm, host_base, slab_used, dev_base);
    if (mtp.is_qwen4) {
        out.fc_embedding = relocateTensor(mtp.fc_embedding, host_base, slab_used, dev_base);
        out.fc_hidden = relocateTensor(mtp.fc_hidden, host_base, slab_used, dev_base);
        out.hc_mixer = relocateHyperConn(mtp.hc_mixer, host_base, slab_used, dev_base);
    } else {
        out.eh_proj = relocateTensor(mtp.eh_proj, host_base, slab_used, dev_base);
        out.shared_head_norm = relocateF32(mtp.shared_head_norm, host_base, slab_used, dev_base);
    }
    out.layer = relocateLayer(mtp.layer, mtp.is_qwen4, host_base, slab_used, dev_base);
    return out;
}
