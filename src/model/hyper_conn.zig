const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");

pub fn hcMix(
    self: *const types.Engine,
    st: *types.GpuStage,
    hc: types.HyperConnWeights,
    h_in: [*]const f32,
    h_norm_out: [*]f32,
    sub_f32: [*]f32,
    sub_f16: ?*anyopaque,
    M: i32,
    is_prefill: bool,
    skip_norm: bool,
) !void {
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_low: i32 = @intCast(self.cfg.hc_lowrank);
    const hc_dim: i32 = @intCast(gguf.hcDim(self.cfg));
    const eps = self.cfg.rms_eps;

    if (!skip_norm) {
        try cuda.check(cuda.c.orlm_grouped_rmsnorm(
            st.cuda_ctx,
            h_in,
            hc.hc_norm,
            h_norm_out,
            if (is_prefill) st.d_x_f16 else null,
            M,
            hc_count,
            n_embd,
            eps,
        ));
    }

    if (!is_prefill and hc.down.qtype == cuda.c.ORLM_TYPE_BF16 and hc.up.qtype == cuda.c.ORLM_TYPE_BF16 and hc_count == 4 and hc_low == 256) {
        const w_inj: ?[*]const u16 = if (hc.inject) |inj| @ptrCast(@alignCast(inj.ptr)) else null;
        const out_inj: ?[*]f32 = if (hc.inject != null) st.d_hc_inject else null;
        try cuda.check(cuda.c.orlm_hc_down_silu_inject(
            st.cuda_ctx,
            @ptrCast(@alignCast(hc.down.ptr)),
            w_inj,
            h_norm_out,
            st.d_hc_low,
            out_inj,
            M,
            hc_low,
            hc_count,
            hc_dim,
        ));
        try cuda.check(cuda.c.orlm_hc_up_gate_reduce(
            st.cuda_ctx,
            @ptrCast(@alignCast(hc.up.ptr)),
            st.d_hc_low,
            h_norm_out,
            sub_f32,
            M,
            hc_count,
            n_embd,
            hc_low,
        ));
        return;
    }

    if (is_prefill) {
        try ops.linearPrefillSync(st, hc.down, st.d_x_f16, st.d_hc_low, M, 0);
    } else {
        try ops.linearDecode(st, hc.down, null, h_norm_out, st.d_hc_low, M, 0);
    }
    try cuda.check(cuda.c.orlm_scale_silu(
        st.cuda_ctx,
        st.d_hc_low,
        if (is_prefill) st.d_hc_low_f16 else null,
        1.0 / @as(f32, @floatFromInt(hc_count)),
        @as(usize, @intCast(M)) * @as(usize, @intCast(hc_low)),
    ));
    if (is_prefill) {
        try ops.linearPrefillSync(st, hc.up, st.d_hc_low_f16, st.d_hc_mid, M, 0);
    } else {
        try ops.linearDecode(st, hc.up, null, st.d_hc_low, st.d_hc_mid, M, 0);
    }
    try cuda.check(cuda.c.orlm_hc_mix_gate_reduce(
        st.cuda_ctx,
        h_norm_out,
        st.d_hc_mid,
        sub_f32,
        sub_f16,
        M,
        hc_count,
        n_embd,
    ));
}

/// Qwen4 Hyper-Connection Combine: h_inout += block_out * (2 * sigmoid((h_norm @ inject^T) / hc_count))
/// During decode, reuses precomputed `st.d_hc_inject` from `hcMix` (and optionally fuses next grouped RMSNorm!).
pub fn hcCombine(
    self: *const types.Engine,
    st: *types.GpuStage,
    hc: types.HyperConnWeights,
    h_inout: [*]f32,
    block_out: [*]const f32,
    h_norm: [*]const f32,
    next_norm_w: ?[*]const f32,
    next_h_norm_out: ?[*]f32,
    M: i32,
    is_prefill: bool,
) !void {
    const inject = hc.inject.?;
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_low: i32 = @intCast(self.cfg.hc_lowrank);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const used_fused_mix = (!is_prefill and hc.down.qtype == cuda.c.ORLM_TYPE_BF16 and hc.up.qtype == cuda.c.ORLM_TYPE_BF16 and hc_count == 4 and hc_low == 256);

    var inj_logits: [*]const f32 = st.d_hc_low;
    if (used_fused_mix) {
        inj_logits = st.d_hc_inject;
    } else if (is_prefill) {
        try cuda.check(cuda.c.orlm_f32_to_f16(st.cuda_ctx, h_norm, st.d_x_f16, @as(usize, @intCast(M)) * hc_dim));
        try ops.linearPrefillSync(st, inject, st.d_x_f16, st.d_hc_low, M, 0);
    } else {
        try ops.linearDecode(st, inject, null, h_norm, st.d_hc_low, M, 0);
    }

    if (!is_prefill and next_norm_w != null and next_h_norm_out != null) {
        try cuda.check(cuda.c.orlm_hc_combine_grouped_rmsnorm(
            st.cuda_ctx,
            h_inout,
            block_out,
            inj_logits,
            next_norm_w.?,
            next_h_norm_out.?,
            M,
            hc_count,
            n_embd,
            self.cfg.rms_eps,
        ));
    } else {
        try cuda.check(cuda.c.orlm_hc_combine(st.cuda_ctx, h_inout, block_out, inj_logits, M, hc_count, n_embd));
    }
}

pub fn runPleLayerGpu(
    self: *types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    M: i32,
    is_prefill: bool,
    save_pending: i32,
) !void {
    const ple = &self.ple;
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const eps = self.cfg.rms_eps;
    const slot = &st.rs_slot;

    if (is_prefill) {
        try cuda.check(cuda.c.orlm_f32_to_f16(st.cuda_ctx, st.d_ple_embd, st.d_ple_embd_f16, @as(usize, @intCast(M)) * self.cfg.ple_embed_dim));
        try ops.linearPrefillSync(st, ple.key_proj, st.d_ple_embd_f16, st.d_ple_key, M, 0);
        try ops.linearPrefillSync(st, ple.value_proj, st.d_ple_embd_f16, st.d_ple_val, M, 0);
    } else if (ple.key_proj.qtype == cuda.c.ORLM_TYPE_BF16 and ple.value_proj.qtype == cuda.c.ORLM_TYPE_BF16 and (ple.key_proj.n_cols & 511) == 0) {
        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
            st.cuda_ctx,
            st.d_ple_embd,
            @ptrCast(@alignCast(ple.key_proj.ptr)),
            st.d_ple_key,
            ple.key_proj.n_rows,
            @ptrCast(@alignCast(ple.value_proj.ptr)),
            st.d_ple_val,
            ple.value_proj.n_rows,
            null,
            null,
            0,
            null,
            null,
            0,
            M,
            ple.key_proj.n_cols,
        ));
    } else {
        try ops.linearDecode(st, ple.key_proj, null, st.d_ple_embd, st.d_ple_key, M, 0);
        try ops.linearDecode(st, ple.value_proj, null, st.d_ple_embd, st.d_ple_val, M, 0);
    }

    // Grouped GemmaRMSNorm on key & query (d_x_cur)
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_ple_key, ple.norm_key, st.d_ple_key, null, M, hc_count, n_embd, eps));
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_x_cur, ple.norm_query, st.d_ple_qnorm, null, M, hc_count, n_embd, eps));

    // Gated value -> st.d_hc_mid [M, hc_dim]
    try cuda.check(cuda.c.orlm_ple_gate_value(st.cuda_ctx, st.d_ple_key, st.d_ple_qnorm, st.d_ple_val, st.d_hc_mid, M, hc_count, n_embd));

    // Grouped GemmaRMSNorm on gated_val -> st.d_ple_gv_norm [M, hc_dim]
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_hc_mid, ple.norm_conv, st.d_ple_gv_norm, null, M, hc_count, n_embd, eps));

    if (save_pending != 0) {
        try cuda.d2d(st.cuda_ctx, @ptrCast(slot.ple_conv_bak.?), @ptrCast(recurrent_slot.pleConvPtrSlot(slot, slot_idx)), slot.ple_conv_bytes);
        try cuda.d2d(st.cuda_ctx, @ptrCast(slot.ple_conv_save.?), @ptrCast(st.d_ple_gv_norm), @as(usize, @intCast(M)) * hc_dim * @sizeOf(f32));
    }

    try cuda.check(cuda.c.orlm_ple_dilated_conv1d_silu_add(
        st.cuda_ctx,
        st.d_ple_gv_norm,
        st.d_hc_mid,
        ple.conv1d,
        recurrent_slot.pleConvPtrSlot(slot, slot_idx),
        st.d_x_cur,
        M,
        @intCast(hc_dim),
        @intCast(self.cfg.ple_conv_kernel_size),
        @intCast(self.cfg.ngram_size),
        if (save_pending != 0) 0 else 1,
    ));
}

/// Qwen4 PLE Block (runs at ple_layer_id BEFORE layer's attn_hyper_connection.mix)
pub fn runPleLayer(
    self: *types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    history_tokens: []const i32,
    tokens: []const i32,
    pos_start: usize,
    M: i32,
    is_prefill: bool,
    save_pending: i32,
) !void {
    var tp: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
    if (self.prof_enabled) cuda.sync(st.cuda_ctx) catch {};
    if (self.prof_enabled) tp = std.time.microTimestamp();

    try ops.pleLookup(self, st, history_tokens, tokens, pos_start, st.d_ple_embd);
    ops.profMark(self, st, &self.prof_us_ple_cpu, &tp);

    try runPleLayerGpu(self, st, slot_idx, M, is_prefill, save_pending);
    ops.profMark(self, st, &self.prof_us_ple_gpu, &tp);
}
