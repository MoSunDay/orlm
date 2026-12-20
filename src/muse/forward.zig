const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const mc = @import("../ffi/muse_cuda.zig");
const types = @import("types.zig");

pub const ForwardMode = enum {
    none, // prefill intermediate chunks (no lm_head)
    last_logit, // prefill final chunk (full softcapped logits for last token only)
    greedy_argmax, // fused Q4-G256 WMMA LM-Head argmax for all M tokens (zero 13MB HBM write!)
    full_logits, // full softcapped logits [M, V] for sampling / parity dump
};

pub fn runTargetForwardCore(
    eng: *types.MuseEngine,
    m: usize,
    pos_start: i32,
    d_pos_meta: ?[*]const i32,
    capture_features: bool,
    mode: ForwardMode,
) void {
    const cfg = eng.cfg;
    const ctx = eng.ctx;
    const mi: i32 = @intCast(m);
    const H: i32 = @intCast(cfg.hidden_size);
    const I: i32 = @intCast(cfg.intermediate_size);
    const n_heads: i32 = @intCast(cfg.num_heads);
    const n_kv: i32 = @intCast(cfg.num_kv_heads);
    const hd: i32 = @intCast(cfg.head_dim);
    const Q: i32 = n_heads * hd;
    const KV: i32 = n_kv * hd;
    const V: i32 = @intCast(cfg.vocab_size);
    const n_caps: i32 = @intCast(eng.df_cfg.num_target_layers);

    // 1. Embedding lookup + weightless RMSNorm (MuseGlimmerTextNormedEmbedding)
    mc.embedQ4G256(
        ctx,
        eng.embed_tokens.packed_ptr,
        eng.embed_tokens.so_ptr,
        eng.d_tok_ids,
        eng.d_h,
        mi,
        H,
        V,
        true,
        cfg.rms_norm_eps,
    );

    // 2. 52 Hybrid SWA/Global Transformer Layers
    for (0..cfg.num_layers) |li| {
        if (capture_features and eng.enable_mtp) {
            for (0..eng.df_cfg.num_target_layers) |ci| {
                if (eng.df_cfg.target_layer_ids[ci] == li) {
                    mc.captureHiddenF32(ctx, eng.d_h, eng.d_capture, mi, H, @intCast(ci), n_caps);
                }
            }
        }

        const lw = &eng.layers[li];
        const is_swa = cfg.layer_is_swa[li];
        const has_rope = cfg.layer_has_rope[li];
        const kv_cap: i32 = @intCast(if (is_swa) types.SWA_RING_CAP else eng.global_kv_cap);

        // Pre-attention centered RMSNorm -> direct FP16 -> Fused Q+K+V+Gate MMA (bit-exact across M=1/8/16!)
        mc.rmsnormToF16(ctx, eng.d_h, lw.input_norm, eng.d_prefill_f16, mi, H, cfg.rms_norm_eps);
        mc.q4G256MmaF16x(
            ctx,
            lw.qkvg_proj.packed_ptr,
            lw.qkvg_proj.so_ptr,
            eng.d_prefill_f16,
            eng.prefill_f16_bytes,
            eng.d_qkvg,
            mi,
            lw.qkvg_proj.n_rows,
            lw.qkvg_proj.n_cols,
            false,
        );

        // Weightless QK-Norm (Q *= 3.87) + local-only RoPE + FP16 KV write
        mc.qkvgPrepAndKvWrite(
            ctx,
            eng.d_qkvg,
            eng.d_q,
            eng.k_caches[li],
            eng.v_caches[li],
            mi,
            n_heads,
            n_kv,
            hd,
            kv_cap,
            is_swa,
            has_rope,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            cfg.qk_scale_factor,
            pos_start,
            d_pos_meta,
        );

        // Hybrid SWA-2048 / Global causal attention
        mc.attnF32(
            ctx,
            eng.d_q,
            eng.k_caches[li],
            eng.v_caches[li],
            eng.d_attn_out,
            mi,
            n_heads,
            n_kv,
            hd,
            kv_cap,
            is_swa,
            @intCast(cfg.sliding_window),
            pos_start,
            d_pos_meta,
        );

        // Attention output sigmoid gating -> direct FP16 -> o_proj MMA -> post_attention_layernorm + res
        mc.attnGateMulToF16(ctx, eng.d_attn_out, eng.d_qkvg, eng.d_prefill_f16, mi, Q, KV);
        mc.q4G256MmaF16x(
            ctx,
            lw.o_proj.packed_ptr,
            lw.o_proj.so_ptr,
            eng.d_prefill_f16,
            eng.prefill_f16_bytes,
            eng.d_o_out,
            mi,
            lw.o_proj.n_rows,
            lw.o_proj.n_cols,
            false,
        );
        mc.postNormResAddF32(ctx, eng.d_o_out, lw.post_attn_norm, eng.d_h, mi, H, cfg.post_norm_eps);

        // Pre-FFN RMSNorm -> direct FP16 -> gate+up -> SwiGLU -> direct FP16 -> down_proj -> post_ffn_norm + res
        mc.rmsnormToF16(ctx, eng.d_h, lw.pre_ffn_norm, eng.d_prefill_f16, mi, H, cfg.rms_norm_eps);
        mc.q4G256MmaF16x(
            ctx,
            lw.gate_up_proj.packed_ptr,
            lw.gate_up_proj.so_ptr,
            eng.d_prefill_f16,
            eng.prefill_f16_bytes,
            eng.d_gate_up,
            mi,
            lw.gate_up_proj.n_rows,
            lw.gate_up_proj.n_cols,
            false,
        );
        mc.swigluSplitToF16(ctx, eng.d_gate_up, eng.d_prefill_f16, mi, I);
        mc.q4G256MmaF16x(
            ctx,
            lw.down_proj.packed_ptr,
            lw.down_proj.so_ptr,
            eng.d_prefill_f16,
            eng.prefill_f16_bytes,
            eng.d_o_out,
            mi,
            lw.down_proj.n_rows,
            lw.down_proj.n_cols,
            false,
        );
        mc.postNormResAddF32(ctx, eng.d_o_out, lw.post_ffn_norm, eng.d_h, mi, H, cfg.post_norm_eps);
    }

    // 3. Final standard RMSNorm + LM-Head
    switch (mode) {
        .none => {},
        .last_logit => {
            const last_h = eng.d_h + (m - 1) * cfg.hidden_size;
            mc.rmsnormToF16(ctx, last_h, eng.final_norm, eng.d_prefill_f16, 1, H, cfg.rms_norm_eps);
            mc.q4G256MmaF16x(ctx, eng.lm_head.packed_ptr, eng.lm_head.so_ptr, eng.d_prefill_f16, eng.prefill_f16_bytes, eng.d_logits, 1, V, H, false);
            mc.logitSoftcapF32(ctx, eng.d_logits, eng.d_argmax, 1, V, cfg.output_multiplier, cfg.final_logit_softcapping);
        },
        .greedy_argmax => {
            mc.rmsnormToF16(ctx, eng.d_h, eng.final_norm, eng.d_prefill_f16, mi, H, cfg.rms_norm_eps);
            mc.lmHeadArgmaxQ4G256F16(
                ctx,
                eng.lm_head.packed_ptr,
                eng.lm_head.so_ptr,
                eng.d_prefill_f16,
                eng.d_argmax,
                eng.d_blk_val,
                eng.d_blk_idx,
                mi,
                V,
                H,
            );
        },
        .full_logits => {
            mc.rmsnormToF16(ctx, eng.d_h, eng.final_norm, eng.d_prefill_f16, mi, H, cfg.rms_norm_eps);
            mc.q4G256MmaF16x(ctx, eng.lm_head.packed_ptr, eng.lm_head.so_ptr, eng.d_prefill_f16, eng.prefill_f16_bytes, eng.d_logits, mi, V, H, false);
            mc.logitSoftcapF32(ctx, eng.d_logits, eng.d_argmax, mi, V, cfg.output_multiplier, cfg.final_logit_softcapping);
        },
    }
}

/// Dumps layer hidden states (after layers 0, 3, 25, 51) + final softcapped logits for PyTorch parity check.
pub fn runTargetParityDump(
    eng: *types.MuseEngine,
    allocator: std.mem.Allocator,
    tokens: []const i32,
    out_dir: []const u8,
) !void {
    try std.fs.cwd().makePath(out_dir);
    const cfg = eng.cfg;
    const ctx = eng.ctx;
    const m = tokens.len;
    if (m == 0 or m > types.MAX_PREFILL_CHUNK) return error.InvalidPromptLength;

    try cuda.h2d(ctx, eng.d_tok_ids, tokens.ptr, m * 4);
    const mi: i32 = @intCast(m);
    const H: i32 = @intCast(cfg.hidden_size);
    const I: i32 = @intCast(cfg.intermediate_size);
    const n_heads: i32 = @intCast(cfg.num_heads);
    const n_kv: i32 = @intCast(cfg.num_kv_heads);
    const hd: i32 = @intCast(cfg.head_dim);
    const Q: i32 = n_heads * hd;
    const KV: i32 = n_kv * hd;
    const V: i32 = @intCast(cfg.vocab_size);
    const n_caps: i32 = @intCast(eng.df_cfg.num_target_layers);

    const host_h = try allocator.alloc(f32, m * cfg.hidden_size);
    defer allocator.free(host_h);

    mc.embedQ4G256(ctx, eng.embed_tokens.packed_ptr, eng.embed_tokens.so_ptr, eng.d_tok_ids, eng.d_h, mi, H, V, true, cfg.rms_norm_eps);

    for (0..cfg.num_layers) |li| {
        if (eng.enable_mtp) {
            for (0..eng.df_cfg.num_target_layers) |ci| {
                if (eng.df_cfg.target_layer_ids[ci] == li) {
                    mc.captureHiddenF32(ctx, eng.d_h, eng.d_capture, mi, H, @intCast(ci), n_caps);
                }
            }
        }
        const lw = &eng.layers[li];
        const is_swa = cfg.layer_is_swa[li];
        const kv_cap: i32 = @intCast(if (is_swa) types.SWA_RING_CAP else eng.global_kv_cap);
        mc.rmsnormF32(ctx, eng.d_h, lw.input_norm, eng.d_norm, mi, H, cfg.rms_norm_eps);
        mc.q4G256Matmul(ctx, lw.qkvg_proj.packed_ptr, lw.qkvg_proj.so_ptr, eng.d_norm, eng.d_qkvg, eng.d_prefill_f16, eng.prefill_f16_bytes, mi, lw.qkvg_proj.n_rows, lw.qkvg_proj.n_cols, false);
        mc.qkvgPrepAndKvWrite(ctx, eng.d_qkvg, eng.d_q, eng.k_caches[li], eng.v_caches[li], mi, n_heads, n_kv, hd, kv_cap, is_swa, cfg.layer_has_rope[li], cfg.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor, 0, null);
        mc.attnF32(ctx, eng.d_q, eng.k_caches[li], eng.v_caches[li], eng.d_attn_out, mi, n_heads, n_kv, hd, kv_cap, is_swa, @intCast(cfg.sliding_window), 0, null);
        mc.attnGateMulF32(ctx, eng.d_attn_out, eng.d_qkvg, mi, Q, KV);
        mc.q4G256Matmul(ctx, lw.o_proj.packed_ptr, lw.o_proj.so_ptr, eng.d_attn_out, eng.d_o_out, eng.d_prefill_f16, eng.prefill_f16_bytes, mi, lw.o_proj.n_rows, lw.o_proj.n_cols, false);
        mc.postNormResAddF32(ctx, eng.d_o_out, lw.post_attn_norm, eng.d_h, mi, H, cfg.post_norm_eps);
        mc.rmsnormF32(ctx, eng.d_h, lw.pre_ffn_norm, eng.d_norm, mi, H, cfg.rms_norm_eps);
        mc.q4G256Matmul(ctx, lw.gate_up_proj.packed_ptr, lw.gate_up_proj.so_ptr, eng.d_norm, eng.d_gate_up, eng.d_prefill_f16, eng.prefill_f16_bytes, mi, lw.gate_up_proj.n_rows, lw.gate_up_proj.n_cols, false);
        mc.swigluSplitF32(ctx, eng.d_gate_up, eng.d_swiglu, mi, I);
        mc.q4G256Matmul(ctx, lw.down_proj.packed_ptr, lw.down_proj.so_ptr, eng.d_swiglu, eng.d_o_out, eng.d_prefill_f16, eng.prefill_f16_bytes, mi, lw.down_proj.n_rows, lw.down_proj.n_cols, false);
        mc.postNormResAddF32(ctx, eng.d_o_out, lw.post_ffn_norm, eng.d_h, mi, H, cfg.post_norm_eps);

        if (li == 0 or li == 3 or li == 25 or li == 51) {
            try cuda.d2h(ctx, host_h.ptr, eng.d_h, host_h.len * 4);
            try cuda.sync(ctx);
            const fp = try std.fmt.allocPrint(allocator, "{s}/layer_{d}.f32", .{ out_dir, li });
            defer allocator.free(fp);
            try std.fs.cwd().writeFile(.{ .sub_path = fp, .data = std.mem.sliceAsBytes(host_h) });
        }
    }

    const last_h = eng.d_h + (m - 1) * cfg.hidden_size;
    mc.rmsnormF32(ctx, last_h, eng.final_norm, eng.d_norm, 1, H, cfg.rms_norm_eps);
    mc.q4G256Matmul(ctx, eng.lm_head.packed_ptr, eng.lm_head.so_ptr, eng.d_norm, eng.d_logits, eng.d_prefill_f16, eng.prefill_f16_bytes, 1, V, H, false);
    mc.logitSoftcapF32(ctx, eng.d_logits, eng.d_argmax, 1, V, cfg.output_multiplier, cfg.final_logit_softcapping);
    try cuda.d2h(ctx, eng.h_logits.ptr, eng.d_logits, cfg.vocab_size * 4);
    try cuda.sync(ctx);
    const lp = try std.fmt.allocPrint(allocator, "{s}/logits_last.f32", .{out_dir});
    defer allocator.free(lp);
    try std.fs.cwd().writeFile(.{ .sub_path = lp, .data = std.mem.sliceAsBytes(eng.h_logits) });
}
