const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const mc = @import("../ffi/muse_cuda.zig");
const types = @import("types.zig");

/// Injects `n_tokens` rows from `eng.d_capture[0..n_tokens, 5*H]` into DFlash-2's 5-layer SWA-2048 KV cache
/// at positions `pos_start .. pos_start + n_tokens - 1`.
pub fn injectTargetFeatures(
    eng: *types.MuseEngine,
    n_tokens: usize,
    pos_start: i32,
) void {
    if (!eng.enable_mtp or n_tokens == 0) return;
    const df = eng.df_cfg;
    const ctx = eng.ctx;
    const mi: i32 = @intCast(n_tokens);
    const H: i32 = @intCast(df.hidden_size);
    const n_kv: i32 = @intCast(df.num_kv_heads);
    const hd: i32 = @intCast(df.head_dim);

    // 1. Project concatenated 5-layer features [n, 33280] -> [n, 6656] + hidden_norm
    mc.q4G256Matmul(
        ctx,
        eng.dflash.fc.packed_ptr,
        eng.dflash.fc.so_ptr,
        eng.d_capture,
        eng.d_df_inp_g,
        eng.d_prefill_f16,
        eng.prefill_f16_bytes,
        mi,
        eng.dflash.fc.n_rows,
        eng.dflash.fc.n_cols,
        false,
    );
    mc.rmsnormF32(ctx, eng.d_df_inp_g, eng.dflash.hidden_norm, eng.d_df_inp_g, mi, H, df.rms_norm_eps);

    // 2. For each of 5 DFlash layers, compute K/V via zero-copy kv_proj slice + k_norm + RoPE -> SWA ring
    for (0..df.num_layers) |li| {
        const dl = &eng.dflash.layers[li];
        mc.q4G256Matmul(
            ctx,
            dl.kv_proj.packed_ptr,
            dl.kv_proj.so_ptr,
            eng.d_df_inp_g,
            eng.d_df_kv_inj,
            eng.d_prefill_f16,
            eng.prefill_f16_bytes,
            mi,
            dl.kv_proj.n_rows,
            dl.kv_proj.n_cols,
            false,
        );
        mc.dflashInjectKvWrite(
            ctx,
            eng.d_df_kv_inj,
            dl.k_norm,
            eng.df_k_caches[li],
            eng.df_v_caches[li],
            mi,
            n_kv,
            hd,
            @intCast(types.SWA_RING_CAP),
            df.rope_theta,
            df.rms_norm_eps,
            pos_start,
            null,
        );
    }
}

/// Runs DFlash-2 5-layer noise-block diffusion + shared lm_head Top-16 + CandidateSelector path walk.
/// Expects `eng.d_tok_ids[0..b]` to contain `[anchor_id, mask_token_id, ..., mask_token_id]`
/// and `eng.d_df_anchor[0]` to contain `anchor_id`.
/// Outputs `b - 1` draft token IDs to `eng.d_df_draft_out[0..b-1]` (and `d_df_q_probs` when sampling).
pub fn runDFlashDraftCore(
    eng: *types.MuseEngine,
    b: usize,
    ctx_pos_end: i32,
    d_pos_meta: ?[*]const i32,
    temperature: f32,
    use_uniforms: bool,
) void {
    const df = eng.df_cfg;
    const ctx = eng.ctx;
    const bi: i32 = @intCast(b);
    const n_slots: i32 = bi - 1;
    const H: i32 = @intCast(df.hidden_size);
    const I: i32 = @intCast(df.intermediate_size);
    const n_heads: i32 = @intCast(df.num_heads);
    const n_kv: i32 = @intCast(df.num_kv_heads);
    const hd: i32 = @intCast(df.head_dim);
    const V: i32 = @intCast(df.vocab_size);
    const conv_taps: i32 = @intCast(df.conv_kernel_size);
    const conv_gs: i32 = @intCast(df.conv_group_size);
    const conv_proj_n: i32 = @intCast(2 * df.conv_kernel_size * (df.hidden_size / df.conv_group_size));
    const rank: i32 = @intCast(df.selector_rank);
    const top_k: i32 = @intCast(df.selector_top_k);
    const total_h_elems: usize = b * df.hidden_size;

    // 1. Raw target embed_tokens WITHOUT embed_norm (per modeling_muse_glimmer.py & dflash.cpp!)
    mc.embedQ4G256(
        ctx,
        eng.embed_tokens.packed_ptr,
        eng.embed_tokens.so_ptr,
        eng.d_tok_ids,
        eng.d_df_h,
        bi,
        H,
        V,
        false,
        df.rms_norm_eps,
    );

    // 2. 5 DFlash-2 Decoder Layers
    for (0..df.num_layers) |li| {
        const dl = &eng.dflash.layers[li];

        // Attention sublayer: RMSNorm -> attn_conv(side=0) -> qkv -> qk_norm+RoPE -> non-causal attn -> o_proj -> attn_conv(side=1) + res
        mc.rmsnormF32(ctx, eng.d_df_h, dl.input_norm, eng.d_df_norm, bi, H, df.rms_norm_eps);
        mc.dflashF16MatmulScratch(ctx, dl.attn_conv_proj, eng.d_df_norm, eng.d_df_delta, eng.d_prefill_f16, eng.prefill_f16_bytes, bi, conv_proj_n, H);
        mc.dflashGroupedConvF32(ctx, eng.d_df_norm, eng.d_df_delta, dl.attn_conv_base, eng.d_df_conv_in, bi, H, conv_taps, conv_gs, 0);

        mc.q4G256Matmul(ctx, dl.qkv_proj.packed_ptr, dl.qkv_proj.so_ptr, eng.d_df_conv_in, eng.d_df_qkv, eng.d_prefill_f16, eng.prefill_f16_bytes, bi, dl.qkv_proj.n_rows, dl.qkv_proj.n_cols, false);
        mc.dflashBlockQkvPrep(
            ctx,
            eng.d_df_qkv,
            dl.q_norm,
            dl.k_norm,
            eng.d_q,
            eng.d_df_blk_k,
            eng.d_df_blk_v,
            bi,
            n_heads,
            n_kv,
            hd,
            df.rope_theta,
            df.rms_norm_eps,
            ctx_pos_end,
            d_pos_meta,
        );
        mc.dflashBlockAttnF32(
            ctx,
            eng.d_q,
            eng.df_k_caches[li],
            eng.df_v_caches[li],
            eng.d_df_blk_k,
            eng.d_df_blk_v,
            eng.d_attn_out,
            bi,
            n_heads,
            n_kv,
            hd,
            @intCast(types.SWA_RING_CAP),
            ctx_pos_end,
            d_pos_meta,
        );
        mc.q4G256Matmul(ctx, dl.o_proj.packed_ptr, dl.o_proj.so_ptr, eng.d_attn_out, eng.d_df_conv_out, eng.d_prefill_f16, eng.prefill_f16_bytes, bi, dl.o_proj.n_rows, dl.o_proj.n_cols, false);
        mc.dflashGroupedConvF32(ctx, eng.d_df_conv_out, eng.d_df_delta, dl.attn_conv_base, eng.d_df_conv_in, bi, H, conv_taps, conv_gs, 1);
        _ = cuda.c.orlm_add_inplace(ctx, eng.d_df_h, eng.d_df_conv_in, total_h_elems);

        // MLP sublayer: RMSNorm -> mlp_conv(side=0) -> gate_up -> SwiGLU -> down -> mlp_conv(side=1) + res
        mc.rmsnormF32(ctx, eng.d_df_h, dl.post_attn_norm, eng.d_df_norm, bi, H, df.rms_norm_eps);
        mc.dflashF16MatmulScratch(ctx, dl.mlp_conv_proj, eng.d_df_norm, eng.d_df_delta, eng.d_prefill_f16, eng.prefill_f16_bytes, bi, conv_proj_n, H);
        mc.dflashGroupedConvF32(ctx, eng.d_df_norm, eng.d_df_delta, dl.mlp_conv_base, eng.d_df_conv_in, bi, H, conv_taps, conv_gs, 0);

        mc.q4G256Matmul(ctx, dl.gate_up_proj.packed_ptr, dl.gate_up_proj.so_ptr, eng.d_df_conv_in, eng.d_gate_up, eng.d_prefill_f16, eng.prefill_f16_bytes, bi, dl.gate_up_proj.n_rows, dl.gate_up_proj.n_cols, false);
        mc.swigluSplitToF16(ctx, eng.d_gate_up, eng.d_prefill_f16, bi, I);
        mc.q4G256MmaF16x(ctx, dl.down_proj.packed_ptr, dl.down_proj.so_ptr, eng.d_prefill_f16, eng.prefill_f16_bytes, eng.d_df_conv_out, bi, dl.down_proj.n_rows, dl.down_proj.n_cols, false);
        mc.dflashGroupedConvF32(ctx, eng.d_df_conv_out, eng.d_df_delta, dl.mlp_conv_base, eng.d_df_conv_in, bi, H, conv_taps, conv_gs, 1);
        _ = cuda.c.orlm_add_inplace(ctx, eng.d_df_h, eng.d_df_conv_in, total_h_elems);
    }

    // 3. Final norm -> shared lm_head Top-16 on slots 1..b-1 (raw logits per assistant config.json)
    mc.rmsnormF32(ctx, eng.d_df_h, eng.dflash.final_norm, eng.d_df_norm, bi, H, df.rms_norm_eps);
    const slot1_h = eng.d_df_norm + df.hidden_size;
    mc.f32ToF16(ctx, slot1_h, eng.d_prefill_f16, @as(usize, @intCast(n_slots)) * df.hidden_size);
    mc.dflashLmHeadTopk16F16(
        ctx,
        eng.lm_head.packed_ptr,
        eng.lm_head.so_ptr,
        eng.d_prefill_f16,
        eng.d_df_cand_ids,
        eng.d_df_unary,
        eng.d_blk_val,
        eng.d_blk_idx,
        n_slots,
        V,
        H,
    );

    // 4. CandidateSelector hidden_proj + sequential low-rank path walk on GPU!
    mc.dflashF16MatmulScratch(ctx, eng.dflash.sel_hidden_proj, slot1_h, eng.d_df_gate, eng.d_prefill_f16, eng.prefill_f16_bytes, n_slots, rank, H);
    mc.dflashSelectPath(
        ctx,
        eng.dflash.sel_pred_cb,
        eng.dflash.sel_succ_cb,
        eng.d_df_gate,
        eng.d_df_cand_ids,
        eng.d_df_unary,
        eng.d_df_anchor,
        if (use_uniforms) eng.d_df_uniforms else null,
        eng.d_df_draft_out,
        if (use_uniforms) eng.d_df_q_probs else null,
        n_slots,
        top_k,
        rank,
        temperature,
    );
}
