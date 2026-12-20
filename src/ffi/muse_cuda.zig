const cuda = @import("cuda.zig");

pub const mc = @cImport({
    @cInclude("orlm_muse_cuda.h");
});

pub const Ctx = cuda.CudaCtx;

fn asMuseCtx(ctx: *Ctx) *mc.orlm_cuda_ctx_t {
    return @ptrCast(ctx);
}

pub fn f32ToF16(ctx: *Ctx, src_f32: [*]const f32, dst_f16: *anyopaque, n_elems: usize) void {
    mc.orlm_muse_f32_to_f16(asMuseCtx(ctx), src_f32, dst_f16, n_elems);
}

pub fn q4G256GemvM1(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f32: [*]const f32, y_f32: [*]f32, n: i32, k: i32, add_res: bool) void {
    mc.orlm_muse_q4_g256_gemv_m1(asMuseCtx(ctx), w_packed, w_so, x_f32, y_f32, n, k, if (add_res) 1 else 0);
}

pub fn q4G256Wmma(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f32: [*]const f32, y_f32: [*]f32, m: i32, n: i32, k: i32, add_res: bool) void {
    mc.orlm_muse_q4_g256_wmma(asMuseCtx(ctx), w_packed, w_so, x_f32, y_f32, m, n, k, if (add_res) 1 else 0);
}

pub fn q4G256MmaF16x(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f16_and_scratch: *anyopaque, scratch_bytes: usize, y_f32: [*]f32, m: i32, n: i32, k: i32, add_res: bool) void {
    mc.orlm_muse_q4_g256_mma_f16x(asMuseCtx(ctx), w_packed, w_so, x_f16_and_scratch, scratch_bytes, y_f32, m, n, k, if (add_res) 1 else 0);
}

pub fn q4G256Matmul(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f32: [*]const f32, y_f32: [*]f32, scratch_f16: ?*anyopaque, scratch_bytes: usize, m: i32, n: i32, k: i32, add_res: bool) void {
    mc.orlm_muse_q4_g256_matmul(asMuseCtx(ctx), w_packed, w_so, x_f32, y_f32, scratch_f16, scratch_bytes, m, n, k, if (add_res) 1 else 0);
}

pub fn embedQ4G256(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, d_ids: [*]const i32, out_f32: [*]f32, m: i32, h: i32, vocab_size: i32, apply_norm: bool, rms_eps: f32) void {
    mc.orlm_muse_embed_q4_g256(asMuseCtx(ctx), w_packed, w_so, d_ids, out_f32, m, h, vocab_size, if (apply_norm) 1 else 0, rms_eps);
}

pub fn rmsnormF32(ctx: *Ctx, x_f32: [*]const f32, w_f32: ?[*]const f32, out_f32: [*]f32, m: i32, h: i32, eps: f32) void {
    mc.orlm_muse_rmsnorm_f32(asMuseCtx(ctx), x_f32, w_f32, out_f32, m, h, eps);
}

pub fn rmsnormToF16(ctx: *Ctx, x_f32: [*]const f32, w_f32: ?[*]const f32, out_f16: *anyopaque, m: i32, h: i32, eps: f32) void {
    mc.orlm_muse_rmsnorm_to_f16(asMuseCtx(ctx), x_f32, w_f32, out_f16, m, h, eps);
}

pub fn postNormResAddF32(ctx: *Ctx, x_f32: [*]const f32, w_f32: [*]const f32, residual_f32: [*]f32, m: i32, h: i32, eps: f32) void {
    mc.orlm_muse_post_norm_res_add_f32(asMuseCtx(ctx), x_f32, w_f32, residual_f32, m, h, eps);
}

pub fn swigluSplitF32(ctx: *Ctx, gate_up_f32: [*]const f32, out_f32: [*]f32, m: i32, inter: i32) void {
    mc.orlm_muse_swiglu_split_f32(asMuseCtx(ctx), gate_up_f32, out_f32, m, inter);
}

pub fn swigluSplitToF16(ctx: *Ctx, gate_up_f32: [*]const f32, out_f16: *anyopaque, m: i32, inter: i32) void {
    mc.orlm_muse_swiglu_split_to_f16(asMuseCtx(ctx), gate_up_f32, out_f16, m, inter);
}

pub fn qkvgPrepAndKvWrite(
    ctx: *Ctx,
    qkvg_f32: [*]const f32,
    q_out_f32: [*]f32,
    k_cache_f16: *anyopaque,
    v_cache_f16: *anyopaque,
    m: i32,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    kv_cap: i32,
    is_swa: bool,
    apply_rope: bool,
    rope_theta: f32,
    rms_eps: f32,
    qk_scale: f32,
    pos_start: i32,
    d_pos_meta: ?[*]const i32,
) void {
    mc.orlm_muse_qkvg_prep_and_kv_write(asMuseCtx(ctx), qkvg_f32, q_out_f32, k_cache_f16, v_cache_f16, m, n_heads, n_kv_heads, head_dim, kv_cap, if (is_swa) 1 else 0, if (apply_rope) 1 else 0, rope_theta, rms_eps, qk_scale, pos_start, d_pos_meta);
}

pub fn attnGateMulF32(ctx: *Ctx, attn_out: [*]f32, qkvg: [*]const f32, m: i32, q_dim: i32, kv_dim: i32) void {
    mc.orlm_muse_attn_gate_mul_f32(asMuseCtx(ctx), attn_out, qkvg, m, q_dim, kv_dim);
}

pub fn attnGateMulToF16(ctx: *Ctx, attn_out: [*]const f32, qkvg: [*]const f32, out_f16: *anyopaque, m: i32, q_dim: i32, kv_dim: i32) void {
    mc.orlm_muse_attn_gate_mul_to_f16(asMuseCtx(ctx), attn_out, qkvg, out_f16, m, q_dim, kv_dim);
}

pub fn attnF32(ctx: *Ctx, q_f32: [*]const f32, k_cache_f16: *const anyopaque, v_cache_f16: *const anyopaque, out_f32: [*]f32, m: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32, kv_cap: i32, is_swa: bool, swa_win: i32, pos_start: i32, d_pos_meta: ?[*]const i32) void {
    mc.orlm_muse_attn_f32(asMuseCtx(ctx), q_f32, k_cache_f16, v_cache_f16, out_f32, m, n_heads, n_kv_heads, head_dim, kv_cap, if (is_swa) 1 else 0, swa_win, pos_start, d_pos_meta);
}

pub fn logitSoftcapF32(ctx: *Ctx, logits_f32: [*]f32, d_argmax_out: ?[*]i32, m: i32, vocab_size: i32, output_mult: f32, softcap: f32) void {
    mc.orlm_muse_logit_softcap_f32(asMuseCtx(ctx), logits_f32, d_argmax_out, m, vocab_size, output_mult, softcap);
}

pub fn lmHeadArgmaxQ4G256(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f32: [*]const f32, d_argmax_out: [*]i32, d_blk_val: [*]f32, d_blk_idx: [*]i32, m: i32, vocab_size: i32, h: i32) void {
    mc.orlm_muse_lm_head_argmax_q4_g256(asMuseCtx(ctx), w_packed, w_so, x_f32, d_argmax_out, d_blk_val, d_blk_idx, m, vocab_size, h);
}

pub fn lmHeadArgmaxQ4G256F16(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f16: *const anyopaque, d_argmax_out: [*]i32, d_blk_val: [*]f32, d_blk_idx: [*]i32, m: i32, vocab_size: i32, h: i32) void {
    mc.orlm_muse_lm_head_argmax_q4_g256_f16(asMuseCtx(ctx), w_packed, w_so, x_f16, d_argmax_out, d_blk_val, d_blk_idx, m, vocab_size, h);
}

pub fn captureHiddenF32(ctx: *Ctx, h_f32: [*]const f32, d_cap: [*]f32, m: i32, h: i32, cap_idx: i32, num_caps: i32) void {
    mc.orlm_muse_capture_hidden_f32(asMuseCtx(ctx), h_f32, d_cap, m, h, cap_idx, num_caps);
}

pub fn dflashF16MatmulF32(ctx: *Ctx, w_f16: *const anyopaque, x_f32: [*]const f32, y_f32: [*]f32, m: i32, n: i32, k: i32) void {
    mc.orlm_dflash_f16_matmul_f32(asMuseCtx(ctx), w_f16, x_f32, y_f32, m, n, k);
}

pub fn dflashF16MatmulScratch(ctx: *Ctx, w_f16: *const anyopaque, x_f32: [*]const f32, y_f32: [*]f32, scratch_f16: ?*anyopaque, scratch_bytes: usize, m: i32, n: i32, k: i32) void {
    mc.orlm_dflash_f16_matmul_f32_scratch(asMuseCtx(ctx), w_f16, x_f32, y_f32, scratch_f16, scratch_bytes, m, n, k);
}

pub fn dflashGroupedConvF32(ctx: *Ctx, x_f32: [*]const f32, delta_f32: [*]const f32, base_f32: [*]const f32, out_f32: [*]f32, b: i32, h: i32, taps: i32, group_size: i32, side: i32) void {
    mc.orlm_dflash_grouped_conv_f32(asMuseCtx(ctx), x_f32, delta_f32, base_f32, out_f32, b, h, taps, group_size, side);
}

pub fn dflashInjectKvWrite(ctx: *Ctx, kv_f32: [*]const f32, k_norm_w: [*]const f32, k_cache_f16: *anyopaque, v_cache_f16: *anyopaque, m: i32, n_kv_heads: i32, head_dim: i32, swa_cap: i32, rope_theta: f32, rms_eps: f32, pos_start: i32, d_pos_meta: ?[*]const i32) void {
    mc.orlm_dflash_inject_kv_write(asMuseCtx(ctx), kv_f32, k_norm_w, k_cache_f16, v_cache_f16, m, n_kv_heads, head_dim, swa_cap, rope_theta, rms_eps, pos_start, d_pos_meta);
}

pub fn dflashBlockQkvPrep(ctx: *Ctx, qkv_f32: [*]const f32, q_norm_w: [*]const f32, k_norm_w: [*]const f32, q_out_f32: [*]f32, blk_k_f16: *anyopaque, blk_v_f16: *anyopaque, b: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32, rope_theta: f32, rms_eps: f32, pos_start: i32, d_pos_meta: ?[*]const i32) void {
    mc.orlm_dflash_block_qkv_prep(asMuseCtx(ctx), qkv_f32, q_norm_w, k_norm_w, q_out_f32, blk_k_f16, blk_v_f16, b, n_heads, n_kv_heads, head_dim, rope_theta, rms_eps, pos_start, d_pos_meta);
}

pub fn dflashBlockAttnF32(ctx: *Ctx, q_f32: [*]const f32, ctx_k_f16: *const anyopaque, ctx_v_f16: *const anyopaque, blk_k_f16: *const anyopaque, blk_v_f16: *const anyopaque, out_f32: [*]f32, b: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32, swa_cap: i32, ctx_pos_end: i32, d_pos_meta: ?[*]const i32) void {
    mc.orlm_dflash_block_attn_f32(asMuseCtx(ctx), q_f32, ctx_k_f16, ctx_v_f16, blk_k_f16, blk_v_f16, out_f32, b, n_heads, n_kv_heads, head_dim, swa_cap, ctx_pos_end, d_pos_meta);
}

pub fn dflashLmHeadTopk16(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f32: [*]const f32, d_cand_ids: [*]i32, d_unary_logits: [*]f32, d_scratch_val: [*]f32, d_scratch_id: [*]i32, n_slots: i32, vocab_size: i32, h: i32) void {
    mc.orlm_dflash_lm_head_topk16_q4_g256(asMuseCtx(ctx), w_packed, w_so, x_f32, d_cand_ids, d_unary_logits, d_scratch_val, d_scratch_id, n_slots, vocab_size, h);
}

pub fn dflashLmHeadTopk16F16(ctx: *Ctx, w_packed: [*]const u8, w_so: *const anyopaque, x_f16: *const anyopaque, d_cand_ids: [*]i32, d_unary_logits: [*]f32, d_scratch_val: [*]f32, d_scratch_id: [*]i32, n_slots: i32, vocab_size: i32, h: i32) void {
    mc.orlm_dflash_lm_head_topk16_q4_g256_f16(asMuseCtx(ctx), w_packed, w_so, x_f16, d_cand_ids, d_unary_logits, d_scratch_val, d_scratch_id, n_slots, vocab_size, h);
}

pub fn dflashSelectPath(ctx: *Ctx, pred_cb_f16: *const anyopaque, succ_cb_f16: *const anyopaque, gate_f32: [*]const f32, d_cand_ids: [*]const i32, d_unary_logits: [*]const f32, d_anchor_id: [*]const i32, d_uniforms: ?[*]const f32, d_draft_tokens: [*]i32, d_q_probs: ?[*]f32, n_slots: i32, top_k: i32, rank: i32, temperature: f32) void {
    mc.orlm_dflash_select_path(asMuseCtx(ctx), pred_cb_f16, succ_cb_f16, gate_f32, d_cand_ids, d_unary_logits, d_anchor_id, d_uniforms, d_draft_tokens, d_q_probs, n_slots, top_k, rank, temperature);
}
