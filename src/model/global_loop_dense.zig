const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const loop_block = @import("loop_block.zig");

/// Pure-functional Dense (`!cfg.is_qwen4`, e.g. Qwen3.8-27B-FP8 `[48..64)`) Read-Only Global Review ops.
/// Reuses 100% existing Volta CUDA kernels (zero new CUDA kernels required):
///   - `orlm_rmsnorm` for pre-attn, post-attn, and final output norms (`d = hidden_size = 5120`)
///   - `orlm_loop_entry_cond` with `hc_count=1` as scaled residual add: `x_cur = x_cur + delta * scale[0]`
///   - `orlm_fp8_b128_gate_up_swiglu` / BF16 SwiGLU + `ops.linearDecode` for Dense FFN
///   - `loop_block.applyPass1Lora` for rank-r BF16 attn/mlp LoRA adapters
pub fn prepareAttnInputDense(
    self: *const types.Engine,
    st: *types.GpuStage,
    lw: types.LayerWeights,
) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    try cuda.check(cuda.c.orlm_rmsnorm(
        st.cuda_ctx,
        st.d_x_cur,
        lw.attn_norm,
        st.d_hc_sub,
        null,
        null,
        1,
        n_embd,
        self.cfg.rms_eps,
    ));
}

pub fn runReviewLayerMlpDense(
    self: *types.Engine,
    st: *types.GpuStage,
    lw: types.LayerWeights,
    ad: *const loop_block.LoopLayerAdapter,
    lora_r: i32,
) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const n_ff: i32 = @intCast(self.local_cfg.feed_forward_length);
    const eps = self.cfg.rms_eps;

    // 1. Attention Pass-1 LoRA + scaled residual add: d_x_cur += ad.attn_scale[0] * (d_delta + LoRA(d_hc_sub))
    try loop_block.applyPass1Lora(st, st.d_hc_sub, ad.attn_lora_a, ad.attn_lora_b, st.d_delta, 1, n_embd, lora_r);
    try cuda.check(cuda.c.orlm_loop_entry_cond(st.cuda_ctx, st.d_delta, st.d_x_cur, ad.attn_scale, st.d_x_cur, 1, 1, n_embd));

    // 2. Post-attention RMSNorm -> d_x_norm [1, hidden_size]
    try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, lw.post_attn_norm, st.d_x_norm, null, null, 1, n_embd, eps));

    // 3. Dense SwiGLU FFN -> d_delta (add_to_dst = 0 so MLP LoRA & mlp_scale apply cleanly!)
    if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
        try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
            st.cuda_ctx,
            @ptrCast(lw.ffn_gate.ptr),
            lw.ffn_gate.scales_ptr.?,
            @ptrCast(lw.ffn_up.ptr),
            lw.ffn_up.scales_ptr.?,
            st.d_x_norm,
            st.d_ffn_gate,
            1,
            n_ff,
            n_embd,
        ));
    } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_BF16 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_BF16) {
        try ops.linearDecode(st, lw.ffn_gate, null, st.d_x_norm, st.d_ffn_gate, 1, 0);
        try ops.linearDecode(st, lw.ffn_up, null, st.d_x_norm, st.d_ffn_up, 1, 0);
        try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, null, 1, n_ff));
    } else {
        const need_q8 = !self.is_fp8_model;
        if (need_q8) try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, st.d_x_norm, st.d_x_q8_1, 1, n_embd));
        try ops.linearDecode(st, lw.ffn_gate, if (need_q8) st.d_x_q8_1 else null, st.d_x_norm, st.d_ffn_gate, 1, 0);
        try ops.linearDecode(st, lw.ffn_up, if (need_q8) st.d_x_q8_1 else null, st.d_x_norm, st.d_ffn_up, 1, 0);
        try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, if (need_q8) st.d_ffn_q8_1 else null, 1, n_ff));
    }
    const down_q8: ?*anyopaque = if (!self.is_fp8_model) st.d_ffn_q8_1 else null;
    try ops.linearDecode(st, lw.ffn_down, down_q8, st.d_ffn_gate, st.d_delta, 1, 0);
}

pub fn finishReviewLayerMlpDense(
    self: *const types.Engine,
    st: *types.GpuStage,
    ad: *const loop_block.LoopLayerAdapter,
    lora_r: i32,
) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    try loop_block.applyPass1Lora(st, st.d_x_norm, ad.mlp_lora_a, ad.mlp_lora_b, st.d_delta, 1, n_embd, lora_r);
    try cuda.check(cuda.c.orlm_loop_entry_cond(st.cuda_ctx, st.d_delta, st.d_x_cur, ad.mlp_scale, st.d_x_cur, 1, 1, n_embd));
}

pub fn projectFinalLogitsDense(
    self: *const types.Engine,
    st: *types.GpuStage,
    out_norm: [*]const f32,
    lm_head: types.GpuTensor,
    logit_row: usize,
    vocab_stride: usize,
) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_loop_h1, out_norm, st.d_x_norm, null, null, 1, n_embd, self.cfg.rms_eps));
    const q8_ptr: ?*anyopaque = if (lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and lm_head.qtype != cuda.c.ORLM_TYPE_BF16) blk: {
        try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, st.d_x_norm, st.d_x_q8_1, 1, n_embd));
        break :blk st.d_x_q8_1;
    } else null;
    try ops.linearDecode(st, lm_head, q8_ptr, st.d_x_norm, st.d_logits + logit_row * vocab_stride, 1, 0);
}
