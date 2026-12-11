const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");

/// Run Qwen4 MoE (256-expert FP8 Block-128 Top-8 + Gated Shared Expert BF16) -> st.d_delta [M, n_embd]!
pub fn runMoeBlock(
    self: *types.Engine,
    st: *types.GpuStage,
    moe: types.MoeWeights,
    x_f32: [*]const f32,
    x_f16: *const anyopaque,
    M: i32,
    is_prefill: bool,
) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const n_exp: i32 = @intCast(self.cfg.num_experts);
    const top_k: i32 = @intCast(self.cfg.num_experts_per_tok);
    const n_inter: i32 = @intCast(self.cfg.moe_intermediate_size);
    const n_shared: i32 = @intCast(self.cfg.shared_expert_intermediate_size);

    var tp: i64 = 0;
    if (self.prof_enabled) {
        cuda.sync(st.cuda_ctx) catch {};
        tp = std.time.microTimestamp();
    }

    // 1. Router logits (+ fused shared_expert_gate during decode!) -> Softmax Top-8
    const fused_router_sg = (!is_prefill and
        moe.router_gate.qtype == cuda.c.ORLM_TYPE_BF16 and
        moe.shared_expert_gate.qtype == cuda.c.ORLM_TYPE_BF16 and
        (n_embd & 7) == 0);
    if (is_prefill) {
        try ops.linearPrefillSync(st, moe.router_gate, x_f16, st.d_moe_logits, M, 0);
    } else if (fused_router_sg) {
        try cuda.check(cuda.c.orlm_moe_router_and_shared_gate(
            st.cuda_ctx,
            @ptrCast(@alignCast(moe.router_gate.ptr)),
            @ptrCast(@alignCast(moe.shared_expert_gate.ptr)),
            x_f32,
            st.d_moe_logits,
            st.d_shared_gate_logit,
            M,
            n_exp,
            n_embd,
        ));
    } else {
        try ops.linearDecode(st, moe.router_gate, null, x_f32, st.d_moe_logits, M, 0);
    }
    try cuda.check(cuda.c.orlm_moe_router_topk(st.cuda_ctx, st.d_moe_logits, st.d_moe_topk_ids, st.d_moe_topk_w, M, n_exp, top_k));
    ops.profMark(self, st, &self.prof_us_moe_router, &tp);

    // 2. Routed FP8 Block-128 Experts -> st.d_delta
    if (is_prefill) {
        try cuda.check(cuda.c.orlm_moe_fp8_b128_prefill(
            st.cuda_ctx,
            x_f32,
            moe.w_gate_all,
            moe.s_gate_all,
            moe.w_up_all,
            moe.s_up_all,
            moe.w_down_all,
            moe.s_down_all,
            st.d_moe_topk_ids,
            st.d_moe_topk_w,
            st.d_delta,
            st.d_gdn_ws,
            st.d_gdn_ws_bytes,
            M,
            n_exp,
            top_k,
            n_inter,
            n_embd,
        ));
    } else {
        try cuda.check(cuda.c.orlm_moe_fp8_b128_decode(
            st.cuda_ctx,
            x_f32,
            moe.w_gate_all,
            moe.s_gate_all,
            moe.w_up_all,
            moe.s_up_all,
            moe.w_down_all,
            moe.s_down_all,
            st.d_moe_topk_ids,
            st.d_moe_topk_w,
            st.d_delta,
            st.d_moe_inter,
            st.d_moe_down,
            st.d_moe_meta,
            M,
            top_k,
            n_inter,
            n_embd,
        ));
    }
    ops.profMark(self, st, &self.prof_us_moe_fp8, &tp);

    // 3. Shared Expert (BF16) * sigmoid(x @ shared_expert_gate^T) added into st.d_delta!
    if (is_prefill) {
        try ops.linearPrefillSync(st, moe.shared_gate, x_f16, st.d_ffn_gate, M, 0);
        try ops.linearPrefillSync(st, moe.shared_up, x_f16, st.d_ffn_up, M, 0);
        try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, null, st.d_x_f16, null, M, n_shared));
        try ops.linearPrefillSync(st, moe.shared_down, st.d_x_f16, st.d_shared_out, M, 0);
        try ops.linearPrefillSync(st, moe.shared_expert_gate, x_f16, st.d_shared_gate_logit, M, 0);
        try cuda.check(cuda.c.orlm_shared_expert_add(st.cuda_ctx, st.d_shared_out, st.d_shared_gate_logit, st.d_delta, M, n_embd));
    } else {
        if (moe.shared_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and moe.shared_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                st.cuda_ctx,
                @ptrCast(moe.shared_gate.ptr),
                moe.shared_gate.scales_ptr.?,
                @ptrCast(moe.shared_up.ptr),
                moe.shared_up.scales_ptr.?,
                x_f32,
                st.d_ffn_gate,
                M,
                n_shared,
                n_embd,
            ));
        } else {
            try cuda.check(cuda.c.orlm_bf16_gate_up_swiglu(
                st.cuda_ctx,
                @ptrCast(@alignCast(moe.shared_gate.ptr)),
                @ptrCast(@alignCast(moe.shared_up.ptr)),
                x_f32,
                st.d_ffn_gate,
                M,
                n_shared,
                n_embd,
            ));
        }
        if (!fused_router_sg) {
            try ops.linearDecode(st, moe.shared_expert_gate, null, x_f32, st.d_shared_gate_logit, M, 0);
        }
        if (moe.shared_down.qtype == cuda.c.ORLM_TYPE_FP8_B128 and (n_shared & 511) == 0) {
            try cuda.check(cuda.c.orlm_fp8_b128_gemv_gated_add(
                st.cuda_ctx,
                @ptrCast(moe.shared_down.ptr),
                moe.shared_down.scales_ptr.?,
                st.d_ffn_gate,
                st.d_shared_gate_logit,
                st.d_delta,
                M,
                n_embd,
                n_shared,
            ));
        } else if (moe.shared_down.qtype == cuda.c.ORLM_TYPE_BF16 and (n_shared & 511) == 0) {
            try cuda.check(cuda.c.orlm_bf16_gemv_gated_add(
                st.cuda_ctx,
                @ptrCast(@alignCast(moe.shared_down.ptr)),
                st.d_ffn_gate,
                st.d_shared_gate_logit,
                st.d_delta,
                M,
                n_embd,
                n_shared,
            ));
        } else {
            try ops.linearDecode(st, moe.shared_down, null, st.d_ffn_gate, st.d_shared_out, M, 0);
            try cuda.check(cuda.c.orlm_shared_expert_add(st.cuda_ctx, st.d_shared_out, st.d_shared_gate_logit, st.d_delta, M, n_embd));
        }
    }
    ops.profMark(self, st, &self.prof_us_moe_shared, &tp);
}
