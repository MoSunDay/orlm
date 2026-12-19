const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const profile_json = @import("profile_json.zig");

/// Decode shared expert: `overwrite=true` initializes `st.d_delta` directly (zero cudaMemset!),
/// while `overwrite=false` accumulates onto existing `st.d_delta`.
fn runSharedExpertDecode(
    st: *types.GpuStage,
    moe: types.MoeWeights,
    x_f32: [*]const f32,
    M: i32,
    n_embd: i32,
    n_shared: i32,
    fused_router_sg: bool,
    overwrite: bool,
) !void {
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
    } else if (moe.shared_gate.qtype == cuda.c.ORLM_TYPE_INT4_G32 and moe.shared_up.qtype == cuda.c.ORLM_TYPE_INT4_G32) {
        try cuda.check(cuda.c.orlm_int4_g32_gate_up_swiglu(
            st.cuda_ctx,
            @ptrCast(moe.shared_gate.ptr),
            @ptrCast(moe.shared_gate.scales_ptr.?),
            @ptrCast(moe.shared_up.ptr),
            @ptrCast(moe.shared_up.scales_ptr.?),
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
        const rc = if (overwrite)
            cuda.c.orlm_fp8_b128_gemv_gated_write(
                st.cuda_ctx,
                @ptrCast(moe.shared_down.ptr),
                moe.shared_down.scales_ptr.?,
                st.d_ffn_gate,
                st.d_shared_gate_logit,
                st.d_delta,
                M,
                n_embd,
                n_shared,
            )
        else
            cuda.c.orlm_fp8_b128_gemv_gated_add(
                st.cuda_ctx,
                @ptrCast(moe.shared_down.ptr),
                moe.shared_down.scales_ptr.?,
                st.d_ffn_gate,
                st.d_shared_gate_logit,
                st.d_delta,
                M,
                n_embd,
                n_shared,
            );
        try cuda.check(rc);
    } else if (moe.shared_down.qtype == cuda.c.ORLM_TYPE_BF16 and (n_shared & 511) == 0) {
        const rc = if (overwrite)
            cuda.c.orlm_bf16_gemv_gated_write(
                st.cuda_ctx,
                @ptrCast(@alignCast(moe.shared_down.ptr)),
                st.d_ffn_gate,
                st.d_shared_gate_logit,
                st.d_delta,
                M,
                n_embd,
                n_shared,
            )
        else
            cuda.c.orlm_bf16_gemv_gated_add(
                st.cuda_ctx,
                @ptrCast(@alignCast(moe.shared_down.ptr)),
                st.d_ffn_gate,
                st.d_shared_gate_logit,
                st.d_delta,
                M,
                n_embd,
                n_shared,
            );
        try cuda.check(rc);
    } else {
        try ops.linearDecode(st, moe.shared_down, null, st.d_ffn_gate, st.d_shared_out, M, 0);
        const rc = if (overwrite)
            cuda.c.orlm_shared_expert_write(st.cuda_ctx, st.d_shared_out, st.d_shared_gate_logit, st.d_delta, M, n_embd)
        else
            cuda.c.orlm_shared_expert_add(st.cuda_ctx, st.d_shared_out, st.d_shared_gate_logit, st.d_delta, M, n_embd);
        try cuda.check(rc);
    }
}

/// Run Qwen4 MoE (256-expert FP8 Block-128 Top-8 + Gated Shared Expert) -> st.d_delta [M, n_embd]!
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
    const n_inter: i32 = @intCast(self.local_cfg.moe_intermediate_size);
    const n_shared: i32 = @intCast(self.local_cfg.shared_expert_intermediate_size);

    const prof_here = self.prof_enabled and !self.prof_in_mtp;
    var tp: i64 = 0;
    if (prof_here) {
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
    if (prof_here) {
        ops.profMark(self, st, &self.prof_us_moe_router, &tp);
        if (!is_prefill) {
            const total_mk: usize = @intCast(M * top_k);
            if (total_mk > 0 and total_mk <= 128) {
                const p_ids: [*]i32 = @ptrCast(@alignCast(st.h_verify_pinned));
                cuda.d2h(st.cuda_ctx, @ptrCast(p_ids), @ptrCast(st.d_moe_topk_ids), total_mk * @sizeOf(i32)) catch {};
                const hc = profile_json.countMoeHistogram(p_ids[0..total_mk]);
                self.prof_moe_calls += 1;
                self.prof_moe_n_uniq_sum += hc.n_uniq;
                self.prof_moe_c1_sum += hc.c1;
                self.prof_moe_c2_sum += hc.c2;
                self.prof_moe_c3p_sum += hc.c3p;
                tp = std.time.microTimestamp();
            }
        }
    }

    // 2. Prefill path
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
        ops.profMark(self, st, &self.prof_us_moe_fp8, &tp);

        try ops.linearPrefillSync(st, moe.shared_gate, x_f16, st.d_ffn_gate, M, 0);
        try ops.linearPrefillSync(st, moe.shared_up, x_f16, st.d_ffn_up, M, 0);
        try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, null, st.d_x_f16, null, M, n_shared));
        try ops.linearPrefillSync(st, moe.shared_down, st.d_x_f16, st.d_shared_out, M, 0);
        try ops.linearPrefillSync(st, moe.shared_expert_gate, x_f16, st.d_shared_gate_logit, M, 0);
        try cuda.check(cuda.c.orlm_shared_expert_add(st.cuda_ctx, st.d_shared_out, st.d_shared_gate_logit, st.d_delta, M, n_embd));
        ops.profMark(self, st, &self.prof_us_moe_shared, &tp);
        return;
    }

    // 3. Fast decode v2: shared_expert overwrites st.d_delta (zero cudaMemset!),
    //    then moe_decode_v2 accumulates routed experts via fused weighted atomicAdd!
    const use_moe_v2 = !self.deterministic_moe and (n_inter == 256 or n_inter == 512) and ((n_embd & 511) == 0);
    if (use_moe_v2) {
        try runSharedExpertDecode(st, moe, x_f32, M, n_embd, n_shared, fused_router_sg, true);
        if (prof_here) ops.profMark(self, st, &self.prof_us_moe_shared, &tp);

        try cuda.check(cuda.c.orlm_moe_fp8_b128_decode_v2(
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
            st.d_moe_meta,
            M,
            top_k,
            n_inter,
            n_embd,
            1,
        ));
        if (prof_here) ops.profMark(self, st, &self.prof_us_moe_fp8, &tp);
    } else {
        // Deterministic fallback (--deterministic-moe or non-256/512 n_inter)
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
        if (prof_here) ops.profMark(self, st, &self.prof_us_moe_fp8, &tp);

        try runSharedExpertDecode(st, moe, x_f32, M, n_embd, n_shared, fused_router_sg, false);
        if (prof_here) ops.profMark(self, st, &self.prof_us_moe_shared, &tp);
    }
}
