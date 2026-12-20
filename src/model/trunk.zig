const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const qsa_pool = @import("../cache/qsa_pool.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const salt_cache = @import("../cache/salt/root.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const hyper_conn = @import("hyper_conn.zig");
const attention = @import("attention.zig");
const moe = @import("moe.zig");
const loop_block = @import("loop_block.zig");
const trunk_exec = @import("trunk_exec.zig");
const tp_comm = @import("tp_comm.zig");
const dynareason_bank = @import("dynareason_bank.zig");

pub const PleSplitMode = enum { full, pre_ple, post_ple };

pub fn runLayerAttn(
    self: *types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    lw: types.LayerWeights,
    eff_recr_idx: usize,
    eff_attn_idx: usize,
    qsa_reuse_topb: ?[*]const i32,
    qsa_save_topb: ?[*]i32,
    pass1_adapter: ?*const loop_block.LoopLayerAdapter,
    M: i32,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    n_replay_dev: ?[*]const i32,
    attn_tier: usize,
    is_prefill: bool,
    need_q8: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    h_norm_ready: *bool,
    inline_tp_ar: bool,
) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const h_k: i32 = @intCast(self.local_cfg.ssm_group_count);
    const h_v: i32 = @intCast(self.local_cfg.ssm_time_step_rank);
    const d_state: i32 = @intCast(self.local_cfg.ssm_state_size);
    const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
    const eps = self.cfg.rms_eps;
    const gate_sigmoid: c_int = if (self.cfg.gdn_gate_sigmoid) 1 else 0;
    const slot = &st.rs_slot;
    const n_attn_layers: i32 = @intCast(st.main_kv.n_layers);

    var tp_l: i64 = 0;
    if (self.prof_enabled) {
        cuda.sync(st.cuda_ctx) catch {};
        tp_l = std.time.microTimestamp();
    }
    var sub_f32: [*]const f32 = st.d_x_norm;
    var sub_f16: *const anyopaque = st.d_x_f16;
    if (self.cfg.is_qwen4) {
        try hyper_conn.hcMix(self, st, lw.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, h_norm_ready.*);
        h_norm_ready.* = false;
        sub_f32 = st.d_hc_sub;
        sub_f16 = st.d_hc_sub_f16;
        ops.profMark(self, st, &self.prof_us_hc, &tp_l);
    } else {
        try cuda.check(cuda.c.orlm_rmsnorm(
            st.cuda_ctx,
            st.d_x_cur,
            lw.attn_norm,
            st.d_x_norm,
            if (is_prefill) st.d_x_f16 else null,
            if (need_q8) st.d_x_q8_1 else null,
            M,
            n_embd,
            eps,
        ));
    }

    if (lw.is_recurrent) {
        if (is_prefill) {
            try ops.prefetchDequant(st, lw.attn_qkv, 0);
            try ops.prefetchDequant(st, lw.attn_gate, 1);
            try ops.gemmPrefetched(st, lw.attn_qkv, 0, sub_f16, st.d_q_full, M, 0);
            try ops.prefetchDequant(st, lw.ssm_alpha, 0);
            try ops.gemmPrefetched(st, lw.attn_gate, 1, sub_f16, st.d_gate, M, 0);
            try ops.prefetchDequant(st, lw.ssm_beta, 1);
            try ops.gemmPrefetched(st, lw.ssm_alpha, 0, sub_f16, st.d_k, M, 0);
            try ops.prefetchDequant(st, lw.ssm_out, 0);
            try ops.gemmPrefetched(st, lw.ssm_beta, 1, sub_f16, st.d_v, M, 0);

            try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
                st.cuda_ctx,
                st.d_q_full,
                lw.ssm_conv1d,
                recurrent_slot.convPtrSlot(slot, slot_idx, eff_recr_idx),
                st.d_q_rot,
                M,
                conv_dim,
                @intCast(self.cfg.ssm_conv_kernel),
                1,
            ));

            try cuda.check(cuda.c.orlm_gdn_prefill_chunked(
                st.cuda_ctx,
                st.d_q_rot,
                st.d_gate,
                st.d_k,
                st.d_v,
                lw.ssm_dt_bias,
                lw.ssm_a,
                lw.ssm_norm,
                recurrent_slot.ssmPtrSlot(slot, slot_idx, eff_recr_idx),
                st.d_attn_out,
                st.d_attn_out_f16,
                st.d_gdn_ws,
                st.d_gdn_ws_bytes,
                M,
                h_k,
                h_v,
                d_state,
                eps,
                self.gdn_head_grouped,
                gate_sigmoid,
            ));

            try ops.gemmPrefetched(st, lw.ssm_out, 0, st.d_attn_out_f16, st.d_delta, M, 0);
        } else {
            const xq = if (need_q8) st.d_x_q8_1 else null;
            // Zero-copy speculative save: write attn_qkv directly to qkv_save_ptr when gdn_save_pending!=0,
            // and conv1d_silu leaves conv_state untouched (update_state=0) so commit updates it in-place!
            const qkv_dst: [*]f32 = if (gdn_save_pending != 0)
                st.d_tmp_qkv_save + eff_recr_idx * types.MAX_VERIFY_M * @as(usize, @intCast(conv_dim))
            else
                st.d_q_full;
            if (lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_BF16 and
                lw.attn_gate.qtype == cuda.c.ORLM_TYPE_BF16 and
                lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16 and
                lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16 and
                (lw.attn_qkv.n_cols & 511) == 0)
            {
                try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                    st.cuda_ctx,
                    sub_f32,
                    @ptrCast(@alignCast(lw.attn_qkv.ptr)),
                    qkv_dst,
                    lw.attn_qkv.n_rows,
                    @ptrCast(@alignCast(lw.attn_gate.ptr)),
                    st.d_gate,
                    lw.attn_gate.n_rows,
                    @ptrCast(@alignCast(lw.ssm_alpha.ptr)),
                    st.d_k,
                    lw.ssm_alpha.n_rows,
                    @ptrCast(@alignCast(lw.ssm_beta.ptr)),
                    st.d_v,
                    lw.ssm_beta.n_rows,
                    M,
                    lw.attn_qkv.n_cols,
                ));
            } else if (M >= 4 and
                (lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_BF16) and
                (lw.attn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.attn_gate.qtype == cuda.c.ORLM_TYPE_BF16) and
                (lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16) and
                (lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16) and
                (lw.attn_qkv.n_cols & 127) == 0 and lw.attn_qkv.n_cols <= 4096)
            {
                try cuda.check(cuda.c.orlm_fp8_bf16_wmma_multi4(
                    st.cuda_ctx,
                    sub_f32,
                    lw.attn_qkv.ptr,
                    lw.attn_qkv.scales_ptr,
                    qkv_dst,
                    lw.attn_qkv.n_rows,
                    lw.attn_gate.ptr,
                    lw.attn_gate.scales_ptr,
                    st.d_gate,
                    lw.attn_gate.n_rows,
                    lw.ssm_alpha.ptr,
                    lw.ssm_alpha.scales_ptr,
                    st.d_k,
                    lw.ssm_alpha.n_rows,
                    lw.ssm_beta.ptr,
                    lw.ssm_beta.scales_ptr,
                    st.d_v,
                    lw.ssm_beta.n_rows,
                    M,
                    lw.attn_qkv.n_cols,
                ));
            } else if (lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                lw.attn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16 and
                lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16 and
                (lw.attn_qkv.n_cols & 511) == 0)
            {
                try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
                    st.cuda_ctx,
                    sub_f32,
                    @ptrCast(lw.attn_qkv.ptr),
                    lw.attn_qkv.scales_ptr.?,
                    qkv_dst,
                    lw.attn_qkv.n_rows,
                    @ptrCast(lw.attn_gate.ptr),
                    lw.attn_gate.scales_ptr.?,
                    st.d_gate,
                    lw.attn_gate.n_rows,
                    null,
                    null,
                    null,
                    0,
                    M,
                    lw.attn_qkv.n_cols,
                ));
                try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                    st.cuda_ctx,
                    sub_f32,
                    @ptrCast(@alignCast(lw.ssm_alpha.ptr)),
                    st.d_k,
                    lw.ssm_alpha.n_rows,
                    @ptrCast(@alignCast(lw.ssm_beta.ptr)),
                    st.d_v,
                    lw.ssm_beta.n_rows,
                    null,
                    null,
                    0,
                    null,
                    null,
                    0,
                    M,
                    lw.ssm_alpha.n_cols,
                ));
            } else {
                try ops.linearDecode(st, lw.attn_qkv, xq, sub_f32, qkv_dst, M, 0);
                try ops.linearDecode(st, lw.attn_gate, xq, sub_f32, st.d_gate, M, 0);
                try ops.linearDecode(st, lw.ssm_alpha, xq, sub_f32, st.d_k, M, 0);
                try ops.linearDecode(st, lw.ssm_beta, xq, sub_f32, st.d_v, M, 0);
            }
            ops.profMark(self, st, &self.prof_us_gdn_proj, &tp_l);

            try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
                st.cuda_ctx,
                qkv_dst,
                lw.ssm_conv1d,
                recurrent_slot.convPtrSlot(slot, slot_idx, eff_recr_idx),
                st.d_q_rot,
                M,
                conv_dim,
                @intCast(self.cfg.ssm_conv_kernel),
                if (gdn_save_pending != 0) 0 else 1,
            ));

            var rep = recurrent_slot.replayArgsPingPong(
                slot,
                eff_recr_idx,
                if (n_replay_dev != null) 0 else gdn_n_replay,
                gdn_save_pending,
                gdn_pend_phase,
            );
            rep.n_replay_dev = n_replay_dev;
            const rep_ptr: ?*const cuda.GdnReplay = if (n_replay_dev != null or gdn_n_replay > 0 or gdn_save_pending != 0) &rep else null;
            try cuda.check(cuda.c.orlm_gdn_decode_fused(
                st.cuda_ctx,
                st.d_q_rot,
                st.d_gate,
                st.d_k,
                st.d_v,
                lw.ssm_dt_bias,
                lw.ssm_a,
                lw.ssm_norm,
                recurrent_slot.ssmPtrSlot(slot, slot_idx, eff_recr_idx),
                st.d_attn_out,
                if (need_q8) st.d_x_q8_1 else null,
                M,
                h_k,
                h_v,
                d_state,
                eps,
                self.gdn_head_grouped,
                gate_sigmoid,
                rep_ptr,
            ));
            ops.profMark(self, st, &self.prof_us_gdn_core, &tp_l);

            try ops.linearDecode(st, lw.ssm_out, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, M, 0);
            ops.profMark(self, st, &self.prof_us_gdn_proj, &tp_l);
        }
    } else {
        const qsa_k_ptr: ?*anyopaque = if (lw.qsa.present) qsa_pool.layerPtrSlot(&st.qsa_k_comp.?, slot_idx, lw.qsa.qsa_idx) else null;
        try attention.runFullAttention(
            self,
            st,
            slot_idx,
            lw,
            sub_f32,
            sub_f16,
            if (need_q8) st.d_x_q8_1 else null,
            st.main_kv.dev_ptr,
            @intCast(eff_attn_idx),
            n_attn_layers,
            st.d_page_table + slot_idx * types.MAX_PAGES_PER_CTX,
            qsa_k_ptr,
            qsa_reuse_topb,
            qsa_save_topb,
            M,
            if (pos_dev != null) 0 else pos_start,
            pos_dev,
            attn_tier,
            is_prefill,
            need_q8,
            gdn_save_pending,
            true,
        );
        if (is_prefill) {
            ops.profMark(self, st, &self.prof_us_attn_core, &tp_l);
        } else if (self.prof_enabled) {
            tp_l = std.time.microTimestamp();
        }
    }

    if (pass1_adapter) |ad| {
        try loop_block.applyPass1Lora(st, sub_f32, ad.attn_lora_a, ad.attn_lora_b, st.d_delta, M, n_embd, @intCast(self.loop.lora_rank));
    }
    if (inline_tp_ar) {
        try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_delta, M, n_embd, false);
    }
}

pub fn finishLayerMlpHc(
    self: *types.Engine,
    st: *types.GpuStage,
    lw: types.LayerWeights,
    pass1_adapter: ?*const loop_block.LoopLayerAdapter,
    M: i32,
    is_prefill: bool,
    h_norm_ready: *bool,
    fuse_next_norm_w: ?[*]const f32,
) !void {
    var tp_l: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
    if (pass1_adapter) |ad| {
        try hyper_conn.hcCombineScaled(self, st, lw.mlp_hc, st.d_x_cur, st.d_delta, st.d_x_norm, ad.mlp_scale, M, is_prefill);
        h_norm_ready.* = false;
    } else {
        try hyper_conn.hcCombine(self, st, lw.mlp_hc, st.d_x_cur, st.d_delta, st.d_x_norm, fuse_next_norm_w, if (fuse_next_norm_w != null) st.d_x_norm else null, M, is_prefill);
        h_norm_ready.* = (fuse_next_norm_w != null);
    }
    ops.profMark(self, st, &self.prof_us_hc, &tp_l);
}

pub fn runLayerMlp(
    self: *types.Engine,
    st: *types.GpuStage,
    lw: types.LayerWeights,
    pass1_adapter: ?*const loop_block.LoopLayerAdapter,
    M: i32,
    is_prefill: bool,
    need_q8: bool,
    h_norm_ready: *bool,
    fuse_next_norm_w: ?[*]const f32,
    inline_tp_ar: bool,
    defer_tp_ar: bool,
) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const n_ff: i32 = @intCast(self.local_cfg.feed_forward_length);
    const eps = self.cfg.rms_eps;
    const tp_split_out = inline_tp_ar or defer_tp_ar;
    var tp_l: i64 = 0;
    if (self.prof_enabled) {
        cuda.sync(st.cuda_ctx) catch {};
        tp_l = std.time.microTimestamp();
    }
    if (self.cfg.is_qwen4) {
        if (pass1_adapter) |ad| {
            try hyper_conn.hcCombineScaled(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, ad.attn_scale, M, is_prefill);
            try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, false);
        } else {
            try hyper_conn.hcCombine(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, if (!is_prefill) lw.mlp_hc.hc_norm else null, if (!is_prefill) st.d_x_norm else null, M, is_prefill);
            try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, !is_prefill);
        }
        ops.profMark(self, st, &self.prof_us_hc, &tp_l);
        try moe.runMoeBlock(self, st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, M, is_prefill);
        if (pass1_adapter) |ad| {
            try loop_block.applyPass1Lora(st, st.d_hc_sub, ad.mlp_lora_a, ad.mlp_lora_b, st.d_delta, M, n_embd, @intCast(self.loop.lora_rank));
        }
        if (inline_tp_ar) {
            try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_delta, M, n_embd, false);
        }
        if (!defer_tp_ar) {
            try finishLayerMlpHc(self, st, lw, pass1_adapter, M, is_prefill, h_norm_ready, fuse_next_norm_w);
        }
    } else {
        try cuda.check(cuda.c.orlm_add_rmsnorm(
            st.cuda_ctx,
            st.d_x_cur,
            st.d_delta,
            lw.post_attn_norm,
            st.d_x_norm,
            if (is_prefill) st.d_x_f16 else null,
            if (need_q8) st.d_x_q8_1 else null,
            M,
            n_embd,
            eps,
        ));
        if (is_prefill) {
            try ops.prefetchDequant(st, lw.ffn_gate, 0);
            try ops.prefetchDequant(st, lw.ffn_up, 1);
            try ops.gemmPrefetched(st, lw.ffn_gate, 0, st.d_x_f16, st.d_ffn_gate, M, 0);
            try ops.prefetchDequant(st, lw.ffn_down, 0);
            try ops.gemmPrefetched(st, lw.ffn_up, 1, st.d_x_f16, st.d_ffn_up, M, 0);
            try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, null, st.d_x_f16, null, M, n_ff));
            try ops.gemmPrefetched(st, lw.ffn_down, 0, st.d_x_f16, if (tp_split_out) st.d_delta else st.d_x_cur, M, if (tp_split_out) 0 else 1);
        } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            if (M >= 7 and M <= 8 and (n_embd & 127) == 0) {
                try ops.linearDecode(st, lw.ffn_gate, null, st.d_x_norm, st.d_ffn_gate, M, 0);
                try ops.linearDecode(st, lw.ffn_up, null, st.d_x_norm, st.d_ffn_up, M, 0);
                try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, null, M, n_ff));
            } else {
                try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(st.cuda_ctx, @ptrCast(lw.ffn_gate.ptr), lw.ffn_gate.scales_ptr.?, @ptrCast(lw.ffn_up.ptr), lw.ffn_up.scales_ptr.?, st.d_x_norm, st.d_ffn_gate, M, n_ff, n_embd));
            }
            try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, if (tp_split_out) st.d_delta else st.d_x_cur, M, if (tp_split_out) 0 else 1);
        } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_BF16 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_BF16) {
            if ((n_embd & 511) == 0) {
                try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                    st.cuda_ctx,
                    st.d_x_norm,
                    @ptrCast(@alignCast(lw.ffn_gate.ptr)),
                    st.d_ffn_gate,
                    n_ff,
                    @ptrCast(@alignCast(lw.ffn_up.ptr)),
                    st.d_ffn_up,
                    n_ff,
                    null,
                    null,
                    0,
                    null,
                    null,
                    0,
                    M,
                    n_embd,
                ));
            } else {
                try ops.linearDecode(st, lw.ffn_gate, null, st.d_x_norm, st.d_ffn_gate, M, 0);
                try ops.linearDecode(st, lw.ffn_up, null, st.d_x_norm, st.d_ffn_up, M, 0);
            }
            try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, null, M, n_ff));
            try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, if (tp_split_out) st.d_delta else st.d_x_cur, M, if (tp_split_out) 0 else 1);
        } else {
            const xq_ptr: ?*anyopaque = if (need_q8) st.d_x_q8_1 else null;
            const fq_ptr: ?*anyopaque = if (need_q8) st.d_ffn_q8_1 else null;
            const fused_rc = if (need_q8) cuda.c.orlm_qgemv_gate_up_swiglu(
                st.cuda_ctx,
                lw.ffn_gate.ptr,
                lw.ffn_gate.qtype,
                lw.ffn_up.ptr,
                lw.ffn_up.qtype,
                st.d_x_q8_1,
                st.d_x_norm,
                st.d_ffn_gate,
                st.d_ffn_q8_1,
                M,
                n_ff,
                n_embd,
            ) else @as(c_int, 1);
            if (fused_rc == 1) {
                try ops.linearDecode(st, lw.ffn_gate, xq_ptr, st.d_x_norm, st.d_ffn_gate, M, 0);
                try ops.linearDecode(st, lw.ffn_up, xq_ptr, st.d_x_norm, st.d_ffn_up, M, 0);
                try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, fq_ptr, M, n_ff));
            } else {
                try cuda.check(fused_rc);
            }
            try ops.linearDecode(st, lw.ffn_down, fq_ptr, st.d_ffn_gate, if (tp_split_out) st.d_delta else st.d_x_cur, M, if (tp_split_out) 0 else 1);
        }
        if (inline_tp_ar) {
            try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_x_cur, M, n_embd, true);
        }
        ops.profMark(self, st, &self.prof_us_ffn, &tp_l);
    }
}

pub fn canFuseLmHead(self: *const types.Engine) bool {
    const q = self.output_lm_head.qtype;
    return (q == cuda.c.ORLM_TYPE_FP8_B128 or q == cuda.c.ORLM_TYPE_BF16) and ((self.output_lm_head.n_cols & 511) == 0);
}

pub fn enqueueTrunkStage(
    self: *types.Engine,
    st: *types.GpuStage,
    s_idx: usize,
    ctx_opt: ?*salt_cache.SaltContext,
    slot_idx: usize,
    tokens: []const i32,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    n_replay_dev: ?[*]const i32,
    attn_tier: usize,
    ple_preloaded: bool,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    fused_probe: bool,
    think_end_id: i32,
    think_end_id_dev: ?[*]const i32,
) !void {
    return enqueueTrunkStageSplit(
        self,
        st,
        s_idx,
        ctx_opt,
        slot_idx,
        tokens,
        pos_start,
        pos_dev,
        n_replay_dev,
        attn_tier,
        ple_preloaded,
        compute_logits_rows,
        save_mtp_h,
        gdn_n_replay,
        gdn_save_pending,
        gdn_pend_phase,
        fused_probe,
        think_end_id,
        think_end_id_dev,
        false,
        .full,
    );
}

pub fn enqueueTrunkStageSplit(
    self: *types.Engine,
    st: *types.GpuStage,
    s_idx: usize,
    ctx_opt: ?*salt_cache.SaltContext,
    slot_idx: usize,
    tokens: []const i32,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    n_replay_dev: ?[*]const i32,
    attn_tier: usize,
    ple_preloaded: bool,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    fused_probe: bool,
    think_end_id: i32,
    think_end_id_dev: ?[*]const i32,
    embed_in_graph: bool,
    ple_split: PleSplitMode,
) !void {
    const M: i32 = @intCast(tokens.len);
    const is_prefill = (tokens.len > types.MAX_VERIFY_M) or (self.active_vision_prefill != null);
    const need_q8 = !is_prefill and !self.is_fp8_model;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const eps = self.cfg.rms_eps;
    const qsa_block_topk: usize = if (gguf.hasQsa(self.cfg)) self.cfg.indexer_budget / self.cfg.indexer_compress_ratio else 1;
    const is_tp = (self.parallel_mode == .tp);
    const has_loop_here = !is_tp and self.loop.present and self.loop.stage_idx == s_idx;
    const has_global_here = self.global_loop.present and (is_tp or self.global_loop.stage_idx == s_idx);
    var h_norm_ready: bool = false;
    const layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    if ((s_idx == 0 or is_tp) and ple_split != .post_ple) {
        if (embed_in_graph) {
            const emb_dst: [*]f32 = if (self.cfg.is_qwen4) st.d_hc_sub else st.d_x_cur;
            if (is_tp) {
                try tp_comm.embedLookupTpRank(self, st, st.d_tok_ids, emb_dst, M);
            } else {
                const te = self.token_embd.?;
                try cuda.check(cuda.c.orlm_embed_lookup(st.cuda_ctx, te.ptr, te.qtype, st.d_tok_ids, emb_dst, M, n_embd));
            }
        }
        if (self.cfg.is_qwen4 and st.layer_start == 0) {
            try cuda.check(cuda.c.orlm_hc_widen(st.cuda_ctx, st.d_hc_sub, st.d_x_cur, M, @intCast(self.cfg.hc_count), n_embd));
        }
    }

    const ple_il: usize = if (self.cfg.is_qwen4 and st.has_ple) @intCast(self.cfg.ple_layer_id) else st.layer_end;
    const loop_start: usize = if (ple_split == .post_ple) ple_il else st.layer_start;
    const loop_end: usize = if (ple_split == .pre_ple) ple_il else st.layer_end;

    for (loop_start..loop_end) |il| {
        const lw = layers[il];

        // Qwen4 PLE runs right before ple_layer_id's attention HC mix!
        if (self.cfg.is_qwen4 and self.ple.present and @as(i32, @intCast(il)) == self.cfg.ple_layer_id) {
            if (ple_preloaded) {
                try hyper_conn.runPleLayerGpu(self, st, slot_idx, M, is_prefill, gdn_save_pending);
            } else {
                try hyper_conn.runPleLayer(self, st, slot_idx, ctx_opt.?.tokens.items, tokens, pos_start, M, is_prefill, gdn_save_pending);
            }
            h_norm_ready = false;
        }

        // GLM-5.4 Loop: save H_in before entering loop_start (Pass 0)
        if (has_loop_here and il == self.loop.loop_start) {
            try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_loop_h0), @ptrCast(st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
        }
        // Round-2 Sparse Global Review: save last `compute_logits_rows` of H_{review_start} (CUDA Graph safe!)
        if (has_global_here and il == self.global_loop.review_start and compute_logits_rows > 0) {
            const gl_row_start = tokens.len - compute_logits_rows;
            try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h20_batch), @ptrCast(st.d_x_cur + gl_row_start * hc_dim), compute_logits_rows * hc_dim * @sizeOf(f32));
        }

        const in_loop_pass0 = has_loop_here and il >= self.loop.loop_start and il < self.loop.loop_end;
        const qsa_save_ptr: ?[*]i32 = if (in_loop_pass0 and !lw.is_recurrent and lw.qsa.present)
            st.d_loop_qsa_top_blocks + self.loop.loop_qsa_idx[il - self.loop.loop_start] * types.MAX_PREFILL_CHUNK * qsa_block_topk
        else
            null;

        const is_loop_end = has_loop_here and (il + 1 == self.loop.loop_end);
        const fuse_next = (!is_prefill and !is_loop_end and (il + 1 < st.layer_end) and !(self.ple.present and @as(i32, @intCast(il + 1)) == self.cfg.ple_layer_id));
        const next_nw: ?[*]const f32 = if (fuse_next) layers[il + 1].attn_hc.hc_norm else null;

        try runLayerAttn(self, st, slot_idx, lw, lw.recr_idx, lw.attn_idx, null, qsa_save_ptr, null, M, pos_start, pos_dev, n_replay_dev, attn_tier, is_prefill, need_q8, gdn_n_replay, gdn_save_pending, gdn_pend_phase, &h_norm_ready, is_tp);
        try runLayerMlp(self, st, lw, null, M, is_prefill, need_q8, &h_norm_ready, next_nw, is_tp, false);
        if (self.dynareason) |dr| {
            if (!self.cfg.is_qwen4) try dynareason_bank.applyLayerHook(dr, st.cuda_ctx, il, st.d_x_norm, st.d_x_cur, M);
        }

        // GLM-5.4 Loop Iteration 2: Pass-0 Gate -> Pass-1 Entry -> Layers [loop_start..loop_end) -> Pass-1 Gate!
        if (is_loop_end) {
            try loop_block.applyPass0Gate(self, st, st.d_loop_h0, st.d_x_cur, st.d_loop_h1, M, is_prefill);
            try loop_block.applyPass1Entry(self, st, st.d_loop_h1, st.d_x_cur, M, is_prefill);
            h_norm_ready = false;

            for (self.loop.loop_start..self.loop.loop_end) |lil| {
                const lk = lil - self.loop.loop_start;
                const llw = layers[lil];
                const reuse_ptr: ?[*]const i32 = if (!llw.is_recurrent and llw.qsa.present)
                    st.d_loop_qsa_top_blocks + self.loop.loop_qsa_idx[lk] * types.MAX_PREFILL_CHUNK * qsa_block_topk
                else
                    null;
                try runLayerAttn(self, st, slot_idx, llw, self.loop.loop_recr_idx[lk], self.loop.loop_attn_idx[lk], reuse_ptr, null, &self.loop.adapters[lk], M, pos_start, pos_dev, n_replay_dev, attn_tier, is_prefill, need_q8, gdn_n_replay, gdn_save_pending, gdn_pend_phase, &h_norm_ready, is_tp);
                try runLayerMlp(self, st, llw, &self.loop.adapters[lk], M, is_prefill, need_q8, &h_norm_ready, null, is_tp, false);
            }

            try loop_block.applyPass1Gate(self, st, st.d_loop_h1, st.d_x_cur, st.d_x_cur, M, is_prefill);
            h_norm_ready = false;
        }
    }

    // Terminal output on last stage (skip if dump-hidden temporarily truncated layer_end)!
    if (st.is_last and ple_split != .pre_ple and st.layer_end == self.cfg.block_count) {
        const lm_head = if (st.tp_weights) |tw| tw.output_lm_head else self.output_lm_head;
        const hc_mixer = if (st.tp_weights) |tw| tw.trunk_hc_mixer else self.trunk_hc_mixer;
        const out_norm = if (st.tp_weights) |tw| tw.output_norm else self.output_norm;
        if (self.cfg.is_qwen4) {
            // Pre-mixer HC hidden states [M, 8192] feed MTP!
            if (save_mtp_h) {
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_h_nextn_batch), @ptrCast(st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
            }
            // When save_mtp_h already copied all `tokens.len` rows to d_h_nextn_batch, reuse it directly (0 extra D2D!)
            if (has_global_here and compute_logits_rows > 0 and !(save_mtp_h and compute_logits_rows == tokens.len)) {
                const gl_row_start = tokens.len - compute_logits_rows;
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h40_batch), @ptrCast(st.d_x_cur + gl_row_start * hc_dim), compute_logits_rows * hc_dim * @sizeOf(f32));
            }
            if (compute_logits_rows > 0) {
                var tp_lm: i64 = 0;
                if (self.prof_enabled) {
                    cuda.sync(st.cuda_ctx) catch {};
                    tp_lm = std.time.microTimestamp();
                }
                const row_start = tokens.len - compute_logits_rows;
                const lm_m: i32 = @intCast(compute_logits_rows);
                const src_hc = st.d_x_cur + row_start * hc_dim;
                try hyper_conn.hcMix(self, st, hc_mixer, src_hc, st.d_x_norm, st.d_hc_sub, null, lm_m, false, false);
                ops.profMark(self, st, &self.prof_us_hc, &tp_lm);
                if (fused_probe and canFuseLmHead(self)) {
                    if (is_tp) {
                        try tp_comm.vocabParallelArgmaxProbeRank(&self.tp_ctx.?, st, lm_head, st.d_hc_sub, st.d_argmax_out, st.d_think_probe, lm_m, think_end_id, think_end_id_dev);
                    } else {
                        try cuda.check(cuda.c.orlm_lm_head_wmma_argmax_probe(st.cuda_ctx, lm_head.ptr, lm_head.scales_ptr, st.d_hc_sub, @ptrCast(st.d_logits), st.d_argmax_out, st.d_think_probe, null, lm_m, lm_head.n_rows, lm_head.n_cols, if (lm_head.qtype == cuda.c.ORLM_TYPE_FP8_B128) 1 else 0, 0, think_end_id, think_end_id_dev));
                    }
                } else {
                    try ops.linearDecode(st, lm_head, null, st.d_hc_sub, st.d_logits, lm_m, 0);
                }
                ops.profMark(self, st, &self.prof_us_lm_head, &tp_lm);
            }
        } else {
            if (has_global_here and compute_logits_rows > 0) {
                const gl_row_start = tokens.len - compute_logits_rows;
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h40_batch), @ptrCast(st.d_x_cur + gl_row_start * hc_dim), compute_logits_rows * hc_dim * @sizeOf(f32));
            }
            var tp_lm: i64 = 0;
            if (self.prof_enabled and compute_logits_rows > 0) {
                cuda.sync(st.cuda_ctx) catch {};
                tp_lm = std.time.microTimestamp();
            }
            const out_norm_dst = if (save_mtp_h) st.d_h_nextn_batch else st.d_x_norm;
            try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, out_norm.?, out_norm_dst, null, null, M, n_embd, eps));
            if (compute_logits_rows > 0) {
                const row_start = tokens.len - compute_logits_rows;
                const src_h = out_norm_dst + row_start * @as(usize, @intCast(n_embd));
                const lm_m: i32 = @intCast(compute_logits_rows);
                if (fused_probe and canFuseLmHead(self)) {
                    if (is_tp) {
                        try tp_comm.vocabParallelArgmaxProbeRank(&self.tp_ctx.?, st, lm_head, src_h, st.d_argmax_out, st.d_think_probe, lm_m, think_end_id, think_end_id_dev);
                    } else {
                        try cuda.check(cuda.c.orlm_lm_head_wmma_argmax_probe(st.cuda_ctx, lm_head.ptr, lm_head.scales_ptr, src_h, @ptrCast(st.d_logits), st.d_argmax_out, st.d_think_probe, null, lm_m, lm_head.n_rows, lm_head.n_cols, if (lm_head.qtype == cuda.c.ORLM_TYPE_FP8_B128) 1 else 0, 0, think_end_id, think_end_id_dev));
                    }
                } else {
                    if (lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                        try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, src_h, st.d_x_q8_1, lm_m, n_embd));
                    }
                    try ops.linearDecode(st, lm_head, st.d_x_q8_1, src_h, st.d_logits, lm_m, 0);
                }
                ops.profMark(self, st, &self.prof_us_lm_head, &tp_lm);
            }
        }
    }
}

pub const forwardTrunk = trunk_exec.forwardTrunk;
pub const forwardTrunkFused = trunk_exec.forwardTrunkFused;
pub const forwardTrunkMtp = trunk_exec.forwardTrunkMtp;
