const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const qsa_pool = @import("../cache/qsa_pool.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const hyper_conn = @import("hyper_conn.zig");
const attention = @import("attention.zig");
const moe = @import("moe.zig");
const mtp = @import("mtp.zig");
const tp_comm = @import("tp_comm.zig");

/// Map a device pointer belonging to `src_st` (scratch or rs_slot) to the identical slot on `dst_st`.
pub fn mapStagePtr(comptime T: type, src_st: *const types.GpuStage, dst_st: *const types.GpuStage, ptr: T) T {
    const p = @intFromPtr(ptr);
    const sb = @intFromPtr(src_st.scratch_base);
    if (p >= sb and p < sb + src_st.scratch_bytes) {
        return @ptrFromInt(@intFromPtr(dst_st.scratch_base) + (p - sb));
    }
    const rb = @intFromPtr(src_st.rs_slot.dev_base);
    const rs_span = src_st.rs_slot.n_slots * src_st.rs_slot.slot_stride;
    if (p >= rb and p < rb + rs_span) {
        return @ptrFromInt(@intFromPtr(dst_st.rs_slot.dev_base) + (p - rb));
    }
    return ptr;
}

/// Eager lockstep TP=2 MTP forward (Prefill catchup, d=0, or --no-cuda-graph).
pub fn forwardMtpTpEager(
    self: *types.Engine,
    tokens: []const i32,
    dev_tok_ids: ?[*]const i32,
    h_in_dev: [*]const f32,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    attn_tier: usize,
    h_out_dst: ?[*]f32,
    h_out_last_only: bool,
    compute_last_logits: bool,
    dev_argmax_dst: ?[*]i32,
    update_qsa_ring: bool,
) !void {
    const prev_in_mtp = self.prof_in_mtp;
    self.prof_in_mtp = true;
    defer self.prof_in_mtp = prev_in_mtp;

    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const pair = [_]*types.GpuStage{ st0, st1 };
    const tp = &self.tp_ctx.?;

    const d_tok1 = dev_tok_ids;
    const d_tok0 = if (dev_tok_ids) |p| mapStagePtr([*]const i32, st1, st0, p) else null;
    const h_ins = [_][*]const f32{ mapStagePtr([*]const f32, st1, st0, h_in_dev), h_in_dev };
    const pos_devs = [_]?[*]const i32{ if (pos_dev) |p| mapStagePtr([*]const i32, st1, st0, p) else null, pos_dev };
    const h_outs = [_]?[*]f32{ if (h_out_dst) |p| mapStagePtr([*]f32, st1, st0, p) else null, h_out_dst };
    const arg_dsts = [_]?[*]i32{ if (dev_argmax_dst) |p| mapStagePtr([*]i32, st1, st0, p) else null, dev_argmax_dst };

    const M: i32 = @intCast(tokens.len);
    const is_prefill = (tokens.len > types.MAX_VERIFY_M);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const n_ff: i32 = @intCast(self.local_cfg.feed_forward_length);
    const eps = self.cfg.rms_eps;

    try tp_comm.embedLookupTpPaired(self, tokens, d_tok0, d_tok1, st0.d_mtp_embd, st1.d_mtp_embd, true);

    if (self.mtp.is_qwen4) {
        const hc_count: i32 = @intCast(self.cfg.hc_count);
        for (pair, 0..) |st, r| {
            cuda.bindThread(st.cuda_ctx);
            const mw = st.tp_weights.?.mtp;
            try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_mtp_embd, mw.enorm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, null, M, n_embd, eps));
            if (is_prefill) try ops.linearPrefillSync(st, mw.fc_embedding, st.d_hc_sub_f16, st.d_mtp_e_proj, M, 0) else try ops.linearDecode(st, mw.fc_embedding, null, st.d_hc_sub, st.d_mtp_e_proj, M, 0);
            try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, h_ins[r], mw.hnorm, st.d_x_norm, if (is_prefill) st.d_x_f16 else null, null, M, @intCast(hc_dim), eps));
            if (is_prefill) try ops.linearPrefillSync(st, mw.fc_hidden, st.d_x_f16, st.d_mtp_h_proj, M * hc_count, 0) else try ops.linearDecode(st, mw.fc_hidden, null, st.d_x_norm, st.d_mtp_h_proj, M * hc_count, 0);
            try cuda.check(cuda.c.orlm_qwen4_mtp_add_embd(st.cuda_ctx, st.d_mtp_h_proj, st.d_mtp_e_proj, st.d_x_cur, M, hc_count, n_embd));
            try hyper_conn.hcMix(self, st, mw.layer.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, false);
            const mqsa: ?*anyopaque = if (mw.layer.qsa.present) qsa_pool.layerPtr(&st.mtp_qsa_k_comp.?, 0) else null;
            try attention.runFullAttention(self, st, 0, mw.layer, st.d_hc_sub, st.d_hc_sub_f16, null, st.mtp_kv.?.dev_ptr, 0, 1, st.d_mtp_page_table, mqsa, null, null, M, pos_start, pos_devs[r], attn_tier, is_prefill, false, 0, update_qsa_ring);
        }
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, M, n_embd, false);
        for (pair) |st| {
            cuda.bindThread(st.cuda_ctx);
            const lw = st.tp_weights.?.mtp.layer;
            try hyper_conn.hcCombine(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, if (!is_prefill) lw.mlp_hc.hc_norm else null, if (!is_prefill) st.d_x_norm else null, M, is_prefill);
            try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, !is_prefill);
            try moe.runMoeBlock(self, st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, M, is_prefill);
        }
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, M, n_embd, false);
        for (pair, 0..) |st, r| {
            cuda.bindThread(st.cuda_ctx);
            const mw = st.tp_weights.?.mtp;
            try hyper_conn.hcCombine(self, st, mw.layer.mlp_hc, st.d_x_cur, st.d_delta, st.d_x_norm, null, null, M, is_prefill);
            if (h_outs[r]) |dst| {
                const src = if (h_out_last_only) (st.d_x_cur + (tokens.len - 1) * hc_dim) else st.d_x_cur;
                const nb = (if (h_out_last_only) hc_dim else tokens.len * hc_dim) * @sizeOf(f32);
                try cuda.d2d(st.cuda_ctx, @ptrCast(dst), @ptrCast(src), nb);
            }
            if (compute_last_logits) try hyper_conn.hcMix(self, st, mw.hc_mixer, st.d_x_cur + (tokens.len - 1) * hc_dim, st.d_x_norm, st.d_hc_sub, null, 1, false, false);
        }
        if (compute_last_logits) {
            try runMtpLmHeadPaired(tp, st0, st1, st0.d_hc_sub, st1.d_hc_sub, arg_dsts[0], arg_dsts[1]);
        }
        return;
    }

    // Standard Qwen3.8 Dense MTP under TP=2
    for (pair, 0..) |st, r| {
        cuda.bindThread(st.cuda_ctx);
        const mw = st.tp_weights.?.mtp;
        try cuda.check(cuda.c.orlm_mtp_concat_norm(st.cuda_ctx, st.d_mtp_embd, mw.enorm, h_ins[r], mw.hnorm, st.d_mtp_concat_f32, if (is_prefill) st.d_mtp_concat_f16 else null, null, M, n_embd, eps));
        if (is_prefill) try ops.linearPrefillSync(st, mw.eh_proj, st.d_mtp_concat_f16, st.d_x_cur, M, 0) else try ops.linearDecode(st, mw.eh_proj, null, st.d_mtp_concat_f32, st.d_x_cur, M, 0);
        try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, mw.layer.attn_norm, st.d_x_norm, if (is_prefill) st.d_x_f16 else null, null, M, n_embd, eps));
        try attention.runFullAttention(self, st, 0, mw.layer, st.d_x_norm, st.d_x_f16, null, st.mtp_kv.?.dev_ptr, 0, 1, st.d_mtp_page_table, null, null, null, M, pos_start, pos_devs[r], attn_tier, is_prefill, false, 0, false);
    }
    try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, M, n_embd, false);
    for (pair) |st| {
        cuda.bindThread(st.cuda_ctx);
        const lw = st.tp_weights.?.mtp.layer;
        try cuda.check(cuda.c.orlm_add_rmsnorm(st.cuda_ctx, st.d_x_cur, st.d_delta, lw.post_attn_norm, st.d_x_norm, if (is_prefill) st.d_x_f16 else null, null, M, n_embd, eps));
        if (is_prefill) {
            try ops.linearPrefillSync(st, lw.ffn_gate, st.d_x_f16, st.d_ffn_gate, M, 0);
            try ops.linearPrefillSync(st, lw.ffn_up, st.d_x_f16, st.d_ffn_up, M, 0);
            try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, null, st.d_x_f16, null, M, n_ff));
            try ops.linearPrefillSync(st, lw.ffn_down, st.d_x_f16, st.d_delta, M, 0);
        } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(st.cuda_ctx, @ptrCast(lw.ffn_gate.ptr), lw.ffn_gate.scales_ptr.?, @ptrCast(lw.ffn_up.ptr), lw.ffn_up.scales_ptr.?, st.d_x_norm, st.d_ffn_gate, M, n_ff, n_embd));
            try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, st.d_delta, M, 0);
        } else {
            try cuda.check(cuda.c.orlm_int4_g32_gate_up_swiglu(st.cuda_ctx, @ptrCast(lw.ffn_gate.ptr), @ptrCast(lw.ffn_gate.scales_ptr.?), @ptrCast(lw.ffn_up.ptr), @ptrCast(lw.ffn_up.scales_ptr.?), st.d_x_norm, st.d_ffn_gate, M, n_ff, n_embd));
            try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, st.d_delta, M, 0);
        }
    }
    try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_x_cur, st1.d_delta, st1.d_x_cur, M, n_embd, true);

    if (h_out_dst != null or compute_last_logits) {
        var last_hs: [2][*]const f32 = undefined;
        for (pair, 0..) |st, r| {
            cuda.bindThread(st.cuda_ctx);
            const norm_dst = if (h_outs[r] != null and !h_out_last_only) h_outs[r].? else st.d_x_norm;
            try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, st.tp_weights.?.mtp.shared_head_norm, norm_dst, null, null, M, n_embd, eps));
            last_hs[r] = norm_dst + (tokens.len - 1) * @as(usize, @intCast(n_embd));
            if (h_outs[r]) |dst| {
                if (h_out_last_only) try cuda.d2d(st.cuda_ctx, @ptrCast(dst), @ptrCast(last_hs[r]), @as(usize, @intCast(n_embd)) * @sizeOf(f32));
            }
        }
        if (compute_last_logits) {
            try runMtpLmHeadPaired(tp, st0, st1, last_hs[0], last_hs[1], arg_dsts[0], arg_dsts[1]);
        }
    }
}

fn runMtpLmHeadPaired(tp: *tp_comm.TpContext, st0: *types.GpuStage, st1: *types.GpuStage, x0: [*]const f32, x1: [*]const f32, ids0: ?[*]i32, ids1: ?[*]i32) !void {
    if (ids0 != null and ids1 != null) {
        if (st0.tp_weights.?.mtp_lm_head_q4 != null and st1.tp_weights.?.mtp_lm_head_q4 != null) {
            try tp_comm.vocabParallelInt4ArgmaxPaired(tp, st0, st1, st0.tp_weights.?.mtp_lm_head_q4.?, st1.tp_weights.?.mtp_lm_head_q4.?, x0, x1, ids0.?, ids1.?);
        } else {
            try tp_comm.vocabParallelArgmaxProbePaired(tp, st0, st1, st0.tp_weights.?.output_lm_head, st1.tp_weights.?.output_lm_head, x0, x1, ids0.?, ids1.?, null, null, 1, -1, null, null);
        }
        return;
    }
    const pair = [_]*types.GpuStage{ st0, st1 };
    const xs = [_][*]const f32{ x0, x1 };
    for (pair, 0..) |st, r| {
        cuda.bindThread(st.cuda_ctx);
        try ops.linearDecode(st, st.tp_weights.?.output_lm_head, null, xs[r], st.d_logits, 1, 0);
    }
}

/// Capture (if needed) and launch paired dual-GPU MTP draft loop graphs (`d=1..n_draft-1`).
pub fn launchMtpDraftGraphTp(self: *types.Engine, cur_pos: usize, n_draft: usize, mtp_tier: usize) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const pair = [_]*types.GpuStage{ st0, st1 };
    const dummy_one = [_]i32{0};
    for (pair) |st| {
        cuda.bindThread(st.cuda_ctx);
        st.h_step_params[2] = @intCast(cur_pos - 1);
        try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params + 2), @ptrCast(st.h_step_params + 2), @sizeOf(i32));
        const gslot = &st.mtp_draft_graphs[n_draft][mtp_tier];
        if (gslot.* == null) {
            const g = try cuda.graphBegin(st.cuda_ctx);
            var ended = false;
            errdefer {
                if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                cuda.graphDestroy(g);
            }
            if (gguf.hasQsa(self.cfg)) {
                try cuda.d2d(st.cuda_ctx, @ptrCast(recurrent_slot.qsaRingBakPtr(&st.rs_slot, st.qsa_count)), @ptrCast(recurrent_slot.qsaRingPtr(&st.rs_slot, st.qsa_count)), st.rs_slot.qsa_ring_layer_bytes);
            }
            for (1..n_draft) |d| {
                try mtp.forwardMtpTierOnStage(self, st, &dummy_one, st.d_mtp_draft_ids + (d - 1), st.d_mtp_h_draft, d, st.d_step_params + 2, mtp_tier, st.d_mtp_h_draft, true, true, st.d_mtp_draft_ids + d, true);
            }
            if (gguf.hasQsa(self.cfg)) {
                try cuda.d2d(st.cuda_ctx, @ptrCast(recurrent_slot.qsaRingPtr(&st.rs_slot, st.qsa_count)), @ptrCast(recurrent_slot.qsaRingBakPtr(&st.rs_slot, st.qsa_count)), st.rs_slot.qsa_ring_layer_bytes);
            }
            ended = true;
            try cuda.graphEnd(st.cuda_ctx, g);
            gslot.* = g;
        }
    }
    try tp_comm.launchPairedGraphs(st0, st0.mtp_draft_graphs[n_draft][mtp_tier].?, st1, st1.mtp_draft_graphs[n_draft][mtp_tier].?);
}

/// Capture (if needed) and launch paired dual-GPU MTP fused extend graphs (`nc` tokens).
pub fn launchMtpExtendGraphTp(self: *types.Engine, ext_toks: []const i32, cur_pos: usize, ext_tier: usize) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const pair = [_]*types.GpuStage{ st0, st1 };
    const nc = ext_toks.len;
    for (pair) |st| {
        cuda.bindThread(st.cuda_ctx);
        for (0..nc) |k| st.h_step_params[4 + k] = ext_toks[k];
        try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_tok_ids), @ptrCast(st.h_step_params + 4), nc * @sizeOf(i32));
        st.h_step_params[3] = @intCast(cur_pos);
        try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params + 3), @ptrCast(st.h_step_params + 3), @sizeOf(i32));
        const gslot = &st.mtp_extend_graphs[nc][ext_tier];
        if (gslot.* == null) {
            const g = try cuda.graphBegin(st.cuda_ctx);
            var ended = false;
            errdefer {
                if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                cuda.graphDestroy(g);
            }
            try mtp.forwardMtpTierOnStage(self, st, ext_toks, st.d_tok_ids, st.d_h_nextn_batch, 0, st.d_step_params + 3, ext_tier, st.d_mtp_h_draft, true, true, st.d_mtp_draft_ids, true);
            ended = true;
            try cuda.graphEnd(st.cuda_ctx, g);
            gslot.* = g;
        }
    }
    try tp_comm.launchPairedGraphs(st0, st0.mtp_extend_graphs[nc][ext_tier].?, st1, st1.mtp_extend_graphs[nc][ext_tier].?);
}
