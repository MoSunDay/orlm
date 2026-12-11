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

/// Run MTP layer on last stage (supports BOTH Qwen3.8 dense MTP & Qwen4 HC+QSA+MoE MTP!)
/// When `dev_tok_ids != null`, reads `tokens.len` token IDs directly from GPU memory via `mtp_token_embd` (ZERO CPU sync!).
/// When `dev_argmax_dst != null` and `compute_last_logits`, runs fused INT4-G32 lm_head+argmax (or FP8 lm_head + argmax) directly into `dev_argmax_dst`!
pub fn forwardMtp(
    self: *types.Engine,
    tokens: []const i32,
    dev_tok_ids: ?[*]const i32,
    h_in_dev: [*]const f32,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    force_sparse: bool,
    h_out_dst: ?[*]f32, // if non-null: writes last row [hc_dim] if h_out_last_only else all [M, hc_dim]
    h_out_last_only: bool,
    compute_last_logits: bool,
    dev_argmax_dst: ?[*]i32,
    update_qsa_ring: bool,
) !void {
    const last_st = &self.stages[self.stages.len - 1];
    cuda.bindThread(last_st.cuda_ctx);

    const M: i32 = @intCast(tokens.len);
    const is_prefill = (tokens.len > types.MAX_VERIFY_M);
    const need_q8 = !is_prefill and !self.is_fp8_model;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
    const eps = self.cfg.rms_eps;
    const lw = self.mtp.layer;
    const mkv = &last_st.mtp_kv.?;

    if (dev_tok_ids) |dtok| {
        const te = self.mtp_token_embd.?;
        try cuda.check(cuda.c.orlm_embed_lookup(
            last_st.cuda_ctx,
            te.ptr,
            te.qtype,
            dtok,
            last_st.d_mtp_embd,
            M,
            n_embd,
        ));
    } else {
        try ops.embedLookup(self, last_st, tokens, last_st.d_mtp_embd, true);
    }

    if (self.mtp.is_qwen4) {
        const hc_count: i32 = @intCast(self.cfg.hc_count);
        // 1. e_proj = fc_embedding(pre_fc_norm_embedding(embd)) -> [M, 2048]
        try cuda.check(cuda.c.orlm_rmsnorm(
            last_st.cuda_ctx,
            last_st.d_mtp_embd,
            self.mtp.enorm,
            last_st.d_hc_sub,
            if (is_prefill) last_st.d_hc_sub_f16 else null,
            null,
            M,
            n_embd,
            eps,
        ));
        if (is_prefill) {
            try ops.linearPrefillSync(last_st, self.mtp.fc_embedding, last_st.d_hc_sub_f16, last_st.d_mtp_e_proj, M, 0);
        } else {
            try ops.linearDecode(last_st, self.mtp.fc_embedding, null, last_st.d_hc_sub, last_st.d_mtp_e_proj, M, 0);
        }

        // 2. h_norm = FULL 8192 GemmaRMSNorm(h_in) -> view [M * 4, 2048] -> fc_hidden -> [M, 8192]
        try cuda.check(cuda.c.orlm_rmsnorm(
            last_st.cuda_ctx,
            h_in_dev,
            self.mtp.hnorm,
            last_st.d_x_norm,
            if (is_prefill) last_st.d_x_f16 else null,
            null,
            M,
            @intCast(hc_dim),
            eps,
        ));
        if (is_prefill) {
            try ops.linearPrefillSync(last_st, self.mtp.fc_hidden, last_st.d_x_f16, last_st.d_mtp_h_proj, M * hc_count, 0);
        } else {
            try ops.linearDecode(last_st, self.mtp.fc_hidden, null, last_st.d_x_norm, last_st.d_mtp_h_proj, M * hc_count, 0);
        }

        // 3. d_x_cur[m, b, d] = h_proj[m, b, d] + e_proj[m, d]
        try cuda.check(cuda.c.orlm_qwen4_mtp_add_embd(
            last_st.cuda_ctx,
            last_st.d_mtp_h_proj,
            last_st.d_mtp_e_proj,
            last_st.d_x_cur,
            M,
            hc_count,
            n_embd,
        ));

        // 4. Qwen4 MTP decoder layer (HC + QSA Full Attention + HC + 256-expert MoE + Shared Expert)
        try hyper_conn.hcMix(self, last_st, lw.attn_hc, last_st.d_x_cur, last_st.d_x_norm, last_st.d_hc_sub, if (is_prefill) last_st.d_hc_sub_f16 else null, M, is_prefill, false);
        const mqsa_ptr: ?*anyopaque = if (lw.qsa.present) qsa_pool.layerPtr(&last_st.mtp_qsa_k_comp.?, 0) else null;
        try attention.runFullAttention(
            self,
            last_st,
            0,
            lw,
            last_st.d_hc_sub,
            last_st.d_hc_sub_f16,
            null,
            mkv.dev_ptr,
            0,
            1,
            last_st.d_mtp_page_table,
            mqsa_ptr,
            M,
            pos_start,
            pos_dev,
            force_sparse,
            is_prefill,
            false,
            0,
            update_qsa_ring,
        );
        try hyper_conn.hcCombine(self, last_st, lw.attn_hc, last_st.d_x_cur, last_st.d_delta, last_st.d_x_norm, if (!is_prefill) lw.mlp_hc.hc_norm else null, if (!is_prefill) last_st.d_x_norm else null, M, is_prefill);
        try hyper_conn.hcMix(self, last_st, lw.mlp_hc, last_st.d_x_cur, last_st.d_x_norm, last_st.d_hc_sub, if (is_prefill) last_st.d_hc_sub_f16 else null, M, is_prefill, !is_prefill);
        try moe.runMoeBlock(self, last_st, lw.moe, last_st.d_hc_sub, last_st.d_hc_sub_f16, M, is_prefill);
        try hyper_conn.hcCombine(self, last_st, lw.mlp_hc, last_st.d_x_cur, last_st.d_delta, last_st.d_x_norm, null, null, M, is_prefill);

        // 5. Save pre-mixer HC hidden state for next autoregressive draft step!
        if (h_out_dst) |dst| {
            if (h_out_last_only) {
                const src_last = last_st.d_x_cur + (tokens.len - 1) * hc_dim;
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(dst), @ptrCast(src_last), hc_dim * @sizeOf(f32));
            } else {
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(dst), @ptrCast(last_st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
            }
        }

        // 6. Optional terminal mtp.hyper_connection_mixer -> lm_head (+ fused argmax for MTP drafting!) for last row!
        if (compute_last_logits) {
            const src_last = last_st.d_x_cur + (tokens.len - 1) * hc_dim;
            try hyper_conn.hcMix(self, last_st, self.mtp.hc_mixer, src_last, last_st.d_x_norm, last_st.d_hc_sub, null, 1, false, false);
            if (dev_argmax_dst) |dst_id| {
                if (self.mtp_lm_head_q4) |q4h| {
                    try cuda.check(cuda.c.orlm_int4_g32_lm_head_argmax(
                        last_st.cuda_ctx,
                        q4h.w,
                        q4h.s,
                        last_st.d_hc_sub,
                        last_st.d_logits,
                        dst_id,
                        q4h.n_rows,
                        q4h.n_cols,
                    ));
                    return;
                }
                try ops.linearDecode(last_st, self.output_lm_head, null, last_st.d_hc_sub, last_st.d_logits, 1, 0);
                try cuda.check(cuda.c.orlm_argmax_f32(
                    last_st.cuda_ctx,
                    last_st.d_logits,
                    dst_id,
                    1,
                    @intCast(self.cfg.vocab_size),
                ));
            } else {
                try ops.linearDecode(last_st, self.output_lm_head, null, last_st.d_hc_sub, last_st.d_logits, 1, 0);
            }
        }
        return;
    }

    // Standard Qwen3.8 MTP
    try cuda.check(cuda.c.orlm_mtp_concat_norm(
        last_st.cuda_ctx,
        last_st.d_mtp_embd,
        self.mtp.enorm,
        h_in_dev,
        self.mtp.hnorm,
        last_st.d_mtp_concat_f32,
        if (is_prefill) last_st.d_mtp_concat_f16 else null,
        if (need_q8) last_st.d_mtp_concat_q8 else null,
        M,
        n_embd,
        eps,
    ));

    if (is_prefill) {
        try ops.linearPrefillSync(last_st, self.mtp.eh_proj, last_st.d_mtp_concat_f16, last_st.d_x_cur, M, 0);
    } else {
        try ops.linearDecode(last_st, self.mtp.eh_proj, last_st.d_mtp_concat_q8, last_st.d_mtp_concat_f32, last_st.d_x_cur, M, 0);
    }

    try cuda.check(cuda.c.orlm_rmsnorm(
        last_st.cuda_ctx,
        last_st.d_x_cur,
        lw.attn_norm,
        last_st.d_x_norm,
        if (is_prefill) last_st.d_x_f16 else null,
        if (need_q8) last_st.d_x_q8_1 else null,
        M,
        n_embd,
        eps,
    ));

    try attention.runFullAttention(
        self,
        last_st,
        0,
        lw,
        last_st.d_x_norm,
        last_st.d_x_f16,
        if (need_q8) last_st.d_x_q8_1 else null,
        mkv.dev_ptr,
        0,
        1,
        last_st.d_mtp_page_table,
        null,
        M,
        pos_start,
        pos_dev,
        force_sparse,
        is_prefill,
        need_q8,
        0,
        false,
    );

    try cuda.check(cuda.c.orlm_add_rmsnorm(
        last_st.cuda_ctx,
        last_st.d_x_cur,
        last_st.d_delta,
        lw.post_attn_norm,
        last_st.d_x_norm,
        if (is_prefill) last_st.d_x_f16 else null,
        if (need_q8) last_st.d_x_q8_1 else null,
        M,
        n_embd,
        eps,
    ));

    if (is_prefill) {
        try ops.linearPrefillSync(last_st, lw.ffn_gate, last_st.d_x_f16, last_st.d_ffn_gate, M, 0);
        try ops.linearPrefillSync(last_st, lw.ffn_up, last_st.d_x_f16, last_st.d_ffn_up, M, 0);
        try cuda.check(cuda.c.orlm_swiglu(last_st.cuda_ctx, last_st.d_ffn_gate, last_st.d_ffn_up, null, last_st.d_x_f16, null, M, n_ff));
        try ops.linearPrefillSync(last_st, lw.ffn_down, last_st.d_x_f16, last_st.d_x_cur, M, 1);
    } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
        try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
            last_st.cuda_ctx,
            @ptrCast(lw.ffn_gate.ptr),
            lw.ffn_gate.scales_ptr.?,
            @ptrCast(lw.ffn_up.ptr),
            lw.ffn_up.scales_ptr.?,
            last_st.d_x_norm,
            last_st.d_ffn_gate,
            M,
            n_ff,
            n_embd,
        ));
        try ops.linearDecode(last_st, lw.ffn_down, null, last_st.d_ffn_gate, last_st.d_x_cur, M, 1);
    } else {
        const frc = cuda.c.orlm_qgemv_gate_up_swiglu(
            last_st.cuda_ctx,
            lw.ffn_gate.ptr,
            lw.ffn_gate.qtype,
            lw.ffn_up.ptr,
            lw.ffn_up.qtype,
            last_st.d_x_q8_1,
            last_st.d_x_norm,
            last_st.d_ffn_gate,
            last_st.d_ffn_q8_1,
            M,
            n_ff,
            n_embd,
        );
        if (frc == 1) {
            try ops.linearDecode(last_st, lw.ffn_gate, last_st.d_x_q8_1, last_st.d_x_norm, last_st.d_ffn_gate, M, 0);
            try ops.linearDecode(last_st, lw.ffn_up, last_st.d_x_q8_1, last_st.d_x_norm, last_st.d_ffn_up, M, 0);
            try cuda.check(cuda.c.orlm_swiglu(last_st.cuda_ctx, last_st.d_ffn_gate, last_st.d_ffn_up, last_st.d_ffn_gate, null, last_st.d_ffn_q8_1, M, n_ff));
        } else {
            try cuda.check(frc);
        }
        try ops.linearDecode(last_st, lw.ffn_down, last_st.d_ffn_q8_1, last_st.d_ffn_gate, last_st.d_x_cur, M, 1);
    }

    if (h_out_dst != null or compute_last_logits) {
        const norm_dst = if (h_out_dst != null and !h_out_last_only) h_out_dst.? else last_st.d_x_norm;
        try cuda.check(cuda.c.orlm_rmsnorm(
            last_st.cuda_ctx,
            last_st.d_x_cur,
            self.mtp.shared_head_norm,
            norm_dst,
            null,
            null,
            M,
            n_embd,
            eps,
        ));
        const last_h = norm_dst + (tokens.len - 1) * @as(usize, @intCast(n_embd));
        if (h_out_dst) |dst| {
            if (h_out_last_only) {
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(dst), @ptrCast(last_h), @as(usize, @intCast(n_embd)) * @sizeOf(f32));
            }
        }
        if (compute_last_logits) {
            if (self.output_lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and self.output_lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                try cuda.check(cuda.c.orlm_quantize_q8_1(last_st.cuda_ctx, last_h, last_st.d_x_q8_1, 1, n_embd));
            }
            try ops.linearDecode(last_st, self.output_lm_head, last_st.d_x_q8_1, last_h, last_st.d_logits, 1, 0);
        }
    }
}

pub fn flushGdnPendingAll(self: *types.Engine, n_acc: i32, pend_phase: usize) !void {
    if (n_acc <= 0) return;
    const h_k: i32 = @intCast(self.cfg.ssm_group_count);
    const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
    const d_state: i32 = @intCast(self.cfg.ssm_state_size);
    for (self.stages) |*st| {
        if (st.rs_slot.n_recr_layers == 0) continue;
        cuda.bindThread(st.cuda_ctx);
        for (0..st.rs_slot.n_recr_layers) |r| {
            const rep = recurrent_slot.replayArgsPingPong(&st.rs_slot, r, n_acc, 0, pend_phase);
            try cuda.check(cuda.c.orlm_gdn_flush_pending(st.cuda_ctx, recurrent_slot.ssmPtr(&st.rs_slot, r), &rep, h_k, h_v, d_state, self.gdn_head_grouped));
        }
    }
}

pub fn enqueueCommitStage(
    self: *types.Engine,
    st: *types.GpuStage,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    n_acc: i32,
) !void {
    const conv_dim: i32 = @intCast(2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size + self.cfg.ssm_inner_size);
    const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
    const eps = self.cfg.rms_eps;
    const slot = &st.rs_slot;

    // 1. GDN conv states
    for (0..slot.n_recr_layers) |r| {
        const qkv_save = st.d_tmp_qkv_save + r * types.MAX_VERIFY_M * @as(usize, @intCast(conv_dim));
        try cuda.check(cuda.c.orlm_gdn_conv_commit(
            st.cuda_ctx,
            recurrent_slot.convBakPtr(slot, r),
            qkv_save,
            recurrent_slot.convPtr(slot, r),
            n_acc,
            conv_dim,
        ));
    }

    // 2. PLE dilated conv state
    if (st.has_ple) {
        try cuda.check(cuda.c.orlm_ple_conv_commit(
            st.cuda_ctx,
            slot.ple_conv_bak.?,
            slot.ple_conv_save.?,
            recurrent_slot.pleConvPtr(slot),
            n_acc,
            @intCast(slot.ple_channels),
            @intCast(slot.ple_state_len),
        ));
    }

    // 3. Trunk QSA pending rings + completed compressed blocks
    if (gguf.hasQsa(self.cfg) and st.qsa_count > 0) {
        for (st.layer_start..st.layer_end) |il| {
            const lw = self.layers[il];
            if (!lw.qsa.present) continue;
            const qidx = lw.qsa.qsa_idx;
            try cuda.check(cuda.c.orlm_qsa_ring_commit(
                st.cuda_ctx,
                recurrent_slot.qsaRingBakPtr(slot, qidx),
                recurrent_slot.qsaKRawSavePtr(slot, qidx, self.cfg.indexer_head_dim),
                lw.qsa.k_layernorm,
                recurrent_slot.qsaRingPtr(slot, qidx),
                qsa_pool.layerPtr(&st.qsa_k_comp.?, qidx),
                @intCast(pos_start),
                pos_dev,
                n_acc,
                @intCast(self.cfg.indexer_head_dim),
                n_rot,
                self.cfg.rope_freq_base,
                eps,
                @intCast(self.cfg.indexer_compress_ratio),
            ));
        }
    }
}

/// Commit exact GDN conv, PLE dilated conv, and trunk QSA pending rings across ALL stages for `n_acc` accepted tokens!
pub fn commitSpeculativeStatesAll(self: *types.Engine, pos_start: usize, n_acc: i32) !void {
    const nc: usize = @intCast(n_acc);
    const can_graph = self.use_cuda_graph and !self.prof_enabled and nc >= 1 and nc <= types.MAX_VERIFY_M and (pos_start + nc <= types.MAX_GRAPH_POS);
    for (self.stages) |*st| {
        cuda.bindThread(st.cuda_ctx);
        if (can_graph) {
            st.h_step_params[0] = @intCast(pos_start);
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params), @ptrCast(st.h_step_params), @sizeOf(i32));
            const gslot = &st.commit_graphs[nc];
            if (gslot.* == null) {
                const g = try cuda.graphBegin(st.cuda_ctx);
                var ended = false;
                errdefer {
                    if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                    cuda.graphDestroy(g);
                }
                try enqueueCommitStage(self, st, 0, st.d_step_params, n_acc);
                ended = true;
                try cuda.graphEnd(st.cuda_ctx, g);
                gslot.* = g;
            }
            try cuda.graphLaunch(st.cuda_ctx, gslot.*.?);
        } else {
            try enqueueCommitStage(self, st, pos_start, null, n_acc);
        }
    }
}
