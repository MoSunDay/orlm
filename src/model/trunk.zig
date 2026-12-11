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
    force_sparse: bool,
    ple_preloaded: bool,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
) !void {
    const M: i32 = @intCast(tokens.len);
    const is_prefill = (tokens.len > types.MAX_VERIFY_M);
    const need_q8 = !is_prefill and !self.is_fp8_model;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
    const h_k: i32 = @intCast(self.cfg.ssm_group_count);
    const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
    const d_state: i32 = @intCast(self.cfg.ssm_state_size);
    const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
    const eps = self.cfg.rms_eps;
    const gate_sigmoid: c_int = if (self.cfg.gdn_gate_sigmoid) 1 else 0;
    const slot = &st.rs_slot;
    const n_attn_layers: i32 = @intCast(st.main_kv.n_layers);
    var h_norm_ready: bool = false;

    if (s_idx == 0 and self.cfg.is_qwen4) {
        try cuda.check(cuda.c.orlm_hc_widen(st.cuda_ctx, st.d_hc_sub, st.d_x_cur, M, @intCast(self.cfg.hc_count), n_embd));
    }

    for (st.layer_start..st.layer_end) |il| {
        const lw = self.layers[il];

        // Qwen4 PLE runs right before ple_layer_id's attention HC mix!
        if (self.cfg.is_qwen4 and self.ple.present and @as(i32, @intCast(il)) == self.cfg.ple_layer_id) {
            if (ple_preloaded) {
                try hyper_conn.runPleLayerGpu(self, st, slot_idx, M, is_prefill, gdn_save_pending);
            } else {
                try hyper_conn.runPleLayer(self, st, slot_idx, ctx_opt.?.tokens.items, tokens, pos_start, M, is_prefill, gdn_save_pending);
            }
            h_norm_ready = false;
        }

        // Pre-Attention Norm / HC Mix
        var tp_l: i64 = 0;
        if (self.prof_enabled) {
            cuda.sync(st.cuda_ctx) catch {};
            tp_l = std.time.microTimestamp();
        }
        var sub_f32: [*]const f32 = st.d_x_norm;
        var sub_f16: *const anyopaque = st.d_x_f16;
        if (self.cfg.is_qwen4) {
            try hyper_conn.hcMix(self, st, lw.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, h_norm_ready);
            h_norm_ready = false;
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

        // Attention or Gated DeltaNet sub-block -> st.d_delta [M, n_embd]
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
                    recurrent_slot.convPtrSlot(slot, slot_idx, lw.recr_idx),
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
                    recurrent_slot.ssmPtrSlot(slot, slot_idx, lw.recr_idx),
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
                        st.d_q_full,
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
                        st.d_q_full,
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
                    try ops.linearDecode(st, lw.attn_qkv, xq, sub_f32, st.d_q_full, M, 0);
                    try ops.linearDecode(st, lw.attn_gate, xq, sub_f32, st.d_gate, M, 0);
                    try ops.linearDecode(st, lw.ssm_alpha, xq, sub_f32, st.d_k, M, 0);
                    try ops.linearDecode(st, lw.ssm_beta, xq, sub_f32, st.d_v, M, 0);
                }
                ops.profMark(self, st, &self.prof_us_gdn_proj, &tp_l);

                if (gdn_save_pending != 0) {
                    try cuda.d2d(st.cuda_ctx, @ptrCast(recurrent_slot.convBakPtr(slot, lw.recr_idx)), @ptrCast(recurrent_slot.convPtrSlot(slot, slot_idx, lw.recr_idx)), slot.conv_layer_bytes);
                    const qkv_save_ptr = st.d_tmp_qkv_save + lw.recr_idx * types.MAX_VERIFY_M * @as(usize, @intCast(conv_dim));
                    try cuda.d2d(st.cuda_ctx, @ptrCast(qkv_save_ptr), @ptrCast(st.d_q_full), @as(usize, @intCast(M)) * @as(usize, @intCast(conv_dim)) * @sizeOf(f32));
                }

                try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
                    st.cuda_ctx,
                    st.d_q_full,
                    lw.ssm_conv1d,
                    recurrent_slot.convPtrSlot(slot, slot_idx, lw.recr_idx),
                    st.d_q_rot,
                    M,
                    conv_dim,
                    @intCast(self.cfg.ssm_conv_kernel),
                    if (gdn_save_pending != 0) 0 else 1,
                ));

                var rep = recurrent_slot.replayArgsPingPong(
                    slot,
                    lw.recr_idx,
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
                    recurrent_slot.ssmPtrSlot(slot, slot_idx, lw.recr_idx),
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
                @intCast(lw.attn_idx),
                n_attn_layers,
                st.d_page_table + slot_idx * types.MAX_PAGES_PER_CTX,
                qsa_k_ptr,
                M,
                if (pos_dev != null) 0 else pos_start,
                pos_dev,
                force_sparse,
                is_prefill,
                need_q8,
                gdn_save_pending,
                true,
            );
            ops.profMark(self, st, &self.prof_us_attn_core, &tp_l);
        }

        // Residual Combine + Post-Attention Norm / MLP HC Mix
        if (self.cfg.is_qwen4) {
            try hyper_conn.hcCombine(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, if (!is_prefill) lw.mlp_hc.hc_norm else null, if (!is_prefill) st.d_x_norm else null, M, is_prefill);
            try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, !is_prefill);
            ops.profMark(self, st, &self.prof_us_hc, &tp_l);
            try moe.runMoeBlock(self, st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, M, is_prefill);
            if (self.prof_enabled) tp_l = std.time.microTimestamp();
            const fuse_next_attn_norm = (!is_prefill and (il + 1 < st.layer_end) and !(self.ple.present and @as(i32, @intCast(il + 1)) == self.cfg.ple_layer_id));
            try hyper_conn.hcCombine(
                self,
                st,
                lw.mlp_hc,
                st.d_x_cur,
                st.d_delta,
                st.d_x_norm,
                if (fuse_next_attn_norm) self.layers[il + 1].attn_hc.hc_norm else null,
                if (fuse_next_attn_norm) st.d_x_norm else null,
                M,
                is_prefill,
            );
            h_norm_ready = fuse_next_attn_norm;
            ops.profMark(self, st, &self.prof_us_hc, &tp_l);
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
                try ops.gemmPrefetched(st, lw.ffn_down, 0, st.d_x_f16, st.d_x_cur, M, 1);
            } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
                try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                    st.cuda_ctx,
                    @ptrCast(lw.ffn_gate.ptr),
                    lw.ffn_gate.scales_ptr.?,
                    @ptrCast(lw.ffn_up.ptr),
                    lw.ffn_up.scales_ptr.?,
                    st.d_x_norm,
                    st.d_ffn_gate,
                    M,
                    n_ff,
                    n_embd,
                ));
                try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, st.d_x_cur, M, 1);
            } else {
                const fused_rc = cuda.c.orlm_qgemv_gate_up_swiglu(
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
                );
                if (fused_rc == 1) {
                    try ops.linearDecode(st, lw.ffn_gate, st.d_x_q8_1, st.d_x_norm, st.d_ffn_gate, M, 0);
                    try ops.linearDecode(st, lw.ffn_up, st.d_x_q8_1, st.d_x_norm, st.d_ffn_up, M, 0);
                    try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, st.d_ffn_q8_1, M, n_ff));
                } else {
                    try cuda.check(fused_rc);
                }
                try ops.linearDecode(st, lw.ffn_down, st.d_ffn_q8_1, st.d_ffn_gate, st.d_x_cur, M, 1);
            }
        }
    }

    // Terminal output on last stage!
    if (st.is_last) {
        if (self.cfg.is_qwen4) {
            // Pre-mixer HC hidden states [M, 8192] feed MTP!
            if (save_mtp_h) {
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_h_nextn_batch), @ptrCast(st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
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
                // Terminal hyper_connection_mixer -> [lm_m, 2048] directly into lm_head (NO extra norm!)
                try hyper_conn.hcMix(self, st, self.trunk_hc_mixer, src_hc, st.d_x_norm, st.d_hc_sub, null, lm_m, false, false);
                ops.profMark(self, st, &self.prof_us_hc, &tp_lm);
                try ops.linearDecode(st, self.output_lm_head, null, st.d_hc_sub, st.d_logits, lm_m, 0);
                ops.profMark(self, st, &self.prof_us_lm_head, &tp_lm);
            }
        } else {
            const out_norm_dst = if (save_mtp_h) st.d_h_nextn_batch else st.d_x_norm;
            try cuda.check(cuda.c.orlm_rmsnorm(
                st.cuda_ctx,
                st.d_x_cur,
                self.output_norm.?,
                out_norm_dst,
                null,
                null,
                M,
                n_embd,
                eps,
            ));
            if (compute_logits_rows > 0) {
                const row_start = tokens.len - compute_logits_rows;
                const src_h = out_norm_dst + row_start * @as(usize, @intCast(n_embd));
                const lm_m: i32 = @intCast(compute_logits_rows);
                if (self.output_lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and self.output_lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                    try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, src_h, st.d_x_q8_1, lm_m, n_embd));
                }
                try ops.linearDecode(st, self.output_lm_head, st.d_x_q8_1, src_h, st.d_logits, lm_m, 0);
            }
        }
    }
}

pub fn forwardTrunk(
    self: *types.Engine,
    ctx: *salt_cache.SaltContext,
    tokens: []const i32,
    pos_start: usize,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
) !void {
    const is_prefill = (tokens.len > types.MAX_VERIFY_M);
    const hc_dim: usize = gguf.hcDim(self.cfg);

    // Stage 0 input embedding (host lookup + H2D runs outside CUDA Graph!)
    {
        const st0 = &self.stages[0];
        cuda.bindThread(st0.cuda_ctx);
        var tp: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
        if (self.cfg.is_qwen4) {
            try ops.embedLookup(self, st0, tokens, st0.d_hc_sub, false);
        } else {
            try ops.embedLookup(self, st0, tokens, st0.d_x_cur, false);
        }
        ops.profMark(self, st0, &self.prof_us_embed, &tp);
    }

    const slot_idx = ctx.rs_slot_idx orelse 0;
    const can_graph = !is_prefill and
        slot_idx == 0 and
        self.use_cuda_graph and
        !self.prof_enabled and
        (pos_start + tokens.len <= types.MAX_GRAPH_POS) and
        (compute_logits_rows == tokens.len) and
        ((gdn_save_pending != 0 and save_mtp_h) or (gdn_save_pending == 0 and tokens.len == 1 and save_mtp_h == self.use_mtp));

    const is_sparse = gguf.hasQsa(self.cfg) and
        ((pos_start + tokens.len) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);

    for (self.stages, 0..) |*st, s_idx| {
        cuda.bindThread(st.cuda_ctx);

        if (can_graph) {
            if (self.cfg.is_qwen4 and st.has_ple) {
                try ops.pleLookup(self, st, ctx.tokens.items, tokens, pos_start, st.d_ple_embd);
            }
            st.h_step_params[0] = @intCast(pos_start);
            st.h_step_params[1] = gdn_n_replay;
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params), @ptrCast(st.h_step_params), 2 * @sizeOf(i32));

            const gslot = &st.trunk_graphs[tokens.len][gdn_pend_phase & 1][@intFromBool(is_sparse)][@intCast(gdn_save_pending & 1)];
            if (gslot.* == null) {
                const g = try cuda.graphBegin(st.cuda_ctx);
                var ended = false;
                errdefer {
                    if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                    cuda.graphDestroy(g);
                }
                try enqueueTrunkStage(
                    self,
                    st,
                    s_idx,
                    ctx,
                    0,
                    tokens,
                    0,
                    st.d_step_params,
                    st.d_step_params + 1,
                    is_sparse,
                    true,
                    compute_logits_rows,
                    save_mtp_h,
                    0,
                    gdn_save_pending,
                    gdn_pend_phase,
                );
                ended = true;
                try cuda.graphEnd(st.cuda_ctx, g);
                gslot.* = g;
            }
            try cuda.graphLaunch(st.cuda_ctx, gslot.*.?);
        } else {
            try enqueueTrunkStage(
                self,
                st,
                s_idx,
                ctx,
                slot_idx,
                tokens,
                pos_start,
                null,
                null,
                false,
                false,
                compute_logits_rows,
                save_mtp_h,
                gdn_n_replay,
                gdn_save_pending,
                gdn_pend_phase,
            );
        }

        // Pipeline handoff to next GPU stage (kept outside single-GPU CUDA graphs!)
        if (s_idx + 1 < self.stages.len) {
            const nxt = &self.stages[s_idx + 1];
            var tp_p: i64 = 0;
            if (self.prof_enabled) {
                cuda.sync(st.cuda_ctx) catch {};
                tp_p = std.time.microTimestamp();
            }
            try cuda.p2pCopy(nxt.cuda_ctx, @ptrCast(nxt.d_x_cur), st.cuda_ctx, @ptrCast(st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
            ops.profMark(self, nxt, &self.prof_us_p2p, &tp_p);
        }
    }
}
