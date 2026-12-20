const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const vision_cuda = @import("../ffi/vision_cuda.zig");
const salt_cache = @import("../cache/salt/root.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const hyper_conn = @import("hyper_conn.zig");
const trunk = @import("trunk.zig");
const tp_comm = @import("tp_comm.zig");

fn captureOrGetTrunkGraph(
    self: *types.Engine,
    st: *types.GpuStage,
    s_idx: usize,
    ctx: *salt_cache.SaltContext,
    tokens: []const i32,
    attn_tier: usize,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    use_fused: bool,
    think_end_id: i32,
    embed_in_graph: bool,
    split: trunk.PleSplitMode,
) !*cuda.CudaGraph {
    const phase_i = gdn_pend_phase & 1;
    const save_i: usize = @intCast(gdn_save_pending & 1);
    const gslot: *?*cuda.CudaGraph = if (split == .pre_ple)
        &st.trunk_pre_ple_graphs[tokens.len][phase_i][attn_tier][save_i]
    else
        &st.trunk_graphs[tokens.len][phase_i][attn_tier][save_i][@intFromBool(use_fused)];
    if (gslot.*) |g| return g;

    cuda.bindThread(st.cuda_ctx);
    const g = try cuda.graphBegin(st.cuda_ctx);
    var ended = false;
    errdefer {
        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
        cuda.graphDestroy(g);
    }
    try trunk.enqueueTrunkStageSplit(
        self,
        st,
        s_idx,
        ctx,
        0,
        tokens,
        0,
        st.d_step_params,
        if (self.use_mtp) st.d_step_params + 1 else null,
        attn_tier,
        true,
        compute_logits_rows,
        save_mtp_h,
        0,
        gdn_save_pending,
        gdn_pend_phase,
        use_fused,
        think_end_id,
        if (use_fused) st.d_step_params + 15 else null,
        embed_in_graph,
        split,
    );
    ended = true;
    try cuda.graphEnd(st.cuda_ctx, g);
    gslot.* = g;
    return g;
}

/// TP=2 Trunk entry (called by trunk_exec.forwardTrunkMtp):
/// - Decode CUDA Graph path: captures Rank 0 & Rank 1 graphs and executes via `launchPairedGraphs`!
/// - Eager path (Prefill M<=1024, --no-cuda-graph, --profile): lockstep layer-by-layer paired AllReduce!
pub fn forwardTrunkTp(
    self: *types.Engine,
    ctx: *salt_cache.SaltContext,
    tokens: []const i32,
    pos_start: usize,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    use_fused: bool,
    think_end_id: i32,
    draft_ids_on_gpu: bool,
) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const is_prefill = (tokens.len > types.MAX_VERIFY_M) or (self.active_vision_prefill != null);
    const slot_idx = ctx.rs_slot_idx orelse 0;
    const tp = &self.tp_ctx.?;
    const embed_in_graph = !is_prefill and (st0.tp_weights.?.token_embd != null);
    const can_graph = !is_prefill and
        slot_idx == 0 and
        ctx.mrope_delta == 0 and
        self.use_cuda_graph and
        !self.prof_enabled and
        (tp.mode != cuda.c.ORLM_TP_EVENT_BOUNCE) and
        (pos_start + tokens.len <= types.MAX_GRAPH_POS) and
        (compute_logits_rows == tokens.len) and
        ((gdn_save_pending != 0 and save_mtp_h) or (gdn_save_pending == 0 and tokens.len == 1 and save_mtp_h == self.use_mtp));

    const attn_tier = types.attnTier(self.cfg, pos_start + tokens.len);

    if (can_graph) {
        const pair = [_]*types.GpuStage{ st0, st1 };
        if (embed_in_graph) {
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                if (draft_ids_on_gpu) {
                    st.h_step_params[20] = tokens[0];
                    try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_tok_ids), @ptrCast(st.h_step_params + 20), @sizeOf(i32));
                    if (tokens.len > 1) {
                        try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_tok_ids + 1), @ptrCast(st.d_mtp_draft_ids), (tokens.len - 1) * @sizeOf(i32));
                    }
                } else {
                    try ops.uploadTokIdsPinned(st, tokens);
                }
            }
        } else {
            const dst0 = if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur;
            const dst1 = if (self.cfg.is_qwen4) st1.d_hc_sub else st1.d_x_cur;
            try tp_comm.embedLookupTpPaired(self, tokens, null, null, dst0, dst1, false);
        }

        try tp_comm.uploadStepParamsPaired(st0, st1, pos_start, gdn_n_replay, use_fused, think_end_id);

        if (self.cfg.is_qwen4 and st0.has_ple) {
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.dmaSync(st.cuda_ctx);
                try cuda.dmaWaitCompute(st.cuda_ctx);
            }
            const pre0 = try captureOrGetTrunkGraph(self, st0, 0, ctx, tokens, attn_tier, compute_logits_rows, save_mtp_h, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, embed_in_graph, .pre_ple);
            const pre1 = try captureOrGetTrunkGraph(self, st1, 1, ctx, tokens, attn_tier, compute_logits_rows, save_mtp_h, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, embed_in_graph, .pre_ple);
            try tp_comm.launchPairedGraphs(st0, pre0, st1, pre1);

            ops.pleLookupToHost(self, ctx.tokens.items, tokens, pos_start);
            const ple_bytes = tokens.len * self.cfg.ple_embed_dim * @sizeOf(f32);
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.dmaH2DAsync(st.cuda_ctx, @ptrCast(st.d_ple_embd), @ptrCast(self.h_ple_scratch.ptr), ple_bytes);
                try cuda.computeWaitDma(st.cuda_ctx);
            }

            const post0 = try captureOrGetTrunkGraph(self, st0, 0, ctx, tokens, attn_tier, compute_logits_rows, save_mtp_h, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, embed_in_graph, .post_ple);
            const post1 = try captureOrGetTrunkGraph(self, st1, 1, ctx, tokens, attn_tier, compute_logits_rows, save_mtp_h, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, embed_in_graph, .post_ple);
            try tp_comm.launchPairedGraphs(st0, post0, st1, post1);
            return;
        }

        const g0 = try captureOrGetTrunkGraph(self, st0, 0, ctx, tokens, attn_tier, compute_logits_rows, save_mtp_h, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, embed_in_graph, .full);
        const g1 = try captureOrGetTrunkGraph(self, st1, 1, ctx, tokens, attn_tier, compute_logits_rows, save_mtp_h, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, embed_in_graph, .full);
        try tp_comm.launchPairedGraphs(st0, g0, st1, g1);
        return;
    }

    try forwardTrunkTpEager(self, ctx, slot_idx, tokens, pos_start, attn_tier, compute_logits_rows, save_mtp_h, gdn_n_replay, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, draft_ids_on_gpu);
}

fn forwardTrunkTpEager(
    self: *types.Engine,
    ctx: *salt_cache.SaltContext,
    slot_idx: usize,
    tokens: []const i32,
    pos_start: usize,
    attn_tier: usize,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    use_fused: bool,
    think_end_id: i32,
    draft_ids_on_gpu: bool,
) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const pair = [_]*types.GpuStage{ st0, st1 };
    const tp = &self.tp_ctx.?;
    const M: i32 = @intCast(tokens.len);
    const is_prefill = (tokens.len > types.MAX_VERIFY_M);
    const need_q8 = !is_prefill and !self.is_fp8_model;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const eps = self.cfg.rms_eps;

    var d_tok0: ?[*]const i32 = null;
    var d_tok1: ?[*]const i32 = null;
    if (draft_ids_on_gpu and st0.tp_weights.?.token_embd != null) {
        for (pair) |st| {
            cuda.bindThread(st.cuda_ctx);
            st.h_step_params[20] = tokens[0];
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_tok_ids), @ptrCast(st.h_step_params + 20), @sizeOf(i32));
            if (tokens.len > 1) try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_tok_ids + 1), @ptrCast(st.d_mtp_draft_ids), (tokens.len - 1) * @sizeOf(i32));
        }
        d_tok0 = st0.d_tok_ids;
        d_tok1 = st1.d_tok_ids;
    }
    const emb0 = if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur;
    const emb1 = if (self.cfg.is_qwen4) st1.d_hc_sub else st1.d_x_cur;
    try tp_comm.embedLookupTpPaired(self, tokens, d_tok0, d_tok1, emb0, emb1, false);
    if (self.active_vision_prefill) |avp| {
        const n_embd_u: usize = self.cfg.embedding_length;
        const chunk_end = pos_start + tokens.len;
        const m_bytes = tokens.len * @sizeOf(i32);
        const embs = [_][*]f32{ emb0, emb1 };
        for (pair, 0..) |st, r| {
            cuda.bindThread(st.cuda_ctx);
            for (avp.spans, 0..) |sp, idx| {
                const sp_start: usize = sp.start_pos;
                const sp_end: usize = sp_start + sp.len;
                const lo = @max(pos_start, sp_start);
                const hi = @min(chunk_end, sp_end);
                if (hi > lo) {
                    const vis_off = lo - sp_start;
                    const dst_off = lo - pos_start;
                    const n_vis = hi - lo;
                    const src_slice = avp.embeds_f16[idx][vis_off * n_embd_u .. (vis_off + n_vis) * n_embd_u];
                    try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_vis_chunk_f16), @ptrCast(src_slice.ptr), src_slice.len * @sizeOf(u16));
                    try vision_cuda.visionScatterF16ToF32(st.cuda_ctx, st.d_vis_chunk_f16, embs[r], @intCast(dst_off), @intCast(n_vis), @intCast(n_embd_u));
                }
            }
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_mrope_t), @ptrCast(avp.pos_t.ptr + pos_start), m_bytes);
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_mrope_h), @ptrCast(avp.pos_h.ptr + pos_start), m_bytes);
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_mrope_w), @ptrCast(avp.pos_w.ptr + pos_start), m_bytes);
        }
    }
    if (self.cfg.is_qwen4) {
        for (pair) |st| {
            cuda.bindThread(st.cuda_ctx);
            try cuda.check(cuda.c.orlm_hc_widen(st.cuda_ctx, st.d_hc_sub, st.d_x_cur, M, @intCast(self.cfg.hc_count), n_embd));
        }
    }

    var h_ready: [2]bool = .{ false, false };
    const l0 = st0.tp_weights.?.layers;
    const l1 = st1.tp_weights.?.layers;
    for (0..self.cfg.block_count) |il| {
        if (self.cfg.is_qwen4 and self.ple.present and @as(i32, @intCast(il)) == self.cfg.ple_layer_id) {
            ops.pleLookupToHost(self, ctx.tokens.items, tokens, pos_start);
            const ple_b = tokens.len * self.cfg.ple_embed_dim * @sizeOf(f32);
            for (pair, 0..) |st, r| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_ple_embd), @ptrCast(self.h_ple_scratch.ptr), ple_b);
                if (is_prefill) try cuda.sync(st.cuda_ctx);
                try hyper_conn.runPleLayerGpu(self, st, slot_idx, M, is_prefill, gdn_save_pending);
                h_ready[r] = false;
            }
        }

        if (self.global_loop.present and il == self.global_loop.review_start and compute_logits_rows > 0) {
            const gl_rs = tokens.len - compute_logits_rows;
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h20_batch), @ptrCast(st.d_x_cur + gl_rs * hc_dim), compute_logits_rows * hc_dim * @sizeOf(f32));
            }
        }
        const fuse_next = (!is_prefill and (il + 1 < self.cfg.block_count) and !(self.ple.present and @as(i32, @intCast(il + 1)) == self.cfg.ple_layer_id));
        const lws = [_]types.LayerWeights{ l0[il], l1[il] };

        for (pair, 0..) |st, r| {
            cuda.bindThread(st.cuda_ctx);
            try trunk.runLayerAttn(self, st, slot_idx, lws[r], lws[r].recr_idx, lws[r].attn_idx, null, null, null, M, pos_start, null, null, attn_tier, is_prefill, need_q8, gdn_n_replay, gdn_save_pending, gdn_pend_phase, &h_ready[r], false);
        }
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, M, n_embd, false);

        for (pair, 0..) |st, r| {
            cuda.bindThread(st.cuda_ctx);
            const nw: ?[*]const f32 = if (fuse_next and self.cfg.is_qwen4) st.tp_weights.?.layers[il + 1].attn_hc.hc_norm else null;
            try trunk.runLayerMlp(self, st, lws[r], null, M, is_prefill, need_q8, &h_ready[r], nw, false, true);
        }
        if (self.cfg.is_qwen4) {
            try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, M, n_embd, false);
            for (pair, 0..) |st, r| {
                cuda.bindThread(st.cuda_ctx);
                const nw: ?[*]const f32 = if (fuse_next) st.tp_weights.?.layers[il + 1].attn_hc.hc_norm else null;
                try trunk.finishLayerMlpHc(self, st, lws[r], null, M, is_prefill, &h_ready[r], nw);
            }
        } else {
            try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_x_cur, st1.d_delta, st1.d_x_cur, M, n_embd, true);
        }
    }

    if (self.cfg.is_qwen4) {
        if (save_mtp_h) {
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_h_nextn_batch), @ptrCast(st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
            }
        }
        if (self.global_loop.present and compute_logits_rows > 0 and !(save_mtp_h and compute_logits_rows == tokens.len)) {
            const gl_rs = tokens.len - compute_logits_rows;
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h40_batch), @ptrCast(st.d_x_cur + gl_rs * hc_dim), compute_logits_rows * hc_dim * @sizeOf(f32));
            }
        }
        if (compute_logits_rows > 0) {
            const row_start = tokens.len - compute_logits_rows;
            const lm_m: i32 = @intCast(compute_logits_rows);
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try hyper_conn.hcMix(self, st, st.tp_weights.?.trunk_hc_mixer, st.d_x_cur + row_start * hc_dim, st.d_x_norm, st.d_hc_sub, null, lm_m, false, false);
            }
            if (use_fused) {
                try tp_comm.vocabParallelArgmaxProbePaired(tp, st0, st1, st0.tp_weights.?.output_lm_head, st1.tp_weights.?.output_lm_head, st0.d_hc_sub, st1.d_hc_sub, st0.d_argmax_out, st1.d_argmax_out, st0.d_think_probe, st1.d_think_probe, lm_m, think_end_id, null, null);
            } else {
                for (pair) |st| {
                    cuda.bindThread(st.cuda_ctx);
                    try ops.linearDecode(st, st.tp_weights.?.output_lm_head, null, st.d_hc_sub, st.d_logits, lm_m, 0);
                }
            }
        }
    } else {
        for (pair) |st| {
            cuda.bindThread(st.cuda_ctx);
            const dst = if (save_mtp_h) st.d_h_nextn_batch else st.d_x_norm;
            try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, st.tp_weights.?.output_norm.?, dst, null, null, M, n_embd, eps));
        }
        if (compute_logits_rows > 0) {
            const row_start = tokens.len - compute_logits_rows;
            const lm_m: i32 = @intCast(compute_logits_rows);
            const src0 = (if (save_mtp_h) st0.d_h_nextn_batch else st0.d_x_norm) + row_start * @as(usize, @intCast(n_embd));
            const src1 = (if (save_mtp_h) st1.d_h_nextn_batch else st1.d_x_norm) + row_start * @as(usize, @intCast(n_embd));
            if (use_fused) {
                try tp_comm.vocabParallelArgmaxProbePaired(tp, st0, st1, st0.tp_weights.?.output_lm_head, st1.tp_weights.?.output_lm_head, src0, src1, st0.d_argmax_out, st1.d_argmax_out, st0.d_think_probe, st1.d_think_probe, lm_m, think_end_id, null, null);
            } else {
                const srcs = [_][*]const f32{ src0, src1 };
                for (pair, 0..) |st, r| {
                    cuda.bindThread(st.cuda_ctx);
                    try ops.linearDecode(st, st.tp_weights.?.output_lm_head, null, srcs[r], st.d_logits, lm_m, 0);
                }
            }
        }
    }
}
