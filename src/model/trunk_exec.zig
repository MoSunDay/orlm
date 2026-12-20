const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const vision_cuda = @import("../ffi/vision_cuda.zig");
const salt_cache = @import("../cache/salt/root.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const trunk = @import("trunk.zig");
const tp_forward = @import("tp_forward.zig");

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
    return forwardTrunkMtp(self, ctx, tokens, pos_start, compute_logits_rows, save_mtp_h, gdn_n_replay, gdn_save_pending, gdn_pend_phase, false, -1, false);
}

pub fn forwardTrunkFused(
    self: *types.Engine,
    ctx: *salt_cache.SaltContext,
    tokens: []const i32,
    pos_start: usize,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    fused_probe: bool,
    think_end_id: i32,
) !void {
    return forwardTrunkMtp(self, ctx, tokens, pos_start, compute_logits_rows, save_mtp_h, gdn_n_replay, gdn_save_pending, gdn_pend_phase, fused_probe, think_end_id, false);
}

/// Forward Trunk with zero-bubble optimizations:
/// 1. GPU-resident `token_embd` inside CUDA Graph (host only stages 4..36B pinned token IDs -> 0.00 ms CPU embed!).
/// 2. Zero-sync GPU draft handoff (`draft_ids_on_gpu`): copies `tokens[0]` (4B) + async D2D `d_mtp_draft_ids` into `d_tok_ids[1..]`.
/// 3. Split-PLE async `dma_stream` overlap: launches `trunk_pre_ple_graphs` (Embed + Layers 0..ple_layer_id-1) on `compute_stream`,
///    concurrently runs CPU 3-gram `pleLookupToHost` + `dmaH2DAsync` on `dma_stream`, then `computeWaitDma` + `post_ple` graph!
pub fn forwardTrunkMtp(
    self: *types.Engine,
    ctx: *salt_cache.SaltContext,
    tokens: []const i32,
    pos_start: usize,
    compute_logits_rows: usize,
    save_mtp_h: bool,
    gdn_n_replay: i32,
    gdn_save_pending: i32,
    gdn_pend_phase: usize,
    fused_probe: bool,
    think_end_id: i32,
    draft_ids_on_gpu: bool,
) !void {
    const is_prefill = (tokens.len > types.MAX_VERIFY_M) or (self.active_vision_prefill != null);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const use_fused = fused_probe and !is_prefill and (compute_logits_rows > 0) and trunk.canFuseLmHead(self);
    self.last_trunk_fused = use_fused;
    const prev_delta = self.active_rope_delta;
    self.active_rope_delta = ctx.mrope_delta;
    defer self.active_rope_delta = prev_delta;
    if (self.parallel_mode == .tp) {
        return tp_forward.forwardTrunkTp(self, ctx, tokens, pos_start, compute_logits_rows, save_mtp_h, gdn_n_replay, gdn_save_pending, gdn_pend_phase, use_fused, think_end_id, draft_ids_on_gpu);
    }

    // When `self.token_embd` is GPU-resident during decode, `orlm_embed_lookup` executes inside the Trunk graph!
    const embed_in_graph = !is_prefill and (self.token_embd != null);
    {
        const st0 = &self.stages[0];
        cuda.bindThread(st0.cuda_ctx);
        if (embed_in_graph) {
            if (draft_ids_on_gpu) {
                st0.h_step_params[20] = tokens[0];
                try cuda.h2d(st0.cuda_ctx, @ptrCast(st0.d_tok_ids), @ptrCast(st0.h_step_params + 20), @sizeOf(i32));
                if (tokens.len > 1) {
                    try cuda.d2d(
                        st0.cuda_ctx,
                        @ptrCast(st0.d_tok_ids + 1),
                        @ptrCast(st0.d_mtp_draft_ids),
                        (tokens.len - 1) * @sizeOf(i32),
                    );
                }
            } else {
                try ops.uploadTokIdsPinned(st0, tokens);
            }
        } else {
            var tp: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
            const emb_dst: [*]f32 = if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur;
            try ops.embedLookup(self, st0, tokens, emb_dst, false);
            if (self.active_vision_prefill) |avp| {
                const n_embd: usize = self.cfg.embedding_length;
                const chunk_end = pos_start + tokens.len;
                for (avp.spans, 0..) |sp, idx| {
                    const sp_start: usize = sp.start_pos;
                    const sp_end: usize = sp_start + sp.len;
                    const lo = @max(pos_start, sp_start);
                    const hi = @min(chunk_end, sp_end);
                    if (hi > lo) {
                        const vis_off = lo - sp_start;
                        const dst_off = lo - pos_start;
                        const n_vis = hi - lo;
                        const src_slice = avp.embeds_f16[idx][vis_off * n_embd .. (vis_off + n_vis) * n_embd];
                        try cuda.h2d(st0.cuda_ctx, @ptrCast(st0.d_vis_chunk_f16), @ptrCast(src_slice.ptr), src_slice.len * @sizeOf(u16));
                        try vision_cuda.visionScatterF16ToF32(st0.cuda_ctx, st0.d_vis_chunk_f16, emb_dst, @intCast(dst_off), @intCast(n_vis), @intCast(n_embd));
                    }
                }
            }
            ops.profMark(self, st0, &self.prof_us_embed, &tp);
        }
    }

    if (self.active_vision_prefill) |avp| {
        const m_bytes = tokens.len * @sizeOf(i32);
        for (self.stages) |*st| {
            cuda.bindThread(st.cuda_ctx);
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_mrope_t), @ptrCast(avp.pos_t.ptr + pos_start), m_bytes);
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_mrope_h), @ptrCast(avp.pos_h.ptr + pos_start), m_bytes);
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_mrope_w), @ptrCast(avp.pos_w.ptr + pos_start), m_bytes);
        }
    }

    const slot_idx = ctx.rs_slot_idx orelse 0;
    const can_graph = !is_prefill and
        slot_idx == 0 and
        ctx.mrope_delta == 0 and
        self.use_cuda_graph and
        !self.prof_enabled and
        (pos_start + tokens.len <= types.MAX_GRAPH_POS) and
        (compute_logits_rows == tokens.len) and
        ((gdn_save_pending != 0 and save_mtp_h) or (gdn_save_pending == 0 and tokens.len == 1 and save_mtp_h == self.use_mtp));

    const attn_tier = types.attnTier(self.cfg, pos_start + tokens.len);

    for (self.stages, 0..) |*st, s_idx| {
        cuda.bindThread(st.cuda_ctx);
        const stage_embed_in_graph = (s_idx == 0) and embed_in_graph;

        if (can_graph) {
            st.h_step_params[0] = @intCast(pos_start);
            st.h_step_params[1] = gdn_n_replay;
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params), @ptrCast(st.h_step_params), 2 * @sizeOf(i32));
            if (use_fused and st.is_last and st.last_think_end_id != think_end_id) {
                st.h_step_params[15] = think_end_id;
                try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params + 15), @ptrCast(st.h_step_params + 15), @sizeOf(i32));
                st.last_think_end_id = think_end_id;
            }

            const phase_i = gdn_pend_phase & 1;
            const save_i: usize = @intCast(gdn_save_pending & 1);

            if (self.cfg.is_qwen4 and st.has_ple) {
                // Async Split-PLE Overlap:
                // 1) Ensure previous step dma_stream H2D finished reading h_ple_scratch (~1us, already idle).
                // 2) Record prior compute completion for dma_stream (GPU event, 0 CPU sync) so d_ple_embd has 0 WAR hazard.
                // 3) Immediately launch pre-PLE graph (Embed + HC widen + Layers [0..ple_layer_id)).
                // 4) Concurrently run CPU 3-gram PLE lookup into pinned h_ple_scratch + async dma_stream H2D.
                // 5) Hardware event sync (computeWaitDma, 0 CPU sync!) -> launch post-PLE graph!
                try cuda.dmaSync(st.cuda_ctx);
                try cuda.dmaWaitCompute(st.cuda_ctx);

                const pre_slot = &st.trunk_pre_ple_graphs[tokens.len][phase_i][attn_tier][save_i];
                if (pre_slot.* == null) {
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
                        null,
                        stage_embed_in_graph,
                        .pre_ple,
                    );
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    pre_slot.* = g;
                }
                try cuda.graphLaunch(st.cuda_ctx, pre_slot.*.?);

                ops.pleLookupToHost(self, ctx.tokens.items, tokens, pos_start);
                try cuda.dmaH2DAsync(
                    st.cuda_ctx,
                    @ptrCast(st.d_ple_embd),
                    @ptrCast(self.h_ple_scratch.ptr),
                    tokens.len * self.cfg.ple_embed_dim * @sizeOf(f32),
                );
                try cuda.computeWaitDma(st.cuda_ctx);

                const post_slot = &st.trunk_graphs[tokens.len][phase_i][attn_tier][save_i][@intFromBool(use_fused)];
                if (post_slot.* == null) {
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
                        if (use_fused and st.is_last) st.d_step_params + 15 else null,
                        false,
                        .post_ple,
                    );
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    post_slot.* = g;
                }
                try cuda.graphLaunch(st.cuda_ctx, post_slot.*.?);
            } else {
                const gslot = &st.trunk_graphs[tokens.len][phase_i][attn_tier][save_i][@intFromBool(use_fused)];
                if (gslot.* == null) {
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
                        if (use_fused and st.is_last) st.d_step_params + 15 else null,
                        stage_embed_in_graph,
                        .full,
                    );
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    gslot.* = g;
                }
                try cuda.graphLaunch(st.cuda_ctx, gslot.*.?);
            }
        } else {
            try trunk.enqueueTrunkStageSplit(
                self,
                st,
                s_idx,
                ctx,
                slot_idx,
                tokens,
                pos_start,
                null,
                null,
                attn_tier,
                false,
                compute_logits_rows,
                save_mtp_h,
                gdn_n_replay,
                gdn_save_pending,
                gdn_pend_phase,
                use_fused,
                think_end_id,
                null,
                stage_embed_in_graph,
                .full,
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
