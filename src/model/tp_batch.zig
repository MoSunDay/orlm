const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const trunk = @import("trunk.zig");
const tp_comm = @import("tp_comm.zig");
const batch_forward = @import("batch_forward.zig");

pub fn batchAttnTier(self: *const types.Engine, seqs: []const types.BatchedSeqInput) usize {
    var max_pos: usize = 0;
    for (seqs) |sq| {
        if (sq.pos > max_pos) max_pos = sq.pos;
    }
    if (gguf.hasQsa(self.cfg)) {
        const block_topk = self.cfg.indexer_budget / self.cfg.indexer_compress_ratio;
        if ((max_pos + 1) / self.cfg.indexer_compress_ratio > block_topk) return 2;
        return if (max_pos + 1 <= 160) 0 else 1;
    }
    if (max_pos + 1 <= 160) return 0;
    if (max_pos + 1 <= 2048) return 1;
    return 2;
}

pub fn isCanonicalSlots(seqs: []const types.BatchedSeqInput) bool {
    for (seqs, 0..) |sq, b| {
        if (sq.slot_idx != b) return false;
    }
    return true;
}

pub fn canUseBatchedGraph(self: *const types.Engine, seqs: []const types.BatchedSeqInput) bool {
    if (seqs.len < 2 or seqs.len > types.MAX_BATCH) return false;
    if (!self.use_cuda_graph or self.prof_enabled or self.loop.present) return false;
    if (self.parallel_mode == .tp) {
        if (self.tp_ctx == null or self.tp_ctx.?.mode == cuda.c.ORLM_TP_EVENT_BOUNCE) return false;
    }
    if (gguf.hasQsa(self.cfg) and !isCanonicalSlots(seqs)) return false;
    return true;
}

fn fillBatchMeta(seqs: []const types.BatchedSeqInput, toks_out: *[types.MAX_BATCH]i32) cuda.c.orlm_batch_meta_t {
    var meta = cuda.c.orlm_batch_meta_t{ .pos = .{0} ** 6, .slot = .{0} ** 6 };
    for (seqs, 0..) |sq, b| {
        toks_out[b] = sq.token;
        meta.pos[b] = @intCast(sq.pos);
        meta.slot[b] = @intCast(sq.slot_idx);
    }
    return meta;
}

fn uploadBatchMeta(st: *types.GpuStage, meta: cuda.c.orlm_batch_meta_t) !void {
    st.h_batch_meta.* = meta;
    try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_batch_meta), @ptrCast(st.h_batch_meta), @sizeOf(cuda.c.orlm_batch_meta_t));
}

fn captureOrGetBatchGraph(
    self: *types.Engine,
    st: *types.GpuStage,
    s_idx: usize,
    B: usize,
    attn_tier: usize,
    use_fused: bool,
    embed_in_graph: bool,
    split: batch_forward.BatchSplit,
) !*cuda.CudaGraph {
    const fidx: usize = @intFromBool(use_fused);
    const gslot: *?*cuda.CudaGraph = if (split == .pre_ple)
        &st.batch_pre_ple_graphs[B][attn_tier]
    else
        &st.batch_graphs[B][attn_tier][fidx];
    if (gslot.*) |g| return g;

    cuda.bindThread(st.cuda_ctx);
    const g = try cuda.graphBegin(st.cuda_ctx);
    var ended = false;
    errdefer {
        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
        cuda.graphDestroy(g);
    }
    const dummy_meta = cuda.c.orlm_batch_meta_t{ .pos = .{0} ** 6, .slot = .{0} ** 6 };
    try batch_forward.enqueueBatchedStageSplit(
        self,
        st,
        s_idx,
        null,
        @intCast(B),
        dummy_meta,
        st.d_batch_meta,
        attn_tier,
        use_fused,
        embed_in_graph,
        split,
    );
    ended = true;
    try cuda.graphEnd(st.cuda_ctx, g);
    gslot.* = g;
    return g;
}

/// Single-GPU / PP Batched CUDA Graph path (with Split-PLE DMA overlap on Qwen4).
pub fn forwardTrunkBatchedPpGraph(self: *types.Engine, seqs: []const types.BatchedSeqInput, use_fused: bool) !void {
    const B = seqs.len;
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const attn_tier = batchAttnTier(self, seqs);
    var toks_buf: [types.MAX_BATCH]i32 = undefined;
    const meta = fillBatchMeta(seqs, &toks_buf);
    const embed_in_graph = (self.token_embd != null);

    {
        const st0 = &self.stages[0];
        cuda.bindThread(st0.cuda_ctx);
        if (embed_in_graph) {
            try ops.uploadTokIdsPinned(st0, toks_buf[0..B]);
        } else {
            const dst0 = if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur;
            try ops.embedLookup(self, st0, toks_buf[0..B], dst0, false);
        }
    }

    for (self.stages, 0..) |*st, s_idx| {
        cuda.bindThread(st.cuda_ctx);
        try uploadBatchMeta(st, meta);
        const st_emb = (s_idx == 0) and embed_in_graph;
        if (self.cfg.is_qwen4 and st.has_ple) {
            try cuda.dmaSync(st.cuda_ctx);
            try cuda.dmaWaitCompute(st.cuda_ctx);
            const pre = try captureOrGetBatchGraph(self, st, s_idx, B, attn_tier, use_fused, st_emb, .pre_ple);
            try cuda.graphLaunch(st.cuda_ctx, pre);

            batch_forward.pleLookupBatchedToHost(self, seqs);
            try cuda.dmaH2DAsync(st.cuda_ctx, @ptrCast(st.d_ple_embd), @ptrCast(self.h_ple_scratch.ptr), B * self.cfg.ple_embed_dim * @sizeOf(f32));
            try cuda.computeWaitDma(st.cuda_ctx);

            const post = try captureOrGetBatchGraph(self, st, s_idx, B, attn_tier, use_fused, false, .post_ple);
            try cuda.graphLaunch(st.cuda_ctx, post);
        } else {
            const g = try captureOrGetBatchGraph(self, st, s_idx, B, attn_tier, use_fused, st_emb, .full);
            try cuda.graphLaunch(st.cuda_ctx, g);
        }

        if (s_idx + 1 < self.stages.len) {
            const nxt = &self.stages[s_idx + 1];
            try cuda.p2pCopy(nxt.cuda_ctx, @ptrCast(nxt.d_x_cur), st.cuda_ctx, @ptrCast(st.d_x_cur), B * hc_dim * @sizeOf(f32));
        }
    }
}

/// TP=2 Batched Decode entry:
/// - Paired Batched CUDA Graph (Split-PLE overlap on Qwen4, single full graph on Qwen3.8/GGUF);
/// - Lockstep layer-by-layer eager fallback for --no-cuda-graph, EVENT_BOUNCE, or non-canonical QSA tails.
pub fn forwardTrunkBatchedTp(self: *types.Engine, seqs: []const types.BatchedSeqInput, all_greedy: bool) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const pair = [_]*types.GpuStage{ st0, st1 };
    const B = seqs.len;
    const use_fused = all_greedy and trunk.canFuseLmHead(self);
    self.last_trunk_fused = false;
    self.last_batch_fused = use_fused;
    const attn_tier = batchAttnTier(self, seqs);
    var toks_buf: [types.MAX_BATCH]i32 = undefined;
    const meta = fillBatchMeta(seqs, &toks_buf);
    const embed_in_graph = (st0.tp_weights.?.token_embd != null);

    if (canUseBatchedGraph(self, seqs)) {
        if (embed_in_graph) {
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try ops.uploadTokIdsPinned(st, toks_buf[0..B]);
            }
        } else {
            const dst0 = if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur;
            const dst1 = if (self.cfg.is_qwen4) st1.d_hc_sub else st1.d_x_cur;
            try tp_comm.embedLookupTpPaired(self, toks_buf[0..B], null, null, dst0, dst1, false);
        }
        for (pair) |st| {
            cuda.bindThread(st.cuda_ctx);
            try uploadBatchMeta(st, meta);
        }

        if (self.cfg.is_qwen4 and st0.has_ple) {
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.dmaSync(st.cuda_ctx);
                try cuda.dmaWaitCompute(st.cuda_ctx);
            }
            const pre0 = try captureOrGetBatchGraph(self, st0, 0, B, attn_tier, use_fused, embed_in_graph, .pre_ple);
            const pre1 = try captureOrGetBatchGraph(self, st1, 1, B, attn_tier, use_fused, embed_in_graph, .pre_ple);
            try tp_comm.launchPairedGraphs(st0, pre0, st1, pre1);

            batch_forward.pleLookupBatchedToHost(self, seqs);
            const ple_bytes = B * self.cfg.ple_embed_dim * @sizeOf(f32);
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.dmaH2DAsync(st.cuda_ctx, @ptrCast(st.d_ple_embd), @ptrCast(self.h_ple_scratch.ptr), ple_bytes);
                try cuda.computeWaitDma(st.cuda_ctx);
            }

            const post0 = try captureOrGetBatchGraph(self, st0, 0, B, attn_tier, use_fused, false, .post_ple);
            const post1 = try captureOrGetBatchGraph(self, st1, 1, B, attn_tier, use_fused, false, .post_ple);
            try tp_comm.launchPairedGraphs(st0, post0, st1, post1);
            return;
        }

        const g0 = try captureOrGetBatchGraph(self, st0, 0, B, attn_tier, use_fused, embed_in_graph, .full);
        const g1 = try captureOrGetBatchGraph(self, st1, 1, B, attn_tier, use_fused, embed_in_graph, .full);
        try tp_comm.launchPairedGraphs(st0, g0, st1, g1);
        return;
    }

    try forwardTrunkBatchedTpEager(self, seqs, toks_buf[0..B], meta, attn_tier, use_fused);
}

fn forwardTrunkBatchedTpEager(
    self: *types.Engine,
    seqs: []const types.BatchedSeqInput,
    tokens: []const i32,
    meta: cuda.c.orlm_batch_meta_t,
    attn_tier: usize,
    use_fused: bool,
) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const pair = [_]*types.GpuStage{ st0, st1 };
    const tp = &self.tp_ctx.?;
    const B: i32 = @intCast(seqs.len);
    const B_u = seqs.len;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const ple_lid: usize = if (self.cfg.is_qwen4 and self.ple.present and self.cfg.ple_layer_id >= 0) @intCast(self.cfg.ple_layer_id) else self.cfg.block_count;

    const emb0 = if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur;
    const emb1 = if (self.cfg.is_qwen4) st1.d_hc_sub else st1.d_x_cur;
    try tp_comm.embedLookupTpPaired(self, tokens, null, null, emb0, emb1, false);
    if (self.cfg.is_qwen4) {
        for (pair) |st| {
            cuda.bindThread(st.cuda_ctx);
            try cuda.check(cuda.c.orlm_hc_widen(st.cuda_ctx, st.d_hc_sub, st.d_x_cur, B, @intCast(self.cfg.hc_count), n_embd));
        }
    }

    var h_ready: [2]bool = .{ false, false };
    const l0 = st0.tp_weights.?.layers;
    const l1 = st1.tp_weights.?.layers;
    for (0..self.cfg.block_count) |il| {
        if (self.cfg.is_qwen4 and self.ple.present and il == ple_lid) {
            batch_forward.pleLookupBatchedToHost(self, seqs);
            const ple_b = B_u * self.cfg.ple_embed_dim * @sizeOf(f32);
            for (pair, 0..) |st, r| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_ple_embd), @ptrCast(self.h_ple_scratch.ptr), ple_b);
                try batch_forward.runBatchedPleGpu(self, st, seqs, B, null);
                h_ready[r] = false;
            }
        }
        if (self.global_loop.present and !use_fused and il == self.global_loop.review_start) {
            for (pair) |st| {
                cuda.bindThread(st.cuda_ctx);
                try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h20_batch), @ptrCast(st.d_x_cur), B_u * hc_dim * @sizeOf(f32));
            }
        }

        const fuse_next = (il + 1 < self.cfg.block_count) and !(self.ple.present and il + 1 == ple_lid);
        const nw0: ?[*]const f32 = if (fuse_next) l0[il + 1].attn_hc.hc_norm else null;
        const nw1: ?[*]const f32 = if (fuse_next) l1[il + 1].attn_hc.hc_norm else null;

        cuda.bindThread(st0.cuda_ctx);
        try batch_forward.runBatchedLayerAttn(self, st0, seqs, B, meta, null, attn_tier, il, l0[il].recr_idx, l0[il].attn_idx, null, null, null, &h_ready[0]);
        cuda.bindThread(st1.cuda_ctx);
        try batch_forward.runBatchedLayerAttn(self, st1, seqs, B, meta, null, attn_tier, il, l1[il].recr_idx, l1[il].attn_idx, null, null, null, &h_ready[1]);
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, B, n_embd, false);

        cuda.bindThread(st0.cuda_ctx);
        try batch_forward.runBatchedLayerMlp(self, st0, B, il, null, true, &h_ready[0], nw0);
        cuda.bindThread(st1.cuda_ctx);
        try batch_forward.runBatchedLayerMlp(self, st1, B, il, null, true, &h_ready[1], nw1);

        if (self.cfg.is_qwen4) {
            try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, B, n_embd, false);
            cuda.bindThread(st0.cuda_ctx);
            try batch_forward.finishBatchedMlpHc(self, st0, B, il, null, &h_ready[0], nw0);
            cuda.bindThread(st1.cuda_ctx);
            try batch_forward.finishBatchedMlpHc(self, st1, B, il, null, &h_ready[1], nw1);
        } else {
            try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_x_cur, st1.d_delta, st1.d_x_cur, B, n_embd, true);
        }
    }

    cuda.bindThread(st0.cuda_ctx);
    const lmi0 = try batch_forward.prepBatchedLmHeadInput(self, st0, B, self.global_loop.present and !use_fused);
    cuda.bindThread(st1.cuda_ctx);
    const lmi1 = try batch_forward.prepBatchedLmHeadInput(self, st1, B, self.global_loop.present and !use_fused);

    if (use_fused) {
        try tp_comm.vocabParallelArgmaxProbePaired(tp, st0, st1, lmi0.lm_head, lmi1.lm_head, lmi0.x_in, lmi1.x_in, st0.d_argmax_out, st1.d_argmax_out, null, null, B, -1, null, null);
    } else {
        cuda.bindThread(st0.cuda_ctx);
        try ops.linearDecode(st0, lmi0.lm_head, lmi0.x_q8, lmi0.x_in, st0.d_logits, B, 0);
        cuda.bindThread(st1.cuda_ctx);
        try ops.linearDecode(st1, lmi1.lm_head, lmi1.x_q8, lmi1.x_in, st1.d_logits, B, 0);
    }
}
