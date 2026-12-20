const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const gguf = @import("../format/gguf.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const hyper_conn = @import("hyper_conn.zig");
const global_loop = @import("global_loop.zig");
const global_loop_dense = @import("global_loop_dense.zig");
const tp_comm = @import("tp_comm.zig");

/// Dual-GPU Tensor Parallel execution path for Read-Only Global Context Review.
fn runReviewIterTpEager(self: *types.Engine, slot_idx: usize, pos_star: usize, prompt_len: usize, is_sparse: bool) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const tp = &self.tp_ctx.?;
    const gl0 = &st0.tp_weights.?.global_loop;
    const gl1 = &st1.tp_weights.?.global_loop;
    const rs = gl0.review_start;
    const re = gl0.review_end;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);

    cuda.bindThread(st0.cuda_ctx);
    try global_loop.applyFeedbackCond(self, st0, st0.d_global_h20_cur, st0.d_loop_h0, st0.d_x_cur);
    cuda.bindThread(st1.cuda_ctx);
    try global_loop.applyFeedbackCond(self, st1, st1.d_global_h20_cur, st1.d_loop_h0, st1.d_x_cur);

    for (rs..re) |il| {
        const ad0 = &gl0.adapters[il - rs];
        const ad1 = &gl1.adapters[il - rs];
        cuda.bindThread(st0.cuda_ctx);
        try global_loop.runReviewLayerAttn(self, st0, slot_idx, il, ad0, pos_star, null, prompt_len, null, is_sparse);
        cuda.bindThread(st1.cuda_ctx);
        try global_loop.runReviewLayerAttn(self, st1, slot_idx, il, ad1, pos_star, null, prompt_len, null, is_sparse);
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, 1, n_embd, false);

        cuda.bindThread(st0.cuda_ctx);
        try global_loop.runReviewLayerMlp(self, st0, il, ad0);
        cuda.bindThread(st1.cuda_ctx);
        try global_loop.runReviewLayerMlp(self, st1, il, ad1);
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, 1, n_embd, false);

        cuda.bindThread(st0.cuda_ctx);
        try global_loop.finishReviewLayerMlp(self, st0, il, ad0);
        cuda.bindThread(st1.cuda_ctx);
        try global_loop.finishReviewLayerMlp(self, st1, il, ad1);
    }

    cuda.bindThread(st0.cuda_ctx);
    try global_loop.applyOutGate(self, st0, st0.d_loop_h0, st0.d_x_cur, st0.d_loop_h1);
    cuda.bindThread(st1.cuda_ctx);
    try global_loop.applyOutGate(self, st1, st1.d_loop_h0, st1.d_x_cur, st1.d_loop_h1);
}

pub fn runGlobalContextReviewTp(
    self: *types.Engine,
    slot_idx: usize,
    pos_star: usize,
    prompt_len: usize,
    logit_row: usize,
    h40_from_nextn: bool,
    k_iters: u8,
) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const pair = [_]*types.GpuStage{ st0, st1 };
    const tp = &self.tp_ctx.?;
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const row_bytes = hc_dim * @sizeOf(f32);

    for (pair) |sr| {
        cuda.bindThread(sr.cuda_ctx);
        const h20_src = sr.d_global_h20_batch + logit_row * hc_dim;
        const h40_src = (if (h40_from_nextn) sr.d_h_nextn_batch else sr.d_global_h40_batch) + logit_row * hc_dim;
        try cuda.d2d(sr.cuda_ctx, @ptrCast(sr.d_global_h20_cur), @ptrCast(h20_src), row_bytes);
        try cuda.d2d(sr.cuda_ctx, @ptrCast(sr.d_loop_h0), @ptrCast(h40_src), row_bytes);
    }

    const is_sparse = gguf.hasQsa(self.cfg) and
        ((pos_star + 1) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
    const can_graph = self.use_cuda_graph and !self.prof_enabled and (tp.mode != cuda.c.ORLM_TP_EVENT_BOUNCE) and (slot_idx < types.MAX_BATCH) and (pos_star + 1 <= types.MAX_GRAPH_POS) and self.active_rope_delta == 0;

    if (can_graph) {
        for (pair) |sr| {
            cuda.bindThread(sr.cuda_ctx);
            sr.h_step_params[16] = @intCast(pos_star);
            sr.h_step_params[17] = @intCast(prompt_len);
            try cuda.h2d(sr.cuda_ctx, @ptrCast(sr.d_step_params + 16), @ptrCast(sr.h_step_params + 16), 2 * @sizeOf(i32));
        }
        const g0 = try global_loop.captureOrGetReviewGraph(self, st0, slot_idx, is_sparse, true);
        const g1 = try global_loop.captureOrGetReviewGraph(self, st1, slot_idx, is_sparse, true);
        var iter: u8 = 0;
        while (iter < k_iters) : (iter += 1) {
            try tp_comm.launchPairedGraphs(st0, g0, st1, g1);
            if (iter + 1 < k_iters) {
                for (pair) |sr| {
                    cuda.bindThread(sr.cuda_ctx);
                    try cuda.d2d(sr.cuda_ctx, @ptrCast(sr.d_loop_h0), @ptrCast(sr.d_loop_h1), row_bytes);
                }
            }
        }
    } else {
        var iter: u8 = 0;
        while (iter < k_iters) : (iter += 1) {
            try runReviewIterTpEager(self, slot_idx, pos_star, prompt_len, is_sparse);
            if (iter + 1 < k_iters) {
                for (pair) |sr| {
                    cuda.bindThread(sr.cuda_ctx);
                    try cuda.d2d(sr.cuda_ctx, @ptrCast(sr.d_loop_h0), @ptrCast(sr.d_loop_h1), row_bytes);
                }
            }
        }
    }

    for (pair) |sr| {
        cuda.bindThread(sr.cuda_ctx);
        const tw = &sr.tp_weights.?;
        const lv: usize = @intCast(sr.local_vocab_size);
        if (self.cfg.is_qwen4) {
            try hyper_conn.hcMix(self, sr, tw.trunk_hc_mixer, sr.d_loop_h1, sr.d_x_norm, sr.d_hc_sub, null, 1, false, false);
            try ops.linearDecode(sr, tw.output_lm_head, null, sr.d_hc_sub, sr.d_logits + logit_row * lv, 1, 0);
        } else {
            try global_loop_dense.projectFinalLogitsDense(self, sr, tw.output_norm.?, tw.output_lm_head, logit_row, lv);
        }
    }
    self.last_trunk_fused = false;
}
