const std = @import("std");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");

pub const MAX_TP_PROBE_ROWS: usize = 16;
pub const TpContext = types.TpContext;

pub fn modeName(m: cuda.TpTransport) []const u8 {
    return switch (m) {
        cuda.c.ORLM_TP_ZERO_COPY_HOST => "ZERO_COPY_HOST",
        cuda.c.ORLM_TP_DIRECT_P2P => "DIRECT_P2P",
        cuda.c.ORLM_TP_EVENT_BOUNCE => "EVENT_BOUNCE",
        else => "AUTO",
    };
}

pub fn init(st0: *types.GpuStage, st1: *types.GpuStage, req_mode: cuda.TpTransport, n_embd: usize) !TpContext {
    const max_elems: i32 = @intCast(@min(@as(usize, 65536), @max(types.MAX_VERIFY_M * n_embd, @as(usize, 32768))));
    const comm = cuda.c.orlm_tp_comm_init(st0.cuda_ctx, st1.cuda_ctx, req_mode, max_elems) orelse return error.TpCommInitFailed;
    errdefer cuda.c.orlm_tp_comm_destroy(comm);

    const pbytes = MAX_TP_PROBE_ROWS * @sizeOf(cuda.VocabProbePartial);
    const p0_raw = try cuda.mallocOn(st0.device_id, pbytes);
    errdefer cuda.freeOn(st0.device_id, p0_raw);
    const p1_raw = try cuda.mallocOn(st1.device_id, pbytes);
    errdefer cuda.freeOn(st1.device_id, p1_raw);

    const active_mode = cuda.c.orlm_tp_comm_mode(comm);
    std.debug.print("[ORLM] TP=2 Comm ready: mode={s} (GPUs {d},{d}, max_elems={d})\n", .{ modeName(active_mode), st0.device_id, st1.device_id, max_elems });
    return TpContext{
        .comm = comm,
        .mode = active_mode,
        .max_elems = max_elems,
        .d_probe_partial = .{ @ptrCast(@alignCast(p0_raw)), @ptrCast(@alignCast(p1_raw)) },
    };
}

pub fn deinit(tp: *TpContext, dev0: i32, dev1: i32) void {
    cuda.freeOn(dev1, @ptrCast(tp.d_probe_partial[1]));
    cuda.freeOn(dev0, @ptrCast(tp.d_probe_partial[0]));
    cuda.c.orlm_tp_comm_destroy(tp.comm);
}

/// Enqueue single-rank AllReduce (used during CUDA Graph capture; runs lockstep on paired launch).
pub fn allReduceHiddenRank(tp: *TpContext, st: *types.GpuStage, src_f32: [*]const f32, dst_f32: [*]f32, M: i32, hidden_size: i32, add_to_dst: bool) !void {
    const use_fp8: c_int = if (tp.use_fp8_allreduce and M <= 16 and (hidden_size & 15) == 0) 1 else 0;
    try cuda.check(cuda.c.orlm_tp2_allreduce_f32(tp.comm, st.cuda_ctx, @intCast(st.tp_rank), src_f32, dst_f32, M, hidden_size, @intFromBool(add_to_dst), use_fp8));
}

/// Lockstep paired AllReduce for eager mode (Prefill M<=1024 and --no-cuda-graph decode).
pub fn allReduceHiddenPaired(
    tp: *TpContext,
    st0: *types.GpuStage,
    st1: *types.GpuStage,
    src0: [*]const f32,
    dst0: [*]f32,
    src1: [*]const f32,
    dst1: [*]f32,
    M: i32,
    hidden_size: i32,
    add_to_dst: bool,
) !void {
    const chunk_m: i32 = @max(@as(i32, 1), @divTrunc(tp.max_elems, hidden_size));
    const use_fp8: c_int = if (tp.use_fp8_allreduce and M <= 16 and (hidden_size & 15) == 0) 1 else 0;
    const h_u: usize = @intCast(hidden_size);
    var m0: i32 = 0;
    while (m0 < M) {
        const cm: i32 = @min(chunk_m, M - m0);
        const off: usize = @as(usize, @intCast(m0)) * h_u;
        if (tp.mode == cuda.c.ORLM_TP_EVENT_BOUNCE) {
            try cuda.check(cuda.c.orlm_tp2_allreduce_event_bounce(tp.comm, st0.cuda_ctx, st1.cuda_ctx, src0 + off, dst0 + off, src1 + off, dst1 + off, cm * hidden_size, @intFromBool(add_to_dst)));
        } else {
            cuda.bindThread(st0.cuda_ctx);
            try cuda.check(cuda.c.orlm_tp2_allreduce_f32(tp.comm, st0.cuda_ctx, 0, src0 + off, dst0 + off, cm, hidden_size, @intFromBool(add_to_dst), use_fp8));
            cuda.bindThread(st1.cuda_ctx);
            try cuda.check(cuda.c.orlm_tp2_allreduce_f32(tp.comm, st1.cuda_ctx, 1, src1 + off, dst1 + off, cm, hidden_size, @intFromBool(add_to_dst), use_fp8));
        }
        m0 += cm;
    }
}

/// On-GPU sharded BF16 embed lookup + AllReduce for a single rank (100% CUDA-Graph safe).
pub fn embedLookupTpRank(self: *types.Engine, st: *types.GpuStage, d_tok_ids: [*]const i32, dst_dev: [*]f32, M: i32) !void {
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const te = st.tp_weights.?.token_embd.?;
    try cuda.check(cuda.c.orlm_embed_lookup_sharded(st.cuda_ctx, te.ptr, d_tok_ids, dst_dev, M, n_embd, st.vocab_offset, st.local_vocab_size));
    try allReduceHiddenRank(&self.tp_ctx.?, st, dst_dev, dst_dev, M, n_embd, false);
}

/// Lockstep paired embed lookup for eager mode (uses GPU sharded BF16 when available, else host mmap).
pub fn embedLookupTpPaired(self: *types.Engine, tokens: []const i32, d_tok0: ?[*]const i32, d_tok1: ?[*]const i32, dst0: [*]f32, dst1: [*]f32, use_mtp_buf: bool) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const M: i32 = @intCast(tokens.len);
    const n_embd: usize = self.cfg.embedding_length;

    if (st0.tp_weights.?.token_embd != null and st1.tp_weights.?.token_embd != null) {
        const t0 = d_tok0 orelse blk: {
            cuda.bindThread(st0.cuda_ctx);
            try ops.uploadTokIdsPinned(st0, tokens);
            break :blk st0.d_tok_ids;
        };
        const t1 = d_tok1 orelse blk: {
            cuda.bindThread(st1.cuda_ctx);
            try ops.uploadTokIdsPinned(st1, tokens);
            break :blk st1.d_tok_ids;
        };
        cuda.bindThread(st0.cuda_ctx);
        try cuda.check(cuda.c.orlm_embed_lookup_sharded(st0.cuda_ctx, st0.tp_weights.?.token_embd.?.ptr, t0, dst0, M, @intCast(n_embd), st0.vocab_offset, st0.local_vocab_size));
        cuda.bindThread(st1.cuda_ctx);
        try cuda.check(cuda.c.orlm_embed_lookup_sharded(st1.cuda_ctx, st1.tp_weights.?.token_embd.?.ptr, t1, dst1, M, @intCast(n_embd), st1.vocab_offset, st1.local_vocab_size));
        try allReduceHiddenPaired(&self.tp_ctx.?, st0, st1, dst0, dst0, dst1, dst1, M, @intCast(n_embd), false);
        return;
    }

    const eb = self.host_embed_bf16.?;
    const h_buf = if (use_mtp_buf) self.h_mtp_embed_scratch else self.h_embed_scratch;
    for (tokens, 0..) |tid, m| {
        const row_off = @as(usize, @intCast(tid)) * n_embd * 2;
        const dst_row = h_buf[m * n_embd .. (m + 1) * n_embd];
        for (0..n_embd) |k| dst_row[k] = safetensors.bf16ToF32(std.mem.readInt(u16, eb[row_off + k * 2 ..][0..2], .little));
    }
    const n_bytes = tokens.len * n_embd * @sizeOf(f32);
    cuda.bindThread(st0.cuda_ctx);
    try cuda.h2d(st0.cuda_ctx, @ptrCast(dst0), @ptrCast(h_buf.ptr), n_bytes);
    cuda.bindThread(st1.cuda_ctx);
    try cuda.h2d(st1.cuda_ctx, @ptrCast(dst1), @ptrCast(h_buf.ptr), n_bytes);
    if (tokens.len > types.MAX_VERIFY_M) {
        try cuda.sync(st0.cuda_ctx);
        try cuda.sync(st1.cuda_ctx);
    }
}

/// Single-rank Vocab-Parallel LM-Head + Argmax/Probe reduction (for CUDA Graph capture).
pub fn vocabParallelArgmaxProbeRank(tp: *TpContext, st: *types.GpuStage, lm_head: types.GpuTensor, x_f32: [*]const f32, out_ids_dev: [*]i32, out_probe_dev: ?[*]f32, M: i32, think_end_id: i32, think_end_id_dev: ?[*]const i32) !void {
    const r = st.tp_rank;
    const is_fp8: c_int = if (lm_head.qtype == cuda.c.ORLM_TYPE_FP8_B128) 1 else 0;
    try cuda.check(cuda.c.orlm_lm_head_wmma_argmax_probe(st.cuda_ctx, lm_head.ptr, lm_head.scales_ptr, x_f32, @ptrCast(st.d_logits), null, null, tp.d_probe_partial[r], M, lm_head.n_rows, lm_head.n_cols, is_fp8, st.vocab_offset, think_end_id, think_end_id_dev));
    try cuda.check(cuda.c.orlm_tp2_reduce_argmax_probe(tp.comm, st.cuda_ctx, @intCast(r), tp.d_probe_partial[r], out_ids_dev, out_probe_dev, M));
}

/// Lockstep paired Vocab-Parallel LM-Head + Argmax/Probe reduction (eager mode, zero spin waste).
pub fn vocabParallelArgmaxProbePaired(
    tp: *TpContext,
    st0: *types.GpuStage,
    st1: *types.GpuStage,
    lm0: types.GpuTensor,
    lm1: types.GpuTensor,
    x0: [*]const f32,
    x1: [*]const f32,
    ids0: [*]i32,
    ids1: [*]i32,
    probe0: ?[*]f32,
    probe1: ?[*]f32,
    M: i32,
    think_end_id: i32,
    te_dev0: ?[*]const i32,
    te_dev1: ?[*]const i32,
) !void {
    const is_fp8: c_int = if (lm0.qtype == cuda.c.ORLM_TYPE_FP8_B128) 1 else 0;
    cuda.bindThread(st0.cuda_ctx);
    try cuda.check(cuda.c.orlm_lm_head_wmma_argmax_probe(st0.cuda_ctx, lm0.ptr, lm0.scales_ptr, x0, @ptrCast(st0.d_logits), null, null, tp.d_probe_partial[0], M, lm0.n_rows, lm0.n_cols, is_fp8, st0.vocab_offset, think_end_id, te_dev0));
    cuda.bindThread(st1.cuda_ctx);
    try cuda.check(cuda.c.orlm_lm_head_wmma_argmax_probe(st1.cuda_ctx, lm1.ptr, lm1.scales_ptr, x1, @ptrCast(st1.d_logits), null, null, tp.d_probe_partial[1], M, lm1.n_rows, lm1.n_cols, is_fp8, st1.vocab_offset, think_end_id, te_dev1));
    cuda.bindThread(st0.cuda_ctx);
    try cuda.check(cuda.c.orlm_tp2_reduce_argmax_probe(tp.comm, st0.cuda_ctx, 0, tp.d_probe_partial[0], ids0, probe0, M));
    cuda.bindThread(st1.cuda_ctx);
    try cuda.check(cuda.c.orlm_tp2_reduce_argmax_probe(tp.comm, st1.cuda_ctx, 1, tp.d_probe_partial[1], ids1, probe1, M));
}

/// Single-rank Vocab-Parallel INT4-G32 MTP draft head + global argmax (CUDA Graph safe).
pub fn vocabParallelInt4ArgmaxRank(tp: *TpContext, st: *types.GpuStage, q4h: types.Int4G32Head, x_f32: [*]const f32, out_ids_dev: [*]i32) !void {
    const r = st.tp_rank;
    try cuda.check(cuda.c.orlm_int4_g32_lm_head_partial(st.cuda_ctx, q4h.w, q4h.s, x_f32, st.d_logits, tp.d_probe_partial[r], q4h.n_rows, q4h.n_cols, st.vocab_offset));
    try cuda.check(cuda.c.orlm_tp2_reduce_argmax_probe(tp.comm, st.cuda_ctx, @intCast(r), tp.d_probe_partial[r], out_ids_dev, null, 1));
}

/// Lockstep paired Vocab-Parallel INT4-G32 MTP draft head + global argmax (eager mode).
pub fn vocabParallelInt4ArgmaxPaired(tp: *TpContext, st0: *types.GpuStage, st1: *types.GpuStage, q4_0: types.Int4G32Head, q4_1: types.Int4G32Head, x0: [*]const f32, x1: [*]const f32, ids0: [*]i32, ids1: [*]i32) !void {
    cuda.bindThread(st0.cuda_ctx);
    try cuda.check(cuda.c.orlm_int4_g32_lm_head_partial(st0.cuda_ctx, q4_0.w, q4_0.s, x0, st0.d_logits, tp.d_probe_partial[0], q4_0.n_rows, q4_0.n_cols, st0.vocab_offset));
    cuda.bindThread(st1.cuda_ctx);
    try cuda.check(cuda.c.orlm_int4_g32_lm_head_partial(st1.cuda_ctx, q4_1.w, q4_1.s, x1, st1.d_logits, tp.d_probe_partial[1], q4_1.n_rows, q4_1.n_cols, st1.vocab_offset));
    cuda.bindThread(st0.cuda_ctx);
    try cuda.check(cuda.c.orlm_tp2_reduce_argmax_probe(tp.comm, st0.cuda_ctx, 0, tp.d_probe_partial[0], ids0, null, 1));
    cuda.bindThread(st1.cuda_ctx);
    try cuda.check(cuda.c.orlm_tp2_reduce_argmax_probe(tp.comm, st1.cuda_ctx, 1, tp.d_probe_partial[1], ids1, null, 1));
}

/// Gather full vocab logits for a single row from all TP ranks into `out_host` (temp>0 / penalties).
pub fn vocabParallelGatherLogits(self: *types.Engine, row_idx: usize, out_host: []f32) !void {
    for (self.stages) |*st| {
        const lv: usize = @intCast(st.local_vocab_size);
        const voff: usize = @intCast(st.vocab_offset);
        cuda.bindThread(st.cuda_ctx);
        try cuda.d2h(st.cuda_ctx, @ptrCast(out_host.ptr + voff), @ptrCast(st.d_logits + row_idx * lv), lv * @sizeOf(f32));
    }
}

/// Launch dual-GPU CUDA Graphs strictly back-to-back with ZERO intervening host syncs.
pub fn launchPairedGraphs(st0: *types.GpuStage, g0: *cuda.CudaGraph, st1: *types.GpuStage, g1: *cuda.CudaGraph) !void {
    cuda.bindThread(st0.cuda_ctx);
    try cuda.graphLaunch(st0.cuda_ctx, g0);
    cuda.bindThread(st1.cuda_ctx);
    try cuda.graphLaunch(st1.cuda_ctx, g1);
}

/// Stage step parameters (pos_start, gdn_n_replay, lazy think_end_id) asynchronously to both TP ranks.
pub fn uploadStepParamsPaired(st0: *types.GpuStage, st1: *types.GpuStage, pos_start: usize, gdn_n_replay: i32, use_fused: bool, think_end_id: i32) !void {
    const pair = [_]*types.GpuStage{ st0, st1 };
    for (pair) |st| {
        cuda.bindThread(st.cuda_ctx);
        st.h_step_params[0] = @intCast(pos_start);
        st.h_step_params[1] = gdn_n_replay;
        try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params), @ptrCast(st.h_step_params), 2 * @sizeOf(i32));
        if (use_fused and st.last_think_end_id != think_end_id) {
            st.h_step_params[15] = think_end_id;
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params + 15), @ptrCast(st.h_step_params + 15), @sizeOf(i32));
            st.last_think_end_id = think_end_id;
        }
    }
}
