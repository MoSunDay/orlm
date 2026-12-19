const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const gguf = @import("../format/gguf.zig");
const qsa_pool = @import("../cache/qsa_pool.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const hyper_conn = @import("hyper_conn.zig");
const attention = @import("attention.zig");
const moe = @import("moe.zig");
const loop_block = @import("loop_block.zig");
const tp_comm = @import("tp_comm.zig");

/// Round-2 Sparse Global-Context Review Loop Engine (CUDA-Graphed Read-Only [review_start..review_end)):
/// Runs ONLY on triggered ambiguous tokens (PP single-GPU or dual-GPU TP=2 Paired CUDA Graph),
/// attending to Pass-1 complete global KV cache [0..pos*] and reading GDN states non-destructively.
/// Zero extra KV/GDN VRAM, zero P2P on skipped tokens, KL === 0 when not triggered.
pub const GlobalFeedbackWeights = struct {
    norm_start: [*]const f32 = undefined,
    norm_end: [*]const f32 = undefined,
    down_start: types.GpuTensor = undefined,
    down_end: types.GpuTensor = undefined,
    up: types.GpuTensor = undefined,
    stream_scale: [*]const f32 = undefined,
};

pub const GlobalLoopWeights = struct {
    present: bool = false,
    device_id: i32 = 0,
    stage_idx: usize = 0,
    review_start: usize = 20,
    review_end: usize = 40,
    gate_rank: usize = 64,
    lora_rank: usize = 32,
    dev_slab: ?[*]u8 = null,
    slab_bytes: usize = 0,
    fb_cond: GlobalFeedbackWeights = .{},
    out_gate: loop_block.LoopPass1GateWeights = .{},
    adapters: [loop_block.MAX_LOOP_LAYERS]loop_block.LoopLayerAdapter = [_]loop_block.LoopLayerAdapter{.{}} ** loop_block.MAX_LOOP_LAYERS,
};

pub fn peekMeta(allocator: std.mem.Allocator, path: []const u8) !loop_block.LoopMeta {
    return loop_block.peekMeta(allocator, path);
}

pub fn loadGlobalLoopWeights(
    allocator: std.mem.Allocator,
    cfg: gguf.ModelConfig,
    stage_idx: usize,
    device_id: i32,
    cuda_ctx: *cuda.CudaCtx,
    stage_range: types.StageRange,
    path: []const u8,
) !GlobalLoopWeights {
    var sf = try loop_block.openSingleSafetensors(allocator, path);
    defer loop_block.closeSingleSafetensors(allocator, &sf);

    const rs = sf.meta.loop_start;
    const re = sf.meta.loop_end;
    if (re <= rs or re - rs > loop_block.MAX_LOOP_LAYERS) return error.InvalidLoopRange;
    if (rs < stage_range.start or re != stage_range.end or re != cfg.block_count) return error.GlobalLoopRangeMismatch;

    var total_bytes: usize = 4096;
    var tit = sf.tensors.valueIterator();
    while (tit.next()) |tv| total_bytes += (tv.end - tv.start) + 256;
    total_bytes = std.mem.alignForward(usize, total_bytes, 4096);

    cuda.bindThread(cuda_ctx);
    const dev_raw = try cuda.mallocOn(device_id, total_bytes);
    errdefer cuda.freeOn(device_id, dev_raw);
    const dev: [*]u8 = @ptrCast(dev_raw);
    var off: usize = 0;

    var gl = GlobalLoopWeights{
        .present = true,
        .device_id = device_id,
        .stage_idx = stage_idx,
        .review_start = rs,
        .review_end = re,
        .gate_rank = sf.meta.gate_rank,
        .lora_rank = sf.meta.lora_rank,
        .dev_slab = dev,
        .slab_bytes = total_bytes,
    };

    gl.fb_cond = .{
        .norm_start = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.norm_start.weight"),
        .norm_end = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.norm_end.weight"),
        .down_start = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.down_start.weight"),
        .down_end = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.down_end.weight"),
        .up = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.up.weight"),
        .stream_scale = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "fb_cond.stream_scale"),
    };
    gl.out_gate = .{
        .norm_h = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.norm_h.weight"),
        .norm_d = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.norm_d.weight"),
        .down_h = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.down_h.weight"),
        .down_d = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.down_d.weight"),
        .up = try loop_block.pushBf16Tensor(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.up.weight"),
        .bias = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, "out_gate.bias"),
    };

    var gdn_k: usize = 0;
    var attn_k: usize = 0;
    var nb: [128]u8 = undefined;
    for (rs..re) |il| {
        const k = il - rs;
        if (gguf.isRecurrent(cfg, @intCast(il))) gdn_k += 1 else attn_k += 1;
        gl.adapters[k] = .{
            .attn_lora_a = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_lora_a", .{il})),
            .attn_lora_b = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_lora_b", .{il})),
            .mlp_lora_a = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_lora_a", .{il})),
            .mlp_lora_b = try loop_block.pushBf16Ptr(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_lora_b", .{il})),
            .attn_scale = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.attn_scale", .{il})),
            .mlp_scale = try loop_block.pushF32(&sf, cuda_ctx, dev, &off, total_bytes, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_scale", .{il})),
        };
    }

    std.debug.print(
        "[ORLM GlobalLoop] Loaded Round-2 Read-Only Global Review ({s}): layers=[{d}..{d}) ({d} GDN + {d} QSA), gate_r={d}, lora_r={d}, VRAM={d:.2}MB on GPU {d} (stage={d})\n",
        .{ path, rs, re, gdn_k, attn_k, gl.gate_rank, gl.lora_rank, @as(f64, @floatFromInt(off)) / (1024.0 * 1024.0), device_id, stage_idx },
    );
    return gl;
}

pub fn deinitGlobalLoopWeights(gl: *GlobalLoopWeights) void {
    if (gl.dev_slab) |p| {
        cuda.freeOn(gl.device_id, @ptrCast(p));
        gl.dev_slab = null;
    }
    gl.present = false;
}

fn stageGlobalLoop(self: *const types.Engine, st: *const types.GpuStage) *const GlobalLoopWeights {
    return if (st.tp_weights) |*tw| &tw.global_loop else &self.global_loop;
}

fn applyFeedbackCond(self: *const types.Engine, st: *types.GpuStage, h_start: [*]const f32, h_end: [*]const f32, h_out: [*]f32) !void {
    const fb = stageGlobalLoop(self, st).fb_cond;
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const rank: usize = @intCast(fb.down_start.n_rows);
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_count));

    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, h_start, fb.norm_start, st.d_x_norm, null, 1, hc_count, n_embd, self.cfg.rms_eps));
    try ops.linearDecode(st, fb.down_start, null, st.d_x_norm, st.d_hc_low, 1, 0);
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, h_end, fb.norm_end, st.d_x_norm, null, 1, hc_count, n_embd, self.cfg.rms_eps));
    try ops.linearDecode(st, fb.down_end, null, st.d_x_norm, st.d_loop_low_b, 1, 0);
    try cuda.check(cuda.c.orlm_loop_add_scaled_silu(st.cuda_ctx, st.d_hc_low, st.d_loop_low_b, st.d_hc_low, null, inv_hc, rank));
    try ops.linearDecode(st, fb.up, null, st.d_hc_low, st.d_hc_mid, 1, 0);
    try cuda.check(cuda.c.orlm_loop_entry_cond(st.cuda_ctx, h_start, st.d_hc_mid, fb.stream_scale, h_out, 1, hc_count, n_embd));
}

fn applyOutGate(self: *const types.Engine, st: *types.GpuStage, h_cur: [*]const f32, h_cand: [*]const f32, h_out: [*]f32) !void {
    const g = stageGlobalLoop(self, st).out_gate;
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const rank: usize = @intCast(g.down_h.n_rows);
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_count));

    try cuda.check(cuda.c.orlm_loop_sub_diff(st.cuda_ctx, h_cand, h_cur, st.d_loop_diff, hc_dim));
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, h_cur, g.norm_h, st.d_x_norm, null, 1, hc_count, n_embd, self.cfg.rms_eps));
    try ops.linearDecode(st, g.down_h, null, st.d_x_norm, st.d_hc_low, 1, 0);
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_loop_diff, g.norm_d, st.d_x_norm, null, 1, hc_count, n_embd, self.cfg.rms_eps));
    try ops.linearDecode(st, g.down_d, null, st.d_x_norm, st.d_loop_low_b, 1, 0);
    try cuda.check(cuda.c.orlm_loop_add_scaled_silu(st.cuda_ctx, st.d_hc_low, st.d_loop_low_b, st.d_hc_low, null, inv_hc, rank));
    try ops.linearDecode(st, g.up, null, st.d_hc_low, st.d_hc_mid, 1, 0);
    try cuda.check(cuda.c.orlm_loop_gated_blend(st.cuda_ctx, h_cur, h_cand, st.d_hc_mid, g.bias, h_out, 1, @intCast(hc_dim)));
}

fn runReviewLayerAttn(
    self: *types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    il: usize,
    pos_star: usize,
    pos_dev: ?[*]const i32,
    force_sparse: bool,
) !void {
    const stage_layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    const lw = stage_layers[il];
    const lc = self.local_cfg;
    const h_k: i32 = @intCast(lc.ssm_group_count);
    const h_v: i32 = @intCast(lc.ssm_time_step_rank);
    const d_state: i32 = @intCast(lc.ssm_state_size);
    const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
    const eps = self.cfg.rms_eps;
    const gate_sigmoid: c_int = if (self.cfg.gdn_gate_sigmoid) 1 else 0;
    const slot = &st.rs_slot;

    try hyper_conn.hcMix(self, st, lw.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, 1, false, false);
    const sub_f32: [*]const f32 = st.d_hc_sub;

    if (lw.is_recurrent) {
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
                1,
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
                1,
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
                1,
                lw.ssm_alpha.n_cols,
            ));
        } else {
            try ops.linearDecode(st, lw.attn_qkv, null, sub_f32, st.d_q_full, 1, 0);
            try ops.linearDecode(st, lw.attn_gate, null, sub_f32, st.d_gate, 1, 0);
            try ops.linearDecode(st, lw.ssm_alpha, null, sub_f32, st.d_k, 1, 0);
            try ops.linearDecode(st, lw.ssm_beta, null, sub_f32, st.d_v, 1, 0);
        }

        // Non-mutating Conv1D (update_state = 0!)
        try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
            st.cuda_ctx,
            st.d_q_full,
            lw.ssm_conv1d,
            recurrent_slot.convPtrSlot(slot, slot_idx, lw.recr_idx),
            st.d_q_rot,
            1,
            conv_dim,
            @intCast(self.cfg.ssm_conv_kernel),
            0,
        ));

        // Non-mutating GDN SSM read (save_pending=1 with null pk/pv/pg/pb skips both SSM & pending writes!)
        const ro_rep = cuda.GdnReplay{
            .pk = null,
            .pv = null,
            .pg = null,
            .pb = null,
            .r_pk = null,
            .r_pv = null,
            .r_pg = null,
            .r_pb = null,
            .n_replay = 0,
            .n_replay_dev = null,
            .save_pending = 1,
        };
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
            null,
            1,
            h_k,
            h_v,
            d_state,
            eps,
            self.gdn_head_grouped,
            gate_sigmoid,
            &ro_rep,
        ));
        try ops.linearDecode(st, lw.ssm_out, null, st.d_attn_out, st.d_delta, 1, 0);
    } else {
        const qsa_k_ptr: ?*anyopaque = if (lw.qsa.present) qsa_pool.layerPtrSlot(&st.qsa_k_comp.?, slot_idx, lw.qsa.qsa_idx) else null;
        try attention.runFullAttentionReadOnly(
            self,
            st,
            slot_idx,
            lw,
            sub_f32,
            st.main_kv.dev_ptr,
            @intCast(lw.attn_idx),
            @intCast(st.main_kv.n_layers),
            st.d_page_table + slot_idx * types.MAX_PAGES_PER_CTX,
            qsa_k_ptr,
            pos_star,
            pos_dev,
            force_sparse,
        );
    }
}

fn runReviewLayerMlp(self: *types.Engine, st: *types.GpuStage, il: usize, ad: *const loop_block.LoopLayerAdapter) !void {
    const stage_layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    const lw = stage_layers[il];
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const lora_r: i32 = @intCast(stageGlobalLoop(self, st).lora_rank);
    try loop_block.applyPass1Lora(st, st.d_hc_sub, ad.attn_lora_a, ad.attn_lora_b, st.d_delta, 1, n_embd, lora_r);
    try hyper_conn.hcCombineScaled(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, ad.attn_scale, 1, false);
    try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, 1, false, false);
    try moe.runMoeBlock(self, st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, 1, false);
}

fn finishReviewLayerMlp(self: *types.Engine, st: *types.GpuStage, il: usize, ad: *const loop_block.LoopLayerAdapter) !void {
    const stage_layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    const lw = stage_layers[il];
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const lora_r: i32 = @intCast(stageGlobalLoop(self, st).lora_rank);
    try loop_block.applyPass1Lora(st, st.d_hc_sub, ad.mlp_lora_a, ad.mlp_lora_b, st.d_delta, 1, n_embd, lora_r);
    try hyper_conn.hcCombineScaled(self, st, lw.mlp_hc, st.d_x_cur, st.d_delta, st.d_x_norm, ad.mlp_scale, 1, false);
}

fn enqueueReviewIter(
    self: *types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    pos_star: usize,
    pos_dev: ?[*]const i32,
    force_sparse: bool,
    inline_tp_ar: bool,
) !void {
    const gl = stageGlobalLoop(self, st);
    const rs = gl.review_start;
    const re = gl.review_end;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    try applyFeedbackCond(self, st, st.d_global_h20_cur, st.d_loop_h0, st.d_x_cur);
    for (rs..re) |il| {
        const ad = &gl.adapters[il - rs];
        try runReviewLayerAttn(self, st, slot_idx, il, pos_star, pos_dev, force_sparse);
        if (inline_tp_ar) try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_delta, 1, n_embd, false);
        try runReviewLayerMlp(self, st, il, ad);
        if (inline_tp_ar) try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_delta, 1, n_embd, false);
        try finishReviewLayerMlp(self, st, il, ad);
    }
    try applyOutGate(self, st, st.d_loop_h0, st.d_x_cur, st.d_loop_h1);
}

fn captureOrGetReviewGraph(self: *types.Engine, st: *types.GpuStage, slot_idx: usize, is_sparse: bool, inline_tp_ar: bool) !*cuda.CudaGraph {
    const gslot = &st.global_review_graphs[slot_idx][@intFromBool(is_sparse)];
    if (gslot.*) |g| return g;
    cuda.bindThread(st.cuda_ctx);
    const g = try cuda.graphBegin(st.cuda_ctx);
    var ended = false;
    errdefer {
        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
        cuda.graphDestroy(g);
    }
    try enqueueReviewIter(self, st, slot_idx, 0, st.d_step_params + 16, is_sparse, inline_tp_ar);
    ended = true;
    try cuda.graphEnd(st.cuda_ctx, g);
    gslot.* = g;
    return g;
}

fn runReviewIterTpEager(self: *types.Engine, slot_idx: usize, pos_star: usize, is_sparse: bool) !void {
    const st0 = &self.stages[0];
    const st1 = &self.stages[1];
    const tp = &self.tp_ctx.?;
    const gl0 = &st0.tp_weights.?.global_loop;
    const gl1 = &st1.tp_weights.?.global_loop;
    const rs = gl0.review_start;
    const re = gl0.review_end;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);

    cuda.bindThread(st0.cuda_ctx);
    try applyFeedbackCond(self, st0, st0.d_global_h20_cur, st0.d_loop_h0, st0.d_x_cur);
    cuda.bindThread(st1.cuda_ctx);
    try applyFeedbackCond(self, st1, st1.d_global_h20_cur, st1.d_loop_h0, st1.d_x_cur);

    for (rs..re) |il| {
        const ad0 = &gl0.adapters[il - rs];
        const ad1 = &gl1.adapters[il - rs];
        cuda.bindThread(st0.cuda_ctx);
        try runReviewLayerAttn(self, st0, slot_idx, il, pos_star, null, is_sparse);
        cuda.bindThread(st1.cuda_ctx);
        try runReviewLayerAttn(self, st1, slot_idx, il, pos_star, null, is_sparse);
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, 1, n_embd, false);

        cuda.bindThread(st0.cuda_ctx);
        try runReviewLayerMlp(self, st0, il, ad0);
        cuda.bindThread(st1.cuda_ctx);
        try runReviewLayerMlp(self, st1, il, ad1);
        try tp_comm.allReduceHiddenPaired(tp, st0, st1, st0.d_delta, st0.d_delta, st1.d_delta, st1.d_delta, 1, n_embd, false);

        cuda.bindThread(st0.cuda_ctx);
        try finishReviewLayerMlp(self, st0, il, ad0);
        cuda.bindThread(st1.cuda_ctx);
        try finishReviewLayerMlp(self, st1, il, ad1);
    }

    cuda.bindThread(st0.cuda_ctx);
    try applyOutGate(self, st0, st0.d_loop_h0, st0.d_x_cur, st0.d_loop_h1);
    cuda.bindThread(st1.cuda_ctx);
    try applyOutGate(self, st1, st1.d_loop_h0, st1.d_x_cur, st1.d_loop_h1);
}

fn runGlobalContextReviewTp(
    self: *types.Engine,
    slot_idx: usize,
    pos_star: usize,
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
    const can_graph = self.use_cuda_graph and !self.prof_enabled and (tp.mode != cuda.c.ORLM_TP_EVENT_BOUNCE) and (slot_idx < types.MAX_BATCH) and (pos_star + 1 <= types.MAX_GRAPH_POS);

    if (can_graph) {
        for (pair) |sr| {
            cuda.bindThread(sr.cuda_ctx);
            sr.h_step_params[16] = @intCast(pos_star);
            try cuda.h2d(sr.cuda_ctx, @ptrCast(sr.d_step_params + 16), @ptrCast(sr.h_step_params + 16), @sizeOf(i32));
        }
        const g0 = try captureOrGetReviewGraph(self, st0, slot_idx, is_sparse, true);
        const g1 = try captureOrGetReviewGraph(self, st1, slot_idx, is_sparse, true);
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
            try runReviewIterTpEager(self, slot_idx, pos_star, is_sparse);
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
        try hyper_conn.hcMix(self, sr, tw.trunk_hc_mixer, sr.d_loop_h1, sr.d_x_norm, sr.d_hc_sub, null, 1, false, false);
        try ops.linearDecode(sr, tw.output_lm_head, null, sr.d_hc_sub, sr.d_logits + logit_row * lv, 1, 0);
    }
    self.last_trunk_fused = false;
}

/// Run K (1 or 2) CUDA-Graphed iterations of Read-Only [review_start..review_end) Global Context Review
/// for a single triggered token at `pos_star`, writing refined logits into `st.d_logits + logit_row * local_vocab`.
pub fn runGlobalContextReview(
    self: *types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    pos_star: usize,
    h_start_ptr: [*]const f32,
    h_end_ptr: [*]const f32,
    logit_row: usize,
    k_iters: u8,
) !void {
    if (!self.global_loop.present or k_iters == 0) return;
    const hc_dim: usize = gguf.hcDim(self.cfg);
    if (self.parallel_mode == .tp) {
        const h40_from_nextn = (@intFromPtr(h_end_ptr) == @intFromPtr(st.d_h_nextn_batch + logit_row * hc_dim));
        return runGlobalContextReviewTp(self, slot_idx, pos_star, logit_row, h40_from_nextn, k_iters);
    }

    cuda.bindThread(st.cuda_ctx);
    const row_bytes = hc_dim * @sizeOf(f32);
    try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h20_cur), @ptrCast(h_start_ptr), row_bytes);
    try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_loop_h0), @ptrCast(h_end_ptr), row_bytes);

    const is_sparse = gguf.hasQsa(self.cfg) and
        ((pos_star + 1) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
    const can_graph = self.use_cuda_graph and !self.prof_enabled and (slot_idx < types.MAX_BATCH) and (pos_star + 1 <= types.MAX_GRAPH_POS);
    var g_exec: ?*cuda.CudaGraph = null;
    if (can_graph) {
        st.h_step_params[16] = @intCast(pos_star);
        try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params + 16), @ptrCast(st.h_step_params + 16), @sizeOf(i32));
        g_exec = try captureOrGetReviewGraph(self, st, slot_idx, is_sparse, false);
    }

    var iter: u8 = 0;
    while (iter < k_iters) : (iter += 1) {
        if (g_exec) |g| {
            try cuda.graphLaunch(st.cuda_ctx, g);
        } else {
            try enqueueReviewIter(self, st, slot_idx, pos_star, null, is_sparse, false);
        }
        if (iter + 1 < k_iters) {
            try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_loop_h0), @ptrCast(st.d_loop_h1), row_bytes);
        }
    }

    try hyper_conn.hcMix(self, st, self.trunk_hc_mixer, st.d_loop_h1, st.d_x_norm, st.d_hc_sub, null, 1, false, false);
    try ops.linearDecode(st, self.output_lm_head, null, st.d_hc_sub, st.d_logits + logit_row * self.cfg.vocab_size, 1, 0);
    self.last_trunk_fused = false;
}
