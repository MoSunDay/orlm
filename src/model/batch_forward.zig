const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const hyper_conn = @import("hyper_conn.zig");
const moe = @import("moe.zig");
const loop_block = @import("loop_block.zig");
const trunk = @import("trunk.zig");
const tp_comm = @import("tp_comm.zig");
const tp_batch = @import("tp_batch.zig");
const batch_attn = @import("batch_attn.zig");
const dynareason_bank = @import("dynareason_bank.zig");

pub const BatchSplit = enum { full, pre_ple, post_ple };

pub const BatchedLmInput = struct {
    x_in: [*]const f32,
    x_q8: ?*const anyopaque,
    lm_head: types.GpuTensor,
};

pub const runBatchedLayerAttn = batch_attn.runBatchedLayerAttn;

pub fn pleLookupBatchedToHost(self: *types.Engine, seqs: []const types.BatchedSeqInput) void {
    const ple = &self.ple;
    const ple_dim: usize = self.cfg.ple_embed_dim;
    const head_dim = ple.head_dim;
    const eos: i64 = @intCast(self.cfg.ngram_eos_token_id);
    const mult = ple.layer_multipliers;

    for (seqs, 0..) |sq, b| {
        const hist = sq.ctx.tokens.items;
        const pos = sq.pos;
        const t2: i64 = @intCast(sq.token);
        const t1: i64 = if (pos >= 1 and pos - 1 < hist.len) @intCast(hist[pos - 1]) else eos;
        const t0: i64 = if (pos >= 2 and pos - 2 < hist.len) @intCast(hist[pos - 2]) else eos;
        const prev1: i64 = if (t1 == eos) eos else t1;
        const prev2: i64 = if (t0 == eos or t1 == eos) eos else t0;
        const mix2: i64 = (t2 * mult[0]) ^ (prev1 * mult[1]);
        const mix3: i64 = mix2 ^ (prev2 * mult[2]);

        const dst_row = self.h_ple_scratch[b * ple_dim .. (b + 1) * ple_dim];
        for (0..16) |h| {
            const mixed: i64 = if (h < 8) mix2 else mix3;
            const id: usize = @intCast(@rem(mixed, ple.vocab_sizes[h]) + ple.offsets[h]);
            const sh = id / ple.shard_size;
            const lr = id % ple.shard_size;
            const src = ple.shards[sh][lr * head_dim .. (lr + 1) * head_dim];
            const dst = dst_row[h * head_dim .. (h + 1) * head_dim];
            for (0..head_dim) |d| dst[d] = ple.fp8_lut[src[d]];
        }
    }
}

pub fn pleLookupBatched(self: *types.Engine, st: *types.GpuStage, seqs: []const types.BatchedSeqInput, dst_dev: [*]f32) !void {
    pleLookupBatchedToHost(self, seqs);
    try cuda.h2d(st.cuda_ctx, @ptrCast(dst_dev), @ptrCast(self.h_ple_scratch.ptr), seqs.len * self.cfg.ple_embed_dim * @sizeOf(f32));
}

pub fn runBatchedPleGpu(
    self: *types.Engine,
    st: *types.GpuStage,
    seqs_opt: ?[]const types.BatchedSeqInput,
    B: i32,
    meta_dev: ?*const cuda.c.orlm_batch_meta_t,
) !void {
    const ple = if (st.tp_weights) |*tw| &tw.ple else &self.ple;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const eps = self.cfg.rms_eps;
    const slot = &st.rs_slot;

    if (ple.key_proj.qtype == cuda.c.ORLM_TYPE_BF16 and ple.value_proj.qtype == cuda.c.ORLM_TYPE_BF16 and (ple.key_proj.n_cols & 511) == 0) {
        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
            st.cuda_ctx,
            st.d_ple_embd,
            @ptrCast(@alignCast(ple.key_proj.ptr)),
            st.d_ple_key,
            ple.key_proj.n_rows,
            @ptrCast(@alignCast(ple.value_proj.ptr)),
            st.d_ple_val,
            ple.value_proj.n_rows,
            null,
            null,
            0,
            null,
            null,
            0,
            B,
            ple.key_proj.n_cols,
        ));
    } else {
        try ops.linearDecode(st, ple.key_proj, null, st.d_ple_embd, st.d_ple_key, B, 0);
        try ops.linearDecode(st, ple.value_proj, null, st.d_ple_embd, st.d_ple_val, B, 0);
    }
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_ple_key, ple.norm_key, st.d_ple_key, null, B, hc_count, n_embd, eps));
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_x_cur, ple.norm_query, st.d_ple_qnorm, null, B, hc_count, n_embd, eps));
    try cuda.check(cuda.c.orlm_ple_gate_value(st.cuda_ctx, st.d_ple_key, st.d_ple_qnorm, st.d_ple_val, st.d_hc_mid, B, hc_count, n_embd));
    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_hc_mid, ple.norm_conv, st.d_ple_gv_norm, null, B, hc_count, n_embd, eps));

    if (meta_dev) |md| {
        try cuda.check(cuda.c.orlm_ple_dilated_conv1d_silu_add_batched_dev(
            st.cuda_ctx,
            st.d_ple_gv_norm,
            st.d_hc_mid,
            ple.conv1d,
            @ptrCast(recurrent_slot.pleConvPtrSlot(slot, 0)),
            slot.slot_stride,
            st.d_x_cur,
            B,
            @intCast(hc_dim),
            @intCast(self.cfg.ple_conv_kernel_size),
            @intCast(self.cfg.ngram_size),
            md,
        ));
    } else {
        for (seqs_opt.?, 0..) |sq, b| {
            try cuda.check(cuda.c.orlm_ple_dilated_conv1d_silu_add(
                st.cuda_ctx,
                st.d_ple_gv_norm + b * hc_dim,
                st.d_hc_mid + b * hc_dim,
                ple.conv1d,
                recurrent_slot.pleConvPtrSlot(slot, sq.slot_idx),
                st.d_x_cur + b * hc_dim,
                1,
                @intCast(hc_dim),
                @intCast(self.cfg.ple_conv_kernel_size),
                @intCast(self.cfg.ngram_size),
                1,
            ));
        }
    }
}

pub fn runBatchedLayerMlp(
    self: *types.Engine,
    st: *types.GpuStage,
    B: i32,
    il: usize,
    pass1_adapter: ?*const loop_block.LoopLayerAdapter,
    defer_tp_ar: bool,
    h_norm_ready: *bool,
    fuse_next_norm_w: ?[*]const f32,
) !void {
    const need_q8 = !self.is_fp8_model;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const n_ff: i32 = @intCast(self.local_cfg.feed_forward_length);
    const eps = self.cfg.rms_eps;
    const stage_layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    const lw = stage_layers[il];

    if (self.cfg.is_qwen4) {
        if (pass1_adapter) |ad| {
            try hyper_conn.hcCombineScaled(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, ad.attn_scale, B, false);
            try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, false);
        } else {
            try hyper_conn.hcCombine(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, lw.mlp_hc.hc_norm, st.d_x_norm, B, false);
            try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, true);
        }
        try moe.runMoeBlock(self, st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, B, false);
        if (pass1_adapter) |ad| {
            try loop_block.applyPass1Lora(st, st.d_hc_sub, ad.mlp_lora_a, ad.mlp_lora_b, st.d_delta, B, n_embd, @intCast(self.loop.lora_rank));
        }
        if (!defer_tp_ar) {
            try finishBatchedMlpHc(self, st, B, il, pass1_adapter, h_norm_ready, fuse_next_norm_w);
        }
    } else {
        try cuda.check(cuda.c.orlm_add_rmsnorm(st.cuda_ctx, st.d_x_cur, st.d_delta, lw.post_attn_norm, st.d_x_norm, null, if (need_q8) st.d_x_q8_1 else null, B, n_embd, eps));
        const down_dst: [*]f32 = if (defer_tp_ar) st.d_delta else st.d_x_cur;
        const down_add: i32 = if (defer_tp_ar) 0 else 1;
        if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(st.cuda_ctx, @ptrCast(lw.ffn_gate.ptr), lw.ffn_gate.scales_ptr.?, @ptrCast(lw.ffn_up.ptr), lw.ffn_up.scales_ptr.?, st.d_x_norm, st.d_ffn_gate, B, n_ff, n_embd));
            try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, down_dst, B, down_add);
        } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_BF16 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_BF16) {
            if ((n_embd & 511) == 0) {
                try cuda.check(cuda.c.orlm_bf16_gemv_multi4(st.cuda_ctx, st.d_x_norm, @ptrCast(@alignCast(lw.ffn_gate.ptr)), st.d_ffn_gate, n_ff, @ptrCast(@alignCast(lw.ffn_up.ptr)), st.d_ffn_up, n_ff, null, null, 0, null, null, 0, B, n_embd));
            } else {
                try ops.linearDecode(st, lw.ffn_gate, null, st.d_x_norm, st.d_ffn_gate, B, 0);
                try ops.linearDecode(st, lw.ffn_up, null, st.d_x_norm, st.d_ffn_up, B, 0);
            }
            try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, null, B, n_ff));
            try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, down_dst, B, down_add);
        } else {
            const xq_ptr: ?*anyopaque = if (need_q8) st.d_x_q8_1 else null;
            const fq_ptr: ?*anyopaque = if (need_q8) st.d_ffn_q8_1 else null;
            const fused_rc = if (need_q8) cuda.c.orlm_qgemv_gate_up_swiglu(st.cuda_ctx, lw.ffn_gate.ptr, lw.ffn_gate.qtype, lw.ffn_up.ptr, lw.ffn_up.qtype, st.d_x_q8_1, st.d_x_norm, st.d_ffn_gate, st.d_ffn_q8_1, B, n_ff, n_embd) else @as(c_int, 1);
            if (fused_rc == 1) {
                try ops.linearDecode(st, lw.ffn_gate, xq_ptr, st.d_x_norm, st.d_ffn_gate, B, 0);
                try ops.linearDecode(st, lw.ffn_up, xq_ptr, st.d_x_norm, st.d_ffn_up, B, 0);
                try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, fq_ptr, B, n_ff));
            } else {
                try cuda.check(fused_rc);
            }
            try ops.linearDecode(st, lw.ffn_down, fq_ptr, st.d_ffn_gate, down_dst, B, down_add);
        }
    }
}

pub fn finishBatchedMlpHc(
    self: *types.Engine,
    st: *types.GpuStage,
    B: i32,
    il: usize,
    pass1_adapter: ?*const loop_block.LoopLayerAdapter,
    h_norm_ready: *bool,
    fuse_next_norm_w: ?[*]const f32,
) !void {
    const stage_layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    const lw = stage_layers[il];
    if (pass1_adapter) |ad| {
        try hyper_conn.hcCombineScaled(self, st, lw.mlp_hc, st.d_x_cur, st.d_delta, st.d_x_norm, ad.mlp_scale, B, false);
        h_norm_ready.* = false;
    } else {
        try hyper_conn.hcCombine(self, st, lw.mlp_hc, st.d_x_cur, st.d_delta, st.d_x_norm, fuse_next_norm_w, if (fuse_next_norm_w != null) st.d_x_norm else null, B, false);
        h_norm_ready.* = (fuse_next_norm_w != null);
    }
}

pub fn prepBatchedLmHeadInput(self: *types.Engine, st: *types.GpuStage, B: i32, has_global_here: bool) !BatchedLmInput {
    const B_u: usize = @intCast(B);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const lm_head = if (st.tp_weights) |tw| tw.output_lm_head else self.output_lm_head;
    if (self.cfg.is_qwen4) {
        if (has_global_here) {
            try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h40_batch), @ptrCast(st.d_x_cur), B_u * hc_dim * @sizeOf(f32));
        }
        const hc_mixer = if (st.tp_weights) |tw| tw.trunk_hc_mixer else self.trunk_hc_mixer;
        try hyper_conn.hcMix(self, st, hc_mixer, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, false);
        return .{ .x_in = st.d_hc_sub, .x_q8 = null, .lm_head = lm_head };
    }
    if (has_global_here) {
        try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h40_batch), @ptrCast(st.d_x_cur), B_u * hc_dim * @sizeOf(f32));
    }
    const out_norm = if (st.tp_weights) |tw| tw.output_norm.? else self.output_norm.?;
    try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, out_norm, st.d_x_norm, null, null, B, n_embd, self.cfg.rms_eps));
    var x_q8: ?*const anyopaque = null;
    if (lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
        try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, st.d_x_norm, st.d_x_q8_1, B, n_embd));
        x_q8 = st.d_x_q8_1;
    }
    return .{ .x_in = st.d_x_norm, .x_q8 = x_q8, .lm_head = lm_head };
}

pub fn enqueueBatchedStageSplit(
    self: *types.Engine,
    st: *types.GpuStage,
    s_idx: usize,
    seqs_opt: ?[]const types.BatchedSeqInput,
    B: i32,
    meta: cuda.c.orlm_batch_meta_t,
    meta_dev: ?*const cuda.c.orlm_batch_meta_t,
    attn_tier: usize,
    use_fused: bool,
    embed_in_graph: bool,
    split: BatchSplit,
) !void {
    const B_u: usize = @intCast(B);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const is_tp = (self.parallel_mode == .tp);
    const stage_layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    const has_loop_here = !is_tp and self.loop.present and self.loop.stage_idx == s_idx;
    const has_global_here = self.global_loop.present and !use_fused and (is_tp or self.global_loop.stage_idx == s_idx);
    const qsa_block_topk: usize = if (gguf.hasQsa(self.cfg)) self.cfg.indexer_budget / self.cfg.indexer_compress_ratio else 1;
    const ple_lid: usize = if (self.cfg.is_qwen4 and self.ple.present and self.cfg.ple_layer_id >= 0) @intCast(self.cfg.ple_layer_id) else st.layer_end;

    const l_beg: usize = if (split == .post_ple) ple_lid else st.layer_start;
    const l_end: usize = if (split == .pre_ple) ple_lid else st.layer_end;

    if (split != .post_ple and (is_tp or s_idx == 0)) {
        if (embed_in_graph) {
            const dst_emb = if (self.cfg.is_qwen4) st.d_hc_sub else st.d_x_cur;
            if (is_tp) {
                try tp_comm.embedLookupTpRank(self, st, st.d_tok_ids, dst_emb, B);
            } else {
                const te = self.token_embd.?;
                try cuda.check(cuda.c.orlm_embed_lookup(st.cuda_ctx, te.ptr, te.qtype, st.d_tok_ids, dst_emb, B, n_embd));
            }
            if (self.cfg.is_qwen4) {
                try cuda.check(cuda.c.orlm_hc_widen(st.cuda_ctx, st.d_hc_sub, st.d_x_cur, B, hc_count, n_embd));
            }
        } else if (self.cfg.is_qwen4 and meta_dev != null) {
            try cuda.check(cuda.c.orlm_hc_widen(st.cuda_ctx, st.d_hc_sub, st.d_x_cur, B, hc_count, n_embd));
        }
    }

    var h_norm_ready: bool = false;
    for (l_beg..l_end) |il| {
        const lw = stage_layers[il];

        if (self.cfg.is_qwen4 and self.ple.present and il == ple_lid) {
            if (meta_dev == null) try pleLookupBatched(self, st, seqs_opt.?, st.d_ple_embd);
            try runBatchedPleGpu(self, st, seqs_opt, B, meta_dev);
            h_norm_ready = false;
        }
        if (has_loop_here and il == self.loop.loop_start) {
            try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_loop_h0), @ptrCast(st.d_x_cur), B_u * hc_dim * @sizeOf(f32));
        }
        if (has_global_here and il == self.global_loop.review_start) {
            try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_global_h20_batch), @ptrCast(st.d_x_cur), B_u * hc_dim * @sizeOf(f32));
        }
        const in_loop_p0 = has_loop_here and il >= self.loop.loop_start and il < self.loop.loop_end;
        const qsa_save_ptr: ?[*]i32 = if (in_loop_p0 and !lw.is_recurrent and lw.qsa.present)
            st.d_loop_qsa_top_blocks + self.loop.loop_qsa_idx[il - self.loop.loop_start] * types.MAX_PREFILL_CHUNK * qsa_block_topk
        else
            null;
        const is_loop_end = has_loop_here and (il + 1 == self.loop.loop_end);
        const fuse_next = (!is_loop_end and (il + 1 < l_end) and !(self.ple.present and il + 1 == ple_lid));
        const next_nw: ?[*]const f32 = if (fuse_next) stage_layers[il + 1].attn_hc.hc_norm else null;

        try batch_attn.runBatchedLayerAttn(self, st, seqs_opt, B, meta, meta_dev, attn_tier, il, lw.recr_idx, lw.attn_idx, null, qsa_save_ptr, null, &h_norm_ready);
        if (is_tp) {
            try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_delta, B, n_embd, false);
        }
        try runBatchedLayerMlp(self, st, B, il, null, is_tp, &h_norm_ready, next_nw);
        if (is_tp) {
            if (self.cfg.is_qwen4) {
                try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_delta, B, n_embd, false);
                try finishBatchedMlpHc(self, st, B, il, null, &h_norm_ready, next_nw);
            } else {
                try tp_comm.allReduceHiddenRank(&self.tp_ctx.?, st, st.d_delta, st.d_x_cur, B, n_embd, true);
            }
        }
        if (self.dynareason) |dr| {
            if (!self.cfg.is_qwen4) try dynareason_bank.applyLayerHook(dr, st.cuda_ctx, il, st.d_x_norm, st.d_x_cur, B);
        }

        if (is_loop_end) {
            try loop_block.applyPass0Gate(self, st, st.d_loop_h0, st.d_x_cur, st.d_loop_h1, B, false);
            try loop_block.applyPass1Entry(self, st, st.d_loop_h1, st.d_x_cur, B, false);
            h_norm_ready = false;
            for (self.loop.loop_start..self.loop.loop_end) |lil| {
                const lk = lil - self.loop.loop_start;
                const llw = stage_layers[lil];
                const reuse_ptr: ?[*]const i32 = if (!llw.is_recurrent and llw.qsa.present)
                    st.d_loop_qsa_top_blocks + self.loop.loop_qsa_idx[lk] * types.MAX_PREFILL_CHUNK * qsa_block_topk
                else
                    null;
                try batch_attn.runBatchedLayerAttn(self, st, seqs_opt, B, meta, meta_dev, attn_tier, lil, self.loop.loop_recr_idx[lk], self.loop.loop_attn_idx[lk], reuse_ptr, null, &self.loop.adapters[lk], &h_norm_ready);
                try runBatchedLayerMlp(self, st, B, lil, &self.loop.adapters[lk], false, &h_norm_ready, null);
            }
            try loop_block.applyPass1Gate(self, st, st.d_loop_h1, st.d_x_cur, st.d_x_cur, B, false);
            h_norm_ready = false;
        }
    }

    if (split != .pre_ple and st.is_last) {
        const lmi = try prepBatchedLmHeadInput(self, st, B, has_global_here);
        if (use_fused) {
            if (is_tp) {
                try tp_comm.vocabParallelArgmaxProbeRank(&self.tp_ctx.?, st, lmi.lm_head, lmi.x_in, st.d_argmax_out, null, B, -1, null);
            } else {
                const is_fp8: c_int = if (lmi.lm_head.qtype == cuda.c.ORLM_TYPE_FP8_B128) 1 else 0;
                try cuda.check(cuda.c.orlm_lm_head_wmma_argmax_probe(st.cuda_ctx, lmi.lm_head.ptr, lmi.lm_head.scales_ptr, lmi.x_in, @ptrCast(st.d_logits), st.d_argmax_out, null, null, B, lmi.lm_head.n_rows, lmi.lm_head.n_cols, is_fp8, 0, -1, null));
            }
        } else {
            try ops.linearDecode(st, lmi.lm_head, lmi.x_q8, lmi.x_in, st.d_logits, B, 0);
        }
    }
}

pub fn forwardTrunkBatchedFused(self: *types.Engine, seqs: []const types.BatchedSeqInput, all_greedy: bool) !void {
    if (self.parallel_mode == .tp) {
        return tp_batch.forwardTrunkBatchedTp(self, seqs, all_greedy);
    }
    const use_fused = all_greedy and trunk.canFuseLmHead(self);
    self.last_trunk_fused = false;
    self.last_batch_fused = use_fused;
    if (tp_batch.canUseBatchedGraph(self, seqs)) {
        return tp_batch.forwardTrunkBatchedPpGraph(self, seqs, use_fused);
    }

    const B_usize = seqs.len;
    const B: i32 = @intCast(B_usize);
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const hc_count: i32 = @intCast(self.cfg.hc_count);

    var toks_buf: [types.MAX_BATCH]i32 = undefined;
    var meta = cuda.c.orlm_batch_meta_t{ .pos = .{0} ** 6, .slot = .{0} ** 6 };
    for (seqs, 0..) |sq, b| {
        toks_buf[b] = sq.token;
        meta.pos[b] = @intCast(sq.pos);
        meta.slot[b] = @intCast(sq.slot_idx);
    }

    const st0 = &self.stages[0];
    cuda.bindThread(st0.cuda_ctx);
    if (self.cfg.is_qwen4) {
        try ops.embedLookup(self, st0, toks_buf[0..B_usize], st0.d_hc_sub, false);
        try cuda.check(cuda.c.orlm_hc_widen(st0.cuda_ctx, st0.d_hc_sub, st0.d_x_cur, B, hc_count, n_embd));
    } else {
        try ops.embedLookup(self, st0, toks_buf[0..B_usize], st0.d_x_cur, false);
    }

    const attn_tier = tp_batch.batchAttnTier(self, seqs);
    for (self.stages, 0..) |*st, s_idx| {
        cuda.bindThread(st.cuda_ctx);
        try enqueueBatchedStageSplit(self, st, s_idx, seqs, B, meta, null, attn_tier, use_fused, false, .full);
        if (s_idx + 1 < self.stages.len) {
            const nxt = &self.stages[s_idx + 1];
            try cuda.p2pCopy(nxt.cuda_ctx, @ptrCast(nxt.d_x_cur), st.cuda_ctx, @ptrCast(st.d_x_cur), B_usize * hc_dim * @sizeOf(f32));
        }
    }
}

pub fn forwardTrunkBatched(self: *types.Engine, seqs: []const types.BatchedSeqInput) !void {
    return forwardTrunkBatchedFused(self, seqs, false);
}
