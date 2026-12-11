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

pub fn pleLookupBatched(self: *types.Engine, st: *types.GpuStage, seqs: []const types.BatchedSeqInput, dst_dev: [*]f32) !void {
    const ple = &self.ple;
    const B = seqs.len;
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
    try cuda.h2d(st.cuda_ctx, @ptrCast(dst_dev), @ptrCast(self.h_ple_scratch.ptr), B * ple_dim * @sizeOf(f32));
}

/// True Batched Decode Forward Pass across `B` (1..MAX_BATCH) concurrent independent sequences (1 token/seq)!
/// Shares 1.0x weight HBM2 reads across all B requests (Dense GEMVs, HC, MoE router+experts+shared, LM Head)!
pub fn forwardTrunkBatched(self: *types.Engine, seqs: []const types.BatchedSeqInput) !void {
    const B_usize = seqs.len;
    const B: i32 = @intCast(B_usize);
    const need_q8 = !self.is_fp8_model;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const hc_count: i32 = @intCast(self.cfg.hc_count);
    const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
    const h_k: i32 = @intCast(self.cfg.ssm_group_count);
    const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
    const d_state: i32 = @intCast(self.cfg.ssm_state_size);
    const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
    const n_head: i32 = @intCast(self.cfg.head_count);
    const n_kv: i32 = @intCast(self.cfg.head_count_kv);
    const head_dim: i32 = @intCast(self.cfg.key_length);
    const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
    const q_full_dim: usize = @as(usize, self.cfg.head_count) * self.cfg.key_length * 2;
    const q_dim: usize = @as(usize, self.cfg.head_count) * self.cfg.key_length;
    const kv_dim: usize = @as(usize, self.cfg.head_count_kv) * self.cfg.key_length;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const eps = self.cfg.rms_eps;
    const gate_sigmoid: c_int = if (self.cfg.gdn_gate_sigmoid) 1 else 0;

    var toks_buf: [types.MAX_BATCH]i32 = undefined;
    var meta = cuda.c.orlm_batch_meta_t{
        .pos = .{0} ** 6,
        .slot = .{0} ** 6,
    };
    for (seqs, 0..) |sq, b| {
        toks_buf[b] = sq.token;
        meta.pos[b] = @intCast(sq.pos);
        meta.slot[b] = @intCast(sq.slot_idx);
    }

    // Stage 0 embedding + HC widen
    {
        const st0 = &self.stages[0];
        cuda.bindThread(st0.cuda_ctx);
        if (self.cfg.is_qwen4) {
            try ops.embedLookup(self, st0, toks_buf[0..B_usize], st0.d_hc_sub, false);
            try cuda.check(cuda.c.orlm_hc_widen(st0.cuda_ctx, st0.d_hc_sub, st0.d_x_cur, B, hc_count, n_embd));
        } else {
            try ops.embedLookup(self, st0, toks_buf[0..B_usize], st0.d_x_cur, false);
        }
    }

    for (self.stages, 0..) |*st, s_idx| {
        cuda.bindThread(st.cuda_ctx);
        const slot = &st.rs_slot;
        const n_attn_layers: i32 = @intCast(st.main_kv.n_layers);
        var h_norm_ready: bool = false;

        for (st.layer_start..st.layer_end) |il| {
            const lw = self.layers[il];

            // Qwen4 PLE Block (batched linear/norm + per-seq dilated conv state update)
            if (self.cfg.is_qwen4 and self.ple.present and @as(i32, @intCast(il)) == self.cfg.ple_layer_id) {
                const ple = &self.ple;
                try pleLookupBatched(self, st, seqs, st.d_ple_embd);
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
                for (seqs, 0..) |sq, b| {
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
                h_norm_ready = false;
            }

            // Pre-Attention Norm / HC Mix (batched M = B)
            var sub_f32: [*]const f32 = st.d_x_norm;
            if (self.cfg.is_qwen4) {
                try hyper_conn.hcMix(self, st, lw.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, h_norm_ready);
                h_norm_ready = false;
                sub_f32 = st.d_hc_sub;
            } else {
                try cuda.check(cuda.c.orlm_rmsnorm(
                    st.cuda_ctx,
                    st.d_x_cur,
                    lw.attn_norm,
                    st.d_x_norm,
                    null,
                    if (need_q8) st.d_x_q8_1 else null,
                    B,
                    n_embd,
                    eps,
                ));
            }

            // Attention or Gated DeltaNet sub-block
            if (lw.is_recurrent) {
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
                        B,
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
                        B,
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
                        B,
                        lw.ssm_alpha.n_cols,
                    ));
                } else {
                    try ops.linearDecode(st, lw.attn_qkv, xq, sub_f32, st.d_q_full, B, 0);
                    try ops.linearDecode(st, lw.attn_gate, xq, sub_f32, st.d_gate, B, 0);
                    try ops.linearDecode(st, lw.ssm_alpha, xq, sub_f32, st.d_k, B, 0);
                    try ops.linearDecode(st, lw.ssm_beta, xq, sub_f32, st.d_v, B, 0);
                }

                try cuda.check(cuda.c.orlm_gdn_conv1d_silu_batched(
                    st.cuda_ctx,
                    st.d_q_full,
                    lw.ssm_conv1d,
                    @ptrCast(recurrent_slot.convPtrSlot(slot, 0, lw.recr_idx)),
                    slot.slot_stride,
                    st.d_q_rot,
                    B,
                    conv_dim,
                    @intCast(self.cfg.ssm_conv_kernel),
                    meta,
                ));
                try cuda.check(cuda.c.orlm_gdn_decode_fused_batched(
                    st.cuda_ctx,
                    st.d_q_rot,
                    st.d_gate,
                    st.d_k,
                    st.d_v,
                    lw.ssm_dt_bias,
                    lw.ssm_a,
                    lw.ssm_norm,
                    @ptrCast(recurrent_slot.ssmPtrSlot(slot, 0, lw.recr_idx)),
                    slot.slot_stride,
                    st.d_attn_out,
                    if (need_q8) st.d_x_q8_1 else null,
                    B,
                    h_k,
                    h_v,
                    d_state,
                    eps,
                    self.gdn_head_grouped,
                    gate_sigmoid,
                    meta,
                ));
                try ops.linearDecode(st, lw.ssm_out, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, B, 0);
            } else {
                const xq = if (need_q8) st.d_x_q8_1 else null;
                const fused_qkv_bf16 = (lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16 and
                    lw.attn_k.qtype == cuda.c.ORLM_TYPE_BF16 and
                    lw.attn_v.qtype == cuda.c.ORLM_TYPE_BF16 and
                    (!lw.qsa.present or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16) and
                    (lw.attn_q.n_cols & 511) == 0);
                const fused_qkv_fp8 = (lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                    lw.attn_k.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                    lw.attn_v.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                    (lw.attn_q.n_cols & 511) == 0);

                if (fused_qkv_bf16) {
                    try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                        st.cuda_ctx,
                        sub_f32,
                        @ptrCast(@alignCast(lw.attn_q.ptr)),
                        st.d_q_full,
                        lw.attn_q.n_rows,
                        @ptrCast(@alignCast(lw.attn_k.ptr)),
                        st.d_k,
                        lw.attn_k.n_rows,
                        @ptrCast(@alignCast(lw.attn_v.ptr)),
                        st.d_v,
                        lw.attn_v.n_rows,
                        if (lw.qsa.present) @ptrCast(@alignCast(lw.qsa.index_qk_proj.ptr)) else null,
                        if (lw.qsa.present) st.d_qsa_qk_raw else null,
                        if (lw.qsa.present) lw.qsa.index_qk_proj.n_rows else 0,
                        B,
                        lw.attn_q.n_cols,
                    ));
                } else if (fused_qkv_fp8) {
                    try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
                        st.cuda_ctx,
                        sub_f32,
                        @ptrCast(lw.attn_q.ptr),
                        lw.attn_q.scales_ptr.?,
                        st.d_q_full,
                        lw.attn_q.n_rows,
                        @ptrCast(lw.attn_k.ptr),
                        lw.attn_k.scales_ptr.?,
                        st.d_k,
                        lw.attn_k.n_rows,
                        @ptrCast(lw.attn_v.ptr),
                        lw.attn_v.scales_ptr.?,
                        st.d_v,
                        lw.attn_v.n_rows,
                        B,
                        lw.attn_q.n_cols,
                    ));
                } else {
                    try ops.linearDecode(st, lw.attn_q, xq, sub_f32, st.d_q_full, B, 0);
                    try ops.linearDecode(st, lw.attn_k, xq, sub_f32, st.d_k, B, 0);
                    try ops.linearDecode(st, lw.attn_v, xq, sub_f32, st.d_v, B, 0);
                }

                if (lw.qsa.present) {
                    if (!fused_qkv_bf16) {
                        try ops.linearDecode(st, lw.qsa.index_qk_proj, null, sub_f32, st.d_qsa_qk_raw, B, 0);
                    }
                    const idx_heads: i32 = @intCast(self.cfg.indexer_n_heads);
                    const idx_dim: i32 = @intCast(self.cfg.indexer_head_dim);
                    const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
                    const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                    const qsa_qk_dim: usize = (self.cfg.indexer_n_heads + 1) * self.cfg.indexer_head_dim;

                    for (seqs, 0..) |sq, b| {
                        const s_id = sq.slot_idx;
                        const pos_b: i32 = @intCast(sq.pos);
                        const qsa_k_ptr = qsa_pool.layerPtrSlot(&st.qsa_k_comp.?, s_id, lw.qsa.qsa_idx);
                        const pt_b = st.d_page_table + s_id * types.MAX_PAGES_PER_CTX;

                        try cuda.check(cuda.c.orlm_qsa_index_prep_compress(
                            st.cuda_ctx,
                            st.d_qsa_qk_raw + b * qsa_qk_dim,
                            lw.qsa.q_layernorm,
                            lw.qsa.k_layernorm,
                            st.d_qsa_q_f16,
                            recurrent_slot.qsaRingPtrSlot(slot, s_id, lw.qsa.qsa_idx),
                            qsa_k_ptr,
                            1,
                            pos_b,
                            null,
                            idx_heads,
                            idx_dim,
                            n_rot,
                            self.cfg.rope_freq_base,
                            eps,
                            comp_ratio,
                            1,
                        ));

                        const do_sparse = (@divTrunc(pos_b + 1, comp_ratio) > block_topk);
                        if (do_sparse) {
                            try cuda.check(cuda.c.orlm_qsa_select_topk(
                                st.cuda_ctx,
                                st.d_qsa_q_f16,
                                qsa_k_ptr,
                                st.d_qsa_top_blocks,
                                @ptrCast(@alignCast(st.d_gdn_ws)),
                                1,
                                pos_b,
                                null,
                                idx_heads,
                                idx_dim,
                                comp_ratio,
                                block_topk,
                            ));
                        }

                        try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                            st.cuda_ctx,
                            st.d_q_full + b * q_full_dim,
                            st.d_k + b * kv_dim,
                            st.d_v + b * kv_dim,
                            lw.attn_q_norm,
                            lw.attn_k_norm,
                            st.d_q_rot + b * q_dim,
                            st.d_gate + b * q_dim,
                            st.main_kv.dev_ptr,
                            @intCast(lw.attn_idx),
                            n_attn_layers,
                            pt_b,
                            1,
                            pos_b,
                            null,
                            n_head,
                            n_kv,
                            head_dim,
                            n_rot,
                            self.cfg.rope_freq_base,
                            eps,
                        ));

                        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_sparse(
                            st.cuda_ctx,
                            st.d_q_rot + b * q_dim,
                            st.d_gate + b * q_dim,
                            st.main_kv.dev_ptr,
                            @intCast(lw.attn_idx),
                            n_attn_layers,
                            pt_b,
                            st.d_qsa_top_blocks,
                            st.d_attn_out + b * q_dim,
                            st.d_attn_scratch,
                            1,
                            pos_b,
                            null,
                            n_head,
                            n_kv,
                            head_dim,
                            attn_scale,
                            block_topk,
                            comp_ratio,
                            @intFromBool(do_sparse),
                        ));
                    }
                } else {
                    try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write_batched(
                        st.cuda_ctx,
                        st.d_q_full,
                        st.d_k,
                        st.d_v,
                        lw.attn_q_norm,
                        lw.attn_k_norm,
                        st.d_q_rot,
                        st.d_gate,
                        st.main_kv.dev_ptr,
                        @intCast(lw.attn_idx),
                        n_attn_layers,
                        st.d_page_table,
                        @intCast(types.MAX_PAGES_PER_CTX),
                        B,
                        meta,
                        n_head,
                        n_kv,
                        head_dim,
                        n_rot,
                        self.cfg.rope_freq_base,
                        eps,
                    ));
                    try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_batched(
                        st.cuda_ctx,
                        st.d_q_rot,
                        st.d_gate,
                        st.main_kv.dev_ptr,
                        @intCast(lw.attn_idx),
                        n_attn_layers,
                        st.d_page_table,
                        @intCast(types.MAX_PAGES_PER_CTX),
                        st.d_attn_out,
                        if (need_q8) st.d_x_q8_1 else null,
                        st.d_attn_scratch,
                        B,
                        meta,
                        n_head,
                        n_kv,
                        head_dim,
                        attn_scale,
                    ));
                }

                try ops.linearDecode(st, lw.attn_output, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, B, 0);
            }

            // Residual Combine + Post-Attention Norm / MoE or Dense FFN (batched M = B)
            if (self.cfg.is_qwen4) {
                try hyper_conn.hcCombine(self, st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, lw.mlp_hc.hc_norm, st.d_x_norm, B, false);
                try hyper_conn.hcMix(self, st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, true);
                try moe.runMoeBlock(self, st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, B, false);
                const fuse_next_attn_norm = ((il + 1 < st.layer_end) and !(self.ple.present and @as(i32, @intCast(il + 1)) == self.cfg.ple_layer_id));
                try hyper_conn.hcCombine(
                    self,
                    st,
                    lw.mlp_hc,
                    st.d_x_cur,
                    st.d_delta,
                    st.d_x_norm,
                    if (fuse_next_attn_norm) self.layers[il + 1].attn_hc.hc_norm else null,
                    if (fuse_next_attn_norm) st.d_x_norm else null,
                    B,
                    false,
                );
                h_norm_ready = fuse_next_attn_norm;
            } else {
                try cuda.check(cuda.c.orlm_add_rmsnorm(
                    st.cuda_ctx,
                    st.d_x_cur,
                    st.d_delta,
                    lw.post_attn_norm,
                    st.d_x_norm,
                    null,
                    if (need_q8) st.d_x_q8_1 else null,
                    B,
                    n_embd,
                    eps,
                ));
                if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
                    try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                        st.cuda_ctx,
                        @ptrCast(lw.ffn_gate.ptr),
                        lw.ffn_gate.scales_ptr.?,
                        @ptrCast(lw.ffn_up.ptr),
                        lw.ffn_up.scales_ptr.?,
                        st.d_x_norm,
                        st.d_ffn_gate,
                        B,
                        n_ff,
                        n_embd,
                    ));
                    try ops.linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, st.d_x_cur, B, 1);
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
                        B,
                        n_ff,
                        n_embd,
                    );
                    if (fused_rc == 1) {
                        try ops.linearDecode(st, lw.ffn_gate, st.d_x_q8_1, st.d_x_norm, st.d_ffn_gate, B, 0);
                        try ops.linearDecode(st, lw.ffn_up, st.d_x_q8_1, st.d_x_norm, st.d_ffn_up, B, 0);
                        try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, st.d_ffn_q8_1, B, n_ff));
                    } else {
                        try cuda.check(fused_rc);
                    }
                    try ops.linearDecode(st, lw.ffn_down, st.d_ffn_q8_1, st.d_ffn_gate, st.d_x_cur, B, 1);
                }
            }
        }

        if (st.is_last) {
            if (self.cfg.is_qwen4) {
                try hyper_conn.hcMix(self, st, self.trunk_hc_mixer, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, false);
                try ops.linearDecode(st, self.output_lm_head, null, st.d_hc_sub, st.d_logits, B, 0);
            } else {
                try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, self.output_norm.?, st.d_x_norm, null, null, B, n_embd, eps));
                if (self.output_lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and self.output_lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                    try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, st.d_x_norm, st.d_x_q8_1, B, n_embd));
                }
                try ops.linearDecode(st, self.output_lm_head, st.d_x_q8_1, st.d_x_norm, st.d_logits, B, 0);
            }
        }

        if (s_idx + 1 < self.stages.len) {
            const nxt = &self.stages[s_idx + 1];
            try cuda.p2pCopy(nxt.cuda_ctx, @ptrCast(nxt.d_x_cur), st.cuda_ctx, @ptrCast(st.d_x_cur), B_usize * hc_dim * @sizeOf(f32));
        }
    }
}
