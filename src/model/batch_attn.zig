const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const qsa_pool = @import("../cache/qsa_pool.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const hyper_conn = @import("hyper_conn.zig");
const loop_block = @import("loop_block.zig");

fn runBatchedGdn(
    self: *types.Engine,
    st: *types.GpuStage,
    lw: types.LayerWeights,
    sub_f32: [*]const f32,
    B: i32,
    meta: cuda.c.orlm_batch_meta_t,
    meta_dev: ?*const cuda.c.orlm_batch_meta_t,
    eff_recr_idx: usize,
) !void {
    const need_q8 = !self.is_fp8_model;
    const xq = if (need_q8) st.d_x_q8_1 else null;
    const lc = self.local_cfg;
    const h_k: i32 = @intCast(lc.ssm_group_count);
    const h_v: i32 = @intCast(lc.ssm_time_step_rank);
    const d_state: i32 = @intCast(lc.ssm_state_size);
    const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
    const gate_sig: c_int = if (self.cfg.gdn_gate_sigmoid) 1 else 0;
    const slot = &st.rs_slot;

    const q_bf16 = lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_BF16;
    const g_bf16 = lw.attn_gate.qtype == cuda.c.ORLM_TYPE_BF16;
    const a_bf16 = lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16;
    const b_bf16 = lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16;
    const q_fp8 = lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_FP8_B128;
    const g_fp8 = lw.attn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128;
    const a_fp8 = lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_FP8_B128;
    const b_fp8 = lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_FP8_B128;

    if (q_bf16 and g_bf16 and a_bf16 and b_bf16 and (lw.attn_qkv.n_cols & 511) == 0) {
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
    } else if (B >= 4 and (q_fp8 or q_bf16) and (g_fp8 or g_bf16) and (a_fp8 or a_bf16) and (b_fp8 or b_bf16) and (lw.attn_qkv.n_cols & 127) == 0) {
        try cuda.check(cuda.c.orlm_fp8_bf16_wmma_multi4(
            st.cuda_ctx,
            sub_f32,
            lw.attn_qkv.ptr,
            lw.attn_qkv.scales_ptr,
            st.d_q_full,
            lw.attn_qkv.n_rows,
            lw.attn_gate.ptr,
            lw.attn_gate.scales_ptr,
            st.d_gate,
            lw.attn_gate.n_rows,
            lw.ssm_alpha.ptr,
            lw.ssm_alpha.scales_ptr,
            st.d_k,
            lw.ssm_alpha.n_rows,
            lw.ssm_beta.ptr,
            lw.ssm_beta.scales_ptr,
            st.d_v,
            lw.ssm_beta.n_rows,
            B,
            lw.attn_qkv.n_cols,
        ));
    } else if (q_fp8 and g_fp8 and a_bf16 and b_bf16 and (lw.attn_qkv.n_cols & 511) == 0) {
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

    const conv_slab: *anyopaque = @ptrCast(recurrent_slot.convPtrSlot(slot, 0, eff_recr_idx));
    const ssm_slab: *anyopaque = @ptrCast(recurrent_slot.ssmPtrSlot(slot, 0, eff_recr_idx));
    const ck: i32 = @intCast(self.cfg.ssm_conv_kernel);
    if (meta_dev) |md| {
        try cuda.check(cuda.c.orlm_gdn_conv1d_silu_batched_dev(st.cuda_ctx, st.d_q_full, lw.ssm_conv1d, conv_slab, slot.slot_stride, st.d_q_rot, B, conv_dim, ck, md));
        try cuda.check(cuda.c.orlm_gdn_decode_fused_batched_dev(st.cuda_ctx, st.d_q_rot, st.d_gate, st.d_k, st.d_v, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm, ssm_slab, slot.slot_stride, st.d_attn_out, xq, B, h_k, h_v, d_state, self.cfg.rms_eps, self.gdn_head_grouped, gate_sig, md));
    } else {
        try cuda.check(cuda.c.orlm_gdn_conv1d_silu_batched(st.cuda_ctx, st.d_q_full, lw.ssm_conv1d, conv_slab, slot.slot_stride, st.d_q_rot, B, conv_dim, ck, meta));
        try cuda.check(cuda.c.orlm_gdn_decode_fused_batched(st.cuda_ctx, st.d_q_rot, st.d_gate, st.d_k, st.d_v, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm, ssm_slab, slot.slot_stride, st.d_attn_out, xq, B, h_k, h_v, d_state, self.cfg.rms_eps, self.gdn_head_grouped, gate_sig, meta));
    }
    try ops.linearDecode(st, lw.ssm_out, xq, st.d_attn_out, st.d_delta, B, 0);
}

fn runBatchedQsaCore(
    self: *types.Engine,
    st: *types.GpuStage,
    lw: types.LayerWeights,
    seqs_opt: ?[]const types.BatchedSeqInput,
    B: i32,
    meta_dev: ?*const cuda.c.orlm_batch_meta_t,
    attn_tier: usize,
    eff_attn_idx: usize,
    qsa_reuse_topb: ?[*]const i32,
    qsa_save_topb: ?[*]i32,
) !void {
    const B_u: usize = @intCast(B);
    const lc = self.local_cfg;
    const n_head: i32 = @intCast(lc.head_count);
    const n_kv: i32 = @intCast(lc.head_count_kv);
    const head_dim: i32 = @intCast(lc.key_length);
    const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
    const q_full_dim: usize = @as(usize, lc.head_count) * lc.key_length * 2;
    const q_dim: usize = @as(usize, lc.head_count) * lc.key_length;
    const kv_dim: usize = @as(usize, lc.head_count_kv) * lc.key_length;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const n_attn_layers: i32 = @intCast(st.main_kv.n_layers);
    const idx_heads: i32 = @intCast(self.cfg.indexer_n_heads);
    const idx_dim: i32 = @intCast(self.cfg.indexer_head_dim);
    const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
    const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
    const topk_u: usize = @intCast(block_topk);
    const qsa_qk_dim: usize = (self.cfg.indexer_n_heads + 1) * self.cfg.indexer_head_dim;
    const pt_stride: i32 = @intCast(types.MAX_PAGES_PER_CTX);
    const slot = &st.rs_slot;

    if (meta_dev) |md| {
        const pos_base: [*]const i32 = @ptrCast(&md.pos[0]);
        try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write_batched_dev(st.cuda_ctx, st.d_q_full, st.d_k, st.d_v, lw.attn_q_norm, lw.attn_k_norm, st.d_q_rot, st.d_gate, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, st.d_page_table, pt_stride, B, md, n_head, n_kv, head_dim, n_rot, self.cfg.rope_freq_base, self.cfg.rms_eps));
        for (0..B_u) |b| {
            const qsa_k_ptr = qsa_pool.layerPtrSlot(&st.qsa_k_comp.?, b, lw.qsa.qsa_idx);
            try cuda.check(cuda.c.orlm_qsa_index_prep_compress(st.cuda_ctx, st.d_qsa_qk_raw + b * qsa_qk_dim, lw.qsa.q_layernorm, lw.qsa.k_layernorm, st.d_qsa_q_f16, recurrent_slot.qsaRingPtrSlot(slot, b, lw.qsa.qsa_idx), qsa_k_ptr, 1, 0, pos_base + b, idx_heads, idx_dim, n_rot, self.cfg.rope_freq_base, self.cfg.rms_eps, comp_ratio, 1));
            if (attn_tier >= 2) {
                const pt_b = st.d_page_table + b * types.MAX_PAGES_PER_CTX;
                try cuda.check(cuda.c.orlm_qsa_select_topk(st.cuda_ctx, st.d_qsa_q_f16, qsa_k_ptr, st.d_qsa_top_blocks, @ptrCast(@alignCast(st.d_gdn_ws)), 1, 0, pos_base + b, idx_heads, idx_dim, comp_ratio, block_topk));
                try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_sparse_tier(st.cuda_ctx, st.d_q_rot + b * q_dim, st.d_gate + b * q_dim, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, pt_b, st.d_qsa_top_blocks, st.d_attn_out + b * q_dim, st.d_attn_scratch, 1, 0, pos_base + b, n_head, n_kv, head_dim, attn_scale, block_topk, comp_ratio, 2));
            }
        }
        if (attn_tier < 2) {
            try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_batched_dev(st.cuda_ctx, st.d_q_rot, st.d_gate, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, st.d_page_table, pt_stride, st.d_attn_out, null, st.d_attn_scratch, B, md, n_head, n_kv, head_dim, attn_scale, @intCast(attn_tier)));
        }
        return;
    }

    const seqs = seqs_opt.?;
    for (seqs, 0..) |sq, b| {
        const s_id = sq.slot_idx;
        const pos_b: i32 = @intCast(sq.pos);
        const qsa_k_ptr = qsa_pool.layerPtrSlot(&st.qsa_k_comp.?, s_id, lw.qsa.qsa_idx);
        const pt_b = st.d_page_table + s_id * types.MAX_PAGES_PER_CTX;
        const do_sparse = (@divTrunc(pos_b + 1, comp_ratio) > block_topk);
        const active_topb: [*]const i32 = if (qsa_reuse_topb) |rp| rp + b * topk_u else blk: {
            try cuda.check(cuda.c.orlm_qsa_index_prep_compress(st.cuda_ctx, st.d_qsa_qk_raw + b * qsa_qk_dim, lw.qsa.q_layernorm, lw.qsa.k_layernorm, st.d_qsa_q_f16, recurrent_slot.qsaRingPtrSlot(slot, s_id, lw.qsa.qsa_idx), qsa_k_ptr, 1, pos_b, null, idx_heads, idx_dim, n_rot, self.cfg.rope_freq_base, self.cfg.rms_eps, comp_ratio, 1));
            const dst_topb: [*]i32 = if (qsa_save_topb) |sp| sp + b * topk_u else st.d_qsa_top_blocks;
            if (do_sparse) {
                try cuda.check(cuda.c.orlm_qsa_select_topk(st.cuda_ctx, st.d_qsa_q_f16, qsa_k_ptr, dst_topb, @ptrCast(@alignCast(st.d_gdn_ws)), 1, pos_b, null, idx_heads, idx_dim, comp_ratio, block_topk));
            }
            break :blk dst_topb;
        };
        try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(st.cuda_ctx, st.d_q_full + b * q_full_dim, st.d_k + b * kv_dim, st.d_v + b * kv_dim, lw.attn_q_norm, lw.attn_k_norm, st.d_q_rot + b * q_dim, st.d_gate + b * q_dim, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, pt_b, 1, pos_b, null, n_head, n_kv, head_dim, n_rot, self.cfg.rope_freq_base, self.cfg.rms_eps));
        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_sparse(st.cuda_ctx, st.d_q_rot + b * q_dim, st.d_gate + b * q_dim, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, pt_b, active_topb, st.d_attn_out + b * q_dim, st.d_attn_scratch, 1, pos_b, null, n_head, n_kv, head_dim, attn_scale, block_topk, comp_ratio, @intFromBool(do_sparse)));
    }
}

fn runBatchedFullAttn(
    self: *types.Engine,
    st: *types.GpuStage,
    lw: types.LayerWeights,
    sub_f32: [*]const f32,
    seqs_opt: ?[]const types.BatchedSeqInput,
    B: i32,
    meta: cuda.c.orlm_batch_meta_t,
    meta_dev: ?*const cuda.c.orlm_batch_meta_t,
    attn_tier: usize,
    eff_attn_idx: usize,
    qsa_reuse_topb: ?[*]const i32,
    qsa_save_topb: ?[*]i32,
) !void {
    const need_q8 = !self.is_fp8_model;
    const xq = if (need_q8) st.d_x_q8_1 else null;
    const lc = self.local_cfg;
    const n_head: i32 = @intCast(lc.head_count);
    const n_kv: i32 = @intCast(lc.head_count_kv);
    const head_dim: i32 = @intCast(lc.key_length);
    const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const n_attn_layers: i32 = @intCast(st.main_kv.n_layers);
    const pt_stride: i32 = @intCast(types.MAX_PAGES_PER_CTX);

    const run_qsa_idx = lw.qsa.present and qsa_reuse_topb == null;
    const q_fp8 = lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128;
    const k_fp8 = lw.attn_k.qtype == cuda.c.ORLM_TYPE_FP8_B128;
    const v_fp8 = lw.attn_v.qtype == cuda.c.ORLM_TYPE_FP8_B128;
    const q_bf16 = lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16;
    const k_bf16 = lw.attn_k.qtype == cuda.c.ORLM_TYPE_BF16;
    const v_bf16 = lw.attn_v.qtype == cuda.c.ORLM_TYPE_BF16;
    const idx_ok_wmma = !run_qsa_idx or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16;
    const fused_wmma = (((B >= 7 and B <= 8) or (B >= 4 and lw.attn_q.n_cols <= 4096)) and (lw.attn_q.n_cols & 127) == 0 and (q_fp8 or q_bf16) and (k_fp8 or k_bf16) and (v_fp8 or v_bf16) and idx_ok_wmma);
    const fused_bf16 = (!fused_wmma and q_bf16 and k_bf16 and v_bf16 and (!run_qsa_idx or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16) and (lw.attn_q.n_cols & 511) == 0);
    const fused_fp8 = (!fused_wmma and q_fp8 and k_fp8 and v_fp8 and (lw.attn_q.n_cols & 511) == 0);

    if (fused_wmma) {
        try cuda.check(cuda.c.orlm_fp8_bf16_wmma_multi4(
            st.cuda_ctx,
            sub_f32,
            lw.attn_q.ptr,
            lw.attn_q.scales_ptr,
            st.d_q_full,
            lw.attn_q.n_rows,
            lw.attn_k.ptr,
            lw.attn_k.scales_ptr,
            st.d_k,
            lw.attn_k.n_rows,
            lw.attn_v.ptr,
            lw.attn_v.scales_ptr,
            st.d_v,
            lw.attn_v.n_rows,
            if (run_qsa_idx) lw.qsa.index_qk_proj.ptr else null,
            if (run_qsa_idx) lw.qsa.index_qk_proj.scales_ptr else null,
            if (run_qsa_idx) st.d_qsa_qk_raw else null,
            if (run_qsa_idx) lw.qsa.index_qk_proj.n_rows else 0,
            B,
            lw.attn_q.n_cols,
        ));
    } else if (fused_bf16) {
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
            if (run_qsa_idx) @ptrCast(@alignCast(lw.qsa.index_qk_proj.ptr)) else null,
            if (run_qsa_idx) st.d_qsa_qk_raw else null,
            if (run_qsa_idx) lw.qsa.index_qk_proj.n_rows else 0,
            B,
            lw.attn_q.n_cols,
        ));
    } else if (fused_fp8) {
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
        if (run_qsa_idx and !fused_bf16 and !fused_wmma) {
            try ops.linearDecode(st, lw.qsa.index_qk_proj, null, sub_f32, st.d_qsa_qk_raw, B, 0);
        }
        try runBatchedQsaCore(self, st, lw, seqs_opt, B, meta_dev, attn_tier, eff_attn_idx, qsa_reuse_topb, qsa_save_topb);
    } else if (meta_dev) |md| {
        try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write_batched_dev(st.cuda_ctx, st.d_q_full, st.d_k, st.d_v, lw.attn_q_norm, lw.attn_k_norm, st.d_q_rot, st.d_gate, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, st.d_page_table, pt_stride, B, md, n_head, n_kv, head_dim, n_rot, self.cfg.rope_freq_base, self.cfg.rms_eps));
        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_batched_dev(st.cuda_ctx, st.d_q_rot, st.d_gate, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, st.d_page_table, pt_stride, st.d_attn_out, xq, st.d_attn_scratch, B, md, n_head, n_kv, head_dim, attn_scale, @intCast(attn_tier)));
    } else {
        try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write_batched(st.cuda_ctx, st.d_q_full, st.d_k, st.d_v, lw.attn_q_norm, lw.attn_k_norm, st.d_q_rot, st.d_gate, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, st.d_page_table, pt_stride, B, meta, n_head, n_kv, head_dim, n_rot, self.cfg.rope_freq_base, self.cfg.rms_eps));
        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_batched(st.cuda_ctx, st.d_q_rot, st.d_gate, st.main_kv.dev_ptr, @intCast(eff_attn_idx), n_attn_layers, st.d_page_table, pt_stride, st.d_attn_out, xq, st.d_attn_scratch, B, meta, n_head, n_kv, head_dim, attn_scale));
    }
    try ops.linearDecode(st, lw.attn_output, xq, st.d_attn_out, st.d_delta, B, 0);
}

pub fn runBatchedLayerAttn(
    self: *types.Engine,
    st: *types.GpuStage,
    seqs_opt: ?[]const types.BatchedSeqInput,
    B: i32,
    meta: cuda.c.orlm_batch_meta_t,
    meta_dev: ?*const cuda.c.orlm_batch_meta_t,
    attn_tier: usize,
    il: usize,
    eff_recr_idx: usize,
    eff_attn_idx: usize,
    qsa_reuse_topb: ?[*]const i32,
    qsa_save_topb: ?[*]i32,
    pass1_adapter: ?*const loop_block.LoopLayerAdapter,
    h_norm_ready: *bool,
) !void {
    const need_q8 = !self.is_fp8_model;
    const n_embd: i32 = @intCast(self.cfg.embedding_length);
    const stage_layers = if (st.tp_weights) |tw| tw.layers else self.layers;
    const lw = stage_layers[il];

    var sub_f32: [*]const f32 = st.d_x_norm;
    if (self.cfg.is_qwen4) {
        try hyper_conn.hcMix(self, st, lw.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, h_norm_ready.*);
        h_norm_ready.* = false;
        sub_f32 = st.d_hc_sub;
    } else {
        try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, lw.attn_norm, st.d_x_norm, null, if (need_q8) st.d_x_q8_1 else null, B, n_embd, self.cfg.rms_eps));
    }

    if (lw.is_recurrent) {
        try runBatchedGdn(self, st, lw, sub_f32, B, meta, meta_dev, eff_recr_idx);
    } else {
        try runBatchedFullAttn(self, st, lw, sub_f32, seqs_opt, B, meta, meta_dev, attn_tier, eff_attn_idx, qsa_reuse_topb, qsa_save_topb);
    }

    if (pass1_adapter) |ad| {
        try loop_block.applyPass1Lora(st, sub_f32, ad.attn_lora_a, ad.attn_lora_b, st.d_delta, B, n_embd, @intCast(self.loop.lora_rank));
    }
}
