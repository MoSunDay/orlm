const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const vision_cuda = @import("../ffi/vision_cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");

/// Run Full Attention (dense OR QSA sparse!) for a trunk layer OR MTP layer!
pub fn runFullAttention(
    self: *types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    lw: types.LayerWeights,
    x_in_f32: [*]const f32,
    x_in_f16: *const anyopaque,
    x_in_q8: ?*const anyopaque,
    kv_pool_ptr: [*]u8,
    kv_layer_idx: i32,
    kv_n_layers: i32,
    page_table_dev: [*]const i32,
    qsa_k_comp_ptr: ?*anyopaque,
    qsa_reuse_top_blocks: ?[*]const i32,
    qsa_save_top_blocks: ?[*]i32,
    M: i32,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    attn_tier: usize,
    is_prefill: bool,
    need_q8: bool,
    save_pending: i32,
    update_qsa_ring: bool,
) !void {
    const n_head: i32 = @intCast(self.local_cfg.head_count);
    const n_kv: i32 = @intCast(self.local_cfg.head_count_kv);
    const head_dim: i32 = @intCast(self.cfg.key_length);
    const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
    const eps = self.cfg.rms_eps;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const slot = &st.rs_slot;
    const prof_trunk = self.prof_enabled and !is_prefill and !self.prof_in_mtp;
    var tp_a: i64 = 0;
    if (prof_trunk) {
        cuda.sync(st.cuda_ctx) catch {};
        tp_a = std.time.microTimestamp();
    }

    // Fused decode Q+K+V(+QSA index_qk) in ONE multi-output GEMV launch (WMMA mixed, BF16, or FP8)!
    const run_qsa_index = lw.qsa.present and (qsa_reuse_top_blocks == null);
    const fused_qkv_wmma = (!is_prefill and ((M >= 7 and M <= 8) or (M >= 4 and lw.attn_q.n_cols <= 4096)) and (lw.attn_q.n_cols & 127) == 0 and
        (lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16) and
        (lw.attn_k.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.attn_k.qtype == cuda.c.ORLM_TYPE_BF16) and
        (lw.attn_v.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.attn_v.qtype == cuda.c.ORLM_TYPE_BF16) and
        (!run_qsa_index or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_FP8_B128 or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16));
    const fused_qkv_bf16 = (!fused_qkv_wmma and !is_prefill and
        lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16 and
        lw.attn_k.qtype == cuda.c.ORLM_TYPE_BF16 and
        lw.attn_v.qtype == cuda.c.ORLM_TYPE_BF16 and
        (!run_qsa_index or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16) and
        (lw.attn_q.n_cols & 511) == 0);
    const fused_qkv_fp8 = (!fused_qkv_wmma and !is_prefill and
        lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
        lw.attn_k.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
        lw.attn_v.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
        (lw.attn_q.n_cols & 511) == 0);
    const fused_qkv_int4 = (!is_prefill and
        lw.attn_q.qtype == cuda.c.ORLM_TYPE_INT4_G32 and
        lw.attn_k.qtype == cuda.c.ORLM_TYPE_INT4_G32 and
        lw.attn_v.qtype == cuda.c.ORLM_TYPE_INT4_G32 and
        (!run_qsa_index or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_INT4_G32) and
        (lw.attn_q.n_cols & 31) == 0);
    if (fused_qkv_wmma) {
        try cuda.check(cuda.c.orlm_fp8_bf16_wmma_multi4(
            st.cuda_ctx,
            x_in_f32,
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
            if (run_qsa_index) lw.qsa.index_qk_proj.ptr else null,
            if (run_qsa_index) lw.qsa.index_qk_proj.scales_ptr else null,
            if (run_qsa_index) st.d_qsa_qk_raw else null,
            if (run_qsa_index) lw.qsa.index_qk_proj.n_rows else 0,
            M,
            lw.attn_q.n_cols,
        ));
    } else if (fused_qkv_bf16) {
        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
            st.cuda_ctx,
            x_in_f32,
            @ptrCast(@alignCast(lw.attn_q.ptr)),
            st.d_q_full,
            lw.attn_q.n_rows,
            @ptrCast(@alignCast(lw.attn_k.ptr)),
            st.d_k,
            lw.attn_k.n_rows,
            @ptrCast(@alignCast(lw.attn_v.ptr)),
            st.d_v,
            lw.attn_v.n_rows,
            if (run_qsa_index) @ptrCast(@alignCast(lw.qsa.index_qk_proj.ptr)) else null,
            if (run_qsa_index) st.d_qsa_qk_raw else null,
            if (run_qsa_index) lw.qsa.index_qk_proj.n_rows else 0,
            M,
            lw.attn_q.n_cols,
        ));
    } else if (fused_qkv_fp8) {
        try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
            st.cuda_ctx,
            x_in_f32,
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
            M,
            lw.attn_q.n_cols,
        ));
    } else if (fused_qkv_int4) {
        try cuda.check(cuda.c.orlm_int4_g32_gemv_multi4(
            st.cuda_ctx,
            x_in_f32,
            @ptrCast(lw.attn_q.ptr),
            @ptrCast(lw.attn_q.scales_ptr.?),
            st.d_q_full,
            lw.attn_q.n_rows,
            @ptrCast(lw.attn_k.ptr),
            @ptrCast(lw.attn_k.scales_ptr.?),
            st.d_k,
            lw.attn_k.n_rows,
            @ptrCast(lw.attn_v.ptr),
            @ptrCast(lw.attn_v.scales_ptr.?),
            st.d_v,
            lw.attn_v.n_rows,
            if (run_qsa_index) @ptrCast(lw.qsa.index_qk_proj.ptr) else null,
            if (run_qsa_index) @ptrCast(lw.qsa.index_qk_proj.scales_ptr.?) else null,
            if (run_qsa_index) st.d_qsa_qk_raw else null,
            if (run_qsa_index) lw.qsa.index_qk_proj.n_rows else 0,
            M,
            lw.attn_q.n_cols,
        ));
    }

    // 1. Optional QSA Indexer prep & compressed-K update (skipped on GLM-5.4 Loop Pass-1 index reuse!)
    if (run_qsa_index) {
        const idx_heads: i32 = @intCast(self.cfg.indexer_n_heads);
        const idx_dim: i32 = @intCast(self.cfg.indexer_head_dim);
        const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
        const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);

        if (is_prefill) {
            try ops.linearPrefillSync(st, lw.qsa.index_qk_proj, x_in_f16, st.d_qsa_qk_raw, M, 0);
        } else if (!fused_qkv_wmma and !fused_qkv_bf16 and !fused_qkv_int4) {
            try ops.linearDecode(st, lw.qsa.index_qk_proj, null, x_in_f32, st.d_qsa_qk_raw, M, 0);
        }

        if (prof_trunk) ops.profMark(self, st, &self.prof_us_attn_proj, &tp_a);

        if (save_pending != 0) {
            // update_ring=0 below leaves qsaRingPtr untouched, so commit reads it in-place (zero D2D copy!)
            try cuda.check(cuda.c.orlm_qsa_extract_k_raw(
                st.cuda_ctx,
                st.d_qsa_qk_raw,
                recurrent_slot.qsaKRawSavePtr(slot, lw.qsa.qsa_idx, self.cfg.indexer_head_dim),
                M,
                idx_heads,
                idx_dim,
            ));
        }

        try cuda.check(cuda.c.orlm_qsa_index_prep_compress(
            st.cuda_ctx,
            st.d_qsa_qk_raw,
            lw.qsa.q_layernorm,
            lw.qsa.k_layernorm,
            st.d_qsa_q_f16,
            recurrent_slot.qsaRingPtrSlot(slot, slot_idx, lw.qsa.qsa_idx),
            qsa_k_comp_ptr.?,
            M,
            @intCast(pos_start),
            pos_dev,
            idx_heads,
            idx_dim,
            n_rot,
            self.cfg.rope_freq_base,
            eps,
            comp_ratio,
            if (save_pending != 0 or !update_qsa_ring) 0 else 1,
        ));

        const do_sparse = if (pos_dev != null)
            (attn_tier == 2)
        else
            (@divTrunc(@as(i32, @intCast(pos_start)) + M, comp_ratio) > block_topk);
        if (do_sparse) {
            try cuda.check(cuda.c.orlm_qsa_select_topk(
                st.cuda_ctx,
                st.d_qsa_q_f16,
                qsa_k_comp_ptr.?,
                st.d_qsa_top_blocks,
                @ptrCast(@alignCast(st.d_gdn_ws)),
                M,
                @intCast(pos_start),
                pos_dev,
                idx_heads,
                idx_dim,
                comp_ratio,
                block_topk,
            ));
            if (qsa_save_top_blocks) |dst_topb| {
                try cuda.d2d(st.cuda_ctx, @ptrCast(dst_topb), @ptrCast(st.d_qsa_top_blocks), @as(usize, @intCast(M)) * @as(usize, @intCast(block_topk)) * @sizeOf(i32));
            }
        }
    }
    const eff_top_blocks: [*]const i32 = qsa_reuse_top_blocks orelse st.d_qsa_top_blocks;

    // 2. Q, K, V projections + QK-Norm + RoPE + FP8 Paged KV write + Attention + O proj
    if (is_prefill) {
        try ops.prefetchDequant(st, lw.attn_q, 0);
        try ops.prefetchDequant(st, lw.attn_k, 1);
        try ops.gemmPrefetched(st, lw.attn_q, 0, x_in_f16, st.d_q_full, M, 0);
        try ops.prefetchDequant(st, lw.attn_v, 0);
        try ops.gemmPrefetched(st, lw.attn_k, 1, x_in_f16, st.d_k, M, 0);
        try ops.prefetchDequant(st, lw.attn_output, 1);
        try ops.gemmPrefetched(st, lw.attn_v, 0, x_in_f16, st.d_v, M, 0);

        if (self.active_vision_prefill) |avp| {
            try vision_cuda.qkNormMrope3dFp8KvWrite(
                st.cuda_ctx,
                st.d_q_full,
                st.d_k,
                st.d_v,
                lw.attn_q_norm,
                lw.attn_k_norm,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                @intCast(pos_start),
                M,
                st.d_mrope_t,
                st.d_mrope_h,
                st.d_mrope_w,
                avp.mrope_section[0],
                avp.mrope_section[1],
                avp.mrope_section[2],
                n_head,
                n_kv,
                head_dim,
                n_rot,
                self.cfg.rope_freq_base,
                eps,
            );
        } else {
            try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                st.cuda_ctx,
                st.d_q_full,
                st.d_k,
                st.d_v,
                lw.attn_q_norm,
                lw.attn_k_norm,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                M,
                @intCast(pos_start),
                null,
                n_head,
                n_kv,
                head_dim,
                n_rot,
                self.cfg.rope_freq_base,
                eps,
            ));
        }

        if (lw.qsa.present) {
            const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
            try cuda.check(cuda.c.orlm_fp8_paged_attn_prefill_sparse(
                st.cuda_ctx,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                eff_top_blocks,
                st.d_attn_out,
                st.d_attn_out_f16,
                st.d_gdn_ws,
                st.d_gdn_ws_bytes,
                M,
                @intCast(pos_start),
                n_head,
                n_kv,
                head_dim,
                attn_scale,
                block_topk,
                @intCast(self.cfg.indexer_compress_ratio),
            ));
        } else {
            try cuda.check(cuda.c.orlm_fp8_paged_attn_prefill(
                st.cuda_ctx,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                st.d_attn_out,
                st.d_attn_out_f16,
                st.d_gdn_ws,
                st.d_gdn_ws_bytes,
                M,
                @intCast(pos_start),
                n_head,
                n_kv,
                head_dim,
                attn_scale,
            ));
        }

        try ops.gemmPrefetched(st, lw.attn_output, 1, st.d_attn_out_f16, st.d_delta, M, 0);
    } else {
        if (!fused_qkv_wmma and !fused_qkv_bf16 and !fused_qkv_fp8 and !fused_qkv_int4) {
            try ops.linearDecode(st, lw.attn_q, x_in_q8, x_in_f32, st.d_q_full, M, 0);
            try ops.linearDecode(st, lw.attn_k, x_in_q8, x_in_f32, st.d_k, M, 0);
            try ops.linearDecode(st, lw.attn_v, x_in_q8, x_in_f32, st.d_v, M, 0);
        }
        if (prof_trunk and !run_qsa_index) ops.profMark(self, st, &self.prof_us_attn_proj, &tp_a);

        if (self.active_rope_delta != 0) {
            try vision_cuda.qkNormRopeDeltaFp8KvWrite(
                st.cuda_ctx,
                st.d_q_full,
                st.d_k,
                st.d_v,
                lw.attn_q_norm,
                lw.attn_k_norm,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                @intCast(pos_start),
                pos_dev,
                self.active_rope_delta,
                M,
                n_head,
                n_kv,
                head_dim,
                n_rot,
                self.cfg.rope_freq_base,
                eps,
            );
        } else {
            try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                st.cuda_ctx,
                st.d_q_full,
                st.d_k,
                st.d_v,
                lw.attn_q_norm,
                lw.attn_k_norm,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                M,
                @intCast(pos_start),
                pos_dev,
                n_head,
                n_kv,
                head_dim,
                n_rot,
                self.cfg.rope_freq_base,
                eps,
            ));
        }

        const eff_tier: c_int = @intCast(if (pos_dev != null)
            attn_tier
        else
            types.attnTier(self.cfg, pos_start + @as(usize, @intCast(M))));
        if (lw.qsa.present) {
            const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
            const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
            try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_sparse_tier(
                st.cuda_ctx,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                eff_top_blocks,
                st.d_attn_out,
                st.d_attn_scratch,
                M,
                @intCast(pos_start),
                pos_dev,
                n_head,
                n_kv,
                head_dim,
                attn_scale,
                block_topk,
                comp_ratio,
                eff_tier,
            ));
        } else {
            try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_tier(
                st.cuda_ctx,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                st.d_attn_out,
                if (need_q8) st.d_x_q8_1 else null,
                st.d_attn_scratch,
                M,
                @intCast(pos_start),
                pos_dev,
                n_head,
                n_kv,
                head_dim,
                attn_scale,
                eff_tier,
            ));
        }

        if (prof_trunk) ops.profMark(self, st, &self.prof_us_attn_core, &tp_a);

        try ops.linearDecode(st, lw.attn_output, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, M, 0);
        if (prof_trunk) ops.profMark(self, st, &self.prof_us_attn_proj, &tp_a);
    }
}

/// Read-Only Full/QSA Global Context Attention for Round-2 Sparse Global Review (M = 1).
/// Computes ONLY Q (+ optional QSA Indexer Q & Top-K block re-selection over Pass-1 compressed K)
/// and attends over Pass-1's complete global KV cache [0..pos_star] inclusive WITHOUT mutating
/// `main_kv`, `qsa_k_comp`, or `qsa_ring`!
pub fn runFullAttentionReadOnly(
    self: *const types.Engine,
    st: *types.GpuStage,
    slot_idx: usize,
    lw: types.LayerWeights,
    x_in_f32: [*]const f32,
    kv_pool_ptr: [*]u8,
    kv_layer_idx: i32,
    kv_n_layers: i32,
    page_table_dev: [*]const i32,
    qsa_k_comp_ptr: ?*anyopaque,
    pos_star: usize,
    pos_dev: ?[*]const i32,
    force_sparse: bool,
    prompt_bias: ?[*]const f32,
    prompt_len: usize,
    prompt_len_dev: ?[*]const i32,
) !void {
    const n_head: i32 = @intCast(self.local_cfg.head_count);
    const n_kv: i32 = @intCast(self.local_cfg.head_count_kv);
    const head_dim: i32 = @intCast(self.cfg.key_length);
    const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
    const eps = self.cfg.rms_eps;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const pos_i32: i32 = if (pos_dev != null) 0 else @intCast(pos_star);
    const pos_rope_i32: i32 = if (pos_dev != null) self.active_rope_delta else @as(i32, @intCast(pos_star)) + self.active_rope_delta;
    _ = slot_idx;

    const comp_ratio: i32 = if (lw.qsa.present) @intCast(self.cfg.indexer_compress_ratio) else 4;
    const block_topk: i32 = if (lw.qsa.present) @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio) else 1;
    const do_sparse = lw.qsa.present and (if (pos_dev != null) force_sparse else (@divTrunc(pos_i32 + 1, comp_ratio) > block_topk));

    // 1. Fused Q + optional QSA Indexer projection (single multi2 Launch reusing x_in_f32!) + QSA Top-K re-selection
    if (do_sparse) {
        const idx_heads: i32 = @intCast(self.cfg.indexer_n_heads);
        const idx_dim: i32 = @intCast(self.cfg.indexer_head_dim);
        const q_bf16 = lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16;
        const idx_bf16 = lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16;
        const q_fp8 = lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128;
        const idx_fp8 = lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_FP8_B128;
        if (q_bf16 and idx_bf16 and (lw.attn_q.n_cols & 511) == 0) {
            try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                st.cuda_ctx,
                x_in_f32,
                @ptrCast(@alignCast(lw.attn_q.ptr)),
                st.d_q_full,
                lw.attn_q.n_rows,
                @ptrCast(@alignCast(lw.qsa.index_qk_proj.ptr)),
                st.d_qsa_qk_raw,
                lw.qsa.index_qk_proj.n_rows,
                null,
                null,
                0,
                null,
                null,
                0,
                1,
                lw.attn_q.n_cols,
            ));
        } else if (q_fp8 and idx_fp8 and (lw.attn_q.n_cols & 511) == 0) {
            try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
                st.cuda_ctx,
                x_in_f32,
                @ptrCast(lw.attn_q.ptr),
                lw.attn_q.scales_ptr.?,
                st.d_q_full,
                lw.attn_q.n_rows,
                @ptrCast(lw.qsa.index_qk_proj.ptr),
                lw.qsa.index_qk_proj.scales_ptr.?,
                st.d_qsa_qk_raw,
                lw.qsa.index_qk_proj.n_rows,
                null,
                null,
                null,
                0,
                1,
                lw.attn_q.n_cols,
            ));
        } else {
            try ops.linearDecode(st, lw.attn_q, null, x_in_f32, st.d_q_full, 1, 0);
            try ops.linearDecode(st, lw.qsa.index_qk_proj, null, x_in_f32, st.d_qsa_qk_raw, 1, 0);
        }
        try cuda.check(cuda.c.orlm_qsa_prep_q_only(
            st.cuda_ctx,
            st.d_qsa_qk_raw,
            lw.qsa.q_layernorm,
            st.d_qsa_q_f16,
            1,
            pos_i32,
            pos_dev,
            idx_heads,
            idx_dim,
            n_rot,
            self.cfg.rope_freq_base,
            eps,
        ));
        try cuda.check(cuda.c.orlm_qsa_select_topk(
            st.cuda_ctx,
            st.d_qsa_q_f16,
            qsa_k_comp_ptr.?,
            st.d_qsa_top_blocks,
            @ptrCast(@alignCast(st.d_gdn_ws)),
            1,
            pos_i32,
            pos_dev,
            idx_heads,
            idx_dim,
            comp_ratio,
            block_topk,
        ));
    } else {
        try ops.linearDecode(st, lw.attn_q, null, x_in_f32, st.d_q_full, 1, 0);
    }

    // 2. Q-norm/RoPE only (skips K/V projections and ALL KV writes! Preserves M-RoPE delta!)
    try cuda.check(cuda.c.orlm_q_norm_rope_only(
        st.cuda_ctx,
        st.d_q_full,
        lw.attn_q_norm,
        st.d_q_rot,
        st.d_gate,
        1,
        pos_rope_i32,
        pos_dev,
        n_head,
        head_dim,
        n_rot,
        self.cfg.rope_freq_base,
        eps,
    ));

    // 3. Read-Only Global Paged Attention over Pass-1 KV [0..pos_star] inclusive
    if (prompt_bias != null and (!lw.qsa.present or !do_sparse)) {
        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_pbias(
            st.cuda_ctx,
            st.d_q_rot,
            st.d_gate,
            kv_pool_ptr,
            kv_layer_idx,
            kv_n_layers,
            page_table_dev,
            st.d_attn_out,
            st.d_attn_scratch,
            pos_i32,
            pos_dev,
            n_head,
            n_kv,
            head_dim,
            attn_scale,
            prompt_bias,
            @intCast(prompt_len),
            prompt_len_dev,
        ));
    } else if (lw.qsa.present) {
        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_sparse(
            st.cuda_ctx,
            st.d_q_rot,
            st.d_gate,
            kv_pool_ptr,
            kv_layer_idx,
            kv_n_layers,
            page_table_dev,
            st.d_qsa_top_blocks,
            st.d_attn_out,
            st.d_attn_scratch,
            1,
            pos_i32,
            pos_dev,
            n_head,
            n_kv,
            head_dim,
            attn_scale,
            block_topk,
            comp_ratio,
            @intFromBool(do_sparse),
        ));
    } else {
        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode(
            st.cuda_ctx,
            st.d_q_rot,
            st.d_gate,
            kv_pool_ptr,
            kv_layer_idx,
            kv_n_layers,
            page_table_dev,
            st.d_attn_out,
            null,
            st.d_attn_scratch,
            1,
            pos_i32,
            pos_dev,
            n_head,
            n_kv,
            head_dim,
            attn_scale,
        ));
    }

    // 4. Output projection -> st.d_delta
    try ops.linearDecode(st, lw.attn_output, null, st.d_attn_out, st.d_delta, 1, 0);
}
