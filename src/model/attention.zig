const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");

/// Run Full Attention (dense OR QSA sparse!) for a trunk layer OR MTP layer!
pub fn runFullAttention(
    self: *const types.Engine,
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
    M: i32,
    pos_start: usize,
    pos_dev: ?[*]const i32,
    force_sparse: bool,
    is_prefill: bool,
    need_q8: bool,
    save_pending: i32,
    update_qsa_ring: bool,
) !void {
    const n_head: i32 = @intCast(self.cfg.head_count);
    const n_kv: i32 = @intCast(self.cfg.head_count_kv);
    const head_dim: i32 = @intCast(self.cfg.key_length);
    const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
    const eps = self.cfg.rms_eps;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const slot = &st.rs_slot;

    // Fused decode Q+K+V(+QSA index_qk) in ONE multi-output GEMV launch (BF16 or FP8)!
    const fused_qkv_bf16 = (!is_prefill and
        lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16 and
        lw.attn_k.qtype == cuda.c.ORLM_TYPE_BF16 and
        lw.attn_v.qtype == cuda.c.ORLM_TYPE_BF16 and
        (!lw.qsa.present or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16) and
        (lw.attn_q.n_cols & 511) == 0);
    const fused_qkv_fp8 = (!is_prefill and
        lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
        lw.attn_k.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
        lw.attn_v.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
        (lw.attn_q.n_cols & 511) == 0);
    if (fused_qkv_bf16) {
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
            if (lw.qsa.present) @ptrCast(@alignCast(lw.qsa.index_qk_proj.ptr)) else null,
            if (lw.qsa.present) st.d_qsa_qk_raw else null,
            if (lw.qsa.present) lw.qsa.index_qk_proj.n_rows else 0,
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
    }

    // 1. Optional QSA Indexer prep & compressed-K update
    if (lw.qsa.present) {
        const idx_heads: i32 = @intCast(self.cfg.indexer_n_heads);
        const idx_dim: i32 = @intCast(self.cfg.indexer_head_dim);
        const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
        const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);

        if (is_prefill) {
            try ops.linearPrefillSync(st, lw.qsa.index_qk_proj, x_in_f16, st.d_qsa_qk_raw, M, 0);
        } else if (!fused_qkv_bf16) {
            try ops.linearDecode(st, lw.qsa.index_qk_proj, null, x_in_f32, st.d_qsa_qk_raw, M, 0);
        }

        if (save_pending != 0) {
            try cuda.d2d(st.cuda_ctx, @ptrCast(recurrent_slot.qsaRingBakPtr(slot, lw.qsa.qsa_idx)), @ptrCast(recurrent_slot.qsaRingPtrSlot(slot, slot_idx, lw.qsa.qsa_idx)), slot.qsa_ring_layer_bytes);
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
            force_sparse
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
        }
    }

    // 2. Q, K, V projections + QK-Norm + RoPE + FP8 Paged KV write + Attention + O proj
    if (is_prefill) {
        try ops.prefetchDequant(st, lw.attn_q, 0);
        try ops.prefetchDequant(st, lw.attn_k, 1);
        try ops.gemmPrefetched(st, lw.attn_q, 0, x_in_f16, st.d_q_full, M, 0);
        try ops.prefetchDequant(st, lw.attn_v, 0);
        try ops.gemmPrefetched(st, lw.attn_k, 1, x_in_f16, st.d_k, M, 0);
        try ops.prefetchDequant(st, lw.attn_output, 1);
        try ops.gemmPrefetched(st, lw.attn_v, 0, x_in_f16, st.d_v, M, 0);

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
                st.d_qsa_top_blocks,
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
        if (!fused_qkv_bf16 and !fused_qkv_fp8) {
            try ops.linearDecode(st, lw.attn_q, x_in_q8, x_in_f32, st.d_q_full, M, 0);
            try ops.linearDecode(st, lw.attn_k, x_in_q8, x_in_f32, st.d_k, M, 0);
            try ops.linearDecode(st, lw.attn_v, x_in_q8, x_in_f32, st.d_v, M, 0);
        }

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

        if (lw.qsa.present) {
            const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
            const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
            const do_sparse_i: c_int = @intFromBool(if (pos_dev != null)
                force_sparse
            else
                (@divTrunc(@as(i32, @intCast(pos_start)) + M, comp_ratio) > block_topk));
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
                M,
                @intCast(pos_start),
                pos_dev,
                n_head,
                n_kv,
                head_dim,
                attn_scale,
                block_topk,
                comp_ratio,
                do_sparse_i,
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
                if (need_q8) st.d_x_q8_1 else null,
                st.d_attn_scratch,
                M,
                @intCast(pos_start),
                pos_dev,
                n_head,
                n_kv,
                head_dim,
                attn_scale,
            ));
        }

        try ops.linearDecode(st, lw.attn_output, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, M, 0);
    }
}
