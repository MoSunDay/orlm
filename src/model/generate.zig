const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const salt_cache = @import("../cache/salt/root.zig");
const sampler = @import("../sampling/sampler.zig");
const adaptive_mtp = @import("../sampling/adaptive_mtp.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const trunk = @import("trunk.zig");
const mtp = @import("mtp.zig");

fn usToMsPerStep(us: i64, d: f64) f64 {
    return @as(f64, @floatFromInt(us)) / (1000.0 * d);
}

pub fn generate(
    self: *types.Engine,
    prompt_tokens: []const i32,
    salt_opt: ?[]const u8,
    sp: sampler.SamplingParams,
    stop_ids: []const i32,
    on_token_ctx: ?*anyopaque,
    on_token_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool,
    out_tokens: *std.ArrayList(i32),
) !types.GenerateStats {
    var stats = types.GenerateStats{ .prompt_tokens = prompt_tokens.len };
    if (prompt_tokens.len == 0) return stats;

    const last_st = &self.stages[self.stages.len - 1];
    cuda.bindThread(self.stages[0].cuda_ctx);

    const ev_before = self.salt_mgr.store.stats.total_evictions;
    const rs_before = self.salt_mgr.store.stats.total_restores;
    const drs_before = self.salt_mgr.store.stats.total_disk_restores;
    const t_ctx0 = std.time.microTimestamp();

    const ctx = try salt_cache.acquireForRequest(&self.salt_mgr, salt_opt, prompt_tokens);
    defer salt_cache.finishRequest(&self.salt_mgr, ctx);

    const t_ctx1 = std.time.microTimestamp();
    stats.evict_restore_ms = @as(f64, @floatFromInt(t_ctx1 - t_ctx0)) / 1000.0;
    stats.salt_evicted_other = (self.salt_mgr.store.stats.total_evictions > ev_before);
    stats.salt_restored_from_disk = (self.salt_mgr.store.stats.total_disk_restores > drs_before);
    stats.salt_restored_from_host = (self.salt_mgr.store.stats.total_restores > rs_before) and !stats.salt_restored_from_disk;

    const cached_n = try salt_cache.matchPrefixOrReset(&self.salt_mgr, ctx, prompt_tokens);
    stats.cached_tokens = cached_n;
    const new_prompt = prompt_tokens[cached_n..];
    stats.prefill_tokens = new_prompt.len;

    const max_kv_tokens = types.maxContextTokens(self);
    if (prompt_tokens.len + types.MAX_VERIFY_M + 1 > max_kv_tokens) {
        return error.ContextLengthExceeded;
    }
    const eff_max_tokens: usize = @min(sp.max_tokens, max_kv_tokens - prompt_tokens.len - types.MAX_VERIFY_M);

    const init_pages_tokens = @min(max_kv_tokens, prompt_tokens.len + types.MAX_VERIFY_M + 16);
    try salt_cache.ensurePagesForTokens(&self.salt_mgr, ctx, init_pages_tokens);
    try ops.uploadPageTable(self, ctx);

    const last_slot = &last_st.rs_slot;
    const hc_dim: usize = gguf.hcDim(self.cfg);
    const row_bytes = hc_dim * @sizeOf(f32);
    var smpl = sampler.init(sp.seed);

    // Find last <|im_end|> (248046) boundary near end of prompt for Hybrid multi-turn checkpointing!
    var ckpt_target_pos: usize = 0;
    if (salt_opt != null and prompt_tokens.len >= 64) {
        const search_start = if (prompt_tokens.len > 24) prompt_tokens.len - 24 else 0;
        var p_idx = prompt_tokens.len - 1;
        while (p_idx > search_start) {
            p_idx -= 1;
            if (prompt_tokens[p_idx] == 248046) {
                const cand = p_idx + 1;
                if (cand > cached_n and cand < prompt_tokens.len) {
                    ckpt_target_pos = cand;
                }
                break;
            }
        }
    }

    // =====================================================================
    // Prefill with Canonical SGLang/Qwen4 1-Token-Delayed MTP Alignment!
    // Invariant after every chunk ending at P = pos_start + chunk_len:
    //   - Trunk has committed tokens T[0 .. P-1]
    //   - MTP has committed pairs (e(T[t+1]), H_t) at EXACT canonical pos t in [0 .. P-2]
    //   - recurrent_slot.hNextnPtr(last_slot) holds H_{P-1}
    // =====================================================================
    const t_pre0 = std.time.microTimestamp();
    var off: usize = 0;
    while (off < new_prompt.len) {
        const pos_start = cached_n + off;
        var chunk_len: usize = @min(types.MAX_PREFILL_CHUNK, new_prompt.len - off);
        if (ckpt_target_pos > pos_start and pos_start + chunk_len > ckpt_target_pos) {
            chunk_len = ckpt_target_pos - pos_start;
        }
        const is_last_chunk = (off + chunk_len == new_prompt.len);
        const chunk_toks = new_prompt[off .. off + chunk_len];

        try trunk.forwardTrunk(
            self,
            ctx,
            chunk_toks,
            pos_start,
            if (is_last_chunk) 1 else 0,
            self.use_mtp,
            0,
            0,
            0,
        );

        // Maintain ctx.tokens.len == pos_start + chunk_len so subsequent chunks' PLE lookup sees exact history!
        try ctx.tokens.appendSlice(chunk_toks);

        if (self.use_mtp) {
            if (pos_start == 0) {
                if (chunk_len > 1) {
                    // Pairs (e(T[1..chunk_len]), H[0..chunk_len-1]) at canonical pos 0..chunk_len-2!
                    try mtp.forwardMtp(
                        self,
                        chunk_toks[1..chunk_len],
                        null,
                        last_st.d_h_nextn_batch,
                        0,
                        null,
                        false,
                        null,
                        false,
                        false,
                        null,
                        true,
                    );
                }
            } else {
                // Pairs (e(T[pos_start..pos_start+chunk_len]), [H[pos_start-1], H[pos_start..pos_start+chunk_len-1]]) at pos_start-1 .. pos_start+chunk_len-2!
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_h), @ptrCast(recurrent_slot.hNextnPtr(last_slot)), row_bytes);
                if (chunk_len > 1) {
                    try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_h + hc_dim), @ptrCast(last_st.d_h_nextn_batch), (chunk_len - 1) * row_bytes);
                }
                try mtp.forwardMtp(
                    self,
                    chunk_toks,
                    null,
                    last_st.d_mtp_h,
                    pos_start - 1,
                    null,
                    false,
                    null,
                    false,
                    false,
                    null,
                    true,
                );
            }
            try cuda.d2d(last_st.cuda_ctx, @ptrCast(recurrent_slot.hNextnPtr(last_slot)), @ptrCast(last_st.d_h_nextn_batch + (chunk_len - 1) * hc_dim), row_bytes);
        }

        off += chunk_len;
        if (ckpt_target_pos > 0 and cached_n + off == ckpt_target_pos) {
            try salt_cache.saveRecurrentCheckpoint(&self.salt_mgr, ctx, ckpt_target_pos);
        }
    }

    var cur_tok = try ops.sampleFromDevLogits(self, &smpl, sp, 0);
    try cuda.sync(last_st.cuda_ctx);
    const t_pre1 = std.time.microTimestamp();
    stats.prefill_ms = @as(f64, @floatFromInt(t_pre1 - t_pre0)) / 1000.0;

    if (eff_max_tokens == 0) return stats;
    try out_tokens.append(cur_tok);
    stats.generated_tokens = 1;
    if (on_token_fn) |cb| {
        if (!cb(on_token_ctx, cur_tok)) return stats;
    }
    if (types.isStopToken(cur_tok, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
        return stats;
    }

    // =====================================================================
    // Decode Loop (Canonical SGLang/Qwen4 MTP Speculative Decoding!)
    // =====================================================================
    // Reset profile counters for decode loop
    self.prof_steps = 0;
    self.prof_us_embed = 0;
    self.prof_us_ple_cpu = 0;
    self.prof_us_ple_gpu = 0;
    self.prof_us_hc = 0;
    self.prof_us_gdn_proj = 0;
    self.prof_us_gdn_core = 0;
    self.prof_us_attn_proj = 0;
    self.prof_us_attn_core = 0;
    self.prof_us_moe_router = 0;
    self.prof_us_moe_fp8 = 0;
    self.prof_us_moe_shared = 0;
    self.prof_us_p2p = 0;
    self.prof_us_lm_head = 0;
    self.prof_us_mtp_draft = 0;
    self.prof_us_mtp_extend = 0;
    self.prof_us_commit = 0;
    self.prof_us_argmax = 0;

    const t_dec0 = std.time.microTimestamp();
    var cur_pos: usize = prompt_tokens.len;
    const do_mtp = self.use_mtp;
    const is_greedy = (sp.temperature <= 0.0 or sp.top_k == 1);
    var pending_replay_n: i32 = 0;
    var gdn_pend_phase: usize = 0;

    // When true, MTP has ALREADY committed pos = cur_pos - 1 with (e(cur_tok), H[cur_pos-1]),
    // AND prefetched_draft0 / last_st.d_mtp_h_draft hold draft token 0 & MTP hidden state!
    var have_prefetched_draft0: bool = false;
    var prefetched_draft0: i32 = 0;
    const mtp_qsa_idx: usize = last_st.qsa_count;
    var mtp_ctrl = adaptive_mtp.init(self.adaptive_mtp_enabled, self.mtp_draft_n, self.cfg.is_qwen4);

    while (stats.generated_tokens < eff_max_tokens) {
        const rem = eff_max_tokens - stats.generated_tokens;

        const need_pos = cur_pos + types.MAX_VERIFY_M + 1;
        if (need_pos > ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
            const prev_pages = ctx.main_pages.items.len;
            const grow_to = @min(max_kv_tokens, need_pos + 64);
            try salt_cache.ensurePagesForTokens(&self.salt_mgr, ctx, grow_to);
            try ops.uploadPageTableFrom(self, ctx, prev_pages);
        }

        if (do_mtp and rem >= 2) {
            const n_draft: usize = adaptive_mtp.nextDraft(&mtp_ctrl, rem - 1);
            var verify_toks: [types.MAX_VERIFY_M]i32 = undefined;
            verify_toks[0] = cur_tok;
            const use_gpu_draft = (self.mtp_token_embd != null);
            const dummy_one = [_]i32{0};

            // Draft step d = 0 (at canonical pos = cur_pos - 1, permanent because cur_tok is committed!)
            if (have_prefetched_draft0) {
                if (!use_gpu_draft) verify_toks[1] = prefetched_draft0;
                have_prefetched_draft0 = false;
            } else {
                const tok0 = [_]i32{cur_tok};
                try mtp.forwardMtp(
                    self,
                    &tok0,
                    null,
                    recurrent_slot.hNextnPtr(last_slot),
                    cur_pos - 1,
                    null,
                    false,
                    last_st.d_mtp_h_draft,
                    true,
                    true,
                    if (use_gpu_draft) last_st.d_mtp_draft_ids else null,
                    true,
                );
                if (!use_gpu_draft) {
                    verify_toks[1] = try ops.argmaxLastStage(self, 0);
                }
            }

            // Autoregressive draft steps d = 1 .. n_draft - 1 at speculative positions cur_pos .. cur_pos + n_draft - 2
            var tp_md: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
            if (n_draft > 1) {
                const can_mtp_draft_graph = self.use_cuda_graph and
                    !self.prof_enabled and
                    use_gpu_draft and
                    (cur_pos + n_draft <= types.MAX_GRAPH_POS);
                if (can_mtp_draft_graph) {
                    cuda.bindThread(last_st.cuda_ctx);
                    last_st.h_step_params[2] = @intCast(cur_pos - 1);
                    try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 2), @ptrCast(last_st.h_step_params + 2), @sizeOf(i32));
                    const mtp_is_sparse = gguf.hasQsa(self.cfg) and
                        ((cur_pos + n_draft - 1) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                    const gslot = &last_st.mtp_draft_graphs[n_draft][@intFromBool(mtp_is_sparse)];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(last_st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        if (gguf.hasQsa(self.cfg)) {
                            try cuda.d2d(
                                last_st.cuda_ctx,
                                @ptrCast(recurrent_slot.qsaRingBakPtr(last_slot, mtp_qsa_idx)),
                                @ptrCast(recurrent_slot.qsaRingPtr(last_slot, mtp_qsa_idx)),
                                last_slot.qsa_ring_layer_bytes,
                            );
                        }
                        for (1..n_draft) |d| {
                            try mtp.forwardMtp(
                                self,
                                &dummy_one,
                                last_st.d_mtp_draft_ids + (d - 1),
                                last_st.d_mtp_h_draft,
                                d,
                                last_st.d_step_params + 2,
                                mtp_is_sparse,
                                last_st.d_mtp_h_draft,
                                true,
                                true,
                                last_st.d_mtp_draft_ids + d,
                                true,
                            );
                        }
                        if (gguf.hasQsa(self.cfg)) {
                            try cuda.d2d(
                                last_st.cuda_ctx,
                                @ptrCast(recurrent_slot.qsaRingPtr(last_slot, mtp_qsa_idx)),
                                @ptrCast(recurrent_slot.qsaRingBakPtr(last_slot, mtp_qsa_idx)),
                                last_slot.qsa_ring_layer_bytes,
                            );
                        }
                        ended = true;
                        try cuda.graphEnd(last_st.cuda_ctx, g);
                        gslot.* = g;
                    }
                    try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
                } else {
                    if (gguf.hasQsa(self.cfg)) {
                        try cuda.d2d(
                            last_st.cuda_ctx,
                            @ptrCast(recurrent_slot.qsaRingBakPtr(last_slot, mtp_qsa_idx)),
                            @ptrCast(recurrent_slot.qsaRingPtr(last_slot, mtp_qsa_idx)),
                            last_slot.qsa_ring_layer_bytes,
                        );
                    }
                    for (1..n_draft) |d| {
                        if (use_gpu_draft) {
                            try mtp.forwardMtp(
                                self,
                                &dummy_one,
                                last_st.d_mtp_draft_ids + (d - 1),
                                last_st.d_mtp_h_draft,
                                cur_pos - 1 + d,
                                null,
                                false,
                                last_st.d_mtp_h_draft,
                                true,
                                true,
                                last_st.d_mtp_draft_ids + d,
                                true,
                            );
                        } else {
                            const tok_arr = [_]i32{verify_toks[d]};
                            try mtp.forwardMtp(
                                self,
                                &tok_arr,
                                null,
                                last_st.d_mtp_h_draft,
                                cur_pos - 1 + d,
                                null,
                                false,
                                last_st.d_mtp_h_draft,
                                true,
                                true,
                                null,
                                true,
                            );
                            verify_toks[1 + d] = try ops.argmaxLastStage(self, 0);
                        }
                    }
                    if (gguf.hasQsa(self.cfg)) {
                        try cuda.d2d(
                            last_st.cuda_ctx,
                            @ptrCast(recurrent_slot.qsaRingPtr(last_slot, mtp_qsa_idx)),
                            @ptrCast(recurrent_slot.qsaRingBakPtr(last_slot, mtp_qsa_idx)),
                            last_slot.qsa_ring_layer_bytes,
                        );
                    }
                }
            }
            if (use_gpu_draft) {
                cuda.bindThread(last_st.cuda_ctx);
                try cuda.d2h(last_st.cuda_ctx, @ptrCast(&verify_toks[1]), @ptrCast(last_st.d_mtp_draft_ids), n_draft * @sizeOf(i32));
            }
            ops.profMark(self, last_st, &self.prof_us_mtp_draft, &tp_md);
            self.prof_steps += 1;
            stats.draft_total += n_draft;

            // Target Trunk Verify (M = 1 + n_draft tokens at cur_pos .. cur_pos + n_draft)
            const m_ver = 1 + n_draft;
            try trunk.forwardTrunk(self, ctx, verify_toks[0..m_ver], cur_pos, m_ver, true, pending_replay_n, 1, gdn_pend_phase);
            // Step 1 read from gdn_pend_phase; Step 2 wrote new pending tokens into (1 - gdn_pend_phase)!
            gdn_pend_phase ^= 1;

            var n_acc_draft: usize = 0;
            var bonus_tok: i32 = 0;

            if (is_greedy) {
                cuda.bindThread(last_st.cuda_ctx);
                try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits, last_st.d_argmax_out, @intCast(m_ver), @intCast(self.cfg.vocab_size)));
                var target_preds: [types.MAX_VERIFY_M]i32 = undefined;
                try cuda.d2h(last_st.cuda_ctx, @ptrCast(&target_preds), @ptrCast(last_st.d_argmax_out), m_ver * @sizeOf(i32));
                while (n_acc_draft < n_draft) : (n_acc_draft += 1) {
                    if (target_preds[n_acc_draft] != verify_toks[1 + n_acc_draft]) break;
                }
                bonus_tok = target_preds[n_acc_draft];
            } else {
                const vocab = self.cfg.vocab_size;
                var rejected = false;
                for (0..n_draft) |k| {
                    try cuda.d2h(last_st.cuda_ctx, @ptrCast(self.h_logits.ptr), @ptrCast(last_st.d_logits + k * vocab), vocab * @sizeOf(f32));
                    const res = try sampler.verifyDraftOrResample(&smpl, self.allocator, self.h_logits, verify_toks[1 + k], sp);
                    if (res.accepted) {
                        n_acc_draft += 1;
                    } else {
                        bonus_tok = res.token;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus_tok = try ops.sampleFromDevLogits(self, &smpl, sp, n_draft);
                }
            }
            stats.draft_accepted += n_acc_draft;
            adaptive_mtp.observe(&mtp_ctrl, n_draft, n_acc_draft);

            // Emit accepted drafts & bonus token FIRST to find exact stop cutoff
            // so we never commit tokens past a stop token into trunk/MTP caches!
            var stopped = false;
            var commit_acc: usize = 0;
            for (0..n_acc_draft) |a| {
                const t_id = verify_toks[1 + a];
                try out_tokens.append(t_id);
                stats.generated_tokens += 1;
                if (on_token_fn) |cb| {
                    if (!cb(on_token_ctx, t_id)) {
                        stopped = true;
                        commit_acc = a;
                        break;
                    }
                }
                if (types.isStopToken(t_id, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
                    stopped = true;
                    commit_acc = a;
                    break;
                }
                commit_acc = a + 1;
            }
            if (!stopped) {
                commit_acc = n_acc_draft;
                try out_tokens.append(bonus_tok);
                stats.generated_tokens += 1;
                if (on_token_fn) |cb| {
                    if (!cb(on_token_ctx, bonus_tok)) stopped = true;
                }
                if (types.isStopToken(bonus_tok, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
                    stopped = true;
                }
            }

            const n_committed = 1 + commit_acc;

            // Commit GDN conv, PLE conv, and trunk QSA rings across all stages!
            var tp_cm: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
            try mtp.commitSpeculativeStatesAll(self, cur_pos, @intCast(n_committed));
            pending_replay_n = @intCast(n_committed);
            try ctx.tokens.appendSlice(verify_toks[0..n_committed]);

            // Save H[cur_pos + commit_acc] into recurrent_slot.hNextnPtr(last_slot)
            try cuda.d2d(last_st.cuda_ctx, @ptrCast(recurrent_slot.hNextnPtr(last_slot)), @ptrCast(last_st.d_h_nextn_batch + commit_acc * hc_dim), row_bytes);
            ops.profMark(self, last_st, &self.prof_us_commit, &tp_cm);

            // Fused MTP Draft-Extend:
            // If continuing with MTP next step, fuse catchup [cur_pos .. cur_pos+commit_acc-1] + next d=0 [cur_pos+commit_acc] in ONE batched pass!
            const next_rem = eff_max_tokens - stats.generated_tokens;
            if (!stopped and next_rem >= 2) {
                var ext_toks: [types.MAX_VERIFY_M]i32 = undefined;
                for (0..commit_acc) |a| ext_toks[a] = verify_toks[1 + a];
                ext_toks[commit_acc] = bonus_tok;
                const can_mtp_ext_graph = self.use_cuda_graph and
                    !self.prof_enabled and
                    use_gpu_draft and
                    (cur_pos + n_committed <= types.MAX_GRAPH_POS);
                if (can_mtp_ext_graph) {
                    cuda.bindThread(last_st.cuda_ctx);
                    for (0..n_committed) |k| last_st.h_step_params[4 + k] = ext_toks[k];
                    try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_tok_ids), @ptrCast(last_st.h_step_params + 4), n_committed * @sizeOf(i32));
                    last_st.h_step_params[3] = @intCast(cur_pos);
                    try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 3), @ptrCast(last_st.h_step_params + 3), @sizeOf(i32));
                    const ext_is_sparse = gguf.hasQsa(self.cfg) and
                        ((cur_pos + n_committed) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                    const gslot = &last_st.mtp_extend_graphs[n_committed][@intFromBool(ext_is_sparse)];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(last_st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        try mtp.forwardMtp(
                            self,
                            ext_toks[0..n_committed],
                            last_st.d_tok_ids,
                            last_st.d_h_nextn_batch,
                            0,
                            last_st.d_step_params + 3,
                            ext_is_sparse,
                            last_st.d_mtp_h_draft,
                            true,
                            true,
                            last_st.d_mtp_draft_ids,
                            true,
                        );
                        ended = true;
                        try cuda.graphEnd(last_st.cuda_ctx, g);
                        gslot.* = g;
                    }
                    try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
                } else {
                    try mtp.forwardMtp(
                        self,
                        ext_toks[0..n_committed],
                        null,
                        last_st.d_h_nextn_batch,
                        cur_pos,
                        null,
                        false,
                        last_st.d_mtp_h_draft,
                        true,
                        true,
                        if (use_gpu_draft) last_st.d_mtp_draft_ids else null,
                        true,
                    );
                    if (!use_gpu_draft) {
                        prefetched_draft0 = try ops.argmaxLastStage(self, 0);
                    }
                }
                have_prefetched_draft0 = true;
            } else if (commit_acc > 0) {
                // Stopping or final 1-token step: commit exactly [cur_pos .. cur_pos+commit_acc-1] to preserve 0..P-2 invariant!
                try mtp.forwardMtp(
                    self,
                    verify_toks[1 .. 1 + commit_acc],
                    null,
                    last_st.d_h_nextn_batch,
                    cur_pos,
                    null,
                    false,
                    null,
                    false,
                    false,
                    null,
                    true,
                );
            }
            ops.profMark(self, last_st, &self.prof_us_mtp_extend, &tp_cm);

            cur_pos += n_committed;
            cur_tok = bonus_tok;
            if (stopped) break;
        } else {
            self.prof_steps += 1;
            const tok_arr = [_]i32{cur_tok};
            try trunk.forwardTrunk(self, ctx, &tok_arr, cur_pos, 1, self.use_mtp, pending_replay_n, 0, gdn_pend_phase);
            pending_replay_n = 0;

            if (self.use_mtp) {
                if (!have_prefetched_draft0) {
                    try mtp.forwardMtp(self, &tok_arr, null, recurrent_slot.hNextnPtr(last_slot), cur_pos - 1, null, false, null, false, false, null, true);
                }
                have_prefetched_draft0 = false;
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(recurrent_slot.hNextnPtr(last_slot)), @ptrCast(last_st.d_h_nextn_batch), row_bytes);
            }

            try ctx.tokens.append(cur_tok);
            cur_pos += 1;

            const next_tok = try ops.sampleFromDevLogits(self, &smpl, sp, 0);
            try out_tokens.append(next_tok);
            stats.generated_tokens += 1;
            cur_tok = next_tok;

            if (on_token_fn) |cb| {
                if (!cb(on_token_ctx, next_tok)) break;
            }
            if (types.isStopToken(next_tok, stop_ids)) break;
        }
    }

    if (pending_replay_n > 0) {
        try mtp.flushGdnPendingAll(self, pending_replay_n, gdn_pend_phase);
        pending_replay_n = 0;
    }
    for (self.stages) |*st| try cuda.sync(st.cuda_ctx);
    const t_dec1 = std.time.microTimestamp();
    stats.decode_ms = @as(f64, @floatFromInt(t_dec1 - t_dec0)) / 1000.0;
    if (do_mtp) {
        stats.last_mtp_draft = mtp_ctrl.cur_draft;
        stats.avg_mtp_draft = adaptive_mtp.avgDraftLen(&mtp_ctrl);
    }

    if (self.prof_enabled and self.prof_steps > 0) {
        const ns: f64 = @floatFromInt(self.prof_steps);
        std.debug.print(
            \\
            \\=== DECODE PROFILE (avg ms / step over {d} steps, total {d:.2} ms/step) ===
            \\  embed:      {d:6.2} ms
            \\  ple_cpu:    {d:6.2} ms   ple_gpu:    {d:6.2} ms
            \\  hc (40x2+1):{d:6.2} ms
            \\  gdn_proj:   {d:6.2} ms   gdn_core:   {d:6.2} ms
            \\  attn+qsa:   {d:6.2} ms
            \\  moe_router: {d:6.2} ms   moe_fp8:    {d:6.2} ms   moe_shared: {d:6.2} ms
            \\  p2p_copy:   {d:6.2} ms
            \\  lm_head:    {d:6.2} ms
            \\  mtp_draft:  {d:6.2} ms   mtp_extend: {d:6.2} ms   commit:     {d:6.2} ms
            \\
        , .{
            self.prof_steps,
            stats.decode_ms / ns,
            usToMsPerStep(self.prof_us_embed, ns),
            usToMsPerStep(self.prof_us_ple_cpu, ns),
            usToMsPerStep(self.prof_us_ple_gpu, ns),
            usToMsPerStep(self.prof_us_hc, ns),
            usToMsPerStep(self.prof_us_gdn_proj, ns),
            usToMsPerStep(self.prof_us_gdn_core, ns),
            usToMsPerStep(self.prof_us_attn_core, ns),
            usToMsPerStep(self.prof_us_moe_router, ns),
            usToMsPerStep(self.prof_us_moe_fp8, ns),
            usToMsPerStep(self.prof_us_moe_shared, ns),
            usToMsPerStep(self.prof_us_p2p, ns),
            usToMsPerStep(self.prof_us_lm_head, ns),
            usToMsPerStep(self.prof_us_mtp_draft, ns),
            usToMsPerStep(self.prof_us_mtp_extend, ns),
            usToMsPerStep(self.prof_us_commit, ns),
        });
    }

    return stats;
}
