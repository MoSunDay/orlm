const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const salt_cache = @import("../cache/salt/root.zig");
const sampler = @import("../sampling/sampler.zig");
const adaptive_mtp = @import("../sampling/adaptive_mtp.zig");
const think_suppressor = @import("../sampling/think_suppressor.zig");
const loop_trigger = @import("../sampling/loop_trigger.zig");
const context_review = @import("../sampling/context_review.zig");
const goal_anchor = @import("../sampling/goal_anchor.zig");
const tokenizer = @import("../text/tokenizer.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const trunk = @import("trunk.zig");
const mtp = @import("mtp.zig");
const global_loop = @import("global_loop.zig");
const context_inject = @import("context_inject.zig");
const batch_forward = @import("batch_forward.zig");
const mtp_step = @import("mtp_step.zig");
const vision_mod = @import("../vision/root.zig");
const dynareason_bank = @import("dynareason_bank.zig");
const dynareason_gen = @import("dynareason_gen.zig");

/// Acquire context, run chunked prefill, and emit token 0 for a Continuous Batching sequence.
pub fn beginSeq(
    self: *types.Engine,
    prompt_tokens: []const i32,
    salt_opt: ?[]const u8,
    prefer_slot0: bool,
    allow_mtp: bool,
    sp: sampler.SamplingParams,
    stop_ids: []const i32,
    tok_opt: ?*const tokenizer.Tokenizer,
    on_token_ctx: ?*anyopaque,
    on_token_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool,
    out_tokens: *std.ArrayList(i32),
) !types.ActiveSeq {
    return beginSeqWithVision(self, prompt_tokens, &.{}, salt_opt, prefer_slot0, allow_mtp, sp, stop_ids, tok_opt, on_token_ctx, on_token_fn, out_tokens);
}

pub fn beginSeqWithVision(
    self: *types.Engine,
    prompt_tokens_in: []const i32,
    images: []const vision_mod.ImageInput,
    salt_opt: ?[]const u8,
    prefer_slot0: bool,
    allow_mtp: bool,
    sp: sampler.SamplingParams,
    stop_ids: []const i32,
    tok_opt: ?*const tokenizer.Tokenizer,
    on_token_ctx: ?*anyopaque,
    on_token_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool,
    out_tokens: *std.ArrayList(i32),
) !types.ActiveSeq {
    var dummy_gen: ?*dynareason_gen.ExpertGeneration = null;
    defer if (dummy_gen) |dg| dynareason_gen.releaseGen(dg);
    return beginSeqWithVisionAndGen(self, prompt_tokens_in, images, salt_opt, prefer_slot0, allow_mtp, sp, stop_ids, tok_opt, on_token_ctx, on_token_fn, out_tokens, &dummy_gen, null);
}

pub fn beginSeqWithVisionAndGen(
    self: *types.Engine,
    prompt_tokens_in: []const i32,
    images: []const vision_mod.ImageInput,
    salt_opt: ?[]const u8,
    prefer_slot0: bool,
    allow_mtp: bool,
    sp: sampler.SamplingParams,
    stop_ids: []const i32,
    tok_opt: ?*const tokenizer.Tokenizer,
    on_token_ctx: ?*anyopaque,
    on_token_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool,
    out_tokens: *std.ArrayList(i32),
    req_gen_ptr: *?*dynareason_gen.ExpertGeneration,
    kb_policy_override: ?dynareason_gen.SessionKbPolicy,
) !types.ActiveSeq {
    if (prompt_tokens_in.len == 0) return error.EmptyPrompt;
    const last_st = &self.stages[self.stages.len - 1];
    cuda.bindThread(self.stages[0].cuda_ctx);

    const max_kv_tokens = types.maxContextTokens(self);
    var prep_vis: ?vision_mod.PreparedVision = null;
    defer if (prep_vis) |*pv| vision_mod.encoder.deinitPreparedVision(pv);

    if (images.len > 0) {
        if (!self.vision.present) return error.VisionNotAvailable;
        const cache_ptr: ?*vision_mod.VisionEmbedCache = if (self.vision_cache != null) &self.vision_cache.? else null;
        prep_vis = try vision_mod.encoder.prepareMultimodalPrompt(
            self.allocator,
            &self.vision,
            self.stages[0].cuda_ctx,
            cache_ptr,
            self.cfg.name,
            prompt_tokens_in,
            images,
            @intCast(max_kv_tokens),
            false,
        );
    }

    const prompt_tokens: []const i32 = if (prep_vis) |*pv| pv.expanded_tokens else prompt_tokens_in;
    const vis_cached_spans: []const salt_cache.CachedVisionSpan = if (prep_vis) |*pv| pv.cached_spans else &.{};
    const mrope_delta: i32 = if (prep_vis) |*pv| pv.mrope_plan.mrope_delta else 0;

    var stats = types.GenerateStats{
        .prompt_tokens = prompt_tokens.len,
        .vision_tokens = if (prep_vis) |*pv| pv.total_vision_tokens else 0,
        .vision_encode_ms = if (prep_vis) |*pv| pv.vision_encode_ms else 0.0,
        .vision_cache_hits = if (prep_vis) |*pv| pv.cache_hits else 0,
        .vision_cache_misses = if (prep_vis) |*pv| pv.cache_misses else 0,
    };
    const ev_before = self.salt_mgr.store.stats.total_evictions;
    const rs_before = self.salt_mgr.store.stats.total_restores;
    const drs_before = self.salt_mgr.store.stats.total_disk_restores;
    const t_ctx0 = std.time.microTimestamp();

    const ctx = try salt_cache.acquireForBatchWithVision(&self.salt_mgr, salt_opt, prompt_tokens, vis_cached_spans, prefer_slot0);
    errdefer salt_cache.finishRequest(&self.salt_mgr, ctx);

    const t_ctx1 = std.time.microTimestamp();
    stats.evict_restore_ms = @as(f64, @floatFromInt(t_ctx1 - t_ctx0)) / 1000.0;
    stats.salt_evicted_other = (self.salt_mgr.store.stats.total_evictions > ev_before);
    stats.salt_restored_from_disk = (self.salt_mgr.store.stats.total_disk_restores > drs_before);
    stats.salt_restored_from_host = (self.salt_mgr.store.stats.total_restores > rs_before) and !stats.salt_restored_from_disk;

    const slot_idx = ctx.rs_slot_idx orelse 0;
    if (self.dynareason) |dr| {
        const eff_policy = kb_policy_override orelse dr.gen_mgr.session_policy;
        if (req_gen_ptr.* == null) req_gen_ptr.* = dynareason_gen.acquireActiveGen(dr.gen_mgr);
        if (ctx.has_pinned_kb and req_gen_ptr.* != null) {
            const cur_g = req_gen_ptr.*.?;
            if (!std.mem.eql(u8, ctx.pinned_kb_sha256[0..], cur_g.kb_sha256[0..])) {
                if (eff_policy == .sticky) {
                    if (dynareason_gen.acquireGenByKbSha(dr.gen_mgr, ctx.pinned_kb_sha256[0..])) |sticky_g| {
                        dynareason_gen.releaseGen(cur_g);
                        req_gen_ptr.* = sticky_g;
                    } else {
                        try salt_cache.resetContext(&self.salt_mgr, ctx);
                    }
                } else {
                    try salt_cache.resetContext(&self.salt_mgr, ctx);
                }
            }
        }
        try dynareason_bank.bindGeneration(dr, req_gen_ptr.*.?);
    }
    const cached_n = try salt_cache.matchPrefixOrResetWithVision(&self.salt_mgr, ctx, prompt_tokens, vis_cached_spans);
    if (self.dynareason != null and req_gen_ptr.* != null) {
        ctx.pinned_kb_sha256 = req_gen_ptr.*.?.kb_sha256;
        ctx.has_pinned_kb = true;
    }
    if (prep_vis != null) {
        try salt_cache.setContextVisionMeta(ctx, vis_cached_spans, mrope_delta);
    } else if (cached_n == 0) {
        try salt_cache.setContextVisionMeta(ctx, &.{}, 0);
    }
    stats.cached_tokens = cached_n;
    const new_prompt = prompt_tokens[cached_n..];
    stats.prefill_tokens = new_prompt.len;

    if (prompt_tokens.len + types.MAX_VERIFY_M + 1 > max_kv_tokens) {
        return error.ContextLengthExceeded;
    }
    const eff_max_tokens: usize = @min(sp.max_tokens, max_kv_tokens - prompt_tokens.len - types.MAX_VERIFY_M);

    const is_multimodal = (prep_vis != null) or (ctx.mrope_delta != 0);
    if (!allow_mtp or slot_idx != 0 or is_multimodal) {
        ctx.mtp_valid = false;
    }
    const do_mtp = self.use_mtp and allow_mtp and !is_multimodal and slot_idx == 0 and ctx.mtp_valid;

    const init_pages_tokens = @min(max_kv_tokens, prompt_tokens.len + types.MAX_VERIFY_M + 16);
    try salt_cache.ensurePagesForTokens(&self.salt_mgr, ctx, init_pages_tokens);
    try ops.uploadPageTable(self, ctx);

    var smpl = sampler.init(sp.seed);

    var ckpt_target_pos: usize = 0;
    if (salt_opt != null and prompt_tokens.len >= 16) {
        const search_start = if (prompt_tokens.len > 24) prompt_tokens.len - 24 else 0;
        var p_idx = prompt_tokens.len - 1;
        while (p_idx > search_start) {
            p_idx -= 1;
            if (prompt_tokens[p_idx] == 248046) {
                const cand = p_idx + 1;
                if (cand > cached_n and cand < prompt_tokens.len) ckpt_target_pos = cand;
                break;
            }
        }
    }

    const t_pre0 = std.time.microTimestamp();
    var const_embed_slices: ?[][]const u16 = null;
    defer if (const_embed_slices) |s| self.allocator.free(s);
    if (prep_vis) |*pv| {
        const cs = try self.allocator.alloc([]const u16, pv.embeds_f16.len);
        for (pv.embeds_f16, 0..) |sl, k| cs[k] = sl;
        const_embed_slices = cs;
        self.active_vision_prefill = .{
            .spans = pv.spans,
            .embeds_f16 = cs,
            .pos_t = pv.mrope_plan.pos_t,
            .pos_h = pv.mrope_plan.pos_h,
            .pos_w = pv.mrope_plan.pos_w,
            .mrope_section = .{
                @intCast(self.vision.cfg.mrope_section[0]),
                @intCast(self.vision.cfg.mrope_section[1]),
                @intCast(self.vision.cfg.mrope_section[2]),
            },
        };
    }
    defer self.active_vision_prefill = null;

    var off: usize = 0;
    while (off < new_prompt.len) {
        const pos_start = cached_n + off;
        var chunk_len: usize = @min(types.MAX_PREFILL_CHUNK, new_prompt.len - off);
        if (ckpt_target_pos > pos_start and pos_start + chunk_len > ckpt_target_pos) {
            chunk_len = ckpt_target_pos - pos_start;
        }
        const is_last_chunk = (off + chunk_len == new_prompt.len);
        const chunk_toks = new_prompt[off .. off + chunk_len];

        try trunk.forwardTrunk(self, ctx, chunk_toks, pos_start, if (is_last_chunk) 1 else 0, do_mtp, 0, 0, 0);
        try ctx.tokens.appendSlice(chunk_toks);

        if (do_mtp) {
            if (pos_start == 0) {
                if (chunk_len > 1) {
                    try mtp.forwardMtp(self, chunk_toks[1..chunk_len], null, last_st.d_h_nextn_batch, 0, null, false, null, false, false, null, true);
                }
            } else {
                try ops.prepMtpPrefillHAll(self, chunk_len);
                try mtp.forwardMtp(self, chunk_toks, null, last_st.d_mtp_h, pos_start - 1, null, false, null, false, false, null, true);
            }
            try ops.saveHNextnAll(self, chunk_len - 1);
        }

        off += chunk_len;
        if (ckpt_target_pos > 0 and cached_n + off == ckpt_target_pos) {
            try salt_cache.saveRecurrentCheckpoint(&self.salt_mgr, ctx, ckpt_target_pos);
        }
    }

    const ts_cfg = think_suppressor.ThinkConfig{
        .enabled = sp.think_suppress orelse self.think_suppress_default,
        .think_start_id = if (tok_opt) |t| t.think_start_id else 248068,
        .think_end_id = if (tok_opt) |t| t.think_end_id else 248069,
        .max_think_tokens = if (sp.max_thinking_tokens > 0) sp.max_thinking_tokens else self.think_budget_default,
        .early_exit_gap = if (sp.think_early_gap > 0.0) sp.think_early_gap else self.think_early_gap_default,
    };
    var think_state = think_suppressor.init(ts_cfg, prompt_tokens, eff_max_tokens);

    var lt_cfg = self.loop_trigger_default;
    if (sp.loop_probe_dryrun) |dr| {
        lt_cfg.enabled = dr;
        lt_cfg.dry_run = dr;
    }
    if (sp.loop_margin_tau > 0.0) lt_cfg.tau_margin = sp.loop_margin_tau;
    if (sp.loop_entropy_tau > 0.0) lt_cfg.tau_entropy = sp.loop_entropy_tau;
    if (sp.loop_struct_margin_tau > 0.0) lt_cfg.tau_struct_margin = sp.loop_struct_margin_tau;
    if (sp.loop_max_k > 0) lt_cfg.max_k = sp.loop_max_k;
    var loop_trigger_state = loop_trigger.init(lt_cfg);

    const need_first_probe = (think_state.in_think and ts_cfg.enabled) or lt_cfg.enabled;
    var first_res = try ops.sampleWithProbe(self, &smpl, sp, 0, &.{}, ts_cfg.think_end_id, need_first_probe);
    if (lt_cfg.enabled) {
        const dec = loop_trigger.decide(&loop_trigger_state, first_res.probe, first_res.token, think_state.in_think, ts_cfg.think_end_id, tok_opt);
        if (self.global_loop.present and !lt_cfg.dry_run and dec.shouldReview()) {
            try global_loop.runGlobalContextReview(
                self,
                last_st,
                slot_idx,
                prompt_tokens.len - 1,
                prompt_tokens.len,
                last_st.d_global_h20_batch,
                last_st.d_global_h40_batch,
                0,
                dec.k_iters,
            );
            first_res = try ops.sampleWithProbe(self, &smpl, sp, 0, &.{}, ts_cfg.think_end_id, think_state.in_think and ts_cfg.enabled);
        }
    }
    const cur_tok = think_suppressor.decideToken(&think_state, first_res.token, first_res.think_gap, tok_opt);
    try cuda.sync(last_st.cuda_ctx);
    const t_pre1 = std.time.microTimestamp();
    stats.prefill_ms = @as(f64, @floatFromInt(t_pre1 - t_pre0)) / 1000.0;

    var ctx_review_state = context_review.init(self.ctx_review_default);
    if (ctx_review_state.cfg.enabled) {
        if (tok_opt) |tok| {
            ctx_review_state.anchor = goal_anchor.extractFromPromptTokens(tok, self.allocator, prompt_tokens_in, is_multimodal);
        }
    }

    var seq = types.ActiveSeq{
        .ctx = ctx,
        .slot_idx = slot_idx,
        .smpl = smpl,
        .sp = sp,
        .eff_max_tokens = eff_max_tokens,
        .cur_pos = prompt_tokens.len,
        .cur_tok = cur_tok,
        .t_dec0 = std.time.microTimestamp(),
        .mtp_active = do_mtp,
        .mtp_ctrl = adaptive_mtp.init(self.adaptive_mtp_enabled, self.mtp_draft_n, self.cfg.is_qwen4),
        .think_state = think_state,
        .loop_trigger_state = loop_trigger_state,
        .ctx_review_state = ctx_review_state,
        .tok_opt = tok_opt,
        .stats = stats,
        .on_token_ctx = on_token_ctx,
        .on_token_fn = on_token_fn,
        .out_tokens = out_tokens,
        .pinned_gen = req_gen_ptr.*,
    };
    const ns = @min(stop_ids.len, seq.stop_ids.len);
    for (0..ns) |k| seq.stop_ids[k] = stop_ids[k];
    seq.n_stops = ns;

    if (eff_max_tokens == 0) {
        seq.finished = true;
        return seq;
    }
    try out_tokens.append(cur_tok);
    seq.stats.generated_tokens = 1;
    if (on_token_fn) |cb| {
        if (!cb(on_token_ctx, cur_tok)) {
            seq.finished = true;
            return seq;
        }
    }
    if (types.isStopToken(cur_tok, types.stopsSlice(&seq)) or seq.stats.generated_tokens >= eff_max_tokens) {
        seq.finished = true;
    }
    return seq;
}

pub fn flushSeqPending(self: *types.Engine, seq: *types.ActiveSeq) !void {
    if (seq.pending_replay_n > 0) {
        try mtp.flushGdnPendingAll(self, seq.pending_replay_n, seq.gdn_pend_phase);
        seq.pending_replay_n = 0;
    }
    seq.mtp_active = false;
    seq.ctx.mtp_valid = false;
    seq.have_prefetched_draft0 = false;
}

/// Execute ONE iteration for a single active sequence (100% CUDA Graph + Adaptive MTP fast path when mtp_active!).
pub fn stepSingleSeq(self: *types.Engine, seq: *types.ActiveSeq) !void {
    if (seq.finished or seq.stats.generated_tokens >= seq.eff_max_tokens) {
        seq.finished = true;
        return;
    }
    if (self.dynareason) |dr| {
        if (seq.pinned_gen) |pg| try dynareason_bank.bindGeneration(dr, pg);
    }
    const last_st = &self.stages[self.stages.len - 1];
    const last_slot = &last_st.rs_slot;
    const max_kv_tokens = types.maxContextTokens(self);
    const rem = seq.eff_max_tokens - seq.stats.generated_tokens;

    const need_pos = seq.cur_pos + types.MAX_VERIFY_M + 1;
    if (need_pos > seq.ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
        const prev_pages = seq.ctx.main_pages.items.len;
        const grow_to = @min(max_kv_tokens, need_pos + 64);
        try salt_cache.ensurePagesForTokens(&self.salt_mgr, seq.ctx, grow_to);
        try ops.uploadPageTableFrom(self, seq.ctx, prev_pages);
    }

    if (seq.mtp_active and rem >= 2) {
        try mtp_step.stepSingleSeqMtp(self, seq, rem);
    } else {
        const tok_arr = [_]i32{seq.cur_tok};
        const pos_star = seq.cur_pos;
        const save_mtp = seq.mtp_active and seq.slot_idx == 0;
        const is_g = (seq.sp.temperature <= 0.0 or seq.sp.top_k == 1) and !(sampler.hasPenalties(seq.sp) and seq.out_tokens.items.len > 0);
        try trunk.forwardTrunkFused(self, seq.ctx, &tok_arr, pos_star, 1, save_mtp, seq.pending_replay_n, 0, seq.gdn_pend_phase, is_g, seq.think_state.cfg.think_end_id);
        seq.pending_replay_n = 0;

        if (save_mtp) {
            if (!seq.have_prefetched_draft0) {
                try mtp.forwardMtp(self, &tok_arr, null, recurrent_slot.hNextnPtr(last_slot), pos_star - 1, null, false, null, false, false, null, true);
            }
            seq.have_prefetched_draft0 = false;
            try ops.saveHNextnAll(self, 0);
        }

        try seq.ctx.tokens.append(seq.cur_tok);
        seq.cur_pos += 1;

        const need_s_probe = (seq.think_state.in_think and seq.think_state.cfg.enabled) or seq.loop_trigger_state.cfg.enabled;
        var sres = try ops.sampleWithProbe(
            self,
            &seq.smpl,
            seq.sp,
            0,
            seq.out_tokens.items,
            seq.think_state.cfg.think_end_id,
            need_s_probe,
        );
        if (seq.loop_trigger_state.cfg.enabled) {
            const dec = loop_trigger.decide(&seq.loop_trigger_state, sres.probe, sres.token, seq.think_state.in_think, seq.think_state.cfg.think_end_id, seq.tok_opt);
            if (self.global_loop.present and !seq.loop_trigger_state.cfg.dry_run and dec.shouldReview()) {
                try global_loop.runGlobalContextReview(
                    self,
                    last_st,
                    seq.slot_idx,
                    pos_star,
                    seq.stats.prompt_tokens,
                    last_st.d_global_h20_batch,
                    if (save_mtp and self.cfg.is_qwen4) last_st.d_h_nextn_batch else last_st.d_global_h40_batch,
                    0,
                    dec.k_iters,
                );
                sres = try ops.sampleWithProbe(
                    self,
                    &seq.smpl,
                    seq.sp,
                    0,
                    seq.out_tokens.items,
                    seq.think_state.cfg.think_end_id,
                    seq.think_state.in_think and seq.think_state.cfg.enabled,
                );
            }
        }
        const next_tok = context_inject.interceptCloseToken(self, seq, sres.token, sres.think_gap, rem);
        try seq.out_tokens.append(next_tok);
        seq.stats.generated_tokens += 1;
        seq.cur_tok = next_tok;

        if (seq.on_token_fn) |cb| {
            if (!cb(seq.on_token_ctx, next_tok)) {
                seq.finished = true;
                return;
            }
        }
        if (types.isStopToken(next_tok, types.stopsSlice(seq)) or seq.stats.generated_tokens >= seq.eff_max_tokens) {
            seq.finished = true;
        }
        try context_inject.maybeApplyStepReview(self, seq);
    }
}

/// Execute ONE batched decode iteration across `B >= 2` concurrent active sequences!
pub fn stepBatchedSeqs(self: *types.Engine, seqs: []types.ActiveSeq) !void {
    const B = seqs.len;
    if (self.dynareason) |dr| {
        if (B > 0) {
            if (seqs[0].pinned_gen) |pg| try dynareason_bank.bindGeneration(dr, pg);
        }
    }
    const max_kv_tokens = types.maxContextTokens(self);
    var order: [types.MAX_BATCH]usize = undefined;
    for (0..B) |i| order[i] = i;
    var si: usize = 1;
    while (si < B) : (si += 1) {
        const key = order[si];
        const key_slot = seqs[key].slot_idx;
        var sj: usize = si;
        while (sj > 0 and seqs[order[sj - 1]].slot_idx > key_slot) : (sj -= 1) {
            order[sj] = order[sj - 1];
        }
        order[sj] = key;
    }

    var inputs: [types.MAX_BATCH]types.BatchedSeqInput = undefined;
    var all_greedy = true;

    for (0..B) |b| {
        const seq = &seqs[order[b]];
        if (seq.pending_replay_n > 0 or seq.mtp_active) {
            try flushSeqPending(self, seq);
        }
        const need_pos = seq.cur_pos + 2;
        if (need_pos > seq.ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
            const prev_pages = seq.ctx.main_pages.items.len;
            const grow_to = @min(max_kv_tokens, need_pos + 64);
            try salt_cache.ensurePagesForTokens(&self.salt_mgr, seq.ctx, grow_to);
            try ops.uploadPageTableFrom(self, seq.ctx, prev_pages);
        }
        inputs[b] = .{
            .ctx = seq.ctx,
            .slot_idx = seq.slot_idx,
            .token = seq.cur_tok,
            .pos = seq.cur_pos,
        };
        if (!(seq.sp.temperature <= 0.0 or seq.sp.top_k == 1) or sampler.hasPenalties(seq.sp) or (seq.think_state.in_think and seq.think_state.cfg.enabled) or seq.loop_trigger_state.cfg.enabled) {
            all_greedy = false;
        }
    }

    try batch_forward.forwardTrunkBatchedFused(self, inputs[0..B], all_greedy);

    var next_toks: [types.MAX_BATCH]i32 = undefined;
    const last_st = &self.stages[self.stages.len - 1];
    if (all_greedy) {
        if (self.last_batch_fused) {
            cuda.bindThread(last_st.cuda_ctx);
            try cuda.d2h(last_st.cuda_ctx, @ptrCast(&next_toks), @ptrCast(last_st.d_argmax_out), B * @sizeOf(i32));
        } else if (self.parallel_mode == .tp) {
            for (0..B) |b| {
                try ops.readLogitsRow(self, b, self.h_logits);
                var best_id: i32 = 0;
                var best_v: f32 = -std.math.inf(f32);
                for (self.h_logits, 0..) |v, vid| {
                    if (v > best_v) {
                        best_v = v;
                        best_id = @intCast(vid);
                    }
                }
                next_toks[b] = best_id;
            }
        } else {
            cuda.bindThread(last_st.cuda_ctx);
            try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits, last_st.d_argmax_out, @intCast(B), @intCast(self.cfg.vocab_size)));
            try cuda.d2h(last_st.cuda_ctx, @ptrCast(&next_toks), @ptrCast(last_st.d_argmax_out), B * @sizeOf(i32));
        }
        for (0..B) |b| {
            const seq = &seqs[order[b]];
            next_toks[b] = think_suppressor.decideToken(&seq.think_state, next_toks[b], std.math.inf(f32), seq.tok_opt);
        }
    } else {
        const hc_dim_b: usize = gguf.hcDim(self.cfg);
        for (0..B) |b| {
            const seq = &seqs[order[b]];
            const need_bp = (seq.think_state.in_think and seq.think_state.cfg.enabled) or seq.loop_trigger_state.cfg.enabled;
            var sres = try ops.sampleWithProbe(
                self,
                &seq.smpl,
                seq.sp,
                b,
                seq.out_tokens.items,
                seq.think_state.cfg.think_end_id,
                need_bp,
            );
            if (seq.loop_trigger_state.cfg.enabled) {
                const dec = loop_trigger.decide(&seq.loop_trigger_state, sres.probe, sres.token, seq.think_state.in_think, seq.think_state.cfg.think_end_id, seq.tok_opt);
                if (self.global_loop.present and !seq.loop_trigger_state.cfg.dry_run and dec.shouldReview()) {
                    try global_loop.runGlobalContextReview(
                        self,
                        last_st,
                        seq.slot_idx,
                        seq.cur_pos,
                        seq.stats.prompt_tokens,
                        last_st.d_global_h20_batch + b * hc_dim_b,
                        last_st.d_global_h40_batch + b * hc_dim_b,
                        b,
                        dec.k_iters,
                    );
                    sres = try ops.sampleWithProbe(
                        self,
                        &seq.smpl,
                        seq.sp,
                        b,
                        seq.out_tokens.items,
                        seq.think_state.cfg.think_end_id,
                        seq.think_state.in_think and seq.think_state.cfg.enabled,
                    );
                }
            }
            const rem_b = if (seq.eff_max_tokens > seq.stats.generated_tokens) seq.eff_max_tokens - seq.stats.generated_tokens else 0;
            next_toks[b] = context_inject.interceptCloseToken(self, seq, sres.token, sres.think_gap, rem_b);
        }
    }

    for (0..B) |b| {
        const seq = &seqs[order[b]];
        try seq.ctx.tokens.append(seq.cur_tok);
        seq.cur_pos += 1;

        const nt = next_toks[b];
        try seq.out_tokens.append(nt);
        seq.stats.generated_tokens += 1;
        seq.cur_tok = nt;

        if (seq.on_token_fn) |cb| {
            if (!cb(seq.on_token_ctx, nt)) {
                seq.finished = true;
                continue;
            }
        }
        if (types.isStopToken(nt, types.stopsSlice(seq)) or seq.stats.generated_tokens >= seq.eff_max_tokens) {
            seq.finished = true;
        }
        try context_inject.maybeApplyStepReview(self, seq);
    }
}

pub fn retireSeq(self: *types.Engine, seq: *types.ActiveSeq) void {
    if (seq.pending_replay_n > 0) {
        mtp.flushGdnPendingAll(self, seq.pending_replay_n, seq.gdn_pend_phase) catch {};
        seq.pending_replay_n = 0;
    }
    for (self.stages) |*st| cuda.sync(st.cuda_ctx) catch {};
    const t_dec1 = std.time.microTimestamp();
    if (seq.stats.generated_tokens > 1) {
        seq.stats.decode_ms = @as(f64, @floatFromInt(t_dec1 - seq.t_dec0)) / 1000.0;
    }
    if (seq.stats.draft_total > 0) {
        seq.stats.last_mtp_draft = seq.mtp_ctrl.cur_draft;
        seq.stats.avg_mtp_draft = adaptive_mtp.avgDraftLen(&seq.mtp_ctrl);
    }
    seq.stats.think_tokens = seq.think_state.think_tokens;
    seq.stats.think_suppressed = seq.think_state.suppressed;
    seq.stats.think_suppress_reason = seq.think_state.reason;
    seq.stats.loop_triggered_tokens = seq.loop_trigger_state.triggered_tokens;
    seq.stats.loop_total_tokens = seq.loop_trigger_state.total_tokens;
    seq.stats.loop_k2_tokens = seq.loop_trigger_state.k2_tokens;
    seq.stats.loop_struct_tokens = seq.loop_trigger_state.struct_triggered_tokens;
    seq.stats.avg_token_margin = loop_trigger.avgMargin(&seq.loop_trigger_state);
    seq.stats.avg_token_entropy = loop_trigger.avgEntropy(&seq.loop_trigger_state);
    salt_cache.finishRequest(&self.salt_mgr, seq.ctx);
}
