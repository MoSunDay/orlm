const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const salt_cache = @import("../cache/salt/root.zig");
const think_suppressor = @import("../sampling/think_suppressor.zig");
const context_review = @import("../sampling/context_review.zig");
const goal_anchor = @import("../sampling/goal_anchor.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const trunk = @import("trunk.zig");
const mtp = @import("mtp.zig");

/// Pure-functional live KV-cache token injector for Tier-2 Global-Context Review (zero prompt re-prefill).
/// Intercepts premature/ambiguous `</think>` OR injects a mid-trajectory stall pivot directly into
/// the active sequence's live Trunk + MTP KV/GDN caches while keeping 100% bit-exact state invariants.
pub fn interceptCloseToken(
    self: *types.Engine,
    seq: *types.ActiveSeq,
    candidate_tok: i32,
    think_end_gap: f32,
    rem_tokens: usize,
) i32 {
    const think_end_id = seq.think_state.cfg.think_end_id;
    const was_in_think = seq.think_state.in_think;
    const decided = think_suppressor.decideToken(&seq.think_state, candidate_tok, think_end_gap, seq.tok_opt);
    const is_hard_stop = (seq.think_state.reason == .hard_budget_cap or seq.think_state.reason == .ngram_loop_break);
    if (was_in_think and decided == think_end_id and !is_hard_stop) {
        if (seq.tok_opt) |tok| {
            // Temporarily restore in_think so checkCloseReview sees the closing boundary cleanly
            seq.think_state.in_think = true;
            const kind = context_review.checkCloseReview(
                &seq.ctx_review_state,
                &seq.think_state,
                &seq.loop_trigger_state,
                seq.stats.prompt_tokens,
                rem_tokens,
            );
            if (kind != .none) {
                const toks = goal_anchor.encodeAnchoredCue(tok, self.allocator, kind, &seq.ctx_review_state.anchor) catch null;
                if (toks) |tslice| {
                    defer self.allocator.free(tslice);
                    if (tslice.len >= 2) {
                        context_review.markActivated(&seq.ctx_review_state, &seq.think_state, kind, true);
                        seq.think_state.suppressed = false;
                        seq.think_state.reason = .none;
                        seq.think_state.think_tokens += 1;
                        return tslice[0];
                    }
                }
            }
            seq.think_state.in_think = false;
        }
    }
    return decided;
}

/// Inject `extra_toks` immediately AFTER `seq.cur_tok` into the live KV/GDN/MTP caches without
/// re-prefilling the prompt. Preserves exact Trunk & MTP position invariants for both MTP-5 and c=4!
pub fn injectTailTokens(self: *types.Engine, seq: *types.ActiveSeq, extra_toks: []const i32) !void {
    if (extra_toks.len == 0 or seq.finished) return;
    const max_kv_tokens = types.maxContextTokens(self);
    const rem_gen = if (seq.eff_max_tokens > seq.stats.generated_tokens)
        seq.eff_max_tokens - seq.stats.generated_tokens
    else
        0;
    const max_add = @min(extra_toks.len, @min(rem_gen, types.MAX_PREFILL_CHUNK - 2));
    if (max_add == 0) return;
    const add_slice = extra_toks[0..max_add];
    const E = add_slice.len;
    if (seq.cur_pos + E + types.MAX_VERIFY_M + 4 > max_kv_tokens) return;

    if (seq.pending_replay_n > 0) {
        try mtp.flushGdnPendingAll(self, seq.pending_replay_n, seq.gdn_pend_phase);
        seq.pending_replay_n = 0;
    }

    const need_pos = seq.cur_pos + E + types.MAX_VERIFY_M + 4;
    if (need_pos > seq.ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
        const prev_pages = seq.ctx.main_pages.items.len;
        const grow_to = @min(max_kv_tokens, need_pos + 64);
        try salt_cache.ensurePagesForTokens(&self.salt_mgr, seq.ctx, grow_to);
        try ops.uploadPageTableFrom(self, seq.ctx, prev_pages);
    }

    const trunk_feed = try self.allocator.alloc(i32, E);
    defer self.allocator.free(trunk_feed);
    trunk_feed[0] = seq.cur_tok;
    if (E > 1) @memcpy(trunk_feed[1..E], add_slice[0 .. E - 1]);

    const last_st = &self.stages[self.stages.len - 1];
    const last_slot = &last_st.rs_slot;
    const do_mtp = seq.mtp_active and seq.slot_idx == 0;

    if (do_mtp and !seq.have_prefetched_draft0) {
        const t0 = [_]i32{seq.cur_tok};
        try mtp.forwardMtp(self, &t0, null, recurrent_slot.hNextnPtr(last_slot), seq.cur_pos - 1, null, false, null, false, false, null, true);
    }

    try trunk.forwardTrunk(self, seq.ctx, trunk_feed, seq.cur_pos, 0, do_mtp, 0, 0, 0);

    if (do_mtp) {
        if (E > 1) {
            try mtp.forwardMtp(self, add_slice[0 .. E - 1], null, last_st.d_h_nextn_batch, seq.cur_pos, null, false, null, false, false, null, true);
        }
        try ops.saveHNextnAll(self, E - 1);
        seq.have_prefetched_draft0 = false;
    }

    try seq.ctx.tokens.appendSlice(trunk_feed);
    seq.cur_pos += E;

    for (add_slice) |tid| {
        try seq.out_tokens.append(tid);
        seq.stats.generated_tokens += 1;
        seq.think_state.think_tokens += 1;
        if (seq.on_token_fn) |cb| {
            if (!cb(seq.on_token_ctx, tid)) {
                seq.finished = true;
                break;
            }
        }
    }
    seq.cur_tok = add_slice[E - 1];
    if (seq.stats.generated_tokens >= seq.eff_max_tokens) seq.finished = true;
}

/// Apply either a pending close-review cue OR a mid-trajectory stall-pivot cue at end of decode step.
pub fn maybeApplyStepReview(self: *types.Engine, seq: *types.ActiveSeq) !void {
    if (seq.finished or seq.tok_opt == null) return;
    const tok = seq.tok_opt.?;
    const rem = if (seq.eff_max_tokens > seq.stats.generated_tokens)
        seq.eff_max_tokens - seq.stats.generated_tokens
    else
        0;

    if (seq.ctx_review_state.pending_kind != .none) {
        const kind = seq.ctx_review_state.pending_kind;
        const skip0 = seq.ctx_review_state.pending_skip_first;
        seq.ctx_review_state.pending_kind = .none;
        seq.ctx_review_state.pending_skip_first = false;
        const toks = try goal_anchor.encodeAnchoredCue(tok, self.allocator, kind, &seq.ctx_review_state.anchor);
        defer self.allocator.free(toks);
        const start: usize = if (skip0 and toks.len > 1) 1 else 0;
        if (start < toks.len) try injectTailTokens(self, seq, toks[start..]);
        return;
    }

    const stall_kind = context_review.checkStallPivot(&seq.ctx_review_state, &seq.think_state, &seq.loop_trigger_state, rem);
    if (stall_kind != .none) {
        const toks = try goal_anchor.encodeAnchoredCue(tok, self.allocator, stall_kind, &seq.ctx_review_state.anchor);
        defer self.allocator.free(toks);
        if (toks.len >= 2) {
            context_review.markActivated(&seq.ctx_review_state, &seq.think_state, stall_kind, false);
            seq.ctx_review_state.pending_kind = .none;
            try injectTailTokens(self, seq, toks);
        }
    }
}
