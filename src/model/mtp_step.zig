const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const sampler = @import("../sampling/sampler.zig");
const adaptive_mtp = @import("../sampling/adaptive_mtp.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const trunk = @import("trunk.zig");
const mtp = @import("mtp.zig");
const mtp_verify = @import("mtp_verify.zig");
const tp_mtp = @import("tp_mtp.zig");
const context_inject = @import("context_inject.zig");

fn backupQsaRing(self: *types.Engine, last_st: *types.GpuStage, restore: bool) !void {
    _ = last_st;
    if (!gguf.hasQsa(self.cfg)) return;
    for (self.stages) |*st| {
        if (!st.has_mtp) continue;
        cuda.bindThread(st.cuda_ctx);
        const slot = &st.rs_slot;
        const bak = recurrent_slot.qsaRingBakPtr(slot, st.qsa_count);
        const cur = recurrent_slot.qsaRingPtr(slot, st.qsa_count);
        if (restore) try cuda.d2d(st.cuda_ctx, @ptrCast(cur), @ptrCast(bak), slot.qsa_ring_layer_bytes) else try cuda.d2d(st.cuda_ctx, @ptrCast(bak), @ptrCast(cur), slot.qsa_ring_layer_bytes);
    }
}

fn runMtpDraftLoop(
    self: *types.Engine,
    seq: *types.ActiveSeq,
    last_st: *types.GpuStage,
    n_draft: usize,
    use_gpu_draft: bool,
    defer_draft_d2h: bool,
    verify_toks: *[types.MAX_VERIFY_M]i32,
) !void {
    const last_slot = &last_st.rs_slot;
    const dummy_one = [_]i32{0};

    if (seq.have_prefetched_draft0) {
        if (!use_gpu_draft) verify_toks[1] = seq.prefetched_draft0;
        seq.have_prefetched_draft0 = false;
    } else {
        const tok0 = [_]i32{seq.cur_tok};
        const dst_ids = if (use_gpu_draft) last_st.d_mtp_draft_ids else last_st.d_argmax_out;
        try mtp.forwardMtp(self, &tok0, null, recurrent_slot.hNextnPtr(last_slot), seq.cur_pos - 1, null, false, last_st.d_mtp_h_draft, true, true, dst_ids, true);
        if (!use_gpu_draft) verify_toks[1] = try ops.readArgmaxDev(last_st);
    }

    if (n_draft > 1) {
        const can_graph = self.use_cuda_graph and !self.prof_enabled and use_gpu_draft and (self.parallel_mode != .tp or (self.tp_ctx != null and self.tp_ctx.?.mode != cuda.c.ORLM_TP_EVENT_BOUNCE)) and (seq.cur_pos + n_draft <= types.MAX_GRAPH_POS);
        if (can_graph and self.parallel_mode == .tp) {
            const mtp_tier = types.attnTier(self.cfg, seq.cur_pos + n_draft - 1);
            try tp_mtp.launchMtpDraftGraphTp(self, seq.cur_pos, n_draft, mtp_tier);
        } else if (can_graph) {
            cuda.bindThread(last_st.cuda_ctx);
            last_st.h_step_params[2] = @intCast(seq.cur_pos - 1);
            try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 2), @ptrCast(last_st.h_step_params + 2), @sizeOf(i32));
            const mtp_tier = types.attnTier(self.cfg, seq.cur_pos + n_draft - 1);
            const gslot = &last_st.mtp_draft_graphs[n_draft][mtp_tier];
            if (gslot.* == null) {
                const g = try cuda.graphBegin(last_st.cuda_ctx);
                var ended = false;
                errdefer {
                    if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                    cuda.graphDestroy(g);
                }
                try backupQsaRing(self, last_st, false);
                for (1..n_draft) |d| {
                    try mtp.forwardMtpTier(self, &dummy_one, last_st.d_mtp_draft_ids + (d - 1), last_st.d_mtp_h_draft, d, last_st.d_step_params + 2, mtp_tier, last_st.d_mtp_h_draft, true, true, last_st.d_mtp_draft_ids + d, true);
                }
                try backupQsaRing(self, last_st, true);
                ended = true;
                try cuda.graphEnd(last_st.cuda_ctx, g);
                gslot.* = g;
            }
            try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
        } else {
            try backupQsaRing(self, last_st, false);
            for (1..n_draft) |d| {
                if (use_gpu_draft) {
                    try mtp.forwardMtp(self, &dummy_one, last_st.d_mtp_draft_ids + (d - 1), last_st.d_mtp_h_draft, seq.cur_pos - 1 + d, null, false, last_st.d_mtp_h_draft, true, true, last_st.d_mtp_draft_ids + d, true);
                } else {
                    const tok_arr = [_]i32{verify_toks[d]};
                    try mtp.forwardMtp(self, &tok_arr, null, last_st.d_mtp_h_draft, seq.cur_pos - 1 + d, null, false, last_st.d_mtp_h_draft, true, true, last_st.d_argmax_out, true);
                    verify_toks[1 + d] = try ops.readArgmaxDev(last_st);
                }
            }
            try backupQsaRing(self, last_st, true);
        }
    }
    if (use_gpu_draft and !defer_draft_d2h) {
        cuda.bindThread(last_st.cuda_ctx);
        const p_draft: [*]i32 = @ptrCast(@alignCast(last_st.h_verify_pinned + types.VERIFY_DRAFT_OFF));
        const t_d0: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
        try cuda.d2h(last_st.cuda_ctx, @ptrCast(p_draft), @ptrCast(last_st.d_mtp_draft_ids), n_draft * @sizeOf(i32));
        if (self.prof_enabled) self.prof_us_d2h_sync += std.time.microTimestamp() - t_d0;
        for (0..n_draft) |k| verify_toks[1 + k] = p_draft[k];
    }
}

fn commitAndExtendMtp(
    self: *types.Engine,
    seq: *types.ActiveSeq,
    last_st: *types.GpuStage,
    verify_toks: []const i32,
    commit_acc: usize,
    bonus_tok: i32,
    flushed_gdn_n: usize,
    stopped: bool,
    next_rem: usize,
    use_gpu_draft: bool,
) !void {
    const n_committed = 1 + commit_acc;

    if (flushed_gdn_n == 0) {
        try mtp.commitSpeculativeStatesAll(self, seq.cur_pos, @intCast(n_committed));
        seq.pending_replay_n = @intCast(n_committed);
    } else {
        if (n_committed != flushed_gdn_n) try mtp.commitSpeculativeStatesAll(self, seq.cur_pos, @intCast(n_committed));
        if (n_committed > flushed_gdn_n) try mtp.flushGdnPendingRangeAll(self, flushed_gdn_n, @intCast(n_committed - flushed_gdn_n), seq.gdn_pend_phase);
        seq.pending_replay_n = 0;
    }
    try ops.saveHNextnAll(self, commit_acc);

    if (!stopped and next_rem >= 2) {
        var ext_toks: [types.MAX_VERIFY_M]i32 = undefined;
        for (0..commit_acc) |a| ext_toks[a] = verify_toks[1 + a];
        ext_toks[commit_acc] = bonus_tok;
        const can_graph = self.use_cuda_graph and !self.prof_enabled and use_gpu_draft and (self.parallel_mode != .tp or (self.tp_ctx != null and self.tp_ctx.?.mode != cuda.c.ORLM_TP_EVENT_BOUNCE)) and (seq.cur_pos + n_committed <= types.MAX_GRAPH_POS);
        if (can_graph and self.parallel_mode == .tp) {
            const ext_tier = types.attnTier(self.cfg, seq.cur_pos + n_committed);
            try tp_mtp.launchMtpExtendGraphTp(self, ext_toks[0..n_committed], seq.cur_pos, ext_tier);
        } else if (can_graph) {
            cuda.bindThread(last_st.cuda_ctx);
            for (0..n_committed) |k| last_st.h_step_params[4 + k] = ext_toks[k];
            try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_tok_ids), @ptrCast(last_st.h_step_params + 4), n_committed * @sizeOf(i32));
            last_st.h_step_params[3] = @intCast(seq.cur_pos);
            try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 3), @ptrCast(last_st.h_step_params + 3), @sizeOf(i32));
            const ext_tier = types.attnTier(self.cfg, seq.cur_pos + n_committed);
            const gslot = &last_st.mtp_extend_graphs[n_committed][ext_tier];
            if (gslot.* == null) {
                const g = try cuda.graphBegin(last_st.cuda_ctx);
                var ended = false;
                errdefer {
                    if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                    cuda.graphDestroy(g);
                }
                try mtp.forwardMtpTier(self, ext_toks[0..n_committed], last_st.d_tok_ids, last_st.d_h_nextn_batch, 0, last_st.d_step_params + 3, ext_tier, last_st.d_mtp_h_draft, true, true, last_st.d_mtp_draft_ids, true);
                ended = true;
                try cuda.graphEnd(last_st.cuda_ctx, g);
                gslot.* = g;
            }
            try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
        } else {
            const dst_ids = if (use_gpu_draft) last_st.d_mtp_draft_ids else last_st.d_argmax_out;
            try mtp.forwardMtp(self, ext_toks[0..n_committed], null, last_st.d_h_nextn_batch, seq.cur_pos, null, false, last_st.d_mtp_h_draft, true, true, dst_ids, true);
            if (!use_gpu_draft) seq.prefetched_draft0 = try ops.readArgmaxDev(last_st);
        }
        seq.have_prefetched_draft0 = true;
    } else if (commit_acc > 0) {
        try mtp.forwardMtp(self, verify_toks[1 .. 1 + commit_acc], null, last_st.d_h_nextn_batch, seq.cur_pos, null, false, null, false, false, null, true);
    }

    // Update host context sequence state AFTER GPU commit+extend is already running asynchronously!
    try seq.ctx.tokens.appendSlice(verify_toks[0..n_committed]);
    seq.cur_pos += n_committed;
    seq.cur_tok = bonus_tok;
    if (stopped) seq.finished = true;
}

/// Execute ONE speculative MTP iteration for a single active sequence (CUDA Graph + Adaptive MTP + Zero-Bubble Pipeline).
pub fn stepSingleSeqMtp(self: *types.Engine, seq: *types.ActiveSeq, rem: usize) !void {
    const t_step0 = std.time.microTimestamp();
    const last_st = &self.stages[self.stages.len - 1];
    const n_draft: usize = adaptive_mtp.nextDraft(&seq.mtp_ctrl, rem - 1);
    var verify_toks: [types.MAX_VERIFY_M]i32 = undefined;
    verify_toks[0] = seq.cur_tok;
    const use_gpu_draft = (self.mtp_token_embd != null);
    const is_greedy = (seq.sp.temperature <= 0.0 or seq.sp.top_k == 1);
    const defer_draft_d2h = use_gpu_draft and
        (self.stages.len == 1 or self.parallel_mode == .tp) and
        (self.token_embd != null) and
        !(self.cfg.is_qwen4 and self.stages[0].has_ple) and
        !self.prof_enabled;

    try runMtpDraftLoop(self, seq, last_st, n_draft, use_gpu_draft, defer_draft_d2h, &verify_toks);
    seq.stats.draft_total += n_draft;

    const use_pen = sampler.hasPenalties(seq.sp) and seq.out_tokens.items.len > 0;
    const m_ver = 1 + n_draft;
    try trunk.forwardTrunkMtp(self, seq.ctx, verify_toks[0..m_ver], seq.cur_pos, m_ver, true, seq.pending_replay_n, 1, seq.gdn_pend_phase, is_greedy and !use_pen, seq.think_state.cfg.think_end_id, defer_draft_d2h);
    seq.gdn_pend_phase ^= 1;
    const lt_enabled = seq.loop_trigger_state.cfg.enabled;
    const global_active = self.global_loop.present and lt_enabled and !seq.loop_trigger_state.cfg.dry_run;
    const need_probe = (seq.think_state.in_think and seq.think_state.cfg.enabled) or lt_enabled;

    const vo = if (is_greedy and !use_pen)
        try mtp_verify.verifyGreedyWithProbes(self, seq, last_st, verify_toks[0..m_ver], n_draft, rem, need_probe, lt_enabled, global_active, defer_draft_d2h)
    else
        try mtp_verify.verifySampledDrafts(self, seq, last_st, verify_toks[0..m_ver], n_draft, rem, use_pen, need_probe, lt_enabled, global_active, defer_draft_d2h);

    const t_ver_done = std.time.microTimestamp();
    const step_us: i64 = if (seq.last_mtp_step_us > 0) (t_ver_done - seq.last_mtp_step_us) else (t_ver_done - t_step0);
    seq.last_mtp_step_us = t_ver_done;
    const step_ms: f64 = @as(f64, @floatFromInt(@max(step_us, 0))) / 1000.0;
    seq.stats.draft_accepted += vo.n_acc_draft;
    adaptive_mtp.observeWithLatency(&seq.mtp_ctrl, n_draft, vo.n_acc_draft, step_ms);

    // Pre-compute natural stop & commit boundary in ~50 ns so GPU commit + mtp_extend launches
    // BEFORE host out_tokens.append + SSE callback + step review!
    var nat_stopped = false;
    var nat_commit_acc: usize = 0;
    var nat_emit_n: usize = 0;
    var nat_emit_bonus = false;
    var gen_after = seq.stats.generated_tokens;
    for (0..vo.n_acc_draft) |a| {
        const t_id = verify_toks[1 + a];
        gen_after += 1;
        nat_emit_n = a + 1;
        if (types.isStopToken(t_id, types.stopsSlice(seq)) or gen_after >= seq.eff_max_tokens) {
            nat_stopped = true;
            nat_commit_acc = a;
            break;
        }
        nat_commit_acc = a + 1;
    }
    if (!nat_stopped) {
        nat_commit_acc = vo.n_acc_draft;
        nat_emit_bonus = true;
        gen_after += 1;
        if (types.isStopToken(vo.bonus_tok, types.stopsSlice(seq)) or gen_after >= seq.eff_max_tokens) {
            nat_stopped = true;
        }
    }

    const next_rem_nat = seq.eff_max_tokens - gen_after;
    try commitAndExtendMtp(self, seq, last_st, verify_toks[0..m_ver], nat_commit_acc, vo.bonus_tok, vo.flushed_gdn_n, nat_stopped, next_rem_nat, use_gpu_draft);

    // Overlap host token bookkeeping & SSE delivery with async GPU commit + mtp_extend!
    var cb_aborted = false;
    for (0..nat_emit_n) |a| {
        const t_id = verify_toks[1 + a];
        try seq.out_tokens.append(t_id);
        seq.stats.generated_tokens += 1;
        if (seq.on_token_fn) |cb| {
            if (!cb(seq.on_token_ctx, t_id)) {
                cb_aborted = true;
                break;
            }
        }
    }
    if (!cb_aborted and nat_emit_bonus) {
        try seq.out_tokens.append(vo.bonus_tok);
        seq.stats.generated_tokens += 1;
        if (seq.on_token_fn) |cb| {
            if (!cb(seq.on_token_ctx, vo.bonus_tok)) cb_aborted = true;
        }
    }
    if (nat_stopped or cb_aborted) seq.finished = true;
    try context_inject.maybeApplyStepReview(self, seq);
}
