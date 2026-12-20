const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const sampler = @import("../sampling/sampler.zig");
const loop_trigger = @import("../sampling/loop_trigger.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const mtp = @import("mtp.zig");
const global_loop = @import("global_loop.zig");
const context_inject = @import("context_inject.zig");

pub const VerifyOutcome = struct {
    n_acc_draft: usize = 0,
    bonus_tok: i32 = 0,
    flushed_gdn_n: usize = 0,
};

fn maybeGlobalReview(
    self: *types.Engine,
    seq: *types.ActiveSeq,
    last_st: *types.GpuStage,
    row_idx: usize,
    lp: loop_trigger.LoopProbe,
    tok_in: i32,
    gap_in: f32,
    lt_enabled: bool,
    global_active: bool,
    flushed_gdn_n: *usize,
    history: []const i32,
) !struct { token: i32, gap: f32, reviewed: bool } {
    if (!lt_enabled) return .{ .token = tok_in, .gap = gap_in, .reviewed = false };
    const dec = loop_trigger.decide(&seq.loop_trigger_state, lp, tok_in, seq.think_state.in_think, seq.think_state.cfg.think_end_id, seq.tok_opt);
    if (!global_active or !dec.shouldReview()) return .{ .token = tok_in, .gap = gap_in, .reviewed = false };

    const hc_dim: usize = gguf.hcDim(self.cfg);
    const n_comm_rev = 1 + row_idx;
    try mtp.commitSpeculativeStatesAll(self, seq.cur_pos, @intCast(n_comm_rev));
    try mtp.flushGdnPendingRangeAll(self, flushed_gdn_n.*, @intCast(n_comm_rev - flushed_gdn_n.*), seq.gdn_pend_phase);
    flushed_gdn_n.* = n_comm_rev;
    try global_loop.runGlobalContextReview(
        self,
        last_st,
        seq.slot_idx,
        seq.cur_pos + row_idx,
        seq.stats.prompt_tokens,
        last_st.d_global_h20_batch + row_idx * hc_dim,
        (if (self.cfg.is_qwen4) last_st.d_h_nextn_batch else last_st.d_global_h40_batch) + row_idx * hc_dim,
        row_idx,
        dec.k_iters,
    );
    const rres = try ops.sampleWithProbe(self, &seq.smpl, seq.sp, row_idx, history, seq.think_state.cfg.think_end_id, seq.think_state.in_think and seq.think_state.cfg.enabled);
    return .{ .token = rres.token, .gap = rres.think_gap, .reviewed = true };
}

pub fn verifyGreedyWithProbes(
    self: *types.Engine,
    seq: *types.ActiveSeq,
    last_st: *types.GpuStage,
    verify_toks: []i32,
    n_draft: usize,
    rem: usize,
    need_probe: bool,
    lt_enabled: bool,
    global_active: bool,
    defer_draft_d2h: bool,
) !VerifyOutcome {
    const m_ver = 1 + n_draft;
    var out = VerifyOutcome{};
    cuda.bindThread(last_st.cuda_ctx);

    var target_preds: [types.MAX_VERIFY_M]i32 = undefined;
    var think_gaps: [types.MAX_VERIFY_M]f32 = .{std.math.inf(f32)} ** types.MAX_VERIFY_M;
    var loop_probes: [types.MAX_VERIFY_M]loop_trigger.LoopProbe = .{loop_trigger.LoopProbe{}} ** types.MAX_VERIFY_M;

    if (need_probe) {
        if (!self.last_trunk_fused) {
            try cuda.check(cuda.c.orlm_argmax_think_probe_f32(
                last_st.cuda_ctx,
                last_st.d_logits,
                last_st.d_argmax_out,
                last_st.d_think_probe,
                @intCast(m_ver),
                @intCast(self.cfg.vocab_size),
                seq.think_state.cfg.think_end_id,
            ));
        }
    } else if (!self.last_trunk_fused) {
        try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits, last_st.d_argmax_out, @intCast(m_ver), @intCast(self.cfg.vocab_size)));
    }

    // Single contiguous pinned D2H + ONE stream sync:
    //   [0..]    d_argmax_out     (target_preds)
    //   [+256..] d_think_probe    (probes, when need_probe)
    //   [+512..] d_mtp_draft_ids  (verify_toks[1..], when defer_draft_d2h)
    const copy_bytes: usize = if (defer_draft_d2h)
        (types.VERIFY_DRAFT_OFF + n_draft * @sizeOf(i32))
    else if (need_probe)
        (types.VERIFY_PROBE_OFF + m_ver * 4 * @sizeOf(f32))
    else
        (m_ver * @sizeOf(i32));
    const t_d0: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
    try cuda.d2h(last_st.cuda_ctx, @ptrCast(last_st.h_verify_pinned), @ptrCast(last_st.d_argmax_out), copy_bytes);
    if (self.prof_enabled) self.prof_us_d2h_sync += std.time.microTimestamp() - t_d0;

    const p_preds: [*]const i32 = @ptrCast(@alignCast(last_st.h_verify_pinned));
    for (0..m_ver) |k| target_preds[k] = p_preds[k];
    if (need_probe) {
        const p_probes: [*]const f32 = @ptrCast(@alignCast(last_st.h_verify_pinned + types.VERIFY_PROBE_OFF));
        for (0..m_ver) |k| {
            loop_probes[k] = loop_trigger.probeFromArray(.{ p_probes[k * 4 + 0], p_probes[k * 4 + 1], p_probes[k * 4 + 2], p_probes[k * 4 + 3] });
            think_gaps[k] = loop_probes[k].thinkGap();
        }
    }
    if (defer_draft_d2h) {
        const p_draft: [*]const i32 = @ptrCast(@alignCast(last_st.h_verify_pinned + types.VERIFY_DRAFT_OFF));
        for (0..n_draft) |k| verify_toks[1 + k] = p_draft[k];
    }

    while (out.n_acc_draft < n_draft) : (out.n_acc_draft += 1) {
        const k = out.n_acc_draft;
        const rv = try maybeGlobalReview(self, seq, last_st, k, loop_probes[k], target_preds[k], think_gaps[k], lt_enabled, global_active, &out.flushed_gdn_n, &.{});
        const decided = context_inject.interceptCloseToken(self, seq, rv.token, rv.gap, rem - k);
        target_preds[k] = decided;
        if (decided != verify_toks[1 + k]) break;
        if (types.isStopToken(decided, types.stopsSlice(seq)) or (seq.stats.generated_tokens + k + 1 >= seq.eff_max_tokens)) {
            out.n_acc_draft += 1;
            break;
        }
    }

    if (out.n_acc_draft == n_draft) {
        const prev_stopped = (n_draft > 0) and (types.isStopToken(verify_toks[n_draft], types.stopsSlice(seq)) or (seq.stats.generated_tokens + n_draft >= seq.eff_max_tokens));
        if (!prev_stopped) {
            const rv = try maybeGlobalReview(self, seq, last_st, n_draft, loop_probes[n_draft], target_preds[n_draft], think_gaps[n_draft], lt_enabled, global_active, &out.flushed_gdn_n, &.{});
            out.bonus_tok = context_inject.interceptCloseToken(self, seq, rv.token, rv.gap, rem - n_draft);
        }
    } else {
        out.bonus_tok = target_preds[out.n_acc_draft];
    }
    return out;
}

pub fn verifySampledDrafts(
    self: *types.Engine,
    seq: *types.ActiveSeq,
    last_st: *types.GpuStage,
    verify_toks: []i32,
    n_draft: usize,
    rem: usize,
    use_pen: bool,
    need_probe: bool,
    lt_enabled: bool,
    global_active: bool,
    defer_draft_d2h: bool,
) !VerifyOutcome {
    var out = VerifyOutcome{};
    var rejected = false;
    var hit_stop = false;

    if (defer_draft_d2h) {
        cuda.bindThread(last_st.cuda_ctx);
        const p_draft: [*]i32 = @ptrCast(@alignCast(last_st.h_verify_pinned + types.VERIFY_DRAFT_OFF));
        try cuda.d2h(last_st.cuda_ctx, @ptrCast(p_draft), @ptrCast(last_st.d_mtp_draft_ids), n_draft * @sizeOf(i32));
        for (0..n_draft) |k| verify_toks[1 + k] = p_draft[k];
    }

    for (0..n_draft) |k| {
        try ops.readLogitsRow(self, k, self.h_logits);
        if (use_pen) sampler.applyPenalties(self.h_logits, seq.out_tokens.items, seq.sp);
        const lp = if (need_probe) loop_trigger.computeProbeCpu(self.h_logits, seq.think_state.cfg.think_end_id) else loop_trigger.LoopProbe{};
        const gap: f32 = if (seq.think_state.in_think and seq.think_state.cfg.enabled) lp.thinkGap() else std.math.inf(f32);
        const res = try sampler.verifyDraftOrResample(&seq.smpl, self.allocator, self.h_logits, verify_toks[1 + k], seq.sp);
        const rv = try maybeGlobalReview(self, seq, last_st, k, lp, res.token, gap, lt_enabled, global_active, &out.flushed_gdn_n, seq.out_tokens.items);
        const accepted_k = if (rv.reviewed) (rv.token == verify_toks[1 + k]) else res.accepted;
        const decided = context_inject.interceptCloseToken(self, seq, rv.token, rv.gap, rem - k);
        if (accepted_k and decided == verify_toks[1 + k]) {
            out.n_acc_draft += 1;
            if (types.isStopToken(decided, types.stopsSlice(seq)) or (seq.stats.generated_tokens + out.n_acc_draft >= seq.eff_max_tokens)) {
                hit_stop = true;
                break;
            }
        } else {
            out.bonus_tok = decided;
            rejected = true;
            break;
        }
    }

    if (!rejected and !hit_stop) {
        const sres = try ops.sampleWithProbe(self, &seq.smpl, seq.sp, n_draft, seq.out_tokens.items, seq.think_state.cfg.think_end_id, need_probe);
        const rv = try maybeGlobalReview(self, seq, last_st, n_draft, sres.probe, sres.token, sres.think_gap, lt_enabled, global_active, &out.flushed_gdn_n, seq.out_tokens.items);
        out.bonus_tok = context_inject.interceptCloseToken(self, seq, rv.token, rv.gap, rem - n_draft);
    }
    return out;
}
