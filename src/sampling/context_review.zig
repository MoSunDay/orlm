const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const think_suppressor = @import("think_suppressor.zig");
const loop_trigger = @import("loop_trigger.zig");
const goal_anchor = @import("goal_anchor.zig");

/// Pure-functional Tier-2 KV-Reusing Global-Context Review & Escalation State Machine (Round 5 Phase 1).
/// High-confidence Easy queries skip completely (0% overhead, 0 injected tokens).
/// Calibrated directly on real Qwen3.8-27B-FP8 silicon telemetry (`qwen38_r5_telemetry_calib.json`):
///   - easy_ok:          thk_p50=78t,  ent_p50=0.3925, marg_p50=6.101
///   - hard_ok:          ent_p50=0.3832, marg_p50=6.321
///   - hard_fail_closed: ent_p50=0.4686, trig_p50=10.94%
///   - hard_fail_uncl:   ent_p50=0.5892, marg_p50=4.373
pub const ReviewKind = goal_anchor.ReviewKind;
pub const kindName = goal_anchor.kindName;

pub const ContextReviewConfig = struct {
    enabled: bool = false,
    missing_path_min_prompt: usize = 300,
    missing_path_max_think: usize = 220,
    missing_path_min_ent: f64 = 0.42,
    tool_max_think: usize = 768,
    tool_min_ent: f64 = 0.39,
    verify_min_think: usize = 384,
    verify_max_think: usize = 8192,
    verify_min_avg_ent: f64 = 0.44,
    verify_max_avg_margin: f64 = 5.45,
    verify_min_peak_win_ent: f32 = 1.15,
    stall_min_think: usize = 2560,
    stall_cues_min_think: usize = 3072,
    stall_cues_thresh: u16 = 10,
    stall_dup16_streak: u16 = 16,
    stall_drift_min_think: usize = 3840,
    stall_drift_ent: f64 = 0.52,
    stall_drift_margin: f64 = 4.75,
    stall_force_pivot_tok: usize = 5632,
    grace_tokens: usize = 1024,
    max_reviews_per_req: u8 = 1,
};

pub const ContextReviewState = struct {
    cfg: ContextReviewConfig = .{},
    anchor: goal_anchor.GoalAnchor = .{},
    reviews_used: u8 = 0,
    last_kind: ReviewKind = .none,
    pending_kind: ReviewKind = .none,
    pending_skip_first: bool = false,
};

pub fn init(cfg: ContextReviewConfig) ContextReviewState {
    return .{ .cfg = cfg };
}

pub fn cueText(kind: ReviewKind) []const u8 {
    return switch (kind) {
        .none => "",
        .missing_path => "\nWait — before finalizing, let me carefully re-read the entire prompt, every instruction, tool schema, parameter, and edge case to ensure nothing is missing or invalid:\n",
        .verify_conclusion => "\nBefore giving my final answer, let me quickly verify my result, arithmetic, and edge cases against the exact problem statement:\n",
        .stall_pivot => "\nPause — this line of thought is stalling. Let me step back, re-read the original problem from scratch, identify the cleanest direct method or missing insight, and solve concisely:\n",
    };
}

/// Evaluate right when `candidate_tok == think_end_id` (before committing `</think>`).
/// Returns `.missing_path` or `.verify_conclusion` if a 1-shot KV-reusing global review should
/// intercept the premature/ambiguous closure; otherwise returns `.none`.
pub fn checkCloseReview(
    st: *const ContextReviewState,
    ts: *const think_suppressor.ThinkState,
    lt: *const loop_trigger.LoopTriggerState,
    prompt_tokens: usize,
    rem_tokens: usize,
) ReviewKind {
    if (!st.cfg.enabled or st.reviews_used >= st.cfg.max_reviews_per_req) return .none;
    if (!ts.in_think) return .none;

    const thk = ts.think_tokens;
    const avg_ent = loop_trigger.avgEntropy(lt);
    const avg_marg = loop_trigger.avgMargin(lt);
    const peak_w = lt.peak_window_ent;

    // Mode 1: Tool-calling / complex prompt rushed exit (catches BFCL irrelevance & parallel traps!)
    if (st.anchor.domain == .tool and thk >= 32 and thk <= st.cfg.tool_max_think and rem_tokens >= 512 and
        (avg_ent >= st.cfg.tool_min_ent or peak_w >= 0.85 or avg_marg <= 5.8))
    {
        return .missing_path;
    }
    if (prompt_tokens >= st.cfg.missing_path_min_prompt and
        thk >= 24 and
        thk < st.cfg.missing_path_max_think and
        rem_tokens >= 512 and
        (avg_ent >= st.cfg.missing_path_min_ent or peak_w >= 1.05))
    {
        return .missing_path;
    }

    // Mode 2: Pre-Commit Pitfall Gate on non-trivial hard reasoning (0% on Easy-50 since thk < 384!)
    if (thk >= st.cfg.verify_min_think and
        thk <= st.cfg.verify_max_think and
        rem_tokens >= 1024 and
        (avg_ent >= st.cfg.verify_min_avg_ent or avg_marg <= st.cfg.verify_max_avg_margin or peak_w >= st.cfg.verify_min_peak_win_ent))
    {
        return .verify_conclusion;
    }

    return .none;
}

/// Evaluate mid-trajectory inside `<think>` to catch goal-drift / dead-end stalls BEFORE exhausting budget.
pub fn checkStallPivot(
    st: *const ContextReviewState,
    ts: *const think_suppressor.ThinkState,
    lt: *const loop_trigger.LoopTriggerState,
    rem_tokens: usize,
) ReviewKind {
    if (!st.cfg.enabled or st.reviews_used >= st.cfg.max_reviews_per_req) return .none;
    if (!ts.in_think or rem_tokens < 2560) return .none;

    const thk = ts.think_tokens;
    if (thk < st.cfg.stall_min_think) return .none;

    const avg_ent = loop_trigger.avgEntropy(lt);
    const avg_marg = loop_trigger.avgMargin(lt);

    const hit_dup = ts.dup16_streak >= st.cfg.stall_dup16_streak;
    const hit_stall = (thk >= st.cfg.stall_cues_min_think and ts.stall_cues >= st.cfg.stall_cues_thresh);
    const hit_drift = (thk >= st.cfg.stall_drift_min_think and !ts.has_conclusion and
        (avg_ent >= st.cfg.stall_drift_ent or avg_marg <= st.cfg.stall_drift_margin));
    const hit_long_no_conc = (thk >= st.cfg.stall_force_pivot_tok and !ts.has_conclusion);

    if (hit_dup or hit_stall or hit_drift or hit_long_no_conc) {
        return .stall_pivot;
    }
    return .none;
}

/// Mark review activated and grant `think_suppressor` a clean grace window so the model
/// completes its global review without premature suppression.
pub fn markActivated(
    st: *ContextReviewState,
    ts: *think_suppressor.ThinkState,
    kind: ReviewKind,
    skip_first: bool,
) void {
    st.reviews_used +|= 1;
    st.last_kind = kind;
    st.pending_kind = kind;
    st.pending_skip_first = skip_first;
    ts.in_think = true;
    ts.has_conclusion = false;
    ts.has_meta_chatter = false;
    ts.reverify_hits = 0;
    ts.stall_cues = 0;
    ts.dup16_streak = 0;
    ts.grace_until_tok = ts.think_tokens + st.cfg.grace_tokens;
}

/// Encode the review cue text into caller-provided allocator slice (always >= 2 tokens on real vocab).
pub fn encodeCue(tok: *const tokenizer.Tokenizer, allocator: std.mem.Allocator, kind: ReviewKind) ![]i32 {
    const text = cueText(kind);
    if (text.len == 0) return try allocator.alloc(i32, 0);
    return tokenizer.encode(tok, allocator, text, false);
}
