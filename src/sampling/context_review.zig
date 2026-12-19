const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const think_suppressor = @import("think_suppressor.zig");
const loop_trigger = @import("loop_trigger.zig");

/// Pure-functional Tier-2 KV-Reusing Global-Context Review & Escalation State Machine (Round 2).
/// High-confidence Easy queries skip completely (0% overhead, 0 injected tokens).
/// Activates at most once per request when real-time telemetry indicates missing-path risk
/// on complex prompts, ambiguous hard conclusions, or mid-trajectory dead-end stalls.
pub const ReviewKind = enum(u8) {
    none = 0,
    missing_path = 1,
    verify_conclusion = 2,
    stall_pivot = 3,
};

pub fn kindName(k: ReviewKind) []const u8 {
    return switch (k) {
        .none => "",
        .missing_path => "missing_path",
        .verify_conclusion => "verify_conclusion",
        .stall_pivot => "stall_pivot",
    };
}

pub const ContextReviewConfig = struct {
    enabled: bool = false,
    missing_path_min_prompt: usize = 260,
    missing_path_max_think: usize = 180,
    missing_path_min_ent: f64 = 0.08,
    verify_min_think: usize = 200,
    verify_max_think: usize = 8192,
    verify_min_avg_ent: f64 = 0.14,
    verify_min_trig_ratio: f32 = 0.025,
    stall_min_think: usize = 2048,
    stall_cues_min_think: usize = 3200,
    stall_cues_thresh: u16 = 16,
    stall_dup16_streak: u16 = 22,
    stall_force_pivot_tok: usize = 7168,
    grace_tokens: usize = 640,
    max_reviews_per_req: u8 = 1,
};

pub const ContextReviewState = struct {
    cfg: ContextReviewConfig = .{},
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
    const trig_r = loop_trigger.triggerRatio(lt);

    // Mode 1: Complex multi-constraint/tool prompt with short rushed thinking & non-zero ambiguity
    if (prompt_tokens >= st.cfg.missing_path_min_prompt and
        thk < st.cfg.missing_path_max_think and
        rem_tokens >= 512 and
        (lt.triggered_tokens >= 1 or avg_ent >= st.cfg.missing_path_min_ent))
    {
        return .missing_path;
    }

    // Mode 3: Genuinely non-trivial hard reasoning closing with notable ambiguity/fork risk
    if (thk >= st.cfg.verify_min_think and
        thk <= st.cfg.verify_max_think and
        rem_tokens >= 1024 and
        (trig_r >= st.cfg.verify_min_trig_ratio or avg_ent >= st.cfg.verify_min_avg_ent))
    {
        return .verify_conclusion;
    }

    return .none;
}

/// Evaluate mid-trajectory inside `<think>` to catch dead-end circular stalls BEFORE exhausting budget.
pub fn checkStallPivot(
    st: *const ContextReviewState,
    ts: *const think_suppressor.ThinkState,
    rem_tokens: usize,
) ReviewKind {
    if (!st.cfg.enabled or st.reviews_used >= st.cfg.max_reviews_per_req) return .none;
    if (!ts.in_think or rem_tokens < 2560) return .none;

    const thk = ts.think_tokens;
    if (thk < st.cfg.stall_min_think) return .none;

    const hit_dup = ts.dup16_streak >= st.cfg.stall_dup16_streak;
    const hit_stall = (thk >= st.cfg.stall_cues_min_think and ts.stall_cues >= st.cfg.stall_cues_thresh);
    const hit_long_no_conc = (thk >= st.cfg.stall_force_pivot_tok and !ts.has_conclusion);

    if (hit_dup or hit_stall or hit_long_no_conc) {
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
