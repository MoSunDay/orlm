const std = @import("std");

/// Empirical V5 per-step latency profiles on Tesla V100 (ms for draft = 1..5).
pub const QWEN4_V100_COSTS = [6]f64{ 16.0, 17.5, 18.8, 20.0, 21.2, 23.4 };
pub const QWEN38_V100_COSTS = [6]f64{ 13.0, 14.5, 16.0, 17.5, 19.2, 21.0 };

/// Adaptive MTP Speculative Draft-Length Controller state.
///
/// Uses a scale-invariant geometric-survival MLE with exponential decay:
///   - On each verify step proposing `k` draft tokens with `accepted` matches:
///     * successes = accepted
///     * trials    = if (accepted == k) k else accepted + 1
///   - Estimates single-token acceptance probability `p_hat = ema_succ / ema_trials`.
///   - Evaluates exact expected throughput E[tokens(p_hat, d)] / step_cost(d) across
///     `d in [min_draft .. max_draft]` and picks the throughput-maximizing draft length.
pub const AdaptiveMtpController = struct {
    enabled: bool,
    min_draft: usize,
    max_draft: usize,
    cur_draft: usize,
    step_costs_ms: [6]f64, // indexed by draft length 1..5 (slot 0 unused)
    decay: f64 = 0.70,
    ema_succ: f64,
    ema_trials: f64,
    steps_sum_draft: usize = 0,
    steps_count: usize = 0,
};

pub fn init(enabled: bool, max_draft: usize, is_qwen4: bool) AdaptiveMtpController {
    const clamped_max = @max(@as(usize, 1), @min(@as(usize, 5), max_draft));
    const min_d: usize = if (clamped_max >= 3) 2 else clamped_max;
    return .{
        .enabled = enabled and (clamped_max > min_d),
        .min_draft = min_d,
        .max_draft = clamped_max,
        .cur_draft = clamped_max,
        .step_costs_ms = if (is_qwen4) QWEN4_V100_COSTS else QWEN38_V100_COSTS,
        .ema_succ = 2.6,
        .ema_trials = 3.0,
    };
}

pub fn nextDraft(ctrl: *const AdaptiveMtpController, rem_after_cur: usize) usize {
    const cap = if (ctrl.enabled) ctrl.cur_draft else ctrl.max_draft;
    return @min(cap, rem_after_cur);
}

pub fn estimatedP(ctrl: *const AdaptiveMtpController) f64 {
    if (ctrl.ema_trials <= 0.0) return 0.85;
    return @max(0.0, @min(0.995, ctrl.ema_succ / ctrl.ema_trials));
}

pub fn expectedThroughput(ctrl: *const AdaptiveMtpController, p: f64, d: usize) f64 {
    var exp_toks: f64 = 1.0;
    var pk: f64 = p;
    for (0..d) |_| {
        exp_toks += pk;
        pk *= p;
    }
    return exp_toks / ctrl.step_costs_ms[d];
}

pub fn observe(ctrl: *AdaptiveMtpController, drafted: usize, accepted: usize) void {
    if (drafted == 0) return;
    ctrl.steps_sum_draft += drafted;
    ctrl.steps_count += 1;
    if (!ctrl.enabled) return;

    const succ: f64 = @floatFromInt(accepted);
    const trials: f64 = @floatFromInt(if (accepted >= drafted) drafted else accepted + 1);
    ctrl.ema_succ = ctrl.decay * ctrl.ema_succ + succ;
    ctrl.ema_trials = ctrl.decay * ctrl.ema_trials + trials;

    const p = estimatedP(ctrl);
    var best_d: usize = ctrl.cur_draft;
    var best_score: f64 = expectedThroughput(ctrl, p, ctrl.cur_draft);
    const cur_thresh = best_score * 1.005;

    var d: usize = ctrl.min_draft;
    while (d <= ctrl.max_draft) : (d += 1) {
        if (d == ctrl.cur_draft) continue;
        const sc = expectedThroughput(ctrl, p, d);
        if (sc > cur_thresh and sc > best_score) {
            best_score = sc;
            best_d = d;
        }
    }
    ctrl.cur_draft = best_d;
}

pub fn avgDraftLen(ctrl: *const AdaptiveMtpController) f64 {
    if (ctrl.steps_count == 0) return @floatFromInt(ctrl.cur_draft);
    return @as(f64, @floatFromInt(ctrl.steps_sum_draft)) / @as(f64, @floatFromInt(ctrl.steps_count));
}
