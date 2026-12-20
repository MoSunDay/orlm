const std = @import("std");

pub const MAX_DRAFT: usize = 8;

/// Modern V100 per-step latency priors (ms for draft = 0..8, slot 0 unused).
/// Automatically rescaled on the first real wall-clock observation and refined online via EMA!
pub const QWEN4_V100_COSTS = [MAX_DRAFT + 1]f64{ 10.0, 11.2, 12.0, 12.8, 13.7, 14.7, 15.8, 17.0, 18.3 };
pub const QWEN38_V100_COSTS = [MAX_DRAFT + 1]f64{ 33.0, 34.8, 36.2, 37.6, 39.2, 41.0, 43.0, 45.2, 47.6 };

/// Online Adaptive MTP Speculative Draft-Length Controller (d = 1..8).
///
/// Combines:
///   1. Scale-invariant geometric-survival MLE with exponential decay:
///      p_hat = ema_succ / ema_trials
///   2. Online EMA per-depth wall-clock step cost calibration `ema_cost_ms[d]`
///      (auto-scales prior on first observation, then updates with alpha=0.15
///      and outlier clamping so it tracks TP=2, PP=2, single-GPU, and Global Loop).
///   3. Exact throughput maximization with 0.8% hysteresis:
///      d* = argmax_{d in [min_draft..max_draft]} E[tokens(p_hat, d)] / ema_cost_ms[d].
pub const AdaptiveMtpController = struct {
    enabled: bool,
    min_draft: usize,
    max_draft: usize,
    cur_draft: usize,
    ema_cost_ms: [MAX_DRAFT + 1]f64, // indexed by draft length 1..8 (slot 0 unused)
    cost_samples: [MAX_DRAFT + 1]u32 = .{0} ** (MAX_DRAFT + 1),
    calibrated: bool = false,
    cost_alpha: f64 = 0.15,
    decay: f64 = 0.72,
    ema_succ: f64,
    ema_trials: f64,
    steps_sum_draft: usize = 0,
    steps_count: usize = 0,
};

pub fn init(enabled: bool, max_draft: usize, is_qwen4: bool) AdaptiveMtpController {
    const clamped_max = @max(@as(usize, 1), @min(MAX_DRAFT, max_draft));
    const min_d: usize = if (clamped_max >= 3) 2 else clamped_max;
    const is_on = enabled and (clamped_max > min_d);
    const start_d: usize = if (is_on) @min(clamped_max, @as(usize, 5)) else clamped_max;
    return .{
        .enabled = is_on,
        .min_draft = min_d,
        .max_draft = clamped_max,
        .cur_draft = start_d,
        .ema_cost_ms = if (is_qwen4) QWEN4_V100_COSTS else QWEN38_V100_COSTS,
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

pub fn expectedTokens(p: f64, d: usize) f64 {
    var exp_toks: f64 = 1.0;
    var pk: f64 = p;
    for (0..d) |_| {
        exp_toks += pk;
        pk *= p;
    }
    return exp_toks;
}

pub fn expectedThroughput(ctrl: *const AdaptiveMtpController, p: f64, d: usize) f64 {
    return expectedTokens(p, d) / ctrl.ema_cost_ms[d];
}

pub fn observedStepCost(ctrl: *const AdaptiveMtpController, d: usize) f64 {
    return ctrl.ema_cost_ms[@min(d, MAX_DRAFT)];
}

pub fn updateStepCost(ctrl: *AdaptiveMtpController, drafted: usize, step_ms: f64) void {
    if (drafted == 0 or drafted > MAX_DRAFT) return;
    if (!std.math.isFinite(step_ms) or step_ms <= 0.1) return;

    if (!ctrl.calibrated) {
        const raw_scale = step_ms / @max(ctrl.ema_cost_ms[drafted], 0.1);
        const scale = @max(0.20, @min(5.0, raw_scale));
        for (1..MAX_DRAFT + 1) |k| {
            ctrl.ema_cost_ms[k] *= scale;
        }
        ctrl.calibrated = true;
        ctrl.cost_samples[drafted] = 1;
        return;
    }

    const cur = ctrl.ema_cost_ms[drafted];
    const clamped = @max(cur * 0.40, @min(cur * 2.50, step_ms));
    const eff_alpha: f64 = if (ctrl.cost_samples[drafted] == 0) 0.65 else ctrl.cost_alpha;
    ctrl.ema_cost_ms[drafted] = (1.0 - eff_alpha) * cur + eff_alpha * clamped;
    ctrl.cost_samples[drafted] += 1;

    // Gently enforce monotonicity on unmeasured neighbors without overriding observed slots
    var k: usize = drafted + 1;
    while (k <= MAX_DRAFT) : (k += 1) {
        const floor_v = ctrl.ema_cost_ms[k - 1] * 1.005;
        if (ctrl.cost_samples[k] == 0 and ctrl.ema_cost_ms[k] < floor_v) ctrl.ema_cost_ms[k] = floor_v;
    }
    var j: usize = drafted;
    while (j > 1) : (j -= 1) {
        const ceil_v = ctrl.ema_cost_ms[j] / 1.005;
        if (ctrl.cost_samples[j - 1] == 0 and ctrl.ema_cost_ms[j - 1] > ceil_v) ctrl.ema_cost_ms[j - 1] = ceil_v;
    }
}

pub fn observeWithLatency(ctrl: *AdaptiveMtpController, drafted: usize, accepted: usize, step_ms: f64) void {
    if (drafted == 0) return;
    ctrl.steps_sum_draft += drafted;
    ctrl.steps_count += 1;
    if (step_ms > 0.0) updateStepCost(ctrl, drafted, step_ms);
    if (!ctrl.enabled) return;

    const succ: f64 = @floatFromInt(accepted);
    const trials: f64 = @floatFromInt(if (accepted >= drafted) drafted else accepted + 1);
    ctrl.ema_succ = ctrl.decay * ctrl.ema_succ + succ;
    ctrl.ema_trials = ctrl.decay * ctrl.ema_trials + trials;

    const p = estimatedP(ctrl);
    var best_d: usize = ctrl.cur_draft;
    var best_score: f64 = expectedThroughput(ctrl, p, ctrl.cur_draft);
    const cur_thresh = best_score * 1.008;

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

pub fn observe(ctrl: *AdaptiveMtpController, drafted: usize, accepted: usize) void {
    observeWithLatency(ctrl, drafted, accepted, 0.0);
}

pub fn avgDraftLen(ctrl: *const AdaptiveMtpController) f64 {
    if (ctrl.steps_count == 0) return @floatFromInt(ctrl.cur_draft);
    return @as(f64, @floatFromInt(ctrl.steps_sum_draft)) / @as(f64, @floatFromInt(ctrl.steps_count));
}
