const std = @import("std");

/// Adaptive MTP Speculative Draft-Length Controller.
///
/// Uses a scale-invariant geometric-survival MLE with exponential decay:
///   - On each verify step proposing `k` draft tokens with `accepted` matches:
///     * successes = accepted
///     * trials    = if (accepted == k) k else accepted + 1
///   - Estimates single-token acceptance probability `p_hat = ema_succ / ema_trials`.
///   - Evaluates exact expected throughput E[tokens(p_hat, d)] / step_cost(d) across
///     `d in [min_draft .. max_draft]` and picks the throughput-maximizing draft length!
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

    // Empirical V5 per-step latency profiles on Tesla V100 (ms for draft = 1..5)
    pub const QWEN4_V100_COSTS = [6]f64{ 16.0, 17.5, 18.8, 20.0, 21.2, 23.4 };
    pub const QWEN38_V100_COSTS = [6]f64{ 13.0, 14.5, 16.0, 17.5, 19.2, 21.0 };

    pub fn init(enabled: bool, max_draft: usize, is_qwen4: bool) AdaptiveMtpController {
        const clamped_max = @max(@as(usize, 1), @min(@as(usize, 5), max_draft));
        // Allow scaling down to 2 (or 1 if max_draft == 1) when acceptance drops steeply
        const min_d: usize = if (clamped_max >= 3) 2 else clamped_max;
        // Optimistic prior p_0 = 2.6 / 3.0 = 0.867 so high-acceptance prompts stay at max_draft from step 0!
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

    pub fn nextDraft(self: *const AdaptiveMtpController, rem_after_cur: usize) usize {
        const cap = if (self.enabled) self.cur_draft else self.max_draft;
        return @min(cap, rem_after_cur);
    }

    pub fn estimatedP(self: *const AdaptiveMtpController) f64 {
        if (self.ema_trials <= 0.0) return 0.85;
        return @max(0.0, @min(0.995, self.ema_succ / self.ema_trials));
    }

    pub fn expectedThroughput(self: *const AdaptiveMtpController, p: f64, d: usize) f64 {
        var exp_toks: f64 = 1.0; // bonus/verified token always emitted
        var pk: f64 = p;
        for (0..d) |_| {
            exp_toks += pk;
            pk *= p;
        }
        return exp_toks / self.step_costs_ms[d];
    }

    pub fn observe(self: *AdaptiveMtpController, drafted: usize, accepted: usize) void {
        if (drafted == 0) return;
        self.steps_sum_draft += drafted;
        self.steps_count += 1;
        if (!self.enabled) return;

        const succ: f64 = @floatFromInt(accepted);
        const trials: f64 = @floatFromInt(if (accepted >= drafted) drafted else accepted + 1);
        self.ema_succ = self.decay * self.ema_succ + succ;
        self.ema_trials = self.decay * self.ema_trials + trials;

        const p = self.estimatedP();
        var best_d: usize = self.cur_draft;
        var best_score: f64 = self.expectedThroughput(p, self.cur_draft);
        // Tiny 0.5% hysteresis bonus on current length avoids oscillation near crossover points
        const cur_thresh = best_score * 1.005;

        var d: usize = self.min_draft;
        while (d <= self.max_draft) : (d += 1) {
            if (d == self.cur_draft) continue;
            const sc = self.expectedThroughput(p, d);
            if (sc > cur_thresh and sc > best_score) {
                best_score = sc;
                best_d = d;
            }
        }
        self.cur_draft = best_d;
    }

    pub fn avgDraftLen(self: *const AdaptiveMtpController) f64 {
        if (self.steps_count == 0) return @floatFromInt(self.cur_draft);
        return @as(f64, @floatFromInt(self.steps_sum_draft)) / @as(f64, @floatFromInt(self.steps_count));
    }
};
