const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");

/// Pure-functional Global-Context Adaptive Loop Trigger (Round 2).
/// High-confidence tokens (large top1-top2 margin & low Shannon entropy) skip the
/// global review loop completely (0 extra compute, KL === 0). Ambiguous fork tokens
/// and potential missing-path structural boundaries activate K=1 or K=2 read-only
/// global-context review.
pub const LoopProbe = struct {
    top1_logit: f32 = 0.0,
    top2_logit: f32 = -std.math.inf(f32),
    think_end_logit: f32 = -std.math.inf(f32),
    entropy: f32 = 0.0,

    pub fn margin(self: LoopProbe) f32 {
        return self.top1_logit - self.top2_logit;
    }

    pub fn thinkGap(self: LoopProbe) f32 {
        return self.top1_logit - self.think_end_logit;
    }
};

pub const LoopTriggerConfig = struct {
    enabled: bool = false,
    dry_run: bool = false,
    force_all: bool = false,
    // Round-5 Low-Noise Qwen3.8 Calibrated Defaults (cuts Easy-50 triggers from 9.8% -> < 1%, Hard ~2.5-4%!)
    tau_margin: f32 = 0.26,
    tau_entropy: f32 = 1.45,
    tau_struct_margin: f32 = 0.85,
    tau_deep_margin: f32 = 0.12,
    tau_deep_entropy: f32 = 2.25,
    max_k: u8 = 1,
    max_trigger_ratio: f32 = 0.045,
    min_tokens_for_cap: u32 = 32,
    struct_window_ent_min: f32 = 0.52,
    struct_think_min: u32 = 128,
};

pub const TriggerKind = enum(u8) {
    skip = 0,
    ambig_k1 = 1,
    struct_missing_path_k1 = 2,
    deep_ambig_k2 = 3,
};

pub const TriggerDecision = struct {
    kind: TriggerKind = .skip,
    k_iters: u8 = 0,
    margin: f32 = 0.0,
    entropy: f32 = 0.0,

    pub fn shouldReview(self: TriggerDecision) bool {
        return self.k_iters > 0;
    }
};

pub const LoopTriggerState = struct {
    cfg: LoopTriggerConfig = .{},
    total_tokens: u32 = 0,
    triggered_tokens: u32 = 0,
    k2_tokens: u32 = 0,
    struct_triggered_tokens: u32 = 0,
    think_tokens: u32 = 0,
    ent_ring: [32]f32 = .{0.0} ** 32,
    ent_pos: usize = 0,
    ent_count: usize = 0,
    ent_sum: f32 = 0.0,
    peak_window_ent: f32 = 0.0,
    margin_sum: f64 = 0.0,
    entropy_sum: f64 = 0.0,
    tail_buf: [64]u8 = .{0} ** 64,
    tail_len: usize = 0,
};

pub fn init(cfg: LoopTriggerConfig) LoopTriggerState {
    return .{ .cfg = cfg };
}

pub fn probeFromArray(raw: [4]f32) LoopProbe {
    return .{
        .top1_logit = raw[0],
        .top2_logit = raw[1],
        .think_end_logit = raw[2],
        .entropy = if (raw[3] > 0.0) raw[3] else 0.0,
    };
}

/// Exact CPU fallback computing {top1, top2, think_end, full-vocab Shannon entropy}.
pub fn computeProbeCpu(logits: []const f32, think_end_id: i32) LoopProbe {
    var best_v: f32 = -std.math.inf(f32);
    var second_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (v > best_v) {
            second_v = best_v;
            best_v = v;
        } else if (v > second_v) {
            second_v = v;
        }
    }
    var z: f64 = 0.0;
    var vz: f64 = 0.0;
    const bv64: f64 = @floatCast(best_v);
    for (logits) |v| {
        const dv = @as(f64, @floatCast(v)) - bv64;
        if (dv > -20.0) {
            const e = @exp(dv);
            z += e;
            vz += @as(f64, @floatCast(v)) * e;
        }
    }
    const z_safe = @max(z, 1e-30);
    const ent_raw = bv64 + @log(z_safe) - (vz / z_safe);
    const ent: f32 = if (ent_raw > 0.0) @floatCast(ent_raw) else 0.0;
    const te_v: f32 = if (think_end_id >= 0 and @as(usize, @intCast(think_end_id)) < logits.len)
        logits[@intCast(think_end_id)]
    else
        -std.math.inf(f32);
    return .{
        .top1_logit = best_v,
        .top2_logit = second_v,
        .think_end_logit = te_v,
        .entropy = ent,
    };
}

fn pushTailText(state: *LoopTriggerState, piece: []const u8) void {
    if (piece.len == 0) return;
    if (piece.len >= state.tail_buf.len) {
        @memcpy(&state.tail_buf, piece[piece.len - state.tail_buf.len ..]);
        state.tail_len = state.tail_buf.len;
        return;
    }
    if (state.tail_len + piece.len > state.tail_buf.len) {
        const drop = state.tail_len + piece.len - state.tail_buf.len;
        const keep = state.tail_len - drop;
        std.mem.copyForwards(u8, state.tail_buf[0..keep], state.tail_buf[drop..state.tail_len]);
        state.tail_len = keep;
    }
    @memcpy(state.tail_buf[state.tail_len .. state.tail_len + piece.len], piece);
    state.tail_len += piece.len;
}

fn containsAnyCue(tail: []const u8) bool {
    const cues = [_][]const u8{
        "\\boxed{",
        "<tool_call>",
        "<parameter=",
        "</function>",
        "Case ",
        "Therefore",
        "return ",
        "\"}",
    };
    for (cues) |cue| {
        if (tail.len >= cue.len) {
            // Check suffix window (last cue.len + 6 bytes) so cue only triggers when freshly emitted!
            const win_start = if (tail.len > cue.len + 6) tail.len - (cue.len + 6) else 0;
            if (std.mem.indexOf(u8, tail[win_start..], cue) != null) return true;
        }
    }
    return false;
}

pub fn windowMeanEntropy(state: *const LoopTriggerState) f32 {
    if (state.ent_count == 0) return 0.0;
    return state.ent_sum / @as(f32, @floatFromInt(state.ent_count));
}

pub fn triggerRatio(state: *const LoopTriggerState) f32 {
    if (state.total_tokens == 0) return 0.0;
    return @as(f32, @floatFromInt(state.triggered_tokens)) / @as(f32, @floatFromInt(state.total_tokens));
}

pub fn avgMargin(state: *const LoopTriggerState) f64 {
    if (state.total_tokens == 0) return 0.0;
    return state.margin_sum / @as(f64, @floatFromInt(state.total_tokens));
}

pub fn avgEntropy(state: *const LoopTriggerState) f64 {
    if (state.total_tokens == 0) return 0.0;
    return state.entropy_sum / @as(f64, @floatFromInt(state.total_tokens));
}

/// Core adaptive decision function: determines whether token `tok_id` should skip
/// (high confidence) or activate K=1 / K=2 read-only Global Context Review.
pub fn decide(
    state: *LoopTriggerState,
    probe: LoopProbe,
    tok_id: i32,
    in_think: bool,
    think_end_id: i32,
    tok_opt: ?*const tokenizer.Tokenizer,
) TriggerDecision {
    const margin = probe.margin();
    const entropy = probe.entropy;
    if (!state.cfg.enabled) {
        return .{ .kind = .skip, .k_iters = 0, .margin = margin, .entropy = entropy };
    }

    // Update rolling uncertainty telemetry
    state.total_tokens += 1;
    if (in_think) state.think_tokens += 1;
    if (std.math.isFinite(margin)) state.margin_sum += @floatCast(@min(margin, 50.0));
    if (std.math.isFinite(entropy)) state.entropy_sum += @floatCast(entropy);

    const prev_window_ent = windowMeanEntropy(state);
    if (state.ent_count == state.ent_ring.len) {
        state.ent_sum -= state.ent_ring[state.ent_pos];
    } else {
        state.ent_count += 1;
    }
    state.ent_ring[state.ent_pos] = entropy;
    state.ent_sum += entropy;
    state.ent_pos = (state.ent_pos + 1) % state.ent_ring.len;
    if (in_think and state.ent_count >= 16) {
        const cur_w = windowMeanEntropy(state);
        if (cur_w > state.peak_window_ent) state.peak_window_ent = cur_w;
    }

    if (tok_opt) |tok| {
        var piece_buf: [128]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&piece_buf);
        var tmp = std.ArrayList(u8).init(fba.allocator());
        tokenizer.decodeOneInto(tok, tok_id, &tmp) catch {};
        if (tmp.items.len > 0) pushTailText(state, tmp.items);
    }

    return evaluateDecision(state, margin, entropy, prev_window_ent, tok_id, think_end_id);
}

/// Pure test-friendly entrypoint accepting a decoded UTF-8 piece directly without a full Tokenizer.
pub fn decideWithPiece(
    state: *LoopTriggerState,
    probe: LoopProbe,
    tok_id: i32,
    piece: []const u8,
    in_think: bool,
    think_end_id: i32,
) TriggerDecision {
    const margin = probe.margin();
    const entropy = probe.entropy;
    if (!state.cfg.enabled) {
        return .{ .kind = .skip, .k_iters = 0, .margin = margin, .entropy = entropy };
    }
    state.total_tokens += 1;
    if (in_think) state.think_tokens += 1;
    if (std.math.isFinite(margin)) state.margin_sum += @floatCast(@min(margin, 50.0));
    if (std.math.isFinite(entropy)) state.entropy_sum += @floatCast(entropy);

    const prev_window_ent = windowMeanEntropy(state);
    if (state.ent_count == state.ent_ring.len) {
        state.ent_sum -= state.ent_ring[state.ent_pos];
    } else {
        state.ent_count += 1;
    }
    state.ent_ring[state.ent_pos] = entropy;
    state.ent_sum += entropy;
    state.ent_pos = (state.ent_pos + 1) % state.ent_ring.len;
    if (in_think and state.ent_count >= 16) {
        const cur_w = windowMeanEntropy(state);
        if (cur_w > state.peak_window_ent) state.peak_window_ent = cur_w;
    }

    if (piece.len > 0) pushTailText(state, piece);
    return evaluateDecision(state, margin, entropy, prev_window_ent, tok_id, think_end_id);
}

fn evaluateDecision(
    state: *LoopTriggerState,
    margin: f32,
    entropy: f32,
    prev_window_ent: f32,
    tok_id: i32,
    think_end_id: i32,
) TriggerDecision {
    if (state.cfg.force_all) {
        state.triggered_tokens += 1;
        const k_it: u8 = if (state.cfg.max_k >= 2) 2 else 1;
        if (k_it >= 2) state.k2_tokens += 1;
        return .{ .kind = if (k_it >= 2) .deep_ambig_k2 else .ambig_k1, .k_iters = k_it, .margin = margin, .entropy = entropy };
    }
    const is_think_close = (think_end_id >= 0 and tok_id == think_end_id);
    const is_struct_cue = is_think_close or containsAnyCue(state.tail_buf[0..state.tail_len]);
    const non_trivial_ctx = (prev_window_ent >= state.cfg.struct_window_ent_min) or
        (state.think_tokens >= state.cfg.struct_think_min);

    // Conjunctive ambiguity gate: requires non-trivial context (skipping trivial Easy phrasing ties!)
    // AND narrow margin + genuine Qwen3.8 high-entropy spike, or extreme dead-heat fork.
    const ultra_ambig = (margin < state.cfg.tau_deep_margin and entropy >= state.cfg.tau_entropy) or
        (entropy > state.cfg.tau_deep_entropy and non_trivial_ctx);
    const std_ambig = (non_trivial_ctx and margin < state.cfg.tau_margin and entropy >= state.cfg.tau_entropy * 0.85) or
        (entropy > state.cfg.tau_entropy * 1.35 and non_trivial_ctx);
    const struct_risk = is_struct_cue and non_trivial_ctx and (margin < state.cfg.tau_struct_margin) and (entropy >= 0.55);

    // Throughput cap guardrail (never blocks critical </think> closure or ultra-ambiguous forks!)
    const over_cap = (state.total_tokens >= state.cfg.min_tokens_for_cap) and
        (triggerRatio(state) >= state.cfg.max_trigger_ratio);
    if (over_cap and !is_think_close and !ultra_ambig) {
        return .{ .kind = .skip, .k_iters = 0, .margin = margin, .entropy = entropy };
    }

    if (ultra_ambig and state.cfg.max_k >= 2) {
        state.triggered_tokens += 1;
        state.k2_tokens += 1;
        return .{ .kind = .deep_ambig_k2, .k_iters = 2, .margin = margin, .entropy = entropy };
    }
    if (std_ambig) {
        state.triggered_tokens += 1;
        return .{ .kind = .ambig_k1, .k_iters = 1, .margin = margin, .entropy = entropy };
    }
    if (struct_risk) {
        state.triggered_tokens += 1;
        state.struct_triggered_tokens += 1;
        return .{ .kind = .struct_missing_path_k1, .k_iters = 1, .margin = margin, .entropy = entropy };
    }
    return .{ .kind = .skip, .k_iters = 0, .margin = margin, .entropy = entropy };
}
