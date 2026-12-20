const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const cues = @import("think_cues.zig");

pub const SuppressReason = enum(u8) {
    none = 0,
    early_confident_exit = 1,
    meta_chatter_exit = 2,
    reverify_loop_exit = 3,
    ngram_loop_break = 4,
    soft_budget_exit = 5,
    hard_budget_cap = 6,
    answer_loop_break = 7,
    stall_early_pivot = 8,
};

pub fn reasonName(r: SuppressReason) []const u8 {
    return switch (r) {
        .none => "",
        .early_confident_exit => "early_confident_exit",
        .meta_chatter_exit => "meta_chatter_exit",
        .reverify_loop_exit => "reverify_loop_exit",
        .ngram_loop_break => "ngram_loop_break",
        .soft_budget_exit => "soft_budget_exit",
        .hard_budget_cap => "hard_budget_cap",
        .answer_loop_break => "answer_loop_break",
        .stall_early_pivot => "stall_early_pivot",
    };
}

pub const ThinkConfig = struct {
    enabled: bool = false,
    think_start_id: i32 = 248068,
    think_end_id: i32 = 248069,
    answer_stop_id: i32 = 248046,
    max_think_tokens: usize = 0, // 0 = auto from eff_max_tokens
    min_think_tokens: usize = 6,
    early_exit_gap: f32 = 4.6,
    para_exit_gap: f32 = 5.8,
    trivial_para_gap: f32 = 3.0,
    soft_budget_ratio: f32 = 0.75,
    soft_exit_gap: f32 = 6.5,
    max_reverify_after_ans: u8 = 1,
    ngram_repeat_limit: u8 = 8,
    suppress_meta_chatter: bool = true,
};

pub const NGRAM_N: usize = 16;
pub const NGRAM_LONG: usize = 24;
pub const ANS_NGRAM: usize = 32;
pub const HASH_SLOTS: usize = 2048; // power of 2, zero heap alloc (~20 KB total)
pub const TAIL_CAP: usize = 512;

pub const ThinkState = struct {
    cfg: ThinkConfig = .{},
    in_think: bool = false,
    think_tokens: usize = 0,
    hard_budget: usize = 0,
    soft_budget: usize = 0,
    suppressed: bool = false,
    reason: SuppressReason = .none,

    // Rolling token ring for high-precision degenerate repetition loop detection
    tok_ring: [NGRAM_LONG]i32 = .{0} ** NGRAM_LONG,
    tok_ring_len: usize = 0,
    hash_keys: [HASH_SLOTS]u32 = .{0} ** HASH_SLOTS,
    hash_counts: [HASH_SLOTS]u8 = .{0} ** HASH_SLOTS,
    long_keys: [HASH_SLOTS]u32 = .{0} ** HASH_SLOTS,
    long_counts: [HASH_SLOTS]u8 = .{0} ** HASH_SLOTS,
    dup16_streak: u16 = 0,
    dup16_total: u16 = 0,
    // Post-</think> answer-phase 32-gram exact repetition loop guard (reuses long_keys/counts table!)
    ans_ring: [ANS_NGRAM]i32 = .{0} ** ANS_NGRAM,
    ans_tokens: usize = 0,
    ans_dup32_streak: u16 = 0,
    ans_hash_cleared: bool = false,
    eff_max_tokens: usize = 0,
    in_tool_call: bool = false,

    // Rolling decoded UTF-8 text tail for zero-alloc boundary / discourse cues
    tail: [TAIL_CAP]u8 = undefined,
    tail_len: usize = 0,
    has_conclusion: bool = false,
    has_meta_chatter: bool = false,
    reverify_hits: u8 = 0,
    stall_cues: u16 = 0,
    last_reverify_tok: usize = 0,
    prev_was_newline: bool = false,
    at_sentence_end: bool = false,
    at_para_end: bool = false,
    grace_until_tok: usize = 0,
};

pub fn promptStartsInThink(prompt_tokens: []const i32, think_start_id: i32, think_end_id: i32) bool {
    if (think_start_id < 0 or think_end_id < 0 or prompt_tokens.len == 0) return false;
    const scan = @min(prompt_tokens.len, 4);
    var i: usize = prompt_tokens.len;
    while (i > prompt_tokens.len - scan) {
        i -= 1;
        if (prompt_tokens[i] == think_end_id) return false;
        if (prompt_tokens[i] == think_start_id) return true;
    }
    return false;
}

pub fn init(cfg: ThinkConfig, prompt_tokens: []const i32, eff_max_tokens: usize) ThinkState {
    const in_t = promptStartsInThink(prompt_tokens, cfg.think_start_id, cfg.think_end_id);
    const auto_hard: usize = if (eff_max_tokens > 8192) blk: {
        // Round-4 Zero-Token-Overhead: cap unbounded thinking at 10,240t so stalled Olympiad/Code spirals
        // NEVER burn 16,384t unclosed, preserving 6,144t headroom for final answer or compact Clean-KV pivot!
        break :blk @min(eff_max_tokens - 2048, 10240);
    } else if (eff_max_tokens > 4096) blk: {
        const res_u: usize = @min(eff_max_tokens / 4, 2048);
        break :blk eff_max_tokens - res_u;
    } else if (eff_max_tokens > 2048) blk: {
        const res_m: usize = @min(eff_max_tokens / 4, 1024);
        break :blk eff_max_tokens - res_m;
    } else if (eff_max_tokens > 416) blk: {
        const res_s: usize = @min(eff_max_tokens / 4, 384);
        break :blk @min(eff_max_tokens - res_s, 1152);
    } else if (eff_max_tokens > 32)
        eff_max_tokens - 16
    else
        eff_max_tokens;
    const hard_b: usize = if (cfg.max_think_tokens > 0)
        @min(cfg.max_think_tokens, if (eff_max_tokens > 32) eff_max_tokens - 16 else eff_max_tokens)
    else
        auto_hard;
    const soft_f: f32 = @as(f32, @floatFromInt(hard_b)) * cfg.soft_budget_ratio;
    const soft_raw: usize = @max(cfg.min_think_tokens + 8, @as(usize, @intFromFloat(soft_f)));
    const soft_b: usize = if (cfg.max_think_tokens == 0 and eff_max_tokens > 4096)
        @min(soft_raw, 6144)
    else
        soft_raw;

    return .{
        .cfg = cfg,
        .in_think = in_t,
        .hard_budget = hard_b,
        .soft_budget = @min(soft_b, hard_b),
        .eff_max_tokens = eff_max_tokens,
    };
}

/// Evaluate BEFORE committing `candidate_tok` at a step where `gap = top1_logit - think_end_logit`.
/// Returns the final token ID to emit (either `candidate_tok` unchanged or `cfg.think_end_id`).
pub fn decideToken(
    st: *ThinkState,
    candidate_tok: i32,
    think_end_gap: f32,
    tok_opt: ?*const tokenizer.Tokenizer,
) i32 {
    if (!st.in_think) return cues.checkAnswerRepetitionLoop(st, candidate_tok, tok_opt);

    // Natural exit by the model itself
    if (candidate_tok == st.cfg.think_end_id) {
        st.in_think = false;
        return candidate_tok;
    }

    if (!st.cfg.enabled) {
        st.think_tokens += 1;
        return candidate_tok;
    }

    // 1. Hard budget cap (guarantees answer_reserve tokens remain for final answer!)
    if (st.hard_budget > 0 and st.think_tokens >= st.hard_budget) {
        st.in_think = false;
        st.suppressed = true;
        st.reason = .hard_budget_cap;
        return st.cfg.think_end_id;
    }

    // 2. Check boundary-gated suppression signals (paused during active Global Context Review grace window)
    if (st.think_tokens >= st.cfg.min_think_tokens and st.think_tokens >= st.grace_until_tok and (st.at_sentence_end or st.at_para_end)) {
        // 2a. Meta-chatter / formatting agonizing exit (STRICTLY requires explicit conclusion -> 0 false kills on coding!)
        if (st.has_meta_chatter and st.has_conclusion and think_end_gap <= 5.5) {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .meta_chatter_exit;
            return st.cfg.think_end_id;
        }
        // 2b. Redundant re-verification / macro backtracking stall
        if (st.has_conclusion and ((st.think_tokens <= 2048 and st.reverify_hits > st.cfg.max_reverify_after_ans and think_end_gap <= 7.5) or
            (st.reverify_hits >= 5 and st.think_tokens >= 2048 and think_end_gap <= 7.0)))
        {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .reverify_loop_exit;
            return st.cfg.think_end_id;
        }
        // 2b2. Round-4/5 Early Stall Pivot: abort dead-end backtracking / cyclic tunnels at 5.1K-8.2K
        // (saving 5K-11K tokens while keeping 122t coding bug fixed and ngram_loop_break softened to 64/180!)
        if ((st.think_tokens >= 5120 and (st.stall_cues >= 16 or st.dup16_total >= 48)) or
            (st.think_tokens >= 8192 and (st.stall_cues >= 12 or st.reverify_hits >= 5 or (!st.has_conclusion and st.stall_cues >= 6))))
        {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .stall_early_pivot;
            return st.cfg.think_end_id;
        }
        // 2c. Model-intrinsic confident early exit at conclusion boundary
        const eff_gap = if (st.at_para_end) st.cfg.para_exit_gap else st.cfg.early_exit_gap;
        if (st.has_conclusion and think_end_gap <= eff_gap) {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .early_confident_exit;
            return st.cfg.think_end_id;
        }
        // 2d. Trivial query boundary exit (strictly bounded to genuinely short queries <= 128 think tokens!)
        const triv_gap = if (st.at_para_end) st.cfg.trivial_para_gap else 2.2;
        if (st.think_tokens >= 20 and st.think_tokens <= 128 and think_end_gap <= triv_gap) {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .early_confident_exit;
            return st.cfg.think_end_id;
        }
        // 2e. Soft budget graceful closure (linearly relaxes gap threshold between soft & hard budget)
        if (st.soft_budget > 0 and st.think_tokens >= st.soft_budget) {
            const span: f32 = @floatFromInt(@max(1, st.hard_budget - st.soft_budget));
            const prog: f32 = @min(1.0, @as(f32, @floatFromInt(st.think_tokens - st.soft_budget)) / span);
            const soft_thresh = st.cfg.soft_exit_gap + prog * 6.0;
            if (think_end_gap <= soft_thresh) {
                st.in_think = false;
                st.suppressed = true;
                st.reason = .soft_budget_exit;
                return st.cfg.think_end_id;
            }
        }
    }

    // 3. Observe candidate token into rolling N-gram loop detector & text cues
    const pos = st.tok_ring_len % NGRAM_LONG;
    st.tok_ring[pos] = candidate_tok;
    st.tok_ring_len += 1;
    st.think_tokens += 1;

    if (st.tok_ring_len >= NGRAM_N) {
        const h16 = cues.fnvHashRing(&st.tok_ring, st.tok_ring_len % NGRAM_LONG, NGRAM_N);
        const c16 = cues.hashTableBump(&st.hash_keys, &st.hash_counts, h16);
        if (c16 >= 2) {
            st.dup16_streak +|= 1;
            st.dup16_total +|= 1;
            if (st.dup16_streak >= 64 and st.dup16_total >= 180) {
                st.in_think = false;
                st.suppressed = true;
                st.reason = .ngram_loop_break;
                return st.cfg.think_end_id;
            }
        } else {
            st.dup16_streak = 0;
        }
    }
    if (st.tok_ring_len >= NGRAM_LONG) {
        const h24 = cues.fnvHashRing(&st.tok_ring, st.tok_ring_len % NGRAM_LONG, NGRAM_LONG);
        const c24 = cues.hashTableBump(&st.long_keys, &st.long_counts, h24);
        if (c24 >= st.cfg.ngram_repeat_limit) {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .ngram_loop_break;
            return st.cfg.think_end_id;
        }
    }

    if (tok_opt) |tok| {
        var piece_buf: [128]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&piece_buf);
        var tmp = std.ArrayList(u8).init(fba.allocator());
        tokenizer.decodeOneInto(tok, candidate_tok, &tmp) catch {};
        if (tmp.items.len > 0) {
            cues.appendTailBytes(st, tmp.items);
            cues.updateDiscourseCues(st, tmp.items);
        }
    }

    return candidate_tok;
}

/// Feed a decoded piece directly (used in CPU unit tests without requiring a full Tokenizer).
pub fn observePieceForTest(st: *ThinkState, tok_id: i32, piece: []const u8, think_end_gap: f32) i32 {
    const out = decideToken(st, tok_id, think_end_gap, null);
    if (out == tok_id and st.in_think) {
        cues.appendTailBytes(st, piece);
        cues.updateDiscourseCues(st, piece);
    }
    return out;
}
