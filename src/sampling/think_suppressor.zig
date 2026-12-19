const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");

pub const SuppressReason = enum(u8) {
    none = 0,
    early_confident_exit = 1,
    meta_chatter_exit = 2,
    reverify_loop_exit = 3,
    ngram_loop_break = 4,
    soft_budget_exit = 5,
    hard_budget_cap = 6,
    answer_loop_break = 7,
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

const NGRAM_N: usize = 16;
const NGRAM_LONG: usize = 24;
const ANS_NGRAM: usize = 32;
const HASH_SLOTS: usize = 2048; // power of 2, zero heap alloc (~20 KB total)
const TAIL_CAP: usize = 512;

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
    const auto_hard: usize = if (eff_max_tokens > 4096) blk: {
        // Unconstrained mode: reserve 2048 answer tokens so long coding/math answers never truncate mid-code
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
    };
}

fn fnvHashRing(ring: *const [NGRAM_LONG]i32, end_idx: usize, count: usize) u32 {
    var h: u64 = 14695981039346656037;
    var k: usize = 0;
    while (k < count) : (k += 1) {
        const pos = (end_idx + NGRAM_LONG - count + k) % NGRAM_LONG;
        const v: u64 = @bitCast(@as(i64, ring[pos]));
        h ^= v;
        h *%= 1099511628211;
    }
    const folded: u32 = @truncate(h ^ (h >> 32));
    return if (folded == 0) 1 else folded;
}

fn fnvHashRing32(ring: *const [ANS_NGRAM]i32, end_idx: usize) u32 {
    var h: u64 = 14695981039346656037;
    var k: usize = 0;
    while (k < ANS_NGRAM) : (k += 1) {
        const pos = (end_idx + k) % ANS_NGRAM;
        const v: u64 = @bitCast(@as(i64, ring[pos]));
        h ^= v;
        h *%= 1099511628211;
    }
    const folded: u32 = @truncate(h ^ (h >> 32));
    return if (folded == 0) 1 else folded;
}

fn checkAnswerRepetitionLoop(
    st: *ThinkState,
    candidate_tok: i32,
    tok_opt: ?*const tokenizer.Tokenizer,
) i32 {
    if (!st.cfg.enabled) return candidate_tok;
    const stop_id: i32 = if (tok_opt) |t|
        (if (t.im_end_id >= 0) t.im_end_id else t.eos_id)
    else
        st.cfg.answer_stop_id;
    if (candidate_tok == stop_id) return candidate_tok;
    if (tok_opt) |t| {
        if (candidate_tok == t.eos_id) return candidate_tok;
    }
    if (!st.ans_hash_cleared) {
        st.long_keys = .{0} ** HASH_SLOTS;
        st.long_counts = .{0} ** HASH_SLOTS;
        st.ans_hash_cleared = true;
    }
    st.ans_ring[st.ans_tokens % ANS_NGRAM] = candidate_tok;
    st.ans_tokens += 1;
    if (st.ans_tokens >= ANS_NGRAM) {
        const h32 = fnvHashRing32(&st.ans_ring, st.ans_tokens % ANS_NGRAM);
        const c32 = hashTableBump(&st.long_keys, &st.long_counts, h32);
        if (c32 >= 2) {
            st.ans_dup32_streak +|= 1;
        } else {
            st.ans_dup32_streak = 0;
        }
        if (st.ans_tokens >= 640 and (c32 >= 8 or st.ans_dup32_streak >= 96)) {
            st.suppressed = true;
            st.reason = .answer_loop_break;
            return stop_id;
        }
    }
    return candidate_tok;
}

fn hashTableBump(keys: *[HASH_SLOTS]u32, counts: *[HASH_SLOTS]u8, key: u32) u8 {
    var slot: usize = @intCast(key & (HASH_SLOTS - 1));
    for (0..16) |_| {
        if (keys[slot] == 0) {
            keys[slot] = key;
            counts[slot] = 1;
            return 1;
        }
        if (keys[slot] == key) {
            if (counts[slot] < 255) counts[slot] += 1;
            return counts[slot];
        }
        slot = (slot + 1) & (HASH_SLOTS - 1);
    }
    // Overwrite oldest slot on probe overflow so long traces keep detecting recent loops!
    const evict: usize = @intCast(key & (HASH_SLOTS - 1));
    keys[evict] = key;
    counts[evict] = 1;
    return 1;
}

fn asciiContainsInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        var matched = true;
        for (0..needle.len) |j| {
            if (std.ascii.toLower(haystack[i + j]) != std.ascii.toLower(needle[j])) {
                matched = false;
                break;
            }
        }
        if (matched) return true;
    }
    return false;
}

fn appendTailBytes(st: *ThinkState, piece: []const u8) void {
    if (piece.len == 0) return;
    if (piece.len >= TAIL_CAP) {
        @memcpy(st.tail[0..TAIL_CAP], piece[piece.len - TAIL_CAP ..]);
        st.tail_len = TAIL_CAP;
        return;
    }
    if (st.tail_len + piece.len > TAIL_CAP) {
        const keep = TAIL_CAP / 2;
        const drop = st.tail_len - keep;
        std.mem.copyForwards(u8, st.tail[0..keep], st.tail[drop..st.tail_len]);
        st.tail_len = keep;
    }
    @memcpy(st.tail[st.tail_len .. st.tail_len + piece.len], piece);
    st.tail_len += piece.len;
}

fn updateDiscourseCues(st: *ThinkState, new_piece: []const u8) void {
    if (new_piece.len == 0) return;
    const prev_nl = st.prev_was_newline;
    const last_b = new_piece[new_piece.len - 1];
    const has_double_nl = std.mem.indexOf(u8, new_piece, "\n\n") != null or
        (prev_nl and new_piece[0] == '\n');
    st.at_para_end = has_double_nl;
    st.at_sentence_end = has_double_nl or last_b == '\n' or last_b == '.' or last_b == '!' or last_b == '?' or
        std.mem.endsWith(u8, new_piece, "。") or
        std.mem.endsWith(u8, new_piece, "！") or
        std.mem.endsWith(u8, new_piece, "？");
    st.prev_was_newline = (last_b == '\n');

    const win_len = @min(st.tail_len, 192);
    const win = st.tail[st.tail_len - win_len .. st.tail_len];

    if (!st.has_conclusion) {
        const conc_cues = [_][]const u8{
            "the answer is",         "answer is ",         "so the answer",     "final answer",
            "therefore, the answer", "\\boxed{",           "correct option is", "correct answer is",
            "the answer:",           "answer:",            "just answer",       "matches option",
            "so answer",             "答案是",          "因此选",         "所以选",
            // Agentic tool-calling & coding completion cues
            "let's call",            "we should call",     "call the function", "we can call",
            "no relevant tool",      "no matching tool",   "none of the tools", "no suitable tool",
            "ready to write",        "all parameters are", "implementation is",
        };
        for (conc_cues) |cue| {
            if (asciiContainsInsensitive(win, cue)) {
                st.has_conclusion = true;
                break;
            }
        }
    }

    if (st.cfg.suppress_meta_chatter and !st.has_meta_chatter) {
        const meta_cues = [_][]const u8{
            "format:",              "formatting:",           "use markdown",
            "keep it concise",      "brief intro",           "i should respond",
            "i should explain",     "answer in chinese",     "just answer directly",
            "simple factual",       "simple request",        "provide explanation",
            "could be overkill",    "what's most useful",    "keep prose tight",
            "respond warmly",       "offer to help",         "straightforward question",
            "simple question",      "directly answer",
            // Agentic & coding meta-chatter cues
                  "none of the available",
            "no tool is needed",    "no function is needed", "not relevant to any",
            "let me write a clean", "keep the code",
        };
        for (meta_cues) |cue| {
            if (asciiContainsInsensitive(win, cue)) {
                st.has_meta_chatter = true;
                break;
            }
        }
    }

    if (st.think_tokens >= st.last_reverify_tok + 12) {
        const tail_small = st.tail[st.tail_len - @min(st.tail_len, 48) .. st.tail_len];
        const rev_cues = [_][]const u8{
            "wait,",         "wait —",       "hold on",
            "let me double", "let me recheck", "let me verify",
            "let me check",  "actually, let",  "double-check",
            "double check",  "re-verify",
        };
        for (rev_cues) |cue| {
            if (asciiContainsInsensitive(tail_small, cue)) {
                if (st.stall_cues < 65535) st.stall_cues += 1;
                if (st.has_conclusion and st.reverify_hits < 255) st.reverify_hits += 1;
                st.last_reverify_tok = st.think_tokens;
                break;
            }
        }
    }
}

/// Evaluate BEFORE committing `candidate_tok` at a step where `gap = top1_logit - think_end_logit`.
/// Returns the final token ID to emit (either `candidate_tok` unchanged or `cfg.think_end_id`).
pub fn decideToken(
    st: *ThinkState,
    candidate_tok: i32,
    think_end_gap: f32,
    tok_opt: ?*const tokenizer.Tokenizer,
) i32 {
    if (!st.in_think) return checkAnswerRepetitionLoop(st, candidate_tok, tok_opt);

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
        // 2a. Meta-chatter / formatting agonizing exit (only on short queries or after explicit conclusion)
        if (st.has_meta_chatter and (st.think_tokens <= 384 or st.has_conclusion) and (think_end_gap <= 7.5 or st.has_conclusion or st.think_tokens >= 22)) {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .meta_chatter_exit;
            return st.cfg.think_end_id;
        }
        // 2b. Redundant re-verification / macro backtracking stall (relaxed on long hard derivations > 1024t)
        if ((st.has_conclusion and ((st.think_tokens <= 1024 and st.reverify_hits > st.cfg.max_reverify_after_ans and think_end_gap <= 7.0) or
            (st.reverify_hits >= 8 and st.think_tokens >= 1024 and think_end_gap <= 6.5))) or
            (st.think_tokens >= 6144 and st.stall_cues >= 24 and think_end_gap <= 9.5))
        {
            st.in_think = false;
            st.suppressed = true;
            st.reason = .reverify_loop_exit;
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
        const h16 = fnvHashRing(&st.tok_ring, st.tok_ring_len % NGRAM_LONG, NGRAM_N);
        const c16 = hashTableBump(&st.hash_keys, &st.hash_counts, h16);
        if (c16 >= 2) {
            st.dup16_streak +|= 1;
            st.dup16_total +|= 1;
            if (st.dup16_streak >= 48 and st.dup16_total >= 140) {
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
        const h24 = fnvHashRing(&st.tok_ring, st.tok_ring_len % NGRAM_LONG, NGRAM_LONG);
        const c24 = hashTableBump(&st.long_keys, &st.long_counts, h24);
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
            appendTailBytes(st, tmp.items);
            updateDiscourseCues(st, tmp.items);
        }
    }

    return candidate_tok;
}

/// Feed a decoded piece directly (used in CPU unit tests without requiring a full Tokenizer).
pub fn observePieceForTest(st: *ThinkState, tok_id: i32, piece: []const u8, think_end_gap: f32) i32 {
    const out = decideToken(st, tok_id, think_end_gap, null);
    if (out == tok_id and st.in_think) {
        appendTailBytes(st, piece);
        updateDiscourseCues(st, piece);
    }
    return out;
}
