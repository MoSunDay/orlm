const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const types = @import("types.zig");

pub const MuseThinkConfig = struct {
    enabled: bool = false,
    eom_token_id: i32 = 200007,
    eot_token_id: i32 = 200008,
    start_token_id: i32 = 200022,
    message_token_id: i32 = 200023,
    max_think_tokens: usize = 0, // 0 = auto from eff_max_tokens
    min_think_tokens: usize = 6,
    early_exit_gap: f32 = 4.6,
    para_exit_gap: f32 = 5.8,
    trivial_para_gap: f32 = 3.2,
    soft_budget_ratio: f32 = 0.75,
    soft_exit_gap: f32 = 6.5,
    max_reverify_after_ans: u8 = 1,
    ngram_repeat_limit: u8 = 8,
    suppress_meta_chatter: bool = true,
};

pub const MusePhase = enum(u8) { header = 0, in_think = 1, in_answer = 2 };

const NGRAM_N: usize = 16;
const NGRAM_LONG: usize = 24;
const ANS_NGRAM: usize = 32;
const HASH_SLOTS: usize = 2048;
const TAIL_CAP: usize = 512;
const HDR_CAP: usize = 64;

pub const MuseThinkState = struct {
    cfg: MuseThinkConfig = .{},
    phase: MusePhase = .header,
    think_tokens: usize = 0,
    hard_budget: usize = 0,
    soft_budget: usize = 0,
    eff_max_tokens: usize = 0,
    suppressed: bool = false,
    reason: types.MuseSuppressReason = .none,
    forced_eom_count: u8 = 0,

    // Channel header accumulator (between `<|start|>assistant` and `<|message|>`)
    hdr_buf: [HDR_CAP]u8 = undefined,
    hdr_len: usize = 0,

    // Zero-alloc rolling token rings & open-addressed hash tables
    tok_ring: [NGRAM_LONG]i32 = .{0} ** NGRAM_LONG,
    tok_ring_len: usize = 0,
    hash_keys: [HASH_SLOTS]u32 = .{0} ** HASH_SLOTS,
    hash_counts: [HASH_SLOTS]u8 = .{0} ** HASH_SLOTS,
    long_keys: [HASH_SLOTS]u32 = .{0} ** HASH_SLOTS,
    long_counts: [HASH_SLOTS]u8 = .{0} ** HASH_SLOTS,
    dup16_streak: u16 = 0,
    dup16_total: u16 = 0,

    // Answer-phase 32-gram exact repetition loop guard (reuses long_keys/counts!)
    ans_ring: [ANS_NGRAM]i32 = .{0} ** ANS_NGRAM,
    ans_tokens: usize = 0,
    ans_dup32_streak: u16 = 0,
    ans_hash_cleared: bool = false,
    in_tool_call: bool = false,

    // Rolling UTF-8 discourse tail
    tail: [TAIL_CAP]u8 = undefined,
    tail_len: usize = 0,
    has_conclusion: bool = false,
    has_meta_chatter: bool = false,
    meta_hits: u16 = 0,
    done_hits: u8 = 0,
    last_meta_tok: usize = 0,
    reverify_hits: u8 = 0,
    stall_cues: u16 = 0,
    last_reverify_tok: usize = 0,
    prev_was_newline: bool = false,
    at_sentence_end: bool = false,
    at_para_end: bool = false,
};

pub fn init(cfg: MuseThinkConfig, eff_max_tokens: usize) MuseThinkState {
    const auto_hard: usize = if (eff_max_tokens > 8192)
        @min(eff_max_tokens - 2048, 10240)
    else if (eff_max_tokens > 4096)
        eff_max_tokens - @min(eff_max_tokens / 4, 2048)
    else if (eff_max_tokens > 2048)
        eff_max_tokens - @min(eff_max_tokens / 4, 1024)
    else if (eff_max_tokens > 416)
        @min(eff_max_tokens - @min(eff_max_tokens / 4, 384), 1152)
    else if (eff_max_tokens > 64)
        eff_max_tokens - @max(@as(usize, 32), eff_max_tokens / 4)
    else if (eff_max_tokens > 24)
        eff_max_tokens - 16
    else
        eff_max_tokens;
    const hard_b: usize = if (cfg.max_think_tokens > 0)
        @min(cfg.max_think_tokens, if (eff_max_tokens > 32) eff_max_tokens - 16 else eff_max_tokens)
    else
        auto_hard;
    const soft_raw: usize = @max(cfg.min_think_tokens + 8, @as(usize, @intFromFloat(@as(f32, @floatFromInt(hard_b)) * cfg.soft_budget_ratio)));
    const soft_b: usize = if (cfg.max_think_tokens == 0 and eff_max_tokens > 4096) @min(soft_raw, 6144) else soft_raw;
    return .{ .cfg = cfg, .phase = .header, .hard_budget = hard_b, .soft_budget = @min(soft_b, hard_b), .eff_max_tokens = eff_max_tokens };
}

pub fn computeEomGap(cand_ids: []const i32, unary: []const f32, eom_id: i32) f32 {
    if (cand_ids.len == 0 or cand_ids.len != unary.len) return 99.0;
    var top_u: f32 = -1e30;
    var eom_u: f32 = -1e30;
    var found = false;
    for (cand_ids, unary) |cid, u| {
        if (u > top_u) top_u = u;
        if (cid == eom_id) {
            eom_u = u;
            found = true;
        }
    }
    return if (found) @max(0.0, top_u - eom_u) else 99.0;
}

fn fnvHashRing(ring: []const i32, end_idx: usize, count: usize) u32 {
    var h: u64 = 14695981039346656037;
    for (0..count) |k| {
        const pos = (end_idx + ring.len - count + k) % ring.len;
        h ^= @as(u64, @bitCast(@as(i64, ring[pos])));
        h *%= 1099511628211;
    }
    const folded: u32 = @truncate(h ^ (h >> 32));
    return if (folded == 0) 1 else folded;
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

const CONC_CUES = "the answer is|answer is |so the answer|final answer|therefore, the answer|\\boxed{|correct option is|correct answer is|the answer:|answer:|just answer|matches option|so answer|final integer answer:|答案是|最终答案|因此选|所以选|结果为|let's call|we should call|call the function|we can call|no relevant tool|no matching tool|none of the tools|no suitable tool|ready to write|all parameters are|implementation is";
const META_CUES = "format:|formatting:|use markdown|keep it concise|brief intro|i should respond|i should explain|answer in chinese|answer chinese|ensure language chinese|user language chinese|use chinese punctuation|just answer directly|simple factual|simple request|provide explanation|could be overkill|what's most useful|keep prose tight|respond warmly|offer to help|straightforward question|simple question|directly answer|none of the available|no tool is needed|no function is needed|not relevant to any|no policy issues|no disallowed content|friendly tone|respond helpfully|probably format nice|ensure formatting clear|probably use bullet|make final answer bold|probably use latex|add formula in latex|use headings|use simple language|keep length moderate|no extra fluff|make final output concise|probably user expects|answer straightforward|probably no trick|might be trick|user likely testing|ensure pep8|use python style|not overcomplicate|not overly long|make steps numbered|probably keep simple|make code clean|answer accordingly|ensure clarity";
const DONE_CUES = "probably done.|done.\n|deliver.|deliver final|provide final.|proceed.|that's clean.|probably that's it.|let's answer.|ok produce final|add final answer|ensure final answer|make final answer";
const REV_CUES = "wait,|wait —|hold on|let me double|let me recheck|let me verify|let me check|let's double|let's check|let's verify|check:|verify:|actually, let|double-check|double check|re-verify|验证一下|再检查|验算";

fn containsAnyPipeCue(haystack: []const u8, pipe_list: []const u8) bool {
    var it = std.mem.splitScalar(u8, pipe_list, '|');
    while (it.next()) |cue| {
        if (cue.len > 0 and asciiContainsInsensitive(haystack, cue)) return true;
    }
    return false;
}

fn appendTailBytes(st: *MuseThinkState, piece: []const u8) void {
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

fn decodePiece(tok_opt: ?*const tokenizer.Tokenizer, tok_id: i32, buf: *[128]u8) []const u8 {
    const tok = tok_opt orelse return "";
    var fba = std.heap.FixedBufferAllocator.init(buf);
    var tmp = std.ArrayList(u8).init(fba.allocator());
    tokenizer.decodeOneInto(tok, tok_id, &tmp) catch return "";
    return tmp.items;
}

fn updateDiscourseCues(st: *MuseThinkState, piece: []const u8) void {
    if (piece.len == 0) return;
    const prev_nl = st.prev_was_newline;
    const last_b = piece[piece.len - 1];
    const has_double_nl = std.mem.indexOf(u8, piece, "\n\n") != null or (prev_nl and piece[0] == '\n');
    st.at_para_end = has_double_nl;
    st.at_sentence_end = has_double_nl or last_b == '\n' or last_b == '.' or last_b == '!' or last_b == '?' or
        std.mem.endsWith(u8, piece, "。") or std.mem.endsWith(u8, piece, "！") or std.mem.endsWith(u8, piece, "？");
    st.prev_was_newline = (last_b == '\n');

    const win_len = @min(st.tail_len, 192);
    const win = st.tail[st.tail_len - win_len .. st.tail_len];
    const tail_small = st.tail[st.tail_len - @min(st.tail_len, 48) .. st.tail_len];

    if (!st.has_conclusion and containsAnyPipeCue(win, CONC_CUES)) st.has_conclusion = true;
    if (st.cfg.suppress_meta_chatter and st.think_tokens >= st.last_meta_tok + 6) {
        if (containsAnyPipeCue(tail_small, META_CUES)) {
            st.has_meta_chatter = true;
            st.meta_hits +|= 1;
            st.last_meta_tok = st.think_tokens;
        }
    }
    if (st.done_hits < 255 and containsAnyPipeCue(tail_small, DONE_CUES)) st.done_hits += 1;
    if (st.think_tokens >= st.last_reverify_tok + 12 and containsAnyPipeCue(tail_small, REV_CUES)) {
        st.stall_cues +|= 1;
        st.reverify_hits +|= 1;
        st.last_reverify_tok = st.think_tokens;
    }
}

fn forceExitThink(st: *MuseThinkState, reason: types.MuseSuppressReason) i32 {
    st.phase = .header;
    st.hdr_len = 0;
    st.suppressed = true;
    st.reason = reason;
    st.forced_eom_count +|= 1;
    return st.cfg.eom_token_id;
}

fn checkAnswerRepetitionLoop(st: *MuseThinkState, candidate_tok: i32, piece: []const u8) i32 {
    if (!st.cfg.enabled) return candidate_tok;
    if (candidate_tok == st.cfg.eot_token_id or candidate_tok == 200001) return candidate_tok;
    if (candidate_tok == st.cfg.eom_token_id) {
        st.phase = .header;
        st.hdr_len = 0;
        st.in_tool_call = false;
        return candidate_tok;
    }
    if (!st.ans_hash_cleared) {
        st.long_keys = .{0} ** HASH_SLOTS;
        st.long_counts = .{0} ** HASH_SLOTS;
        st.ans_hash_cleared = true;
        st.tail_len = 0;
    }
    if (piece.len > 0) {
        appendTailBytes(st, piece);
        const win = st.tail[st.tail_len - @min(st.tail_len, 64) .. st.tail_len];
        if (!st.in_tool_call and (std.mem.indexOf(u8, win, "<atem:function_calls>") != null or std.mem.indexOf(u8, win, "<tool_call>") != null))
            st.in_tool_call = true
        else if (st.in_tool_call and (std.mem.indexOf(u8, win, "</atem:function_calls>") != null or std.mem.indexOf(u8, win, "</tool_call>") != null))
            st.in_tool_call = false;
    }
    st.ans_ring[st.ans_tokens % ANS_NGRAM] = candidate_tok;
    st.ans_tokens += 1;
    const is_long_or_tool = st.in_tool_call or st.eff_max_tokens > 8192;
    if (st.ans_tokens >= ANS_NGRAM) {
        const c32 = hashTableBump(&st.long_keys, &st.long_counts, fnvHashRing(&st.ans_ring, st.ans_tokens % ANS_NGRAM, ANS_NGRAM));
        st.ans_dup32_streak = if (c32 >= 2) (st.ans_dup32_streak +| 1) else 0;
        const rep_c32: u8 = if (is_long_or_tool) 16 else 8;
        const rep_streak: u16 = if (is_long_or_tool) 192 else 96;
        if (st.ans_tokens >= 640 and (c32 >= rep_c32 or st.ans_dup32_streak >= rep_streak)) {
            st.suppressed = true;
            st.reason = .answer_loop_break;
            return st.cfg.eot_token_id;
        }
    }
    if (!is_long_or_tool and st.suppressed and (st.reason == .stall_early_pivot or st.reason == .hard_budget_cap) and st.ans_tokens >= 2048)
        return st.cfg.eot_token_id;
    return candidate_tok;
}

fn decideWithPiece(st: *MuseThinkState, candidate_tok: i32, eom_gap: f32, piece: []const u8) i32 {
    if (st.phase == .header) {
        if (candidate_tok == st.cfg.start_token_id) {
            st.hdr_len = 0;
            return candidate_tok;
        }
        if (candidate_tok == st.cfg.message_token_id) {
            const hdr = st.hdr_buf[0..st.hdr_len];
            const is_self = asciiContainsInsensitive(hdr, "to=self");
            const is_tool_recip = asciiContainsInsensitive(hdr, "to=") and !is_self and
                !asciiContainsInsensitive(hdr, "to=user") and !asciiContainsInsensitive(hdr, "to=commentary");
            st.hdr_len = 0;
            if (is_self) {
                st.phase = .in_think;
                st.tail_len = 0;
                st.prev_was_newline = false;
                st.at_sentence_end = false;
                st.at_para_end = false;
            } else {
                st.phase = .in_answer;
                st.in_tool_call = is_tool_recip;
            }
            return candidate_tok;
        }
        if (piece.len > 0 and st.hdr_len < HDR_CAP) {
            const n = @min(piece.len, HDR_CAP - st.hdr_len);
            @memcpy(st.hdr_buf[st.hdr_len .. st.hdr_len + n], piece[0..n]);
            st.hdr_len += n;
        }
        return candidate_tok;
    }

    if (st.phase == .in_answer) return checkAnswerRepetitionLoop(st, candidate_tok, piece);

    // Phase == .in_think (inside `to=self<|message|>...<|eom|>`)
    if (candidate_tok == st.cfg.eom_token_id) {
        st.phase = .header;
        st.hdr_len = 0;
        return candidate_tok;
    }
    if (!st.cfg.enabled) {
        st.think_tokens += 1;
        return candidate_tok;
    }
    if (st.hard_budget > 0 and st.think_tokens >= st.hard_budget) return forceExitThink(st, .hard_budget_cap);

    if (st.think_tokens >= st.cfg.min_think_tokens and (st.at_sentence_end or st.at_para_end)) {
        const is_big_budget = st.eff_max_tokens > 2048;
        const meta_min_tok: usize = if (is_big_budget) 192 else 64;
        const meta_thresh: u16 = if (is_big_budget) 4 else 3;
        if (st.cfg.suppress_meta_chatter and ((st.has_meta_chatter and st.has_conclusion and eom_gap <= 6.5) or
            (st.think_tokens >= meta_min_tok and st.meta_hits >= meta_thresh) or
            (st.think_tokens >= (if (is_big_budget) @as(usize, 128) else @as(usize, 48)) and
                ((st.meta_hits >= meta_thresh - 1 and (st.has_conclusion or st.done_hits >= 1)) or
                    (st.done_hits >= 1 and (st.has_conclusion or st.meta_hits >= 1 or eom_gap <= 6.5))))))
            return forceExitThink(st, .meta_chatter_exit);
        if (st.has_conclusion and ((st.think_tokens <= 2048 and st.reverify_hits > st.cfg.max_reverify_after_ans and eom_gap <= 7.5) or
            (st.reverify_hits >= 5 and st.think_tokens >= 2048 and eom_gap <= 7.0)))
            return forceExitThink(st, .reverify_loop_exit);
        if (st.reverify_hits >= 2 and st.think_tokens >= 48 and st.think_tokens <= 1024 and (eom_gap <= 5.8 or st.has_conclusion))
            return forceExitThink(st, .reverify_loop_exit);
        if ((st.think_tokens >= 5120 and (st.stall_cues >= 16 or st.dup16_total >= 48)) or
            (st.think_tokens >= 8192 and (st.stall_cues >= 12 or st.reverify_hits >= 5 or (!st.has_conclusion and st.stall_cues >= 6))))
            return forceExitThink(st, .stall_early_pivot);
        const eff_gap = if (st.at_para_end) st.cfg.para_exit_gap else st.cfg.early_exit_gap;
        if (st.has_conclusion and eom_gap <= eff_gap) return forceExitThink(st, .early_confident_exit);
        const triv_gap = if (st.at_para_end) st.cfg.trivial_para_gap else 2.2;
        if (st.think_tokens >= 20 and st.think_tokens <= 160 and eom_gap <= triv_gap) return forceExitThink(st, .early_confident_exit);
        if (st.soft_budget > 0 and st.think_tokens >= st.soft_budget) {
            const span: f32 = @floatFromInt(@max(1, st.hard_budget - st.soft_budget));
            const prog: f32 = @min(1.0, @as(f32, @floatFromInt(st.think_tokens - st.soft_budget)) / span);
            if (eom_gap <= st.cfg.soft_exit_gap + prog * 6.0) return forceExitThink(st, .soft_budget_exit);
        }
    }

    st.tok_ring[st.tok_ring_len % NGRAM_LONG] = candidate_tok;
    st.tok_ring_len += 1;
    st.think_tokens += 1;
    if (st.tok_ring_len >= NGRAM_N) {
        const c16 = hashTableBump(&st.hash_keys, &st.hash_counts, fnvHashRing(&st.tok_ring, st.tok_ring_len % NGRAM_LONG, NGRAM_N));
        if (c16 >= 2) {
            st.dup16_streak +|= 1;
            st.dup16_total +|= 1;
            if (st.dup16_streak >= 64 and st.dup16_total >= 180) return forceExitThink(st, .ngram_loop_break);
        } else st.dup16_streak = 0;
    }
    if (st.tok_ring_len >= NGRAM_LONG) {
        const c24 = hashTableBump(&st.long_keys, &st.long_counts, fnvHashRing(&st.tok_ring, st.tok_ring_len % NGRAM_LONG, NGRAM_LONG));
        if (c24 >= st.cfg.ngram_repeat_limit) return forceExitThink(st, .ngram_loop_break);
    }
    if (piece.len > 0) {
        appendTailBytes(st, piece);
        updateDiscourseCues(st, piece);
    }
    return candidate_tok;
}

pub fn decideToken(st: *MuseThinkState, candidate_tok: i32, eom_gap: f32, tok_opt: ?*const tokenizer.Tokenizer) i32 {
    var piece_buf: [128]u8 = undefined;
    return decideWithPiece(st, candidate_tok, eom_gap, decodePiece(tok_opt, candidate_tok, &piece_buf));
}

pub fn observePieceForTest(st: *MuseThinkState, tok_id: i32, piece: []const u8, eom_gap: f32) i32 {
    return decideWithPiece(st, tok_id, eom_gap, piece);
}
