const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const ts = @import("think_suppressor.zig");

/// Rolling N-gram hash, answer-phase repetition loop guard, and discourse-cue scanner
/// shared by `think_suppressor.zig`.
pub fn fnvHashRing(ring: *const [ts.NGRAM_LONG]i32, end_idx: usize, count: usize) u32 {
    var h: u64 = 14695981039346656037;
    var k: usize = 0;
    while (k < count) : (k += 1) {
        const pos = (end_idx + ts.NGRAM_LONG - count + k) % ts.NGRAM_LONG;
        const v: u64 = @bitCast(@as(i64, ring[pos]));
        h ^= v;
        h *%= 1099511628211;
    }
    const folded: u32 = @truncate(h ^ (h >> 32));
    return if (folded == 0) 1 else folded;
}

pub fn fnvHashRing32(ring: *const [ts.ANS_NGRAM]i32, end_idx: usize) u32 {
    var h: u64 = 14695981039346656037;
    var k: usize = 0;
    while (k < ts.ANS_NGRAM) : (k += 1) {
        const pos = (end_idx + k) % ts.ANS_NGRAM;
        const v: u64 = @bitCast(@as(i64, ring[pos]));
        h ^= v;
        h *%= 1099511628211;
    }
    const folded: u32 = @truncate(h ^ (h >> 32));
    return if (folded == 0) 1 else folded;
}

pub fn hashTableBump(keys: *[ts.HASH_SLOTS]u32, counts: *[ts.HASH_SLOTS]u8, key: u32) u8 {
    var slot: usize = @intCast(key & (ts.HASH_SLOTS - 1));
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
        slot = (slot + 1) & (ts.HASH_SLOTS - 1);
    }
    const evict: usize = @intCast(key & (ts.HASH_SLOTS - 1));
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

pub fn appendTailBytes(st: *ts.ThinkState, piece: []const u8) void {
    if (piece.len == 0) return;
    if (piece.len >= ts.TAIL_CAP) {
        @memcpy(st.tail[0..ts.TAIL_CAP], piece[piece.len - ts.TAIL_CAP ..]);
        st.tail_len = ts.TAIL_CAP;
        return;
    }
    if (st.tail_len + piece.len > ts.TAIL_CAP) {
        const keep = ts.TAIL_CAP / 2;
        const drop = st.tail_len - keep;
        std.mem.copyForwards(u8, st.tail[0..keep], st.tail[drop..st.tail_len]);
        st.tail_len = keep;
    }
    @memcpy(st.tail[st.tail_len .. st.tail_len + piece.len], piece);
    st.tail_len += piece.len;
}

pub fn checkAnswerRepetitionLoop(
    st: *ts.ThinkState,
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
        st.long_keys = .{0} ** ts.HASH_SLOTS;
        st.long_counts = .{0} ** ts.HASH_SLOTS;
        st.ans_hash_cleared = true;
        st.tail_len = 0;
        st.in_tool_call = false;
    }
    if (tok_opt) |tok| {
        var piece_buf: [128]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&piece_buf);
        var tmp = std.ArrayList(u8).init(fba.allocator());
        tokenizer.decodeOneInto(tok, candidate_tok, &tmp) catch {};
        if (tmp.items.len > 0) {
            appendTailBytes(st, tmp.items);
            const win_len = @min(st.tail_len, 48);
            const win = st.tail[st.tail_len - win_len .. st.tail_len];
            if (!st.in_tool_call and std.mem.indexOf(u8, win, "<tool_call>") != null) {
                st.in_tool_call = true;
            } else if (st.in_tool_call and std.mem.indexOf(u8, win, "</tool_call>") != null) {
                st.in_tool_call = false;
            }
        }
    }
    st.ans_ring[st.ans_tokens % ts.ANS_NGRAM] = candidate_tok;
    st.ans_tokens += 1;
    const is_long_or_tool = st.in_tool_call or st.eff_max_tokens > 16384;
    if (st.ans_tokens >= ts.ANS_NGRAM) {
        const h32 = fnvHashRing32(&st.ans_ring, st.ans_tokens % ts.ANS_NGRAM);
        const c32 = hashTableBump(&st.long_keys, &st.long_counts, h32);
        if (c32 >= 2) {
            st.ans_dup32_streak +|= 1;
        } else {
            st.ans_dup32_streak = 0;
        }
        const rep_c32: u8 = if (is_long_or_tool) 16 else 8;
        const rep_streak: u16 = if (is_long_or_tool) 192 else 96;
        if (st.ans_tokens >= 640 and (c32 >= rep_c32 or st.ans_dup32_streak >= rep_streak)) {
            st.suppressed = true;
            st.reason = .answer_loop_break;
            return stop_id;
        }
    }
    const ans_cap: usize = if (is_long_or_tool) 16384 else 2048;
    if (st.suppressed and (st.reason == .stall_early_pivot or st.reason == .hard_budget_cap) and st.ans_tokens >= ans_cap) {
        return stop_id;
    }
    return candidate_tok;
}

pub fn updateDiscourseCues(st: *ts.ThinkState, new_piece: []const u8) void {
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
            "format:",           "formatting:",           "use markdown",
            "keep it concise",   "brief intro",           "i should respond",
            "i should explain",  "answer in chinese",     "just answer directly",
            "simple factual",    "simple request",        "provide explanation",
            "could be overkill", "what's most useful",    "keep prose tight",
            "respond warmly",    "offer to help",         "straightforward question",
            "simple question",   "directly answer",       "none of the available",
            "no tool is needed", "no function is needed", "not relevant to any",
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
