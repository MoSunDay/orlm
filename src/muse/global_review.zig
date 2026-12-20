const std = @import("std");
const build_options = @import("build_options");
const ct = @import("../text/chat_template.zig");
const tokenizer = @import("../text/tokenizer.zig");
const muse_ct = @import("chat_template.zig");
const types = @import("types.zig");
const mtp_loop = if (!build_options.cpu_only) @import("mtp_loop.zig") else struct {};

/// Pure-functional Clean-KV Global Context Review & High-Entropy Branch Adjudicator for Muse Glimmer 1.5.
/// Aligns with ORLM Round-5 proven Clean-KV architecture (no in-think text injection, zero Easy overhead).
pub const MuseReviewKind = enum(u8) { none = 0, tool_schema_audit = 1, lightweight_audit = 2, hard_branch_judge = 3 };

pub fn kindName(k: MuseReviewKind) []const u8 {
    return switch (k) {
        .none => "",
        .tool_schema_audit => "tool_schema_audit",
        .lightweight_audit => "lightweight_audit",
        .hard_branch_judge => "hard_branch_judge",
    };
}

pub const MuseReviewConfig = struct {
    enabled: bool = false,
    tool_min_ent: f64 = 0.35,
    tool_min_think: usize = 24,
    hard_min_ent: f64 = 0.48,
    hard_min_think: usize = 320,
    hard_max_think: usize = 8192,
    max_branch_tokens: usize = 4096,
    max_adj_tokens: usize = 2048,
};

pub const MuseReviewInput = struct {
    msgs: []const ct.ChatMessage,
    effort: []const u8,
    max_tokens: usize,
    top_p: f32 = 0.95,
    top_k: usize = 64,
    use_mtp: bool = true,
    has_tools: bool = false,
    pass1_tokens: []const i32,
    pass1_raw: []const u8,
    pass1_content: []const u8,
    pass1_stats: types.MuseGenStats,
    cfg: MuseReviewConfig = .{ .enabled = true },
};

pub const MuseReviewResult = struct {
    ran: bool = false,
    kind: MuseReviewKind = .none,
    raw_text: []const u8 = "",
    stats: types.MuseGenStats = .{},
};

pub fn safeUtf8Prefix(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var cap = max_bytes;
    while (cap > 0 and (s[cap] & 0xC0) == 0x80) : (cap -= 1) {}
    return s[0..cap];
}

pub fn sanitizeUtf8(aa: std.mem.Allocator, s: []const u8) ![]const u8 {
    if (std.unicode.utf8ValidateSlice(s)) return s;
    var out = try std.ArrayList(u8).initCapacity(aa, s.len);
    var i: usize = 0;
    while (i < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch {
            try out.append(' ');
            i += 1;
            continue;
        };
        if (i + n <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + n])) {
            try out.appendSlice(s[i .. i + n]);
            i += n;
        } else {
            try out.append(' ');
            i += 1;
        }
    }
    return out.items;
}

/// Zero-heap-alloc 24-gram repetition loop detector on generated token IDs.
pub fn detectRepetitionLoop(tokens: []const i32) bool {
    const N: usize = 24;
    const SLOTS: usize = 1024;
    if (tokens.len < 192) return false;
    var keys = [_]u32{0} ** SLOTS;
    var counts = [_]u8{0} ** SLOTS;
    var i: usize = 0;
    while (i + N <= tokens.len) : (i += 1) {
        var h: u64 = 14695981039346656037;
        for (tokens[i .. i + N]) |t| {
            h ^= @as(u64, @bitCast(@as(i64, t)));
            h *%= 1099511628211;
        }
        const raw: u32 = @truncate(h ^ (h >> 32));
        const key: u32 = if (raw == 0) 1 else raw;
        var slot: usize = @intCast(key & (SLOTS - 1));
        for (0..16) |_| {
            if (keys[slot] == 0) {
                keys[slot] = key;
                counts[slot] = 1;
                break;
            }
            if (keys[slot] == key) {
                counts[slot] +|= 1;
                if (counts[slot] >= 4) return true;
                break;
            }
            slot = (slot + 1) & (SLOTS - 1);
        }
    }
    return false;
}

/// Pure-functional escalation gate calibrated for Muse Glimmer 1.5 telemetry (0% cost on Easy queries).
pub fn classifyMuseEscalation(cfg: MuseReviewConfig, st: types.MuseGenStats, has_tools: bool, answer_len: usize, rep_loop: bool) MuseReviewKind {
    if (!cfg.enabled) return .none;
    const broken = (st.think_suppress_reason == .answer_loop_break) or (st.think_suppress_reason == .ngram_loop_break);
    const trunc_empty = (answer_len == 0) and (st.hit_max_tokens or st.generated_tokens >= 64);
    if (rep_loop or broken or trunc_empty) return if (has_tools) .tool_schema_audit else .hard_branch_judge;
    if (has_tools) {
        return if (st.avg_token_entropy >= cfg.tool_min_ent and st.think_tokens >= cfg.tool_min_think) .tool_schema_audit else .none;
    }
    if (st.think_suppress_reason == .stall_early_pivot or st.think_suppress_reason == .hard_budget_cap) {
        return if (st.avg_token_entropy >= 0.45 or answer_len < 160) .hard_branch_judge else .none;
    }
    if (st.avg_token_entropy >= cfg.hard_min_ent and st.think_tokens >= cfg.hard_min_think and st.think_tokens <= cfg.hard_max_think) {
        return if (st.avg_token_entropy >= cfg.hard_min_ent + 0.14 or answer_len < 160) .hard_branch_judge else .lightweight_audit;
    }
    return .none;
}

/// Extracts fast-path consensus signature (ATEM invokes or balanced `\boxed{...}`); bypasses code/SVG.
pub fn extractMuseSignature(aa: std.mem.Allocator, content: []const u8, has_tools: bool) []const u8 {
    if (has_tools) {
        var buf = std.ArrayList(u8).init(aa);
        var pos: usize = 0;
        const close_tag = "</atem:invoke>";
        while (std.mem.indexOfPos(u8, content, pos, "<atem:invoke")) |s| {
            if (std.mem.indexOfPos(u8, content, s, close_tag)) |e| {
                const seg = std.mem.trim(u8, content[s .. e + close_tag.len], " \t\r\n");
                if (seg.len > 0) {
                    if (buf.items.len > 0) buf.append('\n') catch return "";
                    buf.appendSlice(seg) catch return "";
                }
                pos = e + close_tag.len;
            } else break;
        }
        return if (buf.items.len == 0) "__NO_TOOL__" else buf.items;
    }
    if (std.mem.indexOf(u8, content, "```") != null or std.mem.indexOf(u8, content, "<svg") != null or
        std.mem.indexOf(u8, content, "<!DOCTYPE") != null or std.mem.indexOf(u8, content, "def ") != null) return "";
    const marker = "\\boxed{";
    if (std.mem.lastIndexOf(u8, content, marker)) |idx| {
        const start = idx + marker.len;
        var depth: usize = 1;
        var i: usize = start;
        while (i < content.len and depth > 0) : (i += 1) {
            if (content[i] == '{') depth += 1 else if (content[i] == '}') {
                depth -= 1;
                if (depth == 0) {
                    const inner = std.mem.trim(u8, content[start..i], " \t\r\n$");
                    return if (inner.len > 0 and inner.len <= 80) inner else "";
                }
            }
        }
    }
    return "";
}

pub fn reviewInstruction(kind: MuseReviewKind, n_unique: usize) []const u8 {
    return switch (kind) {
        .none => "",
        .tool_schema_audit => if (n_unique <= 1)
            "Carefully audit the tool call(s) above against the original request and ALL tool schemas:\n" ++
                "1. If multiple independent actions are requested, verify every tool call is emitted.\n" ++
                "2. Verify every parameter name, type, and value strictly against the user's request.\n" ++
                "3. If NO tool applies, emit NO tool call and answer directly.\nOutput ONLY the single verified final response."
        else
            "Global Adjudication: Compare the distinct tool candidates above against the original request and ALL tool schemas. Output ONLY the single verified final response.",
        .lightweight_audit => "Global Context Verification: Independently verify the draft solution above against every requirement, " ++
            "constraint, arithmetic step, and edge case in the original request. If any bug or omission exists, fix it completely; otherwise output the verified final response cleanly.",
        .hard_branch_judge => "Global Adjudication: Independently verify each candidate above against every requirement, " ++
            "constraint, edge case, arithmetic step, and complexity bound in the original problem. Output ONLY the complete, clean, verified final answer or code.",
    };
}

fn appendUniqueCand(cands: *std.ArrayList([]const u8), sigs: *std.ArrayList([]const u8), cand: []const u8, sig: []const u8) !void {
    if (cand.len == 0) return;
    if (sig.len > 0) {
        for (sigs.items) |prev| if (prev.len > 0 and std.mem.eql(u8, prev, sig)) return;
    } else {
        for (cands.items) |prev| if (std.mem.eql(u8, prev, cand)) return;
    }
    try cands.append(cand);
    try sigs.append(sig);
}

fn buildCandidatesBlock(aa: std.mem.Allocator, has_tools: bool, cands: []const []const u8) ![]const u8 {
    if (cands.len == 1) return safeUtf8Prefix(cands[0], 4500);
    var buf = std.ArrayList(u8).init(aa);
    const w = buf.writer();
    try w.writeAll(if (has_tools) "Distinct candidate tool responses generated independently:\n\n" else "Distinct candidate solutions generated independently:\n\n");
    const labels = [_][]const u8{ "A", "B", "C" };
    for (cands, 0..) |c, i| try w.print("--- Candidate {s} ---\n{s}\n\n", .{ labels[@min(i, 2)], safeUtf8Prefix(c, 3000) });
    return buf.items;
}

pub fn mergeMuseStats(base: types.MuseGenStats, extra: types.MuseGenStats, kind: MuseReviewKind) types.MuseGenStats {
    var m = base;
    m.generated_tokens += extra.generated_tokens;
    m.prefill_ms += extra.prefill_ms;
    m.decode_ms += extra.decode_ms;
    m.verify_ms += extra.verify_ms;
    m.draft_ms += extra.draft_ms;
    m.inject_ms += extra.inject_ms;
    m.mtp_steps += extra.mtp_steps;
    m.mtp_drafted += extra.mtp_drafted;
    m.mtp_accepted += extra.mtp_accepted;
    m.think_tokens += extra.think_tokens;
    m.think_suppressed = base.think_suppressed or extra.think_suppressed;
    if (extra.think_suppress_reason != .none) m.think_suppress_reason = extra.think_suppress_reason;
    m.review_ran = true;
    m.review_kind = kindName(kind);
    return m;
}

const CleanPassOut = struct { raw: []const u8, content: []const u8, stats: types.MuseGenStats };

fn runOneCleanPass(
    eng: *types.MuseEngine,
    tok: *const tokenizer.Tokenizer,
    aa: std.mem.Allocator,
    msgs: []const ct.ChatMessage,
    effort: []const u8,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
    use_mtp: bool,
) !CleanPassOut {
    if (build_options.cpu_only) return error.CpuOnlyBuild;
    const rendered = try muse_ct.applyMuseChatTemplate(aa, msgs, .{ .reasoning_effort = effort, .cutoff_date = "2026-02-28", .current_date = null, .add_generation_prompt = true });
    const ids = try tokenizer.encode(tok, aa, rendered, true);
    const res = try mtp_loop.generateMuse(eng, aa, ids, .{
        .max_tokens = max_tokens,
        .temperature = temperature,
        .top_p = top_p,
        .top_k = top_k,
        .seed = seed,
        .use_mtp = use_mtp,
        .mtp_draft_n = eng.mtp_draft_n,
        .collect_telemetry = false,
    }, null, null);
    const raw = try sanitizeUtf8(aa, try tokenizer.decode(tok, aa, res.tokens));
    return .{ .raw = raw, .content = muse_ct.splitMuseAssistantOutput(raw).content, .stats = res.stats };
}

/// Runs Muse Clean-KV Global Context Review strictly when Pass-1 telemetry hits the escalation gate.
pub fn maybeRunMuseCleanKvReview(eng: *types.MuseEngine, tok: *const tokenizer.Tokenizer, aa: std.mem.Allocator, inp: MuseReviewInput) !MuseReviewResult {
    if (build_options.cpu_only) return .{};
    const rep_loop = detectRepetitionLoop(inp.pass1_tokens);
    const kind = classifyMuseEscalation(inp.cfg, inp.pass1_stats, inp.has_tools, inp.pass1_content.len, rep_loop);
    if (kind == .none) return .{};

    // Path A: Lightweight single Clean-KV audit (Tool schema audit or moderate-entropy bug audit)
    if (kind == .tool_schema_audit or kind == .lightweight_audit) {
        const draft_slice = if (inp.pass1_content.len > 0) safeUtf8Prefix(inp.pass1_content, 4500) else "(empty draft)";
        var audit_msgs = std.ArrayList(ct.ChatMessage).init(aa);
        try audit_msgs.appendSlice(inp.msgs);
        try audit_msgs.append(.{ .role = "assistant", .content = draft_slice, .reasoning_content = null });
        try audit_msgs.append(.{ .role = "user", .content = reviewInstruction(kind, 1), .reasoning_content = null });
        const cap_tok = if (kind == .tool_schema_audit) @min(inp.max_tokens, 1536) else @min(inp.max_tokens, inp.cfg.max_adj_tokens);
        const p2 = runOneCleanPass(eng, tok, aa, audit_msgs.items, inp.effort, cap_tok, 0.0, inp.top_p, inp.top_k, 42, inp.use_mtp) catch return .{};
        return .{ .ran = true, .kind = kind, .raw_text = p2.raw, .stats = mergeMuseStats(inp.pass1_stats, p2.stats, kind) };
    }

    // Path B: Unbiased First-Principles Exploration (ZERO Pass-1 draft contamination!) + Consensus / Adjudicator
    const trunc_empty = (inp.pass1_content.len == 0) and (inp.pass1_stats.hit_max_tokens or inp.pass1_stats.generated_tokens >= 64);
    const p1_broken = rep_loop or trunc_empty or
        (inp.pass1_stats.think_suppress_reason == .answer_loop_break) or
        (inp.pass1_stats.think_suppress_reason == .ngram_loop_break);
    // If Pass-1 burned the entire token budget inside `to=self`, step recovery reasoning_effort down to "low" so the final answer actually completes!
    const rec_effort: []const u8 = if (trunc_empty) "low" else inp.effort;

    var alt_msgs = std.ArrayList(ct.ChatMessage).init(aa);
    try alt_msgs.appendSlice(inp.msgs);
    if (alt_msgs.items.len > 0) {
        const last = &alt_msgs.items[alt_msgs.items.len - 1];
        last.content = try std.fmt.allocPrint(aa, "{s}\n\n[Independent First-Principles Check]: Solve this from scratch via a clean, direct approach. Carefully verify every constraint, hidden trap, edge case, and sample test.", .{last.content});
    }

    const branch_max = @min(inp.max_tokens, inp.cfg.max_branch_tokens);
    const b1 = runOneCleanPass(eng, tok, aa, alt_msgs.items, rec_effort, branch_max, 0.0, inp.top_p, inp.top_k, 42, inp.use_mtp) catch return .{};
    var merged = mergeMuseStats(inp.pass1_stats, b1.stats, kind);

    const sig0 = if (!p1_broken) extractMuseSignature(aa, inp.pass1_content, inp.has_tools) else "";
    const sig1 = extractMuseSignature(aa, b1.content, inp.has_tools);
    if (sig0.len > 0 and sig1.len > 0 and std.mem.eql(u8, sig0, sig1)) {
        return .{ .ran = true, .kind = kind, .raw_text = inp.pass1_raw, .stats = merged };
    }

    var b2_raw: []const u8 = "";
    var b2_content: []const u8 = "";
    var sig2: []const u8 = "";
    if (p1_broken or (sig0.len > 0 and sig1.len > 0)) {
        if (runOneCleanPass(eng, tok, aa, alt_msgs.items, rec_effort, @min(branch_max, 3072), 0.55, 0.90, inp.top_k, 202605, inp.use_mtp)) |b2| {
            merged = mergeMuseStats(merged, b2.stats, kind);
            b2_raw = b2.raw;
            b2_content = b2.content;
            sig2 = extractMuseSignature(aa, b2.content, inp.has_tools);
            if (sig1.len > 0 and sig2.len > 0 and std.mem.eql(u8, sig1, sig2)) return .{ .ran = true, .kind = kind, .raw_text = b1.raw, .stats = merged };
            if (sig0.len > 0 and sig2.len > 0 and std.mem.eql(u8, sig0, sig2)) return .{ .ran = true, .kind = kind, .raw_text = b2.raw, .stats = merged };
        } else |_| {}
    }

    if (p1_broken and b1.content.len > 0 and b2_content.len == 0) {
        return .{ .ran = true, .kind = kind, .raw_text = b1.raw, .stats = merged };
    }

    var cands = std.ArrayList([]const u8).init(aa);
    var cand_sigs = std.ArrayList([]const u8).init(aa);
    if (!p1_broken) try appendUniqueCand(&cands, &cand_sigs, inp.pass1_content, sig0);
    try appendUniqueCand(&cands, &cand_sigs, b1.content, sig1);
    try appendUniqueCand(&cands, &cand_sigs, b2_content, sig2);
    if (cands.items.len == 0) return .{ .ran = true, .kind = kind, .raw_text = b1.raw, .stats = merged };

    const cand_block = try buildCandidatesBlock(aa, inp.has_tools, cands.items);
    var adj_msgs = std.ArrayList(ct.ChatMessage).init(aa);
    try adj_msgs.appendSlice(inp.msgs);
    try adj_msgs.append(.{ .role = "assistant", .content = cand_block, .reasoning_content = null });
    try adj_msgs.append(.{ .role = "user", .content = reviewInstruction(kind, cands.items.len), .reasoning_content = null });

    const adj = runOneCleanPass(eng, tok, aa, adj_msgs.items, rec_effort, @min(inp.max_tokens, inp.cfg.max_adj_tokens), 0.0, inp.top_p, inp.top_k, 42, inp.use_mtp) catch {
        const fb = if (b1.content.len > 0) b1.raw else if (b2_content.len > 0) b2_raw else inp.pass1_raw;
        return .{ .ran = true, .kind = kind, .raw_text = fb, .stats = merged };
    };
    return .{ .ran = true, .kind = kind, .raw_text = adj.raw, .stats = mergeMuseStats(merged, adj.stats, kind) };
}
