const std = @import("std");
const chat_template = @import("../text/chat_template.zig");
const tokenizer = @import("../text/tokenizer.zig");
const sampler = @import("../sampling/sampler.zig");
const types = @import("../model/types.zig");
const model_pool = @import("model_pool.zig");
const scheduler = @import("scheduler.zig");
const global_review_pass = @import("global_review_pass.zig");
const metrics = @import("metrics.zig");
const vision_mod = @import("../vision/root.zig");

/// Round-5 Pure-Functional High-Entropy Parallel Unbiased Clean-KV Exploration & Global Judge.
/// Zero confirmation bias: runs 2 diverse Clean-KV branches concurrently in B=2 batch (temp=0 + temp=0.55),
/// fast-paths 2-way consensus, and invokes neutral Clean-KV Adjudicator only on genuine disagreement.
pub const EscalationKind = enum(u8) { none = 0, lightweight_audit = 1, tool_parallel_judge = 2, hard_parallel_judge = 3 };

pub const JudgeResult = struct { ran: bool = false, kind: EscalationKind = .none, full_text: []const u8 = "", stats: types.GenerateStats = .{} };

pub fn classifyEscalation(
    enabled: bool,
    st: types.GenerateStats,
    has_tools: bool,
    answer_len: usize,
    inflight: i64,
) EscalationKind {
    if (!enabled) return .none;

    const ans_tokens = st.generated_tokens -| st.think_tokens;
    const has_vision = st.vision_tokens > 0;

    // High-concurrency c>=2 protection: never oversubscribe batch scheduler or disable MTP!
    if (inflight > 1) {
        if (st.think_suppress_reason == .answer_loop_break or st.think_suppress_reason == .ngram_loop_break) return .lightweight_audit;
        if (st.think_suppress_reason == .stall_early_pivot and (st.avg_token_entropy >= 0.49 or answer_len < 160)) return .lightweight_audit;
        if (has_tools and st.avg_token_entropy >= 0.42 and st.think_tokens >= 26 and st.loop_triggered_tokens >= 1) {
            return .lightweight_audit;
        }
        return .none;
    }

    // Gate 1 (Tool-Calling): Compact single Clean-KV schema audit (zero multi-branch bloat!)
    if (has_tools) {
        if (st.avg_token_entropy >= 0.42 and st.think_tokens >= 26 and st.loop_triggered_tokens >= 1) {
            return .lightweight_audit;
        }
        return .none;
    }

    // Gate 2 (Hard Reasoning, Round-5 Surgical High-Precision Gate):
    // Skip Clean-KV when Pass-1 already produced a confident, complete answer; trigger only on broken/truncated/high-entropy stalls!
    if (st.think_suppress_reason == .answer_loop_break or st.think_suppress_reason == .ngram_loop_break) return .hard_parallel_judge;
    if (st.think_suppress_reason == .hard_budget_cap) {
        if (ans_tokens >= 1600 or st.avg_token_entropy >= 0.54 or answer_len < 160) return .hard_parallel_judge;
        return .none;
    }
    if (st.think_suppress_reason == .stall_early_pivot) {
        if (has_vision) {
            if (st.avg_token_entropy >= 0.32 or st.think_tokens < 6000) return .hard_parallel_judge;
            return .none;
        }
        if (st.avg_token_entropy >= 0.49 or ans_tokens >= 1600 or answer_len < 160) return .hard_parallel_judge;
        return .none;
    }
    if (has_vision) {
        if (st.avg_token_entropy >= 0.52 and st.think_tokens >= 512) return .hard_parallel_judge;
        return .none;
    }
    if (st.avg_token_entropy >= 0.51 and st.think_tokens >= 1024 and st.think_tokens <= 8192 and st.loop_triggered_tokens >= 20) return .hard_parallel_judge;
    return .none;
}

/// Pure-functional final answer signature extractor for fast-path consensus voting.
/// Returns empty slice for code or long free-form responses so complex solutions always reach the Adjudicator.
pub fn extractFinalSignature(aa: std.mem.Allocator, content: []const u8, has_tools: bool) []const u8 {
    if (has_tools) {
        var buf = std.ArrayList(u8).init(aa);
        var pos: usize = 0;
        const open_tag = "<tool_call>";
        const close_tag = "</tool_call>";
        while (std.mem.indexOfPos(u8, content, pos, open_tag)) |s| {
            const inner_start = s + open_tag.len;
            if (std.mem.indexOfPos(u8, content, inner_start, close_tag)) |e| {
                const seg = std.mem.trim(u8, content[inner_start..e], " \t\r\n");
                if (seg.len > 0) {
                    if (buf.items.len > 0) buf.append('\n') catch return "";
                    buf.appendSlice(seg) catch return "";
                }
                pos = e + close_tag.len;
            } else break;
        }
        if (buf.items.len == 0) return "__NO_TOOL__";
        return buf.items;
    }

    // Never shortcut code / multi-block derivations by naive string equality!
    if (std.mem.indexOf(u8, content, "```") != null or std.mem.indexOf(u8, content, "def ") != null) {
        return "";
    }

    // Extract last balanced \boxed{...}
    const marker = "\\boxed{";
    if (std.mem.lastIndexOf(u8, content, marker)) |idx| {
        const start = idx + marker.len;
        var depth: usize = 1;
        var i: usize = start;
        while (i < content.len and depth > 0) : (i += 1) {
            if (content[i] == '{') {
                depth += 1;
            } else if (content[i] == '}') {
                depth -= 1;
                if (depth == 0) {
                    const inner = std.mem.trim(u8, content[start..i], " \t\r\n$");
                    if (inner.len > 0 and inner.len <= 80) return inner;
                    return "";
                }
            }
        }
    }
    return "";
}

fn splitAnswerOnly(full_text: []const u8) []const u8 {
    if (std.mem.indexOf(u8, full_text, "</think>")) |idx| {
        return std.mem.trim(u8, full_text[idx + "</think>".len ..], " \t\r\n");
    }
    return std.mem.trim(u8, full_text, " \t\r\n");
}

const BranchTask = struct {
    srv: *scheduler.Server,
    model_idx: usize,
    prompt_ids: []const i32,
    images: []const vision_mod.ImageInput = &.{},
    sp: sampler.SamplingParams,
    stops: []const i32,
    out_tokens: std.ArrayList(i32),
    stats: types.GenerateStats = .{},
    ok: bool = false,
};

fn runBranchWorker(task: *BranchTask) void {
    var breq = scheduler.BatchRequest{
        .model_idx = task.model_idx,
        .prompt_ids = task.prompt_ids,
        .images = task.images,
        .salt = null,
        .sp = task.sp,
        .stops = task.stops,
        .endpoint = .chat,
        .out_tokens = &task.out_tokens,
    };
    if (scheduler.runRequestBlocking(task.srv, &breq)) |st| {
        task.stats = st;
        task.ok = true;
    } else |_| {
        task.ok = false;
    }
}

fn decodeClean(entry: *const model_pool.ModelEntry, aa: std.mem.Allocator, ids: []const i32) ![]const u8 {
    var emit_len = ids.len;
    if (emit_len > 0 and (ids[emit_len - 1] == entry.tok.eos_id or ids[emit_len - 1] == entry.tok.im_end_id)) {
        emit_len -= 1;
    }
    return global_review_pass.sanitizeUtf8(aa, try tokenizer.decode(entry.tok, aa, ids[0..emit_len]));
}

fn mergeParallelStats(
    base: types.GenerateStats,
    st1: types.GenerateStats,
    st2: types.GenerateStats,
    adj_opt: ?types.GenerateStats,
    winner_reason: @TypeOf(base.think_suppress_reason),
) types.GenerateStats {
    var m = base;
    const extras = [_]types.GenerateStats{ st1, st2, adj_opt orelse .{} };
    for (extras) |e| {
        m.generated_tokens += e.generated_tokens;
        m.decode_ms += e.decode_ms;
        m.prefill_ms += e.prefill_ms;
        m.vision_encode_ms += e.vision_encode_ms;
        m.vision_cache_hits += e.vision_cache_hits;
        m.vision_cache_misses += e.vision_cache_misses;
        m.think_tokens += e.think_tokens;
        m.draft_total += e.draft_total;
        m.draft_accepted += e.draft_accepted;
        m.loop_triggered_tokens += e.loop_triggered_tokens;
        m.loop_total_tokens += e.loop_total_tokens;
        m.loop_k2_tokens += e.loop_k2_tokens;
        m.loop_struct_tokens += e.loop_struct_tokens;
    }
    if (base.think_suppress_reason == .answer_loop_break) m.think_suppress_reason = winner_reason;
    return m;
}

fn appendUniqueCand(
    cands: *std.ArrayList([]const u8),
    sigs: *std.ArrayList([]const u8),
    cand: []const u8,
    sig: []const u8,
) !void {
    if (cand.len == 0) return;
    if (sig.len > 0) {
        for (sigs.items) |prev| {
            if (prev.len > 0 and std.mem.eql(u8, prev, sig)) return;
        }
    } else {
        for (cands.items) |prev| {
            if (std.mem.eql(u8, prev, cand)) return;
        }
    }
    try cands.append(cand);
    try sigs.append(sig);
}

fn buildCandidatesBlock(
    aa: std.mem.Allocator,
    has_tools: bool,
    cands: []const []const u8,
) ![]const u8 {
    if (cands.len == 1) {
        return global_review_pass.safeUtf8Prefix(cands[0], 4500);
    }
    var buf = std.ArrayList(u8).init(aa);
    const w = buf.writer();
    if (has_tools) {
        try w.writeAll("Distinct candidate tool responses generated independently:\n\n");
    } else {
        try w.writeAll("Distinct candidate solutions generated independently:\n\n");
    }
    const labels = [_][]const u8{ "A", "B", "C" };
    for (cands, 0..) |c, i| {
        try w.print("--- Candidate {s} ---\n{s}\n\n", .{ labels[@min(i, 2)], global_review_pass.safeUtf8Prefix(c, 3000) });
    }
    return buf.items;
}

fn adjudicatorInstruction(has_tools: bool, n_unique: usize) []const u8 {
    if (has_tools) {
        if (n_unique <= 1) {
            return "Carefully audit the tool call(s) above against the original request and ALL tool schemas:\n" ++
                "1. If the user asked for multiple independent tasks/locations/items, verify EVERY requested tool call is emitted in parallel.\n" ++
                "2. Check every parameter value strictly against the user's words and schema.\n" ++
                "3. If NO tool actually fits the user's request, do NOT emit any tool call—answer directly in plain text.\n" ++
                "If already completely accurate, output the exact same call(s); otherwise output the corrected final response.";
        }
        return "Global Adjudication: Compare the distinct candidates above strictly against the original request and ALL tool schemas:\n" ++
            "1. Verify EVERY independent sub-task/location/item requested by the user has its own parallel tool call.\n" ++
            "2. Verify every parameter name, type, and value strictly matches the user's request and schema.\n" ++
            "3. If NO available tool actually matches the request, emit NO tool call and answer directly in plain text.\n" ++
            "Output ONLY the single verified final response (exact tool call(s) or plain text).";
    }
    return "Global Adjudication: Independently verify each candidate above against every constraint, sample case, " ++
        "boundary condition, algebraic step, and time/memory complexity requirement in the original problem.\n" ++
        "- Identify which candidate is fully correct (or fix any remaining flaw/edge case).\n" ++
        "- Output ONLY the complete, clean, verified final answer or code.";
}

/// Run an independent unbiased Clean-KV First-Principles exploration branch at temp=0.0
/// (retaining 100% GPU-side CUDA argmax + MTP draft=5 ~180 tok/s speed with ZERO D2H slowdown
/// and ZERO confirmation bias!), fast-path 2/2 boxed consensus, or invoke neutral Clean-KV Adjudicator.
pub fn runParallelCleanKvJudge(
    srv: *scheduler.Server,
    model_idx: usize,
    entry: *const model_pool.ModelEntry,
    aa: std.mem.Allocator,
    kind: EscalationKind,
    effective_msgs: []const chat_template.ChatMessage,
    images: []const vision_mod.ImageInput,
    tools_raw: []const []const u8,
    prompt_ids: []const i32,
    enable_thinking: bool,
    reasoning_effort: []const u8,
    sp: sampler.SamplingParams,
    stops: []const i32,
    pass1_full_text: []const u8,
    pass1_content: []const u8,
    pass1_stats: types.GenerateStats,
) !JudgeResult {
    _ = prompt_ids;
    const has_tools = tools_raw.len > 0;
    // Round-5 Unbiased Diverse Clean-KV Recovery (ZERO Pass-1 contamination! 6144t sweet spot fixes 3072t suicide!)
    // Runs 2 unbiased Clean-KV branches concurrently in B=2 batch (temp=0.0 Direct + temp=0.55 Alternative Angle)
    // on stalled/looped hard problems -> near-identical wall clock on V100 with 2x solution diversity!
    const branch_max: usize = if (has_tools) @min(sp.max_tokens, 1536) else @min(sp.max_tokens, 5120);
    var alt_msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
    try alt_msgs.ensureTotalCapacity(effective_msgs.len);
    try alt_msgs.appendSlice(effective_msgs);
    if (alt_msgs.items.len > 0) {
        const last = &alt_msgs.items[alt_msgs.items.len - 1];
        last.content = try std.fmt.allocPrint(
            aa,
            "{s}\n\n[Independent First-Principles Check]: Solve this from scratch via a clean, direct approach. Carefully verify every constraint, hidden trap, edge case, sample test, and complexity bound.",
            .{last.content},
        );
    }
    const rendered_alt = try chat_template.applyChatTemplate(aa, alt_msgs.items, .{
        .enable_thinking = enable_thinking,
        .reasoning_effort = reasoning_effort,
        .tools_raw_json = if (has_tools) tools_raw else null,
        .add_generation_prompt = true,
        .is_qwen4 = entry.cfg.is_qwen4,
    });
    const alt_ids = try tokenizer.encode(entry.tok, aa, rendered_alt, true);

    var sp1 = sp;
    sp1.temperature = 0.0;
    sp1.max_tokens = branch_max;
    var t1 = BranchTask{ .srv = srv, .model_idx = model_idx, .prompt_ids = alt_ids, .images = images, .sp = sp1, .stops = stops, .out_tokens = std.ArrayList(i32).init(srv.allocator) };
    defer t1.out_tokens.deinit();

    // Launch diverse 2nd unbiased Clean-KV branch (temp=0.55) concurrently in B=2 batch when Pass-1 stalled/looped!
    const p1_broken = (pass1_stats.think_suppress_reason == .answer_loop_break) or
        (pass1_stats.think_suppress_reason == .ngram_loop_break) or (pass1_content.len == 0);
    const p1_stalled = (pass1_stats.think_suppress_reason == .stall_early_pivot) or (pass1_stats.think_suppress_reason == .hard_budget_cap);
    const do_b2 = !has_tools and (p1_stalled or p1_broken) and (images.len == 0);
    var sp2 = sp;
    sp2.temperature = 0.55;
    sp2.top_p = 0.90;
    sp2.seed = 202605;
    sp2.max_tokens = @min(sp.max_tokens, 4608);
    var t2 = BranchTask{ .srv = srv, .model_idx = model_idx, .prompt_ids = alt_ids, .images = images, .sp = sp2, .stops = stops, .out_tokens = std.ArrayList(i32).init(srv.allocator) };
    defer t2.out_tokens.deinit();

    if (do_b2) {
        const th2 = std.Thread.spawn(.{}, runBranchWorker, .{&t2}) catch null;
        runBranchWorker(&t1);
        if (th2) |h| h.join();
    } else {
        runBranchWorker(&t1);
    }
    if (!t1.ok and !t2.ok) return .{};

    const full1 = if (t1.ok) try decodeClean(entry, aa, t1.out_tokens.items) else "";
    const ans1 = if (t1.ok) splitAnswerOnly(full1) else "";
    const full2 = if (t2.ok) try decodeClean(entry, aa, t2.out_tokens.items) else "";
    const ans2 = if (t2.ok) splitAnswerOnly(full2) else "";

    const sig0 = if (!p1_broken) extractFinalSignature(aa, pass1_content, has_tools) else "";
    const sig1 = if (t1.ok and t1.stats.think_suppress_reason != .answer_loop_break) extractFinalSignature(aa, ans1, has_tools) else "";
    const sig2 = if (t2.ok and t2.stats.think_suppress_reason != .answer_loop_break) extractFinalSignature(aa, ans2, has_tools) else "";

    if (sig1.len > 0 and sig2.len > 0 and std.mem.eql(u8, sig1, sig2)) return .{ .ran = true, .kind = kind, .full_text = full1, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, null, t1.stats.think_suppress_reason) };
    if (sig0.len > 0 and sig1.len > 0 and std.mem.eql(u8, sig0, sig1)) return .{ .ran = true, .kind = kind, .full_text = pass1_full_text, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, null, pass1_stats.think_suppress_reason) };
    if (sig0.len > 0 and sig2.len > 0 and std.mem.eql(u8, sig0, sig2)) return .{ .ran = true, .kind = kind, .full_text = full2, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, null, t2.stats.think_suppress_reason) };

    const clean1 = t1.ok and (ans1.len > 0) and !t1.stats.think_suppressed and (t1.stats.generated_tokens + 64 < branch_max);
    const clean2 = t2.ok and (ans2.len > 0) and !t2.stats.think_suppressed and (t2.stats.generated_tokens + 64 < sp2.max_tokens);
    if (clean1 and !clean2 and p1_broken) return .{ .ran = true, .kind = kind, .full_text = full1, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, null, t1.stats.think_suppress_reason) };
    if (clean2 and !clean1 and p1_broken) return .{ .ran = true, .kind = kind, .full_text = full2, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, null, t2.stats.think_suppress_reason) };
    if (!clean1 and !clean2 and (pass1_stats.generated_tokens + t1.stats.generated_tokens + t2.stats.generated_tokens) > 14336) return .{ .ran = true, .kind = kind, .full_text = pass1_full_text, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, null, pass1_stats.think_suppress_reason) };

    // Genuine disagreement between clean candidates -> Compact 2048t Clean-KV Global Adjudicator!
    var cands = std.ArrayList([]const u8).init(aa);
    var cand_sigs = std.ArrayList([]const u8).init(aa);
    if (!p1_broken) try appendUniqueCand(&cands, &cand_sigs, pass1_content, sig0);
    if (t1.ok and ans1.len > 0 and t1.stats.think_suppress_reason != .answer_loop_break) try appendUniqueCand(&cands, &cand_sigs, ans1, sig1);
    if (t2.ok and ans2.len > 0 and t2.stats.think_suppress_reason != .answer_loop_break) try appendUniqueCand(&cands, &cand_sigs, ans2, sig2);
    if (cands.items.len == 0) return .{};

    const cand_block = try buildCandidatesBlock(aa, has_tools, cands.items);
    var adj_msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
    try adj_msgs.ensureTotalCapacity(effective_msgs.len + 2);
    try adj_msgs.appendSlice(effective_msgs);
    try adj_msgs.append(.{ .role = "assistant", .content = cand_block, .reasoning_content = null });
    try adj_msgs.append(.{ .role = "user", .content = adjudicatorInstruction(has_tools, cands.items.len), .reasoning_content = null });

    const rendered_adj = try chat_template.applyChatTemplate(aa, adj_msgs.items, .{
        .enable_thinking = enable_thinking,
        .reasoning_effort = reasoning_effort,
        .tools_raw_json = if (has_tools) tools_raw else null,
        .add_generation_prompt = true,
        .is_qwen4 = entry.cfg.is_qwen4,
    });
    const adj_ids = try tokenizer.encode(entry.tok, aa, rendered_adj, true);

    var sp_adj = sp;
    sp_adj.temperature = 0.0;
    sp_adj.max_tokens = if (has_tools) @min(sp.max_tokens, 1536) else @min(sp.max_tokens, 2048);

    var gen_adj = std.ArrayList(i32).init(srv.allocator);
    defer gen_adj.deinit();

    var breq_adj = scheduler.BatchRequest{ .model_idx = model_idx, .prompt_ids = adj_ids, .images = images, .salt = null, .sp = sp_adj, .stops = stops, .endpoint = .chat, .out_tokens = &gen_adj };
    const st_adj = scheduler.runRequestBlocking(srv, &breq_adj) catch {
        const fb_text = if (ans1.len > 0) full1 else if (ans2.len > 0) full2 else pass1_full_text;
        return .{ .ran = true, .kind = kind, .full_text = fb_text, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, null, t1.stats.think_suppress_reason) };
    };
    const full_adj = try decodeClean(entry, aa, gen_adj.items);
    return .{ .ran = true, .kind = kind, .full_text = full_adj, .stats = mergeParallelStats(pass1_stats, t1.stats, t2.stats, st_adj, st_adj.think_suppress_reason) };
}

pub fn currentInflight(srv: *scheduler.Server) i64 {
    return metrics.getInflight(&srv.reg);
}
