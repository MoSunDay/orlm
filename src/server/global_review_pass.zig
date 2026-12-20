const std = @import("std");
const chat_template = @import("../text/chat_template.zig");
const tokenizer = @import("../text/tokenizer.zig");
const sampler = @import("../sampling/sampler.zig");
const types = @import("../model/types.zig");
const model_pool = @import("model_pool.zig");
const scheduler = @import("scheduler.zig");
const global_branch_judge = @import("global_branch_judge.zig");
const vision_mod = @import("../vision/root.zig");

/// Pure-functional Clean-KV Global-Context Audit Pass (Round 2 Final Architecture).
/// Eliminates KV context pollution by discarding Pass-1's raw `<think>` trace and re-evaluating
/// ONLY `[Original Prompt + Tools] + [Compact Pass-1 Candidate Answer]` in dense full attention
/// strictly when Pass-1 telemetry detects high-ambiguity missing-path or error risk.
/// High-confidence Easy queries and low-entropy Hard answers skip 100% (0 extra compute).
pub const AuditKind = enum(u8) {
    none = 0,
    tool_schema_audit = 1,
    hard_answer_audit = 2,
};

pub const AuditResult = struct {
    ran: bool = false,
    kind: AuditKind = .none,
    full_text: []const u8 = "",
    stats: types.GenerateStats = .{},
};

pub fn classifyAudit(
    enabled: bool,
    st: types.GenerateStats,
    has_tools: bool,
    answer_len: usize,
) AuditKind {
    if (!enabled) return .none;

    // Gate 1: Ambiguous multi-tool / missing-path schema audit (0% activation on Easy-50 & confident 1-tool queries)
    if (has_tools) {
        if (st.avg_token_entropy >= 0.16 and st.think_tokens >= 26 and st.loop_triggered_tokens >= 1) {
            return .tool_schema_audit;
        }
        return .none;
    }

    // Gate 2: High-entropy finite-length hard reasoning bug-audit (skips Easy-50 & 16K budget-capped runs)
    if (st.avg_token_entropy >= 0.30 and
        st.think_tokens >= 250 and
        st.think_tokens <= 4096 and
        answer_len > 0 and
        (st.think_suppressed or st.loop_triggered_tokens >= 20))
    {
        return .hard_answer_audit;
    }

    return .none;
}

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

pub fn auditPrompt(kind: AuditKind) []const u8 {
    return switch (kind) {
        .none => "",
        .tool_schema_audit => "Carefully audit the tool call(s) above against the original request and ALL tool schemas:\n" ++
            "1. If the user asked for multiple independent tasks/locations/items, verify EVERY requested tool call is emitted in parallel.\n" ++
            "2. Check every parameter value (such as category, location, prompt, destination) strictly against the user's words.\n" ++
            "3. If NO tool actually fits the user's request, do NOT emit any tool call—answer directly in plain text.\n" ++
            "If already completely accurate, output the exact same call(s); otherwise output the corrected final response.",
        .hard_answer_audit => "Global Context Verification: Independently verify the draft solution above against every requirement, " ++
            "constraint, and sample/edge case in the original problem statement.\n" ++
            "- Trace concrete small/boundary test cases and verify every algebraic step, sign, condition, or index.\n" ++
            "- If you prove any bug, missing case, or flaw, fix it thoroughly and output the complete corrected final solution.\n" ++
            "- If the draft is completely verified with zero flaws, output the exact same final answer/code cleanly.",
    };
}

/// Execute Clean-KV Global-Context Audit via the native ORLM batch scheduler when Pass-1 triggers Gate 1 or 2.
/// Combines Pass-1 + Pass-2 token/timing telemetry honestly so reported tok/s reflects true wall-clock decode speed!
pub fn maybeRunCleanKvAudit(
    srv: *scheduler.Server,
    model_idx: usize,
    entry: *const model_pool.ModelEntry,
    aa: std.mem.Allocator,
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
) !AuditResult {
    const enabled = entry.engine != null and entry.engine.?.clean_kv_audit_default;
    const inflight = global_branch_judge.currentInflight(srv);
    const esc = global_branch_judge.classifyEscalation(enabled, pass1_stats, tools_raw.len > 0, pass1_content.len, inflight);
    if (esc == .none) return .{};

    // Round-3 Parallel Unbiased Clean-KV Exploration + Global Adjudicator (c=1 / low-concurrency path)
    if (esc == .tool_parallel_judge or esc == .hard_parallel_judge) {
        const jres = try global_branch_judge.runParallelCleanKvJudge(
            srv,
            model_idx,
            entry,
            aa,
            esc,
            effective_msgs,
            images,
            tools_raw,
            prompt_ids,
            enable_thinking,
            reasoning_effort,
            sp,
            stops,
            pass1_full_text,
            pass1_content,
            pass1_stats,
        );
        if (jres.ran) {
            return .{
                .ran = true,
                .kind = if (esc == .tool_parallel_judge) .tool_schema_audit else .hard_answer_audit,
                .full_text = jres.full_text,
                .stats = jres.stats,
            };
        }
        return .{};
    }

    // High-concurrency c=4 graceful fallback: lightweight single Clean-KV audit (protects c=4 throughput!)
    const kind: AuditKind = if (tools_raw.len > 0) .tool_schema_audit else .hard_answer_audit;

    // Build Clean-KV context: Original messages + compact Pass-1 answer ONLY (ZERO polluted <think>!)
    const draft_slice = if (pass1_content.len > 0) safeUtf8Prefix(pass1_content, 6000) else "(empty draft)";

    var audit_msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
    try audit_msgs.ensureTotalCapacity(effective_msgs.len + 2);
    try audit_msgs.appendSlice(effective_msgs);
    try audit_msgs.append(.{ .role = "assistant", .content = draft_slice, .reasoning_content = null });
    try audit_msgs.append(.{ .role = "user", .content = auditPrompt(kind), .reasoning_content = null });

    const rendered2 = try chat_template.applyChatTemplate(aa, audit_msgs.items, .{
        .enable_thinking = enable_thinking,
        .reasoning_effort = reasoning_effort,
        .tools_raw_json = if (tools_raw.len > 0) tools_raw else null,
        .add_generation_prompt = true,
        .is_qwen4 = entry.cfg.is_qwen4,
    });
    const prompt_ids2 = try tokenizer.encode(entry.tok, aa, rendered2, true);

    var sp2 = sp;
    sp2.temperature = 0.0;
    sp2.max_tokens = if (kind == .tool_schema_audit) @min(sp.max_tokens, 1536) else @min(sp.max_tokens, 4096);

    var gen_ids2 = std.ArrayList(i32).init(srv.allocator);
    defer gen_ids2.deinit();

    var breq2 = scheduler.BatchRequest{
        .model_idx = model_idx,
        .prompt_ids = prompt_ids2,
        .images = images,
        .salt = null,
        .sp = sp2,
        .stops = stops,
        .endpoint = .chat,
        .out_tokens = &gen_ids2,
    };
    const st2 = scheduler.runRequestBlocking(srv, &breq2) catch return .{};

    var emit_len2 = gen_ids2.items.len;
    if (emit_len2 > 0 and (gen_ids2.items[emit_len2 - 1] == entry.tok.eos_id or gen_ids2.items[emit_len2 - 1] == entry.tok.im_end_id)) {
        emit_len2 -= 1;
    }
    const full_text2 = try sanitizeUtf8(aa, try tokenizer.decode(entry.tok, aa, gen_ids2.items[0..emit_len2]));

    // Honest cumulative telemetry across Pass 1 + Clean-KV Audit Pass 2 (keep prefill_ms & decode_ms properly separated)
    var merged = pass1_stats;
    merged.generated_tokens += st2.generated_tokens;
    merged.decode_ms += st2.decode_ms;
    merged.prefill_ms += st2.prefill_ms;
    merged.vision_encode_ms += st2.vision_encode_ms;
    merged.vision_cache_hits += st2.vision_cache_hits;
    merged.vision_cache_misses += st2.vision_cache_misses;
    merged.think_tokens += st2.think_tokens;
    merged.draft_total += st2.draft_total;
    merged.draft_accepted += st2.draft_accepted;
    merged.loop_triggered_tokens += st2.loop_triggered_tokens;
    merged.loop_total_tokens += st2.loop_total_tokens;
    merged.loop_k2_tokens += st2.loop_k2_tokens;
    merged.loop_struct_tokens += st2.loop_struct_tokens;
    merged.think_suppressed = pass1_stats.think_suppressed or st2.think_suppressed;
    if (st2.think_suppress_reason != .none) merged.think_suppress_reason = st2.think_suppress_reason;

    return .{
        .ran = true,
        .kind = kind,
        .full_text = full_text2,
        .stats = merged,
    };
}
