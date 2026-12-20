const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");

/// Pure-functional Global Goal & Constraint Anchor Extractor + Domain Pitfall Builder (Round 5 Phase 1).
/// Extracts a compact (<= 520B / ~140 tok) UTF-8-safe anchor of the user's ACTUAL original goal,
/// equations, numerical limits, and question ask so live KV/GDN injection refreshes all 48 decaying
/// GDN states + 16 Full-Attention layers with the exact global objective upon Review trigger.
pub const ReviewKind = enum(u8) {
    none = 0,
    missing_path = 1,
    verify_conclusion = 2,
    stall_pivot = 3,
};

pub fn kindName(k: ReviewKind) []const u8 {
    return switch (k) {
        .none => "",
        .missing_path => "missing_path",
        .verify_conclusion => "verify_conclusion",
        .stall_pivot => "stall_pivot",
    };
}

pub const DomainKind = enum(u8) {
    general = 0,
    math = 1,
    code = 2,
    tool = 3,
    multimodal = 4,
};

pub const MAX_ANCHOR_BYTES: usize = 520;

pub const GoalAnchor = struct {
    domain: DomainKind = .general,
    buf: [MAX_ANCHOR_BYTES]u8 = .{0} ** MAX_ANCHOR_BYTES,
    len: usize = 0,

    pub fn slice(self: *const GoalAnchor) []const u8 {
        return self.buf[0..self.len];
    }
};

fn containsI(hay: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or hay.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        var ok = true;
        for (needle, 0..) |nc, j| {
            if (std.ascii.toLower(hay[i + j]) != std.ascii.toLower(nc)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

pub fn classifyDomain(user_text: []const u8, full_prompt: []const u8, is_multimodal: bool) DomainKind {
    if (is_multimodal or std.mem.indexOf(u8, full_prompt, "<|vision_start|>") != null) return .multimodal;
    if (std.mem.indexOf(u8, full_prompt, "<tools>") != null or std.mem.indexOf(u8, full_prompt, "<tool_call>") != null) return .tool;
    if (containsI(user_text, "standard input") or
        containsI(user_text, "stdin") or
        containsI(user_text, "time limit") or
        containsI(user_text, "def ") or
        containsI(user_text, "write a python") or
        containsI(user_text, "sample input") or
        containsI(user_text, "output a single integer") and containsI(user_text, "test case"))
    {
        return .code;
    }
    if (std.mem.indexOf(u8, user_text, "\\boxed") != null or
        containsI(user_text, "remainder when") or
        containsI(user_text, "compute ") or
        containsI(user_text, "find the ") or
        containsI(user_text, "polynomial") or
        containsI(user_text, "triangle") or
        containsI(user_text, "positive integer"))
    {
        return .math;
    }
    return .general;
}

fn utf8TruncEnd(s: []const u8, max_b: usize) usize {
    if (s.len <= max_b) return s.len;
    var n = max_b;
    while (n > 0 and (s[n] & 0xC0) == 0x80) : (n -= 1) {}
    return n;
}

fn utf8TruncStart(s: []const u8, start_b: usize) usize {
    if (start_b >= s.len) return s.len;
    var n = start_b;
    while (n < s.len and (s[n] & 0xC0) == 0x80) : (n += 1) {}
    return n;
}

fn appendCompactClean(dst: []u8, pos: *usize, src: []const u8) void {
    var prev_space = (pos.* == 0);
    var i: usize = 0;
    while (i < src.len and pos.* < dst.len) {
        // Strip ChatML / vision placeholder markers cleanly
        if (std.mem.startsWith(u8, src[i..], "<|vision_start|>")) {
            if (std.mem.indexOfPos(u8, src, i, "<|vision_end|>")) |ve| {
                i = ve + "<|vision_end|>".len;
                continue;
            }
        }
        if (std.mem.startsWith(u8, src[i..], "<|im_end|>") or std.mem.startsWith(u8, src[i..], "<|im_start|>")) {
            break;
        }
        const b = src[i];
        if (b == '\r' or b == '\n' or b == '\t' or b == ' ') {
            if (!prev_space and pos.* < dst.len) {
                dst[pos.*] = ' ';
                pos.* += 1;
                prev_space = true;
            }
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(b) catch {
            i += 1;
            continue;
        };
        if (i + seq_len <= src.len and pos.* + seq_len <= dst.len) {
            @memcpy(dst[pos.* .. pos.* + seq_len], src[i .. i + seq_len]);
            pos.* += seq_len;
            prev_space = false;
            i += seq_len;
        } else {
            break;
        }
    }
    while (pos.* > 0 and dst[pos.* - 1] == ' ') : (pos.* -= 1) {}
}

pub fn extractAnchorFromText(full_prompt: []const u8, is_multimodal: bool) GoalAnchor {
    var user_slice = full_prompt;
    const u_tag = "<|im_start|>user\n";
    if (std.mem.lastIndexOf(u8, full_prompt, u_tag)) |ustart| {
        const body = full_prompt[ustart + u_tag.len ..];
        user_slice = if (std.mem.indexOf(u8, body, "<|im_end|>")) |uend| body[0..uend] else body;
    }

    var out = GoalAnchor{ .domain = classifyDomain(user_slice, full_prompt, is_multimodal) };
    if (user_slice.len <= MAX_ANCHOR_BYTES) {
        appendCompactClean(&out.buf, &out.len, user_slice);
        return out;
    }

    // Preserve opening problem setup (~210B) + closing target/constraints/limits (~295B)
    const head_n = utf8TruncEnd(user_slice, 210);
    appendCompactClean(out.buf[0..215], &out.len, user_slice[0..head_n]);
    const sep = " ... ";
    if (out.len + sep.len < MAX_ANCHOR_BYTES) {
        @memcpy(out.buf[out.len .. out.len + sep.len], sep);
        out.len += sep.len;
    }
    const tail_raw_start = if (user_slice.len > 300) user_slice.len - 300 else head_n;
    const tail_start = utf8TruncStart(user_slice, @max(head_n, tail_raw_start));
    var tail_len: usize = 0;
    appendCompactClean(out.buf[out.len..MAX_ANCHOR_BYTES], &tail_len, user_slice[tail_start..]);
    out.len += tail_len;
    return out;
}

/// Decode the unexpanded prompt tokens once at `initSeq` to extract exact original Goal & Constraints.
pub fn extractFromPromptTokens(
    tok: *const tokenizer.Tokenizer,
    allocator: std.mem.Allocator,
    prompt_tokens: []const i32,
    is_multimodal: bool,
) GoalAnchor {
    if (prompt_tokens.len == 0) return .{ .domain = if (is_multimodal) .multimodal else .general };
    const start_tok: usize = if (prompt_tokens.len > 2048) prompt_tokens.len - 2048 else 0;
    const decoded = tokenizer.decode(tok, allocator, prompt_tokens[start_tok..]) catch return .{
        .domain = if (is_multimodal) .multimodal else .general,
    };
    defer allocator.free(decoded);
    // For very long tool prompts (>2048 tokens), `<tools>` may be in the system prefix before start_tok
    var anchor = extractAnchorFromText(decoded, is_multimodal);
    if (start_tok > 0 and anchor.domain != .tool and anchor.domain != .multimodal) {
        const head_end: usize = @min(prompt_tokens.len, 256);
        const sys_dec = tokenizer.decode(tok, allocator, prompt_tokens[0..head_end]) catch null;
        if (sys_dec) |sd| {
            defer allocator.free(sd);
            if (std.mem.indexOf(u8, sd, "<tools>") != null) anchor.domain = .tool;
        }
    }
    return anchor;
}

pub fn domainPitfallChecklist(kind: ReviewKind, domain: DomainKind) []const u8 {
    return switch (kind) {
        .none => "",
        .stall_pivot => switch (domain) {
            .code => "Identify the flaw or TLE trap in the stalled approach, switch to a clean optimal algorithm, verify edge cases (N=1, 0, overflow, sample I/O), and write the solution concisely:\n",
            .math => "Identify the hidden assumption or algebraic dead-end causing this stall, switch to a cleaner direct method, verify the EXACT target quantity asked, and solve concisely:\n",
            .tool => "Re-check every tool schema against the user's exact request: if no tool fits, answer in plain text with NO tool call; if multiple tasks are requested, emit all parallel calls:\n",
            .multimodal => "Re-examine every label, unit, sign, scale, and geometric relation directly from the image against the question, discard the stalled path, and solve concisely:\n",
            .general => "Identify the flaw or missed condition causing this stall, discard the dead-end branch, and solve cleanly from first principles:\n",
        },
        .missing_path => switch (domain) {
            .tool => "Wait — strictly audit ALL tool schemas against the user's exact request: (1) Is this an irrelevance trap where NO tool actually fits (must emit plain text, NO tool call)? (2) Are multiple parallel calls or exact required parameters missing?\n",
            else => "Wait — I may have rushed past a constraint, hidden condition, or edge case in the original goal above. Let me verify every requirement one by one:\n",
        },
        .verify_conclusion => switch (domain) {
            .math => "Wait — strictly verify against the original target above: (1) Did I answer the EXACT quantity asked (e.g. remainder/sum/m+n, not an intermediate)? (2) Re-check signs, factors of 2, double-counting, boundary/degenerate cases (0, 1, equality), and key arithmetic:\n",
            .code => "Wait — strictly verify against ALL problem constraints above: (1) Time/memory bound for max N, (2) Edge cases (N=0/1, negative/zero, duplicates, 64-bit overflow, off-by-one), (3) Hand-trace the sample input/output step-by-step:\n",
            .tool => "Wait — strictly audit the planned tool call(s) against the user's exact words and schemas: (1) If NO tool truly applies or a required parameter is unavailable, output NO tool call! (2) Verify every parallel call and exact parameter value:\n",
            .multimodal => "Wait — re-examine the image against the exact question above: verify every number, axis label, unit, sign, geometric relation, and option letter (A-J) to rule out any visual misread or trap:\n",
            .general => "Wait — verify my conclusion against every condition, exception, and potential trap in the original question above:\n",
        },
    };
}

/// Build & encode the live KV/GDN Global Goal Re-Anchor + Domain Pitfall cue (`~100-190` tokens).
pub fn encodeAnchoredCue(
    tok: *const tokenizer.Tokenizer,
    allocator: std.mem.Allocator,
    kind: ReviewKind,
    anchor: *const GoalAnchor,
) ![]i32 {
    if (kind == .none) return try allocator.alloc(i32, 0);
    const checklist = domainPitfallChecklist(kind, anchor.domain);
    const header: []const u8 = switch (kind) {
        .none => "",
        .missing_path => "\n[Global Goal & Missing-Path Check] Target: ",
        .verify_conclusion => "\n[Global Goal & Pitfall Check] Target: ",
        .stall_pivot => "\n[Global Goal Re-Anchor] Pause — current path is drifting/stalling. Original target: ",
    };
    const body = if (anchor.len > 0)
        try std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{ header, anchor.slice(), checklist })
    else
        try std.fmt.allocPrint(allocator, "\n{s}", .{checklist});
    defer allocator.free(body);
    return tokenizer.encode(tok, allocator, body, false);
}
