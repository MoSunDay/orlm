const std = @import("std");
const ct = @import("../text/chat_template.zig");
const tool_protocol = @import("tool_protocol.zig");

pub const MuseTemplateOptions = struct {
    reasoning_effort: []const u8 = "medium",
    cutoff_date: []const u8 = "2026-02-28",
    current_date: ?[]const u8 = null,
    add_generation_prompt: bool = true,
    tools_raw_json: ?[]const []const u8 = null,
    tool_names: ?[]const ?[]const u8 = null,
};

pub const MuseParsedOutput = struct {
    reasoning: []const u8,
    content: []const u8,
};

fn reasoningStrengthNum(effort: []const u8) []const u8 {
    if (std.mem.eql(u8, effort, "low")) return "8";
    if (std.mem.eql(u8, effort, "medium")) return "32";
    if (std.mem.eql(u8, effort, "high")) return "256";
    if (std.mem.eql(u8, effort, "xhigh")) return "512";
    return "32";
}

fn appendEscaped(out: *std.ArrayList(u8), text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        if (i + 2 <= text.len and text[i] == '<' and text[i + 1] == '|') {
            try out.appendSlice("< |");
            i += 2;
        } else if (i + 7 <= text.len and std.mem.eql(u8, text[i .. i + 7], "<image>")) {
            try out.appendSlice("< image>");
            i += 7;
        } else if (i + 7 <= text.len and std.mem.eql(u8, text[i .. i + 7], "<video>")) {
            try out.appendSlice("< video>");
            i += 7;
        } else {
            try out.append(text[i]);
            i += 1;
        }
    }
}

fn appendEscapedSystemInstructions(out: *std.ArrayList(u8), text: []const u8) !void {
    var escaped = std.ArrayList(u8).init(out.allocator);
    defer escaped.deinit();
    try appendEscaped(&escaped, text);
    const s = escaped.items;
    var i: usize = 0;
    while (i < s.len) {
        if (i + 16 <= s.len) {
            const sub = s[i .. i + 16];
            if (std.mem.eql(u8, sub, "Reasoning effort")) {
                try out.appendSlice("Reasoning strength");
                i += 16;
                continue;
            }
            if (std.mem.eql(u8, sub, "Reasoning Effort")) {
                try out.appendSlice("Reasoning Strength");
                i += 16;
                continue;
            }
            if (std.mem.eql(u8, sub, "reasoning effort")) {
                try out.appendSlice("reasoning strength");
                i += 16;
                continue;
            }
            if (std.mem.eql(u8, sub, "REASONING EFFORT")) {
                try out.appendSlice("REASONING STRENGTH");
                i += 16;
                continue;
            }
        }
        try out.append(s[i]);
        i += 1;
    }
}

fn containsReasoningStrengthLower(s: []const u8) bool {
    const needle = "reasoning strength:";
    if (s.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= s.len) : (i += 1) {
        var ok = true;
        for (needle, 0..) |nc, k| {
            if (std.ascii.toLower(s[i + k]) != nc) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

/// Exact Muse Glimmer 1.5 chat template matching `chat_template.jinja`.
pub fn applyMuseChatTemplate(
    allocator: std.mem.Allocator,
    messages: []const ct.ChatMessage,
    opts: MuseTemplateOptions,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();

    try out.appendSlice("<|begin_of_text|>");

    var rest_start: usize = 0;
    var instr_buf = std.ArrayList(u8).init(allocator);
    defer instr_buf.deinit();

    if (messages.len > 0 and (std.mem.eql(u8, messages[0].role, "system") or std.mem.eql(u8, messages[0].role, "developer"))) {
        try appendEscapedSystemInstructions(&instr_buf, messages[0].content);
        rest_start = 1;
    }

    // System message block
    try out.appendSlice("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: ");
    try out.appendSlice(opts.cutoff_date);
    try out.append('.');
    if (opts.current_date) |cd| {
        if (cd.len > 0) {
            try out.appendSlice("\n\nCurrent date: ");
            try out.appendSlice(cd);
            try out.append('.');
        }
    }
    if (instr_buf.items.len > 0) {
        try out.appendSlice("\n\n");
        try out.appendSlice(instr_buf.items);
    }
    if (opts.tools_raw_json) |tools| {
        if (tools.len > 0) {
            try out.appendSlice("\n\n");
            try tool_protocol.renderToolDefs(&out, allocator, tools);
        }
    }
    if (!containsReasoningStrengthLower(instr_buf.items)) {
        try out.appendSlice("\n\nReasoning strength: ");
        try out.appendSlice(reasoningStrengthNum(opts.reasoning_effort));
        try out.append('.');
    }
    try out.appendSlice("\n\n");
    try tool_protocol.renderValidRecipients(&out, allocator, opts.tools_raw_json);
    try out.appendSlice("<|eot|>");

    // Remaining messages
    const rest = messages[rest_start..];
    for (rest, 0..) |msg, ridx| {
        const orig_idx = rest_start + ridx;
        const end_token: []const u8 = if (ridx + 1 < rest.len and std.mem.eql(u8, rest[ridx + 1].role, msg.role)) "<|eom|>" else "<|eot|>";
        if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
            try out.appendSlice("<|start|>");
            try out.appendSlice(msg.role);
            try out.appendSlice("<|message|>");
            try appendEscaped(&out, msg.content);
            try out.appendSlice("<|eot|>");
        } else if (std.mem.eql(u8, msg.role, "user")) {
            try out.appendSlice("<|start|>user<|message|>");
            try appendEscaped(&out, msg.content);
            try out.appendSlice("<|eot|>");
        } else if (std.mem.eql(u8, msg.role, "tool")) {
            const tname: []const u8 = if (opts.tool_names) |tns|
                (if (orig_idx < tns.len) (tns[orig_idx] orelse "tool") else "tool")
            else
                "tool";
            try tool_protocol.renderToolMessage(&out, tname, msg.content);
        } else if (std.mem.eql(u8, msg.role, "assistant")) {
            if (msg.reasoning_content) |rc| {
                if (rc.len > 0) {
                    try out.appendSlice("<|start|>assistant to=self<|message|>");
                    try appendEscaped(&out, rc);
                    try out.appendSlice("<|eom|>");
                }
            }
            if (msg.tool_calls_json) |tcj| {
                if (tcj.len > 0) {
                    if (msg.content.len > 0) {
                        try out.appendSlice("<|start|>assistant to=commentary<|message|>");
                        try appendEscaped(&out, msg.content);
                        try out.appendSlice("<|eom|>");
                    }
                    try tool_protocol.renderAtemCalls(&out, allocator, tcj, end_token);
                    continue;
                }
            }
            if (msg.content.len > 0 or msg.reasoning_content == null or msg.reasoning_content.?.len == 0) {
                try out.appendSlice("<|start|>assistant to=user<|message|>");
                try appendEscaped(&out, msg.content);
                try out.appendSlice("<|eot|>");
            }
        }
    }

    if (opts.add_generation_prompt) {
        try out.appendSlice("<|start|>assistant");
    }

    return out.toOwnedSlice();
}

/// Splits raw generated Muse assistant text (starting right after `<|start|>assistant`)
/// into `reasoning` (from `to=self`) and `content` (from `to=user` / fallback).
pub fn splitMuseAssistantOutput(raw: []const u8) MuseParsedOutput {
    const self_tag = " to=self<|message|>";
    const user_tag = " to=user<|message|>";
    const eom_tag = "<|eom|>";
    const eot_tag = "<|eot|>";

    var reasoning: []const u8 = "";
    var rest = raw;

    if (std.mem.startsWith(u8, rest, self_tag)) {
        const after_self = rest[self_tag.len..];
        if (std.mem.indexOf(u8, after_self, eom_tag)) |eom_idx| {
            reasoning = std.mem.trim(u8, after_self[0..eom_idx], "\r\n");
            rest = after_self[eom_idx + eom_tag.len ..];
        } else {
            // Truncated inside reasoning
            const end_i = std.mem.indexOf(u8, after_self, eot_tag) orelse after_self.len;
            return .{ .reasoning = std.mem.trim(u8, after_self[0..end_i], "\r\n"), .content = "" };
        }
    }

    if (std.mem.indexOf(u8, rest, user_tag)) |u_idx| {
        const after_u = rest[u_idx + user_tag.len ..];
        const end_i = std.mem.indexOf(u8, after_u, eot_tag) orelse
            (std.mem.indexOf(u8, after_u, "<|end_of_text|>") orelse after_u.len);
        return .{
            .reasoning = reasoning,
            .content = std.mem.trim(u8, after_u[0..end_i], "\r\n"),
        };
    }

    // Fallback: strip any leading `<|start|>assistant ...<|message|>`
    if (std.mem.indexOf(u8, rest, "<|message|>")) |m_idx| {
        const after_m = rest[m_idx + "<|message|>".len ..];
        const end_i = std.mem.indexOf(u8, after_m, eot_tag) orelse after_m.len;
        return .{ .reasoning = reasoning, .content = std.mem.trim(u8, after_m[0..end_i], "\r\n") };
    }
    const end_i = std.mem.indexOf(u8, rest, eot_tag) orelse rest.len;
    return .{ .reasoning = reasoning, .content = std.mem.trim(u8, rest[0..end_i], "\r\n") };
}
