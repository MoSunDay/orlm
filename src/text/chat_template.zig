const std = @import("std");
const tool_call = @import("tool_call.zig");

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
    reasoning_content: ?[]const u8 = null,
    tool_calls_json: ?[]const u8 = null,
};

pub const TemplateOptions = struct {
    enable_thinking: bool = true,
    reasoning_effort: []const u8 = "medium",
    tools_raw_json: ?[]const []const u8 = null,
    add_generation_prompt: bool = true,
    is_qwen4: bool = false,
};

/// Exact Qwen3.8 & Qwen4 chat template formatter.
pub fn applyChatTemplate(
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
    opts: TemplateOptions,
) ![]u8 {
    if (opts.is_qwen4) {
        return applyQwen4ChatTemplate(allocator, messages, opts);
    }
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();

    // 1. Merge leading system/developer messages
    var num_sys: usize = 0;
    var sys_buf = std.ArrayList(u8).init(allocator);
    defer sys_buf.deinit();

    for (messages, 0..) |msg, idx| {
        if (num_sys == idx and (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer"))) {
            const trimmed = std.mem.trim(u8, msg.content, " \t\r\n");
            if (trimmed.len > 0) {
                if (sys_buf.items.len > 0) try sys_buf.append('\n');
                try sys_buf.appendSlice(trimmed);
            }
            num_sys += 1;
        }
    }

    // 2. Reasoning effort instructions
    var reasoning_instr: []const u8 = "";
    if (opts.enable_thinking) {
        if (std.mem.eql(u8, opts.reasoning_effort, "xhigh") or std.mem.eql(u8, opts.reasoning_effort, "high")) {
            reasoning_instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
        } else if (std.mem.eql(u8, opts.reasoning_effort, "low")) {
            reasoning_instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
        }
    }

    // 3. Emit system block (with optional tools XML block)
    const has_tools = if (opts.tools_raw_json) |t| t.len > 0 else false;
    if (has_tools) {
        const tools = opts.tools_raw_json.?;
        try out.appendSlice("<|im_start|>system\n");
        if (reasoning_instr.len > 0) {
            try out.appendSlice(reasoning_instr);
            try out.appendSlice("\n\n");
        }
        try out.appendSlice("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (tools) |t| {
            try out.append('\n');
            try out.appendSlice(t);
        }
        try out.appendSlice("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if (sys_buf.items.len > 0) {
            try out.appendSlice("\n\n");
            try out.appendSlice(sys_buf.items);
        }
        try out.appendSlice("<|im_end|>\n");
    } else if (sys_buf.items.len > 0) {
        try out.appendSlice("<|im_start|>system\n");
        if (reasoning_instr.len > 0) {
            try out.appendSlice(reasoning_instr);
            try out.appendSlice("\n\n");
        }
        try out.appendSlice(sys_buf.items);
        try out.appendSlice("<|im_end|>\n");
    } else if (reasoning_instr.len > 0) {
        try out.appendSlice("<|im_start|>system\n");
        try out.appendSlice(reasoning_instr);
        try out.appendSlice("<|im_end|>\n");
    }

    // 4. Emit conversation messages
    for (messages[num_sys..], num_sys..) |msg, i| {
        const content = std.mem.trim(u8, msg.content, " \t\r\n");
        if (std.mem.eql(u8, msg.role, "user")) {
            try out.appendSlice("<|im_start|>user\n");
            try out.appendSlice(content);
            try out.appendSlice("<|im_end|>\n");
        } else if (std.mem.eql(u8, msg.role, "assistant")) {
            try out.appendSlice("<|im_start|>assistant\n");
            if (msg.reasoning_content) |rc| {
                const rct = std.mem.trim(u8, rc, " \t\r\n");
                try out.appendSlice("<think>\n");
                try out.appendSlice(rct);
                try out.appendSlice("\n</think>\n\n");
            }
            try out.appendSlice(content);
            if (msg.tool_calls_json) |tcj| {
                const xml = try tool_call.formatAssistantToolCalls(allocator, tcj, content.len > 0);
                defer allocator.free(xml);
                try out.appendSlice(xml);
            }
            try out.appendSlice("<|im_end|>\n");
        } else if (std.mem.eql(u8, msg.role, "tool")) {
            const prev_is_tool = (i > num_sys) and std.mem.eql(u8, messages[i - 1].role, "tool");
            const next_is_tool = (i + 1 < messages.len) and std.mem.eql(u8, messages[i + 1].role, "tool");
            if (!prev_is_tool) try out.appendSlice("<|im_start|>user");
            try out.appendSlice("\n<tool_response>\n");
            try out.appendSlice(content);
            try out.appendSlice("\n</tool_response>");
            if (!next_is_tool) try out.appendSlice("<|im_end|>\n");
        }
    }

    // 5. Generation prompt
    if (opts.add_generation_prompt) {
        try out.appendSlice("<|im_start|>assistant\n");
        if (opts.enable_thinking) {
            try out.appendSlice("<think>\n");
        } else {
            try out.appendSlice("<think>\n\n</think>\n\n");
        }
    }

    return out.toOwnedSlice();
}

fn applyQwen4ChatTemplate(
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
    opts: TemplateOptions,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();

    const effort: []const u8 = if (!opts.enable_thinking or std.mem.eql(u8, opts.reasoning_effort, "off"))
        "off"
    else if (std.mem.eql(u8, opts.reasoning_effort, "xhigh") or
        std.mem.eql(u8, opts.reasoning_effort, "low") or
        std.mem.eql(u8, opts.reasoning_effort, "high"))
        opts.reasoning_effort
    else
        "high";

    try out.appendSlice("<|im_start|>system\nReasoning effort is set to ");
    try out.appendSlice(effort);
    try out.append('.');
    if (opts.tools_raw_json) |tools| {
        if (tools.len > 0) {
            try out.appendSlice("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (tools) |t| {
                try out.appendSlice(t);
                try out.append('\n');
            }
            try out.appendSlice("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
    }
    try out.appendSlice("<|im_end|>\n");

    for (messages) |msg| {
        const role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "user")) {
            try out.appendSlice("<|im_start|>");
            try out.appendSlice(role);
            try out.append('\n');
            try out.appendSlice(msg.content);
            try out.appendSlice("<|im_end|>\n");
        } else if (std.mem.eql(u8, role, "assistant")) {
            const content = std.mem.trim(u8, msg.content, " \t\r\n");
            const rc_trimmed = if (msg.reasoning_content) |rc| std.mem.trim(u8, rc, " \t\r\n") else "";
            try out.appendSlice("<|im_start|>assistant\n<think>");
            try out.appendSlice(rc_trimmed);
            try out.appendSlice("</think>");
            try out.appendSlice(content);
            if (msg.tool_calls_json) |tcj| {
                const xml = try tool_call.formatAssistantToolCalls(allocator, tcj, content.len > 0);
                defer allocator.free(xml);
                try out.appendSlice(xml);
            }
            try out.appendSlice("<|im_end|>\n");
        } else if (std.mem.eql(u8, role, "tool")) {
            try out.appendSlice("<|im_start|>tool\n");
            try out.appendSlice(msg.content);
            try out.appendSlice("\n<|im_end|>\n");
        }
    }

    if (opts.add_generation_prompt) {
        try out.appendSlice("<|im_start|>assistant\n<think>");
        if (std.mem.eql(u8, effort, "off")) {
            try out.appendSlice("</think>");
        }
    }

    return out.toOwnedSlice();
}
