const std = @import("std");
const chat_template = @import("../../text/chat_template.zig");
const session = @import("session.zig");

pub const MAX_SESSION_MESSAGES: usize = 256;

fn cloneMessage(
    allocator: std.mem.Allocator,
    role: []const u8,
    content: []const u8,
    reasoning_content: ?[]const u8,
    model_id: ?[]const u8,
    now_ms: i64,
) !session.SessionMessage {
    const r = try allocator.dupe(u8, role);
    errdefer allocator.free(r);
    const c = try allocator.dupe(u8, content);
    errdefer allocator.free(c);
    const rc = if (reasoning_content) |x| (if (x.len > 0) try allocator.dupe(u8, x) else null) else null;
    errdefer if (rc) |x| allocator.free(x);
    const m = if (model_id) |x| (if (x.len > 0) try allocator.dupe(u8, x) else null) else null;
    return .{
        .role = r,
        .content = c,
        .reasoning_content = rc,
        .model_id = m,
        .timestamp_ms = now_ms,
    };
}

fn trimSessionMessages(allocator: std.mem.Allocator, msgs: *std.ArrayList(session.SessionMessage)) void {
    while (msgs.items.len > MAX_SESSION_MESSAGES) {
        const drop_idx: usize = if (msgs.items.len > 1 and std.mem.eql(u8, msgs.items[0].role, "system")) 1 else 0;
        const dropped = msgs.orderedRemove(drop_idx);
        session.freeMessage(allocator, dropped);
    }
}

/// Records a completed chat/responses turn into the cross-model SaltSession transcript.
pub fn recordSessionTurn(
    store: *session.SharedSaltStore,
    salt_opt: ?[]const u8,
    model_id: []const u8,
    input_msgs: []const chat_template.ChatMessage,
    assistant_content: []const u8,
    assistant_reasoning: ?[]const u8,
    append_mode: bool,
) !void {
    const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
    if (salt.len == 0) return;

    store.mu.lock();
    defer store.mu.unlock();

    store.tick += 1;
    const sess = try session.getOrCreateSessionLocked(store, salt);
    _ = try session.touchSessionModelLocked(store, sess, model_id);
    const now = std.time.milliTimestamp();

    if (append_mode) {
        const has_sys = sess.messages.items.len > 0 and std.mem.eql(u8, sess.messages.items[0].role, "system");
        for (input_msgs, 0..) |im, idx| {
            if (idx == 0 and has_sys and std.mem.eql(u8, im.role, "system") and std.mem.eql(u8, im.content, sess.messages.items[0].content)) {
                continue;
            }
            try sess.messages.append(try cloneMessage(store.allocator, im.role, im.content, im.reasoning_content, null, now));
        }
    } else {
        var new_msgs = std.ArrayList(session.SessionMessage).init(store.allocator);
        errdefer {
            for (new_msgs.items) |m| session.freeMessage(store.allocator, m);
            new_msgs.deinit();
        }
        for (input_msgs, 0..) |im, idx| {
            var prev_model: ?[]const u8 = null;
            if (idx < sess.messages.items.len) {
                const old = sess.messages.items[idx];
                if (std.mem.eql(u8, old.role, im.role) and std.mem.eql(u8, old.content, im.content)) {
                    prev_model = old.model_id;
                }
            }
            try new_msgs.append(try cloneMessage(store.allocator, im.role, im.content, im.reasoning_content, prev_model, now));
        }
        for (sess.messages.items) |m| session.freeMessage(store.allocator, m);
        sess.messages.deinit();
        sess.messages = new_msgs;
    }

    try sess.messages.append(try cloneMessage(store.allocator, "assistant", assistant_content, assistant_reasoning, model_id, now));
    trimSessionMessages(store.allocator, &sess.messages);
    sess.total_turns += 1;
    sess.last_access_ms = now;
}

/// Builds a combined message list (`recorded session history + incoming messages`) in request arena `aa`
/// for incremental cross-model continuation (`continue_session: true`).
pub fn buildContinuedMessages(
    store: *session.SharedSaltStore,
    aa: std.mem.Allocator,
    salt_opt: ?[]const u8,
    incoming: []const chat_template.ChatMessage,
) ![]chat_template.ChatMessage {
    const salt = if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
    var out = std.ArrayList(chat_template.ChatMessage).init(aa);

    if (salt.len > 0) {
        store.mu.lock();
        defer store.mu.unlock();
        if (store.sessions.get(salt)) |sess| {
            for (sess.messages.items) |m| {
                try out.append(.{
                    .role = try aa.dupe(u8, m.role),
                    .content = try aa.dupe(u8, m.content),
                    .reasoning_content = if (m.reasoning_content) |rc| try aa.dupe(u8, rc) else null,
                });
            }
        }
    }

    const has_sys = out.items.len > 0 and std.mem.eql(u8, out.items[0].role, "system");
    for (incoming, 0..) |im, idx| {
        if (idx == 0 and has_sys and std.mem.eql(u8, im.role, "system") and std.mem.eql(u8, im.content, out.items[0].content)) {
            continue;
        }
        try out.append(im);
    }
    return out.items;
}
