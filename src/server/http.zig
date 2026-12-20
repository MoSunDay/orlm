const std = @import("std");
const sampler = @import("../sampling/sampler.zig");

pub const HttpRequest = struct {
    method: []u8,
    path: []u8,
    header_salt: ?[]u8,
    body: []u8,
};

pub fn readHttpRequest(allocator: std.mem.Allocator, stream: std.net.Stream) !HttpRequest {
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();

    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    while (header_end == null) {
        const n = try stream.read(&tmp);
        if (n == 0) return error.EndOfStream;
        try buf.appendSlice(tmp[0..n]);
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
            header_end = idx + 4;
        }
        if (buf.items.len > 64 * 1024 and header_end == null) return error.HeadersTooLarge;
    }

    const hdr = buf.items[0..header_end.?];
    var lines = std.mem.splitSequence(u8, hdr, "\r\n");
    const req_line = lines.next() orelse return error.BadRequest;
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_s = parts.next() orelse return error.BadRequest;
    const path_raw = parts.next() orelse return error.BadRequest;
    const path_s = if (std.mem.indexOfScalar(u8, path_raw, '?')) |q| path_raw[0..q] else path_raw;

    var content_len: usize = 0;
    var header_salt: ?[]u8 = null;
    errdefer if (header_salt) |hs| allocator.free(hs);

    while (lines.next()) |line| {
        if (line.len == 0) break;
        if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
            const k = std.mem.trim(u8, line[0..colon], " \t");
            const v = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(k, "content-length")) {
                content_len = std.fmt.parseInt(usize, v, 10) catch 0;
            } else if (std.ascii.eqlIgnoreCase(k, "x-cache-salt") or std.ascii.eqlIgnoreCase(k, "x-session-id")) {
                if (v.len > 0 and header_salt == null) header_salt = try allocator.dupe(u8, v);
            }
        }
    }

    const already = buf.items.len - header_end.?;
    if (content_len > 128 * 1024 * 1024) return error.BodyTooLarge;

    const body = try allocator.alloc(u8, content_len);
    errdefer allocator.free(body);

    const copy_now = @min(already, content_len);
    if (copy_now > 0) @memcpy(body[0..copy_now], buf.items[header_end.? .. header_end.? + copy_now]);
    var got: usize = copy_now;
    while (got < content_len) {
        const n = try stream.read(body[got..]);
        if (n == 0) return error.EndOfStream;
        got += n;
    }

    const method_out = try allocator.dupe(u8, method_s);
    errdefer allocator.free(method_out);
    const path_out = try allocator.dupe(u8, path_s);
    buf.deinit();

    return .{
        .method = method_out,
        .path = path_out,
        .header_salt = header_salt,
        .body = body,
    };
}

pub fn sendJson(stream: std.net.Stream, status: []const u8, body: []const u8) !void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n", .{ status, body.len });
    try stream.writeAll(hdr);
    try stream.writeAll(body);
}

pub fn extractSalt(obj: std.json.ObjectMap, header_salt: ?[]const u8) ?[]const u8 {
    if (obj.get("cache_salt")) |v| {
        if (v == .string and v.string.len > 0) return v.string;
    }
    if (obj.get("prompt_cache_key")) |v| {
        if (v == .string and v.string.len > 0) return v.string;
    }
    if (obj.get("session_id")) |v| {
        if (v == .string and v.string.len > 0) return v.string;
    }
    if (obj.get("extra_body")) |eb| {
        if (eb == .object) {
            if (eb.object.get("cache_salt")) |v| {
                if (v == .string and v.string.len > 0) return v.string;
            }
            if (eb.object.get("prompt_cache_key")) |v| {
                if (v == .string and v.string.len > 0) return v.string;
            }
            if (eb.object.get("session_id")) |v| {
                if (v == .string and v.string.len > 0) return v.string;
            }
        }
    }
    return header_salt;
}

pub fn extractModel(obj: std.json.ObjectMap) ?[]const u8 {
    if (obj.get("model")) |v| {
        if (v == .string) {
            const t = std.mem.trim(u8, v.string, " \t\r\n");
            if (t.len > 0) return t;
        }
    }
    return null;
}

pub fn extractContinueSession(obj: std.json.ObjectMap) bool {
    if (obj.get("continue_session")) |v| {
        if (v == .bool) return v.bool;
    }
    if (obj.get("use_session_history")) |v| {
        if (v == .bool) return v.bool;
    }
    if (obj.get("session_history")) |v| {
        if (v == .string and std.mem.eql(u8, v.string, "append")) return true;
    }
    if (obj.get("extra_body")) |eb| {
        if (eb == .object) {
            if (eb.object.get("continue_session")) |v| {
                if (v == .bool) return v.bool;
            }
            if (eb.object.get("use_session_history")) |v| {
                if (v == .bool) return v.bool;
            }
        }
    }
    return false;
}

pub fn extractDynareasonPolicy(obj: std.json.ObjectMap) ?[]const u8 {
    if (obj.get("dynareason_policy") orelse obj.get("kb_policy")) |v| {
        if (v == .string and v.string.len > 0) return v.string;
    }
    if (obj.get("extra_body")) |eb| {
        if (eb == .object) {
            if (eb.object.get("dynareason_policy") orelse eb.object.get("kb_policy")) |v| {
                if (v == .string and v.string.len > 0) return v.string;
            }
        }
    }
    return null;
}

pub fn extractSampling(obj: std.json.ObjectMap) sampler.SamplingParams {
    var sp = sampler.SamplingParams{};
    if (obj.get("temperature")) |v| {
        sp.temperature = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.temperature,
        };
    }
    if (obj.get("top_k")) |v| {
        if (v == .integer) sp.top_k = @intCast(v.integer);
    }
    if (obj.get("top_p")) |v| {
        sp.top_p = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.top_p,
        };
    }
    if (obj.get("max_tokens") orelse obj.get("max_completion_tokens") orelse obj.get("n_predict") orelse obj.get("max_output_tokens")) |v| {
        if (v == .integer and v.integer > 0) sp.max_tokens = @intCast(v.integer);
    }
    if (obj.get("seed")) |v| {
        if (v == .integer and v.integer >= 0) sp.seed = @intCast(v.integer);
    }
    if (obj.get("presence_penalty")) |v| {
        sp.presence_penalty = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.presence_penalty,
        };
    }
    if (obj.get("repetition_penalty")) |v| {
        sp.repetition_penalty = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.repetition_penalty,
        };
    }
    if (obj.get("think_suppress")) |v| {
        if (v == .bool) sp.think_suppress = v.bool;
    }
    if (obj.get("max_thinking_tokens") orelse obj.get("think_budget")) |v| {
        if (v == .integer and v.integer > 0) sp.max_thinking_tokens = @intCast(v.integer);
    }
    if (obj.get("think_early_gap")) |v| {
        sp.think_early_gap = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.think_early_gap,
        };
    }
    if (obj.get("loop_probe_dryrun")) |v| {
        if (v == .bool) sp.loop_probe_dryrun = v.bool;
    }
    if (obj.get("loop_margin_tau")) |v| {
        sp.loop_margin_tau = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.loop_margin_tau,
        };
    }
    if (obj.get("loop_entropy_tau")) |v| {
        sp.loop_entropy_tau = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.loop_entropy_tau,
        };
    }
    if (obj.get("loop_struct_margin_tau")) |v| {
        sp.loop_struct_margin_tau = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => sp.loop_struct_margin_tau,
        };
    }
    if (obj.get("loop_max_k")) |v| {
        if (v == .integer and v.integer > 0 and v.integer <= 2) sp.loop_max_k = @intCast(v.integer);
    }
    if (obj.get("extra_body")) |eb| {
        if (eb == .object) {
            if (eb.object.get("think_suppress")) |v| {
                if (v == .bool) sp.think_suppress = v.bool;
            }
            if (eb.object.get("max_thinking_tokens") orelse eb.object.get("think_budget")) |v| {
                if (v == .integer and v.integer > 0) sp.max_thinking_tokens = @intCast(v.integer);
            }
            if (eb.object.get("think_early_gap")) |v| {
                sp.think_early_gap = switch (v) {
                    .float => |f| @floatCast(f),
                    .integer => |n| @floatFromInt(n),
                    else => sp.think_early_gap,
                };
            }
        }
    }
    return sp;
}
