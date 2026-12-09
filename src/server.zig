const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");
const model = @import("model.zig");
const sampler = @import("sampler.zig");
const salt_cache = @import("salt_cache.zig");

pub const Server = struct {
    allocator: std.mem.Allocator,
    engine: *model.Engine,
    tok: *const tokenizer.Tokenizer,
    model_name: []const u8,
    host: []const u8,
    port: u16,
    mu: std.Thread.Mutex = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        engine: *model.Engine,
        tok: *const tokenizer.Tokenizer,
        model_name: []const u8,
        host: []const u8,
        port: u16,
    ) Server {
        return .{
            .allocator = allocator,
            .engine = engine,
            .tok = tok,
            .model_name = model_name,
            .host = host,
            .port = port,
        };
    }

    pub fn run(self: *Server) !void {
        const addr = try std.net.Address.parseIp(self.host, self.port);
        var listener = try addr.listen(.{ .reuse_address = true, .kernel_backlog = 128 });
        defer listener.deinit();

        std.debug.print("[ORLM] HTTP server listening on http://{s}:{d} (model={s})\n", .{
            self.host, self.port, self.model_name,
        });

        while (true) {
            const conn = listener.accept() catch |err| {
                std.debug.print("[ORLM] accept err: {}\n", .{err});
                continue;
            };
            const th = std.Thread.spawn(.{}, handleConnThread, .{ self, conn }) catch {
                conn.stream.close();
                continue;
            };
            th.detach();
        }
    }

    fn handleConnThread(self: *Server, conn: std.net.Server.Connection) void {
        defer conn.stream.close();
        self.handleConnection(conn.stream) catch |err| {
            if (err != error.EndOfStream and err != error.ConnectionResetByPeer and err != error.BrokenPipe) {
                std.debug.print("[ORLM] conn error: {}\n", .{err});
            }
        };
    }

    fn readHttpRequest(allocator: std.mem.Allocator, stream: std.net.Stream) !struct {
        method: []u8,
        path: []u8,
        header_salt: ?[]u8,
        body: []u8,
    } {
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
                } else if (std.ascii.eqlIgnoreCase(k, "x-cache-salt")) {
                    if (v.len > 0) header_salt = try allocator.dupe(u8, v);
                }
            }
        }

        const already = buf.items.len - header_end.?;
        if (content_len > 64 * 1024 * 1024) return error.BodyTooLarge;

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

    fn sendJson(stream: std.net.Stream, status: []const u8, body: []const u8) !void {
        var hdr_buf: [512]u8 = undefined;
        const hdr = try std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n", .{ status, body.len });
        try stream.writeAll(hdr);
        try stream.writeAll(body);
    }

    fn handleConnection(self: *Server, stream: std.net.Stream) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const req = try readHttpRequest(aa, stream);

        if (std.mem.eql(u8, req.method, "OPTIONS")) {
            try stream.writeAll("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Cache-Salt\r\nConnection: close\r\n\r\n");
            return;
        }

        if (std.mem.eql(u8, req.path, "/health")) {
            const resp = try std.fmt.allocPrint(aa, "{{\"status\":\"ok\",\"max_context_tokens\":{d}}}", .{self.engine.maxContextTokens()});
            try sendJson(stream, "200 OK", resp);
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/models")) {
            const resp = try std.fmt.allocPrint(aa, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"orlm\",\"max_model_len\":{d}}}]}}", .{
                self.model_name, self.engine.maxContextTokens(),
            });
            try sendJson(stream, "200 OK", resp);
            return;
        }
        if (std.mem.eql(u8, req.path, "/contexts")) {
            try self.handleContexts(aa, stream);
            return;
        }
        if (std.mem.eql(u8, req.path, "/metrics")) {
            try self.handleMetrics(aa, stream);
            return;
        }
        if (std.mem.eql(u8, req.path, "/tokenize")) {
            try self.handleTokenize(aa, stream, req.body);
            return;
        }
        if (std.mem.eql(u8, req.path, "/completion") or std.mem.eql(u8, req.path, "/v1/completions")) {
            try self.handleCompletion(aa, stream, req.body, req.header_salt, std.mem.eql(u8, req.path, "/v1/completions"));
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
            try self.handleChatCompletions(aa, stream, req.body, req.header_salt);
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/responses")) {
            try self.handleResponses(aa, stream, req.body, req.header_salt);
            return;
        }

        try sendJson(stream, "404 Not Found", "{\"error\":\"not found\"}");
    }

    fn handleContexts(self: *Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
        self.mu.lock();
        defer self.mu.unlock();

        var out = std.ArrayList(u8).init(aa);
        const w = out.writer();
        const sm = &self.engine.salt_mgr;
        try w.print(
            "{{\"max_context_tokens\":{d},\"max_contexts\":{d},\"active_contexts\":{d},\"gpu_kv_pages_used\":{d},\"gpu_kv_pages_total\":{d},\"host_ram_used_bytes\":{d},\"host_ram_capacity_bytes\":{d},\"disk_used_bytes\":{d},\"total_evictions\":{d},\"total_restores\":{d},\"total_disk_spills\":{d},\"total_disk_restores\":{d},\"total_context_lru_purges\":{d},\"salt_prefix_hits\":{d},\"salt_prefix_tokens_saved\":{d},\"contexts\":[",
            .{
                self.engine.maxContextTokens(),
                sm.max_contexts,
                sm.contexts.count(),
                self.engine.main_kv.usedCount(),
                self.engine.main_kv.max_pages,
                sm.host_arena.used_bytes,
                sm.host_arena.capacity,
                sm.disk_used_bytes,
                sm.stats.total_evictions,
                sm.stats.total_restores,
                sm.stats.total_disk_spills,
                sm.stats.total_disk_restores,
                sm.stats.total_context_lru_purges,
                sm.stats.salt_prefix_hits,
                sm.stats.salt_prefix_tokens_saved,
            },
        );
        var first = true;
        var it = sm.contexts.valueIterator();
        while (it.next()) |cp| {
            const c = cp.*;
            if (!first) try w.writeByte(',');
            first = false;
            const loc_str = switch (c.location) {
                .empty => "empty",
                .gpu_resident => "gpu_resident",
                .host_evicted => "host_evicted",
                .disk_evicted => "disk_evicted",
            };
            try w.print("{{\"salt\":", .{});
            try std.json.stringify(c.salt, .{}, w);
            try w.print(
                ",\"location\":\"{s}\",\"tokens\":{d},\"gpu_pages\":{d},\"host_bytes\":{d},\"disk_bytes\":{d},\"evict_count\":{d},\"restore_count\":{d},\"disk_evict_count\":{d},\"disk_restore_count\":{d}}}",
                .{ loc_str, c.tokens.items.len, c.main_pages.items.len, c.host_span.size + c.ckpt_span.size, c.disk_bytes, c.evict_count, c.restore_count, c.disk_evict_count, c.disk_restore_count },
            );
        }
        try w.writeAll("]}");
        try sendJson(stream, "200 OK", out.items);
    }

    fn handleMetrics(self: *Server, aa: std.mem.Allocator, stream: std.net.Stream) !void {
        self.mu.lock();
        defer self.mu.unlock();
        const sm = &self.engine.salt_mgr;
        const body = try std.fmt.allocPrint(aa,
            \\orlm_max_contexts {d}
            \\orlm_active_contexts {d}
            \\orlm_gpu_kv_pages_used {d}
            \\orlm_gpu_kv_pages_total {d}
            \\orlm_host_ram_used_bytes {d}
            \\orlm_host_ram_capacity_bytes {d}
            \\orlm_disk_spill_used_bytes {d}
            \\orlm_salt_evictions_total {d}
            \\orlm_salt_restores_total {d}
            \\orlm_salt_disk_spills_total {d}
            \\orlm_salt_disk_restores_total {d}
            \\orlm_salt_lru_purges_total {d}
            \\orlm_salt_prefix_hits_total {d}
            \\orlm_salt_prefix_tokens_saved_total {d}
            \\
        , .{
            sm.max_contexts,
            sm.contexts.count(),
            self.engine.main_kv.usedCount(),
            self.engine.main_kv.max_pages,
            sm.host_arena.used_bytes,
            sm.host_arena.capacity,
            sm.disk_used_bytes,
            sm.stats.total_evictions,
            sm.stats.total_restores,
            sm.stats.total_disk_spills,
            sm.stats.total_disk_restores,
            sm.stats.total_context_lru_purges,
            sm.stats.salt_prefix_hits,
            sm.stats.salt_prefix_tokens_saved,
        });
        var hdr_buf: [256]u8 = undefined;
        const hdr = try std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len});
        try stream.writeAll(hdr);
        try stream.writeAll(body);
    }

    fn handleTokenize(self: *Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
            try sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
            return;
        };
        const obj = parsed.value.object;
        const content = if (obj.get("content")) |v| (if (v == .string) v.string else "") else "";
        const parse_spec = if (obj.get("parse_special")) |v| (if (v == .bool) v.bool else true) else true;

        const ids = try self.tok.encode(aa, content, parse_spec);
        var out = std.ArrayList(u8).init(aa);
        const w = out.writer();
        try w.writeAll("{\"tokens\":[");
        for (ids, 0..) |id, idx| {
            if (idx > 0) try w.writeByte(',');
            try w.print("{d}", .{id});
        }
        try w.writeAll("]}");
        try sendJson(stream, "200 OK", out.items);
    }

    fn extractSalt(obj: std.json.ObjectMap, header_salt: ?[]const u8) ?[]const u8 {
        if (obj.get("cache_salt")) |v| {
            if (v == .string and v.string.len > 0) return v.string;
        }
        if (obj.get("prompt_cache_key")) |v| {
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
            }
        }
        return header_salt;
    }

    fn extractSampling(obj: std.json.ObjectMap) sampler.SamplingParams {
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
        return sp;
    }

    fn handleCompletion(self: *Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8, openai_fmt: bool) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
            try sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
            return;
        };
        const obj = parsed.value.object;
        const salt = extractSalt(obj, header_salt);
        const sp = extractSampling(obj);

        var prompt_ids: []i32 = &.{};
        if (obj.get("prompt")) |pv| {
            switch (pv) {
                .string => |s| prompt_ids = try self.tok.encode(aa, s, true),
                .array => |arr| {
                    prompt_ids = try aa.alloc(i32, arr.items.len);
                    for (arr.items, 0..) |it, idx| prompt_ids[idx] = @intCast(it.integer);
                },
                else => {},
            }
        }
        if (prompt_ids.len == 0) {
            try sendJson(stream, "400 Bad Request", "{\"error\":\"empty prompt\"}");
            return;
        }

        const stops = [_]i32{ self.tok.eos_id, self.tok.im_end_id };
        var gen_ids = std.ArrayList(i32).init(aa);

        self.mu.lock();
        const st = self.engine.generate(prompt_ids, salt, sp, &stops, null, null, &gen_ids) catch |err| {
            self.mu.unlock();
            const status = if (err == error.ContextLengthExceeded) "400 Bad Request" else "500 Internal Server Error";
            const em = try std.fmt.allocPrint(aa, "{{\"error\":\"generation failed: {}\",\"max_context_tokens\":{d}}}", .{ err, self.engine.maxContextTokens() });
            try sendJson(stream, status, em);
            return;
        };
        self.mu.unlock();

        // Strip trailing stop token from emitted text
        var emit_len = gen_ids.items.len;
        if (emit_len > 0 and (gen_ids.items[emit_len - 1] == self.tok.eos_id or gen_ids.items[emit_len - 1] == self.tok.im_end_id)) {
            emit_len -= 1;
        }
        const text = try self.tok.decode(aa, gen_ids.items[0..emit_len]);

        const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / st.prefill_ms else 0.0;
        const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms else 0.0;

        var out = std.ArrayList(u8).init(aa);
        const w = out.writer();
        if (openai_fmt) {
            try w.writeAll("{\"id\":\"cmpl-orlm\",\"object\":\"text_completion\",\"model\":");
            try std.json.stringify(self.model_name, .{}, w);
            try w.writeAll(",\"choices\":[{\"index\":0,\"text\":");
            try std.json.stringify(text, .{}, w);
            try w.writeAll(",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":");
            try w.print("{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"draft_n\":{d},\"draft_n_accepted\":{d}}}}}", .{
                st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens,
                st.prefill_tokens, st.cached_tokens, st.prefill_ms, pre_tps, st.generated_tokens, st.decode_ms, dec_tps,
                st.evict_restore_ms, st.draft_total, st.draft_accepted,
            });
        } else {
            // llama-server /completion compatible format!
            try w.writeAll("{\"content\":");
            try std.json.stringify(text, .{}, w);
            try w.print(",\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"draft_n\":{d},\"draft_n_accepted\":{d}}}}}", .{
                st.prefill_tokens, st.cached_tokens, st.prefill_ms, pre_tps, st.generated_tokens, st.decode_ms, dec_tps,
                st.evict_restore_ms, st.draft_total, st.draft_accepted,
            });
        }
        try sendJson(stream, "200 OK", out.items);
    }

    fn handleChatCompletions(self: *Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
            try sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
            return;
        };
        const obj = parsed.value.object;
        const salt = extractSalt(obj, header_salt);
        const sp = extractSampling(obj);
        const do_stream = if (obj.get("stream")) |v| (if (v == .bool) v.bool else false) else false;
        const enable_thinking = if (obj.get("enable_thinking")) |v| (if (v == .bool) v.bool else true) else true;
        const reasoning_effort = if (obj.get("reasoning_effort")) |v| (if (v == .string) v.string else "medium") else "medium";

        var msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
        if (obj.get("messages")) |mv| {
            if (mv == .array) {
                for (mv.array.items) |item| {
                    if (item != .object) continue;
                    const mo = item.object;
                    const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                    var content: []const u8 = "";
                    if (mo.get("content")) |cv| {
                        switch (cv) {
                            .string => |s| content = s,
                            .array => |parts| {
                                var cbuf = std.ArrayList(u8).init(aa);
                                for (parts.items) |p| {
                                    if (p == .object) {
                                        if (p.object.get("text")) |tv| {
                                            if (tv == .string) try cbuf.appendSlice(tv.string);
                                        }
                                    }
                                }
                                content = cbuf.items;
                            },
                            else => {},
                        }
                    }
                    const rc: ?[]const u8 = if (mo.get("reasoning_content")) |rv| (if (rv == .string) rv.string else null) else null;
                    try msgs.append(.{ .role = role, .content = content, .reasoning_content = rc });
                }
            }
        }

        // Optional tools array serialized verbatim for Qwen3.8 <tools> template
        var tools_raw = std.ArrayList([]const u8).init(aa);
        if (obj.get("tools")) |tv| {
            if (tv == .array) {
                for (tv.array.items) |titem| {
                    var tb = std.ArrayList(u8).init(aa);
                    try std.json.stringify(titem, .{}, tb.writer());
                    try tools_raw.append(tb.items);
                }
            }
        }

        const rendered = try chat_template.applyChatTemplate(aa, msgs.items, .{
            .enable_thinking = enable_thinking,
            .reasoning_effort = reasoning_effort,
            .tools_raw_json = if (tools_raw.items.len > 0) tools_raw.items else null,
            .add_generation_prompt = true,
        });
        const prompt_ids = try self.tok.encode(aa, rendered, true);
        const stops = [_]i32{ self.tok.eos_id, self.tok.im_end_id };
        var gen_ids = std.ArrayList(i32).init(aa);

        if (do_stream) {
            try stream.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n");

            const StreamCtx = struct {
                aa: std.mem.Allocator,
                stream: std.net.Stream,
                tok: *const tokenizer.Tokenizer,
                model_name: []const u8,
                in_think: bool,
                piece_buf: std.ArrayList(u8),
                ev_buf: std.ArrayList(u8),
            };
            var sctx = StreamCtx{
                .aa = aa,
                .stream = stream,
                .tok = self.tok,
                .model_name = self.model_name,
                .in_think = enable_thinking,
                .piece_buf = std.ArrayList(u8).init(aa),
                .ev_buf = std.ArrayList(u8).init(aa),
            };

            const cb = struct {
                fn onTok(raw: ?*anyopaque, tid: i32) bool {
                    const sc: *StreamCtx = @ptrCast(@alignCast(raw.?));
                    if (tid == sc.tok.eos_id or tid == sc.tok.im_end_id) return true;
                    if (tid == sc.tok.think_end_id) {
                        sc.in_think = false;
                        return true;
                    }
                    sc.piece_buf.clearRetainingCapacity();
                    sc.tok.decodeOneInto(tid, &sc.piece_buf) catch return false;
                    if (sc.piece_buf.items.len == 0) return true;

                    sc.ev_buf.clearRetainingCapacity();
                    const ew = sc.ev_buf.writer();
                    const field = if (sc.in_think) "reasoning_content" else "content";
                    ew.print("data: {{\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":", .{ sc.model_name, field }) catch return false;
                    std.json.stringify(sc.piece_buf.items, .{}, ew) catch return false;
                    ew.writeAll("},\"finish_reason\":null}]}\n\n") catch return false;
                    sc.stream.writeAll(sc.ev_buf.items) catch return false;
                    return true;
                }
            }.onTok;

            self.mu.lock();
            const st = self.engine.generate(prompt_ids, salt, sp, &stops, @ptrCast(&sctx), cb, &gen_ids) catch {
                self.mu.unlock();
                try stream.writeAll("data: [DONE]\n\n");
                return;
            };
            self.mu.unlock();

            const final_chunk = try std.fmt.allocPrint(aa,
                "data: {{\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
                .{ self.model_name, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens },
            );
            try stream.writeAll(final_chunk);
            return;
        }

        // Non-streaming JSON response
        self.mu.lock();
        const st = self.engine.generate(prompt_ids, salt, sp, &stops, null, null, &gen_ids) catch |err| {
            self.mu.unlock();
            const status = if (err == error.ContextLengthExceeded) "400 Bad Request" else "500 Internal Server Error";
            const em = try std.fmt.allocPrint(aa, "{{\"error\":\"generation failed: {}\",\"max_context_tokens\":{d}}}", .{ err, self.engine.maxContextTokens() });
            try sendJson(stream, status, em);
            return;
        };
        self.mu.unlock();

        var emit_len = gen_ids.items.len;
        if (emit_len > 0 and (gen_ids.items[emit_len - 1] == self.tok.eos_id or gen_ids.items[emit_len - 1] == self.tok.im_end_id)) {
            emit_len -= 1;
        }
        const full_text = try self.tok.decode(aa, gen_ids.items[0..emit_len]);

        // Split reasoning vs final content on </think>
        var reasoning_str: []const u8 = "";
        var content_str: []const u8 = full_text;
        if (enable_thinking) {
            if (std.mem.indexOf(u8, full_text, "</think>")) |idx| {
                reasoning_str = std.mem.trim(u8, full_text[0..idx], " \t\r\n");
                content_str = std.mem.trim(u8, full_text[idx + "</think>".len ..], " \t\r\n");
            }
        }

        const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / st.prefill_ms else 0.0;
        const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms else 0.0;

        var out = std.ArrayList(u8).init(aa);
        const w = out.writer();
        try w.writeAll("{\"id\":\"chatcmpl-orlm\",\"object\":\"chat.completion\",\"model\":");
        try std.json.stringify(self.model_name, .{}, w);
        try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try std.json.stringify(content_str, .{}, w);
        if (reasoning_str.len > 0) {
            try w.writeAll(",\"reasoning_content\":");
            try std.json.stringify(reasoning_str, .{}, w);
        }
        try w.print(
            "}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"cache_n\":{d},\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"evict_restore_ms\":{d:.2},\"salt_evicted_other\":{},\"salt_restored_from_host\":{},\"salt_restored_from_disk\":{},\"draft_n\":{d},\"draft_n_accepted\":{d}}}}}",
            .{
                st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens,
                st.prefill_tokens, st.cached_tokens, st.prefill_ms, pre_tps, st.generated_tokens, st.decode_ms, dec_tps,
                st.evict_restore_ms, st.salt_evicted_other, st.salt_restored_from_host, st.salt_restored_from_disk, st.draft_total, st.draft_accepted,
            },
        );
        try sendJson(stream, "200 OK", out.items);
    }

    fn handleResponses(self: *Server, aa: std.mem.Allocator, stream: std.net.Stream, body: []const u8, header_salt: ?[]const u8) !void {
        // Maps OpenAI Responses API (`input` + `prompt_cache_key`) into our salt-isolated engine!
        const parsed = std.json.parseFromSlice(std.json.Value, aa, body, .{}) catch {
            try sendJson(stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
            return;
        };
        const obj = parsed.value.object;
        const salt = extractSalt(obj, header_salt);
        const sp = extractSampling(obj);

        var msgs = std.ArrayList(chat_template.ChatMessage).init(aa);
        if (obj.get("input")) |iv| {
            switch (iv) {
                .string => |s| try msgs.append(.{ .role = "user", .content = s }),
                .array => |arr| {
                    for (arr.items) |it| {
                        if (it != .object) continue;
                        const ro = it.object;
                        const role = if (ro.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                        var text: []const u8 = "";
                        if (ro.get("content")) |cv| {
                            switch (cv) {
                                .string => |s| text = s,
                                .array => |parts| {
                                    var cb = std.ArrayList(u8).init(aa);
                                    for (parts.items) |p| {
                                        if (p == .object) {
                                            if (p.object.get("text")) |tv| {
                                                if (tv == .string) try cb.appendSlice(tv.string);
                                            }
                                        }
                                    }
                                    text = cb.items;
                                },
                                else => {},
                            }
                        }
                        try msgs.append(.{ .role = role, .content = text });
                    }
                },
                else => {},
            }
        }
        const rendered = try chat_template.applyChatTemplate(aa, msgs.items, .{});
        const prompt_ids = try self.tok.encode(aa, rendered, true);
        const stops = [_]i32{ self.tok.eos_id, self.tok.im_end_id };
        var gen_ids = std.ArrayList(i32).init(aa);

        self.mu.lock();
        const st = self.engine.generate(prompt_ids, salt, sp, &stops, null, null, &gen_ids) catch |err| {
            self.mu.unlock();
            const em = try std.fmt.allocPrint(aa, "{{\"error\":\"{}\"}}", .{err});
            try sendJson(stream, "500 Internal Server Error", em);
            return;
        };
        self.mu.unlock();

        var emit_len = gen_ids.items.len;
        if (emit_len > 0 and (gen_ids.items[emit_len - 1] == self.tok.eos_id or gen_ids.items[emit_len - 1] == self.tok.im_end_id)) emit_len -= 1;
        const text = try self.tok.decode(aa, gen_ids.items[0..emit_len]);

        var out = std.ArrayList(u8).init(aa);
        const w = out.writer();
        try w.writeAll("{\"id\":\"resp-orlm\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
        try std.json.stringify(text, .{}, w);
        try w.print("}}]}}],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}}}}}}", .{
            st.prompt_tokens, st.generated_tokens, st.cached_tokens,
        });
        try sendJson(stream, "200 OK", out.items);
    }
};
