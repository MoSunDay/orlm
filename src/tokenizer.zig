const std = @import("std");
const gguf = @import("gguf.zig");

/// Exact Qwen3.5 / GPT-2 byte-level BPE tokenizer matching llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35`.
pub const Tokenizer = struct {
    allocator: std.mem.Allocator,
    arena: ?std.heap.ArenaAllocator = null,
    owns_arrays: bool = false,
    tokens: [][]const u8,
    token_types: []i32,
    vocab_map: std.StringHashMap(i32),
    merges_map: std.StringHashMap(u32),
    special_tokens: []SpecialTok,
    // GPT-2 byte <-> UTF-8 encoded unicode tables
    byte_to_utf8: [256][4]u8,
    byte_to_utf8_len: [256]u8,
    unicode_to_byte: [512]i16, // codepoint -> byte (0..255) or -1
    bos_id: i32,
    eos_id: i32,
    pad_id: i32,
    im_start_id: i32,
    im_end_id: i32,
    think_start_id: i32,
    think_end_id: i32,

    pub const SpecialTok = struct {
        text: []const u8,
        id: i32,
    };

    pub fn init(allocator: std.mem.Allocator, gf: *const gguf.GgufFile) !Tokenizer {
        var self = Tokenizer{
            .allocator = allocator,
            .tokens = gf.vocab_tokens,
            .token_types = gf.vocab_token_types,
            .vocab_map = std.StringHashMap(i32).init(allocator),
            .merges_map = std.StringHashMap(u32).init(allocator),
            .special_tokens = &.{},
            .byte_to_utf8 = undefined,
            .byte_to_utf8_len = undefined,
            .unicode_to_byte = .{-1} ** 512,
            .bos_id = gf.config.bos_token_id,
            .eos_id = gf.config.eos_token_id,
            .pad_id = gf.config.pad_token_id,
            .im_start_id = -1,
            .im_end_id = gf.config.eos_token_id,
            .think_start_id = -1,
            .think_end_id = -1,
        };

        // Build GPT-2 byte-to-unicode mapping
        var next_cp: u21 = 256;
        for (0..256) |b_usize| {
            const b: u8 = @intCast(b_usize);
            const is_direct = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174);
            const cp: u21 = if (is_direct) b else blk: {
                const c = next_cp;
                next_cp += 1;
                break :blk c;
            };
            var buf: [4]u8 = .{ 0, 0, 0, 0 };
            const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
            self.byte_to_utf8[b] = buf;
            self.byte_to_utf8_len[b] = @intCast(n);
            if (cp < 512) {
                self.unicode_to_byte[cp] = @intCast(b);
            }
        }

        // Build vocab map + special token list
        try self.vocab_map.ensureTotalCapacity(@intCast(gf.vocab_tokens.len));
        var specials = std.ArrayList(SpecialTok).init(allocator);
        errdefer specials.deinit();

        for (gf.vocab_tokens, 0..) |tok, idx| {
            const id: i32 = @intCast(idx);
            try self.vocab_map.put(tok, id);

            const ttype: i32 = if (idx < gf.vocab_token_types.len) gf.vocab_token_types[idx] else 1;
            // token_type 3 = CONTROL, 4 = USER_DEFINED
            if ((ttype == 3 or ttype == 4) and tok.len > 0) {
                try specials.append(.{ .text = tok, .id = id });
            }
            if (std.mem.eql(u8, tok, "<|im_start|>")) self.im_start_id = id;
            if (std.mem.eql(u8, tok, "<|im_end|>")) self.im_end_id = id;
            if (std.mem.eql(u8, tok, "<think>")) self.think_start_id = id;
            if (std.mem.eql(u8, tok, "</think>")) self.think_end_id = id;
        }

        // Sort special tokens longest-first for greedy matching
        std.mem.sort(SpecialTok, specials.items, {}, struct {
            fn cmp(_: void, a: SpecialTok, b: SpecialTok) bool {
                return a.text.len > b.text.len;
            }
        }.cmp);
        self.special_tokens = try specials.toOwnedSlice();

        // Build merge rank map ("tokenA tokenB" -> rank)
        try self.merges_map.ensureTotalCapacity(@intCast(gf.vocab_merges.len));
        for (gf.vocab_merges, 0..) |m, rank| {
            try self.merges_map.put(m, @intCast(rank));
        }

        return self;
    }

    /// Load directly from HuggingFace / ModelScope directory (`tokenizer.json` or `tokenizer-compat/tokenizer.json`)!
    pub fn initFromHfDir(allocator: std.mem.Allocator, dir_path: []const u8) !Tokenizer {
        const tj_primary = try std.fs.path.join(allocator, &.{ dir_path, "tokenizer.json" });
        defer allocator.free(tj_primary);
        const tj_compat = try std.fs.path.join(allocator, &.{ dir_path, "tokenizer-compat", "tokenizer.json" });
        defer allocator.free(tj_compat);

        const raw = std.fs.cwd().readFileAlloc(allocator, tj_primary, 64 * 1024 * 1024) catch
            try std.fs.cwd().readFileAlloc(allocator, tj_compat, 64 * 1024 * 1024);
        defer allocator.free(raw);

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const root = parsed.value.object;
        const mdl = root.get("model").?.object;
        const vocab_obj = mdl.get("vocab").?.object;
        const merges_arr = mdl.get("merges").?.array;

        // Determine max token id (vocab + added_tokens)
        var max_id: usize = 0;
        var vit = vocab_obj.iterator();
        while (vit.next()) |e| {
            const id: usize = @intCast(e.value_ptr.*.integer);
            if (id > max_id) max_id = id;
        }
        if (root.get("added_tokens")) |at_val| {
            if (at_val == .array) {
                for (at_val.array.items) |item| {
                    const id: usize = @intCast(item.object.get("id").?.integer);
                    if (id > max_id) max_id = id;
                }
            }
        }
        const vocab_size = max_id + 1;

        const tokens = try allocator.alloc([]const u8, vocab_size);
        errdefer allocator.free(tokens);
        @memset(tokens, "");

        const token_types = try allocator.alloc(i32, vocab_size);
        errdefer allocator.free(token_types);
        @memset(token_types, 1);

        var vit2 = vocab_obj.iterator();
        while (vit2.next()) |e| {
            const id: usize = @intCast(e.value_ptr.*.integer);
            tokens[id] = try aa.dupe(u8, e.key_ptr.*);
            token_types[id] = 1;
        }
        if (root.get("added_tokens")) |at_val| {
            if (at_val == .array) {
                for (at_val.array.items) |item| {
                    const obj = item.object;
                    const id: usize = @intCast(obj.get("id").?.integer);
                    const content = obj.get("content").?.string;
                    const is_spec = if (obj.get("special")) |sv| sv.bool else false;
                    tokens[id] = try aa.dupe(u8, content);
                    token_types[id] = if (is_spec) 3 else 4;
                }
            }
        }

        const merges = try allocator.alloc([]const u8, merges_arr.items.len);
        defer allocator.free(merges);
        for (merges_arr.items, 0..) |mv, idx| {
            switch (mv) {
                .string => |s| merges[idx] = try aa.dupe(u8, s),
                .array => |pair| {
                    const a = pair.items[0].string;
                    const b = pair.items[1].string;
                    const joined = try aa.alloc(u8, a.len + 1 + b.len);
                    @memcpy(joined[0..a.len], a);
                    joined[a.len] = ' ';
                    @memcpy(joined[a.len + 1 ..], b);
                    merges[idx] = joined;
                },
                else => merges[idx] = "",
            }
        }

        // Reuse common init logic via a temporary GgufFile-like view
        var dummy_gf = gguf.GgufFile{
            .allocator = allocator,
            .fd = -1,
            .mapped = &.{},
            .data_offset = 0,
            .alignment = 32,
            .config = .{
                .vocab_size = @intCast(vocab_size),
                .bos_token_id = 248044,
                .eos_token_id = 248046,
                .pad_token_id = 248055,
            },
            .tensors = std.StringHashMap(gguf.TensorInfo).init(allocator),
            .vocab_tokens = tokens,
            .vocab_token_types = token_types,
            .vocab_merges = merges,
            .chat_template = "",
        };
        defer dummy_gf.tensors.deinit();

        var self = try Tokenizer.init(allocator, &dummy_gf);
        self.arena = arena;
        self.owns_arrays = true;
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.vocab_map.deinit();
        self.merges_map.deinit();
        if (self.special_tokens.len > 0) self.allocator.free(self.special_tokens);
        if (self.owns_arrays) {
            self.allocator.free(self.tokens);
            self.allocator.free(self.token_types);
        }
        if (self.arena) |*a| a.deinit();
    }

    /// Encode UTF-8 text into token IDs.
    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, parse_special: bool) ![]i32 {
        var out = std.ArrayList(i32).init(allocator);
        errdefer out.deinit();

        if (!parse_special or self.special_tokens.len == 0) {
            try self.encodePlain(allocator, text, &out);
            return out.toOwnedSlice();
        }

        var pos: usize = 0;
        var span_start: usize = 0;
        while (pos < text.len) {
            // Fast filter: special tokens in Qwen3.5 start with '<' (e.g. <|...|>, <think>, </think>, <tool_call>, ...)
            if (text[pos] == '<') {
                var matched: ?SpecialTok = null;
                for (self.special_tokens) |st| {
                    if (st.text.len <= text.len - pos and std.mem.eql(u8, text[pos .. pos + st.text.len], st.text)) {
                        matched = st;
                        break;
                    }
                }
                if (matched) |st| {
                    if (pos > span_start) {
                        try self.encodePlain(allocator, text[span_start..pos], &out);
                    }
                    try out.append(st.id);
                    pos += st.text.len;
                    span_start = pos;
                    continue;
                }
            }
            pos += 1;
        }
        if (span_start < text.len) {
            try self.encodePlain(allocator, text[span_start..], &out);
        }
        return out.toOwnedSlice();
    }

    /// Decode token IDs back to raw UTF-8 bytes.
    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const i32) ![]u8 {
        var out = std.ArrayList(u8).init(allocator);
        errdefer out.deinit();
        for (ids) |id| {
            try self.decodeOneInto(id, &out);
        }
        return out.toOwnedSlice();
    }

    pub fn decodeOneInto(self: *const Tokenizer, id: i32, out: *std.ArrayList(u8)) !void {
        if (id < 0 or @as(usize, @intCast(id)) >= self.tokens.len) return;
        const idx: usize = @intCast(id);
        const tok = self.tokens[idx];
        const ttype: i32 = if (idx < self.token_types.len) self.token_types[idx] else 1;
        // Control / user-defined special tokens are emitted verbatim
        if (ttype == 3 or ttype == 4) {
            try out.appendSlice(tok);
            return;
        }
        // GPT-2 byte-level decode: convert each UTF-8 codepoint back to its original byte
        var i: usize = 0;
        while (i < tok.len) {
            const cp_len = std.unicode.utf8ByteSequenceLength(tok[i]) catch {
                try out.append(tok[i]);
                i += 1;
                continue;
            };
            if (i + cp_len > tok.len) {
                try out.appendSlice(tok[i..]);
                break;
            }
            const cp = std.unicode.utf8Decode(tok[i .. i + cp_len]) catch {
                try out.append(tok[i]);
                i += 1;
                continue;
            };
            if (cp < 512 and self.unicode_to_byte[cp] >= 0) {
                try out.append(@intCast(self.unicode_to_byte[cp]));
            } else {
                try out.appendSlice(tok[i .. i + cp_len]);
            }
            i += cp_len;
        }
    }

    pub fn isSpecialToken(self: *const Tokenizer, id: i32) bool {
        if (id < 0 or @as(usize, @intCast(id)) >= self.token_types.len) return false;
        const t = self.token_types[@intCast(id)];
        return t == 3 or t == 4;
    }

    // ------------------------------------------------------------------------
    // Pre-tokenization matching Qwen3.5 regex:
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    // | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    // | \p{N}
    // |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    // | \s*[\r\n]+
    // | \s+(?!\S)
    // | \s+
    // ------------------------------------------------------------------------
    const CpInfo = struct {
        start: usize,
        end: usize,
        cp: u21,
        cat: Cat,
    };

    const Cat = enum {
        letter,
        mark,
        number,
        newline, // \r or \n
        space,   // other whitespace
        other,
    };

    fn classifyCodepoint(cp: u21) Cat {
        if (cp == '\r' or cp == '\n') return .newline;
        if (cp == ' ' or cp == '\t' or cp == 0x0B or cp == 0x0C or cp == 0x00A0 or
            cp == 0x1680 or (cp >= 0x2000 and cp <= 0x200A) or cp == 0x2028 or
            cp == 0x2029 or cp == 0x202F or cp == 0x205F or cp == 0x3000)
        {
            return .space;
        }
        if (cp < 128) {
            if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return .letter;
            if (cp >= '0' and cp <= '9') return .number;
            return .other;
        }
        // Combining marks (Mn/Mc/Me) common ranges
        if ((cp >= 0x0300 and cp <= 0x036F) or
            (cp >= 0x0483 and cp <= 0x0489) or
            (cp >= 0x0591 and cp <= 0x05BD) or
            (cp >= 0x064B and cp <= 0x065F) or
            (cp >= 0x0E31 and cp <= 0x0E3A) or
            (cp >= 0x1AB0 and cp <= 0x1AFF) or
            (cp >= 0x1DC0 and cp <= 0x1DFF) or
            (cp >= 0x20D0 and cp <= 0x20FF) or
            (cp >= 0xFE00 and cp <= 0xFE0F) or
            (cp >= 0xFE20 and cp <= 0xFE2F))
        {
            return .mark;
        }
        // Unicode digits (Nd / Nl / No common ranges)
        if ((cp >= 0x0660 and cp <= 0x0669) or (cp >= 0x06F0 and cp <= 0x06F9) or
            (cp >= 0x0966 and cp <= 0x096F) or (cp >= 0xFF10 and cp <= 0xFF19) or
            (cp >= 0x00B2 and cp <= 0x00B3) or cp == 0x00B9 or (cp >= 0x00BC and cp <= 0x00BE) or
            (cp >= 0x2150 and cp <= 0x2189) or (cp >= 0x2460 and cp <= 0x249B))
        {
            return .number;
        }
        // CJK punctuation & fullwidth symbols (NOT letters!)
        if ((cp >= 0x2000 and cp <= 0x206F) or // General Punctuation
            (cp >= 0x2190 and cp <= 0x2BFF) or // Arrows, Math, Box drawing, Dingbats, Misc symbols
            (cp >= 0x3000 and cp <= 0x303F) or // CJK Symbols & Punctuation (。、，「」【】)
            (cp >= 0xFE10 and cp <= 0xFE6F) or // Vertical / CJK compat / Small forms
            (cp >= 0xFF01 and cp <= 0xFF0F) or // Fullwidth ！＂＃...／
            (cp >= 0xFF1A and cp <= 0xFF20) or // Fullwidth ：；＜＝＞？＠
            (cp >= 0xFF3B and cp <= 0xFF40) or // Fullwidth ［＼］＾＿｀
            (cp >= 0xFF5B and cp <= 0xFF65) or // Fullwidth ｛｜｝～
            (cp >= 0xFFE0 and cp <= 0xFFEE) or
            (cp >= 0x1F000 and cp <= 0x1FAFF) or // Emoji & Pictographs
            (cp >= 0x00A1 and cp <= 0x00BF) or cp == 0x00D7 or cp == 0x00F7)
        {
            return .other;
        }
        // Letters: Latin-1+, Greek, Cyrillic, Arabic, Hebrew, Devanagari, Thai, Hangul, Hiragana, Katakana, CJK Ideographs, Fullwidth Latin
        if ((cp >= 0x00C0 and cp <= 0x02AF) or
            (cp >= 0x0370 and cp <= 0x1FFF) or
            (cp >= 0x3041 and cp <= 0x30FF) or // Hiragana + Katakana
            (cp >= 0x3100 and cp <= 0x31BF) or // Bopomofo + Hangul Compat
            (cp >= 0x3400 and cp <= 0x4DBF) or // CJK Ext A
            (cp >= 0x4E00 and cp <= 0x9FFF) or // CJK Unified Ideographs
            (cp >= 0xAC00 and cp <= 0xD7AF) or // Hangul Syllables
            (cp >= 0xF900 and cp <= 0xFAFF) or // CJK Compat Ideographs
            (cp >= 0xFF21 and cp <= 0xFF3A) or // Fullwidth A-Z
            (cp >= 0xFF41 and cp <= 0xFF5A) or // Fullwidth a-z
            (cp >= 0xFF66 and cp <= 0xFFDC) or // Halfwidth Katakana/Hangul
            (cp >= 0x20000 and cp <= 0x3FFFF)) // CJK Ext B-I
        {
            return .letter;
        }
        return .other;
    }

    fn isLetterOrMark(c: Cat) bool {
        return c == .letter or c == .mark;
    }

    fn isSpaceOrNewline(c: Cat) bool {
        return c == .space or c == .newline;
    }

    fn encodePlain(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(i32)) !void {
        if (text.len == 0) return;

        // Decode codepoints once
        var cps = std.ArrayList(CpInfo).init(allocator);
        defer cps.deinit();
        try cps.ensureTotalCapacity(text.len);

        var idx: usize = 0;
        while (idx < text.len) {
            const len = std.unicode.utf8ByteSequenceLength(text[idx]) catch 1;
            const end = @min(idx + len, text.len);
            const cp: u21 = std.unicode.utf8Decode(text[idx..end]) catch @as(u21, text[idx]);
            try cps.append(.{
                .start = idx,
                .end = end,
                .cp = cp,
                .cat = classifyCodepoint(cp),
            });
            idx = end;
        }

        const n = cps.items.len;
        var i: usize = 0;
        var piece_buf = std.ArrayList(u8).init(allocator);
        defer piece_buf.deinit();

        while (i < n) {
            const start_i = i;
            const c0 = cps.items[i];

            // Branch 1: contractions (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
            if (c0.cp == '\'' and i + 1 < n) {
                const c1 = cps.items[i + 1].cp;
                if (c1 == 's' or c1 == 'S' or c1 == 't' or c1 == 'T' or c1 == 'm' or c1 == 'M' or c1 == 'd' or c1 == 'D') {
                    i += 2;
                    try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                    continue;
                }
                if (i + 2 < n) {
                    const c2 = cps.items[i + 2].cp;
                    if (((c1 == 'r' or c1 == 'R') and (c2 == 'e' or c2 == 'E')) or
                        ((c1 == 'v' or c1 == 'V') and (c2 == 'e' or c2 == 'E')) or
                        ((c1 == 'l' or c1 == 'L') and (c2 == 'l' or c2 == 'L')))
                    {
                        i += 3;
                        try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                        continue;
                    }
                }
            }

            // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (isLetterOrMark(c0.cat)) {
                i += 1;
                while (i < n and isLetterOrMark(cps.items[i].cat)) : (i += 1) {}
                try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                continue;
            }
            if (c0.cat != .newline and c0.cat != .letter and c0.cat != .number and i + 1 < n and isLetterOrMark(cps.items[i + 1].cat)) {
                i += 2;
                while (i < n and isLetterOrMark(cps.items[i].cat)) : (i += 1) {}
                try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                continue;
            }

            // Branch 3: \p{N} (single digit!)
            if (c0.cat == .number) {
                i += 1;
                try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (c0.cat == .other or (c0.cp == ' ' and i + 1 < n and cps.items[i + 1].cat == .other)) {
                if (c0.cp == ' ') i += 1;
                while (i < n and cps.items[i].cat == .other) : (i += 1) {}
                while (i < n and cps.items[i].cat == .newline) : (i += 1) {}
                try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                continue;
            }

            // Branch 5, 6, 7: whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (isSpaceOrNewline(c0.cat)) {
                var j = i;
                var last_nl: ?usize = null;
                while (j < n and isSpaceOrNewline(cps.items[j].cat)) : (j += 1) {
                    if (cps.items[j].cat == .newline) last_nl = j;
                }
                if (last_nl) |nl_idx| {
                    // \s*[\r\n]+
                    i = nl_idx + 1;
                } else if (j < n and j > i + 1) {
                    // \s+(?!\S) leaves the last space for the next non-space token!
                    i = j - 1;
                } else {
                    // \s+
                    i = j;
                }
                try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                continue;
            }

            // Fallback single codepoint
            i += 1;
            try self.bpeEncodePiece(allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
        }
    }

    const Symbol = struct {
        start: usize,
        len: usize,
        prev: i32,
        next: i32,
    };

    fn bpeEncodePiece(self: *const Tokenizer, allocator: std.mem.Allocator, raw: []const u8, encoded: *std.ArrayList(u8), out: *std.ArrayList(i32)) !void {
        encoded.clearRetainingCapacity();
        try encoded.ensureTotalCapacity(raw.len * 2);

        // Convert raw bytes to GPT-2 unicode representation
        var syms = std.ArrayList(Symbol).init(allocator);
        defer syms.deinit();
        try syms.ensureTotalCapacity(raw.len);

        for (raw, 0..) |b, k| {
            const ulen: usize = self.byte_to_utf8_len[b];
            const start = encoded.items.len;
            try encoded.appendSlice(self.byte_to_utf8[b][0..ulen]);
            try syms.append(.{
                .start = start,
                .len = ulen,
                .prev = if (k == 0) -1 else @intCast(k - 1),
                .next = if (k + 1 == raw.len) -1 else @intCast(k + 1),
            });
        }

        // Fast path: whole piece already in vocab
        if (self.vocab_map.get(encoded.items)) |whole_id| {
            try out.append(whole_id);
            return;
        }

        var key_buf = std.ArrayList(u8).init(allocator);
        defer key_buf.deinit();

        // Standard greedy BPE merge loop (pieces are short words, typically <= 32 bytes)
        while (true) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_left: i32 = -1;

            var cur: i32 = 0;
            while (cur >= 0) {
                const s = syms.items[@intCast(cur)];
                if (s.next < 0) break;
                const sn = syms.items[@intCast(s.next)];

                key_buf.clearRetainingCapacity();
                try key_buf.appendSlice(encoded.items[s.start .. s.start + s.len]);
                try key_buf.append(' ');
                try key_buf.appendSlice(encoded.items[sn.start .. sn.start + sn.len]);

                if (self.merges_map.get(key_buf.items)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_left = cur;
                    }
                }
                cur = s.next;
            }

            if (best_left < 0) break;

            const li: usize = @intCast(best_left);
            const ri: usize = @intCast(syms.items[li].next);
            const rnext = syms.items[ri].next;
            syms.items[li].len += syms.items[ri].len;
            syms.items[li].next = rnext;
            if (rnext >= 0) {
                syms.items[@intCast(rnext)].prev = best_left;
            }
            syms.items[ri].len = 0;
        }

        // Emit merged tokens
        var cur: i32 = 0;
        while (cur >= 0) {
            const s = syms.items[@intCast(cur)];
            if (s.len > 0) {
                const slice = encoded.items[s.start .. s.start + s.len];
                if (self.vocab_map.get(slice)) |id| {
                    try out.append(id);
                } else {
                    // Byte fallback
                    var j: usize = 0;
                    while (j < slice.len) {
                        const clen = std.unicode.utf8ByteSequenceLength(slice[j]) catch 1;
                        const end = @min(j + clen, slice.len);
                        if (self.vocab_map.get(slice[j..end])) |bid| {
                            try out.append(bid);
                        }
                        j = end;
                    }
                }
            }
            cur = s.next;
        }
    }
};
