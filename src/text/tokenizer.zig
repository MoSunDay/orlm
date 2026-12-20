const std = @import("std");
const gguf = @import("../format/gguf.zig");
const muse_pretok = @import("../muse/pretokenize.zig");

pub const PreTokMode = enum {
    qwen,
    o200k,
};

pub const SpecialTok = struct {
    text: []const u8,
    id: i32,
};

/// Exact Qwen3.5 / GPT-2 / Muse o200k byte-level BPE tokenizer state.
pub const Tokenizer = struct {
    allocator: std.mem.Allocator,
    arena: ?std.heap.ArenaAllocator = null,
    owns_arrays: bool = false,
    pre_tok_mode: PreTokMode = .qwen,
    tokens: [][]const u8,
    token_types: []i32,
    vocab_map: std.StringHashMap(i32),
    merges_map: std.StringHashMap(u32),
    special_tokens: []SpecialTok,
    byte_to_utf8: [256][4]u8,
    byte_to_utf8_len: [256]u8,
    unicode_to_byte: [512]i16,
    bos_id: i32,
    eos_id: i32,
    pad_id: i32,
    im_start_id: i32,
    im_end_id: i32,
    think_start_id: i32,
    think_end_id: i32,
    eot_id: i32 = -1,
    eom_id: i32 = -1,
};

const Cat = enum {
    letter,
    mark,
    number,
    newline,
    space,
    other,
};

const CpInfo = struct {
    start: usize,
    end: usize,
    cp: u21,
    cat: Cat,
};

const Symbol = struct {
    start: usize,
    len: usize,
    prev: i32,
    next: i32,
};

fn specialTokLongerFirst(_: void, a: SpecialTok, b: SpecialTok) bool {
    return a.text.len > b.text.len;
}

pub fn init(allocator: std.mem.Allocator, gf: *const gguf.GgufFile) !Tokenizer {
    var tok = Tokenizer{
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
        tok.byte_to_utf8[b] = buf;
        tok.byte_to_utf8_len[b] = @intCast(n);
        if (cp < 512) {
            tok.unicode_to_byte[cp] = @intCast(b);
        }
    }

    try tok.vocab_map.ensureTotalCapacity(@intCast(gf.vocab_tokens.len));
    var specials = std.ArrayList(SpecialTok).init(allocator);
    errdefer specials.deinit();

    for (gf.vocab_tokens, 0..) |piece, idx| {
        const id: i32 = @intCast(idx);
        try tok.vocab_map.put(piece, id);

        const ttype: i32 = if (idx < gf.vocab_token_types.len) gf.vocab_token_types[idx] else 1;
        if ((ttype == 3 or ttype == 4) and piece.len > 0) {
            try specials.append(.{ .text = piece, .id = id });
        }
        if (std.mem.eql(u8, piece, "<|im_start|>")) tok.im_start_id = id;
        if (std.mem.eql(u8, piece, "<|im_end|>")) tok.im_end_id = id;
        if (std.mem.eql(u8, piece, "<think>")) tok.think_start_id = id;
        if (std.mem.eql(u8, piece, "</think>")) tok.think_end_id = id;
    }

    std.mem.sort(SpecialTok, specials.items, {}, specialTokLongerFirst);
    tok.special_tokens = try specials.toOwnedSlice();

    try tok.merges_map.ensureTotalCapacity(@intCast(gf.vocab_merges.len));
    for (gf.vocab_merges, 0..) |m, rank| {
        try tok.merges_map.put(m, @intCast(rank));
    }

    return tok;
}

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

    var tok = try init(allocator, &dummy_gf);
    tok.arena = arena;
    tok.owns_arrays = true;
    if (std.mem.indexOf(u8, raw, "\\\\p{N}{1,3}") != null or std.mem.indexOf(u8, raw, "\\p{N}{1,3}") != null) {
        tok.pre_tok_mode = .o200k;
    }
    if (tok.vocab_map.get("<|begin_of_text|>")) |id| tok.bos_id = id;
    if (tok.vocab_map.get("<|end_of_text|>")) |id| tok.eos_id = id;
    if (tok.vocab_map.get("<|finetune_right_pad|>")) |id| tok.pad_id = id;
    if (tok.vocab_map.get("<|eot|>")) |id| tok.eot_id = id;
    if (tok.vocab_map.get("<|eom|>")) |id| tok.eom_id = id;
    return tok;
}

pub fn deinit(tok: *Tokenizer) void {
    tok.vocab_map.deinit();
    tok.merges_map.deinit();
    if (tok.special_tokens.len > 0) tok.allocator.free(tok.special_tokens);
    if (tok.owns_arrays) {
        tok.allocator.free(tok.tokens);
        tok.allocator.free(tok.token_types);
    }
    if (tok.arena) |*a| a.deinit();
}

pub fn encode(tok: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, parse_special: bool) ![]i32 {
    var out = std.ArrayList(i32).init(allocator);
    errdefer out.deinit();

    if (!parse_special or tok.special_tokens.len == 0) {
        try encodePlain(tok, allocator, text, &out);
        return out.toOwnedSlice();
    }

    var pos: usize = 0;
    var span_start: usize = 0;
    while (pos < text.len) {
        if (text[pos] == '<') {
            var matched: ?SpecialTok = null;
            for (tok.special_tokens) |st| {
                if (st.text.len <= text.len - pos and std.mem.eql(u8, text[pos .. pos + st.text.len], st.text)) {
                    matched = st;
                    break;
                }
            }
            if (matched) |st| {
                if (pos > span_start) {
                    try encodePlain(tok, allocator, text[span_start..pos], &out);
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
        try encodePlain(tok, allocator, text[span_start..], &out);
    }
    return out.toOwnedSlice();
}

pub fn decode(tok: *const Tokenizer, allocator: std.mem.Allocator, ids: []const i32) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    for (ids) |id| {
        try decodeOneInto(tok, id, &out);
    }
    return out.toOwnedSlice();
}

pub fn decodeOneInto(tok: *const Tokenizer, id: i32, out: *std.ArrayList(u8)) !void {
    if (id < 0 or @as(usize, @intCast(id)) >= tok.tokens.len) return;
    const idx: usize = @intCast(id);
    const piece = tok.tokens[idx];
    const ttype: i32 = if (idx < tok.token_types.len) tok.token_types[idx] else 1;
    if (ttype == 3 or ttype == 4) {
        try out.appendSlice(piece);
        return;
    }
    var i: usize = 0;
    while (i < piece.len) {
        const cp_len = std.unicode.utf8ByteSequenceLength(piece[i]) catch {
            try out.append(piece[i]);
            i += 1;
            continue;
        };
        if (i + cp_len > piece.len) {
            try out.appendSlice(piece[i..]);
            break;
        }
        const cp = std.unicode.utf8Decode(piece[i .. i + cp_len]) catch {
            try out.append(piece[i]);
            i += 1;
            continue;
        };
        if (cp < 512 and tok.unicode_to_byte[cp] >= 0) {
            try out.append(@intCast(tok.unicode_to_byte[cp]));
        } else {
            try out.appendSlice(piece[i .. i + cp_len]);
        }
        i += cp_len;
    }
}

pub fn isSpecialToken(tok: *const Tokenizer, id: i32) bool {
    if (id < 0 or @as(usize, @intCast(id)) >= tok.token_types.len) return false;
    const t = tok.token_types[@intCast(id)];
    return t == 3 or t == 4;
}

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
    if ((cp >= 0x0660 and cp <= 0x0669) or (cp >= 0x06F0 and cp <= 0x06F9) or
        (cp >= 0x0966 and cp <= 0x096F) or (cp >= 0xFF10 and cp <= 0xFF19) or
        (cp >= 0x00B2 and cp <= 0x00B3) or cp == 0x00B9 or (cp >= 0x00BC and cp <= 0x00BE) or
        (cp >= 0x2150 and cp <= 0x2189) or (cp >= 0x2460 and cp <= 0x249B))
    {
        return .number;
    }
    if ((cp >= 0x2000 and cp <= 0x206F) or
        (cp >= 0x2190 and cp <= 0x2BFF) or
        (cp >= 0x3000 and cp <= 0x303F) or
        (cp >= 0xFE10 and cp <= 0xFE6F) or
        (cp >= 0xFF01 and cp <= 0xFF0F) or
        (cp >= 0xFF1A and cp <= 0xFF20) or
        (cp >= 0xFF3B and cp <= 0xFF40) or
        (cp >= 0xFF5B and cp <= 0xFF65) or
        (cp >= 0xFFE0 and cp <= 0xFFEE) or
        (cp >= 0x1F000 and cp <= 0x1FAFF) or
        (cp >= 0x00A1 and cp <= 0x00BF) or cp == 0x00D7 or cp == 0x00F7)
    {
        return .other;
    }
    if ((cp >= 0x00C0 and cp <= 0x02AF) or
        (cp >= 0x0370 and cp <= 0x1FFF) or
        (cp >= 0x3041 and cp <= 0x30FF) or
        (cp >= 0x3100 and cp <= 0x31BF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xAC00 and cp <= 0xD7AF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF21 and cp <= 0xFF3A) or
        (cp >= 0xFF41 and cp <= 0xFF5A) or
        (cp >= 0xFF66 and cp <= 0xFFDC) or
        (cp >= 0x20000 and cp <= 0x3FFFF))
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

fn encodePlain(tok: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(i32)) !void {
    if (text.len == 0) return;

    if (tok.pre_tok_mode == .o200k) {
        var ranges = std.ArrayList([2]usize).init(allocator);
        defer ranges.deinit();
        try muse_pretok.splitO200k(allocator, text, &ranges);
        var piece_buf = std.ArrayList(u8).init(allocator);
        defer piece_buf.deinit();
        for (ranges.items) |r| {
            try bpeEncodePiece(tok, allocator, text[r[0]..r[1]], &piece_buf, out);
        }
        return;
    }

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

        if (c0.cp == '\'' and i + 1 < n) {
            const c1 = cps.items[i + 1].cp;
            if (c1 == 's' or c1 == 'S' or c1 == 't' or c1 == 'T' or c1 == 'm' or c1 == 'M' or c1 == 'd' or c1 == 'D') {
                i += 2;
                try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                continue;
            }
            if (i + 2 < n) {
                const c2 = cps.items[i + 2].cp;
                if (((c1 == 'r' or c1 == 'R') and (c2 == 'e' or c2 == 'E')) or
                    ((c1 == 'v' or c1 == 'V') and (c2 == 'e' or c2 == 'E')) or
                    ((c1 == 'l' or c1 == 'L') and (c2 == 'l' or c2 == 'L')))
                {
                    i += 3;
                    try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
                    continue;
                }
            }
        }

        if (isLetterOrMark(c0.cat)) {
            i += 1;
            while (i < n and isLetterOrMark(cps.items[i].cat)) : (i += 1) {}
            try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
            continue;
        }
        if (c0.cat != .newline and c0.cat != .letter and c0.cat != .number and i + 1 < n and isLetterOrMark(cps.items[i + 1].cat)) {
            i += 2;
            while (i < n and isLetterOrMark(cps.items[i].cat)) : (i += 1) {}
            try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
            continue;
        }

        if (c0.cat == .number) {
            i += 1;
            try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
            continue;
        }

        if (c0.cat == .other or (c0.cp == ' ' and i + 1 < n and cps.items[i + 1].cat == .other)) {
            if (c0.cp == ' ') i += 1;
            while (i < n and cps.items[i].cat == .other) : (i += 1) {}
            while (i < n and cps.items[i].cat == .newline) : (i += 1) {}
            try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
            continue;
        }

        if (isSpaceOrNewline(c0.cat)) {
            var j = i;
            var last_nl: ?usize = null;
            while (j < n and isSpaceOrNewline(cps.items[j].cat)) : (j += 1) {
                if (cps.items[j].cat == .newline) last_nl = j;
            }
            if (last_nl) |nl_idx| {
                i = nl_idx + 1;
            } else if (j < n and j > i + 1) {
                i = j - 1;
            } else {
                i = j;
            }
            try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
            continue;
        }

        i += 1;
        try bpeEncodePiece(tok, allocator, text[cps.items[start_i].start..cps.items[i - 1].end], &piece_buf, out);
    }
}

fn bpeEncodePiece(tok: *const Tokenizer, allocator: std.mem.Allocator, raw: []const u8, encoded: *std.ArrayList(u8), out: *std.ArrayList(i32)) !void {
    encoded.clearRetainingCapacity();
    try encoded.ensureTotalCapacity(raw.len * 2);

    var syms = std.ArrayList(Symbol).init(allocator);
    defer syms.deinit();
    try syms.ensureTotalCapacity(raw.len);

    for (raw, 0..) |b, k| {
        const ulen: usize = tok.byte_to_utf8_len[b];
        const start = encoded.items.len;
        try encoded.appendSlice(tok.byte_to_utf8[b][0..ulen]);
        try syms.append(.{
            .start = start,
            .len = ulen,
            .prev = if (k == 0) -1 else @intCast(k - 1),
            .next = if (k + 1 == raw.len) -1 else @intCast(k + 1),
        });
    }

    if (tok.vocab_map.get(encoded.items)) |whole_id| {
        try out.append(whole_id);
        return;
    }

    var key_buf = std.ArrayList(u8).init(allocator);
    defer key_buf.deinit();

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

            if (tok.merges_map.get(key_buf.items)) |rank| {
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

    var cur: i32 = 0;
    while (cur >= 0) {
        const s = syms.items[@intCast(cur)];
        if (s.len > 0) {
            const slice = encoded.items[s.start .. s.start + s.len];
            if (tok.vocab_map.get(slice)) |id| {
                try out.append(id);
            } else {
                var j: usize = 0;
                while (j < slice.len) {
                    const clen = std.unicode.utf8ByteSequenceLength(slice[j]) catch 1;
                    const end = @min(j + clen, slice.len);
                    if (tok.vocab_map.get(slice[j..end])) |bid| {
                        try out.append(bid);
                    }
                    j = end;
                }
            }
        }
        cur = s.next;
    }
}
