const std = @import("std");

/// Exact o200k_base (Muse Glimmer 1.5) Unicode categories for the 7-branch Split regex:
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
///  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
///  |\p{N}{1,3}
///  | ?[^\s\p{L}\p{N}]+[\r\n/]*
///  |\s*[\r\n]+
///  |\s+(?!\S)
///  |\s+
pub const O200kCat = enum {
    upper, // Lu, Lt
    lower, // Ll
    other_letter, // Lm, Lo (belongs to BOTH U and L_low)
    mark, // Mn, Mc, Me (belongs to BOTH U and L_low, NOT \p{L})
    number, // Nd, Nl, No
    newline, // \r, \n
    space, // \s excluding \r, \n
    other, // punctuation, symbols, control
};

pub const O200kCp = struct {
    start: usize,
    end: usize,
    cp: u21,
    cat: O200kCat,
};

pub fn classifyO200k(cp: u21) O200kCat {
    if (cp == '\r' or cp == '\n') return .newline;
    if (cp == ' ' or cp == '\t' or cp == 0x0B or cp == 0x0C or cp == 0x00A0 or
        cp == 0x1680 or (cp >= 0x2000 and cp <= 0x200A) or cp == 0x2028 or
        cp == 0x2029 or cp == 0x202F or cp == 0x205F or cp == 0x3000)
    {
        return .space;
    }
    if (cp < 128) {
        if (cp >= 'A' and cp <= 'Z') return .upper;
        if (cp >= 'a' and cp <= 'z') return .lower;
        if (cp >= '0' and cp <= '9') return .number;
        return .other;
    }
    if ((cp >= 0x0300 and cp <= 0x036F) or (cp >= 0x0483 and cp <= 0x0489) or
        (cp >= 0x0591 and cp <= 0x05BD) or (cp >= 0x064B and cp <= 0x065F) or
        (cp >= 0x0E31 and cp <= 0x0E3A) or (cp >= 0x1AB0 and cp <= 0x1AFF) or
        (cp >= 0x1DC0 and cp <= 0x1DFF) or (cp >= 0x20D0 and cp <= 0x20FF) or
        (cp >= 0xFE00 and cp <= 0xFE0F) or (cp >= 0xFE20 and cp <= 0xFE2F))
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
    // Latin-1 Supplement cased letters
    if ((cp >= 0x00C0 and cp <= 0x00D6) or (cp >= 0x00D8 and cp <= 0x00DE)) return .upper;
    if ((cp >= 0x00DF and cp <= 0x00F6) or (cp >= 0x00F8 and cp <= 0x00FF)) return .lower;
    // Latin Extended-A alternating upper/lower (0x0100..0x017F)
    if (cp >= 0x0100 and cp <= 0x017F) {
        if (cp == 0x0138 or cp == 0x0149 or cp == 0x017F) return .lower;
        if (cp == 0x0178) return .upper;
        if (cp <= 0x0137) return if ((cp & 1) == 0) .upper else .lower;
        if (cp >= 0x0139 and cp <= 0x0148) return if ((cp & 1) == 1) .upper else .lower;
        if (cp >= 0x014A and cp <= 0x0177) return if ((cp & 1) == 0) .upper else .lower;
        return if ((cp & 1) == 1) .upper else .lower;
    }
    // Greek & Cyrillic basic cased ranges
    if ((cp >= 0x0391 and cp <= 0x03AB) or (cp >= 0x0400 and cp <= 0x042F)) return .upper;
    if ((cp >= 0x03B1 and cp <= 0x03CE) or (cp >= 0x0430 and cp <= 0x045F)) return .lower;
    // Fullwidth Latin letters
    if (cp >= 0xFF21 and cp <= 0xFF3A) return .upper;
    if (cp >= 0xFF41 and cp <= 0xFF5A) return .lower;
    // Punctuation & symbols (explicitly NOT letters)
    if ((cp >= 0x00A1 and cp <= 0x00BF) or cp == 0x00D7 or cp == 0x00F7 or
        (cp >= 0x2000 and cp <= 0x206F) or (cp >= 0x2190 and cp <= 0x2BFF) or
        (cp >= 0x3000 and cp <= 0x303F) or (cp >= 0xFE10 and cp <= 0xFE6F) or
        (cp >= 0xFF01 and cp <= 0xFF0F) or (cp >= 0xFF1A and cp <= 0xFF20) or
        (cp >= 0xFF3B and cp <= 0xFF40) or (cp >= 0xFF5B and cp <= 0xFF65) or
        (cp >= 0xFFE0 and cp <= 0xFFEE) or (cp >= 0x1F000 and cp <= 0x1FAFF))
    {
        return .other;
    }
    // CJK, Kana, Hangul, Arabic, Hebrew, Thai, Devanagari, etc. (Lm / Lo)
    if ((cp >= 0x0180 and cp <= 0x1FFF) or
        (cp >= 0x3041 and cp <= 0x30FF) or
        (cp >= 0x3100 and cp <= 0x31BF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xAC00 and cp <= 0xD7AF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF66 and cp <= 0xFFDC) or
        (cp >= 0x20000 and cp <= 0x3FFFF))
    {
        return .other_letter;
    }
    return .other;
}

inline fn isLetter(c: O200kCat) bool {
    return c == .upper or c == .lower or c == .other_letter;
}

inline fn isU(c: O200kCat) bool {
    return c == .upper or c == .other_letter or c == .mark;
}

inline fn isL(c: O200kCat) bool {
    return c == .lower or c == .other_letter or c == .mark;
}

inline fn isWordPrefix(c: O200kCat) bool {
    // [^\r\n\p{L}\p{N}]
    return c != .newline and !isLetter(c) and c != .number;
}

inline fn isWhitespace(c: O200kCat) bool {
    return c == .space or c == .newline;
}

inline fn isNonWsLetterNum(c: O200kCat) bool {
    // [^\s\p{L}\p{N}]
    return !isWhitespace(c) and !isLetter(c) and c != .number;
}

fn matchContraction(cps: []const O200kCp, pos: usize) usize {
    if (pos + 1 >= cps.len or cps[pos].cp != '\'') return 0;
    const c1 = cps[pos + 1].cp;
    if (c1 == 's' or c1 == 'S' or c1 == 't' or c1 == 'T' or
        c1 == 'm' or c1 == 'M' or c1 == 'd' or c1 == 'D')
    {
        return 2;
    }
    if (pos + 2 < cps.len) {
        const c2 = cps[pos + 2].cp;
        if (((c1 == 'r' or c1 == 'R') and (c2 == 'e' or c2 == 'E')) or
            ((c1 == 'v' or c1 == 'V') and (c2 == 'e' or c2 == 'E')) or
            ((c1 == 'l' or c1 == 'L') and (c2 == 'l' or c2 == 'L')))
        {
            return 3;
        }
    }
    return 0;
}

/// Branch 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
fn matchBranch1At(cps: []const O200kCp, start: usize) ?usize {
    const n = cps.len;
    // Try with optional prefix first (regex `?` is greedy)
    const tries: [2]usize = if (isWordPrefix(cps[start].cat) and start + 1 < n)
        .{ start + 1, start }
    else
        .{ start, n };

    for (tries) |body_start| {
        if (body_start >= n) continue;
        // Greedy U*
        var u_end = body_start;
        while (u_end < n and isU(cps[u_end].cat)) : (u_end += 1) {}
        // Backtrack U* minimally so L+ matches >= 1 char
        var l_start = u_end;
        if (l_start < n and isL(cps[l_start].cat)) {
            // U* stopped right before a lowercase char
        } else {
            // If the last char(s) of U* were also in L (Lm/Lo/M), backtrack by 1
            while (l_start > body_start and isL(cps[l_start - 1].cat)) {
                l_start -= 1;
                break;
            }
        }
        if (l_start >= n or !isL(cps[l_start].cat)) continue;
        var l_end = l_start + 1;
        while (l_end < n and isL(cps[l_end].cat)) : (l_end += 1) {}
        const c_len = matchContraction(cps, l_end);
        return l_end + c_len;
    }
    return null;
}

/// Branch 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
fn matchBranch2At(cps: []const O200kCp, start: usize) ?usize {
    const n = cps.len;
    const tries: [2]usize = if (isWordPrefix(cps[start].cat) and start + 1 < n)
        .{ start + 1, start }
    else
        .{ start, n };

    for (tries) |body_start| {
        if (body_start >= n or !isU(cps[body_start].cat)) continue;
        var u_end = body_start + 1;
        while (u_end < n and isU(cps[u_end].cat)) : (u_end += 1) {}
        var l_end = u_end;
        while (l_end < n and isL(cps[l_end].cat)) : (l_end += 1) {}
        const c_len = matchContraction(cps, l_end);
        return l_end + c_len;
    }
    return null;
}

/// Returns exclusive codepoint index of the next o200k pre-token starting at `i`.
pub fn nextO200kEnd(cps: []const O200kCp, i: usize) usize {
    const n = cps.len;
    // Branch 1
    if (matchBranch1At(cps, i)) |end1| return end1;
    // Branch 2
    if (matchBranch2At(cps, i)) |end2| return end2;
    // Branch 3: \p{N}{1,3}
    if (cps[i].cat == .number) {
        var j = i + 1;
        while (j < n and j < i + 3 and cps[j].cat == .number) : (j += 1) {}
        return j;
    }
    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
        const p_start = if (cps[i].cp == ' ' and i + 1 < n and isNonWsLetterNum(cps[i + 1].cat)) i + 1 else i;
        if (p_start < n and isNonWsLetterNum(cps[p_start].cat)) {
            var j = p_start + 1;
            while (j < n and isNonWsLetterNum(cps[j].cat)) : (j += 1) {}
            while (j < n and (cps[j].cat == .newline or cps[j].cp == '/')) : (j += 1) {}
            return j;
        }
    }
    // Branch 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (isWhitespace(cps[i].cat)) {
        var j = i;
        var last_nl: ?usize = null;
        while (j < n and isWhitespace(cps[j].cat)) : (j += 1) {
            if (cps[j].cat == .newline) last_nl = j;
        }
        if (last_nl) |nl_idx| {
            return nl_idx + 1;
        }
        if (j < n and j > i + 1) {
            return j - 1; // \s+(?!\S) leaves the last space for next token
        }
        return j;
    }
    return i + 1;
}

/// Decodes UTF-8 `text` into o200k codepoints and emits byte slices of each pre-token.
pub fn splitO200k(
    allocator: std.mem.Allocator,
    text: []const u8,
    out_ranges: *std.ArrayList([2]usize),
) !void {
    if (text.len == 0) return;
    var cps = std.ArrayList(O200kCp).init(allocator);
    defer cps.deinit();
    try cps.ensureTotalCapacity(text.len);

    var idx: usize = 0;
    while (idx < text.len) {
        const clen = std.unicode.utf8ByteSequenceLength(text[idx]) catch 1;
        const end = @min(idx + clen, text.len);
        const cp: u21 = std.unicode.utf8Decode(text[idx..end]) catch @as(u21, text[idx]);
        try cps.append(.{
            .start = idx,
            .end = end,
            .cp = cp,
            .cat = classifyO200k(cp),
        });
        idx = end;
    }

    var i: usize = 0;
    while (i < cps.items.len) {
        const next_i = nextO200kEnd(cps.items, i);
        try out_ranges.append(.{ cps.items[i].start, cps.items[next_i - 1].end });
        i = next_i;
    }
}
