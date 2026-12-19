const std = @import("std");

pub const DecodedRgb = struct {
    width: u32,
    height: u32,
    rgb: []u8,
};

const PNG_SIG = [_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
const MAX_IMAGE_DIM: u32 = 16_384;
const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const ia: i32 = a;
    const ib: i32 = b;
    const ic: i32 = c;
    const p = ia + ib - ic;
    const pa = @abs(p - ia);
    const pb = @abs(p - ib);
    const pc = @abs(p - ic);
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn unfilterRow(filter: u8, row: []u8, prev: ?[]const u8, bpp: usize) !void {
    switch (filter) {
        0 => {},
        1 => {
            for (bpp..row.len) |i| row[i] = row[i] +% row[i - bpp];
        },
        2 => {
            if (prev) |p| {
                for (0..row.len) |i| row[i] = row[i] +% p[i];
            }
        },
        3 => {
            for (0..row.len) |i| {
                const a: u16 = if (i >= bpp) row[i - bpp] else 0;
                const b: u16 = if (prev) |p| p[i] else 0;
                row[i] = row[i] +% @as(u8, @intCast((a + b) >> 1));
            }
        },
        4 => {
            for (0..row.len) |i| {
                const a: u8 = if (i >= bpp) row[i - bpp] else 0;
                const b: u8 = if (prev) |p| p[i] else 0;
                const c: u8 = if (i >= bpp and prev != null) prev.?[i - bpp] else 0;
                row[i] = row[i] +% paethPredictor(a, b, c);
            }
        },
        else => return error.UnsupportedPngFilter,
    }
}

/// Pure-Zig zero-dependency PNG decoder (non-interlaced RGB/RGBA/Gray/GrayA/Indexed, 8/16-bit).
/// Native C-like speed for 1080p & 4K PNGs with zero subprocess overhead.
pub fn decodePng(allocator: std.mem.Allocator, data: []const u8) !DecodedRgb {
    if (data.len < 33 or !std.mem.eql(u8, data[0..8], &PNG_SIG)) return error.InvalidPng;

    var pos: usize = 8;
    var width: u32 = 0;
    var height: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var interlace: u8 = 0;
    var saw_ihdr = false;

    var idat = std.ArrayList(u8).init(allocator);
    defer idat.deinit();
    var palette = std.ArrayList(u8).init(allocator);
    defer palette.deinit();

    while (pos + 12 <= data.len) {
        const chunk_len = std.mem.readInt(u32, data[pos..][0..4], .big);
        const chunk_type = data[pos + 4 .. pos + 8];
        pos += 8;
        if (pos + chunk_len + 4 > data.len) return error.TruncatedPng;
        const payload = data[pos .. pos + chunk_len];
        pos += chunk_len + 4; // skip CRC

        if (std.mem.eql(u8, chunk_type, "IHDR")) {
            if (chunk_len < 13) return error.InvalidPng;
            width = std.mem.readInt(u32, payload[0..4], .big);
            height = std.mem.readInt(u32, payload[4..8], .big);
            bit_depth = payload[8];
            color_type = payload[9];
            if (payload[10] != 0 or payload[11] != 0) return error.UnsupportedPng;
            interlace = payload[12];
            if (interlace != 0) return error.InterlacedPngFallback;
            if (width == 0 or height == 0 or width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM) {
                return error.InvalidImageDimensions;
            }
            saw_ihdr = true;
        } else if (std.mem.eql(u8, chunk_type, "PLTE")) {
            try palette.appendSlice(payload);
        } else if (std.mem.eql(u8, chunk_type, "IDAT")) {
            try idat.appendSlice(payload);
        } else if (std.mem.eql(u8, chunk_type, "IEND")) {
            break;
        }
    }
    if (!saw_ihdr or idat.items.len == 0) return error.InvalidPng;
    if (bit_depth != 8 and bit_depth != 16) return error.UnsupportedPngBitDepth;

    const channels: usize = switch (color_type) {
        0 => 1, // Grayscale
        2 => 3, // RGB
        3 => 1, // Indexed palette
        4 => 2, // Gray + Alpha
        6 => 4, // RGBA
        else => return error.UnsupportedPngColorType,
    };
    if (color_type == 3 and bit_depth != 8) return error.UnsupportedPngBitDepth;
    const bytes_per_sample: usize = bit_depth / 8;
    const bpp: usize = channels * bytes_per_sample;
    const stride: usize = @as(usize, width) * bpp;
    const expected_raw: usize = @as(usize, height) * (1 + stride);
    if (expected_raw > MAX_DECOMPRESSED_BYTES) return error.ImageTooLarge;

    // Decompress zlib IDAT stream using Zig 0.14 std.compress.zlib
    var fbs = std.io.fixedBufferStream(idat.items);
    var zstream = std.compress.zlib.decompressor(fbs.reader());
    const raw = try allocator.alloc(u8, expected_raw);
    defer allocator.free(raw);
    const got = try zstream.reader().readAll(raw);
    if (got < expected_raw) return error.TruncatedPngData;

    const rgb = try allocator.alloc(u8, @as(usize, width) * @as(usize, height) * 3);
    errdefer allocator.free(rgb);

    var prev_row: ?[]const u8 = null;
    for (0..height) |y| {
        const row_off = y * (1 + stride);
        const filter = raw[row_off];
        const cur = raw[row_off + 1 .. row_off + 1 + stride];
        try unfilterRow(filter, cur, prev_row, bpp);
        prev_row = cur;

        const dst_y = y * @as(usize, width) * 3;
        switch (color_type) {
            2 => {
                if (bit_depth == 8) {
                    @memcpy(rgb[dst_y .. dst_y + @as(usize, width) * 3], cur);
                } else {
                    for (0..width) |x| {
                        rgb[dst_y + x * 3 + 0] = cur[x * 6 + 0];
                        rgb[dst_y + x * 3 + 1] = cur[x * 6 + 2];
                        rgb[dst_y + x * 3 + 2] = cur[x * 6 + 4];
                    }
                }
            },
            6 => {
                for (0..width) |x| {
                    const s = x * bpp;
                    rgb[dst_y + x * 3 + 0] = cur[s + 0];
                    rgb[dst_y + x * 3 + 1] = cur[s + bytes_per_sample];
                    rgb[dst_y + x * 3 + 2] = cur[s + 2 * bytes_per_sample];
                }
            },
            0, 4 => {
                for (0..width) |x| {
                    const g = cur[x * bpp];
                    rgb[dst_y + x * 3 + 0] = g;
                    rgb[dst_y + x * 3 + 1] = g;
                    rgb[dst_y + x * 3 + 2] = g;
                }
            },
            3 => {
                for (0..width) |x| {
                    const idx: usize = @as(usize, cur[x]) * 3;
                    if (idx + 3 <= palette.items.len) {
                        rgb[dst_y + x * 3 + 0] = palette.items[idx + 0];
                        rgb[dst_y + x * 3 + 1] = palette.items[idx + 1];
                        rgb[dst_y + x * 3 + 2] = palette.items[idx + 2];
                    } else {
                        rgb[dst_y + x * 3 + 0] = 0;
                        rgb[dst_y + x * 3 + 1] = 0;
                        rgb[dst_y + x * 3 + 2] = 0;
                    }
                }
            },
            else => unreachable,
        }
    }
    return .{ .width = width, .height = height, .rgb = rgb };
}

/// Minimal pure-Zig PNG encoder (RGB8, uncompressed zlib stored blocks) used for unit tests.
pub fn encodeUncompressedPng(allocator: std.mem.Allocator, width: u32, height: u32, rgb: []const u8) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    try out.appendSlice(&PNG_SIG);

    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], width, .big);
    std.mem.writeInt(u32, ihdr[4..8], height, .big);
    ihdr[8] = 8; // 8-bit
    ihdr[9] = 2; // RGB
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendPngChunk(&out, "IHDR", &ihdr);

    const stride: usize = @as(usize, width) * 3;
    var raw = std.ArrayList(u8).init(allocator);
    defer raw.deinit();
    for (0..height) |y| {
        try raw.append(0); // filter None
        try raw.appendSlice(rgb[y * stride .. (y + 1) * stride]);
    }
    var zbuf = std.ArrayList(u8).init(allocator);
    defer zbuf.deinit();
    var comp = try std.compress.zlib.compressor(zbuf.writer(), .{});
    try comp.writer().writeAll(raw.items);
    try comp.finish();
    try appendPngChunk(&out, "IDAT", zbuf.items);
    try appendPngChunk(&out, "IEND", &.{});
    return out.toOwnedSlice();
}

fn appendPngChunk(out: *std.ArrayList(u8), kind: *const [4]u8, payload: []const u8) !void {
    var len_b: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_b, @intCast(payload.len), .big);
    try out.appendSlice(&len_b);
    try out.appendSlice(kind);
    try out.appendSlice(payload);
    var crc = std.hash.Crc32.init();
    crc.update(kind);
    crc.update(payload);
    var crc_b: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_b, crc.final(), .big);
    try out.appendSlice(&crc_b);
}
