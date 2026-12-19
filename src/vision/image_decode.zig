const std = @import("std");
const png = @import("png_decode.zig");

pub const DecodedRgb = png.DecodedRgb;

const MAX_ENCODED_IMAGE_BYTES: usize = 96 * 1024 * 1024;
const MAX_PPM_RGB_BYTES: usize = 128 * 1024 * 1024;

/// Decode raw image bytes (PNG native in pure Zig; PPM P6 native; JPEG/WebP/GIF/interlaced PNG
/// via bounded stdin-to-stdout PIL helper pipe with zero temp files).
pub fn decodeImageBytes(allocator: std.mem.Allocator, raw: []const u8) !DecodedRgb {
    if (raw.len < 8 or raw.len > MAX_ENCODED_IMAGE_BYTES) return error.InvalidImageBytes;
    // Fast native pure-Zig PNG path (no subprocess!).
    if (raw.len >= 8 and raw[0] == 0x89 and raw[1] == 'P' and raw[2] == 'N' and raw[3] == 'G') {
        if (png.decodePng(allocator, raw)) |img| {
            return img;
        } else |err| {
            if (err != error.InterlacedPngFallback and err != error.UnsupportedPngBitDepth) {
                return err;
            }
        }
    }
    // Fast native P6 PPM path.
    if (raw.len > 11 and raw[0] == 'P' and raw[1] == '6' and std.ascii.isWhitespace(raw[2])) {
        return decodePpmP6(allocator, raw);
    }
    // Universal JPEG / WebP / GIF / BMP / interlaced PNG fallback via bounded Python PIL pipe.
    return decodeViaPilPipe(allocator, raw);
}

/// Check whether `candidate_path` canonicalizes inside `allow_dir` (blocks `..` & symlink escapes).
pub fn isPathWithinWhitelist(allocator: std.mem.Allocator, candidate_path: []const u8, allow_dir: []const u8) bool {
    if (candidate_path.len == 0 or allow_dir.len == 0) return false;
    const canon_dir = std.fs.cwd().realpathAlloc(allocator, allow_dir) catch return false;
    defer allocator.free(canon_dir);
    const canon_file = std.fs.cwd().realpathAlloc(allocator, candidate_path) catch return false;
    defer allocator.free(canon_file);
    if (std.mem.eql(u8, canon_file, canon_dir)) return false;
    if (!std.mem.startsWith(u8, canon_file, canon_dir)) return false;
    const dir_ends_slash = canon_dir[canon_dir.len - 1] == '/';
    return dir_ends_slash or (canon_file.len > canon_dir.len and canon_file[canon_dir.len] == '/');
}

/// Decode an OpenAI `image_url.url` string:
/// - `data:image/<fmt>;base64,<b64>` (standard OpenAI multimodal transport)
/// - `file:///path` or local path (when `allow_local_paths == true` OR inside `ORLM_VISION_ALLOW_DIR`)
/// - Rejects arbitrary `http://` / `https://` URLs to prevent SSRF unless explicitly fetched upstream.
pub fn decodeImageFromUrl(
    allocator: std.mem.Allocator,
    url: []const u8,
    allow_local_paths: bool,
) !DecodedRgb {
    const trimmed = std.mem.trim(u8, url, " \t\r\n");
    if (trimmed.len == 0) return error.EmptyImageUrl;

    if (std.mem.startsWith(u8, trimmed, "data:")) {
        const comma = std.mem.indexOfScalar(u8, trimmed, ',') orelse return error.InvalidDataUri;
        const meta = trimmed[5..comma];
        if (std.mem.indexOf(u8, meta, ";base64") == null) return error.UnsupportedDataUriEncoding;
        const b64_raw = trimmed[comma + 1 ..];
        const decoded = try decodeBase64Clean(allocator, b64_raw);
        defer allocator.free(decoded);
        return decodeImageBytes(allocator, decoded);
    }

    if (std.mem.startsWith(u8, trimmed, "http://") or std.mem.startsWith(u8, trimmed, "https://")) {
        return error.RemoteImageUrlDisabled;
    }

    const is_file_uri = std.mem.startsWith(u8, trimmed, "file://");
    const local_path = if (is_file_uri) trimmed[7..] else trimmed;
    const is_abs_local = is_file_uri or (local_path.len > 0 and local_path[0] == '/');
    if (allow_local_paths) {
        const file_bytes = try std.fs.cwd().readFileAlloc(allocator, local_path, MAX_ENCODED_IMAGE_BYTES);
        defer allocator.free(file_bytes);
        return decodeImageBytes(allocator, file_bytes);
    }
    if (is_abs_local) {
        if (std.posix.getenv("ORLM_VISION_ALLOW_DIR")) |allow_dir| {
            if (isPathWithinWhitelist(allocator, local_path, allow_dir)) {
                const file_bytes = try std.fs.cwd().readFileAlloc(allocator, local_path, MAX_ENCODED_IMAGE_BYTES);
                defer allocator.free(file_bytes);
                return decodeImageBytes(allocator, file_bytes);
            }
        }
        return error.LocalImagePathNotAllowed;
    }

    // Attempt raw base64 without `data:` prefix if plausibly base64.
    if (trimmed.len >= 16) {
        const decoded = decodeBase64Clean(allocator, trimmed) catch return error.UnsupportedImageUrl;
        defer allocator.free(decoded);
        return decodeImageBytes(allocator, decoded);
    }
    return error.UnsupportedImageUrl;
}

/// Strip ASCII whitespace/newlines from base64 and decode.
pub fn decodeBase64Clean(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var clean = std.ArrayList(u8).init(allocator);
    defer clean.deinit();
    try clean.ensureTotalCapacity(raw.len);
    for (raw) |b| {
        if (!std.ascii.isWhitespace(b)) try clean.append(b);
    }
    const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(clean.items);
    if (dec_len > MAX_ENCODED_IMAGE_BYTES) return error.ImageTooLarge;
    const out = try allocator.alloc(u8, dec_len);
    errdefer allocator.free(out);
    try std.base64.standard.Decoder.decode(out, clean.items);
    return out;
}

pub fn decodePpmP6(allocator: std.mem.Allocator, data: []const u8) !DecodedRgb {
    var i: usize = 2;
    const w = parsePpmInt(data, &i) orelse return error.InvalidPpm;
    const h = parsePpmInt(data, &i) orelse return error.InvalidPpm;
    const maxv = parsePpmInt(data, &i) orelse return error.InvalidPpm;
    if (maxv != 255 or w == 0 or h == 0 or w > 16384 or h > 16384) return error.InvalidPpm;
    if (i >= data.len) return error.InvalidPpm;
    i += 1; // single whitespace byte after maxval
    const need = @as(usize, w) * @as(usize, h) * 3;
    if (need > MAX_PPM_RGB_BYTES or i + need > data.len) return error.InvalidPpm;
    const rgb = try allocator.dupe(u8, data[i .. i + need]);
    return .{ .width = w, .height = h, .rgb = rgb };
}

fn parsePpmInt(data: []const u8, idx: *usize) ?u32 {
    while (idx.* < data.len) {
        if (data[idx.*] == '#') {
            while (idx.* < data.len and data[idx.*] != '\n') idx.* += 1;
        } else if (std.ascii.isWhitespace(data[idx.*])) {
            idx.* += 1;
        } else {
            break;
        }
    }
    const start = idx.*;
    while (idx.* < data.len and std.ascii.isDigit(data[idx.*])) idx.* += 1;
    if (idx.* == start) return null;
    return std.fmt.parseInt(u32, data[start..idx.*], 10) catch null;
}

fn decodeViaPilPipe(allocator: std.mem.Allocator, raw: []const u8) !DecodedRgb {
    const py_script =
        "import io,sys; from PIL import Image; " ++
        "im=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB'); " ++
        "sys.stdout.buffer.write(f'P6\\n{im.width} {im.height}\\n255\\n'.encode()+im.tobytes())";

    const python_bin = findPythonWithPil();
    var child = std.process.Child.init(&.{ python_bin, "-c", py_script }, allocator);
    child.stdin_behavior = .Pipe;
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Ignore;
    try child.spawn();

    // Feed encoded image bytes on a writer thread or directly when <= pipe buffer;
    // for multi-MB JPEGs spawn a small writer thread so stdout never deadlocks.
    const WriterCtx = struct {
        file: std.fs.File,
        bytes: []const u8,
        fn run(ctx: @This()) void {
            _ = ctx.file.writeAll(ctx.bytes) catch {};
            ctx.file.close();
        }
    };
    const wt = try std.Thread.spawn(.{}, WriterCtx.run, .{WriterCtx{
        .file = child.stdin.?,
        .bytes = raw,
    }});
    child.stdin = null;

    const stdout_data = try child.stdout.?.readToEndAlloc(allocator, MAX_PPM_RGB_BYTES + 256);
    defer allocator.free(stdout_data);
    wt.join();

    const term = try child.wait();
    if (term != .Exited or term.Exited != 0) return error.ImageDecodeFailed;
    return decodePpmP6(allocator, stdout_data);
}

fn findPythonWithPil() []const u8 {
    if (std.posix.getenv("ORLM_PYTHON_BIN")) |env_py| {
        if (env_py.len > 0) return env_py;
    }
    const candidates = [_][]const u8{
        "/root/dynareason/.venv/bin/python",
        "/root/miniconda3/envs/qwen3-ft/bin/python",
        "/usr/bin/python3",
        "python3",
    };
    for (candidates) |c| {
        if (c[0] == '/') {
            if (std.fs.accessAbsolute(c, .{})) |_| return c else |_| {}
        }
    }
    return "python3";
}
