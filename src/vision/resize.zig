const std = @import("std");
const config = @import("config.zig");

pub const GridDims = struct {
    resized_h: u32,
    resized_w: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    merged_h: u32,
    merged_w: u32,
    num_patches: u32,
    num_vision_tokens: u32,
};

/// Exact Qwen2-VL / Qwen3-VL / Qwen4 `smart_resize`:
/// 1. Both dimensions divisible by `factor = patch_size * merge_size` (32).
/// 2. Total pixels within `[min_pixels, max_pixels]`.
/// 3. Aspect ratio preserved as closely as possible (guards ratio <= 200).
pub fn smartResize(
    height: u32,
    width: u32,
    cfg: config.VisionConfig,
    min_pixels: u64,
    max_pixels: u64,
) !GridDims {
    if (height == 0 or width == 0) return error.InvalidImageDimensions;
    const max_side: f64 = @floatFromInt(@max(height, width));
    const min_side: f64 = @floatFromInt(@min(height, width));
    if (max_side / min_side > 200.0) return error.ExtremeAspectRatio;

    const factor: u32 = config.alignFactor(cfg);
    const f_factor: f64 = @floatFromInt(factor);
    const fh: f64 = @floatFromInt(height);
    const fw: f64 = @floatFromInt(width);

    var h_bar: u64 = @max(factor, @as(u32, @intFromFloat(@round(fh / f_factor))) * factor);
    var w_bar: u64 = @max(factor, @as(u32, @intFromFloat(@round(fw / f_factor))) * factor);

    if (h_bar * w_bar > max_pixels) {
        const beta = @sqrt((fh * fw) / @as(f64, @floatFromInt(max_pixels)));
        const hf = @max(1.0, @floor(fh / beta / f_factor));
        const wf = @max(1.0, @floor(fw / beta / f_factor));
        h_bar = @as(u64, @intFromFloat(hf)) * factor;
        w_bar = @as(u64, @intFromFloat(wf)) * factor;
    } else if (h_bar * w_bar < min_pixels) {
        const beta = @sqrt(@as(f64, @floatFromInt(min_pixels)) / (fh * fw));
        const hc = @max(1.0, @ceil(fh * beta / f_factor));
        const wc = @max(1.0, @ceil(fw * beta / f_factor));
        h_bar = @as(u64, @intFromFloat(hc)) * factor;
        w_bar = @as(u64, @intFromFloat(wc)) * factor;
    }

    const rh: u32 = @intCast(h_bar);
    const rw: u32 = @intCast(w_bar);
    const gh: u32 = rh / cfg.patch_size;
    const gw: u32 = rw / cfg.patch_size;
    const mh: u32 = gh / cfg.spatial_merge_size;
    const mw: u32 = gw / cfg.spatial_merge_size;
    return .{
        .resized_h = rh,
        .resized_w = rw,
        .grid_t = 1,
        .grid_h = gh,
        .grid_w = gw,
        .merged_h = mh,
        .merged_w = mw,
        .num_patches = gh * gw,
        .num_vision_tokens = mh * mw,
    };
}

fn cubicWeight(x_in: f32) f32 {
    const x = @abs(x_in);
    const a: f32 = -0.5; // Catmull-Rom / PIL BICUBIC kernel
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    } else if (x < 2.0) {
        return (((a * x - 5.0 * a) * x + 8.0 * a) * x) - 4.0 * a;
    }
    return 0.0;
}

fn clampU8(v: f32) u8 {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return @intFromFloat(v + 0.5);
}

/// High-quality separable RGB resizer:
/// - Anti-aliased box-area filter when downscaling by > 2.0x (keeps 4K UI/text razor sharp).
/// - Separable Catmull-Rom Bicubic (matching PIL `Image.BICUBIC`) otherwise.
pub fn resizeRgbHighQuality(
    allocator: std.mem.Allocator,
    src: []const u8,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) ![]u8 {
    if (src_w == dst_w and src_h == dst_h) {
        return allocator.dupe(u8, src);
    }
    const tmp = try allocator.alloc(f32, @as(usize, src_h) * @as(usize, dst_w) * 3);
    defer allocator.free(tmp);
    const out = try allocator.alloc(u8, @as(usize, dst_h) * @as(usize, dst_w) * 3);
    errdefer allocator.free(out);

    const scale_x: f32 = @as(f32, @floatFromInt(src_w)) / @as(f32, @floatFromInt(dst_w));
    const scale_y: f32 = @as(f32, @floatFromInt(src_h)) / @as(f32, @floatFromInt(dst_h));

    // Horizontal pass: src (src_h x src_w) -> tmp (src_h x dst_w)
    const inv_x: f32 = if (scale_x > 1.0) 1.0 / scale_x else 1.0;
    const rad_x: f32 = if (scale_x > 1.0) 2.0 * scale_x else 2.0;
    for (0..dst_w) |dx| {
        const center = (@as(f32, @floatFromInt(dx)) + 0.5) * scale_x - 0.5;
        const left: i32 = @intFromFloat(@ceil(center - rad_x));
        const right: i32 = @intFromFloat(@floor(center + rad_x));
        var w_sum: f32 = 0.0;
        var s = left;
        while (s <= right) : (s += 1) {
            w_sum += cubicWeight((center - @as(f32, @floatFromInt(s))) * inv_x);
        }
        const norm = if (w_sum > 1e-6) 1.0 / w_sum else 1.0;
        for (0..src_h) |y| {
            var acc = [3]f32{ 0, 0, 0 };
            var sx = left;
            while (sx <= right) : (sx += 1) {
                const cx: usize = @intCast(std.math.clamp(sx, 0, @as(i32, @intCast(src_w - 1))));
                const w = cubicWeight((center - @as(f32, @floatFromInt(sx))) * inv_x) * norm;
                const base = (y * src_w + cx) * 3;
                acc[0] += @as(f32, @floatFromInt(src[base + 0])) * w;
                acc[1] += @as(f32, @floatFromInt(src[base + 1])) * w;
                acc[2] += @as(f32, @floatFromInt(src[base + 2])) * w;
            }
            const tbase = (y * dst_w + dx) * 3;
            tmp[tbase + 0] = acc[0];
            tmp[tbase + 1] = acc[1];
            tmp[tbase + 2] = acc[2];
        }
    }

    // Vertical pass: tmp (src_h x dst_w) -> out (dst_h x dst_w)
    const inv_y: f32 = if (scale_y > 1.0) 1.0 / scale_y else 1.0;
    const rad_y: f32 = if (scale_y > 1.0) 2.0 * scale_y else 2.0;
    for (0..dst_h) |dy| {
        const center = (@as(f32, @floatFromInt(dy)) + 0.5) * scale_y - 0.5;
        const top: i32 = @intFromFloat(@ceil(center - rad_y));
        const bot: i32 = @intFromFloat(@floor(center + rad_y));
        var w_sum: f32 = 0.0;
        var sy = top;
        while (sy <= bot) : (sy += 1) {
            w_sum += cubicWeight((center - @as(f32, @floatFromInt(sy))) * inv_y);
        }
        const norm = if (w_sum > 1e-6) 1.0 / w_sum else 1.0;
        for (0..dst_w) |dx| {
            var acc = [3]f32{ 0, 0, 0 };
            var y = top;
            while (y <= bot) : (y += 1) {
                const cy: usize = @intCast(std.math.clamp(y, 0, @as(i32, @intCast(src_h - 1))));
                const w = cubicWeight((center - @as(f32, @floatFromInt(y))) * inv_y) * norm;
                const tbase = (cy * dst_w + dx) * 3;
                acc[0] += tmp[tbase + 0] * w;
                acc[1] += tmp[tbase + 1] * w;
                acc[2] += tmp[tbase + 2] * w;
            }
            const obase = (dy * dst_w + dx) * 3;
            out[obase + 0] = clampU8(acc[0]);
            out[obase + 1] = clampU8(acc[1]);
            out[obase + 2] = clampU8(acc[2]);
        }
    }
    return out;
}

/// Pack resized RGB8 image into exact Qwen3-VL / Qwen4 ViT patch tensor:
///   shape `[num_patches, in_channels=3, temporal_patch_size=2, patch_size=16, patch_size=16]`
///   ordered by `(merged_h, merged_w, merge_h=2, merge_w=2)` so 4 adjacent patches form one
///   contiguous spatial-merge group, with single-image temporal duplication (`t0 == t1`).
pub fn extractMergedPatchesF32(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    dims: GridDims,
    cfg: config.VisionConfig,
) ![]f32 {
    const pdim: usize = config.patchDim(cfg);
    const total: usize = @as(usize, dims.num_patches) * pdim;
    const patches = try allocator.alloc(f32, total);
    errdefer allocator.free(patches);

    const ps: usize = cfg.patch_size;
    const ms: usize = cfg.spatial_merge_size;
    const tp: usize = cfg.temporal_patch_size;
    const rw: usize = dims.resized_w;
    const inv255: f32 = 1.0 / 255.0;

    var patch_idx: usize = 0;
    for (0..dims.merged_h) |bm_h| {
        for (0..dims.merged_w) |bm_w| {
            for (0..ms) |mh| {
                for (0..ms) |mw| {
                    const row = bm_h * ms + mh;
                    const col = bm_w * ms + mw;
                    const y0 = row * ps;
                    const x0 = col * ps;
                    const base_p = patch_idx * pdim;
                    for (0..3) |c| {
                        const mean = cfg.image_mean[c];
                        const inv_std = 1.0 / cfg.image_std[c];
                        for (0..tp) |t| {
                            const plane_off = base_p + (c * tp + t) * ps * ps;
                            for (0..ps) |py| {
                                const src_row = (y0 + py) * rw + x0;
                                const dst_row = plane_off + py * ps;
                                for (0..ps) |px| {
                                    const v = @as(f32, @floatFromInt(rgb[(src_row + px) * 3 + c])) * inv255;
                                    patches[dst_row + px] = (v - mean) * inv_std;
                                }
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }
    return patches;
}

/// Deterministic SHA-256 content fingerprint binding resized pixels + target grid + detail policy.
pub fn computeMmHash(rgb: []const u8, dims: GridDims, model_out_dim: u32) [32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var hdr: [16]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], dims.resized_w, .little);
    std.mem.writeInt(u32, hdr[4..8], dims.resized_h, .little);
    std.mem.writeInt(u32, hdr[8..12], dims.num_vision_tokens, .little);
    std.mem.writeInt(u32, hdr[12..16], model_out_dim, .little);
    hasher.update(&hdr);
    hasher.update(rgb);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

pub fn mmHashU64(digest: [32]u8) u64 {
    return std.mem.readInt(u64, digest[0..8], .little);
}
