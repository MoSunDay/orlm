const std = @import("std");

pub const DetailMode = enum {
    auto,
    low,
    high,
    original,

    pub fn fromSlice(raw: ?[]const u8) DetailMode {
        const s = raw orelse return .auto;
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(t, "low")) return .low;
        if (std.ascii.eqlIgnoreCase(t, "high") or std.ascii.eqlIgnoreCase(t, "1080p")) return .high;
        if (std.ascii.eqlIgnoreCase(t, "original") or std.ascii.eqlIgnoreCase(t, "4k") or std.ascii.eqlIgnoreCase(t, "ultra")) return .original;
        return .auto;
    }
};

pub const PixelBudget = struct {
    min_pixels: u64,
    max_pixels: u64,
};

pub const VisionConfig = struct {
    present: bool = false,
    depth: u32 = 27,
    hidden_size: u32 = 1152,
    num_heads: u32 = 16,
    intermediate_size: u32 = 4304,
    out_hidden_size: u32 = 5120,
    patch_size: u32 = 16,
    spatial_merge_size: u32 = 2,
    temporal_patch_size: u32 = 2,
    in_channels: u32 = 3,
    num_position_embeddings: u32 = 2304,
    num_grid_per_side: u32 = 48,
    image_token_id: u32 = 248056,
    video_token_id: u32 = 248057,
    vision_start_token_id: u32 = 248053,
    vision_end_token_id: u32 = 248054,
    mrope_section: [3]u32 = .{ 11, 11, 10 },
    mrope_interleaved: bool = true,
    min_pixels: u64 = 65_536, // 256x256 -> 64 merged tokens
    max_pixels: u64 = 16_777_216, // 4096x4096 -> 16384 merged tokens (covers native 4K 3840x2176 = 8,355,840)
    image_mean: [3]f32 = .{ 0.5, 0.5, 0.5 },
    image_std: [3]f32 = .{ 0.5, 0.5, 0.5 },
};

pub fn headDim(cfg: VisionConfig) u32 {
    return cfg.hidden_size / cfg.num_heads;
}

pub fn alignFactor(cfg: VisionConfig) u32 {
    return cfg.patch_size * cfg.spatial_merge_size;
}

pub fn patchDim(cfg: VisionConfig) u32 {
    return cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
}

/// Industry-best-practice adaptive resolution budget for 4K / 1080p / multi-image prompts.
/// - `low`: fast thumbnail (<= 262,144 px ~ 256 vision tokens)
/// - `high`: lossless 1080p tier (<= 2,097,152 px; 1920x1080 -> 1920x1088 = 2,040 tokens)
/// - `original` / `4k`: lossless 4K tier (<= cfg.max_pixels, up to 16.7M px; 3840x2160 -> 3840x2176 = 8,160 tokens)
/// - `auto`: preserves native 1080p & native 4K when context budget permits, while automatically
///   bounding multi-image 4K requests within 50% of `max_ctx_tokens` so KV memory never overflows.
pub fn resolvePixelBudget(
    cfg: VisionConfig,
    detail: DetailMode,
    src_w: u32,
    src_h: u32,
    num_images: u32,
    max_ctx_tokens: u32,
    override_min: ?u64,
    override_max: ?u64,
) PixelBudget {
    const unit_px: u64 = @as(u64, alignFactor(cfg)) * @as(u64, alignFactor(cfg)); // 32*32 = 1024 px per merged token
    const min_px = @max(unit_px, override_min orelse cfg.min_pixels);
    const n_imgs: u64 = @max(1, num_images);
    // Reserve at least 50% of context for text prompt + generation; clamp per-image tokens cleanly.
    const ctx_tok_cap: u64 = if (max_ctx_tokens > 0)
        @max(256, (@as(u64, max_ctx_tokens) / 2) / n_imgs)
    else
        16_384;
    const ctx_px_cap = @min(cfg.max_pixels, ctx_tok_cap * unit_px);

    if (override_max) |ov| {
        return .{ .min_pixels = min_px, .max_pixels = @max(min_px, @min(ov, ctx_px_cap)) };
    }

    const src_px: u64 = @as(u64, src_w) * @as(u64, src_h);
    const raw_max: u64 = switch (detail) {
        .low => 262_144, // ~256 tokens
        .high => 2_097_152, // 1080p native: 1920*1088 = 2,088,960 (2,040 tokens)
        .original => @min(cfg.max_pixels, 16_777_216), // 4K native: 3840*2176 = 8,355,840 (8,160 tokens)
        .auto => blk: {
            // Preserve full 4K (<= 8.4M px) when context allows; otherwise fit cleanly into ctx_px_cap.
            const native_target = if (src_px <= 2_100_000)
                @as(u64, 2_097_152)
            else if (src_px <= 8_400_000)
                @as(u64, 8_388_608)
            else
                @min(cfg.max_pixels, 8_388_608);
            break :blk @min(native_target, ctx_px_cap);
        },
    };
    const final_max = @max(min_px, @min(raw_max, ctx_px_cap));
    return .{ .min_pixels = min_px, .max_pixels = final_max };
}

fn getU32(obj: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    if (obj.get(key)) |v| {
        if (v == .integer and v.integer >= 0) return @intCast(v.integer);
    }
    return default;
}

fn getU64(obj: std.json.ObjectMap, key: []const u8, default: u64) u64 {
    if (obj.get(key)) |v| {
        if (v == .integer and v.integer >= 0) return @intCast(v.integer);
    }
    return default;
}

/// Parse `VisionConfig` from a model directory (`config.json` + optional `preprocessor_config.json`).
pub fn loadVisionConfigFromDir(allocator: std.mem.Allocator, model_dir: []const u8) VisionConfig {
    var cfg = VisionConfig{};
    const cfg_path = std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir}) catch return cfg;
    defer allocator.free(cfg_path);

    const cfg_bytes = std.fs.cwd().readFileAlloc(allocator, cfg_path, 4 * 1024 * 1024) catch return cfg;
    defer allocator.free(cfg_bytes);

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, cfg_bytes, .{}) catch return cfg;
    defer parsed.deinit();
    if (parsed.value != .object) return cfg;
    const root = parsed.value.object;

    if (root.get("vision_config")) |vc_val| {
        if (vc_val == .object) {
            const vc = vc_val.object;
            cfg.present = true;
            cfg.depth = getU32(vc, "depth", cfg.depth);
            cfg.hidden_size = getU32(vc, "hidden_size", cfg.hidden_size);
            cfg.num_heads = getU32(vc, "num_heads", cfg.num_heads);
            cfg.intermediate_size = getU32(vc, "intermediate_size", cfg.intermediate_size);
            cfg.out_hidden_size = getU32(vc, "out_hidden_size", cfg.out_hidden_size);
            cfg.patch_size = getU32(vc, "patch_size", cfg.patch_size);
            cfg.spatial_merge_size = getU32(vc, "spatial_merge_size", cfg.spatial_merge_size);
            cfg.temporal_patch_size = getU32(vc, "temporal_patch_size", cfg.temporal_patch_size);
            cfg.in_channels = getU32(vc, "in_channels", cfg.in_channels);
            cfg.num_position_embeddings = getU32(vc, "num_position_embeddings", cfg.num_position_embeddings);
            const side = @as(u32, @intFromFloat(@sqrt(@as(f64, @floatFromInt(cfg.num_position_embeddings)))));
            if (side * side == cfg.num_position_embeddings and side > 0) {
                cfg.num_grid_per_side = side;
            }
        }
    }

    cfg.image_token_id = getU32(root, "image_token_id", cfg.image_token_id);
    cfg.video_token_id = getU32(root, "video_token_id", cfg.video_token_id);
    cfg.vision_start_token_id = getU32(root, "vision_start_token_id", cfg.vision_start_token_id);
    cfg.vision_end_token_id = getU32(root, "vision_end_token_id", cfg.vision_end_token_id);

    const text_obj = if (root.get("text_config")) |tc| (if (tc == .object) tc.object else root) else root;
    const rope_obj = if (text_obj.get("rope_parameters")) |rp|
        (if (rp == .object) rp.object else null)
    else if (text_obj.get("rope_scaling")) |rs|
        (if (rs == .object) rs.object else null)
    else
        null;
    if (rope_obj) |ro| {
        if (ro.get("mrope_interleaved")) |mi| {
            if (mi == .bool) cfg.mrope_interleaved = mi.bool;
        }
        if (ro.get("mrope_section")) |ms| {
            if (ms == .array and ms.array.items.len >= 3) {
                for (0..3) |i| {
                    if (ms.array.items[i] == .integer and ms.array.items[i].integer > 0) {
                        cfg.mrope_section[i] = @intCast(ms.array.items[i].integer);
                    }
                }
            }
        }
    }

    // Optional preprocessor_config.json overrides
    const pp_path = std.fmt.allocPrint(allocator, "{s}/preprocessor_config.json", .{model_dir}) catch return cfg;
    defer allocator.free(pp_path);
    if (std.fs.cwd().readFileAlloc(allocator, pp_path, 512 * 1024)) |pp_bytes| {
        defer allocator.free(pp_bytes);
        if (std.json.parseFromSlice(std.json.Value, allocator, pp_bytes, .{})) |pp_parsed| {
            defer pp_parsed.deinit();
            if (pp_parsed.value == .object) {
                const pp = pp_parsed.value.object;
                if (pp.get("size")) |sz| {
                    if (sz == .object) {
                        cfg.min_pixels = getU64(sz.object, "shortest_edge", cfg.min_pixels);
                        cfg.max_pixels = getU64(sz.object, "longest_edge", cfg.max_pixels);
                    }
                }
                parseF32Triple(pp, "image_mean", &cfg.image_mean);
                parseF32Triple(pp, "image_std", &cfg.image_std);
            }
        } else |_| {}
    } else |_| {}

    return cfg;
}

fn parseF32Triple(obj: std.json.ObjectMap, key: []const u8, out: *[3]f32) void {
    const val = obj.get(key) orelse return;
    if (val != .array or val.array.items.len < 3) return;
    for (0..3) |i| {
        out[i] = switch (val.array.items[i]) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => out[i],
        };
    }
}
