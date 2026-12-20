const std = @import("std");
const config = @import("config.zig");
const resize = @import("resize.zig");

pub const ImageInput = struct {
    url: []const u8,
    detail: config.DetailMode = .auto,
    min_pixels: ?u64 = null,
    max_pixels: ?u64 = null,
};

pub const VisionSpan = struct {
    start_pos: u32,
    len: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    mm_hash: u64,
};

pub const ExpandedPrompt = struct {
    tokens: []u32,
    spans: []VisionSpan,
};

pub const VISION_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>";

fn getOptU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    if (v == .integer and v.integer > 0) return @intCast(v.integer);
    return null;
}

/// Parse an OpenAI message `content` field (either plain string or multimodal array
/// containing `text`, `input_text`, `image_url`, `input_image`, `image`).
/// Appends discovered image descriptors to `images_out` in prompt order and returns
/// the flattened text containing `<|vision_start|><|image_pad|><|vision_end|>` markers.
pub fn parseMessageContent(
    allocator: std.mem.Allocator,
    content_val: std.json.Value,
    images_out: *std.ArrayList(ImageInput),
) ![]u8 {
    if (content_val == .string) {
        return allocator.dupe(u8, content_val.string);
    }
    if (content_val != .array) {
        return allocator.dupe(u8, "");
    }

    var text = std.ArrayList(u8).init(allocator);
    errdefer text.deinit();

    for (content_val.array.items) |part| {
        if (part == .string) {
            try text.appendSlice(part.string);
            continue;
        }
        if (part != .object) continue;
        const pobj = part.object;
        const ptype = if (pobj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";

        if (std.mem.eql(u8, ptype, "text") or std.mem.eql(u8, ptype, "input_text")) {
            if (pobj.get("text")) |tx| {
                if (tx == .string) try text.appendSlice(tx.string);
            }
            continue;
        }

        if (std.mem.eql(u8, ptype, "image_url") or
            std.mem.eql(u8, ptype, "input_image") or
            std.mem.eql(u8, ptype, "image") or
            pobj.get("image_url") != null or
            pobj.get("image") != null)
        {
            if (extractImageInput(pobj)) |img| {
                try images_out.append(img);
                try text.appendSlice(VISION_PLACEHOLDER);
            }
            continue;
        }

        // Fallback if part has bare "text" key without "type"
        if (pobj.get("text")) |tx| {
            if (tx == .string) try text.appendSlice(tx.string);
        }
    }
    return text.toOwnedSlice();
}

fn extractImageInput(pobj: std.json.ObjectMap) ?ImageInput {
    const top_detail = if (pobj.get("detail")) |dv| (if (dv == .string) dv.string else null) else null;
    const top_min = getOptU64(pobj, "min_pixels");
    const top_max = getOptU64(pobj, "max_pixels");

    if (pobj.get("image_url")) |iu| {
        if (iu == .string and iu.string.len > 0) {
            return .{
                .url = iu.string,
                .detail = config.DetailMode.fromSlice(top_detail),
                .min_pixels = top_min,
                .max_pixels = top_max,
            };
        }
        if (iu == .object) {
            const url_s = if (iu.object.get("url")) |uv| (if (uv == .string) uv.string else "") else "";
            if (url_s.len == 0) return null;
            const det_s = if (iu.object.get("detail")) |dv| (if (dv == .string) dv.string else top_detail) else top_detail;
            return .{
                .url = url_s,
                .detail = config.DetailMode.fromSlice(det_s),
                .min_pixels = getOptU64(iu.object, "min_pixels") orelse top_min,
                .max_pixels = getOptU64(iu.object, "max_pixels") orelse top_max,
            };
        }
    }
    if (pobj.get("image")) |im| {
        if (im == .string and im.string.len > 0) {
            return .{
                .url = im.string,
                .detail = config.DetailMode.fromSlice(top_detail),
                .min_pixels = top_min,
                .max_pixels = top_max,
            };
        }
    }
    if (pobj.get("url")) |uv| {
        if (uv == .string and uv.string.len > 0) {
            return .{
                .url = uv.string,
                .detail = config.DetailMode.fromSlice(top_detail),
                .min_pixels = top_min,
                .max_pixels = top_max,
            };
        }
    }
    return null;
}

/// Expand each single `<|image_pad|>` token (`image_token_id`) in `base_tokens` into
/// `dims[k].num_vision_tokens` repeated pad tokens and emit aligned `VisionSpan` records.
pub fn expandImagePadTokens(
    allocator: std.mem.Allocator,
    base_tokens: []const u32,
    image_token_id: u32,
    dims: []const resize.GridDims,
    hashes: []const u64,
) !ExpandedPrompt {
    if (dims.len != hashes.len) return error.VisionSpanCountMismatch;
    if (dims.len == 0) {
        return .{
            .tokens = try allocator.dupe(u32, base_tokens),
            .spans = try allocator.alloc(VisionSpan, 0),
        };
    }

    var extra: usize = 0;
    for (dims) |d| extra += d.num_vision_tokens -| 1;

    var out_toks = try std.ArrayList(u32).initCapacity(allocator, base_tokens.len + extra);
    errdefer out_toks.deinit();
    var spans = try std.ArrayList(VisionSpan).initCapacity(allocator, dims.len);
    errdefer spans.deinit();

    var img_idx: usize = 0;
    for (base_tokens) |tok| {
        if (tok == image_token_id and img_idx < dims.len) {
            const d = dims[img_idx];
            const start: u32 = @intCast(out_toks.items.len);
            try spans.append(.{
                .start_pos = start,
                .len = d.num_vision_tokens,
                .grid_t = d.grid_t,
                .grid_h = d.grid_h,
                .grid_w = d.grid_w,
                .mm_hash = hashes[img_idx],
            });
            try out_toks.appendNTimes(image_token_id, d.num_vision_tokens);
            img_idx += 1;
        } else {
            try out_toks.append(tok);
        }
    }

    if (img_idx != dims.len) return error.UnmatchedVisionPlaceholder;

    return .{
        .tokens = try out_toks.toOwnedSlice(),
        .spans = try spans.toOwnedSlice(),
    };
}
