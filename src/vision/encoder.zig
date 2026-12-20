const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const salt_session = @import("../cache/salt/session.zig");
const config = @import("config.zig");
const resize = @import("resize.zig");
const image_decode = @import("image_decode.zig");
const openai_mm = @import("openai_mm.zig");
const mrope = @import("mrope.zig");
const mm_cache = @import("mm_cache.zig");
const loader = @import("loader.zig");
const vit_forward = @import("vit_forward.zig");

pub const computeVitWorkspaceBytes = vit_forward.computeVitWorkspaceBytes;
pub const encodePatchesGpu = vit_forward.encodePatchesGpu;

pub const EncodedImage = struct {
    embeds_f16: []u16,
    dims: resize.GridDims,
    mm_hash: u64,
    from_cache: bool,
    encode_ms: f64,
};

pub const PreparedVision = struct {
    allocator: std.mem.Allocator,
    expanded_tokens: []i32,
    spans: []openai_mm.VisionSpan,
    cached_spans: []salt_session.CachedVisionSpan,
    embeds_f16: [][]u16,
    mrope_plan: mrope.MropePlan,
    total_vision_tokens: usize = 0,
    vision_encode_ms: f64 = 0.0,
    cache_hits: usize = 0,
    cache_misses: usize = 0,
};

pub fn deinitPreparedVision(pv: *PreparedVision) void {
    pv.allocator.free(pv.expanded_tokens);
    pv.allocator.free(pv.spans);
    pv.allocator.free(pv.cached_spans);
    for (pv.embeds_f16) |sl| pv.allocator.free(sl);
    pv.allocator.free(pv.embeds_f16);
    mrope.deinitMropePlan(pv.allocator, pv.mrope_plan);
    pv.* = undefined;
}

/// Deterministic fast key for `data:` image URLs + resolution policy so Turn-2 hits skip PNG decode & resize too.
fn computeDataUrlCacheKey(img: openai_mm.ImageInput, num_images: u32, max_ctx_tokens: u32, out_dim: u32) ?u64 {
    const trimmed = std.mem.trim(u8, img.url, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "data:")) return null;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var meta: [32]u8 = undefined;
    std.mem.writeInt(u32, meta[0..4], @intFromEnum(img.detail), .little);
    std.mem.writeInt(u32, meta[4..8], num_images, .little);
    std.mem.writeInt(u32, meta[8..12], max_ctx_tokens, .little);
    std.mem.writeInt(u32, meta[12..16], out_dim, .little);
    std.mem.writeInt(u64, meta[16..24], img.min_pixels orelse 0, .little);
    std.mem.writeInt(u64, meta[24..32], img.max_pixels orelse 0, .little);
    h.update(&meta);
    h.update(trimmed);
    var dig: [32]u8 = undefined;
    h.final(&dig);
    return std.mem.readInt(u64, dig[0..8], .little);
}

pub fn encodeSingleImage(
    allocator: std.mem.Allocator,
    w: *const loader.VisionWeights,
    ctx: *cuda.CudaCtx,
    cache_opt: ?*mm_cache.VisionEmbedCache,
    model_id: []const u8,
    img: openai_mm.ImageInput,
    num_images: u32,
    max_ctx_tokens: u32,
    allow_local_paths: bool,
) !EncodedImage {
    const t0 = std.time.microTimestamp();
    const cfg = w.cfg;
    const mhash = mm_cache.modelIdHash(model_id);
    const url_key_opt = computeDataUrlCacheKey(img, num_images, max_ctx_tokens, cfg.out_hidden_size);

    if (cache_opt) |cache| {
        if (url_key_opt) |uk| {
            if (try mm_cache.getCopyFull(cache, allocator, .{ .model_hash = mhash, .mm_hash = uk })) |hit| {
                const ms = cfg.spatial_merge_size;
                const dims = resize.GridDims{
                    .resized_h = hit.grid_h * cfg.patch_size,
                    .resized_w = hit.grid_w * cfg.patch_size,
                    .grid_t = hit.grid_t,
                    .grid_h = hit.grid_h,
                    .grid_w = hit.grid_w,
                    .merged_h = hit.grid_h / ms,
                    .merged_w = hit.grid_w / ms,
                    .num_patches = hit.grid_h * hit.grid_w,
                    .num_vision_tokens = hit.num_tokens,
                };
                return .{ .embeds_f16 = hit.embeds_f16, .dims = dims, .mm_hash = uk, .from_cache = true, .encode_ms = 0.0 };
            }
        }
    }

    const decoded = try image_decode.decodeImageFromUrl(allocator, img.url, allow_local_paths);
    defer allocator.free(decoded.rgb);

    const budget = config.resolvePixelBudget(cfg, img.detail, decoded.width, decoded.height, num_images, max_ctx_tokens, img.min_pixels, img.max_pixels);
    const dims = try resize.smartResize(decoded.height, decoded.width, cfg, budget.min_pixels, budget.max_pixels);
    const resized = try resize.resizeRgbHighQuality(allocator, decoded.rgb, decoded.width, decoded.height, dims.resized_w, dims.resized_h);
    defer allocator.free(resized);

    const dig = resize.computeMmHash(resized, dims, cfg.out_hidden_size);
    const px_hash = resize.mmHashU64(dig);
    const canonical_hash = url_key_opt orelse px_hash;

    if (cache_opt) |cache| {
        if (try mm_cache.getCopyFull(cache, allocator, .{ .model_hash = mhash, .mm_hash = px_hash })) |hit| {
            if (url_key_opt) |uk| {
                mm_cache.putWithGrid(cache, .{ .model_hash = mhash, .mm_hash = uk }, hit.embeds_f16, dims.num_vision_tokens, cfg.out_hidden_size, dims.grid_t, dims.grid_h, dims.grid_w) catch {};
            }
            return .{ .embeds_f16 = hit.embeds_f16, .dims = dims, .mm_hash = canonical_hash, .from_cache = true, .encode_ms = 0.0 };
        }
    }

    const patches = try resize.extractMergedPatchesF32(allocator, resized, dims, cfg);
    defer allocator.free(patches);

    const embeds_f16 = try encodePatchesGpu(allocator, w, ctx, patches, dims.grid_h, dims.grid_w);
    errdefer allocator.free(embeds_f16);
    const dt_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t0)) / 1000.0;

    if (cache_opt) |cache| {
        mm_cache.putWithGrid(cache, .{ .model_hash = mhash, .mm_hash = px_hash }, embeds_f16, dims.num_vision_tokens, cfg.out_hidden_size, dims.grid_t, dims.grid_h, dims.grid_w) catch {};
        if (url_key_opt) |uk| {
            mm_cache.putWithGrid(cache, .{ .model_hash = mhash, .mm_hash = uk }, embeds_f16, dims.num_vision_tokens, cfg.out_hidden_size, dims.grid_t, dims.grid_h, dims.grid_w) catch {};
        }
    }

    return .{ .embeds_f16 = embeds_f16, .dims = dims, .mm_hash = canonical_hash, .from_cache = false, .encode_ms = dt_ms };
}

/// Full multimodal prompt preparation:
/// 1. Encode each image (or hit Host-RAM `VisionEmbedCache` in <1ms).
/// 2. Expand each `<|image_pad|>` token into `dims.num_vision_tokens` tokens.
/// 3. Build exact HF 3D M-RoPE coordinates (`pos_t, pos_h, pos_w, mrope_delta`).
/// 4. Build `CachedVisionSpan` array for Salt KV prefix validation & anti-corruption.
pub fn prepareMultimodalPrompt(
    allocator: std.mem.Allocator,
    w: *const loader.VisionWeights,
    ctx: *cuda.CudaCtx,
    cache_opt: ?*mm_cache.VisionEmbedCache,
    model_id: []const u8,
    base_tokens: []const i32,
    images: []const openai_mm.ImageInput,
    max_ctx_tokens: u32,
    allow_local_paths: bool,
) !PreparedVision {
    const n_imgs = images.len;
    const dims_arr = try allocator.alloc(resize.GridDims, n_imgs);
    defer allocator.free(dims_arr);
    const hashes_arr = try allocator.alloc(u64, n_imgs);
    defer allocator.free(hashes_arr);
    const embeds_arr = try allocator.alloc([]u16, n_imgs);
    var n_enc: usize = 0;
    errdefer {
        for (0..n_enc) |k| allocator.free(embeds_arr[k]);
        allocator.free(embeds_arr);
    }

    var total_vis_toks: usize = 0;
    var total_enc_ms: f64 = 0.0;
    var cache_hits: usize = 0;
    var cache_misses: usize = 0;

    for (images, 0..) |img, k| {
        const enc = try encodeSingleImage(allocator, w, ctx, cache_opt, model_id, img, @intCast(n_imgs), max_ctx_tokens, allow_local_paths);
        embeds_arr[k] = enc.embeds_f16;
        dims_arr[k] = enc.dims;
        hashes_arr[k] = enc.mm_hash;
        n_enc = k + 1;
        total_vis_toks += enc.dims.num_vision_tokens;
        total_enc_ms += enc.encode_ms;
        if (enc.from_cache) cache_hits += 1 else cache_misses += 1;
    }

    const base_u32 = try allocator.alloc(u32, base_tokens.len);
    defer allocator.free(base_u32);
    for (base_tokens, 0..) |t, i| base_u32[i] = @intCast(t);

    const expanded = try openai_mm.expandImagePadTokens(allocator, base_u32, w.cfg.image_token_id, dims_arr, hashes_arr);
    defer allocator.free(expanded.tokens);
    errdefer allocator.free(expanded.spans);

    const exp_i32 = try allocator.alloc(i32, expanded.tokens.len);
    errdefer allocator.free(exp_i32);
    for (expanded.tokens, 0..) |t, i| exp_i32[i] = @intCast(t);

    const plan = try mrope.buildMropePlan(allocator, exp_i32.len, expanded.spans, w.cfg);
    errdefer mrope.deinitMropePlan(allocator, plan);

    const cached_spans = try allocator.alloc(salt_session.CachedVisionSpan, expanded.spans.len);
    errdefer allocator.free(cached_spans);
    for (expanded.spans, 0..) |sp, i| {
        cached_spans[i] = .{ .start_pos = sp.start_pos, .len = sp.len, .mm_hash = sp.mm_hash };
    }

    return .{
        .allocator = allocator,
        .expanded_tokens = exp_i32,
        .spans = expanded.spans,
        .cached_spans = cached_spans,
        .embeds_f16 = embeds_arr,
        .mrope_plan = plan,
        .total_vision_tokens = total_vis_toks,
        .vision_encode_ms = total_enc_ms,
        .cache_hits = cache_hits,
        .cache_misses = cache_misses,
    };
}

comptime {
    _ = vit_forward;
}
