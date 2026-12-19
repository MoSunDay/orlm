const std = @import("std");

pub const config = @import("config.zig");
pub const resize = @import("resize.zig");
pub const png_decode = @import("png_decode.zig");
pub const image_decode = @import("image_decode.zig");
pub const openai_mm = @import("openai_mm.zig");
pub const mrope = @import("mrope.zig");
pub const mm_cache = @import("mm_cache.zig");
pub const loader = @import("loader.zig");
pub const encoder = @import("encoder.zig");

pub const VisionConfig = config.VisionConfig;
pub const DetailMode = config.DetailMode;
pub const PixelBudget = config.PixelBudget;
pub const GridDims = resize.GridDims;
pub const DecodedRgb = image_decode.DecodedRgb;
pub const ImageInput = openai_mm.ImageInput;
pub const VisionSpan = openai_mm.VisionSpan;
pub const ExpandedPrompt = openai_mm.ExpandedPrompt;
pub const MropePlan = mrope.MropePlan;
pub const VisionEmbedCache = mm_cache.VisionEmbedCache;
pub const VisionWeights = loader.VisionWeights;
pub const PreparedVision = encoder.PreparedVision;

comptime {
    _ = loader;
    _ = encoder;
}

test "smartResize exact 1080p and 4K Qwen3-VL grid dimensions" {
    const cfg = VisionConfig{ .present = true };

    // 1080p (1920x1080) -> 1920x1088 = 60x34 merged = 2,040 vision tokens (8,160 raw patches)
    const b1080 = config.resolvePixelBudget(cfg, .high, 1920, 1080, 1, 145008, null, null);
    const d1080 = try resize.smartResize(1080, 1920, cfg, b1080.min_pixels, b1080.max_pixels);
    try std.testing.expectEqual(@as(u32, 1088), d1080.resized_h);
    try std.testing.expectEqual(@as(u32, 1920), d1080.resized_w);
    try std.testing.expectEqual(@as(u32, 2040), d1080.num_vision_tokens);
    try std.testing.expectEqual(@as(u32, 8160), d1080.num_patches);

    // 4K (3840x2160) -> 3840x2176 = 120x68 merged = 8,160 vision tokens (32,640 raw patches)
    const b4k = config.resolvePixelBudget(cfg, .original, 3840, 2160, 1, 145008, null, null);
    const d4k = try resize.smartResize(2160, 3840, cfg, b4k.min_pixels, b4k.max_pixels);
    try std.testing.expectEqual(@as(u32, 2176), d4k.resized_h);
    try std.testing.expectEqual(@as(u32, 3840), d4k.resized_w);
    try std.testing.expectEqual(@as(u32, 8160), d4k.num_vision_tokens);
    try std.testing.expectEqual(@as(u32, 32640), d4k.num_patches);

    // Auto mode keeps full 4K on single image, scales down safely for 4x 4K images in 16K ctx
    const b_auto1 = config.resolvePixelBudget(cfg, .auto, 3840, 2160, 1, 50880, null, null);
    const d_auto1 = try resize.smartResize(2160, 3840, cfg, b_auto1.min_pixels, b_auto1.max_pixels);
    try std.testing.expectEqual(@as(u32, 8160), d_auto1.num_vision_tokens);

    const b_auto4 = config.resolvePixelBudget(cfg, .auto, 3840, 2160, 4, 16384, null, null);
    const d_auto4 = try resize.smartResize(2160, 3840, cfg, b_auto4.min_pixels, b_auto4.max_pixels);
    try std.testing.expect(d_auto4.num_vision_tokens <= 2048);

    // Low mode caps to <= 256 tokens
    const b_low = config.resolvePixelBudget(cfg, .low, 3840, 2160, 1, 145008, null, null);
    const d_low = try resize.smartResize(2160, 3840, cfg, b_low.min_pixels, b_low.max_pixels);
    try std.testing.expect(d_low.num_vision_tokens <= 256);
}

test "pure-Zig PNG encode/decode data URI, bicubic resize, merged patches and mm_hash" {
    const alloc = std.testing.allocator;
    const cfg = VisionConfig{ .present = true };

    // Create synthetic 64x48 RGB gradient image
    const w: u32 = 64;
    const h: u32 = 48;
    const rgb = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(rgb);
    for (0..h) |y| {
        for (0..w) |x| {
            const o = (y * w + x) * 3;
            rgb[o + 0] = @intCast((x * 4) & 0xff);
            rgb[o + 1] = @intCast((y * 5) & 0xff);
            rgb[o + 2] = 128;
        }
    }

    const png_bytes = try png_decode.encodeUncompressedPng(alloc, w, h, rgb);
    defer alloc.free(png_bytes);

    // Wrap as OpenAI data:image/png;base64,... URI
    const b64_len = std.base64.standard.Encoder.calcSize(png_bytes.len);
    const b64 = try alloc.alloc(u8, b64_len);
    defer alloc.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, png_bytes);
    const uri = try std.fmt.allocPrint(alloc, "data:image/png;base64,{s}", .{b64});
    defer alloc.free(uri);

    const dec = try image_decode.decodeImageFromUrl(alloc, uri, false);
    defer alloc.free(dec.rgb);
    try std.testing.expectEqual(w, dec.width);
    try std.testing.expectEqual(h, dec.height);
    try std.testing.expectEqualSlices(u8, rgb, dec.rgb);

    // Resize to 64x64 (factor 32 -> 2x2 merged tokens = 4 tokens, 16 patches)
    const dims = try resize.smartResize(h, w, cfg, 64 * 64, 128 * 128);
    const r_rgb = try resize.resizeRgbHighQuality(alloc, dec.rgb, dec.width, dec.height, dims.resized_w, dims.resized_h);
    defer alloc.free(r_rgb);

    const patches = try resize.extractMergedPatchesF32(alloc, r_rgb, dims, cfg);
    defer alloc.free(patches);
    try std.testing.expectEqual(@as(usize, dims.num_patches) * 1536, patches.len);
    for (patches) |v| {
        try std.testing.expect(v >= -1.01 and v <= 1.01);
    }

    // mm_hash sensitivity: flipping 1 pixel changes hash
    const h1 = resize.mmHashU64(resize.computeMmHash(r_rgb, dims, 5120));
    r_rgb[0] ^= 0xff;
    const h2 = resize.mmHashU64(resize.computeMmHash(r_rgb, dims, 5120));
    try std.testing.expect(h1 != h2);

    // SSRF guard blocks remote http URLs
    try std.testing.expectError(error.RemoteImageUrlDisabled, image_decode.decodeImageFromUrl(alloc, "http://169.254.169.254/latest", false));
}

test "openai_mm parsing, multi-image expansion, and 3D interleaved M-RoPE [11,11,10]" {
    const alloc = std.testing.allocator;
    const cfg = VisionConfig{ .present = true };

    const json_raw =
        \\[{"type":"text","text":"Look at this: "},
        \\ {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA","detail":"original"}},
        \\ {"type":"text","text":" Describe the pelican."}]
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_raw, .{});
    defer parsed.deinit();

    var imgs = std.ArrayList(ImageInput).init(alloc);
    defer imgs.deinit();
    const flat = try openai_mm.parseMessageContent(alloc, parsed.value, &imgs);
    defer alloc.free(flat);

    try std.testing.expectEqual(@as(usize, 1), imgs.items.len);
    try std.testing.expectEqual(DetailMode.original, imgs.items[0].detail);
    try std.testing.expect(std.mem.indexOf(u8, flat, openai_mm.VISION_PLACEHOLDER) != null);

    // Expand 1 placeholder into a 2x3 merged image (6 vision tokens; grid_h=4, grid_w=6)
    const base_toks = [_]u32{ 10, 11, cfg.vision_start_token_id, cfg.image_token_id, cfg.vision_end_token_id, 99 };
    const dims = [_]GridDims{.{
        .resized_h = 64,
        .resized_w = 96,
        .grid_t = 1,
        .grid_h = 4,
        .grid_w = 6,
        .merged_h = 2,
        .merged_w = 3,
        .num_patches = 24,
        .num_vision_tokens = 6,
    }};
    const hashes = [_]u64{0xdeadbeef12345678};
    const exp = try openai_mm.expandImagePadTokens(alloc, &base_toks, cfg.image_token_id, &dims, &hashes);
    defer alloc.free(exp.tokens);
    defer alloc.free(exp.spans);

    try std.testing.expectEqual(@as(usize, 11), exp.tokens.len);
    try std.testing.expectEqual(@as(u32, 3), exp.spans[0].start_pos);
    try std.testing.expectEqual(@as(u32, 6), exp.spans[0].len);

    // Verify 3D M-RoPE coordinates match HF get_rope_index exactly:
    // prefix [0,1,2] -> image base=3, h in [3..4], w in [3..5], max=5 -> tail [6, 7]
    // mrope_delta = (7 + 1) - 11 = -3
    const plan = try mrope.buildMropePlan(alloc, exp.tokens.len, exp.spans, cfg);
    defer mrope.deinitMropePlan(alloc, plan);
    try std.testing.expectEqual(@as(i32, 0), plan.pos_t[0]);
    try std.testing.expectEqual(@as(i32, 3), plan.pos_t[3]);
    try std.testing.expectEqual(@as(i32, 3), plan.pos_h[3]);
    try std.testing.expectEqual(@as(i32, 3), plan.pos_w[3]);
    try std.testing.expectEqual(@as(i32, 4), plan.pos_h[8]); // last vision token (ih=1, iw=2)
    try std.testing.expectEqual(@as(i32, 5), plan.pos_w[8]);
    try std.testing.expectEqual(@as(i32, 6), plan.pos_t[9]); // vision_end
    try std.testing.expectEqual(@as(i32, 7), plan.pos_t[10]); // token 99
    try std.testing.expectEqual(@as(i32, -3), plan.mrope_delta);

    // Verify exact [11, 11, 10] interleaved axis counts across 32 rotary pairs
    var counts = [3]u32{ 0, 0, 0 };
    for (0..32) |j| counts[mrope.interleavedAxisForPair(@intCast(j), cfg.mrope_section)] += 1;
    try std.testing.expectEqual([3]u32{ 11, 11, 10 }, counts);
}

test "VisionEmbedCache LRU hit/miss/eviction and SaltContext mm_hash anti-corruption" {
    const alloc = std.testing.allocator;
    const salt_sess = @import("../cache/salt/session.zig");

    // 1. VisionEmbedCache LRU bounded to 16 bytes (holds 2 entries of 4 u16 = 8 bytes each)
    var cache = mm_cache.initCache(alloc, 16);
    defer mm_cache.deinitCache(&cache);
    const mhash = mm_cache.modelIdHash("Qwen3.8-27B-FP8");
    const e1 = [_]u16{ 1, 2, 3, 4 };
    const e2 = [_]u16{ 5, 6, 7, 8 };
    const e3 = [_]u16{ 9, 10, 11, 12 };

    try std.testing.expect((try mm_cache.getCopy(&cache, alloc, .{ .model_hash = mhash, .mm_hash = 101 })) == null);
    try mm_cache.put(&cache, .{ .model_hash = mhash, .mm_hash = 101 }, &e1, 1, 4);
    try mm_cache.put(&cache, .{ .model_hash = mhash, .mm_hash = 202 }, &e2, 1, 4);
    // Touch 101 so 202 becomes LRU
    const hit1 = (try mm_cache.getCopy(&cache, alloc, .{ .model_hash = mhash, .mm_hash = 101 })).?;
    defer alloc.free(hit1);
    try std.testing.expectEqualSlices(u16, &e1, hit1);
    // Insert 303 -> must evict 202 and preserve 101
    try mm_cache.put(&cache, .{ .model_hash = mhash, .mm_hash = 303 }, &e3, 1, 4);
    try std.testing.expect((try mm_cache.getCopy(&cache, alloc, .{ .model_hash = mhash, .mm_hash = 202 })) == null);
    const hit1b = (try mm_cache.getCopy(&cache, alloc, .{ .model_hash = mhash, .mm_hash = 101 })).?;
    defer alloc.free(hit1b);
    try std.testing.expectEqual(@as(u64, 1), mm_cache.getStats(&cache).evictions);

    // 2. SaltContext visionSpansMatchPrefix: same 4K image hits, different 4K image of same size rejects!
    const sp_img_a = [_]salt_sess.CachedVisionSpan{.{ .start_pos = 10, .len = 8160, .mm_hash = 0xaaaa_1111 }};
    const sp_img_b = [_]salt_sess.CachedVisionSpan{.{ .start_pos = 10, .len = 8160, .mm_hash = 0xbbbb_2222 }};
    const sp_img_a_plus_new = [_]salt_sess.CachedVisionSpan{
        .{ .start_pos = 10, .len = 8160, .mm_hash = 0xaaaa_1111 },
        .{ .start_pos = 8250, .len = 2040, .mm_hash = 0xcccc_3333 },
    };
    try std.testing.expect(salt_sess.visionSpansMatchPrefix(&sp_img_a, &sp_img_a, 8200));
    try std.testing.expect(salt_sess.visionSpansMatchPrefix(&sp_img_a, &sp_img_a_plus_new, 8200));
    try std.testing.expect(!salt_sess.visionSpansMatchPrefix(&sp_img_a, &sp_img_b, 8200));
    // Partial cut across middle of image span must also reject
    try std.testing.expect(!salt_sess.visionSpansMatchPrefix(&sp_img_a, &sp_img_a, 4000));
}
