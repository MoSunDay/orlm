const std = @import("std");

pub const VisionCacheKey = struct {
    model_hash: u64,
    mm_hash: u64,
};

pub const VisionCacheEntry = struct {
    embeds_f16: []u16,
    num_tokens: u32,
    out_dim: u32,
    grid_t: u32 = 1,
    grid_h: u32 = 0,
    grid_w: u32 = 0,
    last_tick: u64,
    bytes: usize,
};

pub const CachedVisionResult = struct {
    embeds_f16: []u16,
    num_tokens: u32,
    out_dim: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
};

pub const VisionCacheStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    used_bytes: usize = 0,
    capacity_bytes: usize = 0,
    entries: usize = 0,
};

/// Thread-safe Host-RAM LRU cache storing FP16 Vision Merger outputs keyed by
/// `(model_hash, mm_hash)`. Skips redundant 27-layer ViT passes across sessions
/// and after KV resets while staying bounded by `capacity_bytes`.
pub const VisionEmbedCache = struct {
    allocator: std.mem.Allocator,
    mu: std.Thread.Mutex = .{},
    entries: std.AutoHashMap(VisionCacheKey, VisionCacheEntry),
    capacity_bytes: usize,
    used_bytes: usize = 0,
    tick: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
};

pub fn initCache(allocator: std.mem.Allocator, capacity_bytes: usize) VisionEmbedCache {
    return .{
        .allocator = allocator,
        .entries = std.AutoHashMap(VisionCacheKey, VisionCacheEntry).init(allocator),
        .capacity_bytes = capacity_bytes,
    };
}

pub fn deinitCache(cache: *VisionEmbedCache) void {
    var it = cache.entries.valueIterator();
    while (it.next()) |e| {
        cache.allocator.free(e.embeds_f16);
    }
    cache.entries.deinit();
    cache.used_bytes = 0;
}

pub fn modelIdHash(model_id: []const u8) u64 {
    return std.hash.Wyhash.hash(0x564953494F4E, model_id);
}

/// Look up cached FP16 vision embeddings; returns a caller-owned copy so the
/// caller never holds the cache lock during GPU upload or prefill.
pub fn getCopy(
    cache: *VisionEmbedCache,
    allocator: std.mem.Allocator,
    key: VisionCacheKey,
) !?[]u16 {
    if (try getCopyFull(cache, allocator, key)) |res| {
        return res.embeds_f16;
    }
    return null;
}

pub fn getCopyFull(
    cache: *VisionEmbedCache,
    allocator: std.mem.Allocator,
    key: VisionCacheKey,
) !?CachedVisionResult {
    if (cache.capacity_bytes == 0) return null;
    cache.mu.lock();
    defer cache.mu.unlock();
    if (cache.entries.getPtr(key)) |e| {
        cache.tick += 1;
        e.last_tick = cache.tick;
        cache.hits += 1;
        return .{
            .embeds_f16 = try allocator.dupe(u16, e.embeds_f16),
            .num_tokens = e.num_tokens,
            .out_dim = e.out_dim,
            .grid_t = e.grid_t,
            .grid_h = e.grid_h,
            .grid_w = e.grid_w,
        };
    }
    cache.misses += 1;
    return null;
}

/// Insert a copy of FP16 vision embeddings `[num_tokens * out_dim]` into the LRU cache,
/// evicting oldest entries until within `capacity_bytes`.
pub fn put(
    cache: *VisionEmbedCache,
    key: VisionCacheKey,
    embeds_f16: []const u16,
    num_tokens: u32,
    out_dim: u32,
) !void {
    return putWithGrid(cache, key, embeds_f16, num_tokens, out_dim, 1, 0, 0);
}

pub fn putWithGrid(
    cache: *VisionEmbedCache,
    key: VisionCacheKey,
    embeds_f16: []const u16,
    num_tokens: u32,
    out_dim: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
) !void {
    const bytes = embeds_f16.len * @sizeOf(u16);
    if (cache.capacity_bytes == 0 or bytes == 0 or bytes > cache.capacity_bytes) return;

    cache.mu.lock();
    defer cache.mu.unlock();

    if (cache.entries.getPtr(key)) |existing| {
        cache.tick += 1;
        existing.last_tick = cache.tick;
        return;
    }

    while (cache.used_bytes + bytes > cache.capacity_bytes) {
        if (!evictOldestLocked(cache)) break;
    }
    if (cache.used_bytes + bytes > cache.capacity_bytes) return;

    const copy = try cache.allocator.dupe(u16, embeds_f16);
    errdefer cache.allocator.free(copy);
    cache.tick += 1;
    try cache.entries.put(key, .{
        .embeds_f16 = copy,
        .num_tokens = num_tokens,
        .out_dim = out_dim,
        .grid_t = grid_t,
        .grid_h = grid_h,
        .grid_w = grid_w,
        .last_tick = cache.tick,
        .bytes = bytes,
    });
    cache.used_bytes += bytes;
}

fn evictOldestLocked(cache: *VisionEmbedCache) bool {
    var oldest_key: ?VisionCacheKey = null;
    var oldest_tick: u64 = std.math.maxInt(u64);
    var it = cache.entries.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.last_tick < oldest_tick) {
            oldest_tick = kv.value_ptr.last_tick;
            oldest_key = kv.key_ptr.*;
        }
    }
    const victim_k = oldest_key orelse return false;
    if (cache.entries.fetchRemove(victim_k)) |removed| {
        cache.used_bytes -|= removed.value.bytes;
        cache.allocator.free(removed.value.embeds_f16);
        cache.evictions += 1;
        return true;
    }
    return false;
}

pub fn getStats(cache: *VisionEmbedCache) VisionCacheStats {
    cache.mu.lock();
    defer cache.mu.unlock();
    return .{
        .hits = cache.hits,
        .misses = cache.misses,
        .evictions = cache.evictions,
        .used_bytes = cache.used_bytes,
        .capacity_bytes = cache.capacity_bytes,
        .entries = cache.entries.count(),
    };
}
