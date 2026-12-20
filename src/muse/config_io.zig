const std = @import("std");
const types = @import("types.zig");

pub const StEntry = struct {
    shard_idx: usize,
    data_start: usize,
    data_end: usize,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    n_dims: usize = 0,
};

pub const MmapShard = struct {
    fd: std.posix.fd_t,
    mapped: []align(std.heap.page_size_min) const u8,
};

pub const RawShardSet = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    shards: std.ArrayList(MmapShard),
    tensors: std.StringHashMap(StEntry),
};

pub fn closeShardSet(ss: *RawShardSet) void {
    ss.tensors.deinit();
    for (ss.shards.items) |sh| {
        std.posix.munmap(sh.mapped);
        std.posix.close(sh.fd);
    }
    ss.shards.deinit();
    ss.arena.deinit();
}

pub fn addSafetensorsFile(ss: *RawShardSet, path: []const u8) !void {
    const fd = try std.posix.open(path, .{ .ACCMODE = .RDONLY }, 0);
    errdefer std.posix.close(fd);
    const stat = try std.posix.fstat(fd);
    const size: usize = @intCast(stat.size);
    const mapped = try std.posix.mmap(null, size, std.posix.PROT.READ, .{ .TYPE = .SHARED }, fd, 0);
    errdefer std.posix.munmap(mapped);

    const shard_idx = ss.shards.items.len;
    try ss.shards.append(.{ .fd = fd, .mapped = mapped });

    if (size < 8) return error.InvalidSafetensors;
    const hdr_len: usize = @intCast(std.mem.readInt(u64, mapped[0..8], .little));
    if (8 + hdr_len > size) return error.InvalidSafetensors;
    const data_base = 8 + hdr_len;

    const parsed = try std.json.parseFromSlice(std.json.Value, ss.allocator, mapped[8..data_base], .{});
    defer parsed.deinit();

    const aa = ss.arena.allocator();
    var it = parsed.value.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        const obj = e.value_ptr.*.object;
        const offs = obj.get("data_offsets").?.array.items;
        const beg: usize = @intCast(offs[0].integer);
        const end: usize = @intCast(offs[1].integer);
        var entry = StEntry{
            .shard_idx = shard_idx,
            .data_start = data_base + beg,
            .data_end = data_base + end,
        };
        if (obj.get("shape")) |sv| {
            entry.n_dims = @min(sv.array.items.len, 4);
            for (0..entry.n_dims) |d| entry.shape[d] = @intCast(sv.array.items[d].integer);
        }
        try ss.tensors.put(try aa.dupe(u8, e.key_ptr.*), entry);
    }
}

pub fn tensorBytes(ss: *const RawShardSet, name: []const u8) ![]const u8 {
    const e = ss.tensors.get(name) orelse {
        std.debug.print("[MUSE] Missing tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
    return ss.shards.items[e.shard_idx].mapped[e.data_start..e.data_end];
}

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub fn computeTotalBytes(ss: *const RawShardSet) usize {
    var total: usize = 0;
    var it = ss.tensors.iterator();
    while (it.next()) |e| total += align256(e.value_ptr.*.data_end - e.value_ptr.*.data_start);
    return total + 4096;
}

fn jsonUsize(obj: std.json.ObjectMap, k: []const u8, def: usize) usize {
    if (obj.get(k)) |v| {
        if (v == .integer) return @intCast(v.integer);
    }
    return def;
}

fn jsonF32(obj: std.json.ObjectMap, k: []const u8, def: f32) f32 {
    if (obj.get(k)) |v| {
        return switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => def,
        };
    }
    return def;
}

pub fn isMuseModelDir(allocator: std.mem.Allocator, dir_path: []const u8) bool {
    const cfg_p = std.fs.path.join(allocator, &.{ dir_path, "config.json" }) catch return false;
    defer allocator.free(cfg_p);
    const raw = std.fs.cwd().readFileAlloc(allocator, cfg_p, 1024 * 1024) catch return false;
    defer allocator.free(raw);
    return std.mem.indexOf(u8, raw, "\"muse_glimmer\"") != null;
}

pub fn loadMuseConfig(allocator: std.mem.Allocator, dir_path: []const u8) !types.MuseConfig {
    const cfg_p = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
    defer allocator.free(cfg_p);
    const raw = try std.fs.cwd().readFileAlloc(allocator, cfg_p, 4 * 1024 * 1024);
    defer allocator.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const tc = if (root.get("text_config")) |v| v.object else root;
    var cfg = types.MuseConfig{
        .num_layers = jsonUsize(tc, "num_hidden_layers", 52),
        .hidden_size = jsonUsize(tc, "hidden_size", 6656),
        .intermediate_size = jsonUsize(tc, "intermediate_size", 19968),
        .num_heads = jsonUsize(tc, "num_attention_heads", 32),
        .num_kv_heads = jsonUsize(tc, "num_key_value_heads", 2),
        .head_dim = jsonUsize(tc, "head_dim", 128),
        .vocab_size = jsonUsize(tc, "vocab_size", 202048),
        .sliding_window = jsonUsize(tc, "sliding_window", 2048),
        .rms_norm_eps = jsonF32(tc, "rms_norm_eps", 1e-5),
        .post_norm_eps = jsonF32(tc, "post_norm_eps", 1e-8),
        .qk_scale_factor = jsonF32(tc, "qk_scale_factor", 3.87),
        .output_multiplier = jsonF32(tc, "output_multiplier", 0.19611613513818404),
        .final_logit_softcapping = jsonF32(tc, "final_logit_softcapping", 20.0),
    };
    if (tc.get("rope_parameters")) |rp| {
        if (rp == .object) cfg.rope_theta = jsonF32(rp.object, "rope_theta", 500000.0);
    }
    if (tc.get("layer_types")) |lt| {
        if (lt == .array) {
            for (lt.array.items, 0..) |item, i| {
                if (i >= types.MAX_MUSE_LAYERS) break;
                cfg.layer_is_swa[i] = std.mem.eql(u8, item.string, "sliding_attention");
            }
        }
    }
    if (tc.get("layer_rope_theta")) |lr| {
        if (lr == .array) {
            for (lr.array.items, 0..) |item, i| {
                if (i >= types.MAX_MUSE_LAYERS) break;
                const val: f64 = switch (item) {
                    .float => |f| f,
                    .integer => |n| @floatFromInt(n),
                    else => 0.0,
                };
                cfg.layer_has_rope[i] = val > 0.0;
            }
        }
    }
    return cfg;
}

pub fn loadDFlashConfig(allocator: std.mem.Allocator, dir_path: []const u8) !types.DFlashConfig {
    const p = try std.fs.path.join(allocator, &.{ dir_path, "dflash_config.json" });
    defer allocator.free(p);
    const raw = std.fs.cwd().readFileAlloc(allocator, p, 1024 * 1024) catch return types.DFlashConfig{ .present = false };
    defer allocator.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    var cfg = types.DFlashConfig{
        .present = true,
        .num_layers = jsonUsize(root, "num_hidden_layers", 5),
        .hidden_size = jsonUsize(root, "hidden_size", 6656),
        .intermediate_size = jsonUsize(root, "intermediate_size", 19968),
        .num_heads = jsonUsize(root, "num_attention_heads", 32),
        .num_kv_heads = jsonUsize(root, "num_key_value_heads", 8),
        .head_dim = jsonUsize(root, "head_dim", 128),
        .vocab_size = jsonUsize(root, "vocab_size", 202048),
        .sliding_window = jsonUsize(root, "sliding_window", 2048),
        .rms_norm_eps = jsonF32(root, "rms_norm_eps", 1e-5),
    };
    if (root.get("rope_parameters")) |rp| {
        if (rp == .object) cfg.rope_theta = jsonF32(rp.object, "rope_theta", 500000.0);
    }
    if (root.get("dflash_config")) |dc_val| {
        const dc = dc_val.object;
        cfg.block_size = jsonUsize(dc, "block_size", 16);
        if (dc.get("mask_token_id")) |v| {
            if (v == .integer) cfg.mask_token_id = @intCast(v.integer);
        }
        cfg.conv_kernel_size = jsonUsize(dc, "conv_kernel_size", 2);
        cfg.conv_group_size = jsonUsize(dc, "conv_group_size", 16);
        cfg.selector_rank = jsonUsize(dc, "selector_rank", 256);
        cfg.selector_top_k = jsonUsize(dc, "selector_top_k", 16);
        if (dc.get("target_layer_ids")) |tl| {
            cfg.num_target_layers = @min(tl.array.items.len, types.MAX_DFLASH_TAPS);
            for (0..cfg.num_target_layers) |i| {
                cfg.target_layer_ids[i] = @intCast(tl.array.items[i].integer);
            }
        }
    }
    return cfg;
}
