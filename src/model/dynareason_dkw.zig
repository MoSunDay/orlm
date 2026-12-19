const std = @import("std");
const hash = @import("dynareason_dkw_hash.zig");

pub const MAGIC_FULL = hash.MAGIC_FULL;
pub const MAGIC_PATCH = hash.MAGIC_PATCH;
pub const ALIGNMENT_BYTES = hash.ALIGNMENT_BYTES;
pub const MAX_ROUTER_COLLISION_COS = hash.MAX_ROUTER_COLLISION_COS;
pub const ROLES = hash.ROLES;
pub const PackageKind = hash.PackageKind;
pub const TensorDtype = hash.TensorDtype;
pub const TensorSlice = hash.TensorSlice;
pub const ParsedShard = hash.ParsedShard;
pub const ShardMetaSummary = hash.ShardMetaSummary;
pub const ParsedPackage = hash.ParsedPackage;
pub const deinitParsedPackage = hash.deinitParsedPackage;
pub const sha256Hex = hash.sha256Hex;
pub const computeShardTensorSha256 = hash.computeShardTensorSha256;
pub const computeKbSha256 = hash.computeKbSha256;

fn reqStr(obj: std.json.ObjectMap, k: []const u8) ![]const u8 {
    const v = obj.get(k) orelse return error.MissingHeaderField;
    return if (v == .string) v.string else error.InvalidHeaderField;
}

fn reqU64(obj: std.json.ObjectMap, k: []const u8) !u64 {
    const v = obj.get(k) orelse return error.MissingHeaderField;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else error.InvalidHeaderField;
}

fn reqF64(obj: std.json.ObjectMap, k: []const u8) !f64 {
    const v = obj.get(k) orelse return error.MissingHeaderField;
    return switch (v) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => error.InvalidHeaderField,
    };
}

fn lessStrSlice(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn dupeStringArray(allocator: std.mem.Allocator, arr: std.json.Array) ![][]u8 {
    var out = try allocator.alloc([]u8, arr.items.len);
    var n: usize = 0;
    errdefer {
        for (0..n) |k| allocator.free(out[k]);
        allocator.free(out);
    }
    for (arr.items, 0..) |v, i| {
        if (v != .string) return error.InvalidHeaderField;
        out[i] = try allocator.dupe(u8, v.string);
        n = i + 1;
    }
    return out;
}

/// Steps 1-6 of the mandatory fail-closed `.dkw v2` / `.dkwp v2` validator.
/// Returned `ParsedPackage` borrows raw tensor slices directly from `raw_bytes`.
pub fn parseAndValidatePackage(
    allocator: std.mem.Allocator,
    raw_bytes: []const u8,
    expected_arch: ?[]const u8,
    expected_core_sha: ?[]const u8,
    expected_base_kb_sha: ?[]const u8,
) !ParsedPackage {
    // Step 1: Magic & 256-byte outer framing
    if (raw_bytes.len < 12) return error.TruncatedPackage;
    const magic = raw_bytes[0..8];
    const kind: PackageKind = if (std.mem.eql(u8, magic, MAGIC_FULL))
        .full
    else if (std.mem.eql(u8, magic, MAGIC_PATCH))
        .delta_patch
    else
        return error.InvalidMagic;
    const hdr_len: usize = std.mem.readInt(u32, raw_bytes[8..12], .little);
    const payload_start = 12 + hdr_len;
    if (payload_start > raw_bytes.len or (payload_start % ALIGNMENT_BYTES) != 0) return error.UnalignedHeader;

    // Step 2: Schema, arch & FM-1 router collision gate
    const hdr_parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw_bytes[12..payload_start], .{});
    defer hdr_parsed.deinit();
    if (hdr_parsed.value != .object) return error.InvalidHeaderField;
    const h = hdr_parsed.value.object;

    const fmt_ver = try reqStr(h, "format_version");
    const kind_s = try reqStr(h, "kind");
    if (kind == .full and (!std.mem.eql(u8, fmt_ver, "dkw-v2") or !std.mem.eql(u8, kind_s, "full"))) return error.KindMismatch;
    if (kind == .delta_patch and (!std.mem.eql(u8, fmt_ver, "dkwp-v2") or !std.mem.eql(u8, kind_s, "delta_patch"))) return error.KindMismatch;
    if (try reqU64(h, "alignment_bytes") != ALIGNMENT_BYTES) return error.InvalidAlignment;

    const arch_s = try reqStr(h, "arch_version");
    if (expected_arch) |ea| if (ea.len > 0 and !std.mem.eql(u8, arch_s, ea)) return error.ArchMismatch;
    const coll = try reqF64(h, "router_collision_max_cos");
    if (coll >= MAX_ROUTER_COLLISION_COS) return error.RouterCollisionGateFailed;

    const core_sha = try hash.parseHex64(try reqStr(h, "compatible_core_sha256"));
    // Step 4: Core pinning
    if (expected_core_sha) |ec| if (ec.len > 0 and !std.mem.eql(u8, core_sha[0..], ec)) return error.CoreShaMismatch;

    var kb_sha: [64]u8 = .{'0'} ** 64;
    var base_sha: [64]u8 = .{'0'} ** 64;
    var target_sha: [64]u8 = .{'0'} ** 64;
    if (kind == .full) {
        kb_sha = try hash.parseHex64(try reqStr(h, "kb_sha256"));
        target_sha = kb_sha;
    } else {
        base_sha = try hash.parseHex64(try reqStr(h, "base_kb_sha256"));
        target_sha = try hash.parseHex64(try reqStr(h, "target_kb_sha256"));
        kb_sha = target_sha;
        // Step 5: Base chain verification
        if (expected_base_kb_sha) |eb| {
            if (!std.mem.eql(u8, base_sha[0..], eb)) return error.BaseKbShaMismatch;
        }
    }

    // Step 3: Payload SHA-256 + 256-byte inner Safetensors alignment & tensor validation
    const payload = raw_bytes[payload_start..];
    if (payload.len != try reqU64(h, "payload_bytes")) return error.PayloadLengthMismatch;
    const psha = sha256Hex(payload);
    if (!std.mem.eql(u8, psha[0..], try reqStr(h, "payload_sha256"))) return error.PayloadShaMismatch;
    if (payload.len < 8) return error.TruncatedSafetensors;
    const st_hdr_len: usize = @intCast(std.mem.readInt(u64, payload[0..8], .little));
    const st_data_base = 8 + st_hdr_len;
    if (st_data_base > payload.len or (st_data_base % ALIGNMENT_BYTES) != 0) return error.UnalignedSafetensorsHeader;

    const st_parsed = try std.json.parseFromSlice(std.json.Value, allocator, payload[8..st_data_base], .{});
    defer st_parsed.deinit();
    if (st_parsed.value != .object) return error.InvalidSafetensorsHeader;

    var st_map = std.StringHashMap(TensorSlice).init(allocator);
    defer st_map.deinit();
    var st_it = st_parsed.value.object.iterator();
    while (st_it.next()) |ent| {
        const k = ent.key_ptr.*;
        if (std.mem.eql(u8, k, "__metadata__") or std.mem.startsWith(u8, k, "__align.")) continue;
        const tobj = ent.value_ptr.*.object;
        const offs = tobj.get("data_offsets").?.array;
        const d0: usize = @intCast(offs.items[0].integer);
        const d1: usize = @intCast(offs.items[1].integer);
        if ((d0 % ALIGNMENT_BYTES) != 0 or d1 < d0 or st_data_base + d1 > payload.len) return error.UnalignedTensorOffset;
        const sh_arr = tobj.get("shape").?.array;
        var sh: [4]usize = .{ 1, 1, 1, 1 };
        for (sh_arr.items, 0..) |sv, di| if (di < 4) {
            sh[di] = @intCast(sv.integer);
        };
        try st_map.put(k, .{
            .dtype = try hash.parseDtype(tobj.get("dtype").?.string),
            .n_dims = sh_arr.items.len,
            .shape = sh,
            .bytes = payload[st_data_base + d0 .. st_data_base + d1],
        });
    }

    const hl_arr = (h.get("hook_layers") orelse return error.MissingHeaderField).array;
    const hook_layers = try allocator.alloc(u32, hl_arr.items.len);
    errdefer allocator.free(hook_layers);
    for (hl_arr.items, 0..) |lv, i| hook_layers[i] = @intCast(lv.integer);

    const d_model: u32 = @intCast(try reqU64(h, "d_model"));
    const router_dim: u32 = @intCast(try reqU64(h, "router_dim"));
    const rank_rule: u32 = @intCast(try reqU64(h, "rank_rule"));
    const fact_dim: u32 = @intCast(try reqU64(h, "fact_dim"));

    const shards_arr = (h.get("shards") orelse return error.MissingHeaderField).array;
    var shards = try allocator.alloc(ParsedShard, shards_arr.items.len);
    var n_sh: usize = 0;
    errdefer {
        for (0..n_sh) |k| allocator.free(shards[k].shard_id);
        allocator.free(shards);
    }
    var name_buf: [256]u8 = undefined;
    for (shards_arr.items, 0..) |sv, si| {
        const so = sv.object;
        const sid = try reqStr(so, "shard_id");
        const nf: usize = @intCast(try reqU64(so, "num_facts"));
        const s_sha = try hash.parseHex64(try reqStr(so, "shard_sha256"));
        const decl_tsha = try hash.parseHex64(try reqStr(so, "tensor_sha256"));
        var t_arr: [ROLES.len]TensorSlice = undefined;
        for (ROLES, 0..) |role, ri| {
            const full_name = try std.fmt.bufPrint(&name_buf, "shard.{s}.{s}", .{ sid, role });
            const ts = st_map.get(full_name) orelse return error.MissingShardTensor;
            try hash.validateRoleShape(ri, ts, hook_layers.len, d_model, router_dim, rank_rule, fact_dim, nf);
            t_arr[ri] = ts;
        }
        const calc_tsha = try computeShardTensorSha256(&t_arr);
        if (!std.mem.eql(u8, calc_tsha[0..], decl_tsha[0..])) return error.TensorShaMismatch;
        shards[si] = .{
            .shard_id = try allocator.dupe(u8, sid),
            .shard_sha256 = s_sha,
            .tensor_sha256 = calc_tsha,
            .num_facts = nf,
            .tensors = t_arr,
        };
        n_sh = si + 1;
    }

    const tombs = try dupeStringArray(allocator, (h.get("tombstone_shard_ids") orelse return error.MissingHeaderField).array);
    errdefer {
        for (tombs) |s| allocator.free(s);
        allocator.free(tombs);
    }
    const all_ids = try dupeStringArray(allocator, (h.get("all_shard_ids") orelse return error.MissingHeaderField).array);
    errdefer {
        for (all_ids) |s| allocator.free(s);
        allocator.free(all_ids);
    }

    var pkg = ParsedPackage{
        .allocator = allocator,
        .kind = kind,
        .arch_version = try allocator.dupe(u8, arch_s),
        .compatible_core_sha256 = core_sha,
        .hook_layers = hook_layers,
        .d_model = d_model,
        .router_dim = router_dim,
        .rank_rule = rank_rule,
        .fact_dim = fact_dim,
        .weight_dtype = try allocator.dupe(u8, try reqStr(h, "weight_dtype")),
        .kb_version = try allocator.dupe(u8, try reqStr(h, "kb_version")),
        .ontology_sha256 = try hash.parseHex64(try reqStr(h, "ontology_sha256")),
        .kb_sha256 = kb_sha,
        .base_kb_sha256 = base_sha,
        .target_kb_sha256 = target_sha,
        .router_collision_max_cos = coll,
        .shards = shards,
        .tombstone_shard_ids = tombs,
        .all_shard_ids = all_ids,
    };

    // Step 6 (Full package): verify kb_sha256 & sorted all_shard_ids immediately
    if (kind == .full) {
        errdefer deinitParsedPackage(&pkg);
        const metas = try allocator.alloc(ShardMetaSummary, shards.len);
        defer allocator.free(metas);
        const ids = try allocator.alloc([]const u8, shards.len);
        defer allocator.free(ids);
        for (shards, 0..) |s, i| {
            metas[i] = .{ .shard_id = s.shard_id, .shard_sha256 = s.shard_sha256, .tensor_sha256 = s.tensor_sha256, .num_facts = s.num_facts };
            ids[i] = s.shard_id;
        }
        std.mem.sort([]const u8, ids, {}, lessStrSlice);
        if (ids.len != all_ids.len) return error.ShardListMismatch;
        for (ids, 0..) |id, i| if (!std.mem.eql(u8, id, all_ids[i])) return error.ShardListMismatch;
        const calc_kb = try computeKbSha256(
            allocator,
            pkg.arch_version,
            pkg.compatible_core_sha256[0..],
            pkg.hook_layers,
            pkg.d_model,
            pkg.router_dim,
            pkg.rank_rule,
            pkg.fact_dim,
            pkg.weight_dtype,
            metas,
        );
        if (!std.mem.eql(u8, calc_kb[0..], pkg.kb_sha256[0..])) return error.TargetKbShaMismatch;
    }
    return pkg;
}
