const std = @import("std");

pub const MAGIC_FULL = "DRDKW002";
pub const MAGIC_PATCH = "DRDKWP02";
pub const ALIGNMENT_BYTES: usize = 256;
pub const MAX_ROUTER_COLLISION_COS: f64 = 0.75;

pub const ROLES = [_][]const u8{
    "router_key",
    "rule_u_gate",
    "rule_u_up",
    "rule_v_down",
    "fact_k_subj",
    "fact_k_rel",
    "fact_v_obj",
    "fact_mask",
};

pub const PackageKind = enum { full, delta_patch };

pub const TensorDtype = enum {
    f32,
    bf16,
    f16,
    u8,

    pub fn toStStr(self: TensorDtype) []const u8 {
        return switch (self) {
            .f32 => "F32",
            .bf16 => "BF16",
            .f16 => "F16",
            .u8 => "U8",
        };
    }

    pub fn toCudaId(self: TensorDtype) i32 {
        return switch (self) {
            .f32 => 0,
            .bf16 => 1,
            .f16 => 2,
            .u8 => 0,
        };
    }
};

pub const TensorSlice = struct {
    dtype: TensorDtype,
    n_dims: usize,
    shape: [4]usize,
    bytes: []const u8,
};

pub const ParsedShard = struct {
    shard_id: []u8,
    shard_sha256: [64]u8,
    tensor_sha256: [64]u8,
    num_facts: usize,
    tensors: [ROLES.len]TensorSlice,
};

pub const ShardMetaSummary = struct {
    shard_id: []const u8,
    shard_sha256: [64]u8,
    tensor_sha256: [64]u8,
    num_facts: usize,
};

pub const ParsedPackage = struct {
    allocator: std.mem.Allocator,
    kind: PackageKind,
    arch_version: []u8,
    compatible_core_sha256: [64]u8,
    hook_layers: []u32,
    d_model: u32,
    router_dim: u32,
    rank_rule: u32,
    fact_dim: u32,
    weight_dtype: []u8,
    kb_version: []u8,
    ontology_sha256: [64]u8,
    kb_sha256: [64]u8,
    base_kb_sha256: [64]u8,
    target_kb_sha256: [64]u8,
    router_collision_max_cos: f64,
    shards: []ParsedShard,
    tombstone_shard_ids: [][]u8,
    all_shard_ids: [][]u8,
};

pub fn deinitParsedPackage(pkg: *ParsedPackage) void {
    const a = pkg.allocator;
    a.free(pkg.arch_version);
    a.free(pkg.hook_layers);
    a.free(pkg.weight_dtype);
    a.free(pkg.kb_version);
    for (pkg.shards) |s| a.free(s.shard_id);
    a.free(pkg.shards);
    for (pkg.tombstone_shard_ids) |s| a.free(s);
    a.free(pkg.tombstone_shard_ids);
    for (pkg.all_shard_ids) |s| a.free(s);
    a.free(pkg.all_shard_ids);
    pkg.* = undefined;
}

pub fn sha256Hex(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn parseHex64(s: []const u8) ![64]u8 {
    if (s.len != 64) return error.InvalidHexDigest;
    var out: [64]u8 = undefined;
    @memcpy(&out, s);
    return out;
}

pub fn parseDtype(s: []const u8) !TensorDtype {
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "U8")) return .u8;
    return error.UnsupportedDtype;
}

fn lessMeta(_: void, a: ShardMetaSummary, b: ShardMetaSummary) bool {
    return std.mem.lessThan(u8, a.shard_id, b.shard_id);
}

pub fn computeShardTensorSha256(tensors: *const [ROLES.len]TensorSlice) ![64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [256]u8 = undefined;
    for (ROLES, 0..) |role, ri| {
        const t = tensors[ri];
        var fbs = std.io.fixedBufferStream(&buf);
        const w = fbs.writer();
        try w.print("{{\"dtype\":\"{s}\",\"role\":\"{s}\",\"shape\":[", .{ t.dtype.toStStr(), role });
        for (0..t.n_dims) |d| {
            if (d > 0) try w.writeByte(',');
            try w.print("{d}", .{t.shape[d]});
        }
        try w.writeAll("]}");
        h.update(fbs.getWritten());
        h.update(t.bytes);
    }
    var dig: [32]u8 = undefined;
    h.final(&dig);
    return std.fmt.bytesToHex(dig, .lower);
}

pub fn computeKbSha256(
    allocator: std.mem.Allocator,
    arch_version: []const u8,
    compatible_core_sha256: []const u8,
    hook_layers: []const u32,
    d_model: u32,
    router_dim: u32,
    rank_rule: u32,
    fact_dim: u32,
    weight_dtype: []const u8,
    entries_in: []const ShardMetaSummary,
) ![64]u8 {
    const sorted = try allocator.dupe(ShardMetaSummary, entries_in);
    defer allocator.free(sorted);
    std.mem.sort(ShardMetaSummary, sorted, {}, lessMeta);

    var out = std.ArrayList(u8).init(allocator);
    defer out.deinit();
    const w = out.writer();
    try w.print(
        "{{\"arch_version\":\"{s}\",\"compatible_core_sha256\":\"{s}\",\"d_model\":{d},\"fact_dim\":{d},\"hook_layers\":[",
        .{ arch_version, compatible_core_sha256, d_model, fact_dim },
    );
    for (hook_layers, 0..) |hl, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{hl});
    }
    try w.print("],\"rank_rule\":{d},\"router_dim\":{d},\"shards\":[", .{ rank_rule, router_dim });
    for (sorted, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        try w.print(
            "{{\"num_facts\":{d},\"shard_id\":\"{s}\",\"shard_sha256\":\"{s}\",\"tensor_sha256\":\"{s}\"}}",
            .{ s.num_facts, s.shard_id, s.shard_sha256[0..], s.tensor_sha256[0..] },
        );
    }
    try w.print("],\"weight_dtype\":\"{s}\"}}", .{weight_dtype});
    return sha256Hex(out.items);
}

pub fn validateRoleShape(
    ri: usize,
    t: TensorSlice,
    n_layers: usize,
    d_model: usize,
    router_dim: usize,
    rank_rule: usize,
    fact_dim: usize,
    num_facts: usize,
) !void {
    switch (ri) {
        0 => if (t.dtype != .f32 or t.n_dims != 1 or t.shape[0] != router_dim) return error.InvalidTensorShape,
        1, 2 => if (t.n_dims != 3 or t.shape[0] != n_layers or t.shape[1] != rank_rule or t.shape[2] != d_model) return error.InvalidTensorShape,
        3 => if (t.n_dims != 3 or t.shape[0] != n_layers or t.shape[1] != d_model or t.shape[2] != rank_rule) return error.InvalidTensorShape,
        4, 5 => if (t.n_dims != 2 or t.shape[0] != num_facts or t.shape[1] != fact_dim) return error.InvalidTensorShape,
        6 => if (t.n_dims != 2 or t.shape[0] != num_facts or t.shape[1] != d_model) return error.InvalidTensorShape,
        7 => if (t.dtype != .u8 or t.n_dims != 1 or t.shape[0] != num_facts or num_facts == 0) return error.InvalidTensorShape,
        else => return error.InvalidTensorShape,
    }
}
