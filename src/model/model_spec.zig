const std = @import("std");
const types = @import("types.zig");

pub const ModelSpec = struct {
    id: []const u8,
    path: []const u8,
    gpu_ids: [types.MAX_GPUS]i32 = .{ 0, 0, 0, 0 },
    gpu_count: usize = 0,
    mtp_draft_override: ?usize = null,
    enable_mtp_override: ?bool = null,
    fp8_dense_override: ?bool = null,
    fp8_lm_head_override: ?bool = null,
};

pub fn gpuIdsSlice(spec: *const ModelSpec) []const i32 {
    return spec.gpu_ids[0..spec.gpu_count];
}

pub fn gpuMask(gpu_ids: []const i32) u32 {
    var mask: u32 = 0;
    for (gpu_ids) |gid| {
        if (gid >= 0 and gid < 32) {
            mask |= (@as(u32, 1) << @intCast(gid));
        }
    }
    return mask;
}

pub fn deriveModelId(path: []const u8) []const u8 {
    const trimmed = std.mem.trimRight(u8, path, "/");
    const base = std.fs.path.basename(trimmed);
    if (std.mem.endsWith(u8, base, ".gguf") and base.len > 5) {
        return base[0 .. base.len - 5];
    }
    return if (base.len > 0) base else trimmed;
}

fn parseGpuListInto(raw: []const u8, dst: *[types.MAX_GPUS]i32) !usize {
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const t = std.mem.trim(u8, part, " \t");
        if (t.len == 0) continue;
        if (count >= types.MAX_GPUS) return error.InvalidGpuCount;
        dst[count] = try std.fmt.parseInt(i32, t, 10);
        count += 1;
    }
    if (count == 0) return error.InvalidGpuCount;
    return count;
}

fn applySpecOption(spec: *ModelSpec, kv_raw: []const u8) !void {
    const kv = std.mem.trim(u8, kv_raw, " \t");
    if (kv.len == 0) return;
    if (std.mem.eql(u8, kv, "no-mtp") or std.mem.eql(u8, kv, "no_mtp")) {
        spec.enable_mtp_override = false;
        return;
    }
    if (std.mem.eql(u8, kv, "bf16-lm-head") or std.mem.eql(u8, kv, "bf16_lm_head")) {
        spec.fp8_lm_head_override = false;
        return;
    }
    if (std.mem.eql(u8, kv, "fp8-dense") or std.mem.eql(u8, kv, "fp8_dense")) {
        spec.fp8_dense_override = true;
        return;
    }
    if (std.mem.eql(u8, kv, "bf16-dense") or std.mem.eql(u8, kv, "bf16_dense")) {
        spec.fp8_dense_override = false;
        return;
    }
    const eq = std.mem.indexOfScalar(u8, kv, '=') orelse return error.InvalidModelSpecOption;
    const k = std.mem.trim(u8, kv[0..eq], " \t");
    const v = std.mem.trim(u8, kv[eq + 1 ..], " \t");
    if (std.mem.eql(u8, k, "gpu") or std.mem.eql(u8, k, "gpus")) {
        spec.gpu_count = try parseGpuListInto(v, &spec.gpu_ids);
    } else if (std.mem.eql(u8, k, "mtp") or std.mem.eql(u8, k, "mtp_draft") or std.mem.eql(u8, k, "mtp-draft")) {
        const n = try std.fmt.parseInt(usize, v, 10);
        if (n == 0) {
            spec.enable_mtp_override = false;
        } else {
            spec.enable_mtp_override = true;
            spec.mtp_draft_override = n;
        }
    } else if (std.mem.eql(u8, k, "fp8_dense") or std.mem.eql(u8, k, "fp8-dense")) {
        spec.fp8_dense_override = std.mem.eql(u8, v, "true") or std.mem.eql(u8, v, "1");
    } else if (std.mem.eql(u8, k, "fp8_lm_head") or std.mem.eql(u8, k, "fp8-lm-head")) {
        spec.fp8_lm_head_override = std.mem.eql(u8, v, "true") or std.mem.eql(u8, v, "1");
    } else {
        return error.InvalidModelSpecOption;
    }
}

fn isOptionBoundary(rest: []const u8) bool {
    const prefixes = [_][]const u8{
        "gpu=",       "gpus=",       "mtp=",        "mtp_draft=",   "mtp-draft=",
        "no-mtp",     "no_mtp",      "fp8_dense",   "fp8-dense",    "bf16_dense",
        "bf16-dense", "fp8_lm_head", "fp8-lm-head", "bf16_lm_head", "bf16-lm-head",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, rest, p)) return true;
    }
    return false;
}

/// Parses `-m` specs:
///   `/opt/models/Qwen4-35B-A3B-FP8`
///   `qwen4=/opt/models/Qwen4-35B-A3B-FP8`
///   `/opt/models/Qwen4-35B-A3B-FP8@gpus=0,1;mtp=5`
///   `qwen38=/opt/models/Qwen3.8-27B-FP8@gpu=2,mtp=3`
pub fn parseModelSpec(raw: []const u8, default_gpus: []const i32) !ModelSpec {
    var main_part = raw;
    var opts_part: []const u8 = "";
    if (std.mem.lastIndexOfScalar(u8, raw, '@')) |at| {
        main_part = raw[0..at];
        opts_part = raw[at + 1 ..];
    }

    var alias_opt: ?[]const u8 = null;
    var path_part = main_part;
    if (std.mem.indexOfScalar(u8, main_part, '=')) |eq| {
        const lhs = main_part[0..eq];
        if (lhs.len > 0 and std.mem.indexOfScalar(u8, lhs, '/') == null) {
            alias_opt = lhs;
            path_part = main_part[eq + 1 ..];
        }
    }
    if (path_part.len == 0) return error.InvalidModelSpec;

    var spec = ModelSpec{
        .id = alias_opt orelse deriveModelId(path_part),
        .path = path_part,
    };
    if (default_gpus.len > 0) {
        const n = @min(default_gpus.len, types.MAX_GPUS);
        for (0..n) |i| spec.gpu_ids[i] = default_gpus[i];
        spec.gpu_count = n;
    } else {
        spec.gpu_ids[0] = 0;
        spec.gpu_count = 1;
    }

    // Split opts_part on ';', ':', or ',' when followed by a recognized option key
    var pos: usize = 0;
    while (pos < opts_part.len) {
        var end = pos;
        while (end < opts_part.len) : (end += 1) {
            const ch = opts_part[end];
            if (ch == ';' or ch == ':') break;
            if (ch == ',' and end + 1 < opts_part.len and isOptionBoundary(opts_part[end + 1 ..])) break;
        }
        try applySpecOption(&spec, opts_part[pos..end]);
        pos = if (end < opts_part.len) end + 1 else opts_part.len;
    }

    // GGUF currently executes on single GPU (stage 0)
    if (std.mem.endsWith(u8, spec.path, ".gguf") and spec.gpu_count > 1) {
        spec.gpu_count = 1;
    }

    return spec;
}

pub const GpuPartitionPlan = struct {
    gpu_mask: u32,
    model_indices: []usize,
};

pub const PartitionLayout = struct {
    partitions: []GpuPartitionPlan,
    model_to_part: []usize,
};

pub fn freePartitionLayout(allocator: std.mem.Allocator, layout: *PartitionLayout) void {
    for (layout.partitions) |p| allocator.free(p.model_indices);
    allocator.free(layout.partitions);
    allocator.free(layout.model_to_part);
}

/// Groups models into connected components by overlapping GPU bitmasks.
/// Disjoint GPU sets run in independent concurrent schedulers; overlapping GPUs share one swap scheduler.
pub fn computeGpuPartitions(allocator: std.mem.Allocator, masks: []const u32) !PartitionLayout {
    const n = masks.len;
    const model_to_part = try allocator.alloc(usize, n);
    errdefer allocator.free(model_to_part);
    @memset(model_to_part, std.math.maxInt(usize));

    var parts = std.ArrayList(GpuPartitionPlan).init(allocator);
    errdefer {
        for (parts.items) |p| allocator.free(p.model_indices);
        parts.deinit();
    }

    for (0..n) |i| {
        if (model_to_part[i] != std.math.maxInt(usize)) continue;
        const part_id = parts.items.len;
        var comp_mask: u32 = masks[i];
        var members = std.ArrayList(usize).init(allocator);
        errdefer members.deinit();

        try members.append(i);
        model_to_part[i] = part_id;

        var changed = true;
        while (changed) {
            changed = false;
            for (0..n) |j| {
                if (model_to_part[j] != std.math.maxInt(usize)) continue;
                if ((masks[j] & comp_mask) != 0) {
                    comp_mask |= masks[j];
                    model_to_part[j] = part_id;
                    try members.append(j);
                    changed = true;
                }
            }
        }
        try parts.append(.{
            .gpu_mask = comp_mask,
            .model_indices = try members.toOwnedSlice(),
        });
    }

    return .{
        .partitions = try parts.toOwnedSlice(),
        .model_to_part = model_to_part,
    };
}
