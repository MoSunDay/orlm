const std = @import("std");
const types = @import("types.zig");

pub fn computeStageRanges(block_count: usize, n_stages: usize, has_mtp: bool, is_qwen4: bool) [types.MAX_GPUS]types.StageRange {
    var ranges: [types.MAX_GPUS]types.StageRange = [_]types.StageRange{.{ .start = 0, .end = 0 }} ** types.MAX_GPUS;
    if (n_stages <= 1) {
        ranges[0] = .{ .start = 0, .end = block_count };
        return ranges;
    }
    // Account for MTP layer (~1 layer VRAM) + lm_head (~0.6-1 layer VRAM) on the last stage!
    const extra_last: usize = (if (has_mtp) @as(usize, 1) else 0) + (if (is_qwen4) @as(usize, 1) else 0);
    const total_units = block_count + extra_last;
    var cur: usize = 0;
    for (0..n_stages) |s| {
        const rem_stages = n_stages - s;
        const rem_units = total_units - cur;
        var take = (rem_units + rem_stages - 1) / rem_stages;
        if (s == n_stages - 1) {
            take = block_count - cur;
        } else {
            const max_here = block_count - cur - (rem_stages - 1);
            if (take > max_here) take = max_here;
        }
        ranges[s] = .{ .start = cur, .end = cur + take };
        cur += take;
    }
    return ranges;
}

pub fn tensorOwnerStage(
    name: []const u8,
    ranges: []const types.StageRange,
    has_mtp: bool,
) ?usize {
    if (std.mem.eql(u8, name, "model.language_model.embed_tokens.weight")) return null;
    if (std.mem.indexOf(u8, name, ".ngram_embedding.") != null) return null;
    if (std.mem.indexOf(u8, name, ".ple_embedding.") != null) return null;
    if (std.mem.startsWith(u8, name, "mtp.")) {
        return if (has_mtp) ranges.len - 1 else null;
    }
    if (std.mem.startsWith(u8, name, "model.language_model.layers.")) {
        const rest = name["model.language_model.layers.".len..];
        if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
            const il = std.fmt.parseInt(usize, rest[0..dot], 10) catch return 0;
            for (ranges, 0..) |r, s| {
                if (il >= r.start and il < r.end) return s;
            }
        }
    }
    return ranges.len - 1; // lm_head, norm, hyper_connection_mixer -> last stage
}
