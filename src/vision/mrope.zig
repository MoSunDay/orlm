const std = @import("std");
const config = @import("config.zig");
const openai_mm = @import("openai_mm.zig");

pub const MropePlan = struct {
    pos_t: []i32,
    pos_h: []i32,
    pos_w: []i32,
    mrope_delta: i32,
};

pub fn deinitMropePlan(allocator: std.mem.Allocator, plan: MropePlan) void {
    allocator.free(plan.pos_t);
    allocator.free(plan.pos_h);
    allocator.free(plan.pos_w);
}

/// Exact 1:1 implementation of HuggingFace `Qwen3VLModel.get_rope_index`:
/// - Text tokens receive scalar `(p, p, p)` continuing from `prev_max_pos + 1`.
/// - Vision span `k` (`llm_t=1`, `llm_h = grid_h / merge`, `llm_w = grid_w / merge`)
///   receives `pos_t = base`, `pos_h = base + ih`, `pos_w = base + iw`.
/// - Trailing decode tokens use scalar `eff_pos = seq_pos + mrope_delta` where
///   `mrope_delta = max_pos + 1 - total_len` (0 for pure text -> zero decode regression!).
pub fn buildMropePlan(
    allocator: std.mem.Allocator,
    total_len: usize,
    spans: []const openai_mm.VisionSpan,
    cfg: config.VisionConfig,
) !MropePlan {
    const pos_t = try allocator.alloc(i32, total_len);
    errdefer allocator.free(pos_t);
    const pos_h = try allocator.alloc(i32, total_len);
    errdefer allocator.free(pos_h);
    const pos_w = try allocator.alloc(i32, total_len);
    errdefer allocator.free(pos_w);

    if (spans.len == 0) {
        for (0..total_len) |i| {
            const p: i32 = @intCast(i);
            pos_t[i] = p;
            pos_h[i] = p;
            pos_w[i] = p;
        }
        return .{ .pos_t = pos_t, .pos_h = pos_h, .pos_w = pos_w, .mrope_delta = 0 };
    }

    const ms = cfg.spatial_merge_size;
    var cur_tok: usize = 0;
    var next_pos: i32 = 0;
    var max_pos: i32 = -1;

    for (spans) |sp| {
        const start: usize = sp.start_pos;
        if (start < cur_tok or start + sp.len > total_len) return error.InvalidVisionSpanBounds;

        // Text segment before this image span
        const text_len = start - cur_tok;
        for (0..text_len) |k| {
            const p = next_pos + @as(i32, @intCast(k));
            pos_t[cur_tok + k] = p;
            pos_h[cur_tok + k] = p;
            pos_w[cur_tok + k] = p;
            if (p > max_pos) max_pos = p;
        }
        const base = next_pos + @as(i32, @intCast(text_len));

        // 3D coordinates for merged visual tokens
        const llm_t: u32 = @max(1, sp.grid_t);
        const llm_h: u32 = sp.grid_h / ms;
        const llm_w: u32 = sp.grid_w / ms;
        if (llm_t * llm_h * llm_w != sp.len) return error.VisionSpanGridMismatch;

        var idx: usize = start;
        for (0..llm_t) |it| {
            for (0..llm_h) |ih| {
                for (0..llm_w) |iw| {
                    const pt = base + @as(i32, @intCast(it));
                    const ph = base + @as(i32, @intCast(ih));
                    const pw = base + @as(i32, @intCast(iw));
                    pos_t[idx] = pt;
                    pos_h[idx] = ph;
                    pos_w[idx] = pw;
                    const local_max = @max(pt, @max(ph, pw));
                    if (local_max > max_pos) max_pos = local_max;
                    idx += 1;
                }
            }
        }
        cur_tok = start + sp.len;
        next_pos = max_pos + 1;
    }

    // Trailing text after the final image span
    const tail_len = total_len - cur_tok;
    for (0..tail_len) |k| {
        const p = next_pos + @as(i32, @intCast(k));
        pos_t[cur_tok + k] = p;
        pos_h[cur_tok + k] = p;
        pos_w[cur_tok + k] = p;
        if (p > max_pos) max_pos = p;
    }

    const delta: i32 = (max_pos + 1) - @as(i32, @intCast(total_len));
    return .{
        .pos_t = pos_t,
        .pos_h = pos_h,
        .pos_w = pos_w,
        .mrope_delta = delta,
    };
}

/// Select the interleaved M-RoPE axis (0=T, 1=H, 2=W) for rotary pair index `j in 0..half_rot`
/// matching HF `Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope` (`mrope_section = [11, 11, 10]`).
pub fn interleavedAxisForPair(j: u32, section: [3]u32) u8 {
    if (j % 3 == 1 and j < section[1] * 3) return 1; // H
    if (j % 3 == 2 and j < section[2] * 3) return 2; // W
    return 0; // T
}

/// Pure CPU reference implementation of interleaved 3D M-RoPE on one head vector `[head_dim]`.
pub fn applyInterleavedMropeCpu(
    vec: []f32,
    pt: i32,
    ph: i32,
    pw: i32,
    n_rot: u32,
    section: [3]u32,
    freq_base: f32,
) void {
    const half_rot = n_rot / 2;
    for (0..half_rot) |j_usize| {
        const j: u32 = @intCast(j_usize);
        const axis = interleavedAxisForPair(j, section);
        const pos: i32 = switch (axis) {
            1 => ph,
            2 => pw,
            else => pt,
        };
        const exponent = -2.0 * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(n_rot));
        const freq = std.math.pow(f64, @as(f64, freq_base), exponent);
        const theta = @as(f64, @floatFromInt(pos)) * freq;
        const c: f32 = @floatCast(@cos(theta));
        const s: f32 = @floatCast(@sin(theta));
        const x0 = vec[j_usize];
        const x1 = vec[j_usize + half_rot];
        vec[j_usize] = x0 * c - x1 * s;
        vec[j_usize + half_rot] = x0 * s + x1 * c;
    }
}
