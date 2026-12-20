const std = @import("std");

pub fn nextRandF32(rng: *u64) f32 {
    var x = rng.*;
    if (x == 0) x = 0x9E3779B97F4A7C15;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng.* = x;
    const v = (x *% 0x2545F4914F6CDD1D) >> 40;
    return @as(f32, @floatFromInt(v)) / 16777216.0;
}

const TokProb = struct {
    id: i32,
    val: f32,
};

fn descByVal(_: void, a: TokProb, b: TokProb) bool {
    return a.val > b.val;
}

/// Computes normalized top-k/top-p target probabilities into `probs_out` (size V)
/// and returns a sampled token ID.
pub fn computeTargetProbsAndSample(
    logits: []const f32,
    probs_out: []f32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: *u64,
) i32 {
    const V = logits.len;
    const eff_k: usize = if (top_k > 0 and top_k < V) @min(top_k, 256) else 256;

    var top_buf: [256]TokProb = undefined;
    var cnt: usize = 0;
    var min_idx: usize = 0;
    var min_val: f32 = -std.math.inf(f32);

    for (logits, 0..) |v, idx| {
        if (cnt < eff_k) {
            top_buf[cnt] = .{ .id = @intCast(idx), .val = v };
            if (cnt == 0 or v < min_val) {
                min_val = v;
                min_idx = cnt;
            }
            cnt += 1;
        } else if (v > min_val) {
            top_buf[min_idx] = .{ .id = @intCast(idx), .val = v };
            min_val = top_buf[0].val;
            min_idx = 0;
            for (1..cnt) |j| {
                if (top_buf[j].val < min_val) {
                    min_val = top_buf[j].val;
                    min_idx = j;
                }
            }
        }
    }

    std.mem.sort(TokProb, top_buf[0..cnt], {}, descByVal);

    const max_v = top_buf[0].val;
    const inv_t = 1.0 / @max(temperature, 1e-5);
    var sum_e: f32 = 0.0;
    for (0..cnt) |j| {
        top_buf[j].val = @exp((top_buf[j].val - max_v) * inv_t);
        sum_e += top_buf[j].val;
    }
    const inv_sum = if (sum_e > 0.0) (1.0 / sum_e) else 1.0;
    for (0..cnt) |j| top_buf[j].val *= inv_sum;

    var keep: usize = cnt;
    if (top_p > 0.0 and top_p < 1.0) {
        var cum: f32 = 0.0;
        keep = 0;
        for (0..cnt) |j| {
            cum += top_buf[j].val;
            keep = j + 1;
            if (cum >= top_p) break;
        }
    }

    var renorm: f32 = 0.0;
    for (0..keep) |j| renorm += top_buf[j].val;
    const inv_r = if (renorm > 0.0) (1.0 / renorm) else 1.0;

    @memset(probs_out, 0.0);
    var u = nextRandF32(rng);
    var picked: i32 = top_buf[0].id;
    var cdf: f32 = 0.0;
    for (0..keep) |j| {
        const p = top_buf[j].val * inv_r;
        probs_out[@intCast(top_buf[j].id)] = p;
        cdf += p;
        if (u < cdf) {
            picked = top_buf[j].id;
            u = 2.0;
        }
    }
    return picked;
}

/// Exact lossless residual sampling from norm(max(0, p_target - q_draft)) on rejection.
pub fn sampleResidual(
    p_target: []const f32,
    cand_ids: []const i32,
    q_probs: []const f32,
    rng: *u64,
) i32 {
    var res_sum: f32 = 0.0;
    for (p_target, 0..) |pv, idx| {
        if (pv <= 0.0) continue;
        var qv: f32 = 0.0;
        for (cand_ids, 0..) |cid, j| {
            if (cid == @as(i32, @intCast(idx))) {
                qv = q_probs[j];
                break;
            }
        }
        res_sum += @max(0.0, pv - qv);
    }
    if (res_sum <= 1e-9) {
        var best_i: i32 = 0;
        var best_p: f32 = -1.0;
        for (p_target, 0..) |pv, idx| {
            if (pv > best_p) {
                best_p = pv;
                best_i = @intCast(idx);
            }
        }
        return best_i;
    }
    var u = nextRandF32(rng) * res_sum;
    var last_pos: i32 = 0;
    for (p_target, 0..) |pv, idx| {
        if (pv <= 0.0) continue;
        var qv: f32 = 0.0;
        for (cand_ids, 0..) |cid, j| {
            if (cid == @as(i32, @intCast(idx))) {
                qv = q_probs[j];
                break;
            }
        }
        const diff = @max(0.0, pv - qv);
        if (diff > 0.0) {
            last_pos = @intCast(idx);
            u -= diff;
            if (u <= 0.0) return last_pos;
        }
    }
    return last_pos;
}
