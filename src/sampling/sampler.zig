const std = @import("std");

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_k: i32 = 20,
    top_p: f32 = 0.95,
    min_p: f32 = 0.0,
    max_tokens: usize = 256,
    seed: u64 = 42,
};

pub const Sampler = struct {
    rng: std.Random.DefaultPrng,
};

pub const DraftVerifyResult = struct {
    accepted: bool,
    token: i32,
};

const Candidate = struct {
    id: i32,
    val: f32,
};

const FilteredDist = struct {
    items: []Candidate,
    cut: usize,
    renorm: f32,
};

pub fn init(seed: u64) Sampler {
    return .{ .rng = std.Random.DefaultPrng.init(seed) };
}

pub fn argmax(logits: []const f32) i32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: usize = 0;
    for (logits, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn candidateDesc(_: void, a: Candidate, b: Candidate) bool {
    return a.val > b.val;
}

fn buildFilteredDist(allocator: std.mem.Allocator, logits: []const f32, params: SamplingParams) !FilteredDist {
    const n = logits.len;
    const k: usize = if (params.top_k > 0 and @as(usize, @intCast(params.top_k)) < n)
        @intCast(params.top_k)
    else
        @min(n, 64);

    var top = try allocator.alloc(Candidate, k);
    for (0..k) |i| top[i] = .{ .id = 0, .val = -std.math.inf(f32) };
    var min_idx: usize = 0;
    var min_val: f32 = -std.math.inf(f32);

    for (logits, 0..) |v, idx| {
        if (v > min_val) {
            top[min_idx] = .{ .id = @intCast(idx), .val = v };
            min_idx = 0;
            min_val = top[0].val;
            for (1..k) |j| {
                if (top[j].val < min_val) {
                    min_val = top[j].val;
                    min_idx = j;
                }
            }
        }
    }

    std.mem.sort(Candidate, top, {}, candidateDesc);

    const max_logit = top[0].val;
    const inv_t = 1.0 / params.temperature;
    var sum_p: f32 = 0.0;
    for (top) |*c| {
        c.val = @exp((c.val - max_logit) * inv_t);
        sum_p += c.val;
    }
    for (top) |*c| c.val /= sum_p;

    var cut: usize = top.len;
    var cum: f32 = 0.0;
    const min_p_thresh = top[0].val * params.min_p;
    for (top, 0..) |c, i| {
        if (i > 0 and c.val < min_p_thresh) {
            cut = i;
            break;
        }
        cum += c.val;
        if (cum >= params.top_p) {
            cut = i + 1;
            break;
        }
    }

    var renorm: f32 = 0.0;
    for (top[0..cut]) |c| renorm += c.val;
    return .{ .items = top, .cut = cut, .renorm = renorm };
}

pub fn sample(smpl: *Sampler, allocator: std.mem.Allocator, logits: []const f32, params: SamplingParams) !i32 {
    if (params.temperature <= 0.0 or params.top_k == 1) {
        return argmax(logits);
    }

    const dist = try buildFilteredDist(allocator, logits, params);
    defer allocator.free(dist.items);

    const r = smpl.rng.random().float(f32) * dist.renorm;
    var acc: f32 = 0.0;
    for (dist.items[0..dist.cut]) |c| {
        acc += c.val;
        if (r <= acc) return c.id;
    }
    return dist.items[0].id;
}

/// Exact lossless speculative rejection sampling for greedy MTP draft tokens under temperature/top-k/top-p.
/// Accepts `draft_tok` with probability `p(draft_tok)`; on reject, resamples from `p` conditioned on `tok != draft_tok`.
pub fn verifyDraftOrResample(
    smpl: *Sampler,
    allocator: std.mem.Allocator,
    logits: []const f32,
    draft_tok: i32,
    params: SamplingParams,
) !DraftVerifyResult {
    if (params.temperature <= 0.0 or params.top_k == 1) {
        const best = argmax(logits);
        return .{ .accepted = (best == draft_tok), .token = best };
    }

    const dist = try buildFilteredDist(allocator, logits, params);
    defer allocator.free(dist.items);
    const active = dist.items[0..dist.cut];

    var p_draft: f32 = 0.0;
    var draft_pos: ?usize = null;
    for (active, 0..) |c, i| {
        if (c.id == draft_tok) {
            p_draft = c.val / dist.renorm;
            draft_pos = i;
            break;
        }
    }

    const u = smpl.rng.random().float(f32);
    if (u < p_draft) {
        return .{ .accepted = true, .token = draft_tok };
    }

    var rem_sum: f32 = 0.0;
    for (active, 0..) |c, i| {
        if (draft_pos != null and i == draft_pos.?) continue;
        rem_sum += c.val;
    }
    if (rem_sum <= 0.0) {
        return .{ .accepted = true, .token = draft_tok };
    }
    const r = smpl.rng.random().float(f32) * rem_sum;
    var acc: f32 = 0.0;
    for (active, 0..) |c, i| {
        if (draft_pos != null and i == draft_pos.?) continue;
        acc += c.val;
        if (r <= acc) return .{ .accepted = false, .token = c.id };
    }
    return .{ .accepted = false, .token = active[0].id };
}
