const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const forward = @import("forward.zig");
const dflash = @import("dflash.zig");

fn graphSlotForSize(eng: *const types.MuseEngine, size: usize) ?usize {
    if (size == eng.mtp_draft_n + 1) return 0;
    if (eng.mtp_draft_n >= 15 and size == 8) return 1;
    return null;
}

/// Captures or replays the greedy Target Verify CUDA Graph assuming `eng.d_tok_ids[0..m]` is already on GPU!
pub fn launchVerifyGreedyDeviceToks(
    eng: *types.MuseEngine,
    m: usize,
    pos_start: i32,
    capture_features: bool,
) !void {
    const ctx = eng.ctx;
    const slot_opt = if (eng.use_cuda_graph and capture_features) graphSlotForSize(eng, m) else null;
    if (slot_opt == null) {
        forward.runTargetForwardCore(eng, m, pos_start, null, capture_features, .greedy_argmax);
        return;
    }
    const slot = slot_opt.?;

    const meta = [1]i32{pos_start};
    try cuda.h2d(ctx, eng.d_pos_meta, &meta, 4);

    if (eng.graph_verify_greedy[slot] != null and eng.graph_verify_m[slot] == m) {
        try cuda.graphLaunch(ctx, eng.graph_verify_greedy[slot].?);
        return;
    }

    if (eng.graph_verify_greedy[slot]) |old| {
        cuda.graphDestroy(old);
        eng.graph_verify_greedy[slot] = null;
    }

    try cuda.sync(ctx);
    const g = try cuda.graphBegin(ctx);
    forward.runTargetForwardCore(eng, m, 0, eng.d_pos_meta, true, .greedy_argmax);
    cuda.graphEnd(ctx, g) catch |err| {
        cuda.graphDestroy(g);
        eng.use_cuda_graph = false;
        std.debug.print("[MUSE] Verify CUDA Graph capture failed ({}), falling back to eager\n", .{err});
        forward.runTargetForwardCore(eng, m, pos_start, null, true, .greedy_argmax);
        return;
    };
    eng.graph_verify_greedy[slot] = g;
    eng.graph_verify_m[slot] = m;
    try cuda.graphLaunch(ctx, g);
}

/// Captures or replays the greedy Target Verify CUDA Graph (`m` tokens, reading pos from `d_pos_meta[0]`).
pub fn launchVerifyGreedy(
    eng: *types.MuseEngine,
    tokens: []const i32,
    pos_start: i32,
    capture_features: bool,
) !void {
    try cuda.h2d(eng.ctx, eng.d_tok_ids, tokens.ptr, tokens.len * 4);
    try launchVerifyGreedyDeviceToks(eng, tokens.len, pos_start, capture_features);
}

/// Captures or replays the greedy DFlash-2 Draft CUDA Graph (`b` block tokens, reading ctx_pos from `d_pos_meta[0]`).
pub fn launchDFlashDraftGreedy(
    eng: *types.MuseEngine,
    anchor_id: i32,
    b: usize,
    ctx_pos_end: i32,
) !void {
    const ctx = eng.ctx;
    var blk_toks: [types.MAX_DFLASH_BLOCK]i32 = undefined;
    blk_toks[0] = anchor_id;
    for (1..b) |i| blk_toks[i] = eng.df_cfg.mask_token_id;
    try cuda.h2d(ctx, eng.d_tok_ids, &blk_toks, b * 4);
    const anch = [1]i32{anchor_id};
    try cuda.h2d(ctx, eng.d_df_anchor, &anch, 4);

    const slot_opt = if (eng.use_cuda_graph) graphSlotForSize(eng, b) else null;
    if (slot_opt == null) {
        dflash.runDFlashDraftCore(eng, b, ctx_pos_end, null, 0.0, false);
        return;
    }
    const slot = slot_opt.?;

    const meta = [1]i32{ctx_pos_end};
    try cuda.h2d(ctx, eng.d_pos_meta, &meta, 4);

    if (eng.graph_draft_greedy[slot] != null and eng.graph_draft_b[slot] == b) {
        try cuda.graphLaunch(ctx, eng.graph_draft_greedy[slot].?);
        return;
    }

    if (eng.graph_draft_greedy[slot]) |old| {
        cuda.graphDestroy(old);
        eng.graph_draft_greedy[slot] = null;
    }

    try cuda.sync(ctx);
    const g = try cuda.graphBegin(ctx);
    dflash.runDFlashDraftCore(eng, b, 0, eng.d_pos_meta, 0.0, false);
    cuda.graphEnd(ctx, g) catch |err| {
        cuda.graphDestroy(g);
        eng.use_cuda_graph = false;
        std.debug.print("[MUSE] DFlash CUDA Graph capture failed ({}), falling back to eager\n", .{err});
        dflash.runDFlashDraftCore(eng, b, ctx_pos_end, null, 0.0, false);
        return;
    };
    eng.graph_draft_greedy[slot] = g;
    eng.graph_draft_b[slot] = b;
    try cuda.graphLaunch(ctx, g);
}
