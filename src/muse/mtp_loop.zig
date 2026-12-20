const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const forward = @import("forward.zig");
const dflash = @import("dflash.zig");
const cuda_graphs = @import("cuda_graphs.zig");
const sampling = @import("sampling.zig");
const think_suppress = @import("think_suppress.zig");

pub const TokenStreamCb = *const fn (ctx: ?*anyopaque, tok_id: i32) void;

pub const GenerateResult = struct {
    tokens: []i32,
    stats: types.MuseGenStats,
};

fn accumulateUnaryTelemetry(
    unary_16: []const f32,
    ent_sum: *f64,
    marg_sum: *f64,
    n_samples: *usize,
) void {
    if (unary_16.len < 2) return;
    // DFlash-2 unary logits are already at temperature=1.0 scale (no target output_multiplier!)
    const top1 = unary_16[0];
    const top2 = unary_16[1];
    var sum_e: f64 = 0.0;
    var probs: [16]f64 = undefined;
    const k_n = @min(unary_16.len, 16);
    for (0..k_n) |j| {
        const e = @exp(@as(f64, unary_16[j] - top1));
        probs[j] = e;
        sum_e += e;
    }
    if (sum_e <= 0.0) return;
    var ent: f64 = 0.0;
    for (0..k_n) |j| {
        const p = probs[j] / sum_e;
        if (p > 1e-12) ent -= p * @log(p);
    }
    ent_sum.* += ent;
    marg_sum.* += @as(f64, @max(0.0, top1 - top2));
    n_samples.* += 1;
}

fn countMuseThinkTokens(cfg: types.MuseConfig, toks: []const i32) usize {
    const eom_idx = std.mem.indexOfScalar(i32, toks, cfg.eom_token_id) orelse return 0;
    const msg_idx = std.mem.indexOfScalar(i32, toks[0..eom_idx], cfg.message_token_id) orelse return eom_idx;
    return if (eom_idx > msg_idx + 1) (eom_idx - msg_idx - 1) else 0;
}

pub fn generateMuse(
    eng: *types.MuseEngine,
    allocator: std.mem.Allocator,
    prompt_tokens: []const i32,
    opts: types.MuseGenOptions,
    stream_cb: ?TokenStreamCb,
    cb_ctx: ?*anyopaque,
) !GenerateResult {
    cuda.bindThread(eng.ctx);
    const ctx = eng.ctx;
    const cfg = eng.cfg;
    const V = cfg.vocab_size;

    const use_mtp = eng.enable_mtp and opts.use_mtp and opts.mtp_draft_n > 0;
    const draft_n: usize = if (use_mtp) @min(opts.mtp_draft_n, eng.df_cfg.block_size - 1) else 0;
    const greedy = opts.temperature <= 0.0;
    var rng: u64 = opts.seed;

    var stats = types.MuseGenStats{
        .prompt_tokens = prompt_tokens.len,
        .mtp_active = use_mtp,
        .cuda_graph_active = eng.use_cuda_graph and greedy,
    };

    var out_toks = std.ArrayList(i32).init(allocator);
    errdefer out_toks.deinit();
    try out_toks.ensureTotalCapacity(opts.max_tokens);

    var p_probs: []f32 = &.{};
    if (!greedy) p_probs = try allocator.alloc(f32, V);
    defer if (p_probs.len > 0) allocator.free(p_probs);

    // ==================== 1. Chunked Prefill + DFlash Context Injection ====================
    const t_pre0 = std.time.nanoTimestamp();
    const P = prompt_tokens.len;
    if (P == 0 or P + opts.max_tokens + types.MAX_DFLASH_BLOCK > eng.global_kv_cap) {
        return error.ContextOverflow;
    }
    const inject_from = if (P > eng.df_cfg.sliding_window) (P - eng.df_cfg.sliding_window) else 0;

    var off: usize = 0;
    while (off < P) {
        const chunk: usize = @min(types.MAX_PREFILL_CHUNK, P - off);
        const is_last = (off + chunk == P);
        const need_cap = use_mtp and (off + chunk > inject_from);

        try cuda.h2d(ctx, eng.d_tok_ids, prompt_tokens[off..].ptr, chunk * 4);
        forward.runTargetForwardCore(eng, chunk, @intCast(off), null, need_cap, if (is_last) .last_logit else .none);
        if (need_cap) dflash.injectTargetFeatures(eng, chunk, @intCast(off));
        off += chunk;
    }

    var next_tok: i32 = 0;
    if (greedy) {
        var am: [1]i32 = .{0};
        try cuda.d2h(ctx, &am, eng.d_argmax, 4);
        try cuda.sync(ctx);
        next_tok = am[0];
    } else {
        try cuda.d2h(ctx, eng.h_logits.ptr, eng.d_logits, V * 4);
        try cuda.sync(ctx);
        next_tok = sampling.computeTargetProbsAndSample(eng.h_logits, p_probs, opts.temperature, opts.top_k, opts.top_p, &rng);
    }
    stats.prefill_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_pre0)) / 1e6;

    var ts = think_suppress.init(.{
        .enabled = opts.think_suppress,
        .eom_token_id = cfg.eom_token_id,
        .eot_token_id = cfg.eot_token_id,
        .start_token_id = cfg.start_token_id,
        .message_token_id = cfg.message_token_id,
        .max_think_tokens = opts.think_budget,
        .early_exit_gap = opts.think_early_gap,
        .para_exit_gap = opts.think_early_gap + 1.2,
    }, opts.max_tokens);

    var pos: i32 = @intCast(P);
    if (opts.think_suppress) next_tok = think_suppress.decideToken(&ts, next_tok, 99.0, opts.tokenizer);
    if (opts.max_tokens == 0 or (opts.stop_on_eos and types.isMuseStopToken(cfg, next_tok))) {
        return .{ .tokens = try out_toks.toOwnedSlice(), .stats = stats };
    }
    try out_toks.append(next_tok);
    if (stream_cb) |cb| cb(cb_ctx, next_tok);

    // ==================== 2. Decode Loop (Baseline M=1 or DFlash-2 MTP) ====================
    const t_dec0 = std.time.nanoTimestamp();
    var anchor_id: i32 = next_tok;
    var active_draft: usize = draft_n;
    var ema_acc: f32 = 4.0;
    var ent_sum: f64 = 0.0;
    var marg_sum: f64 = 0.0;
    var n_telem: usize = 0;
    var hit_stop = false;
    const want_telem = opts.collect_telemetry or eng.enable_global_context_review;
    const want_unary = want_telem or opts.think_suppress;

    while (out_toks.items.len < opts.max_tokens) {
        const rem = opts.max_tokens - out_toks.items.len;

        if (!use_mtp or rem <= 1) {
            const t_v0 = std.time.nanoTimestamp();
            const one = [1]i32{anchor_id};
            try cuda.h2d(ctx, eng.d_tok_ids, &one, 4);
            if (greedy) {
                forward.runTargetForwardCore(eng, 1, pos, null, false, .greedy_argmax);
                var am: [1]i32 = .{0};
                try cuda.d2h(ctx, &am, eng.d_argmax, 4);
                try cuda.sync(ctx);
                anchor_id = am[0];
            } else {
                forward.runTargetForwardCore(eng, 1, pos, null, false, .full_logits);
                try cuda.d2h(ctx, eng.h_logits.ptr, eng.d_logits, V * 4);
                try cuda.sync(ctx);
                anchor_id = sampling.computeTargetProbsAndSample(eng.h_logits, p_probs, opts.temperature, opts.top_k, opts.top_p, &rng);
            }
            stats.verify_ms += @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_v0)) / 1e6;
            stats.mtp_steps += 1;
            pos += 1;

            if (opts.think_suppress) anchor_id = think_suppress.decideToken(&ts, anchor_id, 99.0, opts.tokenizer);
            if (opts.stop_on_eos and types.isMuseStopToken(cfg, anchor_id)) {
                hit_stop = true;
                break;
            }
            try out_toks.append(anchor_id);
            if (stream_cb) |cb| cb(cb_ctx, anchor_id);
            continue;
        }

        const cur_draft: usize = @min(if (greedy) active_draft else draft_n, rem - 1);
        const b: usize = cur_draft + 1;
        const top_k_sel = eng.df_cfg.selector_top_k;

        // 2a + 2b. DFlash-2 Draft + Target Verify
        var draft_ids: [types.MAX_DFLASH_BLOCK]i32 = undefined;
        var n_acc: usize = 0;
        var bonus_tok: i32 = 0;

        if (greedy) {
            // Zero-mid-step-sync GPU chaining: Draft -> D2D(d_tok_ids[1..b]) -> Verify -> 1 sync!
            const t_d0 = std.time.nanoTimestamp();
            try cuda_graphs.launchDFlashDraftGreedy(eng, anchor_id, b, pos);
            try cuda.d2d(ctx, eng.d_tok_ids + 1, eng.d_df_draft_out, cur_draft * 4);
            const t_v0 = std.time.nanoTimestamp();
            stats.draft_ms += @as(f64, @floatFromInt(t_v0 - t_d0)) / 1e6;

            try cuda_graphs.launchVerifyGreedyDeviceToks(eng, b, pos, true);
            var tgt_am: [types.MAX_DFLASH_BLOCK]i32 = undefined;
            try cuda.d2h(ctx, &draft_ids, eng.d_df_draft_out, cur_draft * 4);
            try cuda.d2h(ctx, &tgt_am, eng.d_argmax, b * 4);
            if (want_unary) {
                try cuda.d2h(ctx, &eng.h_df_unary, eng.d_df_unary, cur_draft * top_k_sel * 4);
            }
            if (opts.think_suppress) {
                try cuda.d2h(ctx, &eng.h_cand_ids, eng.d_df_cand_ids, cur_draft * top_k_sel * 4);
            }
            try cuda.sync(ctx);
            while (n_acc < cur_draft and tgt_am[n_acc] == draft_ids[n_acc]) : (n_acc += 1) {}
            bonus_tok = tgt_am[n_acc];
            if (want_telem) {
                const n_telem_slots = @min(cur_draft, n_acc + 1);
                for (0..n_telem_slots) |k| {
                    accumulateUnaryTelemetry(
                        eng.h_df_unary[k * top_k_sel .. (k + 1) * top_k_sel],
                        &ent_sum,
                        &marg_sum,
                        &n_telem,
                    );
                }
            }
            stats.verify_ms += @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_v0)) / 1e6;
        } else {
            const t_d0 = std.time.nanoTimestamp();
            var blk_toks: [types.MAX_DFLASH_BLOCK]i32 = undefined;
            var u_draft: [types.MAX_DFLASH_BLOCK]f32 = undefined;
            blk_toks[0] = anchor_id;
            for (1..b) |i| blk_toks[i] = eng.df_cfg.mask_token_id;
            for (0..cur_draft) |i| u_draft[i] = sampling.nextRandF32(&rng);
            try cuda.h2d(ctx, eng.d_tok_ids, &blk_toks, b * 4);
            const anch = [1]i32{anchor_id};
            try cuda.h2d(ctx, eng.d_df_anchor, &anch, 4);
            try cuda.h2d(ctx, eng.d_df_uniforms, &u_draft, cur_draft * 4);
            dflash.runDFlashDraftCore(eng, b, pos, null, opts.temperature, true);
            try cuda.d2h(ctx, &draft_ids, eng.d_df_draft_out, cur_draft * 4);
            try cuda.d2h(ctx, &eng.h_cand_ids, eng.d_df_cand_ids, cur_draft * top_k_sel * 4);
            try cuda.d2h(ctx, &eng.h_q_probs, eng.d_df_q_probs, cur_draft * top_k_sel * 4);
            if (want_unary) {
                try cuda.d2h(ctx, &eng.h_df_unary, eng.d_df_unary, cur_draft * top_k_sel * 4);
            }
            try cuda.sync(ctx);
            stats.draft_ms += @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_d0)) / 1e6;

            const t_v0 = std.time.nanoTimestamp();
            var v_toks: [types.MAX_DFLASH_BLOCK]i32 = undefined;
            v_toks[0] = anchor_id;
            for (0..cur_draft) |i| v_toks[i + 1] = draft_ids[i];
            try cuda.h2d(ctx, eng.d_tok_ids, &v_toks, b * 4);
            forward.runTargetForwardCore(eng, b, pos, null, true, .full_logits);
            try cuda.sync(ctx);

            var rejected = false;
            for (0..cur_draft) |k| {
                try cuda.d2h(ctx, eng.h_logits.ptr, eng.d_logits + k * V, V * 4);
                try cuda.sync(ctx);
                _ = sampling.computeTargetProbsAndSample(eng.h_logits, p_probs, opts.temperature, opts.top_k, opts.top_p, &rng);
                const d_tok = draft_ids[k];
                const p_d = p_probs[@intCast(d_tok)];
                const c_slice = eng.h_cand_ids[k * top_k_sel .. (k + 1) * top_k_sel];
                const q_slice = eng.h_q_probs[k * top_k_sel .. (k + 1) * top_k_sel];
                var q_d: f32 = 1e-12;
                for (c_slice, 0..) |cid, j| {
                    if (cid == d_tok) {
                        q_d = @max(q_slice[j], 1e-12);
                        break;
                    }
                }
                if (sampling.nextRandF32(&rng) * q_d <= p_d) {
                    n_acc += 1;
                } else {
                    bonus_tok = sampling.sampleResidual(p_probs, c_slice, q_slice, &rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                try cuda.d2h(ctx, eng.h_logits.ptr, eng.d_logits + cur_draft * V, V * 4);
                try cuda.sync(ctx);
                bonus_tok = sampling.computeTargetProbsAndSample(eng.h_logits, p_probs, opts.temperature, opts.top_k, opts.top_p, &rng);
            }
            stats.verify_ms += @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_v0)) / 1e6;
        }
        stats.mtp_steps += 1;
        stats.mtp_drafted += cur_draft;
        stats.mtp_accepted += n_acc;

        // Lossless adaptive DFlash block size (7 <-> 15) when greedy & draft_n >= 15:
        // uses dual cached CUDA Graphs (M=8 ~27ms/step vs M=16 ~32ms/step) with 0 recapture!
        if (greedy and draft_n >= 15) {
            ema_acc = 0.65 * ema_acc + 0.35 * @as(f32, @floatFromInt(n_acc));
            if (active_draft == 15 and ema_acc < 3.5 and n_acc <= 4) {
                active_draft = 7;
            } else if (active_draft == 7 and (n_acc >= 5 or ema_acc >= 4.2)) {
                active_draft = 15;
            }
        }

        // 2c. Emit accepted drafts + bonus token (with MTP-safe mid-block think suppression sync)
        var n_commit: usize = n_acc + 1;
        var next_anchor: i32 = bonus_tok;
        hit_stop = false;
        for (0..n_acc + 1) |j| {
            const raw_tok = if (j < n_acc) draft_ids[j] else bonus_tok;
            const eom_gap: f32 = if (opts.think_suppress and j < cur_draft)
                think_suppress.computeEomGap(
                    eng.h_cand_ids[j * top_k_sel .. (j + 1) * top_k_sel],
                    eng.h_df_unary[j * top_k_sel .. (j + 1) * top_k_sel],
                    cfg.eom_token_id,
                )
            else
                99.0;
            const tok = if (opts.think_suppress)
                think_suppress.decideToken(&ts, raw_tok, eom_gap, opts.tokenizer)
            else
                raw_tok;

            if (opts.stop_on_eos and types.isMuseStopToken(cfg, tok)) {
                hit_stop = true;
                n_commit = j + 1;
                next_anchor = tok;
                break;
            }
            try out_toks.append(tok);
            if (stream_cb) |cb| cb(cb_ctx, tok);
            if (tok != raw_tok) {
                n_commit = j + 1;
                next_anchor = tok;
                break;
            }
            if (out_toks.items.len >= opts.max_tokens) {
                hit_stop = true;
                n_commit = j + 1;
                next_anchor = tok;
                break;
            }
        }

        // 2d. Inject ONLY the committed n_commit target features into DFlash-2 KV cache (async on compute_stream!)
        if (!hit_stop and out_toks.items.len < opts.max_tokens) {
            const t_i0 = std.time.nanoTimestamp();
            dflash.injectTargetFeatures(eng, n_commit, pos);
            stats.inject_ms += @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_i0)) / 1e6;
        }
        pos += @intCast(n_commit);
        anchor_id = next_anchor;
        if (hit_stop) break;
    }

    stats.decode_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_dec0)) / 1e6;
    stats.generated_tokens = out_toks.items.len;
    stats.think_tokens = if (opts.think_suppress) ts.think_tokens else countMuseThinkTokens(cfg, out_toks.items);
    stats.think_suppressed = ts.suppressed;
    stats.think_suppress_reason = ts.reason;
    stats.hit_max_tokens = (!hit_stop and out_toks.items.len >= opts.max_tokens);
    if (n_telem > 0) {
        stats.avg_token_entropy = ent_sum / @as(f64, @floatFromInt(n_telem));
        stats.avg_token_margin = marg_sum / @as(f64, @floatFromInt(n_telem));
        stats.telemetry_samples = n_telem;
    }
    var free_b: usize = 0;
    var total_b: usize = 0;
    cuda.getMemInfoOn(eng.gpu_id, &free_b, &total_b);
    stats.used_vram_mb = @as(f64, @floatFromInt(total_b - free_b)) / (1024.0 * 1024.0);
    stats.total_vram_mb = @as(f64, @floatFromInt(total_b)) / (1024.0 * 1024.0);

    return .{ .tokens = try out_toks.toOwnedSlice(), .stats = stats };
}
