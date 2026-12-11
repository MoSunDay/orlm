const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const model = @import("../model/root.zig");
const kv_pool = @import("../cache/kv_pool.zig");
const sampler = @import("../sampling/sampler.zig");
const metrics = @import("metrics.zig");
const batch_policy = @import("batch_policy.zig");
const handlers = @import("handlers.zig");

pub const BatchRequest = struct {
    prompt_ids: []const i32,
    salt: ?[]const u8,
    sp: sampler.SamplingParams,
    stops: []const i32,
    endpoint: metrics.Endpoint,
    out_tokens: *std.ArrayList(i32),

    mu: std.Thread.Mutex = .{},
    cond: std.Thread.Condition = .{},
    stream_q: ?*std.ArrayList(i32) = null,
    cancelled: bool = false,
    done: bool = false,
    err: ?anyerror = null,
    stats: model.GenerateStats = .{},
};

pub const Server = struct {
    allocator: std.mem.Allocator,
    engine: *model.Engine,
    tok: *const tokenizer.Tokenizer,
    model_name: []const u8,
    host: []const u8,
    port: u16,
    engine_mu: std.Thread.Mutex = .{},
    queue_mu: std.Thread.Mutex = .{},
    queue_cond: std.Thread.Condition = .{},
    pending: std.ArrayList(*BatchRequest),
    reg: metrics.MetricsRegistry,
};

pub fn pushStreamToken(raw: ?*anyopaque, tok_id: i32) bool {
    const req: *BatchRequest = @ptrCast(@alignCast(raw.?));
    req.mu.lock();
    defer req.mu.unlock();
    if (req.cancelled) return false;
    if (req.stream_q) |sq| {
        sq.append(tok_id) catch {
            req.cancelled = true;
            return false;
        };
        req.cond.signal();
    }
    return true;
}

pub fn finishRequest(req: *BatchRequest, stats: model.GenerateStats, err_opt: ?anyerror) void {
    req.mu.lock();
    req.stats = stats;
    req.err = err_opt;
    req.done = true;
    req.cond.signal();
    req.mu.unlock();
}

pub fn captureKvSaltSnapshot(engine: *model.Engine) metrics.KvSaltSnapshot {
    const sm = &engine.salt_mgr;
    return .{
        .max_context_tokens = model.maxContextTokens(engine),
        .max_contexts = sm.max_contexts,
        .active_contexts = sm.contexts.count(),
        .gpu_kv_pages_used = kv_pool.usedCount(sm.main_kv),
        .gpu_kv_pages_total = sm.main_kv.max_pages,
        .host_ram_used_bytes = sm.host_arena.used_bytes,
        .host_ram_capacity_bytes = sm.host_arena.capacity,
        .disk_spill_used_bytes = sm.disk_used_bytes,
        .salt_evictions_total = sm.stats.total_evictions,
        .salt_restores_total = sm.stats.total_restores,
        .salt_disk_spills_total = sm.stats.total_disk_spills,
        .salt_disk_restores_total = sm.stats.total_disk_restores,
        .salt_lru_purges_total = sm.stats.total_context_lru_purges,
        .salt_prefix_hits_total = sm.stats.salt_prefix_hits,
        .salt_prefix_tokens_saved_total = sm.stats.salt_prefix_tokens_saved,
    };
}

pub fn recordGenMetrics(srv: *Server, endpoint: metrics.Endpoint, st: model.GenerateStats) void {
    metrics.recordRequest(&srv.reg, .{
        .endpoint = endpoint,
        .ok = true,
        .prompt_tokens = st.prompt_tokens,
        .cached_tokens = st.cached_tokens,
        .prefill_tokens = st.prefill_tokens,
        .generated_tokens = st.generated_tokens,
        .prefill_ms = st.prefill_ms,
        .decode_ms = st.decode_ms,
        .evict_restore_ms = st.evict_restore_ms,
        .draft_total = st.draft_total,
        .draft_accepted = st.draft_accepted,
        .effective_mtp_draft = if (st.last_mtp_draft > 0) st.last_mtp_draft else (if (srv.engine.use_mtp) srv.engine.mtp_draft_n else 0),
    }, captureKvSaltSnapshot(srv.engine));
}

pub fn init(
    allocator: std.mem.Allocator,
    engine: *model.Engine,
    tok: *const tokenizer.Tokenizer,
    model_name: []const u8,
    host: []const u8,
    port: u16,
) Server {
    return .{
        .allocator = allocator,
        .engine = engine,
        .tok = tok,
        .model_name = model_name,
        .host = host,
        .port = port,
        .pending = std.ArrayList(*BatchRequest).init(allocator),
        .reg = metrics.init(
            model_name,
            engine.use_mtp,
            engine.mtp_draft_n,
            engine.stages.len,
            captureKvSaltSnapshot(engine),
        ),
    };
}

pub fn run(srv: *Server) !void {
    const sched_th = try std.Thread.spawn(.{}, schedulerLoop, .{srv});
    sched_th.detach();

    const addr = try std.net.Address.parseIp(srv.host, srv.port);
    var listener = try addr.listen(.{ .reuse_address = true, .kernel_backlog = 128 });
    defer listener.deinit();

    std.debug.print("[ORLM] HTTP server listening on http://{s}:{d} (model={s}, max_batch={d})\n", .{
        srv.host, srv.port, srv.model_name, srv.engine.max_batch,
    });

    while (true) {
        const conn = listener.accept() catch |err| {
            std.debug.print("[ORLM] accept err: {}\n", .{err});
            continue;
        };
        const th = std.Thread.spawn(.{}, handlers.handleConnThread, .{ srv, conn }) catch {
            conn.stream.close();
            continue;
        };
        th.detach();
    }
}

pub fn submitRequest(srv: *Server, req: *BatchRequest) !void {
    srv.queue_mu.lock();
    defer srv.queue_mu.unlock();
    try srv.pending.append(req);
    srv.queue_cond.signal();
}

pub fn runRequestBlocking(srv: *Server, req: *BatchRequest) !model.GenerateStats {
    try submitRequest(srv, req);
    req.mu.lock();
    while (!req.done) {
        req.cond.wait(&req.mu);
    }
    const err_opt = req.err;
    const st = req.stats;
    req.mu.unlock();
    if (err_opt) |e| return e;
    return st;
}

/// Dedicated GPU Iteration-Level Continuous Batching Scheduler Thread.
pub fn schedulerLoop(srv: *Server) void {
    var active_reqs: [model.MAX_BATCH]*BatchRequest = undefined;
    var active_seqs: [model.MAX_BATCH]model.ActiveSeq = undefined;
    var n_active: usize = 0;
    const max_b = srv.engine.max_batch;

    while (true) {
        if (n_active == 0) {
            srv.queue_mu.lock();
            while (srv.pending.items.len == 0) {
                srv.queue_cond.wait(&srv.queue_mu);
            }
            srv.queue_mu.unlock();
        }

        while (n_active < max_b) {
            var active_salts: [model.MAX_BATCH][]const u8 = undefined;
            for (0..n_active) |i| {
                active_salts[i] = batch_policy.trimSalt(active_reqs[i].salt);
            }

            var popped: ?*BatchRequest = null;
            var has_more_admissible = false;
            srv.queue_mu.lock();
            var chosen_idx: ?usize = null;
            for (srv.pending.items, 0..) |cand, idx| {
                if (!batch_policy.saltConflictsWithActive(cand.salt, active_salts[0..n_active])) {
                    chosen_idx = idx;
                    break;
                }
            }
            if (chosen_idx) |ci| {
                popped = srv.pending.orderedRemove(ci);
                if (n_active + 1 < max_b) {
                    var next_salts: [model.MAX_BATCH][]const u8 = undefined;
                    for (0..n_active) |i| next_salts[i] = active_salts[i];
                    next_salts[n_active] = batch_policy.trimSalt(popped.?.salt);
                    for (srv.pending.items) |rem_cand| {
                        if (!batch_policy.saltConflictsWithActive(rem_cand.salt, next_salts[0 .. n_active + 1])) {
                            has_more_admissible = true;
                            break;
                        }
                    }
                }
            }
            srv.queue_mu.unlock();

            const req = popped orelse break;

            srv.engine_mu.lock();
            if (n_active == 1 and (active_seqs[0].pending_replay_n > 0 or active_seqs[0].mtp_active)) {
                model.flushSeqPending(srv.engine, &active_seqs[0]) catch {};
            }

            const prefer_slot0 = (n_active == 0);
            const allow_mtp = srv.engine.use_mtp and (n_active == 0) and !has_more_admissible;
            const on_ctx: ?*anyopaque = if (req.stream_q != null) @ptrCast(req) else null;
            const on_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool = if (req.stream_q != null) pushStreamToken else null;

            const seq_res = model.beginSeq(
                srv.engine,
                req.prompt_ids,
                req.salt,
                prefer_slot0,
                allow_mtp,
                req.sp,
                req.stops,
                on_ctx,
                on_fn,
                req.out_tokens,
            );
            if (seq_res) |seq_val| {
                var seq = seq_val;
                if (seq.finished) {
                    model.retireSeq(srv.engine, &seq);
                    recordGenMetrics(srv, req.endpoint, seq.stats);
                    srv.engine_mu.unlock();
                    finishRequest(req, seq.stats, null);
                } else {
                    active_reqs[n_active] = req;
                    active_seqs[n_active] = seq;
                    n_active += 1;
                    srv.engine_mu.unlock();
                }
            } else |err| {
                const snap = captureKvSaltSnapshot(srv.engine);
                srv.engine_mu.unlock();
                metrics.recordRequest(&srv.reg, .{ .endpoint = req.endpoint, .ok = false }, snap);
                finishRequest(req, .{}, err);
            }
        }

        if (n_active == 0) continue;

        srv.engine_mu.lock();
        if (n_active == 1) {
            model.stepSingleSeq(srv.engine, &active_seqs[0]) catch |err| {
                model.retireSeq(srv.engine, &active_seqs[0]);
                const snap = captureKvSaltSnapshot(srv.engine);
                metrics.recordRequest(&srv.reg, .{ .endpoint = active_reqs[0].endpoint, .ok = false }, snap);
                const bad_req = active_reqs[0];
                n_active = 0;
                srv.engine_mu.unlock();
                finishRequest(bad_req, .{}, err);
                continue;
            };
        } else {
            model.stepBatchedSeqs(srv.engine, active_seqs[0..n_active]) catch |err| {
                var failed_reqs: [model.MAX_BATCH]*BatchRequest = undefined;
                const nf = n_active;
                for (0..nf) |i| {
                    model.retireSeq(srv.engine, &active_seqs[i]);
                    failed_reqs[i] = active_reqs[i];
                }
                const snap = captureKvSaltSnapshot(srv.engine);
                n_active = 0;
                srv.engine_mu.unlock();
                for (0..nf) |i| {
                    metrics.recordRequest(&srv.reg, .{ .endpoint = failed_reqs[i].endpoint, .ok = false }, snap);
                    finishRequest(failed_reqs[i], .{}, err);
                }
                continue;
            };
        }

        var done_reqs: [model.MAX_BATCH]*BatchRequest = undefined;
        var done_stats: [model.MAX_BATCH]model.GenerateStats = undefined;
        var n_done: usize = 0;
        var idx: usize = 0;
        while (idx < n_active) {
            if (active_seqs[idx].finished) {
                model.retireSeq(srv.engine, &active_seqs[idx]);
                recordGenMetrics(srv, active_reqs[idx].endpoint, active_seqs[idx].stats);
                done_reqs[n_done] = active_reqs[idx];
                done_stats[n_done] = active_seqs[idx].stats;
                n_done += 1;
                n_active -= 1;
                if (idx < n_active) {
                    active_reqs[idx] = active_reqs[n_active];
                    active_seqs[idx] = active_seqs[n_active];
                }
            } else {
                idx += 1;
            }
        }
        srv.engine_mu.unlock();

        for (0..n_done) |d| {
            finishRequest(done_reqs[d], done_stats[d], null);
        }
    }
}
