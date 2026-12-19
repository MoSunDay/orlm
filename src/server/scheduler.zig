const std = @import("std");
const model = @import("../model/root.zig");
const vision_mod = @import("../vision/root.zig");
const sampler = @import("../sampling/sampler.zig");
const metrics = @import("metrics.zig");
const batch_policy = @import("batch_policy.zig");
const model_pool = @import("model_pool.zig");
const handlers = @import("handlers.zig");
const dynareason_handlers = @import("dynareason_handlers.zig");

pub const BatchRequest = struct {
    model_idx: usize,
    prompt_ids: []const i32,
    images: []const vision_mod.ImageInput = &.{},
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
    model_switch_ms: f64 = 0.0,
    pinned_gen: ?*model.dynareason_gen.ExpertGeneration = null,
    kb_policy_override: ?model.dynareason_gen.SessionKbPolicy = null,
    served_gen_id: u64 = 0,
    served_kb_sha256: [64]u8 = .{'0'} ** 64,
};

pub const AdminAction = enum {
    load_model,
    unload_model,
};

pub const AdminRequest = struct {
    action: AdminAction,
    model_idx: usize,
    mu: std.Thread.Mutex = .{},
    cond: std.Thread.Condition = .{},
    done: bool = false,
    err: ?anyerror = null,
    switch_ms: f64 = 0.0,
    evicted_contexts: usize = 0,
};

pub const GpuPartition = struct {
    id: usize,
    gpu_mask: u32,
    model_indices: []usize,
    exec_mu: std.Thread.Mutex = .{},
    queue_mu: std.Thread.Mutex = .{},
    queue_cond: std.Thread.Condition = .{},
    pending: std.ArrayList(*BatchRequest),
    admin_pending: std.ArrayList(*AdminRequest),
};

pub const Server = struct {
    allocator: std.mem.Allocator,
    pool: *model_pool.ModelPool,
    partitions: []GpuPartition,
    model_to_part: []usize,
    host: []const u8,
    port: u16,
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
    var gen_to_release: ?*model.dynareason_gen.ExpertGeneration = null;
    req.mu.lock();
    if (req.pinned_gen) |pg| {
        req.served_gen_id = pg.gen_id;
        req.served_kb_sha256 = pg.kb_sha256;
        gen_to_release = pg;
        req.pinned_gen = null;
    }
    req.stats = stats;
    req.err = err_opt;
    req.done = true;
    req.cond.signal();
    req.mu.unlock();
    if (gen_to_release) |pg| model.dynareason_gen.releaseGen(pg);
}

fn finishAdmin(adm: *AdminRequest, switch_ms: f64, evicted: usize, err_opt: ?anyerror) void {
    adm.mu.lock();
    adm.switch_ms = switch_ms;
    adm.evicted_contexts = evicted;
    adm.err = err_opt;
    adm.done = true;
    adm.cond.signal();
    adm.mu.unlock();
}

pub fn recordGenMetrics(srv: *Server, model_idx: usize, eng: *const model.Engine, endpoint: metrics.Endpoint, st: model.GenerateStats) void {
    model_pool.updateModelKvCounters(srv.pool, model_idx, eng);
    if (st.vision_tokens > 0 or st.vision_cache_hits > 0 or st.vision_cache_misses > 0) {
        metrics.recordVision(&srv.reg, st.vision_tokens, st.vision_encode_ms, st.vision_cache_hits, st.vision_cache_misses);
    }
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
        .effective_mtp_draft = if (st.last_mtp_draft > 0) st.last_mtp_draft else (if (eng.use_mtp) eng.mtp_draft_n else 0),
    }, model_pool.capturePoolSnapshot(srv.pool));
}

pub fn init(
    allocator: std.mem.Allocator,
    pool: *model_pool.ModelPool,
    host: []const u8,
    port: u16,
) !Server {
    const masks = try allocator.alloc(u32, pool.models.len);
    defer allocator.free(masks);
    for (pool.models, 0..) |m, i| masks[i] = m.gpu_mask;

    var layout = try model.model_spec.computeGpuPartitions(allocator, masks);
    errdefer model.model_spec.freePartitionLayout(allocator, &layout);

    const parts = try allocator.alloc(GpuPartition, layout.partitions.len);
    errdefer allocator.free(parts);
    for (layout.partitions, 0..) |lp, i| {
        parts[i] = .{
            .id = i,
            .gpu_mask = lp.gpu_mask,
            .model_indices = lp.model_indices,
            .pending = std.ArrayList(*BatchRequest).init(allocator),
            .admin_pending = std.ArrayList(*AdminRequest).init(allocator),
        };
    }
    allocator.free(layout.partitions);

    const def_m = &pool.models[pool.default_model_idx];
    const use_mtp = if (def_m.engine) |e| e.use_mtp else (if (def_m.image) |im| im.mtp.present else false);
    const mtp_n = if (def_m.engine) |e| e.mtp_draft_n else (if (def_m.image) |im| im.opts.mtp_draft_n else 3);

    return .{
        .allocator = allocator,
        .pool = pool,
        .partitions = parts,
        .model_to_part = layout.model_to_part,
        .host = host,
        .port = port,
        .reg = metrics.init(
            def_m.id,
            use_mtp,
            mtp_n,
            def_m.n_gpus,
            model_pool.capturePoolSnapshot(pool),
        ),
    };
}

pub fn deinit(srv: *Server) void {
    for (srv.partitions) |*p| {
        p.pending.deinit();
        p.admin_pending.deinit();
        srv.allocator.free(p.model_indices);
    }
    srv.allocator.free(srv.partitions);
    srv.allocator.free(srv.model_to_part);
}

pub fn run(srv: *Server) !void {
    for (srv.partitions) |*part| {
        const th = try std.Thread.spawn(.{}, partitionSchedulerLoop, .{ srv, part });
        th.detach();
    }
    dynareason_handlers.installSighupWatcher(srv);

    const addr = try std.net.Address.parseIp(srv.host, srv.port);
    var listener = try addr.listen(.{ .reuse_address = true, .kernel_backlog = 128 });
    defer listener.deinit();

    std.debug.print("[ORLM] HTTP server listening on http://{s}:{d} (models={d}, partitions={d}, default={s})\n", .{
        srv.host, srv.port, srv.pool.models.len, srv.partitions.len, srv.pool.models[srv.pool.default_model_idx].id,
    });
    for (srv.pool.models, 0..) |m, idx| {
        const st_str = if (m.residency == .gpu_resident) "gpu_resident" else "ram_cached";
        std.debug.print("  Model[{d}] {s}: status={s}, weights={d:.2}GB, gpus={any}, part={d}\n", .{
            idx, m.id, st_str, @as(f64, @floatFromInt(m.weight_bytes)) / (1024.0 * 1024.0 * 1024.0), m.gpu_ids[0..m.n_gpus], srv.model_to_part[idx],
        });
    }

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
    if (req.pinned_gen == null) {
        if (srv.pool.models[req.model_idx].engine) |eng| {
            if (eng.dynareason) |dr| {
                req.pinned_gen = model.dynareason_gen.acquireActiveGen(dr.gen_mgr);
            }
        }
    }
    errdefer if (req.pinned_gen) |pg| {
        req.pinned_gen = null;
        model.dynareason_gen.releaseGen(pg);
    };
    const part = &srv.partitions[srv.model_to_part[req.model_idx]];
    part.queue_mu.lock();
    defer part.queue_mu.unlock();
    try part.pending.append(req);
    part.queue_cond.signal();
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

pub const AdminResult = struct { switch_ms: f64, evicted: usize };

pub fn runAdminBlocking(srv: *Server, action: AdminAction, model_idx: usize) !AdminResult {
    var adm = AdminRequest{ .action = action, .model_idx = model_idx };
    const part = &srv.partitions[srv.model_to_part[model_idx]];
    part.queue_mu.lock();
    try part.admin_pending.append(&adm);
    part.queue_cond.signal();
    part.queue_mu.unlock();

    adm.mu.lock();
    while (!adm.done) {
        adm.cond.wait(&adm.mu);
    }
    const err_opt = adm.err;
    const res = AdminResult{ .switch_ms = adm.switch_ms, .evicted = adm.evicted_contexts };
    adm.mu.unlock();
    if (err_opt) |e| return e;
    return res;
}

fn processAdminOps(srv: *Server, part: *GpuPartition) void {
    while (true) {
        part.queue_mu.lock();
        const adm_opt: ?*AdminRequest = if (part.admin_pending.items.len > 0)
            part.admin_pending.orderedRemove(0)
        else
            null;
        part.queue_mu.unlock();
        const adm = adm_opt orelse break;

        part.exec_mu.lock();
        switch (adm.action) {
            .load_model => {
                if (model_pool.activateModelOnPartition(srv.pool, adm.model_idx)) |sw_ms| {
                    const snap = model_pool.capturePoolSnapshot(srv.pool);
                    if (sw_ms > 0.0) {
                        metrics.recordModelSwitch(&srv.reg, sw_ms, srv.pool.models[adm.model_idx].id, snap);
                    } else {
                        metrics.updateSnapshot(&srv.reg, snap);
                    }
                    part.exec_mu.unlock();
                    finishAdmin(adm, sw_ms, 0, null);
                } else |err| {
                    part.exec_mu.unlock();
                    finishAdmin(adm, 0.0, 0, err);
                }
            },
            .unload_model => {
                if (model_pool.unloadModelOnPartition(srv.pool, adm.model_idx)) |ev| {
                    metrics.updateSnapshot(&srv.reg, model_pool.capturePoolSnapshot(srv.pool));
                    part.exec_mu.unlock();
                    finishAdmin(adm, 0.0, ev, null);
                } else |err| {
                    part.exec_mu.unlock();
                    finishAdmin(adm, 0.0, 0, err);
                }
            },
        }
    }
}

/// Dedicated per-GPU-partition Iteration-Level Continuous Batching + Fast RAM-to-GPU Swap Scheduler!
fn partitionSchedulerLoop(srv: *Server, part: *GpuPartition) void {
    var active_reqs: [model.MAX_BATCH]*BatchRequest = undefined;
    var active_seqs: [model.MAX_BATCH]model.ActiveSeq = undefined;
    var n_active: usize = 0;
    var active_model_idx: usize = part.model_indices[0];
    var pending_switch_ms: f64 = 0.0;

    while (true) {
        if (n_active == 0) {
            part.queue_mu.lock();
            while (part.pending.items.len == 0 and part.admin_pending.items.len == 0) {
                part.queue_cond.wait(&part.queue_mu);
            }
            const has_admin = part.admin_pending.items.len > 0;
            const head_model_opt: ?usize = if (part.pending.items.len > 0) part.pending.items[0].model_idx else null;
            part.queue_mu.unlock();

            if (has_admin) {
                processAdminOps(srv, part);
                continue;
            }
            const target_model = head_model_opt orelse continue;

            // Ensure target_model is loaded on GPU (fast parallel DMA from Host RAM if ram_cached!)
            part.exec_mu.lock();
            const sw_res = model_pool.activateModelOnPartition(srv.pool, target_model);
            if (sw_res) |sw_ms| {
                active_model_idx = target_model;
                pending_switch_ms = sw_ms;
                if (sw_ms > 0.0) {
                    metrics.recordModelSwitch(&srv.reg, sw_ms, srv.pool.models[target_model].id, model_pool.capturePoolSnapshot(srv.pool));
                }
                part.exec_mu.unlock();
            } else |err| {
                part.exec_mu.unlock();
                // Fail all queued requests targeting this failed model so callers don't hang
                part.queue_mu.lock();
                var k: usize = 0;
                while (k < part.pending.items.len) {
                    if (part.pending.items[k].model_idx == target_model) {
                        const bad = part.pending.orderedRemove(k);
                        part.queue_mu.unlock();
                        metrics.recordRequest(&srv.reg, .{ .endpoint = bad.endpoint, .ok = false }, model_pool.capturePoolSnapshot(srv.pool));
                        finishRequest(bad, .{}, err);
                        part.queue_mu.lock();
                    } else {
                        k += 1;
                    }
                }
                part.queue_mu.unlock();
                continue;
            }
        }

        const active_entry = &srv.pool.models[active_model_idx];
        const eng = active_entry.engine orelse {
            n_active = 0;
            continue;
        };
        const max_b = eng.max_batch;

        // Admit admissible pending requests for `active_model_idx` up to `max_b`.
        // Stop admitting new requests if an admin op is pending or a different-model request is already waiting while n_active > 0!
        while (n_active < max_b) {
            var active_salts: [model.MAX_BATCH][]const u8 = undefined;
            for (0..n_active) |i| {
                active_salts[i] = batch_policy.trimSalt(active_reqs[i].salt);
            }

            var popped: ?*BatchRequest = null;
            var has_more_admissible = false;
            part.queue_mu.lock();
            const has_active_mm = (n_active > 0 and active_seqs[0].ctx.mrope_delta != 0);
            const defer_for_switch = has_active_mm or (part.admin_pending.items.len > 0) or
                (n_active > 0 and part.pending.items.len > 0 and part.pending.items[0].model_idx != active_model_idx);
            if (!defer_for_switch) {
                var chosen_idx: ?usize = null;
                for (part.pending.items, 0..) |cand, idx| {
                    if (cand.model_idx != active_model_idx) continue;
                    if (n_active > 0 and cand.images.len > 0) continue;
                    if (n_active > 0 and cand.pinned_gen != null and active_reqs[0].pinned_gen != null and
                        cand.pinned_gen.?.gen_id != active_reqs[0].pinned_gen.?.gen_id) continue;
                    if (!batch_policy.saltConflictsWithActive(cand.salt, active_salts[0..n_active])) {
                        chosen_idx = idx;
                        break;
                    }
                }
                if (chosen_idx) |ci| {
                    popped = part.pending.orderedRemove(ci);
                    if (n_active + 1 < max_b) {
                        var next_salts: [model.MAX_BATCH][]const u8 = undefined;
                        for (0..n_active) |i| next_salts[i] = active_salts[i];
                        next_salts[n_active] = batch_policy.trimSalt(popped.?.salt);
                        for (part.pending.items) |rem_cand| {
                            if (rem_cand.model_idx != active_model_idx) continue;
                            if (!batch_policy.saltConflictsWithActive(rem_cand.salt, next_salts[0 .. n_active + 1])) {
                                has_more_admissible = true;
                                break;
                            }
                        }
                    }
                }
            }
            part.queue_mu.unlock();

            const req = popped orelse break;
            if (pending_switch_ms > 0.0) {
                req.model_switch_ms = pending_switch_ms;
                pending_switch_ms = 0.0;
            }

            part.exec_mu.lock();
            if (n_active == 1 and (active_seqs[0].pending_replay_n > 0 or active_seqs[0].mtp_active)) {
                model.flushSeqPending(eng, &active_seqs[0]) catch {};
            }

            const prefer_slot0 = (n_active == 0);
            const allow_mtp = eng.use_mtp and (n_active == 0) and !has_more_admissible;
            const on_ctx: ?*anyopaque = if (req.stream_q != null) @ptrCast(req) else null;
            const on_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool = if (req.stream_q != null) pushStreamToken else null;

            const seq_res = model.beginSeqWithVisionAndGen(
                eng,
                req.prompt_ids,
                req.images,
                req.salt,
                prefer_slot0,
                allow_mtp,
                req.sp,
                req.stops,
                active_entry.tok,
                on_ctx,
                on_fn,
                req.out_tokens,
                &req.pinned_gen,
                req.kb_policy_override,
            );
            if (seq_res) |seq_val| {
                var seq = seq_val;
                if (seq.finished) {
                    model.retireSeq(eng, &seq);
                    recordGenMetrics(srv, active_model_idx, eng, req.endpoint, seq.stats);
                    part.exec_mu.unlock();
                    finishRequest(req, seq.stats, null);
                } else {
                    active_reqs[n_active] = req;
                    active_seqs[n_active] = seq;
                    n_active += 1;
                    part.exec_mu.unlock();
                }
            } else |err| {
                model_pool.updateModelKvCounters(srv.pool, active_model_idx, eng);
                const snap = model_pool.capturePoolSnapshot(srv.pool);
                part.exec_mu.unlock();
                metrics.recordRequest(&srv.reg, .{ .endpoint = req.endpoint, .ok = false }, snap);
                finishRequest(req, .{}, err);
            }
        }

        if (n_active == 0) continue;

        part.exec_mu.lock();
        if (n_active == 1) {
            model.stepSingleSeq(eng, &active_seqs[0]) catch |err| {
                model.retireSeq(eng, &active_seqs[0]);
                model_pool.updateModelKvCounters(srv.pool, active_model_idx, eng);
                const snap = model_pool.capturePoolSnapshot(srv.pool);
                metrics.recordRequest(&srv.reg, .{ .endpoint = active_reqs[0].endpoint, .ok = false }, snap);
                const bad_req = active_reqs[0];
                n_active = 0;
                part.exec_mu.unlock();
                finishRequest(bad_req, .{}, err);
                continue;
            };
        } else {
            model.stepBatchedSeqs(eng, active_seqs[0..n_active]) catch |err| {
                var failed_reqs: [model.MAX_BATCH]*BatchRequest = undefined;
                const nf = n_active;
                for (0..nf) |i| {
                    model.retireSeq(eng, &active_seqs[i]);
                    failed_reqs[i] = active_reqs[i];
                }
                model_pool.updateModelKvCounters(srv.pool, active_model_idx, eng);
                const snap = model_pool.capturePoolSnapshot(srv.pool);
                n_active = 0;
                part.exec_mu.unlock();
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
                model.retireSeq(eng, &active_seqs[idx]);
                recordGenMetrics(srv, active_model_idx, eng, active_reqs[idx].endpoint, active_seqs[idx].stats);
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
        part.exec_mu.unlock();

        for (0..n_done) |d| {
            finishRequest(done_reqs[d], done_stats[d], null);
        }
    }
}
