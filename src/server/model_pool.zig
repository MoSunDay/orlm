const std = @import("std");
const gguf = @import("../format/gguf.zig");
const tokenizer = @import("../text/tokenizer.zig");
const salt_cache = @import("../cache/salt/root.zig");
const kv_pool = @import("../cache/kv_pool.zig");
const model = @import("../model/root.zig");
const metrics = @import("metrics.zig");

pub const ModelResidency = enum {
    ram_cached,
    gpu_resident,
};

pub const ModelEntry = struct {
    id: []const u8,
    alias_basename: []const u8,
    path: []const u8,
    gpu_ids: [model.MAX_GPUS]i32 = .{ 0, 0, 0, 0 },
    n_gpus: usize = 1,
    gpu_mask: u32 = 1,
    cfg: gguf.ModelConfig,
    tok: *const tokenizer.Tokenizer,
    image: ?*model.HostModelImage = null,
    residency: ModelResidency = .ram_cached,
    engine: ?*model.Engine = null,
    weight_bytes: usize = 0,
    max_context_tokens: usize = 0,
    kv_pages_used: usize = 0,
    kv_pages_total: usize = 0,
    max_batch: usize = 4,
    load_count: u64 = 0,
    last_load_ms: f64 = 0.0,
    last_dma_ms: f64 = 0.0,
    last_used_ms: i64 = 0,
};

/// Multi-Model Host-RAM Pool + Fast GPU Swapper backed by one global Cross-Model SharedSaltStore.
pub const ModelPool = struct {
    allocator: std.mem.Allocator,
    salt_store: *salt_cache.SharedSaltStore,
    owns_salt_store: bool = false,
    ctx_pool: ?model.GpuContextPool = null,
    models: []ModelEntry,
    default_model_idx: usize = 0,
    meta_mu: std.Thread.Mutex = .{},
    total_model_switches: u64 = 0,
    last_switch_ms: f64 = 0.0,
};

pub fn initFromImages(
    allocator: std.mem.Allocator,
    images: []*model.HostModelImage,
    salt_store: *salt_cache.SharedSaltStore,
    owns_salt_store: bool,
    default_idx_in: usize,
    lazy_gpu: bool,
) !*ModelPool {
    if (images.len == 0) return error.NoModelsConfigured;

    var unique_gpus: [model.fast_load.MAX_POOL_GPUS]i32 = undefined;
    var n_unique: usize = 0;
    for (images) |img| {
        for (0..img.n_stages) |s| {
            const gid = img.gpu_ids[s];
            var found = false;
            for (unique_gpus[0..n_unique]) |u| {
                if (u == gid) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (n_unique >= unique_gpus.len) return error.InvalidGpuCount;
                unique_gpus[n_unique] = gid;
                n_unique += 1;
            }
        }
    }

    var ctx_pool = try model.initContextPool(unique_gpus[0..n_unique]);
    errdefer model.deinitContextPool(&ctx_pool);

    const entries = try allocator.alloc(ModelEntry, images.len);
    errdefer allocator.free(entries);

    for (images, 0..) |img, idx| {
        const gslice = img.gpu_ids[0..img.n_stages];
        entries[idx] = .{
            .id = img.id,
            .alias_basename = model.model_spec.deriveModelId(img.path),
            .path = img.path,
            .gpu_ids = img.gpu_ids,
            .n_gpus = img.n_stages,
            .gpu_mask = model.model_spec.gpuMask(gslice),
            .cfg = img.cfg,
            .tok = &img.tok,
            .image = img,
            .residency = .ram_cached,
            .engine = null,
            .weight_bytes = img.total_weight_bytes,
            .max_context_tokens = img.cfg.context_length,
            .max_batch = @max(@as(usize, 1), @min(model.MAX_BATCH, img.opts.max_batch)),
        };
    }

    const pool = try allocator.create(ModelPool);
    errdefer {
        for (pool.models) |*m| if (m.engine) |eng| {
            _ = model.unloadEngine(eng) catch {};
        };
        allocator.destroy(pool);
    }
    const def_idx = if (default_idx_in < images.len) default_idx_in else 0;
    pool.* = .{ .allocator = allocator, .salt_store = salt_store, .owns_salt_store = owns_salt_store, .ctx_pool = ctx_pool, .models = entries, .default_model_idx = def_idx };

    if (!lazy_gpu) {
        var occupied_mask: u32 = 0;
        _ = try loadModelInitial(pool, def_idx);
        occupied_mask |= pool.models[def_idx].gpu_mask;
        for (0..pool.models.len) |idx| {
            if (idx != def_idx and (pool.models[idx].gpu_mask & occupied_mask) == 0) {
                _ = try loadModelInitial(pool, idx);
                occupied_mask |= pool.models[idx].gpu_mask;
            }
        }
    }
    return pool;
}

fn loadModelInitial(pool: *ModelPool, idx: usize) !f64 {
    const entry = &pool.models[idx];
    const res = try model.materializeEngine(pool.allocator, entry.image.?, &pool.ctx_pool.?, pool.salt_store);
    entry.engine = res.engine;
    entry.residency = .gpu_resident;
    entry.load_count += 1;
    entry.last_load_ms = res.total_ms;
    entry.last_dma_ms = res.dma_ms;
    entry.max_context_tokens = model.maxContextTokens(res.engine);
    entry.kv_pages_used = kv_pool.usedCount(res.engine.salt_mgr.main_kv);
    entry.kv_pages_total = res.engine.salt_mgr.main_kv.max_pages;
    entry.last_used_ms = std.time.milliTimestamp();
    return res.total_ms;
}

/// Zero-overhead single-model wrapper (for backwards-compatible single `-m` direct-GPU serve).
pub fn initSingleDirect(
    allocator: std.mem.Allocator,
    eng: *model.Engine,
    tok: *const tokenizer.Tokenizer,
    model_id: []const u8,
    model_path: []const u8,
    gpu_ids: []const i32,
) !*ModelPool {
    const entries = try allocator.alloc(ModelEntry, 1);
    errdefer allocator.free(entries);

    var gbuf: [model.MAX_GPUS]i32 = .{ 0, 0, 0, 0 };
    const ng = @min(gpu_ids.len, model.MAX_GPUS);
    for (0..ng) |i| gbuf[i] = gpu_ids[i];

    entries[0] = .{
        .id = model_id,
        .alias_basename = model.model_spec.deriveModelId(model_path),
        .path = model_path,
        .gpu_ids = gbuf,
        .n_gpus = @max(@as(usize, 1), ng),
        .gpu_mask = model.model_spec.gpuMask(gbuf[0..@max(@as(usize, 1), ng)]),
        .cfg = eng.cfg,
        .tok = tok,
        .image = null,
        .residency = .gpu_resident,
        .engine = eng,
        .weight_bytes = blk: {
            var tot: usize = 0;
            for (eng.stages) |st| tot += st.weights_bytes;
            break :blk tot;
        },
        .max_context_tokens = model.maxContextTokens(eng),
        .kv_pages_used = kv_pool.usedCount(eng.salt_mgr.main_kv),
        .kv_pages_total = eng.salt_mgr.main_kv.max_pages,
        .max_batch = eng.max_batch,
        .load_count = 1,
        .last_used_ms = std.time.milliTimestamp(),
    };

    const pool = try allocator.create(ModelPool);
    pool.* = .{
        .allocator = allocator,
        .salt_store = eng.salt_mgr.store,
        .owns_salt_store = false,
        .ctx_pool = null,
        .models = entries,
        .default_model_idx = 0,
    };
    return pool;
}

pub fn deinitPool(pool: *ModelPool) void {
    for (pool.models) |*m| {
        if (m.image != null) {
            if (m.engine) |eng| {
                _ = model.unloadEngine(eng) catch {};
                m.engine = null;
            }
            model.deinitImage(m.image.?);
            m.image = null;
        }
    }
    if (pool.ctx_pool) |*cp| model.deinitContextPool(cp);
    if (pool.owns_salt_store) salt_cache.deinitStore(pool.salt_store);
    pool.allocator.free(pool.models);
    pool.allocator.destroy(pool);
}

fn matchModelId(entry: *const ModelEntry, query: []const u8) bool {
    if (std.mem.eql(u8, entry.id, query)) return true;
    if (std.mem.eql(u8, entry.alias_basename, query)) return true;
    if (std.mem.eql(u8, entry.cfg.name, query)) return true;
    const base_q = model.model_spec.deriveModelId(query);
    if (std.mem.eql(u8, entry.id, base_q) or std.mem.eql(u8, entry.alias_basename, base_q)) return true;
    return false;
}

fn matchModelIdCaseInsensitive(entry: *const ModelEntry, query: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(entry.id, query)) return true;
    if (std.ascii.eqlIgnoreCase(entry.alias_basename, query)) return true;
    if (std.ascii.eqlIgnoreCase(entry.cfg.name, query)) return true;
    return false;
}

/// Resolves a requested `"model"` field (+ optional `cache_salt` sticky routing when omitted or `"auto"`).
pub fn resolveModel(pool: *ModelPool, requested_opt: ?[]const u8, salt_opt: ?[]const u8) !usize {
    if (requested_opt) |req_raw| {
        const req = std.mem.trim(u8, req_raw, " \t\r\n");
        if (req.len > 0 and !std.ascii.eqlIgnoreCase(req, "auto")) {
            for (pool.models, 0..) |*m, idx| {
                if (matchModelId(m, req)) return idx;
            }
            for (pool.models, 0..) |*m, idx| {
                if (matchModelIdCaseInsensitive(m, req)) return idx;
            }
            if (pool.models.len == 1) return 0; // backwards-compat for single-model OpenAI clients
            return error.ModelNotFound;
        }
    }

    // Sticky cross-model session default: if salt already has a last_model, prefer it!
    var lm_buf: [256]u8 = undefined;
    if (salt_cache.getSessionLastModel(pool.salt_store, salt_opt, &lm_buf)) |lm| {
        for (pool.models, 0..) |*m, idx| {
            if (matchModelId(m, lm)) return idx;
        }
    }

    pool.meta_mu.lock();
    defer pool.meta_mu.unlock();
    for (pool.models, 0..) |*m, idx| {
        if (m.residency == .gpu_resident) return idx;
    }
    return pool.default_model_idx;
}

/// Ensures `target_idx` is GPU-resident (caller holds the partition's `exec_mu`, so no active work runs on overlapping GPUs).
/// Evicts conflicting models' GPU salt contexts to Host RAM, unloads conflicting VRAM, and fast-loads target via parallel DMA!
pub fn activateModelOnPartition(pool: *ModelPool, target_idx: usize) !f64 {
    const target = &pool.models[target_idx];
    if (target.residency == .gpu_resident and target.engine != null) {
        pool.meta_mu.lock();
        target.last_used_ms = std.time.milliTimestamp();
        pool.meta_mu.unlock();
        return 0.0;
    }
    const img = target.image orelse return error.ModelNotSwappable;
    const cp = &(pool.ctx_pool orelse return error.ModelNotSwappable);

    const t0 = std.time.microTimestamp();

    // Unload any GPU-resident model overlapping target's GPUs (preserving its salt contexts in SharedSaltStore!)
    for (pool.models, 0..) |*other, idx| {
        if (idx == target_idx) continue;
        if (other.residency == .gpu_resident and (other.gpu_mask & target.gpu_mask) != 0) {
            pool.meta_mu.lock();
            const eng_opt = other.engine;
            other.engine = null;
            other.residency = .ram_cached;
            other.kv_pages_used = 0;
            other.kv_pages_total = 0;
            pool.meta_mu.unlock();
            if (eng_opt) |eng| {
                _ = try model.unloadEngine(eng);
            }
        }
    }

    const res = try model.materializeEngine(pool.allocator, img, cp, pool.salt_store);
    const total_switch_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t0)) / 1000.0;

    pool.meta_mu.lock();
    target.engine = res.engine;
    target.residency = .gpu_resident;
    target.load_count += 1;
    target.last_load_ms = res.total_ms;
    target.last_dma_ms = res.dma_ms;
    target.max_context_tokens = model.maxContextTokens(res.engine);
    target.kv_pages_used = kv_pool.usedCount(res.engine.salt_mgr.main_kv);
    target.kv_pages_total = res.engine.salt_mgr.main_kv.max_pages;
    target.last_used_ms = std.time.milliTimestamp();
    pool.total_model_switches += 1;
    pool.last_switch_ms = total_switch_ms;
    pool.meta_mu.unlock();

    return total_switch_ms;
}

/// Explicitly unloads a GPU-resident model back to Host RAM (caller holds partition's `exec_mu`).
pub fn unloadModelOnPartition(pool: *ModelPool, target_idx: usize) !usize {
    const target = &pool.models[target_idx];
    if (target.image == null) return error.ModelNotSwappable;
    pool.meta_mu.lock();
    const eng_opt = if (target.residency == .gpu_resident) target.engine else null;
    target.engine = null;
    target.residency = .ram_cached;
    target.kv_pages_used = 0;
    target.kv_pages_total = 0;
    pool.meta_mu.unlock();

    if (eng_opt) |eng| {
        return try model.unloadEngine(eng);
    }
    return 0;
}

pub fn updateModelKvCounters(pool: *ModelPool, model_idx: usize, eng: *const model.Engine) void {
    pool.meta_mu.lock();
    defer pool.meta_mu.unlock();
    const m = &pool.models[model_idx];
    m.kv_pages_used = kv_pool.usedCount(eng.salt_mgr.main_kv);
    m.kv_pages_total = eng.salt_mgr.main_kv.max_pages;
    m.max_context_tokens = model.maxContextTokens(eng);
    m.last_used_ms = std.time.milliTimestamp();
}

pub fn capturePoolSnapshot(pool: *ModelPool) metrics.KvSaltSnapshot {
    pool.meta_mu.lock();
    var gpu_res: usize = 0;
    var ram_cached: usize = 0;
    var max_ctx_tok: usize = 0;
    var kv_used: usize = 0;
    var kv_total: usize = 0;
    for (pool.models) |*m| {
        if (m.residency == .gpu_resident) {
            gpu_res += 1;
            if (m.max_context_tokens > max_ctx_tok) max_ctx_tok = m.max_context_tokens;
            kv_used += m.kv_pages_used;
            kv_total += m.kv_pages_total;
        } else {
            ram_cached += 1;
        }
    }
    if (max_ctx_tok == 0 and pool.models.len > 0) {
        max_ctx_tok = pool.models[pool.default_model_idx].max_context_tokens;
    }
    const n_reg = pool.models.len;
    pool.meta_mu.unlock();

    const store = pool.salt_store;
    store.mu.lock();
    defer store.mu.unlock();

    return .{
        .max_context_tokens = max_ctx_tok,
        .max_contexts = store.max_contexts,
        .active_contexts = store.sessions.count(),
        .gpu_kv_pages_used = kv_used,
        .gpu_kv_pages_total = kv_total,
        .host_ram_used_bytes = store.host_arena.used_bytes,
        .host_ram_capacity_bytes = store.host_arena.capacity,
        .disk_spill_used_bytes = store.disk_used_bytes,
        .salt_evictions_total = store.stats.total_evictions,
        .salt_restores_total = store.stats.total_restores,
        .salt_disk_spills_total = store.stats.total_disk_spills,
        .salt_disk_restores_total = store.stats.total_disk_restores,
        .salt_lru_purges_total = store.stats.total_context_lru_purges,
        .salt_prefix_hits_total = store.stats.salt_prefix_hits,
        .salt_prefix_tokens_saved_total = store.stats.salt_prefix_tokens_saved,
        .models_registered = n_reg,
        .models_gpu_resident = gpu_res,
        .models_ram_cached = ram_cached,
        .cross_model_sessions = store.sessions.count(),
        .cross_model_session_switches_total = store.stats.total_cross_model_switches,
    };
}
