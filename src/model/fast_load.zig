const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const salt_cache = @import("../cache/salt/root.zig");
const types = @import("types.zig");
const host_slab = @import("host_slab.zig");
const host_relocate = @import("host_relocate.zig");
const host_image = @import("host_image.zig");
const init_runtime = @import("init_runtime.zig");
const vision_mod = @import("../vision/root.zig");

pub const MAX_POOL_GPUS: usize = 8;
pub const STAGE_CHUNK_BYTES: usize = 32 * 1024 * 1024; // 32 MiB double-buffered pinned bounce

pub const GpuCtxSlot = struct {
    device_id: i32,
    ctx: *cuda.CudaCtx,
    stage_buf0: *anyopaque,
    stage_buf1: *anyopaque,
};

/// Persistent GPU contexts + reusable double-buffered pinned DMA staging buffers shared across model swaps.
/// Keeping CudaCtx + cuBLAS handles alive eliminates ~500-1000ms CUDA context teardown/init overhead per swap!
pub const GpuContextPool = struct {
    slots: [MAX_POOL_GPUS]GpuCtxSlot = undefined,
    count: usize = 0,
};

pub fn initContextPool(unique_gpu_ids: []const i32) !GpuContextPool {
    var pool = GpuContextPool{};
    errdefer deinitContextPool(&pool);

    for (unique_gpu_ids) |gid| {
        if (findSlot(&pool, gid) != null) continue;
        if (pool.count >= MAX_POOL_GPUS) return error.InvalidGpuCount;

        const ctx = try cuda.init(gid);
        errdefer cuda.destroy(ctx);
        const b0 = try cuda.hostAlloc(STAGE_CHUNK_BYTES);
        errdefer cuda.hostFree(b0);
        const b1 = try cuda.hostAlloc(STAGE_CHUNK_BYTES);
        errdefer cuda.hostFree(b1);

        pool.slots[pool.count] = .{
            .device_id = gid,
            .ctx = ctx,
            .stage_buf0 = b0,
            .stage_buf1 = b1,
        };
        pool.count += 1;
    }
    return pool;
}

pub fn deinitContextPool(pool: *GpuContextPool) void {
    for (0..pool.count) |i| {
        cuda.hostFree(pool.slots[i].stage_buf1);
        cuda.hostFree(pool.slots[i].stage_buf0);
        cuda.destroy(pool.slots[i].ctx);
    }
    pool.count = 0;
}

pub fn findSlot(pool: *GpuContextPool, device_id: i32) ?*GpuCtxSlot {
    for (0..pool.count) |i| {
        if (pool.slots[i].device_id == device_id) return &pool.slots[i];
    }
    return null;
}

const StageDmaJob = struct {
    slot: *GpuCtxSlot,
    dst_dev: *anyopaque,
    slab: *const host_slab.HostWeightSlab,
    err: ?anyerror = null,
};

fn runStageDma(job: *StageDmaJob) void {
    if (job.slab.used == 0) return;
    if (job.slab.pinned) {
        cuda.dmaH2DAsync(job.slot.ctx, job.dst_dev, @ptrCast(job.slab.ptr), job.slab.used) catch |e| {
            job.err = e;
            return;
        };
        cuda.dmaSync(job.slot.ctx) catch |e| {
            job.err = e;
            return;
        };
    } else {
        cuda.h2dStaged(
            job.slot.ctx,
            job.dst_dev,
            @ptrCast(job.slab.ptr),
            job.slab.used,
            job.slot.stage_buf0,
            job.slot.stage_buf1,
            STAGE_CHUNK_BYTES,
        ) catch |e| {
            job.err = e;
            return;
        };
    }
}

pub const MaterializeResult = struct {
    engine: *types.Engine,
    dma_ms: f64,
    total_ms: f64,
};

/// Rapidly materializes a GPU-ready Engine from a pre-baked Host-RAM `HostModelImage`:
///   1) Allocates per-stage VRAM weight slabs
///   2) Streams all stages in parallel across GPUs via double-buffered pinned DMA (100% PCIe line rate)
///   3) Relocates pre-baked weight pointers in <0.1ms (zero parsing/quantization/stacking!)
///   4) Allocates KV/Scratch, attaches to global `SharedSaltStore`, and pre-warms CUDA Graphs
pub fn materializeEngine(
    allocator: std.mem.Allocator,
    image: *const host_image.HostModelImage,
    ctx_pool: *GpuContextPool,
    shared_salt_store: *salt_cache.SharedSaltStore,
) !MaterializeResult {
    const t0 = std.time.microTimestamp();
    const n_stages = image.n_stages;
    const gpu_ids = image.gpu_ids[0..n_stages];

    const self = try allocator.create(types.Engine);
    errdefer allocator.destroy(self);

    var slots: [types.MAX_GPUS]*GpuCtxSlot = undefined;
    var cuda_ctxs: [types.MAX_GPUS]*cuda.CudaCtx = undefined;
    for (0..n_stages) |s| {
        slots[s] = findSlot(ctx_pool, gpu_ids[s]) orelse return error.CudaInitFailed;
        cuda_ctxs[s] = slots[s].ctx;
    }

    var w_devs: [types.MAX_GPUS][*]u8 = undefined;
    var w_bytes: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var n_alloc_slabs: usize = 0;
    errdefer {
        for (0..n_alloc_slabs) |s| cuda.freeOn(gpu_ids[s], @ptrCast(w_devs[s]));
    }
    for (0..n_stages) |s| {
        const bytes = @max(image.host_slabs[s].used, 4096);
        const raw = try cuda.mallocOn(gpu_ids[s], bytes);
        w_devs[s] = @ptrCast(raw);
        w_bytes[s] = image.host_slabs[s].used;
        n_alloc_slabs = s + 1;
    }

    // Parallel multi-GPU DMA transfer from pre-baked Host RAM slabs -> GPU VRAM!
    const t_dma0 = std.time.microTimestamp();
    var jobs: [types.MAX_GPUS]StageDmaJob = undefined;
    for (0..n_stages) |s| {
        jobs[s] = .{
            .slot = slots[s],
            .dst_dev = @ptrCast(w_devs[s]),
            .slab = &image.host_slabs[s],
        };
    }
    if (n_stages == 1) {
        runStageDma(&jobs[0]);
    } else {
        var threads: [types.MAX_GPUS]?std.Thread = .{null} ** types.MAX_GPUS;
        for (0..n_stages) |s| {
            threads[s] = std.Thread.spawn(.{}, runStageDma, .{&jobs[s]}) catch blk: {
                runStageDma(&jobs[s]);
                break :blk null;
            };
        }
        for (0..n_stages) |s| {
            if (threads[s]) |th| th.join();
        }
    }
    for (0..n_stages) |s| {
        if (jobs[s].err) |e| return e;
    }
    const dma_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t_dma0)) / 1000.0;

    // Relocate pre-baked template pointers from HostWeightSlab -> GPU VRAM addresses
    const layers = try allocator.alloc(types.LayerWeights, image.layers.len);
    errdefer allocator.free(layers);

    var host_bases: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    var dev_bases: [types.MAX_GPUS]usize = .{0} ** types.MAX_GPUS;
    for (0..n_stages) |s| {
        host_bases[s] = @intFromPtr(image.host_slabs[s].ptr);
        dev_bases[s] = @intFromPtr(w_devs[s]);
        const r = image.stage_ranges[s];
        for (r.start..r.end) |il| {
            layers[il] = host_relocate.relocateLayer(
                image.layers[il],
                image.cfg.is_qwen4,
                host_bases[s],
                image.host_slabs[s].used,
                dev_bases[s],
            );
        }
    }

    const last_s = n_stages - 1;
    const token_embd = if (image.token_embd) |te|
        host_relocate.relocateTensor(te, host_bases[0], image.host_slabs[0].used, dev_bases[0])
    else
        null;
    const mtp_token_embd = if (image.mtp_token_embd) |te|
        host_relocate.relocateTensor(te, host_bases[last_s], image.host_slabs[last_s].used, dev_bases[last_s])
    else
        null;
    const output_norm = if (image.output_norm) |on|
        host_relocate.relocateF32(on, host_bases[last_s], image.host_slabs[last_s].used, dev_bases[last_s])
    else
        null;
    const trunk_hc_mixer = if (image.cfg.is_qwen4)
        host_relocate.relocateHyperConn(image.trunk_hc_mixer, host_bases[last_s], image.host_slabs[last_s].used, dev_bases[last_s])
    else
        types.HyperConnWeights{};
    const output_lm_head = host_relocate.relocateTensor(image.output_lm_head, host_bases[last_s], image.host_slabs[last_s].used, dev_bases[last_s]);
    const mtp_lm_head_q4 = if (image.mtp_lm_head_q4) |q4|
        host_relocate.relocateInt4Head(q4, host_bases[last_s], image.host_slabs[last_s].used, dev_bases[last_s])
    else
        null;
    const ple = if (image.ple.present)
        host_relocate.relocatePle(image.ple, host_bases[image.ple_stage], image.host_slabs[image.ple_stage].used, dev_bases[image.ple_stage])
    else
        types.PleWeights{};
    const mtp = if (image.mtp.present)
        host_relocate.relocateMtp(image.mtp, host_bases[last_s], image.host_slabs[last_s].used, dev_bases[last_s])
    else
        types.MtpWeights{};

    var opts = image.opts;
    opts.shared_salt_store = shared_salt_store;
    opts.model_id = image.id;
    opts.owns_cuda_ctxs = false;
    opts.owns_ple_shards = false;

    var vision_w = vision_mod.VisionWeights{};
    errdefer if (vision_w.present) vision_mod.loader.deinitVisionWeights(&vision_w);
    if (!opts.disable_vision) {
        if (image.st_opt) |*st_ref| {
            const vis_cfg = vision_mod.config.loadVisionConfigFromDir(allocator, st_ref.dir_path);
            if (vis_cfg.present) {
                vision_w = try vision_mod.loader.loadVisionWeights(allocator, st_ref, cuda_ctxs[0], gpu_ids[0], vis_cfg);
            }
        }
    }

    const eng = try init_runtime.finishInit(
        self,
        allocator,
        image.cfg,
        gpu_ids,
        cuda_ctxs[0..n_stages],
        image.stage_ranges[0..n_stages],
        w_devs[0..n_stages],
        w_bytes[0..n_stages],
        image.stage_attn_cnt[0..n_stages],
        image.stage_recr_cnt[0..n_stages],
        image.stage_qsa_cnt[0..n_stages],
        token_embd,
        mtp_token_embd,
        image.host_embed_bf16,
        output_norm,
        trunk_hc_mixer,
        output_lm_head,
        mtp_lm_head_q4,
        ple,
        .{},
        .{},
        vision_w,
        layers,
        mtp,
        image.gdn_head_grouped,
        image.is_fp8_model,
        opts,
    );

    const total_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t0)) / 1000.0;
    const gb = @as(f64, @floatFromInt(image.total_weight_bytes)) / (1024.0 * 1024.0 * 1024.0);
    const gbps = if (dma_ms > 0.0) gb * 1000.0 / dma_ms else 0.0;
    std.debug.print("[ORLM] Fast-loaded {s} from Host RAM -> GPU(s): {d:.2}GB DMA={d:.1}ms ({d:.2} GB/s), total={d:.1}ms\n", .{
        image.id, gb, dma_ms, gbps, total_ms,
    });
    return .{
        .engine = eng,
        .dma_ms = dma_ms,
        .total_ms = total_ms,
    };
}

/// Evicts all GPU-resident salt contexts for this model into the shared cross-model Host RAM Arena,
/// then releases GPU VRAM while keeping persistent CUDA contexts and the HostModelImage intact!
pub fn unloadEngine(eng: *types.Engine) !usize {
    const t0 = std.time.microTimestamp();
    const evicted = try salt_cache.evictAllGpuContexts(&eng.salt_mgr);
    const model_name = eng.cfg.name;
    init_runtime.deinit(eng);
    const dt_ms = @as(f64, @floatFromInt(std.time.microTimestamp() - t0)) / 1000.0;
    std.debug.print("[ORLM] Unloaded {s} from GPU in {d:.1}ms (preserved {d} salt contexts in Host RAM)\n", .{
        model_name, dt_ms, evicted,
    });
    return evicted;
}
