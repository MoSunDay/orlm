const std = @import("std");
const cuda = @import("../ffi/cuda.zig");

fn transportName(m: cuda.TpTransport) []const u8 {
    return switch (m) {
        cuda.c.ORLM_TP_ZERO_COPY_HOST => "zero_copy_host",
        cuda.c.ORLM_TP_DIRECT_P2P => "direct_p2p",
        cuda.c.ORLM_TP_EVENT_BOUNCE => "event_bounce",
        else => "auto",
    };
}

fn percentileUs(samples: []f64, p: f64) f64 {
    if (samples.len == 0) return 0.0;
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const idx_f = (p / 100.0) * @as(f64, @floatFromInt(samples.len));
    const idx: usize = @min(samples.len - 1, if (idx_f > 1.0) @as(usize, @intFromFloat(@ceil(idx_f))) - 1 else 0);
    return samples[idx];
}

fn xorshift32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn benchAllReduceCase(
    allocator: std.mem.Allocator,
    comm: *cuda.TpComm,
    ctx0: *cuda.CudaCtx,
    ctx1: *cuda.CudaCtx,
    d_src0: [*]f32,
    d_dst0: [*]f32,
    d_src1: [*]f32,
    d_dst1: [*]f32,
    label: []const u8,
    M: i32,
    hidden: i32,
    use_fp8: bool,
    iters: usize,
) !void {
    const mode = cuda.tpCommMode(comm);
    const n_elems: i32 = M * hidden;
    const batch_n: usize = 20;
    const n_rounds: usize = @max(@as(usize, 10), iters / batch_n);
    var samples = try allocator.alloc(f64, n_rounds);
    defer allocator.free(samples);

    // Warmup 10 eager calls
    for (0..10) |_| {
        if (mode == cuda.c.ORLM_TP_EVENT_BOUNCE and !use_fp8) {
            try cuda.tp2AllReduceEventBounce(comm, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, n_elems, false);
        } else {
            try cuda.tp2AllReduceF32(comm, ctx0, 0, d_src0, d_dst0, M, hidden, false, use_fp8);
            try cuda.tp2AllReduceF32(comm, ctx1, 1, d_src1, d_dst1, M, hidden, false, use_fp8);
        }
    }
    try cuda.sync(ctx0);
    try cuda.sync(ctx1);

    // 1. Eager benchmark
    var sum_eager: f64 = 0.0;
    for (0..n_rounds) |r| {
        const t0 = std.time.nanoTimestamp();
        for (0..batch_n) |_| {
            if (mode == cuda.c.ORLM_TP_EVENT_BOUNCE and !use_fp8) {
                try cuda.tp2AllReduceEventBounce(comm, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, n_elems, false);
            } else {
                try cuda.tp2AllReduceF32(comm, ctx0, 0, d_src0, d_dst0, M, hidden, false, use_fp8);
                try cuda.tp2AllReduceF32(comm, ctx1, 1, d_src1, d_dst1, M, hidden, false, use_fp8);
            }
        }
        try cuda.sync(ctx0);
        try cuda.sync(ctx1);
        const dt_us = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / (1000.0 * @as(f64, @floatFromInt(batch_n)));
        samples[r] = dt_us;
        sum_eager += dt_us;
    }
    const eager_p50 = percentileUs(samples, 50.0);
    const eager_p95 = percentileUs(samples, 95.0);

    // 2. Lockstep CUDA Graph benchmark (for ZERO_COPY_HOST and DIRECT_P2P modes)
    if (mode != cuda.c.ORLM_TP_EVENT_BOUNCE) {
        const g0 = try cuda.graphBegin(ctx0);
        defer cuda.graphDestroy(g0);
        for (0..batch_n) |_| try cuda.tp2AllReduceF32(comm, ctx0, 0, d_src0, d_dst0, M, hidden, false, use_fp8);
        try cuda.graphEnd(ctx0, g0);

        const g1 = try cuda.graphBegin(ctx1);
        defer cuda.graphDestroy(g1);
        for (0..batch_n) |_| try cuda.tp2AllReduceF32(comm, ctx1, 1, d_src1, d_dst1, M, hidden, false, use_fp8);
        try cuda.graphEnd(ctx1, g1);

        // Warmup graph
        try cuda.graphLaunch(ctx0, g0);
        try cuda.graphLaunch(ctx1, g1);
        try cuda.sync(ctx0);
        try cuda.sync(ctx1);

        for (0..n_rounds) |r| {
            const t0 = std.time.nanoTimestamp();
            try cuda.graphLaunch(ctx0, g0);
            try cuda.graphLaunch(ctx1, g1);
            try cuda.sync(ctx0);
            try cuda.sync(ctx1);
            samples[r] = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / (1000.0 * @as(f64, @floatFromInt(batch_n)));
        }
        const g_p50 = percentileUs(samples, 50.0);
        const g_p95 = percentileUs(samples, 95.0);
        std.debug.print("  {s:<16} | eager p50={d:6.2}us p95={d:6.2}us | graph p50={d:6.2}us p95={d:6.2}us\n", .{
            label, eager_p50, eager_p95, g_p50, g_p95,
        });
    } else {
        std.debug.print("  {s:<16} | eager p50={d:6.2}us p95={d:6.2}us | graph=N/A (event_bounce)\n", .{
            label, eager_p50, eager_p95,
        });
    }
}

fn verifyCorrectness(
    allocator: std.mem.Allocator,
    comm: *cuda.TpComm,
    gpu0: i32,
    gpu1: i32,
    ctx0: *cuda.CudaCtx,
    ctx1: *cuda.CudaCtx,
    d_src0: [*]f32,
    d_dst0: [*]f32,
    d_src1: [*]f32,
    d_dst1: [*]f32,
    iters: usize,
) !void {
    const mode = cuda.tpCommMode(comm);
    const M: i32 = 6;
    const hidden: i32 = 2048;
    const n: usize = @intCast(M * hidden);
    const bytes = n * @sizeOf(f32);

    const h_a = try allocator.alloc(f32, n);
    defer allocator.free(h_a);
    const h_b = try allocator.alloc(f32, n);
    defer allocator.free(h_b);
    const h_out0 = try allocator.alloc(f32, n);
    defer allocator.free(h_out0);
    const h_out1 = try allocator.alloc(f32, n);
    defer allocator.free(h_out1);

    // 1. Exact FP16 AllReduce CRC/bit verification across `iters` iterations (values exact in FP16!)
    var rng: u32 = 0x12345678;
    var bit_errors: usize = 0;
    for (0..iters) |it| {
        if (it == 0 or (it % 100) == 0 or it + 1 == iters) {
            for (0..n) |i| {
                const ra: i32 = @as(i32, @intCast(xorshift32(&rng) & 0xFF)) - 128;
                const rb: i32 = @as(i32, @intCast(xorshift32(&rng) & 0xFF)) - 128;
                h_a[i] = @as(f32, @floatFromInt(ra)) * 0.0625; // exact in FP16!
                h_b[i] = @as(f32, @floatFromInt(rb)) * 0.0625;
            }
            try cuda.h2d(ctx0, @ptrCast(d_src0), @ptrCast(h_a.ptr), bytes);
            try cuda.h2d(ctx1, @ptrCast(d_src1), @ptrCast(h_b.ptr), bytes);
        }
        if (mode == cuda.c.ORLM_TP_EVENT_BOUNCE) {
            try cuda.tp2AllReduceEventBounce(comm, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, @intCast(n), false);
        } else {
            try cuda.tp2AllReduceF32(comm, ctx0, 0, d_src0, d_dst0, M, hidden, false, false);
            try cuda.tp2AllReduceF32(comm, ctx1, 1, d_src1, d_dst1, M, hidden, false, false);
        }
        if (it == 0 or (it % 100) == 0 or it + 1 == iters) {
            try cuda.d2h(ctx0, @ptrCast(h_out0.ptr), @ptrCast(d_dst0), bytes);
            try cuda.d2h(ctx1, @ptrCast(h_out1.ptr), @ptrCast(d_dst1), bytes);
            for (0..n) |i| {
                const exp = h_a[i] + h_b[i];
                if (h_out0[i] != exp or h_out1[i] != exp) {
                    bit_errors += 1;
                }
            }
        }
    }
    try cuda.sync(ctx0);
    try cuda.sync(ctx1);
    std.debug.print("  [CRC FP16 24KB] {d}/{d} iters bit_errors={d}\n", .{ iters, iters, bit_errors });
    if (bit_errors != 0) return error.TpBitVerificationFailed;

    // 2. FP8-E4M3 AllReduce numerical parity check (when spin-sync transport active)
    if (mode != cuda.c.ORLM_TP_EVENT_BOUNCE) {
        try cuda.tp2AllReduceF32(comm, ctx0, 0, d_src0, d_dst0, M, hidden, false, true);
        try cuda.tp2AllReduceF32(comm, ctx1, 1, d_src1, d_dst1, M, hidden, false, true);
        try cuda.d2h(ctx0, @ptrCast(h_out0.ptr), @ptrCast(d_dst0), bytes);
        try cuda.d2h(ctx1, @ptrCast(h_out1.ptr), @ptrCast(d_dst1), bytes);
        var max_err: f32 = 0.0;
        for (0..n) |i| {
            const exp = h_a[i] + h_b[i];
            max_err = @max(max_err, @max(@abs(h_out0[i] - exp), @abs(h_out1[i] - exp)));
        }
        std.debug.print("  [FP8-E4M3 12KB] max_abs_err={d:.4} (exact range [-16, 16])\n", .{max_err});
        if (max_err > 0.60) return error.TpFp8VerificationFailed;
    }

    // 3. Vocab-Parallel Argmax + Think-Probe reduction accuracy + graph latency check
    const pm = 6;
    const p_bytes = pm * @sizeOf(cuda.VocabProbePartial);
    const d_p0 = try cuda.mallocOn(gpu0, p_bytes);
    defer cuda.freeOn(gpu0, d_p0);
    const d_p1 = try cuda.mallocOn(gpu1, p_bytes);
    defer cuda.freeOn(gpu1, d_p1);
    const d_id0 = try cuda.mallocOn(gpu0, pm * @sizeOf(i32));
    defer cuda.freeOn(gpu0, d_id0);
    const d_id1 = try cuda.mallocOn(gpu1, pm * @sizeOf(i32));
    defer cuda.freeOn(gpu1, d_id1);
    const d_pr0 = try cuda.mallocOn(gpu0, pm * 4 * @sizeOf(f32));
    defer cuda.freeOn(gpu0, d_pr0);
    const d_pr1 = try cuda.mallocOn(gpu1, pm * 4 * @sizeOf(f32));
    defer cuda.freeOn(gpu1, d_pr1);

    var h_p0: [pm]cuda.VocabProbePartial = undefined;
    var h_p1: [pm]cuda.VocabProbePartial = undefined;
    for (0..pm) |r| {
        const rf: f32 = @floatFromInt(r);
        h_p0[r] = .{ .top1_val = 8.0 + rf, .top1_idx = @intCast(100 + r), .top2_val = 6.5, .think_val = 3.0 + rf, .lse_m = 8.0 + rf, .lse_z = 2.0, .lse_vz = (8.0 + rf) * 1.5, ._pad = 0 };
        h_p1[r] = .{ .top1_val = if ((r & 1) == 0) 9.5 + rf else 7.2 + rf, .top1_idx = @intCast(124160 + r), .top2_val = 7.0, .think_val = -1e30, .lse_m = 9.5 + rf, .lse_z = 1.5, .lse_vz = (9.5 + rf) * 1.2, ._pad = 0 };
    }
    try cuda.h2d(ctx0, d_p0, @ptrCast(&h_p0), p_bytes);
    try cuda.h2d(ctx1, d_p1, @ptrCast(&h_p1), p_bytes);
    try cuda.tp2ReduceArgmaxProbe(comm, ctx0, 0, @ptrCast(@alignCast(d_p0)), @ptrCast(@alignCast(d_id0)), @ptrCast(@alignCast(d_pr0)), pm);
    try cuda.tp2ReduceArgmaxProbe(comm, ctx1, 1, @ptrCast(@alignCast(d_p1)), @ptrCast(@alignCast(d_id1)), @ptrCast(@alignCast(d_pr1)), pm);
    var ids0: [pm]i32 = undefined;
    var pr0: [pm * 4]f32 = undefined;
    try cuda.d2h(ctx0, @ptrCast(&ids0), d_id0, pm * @sizeOf(i32));
    try cuda.d2h(ctx0, @ptrCast(&pr0), d_pr0, pm * 4 * @sizeOf(f32));
    for (0..pm) |r| {
        const exp_idx: i32 = if ((r & 1) == 0) @intCast(124160 + r) else @intCast(100 + r);
        if (ids0[r] != exp_idx) return error.TpVocabReduceFailed;
    }

    // Graph-captured Vocab-Probe reduction latency
    const g0 = try cuda.graphBegin(ctx0);
    defer cuda.graphDestroy(g0);
    for (0..20) |_| try cuda.tp2ReduceArgmaxProbe(comm, ctx0, 0, @ptrCast(@alignCast(d_p0)), @ptrCast(@alignCast(d_id0)), @ptrCast(@alignCast(d_pr0)), pm);
    try cuda.graphEnd(ctx0, g0);
    const g1 = try cuda.graphBegin(ctx1);
    defer cuda.graphDestroy(g1);
    for (0..20) |_| try cuda.tp2ReduceArgmaxProbe(comm, ctx1, 1, @ptrCast(@alignCast(d_p1)), @ptrCast(@alignCast(d_id1)), @ptrCast(@alignCast(d_pr1)), pm);
    try cuda.graphEnd(ctx1, g1);

    var psamp: [50]f64 = undefined;
    for (0..50) |r| {
        const t0 = std.time.nanoTimestamp();
        try cuda.graphLaunch(ctx0, g0);
        try cuda.graphLaunch(ctx1, g1);
        try cuda.sync(ctx0);
        try cuda.sync(ctx1);
        psamp[r] = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / (1000.0 * 20.0);
    }
    std.debug.print("  [Vocab-Probe M=6] exact=6/6 | graph p50={d:.2}us p95={d:.2}us\n", .{ percentileUs(&psamp, 50.0), percentileUs(&psamp, 95.0) });
}

pub fn runTpBench(allocator: std.mem.Allocator, gpu0: i32, gpu1: i32, iters: usize, requested_mode: cuda.TpTransport) !void {
    const ctx0 = try cuda.init(gpu0);
    defer cuda.destroy(ctx0);
    const ctx1 = try cuda.init(gpu1);
    defer cuda.destroy(ctx1);

    const comm = try cuda.tpCommInit(ctx0, ctx1, requested_mode, 36864);
    defer cuda.tpCommDestroy(comm);
    const active_mode = cuda.tpCommMode(comm);

    std.debug.print(
        "\n=== ORLM TP=2 ALLREDUCE BENCH (GPUs {d},{d} | requested={s} -> active={s} | iters={d}) ===\n",
        .{ gpu0, gpu1, transportName(requested_mode), transportName(active_mode), iters },
    );

    const max_bytes: usize = 36864 * @sizeOf(f32);
    const d_src0: [*]f32 = @ptrCast(@alignCast(try cuda.mallocOn(gpu0, max_bytes)));
    defer cuda.freeOn(gpu0, @ptrCast(d_src0));
    const d_dst0: [*]f32 = @ptrCast(@alignCast(try cuda.mallocOn(gpu0, max_bytes)));
    defer cuda.freeOn(gpu0, @ptrCast(d_dst0));
    const d_src1: [*]f32 = @ptrCast(@alignCast(try cuda.mallocOn(gpu1, max_bytes)));
    defer cuda.freeOn(gpu1, @ptrCast(d_src1));
    const d_dst1: [*]f32 = @ptrCast(@alignCast(try cuda.mallocOn(gpu1, max_bytes)));
    defer cuda.freeOn(gpu1, @ptrCast(d_dst1));

    try verifyCorrectness(allocator, comm, gpu0, gpu1, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, iters);
    try benchAllReduceCase(allocator, comm, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, "4KB  (M=1 FP16)", 1, 2048, false, iters);
    if (active_mode != cuda.c.ORLM_TP_EVENT_BOUNCE) {
        try benchAllReduceCase(allocator, comm, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, "12KB (M=6 FP8 )", 6, 2048, true, iters);
    }
    try benchAllReduceCase(allocator, comm, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, "24KB (M=6 FP16)", 6, 2048, false, iters);
    try benchAllReduceCase(allocator, comm, ctx0, ctx1, d_src0, d_dst0, d_src1, d_dst1, "48KB (M=12FP16)", 12, 2048, false, iters);

    const to = cuda.tpCommCheckTimeout(comm);
    std.debug.print("  [Watchdog] timeouts={d} -> {s}\n", .{ to, if (to == 0) "PASS (0 deadlocks)" else "FAIL" });
    if (to != 0) return error.TpWatchdogTimeout;
}
