const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const salt_cache = @import("../cache/salt/root.zig");
const types = @import("types.zig");
const ops = @import("ops.zig");
const trunk = @import("trunk.zig");
const global_loop = @import("global_loop.zig");

fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

/// Run exact ORLM prefill for `tokens` (0..T) and dump hidden state `H_{stop_layer}` [T, hc_dim] in FP16
/// plus optionally the final row's logits [vocab_size] in F32 for exact PyTorch numerical parity verification!
pub fn runDumpHiddenFile(
    self: *types.Engine,
    allocator: std.mem.Allocator,
    in_path: []const u8,
    out_path: []const u8,
    stop_layer: usize,
    dump_ref_logits_path: ?[]const u8,
) !void {
    const raw = try std.fs.cwd().readFileAlloc(allocator, in_path, 256 * 1024 * 1024);
    defer allocator.free(raw);

    // Input binary format: u32 n_samples; then for each sample: u32 seq_len, i32[seq_len] tokens.
    if (raw.len < 4) return error.InvalidDumpInput;
    const n_samples: usize = std.mem.readInt(u32, raw[0..4], .little);
    var pos_in: usize = 4;

    const out_file = try std.fs.cwd().createFile(out_path, .{});
    defer out_file.close();
    var bw = std.io.bufferedWriter(out_file.writer());
    const w = bw.writer();

    const hc_dim: usize = gguf.hcDim(self.cfg);
    try w.writeInt(u32, @intCast(n_samples), .little);
    try w.writeInt(u32, @intCast(hc_dim), .little);

    // Find which stage owns `stop_layer` (we capture right before layer `stop_layer` enters!)
    var capture_stage: usize = 0;
    for (self.stages, 0..) |st, s_idx| {
        if (stop_layer == st.layer_end) {
            capture_stage = s_idx;
            break;
        }
        if (stop_layer >= st.layer_start and stop_layer < st.layer_end) {
            capture_stage = s_idx;
            break;
        }
    }
    const single_stage_mid = (self.stages.len == 1 and stop_layer > 0 and stop_layer < self.cfg.block_count);
    const need_exact_boundary = single_stage_mid or (self.stages[capture_stage].layer_end == stop_layer);
    if (!need_exact_boundary) {
        std.debug.print("[ORLM dump-hidden] Note: stop_layer={d} must match stage[0].layer_end ({d})\n", .{ stop_layer, self.stages[0].layer_end });
        return error.DumpLayerNotStageBoundary;
    }

    const h_f32 = try allocator.alloc(f32, types.MAX_PREFILL_CHUNK * hc_dim);
    defer allocator.free(h_f32);
    const h_f16 = try allocator.alloc(u16, types.MAX_PREFILL_CHUNK * hc_dim);
    defer allocator.free(h_f16);

    const t0 = std.time.milliTimestamp();
    var total_toks: usize = 0;
    for (0..n_samples) |si| {
        if (pos_in + 4 > raw.len) return error.InvalidDumpInput;
        const seq_len: usize = std.mem.readInt(u32, raw[pos_in..][0..4], .little);
        pos_in += 4;
        if (pos_in + seq_len * 4 > raw.len) return error.InvalidDumpInput;
        const toks: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, raw[pos_in .. pos_in + seq_len * 4]));
        pos_in += seq_len * 4;

        const ctx = try salt_cache.acquireForRequest(&self.salt_mgr, null, toks);
        defer salt_cache.finishRequest(&self.salt_mgr, ctx);
        try salt_cache.resetContext(&self.salt_mgr, ctx);
        try salt_cache.ensurePagesForTokens(&self.salt_mgr, ctx, seq_len + 16);
        try ops.uploadPageTable(self, ctx);

        try w.writeInt(u32, @intCast(seq_len), .little);
        const want_logits = (si == 0 and dump_ref_logits_path != null);

        var off: usize = 0;
        while (off < seq_len) {
            const clen: usize = @min(types.MAX_PREFILL_CHUNK, seq_len - off);
            const is_last_chunk = (off + clen == seq_len);
            const chunk = toks[off .. off + clen];

            const st0 = &self.stages[0];
            if (single_stage_mid) {
                const orig_start = st0.layer_start;
                const orig_end = st0.layer_end;
                defer {
                    st0.layer_start = orig_start;
                    st0.layer_end = orig_end;
                }
                cuda.bindThread(st0.cuda_ctx);
                try ops.embedLookup(self, st0, chunk, if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur, false);
                st0.layer_start = 0;
                st0.layer_end = stop_layer;
                try trunk.enqueueTrunkStage(self, st0, 0, ctx, 0, chunk, off, null, null, 1, false, 0, false, 0, 0, 0, false, -1, null);
                try cuda.d2h(st0.cuda_ctx, @ptrCast(h_f32.ptr), @ptrCast(st0.d_x_cur), clen * hc_dim * @sizeOf(f32));
                for (0..clen * hc_dim) |k| h_f16[k] = f32ToF16Bits(h_f32[k]);
                try w.writeAll(std.mem.sliceAsBytes(h_f16[0 .. clen * hc_dim]));
                if (want_logits) {
                    st0.layer_start = stop_layer;
                    st0.layer_end = orig_end;
                    const cl_rows: usize = if (is_last_chunk) 1 else 0;
                    try trunk.enqueueTrunkStage(self, st0, 0, ctx, 0, chunk, off, null, null, 1, false, cl_rows, false, 0, 0, 0, false, -1, null);
                }
            } else if (self.parallel_mode == .tp or self.stages.len == 1) {
                const cl_rows: usize = if (want_logits and is_last_chunk) 1 else 0;
                try trunk.forwardTrunk(self, ctx, chunk, off, cl_rows, false, 0, 0, 0);
                cuda.bindThread(st0.cuda_ctx);
                try cuda.d2h(st0.cuda_ctx, @ptrCast(h_f32.ptr), @ptrCast(st0.d_x_cur), clen * hc_dim * @sizeOf(f32));
                for (0..clen * hc_dim) |k| h_f16[k] = f32ToF16Bits(h_f32[k]);
                try w.writeAll(std.mem.sliceAsBytes(h_f16[0 .. clen * hc_dim]));
            } else {
                cuda.bindThread(st0.cuda_ctx);
                try ops.embedLookup(self, st0, chunk, if (self.cfg.is_qwen4) st0.d_hc_sub else st0.d_x_cur, false);
                try trunk.enqueueTrunkStage(self, st0, 0, ctx, 0, chunk, off, null, null, 1, false, 0, false, 0, 0, 0, false, -1, null);
                try cuda.d2h(st0.cuda_ctx, @ptrCast(h_f32.ptr), @ptrCast(st0.d_x_cur), clen * hc_dim * @sizeOf(f32));
                for (0..clen * hc_dim) |k| h_f16[k] = f32ToF16Bits(h_f32[k]);
                try w.writeAll(std.mem.sliceAsBytes(h_f16[0 .. clen * hc_dim]));
                if (want_logits) {
                    for (1..self.stages.len) |s_idx| {
                        const prev = &self.stages[s_idx - 1];
                        const cur = &self.stages[s_idx];
                        cuda.bindThread(cur.cuda_ctx);
                        try cuda.p2pCopy(cur.cuda_ctx, @ptrCast(cur.d_x_cur), prev.cuda_ctx, @ptrCast(prev.d_x_cur), clen * hc_dim * @sizeOf(f32));
                        const cl_rows: usize = if (cur.is_last and is_last_chunk) 1 else 0;
                        try trunk.enqueueTrunkStage(self, cur, s_idx, ctx, 0, chunk, off, null, null, 1, false, cl_rows, false, 0, 0, 0, false, -1, null);
                    }
                }
            }

            try ctx.tokens.appendSlice(chunk);
            off += clen;
        }

        if (want_logits) {
            const last_st = &self.stages[self.stages.len - 1];
            cuda.bindThread(last_st.cuda_ctx);
            try ops.readLogitsRow(self, 0, self.h_logits);
            const lf = try std.fs.cwd().createFile(dump_ref_logits_path.?, .{});
            defer lf.close();
            try lf.writeAll(std.mem.sliceAsBytes(self.h_logits));
            std.debug.print("[ORLM dump-hidden] Wrote sample-0 reference logits ({d} floats) -> {s}\n", .{ self.cfg.vocab_size, dump_ref_logits_path.? });
            if (self.global_loop.present) {
                // Use deterministic prompt_len = seq_len / 2 for sample-0 Pass-2 Prompt-Bias Dual Parity verification!
                try global_loop.runGlobalContextReview(
                    self,
                    last_st,
                    0,
                    seq_len - 1,
                    @max(@as(usize, 1), seq_len / 2),
                    last_st.d_global_h20_batch,
                    last_st.d_global_h40_batch,
                    0,
                    1,
                );
                try ops.readLogitsRow(self, 0, self.h_logits);
                const gpath = try std.fmt.allocPrint(allocator, "{s}.global", .{dump_ref_logits_path.?});
                defer allocator.free(gpath);
                const gf = try std.fs.cwd().createFile(gpath, .{});
                defer gf.close();
                try gf.writeAll(std.mem.sliceAsBytes(self.h_logits));
                std.debug.print("[ORLM dump-hidden] Wrote sample-0 Pass-2 Global Review logits -> {s}\n", .{gpath});
            }
        }

        total_toks += seq_len;
        if ((si + 1) % 50 == 0 or si + 1 == n_samples) {
            const dt_s = @as(f64, @floatFromInt(std.time.milliTimestamp() - t0)) / 1000.0;
            std.debug.print("[ORLM dump-hidden] {d}/{d} samples ({d} toks, {d:.1} tok/s)\n", .{
                si + 1, n_samples, total_toks, @as(f64, @floatFromInt(total_toks)) / @max(dt_s, 0.001),
            });
        }
    }
    try bw.flush();
}
