const std = @import("std");
const safetensors = @import("../format/safetensors.zig");
const cuda = @import("../ffi/cuda.zig");
const salt_cache = @import("../cache/salt/root.zig");
const sampler = @import("../sampling/sampler.zig");
const types = @import("types.zig");

const PleLookupWork = struct {
    ple: *const types.PleWeights,
    hist: []const i32,
    toks: []const i32,
    pos_start: usize,
    eos: i64,
    ple_dim: usize,
    head_dim: usize,
    out: []f32,
    m0: usize,
    m1: usize,
};

fn runPleLookupWork(w: PleLookupWork) void {
    const mult = w.ple.layer_multipliers;
    for (w.m0..w.m1) |m| {
        const t2: i64 = @intCast(w.toks[m]);
        const t1: i64 = if (m >= 1)
            @intCast(w.toks[m - 1])
        else if (w.pos_start >= 1)
            @intCast(w.hist[w.pos_start - 1])
        else
            w.eos;
        const t0: i64 = if (m >= 2)
            @intCast(w.toks[m - 2])
        else if (w.pos_start + m >= 2)
            @intCast(w.hist[w.pos_start + m - 2])
        else
            w.eos;

        const prev1: i64 = if (t1 == w.eos) w.eos else t1;
        const prev2: i64 = if (t0 == w.eos or t1 == w.eos) w.eos else t0;
        const mix2: i64 = (t2 * mult[0]) ^ (prev1 * mult[1]);
        const mix3: i64 = mix2 ^ (prev2 * mult[2]);

        const dst_row = w.out[m * w.ple_dim .. (m + 1) * w.ple_dim];
        for (0..16) |h| {
            const mixed: i64 = if (h < 8) mix2 else mix3;
            const id: usize = @intCast(@rem(mixed, w.ple.vocab_sizes[h]) + w.ple.offsets[h]);
            const sh = id / w.ple.shard_size;
            const lr = id % w.ple.shard_size;
            const src = w.ple.shards[sh][lr * w.head_dim .. (lr + 1) * w.head_dim];
            const dst = dst_row[h * w.head_dim .. (h + 1) * w.head_dim];
            for (0..w.head_dim) |d| {
                dst[d] = w.ple.fp8_lut[src[d]];
            }
        }
    }
}

pub fn embedLookup(self: *types.Engine, st: *types.GpuStage, tokens: []const i32, dst_dev: [*]f32, use_mtp_buf: bool) !void {
    cuda.bindThread(st.cuda_ctx);
    const M: i32 = @intCast(tokens.len);
    const n_embd: usize = self.cfg.embedding_length;
    if (use_mtp_buf) {
        if (self.mtp_token_embd) |te| {
            try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_tok_ids), @ptrCast(tokens.ptr), tokens.len * @sizeOf(i32));
            try cuda.check(cuda.c.orlm_embed_lookup(
                st.cuda_ctx,
                te.ptr,
                te.qtype,
                st.d_tok_ids,
                dst_dev,
                M,
                @intCast(n_embd),
            ));
            return;
        }
    }
    if (self.host_embed_bf16) |eb| {
        const h_buf = if (use_mtp_buf) self.h_mtp_embed_scratch else self.h_embed_scratch;
        for (tokens, 0..) |tid, m| {
            const row_off = @as(usize, @intCast(tid)) * n_embd * 2;
            const dst_row = h_buf[m * n_embd .. (m + 1) * n_embd];
            for (0..n_embd) |k| {
                const bits = std.mem.readInt(u16, eb[row_off + k * 2 ..][0..2], .little);
                dst_row[k] = safetensors.bf16ToF32(bits);
            }
        }
        try cuda.h2d(st.cuda_ctx, @ptrCast(dst_dev), @ptrCast(h_buf.ptr), tokens.len * n_embd * @sizeOf(f32));
        if (tokens.len > types.MAX_VERIFY_M) try cuda.sync(st.cuda_ctx);
    } else {
        const te = self.token_embd.?;
        try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_tok_ids), @ptrCast(tokens.ptr), tokens.len * @sizeOf(i32));
        try cuda.check(cuda.c.orlm_embed_lookup(
            st.cuda_ctx,
            te.ptr,
            te.qtype,
            st.d_tok_ids,
            dst_dev,
            M,
            @intCast(n_embd),
        ));
    }
}

/// Qwen4 PLE (Per-Layer N-gram Embedding) CPU Host-RAM zero-copy FP8 gather + upload!
pub fn pleLookup(
    self: *types.Engine,
    st: *types.GpuStage,
    history_tokens: []const i32, // committed tokens before pos_start (len >= pos_start)
    tokens: []const i32,
    pos_start: usize,
    dst_dev: [*]f32,
) !void {
    const ple = &self.ple;
    const M = tokens.len;
    const ple_dim: usize = self.cfg.ple_embed_dim;
    const head_dim = ple.head_dim;
    const eos: i64 = @intCast(self.cfg.ngram_eos_token_id);

    if (M >= 64) {
        const n_threads: usize = @min(8, M / 16);
        var threads: [8]?std.Thread = .{null} ** 8;
        const per = (M + n_threads - 1) / n_threads;
        for (0..n_threads) |ti| {
            const m0 = ti * per;
            if (m0 >= M) break;
            const m1 = @min(M, m0 + per);
            const w = PleLookupWork{
                .ple = ple,
                .hist = history_tokens,
                .toks = tokens,
                .pos_start = pos_start,
                .eos = eos,
                .ple_dim = ple_dim,
                .head_dim = head_dim,
                .out = self.h_ple_scratch,
                .m0 = m0,
                .m1 = m1,
            };
            threads[ti] = std.Thread.spawn(.{}, runPleLookupWork, .{w}) catch blk: {
                runPleLookupWork(w);
                break :blk null;
            };
        }
        for (threads) |th| if (th) |h| h.join();
    } else {
        runPleLookupWork(PleLookupWork{
            .ple = ple,
            .hist = history_tokens,
            .toks = tokens,
            .pos_start = pos_start,
            .eos = eos,
            .ple_dim = ple_dim,
            .head_dim = head_dim,
            .out = self.h_ple_scratch,
            .m0 = 0,
            .m1 = M,
        });
    }

    try cuda.h2d(st.cuda_ctx, @ptrCast(dst_dev), @ptrCast(self.h_ple_scratch.ptr), M * ple_dim * @sizeOf(f32));
    if (M > types.MAX_VERIFY_M) try cuda.sync(st.cuda_ctx);
}

pub fn linearDecode(st: *types.GpuStage, w: types.GpuTensor, x_q8: ?*const anyopaque, x_f32: [*]const f32, y: [*]f32, M: i32, add_to_y: i32) !void {
    if (w.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
        try cuda.check(cuda.c.orlm_fp8_b128_gemv(
            st.cuda_ctx,
            @ptrCast(w.ptr),
            w.scales_ptr.?,
            x_f32,
            y,
            M,
            w.n_rows,
            w.n_cols,
            add_to_y,
        ));
    } else if (w.qtype == cuda.c.ORLM_TYPE_BF16) {
        try cuda.check(cuda.c.orlm_bf16_gemv(
            st.cuda_ctx,
            @ptrCast(@alignCast(w.ptr)),
            x_f32,
            y,
            M,
            w.n_rows,
            w.n_cols,
            add_to_y,
        ));
    } else {
        try cuda.check(cuda.c.orlm_qgemv(
            st.cuda_ctx,
            w.ptr,
            w.qtype,
            x_q8,
            x_f32,
            y,
            M,
            w.n_rows,
            w.n_cols,
            add_to_y,
        ));
    }
}

pub fn dequantWeight(st: *types.GpuStage, w: types.GpuTensor, dst_f16: *anyopaque, use_deq_stream: c_int) !void {
    if (w.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
        try cuda.check(cuda.c.orlm_fp8_b128_dequant_to_f16(
            st.cuda_ctx,
            @ptrCast(w.ptr),
            w.scales_ptr.?,
            dst_f16,
            w.n_rows,
            w.n_cols,
            use_deq_stream,
        ));
    } else if (w.qtype == cuda.c.ORLM_TYPE_BF16) {
        try cuda.check(cuda.c.orlm_bf16_dequant_to_f16(
            st.cuda_ctx,
            @ptrCast(@alignCast(w.ptr)),
            dst_f16,
            w.n_rows,
            w.n_cols,
            use_deq_stream,
        ));
    } else {
        try cuda.check(cuda.c.orlm_dequant_to_f16(
            st.cuda_ctx,
            w.ptr,
            w.qtype,
            dst_f16,
            w.n_rows,
            w.n_cols,
            use_deq_stream,
        ));
    }
}

pub fn prefetchDequant(st: *types.GpuStage, w: types.GpuTensor, slot: i32) !void {
    try cuda.check(cuda.c.orlm_cuda_dequant_wait_compute(st.cuda_ctx, slot));
    try dequantWeight(st, w, st.d_deq_f16[@intCast(slot & 1)], 1);
}

pub fn gemmPrefetched(st: *types.GpuStage, w: types.GpuTensor, slot: i32, a_f16: *const anyopaque, c_f32: [*]f32, M: i32, beta_one: i32) !void {
    try cuda.check(cuda.c.orlm_cuda_compute_wait_dequant(st.cuda_ctx, slot));
    try cuda.check(cuda.c.orlm_gemm_f16_tc(
        st.cuda_ctx,
        a_f16,
        st.d_deq_f16[@intCast(slot & 1)],
        c_f32,
        M,
        w.n_rows,
        w.n_cols,
        beta_one,
    ));
}

pub fn linearPrefillSync(st: *types.GpuStage, w: types.GpuTensor, a_f16: *const anyopaque, c_f32: [*]f32, M: i32, beta_one: i32) !void {
    try dequantWeight(st, w, st.d_deq_f16[0], 0);
    try cuda.check(cuda.c.orlm_gemm_f16_tc(st.cuda_ctx, a_f16, st.d_deq_f16[0], c_f32, M, w.n_rows, w.n_cols, beta_one));
}

pub fn uploadPageTable(self: *types.Engine, ctx: *const salt_cache.SaltContext) !void {
    const slot_idx = ctx.rs_slot_idx orelse 0;
    if (ctx.main_pages.items.len > 0) {
        const n_bytes = ctx.main_pages.items.len * @sizeOf(i32);
        for (self.stages) |*st| {
            if (st.attn_count > 0) {
                try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_page_table + slot_idx * types.MAX_PAGES_PER_CTX), @ptrCast(ctx.main_pages.items.ptr), n_bytes);
            }
        }
    }
    if (slot_idx == 0 and ctx.mtp_pages.items.len > 0) {
        const last_st = &self.stages[self.stages.len - 1];
        try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_page_table), @ptrCast(ctx.mtp_pages.items.ptr), ctx.mtp_pages.items.len * @sizeOf(i32));
    }
}

pub fn uploadPageTableFrom(self: *types.Engine, ctx: *const salt_cache.SaltContext, start_page: usize) !void {
    const slot_idx = ctx.rs_slot_idx orelse 0;
    if (ctx.main_pages.items.len > start_page) {
        const n = ctx.main_pages.items.len - start_page;
        for (self.stages) |*st| {
            if (st.attn_count > 0) {
                try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_page_table + slot_idx * types.MAX_PAGES_PER_CTX + start_page), @ptrCast(ctx.main_pages.items.ptr + start_page), n * @sizeOf(i32));
            }
        }
    }
    if (slot_idx == 0 and ctx.mtp_pages.items.len > start_page) {
        const n = ctx.mtp_pages.items.len - start_page;
        const last_st = &self.stages[self.stages.len - 1];
        try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_page_table + start_page), @ptrCast(ctx.mtp_pages.items.ptr + start_page), n * @sizeOf(i32));
    }
}

/// Qwen4 Hyper-Connection Mix: h_in [M, hc_dim] -> h_norm [M, hc_dim] + mixed sub-block input [M, n_embd]!
/// During decode: fuses down+scale_silu+inject AND up+sigmoid+gate_reduce (zero u_logits traffic!),
/// and skips grouped_rmsnorm when `skip_norm` is true (already computed by fused combine+norm!).
pub fn profMark(self: *types.Engine, st: *types.GpuStage, acc: *i64, t0: *i64) void {
    if (!self.prof_enabled) return;
    cuda.sync(st.cuda_ctx) catch {};
    const now = std.time.microTimestamp();
    acc.* += (now - t0.*);
    t0.* = now;
}

/// Qwen4 PLE Block GPU kernels (assumes `st.d_ple_embd` was already uploaded via `pleLookup`!)
pub fn argmaxLastStage(self: *types.Engine, row_idx: usize) !i32 {
    const last_st = &self.stages[self.stages.len - 1];
    cuda.bindThread(last_st.cuda_ctx);
    const vocab = self.cfg.vocab_size;
    try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits + row_idx * vocab, last_st.d_argmax_out, 1, @intCast(vocab)));
    var id: i32 = 0;
    try cuda.d2h(last_st.cuda_ctx, @ptrCast(&id), @ptrCast(last_st.d_argmax_out), @sizeOf(i32));
    return id;
}

pub fn sampleFromDevLogits(self: *types.Engine, smpl: *sampler.Sampler, sp: sampler.SamplingParams, row_idx: usize) !i32 {
    const last_st = &self.stages[self.stages.len - 1];
    cuda.bindThread(last_st.cuda_ctx);
    const vocab = self.cfg.vocab_size;
    if (sp.temperature <= 0.0 or sp.top_k == 1) {
        return try argmaxLastStage(self, row_idx);
    }
    try cuda.d2h(last_st.cuda_ctx, @ptrCast(self.h_logits.ptr), @ptrCast(last_st.d_logits + row_idx * vocab), vocab * @sizeOf(f32));
    return try sampler.sample(smpl, self.allocator, self.h_logits, sp);
}
