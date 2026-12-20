const std = @import("std");
const build_options = @import("build_options");
const cuda = @import("../ffi/cuda.zig");
const vision_cuda = @import("../ffi/vision_cuda.zig");
const config = @import("config.zig");
const loader = @import("loader.zig");

const PATCH_CHUNK_MAX: usize = 2048;
const MLP_CHUNK_MAX: usize = 4096;
const MERGER_CHUNK_MAX: usize = 2048;

fn align256(v: usize) usize {
    return std.mem.alignForward(usize, v, 256);
}

/// Pure function: computes exact O(N) GPU workspace size (bytes) for 27-layer ViT forward.
/// For 1080p (N=8,160): ~105 MiB; for native 4K (N=32,640): ~395 MiB (zero N*N matrix!).
pub fn computeVitWorkspaceBytes(cfg: config.VisionConfig, grid_h: u32, grid_w: u32) usize {
    const N: usize = @as(usize, grid_h) * @as(usize, grid_w);
    const D: usize = cfg.hidden_size;
    const MLP_D: usize = cfg.intermediate_size;
    const Dh: usize = config.headDim(cfg);
    const patch_dim: usize = config.patchDim(cfg);
    const merge: usize = cfg.spatial_merge_size;
    const merge_dim: usize = D * merge * merge;
    const out_dim: usize = cfg.out_hidden_size;
    const n_merged: usize = N / (merge * merge);

    const p_ch = @min(N, PATCH_CHUNK_MAX);
    const mlp_ch = @min(N, MLP_CHUNK_MAX);
    const m_ch = @min(n_merged, MERGER_CHUNK_MAX);

    const hidden_bytes = @max(N * D, m_ch * out_dim) * @sizeOf(u16);
    const buf_bytes = N * D * @sizeOf(u16);
    const qkv_bytes = N * 3 * D * @sizeOf(u16);
    const patch_stage_bytes = align256(p_ch * patch_dim * @sizeOf(u16)) + p_ch * patch_dim * @sizeOf(f32);
    const mlp_bytes = mlp_ch * MLP_D * @sizeOf(u16);
    const merger_fc1_bytes = m_ch * merge_dim * @sizeOf(u16);
    const work_bytes = @max(@max(qkv_bytes, patch_stage_bytes), @max(mlp_bytes, merger_fc1_bytes));
    const rope_bytes = N * Dh * @sizeOf(f32);

    var off: usize = 0;
    off = align256(off) + hidden_bytes;
    off = align256(off) + buf_bytes;
    off = align256(off) + work_bytes;
    off = align256(off) + rope_bytes;
    off = align256(off) + rope_bytes;
    return align256(off);
}

/// Run the full 27-layer Qwen3.8 / Qwen4 ViT + 2x2 PatchMerger on GPU-0 in O(N) VRAM.
/// Returns caller-owned Host FP16 slice `[num_vision_tokens * out_hidden_size]`.
pub fn encodePatchesGpu(
    allocator: std.mem.Allocator,
    w: *const loader.VisionWeights,
    ctx: *cuda.CudaCtx,
    patches_f32: []const f32,
    grid_h: u32,
    grid_w: u32,
) ![]u16 {
    if (build_options.cpu_only or !w.present) return error.VisionNotAvailable;

    const cfg = w.cfg;
    const N: usize = @as(usize, grid_h) * @as(usize, grid_w);
    const D: usize = cfg.hidden_size;
    const MLP_D: usize = cfg.intermediate_size;
    const H: usize = cfg.num_heads;
    const Dh: usize = config.headDim(cfg);
    const patch_dim: usize = config.patchDim(cfg);
    const merge: usize = cfg.spatial_merge_size;
    const merge_dim: usize = D * merge * merge;
    const out_dim: usize = cfg.out_hidden_size;
    const n_merged: usize = N / (merge * merge);

    if (patches_f32.len != N * patch_dim) return error.InvalidPatchBufferSize;

    const p_ch = @min(N, PATCH_CHUNK_MAX);
    const mlp_ch = @min(N, MLP_CHUNK_MAX);
    const m_ch = @min(n_merged, MERGER_CHUNK_MAX);

    const hidden_bytes = @max(N * D, m_ch * out_dim) * @sizeOf(u16);
    const buf_bytes = N * D * @sizeOf(u16);
    const qkv_bytes = N * 3 * D * @sizeOf(u16);
    const patch_f16_off: usize = 0;
    const patch_f32_off: usize = align256(p_ch * patch_dim * @sizeOf(u16));
    const patch_stage_bytes = patch_f32_off + p_ch * patch_dim * @sizeOf(f32);
    const mlp_bytes = mlp_ch * MLP_D * @sizeOf(u16);
    const merger_fc1_bytes = m_ch * merge_dim * @sizeOf(u16);
    const work_bytes = @max(@max(qkv_bytes, patch_stage_bytes), @max(mlp_bytes, merger_fc1_bytes));
    const rope_bytes = N * Dh * @sizeOf(f32);

    var off: usize = 0;
    const o_hidden = off;
    off = align256(off + hidden_bytes);
    const o_buf = off;
    off = align256(off + buf_bytes);
    const o_work = off;
    off = align256(off + work_bytes);
    const o_cos = off;
    off = align256(off + rope_bytes);
    const o_sin = off;
    off = align256(off + rope_bytes);

    const ws_raw = try cuda.mallocOn(w.device_id, off);
    defer cuda.freeOn(w.device_id, ws_raw);
    const ws: [*]u8 = @ptrCast(ws_raw);

    const d_hidden: [*]u16 = @ptrCast(@alignCast(ws + o_hidden));
    const d_buf: [*]u16 = @ptrCast(@alignCast(ws + o_buf));
    const d_work_u8: [*]u8 = ws + o_work;
    const d_work: [*]u16 = @ptrCast(@alignCast(d_work_u8));
    const d_patch_f16: [*]u16 = @ptrCast(@alignCast(d_work_u8 + patch_f16_off));
    const d_patch_f32: [*]f32 = @ptrCast(@alignCast(d_work_u8 + patch_f32_off));
    const d_cos: [*]f32 = @ptrCast(@alignCast(ws + o_cos));
    const d_sin: [*]f32 = @ptrCast(@alignCast(ws + o_sin));

    cuda.bindThread(ctx);

    // 1. Chunked PatchEmbed: F32 -> FP16 -> GEMM [ch, 1536] @ [1152, 1536]^T + bias
    var p_off: usize = 0;
    while (p_off < N) {
        const ch = @min(p_ch, N - p_off);
        const src_slice = patches_f32[p_off * patch_dim .. (p_off + ch) * patch_dim];
        try cuda.h2d(ctx, @ptrCast(d_patch_f32), @ptrCast(src_slice.ptr), src_slice.len * @sizeOf(f32));
        try vision_cuda.f32ToF16(ctx, d_patch_f32, d_patch_f16, ch * patch_dim);
        try vision_cuda.visionGemmF16(ctx, d_patch_f16, w.patch_embed_w, w.patch_embed_b, d_hidden + p_off * D, @intCast(ch), @intCast(D), @intCast(patch_dim));
        p_off += ch;
    }

    // 2. Add 2D bilinear-interpolated pos_embed (48x48 -> grid_h x grid_w in merged order)
    try vision_cuda.visionAddPosEmbed2d(ctx, d_hidden, w.pos_embed, @intCast(grid_h), @intCast(grid_w), @intCast(merge), @intCast(cfg.num_grid_per_side), @intCast(D));

    // 3. Build 2D Vision RoPE tables (cos, sin) [N, head_dim]
    try vision_cuda.visionBuildRope2d(ctx, d_cos, d_sin, @intCast(grid_h), @intCast(grid_w), @intCast(merge), @intCast(Dh), 10000.0);

    // 4. 27 ViT Transformer Blocks with Volta O(N) WMMA FlashAttention & Chunked MLP
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(Dh)));
    for (0..w.n_blocks) |bi| {
        const blk = w.blocks[bi];
        try vision_cuda.visionLayerNormF16(ctx, d_hidden, blk.norm1_w, blk.norm1_b, d_buf, @intCast(N), @intCast(D), 1e-6);
        try vision_cuda.visionGemmF16(ctx, d_buf, blk.qkv_w, blk.qkv_b, d_work, @intCast(N), @intCast(3 * D), @intCast(D));
        try vision_cuda.visionApplyRopeQkv(ctx, d_work, d_cos, d_sin, @intCast(N), @intCast(H), @intCast(Dh));
        try vision_cuda.visionFlashAttnF16(ctx, d_work, d_buf, @intCast(N), @intCast(H), @intCast(Dh), attn_scale);
        try vision_cuda.visionGemmF16(ctx, d_buf, blk.proj_w, blk.proj_b, d_work, @intCast(N), @intCast(D), @intCast(D));
        try vision_cuda.visionAddF16(ctx, d_hidden, d_work, N * D);

        try vision_cuda.visionLayerNormF16(ctx, d_hidden, blk.norm2_w, blk.norm2_b, d_buf, @intCast(N), @intCast(D), 1e-6);
        var m_off: usize = 0;
        while (m_off < N) {
            const ch = @min(mlp_ch, N - m_off);
            const row_ptr = d_buf + m_off * D;
            try vision_cuda.visionGemmF16(ctx, row_ptr, blk.fc1_w, blk.fc1_b, d_work, @intCast(ch), @intCast(MLP_D), @intCast(D));
            try vision_cuda.visionGeluF16(ctx, d_work, ch * MLP_D, true);
            try vision_cuda.visionGemmF16(ctx, d_work, blk.fc2_w, blk.fc2_b, row_ptr, @intCast(ch), @intCast(D), @intCast(MLP_D));
            m_off += ch;
        }
        try vision_cuda.visionAddF16(ctx, d_hidden, d_buf, N * D);
    }

    // 5. PatchMerger (use_postshuffle_norm = False)
    try vision_cuda.visionLayerNormF16(ctx, d_hidden, w.merger_norm_w, w.merger_norm_b, d_buf, @intCast(N), @intCast(D), 1e-6);

    const out_host = try allocator.alloc(u16, n_merged * out_dim);
    errdefer allocator.free(out_host);

    var mg_off: usize = 0;
    while (mg_off < n_merged) {
        const ch = @min(m_ch, n_merged - mg_off);
        const in_ptr = d_buf + mg_off * merge_dim;
        try vision_cuda.visionGemmF16(ctx, in_ptr, w.merger_fc1_w, w.merger_fc1_b, d_work, @intCast(ch), @intCast(merge_dim), @intCast(merge_dim));
        try vision_cuda.visionGeluF16(ctx, d_work, ch * merge_dim, false);
        try vision_cuda.visionGemmF16(ctx, d_work, w.merger_fc2_w, w.merger_fc2_b, d_hidden, @intCast(ch), @intCast(out_dim), @intCast(merge_dim));
        const dst_slice = out_host[mg_off * out_dim .. (mg_off + ch) * out_dim];
        try cuda.d2h(ctx, @ptrCast(dst_slice.ptr), @ptrCast(d_hidden), dst_slice.len * @sizeOf(u16));
        mg_off += ch;
    }
    try cuda.sync(ctx);
    return out_host;
}

test "computeVitWorkspaceBytes fits inside 512 MiB Stage-0 headroom for 1080p and 4K" {
    const cfg = config.VisionConfig{ .present = true };
    const ws_1080p = computeVitWorkspaceBytes(cfg, 68, 120);
    const ws_4k = computeVitWorkspaceBytes(cfg, 136, 240);
    try std.testing.expect(ws_1080p < 140 * 1024 * 1024);
    try std.testing.expect(ws_4k < 440 * 1024 * 1024);
    try std.testing.expect(ws_4k < loader.VISION_WORKSPACE_HEADROOM_BYTES);
}
