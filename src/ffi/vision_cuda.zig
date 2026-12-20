const build_options = @import("build_options");
const cuda = @import("cuda.zig");

pub const c = @cImport({
    @cInclude("orlm_vision_cuda.h");
});

pub const CudaCtx = cuda.CudaCtx;
pub const CudaError = cuda.CudaError;

inline fn rawCtx(ctx: *CudaCtx) *c.orlm_cuda_ctx_t {
    return @ptrCast(ctx);
}

pub fn qkNormMrope3dFp8KvWrite(
    ctx: *CudaCtx,
    d_qg: [*]const f32,
    d_k: [*]const f32,
    d_v: [*]const f32,
    d_q_norm_w: [*]const f32,
    d_k_norm_w: [*]const f32,
    d_q_out: [*]f32,
    d_gate_out: [*]f32,
    d_kv_pool: [*]u8,
    layer_idx: i32,
    n_layers: i32,
    d_page_table: [*]const i32,
    kv_start: i32,
    M: i32,
    d_pos_t: [*]const i32,
    d_pos_h: [*]const i32,
    d_pos_w: [*]const i32,
    mrope_s0: i32,
    mrope_s1: i32,
    mrope_s2: i32,
    n_head: i32,
    n_kv_head: i32,
    head_dim: i32,
    n_rot: i32,
    freq_base: f32,
    eps: f32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_qk_norm_mrope3d_fp8_kv_write(
        rawCtx(ctx),
        d_qg,
        d_k,
        d_v,
        d_q_norm_w,
        d_k_norm_w,
        d_q_out,
        d_gate_out,
        d_kv_pool,
        layer_idx,
        n_layers,
        d_page_table,
        kv_start,
        M,
        d_pos_t,
        d_pos_h,
        d_pos_w,
        mrope_s0,
        mrope_s1,
        mrope_s2,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        freq_base,
        eps,
    ));
}

pub fn qkNormRopeDeltaFp8KvWrite(
    ctx: *CudaCtx,
    d_qg: [*]const f32,
    d_k: [*]const f32,
    d_v: [*]const f32,
    d_q_norm_w: [*]const f32,
    d_k_norm_w: [*]const f32,
    d_q_out: [*]f32,
    d_gate_out: [*]f32,
    d_kv_pool: [*]u8,
    layer_idx: i32,
    n_layers: i32,
    d_page_table: [*]const i32,
    pos_start_imm: i32,
    d_pos_dev: ?[*]const i32,
    rope_delta: i32,
    M: i32,
    n_head: i32,
    n_kv_head: i32,
    head_dim: i32,
    n_rot: i32,
    freq_base: f32,
    eps: f32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_qk_norm_rope_delta_fp8_kv_write(
        rawCtx(ctx),
        d_qg,
        d_k,
        d_v,
        d_q_norm_w,
        d_k_norm_w,
        d_q_out,
        d_gate_out,
        d_kv_pool,
        layer_idx,
        n_layers,
        d_page_table,
        pos_start_imm,
        d_pos_dev orelse null,
        rope_delta,
        M,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        freq_base,
        eps,
    ));
}

pub fn visionScatterF16ToF32(
    ctx: *CudaCtx,
    d_vis_f16: [*]const u16,
    d_hidden_f32: [*]f32,
    dst_start: i32,
    n_vis: i32,
    hidden_size: i32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_scatter_f16_to_f32(rawCtx(ctx), d_vis_f16, d_hidden_f32, dst_start, n_vis, hidden_size));
}

pub fn bf16ToF16(ctx: *CudaCtx, d_bf16: [*]const u16, d_f16: [*]u16, n_elems: usize) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_bf16_to_f16(rawCtx(ctx), d_bf16, d_f16, n_elems));
}

pub fn f32ToF16(ctx: *CudaCtx, d_f32: [*]const f32, d_f16: [*]u16, n_elems: usize) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_f32_to_f16(rawCtx(ctx), d_f32, d_f16, n_elems));
}

pub fn visionGemmF16(
    ctx: *CudaCtx,
    d_x: [*]const u16,
    d_w: [*]const u16,
    d_bias: ?[*]const f32,
    d_y: [*]u16,
    M: i32,
    N: i32,
    K: i32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_gemm_f16(rawCtx(ctx), d_x, d_w, d_bias orelse null, d_y, M, N, K));
}

pub fn visionAddPosEmbed2d(
    ctx: *CudaCtx,
    d_hidden: [*]u16,
    d_pos_embed: [*]const u16,
    grid_h: i32,
    grid_w: i32,
    merge_size: i32,
    grid_side: i32,
    dim: i32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_add_pos_embed_2d(rawCtx(ctx), d_hidden, d_pos_embed, grid_h, grid_w, merge_size, grid_side, dim));
}

pub fn visionBuildRope2d(
    ctx: *CudaCtx,
    d_cos: [*]f32,
    d_sin: [*]f32,
    grid_h: i32,
    grid_w: i32,
    merge_size: i32,
    head_dim: i32,
    theta: f32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_build_rope_2d(rawCtx(ctx), d_cos, d_sin, grid_h, grid_w, merge_size, head_dim, theta));
}

pub fn visionApplyRopeQkv(
    ctx: *CudaCtx,
    d_qkv: [*]u16,
    d_cos: [*]const f32,
    d_sin: [*]const f32,
    N: i32,
    num_heads: i32,
    head_dim: i32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_apply_rope_qkv(rawCtx(ctx), d_qkv, d_cos, d_sin, N, num_heads, head_dim));
}

pub fn visionFlashAttnF16(
    ctx: *CudaCtx,
    d_qkv: [*]const u16,
    d_out: [*]u16,
    N: i32,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_flash_attn_f16(rawCtx(ctx), d_qkv, d_out, N, num_heads, head_dim, scale));
}

pub fn visionLayerNormF16(
    ctx: *CudaCtx,
    d_x: [*]const u16,
    d_gamma: [*]const f32,
    d_beta: [*]const f32,
    d_y: [*]u16,
    N: i32,
    D: i32,
    eps: f32,
) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_layernorm_f16(rawCtx(ctx), d_x, d_gamma, d_beta, d_y, N, D, eps));
}

pub fn visionGeluF16(ctx: *CudaCtx, d_x: [*]u16, n_elems: usize, use_tanh: bool) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_gelu_f16(rawCtx(ctx), d_x, n_elems, if (use_tanh) 1 else 0));
}

pub fn visionAddF16(ctx: *CudaCtx, d_dst: [*]u16, d_src: [*]const u16, n_elems: usize) CudaError!void {
    if (build_options.cpu_only) return error.CudaOpFailed;
    cuda.bindThread(ctx);
    try cuda.check(c.orlm_cuda_vision_add_f16(rawCtx(ctx), d_dst, d_src, n_elems));
}
