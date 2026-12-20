const cuda = @import("cuda.zig");

pub const c = @cImport({
    @cInclude("orlm_dynareason_cuda.h");
});

pub const DTYPE_F32: i32 = c.ORLM_DR_DTYPE_F32;
pub const DTYPE_BF16: i32 = c.ORLM_DR_DTYPE_BF16;
pub const DTYPE_F16: i32 = c.ORLM_DR_DTYPE_F16;
pub const MAX_TOP_K: usize = @intCast(c.ORLM_DR_MAX_TOP_K);

pub const OntoSlot = c.orlm_onto_slot_t;
pub const OntoBankDev = c.orlm_onto_bank_dev_t;

pub fn routerTopK(
    ctx: *cuda.CudaCtx,
    h_in: [*]const f32,
    q_proj: [*]const f32,
    null_key: [*]const f32,
    tau: f32,
    null_bias: f32,
    abstain_threshold: f32,
    bank_dev: ?*const OntoBankDev,
    out_topk_idx: [*]i32,
    out_topk_w: [*]f32,
    out_abstain_p: ?[*]f32,
    m_tokens: i32,
    d_model: i32,
    router_dim: i32,
    top_k: i32,
) !void {
    try cuda.check(c.orlm_onto_router_topk(
        @ptrCast(ctx),
        h_in,
        q_proj,
        null_key,
        tau,
        null_bias,
        abstain_threshold,
        bank_dev,
        out_topk_idx,
        out_topk_w,
        out_abstain_p,
        m_tokens,
        d_model,
        router_dim,
        top_k,
    ));
}

pub fn ruleExpertAdd(
    ctx: *cuda.CudaCtx,
    h_in: [*]const f32,
    topk_idx: [*]const i32,
    topk_w: [*]const f32,
    bank_dev: ?*const OntoBankDev,
    delta_inout: [*]f32,
    m_tokens: i32,
    d_model: i32,
    hook_layer_idx: i32,
    top_k: i32,
    gamma_scale: f32,
) !void {
    try cuda.check(c.orlm_onto_rule_expert_add(
        @ptrCast(ctx),
        h_in,
        topk_idx,
        topk_w,
        bank_dev,
        delta_inout,
        m_tokens,
        d_model,
        hook_layer_idx,
        top_k,
        gamma_scale,
    ));
}

pub fn factDynFfnAdd(
    ctx: *cuda.CudaCtx,
    h_in: [*]const f32,
    q_subj: [*]const f32,
    q_rel: [*]const f32,
    fact_tau: f32,
    fact_bias: f32,
    gate_floor: f32,
    topk_idx: [*]const i32,
    topk_w: [*]const f32,
    bank_dev: ?*const OntoBankDev,
    delta_inout: [*]f32,
    m_tokens: i32,
    d_model: i32,
    fact_dim: i32,
    top_k: i32,
    gamma_scale: f32,
) !void {
    try cuda.check(c.orlm_onto_fact_dynffn_add(
        @ptrCast(ctx),
        h_in,
        q_subj,
        q_rel,
        fact_tau,
        fact_bias,
        gate_floor,
        topk_idx,
        topk_w,
        bank_dev,
        delta_inout,
        m_tokens,
        d_model,
        fact_dim,
        top_k,
        gamma_scale,
    ));
}
