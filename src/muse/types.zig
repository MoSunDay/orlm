const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const tokenizer = @import("../text/tokenizer.zig");

pub const MAX_MUSE_LAYERS: usize = 64;
pub const MAX_DFLASH_LAYERS: usize = 8;
pub const MAX_DFLASH_TAPS: usize = 8;
pub const MAX_DFLASH_BLOCK: usize = 16;
pub const MAX_PREFILL_CHUNK: usize = 256;
pub const SWA_RING_CAP: usize = 4096; // Power-of-two > 2048 + MAX_PREFILL_CHUNK (zero overwrite hazard!)

pub const MuseConfig = struct {
    num_layers: usize = 52,
    hidden_size: usize = 6656,
    intermediate_size: usize = 19968,
    num_heads: usize = 32,
    num_kv_heads: usize = 2,
    head_dim: usize = 128,
    vocab_size: usize = 202048,
    sliding_window: usize = 2048,
    rope_theta: f32 = 500000.0,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: f32 = 1e-8,
    qk_scale_factor: f32 = 3.87,
    output_multiplier: f32 = 0.19611613513818404,
    final_logit_softcapping: f32 = 20.0,
    bos_token_id: i32 = 200000,
    eos_token_id: i32 = 200001,
    eom_token_id: i32 = 200007,
    eot_token_id: i32 = 200008,
    pad_token_id: i32 = 200018,
    start_token_id: i32 = 200022,
    message_token_id: i32 = 200023,
    layer_is_swa: [MAX_MUSE_LAYERS]bool = [_]bool{true} ** MAX_MUSE_LAYERS,
    layer_has_rope: [MAX_MUSE_LAYERS]bool = [_]bool{true} ** MAX_MUSE_LAYERS,
};

pub const DFlashConfig = struct {
    present: bool = false,
    num_layers: usize = 5,
    hidden_size: usize = 6656,
    intermediate_size: usize = 19968,
    num_heads: usize = 32,
    num_kv_heads: usize = 8,
    head_dim: usize = 128,
    vocab_size: usize = 202048,
    sliding_window: usize = 2048,
    rope_theta: f32 = 500000.0,
    rms_norm_eps: f32 = 1e-5,
    block_size: usize = 16,
    mask_token_id: i32 = 201818,
    conv_kernel_size: usize = 2,
    conv_group_size: usize = 16,
    selector_rank: usize = 256,
    selector_top_k: usize = 16,
    num_target_layers: usize = 5,
    target_layer_ids: [MAX_DFLASH_TAPS]usize = .{ 1, 13, 25, 37, 49, 0, 0, 0 },
};

pub const Q4G256Matrix = struct {
    packed_ptr: [*]const u8 = undefined,
    so_ptr: *const anyopaque = undefined,
    n_rows: i32 = 0,
    n_cols: i32 = 0,
};

pub const MuseLayerWeights = struct {
    input_norm: [*]const f32 = undefined,
    post_attn_norm: [*]const f32 = undefined,
    pre_ffn_norm: [*]const f32 = undefined,
    post_ffn_norm: [*]const f32 = undefined,
    qkvg_proj: Q4G256Matrix = .{},
    o_proj: Q4G256Matrix = .{},
    gate_up_proj: Q4G256Matrix = .{},
    down_proj: Q4G256Matrix = .{},
};

pub const DFlashLayerWeights = struct {
    input_norm: [*]const f32 = undefined,
    post_attn_norm: [*]const f32 = undefined,
    q_norm: [*]const f32 = undefined,
    k_norm: [*]const f32 = undefined,
    attn_conv_base: [*]const f32 = undefined, // [2, 2, H]
    attn_conv_proj: *const anyopaque = undefined, // F16 [1664, H]
    mlp_conv_base: [*]const f32 = undefined,
    mlp_conv_proj: *const anyopaque = undefined, // F16 [1664, H]
    qkv_proj: Q4G256Matrix = .{}, // [6144, H]; rows 4096..6144 are K+V for inject!
    kv_proj: Q4G256Matrix = .{}, // zero-copy slice of qkv_proj at row 4096 [2048, H]
    o_proj: Q4G256Matrix = .{},
    gate_up_proj: Q4G256Matrix = .{},
    down_proj: Q4G256Matrix = .{},
};

pub const DFlashWeights = struct {
    fc: Q4G256Matrix = .{},
    hidden_norm: [*]const f32 = undefined,
    final_norm: [*]const f32 = undefined,
    sel_hidden_proj: *const anyopaque = undefined, // F16 [256, H]
    sel_pred_cb: *const anyopaque = undefined, // F16 [V, 256]
    sel_succ_cb: *const anyopaque = undefined, // F16 [V, 256]
    layers: [MAX_DFLASH_LAYERS]DFlashLayerWeights = [_]DFlashLayerWeights{.{}} ** MAX_DFLASH_LAYERS,
};

pub const MuseSuppressReason = enum(u8) {
    none = 0,
    early_confident_exit = 1,
    meta_chatter_exit = 2,
    reverify_loop_exit = 3,
    ngram_loop_break = 4,
    soft_budget_exit = 5,
    hard_budget_cap = 6,
    answer_loop_break = 7,
    stall_early_pivot = 8,
};

pub fn suppressReasonName(r: MuseSuppressReason) []const u8 {
    return switch (r) {
        .none => "",
        .early_confident_exit => "early_confident_exit",
        .meta_chatter_exit => "meta_chatter_exit",
        .reverify_loop_exit => "reverify_loop_exit",
        .ngram_loop_break => "ngram_loop_break",
        .soft_budget_exit => "soft_budget_exit",
        .hard_budget_cap => "hard_budget_cap",
        .answer_loop_break => "answer_loop_break",
        .stall_early_pivot => "stall_early_pivot",
    };
}

pub const MuseInitOptions = struct {
    gpu_id: i32 = 0,
    enable_mtp: bool = true,
    mtp_draft_n: usize = 15, // 1..15 (block_size - 1)
    use_cuda_graph: bool = false,
    max_global_kv: usize = 131072,
    enable_global_context_review: bool = false,
    enable_think_suppress: bool = false,
    think_budget: usize = 0,
    think_early_gap: f32 = 4.6,
};

pub const MuseGenOptions = struct {
    max_tokens: usize = 256,
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: usize = 64,
    seed: u64 = 42,
    use_mtp: bool = true,
    mtp_draft_n: usize = 15,
    stop_on_eos: bool = true,
    collect_telemetry: bool = false,
    think_suppress: bool = false,
    think_budget: usize = 0,
    think_early_gap: f32 = 4.6,
    tokenizer: ?*const tokenizer.Tokenizer = null,
};

pub const MuseGenStats = struct {
    prompt_tokens: usize = 0,
    generated_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    verify_ms: f64 = 0.0,
    draft_ms: f64 = 0.0,
    inject_ms: f64 = 0.0,
    mtp_steps: usize = 0,
    mtp_drafted: usize = 0,
    mtp_accepted: usize = 0,
    mtp_active: bool = false,
    cuda_graph_active: bool = false,
    used_vram_mb: f64 = 0.0,
    total_vram_mb: f64 = 0.0,
    think_tokens: usize = 0,
    think_suppressed: bool = false,
    think_suppress_reason: MuseSuppressReason = .none,
    avg_token_entropy: f64 = 0.0,
    avg_token_margin: f64 = 0.0,
    telemetry_samples: usize = 0,
    hit_max_tokens: bool = false,
    review_ran: bool = false,
    review_kind: []const u8 = "",

    pub fn prefillTokPerSec(self: MuseGenStats) f64 {
        return if (self.prefill_ms > 0.0) (@as(f64, @floatFromInt(self.prompt_tokens)) * 1000.0 / self.prefill_ms) else 0.0;
    }

    pub fn decodeTokPerSec(self: MuseGenStats) f64 {
        return if (self.decode_ms > 0.0) (@as(f64, @floatFromInt(self.generated_tokens)) * 1000.0 / self.decode_ms) else 0.0;
    }

    pub fn avgTokensPerStep(self: MuseGenStats) f64 {
        return if (self.mtp_steps > 0) (@as(f64, @floatFromInt(self.generated_tokens)) / @as(f64, @floatFromInt(self.mtp_steps))) else 1.0;
    }

    pub fn acceptRate(self: MuseGenStats) f64 {
        return if (self.mtp_drafted > 0) (@as(f64, @floatFromInt(self.mtp_accepted)) / @as(f64, @floatFromInt(self.mtp_drafted))) else 0.0;
    }
};

pub const MuseEngine = struct {
    allocator: std.mem.Allocator,
    ctx: *cuda.CudaCtx,
    gpu_id: i32,
    cfg: MuseConfig,
    df_cfg: DFlashConfig,
    enable_mtp: bool,
    mtp_draft_n: usize,
    use_cuda_graph: bool,
    enable_global_context_review: bool = false,
    enable_think_suppress: bool = false,
    think_budget: usize = 0,
    think_early_gap: f32 = 4.6,

    // Single contiguous GPU weight slabs (fast allocation & cleanup)
    target_slab: *anyopaque,
    target_slab_bytes: usize,
    dflash_slab: ?*anyopaque = null,
    dflash_slab_bytes: usize = 0,

    embed_tokens: Q4G256Matrix = .{},
    lm_head: Q4G256Matrix = .{},
    final_norm: [*]const f32 = undefined,
    layers: [MAX_MUSE_LAYERS]MuseLayerWeights = [_]MuseLayerWeights{.{}} ** MAX_MUSE_LAYERS,
    dflash: DFlashWeights = .{},

    // Hybrid KV Cache (FP16): 39 SWA layers (SWA_RING_CAP slots) + 13 Global layers (global_kv_cap slots)
    kv_slab: *anyopaque = undefined,
    kv_slab_bytes: usize = 0,
    global_kv_cap: usize = 0,
    k_caches: [MAX_MUSE_LAYERS]*anyopaque = undefined,
    v_caches: [MAX_MUSE_LAYERS]*anyopaque = undefined,

    // DFlash-2 SWA-2048 KV Cache (5 layers, SWA_RING_CAP slots, 8 KV heads)
    df_kv_slab: ?*anyopaque = null,
    df_k_caches: [MAX_DFLASH_LAYERS]*anyopaque = undefined,
    df_v_caches: [MAX_DFLASH_LAYERS]*anyopaque = undefined,

    // Activation & scratch slab
    act_slab: *anyopaque = undefined,
    d_tok_ids: [*]i32 = undefined, // [MAX_PREFILL_CHUNK]
    d_h: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, H]
    d_norm: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, H]
    d_qkvg: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, 8704]
    d_q: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, 4096]
    d_attn_out: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, 4096]
    d_o_out: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, H]
    d_gate_up: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, 2 * I]
    d_swiglu: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, I]
    d_logits: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, V]
    d_argmax: [*]i32 = undefined, // [MAX_DFLASH_BLOCK]
    d_blk_val: [*]f32 = undefined, // [MAX_DFLASH_BLOCK * 2048 * 16]
    d_blk_idx: [*]i32 = undefined, // [MAX_DFLASH_BLOCK * 2048 * 16]
    d_pos_meta: [*]i32 = undefined, // [4]: [0]=target_pos, [1]=dflash_ctx_pos
    d_prefill_f16: *anyopaque = undefined,
    prefill_f16_bytes: usize = 0,

    // DFlash-2 runtime scratch
    d_capture: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, 5 * H]
    d_df_h: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, H]
    d_df_norm: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, H]
    d_df_conv_in: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, H]
    d_df_conv_out: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, H]
    d_df_delta: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, 1664]
    d_df_qkv: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, 6144]
    d_df_blk_k: *anyopaque = undefined, // F16 [MAX_DFLASH_BLOCK, 1024]
    d_df_blk_v: *anyopaque = undefined, // F16 [MAX_DFLASH_BLOCK, 1024]
    d_df_inp_g: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, H]
    d_df_kv_inj: [*]f32 = undefined, // [MAX_PREFILL_CHUNK, 2048]
    d_df_gate: [*]f32 = undefined, // [MAX_DFLASH_BLOCK, 256]
    d_df_cand_ids: [*]i32 = undefined, // [MAX_DFLASH_BLOCK * 16]
    d_df_unary: [*]f32 = undefined, // [MAX_DFLASH_BLOCK * 16]
    d_df_anchor: [*]i32 = undefined, // [1]
    d_df_uniforms: [*]f32 = undefined, // [MAX_DFLASH_BLOCK]
    d_df_draft_out: [*]i32 = undefined, // [MAX_DFLASH_BLOCK]
    d_df_q_probs: [*]f32 = undefined, // [MAX_DFLASH_BLOCK * 16]

    // Dual CUDA Graph slots (e.g., [0]=M=16, [1]=M=8) for zero-overhead adaptive DFlash block sizes!
    graph_verify_m: [2]usize = .{ 0, 0 },
    graph_verify_greedy: [2]?*cuda.CudaGraph = .{ null, null },
    graph_draft_b: [2]usize = .{ 0, 0 },
    graph_draft_greedy: [2]?*cuda.CudaGraph = .{ null, null },

    // Host staging buffers
    h_logits: []f32 = &.{},
    h_cand_ids: [MAX_DFLASH_BLOCK * 16]i32 = [_]i32{0} ** (MAX_DFLASH_BLOCK * 16),
    h_q_probs: [MAX_DFLASH_BLOCK * 16]f32 = [_]f32{0.0} ** (MAX_DFLASH_BLOCK * 16),
    h_df_unary: [MAX_DFLASH_BLOCK * 16]f32 = [_]f32{0.0} ** (MAX_DFLASH_BLOCK * 16),
};

pub fn isMuseStopToken(cfg: MuseConfig, tok: i32) bool {
    return tok == cfg.eos_token_id or tok == cfg.eot_token_id;
}
