const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const kv_pool = @import("../cache/kv_pool.zig");
const qsa_pool = @import("../cache/qsa_pool.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const salt_cache = @import("../cache/salt/root.zig");
const sampler = @import("../sampling/sampler.zig");
const adaptive_mtp = @import("../sampling/adaptive_mtp.zig");

pub const MAX_PREFILL_CHUNK: usize = 1024;
pub const MAX_MTP_DRAFT: usize = 5;
pub const MAX_VERIFY_M: usize = 1 + MAX_MTP_DRAFT; // 6
pub const MAX_BATCH: usize = 6;
pub const MAX_PAGES_PER_CTX: usize = 24576; // 393,216 tokens
pub const MAX_GRAPH_POS: usize = 262144; // QSA graph FIXED_STRIDE (65536) * 4
pub const MAX_GPUS: usize = 4;

pub const GpuTensor = struct {
    ptr: *anyopaque,
    scales_ptr: ?[*]const f32 = null, // non-null for ORLM_TYPE_FP8_B128!
    qtype: c_int,
    n_rows: i32, // output dim N
    n_cols: i32, // input dim K
};

pub const Int4G32Head = struct {
    w: [*]const u8,
    s: *const anyopaque,
    n_rows: i32,
    n_cols: i32,
};

pub const HyperConnWeights = struct {
    hc_norm: [*]const f32 = undefined, // [hc_dim] (GemmaRMSNorm, pre-added +1.0)
    down: GpuTensor = undefined, // [hc_lowrank, hc_dim] BF16
    up: GpuTensor = undefined, // [hc_dim, hc_lowrank] BF16
    inject: ?GpuTensor = null, // [hc_count, hc_dim] BF16 (null for terminal mixer)
};

pub const QsaWeights = struct {
    present: bool = false,
    qsa_idx: usize = 0, // stage-local index into qsa_k_comp & rs_slot.qsaRingPtr
    index_qk_proj: GpuTensor = undefined, // [(idx_n_heads + 1) * idx_head_dim, hidden_size] BF16
    q_layernorm: [*]const f32 = undefined, // [idx_head_dim] (+1.0)
    k_layernorm: [*]const f32 = undefined, // [idx_head_dim] (+1.0)
};

pub const MoeWeights = struct {
    present: bool = false,
    router_gate: GpuTensor = undefined, // [num_experts, hidden_size] BF16
    w_gate_all: [*]const u8 = undefined, // [E, N_inter, K] FP8 E4M3
    s_gate_all: [*]const f32 = undefined, // [E, N_inter/128, K/128] F32
    w_up_all: [*]const u8 = undefined, // [E, N_inter, K] FP8 E4M3
    s_up_all: [*]const f32 = undefined, // [E, N_inter/128, K/128] F32
    w_down_all: [*]const u8 = undefined, // [E, K, N_inter] FP8 E4M3
    s_down_all: [*]const f32 = undefined, // [E, K/128, N_inter/128] F32
    shared_gate: GpuTensor = undefined, // [N_shared, K] BF16
    shared_up: GpuTensor = undefined, // [N_shared, K] BF16
    shared_down: GpuTensor = undefined, // [K, N_shared] BF16
    shared_expert_gate: GpuTensor = undefined, // [1, K] BF16
};

pub const PleWeights = struct {
    present: bool = false,
    // Host-RAM zero-copy mmap slices for 128 FP8 shards!
    shards: [][]const u8 = &.{}, // split_ngram_parts (128) shards, each [shard_size * head_dim] bytes
    shard_size: usize = 0,
    head_dim: usize = 128,
    weight_scale: f32 = 1.0,
    fp8_lut: [256]f32 = .{0.0} ** 256,
    layer_multipliers: [3]i64 = .{ 0, 0, 0 },
    vocab_sizes: [16]i64 = .{0} ** 16,
    offsets: [16]i64 = .{0} ** 16,
    // GPU weights (on stage owning ple_layer_id)
    key_proj: GpuTensor = undefined, // [hc_dim, ple_embed_dim] BF16
    value_proj: GpuTensor = undefined, // [hidden_size, ple_embed_dim] BF16
    norm_key: [*]const f32 = undefined, // [hc_dim] (+1.0)
    norm_query: [*]const f32 = undefined, // [hc_dim] (+1.0)
    norm_conv: [*]const f32 = undefined, // [hc_dim] (+1.0)
    conv1d: [*]const f32 = undefined, // [hc_dim, 4] F32
};

pub const LayerWeights = struct {
    is_recurrent: bool,
    attn_idx: usize, // stage-local full-attention index
    recr_idx: usize, // stage-local GDN recurrent index

    // Standard Pre-Norm (Qwen3.8)
    attn_norm: [*]const f32 = undefined,
    post_attn_norm: [*]const f32 = undefined,

    // Hyper-Connections (Qwen4)
    attn_hc: HyperConnWeights = .{},
    mlp_hc: HyperConnWeights = .{},

    // Full attention weights
    attn_q: GpuTensor = undefined,
    attn_k: GpuTensor = undefined,
    attn_v: GpuTensor = undefined,
    attn_output: GpuTensor = undefined,
    attn_q_norm: [*]const f32 = undefined,
    attn_k_norm: [*]const f32 = undefined,
    qsa: QsaWeights = .{},

    // Gated DeltaNet weights
    attn_qkv: GpuTensor = undefined,
    attn_gate: GpuTensor = undefined,
    ssm_alpha: GpuTensor = undefined,
    ssm_beta: GpuTensor = undefined,
    ssm_conv1d: [*]const f32 = undefined,
    ssm_dt_bias: [*]const f32 = undefined,
    ssm_a: [*]const f32 = undefined,
    ssm_norm: [*]const f32 = undefined,
    ssm_out: GpuTensor = undefined,

    // Dense SwiGLU FFN (Qwen3.8) or MoE + Shared Expert (Qwen4)
    ffn_gate: GpuTensor = undefined,
    ffn_up: GpuTensor = undefined,
    ffn_down: GpuTensor = undefined,
    moe: MoeWeights = .{},
};

pub const MtpWeights = struct {
    present: bool = false,
    is_qwen4: bool = false,
    enorm: [*]const f32 = undefined, // [hidden_size] (+1.0)
    hnorm: [*]const f32 = undefined, // [hc_dim] (+1.0) (5120 for Qwen3.8, 8192 for Qwen4!)
    eh_proj: GpuTensor = undefined, // Qwen3.8 [5120, 10240]
    shared_head_norm: [*]const f32 = undefined, // Qwen3.8 [5120]
    // Qwen4 MTP fusion & terminal mixer
    fc_embedding: GpuTensor = undefined, // [2048, 2048] BF16
    fc_hidden: GpuTensor = undefined, // [2048, 2048] BF16
    hc_mixer: HyperConnWeights = .{}, // mtp.hyper_connection_mixer
    layer: LayerWeights = undefined,
};

pub const GenerateStats = struct {
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    prefill_tokens: usize = 0,
    generated_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    evict_restore_ms: f64 = 0.0,
    draft_total: usize = 0,
    draft_accepted: usize = 0,
    last_mtp_draft: usize = 0,
    avg_mtp_draft: f64 = 0.0,
    salt_evicted_other: bool = false,
    salt_restored_from_host: bool = false,
    salt_restored_from_disk: bool = false,
};

pub const GpuStage = struct {
    device_id: i32,
    cuda_ctx: *cuda.CudaCtx,
    layer_start: usize,
    layer_end: usize,
    attn_count: usize,
    recr_count: usize,
    qsa_count: usize,
    has_ple: bool,
    has_mtp: bool,
    is_last: bool,

    // Weight VRAM slab on this GPU
    weights_dev: [*]u8,
    weights_bytes: usize,

    // Per-stage KV, QSA compressed-K, and Recurrent state slot
    main_kv: kv_pool.PagedKvPool,
    mtp_kv: ?kv_pool.PagedKvPool = null,
    qsa_k_comp: ?qsa_pool.QsaCompressedKPool = null,
    mtp_qsa_k_comp: ?qsa_pool.QsaCompressedKPool = null,
    rs_slot: recurrent_slot.RecurrentSlot,

    // Scratch VRAM slab on this GPU
    scratch_base: [*]u8,
    scratch_bytes: usize,
    d_tok_ids: [*]i32,
    d_page_table: [*]i32,
    d_mtp_page_table: [*]i32,
    d_x_cur: [*]f32, // [MAX_PREFILL_CHUNK, hc_dim]
    d_x_norm: [*]f32, // [MAX_PREFILL_CHUNK, hc_dim]
    d_x_f16: *anyopaque, // [MAX_PREFILL_CHUNK, max(n_ff, hc_dim)] FP16
    d_x_q8_1: *anyopaque,
    d_ffn_q8_1: *anyopaque,
    d_q_full: [*]f32,
    d_q_rot: [*]f32,
    d_gate: [*]f32,
    d_k: [*]f32,
    d_v: [*]f32,
    d_attn_out: [*]f32,
    d_attn_out_f16: *anyopaque,
    d_delta: [*]f32, // [MAX_PREFILL_CHUNK, n_embd]
    d_ffn_gate: [*]f32,
    d_ffn_up: [*]f32,

    // Qwen4 HC scratch
    d_hc_mid: [*]f32, // [MAX_PREFILL_CHUNK, hc_dim]
    d_hc_low: [*]f32, // [MAX_PREFILL_CHUNK, max(hc_lowrank, hc_count)]
    d_hc_low_f16: *anyopaque,
    d_hc_sub: [*]f32, // [MAX_PREFILL_CHUNK, n_embd]
    d_hc_sub_f16: *anyopaque,
    d_hc_inject: [*]f32, // [MAX_VERIFY_M, hc_count] precomputed inject logits

    // Qwen4 MoE scratch
    d_moe_logits: [*]f32,
    d_moe_topk_ids: [*]i32,
    d_moe_topk_w: [*]f32,
    d_moe_inter: [*]f32,
    d_moe_down: [*]f32,
    d_moe_meta: [*]i32, // 1024 ints for GPU expert deduplication
    d_shared_gate_logit: [*]f32,
    d_shared_out: [*]f32,

    // Qwen4 QSA scratch
    d_qsa_qk_raw: [*]f32,
    d_qsa_q_f16: *anyopaque,
    d_qsa_top_blocks: [*]i32,

    // Qwen4 PLE scratch (non-empty on PLE stage)
    d_ple_embd: [*]f32,
    d_ple_embd_f16: *anyopaque,
    d_ple_key: [*]f32,
    d_ple_val: [*]f32,
    d_ple_qnorm: [*]f32,
    d_ple_gv_norm: [*]f32,

    // Last-stage MTP & Logits scratch
    d_h_nextn_batch: [*]f32, // [MAX_PREFILL_CHUNK, hc_dim]
    d_mtp_embd: [*]f32, // [MAX_PREFILL_CHUNK, n_embd]
    d_mtp_h: [*]f32, // [MAX_PREFILL_CHUNK, hc_dim]
    d_mtp_h_draft: [*]f32, // [hc_dim]
    d_mtp_e_proj: [*]f32, // [MAX_PREFILL_CHUNK, n_embd]
    d_mtp_h_proj: [*]f32, // [MAX_PREFILL_CHUNK, hc_dim]
    d_mtp_concat_f32: [*]f32,
    d_mtp_concat_f16: *anyopaque,
    d_mtp_concat_q8: *anyopaque,
    d_logits: [*]f32,
    d_argmax_out: [*]i32,
    d_mtp_draft_ids: [*]i32,

    // Shared workspaces
    d_attn_scratch: [*]f32,
    d_gdn_ws: *anyopaque,
    d_gdn_ws_bytes: usize,
    d_deq_f16: [2]*anyopaque,
    d_tmp_qkv_save: [*]f32,

    // CUDA Graph dynamic step parameters & cached execution graphs
    // [0]=pos_start, [1]=gdn_n_replay, [2]=mtp_draft_pos, [3]=mtp_ext_pos
    d_step_params: [*]i32,
    // Pinned host staging: [0..3] step params + [4..15] pinned ext_toks staging
    h_step_params: [*]i32,
    // Keyed by [M][gdn_pend_phase & 1][is_sparse][gdn_save_pending & 1]
    trunk_graphs: [MAX_VERIFY_M + 1][2][2][2]?*cuda.CudaGraph = [_][2][2][2]?*cuda.CudaGraph{[_][2][2]?*cuda.CudaGraph{[_][2]?*cuda.CudaGraph{.{ null, null }} ** 2} ** 2} ** (MAX_VERIFY_M + 1),
    // Last-stage MTP autoregressive draft loop graphs: [n_draft][mtp_is_sparse]
    mtp_draft_graphs: [MAX_MTP_DRAFT + 1][2]?*cuda.CudaGraph = [_][2]?*cuda.CudaGraph{.{ null, null }} ** (MAX_MTP_DRAFT + 1),
    // Last-stage MTP fused extend graphs: [n_committed][mtp_is_sparse]
    mtp_extend_graphs: [MAX_VERIFY_M + 1][2]?*cuda.CudaGraph = [_][2]?*cuda.CudaGraph{.{ null, null }} ** (MAX_VERIFY_M + 1),
    // Per-stage speculative state commit graphs: [n_committed]
    commit_graphs: [MAX_VERIFY_M + 1]?*cuda.CudaGraph = .{null} ** (MAX_VERIFY_M + 1),
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    cfg: gguf.ModelConfig,
    stages: []GpuStage,
    gdn_head_grouped: c_int, // 0 = GGUF (h % H_k), 1 = Official Safetensors (h / (H_v/H_k))
    is_fp8_model: bool,

    // Optional Host-RAM BF16 embedding table (zero-copy mmap!)
    host_embed_bf16: ?[]const u8 = null,
    h_embed_scratch: []f32,
    h_mtp_embed_scratch: []f32,
    h_ple_scratch: []f32,

    token_embd: ?GpuTensor = null, // GGUF only (on stage 0)
    mtp_token_embd: ?GpuTensor = null, // Optional GPU-resident BF16 embed_tokens on last_stage for zero-sync MTP drafting!
    output_norm: ?[*]const f32 = null, // Qwen3.8 only (on last stage)
    trunk_hc_mixer: HyperConnWeights = .{}, // Qwen4 only (on last stage)
    output_lm_head: GpuTensor, // on last stage (exact FP8/BF16 for target verification!)
    mtp_lm_head_q4: ?Int4G32Head = null, // Optional INT4-G32 copy for lossless 2.1x faster MTP drafting!
    ple: PleWeights = .{}, // Qwen4 PLE (on stage owning ple_layer_id)
    layers: []LayerWeights,
    mtp: MtpWeights,

    // Salt Context Manager (manages 1..N stages seamlessly!)
    salt_mgr: salt_cache.SaltContextManager,
    owns_cuda_ctxs: bool = true,
    owns_ple_shards: bool = true,

    h_logits: []f32,
    use_mtp: bool,
    mtp_draft_n: usize,
    adaptive_mtp_enabled: bool = true,
    use_cuda_graph: bool = true,
    max_batch: usize = 4,

    prof_enabled: bool = false,
    prof_steps: usize = 0,
    prof_us_embed: i64 = 0,
    prof_us_ple_cpu: i64 = 0,
    prof_us_ple_gpu: i64 = 0,
    prof_us_hc: i64 = 0,
    prof_us_gdn_proj: i64 = 0,
    prof_us_gdn_core: i64 = 0,
    prof_us_attn_proj: i64 = 0,
    prof_us_attn_core: i64 = 0,
    prof_us_moe_router: i64 = 0,
    prof_us_moe_fp8: i64 = 0,
    prof_us_moe_shared: i64 = 0,
    prof_us_p2p: i64 = 0,
    prof_us_lm_head: i64 = 0,
    prof_us_mtp_draft: i64 = 0,
    prof_us_mtp_extend: i64 = 0,
    prof_us_commit: i64 = 0,
    prof_us_argmax: i64 = 0,
};

pub const InitOptions = struct {
    device_id: i32 = 0,
    gpu_ids: []const i32 = &.{}, // if non-empty, overrides device_id (e.g. &.{0, 1} for 2-GPU PP!)
    kv_pages: usize = 19500, // auto-clamped to free VRAM across all stages!
    host_ram_gb: usize = 28,
    max_contexts: usize = 10,
    spill_dir: []const u8 = "/opt/orlm/spill",
    enable_mtp: bool = true,
    mtp_draft_n: usize = 3, // 1..MAX_MTP_DRAFT (default 3; up to 5 supported!)
    adaptive_mtp: bool = true,
    use_cuda_graph: bool = true,
    max_batch: usize = 4, // 1..MAX_BATCH concurrent continuous-batching slots!
    fp8_lm_head: bool = true,
    fp8_dense: bool = false,
    shared_salt_store: ?*salt_cache.SharedSaltStore = null,
    model_id: ?[]const u8 = null,
    owns_cuda_ctxs: bool = true,
    owns_ple_shards: bool = true,
};

pub const StageRange = struct {
    start: usize,
    end: usize,
};

pub const BatchedSeqInput = struct {
    ctx: *salt_cache.SaltContext,
    slot_idx: usize,
    token: i32,
    pos: usize,
};

pub const ActiveSeq = struct {
    ctx: *salt_cache.SaltContext,
    slot_idx: usize,
    smpl: sampler.Sampler,
    sp: sampler.SamplingParams,
    stop_ids: [4]i32 = .{ -1, -1, -1, -1 },
    n_stops: usize = 0,
    eff_max_tokens: usize = 0,
    cur_pos: usize = 0,
    cur_tok: i32 = 0,
    t_dec0: i64 = 0,
    mtp_active: bool = false,
    pending_replay_n: i32 = 0,
    gdn_pend_phase: usize = 0,
    have_prefetched_draft0: bool = false,
    prefetched_draft0: i32 = 0,
    mtp_ctrl: adaptive_mtp.AdaptiveMtpController,
    stats: GenerateStats = .{},
    finished: bool = false,
    on_token_ctx: ?*anyopaque = null,
    on_token_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool = null,
    out_tokens: *std.ArrayList(i32),
};

pub fn stopsSlice(seq: *const ActiveSeq) []const i32 {
    return seq.stop_ids[0..seq.n_stops];
}

pub fn isStopToken(id: i32, stops: []const i32) bool {
    for (stops) |s| if (s == id) return true;
    return false;
}

pub fn maxContextTokens(eng: *const Engine) usize {
    return eng.stages[0].main_kv.max_pages * cuda.KV_BLOCK_SIZE;
}
