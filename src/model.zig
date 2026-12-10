const std = @import("std");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const cuda = @import("cuda_ffi.zig");
const kv_pool = @import("kv_pool.zig");
const salt_cache = @import("salt_cache.zig");
const sampler = @import("sampler.zig");
const adaptive_mtp = @import("adaptive_mtp.zig");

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
    down: GpuTensor = undefined,       // [hc_lowrank, hc_dim] BF16
    up: GpuTensor = undefined,         // [hc_dim, hc_lowrank] BF16
    inject: ?GpuTensor = null,         // [hc_count, hc_dim] BF16 (null for terminal mixer)
};

pub const QsaWeights = struct {
    present: bool = false,
    qsa_idx: usize = 0,                   // stage-local index into qsa_k_comp & rs_slot.qsaRingPtr
    index_qk_proj: GpuTensor = undefined, // [(idx_n_heads + 1) * idx_head_dim, hidden_size] BF16
    q_layernorm: [*]const f32 = undefined, // [idx_head_dim] (+1.0)
    k_layernorm: [*]const f32 = undefined, // [idx_head_dim] (+1.0)
};

pub const MoeWeights = struct {
    present: bool = false,
    router_gate: GpuTensor = undefined,        // [num_experts, hidden_size] BF16
    w_gate_all: [*]const u8 = undefined,       // [E, N_inter, K] FP8 E4M3
    s_gate_all: [*]const f32 = undefined,      // [E, N_inter/128, K/128] F32
    w_up_all: [*]const u8 = undefined,         // [E, N_inter, K] FP8 E4M3
    s_up_all: [*]const f32 = undefined,        // [E, N_inter/128, K/128] F32
    w_down_all: [*]const u8 = undefined,       // [E, K, N_inter] FP8 E4M3
    s_down_all: [*]const f32 = undefined,      // [E, K/128, N_inter/128] F32
    shared_gate: GpuTensor = undefined,        // [N_shared, K] BF16
    shared_up: GpuTensor = undefined,          // [N_shared, K] BF16
    shared_down: GpuTensor = undefined,        // [K, N_shared] BF16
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
    key_proj: GpuTensor = undefined,       // [hc_dim, ple_embed_dim] BF16
    value_proj: GpuTensor = undefined,     // [hidden_size, ple_embed_dim] BF16
    norm_key: [*]const f32 = undefined,    // [hc_dim] (+1.0)
    norm_query: [*]const f32 = undefined,  // [hc_dim] (+1.0)
    norm_conv: [*]const f32 = undefined,   // [hc_dim] (+1.0)
    conv1d: [*]const f32 = undefined,      // [hc_dim, 4] F32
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
    enorm: [*]const f32 = undefined,            // [hidden_size] (+1.0)
    hnorm: [*]const f32 = undefined,            // [hc_dim] (+1.0) (5120 for Qwen3.8, 8192 for Qwen4!)
    eh_proj: GpuTensor = undefined,             // Qwen3.8 [5120, 10240]
    shared_head_norm: [*]const f32 = undefined, // Qwen3.8 [5120]
    // Qwen4 MTP fusion & terminal mixer
    fc_embedding: GpuTensor = undefined,        // [2048, 2048] BF16
    fc_hidden: GpuTensor = undefined,           // [2048, 2048] BF16
    hc_mixer: HyperConnWeights = .{},           // mtp.hyper_connection_mixer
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
    qsa_k_comp: ?kv_pool.QsaCompressedKPool = null,
    mtp_qsa_k_comp: ?kv_pool.QsaCompressedKPool = null,
    rs_slot: kv_pool.RecurrentSlot,

    // Scratch VRAM slab on this GPU
    scratch_base: [*]u8,
    scratch_bytes: usize,
    d_tok_ids: [*]i32,
    d_page_table: [*]i32,
    d_mtp_page_table: [*]i32,
    d_x_cur: [*]f32,         // [MAX_PREFILL_CHUNK, hc_dim]
    d_x_norm: [*]f32,        // [MAX_PREFILL_CHUNK, hc_dim]
    d_x_f16: *anyopaque,     // [MAX_PREFILL_CHUNK, max(n_ff, hc_dim)] FP16
    d_x_q8_1: *anyopaque,
    d_ffn_q8_1: *anyopaque,
    d_q_full: [*]f32,
    d_q_rot: [*]f32,
    d_gate: [*]f32,
    d_k: [*]f32,
    d_v: [*]f32,
    d_attn_out: [*]f32,
    d_attn_out_f16: *anyopaque,
    d_delta: [*]f32,         // [MAX_PREFILL_CHUNK, n_embd]
    d_ffn_gate: [*]f32,
    d_ffn_up: [*]f32,

    // Qwen4 HC scratch
    d_hc_mid: [*]f32,        // [MAX_PREFILL_CHUNK, hc_dim]
    d_hc_low: [*]f32,        // [MAX_PREFILL_CHUNK, max(hc_lowrank, hc_count)]
    d_hc_low_f16: *anyopaque,
    d_hc_sub: [*]f32,        // [MAX_PREFILL_CHUNK, n_embd]
    d_hc_sub_f16: *anyopaque,
    d_hc_inject: [*]f32,     // [MAX_VERIFY_M, hc_count] precomputed inject logits

    // Qwen4 MoE scratch
    d_moe_logits: [*]f32,
    d_moe_topk_ids: [*]i32,
    d_moe_topk_w: [*]f32,
    d_moe_inter: [*]f32,
    d_moe_down: [*]f32,
    d_moe_meta: [*]i32,      // 1024 ints for GPU expert deduplication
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
    d_mtp_embd: [*]f32,      // [MAX_PREFILL_CHUNK, n_embd]
    d_mtp_h: [*]f32,         // [MAX_PREFILL_CHUNK, hc_dim]
    d_mtp_h_draft: [*]f32,   // [hc_dim]
    d_mtp_e_proj: [*]f32,    // [MAX_PREFILL_CHUNK, n_embd]
    d_mtp_h_proj: [*]f32,    // [MAX_PREFILL_CHUNK, hc_dim]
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
    };

    const StageUploader = struct {
        ctx: *cuda.CudaCtx,
        dev: [*]u8,
        off: *usize,
        cap: usize,
        alloc: std.mem.Allocator,
        st_dir: *const safetensors.SafetensorsDir,
        fp8_dense: bool = false,

        fn alignOff(u: *@This(), alignment: usize) !usize {
            const a = std.mem.alignForward(usize, u.off.*, alignment);
            if (a > u.cap) return error.WeightSlabOverflow;
            u.off.* = a;
            return a;
        }

        fn pushBytes(u: *@This(), bytes: []const u8) !*anyopaque {
            const a = std.mem.alignForward(usize, u.off.*, 256);
            if (a + bytes.len > u.cap) return error.WeightSlabOverflow;
            try cuda.h2d(u.ctx, @ptrCast(u.dev + a), @ptrCast(bytes.ptr), bytes.len);
            u.off.* = a + bytes.len;
            return @ptrCast(u.dev + a);
        }

        fn pushBytesTight(u: *@This(), bytes: []const u8) !*anyopaque {
            const a = u.off.*;
            if (a + bytes.len > u.cap) return error.WeightSlabOverflow;
            try cuda.h2d(u.ctx, @ptrCast(u.dev + a), @ptrCast(bytes.ptr), bytes.len);
            u.off.* = a + bytes.len;
            return @ptrCast(u.dev + a);
        }

        fn pushF32Vec(u: *@This(), name: []const u8, add_one: bool, neg_exp: bool) ![*]const f32 {
            const vec = try u.st_dir.readAsF32(u.alloc, name, add_one, neg_exp);
            defer u.alloc.free(vec);
            const p = try u.pushBytes(std.mem.sliceAsBytes(vec));
            return @ptrCast(@alignCast(p));
        }

        fn pushProj(u: *@This(), base_name: []const u8) !GpuTensor {
            return u.pushProjOptFp8(base_name, false);
        }

        fn pushProjDense(u: *@This(), base_name: []const u8) !GpuTensor {
            return u.pushProjOptFp8(base_name, u.fp8_dense);
        }

        fn pushProjOptFp8(u: *@This(), base_name: []const u8, quant_fp8: bool) !GpuTensor {
            var wname: [200]u8 = undefined;
            var sname: [200]u8 = undefined;
            const wn = try std.fmt.bufPrint(&wname, "{s}.weight", .{base_name});
            const sn = try std.fmt.bufPrint(&sname, "{s}.weight_scale_inv", .{base_name});
            const wt = u.st_dir.get(wn) orelse {
                std.debug.print("Missing tensor: {s}\n", .{wn});
                return error.MissingTensor;
            };
            if (wt.dtype == .f8_e4m3) {
                const wp = try u.pushBytes(u.st_dir.getBytes(wt));
                const sp = try u.pushF32Vec(sn, false, false);
                return .{
                    .ptr = wp,
                    .scales_ptr = sp,
                    .qtype = cuda.c.ORLM_TYPE_FP8_B128,
                    .n_rows = @intCast(wt.shape[0]),
                    .n_cols = @intCast(wt.shape[1]),
                };
            } else if (wt.dtype == .bf16) {
                const n_rows = wt.shape[0];
                const n_cols = wt.shape[1];
                if (quant_fp8 and (n_rows % 128) == 0 and (n_cols % 128) == 0) {
                    const q = try safetensors.SafetensorsDir.quantizeBf16ToFp8B128(u.alloc, u.st_dir.getBytes(wt), n_rows, n_cols);
                    defer u.alloc.free(q.fp8);
                    defer u.alloc.free(q.scales);
                    const wp = try u.pushBytes(q.fp8);
                    const sp = try u.pushBytes(std.mem.sliceAsBytes(q.scales));
                    return .{
                        .ptr = wp,
                        .scales_ptr = @ptrCast(@alignCast(sp)),
                        .qtype = cuda.c.ORLM_TYPE_FP8_B128,
                        .n_rows = @intCast(n_rows),
                        .n_cols = @intCast(n_cols),
                    };
                }
                const wp = try u.pushBytes(u.st_dir.getBytes(wt));
                return .{
                    .ptr = wp,
                    .scales_ptr = null,
                    .qtype = cuda.c.ORLM_TYPE_BF16,
                    .n_rows = @intCast(n_rows),
                    .n_cols = @intCast(n_cols),
                };
            }
            return error.UnsupportedDtype;
        }

        fn pushHyperConn(u: *@This(), base_name: []const u8, has_inject: bool) !HyperConnWeights {
            var nb: [200]u8 = undefined;
            var hc = HyperConnWeights{
                .hc_norm = try u.pushF32Vec(try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base_name}), true, false),
                .down = try u.pushProj(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base_name})),
                .up = try u.pushProj(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base_name})),
                .inject = null,
            };
            if (has_inject) {
                hc.inject = try u.pushProj(try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base_name}));
            }
            return hc;
        }

        fn pushQsa(u: *@This(), attn_prefix: []const u8, qsa_idx: usize) !QsaWeights {
            var nb: [200]u8 = undefined;
            return QsaWeights{
                .present = true,
                .qsa_idx = qsa_idx,
                .index_qk_proj = try u.pushProj(try std.fmt.bufPrint(&nb, "{s}.indexer.index_qk_proj", .{attn_prefix})),
                .q_layernorm = try u.pushF32Vec(try std.fmt.bufPrint(&nb, "{s}.indexer.q_layernorm.weight", .{attn_prefix}), true, false),
                .k_layernorm = try u.pushF32Vec(try std.fmt.bufPrint(&nb, "{s}.indexer.k_layernorm.weight", .{attn_prefix}), true, false),
            };
        }

        fn pushStackedMoeProj(
            u: *@This(),
            mlp_prefix: []const u8,
            proj_name: []const u8,
            n_experts: usize,
            n_rows: usize,
            n_cols: usize,
        ) !struct { w: [*]const u8, s: [*]const f32 } {
            const w_per = n_rows * n_cols;
            const s_per = (n_rows / 128) * (n_cols / 128);
            const w_off0 = try u.alignOff(256);
            const w_ptr: [*]const u8 = @ptrCast(u.dev + w_off0);

            const all_scales = try u.alloc.alloc(f32, n_experts * s_per);
            defer u.alloc.free(all_scales);

            var nb: [220]u8 = undefined;
            for (0..n_experts) |e| {
                const wn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight", .{ mlp_prefix, e, proj_name });
                const wt = u.st_dir.get(wn) orelse {
                    std.debug.print("Missing MoE weight: {s}\n", .{wn});
                    return error.MissingTensor;
                };
                if (wt.dtype != .f8_e4m3 or wt.nBytes() != w_per) return error.UnexpectedExpertShape;
                _ = try u.pushBytesTight(u.st_dir.getBytes(wt));

                const sn = try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}.weight_scale_inv", .{ mlp_prefix, e, proj_name });
                const sc = try u.st_dir.readAsF32(u.alloc, sn, false, false);
                defer u.alloc.free(sc);
                if (sc.len != s_per) return error.UnexpectedExpertShape;
                @memcpy(all_scales[e * s_per .. (e + 1) * s_per], sc);
            }
            const sp = try u.pushBytes(std.mem.sliceAsBytes(all_scales));
            return .{ .w = w_ptr, .s = @ptrCast(@alignCast(sp)) };
        }

        fn pushMoe(u: *@This(), mlp_prefix: []const u8, cfg: gguf.ModelConfig) !MoeWeights {
            const n_exp: usize = cfg.num_experts;
            const n_inter: usize = cfg.moe_intermediate_size;
            const n_embd: usize = cfg.embedding_length;
            var nb: [200]u8 = undefined;

            const gate_s = try u.pushStackedMoeProj(mlp_prefix, "gate_proj", n_exp, n_inter, n_embd);
            const up_s = try u.pushStackedMoeProj(mlp_prefix, "up_proj", n_exp, n_inter, n_embd);
            const down_s = try u.pushStackedMoeProj(mlp_prefix, "down_proj", n_exp, n_embd, n_inter);

            return MoeWeights{
                .present = true,
                .router_gate = try u.pushProj(try std.fmt.bufPrint(&nb, "{s}.gate", .{mlp_prefix})),
                .w_gate_all = gate_s.w,
                .s_gate_all = gate_s.s,
                .w_up_all = up_s.w,
                .s_up_all = up_s.s,
                .w_down_all = down_s.w,
                .s_down_all = down_s.s,
                .shared_gate = try u.pushProjDense(try std.fmt.bufPrint(&nb, "{s}.shared_expert.gate_proj", .{mlp_prefix})),
                .shared_up = try u.pushProjDense(try std.fmt.bufPrint(&nb, "{s}.shared_expert.up_proj", .{mlp_prefix})),
                .shared_down = try u.pushProjDense(try std.fmt.bufPrint(&nb, "{s}.shared_expert.down_proj", .{mlp_prefix})),
                .shared_expert_gate = try u.pushProj(try std.fmt.bufPrint(&nb, "{s}.shared_expert_gate", .{mlp_prefix})),
            };
        }
    };

    const StageRange = struct { start: usize, end: usize };

    fn computeStageRanges(block_count: usize, n_stages: usize, has_mtp: bool, is_qwen4: bool) [MAX_GPUS]StageRange {
        var ranges: [MAX_GPUS]StageRange = [_]StageRange{.{ .start = 0, .end = 0 }} ** MAX_GPUS;
        if (n_stages <= 1) {
            ranges[0] = .{ .start = 0, .end = block_count };
            return ranges;
        }
        // Account for MTP layer (~1 layer VRAM) + lm_head (~0.6-1 layer VRAM) on the last stage!
        const extra_last: usize = (if (has_mtp) @as(usize, 1) else 0) + (if (is_qwen4) @as(usize, 1) else 0);
        const total_units = block_count + extra_last;
        var cur: usize = 0;
        for (0..n_stages) |s| {
            const rem_stages = n_stages - s;
            const rem_units = total_units - cur;
            var take = (rem_units + rem_stages - 1) / rem_stages;
            if (s == n_stages - 1) {
                take = block_count - cur;
            } else {
                const max_here = block_count - cur - (rem_stages - 1);
                if (take > max_here) take = max_here;
            }
            ranges[s] = .{ .start = cur, .end = cur + take };
            cur += take;
        }
        return ranges;
    }

    fn tensorOwnerStage(
        name: []const u8,
        ranges: []const StageRange,
        has_mtp: bool,
    ) ?usize {
        if (std.mem.eql(u8, name, "model.language_model.embed_tokens.weight")) return null;
        if (std.mem.indexOf(u8, name, ".ngram_embedding.") != null) return null;
        if (std.mem.indexOf(u8, name, ".ple_embedding.") != null) return null;
        if (std.mem.startsWith(u8, name, "mtp.")) {
            return if (has_mtp) ranges.len - 1 else null;
        }
        if (std.mem.startsWith(u8, name, "model.language_model.layers.")) {
            const rest = name["model.language_model.layers.".len..];
            if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                const il = std.fmt.parseInt(usize, rest[0..dot], 10) catch return 0;
                for (ranges, 0..) |r, s| {
                    if (il >= r.start and il < r.end) return s;
                }
            }
        }
        return ranges.len - 1; // lm_head, norm, hyper_connection_mixer -> last stage
    }

    /// Initialize Engine from Official HuggingFace / ModelScope FP8 Safetensors directory
    /// Supports BOTH `Qwen3.8-27B-FP8` (single-GPU dense) AND `Qwen4-35B-A3B-FP8` (1..4 GPU PP, HC+PLE+QSA+MoE+MTP)!
    pub fn initFromSafetensors(allocator: std.mem.Allocator, st: *const safetensors.SafetensorsDir, opts: InitOptions) !*Engine {
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);

        const cfg = st.config;
        const n_embd: usize = cfg.embedding_length;
        const vocab_size: usize = cfg.vocab_size;

        var default_gpu = [_]i32{opts.device_id};
        const gpu_ids: []const i32 = if (opts.gpu_ids.len > 0) opts.gpu_ids else &default_gpu;
        if (gpu_ids.len == 0 or gpu_ids.len > MAX_GPUS) return error.InvalidGpuCount;
        const n_stages = gpu_ids.len;

        const lm_head_t = st.get("lm_head.weight") orelse return error.MissingTensor;
        const embed_t = st.get("model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
        const host_embed_bf16 = st.getBytes(embed_t);

        const has_mtp = opts.enable_mtp and (if (cfg.is_qwen4)
            (st.get("mtp.fc_embedding.weight") != null)
        else
            (st.get("mtp.fc.weight") != null));
        const upload_mtp_embd = has_mtp and cfg.is_qwen4 and embed_t.dtype == .bf16;
        const upload_mtp_q4_head = has_mtp and cfg.is_qwen4 and lm_head_t.dtype == .bf16 and n_embd == 2048;

        const stage_ranges_arr = computeStageRanges(cfg.block_count, n_stages, has_mtp, cfg.is_qwen4);
        const stage_ranges = stage_ranges_arr[0..n_stages];

        // Estimate exact GPU weight slab size per stage!
        var est_bytes: [MAX_GPUS]usize = .{64 * 1024 * 1024} ** MAX_GPUS;
        if (upload_mtp_embd) {
            est_bytes[n_stages - 1] += embed_t.nBytes() + 256;
        }
        if (upload_mtp_q4_head) {
            est_bytes[n_stages - 1] += vocab_size * (n_embd / 2) + vocab_size * (n_embd / 32) * 2 + 1024;
        }
        var tit = st.tensors.iterator();
        while (tit.next()) |ent| {
            const name = ent.key_ptr.*;
            const t = ent.value_ptr.*;
            const owner = tensorOwnerStage(name, stage_ranges, has_mtp) orelse continue;
            if (std.mem.eql(u8, name, "lm_head.weight")) {
                est_bytes[owner] += if (opts.fp8_lm_head and t.dtype == .bf16)
                    (vocab_size * n_embd + (vocab_size / 128) * (n_embd / 128) * 4)
                else
                    t.nBytes();
                continue;
            }
            if (t.dtype == .bf16 and (std.mem.endsWith(u8, name, "weight_scale_inv") or
                std.mem.endsWith(u8, name, "layernorm.weight") or
                std.mem.endsWith(u8, name, "norm.weight") or
                std.mem.endsWith(u8, name, "norm_key.weight") or
                std.mem.endsWith(u8, name, "norm_query.weight") or
                std.mem.endsWith(u8, name, "norm_conv.weight") or
                std.mem.endsWith(u8, name, "A_log") or
                std.mem.endsWith(u8, name, "dt_bias") or
                std.mem.endsWith(u8, name, "conv1d.weight") or
                std.mem.startsWith(u8, name, "mtp.pre_fc_norm")))
            {
                est_bytes[owner] += t.nElems() * @sizeOf(f32) + 256;
            } else {
                est_bytes[owner] += t.nBytes() + 256;
            }
        }
        for (0..n_stages) |s| {
            est_bytes[s] = std.mem.alignForward(usize, est_bytes[s], 4096);
        }

        // Init CUDA contexts & weight slabs for every stage
        var cuda_ctxs: [MAX_GPUS]*cuda.CudaCtx = undefined;
        var w_devs: [MAX_GPUS][*]u8 = undefined;
        var w_offs: [MAX_GPUS]usize = .{0} ** MAX_GPUS;
        var n_inited_ctxs: usize = 0;
        var n_inited_slabs: usize = 0;
        errdefer {
            for (0..n_inited_slabs) |s| cuda.freeOn(gpu_ids[s], @ptrCast(w_devs[s]));
            for (0..n_inited_ctxs) |s| cuda.destroy(cuda_ctxs[s]);
        }

        for (0..n_stages) |s| {
            cuda_ctxs[s] = try cuda.init(gpu_ids[s]);
            n_inited_ctxs = s + 1;
        }
        for (0..n_stages) |s| {
            const raw = try cuda.mallocOn(gpu_ids[s], est_bytes[s]);
            w_devs[s] = @ptrCast(raw);
            n_inited_slabs = s + 1;
        }

        var ups: [MAX_GPUS]StageUploader = undefined;
        for (0..n_stages) |s| {
            ups[s] = .{
                .ctx = cuda_ctxs[s],
                .dev = w_devs[s],
                .off = &w_offs[s],
                .cap = est_bytes[s],
                .alloc = allocator,
                .st_dir = st,
                .fp8_dense = opts.fp8_dense,
            };
        }

        const last_s = n_stages - 1;
        var output_norm: ?[*]const f32 = null;
        var trunk_hc_mixer = HyperConnWeights{};
        if (cfg.is_qwen4) {
            trunk_hc_mixer = try ups[last_s].pushHyperConn("model.language_model.hyper_connection_mixer", false);
        } else {
            output_norm = try ups[last_s].pushF32Vec("model.language_model.norm.weight", true, false);
        }

        const output_lm_head: GpuTensor = if (opts.fp8_lm_head and lm_head_t.dtype == .bf16) blk: {
            const q = try safetensors.SafetensorsDir.quantizeBf16ToFp8B128(allocator, st.getBytes(lm_head_t), vocab_size, n_embd);
            defer allocator.free(q.fp8);
            defer allocator.free(q.scales);
            const wp = try ups[last_s].pushBytes(q.fp8);
            const sp = try ups[last_s].pushBytes(std.mem.sliceAsBytes(q.scales));
            break :blk .{
                .ptr = wp,
                .scales_ptr = @ptrCast(@alignCast(sp)),
                .qtype = cuda.c.ORLM_TYPE_FP8_B128,
                .n_rows = @intCast(vocab_size),
                .n_cols = @intCast(n_embd),
            };
        } else blk: {
            const wp = try ups[last_s].pushBytes(st.getBytes(lm_head_t));
            break :blk .{
                .ptr = wp,
                .scales_ptr = null,
                .qtype = cuda.c.ORLM_TYPE_BF16,
                .n_rows = @intCast(vocab_size),
                .n_cols = @intCast(n_embd),
            };
        };

        var mtp_token_embd: ?GpuTensor = null;
        if (upload_mtp_embd) {
            const ep = try ups[last_s].pushBytes(st.getBytes(embed_t));
            mtp_token_embd = .{
                .ptr = ep,
                .scales_ptr = null,
                .qtype = cuda.c.ORLM_TYPE_BF16,
                .n_rows = @intCast(vocab_size),
                .n_cols = @intCast(n_embd),
            };
        }

        var mtp_lm_head_q4: ?Int4G32Head = null;
        if (upload_mtp_q4_head) {
            const q4 = try safetensors.SafetensorsDir.quantizeBf16ToInt4G32(allocator, st.getBytes(lm_head_t), vocab_size, n_embd);
            defer allocator.free(q4.q4);
            defer allocator.free(q4.scales_f16);
            const wp = try ups[last_s].pushBytes(q4.q4);
            const sp = try ups[last_s].pushBytes(std.mem.sliceAsBytes(q4.scales_f16));
            mtp_lm_head_q4 = .{
                .w = @ptrCast(wp),
                .s = sp,
                .n_rows = @intCast(vocab_size),
                .n_cols = @intCast(n_embd),
            };
        }

        // Upload PLE (if Qwen4 & ple_layer_id >= 0)
        var ple = PleWeights{};
        errdefer if (ple.shards.len > 0) allocator.free(ple.shards);
        if (cfg.is_qwen4 and cfg.ple_layer_id >= 0) {
            const ple_il: usize = @intCast(cfg.ple_layer_id);
            var ple_stage: usize = 0;
            for (stage_ranges, 0..) |r, s| {
                if (ple_il >= r.start and ple_il < r.end) {
                    ple_stage = s;
                    break;
                }
            }
            var nb: [220]u8 = undefined;
            const n_parts: usize = cfg.split_ngram_parts;
            const shards = try allocator.alloc([]const u8, n_parts);
            var shard_rows: usize = 0;
            var head_dim: usize = 128;
            for (0..n_parts) |sh| {
                const sn = try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_il, sh });
                const t = st.get(sn) orelse {
                    std.debug.print("Missing PLE shard: {s}\n", .{sn});
                    return error.MissingTensor;
                };
                shards[sh] = st.getBytes(t);
                if (sh == 0) {
                    shard_rows = t.shape[0];
                    head_dim = t.shape[1];
                }
            }
            const ws_vec = try st.readAsF32(allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.weight_scale", .{ple_il}), false, false);
            defer allocator.free(ws_vec);
            const wscale = ws_vec[0];

            const mults = try st.readAsI64(allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.layer_multipliers", .{ple_il}));
            defer allocator.free(mults);
            const vsizes = try st.readAsI64(allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{ple_il}));
            defer allocator.free(vsizes);
            const offs = try st.readAsI64(allocator, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{ple_il}));
            defer allocator.free(offs);

            ple.present = true;
            ple.shards = shards;
            ple.shard_size = shard_rows;
            ple.head_dim = head_dim;
            ple.weight_scale = wscale;
            for (0..256) |b| {
                ple.fp8_lut[b] = safetensors.SafetensorsDir.fp8E4M3ToF32(@intCast(b)) * wscale;
            }
            @memcpy(&ple.layer_multipliers, mults[0..3]);
            @memcpy(&ple.vocab_sizes, vsizes[0..16]);
            @memcpy(&ple.offsets, offs[0..16]);

            ple.key_proj = try ups[ple_stage].pushProj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj", .{ple_il}));
            ple.value_proj = try ups[ple_stage].pushProj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj", .{ple_il}));
            ple.norm_key = try ups[ple_stage].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{ple_il}), true, false);
            ple.norm_query = try ups[ple_stage].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{ple_il}), true, false);
            ple.norm_conv = try ups[ple_stage].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{ple_il}), true, false);
            ple.conv1d = try ups[ple_stage].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{ple_il}), false, false);
        }

        // Background pre-fault of host_embed_bf16 & PLE mmap shards into RAM overlapped with GPU weight upload!
        // Prevents catastrophic ~120us/row NVMe major page faults during decode (was 9.6ms/step when cold!).
        var prefault_threads: [4]?std.Thread = .{null} ** 4;
        defer for (prefault_threads) |th| if (th) |h| h.join();
        {
            const Prefault = struct {
                fn memAvailableBytes() usize {
                    const file = std.fs.openFileAbsolute("/proc/meminfo", .{}) catch return 0;
                    defer file.close();
                    var buf: [4096]u8 = undefined;
                    const n = file.readAll(&buf) catch return 0;
                    var lines = std.mem.splitScalar(u8, buf[0..n], '\n');
                    while (lines.next()) |line| {
                        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
                            var tok_it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
                            if (tok_it.next()) |num_s| {
                                const kb = std.fmt.parseInt(usize, num_s, 10) catch return 0;
                                return kb * 1024;
                            }
                        }
                    }
                    return 0;
                }

                fn adviseSlice(slice: []const u8, advice: u32) void {
                    if (slice.len == 0) return;
                    const pg: usize = std.heap.page_size_min;
                    const raw_addr = @intFromPtr(slice.ptr);
                    const start = raw_addr & ~(pg - 1);
                    const end = std.mem.alignForward(usize, raw_addr + slice.len, pg);
                    const ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(start);
                    std.posix.madvise(ptr, end - start, advice) catch {};
                }

                fn touchSlice(slice: []const u8) void {
                    const pg: usize = 4096;
                    var sink: u8 = 0;
                    var i: usize = 0;
                    while (i < slice.len) : (i += pg) {
                        sink ^= slice[i];
                    }
                    if (slice.len > 0) sink ^= slice[slice.len - 1];
                    std.mem.doNotOptimizeAway(sink);
                }

                fn worker(shards: []const []const u8, embed: []const u8, tid: usize, n_thr: usize) void {
                    if (tid == 0) {
                        adviseSlice(embed, std.posix.MADV.WILLNEED);
                        touchSlice(embed);
                    }
                    var idx: usize = tid;
                    while (idx < shards.len) : (idx += n_thr) {
                        adviseSlice(shards[idx], std.posix.MADV.WILLNEED);
                        touchSlice(shards[idx]);
                        adviseSlice(shards[idx], std.posix.MADV.RANDOM);
                    }
                }
            };

            var ple_bytes: usize = host_embed_bf16.len;
            for (ple.shards) |sh| ple_bytes += sh.len;
            const avail = Prefault.memAvailableBytes();
            const need_headroom = opts.host_ram_gb * 1024 * 1024 * 1024 + 4 * 1024 * 1024 * 1024;
            if (avail >= ple_bytes + need_headroom) {
                for (0..prefault_threads.len) |ti| {
                    prefault_threads[ti] = std.Thread.spawn(.{}, Prefault.worker, .{
                        ple.shards,
                        host_embed_bf16,
                        ti,
                        prefault_threads.len,
                    }) catch null;
                }
            } else {
                // Always pre-fault the ~970MB token embedding table and advise RANDOM on PLE shards
                Prefault.adviseSlice(host_embed_bf16, std.posix.MADV.WILLNEED);
                Prefault.touchSlice(host_embed_bf16);
                for (ple.shards) |sh| Prefault.adviseSlice(sh, std.posix.MADV.RANDOM);
            }
        }

        // Upload trunk layers partitioned across stages!
        const layers = try allocator.alloc(LayerWeights, cfg.block_count);
        errdefer allocator.free(layers);

        var stage_attn_cnt: [MAX_GPUS]usize = .{0} ** MAX_GPUS;
        var stage_recr_cnt: [MAX_GPUS]usize = .{0} ** MAX_GPUS;
        var stage_qsa_cnt: [MAX_GPUS]usize = .{0} ** MAX_GPUS;

        var nb: [220]u8 = undefined;
        for (0..n_stages) |s| {
            const r = stage_ranges[s];
            for (r.start..r.end) |il| {
                const is_recr = cfg.isRecurrent(@intCast(il));
                var lw = LayerWeights{
                    .is_recurrent = is_recr,
                    .attn_idx = stage_attn_cnt[s],
                    .recr_idx = stage_recr_cnt[s],
                };
                if (cfg.is_qwen4) {
                    lw.attn_hc = try ups[s].pushHyperConn(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection", .{il}), true);
                    lw.mlp_hc = try ups[s].pushHyperConn(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection", .{il}), true);
                } else {
                    lw.attn_norm = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{il}), true, false);
                    lw.post_attn_norm = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{il}), true, false);
                }

                if (is_recr) {
                    stage_recr_cnt[s] += 1;
                    lw.attn_qkv = try ups[s].pushProjDense(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{il}));
                    lw.attn_gate = try ups[s].pushProjDense(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{il}));
                    lw.ssm_alpha = try ups[s].pushProj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a", .{il}));
                    lw.ssm_beta = try ups[s].pushProj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b", .{il}));
                    lw.ssm_conv1d = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{il}), false, false);
                    lw.ssm_dt_bias = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{il}), false, false);
                    lw.ssm_a = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{il}), false, true);
                    // linear_attn.norm is standard RMSNormGated (NO +1.0!)
                    lw.ssm_norm = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{il}), false, false);
                    lw.ssm_out = try ups[s].pushProjDense(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj", .{il}));
                } else {
                    stage_attn_cnt[s] += 1;
                    lw.attn_q = try ups[s].pushProjDense(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{il}));
                    lw.attn_k = try ups[s].pushProjDense(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{il}));
                    lw.attn_v = try ups[s].pushProjDense(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{il}));
                    lw.attn_output = try ups[s].pushProjDense(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{il}));
                    lw.attn_q_norm = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{il}), true, false);
                    lw.attn_k_norm = try ups[s].pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{il}), true, false);
                    if (cfg.hasQsa()) {
                        lw.qsa = try ups[s].pushQsa(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn", .{il}), stage_qsa_cnt[s]);
                        stage_qsa_cnt[s] += 1;
                    }
                }

                if (cfg.isMoe()) {
                    lw.moe = try ups[s].pushMoe(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp", .{il}), cfg);
                } else {
                    lw.ffn_gate = try ups[s].pushProj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{il}));
                    lw.ffn_up = try ups[s].pushProj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{il}));
                    lw.ffn_down = try ups[s].pushProj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{il}));
                }
                layers[il] = lw;
            }
        }

        // Upload MTP layer onto last stage if enabled
        var mtp = MtpWeights{};
        if (has_mtp) {
            mtp.present = true;
            mtp.is_qwen4 = cfg.is_qwen4;
            mtp.enorm = try ups[last_s].pushF32Vec("mtp.pre_fc_norm_embedding.weight", true, false);
            mtp.hnorm = try ups[last_s].pushF32Vec("mtp.pre_fc_norm_hidden.weight", true, false);
            if (cfg.is_qwen4) {
                mtp.fc_embedding = try ups[last_s].pushProj("mtp.fc_embedding");
                mtp.fc_hidden = try ups[last_s].pushProj("mtp.fc_hidden");
                mtp.hc_mixer = try ups[last_s].pushHyperConn("mtp.hyper_connection_mixer", false);
                var ml = LayerWeights{
                    .is_recurrent = false,
                    .attn_idx = 0,
                    .recr_idx = 0,
                    .attn_hc = try ups[last_s].pushHyperConn("mtp.layers.0.attn_hyper_connection", true),
                    .mlp_hc = try ups[last_s].pushHyperConn("mtp.layers.0.mlp_hyper_connection", true),
                    .attn_q = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.q_proj"),
                    .attn_k = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.k_proj"),
                    .attn_v = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.v_proj"),
                    .attn_output = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.o_proj"),
                    .attn_q_norm = try ups[last_s].pushF32Vec("mtp.layers.0.self_attn.q_norm.weight", true, false),
                    .attn_k_norm = try ups[last_s].pushF32Vec("mtp.layers.0.self_attn.k_norm.weight", true, false),
                };
                if (cfg.hasQsa()) {
                    ml.qsa = try ups[last_s].pushQsa("mtp.layers.0.self_attn", stage_qsa_cnt[last_s]);
                }
                ml.moe = try ups[last_s].pushMoe("mtp.layers.0.mlp", cfg);
                mtp.layer = ml;
            } else {
                mtp.eh_proj = try ups[last_s].pushProj("mtp.fc");
                mtp.shared_head_norm = try ups[last_s].pushF32Vec("mtp.norm.weight", true, false);
                mtp.layer = LayerWeights{
                    .is_recurrent = false,
                    .attn_idx = 0,
                    .recr_idx = 0,
                    .attn_norm = try ups[last_s].pushF32Vec("mtp.layers.0.input_layernorm.weight", true, false),
                    .post_attn_norm = try ups[last_s].pushF32Vec("mtp.layers.0.post_attention_layernorm.weight", true, false),
                    .attn_q = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.q_proj"),
                    .attn_k = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.k_proj"),
                    .attn_v = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.v_proj"),
                    .attn_output = try ups[last_s].pushProjDense("mtp.layers.0.self_attn.o_proj"),
                    .attn_q_norm = try ups[last_s].pushF32Vec("mtp.layers.0.self_attn.q_norm.weight", true, false),
                    .attn_k_norm = try ups[last_s].pushF32Vec("mtp.layers.0.self_attn.k_norm.weight", true, false),
                    .ffn_gate = try ups[last_s].pushProj("mtp.layers.0.mlp.gate_proj"),
                    .ffn_up = try ups[last_s].pushProj("mtp.layers.0.mlp.up_proj"),
                    .ffn_down = try ups[last_s].pushProj("mtp.layers.0.mlp.down_proj"),
                };
            }
        }

        for (0..n_stages) |s| try cuda.sync(cuda_ctxs[s]);

        return try finishInit(
            self,
            allocator,
            cfg,
            gpu_ids,
            cuda_ctxs[0..n_stages],
            stage_ranges,
            w_devs[0..n_stages],
            w_offs[0..n_stages],
            stage_attn_cnt[0..n_stages],
            stage_recr_cnt[0..n_stages],
            stage_qsa_cnt[0..n_stages],
            null,
            mtp_token_embd,
            host_embed_bf16,
            output_norm,
            trunk_hc_mixer,
            output_lm_head,
            mtp_lm_head_q4,
            ple,
            layers,
            mtp,
            1,
            true,
            opts,
        );
    }

    /// Initialize Engine from GGUF file (`Qwen3.8-27B-UD-Q4_K_M.gguf`)!
    pub fn initFromGguf(allocator: std.mem.Allocator, gf: *const gguf.GgufFile, opts: InitOptions) !*Engine {
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);

        const cfg = gf.config;
        const dev_id: i32 = if (opts.gpu_ids.len > 0) opts.gpu_ids[0] else opts.device_id;
        const cuda_ctx = try cuda.init(dev_id);
        errdefer cuda.destroy(cuda_ctx);

        var total_w_bytes: usize = 0;
        var t_it = gf.tensors.valueIterator();
        while (t_it.next()) |ti| {
            total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);
            total_w_bytes += ti.n_bytes;
        }
        total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);

        const weights_raw = try cuda.mallocOn(dev_id, total_w_bytes);
        errdefer cuda.freeOn(dev_id, weights_raw);
        const weights_dev: [*]u8 = @ptrCast(weights_raw);

        var gpu_map = std.StringHashMap(GpuTensor).init(allocator);
        defer gpu_map.deinit();
        try gpu_map.ensureTotalCapacity(gf.tensors.count());

        var cur_off: usize = 0;
        var upload_it = gf.tensors.iterator();
        while (upload_it.next()) |entry| {
            const name = entry.key_ptr.*;
            const ti = entry.value_ptr.*;
            cur_off = std.mem.alignForward(usize, cur_off, 256);
            const host_bytes = gf.getTensorBytes(ti);
            try cuda.h2d(cuda_ctx, @ptrCast(weights_dev + cur_off), @ptrCast(host_bytes.ptr), ti.n_bytes);
            try gpu_map.put(name, .{
                .ptr = @ptrCast(weights_dev + cur_off),
                .qtype = @intCast(@intFromEnum(ti.ggml_type)),
                .n_cols = @intCast(ti.dims[0]),
                .n_rows = @intCast(if (ti.n_dims > 1) ti.dims[1] else 1),
            });
            cur_off += ti.n_bytes;
        }
        try cuda.sync(cuda_ctx);

        const getT = struct {
            fn f(m: *const std.StringHashMap(GpuTensor), name: []const u8) !GpuTensor {
                return m.get(name) orelse {
                    std.debug.print("Missing required GGUF tensor: {s}\n", .{name});
                    return error.MissingTensor;
                };
            }
            fn f32p(m: *const std.StringHashMap(GpuTensor), name: []const u8) ![*]const f32 {
                const t = try f(m, name);
                return @ptrCast(@alignCast(t.ptr));
            }
        };

        const token_embd = try getT.f(&gpu_map, "token_embd.weight");
        const output_norm = try getT.f32p(&gpu_map, "output_norm.weight");
        const output_lm_head = gpu_map.get("output.weight") orelse token_embd;

        const layers = try allocator.alloc(LayerWeights, cfg.block_count);
        errdefer allocator.free(layers);

        var name_buf: [128]u8 = undefined;
        var attn_cnt: usize = 0;
        var recr_cnt: usize = 0;
        for (0..cfg.block_count) |il| {
            const is_recr = cfg.isRecurrent(@intCast(il));
            var lw = LayerWeights{
                .is_recurrent = is_recr,
                .attn_idx = attn_cnt,
                .recr_idx = recr_cnt,
                .attn_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{il})),
                .post_attn_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.post_attention_norm.weight", .{il})),
            };
            if (is_recr) {
                recr_cnt += 1;
                lw.attn_qkv = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_qkv.weight", .{il}));
                lw.attn_gate = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_gate.weight", .{il}));
                lw.ssm_alpha = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_alpha.weight", .{il}));
                lw.ssm_beta = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_beta.weight", .{il}));
                lw.ssm_conv1d = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_conv1d.weight", .{il}));
                lw.ssm_dt_bias = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_dt.bias", .{il}));
                lw.ssm_a = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_a", .{il}));
                lw.ssm_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_norm.weight", .{il}));
                lw.ssm_out = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_out.weight", .{il}));
            } else {
                attn_cnt += 1;
                lw.attn_q = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{il}));
                lw.attn_k = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{il}));
                lw.attn_v = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{il}));
                lw.attn_output = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{il}));
                lw.attn_q_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{il}));
                lw.attn_k_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{il}));
            }
            lw.ffn_gate = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{il}));
            lw.ffn_up = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{il}));
            lw.ffn_down = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{il}));
            layers[il] = lw;
        }

        var mtp = MtpWeights{};
        if (opts.enable_mtp and cfg.nextn_predict_layers > 0) {
            const il = cfg.block_count;
            if (gpu_map.get(try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.eh_proj.weight", .{il}))) |eh_proj| {
                mtp.present = true;
                mtp.eh_proj = eh_proj;
                mtp.enorm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.enorm.weight", .{il}));
                mtp.hnorm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.hnorm.weight", .{il}));
                mtp.shared_head_norm = if (gpu_map.get(try std.fmt.bufPrint(&name_buf, "blk.{d}.nextn.shared_head_norm.weight", .{il}))) |t|
                    @ptrCast(@alignCast(t.ptr))
                else
                    output_norm;
                mtp.layer = LayerWeights{
                    .is_recurrent = false,
                    .attn_idx = 0,
                    .recr_idx = 0,
                    .attn_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{il})),
                    .post_attn_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.post_attention_norm.weight", .{il})),
                    .attn_q = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{il})),
                    .attn_k = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{il})),
                    .attn_v = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{il})),
                    .attn_output = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{il})),
                    .attn_q_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{il})),
                    .attn_k_norm = try getT.f32p(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{il})),
                    .ffn_gate = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{il})),
                    .ffn_up = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{il})),
                    .ffn_down = try getT.f(&gpu_map, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{il})),
                };
            }
        }

        const g_arr = [_]i32{dev_id};
        const c_arr = [_]*cuda.CudaCtx{cuda_ctx};
        const r_arr = [_]StageRange{.{ .start = 0, .end = cfg.block_count }};
        const wd_arr = [_][*]u8{weights_dev};
        const wb_arr = [_]usize{total_w_bytes};
        const ac_arr = [_]usize{attn_cnt};
        const rc_arr = [_]usize{recr_cnt};
        const qc_arr = [_]usize{0};

        return try finishInit(
            self,
            allocator,
            cfg,
            &g_arr,
            &c_arr,
            &r_arr,
            &wd_arr,
            &wb_arr,
            &ac_arr,
            &rc_arr,
            &qc_arr,
            token_embd,
            null,
            null,
            output_norm,
            .{},
            output_lm_head,
            null,
            .{},
            layers,
            mtp,
            0,
            false,
            opts,
        );
    }

    fn finishInit(
        self: *Engine,
        allocator: std.mem.Allocator,
        cfg: gguf.ModelConfig,
        gpu_ids: []const i32,
        cuda_ctxs: []const *cuda.CudaCtx,
        stage_ranges: []const StageRange,
        w_devs: []const [*]u8,
        w_bytes: []const usize,
        stage_attn_cnt: []const usize,
        stage_recr_cnt: []const usize,
        stage_qsa_cnt: []const usize,
        token_embd: ?GpuTensor,
        mtp_token_embd: ?GpuTensor,
        host_embed_bf16: ?[]const u8,
        output_norm: ?[*]const f32,
        trunk_hc_mixer: HyperConnWeights,
        output_lm_head: GpuTensor,
        mtp_lm_head_q4: ?Int4G32Head,
        ple: PleWeights,
        layers: []LayerWeights,
        mtp: MtpWeights,
        gdn_head_grouped: c_int,
        is_fp8_model: bool,
        opts: InitOptions,
    ) !*Engine {
        const n_stages = gpu_ids.len;
        const n_embd: usize = cfg.embedding_length;
        const hc_dim: usize = cfg.hcDim();
        const hc_lowrank: usize = @max(@as(usize, cfg.hc_lowrank), @as(usize, cfg.hc_count));
        const n_ff: usize = @max(@as(usize, cfg.feed_forward_length), @max(@as(usize, cfg.moe_intermediate_size), @as(usize, cfg.shared_expert_intermediate_size)));
        const q_full_dim: usize = @as(usize, cfg.head_count) * cfg.key_length * 2;
        const q_dim: usize = @as(usize, cfg.head_count) * cfg.key_length;
        const kv_dim: usize = @as(usize, cfg.head_count_kv) * cfg.key_length;
        const conv_dim: usize = 2 * @as(usize, cfg.ssm_group_count) * cfg.ssm_state_size + cfg.ssm_inner_size;
        const max_deq_elems: usize = @max(n_ff * n_embd, @max(q_full_dim * n_embd, @max(hc_dim * n_embd, hc_dim * hc_lowrank)));
        const max_deq_bytes: usize = max_deq_elems * 2;
        const gdn_ws_bytes: usize = 200 * 1024 * 1024;
        const attn_scratch_bytes: usize = 16 * 1024 * 1024;

        const stages = try allocator.alloc(GpuStage, n_stages);
        errdefer allocator.free(stages);

        // 1. Allocate per-stage scratch buffers & recurrent slots first (before sizing KV pool!)
        var inited_stages: usize = 0;
        errdefer {
            for (0..inited_stages) |s| {
                cuda.hostFree(@ptrCast(stages[s].h_step_params));
                stages[s].rs_slot.deinit();
                cuda.freeOn(stages[s].device_id, @ptrCast(stages[s].scratch_base));
            }
        }

        const ScratchPlan = struct {
            off: usize = 0,
            fn reserve(p: *@This(), bytes: usize) usize {
                const a = std.mem.alignForward(usize, p.off, 256);
                p.off = a + @max(bytes, 256);
                return a;
            }
        };

        const eff_batch: usize = @max(@as(usize, 1), @min(MAX_BATCH, opts.max_batch));

        for (0..n_stages) |s| {
            const dev_id = gpu_ids[s];
            const r = stage_ranges[s];
            const is_last = (s == n_stages - 1);
            const has_ple = ple.present and cfg.ple_layer_id >= 0 and
                @as(usize, @intCast(cfg.ple_layer_id)) >= r.start and
                @as(usize, @intCast(cfg.ple_layer_id)) < r.end;
            const has_mtp = is_last and mtp.present;

            var sp = ScratchPlan{};
            const o_tok_ids = sp.reserve(MAX_PREFILL_CHUNK * @sizeOf(i32));
            const o_pt = sp.reserve(eff_batch * MAX_PAGES_PER_CTX * @sizeOf(i32));
            const o_mtp_pt = sp.reserve(if (has_mtp) MAX_PAGES_PER_CTX * @sizeOf(i32) else 256);
            const o_x_cur = sp.reserve(MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32));
            const o_x_norm = sp.reserve(MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32));
            const o_x_f16 = sp.reserve(MAX_PREFILL_CHUNK * @max(n_ff, hc_dim) * 2);
            const o_x_q8 = sp.reserve(if (!is_fp8_model) MAX_VERIFY_M * (n_ff / 32) * 36 else 256);
            const o_ffn_q8 = sp.reserve(if (!is_fp8_model) MAX_VERIFY_M * (n_ff / 32) * 36 else 256);
            const o_q_full = sp.reserve(MAX_PREFILL_CHUNK * @max(q_full_dim, conv_dim) * @sizeOf(f32));
            const o_q_rot = sp.reserve(MAX_PREFILL_CHUNK * @max(q_dim, conv_dim) * @sizeOf(f32));
            const o_gate = sp.reserve(MAX_PREFILL_CHUNK * @max(q_dim, cfg.ssm_inner_size) * @sizeOf(f32));
            const o_k = sp.reserve(MAX_PREFILL_CHUNK * @max(kv_dim, cfg.ssm_time_step_rank) * @sizeOf(f32));
            const o_v = sp.reserve(MAX_PREFILL_CHUNK * @max(kv_dim, cfg.ssm_time_step_rank) * @sizeOf(f32));
            const o_attn_out = sp.reserve(MAX_PREFILL_CHUNK * @max(q_dim, cfg.ssm_inner_size) * @sizeOf(f32));
            const o_attn_out_f16 = sp.reserve(MAX_PREFILL_CHUNK * @max(q_dim, cfg.ssm_inner_size) * 2);
            const o_delta = sp.reserve(MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
            const o_ffn_gate = sp.reserve(MAX_PREFILL_CHUNK * n_ff * @sizeOf(f32));
            const o_ffn_up = sp.reserve(MAX_PREFILL_CHUNK * n_ff * @sizeOf(f32));

            // Qwen4 HC scratch
            const o_hc_mid = sp.reserve(if (cfg.is_qwen4) MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
            const o_hc_low = sp.reserve(if (cfg.is_qwen4) MAX_PREFILL_CHUNK * hc_lowrank * @sizeOf(f32) else 256);
            const o_hc_low_f16 = sp.reserve(if (cfg.is_qwen4) MAX_PREFILL_CHUNK * hc_lowrank * 2 else 256);
            const o_hc_sub = sp.reserve(if (cfg.is_qwen4) MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);
            const o_hc_sub_f16 = sp.reserve(if (cfg.is_qwen4) MAX_PREFILL_CHUNK * n_embd * 2 else 256);
            const o_hc_inject = sp.reserve(if (cfg.is_qwen4) MAX_VERIFY_M * cfg.hc_count * @sizeOf(f32) else 256);

            // Qwen4 MoE scratch
            const moe_exp: usize = if (cfg.isMoe()) cfg.num_experts else 1;
            const moe_topk: usize = if (cfg.isMoe()) cfg.num_experts_per_tok else 1;
            const moe_inter: usize = if (cfg.isMoe()) cfg.moe_intermediate_size else 1;
            const o_moe_logits = sp.reserve(if (cfg.isMoe()) MAX_PREFILL_CHUNK * moe_exp * @sizeOf(f32) else 256);
            const o_moe_topk_ids = sp.reserve(if (cfg.isMoe()) MAX_PREFILL_CHUNK * moe_topk * @sizeOf(i32) else 256);
            const o_moe_topk_w = sp.reserve(if (cfg.isMoe()) MAX_PREFILL_CHUNK * moe_topk * @sizeOf(f32) else 256);
            const o_moe_inter = sp.reserve(if (cfg.isMoe()) MAX_VERIFY_M * moe_topk * moe_inter * @sizeOf(f32) else 256);
            const o_moe_down = sp.reserve(if (cfg.isMoe()) MAX_VERIFY_M * moe_topk * n_embd * @sizeOf(f32) else 256);
            const o_moe_meta = sp.reserve(if (cfg.isMoe()) 1024 * @sizeOf(i32) else 256);
            const o_shared_gl = sp.reserve(if (cfg.isMoe()) MAX_PREFILL_CHUNK * @sizeOf(f32) else 256);
            const o_shared_out = sp.reserve(if (cfg.isMoe()) MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);

            // Qwen4 QSA scratch
            const qsa_qk_dim: usize = if (cfg.hasQsa()) (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim else 1;
            const qsa_q_dim: usize = if (cfg.hasQsa()) cfg.indexer_n_heads * cfg.indexer_head_dim else 1;
            const qsa_block_topk: usize = if (cfg.hasQsa()) cfg.indexer_budget / cfg.indexer_compress_ratio else 1;
            const o_qsa_qk = sp.reserve(if (cfg.hasQsa()) MAX_PREFILL_CHUNK * qsa_qk_dim * @sizeOf(f32) else 256);
            const o_qsa_qf16 = sp.reserve(if (cfg.hasQsa()) MAX_PREFILL_CHUNK * qsa_q_dim * 2 else 256);
            const o_qsa_topb = sp.reserve(if (cfg.hasQsa()) MAX_PREFILL_CHUNK * qsa_block_topk * @sizeOf(i32) else 256);

            // Qwen4 PLE scratch
            const ple_dim: usize = if (has_ple) cfg.ple_embed_dim else 1;
            const o_ple_embd = sp.reserve(if (has_ple) MAX_PREFILL_CHUNK * ple_dim * @sizeOf(f32) else 256);
            const o_ple_embd16 = sp.reserve(if (has_ple) MAX_PREFILL_CHUNK * ple_dim * 2 else 256);
            const o_ple_key = sp.reserve(if (has_ple) MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
            const o_ple_val = sp.reserve(if (has_ple) MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);
            const o_ple_qn = sp.reserve(if (has_ple) MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
            const o_ple_gvn = sp.reserve(if (has_ple) MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);

            // Last-stage MTP & Logits scratch
            const o_h_nextn_batch = sp.reserve(if (has_mtp) MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
            const o_mtp_embd = sp.reserve(if (has_mtp) MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);
            const o_mtp_h = sp.reserve(if (has_mtp) MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
            const o_mtp_h_draft = sp.reserve(if (has_mtp) hc_dim * @sizeOf(f32) else 256);
            const o_mtp_e_proj = sp.reserve(if (has_mtp and cfg.is_qwen4) MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);
            const o_mtp_h_proj = sp.reserve(if (has_mtp and cfg.is_qwen4) MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
            const o_mtp_cat32 = sp.reserve(if (has_mtp and !cfg.is_qwen4) MAX_PREFILL_CHUNK * n_embd * 2 * @sizeOf(f32) else 256);
            const o_mtp_cat16 = sp.reserve(if (has_mtp and !cfg.is_qwen4) MAX_PREFILL_CHUNK * n_embd * 2 * 2 else 256);
            const o_mtp_catq8 = sp.reserve(if (has_mtp and !cfg.is_qwen4 and !is_fp8_model) MAX_VERIFY_M * (n_embd * 2 / 32) * 36 else 256);
            const o_logits = sp.reserve(if (is_last) MAX_VERIFY_M * cfg.vocab_size * @sizeOf(f32) else 256);
            const o_argmax = sp.reserve(if (is_last) MAX_VERIFY_M * @sizeOf(i32) else 256);
            const o_mtp_draft_ids = sp.reserve(if (has_mtp) (MAX_VERIFY_M + 2) * @sizeOf(i32) else 256);

            const o_attn_scr = sp.reserve(attn_scratch_bytes);
            const o_gdn_ws = sp.reserve(gdn_ws_bytes);
            const o_deq0 = sp.reserve(max_deq_bytes);
            const o_deq1 = sp.reserve(max_deq_bytes);
            const o_qkv_save = sp.reserve(@max(stage_recr_cnt[s], 1) * MAX_VERIFY_M * conv_dim * @sizeOf(f32));
            const o_step_params = sp.reserve(16 * @sizeOf(i32));

            const scratch_raw = try cuda.mallocOn(dev_id, sp.off);
            errdefer cuda.freeOn(dev_id, scratch_raw);
            const sb: [*]u8 = @ptrCast(scratch_raw);

            const h_step_raw = try cuda.hostAlloc(16 * @sizeOf(i32));
            errdefer cuda.hostFree(h_step_raw);
            const h_step_params: [*]i32 = @ptrCast(@alignCast(h_step_raw));

            // Stage recurrent slot (on last stage with QSA+MTP, +1 QSA ring for MTP!)
            const stage_qsa_rings = stage_qsa_cnt[s] + (if (cfg.hasQsa() and has_mtp) @as(usize, 1) else 0);
            const h_nextn_dim: usize = if (is_last) hc_dim else 0;
            const rs_slot = try kv_pool.RecurrentSlot.initStageSlots(
                cfg,
                dev_id,
                eff_batch,
                stage_recr_cnt[s],
                has_ple,
                stage_qsa_rings,
                h_nextn_dim,
                MAX_VERIFY_M,
            );

            stages[s] = GpuStage{
                .device_id = dev_id,
                .cuda_ctx = cuda_ctxs[s],
                .layer_start = r.start,
                .layer_end = r.end,
                .attn_count = stage_attn_cnt[s],
                .recr_count = stage_recr_cnt[s],
                .qsa_count = stage_qsa_cnt[s],
                .has_ple = has_ple,
                .has_mtp = has_mtp,
                .is_last = is_last,
                .weights_dev = w_devs[s],
                .weights_bytes = w_bytes[s],
                .main_kv = undefined,
                .mtp_kv = null,
                .qsa_k_comp = null,
                .mtp_qsa_k_comp = null,
                .rs_slot = rs_slot,
                .scratch_base = sb,
                .scratch_bytes = sp.off,
                .d_tok_ids = @ptrCast(@alignCast(sb + o_tok_ids)),
                .d_page_table = @ptrCast(@alignCast(sb + o_pt)),
                .d_mtp_page_table = @ptrCast(@alignCast(sb + o_mtp_pt)),
                .d_x_cur = @ptrCast(@alignCast(sb + o_x_cur)),
                .d_x_norm = @ptrCast(@alignCast(sb + o_x_norm)),
                .d_x_f16 = @ptrCast(sb + o_x_f16),
                .d_x_q8_1 = @ptrCast(sb + o_x_q8),
                .d_ffn_q8_1 = @ptrCast(sb + o_ffn_q8),
                .d_q_full = @ptrCast(@alignCast(sb + o_q_full)),
                .d_q_rot = @ptrCast(@alignCast(sb + o_q_rot)),
                .d_gate = @ptrCast(@alignCast(sb + o_gate)),
                .d_k = @ptrCast(@alignCast(sb + o_k)),
                .d_v = @ptrCast(@alignCast(sb + o_v)),
                .d_attn_out = @ptrCast(@alignCast(sb + o_attn_out)),
                .d_attn_out_f16 = @ptrCast(sb + o_attn_out_f16),
                .d_delta = @ptrCast(@alignCast(sb + o_delta)),
                .d_ffn_gate = @ptrCast(@alignCast(sb + o_ffn_gate)),
                .d_ffn_up = @ptrCast(@alignCast(sb + o_ffn_up)),
                .d_hc_mid = @ptrCast(@alignCast(sb + o_hc_mid)),
                .d_hc_low = @ptrCast(@alignCast(sb + o_hc_low)),
                .d_hc_low_f16 = @ptrCast(sb + o_hc_low_f16),
                .d_hc_sub = @ptrCast(@alignCast(sb + o_hc_sub)),
                .d_hc_sub_f16 = @ptrCast(sb + o_hc_sub_f16),
                .d_hc_inject = @ptrCast(@alignCast(sb + o_hc_inject)),
                .d_moe_logits = @ptrCast(@alignCast(sb + o_moe_logits)),
                .d_moe_topk_ids = @ptrCast(@alignCast(sb + o_moe_topk_ids)),
                .d_moe_topk_w = @ptrCast(@alignCast(sb + o_moe_topk_w)),
                .d_moe_inter = @ptrCast(@alignCast(sb + o_moe_inter)),
                .d_moe_down = @ptrCast(@alignCast(sb + o_moe_down)),
                .d_moe_meta = @ptrCast(@alignCast(sb + o_moe_meta)),
                .d_shared_gate_logit = @ptrCast(@alignCast(sb + o_shared_gl)),
                .d_shared_out = @ptrCast(@alignCast(sb + o_shared_out)),
                .d_qsa_qk_raw = @ptrCast(@alignCast(sb + o_qsa_qk)),
                .d_qsa_q_f16 = @ptrCast(sb + o_qsa_qf16),
                .d_qsa_top_blocks = @ptrCast(@alignCast(sb + o_qsa_topb)),
                .d_ple_embd = @ptrCast(@alignCast(sb + o_ple_embd)),
                .d_ple_embd_f16 = @ptrCast(sb + o_ple_embd16),
                .d_ple_key = @ptrCast(@alignCast(sb + o_ple_key)),
                .d_ple_val = @ptrCast(@alignCast(sb + o_ple_val)),
                .d_ple_qnorm = @ptrCast(@alignCast(sb + o_ple_qn)),
                .d_ple_gv_norm = @ptrCast(@alignCast(sb + o_ple_gvn)),
                .d_h_nextn_batch = @ptrCast(@alignCast(sb + o_h_nextn_batch)),
                .d_mtp_embd = @ptrCast(@alignCast(sb + o_mtp_embd)),
                .d_mtp_h = @ptrCast(@alignCast(sb + o_mtp_h)),
                .d_mtp_h_draft = @ptrCast(@alignCast(sb + o_mtp_h_draft)),
                .d_mtp_e_proj = @ptrCast(@alignCast(sb + o_mtp_e_proj)),
                .d_mtp_h_proj = @ptrCast(@alignCast(sb + o_mtp_h_proj)),
                .d_mtp_concat_f32 = @ptrCast(@alignCast(sb + o_mtp_cat32)),
                .d_mtp_concat_f16 = @ptrCast(sb + o_mtp_cat16),
                .d_mtp_concat_q8 = @ptrCast(sb + o_mtp_catq8),
                .d_logits = @ptrCast(@alignCast(sb + o_logits)),
                .d_argmax_out = @ptrCast(@alignCast(sb + o_argmax)),
                .d_mtp_draft_ids = @ptrCast(@alignCast(sb + o_mtp_draft_ids)),
                .d_attn_scratch = @ptrCast(@alignCast(sb + o_attn_scr)),
                .d_gdn_ws = @ptrCast(sb + o_gdn_ws),
                .d_gdn_ws_bytes = gdn_ws_bytes,
                .d_deq_f16 = .{ @ptrCast(sb + o_deq0), @ptrCast(sb + o_deq1) },
                .d_tmp_qkv_save = @ptrCast(@alignCast(sb + o_qkv_save)),
                .d_step_params = @ptrCast(@alignCast(sb + o_step_params)),
                .h_step_params = h_step_params,
            };
            inited_stages = s + 1;
        }

        // 2. Auto-size FP8 KV Pool & QSA Compressed-K Pool across ALL stages!
        const headroom: usize = 640 * 1024 * 1024;
        var actual_pages: usize = @min(opts.kv_pages, MAX_PAGES_PER_CTX);
        const kv_lb = cuda.kvLayerBytes(cfg.head_count_kv);
        for (stages) |st| {
            var free_b: usize = 0;
            var total_b: usize = 0;
            cuda.getMemInfoOn(st.device_id, &free_b, &total_b);
            const kv_layers_here = st.attn_count + (if (st.has_mtp) @as(usize, 1) else 0);
            const qsa_layers_here = if (cfg.hasQsa()) (st.qsa_count * eff_batch + (if (st.has_mtp) @as(usize, 1) else 0)) else 0;
            const per_page_bytes = kv_layers_here * kv_lb + qsa_layers_here * (cuda.KV_BLOCK_SIZE / 4) * cfg.indexer_head_dim * 2;
            if (per_page_bytes > 0) {
                const max_fit = if (free_b > headroom) (free_b - headroom) / per_page_bytes else 512;
                actual_pages = @min(actual_pages, max_fit);
            }
        }
        actual_pages = @max(actual_pages, 64);
        const max_qsa_blocks = actual_pages * (cuda.KV_BLOCK_SIZE / 4);

        var kv_inited: usize = 0;
        errdefer {
            for (0..kv_inited) |s| {
                if (stages[s].mtp_qsa_k_comp) |*mq| mq.deinit();
                if (stages[s].qsa_k_comp) |*qk| qk.deinit();
                if (stages[s].mtp_kv) |*mk| mk.deinit();
                stages[s].main_kv.deinit();
            }
        }
        for (stages, 0..) |*st, s| {
            st.main_kv = try kv_pool.PagedKvPool.initOn(allocator, st.device_id, st.attn_count, cfg.head_count_kv, actual_pages);
            if (st.has_mtp) {
                st.mtp_kv = try kv_pool.PagedKvPool.initOn(allocator, st.device_id, 1, cfg.head_count_kv, actual_pages);
            }
            if (cfg.hasQsa() and st.qsa_count > 0) {
                st.qsa_k_comp = try kv_pool.QsaCompressedKPool.initOnSlots(st.device_id, eff_batch, st.qsa_count, max_qsa_blocks, cfg.indexer_head_dim);
            }
            if (cfg.hasQsa() and st.has_mtp) {
                st.mtp_qsa_k_comp = try kv_pool.QsaCompressedKPool.initOn(st.device_id, 1, max_qsa_blocks, cfg.indexer_head_dim);
            }
            kv_inited = s + 1;
        }

        const h_logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(h_logits);
        const embed_n = MAX_PREFILL_CHUNK * n_embd;
        const h_embed_raw = try cuda.hostAlloc(embed_n * @sizeOf(f32));
        errdefer cuda.hostFree(h_embed_raw);
        const h_embed_scratch: []f32 = @as([*]f32, @ptrCast(@alignCast(h_embed_raw)))[0..embed_n];

        const h_mtp_embed_raw = try cuda.hostAlloc(embed_n * @sizeOf(f32));
        errdefer cuda.hostFree(h_mtp_embed_raw);
        const h_mtp_embed_scratch: []f32 = @as([*]f32, @ptrCast(@alignCast(h_mtp_embed_raw)))[0..embed_n];

        const ple_n: usize = if (ple.present) MAX_PREFILL_CHUNK * cfg.ple_embed_dim else 1;
        const h_ple_raw = try cuda.hostAlloc(ple_n * @sizeOf(f32));
        errdefer cuda.hostFree(h_ple_raw);
        const h_ple_scratch: []f32 = @as([*]f32, @ptrCast(@alignCast(h_ple_raw)))[0..ple_n];

        const clamped_draft = @max(@as(usize, 1), @min(MAX_MTP_DRAFT, opts.mtp_draft_n));

        self.* = Engine{
            .allocator = allocator,
            .cfg = cfg,
            .stages = stages,
            .gdn_head_grouped = gdn_head_grouped,
            .is_fp8_model = is_fp8_model,
            .host_embed_bf16 = host_embed_bf16,
            .h_embed_scratch = h_embed_scratch,
            .h_mtp_embed_scratch = h_mtp_embed_scratch,
            .h_ple_scratch = h_ple_scratch,
            .token_embd = token_embd,
            .mtp_token_embd = mtp_token_embd,
            .output_norm = output_norm,
            .trunk_hc_mixer = trunk_hc_mixer,
            .output_lm_head = output_lm_head,
            .mtp_lm_head_q4 = mtp_lm_head_q4,
            .ple = ple,
            .layers = layers,
            .mtp = mtp,
            .salt_mgr = undefined,
            .h_logits = h_logits,
            .use_mtp = mtp.present,
            .mtp_draft_n = clamped_draft,
            .adaptive_mtp_enabled = opts.adaptive_mtp,
            .use_cuda_graph = opts.use_cuda_graph,
            .max_batch = eff_batch,
            .prof_enabled = (std.posix.getenv("ORLM_PROFILE") != null),
        };

        var handles: [MAX_GPUS]salt_cache.StageCacheHandle = undefined;
        for (self.stages, 0..) |*st, s| {
            handles[s] = .{
                .cuda_ctx = st.cuda_ctx,
                .main_kv = &st.main_kv,
                .rs_slot = &st.rs_slot,
                .qsa_k_comp = if (st.qsa_k_comp != null) &st.qsa_k_comp.? else null,
            };
        }
        const last_st = &self.stages[self.stages.len - 1];
        const host_ram_bytes = opts.host_ram_gb * 1024 * 1024 * 1024;
        self.salt_mgr = try salt_cache.SaltContextManager.init(
            allocator,
            handles[0..n_stages],
            if (last_st.mtp_kv != null) &last_st.mtp_kv.? else null,
            if (last_st.mtp_qsa_k_comp != null) &last_st.mtp_qsa_k_comp.? else null,
            host_ram_bytes,
            opts.max_contexts,
            opts.spill_dir,
        );

        std.debug.print(
            "[ORLM] Ready ({s}, {s}, {d} GPU PP): FP8-KV={d} pages ({d} tok), host-RAM={d}GB, max-ctx={d}, max-batch={d}, MTP={} (draft={d}, adaptive={}), graph={}\n",
            .{
                cfg.name,
                if (is_fp8_model) (if (cfg.is_qwen4) "Qwen4-MoE-FP8" else "FP8-Safetensors") else "GGUF",
                n_stages,
                actual_pages,
                actual_pages * cuda.KV_BLOCK_SIZE,
                opts.host_ram_gb,
                opts.max_contexts,
                self.max_batch,
                self.use_mtp,
                self.mtp_draft_n,
                self.adaptive_mtp_enabled,
                self.use_cuda_graph,
            },
        );
        for (self.stages, 0..) |st, s| {
            var free_b: usize = 0;
            var total_b: usize = 0;
            cuda.getMemInfoOn(st.device_id, &free_b, &total_b);
            std.debug.print(
                "  Stage {d} [GPU {d}]: layers [{d}..{d}) (attn={d}, gdn={d}, ple={}, mtp={}), weights={d:.2}GB, scratch={d:.2}GB, VRAM-free={d:.2}/{d:.2}GB\n",
                .{
                    s,
                    st.device_id,
                    st.layer_start,
                    st.layer_end,
                    st.attn_count,
                    st.recr_count,
                    st.has_ple,
                    st.has_mtp,
                    @as(f64, @floatFromInt(st.weights_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(st.scratch_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(free_b)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(total_b)) / (1024.0 * 1024.0 * 1024.0),
                },
            );
        }
        if (self.use_cuda_graph and !self.prof_enabled) {
            self.warmupGraphs() catch |err| {
                std.debug.print("[ORLM] Warning: CUDA Graph pre-warm failed ({s}), falling back to lazy capture\n", .{@errorName(err)});
            };
        }
        return self;
    }

    /// Pre-capture fixed-topology CUDA Graphs for Decode + MTP + Commit at startup (zero GPU execution!).
    /// Eliminates first-request cold-capture latency (~0.2-0.6s) so request #0 runs at steady-state tok/s!
    fn warmupGraphs(self: *Engine) !void {
        const t0 = std.time.milliTimestamp();
        var n_captured: usize = 0;
        const dummy_toks: [MAX_VERIFY_M]i32 = .{0} ** MAX_VERIFY_M;
        const dummy_one = [_]i32{0};
        const sparse_modes: usize = if (self.cfg.hasQsa()) 2 else 1;

        for (self.stages, 0..) |*st, s_idx| {
            cuda.bindThread(st.cuda_ctx);
            if (self.use_mtp) {
                const m_min: usize = if (self.adaptive_mtp_enabled) 2 else (1 + self.mtp_draft_n);
                const m_max: usize = 1 + self.mtp_draft_n;
                for (m_min..m_max + 1) |m| {
                    for (0..2) |phase| {
                        for (0..sparse_modes) |sp_i| {
                            const gslot = &st.trunk_graphs[m][phase][sp_i][1];
                            if (gslot.* == null) {
                                const g = try cuda.graphBegin(st.cuda_ctx);
                                var ended = false;
                                errdefer {
                                    if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                                    cuda.graphDestroy(g);
                                }
                                try self.enqueueTrunkStage(
                                    st,
                                    s_idx,
                                    null,
                                    0,
                                    dummy_toks[0..m],
                                    0,
                                    st.d_step_params,
                                    st.d_step_params + 1,
                                    sp_i != 0,
                                    true,
                                    m,
                                    true,
                                    0,
                                    1,
                                    phase,
                                );
                                ended = true;
                                try cuda.graphEnd(st.cuda_ctx, g);
                                gslot.* = g;
                                n_captured += 1;
                            }
                        }
                    }
                }
                // Final 1-token decode step (M=1, save_pending=0)
                for (0..sparse_modes) |sp_i| {
                    const gslot = &st.trunk_graphs[1][0][sp_i][0];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        try self.enqueueTrunkStage(
                            st,
                            s_idx,
                            null,
                            0,
                            dummy_toks[0..1],
                            0,
                            st.d_step_params,
                            st.d_step_params + 1,
                            sp_i != 0,
                            true,
                            1,
                            self.use_mtp,
                            0,
                            0,
                            0,
                        );
                        ended = true;
                        try cuda.graphEnd(st.cuda_ctx, g);
                        gslot.* = g;
                        n_captured += 1;
                    }
                }
                // Commit graphs for n_committed = 1 .. 1 + mtp_draft_n
                for (1..m_max + 1) |nc| {
                    const gslot = &st.commit_graphs[nc];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        try self.enqueueCommitStage(st, 0, st.d_step_params, @intCast(nc));
                        ended = true;
                        try cuda.graphEnd(st.cuda_ctx, g);
                        gslot.* = g;
                        n_captured += 1;
                    }
                }
            } else {
                for (0..sparse_modes) |sp_i| {
                    const gslot = &st.trunk_graphs[1][0][sp_i][0];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        try self.enqueueTrunkStage(
                            st,
                            s_idx,
                            null,
                            0,
                            dummy_toks[0..1],
                            0,
                            st.d_step_params,
                            st.d_step_params + 1,
                            sp_i != 0,
                            true,
                            1,
                            false,
                            0,
                            0,
                            0,
                        );
                        ended = true;
                        try cuda.graphEnd(st.cuda_ctx, g);
                        gslot.* = g;
                        n_captured += 1;
                    }
                }
            }
        }

        if (self.use_mtp and self.mtp_token_embd != null) {
            const last_st = &self.stages[self.stages.len - 1];
            const last_slot = &last_st.rs_slot;
            const mtp_qsa_idx: usize = last_st.qsa_count;
            cuda.bindThread(last_st.cuda_ctx);

            const d_min: usize = if (self.adaptive_mtp_enabled) 2 else self.mtp_draft_n;
            for (d_min..self.mtp_draft_n + 1) |n_draft| {
                if (n_draft <= 1) continue;
                for (0..sparse_modes) |sp_i| {
                    const gslot = &last_st.mtp_draft_graphs[n_draft][sp_i];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(last_st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        if (self.cfg.hasQsa()) {
                            try cuda.d2d(
                                last_st.cuda_ctx,
                                @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)),
                                @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)),
                                last_slot.qsa_ring_layer_bytes,
                            );
                        }
                        for (1..n_draft) |d| {
                            try self.forwardMtp(
                                &dummy_one,
                                last_st.d_mtp_draft_ids + (d - 1),
                                last_st.d_mtp_h_draft,
                                d,
                                last_st.d_step_params + 2,
                                sp_i != 0,
                                last_st.d_mtp_h_draft,
                                true,
                                true,
                                last_st.d_mtp_draft_ids + d,
                                true,
                            );
                        }
                        if (self.cfg.hasQsa()) {
                            try cuda.d2d(
                                last_st.cuda_ctx,
                                @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)),
                                @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)),
                                last_slot.qsa_ring_layer_bytes,
                            );
                        }
                        ended = true;
                        try cuda.graphEnd(last_st.cuda_ctx, g);
                        gslot.* = g;
                        n_captured += 1;
                    }
                }
            }

            for (1..1 + self.mtp_draft_n + 1) |nc| {
                for (0..sparse_modes) |sp_i| {
                    const gslot = &last_st.mtp_extend_graphs[nc][sp_i];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(last_st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        try self.forwardMtp(
                            dummy_toks[0..nc],
                            last_st.d_tok_ids,
                            last_st.d_h_nextn_batch,
                            0,
                            last_st.d_step_params + 3,
                            sp_i != 0,
                            last_st.d_mtp_h_draft,
                            true,
                            true,
                            last_st.d_mtp_draft_ids,
                            true,
                        );
                        ended = true;
                        try cuda.graphEnd(last_st.cuda_ctx, g);
                        gslot.* = g;
                        n_captured += 1;
                    }
                }
            }
        }

        const dt = std.time.milliTimestamp() - t0;
        std.debug.print("[ORLM] CUDA Graphs pre-warmed: {d} graphs in {d} ms\n", .{ n_captured, dt });
    }

    pub fn deinit(self: *Engine) void {
        self.salt_mgr.deinit();
        cuda.hostFree(@ptrCast(self.h_ple_scratch.ptr));
        cuda.hostFree(@ptrCast(self.h_mtp_embed_scratch.ptr));
        cuda.hostFree(@ptrCast(self.h_embed_scratch.ptr));
        self.allocator.free(self.h_logits);
        if (self.ple.shards.len > 0) self.allocator.free(self.ple.shards);
        self.allocator.free(self.layers);
        for (self.stages) |*st| {
            cuda.bindThread(st.cuda_ctx);
            for (&st.trunk_graphs) |*by_m| {
                for (by_m) |*by_p| {
                    for (by_p) |*by_s| {
                        for (by_s) |*gopt| {
                            if (gopt.*) |g| {
                                cuda.graphDestroy(g);
                                gopt.* = null;
                            }
                        }
                    }
                }
            }
            for (&st.mtp_draft_graphs) |*by_d| {
                for (by_d) |*gopt| {
                    if (gopt.*) |g| {
                        cuda.graphDestroy(g);
                        gopt.* = null;
                    }
                }
            }
            for (&st.mtp_extend_graphs) |*by_n| {
                for (by_n) |*gopt| {
                    if (gopt.*) |g| {
                        cuda.graphDestroy(g);
                        gopt.* = null;
                    }
                }
            }
            for (&st.commit_graphs) |*gopt| {
                if (gopt.*) |g| {
                    cuda.graphDestroy(g);
                    gopt.* = null;
                }
            }
            cuda.hostFree(@ptrCast(st.h_step_params));
            if (st.mtp_qsa_k_comp) |*mq| mq.deinit();
            if (st.qsa_k_comp) |*qk| qk.deinit();
            if (st.mtp_kv) |*mk| mk.deinit();
            st.main_kv.deinit();
            st.rs_slot.deinit();
            cuda.freeOn(st.device_id, @ptrCast(st.scratch_base));
            cuda.freeOn(st.device_id, @ptrCast(st.weights_dev));
            cuda.destroy(st.cuda_ctx);
        }
        self.allocator.free(self.stages);
        self.allocator.destroy(self);
    }

    pub fn maxContextTokens(self: *const Engine) usize {
        return self.stages[0].main_kv.max_pages * cuda.KV_BLOCK_SIZE;
    }

    fn embedLookup(self: *Engine, st: *GpuStage, tokens: []const i32, dst_dev: [*]f32, use_mtp_buf: bool) !void {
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
                    dst_row[k] = safetensors.SafetensorsDir.bf16ToF32(bits);
                }
            }
            try cuda.h2d(st.cuda_ctx, @ptrCast(dst_dev), @ptrCast(h_buf.ptr), tokens.len * n_embd * @sizeOf(f32));
            if (tokens.len > MAX_VERIFY_M) try cuda.sync(st.cuda_ctx);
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
    fn pleLookup(
        self: *Engine,
        st: *GpuStage,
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

        const Worker = struct {
            ple: *const PleWeights,
            hist: []const i32,
            toks: []const i32,
            pos_start: usize,
            eos: i64,
            ple_dim: usize,
            head_dim: usize,
            out: []f32,
            m0: usize,
            m1: usize,

            fn run(w: @This()) void {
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
        };

        if (M >= 64) {
            const n_threads: usize = @min(8, M / 16);
            var threads: [8]?std.Thread = .{null} ** 8;
            const per = (M + n_threads - 1) / n_threads;
            for (0..n_threads) |ti| {
                const m0 = ti * per;
                if (m0 >= M) break;
                const m1 = @min(M, m0 + per);
                const w = Worker{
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
                threads[ti] = std.Thread.spawn(.{}, Worker.run, .{w}) catch blk: {
                    w.run();
                    break :blk null;
                };
            }
            for (threads) |th| if (th) |h| h.join();
        } else {
            (Worker{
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
            }).run();
        }

        try cuda.h2d(st.cuda_ctx, @ptrCast(dst_dev), @ptrCast(self.h_ple_scratch.ptr), M * ple_dim * @sizeOf(f32));
        if (M > MAX_VERIFY_M) try cuda.sync(st.cuda_ctx);
    }

    fn linearDecode(st: *GpuStage, w: GpuTensor, x_q8: ?*const anyopaque, x_f32: [*]const f32, y: [*]f32, M: i32, add_to_y: i32) !void {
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

    fn dequantWeight(st: *GpuStage, w: GpuTensor, dst_f16: *anyopaque, use_deq_stream: c_int) !void {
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

    fn prefetchDequant(st: *GpuStage, w: GpuTensor, slot: i32) !void {
        try cuda.check(cuda.c.orlm_cuda_dequant_wait_compute(st.cuda_ctx, slot));
        try dequantWeight(st, w, st.d_deq_f16[@intCast(slot & 1)], 1);
    }

    fn gemmPrefetched(st: *GpuStage, w: GpuTensor, slot: i32, a_f16: *const anyopaque, c_f32: [*]f32, M: i32, beta_one: i32) !void {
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

    fn linearPrefillSync(st: *GpuStage, w: GpuTensor, a_f16: *const anyopaque, c_f32: [*]f32, M: i32, beta_one: i32) !void {
        try dequantWeight(st, w, st.d_deq_f16[0], 0);
        try cuda.check(cuda.c.orlm_gemm_f16_tc(st.cuda_ctx, a_f16, st.d_deq_f16[0], c_f32, M, w.n_rows, w.n_cols, beta_one));
    }

    fn uploadPageTable(self: *Engine, ctx: *const salt_cache.SaltContext) !void {
        const slot_idx = ctx.rs_slot_idx orelse 0;
        if (ctx.main_pages.items.len > 0) {
            const n_bytes = ctx.main_pages.items.len * @sizeOf(i32);
            for (self.stages) |*st| {
                if (st.attn_count > 0) {
                    try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_page_table + slot_idx * MAX_PAGES_PER_CTX), @ptrCast(ctx.main_pages.items.ptr), n_bytes);
                }
            }
        }
        if (slot_idx == 0 and ctx.mtp_pages.items.len > 0) {
            const last_st = &self.stages[self.stages.len - 1];
            try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_page_table), @ptrCast(ctx.mtp_pages.items.ptr), ctx.mtp_pages.items.len * @sizeOf(i32));
        }
    }

    fn uploadPageTableFrom(self: *Engine, ctx: *const salt_cache.SaltContext, start_page: usize) !void {
        const slot_idx = ctx.rs_slot_idx orelse 0;
        if (ctx.main_pages.items.len > start_page) {
            const n = ctx.main_pages.items.len - start_page;
            for (self.stages) |*st| {
                if (st.attn_count > 0) {
                    try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_page_table + slot_idx * MAX_PAGES_PER_CTX + start_page), @ptrCast(ctx.main_pages.items.ptr + start_page), n * @sizeOf(i32));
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
    fn hcMix(
        self: *const Engine,
        st: *GpuStage,
        hc: HyperConnWeights,
        h_in: [*]const f32,
        h_norm_out: [*]f32,
        sub_f32: [*]f32,
        sub_f16: ?*anyopaque,
        M: i32,
        is_prefill: bool,
        skip_norm: bool,
    ) !void {
        const hc_count: i32 = @intCast(self.cfg.hc_count);
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const hc_low: i32 = @intCast(self.cfg.hc_lowrank);
        const hc_dim: i32 = @intCast(self.cfg.hcDim());
        const eps = self.cfg.rms_eps;

        if (!skip_norm) {
            try cuda.check(cuda.c.orlm_grouped_rmsnorm(
                st.cuda_ctx,
                h_in,
                hc.hc_norm,
                h_norm_out,
                if (is_prefill) st.d_x_f16 else null,
                M,
                hc_count,
                n_embd,
                eps,
            ));
        }

        if (!is_prefill and hc.down.qtype == cuda.c.ORLM_TYPE_BF16 and hc.up.qtype == cuda.c.ORLM_TYPE_BF16 and hc_count == 4 and hc_low == 256) {
            const w_inj: ?[*]const u16 = if (hc.inject) |inj| @ptrCast(@alignCast(inj.ptr)) else null;
            const out_inj: ?[*]f32 = if (hc.inject != null) st.d_hc_inject else null;
            try cuda.check(cuda.c.orlm_hc_down_silu_inject(
                st.cuda_ctx,
                @ptrCast(@alignCast(hc.down.ptr)),
                w_inj,
                h_norm_out,
                st.d_hc_low,
                out_inj,
                M,
                hc_low,
                hc_count,
                hc_dim,
            ));
            try cuda.check(cuda.c.orlm_hc_up_gate_reduce(
                st.cuda_ctx,
                @ptrCast(@alignCast(hc.up.ptr)),
                st.d_hc_low,
                h_norm_out,
                sub_f32,
                M,
                hc_count,
                n_embd,
                hc_low,
            ));
            return;
        }

        if (is_prefill) {
            try linearPrefillSync(st, hc.down, st.d_x_f16, st.d_hc_low, M, 0);
        } else {
            try linearDecode(st, hc.down, null, h_norm_out, st.d_hc_low, M, 0);
        }
        try cuda.check(cuda.c.orlm_scale_silu(
            st.cuda_ctx,
            st.d_hc_low,
            if (is_prefill) st.d_hc_low_f16 else null,
            1.0 / @as(f32, @floatFromInt(hc_count)),
            @as(usize, @intCast(M)) * @as(usize, @intCast(hc_low)),
        ));
        if (is_prefill) {
            try linearPrefillSync(st, hc.up, st.d_hc_low_f16, st.d_hc_mid, M, 0);
        } else {
            try linearDecode(st, hc.up, null, st.d_hc_low, st.d_hc_mid, M, 0);
        }
        try cuda.check(cuda.c.orlm_hc_mix_gate_reduce(
            st.cuda_ctx,
            h_norm_out,
            st.d_hc_mid,
            sub_f32,
            sub_f16,
            M,
            hc_count,
            n_embd,
        ));
    }

    /// Qwen4 Hyper-Connection Combine: h_inout += block_out * (2 * sigmoid((h_norm @ inject^T) / hc_count))
    /// During decode, reuses precomputed `st.d_hc_inject` from `hcMix` (and optionally fuses next grouped RMSNorm!).
    fn hcCombine(
        self: *const Engine,
        st: *GpuStage,
        hc: HyperConnWeights,
        h_inout: [*]f32,
        block_out: [*]const f32,
        h_norm: [*]const f32,
        next_norm_w: ?[*]const f32,
        next_h_norm_out: ?[*]f32,
        M: i32,
        is_prefill: bool,
    ) !void {
        const inject = hc.inject.?;
        const hc_count: i32 = @intCast(self.cfg.hc_count);
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const hc_low: i32 = @intCast(self.cfg.hc_lowrank);
        const hc_dim: usize = self.cfg.hcDim();
        const used_fused_mix = (!is_prefill and hc.down.qtype == cuda.c.ORLM_TYPE_BF16 and hc.up.qtype == cuda.c.ORLM_TYPE_BF16 and hc_count == 4 and hc_low == 256);

        var inj_logits: [*]const f32 = st.d_hc_low;
        if (used_fused_mix) {
            inj_logits = st.d_hc_inject;
        } else if (is_prefill) {
            try cuda.check(cuda.c.orlm_f32_to_f16(st.cuda_ctx, h_norm, st.d_x_f16, @as(usize, @intCast(M)) * hc_dim));
            try linearPrefillSync(st, inject, st.d_x_f16, st.d_hc_low, M, 0);
        } else {
            try linearDecode(st, inject, null, h_norm, st.d_hc_low, M, 0);
        }

        if (!is_prefill and next_norm_w != null and next_h_norm_out != null) {
            try cuda.check(cuda.c.orlm_hc_combine_grouped_rmsnorm(
                st.cuda_ctx,
                h_inout,
                block_out,
                inj_logits,
                next_norm_w.?,
                next_h_norm_out.?,
                M,
                hc_count,
                n_embd,
                self.cfg.rms_eps,
            ));
        } else {
            try cuda.check(cuda.c.orlm_hc_combine(st.cuda_ctx, h_inout, block_out, inj_logits, M, hc_count, n_embd));
        }
    }

    fn profMark(self: *Engine, st: *GpuStage, acc: *i64, t0: *i64) void {
        if (!self.prof_enabled) return;
        cuda.sync(st.cuda_ctx) catch {};
        const now = std.time.microTimestamp();
        acc.* += (now - t0.*);
        t0.* = now;
    }

    /// Qwen4 PLE Block GPU kernels (assumes `st.d_ple_embd` was already uploaded via `pleLookup`!)
    fn runPleLayerGpu(
        self: *Engine,
        st: *GpuStage,
        slot_idx: usize,
        M: i32,
        is_prefill: bool,
        save_pending: i32,
    ) !void {
        const ple = &self.ple;
        const hc_count: i32 = @intCast(self.cfg.hc_count);
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const hc_dim: usize = self.cfg.hcDim();
        const eps = self.cfg.rms_eps;
        const slot = &st.rs_slot;

        if (is_prefill) {
            try cuda.check(cuda.c.orlm_f32_to_f16(st.cuda_ctx, st.d_ple_embd, st.d_ple_embd_f16, @as(usize, @intCast(M)) * self.cfg.ple_embed_dim));
            try linearPrefillSync(st, ple.key_proj, st.d_ple_embd_f16, st.d_ple_key, M, 0);
            try linearPrefillSync(st, ple.value_proj, st.d_ple_embd_f16, st.d_ple_val, M, 0);
        } else if (ple.key_proj.qtype == cuda.c.ORLM_TYPE_BF16 and ple.value_proj.qtype == cuda.c.ORLM_TYPE_BF16 and (ple.key_proj.n_cols & 511) == 0) {
            try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                st.cuda_ctx,
                st.d_ple_embd,
                @ptrCast(@alignCast(ple.key_proj.ptr)),
                st.d_ple_key,
                ple.key_proj.n_rows,
                @ptrCast(@alignCast(ple.value_proj.ptr)),
                st.d_ple_val,
                ple.value_proj.n_rows,
                null,
                null,
                0,
                null,
                null,
                0,
                M,
                ple.key_proj.n_cols,
            ));
        } else {
            try linearDecode(st, ple.key_proj, null, st.d_ple_embd, st.d_ple_key, M, 0);
            try linearDecode(st, ple.value_proj, null, st.d_ple_embd, st.d_ple_val, M, 0);
        }

        // Grouped GemmaRMSNorm on key & query (d_x_cur)
        try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_ple_key, ple.norm_key, st.d_ple_key, null, M, hc_count, n_embd, eps));
        try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_x_cur, ple.norm_query, st.d_ple_qnorm, null, M, hc_count, n_embd, eps));

        // Gated value -> st.d_hc_mid [M, hc_dim]
        try cuda.check(cuda.c.orlm_ple_gate_value(st.cuda_ctx, st.d_ple_key, st.d_ple_qnorm, st.d_ple_val, st.d_hc_mid, M, hc_count, n_embd));

        // Grouped GemmaRMSNorm on gated_val -> st.d_ple_gv_norm [M, hc_dim]
        try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_hc_mid, ple.norm_conv, st.d_ple_gv_norm, null, M, hc_count, n_embd, eps));

        if (save_pending != 0) {
            try cuda.d2d(st.cuda_ctx, @ptrCast(slot.ple_conv_bak.?), @ptrCast(slot.pleConvPtrSlot(slot_idx)), slot.ple_conv_bytes);
            try cuda.d2d(st.cuda_ctx, @ptrCast(slot.ple_conv_save.?), @ptrCast(st.d_ple_gv_norm), @as(usize, @intCast(M)) * hc_dim * @sizeOf(f32));
        }

        try cuda.check(cuda.c.orlm_ple_dilated_conv1d_silu_add(
            st.cuda_ctx,
            st.d_ple_gv_norm,
            st.d_hc_mid,
            ple.conv1d,
            slot.pleConvPtrSlot(slot_idx),
            st.d_x_cur,
            M,
            @intCast(hc_dim),
            @intCast(self.cfg.ple_conv_kernel_size),
            @intCast(self.cfg.ngram_size),
            if (save_pending != 0) 0 else 1,
        ));
    }

    /// Qwen4 PLE Block (runs at ple_layer_id BEFORE layer's attn_hyper_connection.mix)
    fn runPleLayer(
        self: *Engine,
        st: *GpuStage,
        slot_idx: usize,
        history_tokens: []const i32,
        tokens: []const i32,
        pos_start: usize,
        M: i32,
        is_prefill: bool,
        save_pending: i32,
    ) !void {
        var tp: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
        if (self.prof_enabled) cuda.sync(st.cuda_ctx) catch {};
        if (self.prof_enabled) tp = std.time.microTimestamp();

        try self.pleLookup(st, history_tokens, tokens, pos_start, st.d_ple_embd);
        self.profMark(st, &self.prof_us_ple_cpu, &tp);

        try self.runPleLayerGpu(st, slot_idx, M, is_prefill, save_pending);
        self.profMark(st, &self.prof_us_ple_gpu, &tp);
    }

    /// Run Full Attention (dense OR QSA sparse!) for a trunk layer OR MTP layer!
    fn runFullAttention(
        self: *const Engine,
        st: *GpuStage,
        slot_idx: usize,
        lw: LayerWeights,
        x_in_f32: [*]const f32,
        x_in_f16: *const anyopaque,
        x_in_q8: ?*const anyopaque,
        kv_pool_ptr: [*]u8,
        kv_layer_idx: i32,
        kv_n_layers: i32,
        page_table_dev: [*]const i32,
        qsa_k_comp_ptr: ?*anyopaque,
        M: i32,
        pos_start: usize,
        pos_dev: ?[*]const i32,
        force_sparse: bool,
        is_prefill: bool,
        need_q8: bool,
        save_pending: i32,
        update_qsa_ring: bool,
    ) !void {
        const n_head: i32 = @intCast(self.cfg.head_count);
        const n_kv: i32 = @intCast(self.cfg.head_count_kv);
        const head_dim: i32 = @intCast(self.cfg.key_length);
        const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
        const eps = self.cfg.rms_eps;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const slot = &st.rs_slot;

        // Fused decode Q+K+V(+QSA index_qk) in ONE multi-output GEMV launch (BF16 or FP8)!
        const fused_qkv_bf16 = (!is_prefill and
            lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16 and
            lw.attn_k.qtype == cuda.c.ORLM_TYPE_BF16 and
            lw.attn_v.qtype == cuda.c.ORLM_TYPE_BF16 and
            (!lw.qsa.present or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16) and
            (lw.attn_q.n_cols & 511) == 0);
        const fused_qkv_fp8 = (!is_prefill and
            lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
            lw.attn_k.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
            lw.attn_v.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
            (lw.attn_q.n_cols & 511) == 0);
        if (fused_qkv_bf16) {
            try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                st.cuda_ctx,
                x_in_f32,
                @ptrCast(@alignCast(lw.attn_q.ptr)),
                st.d_q_full,
                lw.attn_q.n_rows,
                @ptrCast(@alignCast(lw.attn_k.ptr)),
                st.d_k,
                lw.attn_k.n_rows,
                @ptrCast(@alignCast(lw.attn_v.ptr)),
                st.d_v,
                lw.attn_v.n_rows,
                if (lw.qsa.present) @ptrCast(@alignCast(lw.qsa.index_qk_proj.ptr)) else null,
                if (lw.qsa.present) st.d_qsa_qk_raw else null,
                if (lw.qsa.present) lw.qsa.index_qk_proj.n_rows else 0,
                M,
                lw.attn_q.n_cols,
            ));
        } else if (fused_qkv_fp8) {
            try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
                st.cuda_ctx,
                x_in_f32,
                @ptrCast(lw.attn_q.ptr),
                lw.attn_q.scales_ptr.?,
                st.d_q_full,
                lw.attn_q.n_rows,
                @ptrCast(lw.attn_k.ptr),
                lw.attn_k.scales_ptr.?,
                st.d_k,
                lw.attn_k.n_rows,
                @ptrCast(lw.attn_v.ptr),
                lw.attn_v.scales_ptr.?,
                st.d_v,
                lw.attn_v.n_rows,
                M,
                lw.attn_q.n_cols,
            ));
        }

        // 1. Optional QSA Indexer prep & compressed-K update
        if (lw.qsa.present) {
            const idx_heads: i32 = @intCast(self.cfg.indexer_n_heads);
            const idx_dim: i32 = @intCast(self.cfg.indexer_head_dim);
            const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
            const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);

            if (is_prefill) {
                try linearPrefillSync(st, lw.qsa.index_qk_proj, x_in_f16, st.d_qsa_qk_raw, M, 0);
            } else if (!fused_qkv_bf16) {
                try linearDecode(st, lw.qsa.index_qk_proj, null, x_in_f32, st.d_qsa_qk_raw, M, 0);
            }

            if (save_pending != 0) {
                try cuda.d2d(st.cuda_ctx, @ptrCast(slot.qsaRingBakPtr(lw.qsa.qsa_idx)), @ptrCast(slot.qsaRingPtrSlot(slot_idx, lw.qsa.qsa_idx)), slot.qsa_ring_layer_bytes);
                try cuda.check(cuda.c.orlm_qsa_extract_k_raw(
                    st.cuda_ctx,
                    st.d_qsa_qk_raw,
                    slot.qsaKRawSavePtr(lw.qsa.qsa_idx, self.cfg.indexer_head_dim),
                    M,
                    idx_heads,
                    idx_dim,
                ));
            }

            try cuda.check(cuda.c.orlm_qsa_index_prep_compress(
                st.cuda_ctx,
                st.d_qsa_qk_raw,
                lw.qsa.q_layernorm,
                lw.qsa.k_layernorm,
                st.d_qsa_q_f16,
                slot.qsaRingPtrSlot(slot_idx, lw.qsa.qsa_idx),
                qsa_k_comp_ptr.?,
                M,
                @intCast(pos_start),
                pos_dev,
                idx_heads,
                idx_dim,
                n_rot,
                self.cfg.rope_freq_base,
                eps,
                comp_ratio,
                if (save_pending != 0 or !update_qsa_ring) 0 else 1,
            ));

            const do_sparse = if (pos_dev != null)
                force_sparse
            else
                (@divTrunc(@as(i32, @intCast(pos_start)) + M, comp_ratio) > block_topk);
            if (do_sparse) {
                try cuda.check(cuda.c.orlm_qsa_select_topk(
                    st.cuda_ctx,
                    st.d_qsa_q_f16,
                    qsa_k_comp_ptr.?,
                    st.d_qsa_top_blocks,
                    @ptrCast(@alignCast(st.d_gdn_ws)),
                    M,
                    @intCast(pos_start),
                    pos_dev,
                    idx_heads,
                    idx_dim,
                    comp_ratio,
                    block_topk,
                ));
            }
        }

        // 2. Q, K, V projections + QK-Norm + RoPE + FP8 Paged KV write + Attention + O proj
        if (is_prefill) {
            try prefetchDequant(st, lw.attn_q, 0);
            try prefetchDequant(st, lw.attn_k, 1);
            try gemmPrefetched(st, lw.attn_q, 0, x_in_f16, st.d_q_full, M, 0);
            try prefetchDequant(st, lw.attn_v, 0);
            try gemmPrefetched(st, lw.attn_k, 1, x_in_f16, st.d_k, M, 0);
            try prefetchDequant(st, lw.attn_output, 1);
            try gemmPrefetched(st, lw.attn_v, 0, x_in_f16, st.d_v, M, 0);

            try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                st.cuda_ctx,
                st.d_q_full,
                st.d_k,
                st.d_v,
                lw.attn_q_norm,
                lw.attn_k_norm,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                M,
                @intCast(pos_start),
                null,
                n_head,
                n_kv,
                head_dim,
                n_rot,
                self.cfg.rope_freq_base,
                eps,
            ));

            if (lw.qsa.present) {
                const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                try cuda.check(cuda.c.orlm_fp8_paged_attn_prefill_sparse(
                    st.cuda_ctx,
                    st.d_q_rot,
                    st.d_gate,
                    kv_pool_ptr,
                    kv_layer_idx,
                    kv_n_layers,
                    page_table_dev,
                    st.d_qsa_top_blocks,
                    st.d_attn_out,
                    st.d_attn_out_f16,
                    st.d_gdn_ws,
                    st.d_gdn_ws_bytes,
                    M,
                    @intCast(pos_start),
                    n_head,
                    n_kv,
                    head_dim,
                    attn_scale,
                    block_topk,
                    @intCast(self.cfg.indexer_compress_ratio),
                ));
            } else {
                try cuda.check(cuda.c.orlm_fp8_paged_attn_prefill(
                    st.cuda_ctx,
                    st.d_q_rot,
                    st.d_gate,
                    kv_pool_ptr,
                    kv_layer_idx,
                    kv_n_layers,
                    page_table_dev,
                    st.d_attn_out,
                    st.d_attn_out_f16,
                    st.d_gdn_ws,
                    st.d_gdn_ws_bytes,
                    M,
                    @intCast(pos_start),
                    n_head,
                    n_kv,
                    head_dim,
                    attn_scale,
                ));
            }

            try gemmPrefetched(st, lw.attn_output, 1, st.d_attn_out_f16, st.d_delta, M, 0);
        } else {
            if (!fused_qkv_bf16 and !fused_qkv_fp8) {
                try linearDecode(st, lw.attn_q, x_in_q8, x_in_f32, st.d_q_full, M, 0);
                try linearDecode(st, lw.attn_k, x_in_q8, x_in_f32, st.d_k, M, 0);
                try linearDecode(st, lw.attn_v, x_in_q8, x_in_f32, st.d_v, M, 0);
            }

            try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                st.cuda_ctx,
                st.d_q_full,
                st.d_k,
                st.d_v,
                lw.attn_q_norm,
                lw.attn_k_norm,
                st.d_q_rot,
                st.d_gate,
                kv_pool_ptr,
                kv_layer_idx,
                kv_n_layers,
                page_table_dev,
                M,
                @intCast(pos_start),
                pos_dev,
                n_head,
                n_kv,
                head_dim,
                n_rot,
                self.cfg.rope_freq_base,
                eps,
            ));

            if (lw.qsa.present) {
                const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
                const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                const do_sparse_i: c_int = @intFromBool(if (pos_dev != null)
                    force_sparse
                else
                    (@divTrunc(@as(i32, @intCast(pos_start)) + M, comp_ratio) > block_topk));
                try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_sparse(
                    st.cuda_ctx,
                    st.d_q_rot,
                    st.d_gate,
                    kv_pool_ptr,
                    kv_layer_idx,
                    kv_n_layers,
                    page_table_dev,
                    st.d_qsa_top_blocks,
                    st.d_attn_out,
                    st.d_attn_scratch,
                    M,
                    @intCast(pos_start),
                    pos_dev,
                    n_head,
                    n_kv,
                    head_dim,
                    attn_scale,
                    block_topk,
                    comp_ratio,
                    do_sparse_i,
                ));
            } else {
                try cuda.check(cuda.c.orlm_fp8_paged_attn_decode(
                    st.cuda_ctx,
                    st.d_q_rot,
                    st.d_gate,
                    kv_pool_ptr,
                    kv_layer_idx,
                    kv_n_layers,
                    page_table_dev,
                    st.d_attn_out,
                    if (need_q8) st.d_x_q8_1 else null,
                    st.d_attn_scratch,
                    M,
                    @intCast(pos_start),
                    pos_dev,
                    n_head,
                    n_kv,
                    head_dim,
                    attn_scale,
                ));
            }

            try linearDecode(st, lw.attn_output, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, M, 0);
        }
    }

    /// Run Qwen4 MoE (256-expert FP8 Block-128 Top-8 + Gated Shared Expert BF16) -> st.d_delta [M, n_embd]!
    fn runMoeBlock(
        self: *Engine,
        st: *GpuStage,
        moe: MoeWeights,
        x_f32: [*]const f32,
        x_f16: *const anyopaque,
        M: i32,
        is_prefill: bool,
    ) !void {
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const n_exp: i32 = @intCast(self.cfg.num_experts);
        const top_k: i32 = @intCast(self.cfg.num_experts_per_tok);
        const n_inter: i32 = @intCast(self.cfg.moe_intermediate_size);
        const n_shared: i32 = @intCast(self.cfg.shared_expert_intermediate_size);

        var tp: i64 = 0;
        if (self.prof_enabled) { cuda.sync(st.cuda_ctx) catch {}; tp = std.time.microTimestamp(); }

        // 1. Router logits (+ fused shared_expert_gate during decode!) -> Softmax Top-8
        const fused_router_sg = (!is_prefill and
            moe.router_gate.qtype == cuda.c.ORLM_TYPE_BF16 and
            moe.shared_expert_gate.qtype == cuda.c.ORLM_TYPE_BF16 and
            (n_embd & 7) == 0);
        if (is_prefill) {
            try linearPrefillSync(st, moe.router_gate, x_f16, st.d_moe_logits, M, 0);
        } else if (fused_router_sg) {
            try cuda.check(cuda.c.orlm_moe_router_and_shared_gate(
                st.cuda_ctx,
                @ptrCast(@alignCast(moe.router_gate.ptr)),
                @ptrCast(@alignCast(moe.shared_expert_gate.ptr)),
                x_f32,
                st.d_moe_logits,
                st.d_shared_gate_logit,
                M,
                n_exp,
                n_embd,
            ));
        } else {
            try linearDecode(st, moe.router_gate, null, x_f32, st.d_moe_logits, M, 0);
        }
        try cuda.check(cuda.c.orlm_moe_router_topk(st.cuda_ctx, st.d_moe_logits, st.d_moe_topk_ids, st.d_moe_topk_w, M, n_exp, top_k));
        self.profMark(st, &self.prof_us_moe_router, &tp);

        // 2. Routed FP8 Block-128 Experts -> st.d_delta
        if (is_prefill) {
            try cuda.check(cuda.c.orlm_moe_fp8_b128_prefill(
                st.cuda_ctx,
                x_f32,
                moe.w_gate_all,
                moe.s_gate_all,
                moe.w_up_all,
                moe.s_up_all,
                moe.w_down_all,
                moe.s_down_all,
                st.d_moe_topk_ids,
                st.d_moe_topk_w,
                st.d_delta,
                st.d_gdn_ws,
                st.d_gdn_ws_bytes,
                M,
                n_exp,
                top_k,
                n_inter,
                n_embd,
            ));
        } else {
            try cuda.check(cuda.c.orlm_moe_fp8_b128_decode(
                st.cuda_ctx,
                x_f32,
                moe.w_gate_all,
                moe.s_gate_all,
                moe.w_up_all,
                moe.s_up_all,
                moe.w_down_all,
                moe.s_down_all,
                st.d_moe_topk_ids,
                st.d_moe_topk_w,
                st.d_delta,
                st.d_moe_inter,
                st.d_moe_down,
                st.d_moe_meta,
                M,
                top_k,
                n_inter,
                n_embd,
            ));
        }
        self.profMark(st, &self.prof_us_moe_fp8, &tp);

        // 3. Shared Expert (BF16) * sigmoid(x @ shared_expert_gate^T) added into st.d_delta!
        if (is_prefill) {
            try linearPrefillSync(st, moe.shared_gate, x_f16, st.d_ffn_gate, M, 0);
            try linearPrefillSync(st, moe.shared_up, x_f16, st.d_ffn_up, M, 0);
            try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, null, st.d_x_f16, null, M, n_shared));
            try linearPrefillSync(st, moe.shared_down, st.d_x_f16, st.d_shared_out, M, 0);
            try linearPrefillSync(st, moe.shared_expert_gate, x_f16, st.d_shared_gate_logit, M, 0);
            try cuda.check(cuda.c.orlm_shared_expert_add(st.cuda_ctx, st.d_shared_out, st.d_shared_gate_logit, st.d_delta, M, n_embd));
        } else {
            if (moe.shared_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and moe.shared_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
                try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                    st.cuda_ctx,
                    @ptrCast(moe.shared_gate.ptr),
                    moe.shared_gate.scales_ptr.?,
                    @ptrCast(moe.shared_up.ptr),
                    moe.shared_up.scales_ptr.?,
                    x_f32,
                    st.d_ffn_gate,
                    M,
                    n_shared,
                    n_embd,
                ));
            } else {
                try cuda.check(cuda.c.orlm_bf16_gate_up_swiglu(
                    st.cuda_ctx,
                    @ptrCast(@alignCast(moe.shared_gate.ptr)),
                    @ptrCast(@alignCast(moe.shared_up.ptr)),
                    x_f32,
                    st.d_ffn_gate,
                    M,
                    n_shared,
                    n_embd,
                ));
            }
            if (!fused_router_sg) {
                try linearDecode(st, moe.shared_expert_gate, null, x_f32, st.d_shared_gate_logit, M, 0);
            }
            if (moe.shared_down.qtype == cuda.c.ORLM_TYPE_FP8_B128 and (n_shared & 511) == 0) {
                try cuda.check(cuda.c.orlm_fp8_b128_gemv_gated_add(
                    st.cuda_ctx,
                    @ptrCast(moe.shared_down.ptr),
                    moe.shared_down.scales_ptr.?,
                    st.d_ffn_gate,
                    st.d_shared_gate_logit,
                    st.d_delta,
                    M,
                    n_embd,
                    n_shared,
                ));
            } else if (moe.shared_down.qtype == cuda.c.ORLM_TYPE_BF16 and (n_shared & 511) == 0) {
                try cuda.check(cuda.c.orlm_bf16_gemv_gated_add(
                    st.cuda_ctx,
                    @ptrCast(@alignCast(moe.shared_down.ptr)),
                    st.d_ffn_gate,
                    st.d_shared_gate_logit,
                    st.d_delta,
                    M,
                    n_embd,
                    n_shared,
                ));
            } else {
                try linearDecode(st, moe.shared_down, null, st.d_ffn_gate, st.d_shared_out, M, 0);
                try cuda.check(cuda.c.orlm_shared_expert_add(st.cuda_ctx, st.d_shared_out, st.d_shared_gate_logit, st.d_delta, M, n_embd));
            }
        }
        self.profMark(st, &self.prof_us_moe_shared, &tp);
    }

    fn enqueueTrunkStage(
        self: *Engine,
        st: *GpuStage,
        s_idx: usize,
        ctx_opt: ?*salt_cache.SaltContext,
        slot_idx: usize,
        tokens: []const i32,
        pos_start: usize,
        pos_dev: ?[*]const i32,
        n_replay_dev: ?[*]const i32,
        force_sparse: bool,
        ple_preloaded: bool,
        compute_logits_rows: usize,
        save_mtp_h: bool,
        gdn_n_replay: i32,
        gdn_save_pending: i32,
        gdn_pend_phase: usize,
    ) !void {
        const M: i32 = @intCast(tokens.len);
        const is_prefill = (tokens.len > MAX_VERIFY_M);
        const need_q8 = !is_prefill and !self.is_fp8_model;
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const hc_dim: usize = self.cfg.hcDim();
        const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
        const h_k: i32 = @intCast(self.cfg.ssm_group_count);
        const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
        const d_state: i32 = @intCast(self.cfg.ssm_state_size);
        const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
        const eps = self.cfg.rms_eps;
        const gate_sigmoid: c_int = if (self.cfg.gdn_gate_sigmoid) 1 else 0;
        const slot = &st.rs_slot;
        const n_attn_layers: i32 = @intCast(st.main_kv.n_layers);
        var h_norm_ready: bool = false;

        if (s_idx == 0 and self.cfg.is_qwen4) {
            try cuda.check(cuda.c.orlm_hc_widen(st.cuda_ctx, st.d_hc_sub, st.d_x_cur, M, @intCast(self.cfg.hc_count), n_embd));
        }

        for (st.layer_start..st.layer_end) |il| {
            const lw = self.layers[il];

            // Qwen4 PLE runs right before ple_layer_id's attention HC mix!
            if (self.cfg.is_qwen4 and self.ple.present and @as(i32, @intCast(il)) == self.cfg.ple_layer_id) {
                if (ple_preloaded) {
                    try self.runPleLayerGpu(st, slot_idx, M, is_prefill, gdn_save_pending);
                } else {
                    try self.runPleLayer(st, slot_idx, ctx_opt.?.tokens.items, tokens, pos_start, M, is_prefill, gdn_save_pending);
                }
                h_norm_ready = false;
            }

            // Pre-Attention Norm / HC Mix
            var tp_l: i64 = 0;
            if (self.prof_enabled) { cuda.sync(st.cuda_ctx) catch {}; tp_l = std.time.microTimestamp(); }
            var sub_f32: [*]const f32 = st.d_x_norm;
            var sub_f16: *const anyopaque = st.d_x_f16;
            if (self.cfg.is_qwen4) {
                try self.hcMix(st, lw.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, h_norm_ready);
                h_norm_ready = false;
                sub_f32 = st.d_hc_sub;
                sub_f16 = st.d_hc_sub_f16;
                self.profMark(st, &self.prof_us_hc, &tp_l);
            } else {
                try cuda.check(cuda.c.orlm_rmsnorm(
                    st.cuda_ctx,
                    st.d_x_cur,
                    lw.attn_norm,
                    st.d_x_norm,
                    if (is_prefill) st.d_x_f16 else null,
                    if (need_q8) st.d_x_q8_1 else null,
                    M,
                    n_embd,
                    eps,
                ));
            }

            // Attention or Gated DeltaNet sub-block -> st.d_delta [M, n_embd]
            if (lw.is_recurrent) {
                if (is_prefill) {
                    try prefetchDequant(st, lw.attn_qkv, 0);
                    try prefetchDequant(st, lw.attn_gate, 1);
                    try gemmPrefetched(st, lw.attn_qkv, 0, sub_f16, st.d_q_full, M, 0);
                    try prefetchDequant(st, lw.ssm_alpha, 0);
                    try gemmPrefetched(st, lw.attn_gate, 1, sub_f16, st.d_gate, M, 0);
                    try prefetchDequant(st, lw.ssm_beta, 1);
                    try gemmPrefetched(st, lw.ssm_alpha, 0, sub_f16, st.d_k, M, 0);
                    try prefetchDequant(st, lw.ssm_out, 0);
                    try gemmPrefetched(st, lw.ssm_beta, 1, sub_f16, st.d_v, M, 0);

                    try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
                        st.cuda_ctx,
                        st.d_q_full,
                        lw.ssm_conv1d,
                        slot.convPtrSlot(slot_idx, lw.recr_idx),
                        st.d_q_rot,
                        M,
                        conv_dim,
                        @intCast(self.cfg.ssm_conv_kernel),
                        1,
                    ));

                    try cuda.check(cuda.c.orlm_gdn_prefill_chunked(
                        st.cuda_ctx,
                        st.d_q_rot,
                        st.d_gate,
                        st.d_k,
                        st.d_v,
                        lw.ssm_dt_bias,
                        lw.ssm_a,
                        lw.ssm_norm,
                        slot.ssmPtrSlot(slot_idx, lw.recr_idx),
                        st.d_attn_out,
                        st.d_attn_out_f16,
                        st.d_gdn_ws,
                        st.d_gdn_ws_bytes,
                        M,
                        h_k,
                        h_v,
                        d_state,
                        eps,
                        self.gdn_head_grouped,
                        gate_sigmoid,
                    ));

                    try gemmPrefetched(st, lw.ssm_out, 0, st.d_attn_out_f16, st.d_delta, M, 0);
                } else {
                    const xq = if (need_q8) st.d_x_q8_1 else null;
                    if (lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.attn_gate.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16 and
                        (lw.attn_qkv.n_cols & 511) == 0)
                    {
                        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(@alignCast(lw.attn_qkv.ptr)),
                            st.d_q_full,
                            lw.attn_qkv.n_rows,
                            @ptrCast(@alignCast(lw.attn_gate.ptr)),
                            st.d_gate,
                            lw.attn_gate.n_rows,
                            @ptrCast(@alignCast(lw.ssm_alpha.ptr)),
                            st.d_k,
                            lw.ssm_alpha.n_rows,
                            @ptrCast(@alignCast(lw.ssm_beta.ptr)),
                            st.d_v,
                            lw.ssm_beta.n_rows,
                            M,
                            lw.attn_qkv.n_cols,
                        ));
                    } else if (lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                        lw.attn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                        lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16 and
                        (lw.attn_qkv.n_cols & 511) == 0)
                    {
                        try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(lw.attn_qkv.ptr),
                            lw.attn_qkv.scales_ptr.?,
                            st.d_q_full,
                            lw.attn_qkv.n_rows,
                            @ptrCast(lw.attn_gate.ptr),
                            lw.attn_gate.scales_ptr.?,
                            st.d_gate,
                            lw.attn_gate.n_rows,
                            null,
                            null,
                            null,
                            0,
                            M,
                            lw.attn_qkv.n_cols,
                        ));
                        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(@alignCast(lw.ssm_alpha.ptr)),
                            st.d_k,
                            lw.ssm_alpha.n_rows,
                            @ptrCast(@alignCast(lw.ssm_beta.ptr)),
                            st.d_v,
                            lw.ssm_beta.n_rows,
                            null,
                            null,
                            0,
                            null,
                            null,
                            0,
                            M,
                            lw.ssm_alpha.n_cols,
                        ));
                    } else {
                        try linearDecode(st, lw.attn_qkv, xq, sub_f32, st.d_q_full, M, 0);
                        try linearDecode(st, lw.attn_gate, xq, sub_f32, st.d_gate, M, 0);
                        try linearDecode(st, lw.ssm_alpha, xq, sub_f32, st.d_k, M, 0);
                        try linearDecode(st, lw.ssm_beta, xq, sub_f32, st.d_v, M, 0);
                    }
                    self.profMark(st, &self.prof_us_gdn_proj, &tp_l);

                    if (gdn_save_pending != 0) {
                        try cuda.d2d(st.cuda_ctx, @ptrCast(slot.convBakPtr(lw.recr_idx)), @ptrCast(slot.convPtrSlot(slot_idx, lw.recr_idx)), slot.conv_layer_bytes);
                        const qkv_save_ptr = st.d_tmp_qkv_save + lw.recr_idx * MAX_VERIFY_M * @as(usize, @intCast(conv_dim));
                        try cuda.d2d(st.cuda_ctx, @ptrCast(qkv_save_ptr), @ptrCast(st.d_q_full), @as(usize, @intCast(M)) * @as(usize, @intCast(conv_dim)) * @sizeOf(f32));
                    }

                    try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
                        st.cuda_ctx,
                        st.d_q_full,
                        lw.ssm_conv1d,
                        slot.convPtrSlot(slot_idx, lw.recr_idx),
                        st.d_q_rot,
                        M,
                        conv_dim,
                        @intCast(self.cfg.ssm_conv_kernel),
                        if (gdn_save_pending != 0) 0 else 1,
                    ));

                    var rep = slot.replayArgsPingPong(
                        lw.recr_idx,
                        if (n_replay_dev != null) 0 else gdn_n_replay,
                        gdn_save_pending,
                        gdn_pend_phase,
                    );
                    rep.n_replay_dev = n_replay_dev;
                    const rep_ptr: ?*const cuda.GdnReplay = if (n_replay_dev != null or gdn_n_replay > 0 or gdn_save_pending != 0) &rep else null;
                    try cuda.check(cuda.c.orlm_gdn_decode_fused(
                        st.cuda_ctx,
                        st.d_q_rot,
                        st.d_gate,
                        st.d_k,
                        st.d_v,
                        lw.ssm_dt_bias,
                        lw.ssm_a,
                        lw.ssm_norm,
                        slot.ssmPtrSlot(slot_idx, lw.recr_idx),
                        st.d_attn_out,
                        if (need_q8) st.d_x_q8_1 else null,
                        M,
                        h_k,
                        h_v,
                        d_state,
                        eps,
                        self.gdn_head_grouped,
                        gate_sigmoid,
                        rep_ptr,
                    ));
                    self.profMark(st, &self.prof_us_gdn_core, &tp_l);

                    try linearDecode(st, lw.ssm_out, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, M, 0);
                    self.profMark(st, &self.prof_us_gdn_proj, &tp_l);
                }
            } else {
                const qsa_k_ptr: ?*anyopaque = if (lw.qsa.present) st.qsa_k_comp.?.layerPtrSlot(slot_idx, lw.qsa.qsa_idx) else null;
                try self.runFullAttention(
                    st,
                    slot_idx,
                    lw,
                    sub_f32,
                    sub_f16,
                    if (need_q8) st.d_x_q8_1 else null,
                    st.main_kv.dev_ptr,
                    @intCast(lw.attn_idx),
                    n_attn_layers,
                    st.d_page_table + slot_idx * MAX_PAGES_PER_CTX,
                    qsa_k_ptr,
                    M,
                    if (pos_dev != null) 0 else pos_start,
                    pos_dev,
                    force_sparse,
                    is_prefill,
                    need_q8,
                    gdn_save_pending,
                    true,
                );
                self.profMark(st, &self.prof_us_attn_core, &tp_l);
            }

            // Residual Combine + Post-Attention Norm / MLP HC Mix
            if (self.cfg.is_qwen4) {
                try self.hcCombine(st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, if (!is_prefill) lw.mlp_hc.hc_norm else null, if (!is_prefill) st.d_x_norm else null, M, is_prefill);
                try self.hcMix(st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, if (is_prefill) st.d_hc_sub_f16 else null, M, is_prefill, !is_prefill);
                self.profMark(st, &self.prof_us_hc, &tp_l);
                try self.runMoeBlock(st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, M, is_prefill);
                if (self.prof_enabled) tp_l = std.time.microTimestamp();
                const fuse_next_attn_norm = (!is_prefill and (il + 1 < st.layer_end) and !(self.ple.present and @as(i32, @intCast(il + 1)) == self.cfg.ple_layer_id));
                try self.hcCombine(
                    st,
                    lw.mlp_hc,
                    st.d_x_cur,
                    st.d_delta,
                    st.d_x_norm,
                    if (fuse_next_attn_norm) self.layers[il + 1].attn_hc.hc_norm else null,
                    if (fuse_next_attn_norm) st.d_x_norm else null,
                    M,
                    is_prefill,
                );
                h_norm_ready = fuse_next_attn_norm;
                self.profMark(st, &self.prof_us_hc, &tp_l);
            } else {
                try cuda.check(cuda.c.orlm_add_rmsnorm(
                    st.cuda_ctx,
                    st.d_x_cur,
                    st.d_delta,
                    lw.post_attn_norm,
                    st.d_x_norm,
                    if (is_prefill) st.d_x_f16 else null,
                    if (need_q8) st.d_x_q8_1 else null,
                    M,
                    n_embd,
                    eps,
                ));

                if (is_prefill) {
                    try prefetchDequant(st, lw.ffn_gate, 0);
                    try prefetchDequant(st, lw.ffn_up, 1);
                    try gemmPrefetched(st, lw.ffn_gate, 0, st.d_x_f16, st.d_ffn_gate, M, 0);
                    try prefetchDequant(st, lw.ffn_down, 0);
                    try gemmPrefetched(st, lw.ffn_up, 1, st.d_x_f16, st.d_ffn_up, M, 0);
                    try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, null, st.d_x_f16, null, M, n_ff));
                    try gemmPrefetched(st, lw.ffn_down, 0, st.d_x_f16, st.d_x_cur, M, 1);
                } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
                    try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                        st.cuda_ctx,
                        @ptrCast(lw.ffn_gate.ptr),
                        lw.ffn_gate.scales_ptr.?,
                        @ptrCast(lw.ffn_up.ptr),
                        lw.ffn_up.scales_ptr.?,
                        st.d_x_norm,
                        st.d_ffn_gate,
                        M,
                        n_ff,
                        n_embd,
                    ));
                    try linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, st.d_x_cur, M, 1);
                } else {
                    const fused_rc = cuda.c.orlm_qgemv_gate_up_swiglu(
                        st.cuda_ctx,
                        lw.ffn_gate.ptr,
                        lw.ffn_gate.qtype,
                        lw.ffn_up.ptr,
                        lw.ffn_up.qtype,
                        st.d_x_q8_1,
                        st.d_x_norm,
                        st.d_ffn_gate,
                        st.d_ffn_q8_1,
                        M,
                        n_ff,
                        n_embd,
                    );
                    if (fused_rc == 1) {
                        try linearDecode(st, lw.ffn_gate, st.d_x_q8_1, st.d_x_norm, st.d_ffn_gate, M, 0);
                        try linearDecode(st, lw.ffn_up, st.d_x_q8_1, st.d_x_norm, st.d_ffn_up, M, 0);
                        try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, st.d_ffn_q8_1, M, n_ff));
                    } else {
                        try cuda.check(fused_rc);
                    }
                    try linearDecode(st, lw.ffn_down, st.d_ffn_q8_1, st.d_ffn_gate, st.d_x_cur, M, 1);
                }
            }
        }

        // Terminal output on last stage!
        if (st.is_last) {
            if (self.cfg.is_qwen4) {
                // Pre-mixer HC hidden states [M, 8192] feed MTP!
                if (save_mtp_h) {
                    try cuda.d2d(st.cuda_ctx, @ptrCast(st.d_h_nextn_batch), @ptrCast(st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
                }
                if (compute_logits_rows > 0) {
                    var tp_lm: i64 = 0;
                    if (self.prof_enabled) { cuda.sync(st.cuda_ctx) catch {}; tp_lm = std.time.microTimestamp(); }
                    const row_start = tokens.len - compute_logits_rows;
                    const lm_m: i32 = @intCast(compute_logits_rows);
                    const src_hc = st.d_x_cur + row_start * hc_dim;
                    // Terminal hyper_connection_mixer -> [lm_m, 2048] directly into lm_head (NO extra norm!)
                    try self.hcMix(st, self.trunk_hc_mixer, src_hc, st.d_x_norm, st.d_hc_sub, null, lm_m, false, false);
                    self.profMark(st, &self.prof_us_hc, &tp_lm);
                    try linearDecode(st, self.output_lm_head, null, st.d_hc_sub, st.d_logits, lm_m, 0);
                    self.profMark(st, &self.prof_us_lm_head, &tp_lm);
                }
            } else {
                const out_norm_dst = if (save_mtp_h) st.d_h_nextn_batch else st.d_x_norm;
                try cuda.check(cuda.c.orlm_rmsnorm(
                    st.cuda_ctx,
                    st.d_x_cur,
                    self.output_norm.?,
                    out_norm_dst,
                    null,
                    null,
                    M,
                    n_embd,
                    eps,
                ));
                if (compute_logits_rows > 0) {
                    const row_start = tokens.len - compute_logits_rows;
                    const src_h = out_norm_dst + row_start * @as(usize, @intCast(n_embd));
                    const lm_m: i32 = @intCast(compute_logits_rows);
                    if (self.output_lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and self.output_lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                        try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, src_h, st.d_x_q8_1, lm_m, n_embd));
                    }
                    try linearDecode(st, self.output_lm_head, st.d_x_q8_1, src_h, st.d_logits, lm_m, 0);
                }
            }
        }
    }

    pub fn forwardTrunk(
        self: *Engine,
        ctx: *salt_cache.SaltContext,
        tokens: []const i32,
        pos_start: usize,
        compute_logits_rows: usize,
        save_mtp_h: bool,
        gdn_n_replay: i32,
        gdn_save_pending: i32,
        gdn_pend_phase: usize,
    ) !void {
        const is_prefill = (tokens.len > MAX_VERIFY_M);
        const hc_dim: usize = self.cfg.hcDim();

        // Stage 0 input embedding (host lookup + H2D runs outside CUDA Graph!)
        {
            const st0 = &self.stages[0];
            cuda.bindThread(st0.cuda_ctx);
            var tp: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
            if (self.cfg.is_qwen4) {
                try self.embedLookup(st0, tokens, st0.d_hc_sub, false);
            } else {
                try self.embedLookup(st0, tokens, st0.d_x_cur, false);
            }
            self.profMark(st0, &self.prof_us_embed, &tp);
        }

        const slot_idx = ctx.rs_slot_idx orelse 0;
        const can_graph = !is_prefill and
            slot_idx == 0 and
            self.use_cuda_graph and
            !self.prof_enabled and
            (pos_start + tokens.len <= MAX_GRAPH_POS) and
            (compute_logits_rows == tokens.len) and
            ((gdn_save_pending != 0 and save_mtp_h) or (gdn_save_pending == 0 and tokens.len == 1 and save_mtp_h == self.use_mtp));

        const is_sparse = self.cfg.hasQsa() and
            ((pos_start + tokens.len) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);

        for (self.stages, 0..) |*st, s_idx| {
            cuda.bindThread(st.cuda_ctx);

            if (can_graph) {
                if (self.cfg.is_qwen4 and st.has_ple) {
                    try self.pleLookup(st, ctx.tokens.items, tokens, pos_start, st.d_ple_embd);
                }
                st.h_step_params[0] = @intCast(pos_start);
                st.h_step_params[1] = gdn_n_replay;
                try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params), @ptrCast(st.h_step_params), 2 * @sizeOf(i32));

                const gslot = &st.trunk_graphs[tokens.len][gdn_pend_phase & 1][@intFromBool(is_sparse)][@intCast(gdn_save_pending & 1)];
                if (gslot.* == null) {
                    const g = try cuda.graphBegin(st.cuda_ctx);
                    var ended = false;
                    errdefer {
                        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                        cuda.graphDestroy(g);
                    }
                    try self.enqueueTrunkStage(
                        st,
                        s_idx,
                        ctx,
                        0,
                        tokens,
                        0,
                        st.d_step_params,
                        st.d_step_params + 1,
                        is_sparse,
                        true,
                        compute_logits_rows,
                        save_mtp_h,
                        0,
                        gdn_save_pending,
                        gdn_pend_phase,
                    );
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    gslot.* = g;
                }
                try cuda.graphLaunch(st.cuda_ctx, gslot.*.?);
            } else {
                try self.enqueueTrunkStage(
                    st,
                    s_idx,
                    ctx,
                    slot_idx,
                    tokens,
                    pos_start,
                    null,
                    null,
                    false,
                    false,
                    compute_logits_rows,
                    save_mtp_h,
                    gdn_n_replay,
                    gdn_save_pending,
                    gdn_pend_phase,
                );
            }

            // Pipeline handoff to next GPU stage (kept outside single-GPU CUDA graphs!)
            if (s_idx + 1 < self.stages.len) {
                const nxt = &self.stages[s_idx + 1];
                var tp_p: i64 = 0;
                if (self.prof_enabled) { cuda.sync(st.cuda_ctx) catch {}; tp_p = std.time.microTimestamp(); }
                try cuda.p2pCopy(nxt.cuda_ctx, @ptrCast(nxt.d_x_cur), st.cuda_ctx, @ptrCast(st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
                self.profMark(nxt, &self.prof_us_p2p, &tp_p);
            }
        }
    }

    /// Run MTP layer on last stage (supports BOTH Qwen3.8 dense MTP & Qwen4 HC+QSA+MoE MTP!)
    /// When `dev_tok_ids != null`, reads `tokens.len` token IDs directly from GPU memory via `mtp_token_embd` (ZERO CPU sync!).
    /// When `dev_argmax_dst != null` and `compute_last_logits`, runs fused INT4-G32 lm_head+argmax (or FP8 lm_head + argmax) directly into `dev_argmax_dst`!
    fn forwardMtp(
        self: *Engine,
        tokens: []const i32,
        dev_tok_ids: ?[*]const i32,
        h_in_dev: [*]const f32,
        pos_start: usize,
        pos_dev: ?[*]const i32,
        force_sparse: bool,
        h_out_dst: ?[*]f32, // if non-null: writes last row [hc_dim] if h_out_last_only else all [M, hc_dim]
        h_out_last_only: bool,
        compute_last_logits: bool,
        dev_argmax_dst: ?[*]i32,
        update_qsa_ring: bool,
    ) !void {
        const last_st = &self.stages[self.stages.len - 1];
        cuda.bindThread(last_st.cuda_ctx);

        const M: i32 = @intCast(tokens.len);
        const is_prefill = (tokens.len > MAX_VERIFY_M);
        const need_q8 = !is_prefill and !self.is_fp8_model;
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const hc_dim: usize = self.cfg.hcDim();
        const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
        const eps = self.cfg.rms_eps;
        const lw = self.mtp.layer;
        const mkv = &last_st.mtp_kv.?;

        if (dev_tok_ids) |dtok| {
            const te = self.mtp_token_embd.?;
            try cuda.check(cuda.c.orlm_embed_lookup(
                last_st.cuda_ctx,
                te.ptr,
                te.qtype,
                dtok,
                last_st.d_mtp_embd,
                M,
                n_embd,
            ));
        } else {
            try self.embedLookup(last_st, tokens, last_st.d_mtp_embd, true);
        }

        if (self.mtp.is_qwen4) {
            const hc_count: i32 = @intCast(self.cfg.hc_count);
            // 1. e_proj = fc_embedding(pre_fc_norm_embedding(embd)) -> [M, 2048]
            try cuda.check(cuda.c.orlm_rmsnorm(
                last_st.cuda_ctx,
                last_st.d_mtp_embd,
                self.mtp.enorm,
                last_st.d_hc_sub,
                if (is_prefill) last_st.d_hc_sub_f16 else null,
                null,
                M,
                n_embd,
                eps,
            ));
            if (is_prefill) {
                try linearPrefillSync(last_st, self.mtp.fc_embedding, last_st.d_hc_sub_f16, last_st.d_mtp_e_proj, M, 0);
            } else {
                try linearDecode(last_st, self.mtp.fc_embedding, null, last_st.d_hc_sub, last_st.d_mtp_e_proj, M, 0);
            }

            // 2. h_norm = FULL 8192 GemmaRMSNorm(h_in) -> view [M * 4, 2048] -> fc_hidden -> [M, 8192]
            try cuda.check(cuda.c.orlm_rmsnorm(
                last_st.cuda_ctx,
                h_in_dev,
                self.mtp.hnorm,
                last_st.d_x_norm,
                if (is_prefill) last_st.d_x_f16 else null,
                null,
                M,
                @intCast(hc_dim),
                eps,
            ));
            if (is_prefill) {
                try linearPrefillSync(last_st, self.mtp.fc_hidden, last_st.d_x_f16, last_st.d_mtp_h_proj, M * hc_count, 0);
            } else {
                try linearDecode(last_st, self.mtp.fc_hidden, null, last_st.d_x_norm, last_st.d_mtp_h_proj, M * hc_count, 0);
            }

            // 3. d_x_cur[m, b, d] = h_proj[m, b, d] + e_proj[m, d]
            try cuda.check(cuda.c.orlm_qwen4_mtp_add_embd(
                last_st.cuda_ctx,
                last_st.d_mtp_h_proj,
                last_st.d_mtp_e_proj,
                last_st.d_x_cur,
                M,
                hc_count,
                n_embd,
            ));

            // 4. Qwen4 MTP decoder layer (HC + QSA Full Attention + HC + 256-expert MoE + Shared Expert)
            try self.hcMix(last_st, lw.attn_hc, last_st.d_x_cur, last_st.d_x_norm, last_st.d_hc_sub, if (is_prefill) last_st.d_hc_sub_f16 else null, M, is_prefill, false);
            const mqsa_ptr: ?*anyopaque = if (lw.qsa.present) last_st.mtp_qsa_k_comp.?.layerPtr(0) else null;
            try self.runFullAttention(
                last_st,
                0,
                lw,
                last_st.d_hc_sub,
                last_st.d_hc_sub_f16,
                null,
                mkv.dev_ptr,
                0,
                1,
                last_st.d_mtp_page_table,
                mqsa_ptr,
                M,
                pos_start,
                pos_dev,
                force_sparse,
                is_prefill,
                false,
                0,
                update_qsa_ring,
            );
            try self.hcCombine(last_st, lw.attn_hc, last_st.d_x_cur, last_st.d_delta, last_st.d_x_norm, if (!is_prefill) lw.mlp_hc.hc_norm else null, if (!is_prefill) last_st.d_x_norm else null, M, is_prefill);
            try self.hcMix(last_st, lw.mlp_hc, last_st.d_x_cur, last_st.d_x_norm, last_st.d_hc_sub, if (is_prefill) last_st.d_hc_sub_f16 else null, M, is_prefill, !is_prefill);
            try self.runMoeBlock(last_st, lw.moe, last_st.d_hc_sub, last_st.d_hc_sub_f16, M, is_prefill);
            try self.hcCombine(last_st, lw.mlp_hc, last_st.d_x_cur, last_st.d_delta, last_st.d_x_norm, null, null, M, is_prefill);

            // 5. Save pre-mixer HC hidden state for next autoregressive draft step!
            if (h_out_dst) |dst| {
                if (h_out_last_only) {
                    const src_last = last_st.d_x_cur + (tokens.len - 1) * hc_dim;
                    try cuda.d2d(last_st.cuda_ctx, @ptrCast(dst), @ptrCast(src_last), hc_dim * @sizeOf(f32));
                } else {
                    try cuda.d2d(last_st.cuda_ctx, @ptrCast(dst), @ptrCast(last_st.d_x_cur), tokens.len * hc_dim * @sizeOf(f32));
                }
            }

            // 6. Optional terminal mtp.hyper_connection_mixer -> lm_head (+ fused argmax for MTP drafting!) for last row!
            if (compute_last_logits) {
                const src_last = last_st.d_x_cur + (tokens.len - 1) * hc_dim;
                try self.hcMix(last_st, self.mtp.hc_mixer, src_last, last_st.d_x_norm, last_st.d_hc_sub, null, 1, false, false);
                if (dev_argmax_dst) |dst_id| {
                    if (self.mtp_lm_head_q4) |q4h| {
                        try cuda.check(cuda.c.orlm_int4_g32_lm_head_argmax(
                            last_st.cuda_ctx,
                            q4h.w,
                            q4h.s,
                            last_st.d_hc_sub,
                            last_st.d_logits,
                            dst_id,
                            q4h.n_rows,
                            q4h.n_cols,
                        ));
                        return;
                    }
                    try linearDecode(last_st, self.output_lm_head, null, last_st.d_hc_sub, last_st.d_logits, 1, 0);
                    try cuda.check(cuda.c.orlm_argmax_f32(
                        last_st.cuda_ctx,
                        last_st.d_logits,
                        dst_id,
                        1,
                        @intCast(self.cfg.vocab_size),
                    ));
                } else {
                    try linearDecode(last_st, self.output_lm_head, null, last_st.d_hc_sub, last_st.d_logits, 1, 0);
                }
            }
            return;
        }

        // Standard Qwen3.8 MTP
        try cuda.check(cuda.c.orlm_mtp_concat_norm(
            last_st.cuda_ctx,
            last_st.d_mtp_embd,
            self.mtp.enorm,
            h_in_dev,
            self.mtp.hnorm,
            last_st.d_mtp_concat_f32,
            if (is_prefill) last_st.d_mtp_concat_f16 else null,
            if (need_q8) last_st.d_mtp_concat_q8 else null,
            M,
            n_embd,
            eps,
        ));

        if (is_prefill) {
            try linearPrefillSync(last_st, self.mtp.eh_proj, last_st.d_mtp_concat_f16, last_st.d_x_cur, M, 0);
        } else {
            try linearDecode(last_st, self.mtp.eh_proj, last_st.d_mtp_concat_q8, last_st.d_mtp_concat_f32, last_st.d_x_cur, M, 0);
        }

        try cuda.check(cuda.c.orlm_rmsnorm(
            last_st.cuda_ctx,
            last_st.d_x_cur,
            lw.attn_norm,
            last_st.d_x_norm,
            if (is_prefill) last_st.d_x_f16 else null,
            if (need_q8) last_st.d_x_q8_1 else null,
            M,
            n_embd,
            eps,
        ));

        try self.runFullAttention(
            last_st,
            0,
            lw,
            last_st.d_x_norm,
            last_st.d_x_f16,
            if (need_q8) last_st.d_x_q8_1 else null,
            mkv.dev_ptr,
            0,
            1,
            last_st.d_mtp_page_table,
            null,
            M,
            pos_start,
            pos_dev,
            force_sparse,
            is_prefill,
            need_q8,
            0,
            false,
        );

        try cuda.check(cuda.c.orlm_add_rmsnorm(
            last_st.cuda_ctx,
            last_st.d_x_cur,
            last_st.d_delta,
            lw.post_attn_norm,
            last_st.d_x_norm,
            if (is_prefill) last_st.d_x_f16 else null,
            if (need_q8) last_st.d_x_q8_1 else null,
            M,
            n_embd,
            eps,
        ));

        if (is_prefill) {
            try linearPrefillSync(last_st, lw.ffn_gate, last_st.d_x_f16, last_st.d_ffn_gate, M, 0);
            try linearPrefillSync(last_st, lw.ffn_up, last_st.d_x_f16, last_st.d_ffn_up, M, 0);
            try cuda.check(cuda.c.orlm_swiglu(last_st.cuda_ctx, last_st.d_ffn_gate, last_st.d_ffn_up, null, last_st.d_x_f16, null, M, n_ff));
            try linearPrefillSync(last_st, lw.ffn_down, last_st.d_x_f16, last_st.d_x_cur, M, 1);
        } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                last_st.cuda_ctx,
                @ptrCast(lw.ffn_gate.ptr),
                lw.ffn_gate.scales_ptr.?,
                @ptrCast(lw.ffn_up.ptr),
                lw.ffn_up.scales_ptr.?,
                last_st.d_x_norm,
                last_st.d_ffn_gate,
                M,
                n_ff,
                n_embd,
            ));
            try linearDecode(last_st, lw.ffn_down, null, last_st.d_ffn_gate, last_st.d_x_cur, M, 1);
        } else {
            const frc = cuda.c.orlm_qgemv_gate_up_swiglu(
                last_st.cuda_ctx,
                lw.ffn_gate.ptr,
                lw.ffn_gate.qtype,
                lw.ffn_up.ptr,
                lw.ffn_up.qtype,
                last_st.d_x_q8_1,
                last_st.d_x_norm,
                last_st.d_ffn_gate,
                last_st.d_ffn_q8_1,
                M,
                n_ff,
                n_embd,
            );
            if (frc == 1) {
                try linearDecode(last_st, lw.ffn_gate, last_st.d_x_q8_1, last_st.d_x_norm, last_st.d_ffn_gate, M, 0);
                try linearDecode(last_st, lw.ffn_up, last_st.d_x_q8_1, last_st.d_x_norm, last_st.d_ffn_up, M, 0);
                try cuda.check(cuda.c.orlm_swiglu(last_st.cuda_ctx, last_st.d_ffn_gate, last_st.d_ffn_up, last_st.d_ffn_gate, null, last_st.d_ffn_q8_1, M, n_ff));
            } else {
                try cuda.check(frc);
            }
            try linearDecode(last_st, lw.ffn_down, last_st.d_ffn_q8_1, last_st.d_ffn_gate, last_st.d_x_cur, M, 1);
        }

        if (h_out_dst != null or compute_last_logits) {
            const norm_dst = if (h_out_dst != null and !h_out_last_only) h_out_dst.? else last_st.d_x_norm;
            try cuda.check(cuda.c.orlm_rmsnorm(
                last_st.cuda_ctx,
                last_st.d_x_cur,
                self.mtp.shared_head_norm,
                norm_dst,
                null,
                null,
                M,
                n_embd,
                eps,
            ));
            const last_h = norm_dst + (tokens.len - 1) * @as(usize, @intCast(n_embd));
            if (h_out_dst) |dst| {
                if (h_out_last_only) {
                    try cuda.d2d(last_st.cuda_ctx, @ptrCast(dst), @ptrCast(last_h), @as(usize, @intCast(n_embd)) * @sizeOf(f32));
                }
            }
            if (compute_last_logits) {
                if (self.output_lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and self.output_lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                    try cuda.check(cuda.c.orlm_quantize_q8_1(last_st.cuda_ctx, last_h, last_st.d_x_q8_1, 1, n_embd));
                }
                try linearDecode(last_st, self.output_lm_head, last_st.d_x_q8_1, last_h, last_st.d_logits, 1, 0);
            }
        }
    }

    fn flushGdnPendingAll(self: *Engine, n_acc: i32, pend_phase: usize) !void {
        if (n_acc <= 0) return;
        const h_k: i32 = @intCast(self.cfg.ssm_group_count);
        const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
        const d_state: i32 = @intCast(self.cfg.ssm_state_size);
        for (self.stages) |*st| {
            if (st.rs_slot.n_recr_layers == 0) continue;
            cuda.bindThread(st.cuda_ctx);
            for (0..st.rs_slot.n_recr_layers) |r| {
                const rep = st.rs_slot.replayArgsPingPong(r, n_acc, 0, pend_phase);
                try cuda.check(cuda.c.orlm_gdn_flush_pending(st.cuda_ctx, st.rs_slot.ssmPtr(r), &rep, h_k, h_v, d_state, self.gdn_head_grouped));
            }
        }
    }

    fn enqueueCommitStage(
        self: *Engine,
        st: *GpuStage,
        pos_start: usize,
        pos_dev: ?[*]const i32,
        n_acc: i32,
    ) !void {
        const conv_dim: i32 = @intCast(2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size + self.cfg.ssm_inner_size);
        const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
        const eps = self.cfg.rms_eps;
        const slot = &st.rs_slot;

        // 1. GDN conv states
        for (0..slot.n_recr_layers) |r| {
            const qkv_save = st.d_tmp_qkv_save + r * MAX_VERIFY_M * @as(usize, @intCast(conv_dim));
            try cuda.check(cuda.c.orlm_gdn_conv_commit(
                st.cuda_ctx,
                slot.convBakPtr(r),
                qkv_save,
                slot.convPtr(r),
                n_acc,
                conv_dim,
            ));
        }

        // 2. PLE dilated conv state
        if (st.has_ple) {
            try cuda.check(cuda.c.orlm_ple_conv_commit(
                st.cuda_ctx,
                slot.ple_conv_bak.?,
                slot.ple_conv_save.?,
                slot.pleConvPtr(),
                n_acc,
                @intCast(slot.ple_channels),
                @intCast(slot.ple_state_len),
            ));
        }

        // 3. Trunk QSA pending rings + completed compressed blocks
        if (self.cfg.hasQsa() and st.qsa_count > 0) {
            for (st.layer_start..st.layer_end) |il| {
                const lw = self.layers[il];
                if (!lw.qsa.present) continue;
                const qidx = lw.qsa.qsa_idx;
                try cuda.check(cuda.c.orlm_qsa_ring_commit(
                    st.cuda_ctx,
                    slot.qsaRingBakPtr(qidx),
                    slot.qsaKRawSavePtr(qidx, self.cfg.indexer_head_dim),
                    lw.qsa.k_layernorm,
                    slot.qsaRingPtr(qidx),
                    st.qsa_k_comp.?.layerPtr(qidx),
                    @intCast(pos_start),
                    pos_dev,
                    n_acc,
                    @intCast(self.cfg.indexer_head_dim),
                    n_rot,
                    self.cfg.rope_freq_base,
                    eps,
                    @intCast(self.cfg.indexer_compress_ratio),
                ));
            }
        }
    }

    /// Commit exact GDN conv, PLE dilated conv, and trunk QSA pending rings across ALL stages for `n_acc` accepted tokens!
    fn commitSpeculativeStatesAll(self: *Engine, pos_start: usize, n_acc: i32) !void {
        const nc: usize = @intCast(n_acc);
        const can_graph = self.use_cuda_graph and !self.prof_enabled and nc >= 1 and nc <= MAX_VERIFY_M and (pos_start + nc <= MAX_GRAPH_POS);
        for (self.stages) |*st| {
            cuda.bindThread(st.cuda_ctx);
            if (can_graph) {
                st.h_step_params[0] = @intCast(pos_start);
                try cuda.h2d(st.cuda_ctx, @ptrCast(st.d_step_params), @ptrCast(st.h_step_params), @sizeOf(i32));
                const gslot = &st.commit_graphs[nc];
                if (gslot.* == null) {
                    const g = try cuda.graphBegin(st.cuda_ctx);
                    var ended = false;
                    errdefer {
                        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                        cuda.graphDestroy(g);
                    }
                    try self.enqueueCommitStage(st, 0, st.d_step_params, n_acc);
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    gslot.* = g;
                }
                try cuda.graphLaunch(st.cuda_ctx, gslot.*.?);
            } else {
                try self.enqueueCommitStage(st, pos_start, null, n_acc);
            }
        }
    }

    fn argmaxLastStage(self: *Engine, row_idx: usize) !i32 {
        const last_st = &self.stages[self.stages.len - 1];
        cuda.bindThread(last_st.cuda_ctx);
        const vocab = self.cfg.vocab_size;
        try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits + row_idx * vocab, last_st.d_argmax_out, 1, @intCast(vocab)));
        var id: i32 = 0;
        try cuda.d2h(last_st.cuda_ctx, @ptrCast(&id), @ptrCast(last_st.d_argmax_out), @sizeOf(i32));
        return id;
    }

    fn sampleFromDevLogits(self: *Engine, smpl: *sampler.Sampler, sp: sampler.SamplingParams, row_idx: usize) !i32 {
        const last_st = &self.stages[self.stages.len - 1];
        cuda.bindThread(last_st.cuda_ctx);
        const vocab = self.cfg.vocab_size;
        if (sp.temperature <= 0.0 or sp.top_k == 1) {
            return try self.argmaxLastStage(row_idx);
        }
        try cuda.d2h(last_st.cuda_ctx, @ptrCast(self.h_logits.ptr), @ptrCast(last_st.d_logits + row_idx * vocab), vocab * @sizeOf(f32));
        return try smpl.sample(self.allocator, self.h_logits, sp);
    }

    pub fn generate(
        self: *Engine,
        prompt_tokens: []const i32,
        salt_opt: ?[]const u8,
        sp: sampler.SamplingParams,
        stop_ids: []const i32,
        on_token_ctx: ?*anyopaque,
        on_token_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool,
        out_tokens: *std.ArrayList(i32),
    ) !GenerateStats {
        var stats = GenerateStats{ .prompt_tokens = prompt_tokens.len };
        if (prompt_tokens.len == 0) return stats;

        const last_st = &self.stages[self.stages.len - 1];
        cuda.bindThread(self.stages[0].cuda_ctx);

        const ev_before = self.salt_mgr.stats.total_evictions;
        const rs_before = self.salt_mgr.stats.total_restores;
        const drs_before = self.salt_mgr.stats.total_disk_restores;
        const t_ctx0 = std.time.microTimestamp();

        const ctx = try self.salt_mgr.acquireForRequest(salt_opt, prompt_tokens);
        defer self.salt_mgr.finishRequest(ctx);

        const t_ctx1 = std.time.microTimestamp();
        stats.evict_restore_ms = @as(f64, @floatFromInt(t_ctx1 - t_ctx0)) / 1000.0;
        stats.salt_evicted_other = (self.salt_mgr.stats.total_evictions > ev_before);
        stats.salt_restored_from_disk = (self.salt_mgr.stats.total_disk_restores > drs_before);
        stats.salt_restored_from_host = (self.salt_mgr.stats.total_restores > rs_before) and !stats.salt_restored_from_disk;

        const cached_n = try self.salt_mgr.matchPrefixOrReset(ctx, prompt_tokens);
        stats.cached_tokens = cached_n;
        const new_prompt = prompt_tokens[cached_n..];
        stats.prefill_tokens = new_prompt.len;

        const max_kv_tokens = self.maxContextTokens();
        if (prompt_tokens.len + MAX_VERIFY_M + 1 > max_kv_tokens) {
            return error.ContextLengthExceeded;
        }
        const eff_max_tokens: usize = @min(sp.max_tokens, max_kv_tokens - prompt_tokens.len - MAX_VERIFY_M);

        const init_pages_tokens = @min(max_kv_tokens, prompt_tokens.len + MAX_VERIFY_M + 16);
        try self.salt_mgr.ensurePagesForTokens(ctx, init_pages_tokens);
        try self.uploadPageTable(ctx);

        const last_slot = &last_st.rs_slot;
        const hc_dim: usize = self.cfg.hcDim();
        const row_bytes = hc_dim * @sizeOf(f32);
        var smpl = sampler.Sampler.init(sp.seed);

        // Find last <|im_end|> (248046) boundary near end of prompt for Hybrid multi-turn checkpointing!
        var ckpt_target_pos: usize = 0;
        if (salt_opt != null and prompt_tokens.len >= 64) {
            const search_start = if (prompt_tokens.len > 24) prompt_tokens.len - 24 else 0;
            var p_idx = prompt_tokens.len - 1;
            while (p_idx > search_start) {
                p_idx -= 1;
                if (prompt_tokens[p_idx] == 248046) {
                    const cand = p_idx + 1;
                    if (cand > cached_n and cand < prompt_tokens.len) {
                        ckpt_target_pos = cand;
                    }
                    break;
                }
            }
        }

        // =====================================================================
        // Prefill with Canonical SGLang/Qwen4 1-Token-Delayed MTP Alignment!
        // Invariant after every chunk ending at P = pos_start + chunk_len:
        //   - Trunk has committed tokens T[0 .. P-1]
        //   - MTP has committed pairs (e(T[t+1]), H_t) at EXACT canonical pos t in [0 .. P-2]
        //   - last_slot.hNextnPtr() holds H_{P-1}
        // =====================================================================
        const t_pre0 = std.time.microTimestamp();
        var off: usize = 0;
        while (off < new_prompt.len) {
            const pos_start = cached_n + off;
            var chunk_len: usize = @min(MAX_PREFILL_CHUNK, new_prompt.len - off);
            if (ckpt_target_pos > pos_start and pos_start + chunk_len > ckpt_target_pos) {
                chunk_len = ckpt_target_pos - pos_start;
            }
            const is_last_chunk = (off + chunk_len == new_prompt.len);
            const chunk_toks = new_prompt[off .. off + chunk_len];

            try self.forwardTrunk(
                ctx,
                chunk_toks,
                pos_start,
                if (is_last_chunk) 1 else 0,
                self.use_mtp,
                0,
                0,
                0,
            );

            // Maintain ctx.tokens.len == pos_start + chunk_len so subsequent chunks' PLE lookup sees exact history!
            try ctx.tokens.appendSlice(chunk_toks);

            if (self.use_mtp) {
                if (pos_start == 0) {
                    if (chunk_len > 1) {
                        // Pairs (e(T[1..chunk_len]), H[0..chunk_len-1]) at canonical pos 0..chunk_len-2!
                        try self.forwardMtp(
                            chunk_toks[1..chunk_len],
                            null,
                            last_st.d_h_nextn_batch,
                            0,
                            null,
                            false,
                            null,
                            false,
                            false,
                            null,
                            true,
                        );
                    }
                } else {
                    // Pairs (e(T[pos_start..pos_start+chunk_len]), [H[pos_start-1], H[pos_start..pos_start+chunk_len-1]]) at pos_start-1 .. pos_start+chunk_len-2!
                    try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_h), @ptrCast(last_slot.hNextnPtr()), row_bytes);
                    if (chunk_len > 1) {
                        try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_h + hc_dim), @ptrCast(last_st.d_h_nextn_batch), (chunk_len - 1) * row_bytes);
                    }
                    try self.forwardMtp(
                        chunk_toks,
                        null,
                        last_st.d_mtp_h,
                        pos_start - 1,
                        null,
                        false,
                        null,
                        false,
                        false,
                        null,
                        true,
                    );
                }
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.hNextnPtr()), @ptrCast(last_st.d_h_nextn_batch + (chunk_len - 1) * hc_dim), row_bytes);
            }

            off += chunk_len;
            if (ckpt_target_pos > 0 and cached_n + off == ckpt_target_pos) {
                try self.salt_mgr.saveRecurrentCheckpoint(ctx, ckpt_target_pos);
            }
        }

        var cur_tok = try self.sampleFromDevLogits(&smpl, sp, 0);
        try cuda.sync(last_st.cuda_ctx);
        const t_pre1 = std.time.microTimestamp();
        stats.prefill_ms = @as(f64, @floatFromInt(t_pre1 - t_pre0)) / 1000.0;

        const isStop = struct {
            fn f(id: i32, stops: []const i32) bool {
                for (stops) |s| if (s == id) return true;
                return false;
            }
        }.f;

        if (eff_max_tokens == 0) return stats;
        try out_tokens.append(cur_tok);
        stats.generated_tokens = 1;
        if (on_token_fn) |cb| {
            if (!cb(on_token_ctx, cur_tok)) return stats;
        }
        if (isStop(cur_tok, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
            return stats;
        }

        // =====================================================================
        // Decode Loop (Canonical SGLang/Qwen4 MTP Speculative Decoding!)
        // =====================================================================
        // Reset profile counters for decode loop
        self.prof_steps = 0;
        self.prof_us_embed = 0;
        self.prof_us_ple_cpu = 0;
        self.prof_us_ple_gpu = 0;
        self.prof_us_hc = 0;
        self.prof_us_gdn_proj = 0;
        self.prof_us_gdn_core = 0;
        self.prof_us_attn_proj = 0;
        self.prof_us_attn_core = 0;
        self.prof_us_moe_router = 0;
        self.prof_us_moe_fp8 = 0;
        self.prof_us_moe_shared = 0;
        self.prof_us_p2p = 0;
        self.prof_us_lm_head = 0;
        self.prof_us_mtp_draft = 0;
        self.prof_us_mtp_extend = 0;
        self.prof_us_commit = 0;
        self.prof_us_argmax = 0;

        const t_dec0 = std.time.microTimestamp();
        var cur_pos: usize = prompt_tokens.len;
        const do_mtp = self.use_mtp;
        const is_greedy = (sp.temperature <= 0.0 or sp.top_k == 1);
        var pending_replay_n: i32 = 0;
        var gdn_pend_phase: usize = 0;

        // When true, MTP has ALREADY committed pos = cur_pos - 1 with (e(cur_tok), H[cur_pos-1]),
        // AND prefetched_draft0 / last_st.d_mtp_h_draft hold draft token 0 & MTP hidden state!
        var have_prefetched_draft0: bool = false;
        var prefetched_draft0: i32 = 0;
        const mtp_qsa_idx: usize = last_st.qsa_count;
        var mtp_ctrl = adaptive_mtp.AdaptiveMtpController.init(self.adaptive_mtp_enabled, self.mtp_draft_n, self.cfg.is_qwen4);

        while (stats.generated_tokens < eff_max_tokens) {
            const rem = eff_max_tokens - stats.generated_tokens;

            const need_pos = cur_pos + MAX_VERIFY_M + 1;
            if (need_pos > ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
                const prev_pages = ctx.main_pages.items.len;
                const grow_to = @min(max_kv_tokens, need_pos + 64);
                try self.salt_mgr.ensurePagesForTokens(ctx, grow_to);
                try self.uploadPageTableFrom(ctx, prev_pages);
            }

            if (do_mtp and rem >= 2) {
                const n_draft: usize = mtp_ctrl.nextDraft(rem - 1);
                var verify_toks: [MAX_VERIFY_M]i32 = undefined;
                verify_toks[0] = cur_tok;
                const use_gpu_draft = (self.mtp_token_embd != null);
                const dummy_one = [_]i32{0};

                // Draft step d = 0 (at canonical pos = cur_pos - 1, permanent because cur_tok is committed!)
                if (have_prefetched_draft0) {
                    if (!use_gpu_draft) verify_toks[1] = prefetched_draft0;
                    have_prefetched_draft0 = false;
                } else {
                    const tok0 = [_]i32{cur_tok};
                    try self.forwardMtp(
                        &tok0,
                        null,
                        last_slot.hNextnPtr(),
                        cur_pos - 1,
                        null,
                        false,
                        last_st.d_mtp_h_draft,
                        true,
                        true,
                        if (use_gpu_draft) last_st.d_mtp_draft_ids else null,
                        true,
                    );
                    if (!use_gpu_draft) {
                        verify_toks[1] = try self.argmaxLastStage(0);
                    }
                }

                // Autoregressive draft steps d = 1 .. n_draft - 1 at speculative positions cur_pos .. cur_pos + n_draft - 2
                var tp_md: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
                if (n_draft > 1) {
                    const can_mtp_draft_graph = self.use_cuda_graph and
                        !self.prof_enabled and
                        use_gpu_draft and
                        (cur_pos + n_draft <= MAX_GRAPH_POS);
                    if (can_mtp_draft_graph) {
                        cuda.bindThread(last_st.cuda_ctx);
                        last_st.h_step_params[2] = @intCast(cur_pos - 1);
                        try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 2), @ptrCast(last_st.h_step_params + 2), @sizeOf(i32));
                        const mtp_is_sparse = self.cfg.hasQsa() and
                            ((cur_pos + n_draft - 1) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                        const gslot = &last_st.mtp_draft_graphs[n_draft][@intFromBool(mtp_is_sparse)];
                        if (gslot.* == null) {
                            const g = try cuda.graphBegin(last_st.cuda_ctx);
                            var ended = false;
                            errdefer {
                                if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                                cuda.graphDestroy(g);
                            }
                            if (self.cfg.hasQsa()) {
                                try cuda.d2d(
                                    last_st.cuda_ctx,
                                    @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)),
                                    @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)),
                                    last_slot.qsa_ring_layer_bytes,
                                );
                            }
                            for (1..n_draft) |d| {
                                try self.forwardMtp(
                                    &dummy_one,
                                    last_st.d_mtp_draft_ids + (d - 1),
                                    last_st.d_mtp_h_draft,
                                    d,
                                    last_st.d_step_params + 2,
                                    mtp_is_sparse,
                                    last_st.d_mtp_h_draft,
                                    true,
                                    true,
                                    last_st.d_mtp_draft_ids + d,
                                    true,
                                );
                            }
                            if (self.cfg.hasQsa()) {
                                try cuda.d2d(
                                    last_st.cuda_ctx,
                                    @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)),
                                    @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)),
                                    last_slot.qsa_ring_layer_bytes,
                                );
                            }
                            ended = true;
                            try cuda.graphEnd(last_st.cuda_ctx, g);
                            gslot.* = g;
                        }
                        try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
                    } else {
                        if (self.cfg.hasQsa()) {
                            try cuda.d2d(
                                last_st.cuda_ctx,
                                @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)),
                                @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)),
                                last_slot.qsa_ring_layer_bytes,
                            );
                        }
                        for (1..n_draft) |d| {
                            if (use_gpu_draft) {
                                try self.forwardMtp(
                                    &dummy_one,
                                    last_st.d_mtp_draft_ids + (d - 1),
                                    last_st.d_mtp_h_draft,
                                    cur_pos - 1 + d,
                                    null,
                                    false,
                                    last_st.d_mtp_h_draft,
                                    true,
                                    true,
                                    last_st.d_mtp_draft_ids + d,
                                    true,
                                );
                            } else {
                                const tok_arr = [_]i32{verify_toks[d]};
                                try self.forwardMtp(
                                    &tok_arr,
                                    null,
                                    last_st.d_mtp_h_draft,
                                    cur_pos - 1 + d,
                                    null,
                                    false,
                                    last_st.d_mtp_h_draft,
                                    true,
                                    true,
                                    null,
                                    true,
                                );
                                verify_toks[1 + d] = try self.argmaxLastStage(0);
                            }
                        }
                        if (self.cfg.hasQsa()) {
                            try cuda.d2d(
                                last_st.cuda_ctx,
                                @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)),
                                @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)),
                                last_slot.qsa_ring_layer_bytes,
                            );
                        }
                    }
                }
                if (use_gpu_draft) {
                    cuda.bindThread(last_st.cuda_ctx);
                    try cuda.d2h(last_st.cuda_ctx, @ptrCast(&verify_toks[1]), @ptrCast(last_st.d_mtp_draft_ids), n_draft * @sizeOf(i32));
                }
                self.profMark(last_st, &self.prof_us_mtp_draft, &tp_md);
                self.prof_steps += 1;
                stats.draft_total += n_draft;

                // Target Trunk Verify (M = 1 + n_draft tokens at cur_pos .. cur_pos + n_draft)
                const m_ver = 1 + n_draft;
                try self.forwardTrunk(ctx, verify_toks[0..m_ver], cur_pos, m_ver, true, pending_replay_n, 1, gdn_pend_phase);
                // Step 1 read from gdn_pend_phase; Step 2 wrote new pending tokens into (1 - gdn_pend_phase)!
                gdn_pend_phase ^= 1;

                var n_acc_draft: usize = 0;
                var bonus_tok: i32 = 0;

                if (is_greedy) {
                    cuda.bindThread(last_st.cuda_ctx);
                    try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits, last_st.d_argmax_out, @intCast(m_ver), @intCast(self.cfg.vocab_size)));
                    var target_preds: [MAX_VERIFY_M]i32 = undefined;
                    try cuda.d2h(last_st.cuda_ctx, @ptrCast(&target_preds), @ptrCast(last_st.d_argmax_out), m_ver * @sizeOf(i32));
                    while (n_acc_draft < n_draft) : (n_acc_draft += 1) {
                        if (target_preds[n_acc_draft] != verify_toks[1 + n_acc_draft]) break;
                    }
                    bonus_tok = target_preds[n_acc_draft];
                } else {
                    const vocab = self.cfg.vocab_size;
                    var rejected = false;
                    for (0..n_draft) |k| {
                        try cuda.d2h(last_st.cuda_ctx, @ptrCast(self.h_logits.ptr), @ptrCast(last_st.d_logits + k * vocab), vocab * @sizeOf(f32));
                        const res = try smpl.verifyDraftOrResample(self.allocator, self.h_logits, verify_toks[1 + k], sp);
                        if (res.accepted) {
                            n_acc_draft += 1;
                        } else {
                            bonus_tok = res.token;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        bonus_tok = try self.sampleFromDevLogits(&smpl, sp, n_draft);
                    }
                }
                stats.draft_accepted += n_acc_draft;
                mtp_ctrl.observe(n_draft, n_acc_draft);

                // Emit accepted drafts & bonus token FIRST to find exact stop cutoff
                // so we never commit tokens past a stop token into trunk/MTP caches!
                var stopped = false;
                var commit_acc: usize = 0;
                for (0..n_acc_draft) |a| {
                    const t_id = verify_toks[1 + a];
                    try out_tokens.append(t_id);
                    stats.generated_tokens += 1;
                    if (on_token_fn) |cb| {
                        if (!cb(on_token_ctx, t_id)) {
                            stopped = true;
                            commit_acc = a;
                            break;
                        }
                    }
                    if (isStop(t_id, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
                        stopped = true;
                        commit_acc = a;
                        break;
                    }
                    commit_acc = a + 1;
                }
                if (!stopped) {
                    commit_acc = n_acc_draft;
                    try out_tokens.append(bonus_tok);
                    stats.generated_tokens += 1;
                    if (on_token_fn) |cb| {
                        if (!cb(on_token_ctx, bonus_tok)) stopped = true;
                    }
                    if (isStop(bonus_tok, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
                        stopped = true;
                    }
                }

                const n_committed = 1 + commit_acc;

                // Commit GDN conv, PLE conv, and trunk QSA rings across all stages!
                var tp_cm: i64 = if (self.prof_enabled) std.time.microTimestamp() else 0;
                try self.commitSpeculativeStatesAll(cur_pos, @intCast(n_committed));
                pending_replay_n = @intCast(n_committed);
                try ctx.tokens.appendSlice(verify_toks[0..n_committed]);

                // Save H[cur_pos + commit_acc] into last_slot.hNextnPtr()
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.hNextnPtr()), @ptrCast(last_st.d_h_nextn_batch + commit_acc * hc_dim), row_bytes);
                self.profMark(last_st, &self.prof_us_commit, &tp_cm);

                // Fused MTP Draft-Extend:
                // If continuing with MTP next step, fuse catchup [cur_pos .. cur_pos+commit_acc-1] + next d=0 [cur_pos+commit_acc] in ONE batched pass!
                const next_rem = eff_max_tokens - stats.generated_tokens;
                if (!stopped and next_rem >= 2) {
                    var ext_toks: [MAX_VERIFY_M]i32 = undefined;
                    for (0..commit_acc) |a| ext_toks[a] = verify_toks[1 + a];
                    ext_toks[commit_acc] = bonus_tok;
                    const can_mtp_ext_graph = self.use_cuda_graph and
                        !self.prof_enabled and
                        use_gpu_draft and
                        (cur_pos + n_committed <= MAX_GRAPH_POS);
                    if (can_mtp_ext_graph) {
                        cuda.bindThread(last_st.cuda_ctx);
                        for (0..n_committed) |k| last_st.h_step_params[4 + k] = ext_toks[k];
                        try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_tok_ids), @ptrCast(last_st.h_step_params + 4), n_committed * @sizeOf(i32));
                        last_st.h_step_params[3] = @intCast(cur_pos);
                        try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 3), @ptrCast(last_st.h_step_params + 3), @sizeOf(i32));
                        const ext_is_sparse = self.cfg.hasQsa() and
                            ((cur_pos + n_committed) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                        const gslot = &last_st.mtp_extend_graphs[n_committed][@intFromBool(ext_is_sparse)];
                        if (gslot.* == null) {
                            const g = try cuda.graphBegin(last_st.cuda_ctx);
                            var ended = false;
                            errdefer {
                                if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                                cuda.graphDestroy(g);
                            }
                            try self.forwardMtp(
                                ext_toks[0..n_committed],
                                last_st.d_tok_ids,
                                last_st.d_h_nextn_batch,
                                0,
                                last_st.d_step_params + 3,
                                ext_is_sparse,
                                last_st.d_mtp_h_draft,
                                true,
                                true,
                                last_st.d_mtp_draft_ids,
                                true,
                            );
                            ended = true;
                            try cuda.graphEnd(last_st.cuda_ctx, g);
                            gslot.* = g;
                        }
                        try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
                    } else {
                        try self.forwardMtp(
                            ext_toks[0..n_committed],
                            null,
                            last_st.d_h_nextn_batch,
                            cur_pos,
                            null,
                            false,
                            last_st.d_mtp_h_draft,
                            true,
                            true,
                            if (use_gpu_draft) last_st.d_mtp_draft_ids else null,
                            true,
                        );
                        if (!use_gpu_draft) {
                            prefetched_draft0 = try self.argmaxLastStage(0);
                        }
                    }
                    have_prefetched_draft0 = true;
                } else if (commit_acc > 0) {
                    // Stopping or final 1-token step: commit exactly [cur_pos .. cur_pos+commit_acc-1] to preserve 0..P-2 invariant!
                    try self.forwardMtp(
                        verify_toks[1 .. 1 + commit_acc],
                        null,
                        last_st.d_h_nextn_batch,
                        cur_pos,
                        null,
                        false,
                        null,
                        false,
                        false,
                        null,
                        true,
                    );
                }
                self.profMark(last_st, &self.prof_us_mtp_extend, &tp_cm);

                cur_pos += n_committed;
                cur_tok = bonus_tok;
                if (stopped) break;
            } else {
                self.prof_steps += 1;
                const tok_arr = [_]i32{cur_tok};
                try self.forwardTrunk(ctx, &tok_arr, cur_pos, 1, self.use_mtp, pending_replay_n, 0, gdn_pend_phase);
                pending_replay_n = 0;

                if (self.use_mtp) {
                    if (!have_prefetched_draft0) {
                        try self.forwardMtp(&tok_arr, null, last_slot.hNextnPtr(), cur_pos - 1, null, false, null, false, false, null, true);
                    }
                    have_prefetched_draft0 = false;
                    try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.hNextnPtr()), @ptrCast(last_st.d_h_nextn_batch), row_bytes);
                }

                try ctx.tokens.append(cur_tok);
                cur_pos += 1;

                const next_tok = try self.sampleFromDevLogits(&smpl, sp, 0);
                try out_tokens.append(next_tok);
                stats.generated_tokens += 1;
                cur_tok = next_tok;

                if (on_token_fn) |cb| {
                    if (!cb(on_token_ctx, next_tok)) break;
                }
                if (isStop(next_tok, stop_ids)) break;
            }
        }

        if (pending_replay_n > 0) {
            try self.flushGdnPendingAll(pending_replay_n, gdn_pend_phase);
            pending_replay_n = 0;
        }
        for (self.stages) |*st| try cuda.sync(st.cuda_ctx);
        const t_dec1 = std.time.microTimestamp();
        stats.decode_ms = @as(f64, @floatFromInt(t_dec1 - t_dec0)) / 1000.0;
        if (do_mtp) {
            stats.last_mtp_draft = mtp_ctrl.cur_draft;
            stats.avg_mtp_draft = mtp_ctrl.avgDraftLen();
        }

        if (self.prof_enabled and self.prof_steps > 0) {
            const ns: f64 = @floatFromInt(self.prof_steps);
            const ms = struct {
                fn f(us: i64, d: f64) f64 {
                    return @as(f64, @floatFromInt(us)) / (1000.0 * d);
                }
            }.f;
            std.debug.print(
                \\
                \\=== DECODE PROFILE (avg ms / step over {d} steps, total {d:.2} ms/step) ===
                \\  embed:      {d:6.2} ms
                \\  ple_cpu:    {d:6.2} ms   ple_gpu:    {d:6.2} ms
                \\  hc (40x2+1):{d:6.2} ms
                \\  gdn_proj:   {d:6.2} ms   gdn_core:   {d:6.2} ms
                \\  attn+qsa:   {d:6.2} ms
                \\  moe_router: {d:6.2} ms   moe_fp8:    {d:6.2} ms   moe_shared: {d:6.2} ms
                \\  p2p_copy:   {d:6.2} ms
                \\  lm_head:    {d:6.2} ms
                \\  mtp_draft:  {d:6.2} ms   mtp_extend: {d:6.2} ms   commit:     {d:6.2} ms
                \\
            , .{
                self.prof_steps,
                stats.decode_ms / ns,
                ms(self.prof_us_embed, ns),
                ms(self.prof_us_ple_cpu, ns),
                ms(self.prof_us_ple_gpu, ns),
                ms(self.prof_us_hc, ns),
                ms(self.prof_us_gdn_proj, ns),
                ms(self.prof_us_gdn_core, ns),
                ms(self.prof_us_attn_core, ns),
                ms(self.prof_us_moe_router, ns),
                ms(self.prof_us_moe_fp8, ns),
                ms(self.prof_us_moe_shared, ns),
                ms(self.prof_us_p2p, ns),
                ms(self.prof_us_lm_head, ns),
                ms(self.prof_us_mtp_draft, ns),
                ms(self.prof_us_mtp_extend, ns),
                ms(self.prof_us_commit, ns),
            });
        }

        return stats;
    }

    // =========================================================================
    // Continuous Batching (Iteration-Level Scheduling for batch = 1..MAX_BATCH)
    // =========================================================================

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

        pub fn stopsSlice(self: *const ActiveSeq) []const i32 {
            return self.stop_ids[0..self.n_stops];
        }
    };

    fn isStopToken(id: i32, stops: []const i32) bool {
        for (stops) |s| if (s == id) return true;
        return false;
    }

    fn pleLookupBatched(self: *Engine, st: *GpuStage, seqs: []const BatchedSeqInput, dst_dev: [*]f32) !void {
        const ple = &self.ple;
        const B = seqs.len;
        const ple_dim: usize = self.cfg.ple_embed_dim;
        const head_dim = ple.head_dim;
        const eos: i64 = @intCast(self.cfg.ngram_eos_token_id);
        const mult = ple.layer_multipliers;

        for (seqs, 0..) |sq, b| {
            const hist = sq.ctx.tokens.items;
            const pos = sq.pos;
            const t2: i64 = @intCast(sq.token);
            const t1: i64 = if (pos >= 1 and pos - 1 < hist.len) @intCast(hist[pos - 1]) else eos;
            const t0: i64 = if (pos >= 2 and pos - 2 < hist.len) @intCast(hist[pos - 2]) else eos;
            const prev1: i64 = if (t1 == eos) eos else t1;
            const prev2: i64 = if (t0 == eos or t1 == eos) eos else t0;
            const mix2: i64 = (t2 * mult[0]) ^ (prev1 * mult[1]);
            const mix3: i64 = mix2 ^ (prev2 * mult[2]);

            const dst_row = self.h_ple_scratch[b * ple_dim .. (b + 1) * ple_dim];
            for (0..16) |h| {
                const mixed: i64 = if (h < 8) mix2 else mix3;
                const id: usize = @intCast(@rem(mixed, ple.vocab_sizes[h]) + ple.offsets[h]);
                const sh = id / ple.shard_size;
                const lr = id % ple.shard_size;
                const src = ple.shards[sh][lr * head_dim .. (lr + 1) * head_dim];
                const dst = dst_row[h * head_dim .. (h + 1) * head_dim];
                for (0..head_dim) |d| dst[d] = ple.fp8_lut[src[d]];
            }
        }
        try cuda.h2d(st.cuda_ctx, @ptrCast(dst_dev), @ptrCast(self.h_ple_scratch.ptr), B * ple_dim * @sizeOf(f32));
    }

    /// True Batched Decode Forward Pass across `B` (1..MAX_BATCH) concurrent independent sequences (1 token/seq)!
    /// Shares 1.0x weight HBM2 reads across all B requests (Dense GEMVs, HC, MoE router+experts+shared, LM Head)!
    pub fn forwardTrunkBatched(self: *Engine, seqs: []const BatchedSeqInput) !void {
        const B_usize = seqs.len;
        const B: i32 = @intCast(B_usize);
        const need_q8 = !self.is_fp8_model;
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const hc_dim: usize = self.cfg.hcDim();
        const hc_count: i32 = @intCast(self.cfg.hc_count);
        const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
        const h_k: i32 = @intCast(self.cfg.ssm_group_count);
        const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
        const d_state: i32 = @intCast(self.cfg.ssm_state_size);
        const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
        const n_head: i32 = @intCast(self.cfg.head_count);
        const n_kv: i32 = @intCast(self.cfg.head_count_kv);
        const head_dim: i32 = @intCast(self.cfg.key_length);
        const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
        const q_full_dim: usize = @as(usize, self.cfg.head_count) * self.cfg.key_length * 2;
        const q_dim: usize = @as(usize, self.cfg.head_count) * self.cfg.key_length;
        const kv_dim: usize = @as(usize, self.cfg.head_count_kv) * self.cfg.key_length;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const eps = self.cfg.rms_eps;
        const gate_sigmoid: c_int = if (self.cfg.gdn_gate_sigmoid) 1 else 0;

        var toks_buf: [MAX_BATCH]i32 = undefined;
        var meta = cuda.c.orlm_batch_meta_t{
            .pos = .{0} ** 6,
            .slot = .{0} ** 6,
        };
        for (seqs, 0..) |sq, b| {
            toks_buf[b] = sq.token;
            meta.pos[b] = @intCast(sq.pos);
            meta.slot[b] = @intCast(sq.slot_idx);
        }

        // Stage 0 embedding + HC widen
        {
            const st0 = &self.stages[0];
            cuda.bindThread(st0.cuda_ctx);
            if (self.cfg.is_qwen4) {
                try self.embedLookup(st0, toks_buf[0..B_usize], st0.d_hc_sub, false);
                try cuda.check(cuda.c.orlm_hc_widen(st0.cuda_ctx, st0.d_hc_sub, st0.d_x_cur, B, hc_count, n_embd));
            } else {
                try self.embedLookup(st0, toks_buf[0..B_usize], st0.d_x_cur, false);
            }
        }

        for (self.stages, 0..) |*st, s_idx| {
            cuda.bindThread(st.cuda_ctx);
            const slot = &st.rs_slot;
            const n_attn_layers: i32 = @intCast(st.main_kv.n_layers);
            var h_norm_ready: bool = false;

            for (st.layer_start..st.layer_end) |il| {
                const lw = self.layers[il];

                // Qwen4 PLE Block (batched linear/norm + per-seq dilated conv state update)
                if (self.cfg.is_qwen4 and self.ple.present and @as(i32, @intCast(il)) == self.cfg.ple_layer_id) {
                    const ple = &self.ple;
                    try self.pleLookupBatched(st, seqs, st.d_ple_embd);
                    if (ple.key_proj.qtype == cuda.c.ORLM_TYPE_BF16 and ple.value_proj.qtype == cuda.c.ORLM_TYPE_BF16 and (ple.key_proj.n_cols & 511) == 0) {
                        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                            st.cuda_ctx,
                            st.d_ple_embd,
                            @ptrCast(@alignCast(ple.key_proj.ptr)),
                            st.d_ple_key,
                            ple.key_proj.n_rows,
                            @ptrCast(@alignCast(ple.value_proj.ptr)),
                            st.d_ple_val,
                            ple.value_proj.n_rows,
                            null,
                            null,
                            0,
                            null,
                            null,
                            0,
                            B,
                            ple.key_proj.n_cols,
                        ));
                    } else {
                        try linearDecode(st, ple.key_proj, null, st.d_ple_embd, st.d_ple_key, B, 0);
                        try linearDecode(st, ple.value_proj, null, st.d_ple_embd, st.d_ple_val, B, 0);
                    }
                    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_ple_key, ple.norm_key, st.d_ple_key, null, B, hc_count, n_embd, eps));
                    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_x_cur, ple.norm_query, st.d_ple_qnorm, null, B, hc_count, n_embd, eps));
                    try cuda.check(cuda.c.orlm_ple_gate_value(st.cuda_ctx, st.d_ple_key, st.d_ple_qnorm, st.d_ple_val, st.d_hc_mid, B, hc_count, n_embd));
                    try cuda.check(cuda.c.orlm_grouped_rmsnorm(st.cuda_ctx, st.d_hc_mid, ple.norm_conv, st.d_ple_gv_norm, null, B, hc_count, n_embd, eps));
                    for (seqs, 0..) |sq, b| {
                        try cuda.check(cuda.c.orlm_ple_dilated_conv1d_silu_add(
                            st.cuda_ctx,
                            st.d_ple_gv_norm + b * hc_dim,
                            st.d_hc_mid + b * hc_dim,
                            ple.conv1d,
                            slot.pleConvPtrSlot(sq.slot_idx),
                            st.d_x_cur + b * hc_dim,
                            1,
                            @intCast(hc_dim),
                            @intCast(self.cfg.ple_conv_kernel_size),
                            @intCast(self.cfg.ngram_size),
                            1,
                        ));
                    }
                    h_norm_ready = false;
                }

                // Pre-Attention Norm / HC Mix (batched M = B)
                var sub_f32: [*]const f32 = st.d_x_norm;
                if (self.cfg.is_qwen4) {
                    try self.hcMix(st, lw.attn_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, h_norm_ready);
                    h_norm_ready = false;
                    sub_f32 = st.d_hc_sub;
                } else {
                    try cuda.check(cuda.c.orlm_rmsnorm(
                        st.cuda_ctx,
                        st.d_x_cur,
                        lw.attn_norm,
                        st.d_x_norm,
                        null,
                        if (need_q8) st.d_x_q8_1 else null,
                        B,
                        n_embd,
                        eps,
                    ));
                }

                // Attention or Gated DeltaNet sub-block
                if (lw.is_recurrent) {
                    const xq = if (need_q8) st.d_x_q8_1 else null;
                    if (lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.attn_gate.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16 and
                        (lw.attn_qkv.n_cols & 511) == 0)
                    {
                        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(@alignCast(lw.attn_qkv.ptr)),
                            st.d_q_full,
                            lw.attn_qkv.n_rows,
                            @ptrCast(@alignCast(lw.attn_gate.ptr)),
                            st.d_gate,
                            lw.attn_gate.n_rows,
                            @ptrCast(@alignCast(lw.ssm_alpha.ptr)),
                            st.d_k,
                            lw.ssm_alpha.n_rows,
                            @ptrCast(@alignCast(lw.ssm_beta.ptr)),
                            st.d_v,
                            lw.ssm_beta.n_rows,
                            B,
                            lw.attn_qkv.n_cols,
                        ));
                    } else if (lw.attn_qkv.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                        lw.attn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                        lw.ssm_alpha.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.ssm_beta.qtype == cuda.c.ORLM_TYPE_BF16 and
                        (lw.attn_qkv.n_cols & 511) == 0)
                    {
                        try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(lw.attn_qkv.ptr),
                            lw.attn_qkv.scales_ptr.?,
                            st.d_q_full,
                            lw.attn_qkv.n_rows,
                            @ptrCast(lw.attn_gate.ptr),
                            lw.attn_gate.scales_ptr.?,
                            st.d_gate,
                            lw.attn_gate.n_rows,
                            null,
                            null,
                            null,
                            0,
                            B,
                            lw.attn_qkv.n_cols,
                        ));
                        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(@alignCast(lw.ssm_alpha.ptr)),
                            st.d_k,
                            lw.ssm_alpha.n_rows,
                            @ptrCast(@alignCast(lw.ssm_beta.ptr)),
                            st.d_v,
                            lw.ssm_beta.n_rows,
                            null,
                            null,
                            0,
                            null,
                            null,
                            0,
                            B,
                            lw.ssm_alpha.n_cols,
                        ));
                    } else {
                        try linearDecode(st, lw.attn_qkv, xq, sub_f32, st.d_q_full, B, 0);
                        try linearDecode(st, lw.attn_gate, xq, sub_f32, st.d_gate, B, 0);
                        try linearDecode(st, lw.ssm_alpha, xq, sub_f32, st.d_k, B, 0);
                        try linearDecode(st, lw.ssm_beta, xq, sub_f32, st.d_v, B, 0);
                    }

                    try cuda.check(cuda.c.orlm_gdn_conv1d_silu_batched(
                        st.cuda_ctx,
                        st.d_q_full,
                        lw.ssm_conv1d,
                        @ptrCast(slot.convPtrSlot(0, lw.recr_idx)),
                        slot.slot_stride,
                        st.d_q_rot,
                        B,
                        conv_dim,
                        @intCast(self.cfg.ssm_conv_kernel),
                        meta,
                    ));
                    try cuda.check(cuda.c.orlm_gdn_decode_fused_batched(
                        st.cuda_ctx,
                        st.d_q_rot,
                        st.d_gate,
                        st.d_k,
                        st.d_v,
                        lw.ssm_dt_bias,
                        lw.ssm_a,
                        lw.ssm_norm,
                        @ptrCast(slot.ssmPtrSlot(0, lw.recr_idx)),
                        slot.slot_stride,
                        st.d_attn_out,
                        if (need_q8) st.d_x_q8_1 else null,
                        B,
                        h_k,
                        h_v,
                        d_state,
                        eps,
                        self.gdn_head_grouped,
                        gate_sigmoid,
                        meta,
                    ));
                    try linearDecode(st, lw.ssm_out, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, B, 0);
                } else {
                    const xq = if (need_q8) st.d_x_q8_1 else null;
                    const fused_qkv_bf16 = (lw.attn_q.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.attn_k.qtype == cuda.c.ORLM_TYPE_BF16 and
                        lw.attn_v.qtype == cuda.c.ORLM_TYPE_BF16 and
                        (!lw.qsa.present or lw.qsa.index_qk_proj.qtype == cuda.c.ORLM_TYPE_BF16) and
                        (lw.attn_q.n_cols & 511) == 0);
                    const fused_qkv_fp8 = (lw.attn_q.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                        lw.attn_k.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                        lw.attn_v.qtype == cuda.c.ORLM_TYPE_FP8_B128 and
                        (lw.attn_q.n_cols & 511) == 0);

                    if (fused_qkv_bf16) {
                        try cuda.check(cuda.c.orlm_bf16_gemv_multi4(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(@alignCast(lw.attn_q.ptr)),
                            st.d_q_full,
                            lw.attn_q.n_rows,
                            @ptrCast(@alignCast(lw.attn_k.ptr)),
                            st.d_k,
                            lw.attn_k.n_rows,
                            @ptrCast(@alignCast(lw.attn_v.ptr)),
                            st.d_v,
                            lw.attn_v.n_rows,
                            if (lw.qsa.present) @ptrCast(@alignCast(lw.qsa.index_qk_proj.ptr)) else null,
                            if (lw.qsa.present) st.d_qsa_qk_raw else null,
                            if (lw.qsa.present) lw.qsa.index_qk_proj.n_rows else 0,
                            B,
                            lw.attn_q.n_cols,
                        ));
                    } else if (fused_qkv_fp8) {
                        try cuda.check(cuda.c.orlm_fp8_b128_gemv_multi3(
                            st.cuda_ctx,
                            sub_f32,
                            @ptrCast(lw.attn_q.ptr),
                            lw.attn_q.scales_ptr.?,
                            st.d_q_full,
                            lw.attn_q.n_rows,
                            @ptrCast(lw.attn_k.ptr),
                            lw.attn_k.scales_ptr.?,
                            st.d_k,
                            lw.attn_k.n_rows,
                            @ptrCast(lw.attn_v.ptr),
                            lw.attn_v.scales_ptr.?,
                            st.d_v,
                            lw.attn_v.n_rows,
                            B,
                            lw.attn_q.n_cols,
                        ));
                    } else {
                        try linearDecode(st, lw.attn_q, xq, sub_f32, st.d_q_full, B, 0);
                        try linearDecode(st, lw.attn_k, xq, sub_f32, st.d_k, B, 0);
                        try linearDecode(st, lw.attn_v, xq, sub_f32, st.d_v, B, 0);
                    }

                    if (lw.qsa.present) {
                        if (!fused_qkv_bf16) {
                            try linearDecode(st, lw.qsa.index_qk_proj, null, sub_f32, st.d_qsa_qk_raw, B, 0);
                        }
                        const idx_heads: i32 = @intCast(self.cfg.indexer_n_heads);
                        const idx_dim: i32 = @intCast(self.cfg.indexer_head_dim);
                        const comp_ratio: i32 = @intCast(self.cfg.indexer_compress_ratio);
                        const block_topk: i32 = @intCast(self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                        const qsa_qk_dim: usize = (self.cfg.indexer_n_heads + 1) * self.cfg.indexer_head_dim;

                        for (seqs, 0..) |sq, b| {
                            const s_id = sq.slot_idx;
                            const pos_b: i32 = @intCast(sq.pos);
                            const qsa_k_ptr = st.qsa_k_comp.?.layerPtrSlot(s_id, lw.qsa.qsa_idx);
                            const pt_b = st.d_page_table + s_id * MAX_PAGES_PER_CTX;

                            try cuda.check(cuda.c.orlm_qsa_index_prep_compress(
                                st.cuda_ctx,
                                st.d_qsa_qk_raw + b * qsa_qk_dim,
                                lw.qsa.q_layernorm,
                                lw.qsa.k_layernorm,
                                st.d_qsa_q_f16,
                                slot.qsaRingPtrSlot(s_id, lw.qsa.qsa_idx),
                                qsa_k_ptr,
                                1,
                                pos_b,
                                null,
                                idx_heads,
                                idx_dim,
                                n_rot,
                                self.cfg.rope_freq_base,
                                eps,
                                comp_ratio,
                                1,
                            ));

                            const do_sparse = (@divTrunc(pos_b + 1, comp_ratio) > block_topk);
                            if (do_sparse) {
                                try cuda.check(cuda.c.orlm_qsa_select_topk(
                                    st.cuda_ctx,
                                    st.d_qsa_q_f16,
                                    qsa_k_ptr,
                                    st.d_qsa_top_blocks,
                                    @ptrCast(@alignCast(st.d_gdn_ws)),
                                    1,
                                    pos_b,
                                    null,
                                    idx_heads,
                                    idx_dim,
                                    comp_ratio,
                                    block_topk,
                                ));
                            }

                            try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                                st.cuda_ctx,
                                st.d_q_full + b * q_full_dim,
                                st.d_k + b * kv_dim,
                                st.d_v + b * kv_dim,
                                lw.attn_q_norm,
                                lw.attn_k_norm,
                                st.d_q_rot + b * q_dim,
                                st.d_gate + b * q_dim,
                                st.main_kv.dev_ptr,
                                @intCast(lw.attn_idx),
                                n_attn_layers,
                                pt_b,
                                1,
                                pos_b,
                                null,
                                n_head,
                                n_kv,
                                head_dim,
                                n_rot,
                                self.cfg.rope_freq_base,
                                eps,
                            ));

                            try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_sparse(
                                st.cuda_ctx,
                                st.d_q_rot + b * q_dim,
                                st.d_gate + b * q_dim,
                                st.main_kv.dev_ptr,
                                @intCast(lw.attn_idx),
                                n_attn_layers,
                                pt_b,
                                st.d_qsa_top_blocks,
                                st.d_attn_out + b * q_dim,
                                st.d_attn_scratch,
                                1,
                                pos_b,
                                null,
                                n_head,
                                n_kv,
                                head_dim,
                                attn_scale,
                                block_topk,
                                comp_ratio,
                                @intFromBool(do_sparse),
                            ));
                        }
                    } else {
                        try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write_batched(
                            st.cuda_ctx,
                            st.d_q_full,
                            st.d_k,
                            st.d_v,
                            lw.attn_q_norm,
                            lw.attn_k_norm,
                            st.d_q_rot,
                            st.d_gate,
                            st.main_kv.dev_ptr,
                            @intCast(lw.attn_idx),
                            n_attn_layers,
                            st.d_page_table,
                            @intCast(MAX_PAGES_PER_CTX),
                            B,
                            meta,
                            n_head,
                            n_kv,
                            head_dim,
                            n_rot,
                            self.cfg.rope_freq_base,
                            eps,
                        ));
                        try cuda.check(cuda.c.orlm_fp8_paged_attn_decode_batched(
                            st.cuda_ctx,
                            st.d_q_rot,
                            st.d_gate,
                            st.main_kv.dev_ptr,
                            @intCast(lw.attn_idx),
                            n_attn_layers,
                            st.d_page_table,
                            @intCast(MAX_PAGES_PER_CTX),
                            st.d_attn_out,
                            if (need_q8) st.d_x_q8_1 else null,
                            st.d_attn_scratch,
                            B,
                            meta,
                            n_head,
                            n_kv,
                            head_dim,
                            attn_scale,
                        ));
                    }

                    try linearDecode(st, lw.attn_output, if (need_q8) st.d_x_q8_1 else null, st.d_attn_out, st.d_delta, B, 0);
                }

                // Residual Combine + Post-Attention Norm / MoE or Dense FFN (batched M = B)
                if (self.cfg.is_qwen4) {
                    try self.hcCombine(st, lw.attn_hc, st.d_x_cur, st.d_delta, st.d_x_norm, lw.mlp_hc.hc_norm, st.d_x_norm, B, false);
                    try self.hcMix(st, lw.mlp_hc, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, true);
                    try self.runMoeBlock(st, lw.moe, st.d_hc_sub, st.d_hc_sub_f16, B, false);
                    const fuse_next_attn_norm = ((il + 1 < st.layer_end) and !(self.ple.present and @as(i32, @intCast(il + 1)) == self.cfg.ple_layer_id));
                    try self.hcCombine(
                        st,
                        lw.mlp_hc,
                        st.d_x_cur,
                        st.d_delta,
                        st.d_x_norm,
                        if (fuse_next_attn_norm) self.layers[il + 1].attn_hc.hc_norm else null,
                        if (fuse_next_attn_norm) st.d_x_norm else null,
                        B,
                        false,
                    );
                    h_norm_ready = fuse_next_attn_norm;
                } else {
                    try cuda.check(cuda.c.orlm_add_rmsnorm(
                        st.cuda_ctx,
                        st.d_x_cur,
                        st.d_delta,
                        lw.post_attn_norm,
                        st.d_x_norm,
                        null,
                        if (need_q8) st.d_x_q8_1 else null,
                        B,
                        n_embd,
                        eps,
                    ));
                    if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
                        try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                            st.cuda_ctx,
                            @ptrCast(lw.ffn_gate.ptr),
                            lw.ffn_gate.scales_ptr.?,
                            @ptrCast(lw.ffn_up.ptr),
                            lw.ffn_up.scales_ptr.?,
                            st.d_x_norm,
                            st.d_ffn_gate,
                            B,
                            n_ff,
                            n_embd,
                        ));
                        try linearDecode(st, lw.ffn_down, null, st.d_ffn_gate, st.d_x_cur, B, 1);
                    } else {
                        const fused_rc = cuda.c.orlm_qgemv_gate_up_swiglu(
                            st.cuda_ctx,
                            lw.ffn_gate.ptr,
                            lw.ffn_gate.qtype,
                            lw.ffn_up.ptr,
                            lw.ffn_up.qtype,
                            st.d_x_q8_1,
                            st.d_x_norm,
                            st.d_ffn_gate,
                            st.d_ffn_q8_1,
                            B,
                            n_ff,
                            n_embd,
                        );
                        if (fused_rc == 1) {
                            try linearDecode(st, lw.ffn_gate, st.d_x_q8_1, st.d_x_norm, st.d_ffn_gate, B, 0);
                            try linearDecode(st, lw.ffn_up, st.d_x_q8_1, st.d_x_norm, st.d_ffn_up, B, 0);
                            try cuda.check(cuda.c.orlm_swiglu(st.cuda_ctx, st.d_ffn_gate, st.d_ffn_up, st.d_ffn_gate, null, st.d_ffn_q8_1, B, n_ff));
                        } else {
                            try cuda.check(fused_rc);
                        }
                        try linearDecode(st, lw.ffn_down, st.d_ffn_q8_1, st.d_ffn_gate, st.d_x_cur, B, 1);
                    }
                }
            }

            if (st.is_last) {
                if (self.cfg.is_qwen4) {
                    try self.hcMix(st, self.trunk_hc_mixer, st.d_x_cur, st.d_x_norm, st.d_hc_sub, null, B, false, false);
                    try linearDecode(st, self.output_lm_head, null, st.d_hc_sub, st.d_logits, B, 0);
                } else {
                    try cuda.check(cuda.c.orlm_rmsnorm(st.cuda_ctx, st.d_x_cur, self.output_norm.?, st.d_x_norm, null, null, B, n_embd, eps));
                    if (self.output_lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and self.output_lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                        try cuda.check(cuda.c.orlm_quantize_q8_1(st.cuda_ctx, st.d_x_norm, st.d_x_q8_1, B, n_embd));
                    }
                    try linearDecode(st, self.output_lm_head, st.d_x_q8_1, st.d_x_norm, st.d_logits, B, 0);
                }
            }

            if (s_idx + 1 < self.stages.len) {
                const nxt = &self.stages[s_idx + 1];
                try cuda.p2pCopy(nxt.cuda_ctx, @ptrCast(nxt.d_x_cur), st.cuda_ctx, @ptrCast(st.d_x_cur), B_usize * hc_dim * @sizeOf(f32));
            }
        }
    }

    /// Acquire context, run chunked prefill, and emit token 0 for a Continuous Batching sequence.
    pub fn beginSeq(
        self: *Engine,
        prompt_tokens: []const i32,
        salt_opt: ?[]const u8,
        prefer_slot0: bool,
        allow_mtp: bool,
        sp: sampler.SamplingParams,
        stop_ids: []const i32,
        on_token_ctx: ?*anyopaque,
        on_token_fn: ?*const fn (ctx: ?*anyopaque, tok_id: i32) bool,
        out_tokens: *std.ArrayList(i32),
    ) !ActiveSeq {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        const last_st = &self.stages[self.stages.len - 1];
        cuda.bindThread(self.stages[0].cuda_ctx);

        var stats = GenerateStats{ .prompt_tokens = prompt_tokens.len };
        const ev_before = self.salt_mgr.stats.total_evictions;
        const rs_before = self.salt_mgr.stats.total_restores;
        const drs_before = self.salt_mgr.stats.total_disk_restores;
        const t_ctx0 = std.time.microTimestamp();

        const ctx = try self.salt_mgr.acquireForBatch(salt_opt, prompt_tokens, prefer_slot0);
        errdefer self.salt_mgr.finishRequest(ctx);

        const t_ctx1 = std.time.microTimestamp();
        stats.evict_restore_ms = @as(f64, @floatFromInt(t_ctx1 - t_ctx0)) / 1000.0;
        stats.salt_evicted_other = (self.salt_mgr.stats.total_evictions > ev_before);
        stats.salt_restored_from_disk = (self.salt_mgr.stats.total_disk_restores > drs_before);
        stats.salt_restored_from_host = (self.salt_mgr.stats.total_restores > rs_before) and !stats.salt_restored_from_disk;

        const slot_idx = ctx.rs_slot_idx orelse 0;
        const cached_n = try self.salt_mgr.matchPrefixOrReset(ctx, prompt_tokens);
        stats.cached_tokens = cached_n;
        const new_prompt = prompt_tokens[cached_n..];
        stats.prefill_tokens = new_prompt.len;

        const max_kv_tokens = self.maxContextTokens();
        if (prompt_tokens.len + MAX_VERIFY_M + 1 > max_kv_tokens) {
            return error.ContextLengthExceeded;
        }
        const eff_max_tokens: usize = @min(sp.max_tokens, max_kv_tokens - prompt_tokens.len - MAX_VERIFY_M);

        if (!allow_mtp or slot_idx != 0) {
            ctx.mtp_valid = false;
        }
        const do_mtp = self.use_mtp and allow_mtp and slot_idx == 0 and ctx.mtp_valid;

        const init_pages_tokens = @min(max_kv_tokens, prompt_tokens.len + MAX_VERIFY_M + 16);
        try self.salt_mgr.ensurePagesForTokens(ctx, init_pages_tokens);
        try self.uploadPageTable(ctx);

        const last_slot = &last_st.rs_slot;
        const hc_dim: usize = self.cfg.hcDim();
        const row_bytes = hc_dim * @sizeOf(f32);
        var smpl = sampler.Sampler.init(sp.seed);

        var ckpt_target_pos: usize = 0;
        if (salt_opt != null and prompt_tokens.len >= 64) {
            const search_start = if (prompt_tokens.len > 24) prompt_tokens.len - 24 else 0;
            var p_idx = prompt_tokens.len - 1;
            while (p_idx > search_start) {
                p_idx -= 1;
                if (prompt_tokens[p_idx] == 248046) {
                    const cand = p_idx + 1;
                    if (cand > cached_n and cand < prompt_tokens.len) ckpt_target_pos = cand;
                    break;
                }
            }
        }

        const t_pre0 = std.time.microTimestamp();
        var off: usize = 0;
        while (off < new_prompt.len) {
            const pos_start = cached_n + off;
            var chunk_len: usize = @min(MAX_PREFILL_CHUNK, new_prompt.len - off);
            if (ckpt_target_pos > pos_start and pos_start + chunk_len > ckpt_target_pos) {
                chunk_len = ckpt_target_pos - pos_start;
            }
            const is_last_chunk = (off + chunk_len == new_prompt.len);
            const chunk_toks = new_prompt[off .. off + chunk_len];

            try self.forwardTrunk(ctx, chunk_toks, pos_start, if (is_last_chunk) 1 else 0, do_mtp, 0, 0, 0);
            try ctx.tokens.appendSlice(chunk_toks);

            if (do_mtp) {
                if (pos_start == 0) {
                    if (chunk_len > 1) {
                        try self.forwardMtp(chunk_toks[1..chunk_len], null, last_st.d_h_nextn_batch, 0, null, false, null, false, false, null, true);
                    }
                } else {
                    try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_h), @ptrCast(last_slot.hNextnPtr()), row_bytes);
                    if (chunk_len > 1) {
                        try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_st.d_mtp_h + hc_dim), @ptrCast(last_st.d_h_nextn_batch), (chunk_len - 1) * row_bytes);
                    }
                    try self.forwardMtp(chunk_toks, null, last_st.d_mtp_h, pos_start - 1, null, false, null, false, false, null, true);
                }
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.hNextnPtr()), @ptrCast(last_st.d_h_nextn_batch + (chunk_len - 1) * hc_dim), row_bytes);
            }

            off += chunk_len;
            if (ckpt_target_pos > 0 and cached_n + off == ckpt_target_pos) {
                try self.salt_mgr.saveRecurrentCheckpoint(ctx, ckpt_target_pos);
            }
        }

        const cur_tok = try self.sampleFromDevLogits(&smpl, sp, 0);
        try cuda.sync(last_st.cuda_ctx);
        const t_pre1 = std.time.microTimestamp();
        stats.prefill_ms = @as(f64, @floatFromInt(t_pre1 - t_pre0)) / 1000.0;

        var seq = ActiveSeq{
            .ctx = ctx,
            .slot_idx = slot_idx,
            .smpl = smpl,
            .sp = sp,
            .eff_max_tokens = eff_max_tokens,
            .cur_pos = prompt_tokens.len,
            .cur_tok = cur_tok,
            .t_dec0 = std.time.microTimestamp(),
            .mtp_active = do_mtp,
            .mtp_ctrl = adaptive_mtp.AdaptiveMtpController.init(self.adaptive_mtp_enabled, self.mtp_draft_n, self.cfg.is_qwen4),
            .stats = stats,
            .on_token_ctx = on_token_ctx,
            .on_token_fn = on_token_fn,
            .out_tokens = out_tokens,
        };
        const ns = @min(stop_ids.len, seq.stop_ids.len);
        for (0..ns) |k| seq.stop_ids[k] = stop_ids[k];
        seq.n_stops = ns;

        if (eff_max_tokens == 0) {
            seq.finished = true;
            return seq;
        }
        try out_tokens.append(cur_tok);
        seq.stats.generated_tokens = 1;
        if (on_token_fn) |cb| {
            if (!cb(on_token_ctx, cur_tok)) {
                seq.finished = true;
                return seq;
            }
        }
        if (isStopToken(cur_tok, seq.stopsSlice()) or seq.stats.generated_tokens >= eff_max_tokens) {
            seq.finished = true;
        }
        return seq;
    }

    pub fn flushSeqPending(self: *Engine, seq: *ActiveSeq) !void {
        if (seq.pending_replay_n > 0) {
            try self.flushGdnPendingAll(seq.pending_replay_n, seq.gdn_pend_phase);
            seq.pending_replay_n = 0;
        }
        seq.mtp_active = false;
        seq.ctx.mtp_valid = false;
        seq.have_prefetched_draft0 = false;
    }

    /// Execute ONE iteration for a single active sequence (100% CUDA Graph + Adaptive MTP fast path when mtp_active!).
    pub fn stepSingleSeq(self: *Engine, seq: *ActiveSeq) !void {
        if (seq.finished or seq.stats.generated_tokens >= seq.eff_max_tokens) {
            seq.finished = true;
            return;
        }
        const last_st = &self.stages[self.stages.len - 1];
        const last_slot = &last_st.rs_slot;
        const hc_dim: usize = self.cfg.hcDim();
        const row_bytes = hc_dim * @sizeOf(f32);
        const max_kv_tokens = self.maxContextTokens();
        const rem = seq.eff_max_tokens - seq.stats.generated_tokens;

        const need_pos = seq.cur_pos + MAX_VERIFY_M + 1;
        if (need_pos > seq.ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
            const prev_pages = seq.ctx.main_pages.items.len;
            const grow_to = @min(max_kv_tokens, need_pos + 64);
            try self.salt_mgr.ensurePagesForTokens(seq.ctx, grow_to);
            try self.uploadPageTableFrom(seq.ctx, prev_pages);
        }

        if (seq.mtp_active and rem >= 2) {
            const n_draft: usize = seq.mtp_ctrl.nextDraft(rem - 1);
            var verify_toks: [MAX_VERIFY_M]i32 = undefined;
            verify_toks[0] = seq.cur_tok;
            const use_gpu_draft = (self.mtp_token_embd != null);
            const dummy_one = [_]i32{0};
            const mtp_qsa_idx: usize = last_st.qsa_count;
            const is_greedy = (seq.sp.temperature <= 0.0 or seq.sp.top_k == 1);

            if (seq.have_prefetched_draft0) {
                if (!use_gpu_draft) verify_toks[1] = seq.prefetched_draft0;
                seq.have_prefetched_draft0 = false;
            } else {
                const tok0 = [_]i32{seq.cur_tok};
                try self.forwardMtp(
                    &tok0,
                    null,
                    last_slot.hNextnPtr(),
                    seq.cur_pos - 1,
                    null,
                    false,
                    last_st.d_mtp_h_draft,
                    true,
                    true,
                    if (use_gpu_draft) last_st.d_mtp_draft_ids else null,
                    true,
                );
                if (!use_gpu_draft) verify_toks[1] = try self.argmaxLastStage(0);
            }

            if (n_draft > 1) {
                const can_mtp_draft_graph = self.use_cuda_graph and
                    !self.prof_enabled and
                    use_gpu_draft and
                    (seq.cur_pos + n_draft <= MAX_GRAPH_POS);
                if (can_mtp_draft_graph) {
                    cuda.bindThread(last_st.cuda_ctx);
                    last_st.h_step_params[2] = @intCast(seq.cur_pos - 1);
                    try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 2), @ptrCast(last_st.h_step_params + 2), @sizeOf(i32));
                    const mtp_is_sparse = self.cfg.hasQsa() and
                        ((seq.cur_pos + n_draft - 1) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                    const gslot = &last_st.mtp_draft_graphs[n_draft][@intFromBool(mtp_is_sparse)];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(last_st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        if (self.cfg.hasQsa()) {
                            try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)), @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)), last_slot.qsa_ring_layer_bytes);
                        }
                        for (1..n_draft) |d| {
                            try self.forwardMtp(&dummy_one, last_st.d_mtp_draft_ids + (d - 1), last_st.d_mtp_h_draft, d, last_st.d_step_params + 2, mtp_is_sparse, last_st.d_mtp_h_draft, true, true, last_st.d_mtp_draft_ids + d, true);
                        }
                        if (self.cfg.hasQsa()) {
                            try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)), @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)), last_slot.qsa_ring_layer_bytes);
                        }
                        ended = true;
                        try cuda.graphEnd(last_st.cuda_ctx, g);
                        gslot.* = g;
                    }
                    try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
                } else {
                    if (self.cfg.hasQsa()) {
                        try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)), @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)), last_slot.qsa_ring_layer_bytes);
                    }
                    for (1..n_draft) |d| {
                        if (use_gpu_draft) {
                            try self.forwardMtp(&dummy_one, last_st.d_mtp_draft_ids + (d - 1), last_st.d_mtp_h_draft, seq.cur_pos - 1 + d, null, false, last_st.d_mtp_h_draft, true, true, last_st.d_mtp_draft_ids + d, true);
                        } else {
                            const tok_arr = [_]i32{verify_toks[d]};
                            try self.forwardMtp(&tok_arr, null, last_st.d_mtp_h_draft, seq.cur_pos - 1 + d, null, false, last_st.d_mtp_h_draft, true, true, null, true);
                            verify_toks[1 + d] = try self.argmaxLastStage(0);
                        }
                    }
                    if (self.cfg.hasQsa()) {
                        try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.qsaRingPtr(mtp_qsa_idx)), @ptrCast(last_slot.qsaRingBakPtr(mtp_qsa_idx)), last_slot.qsa_ring_layer_bytes);
                    }
                }
            }
            if (use_gpu_draft) {
                cuda.bindThread(last_st.cuda_ctx);
                try cuda.d2h(last_st.cuda_ctx, @ptrCast(&verify_toks[1]), @ptrCast(last_st.d_mtp_draft_ids), n_draft * @sizeOf(i32));
            }
            seq.stats.draft_total += n_draft;

            const m_ver = 1 + n_draft;
            try self.forwardTrunk(seq.ctx, verify_toks[0..m_ver], seq.cur_pos, m_ver, true, seq.pending_replay_n, 1, seq.gdn_pend_phase);
            seq.gdn_pend_phase ^= 1;

            var n_acc_draft: usize = 0;
            var bonus_tok: i32 = 0;
            if (is_greedy) {
                cuda.bindThread(last_st.cuda_ctx);
                try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits, last_st.d_argmax_out, @intCast(m_ver), @intCast(self.cfg.vocab_size)));
                var target_preds: [MAX_VERIFY_M]i32 = undefined;
                try cuda.d2h(last_st.cuda_ctx, @ptrCast(&target_preds), @ptrCast(last_st.d_argmax_out), m_ver * @sizeOf(i32));
                while (n_acc_draft < n_draft) : (n_acc_draft += 1) {
                    if (target_preds[n_acc_draft] != verify_toks[1 + n_acc_draft]) break;
                }
                bonus_tok = target_preds[n_acc_draft];
            } else {
                const vocab = self.cfg.vocab_size;
                var rejected = false;
                for (0..n_draft) |k| {
                    try cuda.d2h(last_st.cuda_ctx, @ptrCast(self.h_logits.ptr), @ptrCast(last_st.d_logits + k * vocab), vocab * @sizeOf(f32));
                    const res = try seq.smpl.verifyDraftOrResample(self.allocator, self.h_logits, verify_toks[1 + k], seq.sp);
                    if (res.accepted) {
                        n_acc_draft += 1;
                    } else {
                        bonus_tok = res.token;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) bonus_tok = try self.sampleFromDevLogits(&seq.smpl, seq.sp, n_draft);
            }
            seq.stats.draft_accepted += n_acc_draft;
            seq.mtp_ctrl.observe(n_draft, n_acc_draft);

            var stopped = false;
            var commit_acc: usize = 0;
            for (0..n_acc_draft) |a| {
                const t_id = verify_toks[1 + a];
                try seq.out_tokens.append(t_id);
                seq.stats.generated_tokens += 1;
                if (seq.on_token_fn) |cb| {
                    if (!cb(seq.on_token_ctx, t_id)) {
                        stopped = true;
                        commit_acc = a;
                        break;
                    }
                }
                if (isStopToken(t_id, seq.stopsSlice()) or seq.stats.generated_tokens >= seq.eff_max_tokens) {
                    stopped = true;
                    commit_acc = a;
                    break;
                }
                commit_acc = a + 1;
            }
            if (!stopped) {
                commit_acc = n_acc_draft;
                try seq.out_tokens.append(bonus_tok);
                seq.stats.generated_tokens += 1;
                if (seq.on_token_fn) |cb| {
                    if (!cb(seq.on_token_ctx, bonus_tok)) stopped = true;
                }
                if (isStopToken(bonus_tok, seq.stopsSlice()) or seq.stats.generated_tokens >= seq.eff_max_tokens) {
                    stopped = true;
                }
            }

            const n_committed = 1 + commit_acc;
            try self.commitSpeculativeStatesAll(seq.cur_pos, @intCast(n_committed));
            seq.pending_replay_n = @intCast(n_committed);
            try seq.ctx.tokens.appendSlice(verify_toks[0..n_committed]);
            try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.hNextnPtr()), @ptrCast(last_st.d_h_nextn_batch + commit_acc * hc_dim), row_bytes);

            const next_rem = seq.eff_max_tokens - seq.stats.generated_tokens;
            if (!stopped and next_rem >= 2) {
                var ext_toks: [MAX_VERIFY_M]i32 = undefined;
                for (0..commit_acc) |a| ext_toks[a] = verify_toks[1 + a];
                ext_toks[commit_acc] = bonus_tok;
                const can_mtp_ext_graph = self.use_cuda_graph and
                    !self.prof_enabled and
                    use_gpu_draft and
                    (seq.cur_pos + n_committed <= MAX_GRAPH_POS);
                if (can_mtp_ext_graph) {
                    cuda.bindThread(last_st.cuda_ctx);
                    for (0..n_committed) |k| last_st.h_step_params[4 + k] = ext_toks[k];
                    try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_tok_ids), @ptrCast(last_st.h_step_params + 4), n_committed * @sizeOf(i32));
                    last_st.h_step_params[3] = @intCast(seq.cur_pos);
                    try cuda.h2d(last_st.cuda_ctx, @ptrCast(last_st.d_step_params + 3), @ptrCast(last_st.h_step_params + 3), @sizeOf(i32));
                    const ext_is_sparse = self.cfg.hasQsa() and
                        ((seq.cur_pos + n_committed) / self.cfg.indexer_compress_ratio > self.cfg.indexer_budget / self.cfg.indexer_compress_ratio);
                    const gslot = &last_st.mtp_extend_graphs[n_committed][@intFromBool(ext_is_sparse)];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(last_st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        try self.forwardMtp(ext_toks[0..n_committed], last_st.d_tok_ids, last_st.d_h_nextn_batch, 0, last_st.d_step_params + 3, ext_is_sparse, last_st.d_mtp_h_draft, true, true, last_st.d_mtp_draft_ids, true);
                        ended = true;
                        try cuda.graphEnd(last_st.cuda_ctx, g);
                        gslot.* = g;
                    }
                    try cuda.graphLaunch(last_st.cuda_ctx, gslot.*.?);
                } else {
                    try self.forwardMtp(ext_toks[0..n_committed], null, last_st.d_h_nextn_batch, seq.cur_pos, null, false, last_st.d_mtp_h_draft, true, true, if (use_gpu_draft) last_st.d_mtp_draft_ids else null, true);
                    if (!use_gpu_draft) seq.prefetched_draft0 = try self.argmaxLastStage(0);
                }
                seq.have_prefetched_draft0 = true;
            } else if (commit_acc > 0) {
                try self.forwardMtp(verify_toks[1 .. 1 + commit_acc], null, last_st.d_h_nextn_batch, seq.cur_pos, null, false, null, false, false, null, true);
            }

            seq.cur_pos += n_committed;
            seq.cur_tok = bonus_tok;
            if (stopped) seq.finished = true;
        } else {
            const tok_arr = [_]i32{seq.cur_tok};
            const save_mtp = seq.mtp_active and seq.slot_idx == 0;
            try self.forwardTrunk(seq.ctx, &tok_arr, seq.cur_pos, 1, save_mtp, seq.pending_replay_n, 0, seq.gdn_pend_phase);
            seq.pending_replay_n = 0;

            if (save_mtp) {
                if (!seq.have_prefetched_draft0) {
                    try self.forwardMtp(&tok_arr, null, last_slot.hNextnPtr(), seq.cur_pos - 1, null, false, null, false, false, null, true);
                }
                seq.have_prefetched_draft0 = false;
                try cuda.d2d(last_st.cuda_ctx, @ptrCast(last_slot.hNextnPtr()), @ptrCast(last_st.d_h_nextn_batch), row_bytes);
            }

            try seq.ctx.tokens.append(seq.cur_tok);
            seq.cur_pos += 1;

            const next_tok = try self.sampleFromDevLogits(&seq.smpl, seq.sp, 0);
            try seq.out_tokens.append(next_tok);
            seq.stats.generated_tokens += 1;
            seq.cur_tok = next_tok;

            if (seq.on_token_fn) |cb| {
                if (!cb(seq.on_token_ctx, next_tok)) {
                    seq.finished = true;
                    return;
                }
            }
            if (isStopToken(next_tok, seq.stopsSlice()) or seq.stats.generated_tokens >= seq.eff_max_tokens) {
                seq.finished = true;
            }
        }
    }

    /// Execute ONE batched decode iteration across `B >= 2` concurrent active sequences!
    pub fn stepBatchedSeqs(self: *Engine, seqs: []ActiveSeq) !void {
        const B = seqs.len;
        const max_kv_tokens = self.maxContextTokens();
        var inputs: [MAX_BATCH]BatchedSeqInput = undefined;
        var all_greedy = true;

        for (seqs, 0..) |*seq, b| {
            if (seq.pending_replay_n > 0 or seq.mtp_active) {
                try self.flushSeqPending(seq);
            }
            const need_pos = seq.cur_pos + 2;
            if (need_pos > seq.ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
                const prev_pages = seq.ctx.main_pages.items.len;
                const grow_to = @min(max_kv_tokens, need_pos + 64);
                try self.salt_mgr.ensurePagesForTokens(seq.ctx, grow_to);
                try self.uploadPageTableFrom(seq.ctx, prev_pages);
            }
            inputs[b] = .{
                .ctx = seq.ctx,
                .slot_idx = seq.slot_idx,
                .token = seq.cur_tok,
                .pos = seq.cur_pos,
            };
            if (!(seq.sp.temperature <= 0.0 or seq.sp.top_k == 1)) {
                all_greedy = false;
            }
        }

        try self.forwardTrunkBatched(inputs[0..B]);

        var next_toks: [MAX_BATCH]i32 = undefined;
        const last_st = &self.stages[self.stages.len - 1];
        if (all_greedy) {
            cuda.bindThread(last_st.cuda_ctx);
            try cuda.check(cuda.c.orlm_argmax_f32(last_st.cuda_ctx, last_st.d_logits, last_st.d_argmax_out, @intCast(B), @intCast(self.cfg.vocab_size)));
            try cuda.d2h(last_st.cuda_ctx, @ptrCast(&next_toks), @ptrCast(last_st.d_argmax_out), B * @sizeOf(i32));
        } else {
            for (seqs, 0..) |*seq, b| {
                next_toks[b] = try self.sampleFromDevLogits(&seq.smpl, seq.sp, b);
            }
        }

        for (seqs, 0..) |*seq, b| {
            try seq.ctx.tokens.append(seq.cur_tok);
            seq.cur_pos += 1;

            const nt = next_toks[b];
            try seq.out_tokens.append(nt);
            seq.stats.generated_tokens += 1;
            seq.cur_tok = nt;

            if (seq.on_token_fn) |cb| {
                if (!cb(seq.on_token_ctx, nt)) {
                    seq.finished = true;
                    continue;
                }
            }
            if (isStopToken(nt, seq.stopsSlice()) or seq.stats.generated_tokens >= seq.eff_max_tokens) {
                seq.finished = true;
            }
        }
    }

    pub fn retireSeq(self: *Engine, seq: *ActiveSeq) void {
        if (seq.pending_replay_n > 0) {
            self.flushGdnPendingAll(seq.pending_replay_n, seq.gdn_pend_phase) catch {};
            seq.pending_replay_n = 0;
        }
        for (self.stages) |*st| cuda.sync(st.cuda_ctx) catch {};
        const t_dec1 = std.time.microTimestamp();
        if (seq.stats.generated_tokens > 1) {
            seq.stats.decode_ms = @as(f64, @floatFromInt(t_dec1 - seq.t_dec0)) / 1000.0;
        }
        if (seq.stats.draft_total > 0) {
            seq.stats.last_mtp_draft = seq.mtp_ctrl.cur_draft;
            seq.stats.avg_mtp_draft = seq.mtp_ctrl.avgDraftLen();
        }
        self.salt_mgr.finishRequest(seq.ctx);
    }
};
