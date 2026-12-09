const std = @import("std");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const cuda = @import("cuda_ffi.zig");
const kv_pool = @import("kv_pool.zig");
const salt_cache = @import("salt_cache.zig");
const sampler = @import("sampler.zig");

pub const MAX_PREFILL_CHUNK: usize = 1024;
pub const MAX_MTP_DRAFT: usize = 3;
pub const MAX_VERIFY_M: usize = 1 + MAX_MTP_DRAFT; // 4
pub const MAX_PAGES_PER_CTX: usize = 24576; // 393,216 tokens

pub const GpuTensor = struct {
    ptr: *anyopaque,
    scales_ptr: ?[*]const f32 = null, // non-null for ORLM_TYPE_FP8_B128!
    qtype: c_int,
    n_rows: i32, // output dim N
    n_cols: i32, // input dim K
};

pub const LayerWeights = struct {
    is_recurrent: bool,
    attn_idx: usize,
    recr_idx: usize,

    attn_norm: [*]const f32,
    post_attn_norm: [*]const f32,

    // Full attention weights
    attn_q: GpuTensor = undefined,
    attn_k: GpuTensor = undefined,
    attn_v: GpuTensor = undefined,
    attn_output: GpuTensor = undefined,
    attn_q_norm: [*]const f32 = undefined,
    attn_k_norm: [*]const f32 = undefined,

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

    // Dense SwiGLU FFN
    ffn_gate: GpuTensor = undefined,
    ffn_up: GpuTensor = undefined,
    ffn_down: GpuTensor = undefined,
};

pub const MtpWeights = struct {
    present: bool = false,
    enorm: [*]const f32 = undefined,
    hnorm: [*]const f32 = undefined,
    eh_proj: GpuTensor = undefined,
    shared_head_norm: [*]const f32 = undefined,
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
    salt_evicted_other: bool = false,
    salt_restored_from_host: bool = false,
    salt_restored_from_disk: bool = false,
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    cfg: gguf.ModelConfig,
    cuda_ctx: *cuda.CudaCtx,
    gdn_head_grouped: c_int, // 0 = GGUF (h % H_k), 1 = Official Safetensors (h / (H_v/H_k))
    is_fp8_model: bool,

    // Contiguous GPU VRAM slab for all model weights
    weights_dev: [*]u8,
    weights_bytes: usize,

    // Optional Host-RAM BF16 embedding table (saves 2.37 GiB VRAM on 32GB V100 for Qwen3.8-27B-FP8!)
    host_embed_bf16: ?[]const u8 = null,
    h_embed_scratch: []f32,

    token_embd: ?GpuTensor = null,
    output_norm: [*]const f32,
    output_lm_head: GpuTensor,
    layers: []LayerWeights,
    mtp: MtpWeights,

    // Paged FP8 KV pools + Recurrent state slots + Salt Context Manager
    main_kv: kv_pool.PagedKvPool,
    mtp_kv: ?kv_pool.PagedKvPool,
    rs_slots: []kv_pool.RecurrentSlot,
    salt_mgr: salt_cache.SaltContextManager,

    // Scratch buffers in GPU VRAM
    scratch_base: [*]u8,
    scratch_bytes: usize,
    d_tok_ids: [*]i32,
    d_page_table: [*]i32,
    d_mtp_page_table: [*]i32,
    d_x_cur: [*]f32,
    d_x_norm: [*]f32,
    d_x_f16: *anyopaque,
    d_x_q8_1: *anyopaque,
    d_ffn_q8_1: *anyopaque,
    d_q_full: [*]f32,
    d_q_rot: [*]f32,
    d_gate: [*]f32,
    d_k: [*]f32,
    d_v: [*]f32,
    d_attn_out: [*]f32,
    d_attn_out_f16: *anyopaque,
    d_delta: [*]f32,
    d_ffn_gate: [*]f32,
    d_ffn_up: [*]f32,
    d_h_nextn_batch: [*]f32,
    d_mtp_embd: [*]f32,
    d_mtp_h: [*]f32,
    d_mtp_concat_f32: [*]f32,
    d_mtp_concat_f16: *anyopaque,
    d_mtp_concat_q8: *anyopaque,
    d_attn_scratch: [*]f32,
    d_gdn_ws: *anyopaque,
    d_gdn_ws_bytes: usize,
    d_deq_f16: [2]*anyopaque,
    d_logits: [*]f32,
    d_argmax_out: [*]i32,
    d_tmp_qkv_save: [*]f32,

    h_logits: []f32,
    use_mtp: bool,

    pub const InitOptions = struct {
        device_id: i32 = 0,
        kv_pages: usize = 19500, // auto-clamped to free VRAM!
        host_ram_gb: usize = 28,
        max_contexts: usize = 10, // per-node max active salted sessions (LRU purge beyond cap!)
        spill_dir: []const u8 = "/opt/orlm/spill",
        enable_mtp: bool = true,
        fp8_lm_head: bool = true, // quantize BF16 lm_head -> FP8 block-128 on load (saves 1.2 GiB VRAM & 2x faster!)
    };

    /// Initialize Engine from Official HuggingFace / ModelScope FP8 Safetensors directory (`Qwen/Qwen3.8-27B-FP8`)!
    pub fn initFromSafetensors(allocator: std.mem.Allocator, st: *const safetensors.SafetensorsDir, opts: InitOptions) !*Engine {
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);

        const cfg = st.config;
        const cuda_ctx = try cuda.init(opts.device_id);
        errdefer cuda.destroy(cuda_ctx);

        const n_embd: usize = cfg.embedding_length;
        const n_ff: usize = cfg.feed_forward_length;
        const vocab_size: usize = cfg.vocab_size;

        // Pre-compute exact GPU weight slab size!
        // Note: embed_tokens (2.37 GiB BF16) stays zero-copy in Host RAM mmap!
        // Optional: lm_head BF16 (2.37 GiB) -> FP8 block-128 (1.18 GiB) saves 1.18 GiB VRAM + 2x faster decode!
        const lm_head_t = st.get("lm_head.weight") orelse return error.MissingTensor;
        const embed_t = st.get("model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
        const host_embed_bf16 = st.getBytes(embed_t);

        const has_mtp = opts.enable_mtp and (st.get("mtp.fc.weight") != null);

        // Estimate exact slab size with 256-byte alignment per tensor
        var est_bytes: usize = 64 * 1024 * 1024; // generous alignment padding
        var tit = st.tensors.iterator();
        while (tit.next()) |ent| {
            const name = ent.key_ptr.*;
            const t = ent.value_ptr.*;
            if (std.mem.eql(u8, name, "model.language_model.embed_tokens.weight")) continue;
            if (!has_mtp and std.mem.startsWith(u8, name, "mtp.")) continue;
            if (std.mem.eql(u8, name, "lm_head.weight")) {
                est_bytes += if (opts.fp8_lm_head) (vocab_size * n_embd + (vocab_size / 128) * (n_embd / 128) * 4) else t.nBytes();
                continue;
            }
            if (t.dtype == .bf16 and (std.mem.endsWith(u8, name, "weight_scale_inv") or
                std.mem.endsWith(u8, name, "layernorm.weight") or
                std.mem.endsWith(u8, name, "norm.weight") or
                std.mem.endsWith(u8, name, "A_log") or
                std.mem.endsWith(u8, name, "dt_bias") or
                std.mem.endsWith(u8, name, "conv1d.weight") or
                std.mem.startsWith(u8, name, "mtp.pre_fc_norm")))
            {
                est_bytes += t.nElems() * @sizeOf(f32);
            } else {
                est_bytes += t.nBytes();
            }
        }
        est_bytes = std.mem.alignForward(usize, est_bytes, 4096);

        const weights_raw = try cuda.malloc(est_bytes);
        errdefer cuda.free(weights_raw);
        const weights_dev: [*]u8 = @ptrCast(weights_raw);
        var w_off: usize = 0;

        const Uploader = struct {
            ctx: *cuda.CudaCtx,
            dev: [*]u8,
            off: *usize,
            cap: usize,
            alloc: std.mem.Allocator,
            st_dir: *const safetensors.SafetensorsDir,

            fn pushBytes(u: *@This(), bytes: []const u8) !*anyopaque {
                const a = std.mem.alignForward(usize, u.off.*, 256);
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

            fn pushFp8Proj(u: *@This(), base_name: []const u8) !GpuTensor {
                var wname: [160]u8 = undefined;
                var sname: [160]u8 = undefined;
                const wn = try std.fmt.bufPrint(&wname, "{s}.weight", .{base_name});
                const sn = try std.fmt.bufPrint(&sname, "{s}.weight_scale_inv", .{base_name});
                const wt = u.st_dir.get(wn) orelse {
                    std.debug.print("Missing FP8 tensor: {s}\n", .{wn});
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
                    const wp = try u.pushBytes(u.st_dir.getBytes(wt));
                    return .{
                        .ptr = wp,
                        .scales_ptr = null,
                        .qtype = cuda.c.ORLM_TYPE_BF16,
                        .n_rows = @intCast(wt.shape[0]),
                        .n_cols = @intCast(wt.shape[1]),
                    };
                }
                return error.UnsupportedDtype;
            }
        };

        var up = Uploader{
            .ctx = cuda_ctx,
            .dev = weights_dev,
            .off = &w_off,
            .cap = est_bytes,
            .alloc = allocator,
            .st_dir = st,
        };

        // Upload output_norm (+1.0 GemmaRMSNorm) & lm_head
        const output_norm = try up.pushF32Vec("model.language_model.norm.weight", true, false);
        const output_lm_head: GpuTensor = if (opts.fp8_lm_head and lm_head_t.dtype == .bf16) blk: {
            const q = try safetensors.SafetensorsDir.quantizeBf16ToFp8B128(allocator, st.getBytes(lm_head_t), vocab_size, n_embd);
            defer allocator.free(q.fp8);
            defer allocator.free(q.scales);
            const wp = try up.pushBytes(q.fp8);
            const sp = try up.pushBytes(std.mem.sliceAsBytes(q.scales));
            break :blk .{
                .ptr = wp,
                .scales_ptr = @ptrCast(@alignCast(sp)),
                .qtype = cuda.c.ORLM_TYPE_FP8_B128,
                .n_rows = @intCast(vocab_size),
                .n_cols = @intCast(n_embd),
            };
        } else blk: {
            const wp = try up.pushBytes(st.getBytes(lm_head_t));
            break :blk .{
                .ptr = wp,
                .scales_ptr = null,
                .qtype = cuda.c.ORLM_TYPE_BF16,
                .n_rows = @intCast(vocab_size),
                .n_cols = @intCast(n_embd),
            };
        };

        // Upload all 64 trunk layers!
        const layers = try allocator.alloc(LayerWeights, cfg.block_count);
        errdefer allocator.free(layers);

        var nb: [160]u8 = undefined;
        var attn_cnt: usize = 0;
        var recr_cnt: usize = 0;
        for (0..cfg.block_count) |il| {
            const is_recr = cfg.isRecurrent(@intCast(il));
            var lw = LayerWeights{
                .is_recurrent = is_recr,
                .attn_idx = attn_cnt,
                .recr_idx = recr_cnt,
                .attn_norm = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{il}), true, false),
                .post_attn_norm = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{il}), true, false),
            };
            if (is_recr) {
                recr_cnt += 1;
                lw.attn_qkv = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{il}));
                lw.attn_gate = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{il}));
                lw.ssm_alpha = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a", .{il}));
                lw.ssm_beta = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b", .{il}));
                lw.ssm_conv1d = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{il}), false, false);
                lw.ssm_dt_bias = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{il}), false, false);
                lw.ssm_a = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{il}), false, true);
                // linear_attn.norm is standard RMSNormGated (NO +1.0!)
                lw.ssm_norm = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{il}), false, false);
                lw.ssm_out = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj", .{il}));
            } else {
                attn_cnt += 1;
                lw.attn_q = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{il}));
                lw.attn_k = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{il}));
                lw.attn_v = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{il}));
                lw.attn_output = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{il}));
                lw.attn_q_norm = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{il}), true, false);
                lw.attn_k_norm = try up.pushF32Vec(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{il}), true, false);
            }
            lw.ffn_gate = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{il}));
            lw.ffn_up = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{il}));
            lw.ffn_down = try up.pushFp8Proj(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{il}));
            layers[il] = lw;
        }

        // Upload MTP layer if enabled
        var mtp = MtpWeights{};
        if (has_mtp) {
            mtp.present = true;
            mtp.enorm = try up.pushF32Vec("mtp.pre_fc_norm_embedding.weight", true, false);
            mtp.hnorm = try up.pushF32Vec("mtp.pre_fc_norm_hidden.weight", true, false);
            mtp.eh_proj = try up.pushFp8Proj("mtp.fc");
            mtp.shared_head_norm = try up.pushF32Vec("mtp.norm.weight", true, false);
            mtp.layer = LayerWeights{
                .is_recurrent = false,
                .attn_idx = 0,
                .recr_idx = 0,
                .attn_norm = try up.pushF32Vec("mtp.layers.0.input_layernorm.weight", true, false),
                .post_attn_norm = try up.pushF32Vec("mtp.layers.0.post_attention_layernorm.weight", true, false),
                .attn_q = try up.pushFp8Proj("mtp.layers.0.self_attn.q_proj"),
                .attn_k = try up.pushFp8Proj("mtp.layers.0.self_attn.k_proj"),
                .attn_v = try up.pushFp8Proj("mtp.layers.0.self_attn.v_proj"),
                .attn_output = try up.pushFp8Proj("mtp.layers.0.self_attn.o_proj"),
                .attn_q_norm = try up.pushF32Vec("mtp.layers.0.self_attn.q_norm.weight", true, false),
                .attn_k_norm = try up.pushF32Vec("mtp.layers.0.self_attn.k_norm.weight", true, false),
                .ffn_gate = try up.pushFp8Proj("mtp.layers.0.mlp.gate_proj"),
                .ffn_up = try up.pushFp8Proj("mtp.layers.0.mlp.up_proj"),
                .ffn_down = try up.pushFp8Proj("mtp.layers.0.mlp.down_proj"),
            };
        }
        try cuda.sync(cuda_ctx);

        return try finishInit(self, allocator, cfg, cuda_ctx, weights_dev, w_off, null, host_embed_bf16, output_norm, output_lm_head, layers, mtp, attn_cnt, recr_cnt, 1, true, opts, n_embd, n_ff);
    }

    /// Initialize Engine from GGUF file (`Qwen3.8-27B-UD-Q4_K_M.gguf`)!
    pub fn initFromGguf(allocator: std.mem.Allocator, gf: *const gguf.GgufFile, opts: InitOptions) !*Engine {
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);

        const cfg = gf.config;
        const cuda_ctx = try cuda.init(opts.device_id);
        errdefer cuda.destroy(cuda_ctx);

        var total_w_bytes: usize = 0;
        var t_it = gf.tensors.valueIterator();
        while (t_it.next()) |ti| {
            total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);
            total_w_bytes += ti.n_bytes;
        }
        total_w_bytes = std.mem.alignForward(usize, total_w_bytes, 256);

        const weights_raw = try cuda.malloc(total_w_bytes);
        errdefer cuda.free(weights_raw);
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

        return try finishInit(self, allocator, cfg, cuda_ctx, weights_dev, total_w_bytes, token_embd, null, output_norm, output_lm_head, layers, mtp, attn_cnt, recr_cnt, 0, false, opts, cfg.embedding_length, cfg.feed_forward_length);
    }

    fn finishInit(
        self: *Engine,
        allocator: std.mem.Allocator,
        cfg: gguf.ModelConfig,
        cuda_ctx: *cuda.CudaCtx,
        weights_dev: [*]u8,
        weights_bytes: usize,
        token_embd: ?GpuTensor,
        host_embed_bf16: ?[]const u8,
        output_norm: [*]const f32,
        output_lm_head: GpuTensor,
        layers: []LayerWeights,
        mtp: MtpWeights,
        attn_cnt: usize,
        recr_cnt: usize,
        gdn_head_grouped: c_int,
        is_fp8_model: bool,
        opts: InitOptions,
        n_embd: usize,
        n_ff: usize,
    ) !*Engine {
        const q_full_dim: usize = @as(usize, cfg.head_count) * cfg.key_length * 2;
        const q_dim: usize = @as(usize, cfg.head_count) * cfg.key_length;
        const kv_dim: usize = @as(usize, cfg.head_count_kv) * cfg.key_length;
        const conv_dim: usize = 2 * @as(usize, cfg.ssm_group_count) * cfg.ssm_state_size + cfg.ssm_inner_size;
        const max_deq_bytes: usize = n_ff * n_embd * 2;
        const gdn_ws_bytes: usize = 200 * 1024 * 1024; // shared by Chunked GDN AND Tensor Core FlashAttention (M=1024, TK=1024)!
        const attn_scratch_bytes: usize = 16 * 1024 * 1024;

        const ScratchPlan = struct {
            off: usize = 0,
            fn reserve(p: *@This(), bytes: usize) usize {
                const a = std.mem.alignForward(usize, p.off, 256);
                p.off = a + bytes;
                return a;
            }
        };
        var sp = ScratchPlan{};
        const o_tok_ids = sp.reserve(MAX_PREFILL_CHUNK * @sizeOf(i32));
        const o_pt = sp.reserve(MAX_PAGES_PER_CTX * @sizeOf(i32));
        const o_mtp_pt = sp.reserve(MAX_PAGES_PER_CTX * @sizeOf(i32));
        const o_x_cur = sp.reserve(MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
        const o_x_norm = sp.reserve(MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
        const o_x_f16 = sp.reserve(MAX_PREFILL_CHUNK * n_ff * 2);
        const o_x_q8 = sp.reserve(MAX_VERIFY_M * (n_ff / 32) * 36);
        const o_ffn_q8 = sp.reserve(MAX_VERIFY_M * (n_ff / 32) * 36);
        const o_q_full = sp.reserve(MAX_PREFILL_CHUNK * @max(q_full_dim, conv_dim) * @sizeOf(f32));
        const o_q_rot = sp.reserve(MAX_PREFILL_CHUNK * @max(q_dim, conv_dim) * @sizeOf(f32));
        const o_gate = sp.reserve(MAX_PREFILL_CHUNK * q_dim * @sizeOf(f32));
        const o_k = sp.reserve(MAX_PREFILL_CHUNK * kv_dim * @sizeOf(f32));
        const o_v = sp.reserve(MAX_PREFILL_CHUNK * kv_dim * @sizeOf(f32));
        const o_attn_out = sp.reserve(MAX_PREFILL_CHUNK * q_dim * @sizeOf(f32));
        const o_attn_out_f16 = sp.reserve(MAX_PREFILL_CHUNK * q_dim * 2);
        const o_delta = sp.reserve(MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
        const o_ffn_gate = sp.reserve(MAX_PREFILL_CHUNK * n_ff * @sizeOf(f32));
        const o_ffn_up = sp.reserve(MAX_PREFILL_CHUNK * n_ff * @sizeOf(f32));
        const o_h_nextn_batch = sp.reserve(MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
        const o_mtp_embd = sp.reserve(MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
        const o_mtp_h = sp.reserve(MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
        const o_mtp_cat32 = sp.reserve(MAX_PREFILL_CHUNK * n_embd * 2 * @sizeOf(f32));
        const o_mtp_cat16 = sp.reserve(MAX_PREFILL_CHUNK * n_embd * 2 * 2);
        const o_mtp_catq8 = sp.reserve(MAX_VERIFY_M * (n_embd * 2 / 32) * 36);
        const o_attn_scr = sp.reserve(attn_scratch_bytes);
        const o_gdn_ws = sp.reserve(gdn_ws_bytes);
        const o_deq0 = sp.reserve(max_deq_bytes);
        const o_deq1 = sp.reserve(max_deq_bytes);
        const o_logits = sp.reserve(MAX_VERIFY_M * cfg.vocab_size * @sizeOf(f32));
        const o_argmax = sp.reserve(MAX_VERIFY_M * @sizeOf(i32));
        const o_qkv_save = sp.reserve(recr_cnt * MAX_VERIFY_M * conv_dim * @sizeOf(f32));

        const scratch_raw = try cuda.malloc(sp.off);
        errdefer cuda.free(scratch_raw);
        const sb: [*]u8 = @ptrCast(scratch_raw);

        // 1 GPU Recurrent State Slot (152 MiB) — idle salt contexts evict immediately to Pinned Host RAM!
        const rs_slots = try allocator.alloc(kv_pool.RecurrentSlot, 1);
        errdefer allocator.free(rs_slots);
        rs_slots[0] = try kv_pool.RecurrentSlot.init(cfg, MAX_VERIFY_M);

        // Auto-size FP8 KV Pool from remaining free GPU VRAM (leave 640 MiB safety margin!)
        var free_b: usize = 0;
        var total_b: usize = 0;
        cuda.c.orlm_cuda_get_mem_info(&free_b, &total_b);
        const headroom: usize = 640 * 1024 * 1024;
        const per_page_combined: usize = (attn_cnt + (if (mtp.present) @as(usize, 1) else 0)) * cuda.KV_LAYER_BYTES;
        const max_fit_pages: usize = if (free_b > headroom) (free_b - headroom) / per_page_combined else 512;
        const actual_pages = @min(opts.kv_pages, max_fit_pages);

        var main_kv = try kv_pool.PagedKvPool.init(allocator, attn_cnt, actual_pages);
        errdefer main_kv.deinit();

        var mtp_kv: ?kv_pool.PagedKvPool = if (mtp.present)
            try kv_pool.PagedKvPool.init(allocator, 1, actual_pages)
        else
            null;
        errdefer if (mtp_kv) |*mkv| mkv.deinit();

        const h_logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(h_logits);

        const h_embed_scratch = try allocator.alloc(f32, MAX_PREFILL_CHUNK * n_embd);
        errdefer allocator.free(h_embed_scratch);

        self.* = Engine{
            .allocator = allocator,
            .cfg = cfg,
            .cuda_ctx = cuda_ctx,
            .gdn_head_grouped = gdn_head_grouped,
            .is_fp8_model = is_fp8_model,
            .weights_dev = weights_dev,
            .weights_bytes = weights_bytes,
            .host_embed_bf16 = host_embed_bf16,
            .h_embed_scratch = h_embed_scratch,
            .token_embd = token_embd,
            .output_norm = output_norm,
            .output_lm_head = output_lm_head,
            .layers = layers,
            .mtp = mtp,
            .main_kv = main_kv,
            .mtp_kv = mtp_kv,
            .rs_slots = rs_slots,
            .salt_mgr = undefined,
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
            .d_h_nextn_batch = @ptrCast(@alignCast(sb + o_h_nextn_batch)),
            .d_mtp_embd = @ptrCast(@alignCast(sb + o_mtp_embd)),
            .d_mtp_h = @ptrCast(@alignCast(sb + o_mtp_h)),
            .d_mtp_concat_f32 = @ptrCast(@alignCast(sb + o_mtp_cat32)),
            .d_mtp_concat_f16 = @ptrCast(sb + o_mtp_cat16),
            .d_mtp_concat_q8 = @ptrCast(sb + o_mtp_catq8),
            .d_attn_scratch = @ptrCast(@alignCast(sb + o_attn_scr)),
            .d_gdn_ws = @ptrCast(sb + o_gdn_ws),
            .d_gdn_ws_bytes = gdn_ws_bytes,
            .d_deq_f16 = .{ @ptrCast(sb + o_deq0), @ptrCast(sb + o_deq1) },
            .d_logits = @ptrCast(@alignCast(sb + o_logits)),
            .d_argmax_out = @ptrCast(@alignCast(sb + o_argmax)),
            .d_tmp_qkv_save = @ptrCast(@alignCast(sb + o_qkv_save)),
            .h_logits = h_logits,
            .use_mtp = mtp.present,
        };

        const host_ram_bytes = opts.host_ram_gb * 1024 * 1024 * 1024;
        self.salt_mgr = try salt_cache.SaltContextManager.init(
            allocator,
            cuda_ctx,
            &self.main_kv,
            if (self.mtp_kv != null) &self.mtp_kv.? else null,
            self.rs_slots,
            host_ram_bytes,
            opts.max_contexts,
            opts.spill_dir,
        );

        cuda.c.orlm_cuda_get_mem_info(&free_b, &total_b);
        std.debug.print(
            "[ORLM] GPU {d} ready ({s}): weights={d:.2}GB, scratch={d:.2}GB, FP8-KV={d} pages ({d} tok), host-RAM={d}GB, max-ctx={d}, spill={s}, MTP={}, VRAM-free={d:.2}/{d:.2}GB\n",
            .{
                opts.device_id,
                if (is_fp8_model) "FP8-Safetensors" else "GGUF",
                @as(f64, @floatFromInt(weights_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(sp.off)) / (1024.0 * 1024.0 * 1024.0),
                actual_pages,
                actual_pages * cuda.KV_BLOCK_SIZE,
                opts.host_ram_gb,
                opts.max_contexts,
                opts.spill_dir,
                self.use_mtp,
                @as(f64, @floatFromInt(free_b)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(total_b)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.salt_mgr.deinit();
        self.allocator.free(self.h_embed_scratch);
        self.allocator.free(self.h_logits);
        if (self.mtp_kv) |*mkv| mkv.deinit();
        self.main_kv.deinit();
        for (self.rs_slots) |*s| s.deinit();
        self.allocator.free(self.rs_slots);
        cuda.free(@ptrCast(self.scratch_base));
        self.allocator.free(self.layers);
        cuda.free(@ptrCast(self.weights_dev));
        cuda.destroy(self.cuda_ctx);
        self.allocator.destroy(self);
    }

    fn embedLookup(self: *Engine, tokens: []const i32, dst_dev: [*]f32) !void {
        const M: i32 = @intCast(tokens.len);
        const n_embd: usize = self.cfg.embedding_length;
        if (self.host_embed_bf16) |eb| {
            // Host-RAM zero-copy BF16 lookup -> 3 microseconds for M=1..4, frees 2.37 GiB GPU VRAM!
            for (tokens, 0..) |tid, m| {
                const row_off = @as(usize, @intCast(tid)) * n_embd * 2;
                const dst_row = self.h_embed_scratch[m * n_embd .. (m + 1) * n_embd];
                for (0..n_embd) |k| {
                    const bits = std.mem.readInt(u16, eb[row_off + k * 2 ..][0..2], .little);
                    dst_row[k] = safetensors.SafetensorsDir.bf16ToF32(bits);
                }
            }
            try cuda.h2d(self.cuda_ctx, @ptrCast(dst_dev), @ptrCast(self.h_embed_scratch.ptr), tokens.len * n_embd * @sizeOf(f32));
        } else {
            const te = self.token_embd.?;
            try cuda.h2d(self.cuda_ctx, @ptrCast(self.d_tok_ids), @ptrCast(tokens.ptr), tokens.len * @sizeOf(i32));
            try cuda.check(cuda.c.orlm_embed_lookup(
                self.cuda_ctx,
                te.ptr,
                te.qtype,
                self.d_tok_ids,
                dst_dev,
                M,
                @intCast(n_embd),
            ));
        }
    }

    fn linearDecode(self: *Engine, w: GpuTensor, x_q8: ?*const anyopaque, x_f32: [*]const f32, y: [*]f32, M: i32, add_to_y: i32) !void {
        if (w.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            try cuda.check(cuda.c.orlm_fp8_b128_gemv(
                self.cuda_ctx,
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
                self.cuda_ctx,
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
                self.cuda_ctx,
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

    fn dequantWeight(self: *Engine, w: GpuTensor, dst_f16: *anyopaque, use_deq_stream: c_int) !void {
        if (w.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            try cuda.check(cuda.c.orlm_fp8_b128_dequant_to_f16(
                self.cuda_ctx,
                @ptrCast(w.ptr),
                w.scales_ptr.?,
                dst_f16,
                w.n_rows,
                w.n_cols,
                use_deq_stream,
            ));
        } else if (w.qtype == cuda.c.ORLM_TYPE_BF16) {
            try cuda.check(cuda.c.orlm_bf16_dequant_to_f16(
                self.cuda_ctx,
                @ptrCast(@alignCast(w.ptr)),
                dst_f16,
                w.n_rows,
                w.n_cols,
                use_deq_stream,
            ));
        } else {
            try cuda.check(cuda.c.orlm_dequant_to_f16(
                self.cuda_ctx,
                w.ptr,
                w.qtype,
                dst_f16,
                w.n_rows,
                w.n_cols,
                use_deq_stream,
            ));
        }
    }

    fn prefetchDequant(self: *Engine, w: GpuTensor, slot: i32) !void {
        try cuda.check(cuda.c.orlm_cuda_dequant_wait_compute(self.cuda_ctx, slot));
        try self.dequantWeight(w, self.d_deq_f16[@intCast(slot & 1)], 1);
    }

    fn gemmPrefetched(self: *Engine, w: GpuTensor, slot: i32, a_f16: *const anyopaque, c_f32: [*]f32, M: i32, beta_one: i32) !void {
        try cuda.check(cuda.c.orlm_cuda_compute_wait_dequant(self.cuda_ctx, slot));
        try cuda.check(cuda.c.orlm_gemm_f16_tc(
            self.cuda_ctx,
            a_f16,
            self.d_deq_f16[@intCast(slot & 1)],
            c_f32,
            M,
            w.n_rows,
            w.n_cols,
            beta_one,
        ));
    }

    fn linearPrefillSync(self: *Engine, w: GpuTensor, a_f16: *const anyopaque, c_f32: [*]f32, M: i32, beta_one: i32) !void {
        try self.dequantWeight(w, self.d_deq_f16[0], 0);
        try cuda.check(cuda.c.orlm_gemm_f16_tc(self.cuda_ctx, a_f16, self.d_deq_f16[0], c_f32, M, w.n_rows, w.n_cols, beta_one));
    }

    fn uploadPageTable(self: *Engine, ctx: *const salt_cache.SaltContext) !void {
        if (ctx.main_pages.items.len > 0) {
            try cuda.h2d(self.cuda_ctx, @ptrCast(self.d_page_table), @ptrCast(ctx.main_pages.items.ptr), ctx.main_pages.items.len * @sizeOf(i32));
        }
        if (ctx.mtp_pages.items.len > 0) {
            try cuda.h2d(self.cuda_ctx, @ptrCast(self.d_mtp_page_table), @ptrCast(ctx.mtp_pages.items.ptr), ctx.mtp_pages.items.len * @sizeOf(i32));
        }
    }

    fn uploadPageTableFrom(self: *Engine, ctx: *const salt_cache.SaltContext, start_page: usize) !void {
        if (ctx.main_pages.items.len > start_page) {
            const n = ctx.main_pages.items.len - start_page;
            try cuda.h2d(self.cuda_ctx, @ptrCast(self.d_page_table + start_page), @ptrCast(ctx.main_pages.items.ptr + start_page), n * @sizeOf(i32));
        }
        if (ctx.mtp_pages.items.len > start_page) {
            const n = ctx.mtp_pages.items.len - start_page;
            try cuda.h2d(self.cuda_ctx, @ptrCast(self.d_mtp_page_table + start_page), @ptrCast(ctx.mtp_pages.items.ptr + start_page), n * @sizeOf(i32));
        }
    }

    pub fn maxContextTokens(self: *const Engine) usize {
        return self.main_kv.max_pages * cuda.KV_BLOCK_SIZE;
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
    ) !void {
        const M: i32 = @intCast(tokens.len);
        const is_prefill = (M > 4);
        const need_q8 = !is_prefill and !self.is_fp8_model;
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
        const n_head: i32 = @intCast(self.cfg.head_count);
        const n_kv: i32 = @intCast(self.cfg.head_count_kv);
        const head_dim: i32 = @intCast(self.cfg.key_length);
        const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
        const h_k: i32 = @intCast(self.cfg.ssm_group_count);
        const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
        const d_state: i32 = @intCast(self.cfg.ssm_state_size);
        const conv_dim: i32 = 2 * h_k * d_state + h_v * d_state;
        const eps = self.cfg.rms_eps;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const slot = &self.rs_slots[ctx.rs_slot_idx.?];
        const n_attn_layers: i32 = @intCast(self.main_kv.n_layers);

        try self.embedLookup(tokens, self.d_x_cur);

        for (self.layers) |lw| {
            try cuda.check(cuda.c.orlm_rmsnorm(
                self.cuda_ctx,
                self.d_x_cur,
                lw.attn_norm,
                self.d_x_norm,
                if (is_prefill) self.d_x_f16 else null,
                if (need_q8) self.d_x_q8_1 else null,
                M,
                n_embd,
                eps,
            ));

            if (lw.is_recurrent) {
                if (is_prefill) {
                    try self.prefetchDequant(lw.attn_qkv, 0);
                    try self.prefetchDequant(lw.attn_gate, 1);
                    try self.gemmPrefetched(lw.attn_qkv, 0, self.d_x_f16, self.d_q_full, M, 0);
                    try self.prefetchDequant(lw.ssm_alpha, 0);
                    try self.gemmPrefetched(lw.attn_gate, 1, self.d_x_f16, self.d_gate, M, 0);
                    try self.prefetchDequant(lw.ssm_beta, 1);
                    try self.gemmPrefetched(lw.ssm_alpha, 0, self.d_x_f16, self.d_k, M, 0);
                    try self.prefetchDequant(lw.ssm_out, 0);
                    try self.gemmPrefetched(lw.ssm_beta, 1, self.d_x_f16, self.d_v, M, 0);

                    try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
                        self.cuda_ctx,
                        self.d_q_full,
                        lw.ssm_conv1d,
                        slot.convPtr(lw.recr_idx),
                        self.d_q_rot,
                        M,
                        conv_dim,
                        @intCast(self.cfg.ssm_conv_kernel),
                        1,
                    ));

                    try cuda.check(cuda.c.orlm_gdn_prefill_chunked(
                        self.cuda_ctx,
                        self.d_q_rot,
                        self.d_gate,
                        self.d_k,
                        self.d_v,
                        lw.ssm_dt_bias,
                        lw.ssm_a,
                        lw.ssm_norm,
                        slot.ssmPtr(lw.recr_idx),
                        self.d_attn_out,
                        self.d_attn_out_f16,
                        self.d_gdn_ws,
                        self.d_gdn_ws_bytes,
                        M,
                        h_k,
                        h_v,
                        d_state,
                        eps,
                        self.gdn_head_grouped,
                    ));

                    try self.gemmPrefetched(lw.ssm_out, 0, self.d_attn_out_f16, self.d_delta, M, 0);
                } else {
                    try self.linearDecode(lw.attn_qkv, self.d_x_q8_1, self.d_x_norm, self.d_q_full, M, 0);
                    try self.linearDecode(lw.attn_gate, self.d_x_q8_1, self.d_x_norm, self.d_gate, M, 0);
                    try self.linearDecode(lw.ssm_alpha, self.d_x_q8_1, self.d_x_norm, self.d_k, M, 0);
                    try self.linearDecode(lw.ssm_beta, self.d_x_q8_1, self.d_x_norm, self.d_v, M, 0);

                    if (gdn_save_pending != 0) {
                        try cuda.d2d(self.cuda_ctx, @ptrCast(slot.convBakPtr(lw.recr_idx)), @ptrCast(slot.convPtr(lw.recr_idx)), slot.conv_layer_bytes);
                        const qkv_save_ptr = self.d_tmp_qkv_save + lw.recr_idx * MAX_VERIFY_M * @as(usize, @intCast(conv_dim));
                        try cuda.d2d(self.cuda_ctx, @ptrCast(qkv_save_ptr), @ptrCast(self.d_q_full), @as(usize, @intCast(M)) * @as(usize, @intCast(conv_dim)) * @sizeOf(f32));
                    }

                    try cuda.check(cuda.c.orlm_gdn_conv1d_silu(
                        self.cuda_ctx,
                        self.d_q_full,
                        lw.ssm_conv1d,
                        slot.convPtr(lw.recr_idx),
                        self.d_q_rot,
                        M,
                        conv_dim,
                        @intCast(self.cfg.ssm_conv_kernel),
                        if (gdn_save_pending != 0) 0 else 1,
                    ));

                    const rep = slot.replayArgs(lw.recr_idx, gdn_n_replay, gdn_save_pending);
                    try cuda.check(cuda.c.orlm_gdn_decode_fused(
                        self.cuda_ctx,
                        self.d_q_rot,
                        self.d_gate,
                        self.d_k,
                        self.d_v,
                        lw.ssm_dt_bias,
                        lw.ssm_a,
                        lw.ssm_norm,
                        slot.ssmPtr(lw.recr_idx),
                        self.d_attn_out,
                        if (need_q8) self.d_x_q8_1 else null,
                        M,
                        h_k,
                        h_v,
                        d_state,
                        eps,
                        self.gdn_head_grouped,
                        if (gdn_n_replay > 0 or gdn_save_pending != 0) &rep else null,
                    ));

                    try self.linearDecode(lw.ssm_out, self.d_x_q8_1, self.d_attn_out, self.d_delta, M, 0);
                }
            } else {
                if (is_prefill) {
                    try self.prefetchDequant(lw.attn_q, 0);
                    try self.prefetchDequant(lw.attn_k, 1);
                    try self.gemmPrefetched(lw.attn_q, 0, self.d_x_f16, self.d_q_full, M, 0);
                    try self.prefetchDequant(lw.attn_v, 0);
                    try self.gemmPrefetched(lw.attn_k, 1, self.d_x_f16, self.d_k, M, 0);
                    try self.prefetchDequant(lw.attn_output, 1);
                    try self.gemmPrefetched(lw.attn_v, 0, self.d_x_f16, self.d_v, M, 0);

                    try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                        self.cuda_ctx,
                        self.d_q_full,
                        self.d_k,
                        self.d_v,
                        lw.attn_q_norm,
                        lw.attn_k_norm,
                        self.d_q_rot,
                        self.d_gate,
                        self.main_kv.dev_ptr,
                        @intCast(lw.attn_idx),
                        n_attn_layers,
                        self.d_page_table,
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

                    // Volta FP16 Tensor Core Tiled FlashAttention Prefill!
                    try cuda.check(cuda.c.orlm_fp8_paged_attn_prefill(
                        self.cuda_ctx,
                        self.d_q_rot,
                        self.d_gate,
                        self.main_kv.dev_ptr,
                        @intCast(lw.attn_idx),
                        n_attn_layers,
                        self.d_page_table,
                        self.d_attn_out,
                        self.d_attn_out_f16,
                        self.d_gdn_ws,
                        self.d_gdn_ws_bytes,
                        M,
                        @intCast(pos_start),
                        n_head,
                        n_kv,
                        head_dim,
                        attn_scale,
                    ));

                    try self.gemmPrefetched(lw.attn_output, 1, self.d_attn_out_f16, self.d_delta, M, 0);
                } else {
                    try self.linearDecode(lw.attn_q, self.d_x_q8_1, self.d_x_norm, self.d_q_full, M, 0);
                    try self.linearDecode(lw.attn_k, self.d_x_q8_1, self.d_x_norm, self.d_k, M, 0);
                    try self.linearDecode(lw.attn_v, self.d_x_q8_1, self.d_x_norm, self.d_v, M, 0);

                    try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
                        self.cuda_ctx,
                        self.d_q_full,
                        self.d_k,
                        self.d_v,
                        lw.attn_q_norm,
                        lw.attn_k_norm,
                        self.d_q_rot,
                        self.d_gate,
                        self.main_kv.dev_ptr,
                        @intCast(lw.attn_idx),
                        n_attn_layers,
                        self.d_page_table,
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

                    try cuda.check(cuda.c.orlm_fp8_paged_attn_decode(
                        self.cuda_ctx,
                        self.d_q_rot,
                        self.d_gate,
                        self.main_kv.dev_ptr,
                        @intCast(lw.attn_idx),
                        n_attn_layers,
                        self.d_page_table,
                        self.d_attn_out,
                        if (need_q8) self.d_x_q8_1 else null,
                        self.d_attn_scratch,
                        M,
                        @intCast(pos_start),
                        null,
                        n_head,
                        n_kv,
                        head_dim,
                        attn_scale,
                    ));

                    try self.linearDecode(lw.attn_output, self.d_x_q8_1, self.d_attn_out, self.d_delta, M, 0);
                }
            }

            try cuda.check(cuda.c.orlm_add_rmsnorm(
                self.cuda_ctx,
                self.d_x_cur,
                self.d_delta,
                lw.post_attn_norm,
                self.d_x_norm,
                if (is_prefill) self.d_x_f16 else null,
                if (need_q8) self.d_x_q8_1 else null,
                M,
                n_embd,
                eps,
            ));

            if (is_prefill) {
                try self.prefetchDequant(lw.ffn_gate, 0);
                try self.prefetchDequant(lw.ffn_up, 1);
                try self.gemmPrefetched(lw.ffn_gate, 0, self.d_x_f16, self.d_ffn_gate, M, 0);
                try self.prefetchDequant(lw.ffn_down, 0);
                try self.gemmPrefetched(lw.ffn_up, 1, self.d_x_f16, self.d_ffn_up, M, 0);

                try cuda.check(cuda.c.orlm_swiglu(
                    self.cuda_ctx,
                    self.d_ffn_gate,
                    self.d_ffn_up,
                    null,
                    self.d_x_f16,
                    null,
                    M,
                    n_ff,
                ));

                try self.gemmPrefetched(lw.ffn_down, 0, self.d_x_f16, self.d_x_cur, M, 1);
            } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
                // Fused FP8 Block-128 Gate + Up + SwiGLU!
                try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                    self.cuda_ctx,
                    @ptrCast(lw.ffn_gate.ptr),
                    lw.ffn_gate.scales_ptr.?,
                    @ptrCast(lw.ffn_up.ptr),
                    lw.ffn_up.scales_ptr.?,
                    self.d_x_norm,
                    self.d_ffn_gate,
                    M,
                    n_ff,
                    n_embd,
                ));
                try self.linearDecode(lw.ffn_down, null, self.d_ffn_gate, self.d_x_cur, M, 1);
            } else {
                const fused_rc = cuda.c.orlm_qgemv_gate_up_swiglu(
                    self.cuda_ctx,
                    lw.ffn_gate.ptr,
                    lw.ffn_gate.qtype,
                    lw.ffn_up.ptr,
                    lw.ffn_up.qtype,
                    self.d_x_q8_1,
                    self.d_x_norm,
                    self.d_ffn_gate,
                    self.d_ffn_q8_1,
                    M,
                    n_ff,
                    n_embd,
                );
                if (fused_rc == 1) {
                    try self.linearDecode(lw.ffn_gate, self.d_x_q8_1, self.d_x_norm, self.d_ffn_gate, M, 0);
                    try self.linearDecode(lw.ffn_up, self.d_x_q8_1, self.d_x_norm, self.d_ffn_up, M, 0);
                    try cuda.check(cuda.c.orlm_swiglu(self.cuda_ctx, self.d_ffn_gate, self.d_ffn_up, self.d_ffn_gate, null, self.d_ffn_q8_1, M, n_ff));
                } else {
                    try cuda.check(fused_rc);
                }
                try self.linearDecode(lw.ffn_down, self.d_ffn_q8_1, self.d_ffn_gate, self.d_x_cur, M, 1);
            }
        }

        const out_norm_dst = if (save_mtp_h) self.d_h_nextn_batch else self.d_x_norm;
        try cuda.check(cuda.c.orlm_rmsnorm(
            self.cuda_ctx,
            self.d_x_cur,
            self.output_norm,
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
                try cuda.check(cuda.c.orlm_quantize_q8_1(self.cuda_ctx, src_h, self.d_x_q8_1, lm_m, n_embd));
            }
            try self.linearDecode(self.output_lm_head, self.d_x_q8_1, src_h, self.d_logits, lm_m, 0);
        }
    }

    fn forwardMtp(
        self: *Engine,
        tokens: []const i32,
        h_in_dev: [*]const f32,
        pos_start: usize,
        h_out_dst: [*]f32,
        compute_last_logits: bool,
    ) !void {
        const M: i32 = @intCast(tokens.len);
        const is_prefill = (M > 4);
        const need_q8 = !is_prefill and !self.is_fp8_model;
        const n_embd: i32 = @intCast(self.cfg.embedding_length);
        const n_ff: i32 = @intCast(self.cfg.feed_forward_length);
        const n_head: i32 = @intCast(self.cfg.head_count);
        const n_kv: i32 = @intCast(self.cfg.head_count_kv);
        const head_dim: i32 = @intCast(self.cfg.key_length);
        const n_rot: i32 = @intCast(self.cfg.rope_dim_count);
        const eps = self.cfg.rms_eps;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const lw = self.mtp.layer;
        const mkv = &self.mtp_kv.?;

        try self.embedLookup(tokens, self.d_mtp_embd);

        try cuda.check(cuda.c.orlm_mtp_concat_norm(
            self.cuda_ctx,
            self.d_mtp_embd,
            self.mtp.enorm,
            h_in_dev,
            self.mtp.hnorm,
            self.d_mtp_concat_f32,
            if (is_prefill) self.d_mtp_concat_f16 else null,
            if (need_q8) self.d_mtp_concat_q8 else null,
            M,
            n_embd,
            eps,
        ));

        if (is_prefill) {
            try self.linearPrefillSync(self.mtp.eh_proj, self.d_mtp_concat_f16, self.d_x_cur, M, 0);
        } else {
            try self.linearDecode(self.mtp.eh_proj, self.d_mtp_concat_q8, self.d_mtp_concat_f32, self.d_x_cur, M, 0);
        }

        try cuda.check(cuda.c.orlm_rmsnorm(
            self.cuda_ctx,
            self.d_x_cur,
            lw.attn_norm,
            self.d_x_norm,
            if (is_prefill) self.d_x_f16 else null,
            if (need_q8) self.d_x_q8_1 else null,
            M,
            n_embd,
            eps,
        ));

        if (is_prefill) {
            try self.linearPrefillSync(lw.attn_q, self.d_x_f16, self.d_q_full, M, 0);
            try self.linearPrefillSync(lw.attn_k, self.d_x_f16, self.d_k, M, 0);
            try self.linearPrefillSync(lw.attn_v, self.d_x_f16, self.d_v, M, 0);
        } else {
            try self.linearDecode(lw.attn_q, self.d_x_q8_1, self.d_x_norm, self.d_q_full, M, 0);
            try self.linearDecode(lw.attn_k, self.d_x_q8_1, self.d_x_norm, self.d_k, M, 0);
            try self.linearDecode(lw.attn_v, self.d_x_q8_1, self.d_x_norm, self.d_v, M, 0);
        }

        try cuda.check(cuda.c.orlm_qk_norm_rope_fp8_kv_write(
            self.cuda_ctx,
            self.d_q_full,
            self.d_k,
            self.d_v,
            lw.attn_q_norm,
            lw.attn_k_norm,
            self.d_q_rot,
            self.d_gate,
            mkv.dev_ptr,
            0,
            1,
            self.d_mtp_page_table,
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

        if (is_prefill) {
            try cuda.check(cuda.c.orlm_fp8_paged_attn_prefill(
                self.cuda_ctx,
                self.d_q_rot,
                self.d_gate,
                mkv.dev_ptr,
                0,
                1,
                self.d_mtp_page_table,
                self.d_attn_out,
                self.d_attn_out_f16,
                self.d_gdn_ws,
                self.d_gdn_ws_bytes,
                M,
                @intCast(pos_start),
                n_head,
                n_kv,
                head_dim,
                attn_scale,
            ));
            try self.linearPrefillSync(lw.attn_output, self.d_attn_out_f16, self.d_delta, M, 0);
        } else {
            try cuda.check(cuda.c.orlm_fp8_paged_attn_decode(
                self.cuda_ctx,
                self.d_q_rot,
                self.d_gate,
                mkv.dev_ptr,
                0,
                1,
                self.d_mtp_page_table,
                self.d_attn_out,
                if (need_q8) self.d_x_q8_1 else null,
                self.d_attn_scratch,
                M,
                @intCast(pos_start),
                null,
                n_head,
                n_kv,
                head_dim,
                attn_scale,
            ));
            try self.linearDecode(lw.attn_output, self.d_x_q8_1, self.d_attn_out, self.d_delta, M, 0);
        }

        try cuda.check(cuda.c.orlm_add_rmsnorm(
            self.cuda_ctx,
            self.d_x_cur,
            self.d_delta,
            lw.post_attn_norm,
            self.d_x_norm,
            if (is_prefill) self.d_x_f16 else null,
            if (need_q8) self.d_x_q8_1 else null,
            M,
            n_embd,
            eps,
        ));

        if (is_prefill) {
            try self.linearPrefillSync(lw.ffn_gate, self.d_x_f16, self.d_ffn_gate, M, 0);
            try self.linearPrefillSync(lw.ffn_up, self.d_x_f16, self.d_ffn_up, M, 0);
            try cuda.check(cuda.c.orlm_swiglu(self.cuda_ctx, self.d_ffn_gate, self.d_ffn_up, null, self.d_x_f16, null, M, n_ff));
            try self.linearPrefillSync(lw.ffn_down, self.d_x_f16, self.d_x_cur, M, 1);
        } else if (lw.ffn_gate.qtype == cuda.c.ORLM_TYPE_FP8_B128 and lw.ffn_up.qtype == cuda.c.ORLM_TYPE_FP8_B128) {
            try cuda.check(cuda.c.orlm_fp8_b128_gate_up_swiglu(
                self.cuda_ctx,
                @ptrCast(lw.ffn_gate.ptr),
                lw.ffn_gate.scales_ptr.?,
                @ptrCast(lw.ffn_up.ptr),
                lw.ffn_up.scales_ptr.?,
                self.d_x_norm,
                self.d_ffn_gate,
                M,
                n_ff,
                n_embd,
            ));
            try self.linearDecode(lw.ffn_down, null, self.d_ffn_gate, self.d_x_cur, M, 1);
        } else {
            const frc = cuda.c.orlm_qgemv_gate_up_swiglu(
                self.cuda_ctx,
                lw.ffn_gate.ptr,
                lw.ffn_gate.qtype,
                lw.ffn_up.ptr,
                lw.ffn_up.qtype,
                self.d_x_q8_1,
                self.d_x_norm,
                self.d_ffn_gate,
                self.d_ffn_q8_1,
                M,
                n_ff,
                n_embd,
            );
            if (frc == 1) {
                try self.linearDecode(lw.ffn_gate, self.d_x_q8_1, self.d_x_norm, self.d_ffn_gate, M, 0);
                try self.linearDecode(lw.ffn_up, self.d_x_q8_1, self.d_x_norm, self.d_ffn_up, M, 0);
                try cuda.check(cuda.c.orlm_swiglu(self.cuda_ctx, self.d_ffn_gate, self.d_ffn_up, self.d_ffn_gate, null, self.d_ffn_q8_1, M, n_ff));
            } else {
                try cuda.check(frc);
            }
            try self.linearDecode(lw.ffn_down, self.d_ffn_q8_1, self.d_ffn_gate, self.d_x_cur, M, 1);
        }

        try cuda.check(cuda.c.orlm_rmsnorm(
            self.cuda_ctx,
            self.d_x_cur,
            self.mtp.shared_head_norm,
            h_out_dst,
            null,
            null,
            M,
            n_embd,
            eps,
        ));

        if (compute_last_logits) {
            const last_h = h_out_dst + (tokens.len - 1) * @as(usize, @intCast(n_embd));
            if (self.output_lm_head.qtype != cuda.c.ORLM_TYPE_FP8_B128 and self.output_lm_head.qtype != cuda.c.ORLM_TYPE_BF16) {
                try cuda.check(cuda.c.orlm_quantize_q8_1(self.cuda_ctx, last_h, self.d_x_q8_1, 1, n_embd));
            }
            try self.linearDecode(self.output_lm_head, self.d_x_q8_1, last_h, self.d_logits, 1, 0);
        }
    }

    fn flushGdnPending(self: *Engine, slot: *kv_pool.RecurrentSlot, n_acc: i32) !void {
        if (n_acc <= 0) return;
        const h_k: i32 = @intCast(self.cfg.ssm_group_count);
        const h_v: i32 = @intCast(self.cfg.ssm_time_step_rank);
        const d_state: i32 = @intCast(self.cfg.ssm_state_size);
        for (0..slot.n_recr_layers) |r| {
            const rep = slot.replayArgs(r, n_acc, 0);
            try cuda.check(cuda.c.orlm_gdn_flush_pending(self.cuda_ctx, slot.ssmPtr(r), &rep, h_k, h_v, d_state, self.gdn_head_grouped));
        }
    }

    fn commitConvStates(self: *Engine, slot: *kv_pool.RecurrentSlot, n_acc: i32) !void {
        const conv_dim: i32 = @intCast(2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size + self.cfg.ssm_inner_size);
        for (0..slot.n_recr_layers) |r| {
            const qkv_save = self.d_tmp_qkv_save + r * MAX_VERIFY_M * @as(usize, @intCast(conv_dim));
            try cuda.check(cuda.c.orlm_gdn_conv_commit(
                self.cuda_ctx,
                slot.convBakPtr(r),
                qkv_save,
                slot.convPtr(r),
                n_acc,
                conv_dim,
            ));
        }
    }

    fn sampleFromDevLogits(self: *Engine, smpl: *sampler.Sampler, sp: sampler.SamplingParams, row_idx: usize) !i32 {
        const vocab = self.cfg.vocab_size;
        if (sp.temperature <= 0.0 or sp.top_k == 1) {
            try cuda.check(cuda.c.orlm_argmax_f32(self.cuda_ctx, self.d_logits + row_idx * vocab, self.d_argmax_out, 1, @intCast(vocab)));
            var id: i32 = 0;
            try cuda.d2h(self.cuda_ctx, @ptrCast(&id), @ptrCast(self.d_argmax_out), @sizeOf(i32));
            return id;
        }
        try cuda.d2h(self.cuda_ctx, @ptrCast(self.h_logits.ptr), @ptrCast(self.d_logits + row_idx * vocab), vocab * @sizeOf(f32));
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
        // Bind thread-local CUDA device (required for multi-threaded HTTP handlers on GPU > 0!)
        cuda.c.orlm_cuda_bind_thread(self.cuda_ctx);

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

        // Allocate pages for prompt + small decode headroom; decode grows lazily on demand!
        // Prevents false OutOfKvPages when clients pass max_tokens=32768 alongside a 128K prompt!
        const init_pages_tokens = @min(max_kv_tokens, prompt_tokens.len + MAX_VERIFY_M + 16);
        try self.salt_mgr.ensurePagesForTokens(ctx, init_pages_tokens);
        try self.uploadPageTable(ctx);

        const slot = &self.rs_slots[ctx.rs_slot_idx.?];
        const n_embd: usize = self.cfg.embedding_length;
        const row_bytes = n_embd * @sizeOf(f32);
        var smpl = sampler.Sampler.init(sp.seed);

        // Find last <|im_end|> (248046) boundary near end of prompt for Hybrid DeltaNet multi-turn checkpointing!
        // Lets future turns reuse 99%+ of the prompt even when chat history strips <think>...</think>!
        var ckpt_target_pos: usize = 0;
        if (salt_opt != null and prompt_tokens.len >= 64) {
            const search_start = if (prompt_tokens.len > 24) prompt_tokens.len - 24 else 0;
            var p_idx = prompt_tokens.len - 1;
            while (p_idx > search_start) {
                p_idx -= 1;
                if (prompt_tokens[p_idx] == 248046) { // <|im_end|>
                    const cand = p_idx + 1;
                    if (cand > cached_n and cand < prompt_tokens.len) {
                        ckpt_target_pos = cand;
                    }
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

            try self.forwardTrunk(
                ctx,
                new_prompt[off .. off + chunk_len],
                pos_start,
                if (is_last_chunk) 1 else 0,
                self.use_mtp,
                0,
                0,
            );

            if (self.use_mtp) {
                try cuda.d2d(self.cuda_ctx, @ptrCast(self.d_mtp_h), @ptrCast(slot.hNextnPtr()), row_bytes);
                if (chunk_len > 1) {
                    try cuda.d2d(self.cuda_ctx, @ptrCast(self.d_mtp_h + n_embd), @ptrCast(self.d_h_nextn_batch), (chunk_len - 1) * row_bytes);
                }
                try cuda.d2d(self.cuda_ctx, @ptrCast(slot.hNextnPtr()), @ptrCast(self.d_h_nextn_batch + (chunk_len - 1) * n_embd), row_bytes);
                try self.forwardMtp(new_prompt[off .. off + chunk_len], self.d_mtp_h, pos_start, self.d_x_norm, false);
            }

            off += chunk_len;
            if (ckpt_target_pos > 0 and cached_n + off == ckpt_target_pos) {
                try self.salt_mgr.saveRecurrentCheckpoint(ctx, ckpt_target_pos);
            }
        }

        var cur_tok = try self.sampleFromDevLogits(&smpl, sp, 0);
        try cuda.sync(self.cuda_ctx);
        const t_pre1 = std.time.microTimestamp();
        stats.prefill_ms = @as(f64, @floatFromInt(t_pre1 - t_pre0)) / 1000.0;

        try ctx.tokens.appendSlice(new_prompt);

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

        const t_dec0 = std.time.microTimestamp();
        var cur_pos: usize = prompt_tokens.len;
        const do_mtp = self.use_mtp;
        const is_greedy = (sp.temperature <= 0.0 or sp.top_k == 1);
        var pending_replay_n: i32 = 0;

        while (stats.generated_tokens < eff_max_tokens) {
            const rem = eff_max_tokens - stats.generated_tokens;

            // Lazily grow FP8 KV pages on demand during decode (zero wasted VRAM/DMA!)
            const need_pos = cur_pos + MAX_VERIFY_M + 1;
            if (need_pos > ctx.main_pages.items.len * cuda.KV_BLOCK_SIZE) {
                const prev_pages = ctx.main_pages.items.len;
                const grow_to = @min(max_kv_tokens, need_pos + 64);
                try self.salt_mgr.ensurePagesForTokens(ctx, grow_to);
                try self.uploadPageTableFrom(ctx, prev_pages);
            }

            if (do_mtp and rem >= 2) {
                const n_draft: usize = @min(MAX_MTP_DRAFT, rem - 1);
                var verify_toks: [MAX_VERIFY_M]i32 = undefined;
                verify_toks[0] = cur_tok;

                var d_in_h: [*]const f32 = slot.hNextnPtr();
                var d_tok: i32 = cur_tok;
                for (0..n_draft) |d| {
                    const tok_arr = [_]i32{d_tok};
                    try self.forwardMtp(&tok_arr, d_in_h, cur_pos + d, self.d_mtp_h, true);
                    try cuda.check(cuda.c.orlm_argmax_f32(self.cuda_ctx, self.d_logits, self.d_argmax_out, 1, @intCast(self.cfg.vocab_size)));
                    var next_d: i32 = 0;
                    try cuda.d2h(self.cuda_ctx, @ptrCast(&next_d), @ptrCast(self.d_argmax_out), @sizeOf(i32));
                    verify_toks[1 + d] = next_d;
                    d_tok = next_d;
                    d_in_h = self.d_mtp_h;
                }
                stats.draft_total += n_draft;

                const m_ver = 1 + n_draft;
                try self.forwardTrunk(ctx, verify_toks[0..m_ver], cur_pos, m_ver, true, pending_replay_n, 1);

                var n_acc_draft: usize = 0;
                var bonus_tok: i32 = 0;

                if (is_greedy) {
                    try cuda.check(cuda.c.orlm_argmax_f32(self.cuda_ctx, self.d_logits, self.d_argmax_out, @intCast(m_ver), @intCast(self.cfg.vocab_size)));
                    var target_preds: [MAX_VERIFY_M]i32 = undefined;
                    try cuda.d2h(self.cuda_ctx, @ptrCast(&target_preds), @ptrCast(self.d_argmax_out), m_ver * @sizeOf(i32));
                    while (n_acc_draft < n_draft) : (n_acc_draft += 1) {
                        if (target_preds[n_acc_draft] != verify_toks[1 + n_acc_draft]) break;
                    }
                    bonus_tok = target_preds[n_acc_draft];
                } else {
                    // Exact lossless speculative rejection sampling for temperature > 0!
                    const vocab = self.cfg.vocab_size;
                    var rejected = false;
                    for (0..n_draft) |k| {
                        try cuda.d2h(self.cuda_ctx, @ptrCast(self.h_logits.ptr), @ptrCast(self.d_logits + k * vocab), vocab * @sizeOf(f32));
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

                const n_committed = 1 + n_acc_draft;

                try self.commitConvStates(slot, @intCast(n_committed));
                pending_replay_n = @intCast(n_committed);
                try ctx.tokens.appendSlice(verify_toks[0..n_committed]);

                try cuda.d2d(self.cuda_ctx, @ptrCast(slot.hNextnPtr()), @ptrCast(self.d_h_nextn_batch + n_acc_draft * n_embd), row_bytes);

                if (n_acc_draft > 0) {
                    try self.forwardMtp(verify_toks[1 .. 1 + n_acc_draft], self.d_h_nextn_batch, cur_pos + 1, self.d_x_norm, false);
                }

                cur_pos += n_committed;

                var stopped = false;
                for (0..n_acc_draft) |a| {
                    const t_id = verify_toks[1 + a];
                    try out_tokens.append(t_id);
                    stats.generated_tokens += 1;
                    if (on_token_fn) |cb| {
                        if (!cb(on_token_ctx, t_id)) {
                            stopped = true;
                            break;
                        }
                    }
                    if (isStop(t_id, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
                        stopped = true;
                        break;
                    }
                }
                if (!stopped) {
                    try out_tokens.append(bonus_tok);
                    stats.generated_tokens += 1;
                    if (on_token_fn) |cb| {
                        if (!cb(on_token_ctx, bonus_tok)) stopped = true;
                    }
                    if (isStop(bonus_tok, stop_ids) or stats.generated_tokens >= eff_max_tokens) {
                        stopped = true;
                    }
                }
                cur_tok = bonus_tok;
                if (stopped) break;
            } else {
                const tok_arr = [_]i32{cur_tok};
                try self.forwardTrunk(ctx, &tok_arr, cur_pos, 1, self.use_mtp, pending_replay_n, 0);
                pending_replay_n = 0;

                if (self.use_mtp) {
                    try self.forwardMtp(&tok_arr, slot.hNextnPtr(), cur_pos, self.d_x_norm, false);
                    try cuda.d2d(self.cuda_ctx, @ptrCast(slot.hNextnPtr()), @ptrCast(self.d_h_nextn_batch), row_bytes);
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
            try self.flushGdnPending(slot, pending_replay_n);
            pending_replay_n = 0;
        }
        try cuda.sync(self.cuda_ctx);
        const t_dec1 = std.time.microTimestamp();
        stats.decode_ms = @as(f64, @floatFromInt(t_dec1 - t_dec0)) / 1000.0;

        return stats;
    }
};
