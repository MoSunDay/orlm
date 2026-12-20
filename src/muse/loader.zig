const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const types = @import("types.zig");
const cio = @import("config_io.zig");

pub const isMuseModelDir = cio.isMuseModelDir;
pub const loadMuseConfig = cio.loadMuseConfig;
pub const loadDFlashConfig = cio.loadDFlashConfig;

const SlabBump = struct {
    base: [*]u8,
    off: usize,
    cap: usize,

    fn allocRaw(self: *SlabBump, bytes: usize) *anyopaque {
        const a = cio.align256(self.off);
        std.debug.assert(a + bytes <= self.cap);
        const ptr: *anyopaque = @ptrCast(self.base + a);
        self.off = a + bytes;
        return ptr;
    }

    fn uploadTensor(self: *SlabBump, ctx: *cuda.CudaCtx, ss: *const cio.RawShardSet, name: []const u8) !*anyopaque {
        const raw = try cio.tensorBytes(ss, name);
        const dst = self.allocRaw(raw.len);
        try cuda.h2d(ctx, dst, raw.ptr, raw.len);
        return dst;
    }

    fn uploadQ4(self: *SlabBump, ctx: *cuda.CudaCtx, ss: *const cio.RawShardSet, prefix: []const u8, n_rows: i32, n_cols: i32) !types.Q4G256Matrix {
        var buf1: [256]u8 = undefined;
        var buf2: [256]u8 = undefined;
        const kp = try std.fmt.bufPrint(&buf1, "{s}.weight_packed", .{prefix});
        const ks = try std.fmt.bufPrint(&buf2, "{s}.weight_so", .{prefix});
        const p_ptr = try self.uploadTensor(ctx, ss, kp);
        const s_ptr = try self.uploadTensor(ctx, ss, ks);
        return .{ .packed_ptr = @ptrCast(p_ptr), .so_ptr = s_ptr, .n_rows = n_rows, .n_cols = n_cols };
    }
};

fn allocActAndKv(eng: *types.MuseEngine, max_global_kv: usize) !void {
    const cfg = eng.cfg;
    const H = cfg.hidden_size;
    const I = cfg.intermediate_size;
    const Q = cfg.num_heads * cfg.head_dim;
    const KV = cfg.num_kv_heads * cfg.head_dim;
    const V = cfg.vocab_size;
    const C = types.MAX_PREFILL_CHUNK;
    const B = types.MAX_DFLASH_BLOCK;

    const prefill_ws_bytes: usize = 256 * 1024 * 1024;
    var act_bytes: usize = 0;
    act_bytes += cio.align256(C * 4);
    act_bytes += cio.align256(C * H * 4) * 3;
    act_bytes += cio.align256(C * (Q + 2 * KV + Q) * 4);
    act_bytes += cio.align256(C * Q * 4) * 2;
    act_bytes += cio.align256(C * 2 * I * 4);
    act_bytes += cio.align256(C * I * 4);
    act_bytes += cio.align256(B * V * 4);
    act_bytes += cio.align256(B * 4);
    act_bytes += cio.align256(B * 2048 * 16 * 4) * 2;
    act_bytes += cio.align256(64);
    act_bytes += cio.align256(prefill_ws_bytes);
    act_bytes += cio.align256(C * 5 * H * 4);
    act_bytes += cio.align256(B * H * 4) * 4;
    act_bytes += cio.align256(B * 1664 * 4);
    act_bytes += cio.align256(B * 6144 * 4);
    act_bytes += cio.align256(B * 1024 * 2) * 2;
    act_bytes += cio.align256(C * H * 4);
    act_bytes += cio.align256(C * 2048 * 4);
    act_bytes += cio.align256(B * 256 * 4);
    act_bytes += cio.align256(B * 16 * 4) * 3;
    act_bytes += cio.align256(64) * 3 + 4096;

    eng.act_slab = try cuda.malloc(act_bytes);
    var ab = SlabBump{ .base = @ptrCast(eng.act_slab), .off = 0, .cap = act_bytes };
    eng.d_tok_ids = @ptrCast(@alignCast(ab.allocRaw(C * 4)));
    eng.d_h = @ptrCast(@alignCast(ab.allocRaw(C * H * 4)));
    eng.d_norm = @ptrCast(@alignCast(ab.allocRaw(C * H * 4)));
    eng.d_o_out = @ptrCast(@alignCast(ab.allocRaw(C * H * 4)));
    eng.d_qkvg = @ptrCast(@alignCast(ab.allocRaw(C * (Q + 2 * KV + Q) * 4)));
    eng.d_q = @ptrCast(@alignCast(ab.allocRaw(C * Q * 4)));
    eng.d_attn_out = @ptrCast(@alignCast(ab.allocRaw(C * Q * 4)));
    eng.d_gate_up = @ptrCast(@alignCast(ab.allocRaw(C * 2 * I * 4)));
    eng.d_swiglu = @ptrCast(@alignCast(ab.allocRaw(C * I * 4)));
    eng.d_logits = @ptrCast(@alignCast(ab.allocRaw(B * V * 4)));
    eng.d_argmax = @ptrCast(@alignCast(ab.allocRaw(B * 4)));
    eng.d_blk_val = @ptrCast(@alignCast(ab.allocRaw(B * 2048 * 16 * 4)));
    eng.d_blk_idx = @ptrCast(@alignCast(ab.allocRaw(B * 2048 * 16 * 4)));
    eng.d_pos_meta = @ptrCast(@alignCast(ab.allocRaw(64)));
    eng.d_prefill_f16 = ab.allocRaw(prefill_ws_bytes);
    eng.prefill_f16_bytes = prefill_ws_bytes;

    eng.d_capture = @ptrCast(@alignCast(ab.allocRaw(C * 5 * H * 4)));
    eng.d_df_h = @ptrCast(@alignCast(ab.allocRaw(B * H * 4)));
    eng.d_df_norm = @ptrCast(@alignCast(ab.allocRaw(B * H * 4)));
    eng.d_df_conv_in = @ptrCast(@alignCast(ab.allocRaw(B * H * 4)));
    eng.d_df_conv_out = @ptrCast(@alignCast(ab.allocRaw(B * H * 4)));
    eng.d_df_delta = @ptrCast(@alignCast(ab.allocRaw(B * 1664 * 4)));
    eng.d_df_qkv = @ptrCast(@alignCast(ab.allocRaw(B * 6144 * 4)));
    eng.d_df_blk_k = ab.allocRaw(B * 1024 * 2);
    eng.d_df_blk_v = ab.allocRaw(B * 1024 * 2);
    eng.d_df_inp_g = @ptrCast(@alignCast(ab.allocRaw(C * H * 4)));
    eng.d_df_kv_inj = @ptrCast(@alignCast(ab.allocRaw(C * 2048 * 4)));
    eng.d_df_gate = @ptrCast(@alignCast(ab.allocRaw(B * 256 * 4)));
    eng.d_df_cand_ids = @ptrCast(@alignCast(ab.allocRaw(B * 16 * 4)));
    eng.d_df_unary = @ptrCast(@alignCast(ab.allocRaw(B * 16 * 4)));
    eng.d_df_q_probs = @ptrCast(@alignCast(ab.allocRaw(B * 16 * 4)));
    eng.d_df_anchor = @ptrCast(@alignCast(ab.allocRaw(64)));
    eng.d_df_uniforms = @ptrCast(@alignCast(ab.allocRaw(64)));
    eng.d_df_draft_out = @ptrCast(@alignCast(ab.allocRaw(64)));

    if (eng.df_cfg.present and eng.enable_mtp) {
        const df_kv_dim = eng.df_cfg.num_kv_heads * eng.df_cfg.head_dim;
        const per_t = cio.align256(types.SWA_RING_CAP * df_kv_dim * 2);
        const df_kv_bytes = eng.df_cfg.num_layers * 2 * per_t + 4096;
        const ptr = try cuda.malloc(df_kv_bytes);
        eng.df_kv_slab = ptr;
        var db = SlabBump{ .base = @ptrCast(ptr), .off = 0, .cap = df_kv_bytes };
        for (0..eng.df_cfg.num_layers) |i| {
            eng.df_k_caches[i] = db.allocRaw(per_t);
            eng.df_v_caches[i] = db.allocRaw(per_t);
        }
    }

    var n_swa: usize = 0;
    var n_glb: usize = 0;
    for (0..cfg.num_layers) |i| {
        if (cfg.layer_is_swa[i]) n_swa += 1 else n_glb += 1;
    }
    const swa_bytes = n_swa * 2 * cio.align256(types.SWA_RING_CAP * KV * 2);
    var free_b: usize = 0;
    var total_b: usize = 0;
    cuda.getMemInfoOn(eng.gpu_id, &free_b, &total_b);
    const reserve: usize = 1024 * 1024 * 1024;
    const avail = if (free_b > swa_bytes + reserve) (free_b - swa_bytes - reserve) else (64 * 1024 * 1024);
    const glb_per_tok = n_glb * 2 * KV * 2;
    const cap_by_vram = if (glb_per_tok > 0) (avail / glb_per_tok) else max_global_kv;
    eng.global_kv_cap = @min(max_global_kv, @max(@as(usize, 4096), cap_by_vram));

    const glb_bytes = n_glb * 2 * cio.align256(eng.global_kv_cap * KV * 2);
    eng.kv_slab_bytes = swa_bytes + glb_bytes + 4096;
    eng.kv_slab = try cuda.malloc(eng.kv_slab_bytes);
    var kb = SlabBump{ .base = @ptrCast(eng.kv_slab), .off = 0, .cap = eng.kv_slab_bytes };
    for (0..cfg.num_layers) |i| {
        const cap_i = if (cfg.layer_is_swa[i]) types.SWA_RING_CAP else eng.global_kv_cap;
        const sz = cio.align256(cap_i * KV * 2);
        eng.k_caches[i] = kb.allocRaw(sz);
        eng.v_caches[i] = kb.allocRaw(sz);
    }
}

fn uploadDFlashWeights(eng: *types.MuseEngine, allocator: std.mem.Allocator, dir_path: []const u8) !void {
    const df_cfg = eng.df_cfg;
    const ctx = eng.ctx;
    var df_ss = cio.RawShardSet{
        .allocator = allocator,
        .arena = std.heap.ArenaAllocator.init(allocator),
        .shards = std.ArrayList(cio.MmapShard).init(allocator),
        .tensors = std.StringHashMap(cio.StEntry).init(allocator),
    };
    defer cio.closeShardSet(&df_ss);

    const df_p = try std.fs.path.join(allocator, &.{ dir_path, "dflash.safetensors" });
    defer allocator.free(df_p);
    try cio.addSafetensorsFile(&df_ss, df_p);

    const df_bytes = cio.computeTotalBytes(&df_ss);
    const df_slab = try cuda.malloc(df_bytes);
    eng.dflash_slab = df_slab;
    eng.dflash_slab_bytes = df_bytes;

    var db = SlabBump{ .base = @ptrCast(df_slab), .off = 0, .cap = df_bytes };
    const H: i32 = @intCast(df_cfg.hidden_size);
    const I: i32 = @intCast(df_cfg.intermediate_size);
    const dfQ: i32 = @intCast(df_cfg.num_heads * df_cfg.head_dim);
    const dfKV: i32 = @intCast(df_cfg.num_kv_heads * df_cfg.head_dim);
    const fc_k: i32 = @intCast(df_cfg.num_target_layers * df_cfg.hidden_size);

    eng.dflash.fc = try db.uploadQ4(ctx, &df_ss, "fc", H, fc_k);
    eng.dflash.hidden_norm = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, "hidden_norm.weight")));
    eng.dflash.final_norm = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, "norm.weight")));
    eng.dflash.sel_hidden_proj = try db.uploadTensor(ctx, &df_ss, "candidate_selector.hidden_projection.weight");
    eng.dflash.sel_pred_cb = try db.uploadTensor(ctx, &df_ss, "candidate_selector.predecessor_codebook");
    eng.dflash.sel_succ_cb = try db.uploadTensor(ctx, &df_ss, "candidate_selector.successor_codebook");

    const half_h: usize = @intCast(H >> 1);
    const n_grp_h: usize = @intCast(H >> 8);
    var kbuf: [128]u8 = undefined;
    for (0..df_cfg.num_layers) |i| {
        var dl = &eng.dflash.layers[i];
        dl.input_norm = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.input_layernorm.weight", .{i}))));
        dl.post_attn_norm = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{i}))));
        dl.q_norm = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.q_norm.weight", .{i}))));
        dl.k_norm = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.k_norm.weight", .{i}))));
        dl.attn_conv_base = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.attention_conv.base_kernel", .{i}))));
        dl.attn_conv_proj = try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.attention_conv.kernel_projection.weight", .{i}));
        dl.mlp_conv_base = @ptrCast(@alignCast(try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp_conv.base_kernel", .{i}))));
        dl.mlp_conv_proj = try db.uploadTensor(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}));
        dl.qkv_proj = try db.uploadQ4(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.qkv_proj", .{i}), dfQ + 2 * dfKV, H);
        const row_off: usize = @intCast(dfQ);
        const so_bytes: [*]const u8 = @ptrCast(dl.qkv_proj.so_ptr);
        dl.kv_proj = .{
            .packed_ptr = dl.qkv_proj.packed_ptr + row_off * half_h,
            .so_ptr = @ptrCast(so_bytes + row_off * n_grp_h * 4),
            .n_rows = 2 * dfKV,
            .n_cols = H,
        };
        dl.o_proj = try db.uploadQ4(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.o_proj", .{i}), H, dfQ);
        dl.gate_up_proj = try db.uploadQ4(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.gate_up_proj", .{i}), 2 * I, H);
        dl.down_proj = try db.uploadQ4(ctx, &df_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.down_proj", .{i}), H, I);
    }
}

pub fn initMuseEngine(allocator: std.mem.Allocator, dir_path: []const u8, opts: types.MuseInitOptions) !*types.MuseEngine {
    const t0 = std.time.nanoTimestamp();
    const cfg = try cio.loadMuseConfig(allocator, dir_path);
    const df_cfg = try cio.loadDFlashConfig(allocator, dir_path);
    const ctx = try cuda.init(opts.gpu_id);
    errdefer cuda.destroy(ctx);

    var target_ss = cio.RawShardSet{
        .allocator = allocator,
        .arena = std.heap.ArenaAllocator.init(allocator),
        .shards = std.ArrayList(cio.MmapShard).init(allocator),
        .tensors = std.StringHashMap(cio.StEntry).init(allocator),
    };
    defer cio.closeShardSet(&target_ss);

    const shard_names = [_][]const u8{
        "model-text-00001-of-00003.safetensors",
        "model-text-00002-of-00003.safetensors",
        "model-text-00003-of-00003.safetensors",
    };
    for (shard_names) |sn| {
        const sp = try std.fs.path.join(allocator, &.{ dir_path, sn });
        defer allocator.free(sp);
        try cio.addSafetensorsFile(&target_ss, sp);
    }

    const eng = try allocator.create(types.MuseEngine);
    errdefer allocator.destroy(eng);
    const t_slab_bytes = cio.computeTotalBytes(&target_ss);
    const t_slab = try cuda.malloc(t_slab_bytes);
    errdefer cuda.free(t_slab);

    eng.* = .{
        .allocator = allocator,
        .ctx = ctx,
        .gpu_id = opts.gpu_id,
        .cfg = cfg,
        .df_cfg = df_cfg,
        .enable_mtp = opts.enable_mtp and df_cfg.present,
        .mtp_draft_n = @min(opts.mtp_draft_n, df_cfg.block_size - 1),
        .use_cuda_graph = opts.use_cuda_graph,
        .enable_global_context_review = opts.enable_global_context_review,
        .enable_think_suppress = opts.enable_think_suppress,
        .think_budget = opts.think_budget,
        .think_early_gap = opts.think_early_gap,
        .target_slab = t_slab,
        .target_slab_bytes = t_slab_bytes,
    };

    var tb = SlabBump{ .base = @ptrCast(t_slab), .off = 0, .cap = t_slab_bytes };
    const H: i32 = @intCast(cfg.hidden_size);
    const I: i32 = @intCast(cfg.intermediate_size);
    const Q: i32 = @intCast(cfg.num_heads * cfg.head_dim);
    const KV: i32 = @intCast(cfg.num_kv_heads * cfg.head_dim);
    const V: i32 = @intCast(cfg.vocab_size);

    eng.embed_tokens = try tb.uploadQ4(ctx, &target_ss, "embed_tokens", V, H);
    eng.lm_head = try tb.uploadQ4(ctx, &target_ss, "lm_head", V, H);
    eng.final_norm = @ptrCast(@alignCast(try tb.uploadTensor(ctx, &target_ss, "norm.weight")));

    var kbuf: [128]u8 = undefined;
    for (0..cfg.num_layers) |i| {
        var lw = &eng.layers[i];
        lw.input_norm = @ptrCast(@alignCast(try tb.uploadTensor(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.input_layernorm.weight", .{i}))));
        lw.post_attn_norm = @ptrCast(@alignCast(try tb.uploadTensor(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{i}))));
        lw.pre_ffn_norm = @ptrCast(@alignCast(try tb.uploadTensor(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.pre_feedforward_layernorm.weight", .{i}))));
        lw.post_ffn_norm = @ptrCast(@alignCast(try tb.uploadTensor(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.post_feedforward_layernorm.weight", .{i}))));
        lw.qkvg_proj = try tb.uploadQ4(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.qkvg_proj", .{i}), Q + 2 * KV + Q, H);
        lw.o_proj = try tb.uploadQ4(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.o_proj", .{i}), H, Q);
        lw.gate_up_proj = try tb.uploadQ4(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.gate_up_proj", .{i}), 2 * I, H);
        lw.down_proj = try tb.uploadQ4(ctx, &target_ss, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.down_proj", .{i}), H, I);
    }

    if (eng.enable_mtp) try uploadDFlashWeights(eng, allocator, dir_path);

    try allocActAndKv(eng, opts.max_global_kv);
    eng.h_logits = try allocator.alloc(f32, cfg.vocab_size);
    try cuda.sync(ctx);

    const load_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1e6;
    var free_b: usize = 0;
    var total_b: usize = 0;
    cuda.getMemInfoOn(opts.gpu_id, &free_b, &total_b);
    std.debug.print(
        "[MUSE] Loaded GPU {d} in {d:.0}ms | target={d:.2}GB dflash={d:.2}GB kv_glb_cap={d} | VRAM {d:.2}/{d:.2}GB\n",
        .{
            opts.gpu_id,
            load_ms,
            @as(f64, @floatFromInt(eng.target_slab_bytes)) / 1e9,
            @as(f64, @floatFromInt(eng.dflash_slab_bytes)) / 1e9,
            eng.global_kv_cap,
            @as(f64, @floatFromInt(total_b - free_b)) / 1e9,
            @as(f64, @floatFromInt(total_b)) / 1e9,
        },
    );
    return eng;
}

pub fn deinitMuseEngine(eng: *types.MuseEngine) void {
    cuda.bindThread(eng.ctx);
    for (eng.graph_verify_greedy) |og| if (og) |g| cuda.graphDestroy(g);
    for (eng.graph_draft_greedy) |og| if (og) |g| cuda.graphDestroy(g);
    cuda.free(eng.kv_slab);
    if (eng.df_kv_slab) |p| cuda.free(p);
    cuda.free(eng.act_slab);
    if (eng.dflash_slab) |p| cuda.free(p);
    cuda.free(eng.target_slab);
    cuda.destroy(eng.ctx);
    if (eng.h_logits.len > 0) eng.allocator.free(eng.h_logits);
    eng.allocator.destroy(eng);
}
