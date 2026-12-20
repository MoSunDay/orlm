const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const kv_pool = @import("../cache/kv_pool.zig");
const qsa_pool = @import("../cache/qsa_pool.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const salt_cache = @import("../cache/salt/root.zig");
const types = @import("types.zig");
const tp_plan = @import("tp_plan.zig");
const tp_comm = @import("tp_comm.zig");
const loop_block = @import("loop_block.zig");
const global_loop_mod = @import("global_loop.zig");
const cuda_graphs = @import("cuda_graphs.zig");
const vision_mod = @import("../vision/root.zig");
const dynareason_bank = @import("dynareason_bank.zig");
const dynareason_gen = @import("dynareason_gen.zig");
const dynareason_loader = @import("dynareason_loader.zig");

const ScratchPlan = struct {
    off: usize = 0,
};

fn reserveScratch(p: *ScratchPlan, bytes: usize) usize {
    const a = std.mem.alignForward(usize, p.off, 256);
    p.off = a + @max(bytes, 256);
    return a;
}

pub fn finishInit(
    self: *types.Engine,
    allocator: std.mem.Allocator,
    cfg: gguf.ModelConfig,
    gpu_ids: []const i32,
    cuda_ctxs: []const *cuda.CudaCtx,
    stage_ranges: []const types.StageRange,
    w_devs: []const [*]u8,
    w_bytes: []const usize,
    stage_attn_cnt: []const usize,
    stage_recr_cnt: []const usize,
    stage_qsa_cnt: []const usize,
    token_embd: ?types.GpuTensor,
    mtp_token_embd: ?types.GpuTensor,
    host_embed_bf16: ?[]const u8,
    output_norm: ?[*]const f32,
    trunk_hc_mixer: types.HyperConnWeights,
    output_lm_head: types.GpuTensor,
    mtp_lm_head_q4: ?types.Int4G32Head,
    ple: types.PleWeights,
    loop: loop_block.LoopBlockWeights,
    global_loop: global_loop_mod.GlobalLoopWeights,
    vision: vision_mod.VisionWeights,
    layers: []types.LayerWeights,
    mtp: types.MtpWeights,
    gdn_head_grouped: c_int,
    is_fp8_model: bool,
    opts: types.InitOptions,
) !*types.Engine {
    const n_stages = gpu_ids.len;
    const is_tp = (opts.parallel_mode == .tp and n_stages >= 2);
    const eff_cfg = if (is_tp) try tp_plan.computeTpLocalConfig(cfg, n_stages) else cfg;
    const n_embd: usize = eff_cfg.embedding_length;
    const hc_dim: usize = gguf.hcDim(eff_cfg);
    const hc_lowrank: usize = @max(@as(usize, eff_cfg.hc_lowrank), @max(@as(usize, eff_cfg.hc_count), @max(loop.gate_rank, global_loop.gate_rank)));
    const n_ff: usize = @max(@as(usize, eff_cfg.feed_forward_length), @max(@as(usize, eff_cfg.moe_intermediate_size), @as(usize, eff_cfg.shared_expert_intermediate_size)));
    const q_full_dim: usize = @as(usize, eff_cfg.head_count) * eff_cfg.key_length * 2;
    const q_dim: usize = @as(usize, eff_cfg.head_count) * eff_cfg.key_length;
    const kv_dim: usize = @as(usize, eff_cfg.head_count_kv) * eff_cfg.key_length;
    const conv_dim: usize = 2 * @as(usize, eff_cfg.ssm_group_count) * eff_cfg.ssm_state_size + eff_cfg.ssm_inner_size;
    const max_deq_elems: usize = @max(
        @max(n_ff * n_embd, conv_dim * n_embd),
        @max(@max(q_full_dim * n_embd, 2 * n_embd * n_embd), @max(hc_dim * n_embd, hc_dim * hc_lowrank)),
    );
    const max_deq_bytes: usize = max_deq_elems * 2;
    const gdn_ws_bytes: usize = if (eff_cfg.ssm_time_step_rank <= 32) 160 * 1024 * 1024 else 200 * 1024 * 1024;
    const attn_scratch_bytes: usize = @max(@as(usize, 16 * 1024 * 1024), types.MAX_VERIFY_M * eff_cfg.head_count * 64 * 260 * @sizeOf(f32));

    const stages = try allocator.alloc(types.GpuStage, n_stages);
    errdefer allocator.free(stages);

    // 1. Allocate per-stage scratch buffers & recurrent slots first (before sizing KV pool!)
    var inited_stages: usize = 0;
    errdefer {
        for (0..inited_stages) |s| {
            cuda.hostFree(@ptrCast(stages[s].h_verify_pinned));
            cuda.hostFree(@ptrCast(stages[s].h_step_params));
            recurrent_slot.deinit(&stages[s].rs_slot);
            cuda.freeOn(stages[s].device_id, @ptrCast(stages[s].scratch_base));
        }
    }

    const eff_batch: usize = @max(@as(usize, 1), @min(types.MAX_BATCH, opts.max_batch));

    for (0..n_stages) |s| {
        const dev_id = gpu_ids[s];
        const r = stage_ranges[s];
        const is_last = is_tp or (s == n_stages - 1);
        const has_ple = ple.present and cfg.ple_layer_id >= 0 and
            @as(usize, @intCast(cfg.ple_layer_id)) >= r.start and
            @as(usize, @intCast(cfg.ple_layer_id)) < r.end;
        const has_mtp = is_last and mtp.present;

        var sp = ScratchPlan{};
        const o_tok_ids = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @sizeOf(i32));
        const o_pt = reserveScratch(&sp, eff_batch * types.MAX_PAGES_PER_CTX * @sizeOf(i32));
        const o_mtp_pt = reserveScratch(&sp, if (has_mtp) types.MAX_PAGES_PER_CTX * @sizeOf(i32) else 256);
        const o_x_cur = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32));
        const o_x_norm = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32));
        const o_x_f16 = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(n_ff, hc_dim) * 2);
        const o_x_q8 = reserveScratch(&sp, if (!is_fp8_model) types.MAX_VERIFY_M * (n_ff / 32) * 36 else 256);
        const o_ffn_q8 = reserveScratch(&sp, if (!is_fp8_model) types.MAX_VERIFY_M * (n_ff / 32) * 36 else 256);
        const o_q_full = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(q_full_dim, conv_dim) * @sizeOf(f32));
        const o_q_rot = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(q_dim, conv_dim) * @sizeOf(f32));
        const o_gate = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(q_dim, eff_cfg.ssm_inner_size) * @sizeOf(f32));
        const o_k = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(kv_dim, eff_cfg.ssm_time_step_rank) * @sizeOf(f32));
        const o_v = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(kv_dim, eff_cfg.ssm_time_step_rank) * @sizeOf(f32));
        const o_attn_out = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(q_dim, eff_cfg.ssm_inner_size) * @sizeOf(f32));
        const o_attn_out_f16 = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @max(q_dim, eff_cfg.ssm_inner_size) * 2);
        const o_delta = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32));
        const o_ffn_gate = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * n_ff * @sizeOf(f32));
        const o_ffn_up = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * n_ff * @sizeOf(f32));

        // Qwen4 HC scratch (and 1-row scratch for Dense Qwen3.8 Global Context Review!)
        const has_gl_s = global_loop.present and (is_tp or global_loop.stage_idx == s);
        const o_hc_mid = reserveScratch(&sp, if (cfg.is_qwen4) types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else if (has_gl_s) hc_dim * @sizeOf(f32) else 256);
        const o_hc_low = reserveScratch(&sp, if (cfg.is_qwen4) types.MAX_PREFILL_CHUNK * hc_lowrank * @sizeOf(f32) else if (has_gl_s) @max(hc_lowrank, 128) * @sizeOf(f32) else 256);
        const o_hc_low_f16 = reserveScratch(&sp, if (cfg.is_qwen4) types.MAX_PREFILL_CHUNK * hc_lowrank * 2 else 256);
        const o_hc_sub = reserveScratch(&sp, if (cfg.is_qwen4) types.MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else if (has_gl_s) n_embd * @sizeOf(f32) else 256);
        const o_hc_sub_f16 = reserveScratch(&sp, if (cfg.is_qwen4) types.MAX_PREFILL_CHUNK * n_embd * 2 else 256);
        const o_hc_inject = reserveScratch(&sp, if (cfg.is_qwen4) types.MAX_VERIFY_M * cfg.hc_count * @sizeOf(f32) else 256);

        // Qwen4 MoE scratch
        const moe_exp: usize = if (gguf.isMoe(cfg)) cfg.num_experts else 1;
        const moe_topk: usize = if (gguf.isMoe(cfg)) cfg.num_experts_per_tok else 1;
        const moe_inter: usize = if (gguf.isMoe(eff_cfg)) eff_cfg.moe_intermediate_size else 1;
        const o_moe_logits = reserveScratch(&sp, if (gguf.isMoe(cfg)) types.MAX_PREFILL_CHUNK * moe_exp * @sizeOf(f32) else 256);
        const o_moe_topk_ids = reserveScratch(&sp, if (gguf.isMoe(cfg)) types.MAX_PREFILL_CHUNK * moe_topk * @sizeOf(i32) else 256);
        const o_moe_topk_w = reserveScratch(&sp, if (gguf.isMoe(cfg)) types.MAX_PREFILL_CHUNK * moe_topk * @sizeOf(f32) else 256);
        const o_moe_inter = reserveScratch(&sp, if (gguf.isMoe(cfg)) types.MAX_VERIFY_M * moe_topk * moe_inter * @sizeOf(f32) else 256);
        const o_moe_down = reserveScratch(&sp, if (gguf.isMoe(cfg)) types.MAX_VERIFY_M * moe_topk * n_embd * @sizeOf(f32) else 256);
        const o_moe_meta = reserveScratch(&sp, if (gguf.isMoe(cfg)) 1024 * @sizeOf(i32) else 256);
        const o_shared_gl = reserveScratch(&sp, if (gguf.isMoe(cfg)) types.MAX_PREFILL_CHUNK * @sizeOf(f32) else 256);
        const o_shared_out = reserveScratch(&sp, if (gguf.isMoe(cfg)) types.MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);

        // Qwen4 QSA scratch
        const qsa_qk_dim: usize = if (gguf.hasQsa(cfg)) (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim else 1;
        const qsa_q_dim: usize = if (gguf.hasQsa(cfg)) cfg.indexer_n_heads * cfg.indexer_head_dim else 1;
        const qsa_block_topk: usize = if (gguf.hasQsa(cfg)) cfg.indexer_budget / cfg.indexer_compress_ratio else 1;
        const o_qsa_qk = reserveScratch(&sp, if (gguf.hasQsa(cfg)) types.MAX_PREFILL_CHUNK * qsa_qk_dim * @sizeOf(f32) else 256);
        const o_qsa_qf16 = reserveScratch(&sp, if (gguf.hasQsa(cfg)) types.MAX_PREFILL_CHUNK * qsa_q_dim * 2 else 256);
        const o_qsa_topb = reserveScratch(&sp, if (gguf.hasQsa(cfg)) types.MAX_PREFILL_CHUNK * qsa_block_topk * @sizeOf(i32) else 256);

        // GLM-5.4 Loop Transformer & Round-2 Global Review scratch
        const has_loop_here = loop.present and loop.stage_idx == s;
        const has_global_here = global_loop.present and (is_tp or global_loop.stage_idx == s);
        const loop_m_cap: usize = if (has_loop_here) types.MAX_PREFILL_CHUNK else (if (has_global_here) @as(usize, 1) else 0);
        const eff_gate_r: usize = @max(if (has_loop_here) loop.gate_rank else 0, if (has_global_here) global_loop.gate_rank else 0);
        const eff_lora_r: usize = @max(if (has_loop_here) loop.lora_rank else 0, if (has_global_here) global_loop.lora_rank else 0);
        const max_gl_rows: usize = @max(types.MAX_VERIFY_M, types.MAX_BATCH);
        const o_loop_h0 = reserveScratch(&sp, if (loop_m_cap > 0) loop_m_cap * hc_dim * @sizeOf(f32) else 256);
        const o_loop_h1 = reserveScratch(&sp, if (loop_m_cap > 0) loop_m_cap * hc_dim * @sizeOf(f32) else 256);
        const o_loop_diff = reserveScratch(&sp, if (loop_m_cap > 0) loop_m_cap * hc_dim * @sizeOf(f32) else 256);
        const o_loop_low_b = reserveScratch(&sp, if (loop_m_cap > 0) loop_m_cap * @max(eff_gate_r, 128) * @sizeOf(f32) else 256);
        const o_loop_lora_mid = reserveScratch(&sp, if (loop_m_cap > 0) loop_m_cap * @max(eff_lora_r, 64) * @sizeOf(f32) else 256);
        const o_loop_qsa_topb = reserveScratch(&sp, if (has_loop_here and gguf.hasQsa(cfg) and loop.n_loop_attn > 0) loop.n_loop_attn * types.MAX_PREFILL_CHUNK * qsa_block_topk * @sizeOf(i32) else 256);
        const o_global_h20 = reserveScratch(&sp, if (has_global_here) max_gl_rows * hc_dim * @sizeOf(f32) else 256);
        const o_global_h40 = reserveScratch(&sp, if (has_global_here) max_gl_rows * hc_dim * @sizeOf(f32) else 256);
        const o_global_h20_cur = reserveScratch(&sp, if (has_global_here) hc_dim * @sizeOf(f32) else 256);

        // Qwen4 PLE scratch
        const ple_dim: usize = if (has_ple) cfg.ple_embed_dim else 1;
        const o_ple_embd = reserveScratch(&sp, if (has_ple) types.MAX_PREFILL_CHUNK * ple_dim * @sizeOf(f32) else 256);
        const o_ple_embd16 = reserveScratch(&sp, if (has_ple) types.MAX_PREFILL_CHUNK * ple_dim * 2 else 256);
        const o_ple_key = reserveScratch(&sp, if (has_ple) types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
        const o_ple_val = reserveScratch(&sp, if (has_ple) types.MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);
        const o_ple_qn = reserveScratch(&sp, if (has_ple) types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
        const o_ple_gvn = reserveScratch(&sp, if (has_ple) types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);

        // Last-stage MTP & Logits scratch
        const o_h_nextn_batch = reserveScratch(&sp, if (has_mtp) types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
        const o_mtp_embd = reserveScratch(&sp, if (has_mtp) types.MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);
        const o_mtp_h = reserveScratch(&sp, if (has_mtp) types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
        const o_mtp_h_draft = reserveScratch(&sp, if (has_mtp) hc_dim * @sizeOf(f32) else 256);
        const o_mtp_e_proj = reserveScratch(&sp, if (has_mtp and cfg.is_qwen4) types.MAX_PREFILL_CHUNK * n_embd * @sizeOf(f32) else 256);
        const o_mtp_h_proj = reserveScratch(&sp, if (has_mtp and cfg.is_qwen4) types.MAX_PREFILL_CHUNK * hc_dim * @sizeOf(f32) else 256);
        const o_mtp_cat32 = reserveScratch(&sp, if (has_mtp and !cfg.is_qwen4) types.MAX_PREFILL_CHUNK * n_embd * 2 * @sizeOf(f32) else 256);
        const o_mtp_cat16 = reserveScratch(&sp, if (has_mtp and !cfg.is_qwen4) types.MAX_PREFILL_CHUNK * n_embd * 2 * 2 else 256);
        const o_mtp_catq8 = reserveScratch(&sp, if (has_mtp and !cfg.is_qwen4 and !is_fp8_model) types.MAX_VERIFY_M * (n_embd * 2 / 32) * 36 else 256);
        const o_logits = reserveScratch(&sp, if (is_last) types.MAX_VERIFY_M * eff_cfg.vocab_size * @sizeOf(f32) else 256);
        const o_argmax = reserveScratch(&sp, if (is_last) types.MAX_VERIFY_M * @sizeOf(i32) else 256);
        const o_think_probe = reserveScratch(&sp, if (is_last) types.MAX_VERIFY_M * 4 * @sizeOf(f32) else 256);
        const o_mtp_draft_ids = reserveScratch(&sp, if (has_mtp) (types.MAX_VERIFY_M + 2) * @sizeOf(i32) else 256);
        std.debug.assert(o_think_probe - o_argmax == types.VERIFY_PROBE_OFF);
        std.debug.assert(o_mtp_draft_ids - o_argmax == types.VERIFY_DRAFT_OFF);

        const o_attn_scr = reserveScratch(&sp, attn_scratch_bytes);
        const o_gdn_ws = reserveScratch(&sp, gdn_ws_bytes);
        const o_deq0 = reserveScratch(&sp, max_deq_bytes);
        const o_deq1 = reserveScratch(&sp, max_deq_bytes);
        const o_qkv_save = reserveScratch(&sp, @max(stage_recr_cnt[s], 1) * types.MAX_VERIFY_M * conv_dim * @sizeOf(f32));
        const o_mrope_t = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @sizeOf(i32));
        const o_mrope_h = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @sizeOf(i32));
        const o_mrope_w = reserveScratch(&sp, types.MAX_PREFILL_CHUNK * @sizeOf(i32));
        const need_vis_chunk = vision.present and (s == 0 or is_tp);
        const o_vis_chunk = reserveScratch(&sp, if (need_vis_chunk) types.MAX_PREFILL_CHUNK * n_embd * @sizeOf(u16) else 256);
        const o_step_params = reserveScratch(&sp, 32 * @sizeOf(i32));
        const o_batch_meta = reserveScratch(&sp, @sizeOf(cuda.c.orlm_batch_meta_t));

        const scratch_raw = try cuda.mallocOn(dev_id, sp.off);
        errdefer cuda.freeOn(dev_id, scratch_raw);
        const sb: [*]u8 = @ptrCast(scratch_raw);

        const h_step_raw = try cuda.hostAlloc(48 * @sizeOf(i32));
        errdefer cuda.hostFree(h_step_raw);
        const h_step_params: [*]i32 = @ptrCast(@alignCast(h_step_raw));

        const h_verify_raw = try cuda.hostAlloc(types.VERIFY_PINNED_BYTES);
        errdefer cuda.hostFree(h_verify_raw);
        const h_verify_pinned: [*]u8 = @ptrCast(h_verify_raw);

        // Stage recurrent slot (on last stage with QSA+MTP, +1 QSA ring for MTP!)
        const stage_qsa_rings = stage_qsa_cnt[s] + (if (gguf.hasQsa(cfg) and has_mtp) @as(usize, 1) else 0);
        const h_nextn_dim: usize = if (is_last) hc_dim else 0;
        const rs_slot = try recurrent_slot.initStageSlots(
            eff_cfg,
            dev_id,
            eff_batch,
            stage_recr_cnt[s],
            has_ple,
            stage_qsa_rings,
            h_nextn_dim,
            types.MAX_VERIFY_M,
        );

        stages[s] = types.GpuStage{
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
            .tp_rank = if (is_tp) s else 0,
            .tp_world_size = if (is_tp) n_stages else 1,
            .vocab_offset = if (is_tp) @intCast(tp_plan.vocabOffset(cfg, .{ .rank = s, .world_size = n_stages })) else 0,
            .local_vocab_size = @intCast(eff_cfg.vocab_size),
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
            .d_loop_h0 = @ptrCast(@alignCast(sb + o_loop_h0)),
            .d_loop_h1 = @ptrCast(@alignCast(sb + o_loop_h1)),
            .d_loop_diff = @ptrCast(@alignCast(sb + o_loop_diff)),
            .d_loop_low_b = @ptrCast(@alignCast(sb + o_loop_low_b)),
            .d_loop_lora_mid = @ptrCast(@alignCast(sb + o_loop_lora_mid)),
            .d_loop_qsa_top_blocks = @ptrCast(@alignCast(sb + o_loop_qsa_topb)),
            .d_global_h20_batch = @ptrCast(@alignCast(sb + o_global_h20)),
            .d_global_h40_batch = @ptrCast(@alignCast(sb + o_global_h40)),
            .d_global_h20_cur = @ptrCast(@alignCast(sb + o_global_h20_cur)),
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
            .d_think_probe = @ptrCast(@alignCast(sb + o_think_probe)),
            .d_mtp_draft_ids = @ptrCast(@alignCast(sb + o_mtp_draft_ids)),
            .d_attn_scratch = @ptrCast(@alignCast(sb + o_attn_scr)),
            .d_gdn_ws = @ptrCast(sb + o_gdn_ws),
            .d_gdn_ws_bytes = gdn_ws_bytes,
            .d_deq_f16 = .{ @ptrCast(sb + o_deq0), @ptrCast(sb + o_deq1) },
            .d_tmp_qkv_save = @ptrCast(@alignCast(sb + o_qkv_save)),
            .d_mrope_t = @ptrCast(@alignCast(sb + o_mrope_t)),
            .d_mrope_h = @ptrCast(@alignCast(sb + o_mrope_h)),
            .d_mrope_w = @ptrCast(@alignCast(sb + o_mrope_w)),
            .d_vis_chunk_f16 = @ptrCast(@alignCast(sb + o_vis_chunk)),
            .d_step_params = @ptrCast(@alignCast(sb + o_step_params)),
            .h_step_params = h_step_params,
            .d_batch_meta = @ptrCast(@alignCast(sb + o_batch_meta)),
            .h_batch_meta = @ptrCast(@alignCast(h_step_params + 32)),
            .h_verify_pinned = h_verify_pinned,
        };
        inited_stages = s + 1;
    }

    // 2. Auto-size FP8 KV Pool & QSA Compressed-K Pool across ALL stages!
    const headroom: usize = 640 * 1024 * 1024;
    var actual_pages: usize = @min(opts.kv_pages, types.MAX_PAGES_PER_CTX);
    const kv_lb = cuda.kvLayerBytes(eff_cfg.head_count_kv);
    for (stages) |st| {
        var free_b: usize = 0;
        var total_b: usize = 0;
        cuda.getMemInfoOn(st.device_id, &free_b, &total_b);
        var same_dev: usize = 0;
        for (stages) |other| if (other.device_id == st.device_id) {
            same_dev += 1;
        };
        const kv_layers_here = st.attn_count + (if (st.has_mtp) @as(usize, 1) else 0);
        const qsa_layers_here = if (gguf.hasQsa(eff_cfg)) (st.qsa_count * eff_batch + (if (st.has_mtp) @as(usize, 1) else 0)) else 0;
        const per_page_bytes = (kv_layers_here * kv_lb + qsa_layers_here * (cuda.KV_BLOCK_SIZE / 4) * eff_cfg.indexer_head_dim * 2) * @max(same_dev, 1);
        const vis_headroom: usize = if (vision.present and st.device_id == stages[0].device_id)
            vision_mod.loader.VISION_WORKSPACE_HEADROOM_BYTES
        else
            0;
        const stage_headroom = headroom + vis_headroom;
        if (per_page_bytes > 0) {
            const max_fit = if (free_b > stage_headroom) (free_b - stage_headroom) / per_page_bytes else 64;
            actual_pages = @min(actual_pages, max_fit);
        }
    }
    actual_pages = @max(actual_pages, 64);
    const max_qsa_blocks = actual_pages * (cuda.KV_BLOCK_SIZE / 4);

    var kv_inited: usize = 0;
    errdefer {
        for (0..kv_inited) |s| {
            if (stages[s].mtp_qsa_k_comp) |*mq| qsa_pool.deinit(mq);
            if (stages[s].qsa_k_comp) |*qk| qsa_pool.deinit(qk);
            if (stages[s].mtp_kv) |*mk| kv_pool.deinit(mk);
            kv_pool.deinit(&stages[s].main_kv);
        }
    }
    for (stages, 0..) |*st, s| {
        st.main_kv = try kv_pool.initOn(allocator, st.device_id, st.attn_count, eff_cfg.head_count_kv, actual_pages);
        if (st.has_mtp) {
            st.mtp_kv = try kv_pool.initOn(allocator, st.device_id, 1, eff_cfg.head_count_kv, actual_pages);
        }
        if (gguf.hasQsa(cfg) and st.qsa_count > 0) {
            st.qsa_k_comp = try qsa_pool.initOnSlots(st.device_id, eff_batch, st.qsa_count, max_qsa_blocks, cfg.indexer_head_dim);
        }
        if (gguf.hasQsa(cfg) and st.has_mtp) {
            st.mtp_qsa_k_comp = try qsa_pool.initOn(st.device_id, 1, max_qsa_blocks, cfg.indexer_head_dim);
        }
        kv_inited = s + 1;
    }

    const h_logits = try allocator.alloc(f32, cfg.vocab_size);
    errdefer allocator.free(h_logits);
    const embed_n = types.MAX_PREFILL_CHUNK * n_embd;
    const h_embed_raw = try cuda.hostAlloc(embed_n * @sizeOf(f32));
    errdefer cuda.hostFree(h_embed_raw);
    const h_embed_scratch: []f32 = @as([*]f32, @ptrCast(@alignCast(h_embed_raw)))[0..embed_n];

    const h_mtp_embed_raw = try cuda.hostAlloc(embed_n * @sizeOf(f32));
    errdefer cuda.hostFree(h_mtp_embed_raw);
    const h_mtp_embed_scratch: []f32 = @as([*]f32, @ptrCast(@alignCast(h_mtp_embed_raw)))[0..embed_n];

    const ple_n: usize = if (ple.present) types.MAX_PREFILL_CHUNK * cfg.ple_embed_dim else 1;
    const h_ple_raw = try cuda.hostAlloc(ple_n * @sizeOf(f32));
    errdefer cuda.hostFree(h_ple_raw);
    const h_ple_scratch: []f32 = @as([*]f32, @ptrCast(@alignCast(h_ple_raw)))[0..ple_n];

    const clamped_draft = @max(@as(usize, 1), @min(types.MAX_MTP_DRAFT, opts.mtp_draft_n));

    self.* = types.Engine{
        .allocator = allocator,
        .cfg = cfg,
        .local_cfg = eff_cfg,
        .parallel_mode = if (is_tp) .tp else .pp,
        .tp_allreduce_mode = opts.tp_allreduce_mode,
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
        .loop = loop,
        .global_loop = global_loop,
        .vision = vision,
        .vision_cache = if (vision.present and opts.mm_cache_mb > 0)
            vision_mod.mm_cache.initCache(allocator, opts.mm_cache_mb * 1024 * 1024)
        else
            null,
        .layers = layers,
        .mtp = mtp,
        .salt_mgr = undefined,
        .owns_cuda_ctxs = opts.owns_cuda_ctxs,
        .owns_ple_shards = opts.owns_ple_shards,
        .h_logits = h_logits,
        .use_mtp = mtp.present,
        .mtp_draft_n = clamped_draft,
        .adaptive_mtp_enabled = opts.adaptive_mtp,
        .use_cuda_graph = opts.use_cuda_graph,
        .max_batch = eff_batch,
        .think_suppress_default = opts.think_suppress,
        .think_budget_default = opts.think_budget,
        .think_early_gap_default = opts.think_early_gap,
        .loop_trigger_default = opts.loop_trigger_cfg,
        .ctx_review_default = opts.ctx_review_cfg,
        .clean_kv_audit_default = opts.clean_kv_audit,
        .deterministic_moe = opts.deterministic_moe,
        .prof_enabled = opts.profile_enabled or (opts.profile_json_path != null) or (std.posix.getenv("ORLM_PROFILE") != null),
        .prof_json_path = opts.profile_json_path,
    };

    var handles: [types.MAX_GPUS]salt_cache.StageCacheHandle = undefined;
    for (self.stages, 0..) |*st, s| {
        handles[s] = .{
            .cuda_ctx = st.cuda_ctx,
            .main_kv = &st.main_kv,
            .rs_slot = &st.rs_slot,
            .qsa_k_comp = if (st.qsa_k_comp != null) &st.qsa_k_comp.? else null,
            .mtp_kv = if (st.mtp_kv != null) &st.mtp_kv.? else null,
            .mtp_qsa_k_comp = if (st.mtp_qsa_k_comp != null) &st.mtp_qsa_k_comp.? else null,
        };
    }
    const last_st = &self.stages[self.stages.len - 1];
    const model_id_eff = opts.model_id orelse cfg.name;
    if (opts.shared_salt_store) |shared_store| {
        self.salt_mgr = try salt_cache.attachToStore(
            allocator,
            shared_store,
            false,
            model_id_eff,
            handles[0..n_stages],
            if (last_st.mtp_kv != null) &last_st.mtp_kv.? else null,
            if (last_st.mtp_qsa_k_comp != null) &last_st.mtp_qsa_k_comp.? else null,
        );
    } else {
        const host_ram_bytes = opts.host_ram_gb * 1024 * 1024 * 1024;
        self.salt_mgr = try salt_cache.init(
            allocator,
            model_id_eff,
            handles[0..n_stages],
            if (last_st.mtp_kv != null) &last_st.mtp_kv.? else null,
            if (last_st.mtp_qsa_k_comp != null) &last_st.mtp_qsa_k_comp.? else null,
            host_ram_bytes,
            opts.max_contexts,
            opts.spill_dir,
        );
    }

    const par_str: []const u8 = if (is_tp) "TP" else "PP";
    std.debug.print(
        "[ORLM] Ready ({s}, {s}, {d} GPU {s}): FP8-KV={d} pages ({d} tok), host-RAM={d}GB, max-ctx={d}, max-batch={d}, MTP={} (draft={d}, adaptive={}), graph={}, vision={} (mm-cache={d}MB), gpu-emb={}, gpu-mtp-emb={}\n",
        .{
            cfg.name,
            if (is_fp8_model) (if (cfg.is_qwen4) "Qwen4-MoE-FP8" else "FP8-Safetensors") else "GGUF",
            n_stages,
            par_str,
            actual_pages,
            actual_pages * cuda.KV_BLOCK_SIZE,
            opts.host_ram_gb,
            opts.max_contexts,
            self.max_batch,
            self.use_mtp,
            self.mtp_draft_n,
            self.adaptive_mtp_enabled,
            self.use_cuda_graph,
            self.vision.present,
            if (self.vision.present) opts.mm_cache_mb else 0,
            self.token_embd != null,
            self.mtp_token_embd != null,
        },
    );
    if (is_tp) {
        std.debug.print(
            "  [TP={d}] local_head_count={d} local_kv_heads={d} local_h_k={d} local_h_v={d} local_n_inter={d} local_vocab={d}\n",
            .{
                n_stages,
                eff_cfg.head_count,
                eff_cfg.head_count_kv,
                eff_cfg.ssm_group_count,
                eff_cfg.ssm_time_step_rank,
                if (gguf.isMoe(eff_cfg)) eff_cfg.moe_intermediate_size else eff_cfg.feed_forward_length,
                eff_cfg.vocab_size,
            },
        );
    }
    for (self.stages, 0..) |st, s| {
        var free_b: usize = 0;
        var total_b: usize = 0;
        cuda.getMemInfoOn(st.device_id, &free_b, &total_b);
        std.debug.print(
            "  Stage {d} [GPU {d}]: layers [{d}..{d}) (attn={d}, gdn={d}, ple={}, mtp={}), vocab=[{d}..{d}), weights={d:.2}GB, scratch={d:.2}GB, VRAM-free={d:.2}/{d:.2}GB\n",
            .{
                s,
                st.device_id,
                st.layer_start,
                st.layer_end,
                st.attn_count,
                st.recr_count,
                st.has_ple,
                st.has_mtp,
                st.vocab_offset,
                st.vocab_offset + st.local_vocab_size,
                @as(f64, @floatFromInt(st.weights_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(st.scratch_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(free_b)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(total_b)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
    }
    if (opts.dynareason_hooks_path) |hp| {
        const st0 = &self.stages[0];
        cuda.bindThread(st0.cuda_ctx);
        self.dynareason = try dynareason_loader.loadBankFromFiles(
            allocator,
            st0.cuda_ctx,
            st0.device_id,
            hp,
            opts.dynareason_dkw_path,
            opts.dynareason_top_k,
            opts.dynareason_abstain_threshold,
            opts.dynareason_fact_gate_floor,
        );
        try dynareason_gen.setWatchConfig(
            self.dynareason.?.gen_mgr,
            opts.dynareason_watch_dir,
            opts.dynareason_dkw_path,
            opts.dynareason_session_policy,
        );
        const kb_s = dynareason_bank.activeKbSha(self.dynareason.?);
        std.debug.print("[ORLM-DynaReason] Mounted Ontology-MoE hooks={s} experts={d} kb_sha={s} policy={s}\n", .{
            hp, dynareason_bank.activeNumExperts(self.dynareason.?), kb_s[0..12], @tagName(opts.dynareason_session_policy),
        });
    }
    if (self.use_cuda_graph and !self.prof_enabled and !is_tp) {
        cuda_graphs.warmupGraphs(self) catch |err| {
            std.debug.print("[ORLM] Warning: CUDA Graph pre-warm failed ({s}), falling back to lazy capture\n", .{@errorName(err)});
        };
    }
    return self;
}

/// Pre-capture fixed-topology CUDA Graphs for Decode + MTP + Commit at startup (zero GPU execution!).
/// Eliminates first-request cold-capture latency (~0.2-0.6s) so request #0 runs at steady-state tok/s!
pub fn deinit(self: *types.Engine) void {
    if (self.dynareason) |dr| dynareason_bank.deinit(dr);
    salt_cache.deinit(&self.salt_mgr);
    if (self.vision_cache) |*vc| vision_mod.mm_cache.deinitCache(vc);
    if (self.vision.present) vision_mod.loader.deinitVisionWeights(&self.vision);
    if (self.tp_ctx) |*tpc| tp_comm.deinit(tpc, self.stages[0].device_id, self.stages[1].device_id);
    if (self.loop.present) loop_block.deinitLoopWeights(&self.loop);
    if (self.parallel_mode == .tp) {
        for (self.stages) |*st| {
            if (st.tp_weights) |*tw| {
                if (tw.global_loop.present) global_loop_mod.deinitGlobalLoopWeights(&tw.global_loop);
            }
        }
    } else if (self.global_loop.present) {
        global_loop_mod.deinitGlobalLoopWeights(&self.global_loop);
    }
    cuda.hostFree(@ptrCast(self.h_ple_scratch.ptr));
    cuda.hostFree(@ptrCast(self.h_mtp_embed_scratch.ptr));
    cuda.hostFree(@ptrCast(self.h_embed_scratch.ptr));
    self.allocator.free(self.h_logits);
    if (self.owns_ple_shards and self.ple.shards.len > 0) self.allocator.free(self.ple.shards);
    if (self.parallel_mode == .tp) {
        for (self.stages) |*st| {
            if (st.tp_weights) |tw| self.allocator.free(tw.layers);
        }
    } else {
        self.allocator.free(self.layers);
    }
    for (self.stages) |*st| {
        cuda.bindThread(st.cuda_ctx);
        cuda.sync(st.cuda_ctx) catch {};
        cuda.dmaSync(st.cuda_ctx) catch {};
        for (&st.trunk_pre_ple_graphs) |*by_m| {
            for (by_m) |*by_p| {
                for (by_p) |*by_t| {
                    for (by_t) |*gopt| {
                        if (gopt.*) |g| {
                            cuda.graphDestroy(g);
                            gopt.* = null;
                        }
                    }
                }
            }
        }
        for (&st.trunk_graphs) |*by_m| {
            for (by_m) |*by_p| {
                for (by_p) |*by_t| {
                    for (by_t) |*by_s| {
                        for (by_s) |*gopt| {
                            if (gopt.*) |g| {
                                cuda.graphDestroy(g);
                                gopt.* = null;
                            }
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
        for (&st.global_review_graphs) |*by_s| {
            for (by_s) |*gopt| {
                if (gopt.*) |g| {
                    cuda.graphDestroy(g);
                    gopt.* = null;
                }
            }
        }
        for (&st.batch_pre_ple_graphs) |*by_b| {
            for (by_b) |*gopt| {
                if (gopt.*) |g| {
                    cuda.graphDestroy(g);
                    gopt.* = null;
                }
            }
        }
        for (&st.batch_graphs) |*by_b| {
            for (by_b) |*by_t| {
                for (by_t) |*gopt| {
                    if (gopt.*) |g| {
                        cuda.graphDestroy(g);
                        gopt.* = null;
                    }
                }
            }
        }
        cuda.hostFree(@ptrCast(st.h_verify_pinned));
        cuda.hostFree(@ptrCast(st.h_step_params));
        if (st.mtp_qsa_k_comp) |*mq| qsa_pool.deinit(mq);
        if (st.qsa_k_comp) |*qk| qsa_pool.deinit(qk);
        if (st.mtp_kv) |*mk| kv_pool.deinit(mk);
        kv_pool.deinit(&st.main_kv);
        recurrent_slot.deinit(&st.rs_slot);
        cuda.freeOn(st.device_id, @ptrCast(st.scratch_base));
        cuda.freeOn(st.device_id, @ptrCast(st.weights_dev));
        if (self.owns_cuda_ctxs) {
            cuda.destroy(st.cuda_ctx);
        }
    }
    self.allocator.free(self.stages);
    self.allocator.destroy(self);
}
