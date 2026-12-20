const std = @import("std");
const build_options = @import("build_options");
const gguf = @import("format/gguf.zig");
const safetensors = @import("format/safetensors.zig");
const tokenizer = @import("text/tokenizer.zig");
const salt_cache = if (!build_options.cpu_only) @import("cache/salt/root.zig") else struct {};
const model = if (!build_options.cpu_only) @import("model/root.zig") else struct {};
const server = if (!build_options.cpu_only) @import("server/root.zig") else struct {};
const muse = if (!build_options.cpu_only) @import("muse/root.zig") else struct {};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    if (build_options.cpu_only) {
        std.debug.print("orlm built with -Dcpu_only=true\n", .{});
        return;
    }

    var mode: []const u8 = "serve";
    var raw_models = std.ArrayList([]const u8).init(allocator);
    defer raw_models.deinit();
    var default_model_arg: ?[]const u8 = null;
    var host: []const u8 = "0.0.0.0";
    var port: u16 = 9001;
    var gpu_id: i32 = 0;
    var gpu_list_buf: [4]i32 = .{ 0, 0, 0, 0 };
    var gpu_list_len: usize = 0;
    var host_ram_gb: usize = 28;
    var host_ram_explicit: bool = false;
    var max_contexts: usize = 10;
    var spill_dir_arg: ?[]const u8 = null;
    var enable_mtp: bool = true;
    var mtp_draft_n: usize = 3;
    var mtp_draft_explicit: bool = false;
    var adaptive_mtp: bool = true;
    var use_cuda_graph: bool = true;
    var max_batch: usize = 4;
    var fp8_lm_head: bool = true;
    var fp8_dense: bool = false;
    var fp8_dense_mode: model.types.Fp8DenseMode = .off;
    var mtp_draft_quant: model.types.MtpDraftQuant = .int4;
    var lazy_gpu: bool = false;
    var keep_in_ram: bool = false;
    var pin_model_weights: bool = false;
    var think_suppress: bool = false;
    var think_budget: usize = 0;
    var think_early_gap: f32 = 3.6;
    var loop_weights_path: ?[]const u8 = null;
    var global_loop_weights_path: ?[]const u8 = null;
    var explicit_loop_dryrun: bool = false;
    var loop_trigger_cfg = @import("sampling/loop_trigger.zig").LoopTriggerConfig{};
    var ctx_review_cfg = @import("sampling/context_review.zig").ContextReviewConfig{};
    var clean_kv_audit: bool = false;
    var deterministic_moe: bool = false;
    var profile_enabled: bool = false;
    var profile_json_path: ?[]const u8 = null;
    var dump_layer: usize = 16;
    var dump_in_path: ?[]const u8 = null;
    var dump_out_path: ?[]const u8 = null;
    var dump_ref_logits: ?[]const u8 = null;
    var image_arg: ?[]const u8 = null;
    var detail_arg: []const u8 = "auto";
    var prompt_arg: []const u8 = "The capital of France is";
    var n_predict: usize = 32;
    var temp_arg: f32 = 0.0;
    var reasoning_effort_arg: []const u8 = "medium";
    var raw_prompt_arg: bool = false;
    var ctx_len: usize = 32768;
    var tp_iters: usize = 2000;
    var tp_mode_str: []const u8 = "auto";
    var parallel_mode: model.tp_plan.ParallelMode = .pp;
    var disable_vision: bool = false;
    var mm_cache_mb: usize = 512;
    var dr_hooks_path: ?[]const u8 = null;
    var dr_dkw_path: ?[]const u8 = null;
    var dr_dkwp_path: ?[]const u8 = null;
    var dr_watch_dir: ?[]const u8 = null;
    var dr_session_policy: model.dynareason_gen.SessionKbPolicy = .sticky;
    var dr_top_k: u32 = 2;
    var dr_abstain: f32 = 0.0;
    var dr_fact_floor: f32 = 0.0;
    var dr_h_in_path: ?[]const u8 = null;
    var dr_out_path: ?[]const u8 = null;
    var dr_layer: usize = 0;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "verify") or std.mem.eql(u8, a, "bench") or std.mem.eql(u8, a, "serve") or std.mem.eql(u8, a, "dump-hidden") or std.mem.eql(u8, a, "tp-bench") or std.mem.eql(u8, a, "vision-dump") or std.mem.eql(u8, a, "onto-parity")) {
            mode = a;
        } else if (std.mem.eql(u8, a, "-m") or std.mem.eql(u8, a, "--model")) {
            i += 1;
            if (i < args.len) try raw_models.append(args[i]);
        } else if (std.mem.eql(u8, a, "--default-model")) {
            i += 1;
            if (i < args.len) default_model_arg = args[i];
        } else if (std.mem.eql(u8, a, "--host")) {
            i += 1;
            if (i < args.len) host = args[i];
        } else if (std.mem.eql(u8, a, "--port")) {
            i += 1;
            if (i < args.len) port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--gpu")) {
            i += 1;
            if (i < args.len) {
                gpu_id = try std.fmt.parseInt(i32, args[i], 10);
                gpu_list_buf[0] = gpu_id;
                gpu_list_len = 1;
            }
        } else if (std.mem.eql(u8, a, "--gpus")) {
            i += 1;
            if (i < args.len) {
                gpu_list_len = 0;
                var git = std.mem.splitScalar(u8, args[i], ',');
                while (git.next()) |gs| {
                    const trimmed = std.mem.trim(u8, gs, " \t");
                    if (trimmed.len == 0) continue;
                    if (gpu_list_len < gpu_list_buf.len) {
                        gpu_list_buf[gpu_list_len] = try std.fmt.parseInt(i32, trimmed, 10);
                        gpu_list_len += 1;
                    }
                }
                if (gpu_list_len > 0) gpu_id = gpu_list_buf[0];
            }
        } else if (std.mem.eql(u8, a, "--mtp-draft")) {
            i += 1;
            if (i < args.len) {
                mtp_draft_n = try std.fmt.parseInt(usize, args[i], 10);
                mtp_draft_explicit = true;
            }
        } else if (std.mem.eql(u8, a, "--host-ram-gb")) {
            i += 1;
            if (i < args.len) {
                host_ram_gb = try std.fmt.parseInt(usize, args[i], 10);
                host_ram_explicit = true;
            }
        } else if (std.mem.eql(u8, a, "--max-contexts")) {
            i += 1;
            if (i < args.len) max_contexts = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--spill-dir")) {
            i += 1;
            if (i < args.len) spill_dir_arg = args[i];
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            enable_mtp = false;
        } else if (std.mem.eql(u8, a, "--adaptive-mtp")) {
            adaptive_mtp = true;
        } else if (std.mem.eql(u8, a, "--fixed-mtp") or std.mem.eql(u8, a, "--no-adaptive-mtp")) {
            adaptive_mtp = false;
        } else if (std.mem.eql(u8, a, "--cuda-graph")) {
            use_cuda_graph = true;
        } else if (std.mem.eql(u8, a, "--no-cuda-graph")) {
            use_cuda_graph = false;
        } else if (std.mem.eql(u8, a, "--max-batch")) {
            i += 1;
            if (i < args.len) max_batch = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--deterministic-moe")) {
            deterministic_moe = true;
        } else if (std.mem.eql(u8, a, "--profile")) {
            profile_enabled = true;
        } else if (std.mem.eql(u8, a, "--profile-json")) {
            i += 1;
            if (i < args.len) {
                profile_json_path = args[i];
                profile_enabled = true;
            }
        } else if (std.mem.eql(u8, a, "--bf16-lm-head")) {
            fp8_lm_head = false;
        } else if (std.mem.eql(u8, a, "--fp8-dense") or std.mem.eql(u8, a, "--fp8-dense=safe")) {
            fp8_dense = true;
            fp8_dense_mode = .safe;
        } else if (std.mem.eql(u8, a, "--fp8-dense=all")) {
            fp8_dense = true;
            fp8_dense_mode = .all;
        } else if (std.mem.eql(u8, a, "--bf16-dense") or std.mem.eql(u8, a, "--fp8-dense=off")) {
            fp8_dense = false;
            fp8_dense_mode = .off;
        } else if (std.mem.eql(u8, a, "--mtp-draft-quant=bf16")) {
            mtp_draft_quant = .bf16;
        } else if (std.mem.eql(u8, a, "--mtp-draft-quant=fp8")) {
            mtp_draft_quant = .fp8;
        } else if (std.mem.eql(u8, a, "--mtp-draft-quant=int4")) {
            mtp_draft_quant = .int4;
        } else if (std.mem.eql(u8, a, "--mtp-draft-quant")) {
            i += 1;
            if (i < args.len) {
                if (std.mem.eql(u8, args[i], "bf16")) mtp_draft_quant = .bf16 else if (std.mem.eql(u8, args[i], "fp8")) mtp_draft_quant = .fp8 else if (std.mem.eql(u8, args[i], "int4")) mtp_draft_quant = .int4;
            }
        } else if (std.mem.eql(u8, a, "--lazy-gpu")) {
            lazy_gpu = true;
            keep_in_ram = true;
        } else if (std.mem.eql(u8, a, "--keep-in-ram")) {
            keep_in_ram = true;
        } else if (std.mem.eql(u8, a, "--pin-model-weights")) {
            pin_model_weights = true;
        } else if (std.mem.eql(u8, a, "--think-suppress")) {
            think_suppress = true;
        } else if (std.mem.eql(u8, a, "--think-budget")) {
            i += 1;
            if (i < args.len) think_budget = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--think-early-gap")) {
            i += 1;
            if (i < args.len) think_early_gap = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--loop-weights")) {
            i += 1;
            if (i < args.len) loop_weights_path = args[i];
        } else if (std.mem.eql(u8, a, "--global-loop-weights")) {
            i += 1;
            if (i < args.len) {
                global_loop_weights_path = args[i];
                loop_trigger_cfg.enabled = true;
                if (!explicit_loop_dryrun) loop_trigger_cfg.dry_run = false;
            }
        } else if (std.mem.eql(u8, a, "--loop-probe-dryrun")) {
            explicit_loop_dryrun = true;
            loop_trigger_cfg.enabled = true;
            loop_trigger_cfg.dry_run = true;
        } else if (std.mem.eql(u8, a, "--loop-force-all")) {
            loop_trigger_cfg.enabled = true;
            loop_trigger_cfg.force_all = true;
        } else if (std.mem.eql(u8, a, "--loop-margin-tau")) {
            i += 1;
            if (i < args.len) loop_trigger_cfg.tau_margin = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--loop-entropy-tau")) {
            i += 1;
            if (i < args.len) loop_trigger_cfg.tau_entropy = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--loop-struct-margin-tau")) {
            i += 1;
            if (i < args.len) loop_trigger_cfg.tau_struct_margin = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--loop-max-k")) {
            i += 1;
            if (i < args.len) loop_trigger_cfg.max_k = try std.fmt.parseInt(u8, args[i], 10);
        } else if (std.mem.eql(u8, a, "--global-context-review")) {
            clean_kv_audit = true;
            loop_trigger_cfg.enabled = true;
        } else if (std.mem.eql(u8, a, "--in-think-review")) {
            ctx_review_cfg.enabled = true;
            loop_trigger_cfg.enabled = true;
        } else if (std.mem.eql(u8, a, "--dump-layer")) {
            i += 1;
            if (i < args.len) dump_layer = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--dump-in")) {
            i += 1;
            if (i < args.len) dump_in_path = args[i];
        } else if (std.mem.eql(u8, a, "--dump-out")) {
            i += 1;
            if (i < args.len) dump_out_path = args[i];
        } else if (std.mem.eql(u8, a, "--dump-ref-logits")) {
            i += 1;
            if (i < args.len) dump_ref_logits = args[i];
        } else if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--prompt")) {
            i += 1;
            if (i < args.len) prompt_arg = args[i];
        } else if (std.mem.eql(u8, a, "-n") or std.mem.eql(u8, a, "--max-tokens")) {
            i += 1;
            if (i < args.len) n_predict = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--temperature")) {
            i += 1;
            if (i < args.len) temp_arg = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--reasoning-effort")) {
            i += 1;
            if (i < args.len) reasoning_effort_arg = args[i];
        } else if (std.mem.eql(u8, a, "--raw-prompt")) {
            raw_prompt_arg = true;
        } else if (std.mem.eql(u8, a, "--ctx")) {
            i += 1;
            if (i < args.len) ctx_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--iters")) {
            i += 1;
            if (i < args.len) tp_iters = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--tp-allreduce")) {
            i += 1;
            if (i < args.len) tp_mode_str = args[i];
        } else if (std.mem.eql(u8, a, "--parallel")) {
            i += 1;
            if (i < args.len) parallel_mode = try model.tp_plan.parseParallelMode(args[i]);
        } else if (std.mem.eql(u8, a, "--no-vision")) {
            disable_vision = true;
        } else if (std.mem.eql(u8, a, "--mm-cache-mb")) {
            i += 1;
            if (i < args.len) mm_cache_mb = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--image")) {
            i += 1;
            if (i < args.len) image_arg = args[i];
        } else if (std.mem.eql(u8, a, "--detail")) {
            i += 1;
            if (i < args.len) detail_arg = args[i];
        } else if (std.mem.eql(u8, a, "--dynareason-hooks")) {
            i += 1;
            if (i < args.len) dr_hooks_path = args[i];
        } else if (std.mem.eql(u8, a, "--dynareason-dkw")) {
            i += 1;
            if (i < args.len) dr_dkw_path = args[i];
        } else if (std.mem.eql(u8, a, "--dynareason-dkwp")) {
            i += 1;
            if (i < args.len) dr_dkwp_path = args[i];
        } else if (std.mem.eql(u8, a, "--dynareason-watch-dir")) {
            i += 1;
            if (i < args.len) dr_watch_dir = args[i];
        } else if (std.mem.eql(u8, a, "--dynareason-session-policy")) {
            i += 1;
            if (i < args.len) {
                if (std.mem.eql(u8, args[i], "latest")) dr_session_policy = .latest else dr_session_policy = .sticky;
            }
        } else if (std.mem.eql(u8, a, "--dynareason-top-k")) {
            i += 1;
            if (i < args.len) dr_top_k = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--dynareason-abstain")) {
            i += 1;
            if (i < args.len) dr_abstain = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--dynareason-fact-floor")) {
            i += 1;
            if (i < args.len) dr_fact_floor = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--dynareason-h-in")) {
            i += 1;
            if (i < args.len) dr_h_in_path = args[i];
        } else if (std.mem.eql(u8, a, "--dynareason-out")) {
            i += 1;
            if (i < args.len) dr_out_path = args[i];
        } else if (std.mem.eql(u8, a, "--dynareason-layer")) {
            i += 1;
            if (i < args.len) dr_layer = try std.fmt.parseInt(usize, args[i], 10);
        }
    }

    if (gpu_list_len == 0) {
        gpu_list_buf[0] = gpu_id;
        gpu_list_len = 1;
    }
    const default_gpus = gpu_list_buf[0..gpu_list_len];

    const cuda_ffi = @import("ffi/cuda.zig");
    const tp_allreduce_mode: cuda_ffi.TpTransport = if (std.mem.eql(u8, tp_mode_str, "host"))
        cuda_ffi.c.ORLM_TP_ZERO_COPY_HOST
    else if (std.mem.eql(u8, tp_mode_str, "p2p"))
        cuda_ffi.c.ORLM_TP_DIRECT_P2P
    else if (std.mem.eql(u8, tp_mode_str, "event"))
        cuda_ffi.c.ORLM_TP_EVENT_BOUNCE
    else
        cuda_ffi.c.ORLM_TP_AUTO;

    if (std.mem.eql(u8, mode, "tp-bench")) {
        const g0 = default_gpus[0];
        const g1 = if (default_gpus.len >= 2) default_gpus[1] else default_gpus[0];
        try model.tp_bench.runTpBench(allocator, g0, g1, tp_iters, tp_allreduce_mode);
        return;
    }
    if (std.mem.eql(u8, mode, "onto-parity")) {
        try model.dynareason_loader.runOntoParityCli(allocator, .{
            .device_id = default_gpus[0],
            .hooks_path = dr_hooks_path orelse return error.MissingDynareasonHooks,
            .dkw_path = dr_dkw_path,
            .dkwp_path = dr_dkwp_path,
            .h_in_path = dr_h_in_path orelse return error.MissingDynareasonHiddenIn,
            .out_path = dr_out_path orelse return error.MissingDynareasonOut,
            .layer_idx = dr_layer,
            .top_k = dr_top_k,
            .abstain_threshold = dr_abstain,
            .fact_gate_floor = dr_fact_floor,
        });
        return;
    }

    if (raw_models.items.len == 0) {
        try raw_models.append("/opt/models/Qwen3.8-27B-FP8");
    }

    var specs = try allocator.alloc(model.ModelSpec, raw_models.items.len);
    defer allocator.free(specs);
    for (raw_models.items, 0..) |rm, idx| {
        specs[idx] = try model.parseModelSpec(rm, default_gpus);
    }

    if (specs.len == 1 and muse.loader.isMuseModelDir(allocator, specs[0].path)) {
        const eff_draft = specs[0].mtp_draft_override orelse (if (mtp_draft_explicit) mtp_draft_n else @as(usize, 15));
        try muse.runMuseCli(allocator, .{
            .mode = mode,
            .model_path = specs[0].path,
            .model_id = specs[0].id,
            .gpu_id = model.model_spec.gpuIdsSlice(&specs[0])[0],
            .host = host,
            .port = port,
            .prompt = prompt_arg,
            .max_tokens = n_predict,
            .temperature = temp_arg,
            .enable_mtp = specs[0].enable_mtp_override orelse enable_mtp,
            .mtp_draft_n = eff_draft,
            .use_cuda_graph = use_cuda_graph,
            .enable_global_context_review = clean_kv_audit,
            .enable_think_suppress = think_suppress,
            .think_budget = think_budget,
            .think_early_gap = think_early_gap,
            .reasoning_effort = reasoning_effort_arg,
            .dump_out = dump_out_path,
            .raw_prompt = raw_prompt_arg,
        });
        return;
    }

    var default_spill_buf: [128]u8 = undefined;
    const spill_dir = spill_dir_arg orelse try std.fmt.bufPrint(&default_spill_buf, "/opt/orlm/spill/gpu{d}", .{gpu_id});

    // Multi-model Host-RAM resident server mode (or explicit --keep-in-ram / --lazy-gpu)!
    if (std.mem.eql(u8, mode, "serve") and (specs.len > 1 or keep_in_ram)) {
        const eff_host_ram_gb: usize = if (host_ram_explicit) host_ram_gb else @min(host_ram_gb, 16);
        const t0 = std.time.milliTimestamp();
        std.debug.print("[ORLM] Pre-baking {d} model(s) into Host RAM (salt_arena={d}GB, max_sessions={d}, pin_weights={})...\n", .{
            specs.len, eff_host_ram_gb, max_contexts, pin_model_weights,
        });

        var images = try allocator.alloc(*model.HostModelImage, specs.len);
        var n_baked: usize = 0;
        errdefer {
            for (0..n_baked) |k| model.deinitImage(images[k]);
            allocator.free(images);
        }

        var total_ram_bytes: usize = 0;
        for (specs, 0..) |*sp, idx| {
            const gslice = model.model_spec.gpuIdsSlice(sp);
            const is_qwen4_hint = std.mem.indexOf(u8, sp.path, "Qwen4") != null or std.mem.indexOf(u8, sp.path, "qwen4") != null;
            const eff_mtp_draft = sp.mtp_draft_override orelse (if (mtp_draft_explicit) mtp_draft_n else (if (is_qwen4_hint) @as(usize, 5) else mtp_draft_n));
            const init_opts = model.InitOptions{
                .device_id = gslice[0],
                .gpu_ids = gslice,
                .host_ram_gb = eff_host_ram_gb,
                .max_contexts = max_contexts,
                .spill_dir = spill_dir,
                .enable_mtp = sp.enable_mtp_override orelse enable_mtp,
                .mtp_draft_n = eff_mtp_draft,
                .adaptive_mtp = adaptive_mtp,
                .use_cuda_graph = use_cuda_graph,
                .max_batch = max_batch,
                .fp8_lm_head = sp.fp8_lm_head_override orelse fp8_lm_head,
                .fp8_dense = sp.fp8_dense_override orelse fp8_dense,
                .fp8_dense_mode = if (sp.fp8_dense_override) |ov| (if (ov) .safe else .off) else fp8_dense_mode,
                .mtp_draft_quant = mtp_draft_quant,
                .think_suppress = think_suppress,
                .think_budget = think_budget,
                .think_early_gap = think_early_gap,
                .deterministic_moe = deterministic_moe,
                .disable_vision = disable_vision,
                .mm_cache_mb = mm_cache_mb,
            };
            images[idx] = try model.bakeModel(allocator, sp.id, sp.path, gslice, init_opts, pin_model_weights);
            n_baked = idx + 1;
            total_ram_bytes += images[idx].total_weight_bytes;
            std.debug.print("  [RAM] Baked {s} ({s}, {d} GPU stage(s)) -> {d:.2}GB Host RAM in {d:.0}ms\n", .{
                images[idx].id,
                if (images[idx].is_gguf) "GGUF" else (if (images[idx].cfg.is_qwen4) "Qwen4-MoE-FP8" else "FP8-Safetensors"),
                images[idx].n_stages,
                @as(f64, @floatFromInt(images[idx].total_weight_bytes)) / (1024.0 * 1024.0 * 1024.0),
                images[idx].bake_ms,
            });
        }
        const t_bake = std.time.milliTimestamp() - t0;
        std.debug.print("[ORLM] All {d} models resident in Host RAM ({d:.2}GB weight slabs) in {d}ms\n", .{
            specs.len, @as(f64, @floatFromInt(total_ram_bytes)) / (1024.0 * 1024.0 * 1024.0), t_bake,
        });

        var default_idx: usize = 0;
        if (default_model_arg) |dm| {
            for (images, 0..) |im, idx| {
                if (std.mem.eql(u8, im.id, dm) or std.ascii.eqlIgnoreCase(im.id, dm)) {
                    default_idx = idx;
                    break;
                }
            }
        }

        const salt_store = try salt_cache.initStore(
            allocator,
            eff_host_ram_gb * 1024 * 1024 * 1024,
            max_contexts,
            spill_dir,
            true,
        );
        errdefer salt_cache.deinitStore(salt_store);

        const pool = try server.model_pool.initFromImages(allocator, images, salt_store, true, default_idx, lazy_gpu);
        allocator.free(images);
        defer server.model_pool.deinitPool(pool);

        var srv = try server.init(allocator, pool, host, port);
        defer server.deinit(&srv);
        try server.run(&srv);
        return;
    }

    // Legacy / single-model direct-GPU path (zero extra Host RAM copy for weights!)
    const spec0 = &specs[0];
    const model_path = spec0.path;
    const gslice = model.model_spec.gpuIdsSlice(spec0);
    const t0 = std.time.milliTimestamp();
    const is_gguf = std.mem.endsWith(u8, model_path, ".gguf");

    var gf_opt: ?gguf.GgufFile = null;
    var st_opt: ?safetensors.SafetensorsDir = null;
    var tok: tokenizer.Tokenizer = undefined;
    var eng: *model.Engine = undefined;

    const eff_mtp_draft = spec0.mtp_draft_override orelse mtp_draft_n;
    const eff_enable_mtp = spec0.enable_mtp_override orelse enable_mtp;

    if (is_gguf) {
        gf_opt = try gguf.open(allocator, model_path);
        tok = try tokenizer.init(allocator, &gf_opt.?);
        eng = try model.initFromGguf(allocator, &gf_opt.?, .{
            .device_id = gslice[0],
            .gpu_ids = gslice,
            .host_ram_gb = host_ram_gb,
            .max_contexts = max_contexts,
            .spill_dir = spill_dir,
            .enable_mtp = eff_enable_mtp,
            .mtp_draft_n = eff_mtp_draft,
            .adaptive_mtp = adaptive_mtp,
            .use_cuda_graph = use_cuda_graph,
            .max_batch = max_batch,
            .model_id = spec0.id,
            .think_suppress = think_suppress,
            .think_budget = think_budget,
            .think_early_gap = think_early_gap,
            .loop_weights_path = loop_weights_path,
            .global_loop_weights_path = global_loop_weights_path,
            .loop_trigger_cfg = loop_trigger_cfg,
            .ctx_review_cfg = ctx_review_cfg,
            .clean_kv_audit = clean_kv_audit,
            .deterministic_moe = deterministic_moe,
            .stage0_end_override = if (std.mem.eql(u8, mode, "dump-hidden")) dump_layer else 0,
            .profile_enabled = profile_enabled,
            .profile_json_path = profile_json_path,
        });
    } else {
        st_opt = try safetensors.open(allocator, model_path);
        tok = try tokenizer.initFromHfDir(allocator, model_path);
        eng = try model.initFromSafetensors(allocator, &st_opt.?, .{
            .device_id = gslice[0],
            .gpu_ids = gslice,
            .host_ram_gb = host_ram_gb,
            .max_contexts = max_contexts,
            .spill_dir = spill_dir,
            .enable_mtp = eff_enable_mtp,
            .mtp_draft_n = eff_mtp_draft,
            .adaptive_mtp = adaptive_mtp,
            .use_cuda_graph = use_cuda_graph,
            .max_batch = max_batch,
            .fp8_lm_head = spec0.fp8_lm_head_override orelse fp8_lm_head,
            .fp8_dense = spec0.fp8_dense_override orelse fp8_dense,
            .fp8_dense_mode = if (spec0.fp8_dense_override) |ov| (if (ov) .safe else .off) else fp8_dense_mode,
            .mtp_draft_quant = mtp_draft_quant,
            .model_id = spec0.id,
            .think_suppress = think_suppress,
            .think_budget = think_budget,
            .think_early_gap = think_early_gap,
            .loop_weights_path = loop_weights_path,
            .global_loop_weights_path = global_loop_weights_path,
            .loop_trigger_cfg = loop_trigger_cfg,
            .ctx_review_cfg = ctx_review_cfg,
            .clean_kv_audit = clean_kv_audit,
            .deterministic_moe = deterministic_moe,
            .stage0_end_override = if (std.mem.eql(u8, mode, "dump-hidden")) dump_layer else 0,
            .profile_enabled = profile_enabled,
            .profile_json_path = profile_json_path,
            .parallel_mode = parallel_mode,
            .tp_allreduce_mode = tp_allreduce_mode,
            .disable_vision = disable_vision,
            .mm_cache_mb = mm_cache_mb,
            .dynareason_hooks_path = dr_hooks_path,
            .dynareason_dkw_path = dr_dkw_path,
            .dynareason_watch_dir = dr_watch_dir,
            .dynareason_session_policy = dr_session_policy,
            .dynareason_top_k = dr_top_k,
            .dynareason_abstain_threshold = dr_abstain,
            .dynareason_fact_gate_floor = dr_fact_floor,
        });
    }
    defer {
        model.deinit(eng);
        tokenizer.deinit(&tok);
        if (gf_opt) |*g| gguf.close(g);
        if (st_opt) |*s| safetensors.close(s);
    }

    const t_load = std.time.milliTimestamp() - t0;
    std.debug.print("[ORLM] Loaded {s} in {d} ms\n", .{ model_path, t_load });

    const stops = [_]i32{ tok.eos_id, tok.im_end_id };

    if (std.mem.eql(u8, mode, "dump-hidden")) {
        const ip = dump_in_path orelse return error.MissingDumpInPath;
        const op = dump_out_path orelse return error.MissingDumpOutPath;
        try model.runDumpHiddenFile(eng, allocator, ip, op, dump_layer, dump_ref_logits);
        return;
    }

    if (std.mem.eql(u8, mode, "vision-dump")) {
        const vision_mod = @import("vision/root.zig");
        const img_path = image_arg orelse return error.MissingImagePath;
        const op = dump_out_path orelse return error.MissingDumpOutPath;
        if (!eng.vision.present) return error.VisionNotAvailable;
        const enc = try vision_mod.encoder.encodeSingleImage(
            allocator,
            &eng.vision,
            eng.stages[0].cuda_ctx,
            null,
            eng.cfg.name,
            .{ .url = img_path, .detail = vision_mod.DetailMode.fromSlice(detail_arg) },
            1,
            0, // standalone vision-dump honors --detail budget without KV pool clamping
            true,
        );
        defer allocator.free(enc.embeds_f16);
        const f = try std.fs.cwd().createFile(op, .{ .truncate = true });
        defer f.close();
        try f.writeAll(std.mem.sliceAsBytes(enc.embeds_f16));
        std.debug.print("[ORLM-Vision] Dumped {s}: grid=({d},{d},{d}) tokens={d} out_dim={d} encode_ms={d:.2} -> {s}\n", .{
            img_path, enc.dims.grid_t, enc.dims.grid_h, enc.dims.grid_w, enc.dims.num_vision_tokens, eng.vision.cfg.out_hidden_size, enc.encode_ms, op,
        });
        return;
    }

    if (std.mem.eql(u8, mode, "serve")) {
        const pool = try server.model_pool.initSingleDirect(allocator, eng, &tok, spec0.id, model_path, gslice);
        defer server.model_pool.deinitPool(pool);
        var srv = try server.init(allocator, pool, host, port);
        defer server.deinit(&srv);
        try server.run(&srv);
        return;
    }

    if (std.mem.eql(u8, mode, "verify")) {
        if (n_predict == 0) {
            std.debug.print("[ORLM] Load-only verification complete (--max-tokens 0)\n", .{});
            return;
        }
        const ids = try tokenizer.encode(&tok, allocator, prompt_arg, true);
        defer allocator.free(ids);

        var out_ids = std.ArrayList(i32).init(allocator);
        defer out_ids.deinit();

        const st = try model.generate(eng, ids, null, .{ .temperature = 0.0, .max_tokens = n_predict }, &stops, null, null, &out_ids);
        const text = try tokenizer.decode(&tok, allocator, out_ids.items);
        defer allocator.free(text);

        const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / st.prefill_ms else 0.0;
        const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms else 0.0;
        std.debug.print("\n=== VERIFY RESULT ===\n", .{});
        std.debug.print("Prompt ({d} tok): {s}\n", .{ ids.len, prompt_arg });
        std.debug.print("Output ({d} tok): {s}\n", .{ out_ids.items.len, text });
        std.debug.print("Prefill: {d:.1} ms ({d:.1} tok/s) | Decode: {d:.1} ms ({d:.2} tok/s) | MTP: {d}/{d} (avg_draft={d:.2})\n", .{
            st.prefill_ms, pre_tps, st.decode_ms, dec_tps, st.draft_accepted, st.draft_total, st.avg_mtp_draft,
        });
    } else if (std.mem.eql(u8, mode, "bench")) {
        {
            const p = "Write a detailed essay about the history of computing.";
            const ids = try tokenizer.encode(&tok, allocator, p, true);
            defer allocator.free(ids);
            var out = std.ArrayList(i32).init(allocator);
            defer out.deinit();
            const st = try model.generate(eng, ids, null, .{ .temperature = 0.0, .max_tokens = 256 }, &stops, null, null, &out);
            const txt = try tokenizer.decode(&tok, allocator, out.items);
            defer allocator.free(txt);
            const pre_tps = @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / @max(st.prefill_ms, 0.001);
            const dec_tps = @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / @max(st.decode_ms, 0.001);
            std.debug.print("[BENCH short] prompt={d} prefill={d:.1} tok/s ({d:.1}ms) | gen={d} decode={d:.2} tok/s ({d:.1}ms) | draft={d}/{d} (avg_draft={d:.2})\n", .{
                st.prefill_tokens, pre_tps, st.prefill_ms, st.generated_tokens, dec_tps, st.decode_ms, st.draft_accepted, st.draft_total, st.avg_mtp_draft,
            });
            std.debug.print("  prefix: {s}\n", .{txt[0..@min(txt.len, 160)]});
            // Preserve the 256-tok primary decode profile in profile_json_path (do not clobber during ctx/salt loops)
            eng.prof_json_path = null;
        }
        const base_ids = try tokenizer.encode(&tok, allocator, "The quick brown fox jumps over the lazy dog. ", true);
        defer allocator.free(base_ids);
        const test_lens = [_]usize{ 4096, ctx_len };
        for (test_lens) |target_len| {
            var long_ids = try allocator.alloc(i32, target_len);
            defer allocator.free(long_ids);
            for (0..target_len) |k| long_ids[k] = base_ids[k % base_ids.len];

            var out = std.ArrayList(i32).init(allocator);
            defer out.deinit();
            const st = try model.generate(eng, long_ids, null, .{ .temperature = 0.0, .max_tokens = 128 }, &stops, null, null, &out);
            const pre_tps = @as(f64, @floatFromInt(st.prefill_tokens)) * 1000.0 / @max(st.prefill_ms, 0.001);
            const dec_tps = @as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / @max(st.decode_ms, 0.001);
            std.debug.print("[BENCH ctx={d}] prompt={d} prefill={d:.1} tok/s ({d:.1}ms) | gen={d} decode={d:.2} tok/s ({d:.1}ms) | draft={d}/{d} (avg_draft={d:.2})\n", .{
                target_len, st.prefill_tokens, pre_tps, st.prefill_ms, st.generated_tokens, dec_tps, st.decode_ms, st.draft_accepted, st.draft_total, st.avg_mtp_draft,
            });
        }
        {
            const n_salt_tok: usize = 8192;
            var ids_a = try allocator.alloc(i32, n_salt_tok);
            defer allocator.free(ids_a);
            for (0..n_salt_tok) |k| ids_a[k] = base_ids[k % base_ids.len];

            var out1 = std.ArrayList(i32).init(allocator);
            defer out1.deinit();
            const st_a1 = try model.generate(eng, ids_a, "act:session-A", .{ .temperature = 0.0, .max_tokens = 16 }, &stops, null, null, &out1);
            std.debug.print("[SALT A turn1 cold] cached={d} prefill={d} ({d:.1}ms) evict_restore={d:.1}ms\n", .{
                st_a1.cached_tokens, st_a1.prefill_tokens, st_a1.prefill_ms, st_a1.evict_restore_ms,
            });

            const ids_b = try tokenizer.encode(&tok, allocator, "Hello from agent B, please write a short haiku.", true);
            defer allocator.free(ids_b);
            var out_b = std.ArrayList(i32).init(allocator);
            defer out_b.deinit();
            const st_b = try model.generate(eng, ids_b, "explore:session-B", .{ .temperature = 0.0, .max_tokens = 16 }, &stops, null, null, &out_b);
            std.debug.print("[SALT B arrives -> evicts A to Host RAM] evicted_other={} evict_ms={d:.1}ms host_used={d:.1}MB\n", .{
                st_b.salt_evicted_other,                                                               st_b.evict_restore_ms,
                @as(f64, @floatFromInt(eng.salt_mgr.store.host_arena.used_bytes)) / (1024.0 * 1024.0),
            });

            const turn2_extra = try tokenizer.encode(&tok, allocator, "\nNow summarize the text above in one sentence.", true);
            defer allocator.free(turn2_extra);
            var ids_a2 = std.ArrayList(i32).init(allocator);
            defer ids_a2.deinit();
            try ids_a2.appendSlice(ids_a);
            try ids_a2.appendSlice(out1.items);
            try ids_a2.appendSlice(turn2_extra);

            var out_a2 = std.ArrayList(i32).init(allocator);
            defer out_a2.deinit();
            const st_a2 = try model.generate(eng, ids_a2.items, "act:session-A", .{ .temperature = 0.0, .max_tokens = 16 }, &stops, null, null, &out_a2);
            std.debug.print("[SALT A turn2 warm restore] restored={} cached={d} prefill_new={d} ({d:.1}ms) evict_restore={d:.1}ms\n", .{
                st_a2.salt_restored_from_host, st_a2.cached_tokens, st_a2.prefill_tokens, st_a2.prefill_ms, st_a2.evict_restore_ms,
            });
        }
    }
}
