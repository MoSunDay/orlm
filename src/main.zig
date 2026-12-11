const std = @import("std");
const build_options = @import("build_options");
const gguf = @import("format/gguf.zig");
const safetensors = @import("format/safetensors.zig");
const tokenizer = @import("text/tokenizer.zig");
const salt_cache = if (!build_options.cpu_only) @import("cache/salt/root.zig") else struct {};
const model = if (!build_options.cpu_only) @import("model/root.zig") else struct {};
const server = if (!build_options.cpu_only) @import("server/root.zig") else struct {};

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
    var lazy_gpu: bool = false;
    var keep_in_ram: bool = false;
    var pin_model_weights: bool = false;
    var prompt_arg: []const u8 = "The capital of France is";
    var n_predict: usize = 32;
    var ctx_len: usize = 32768;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "verify") or std.mem.eql(u8, a, "bench") or std.mem.eql(u8, a, "serve")) {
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
        } else if (std.mem.eql(u8, a, "--fixed-mtp")) {
            adaptive_mtp = false;
        } else if (std.mem.eql(u8, a, "--cuda-graph")) {
            use_cuda_graph = true;
        } else if (std.mem.eql(u8, a, "--no-cuda-graph")) {
            use_cuda_graph = false;
        } else if (std.mem.eql(u8, a, "--max-batch")) {
            i += 1;
            if (i < args.len) max_batch = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--bf16-lm-head")) {
            fp8_lm_head = false;
        } else if (std.mem.eql(u8, a, "--fp8-dense")) {
            fp8_dense = true;
        } else if (std.mem.eql(u8, a, "--bf16-dense")) {
            fp8_dense = false;
        } else if (std.mem.eql(u8, a, "--lazy-gpu")) {
            lazy_gpu = true;
            keep_in_ram = true;
        } else if (std.mem.eql(u8, a, "--keep-in-ram")) {
            keep_in_ram = true;
        } else if (std.mem.eql(u8, a, "--pin-model-weights")) {
            pin_model_weights = true;
        } else if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--prompt")) {
            i += 1;
            if (i < args.len) prompt_arg = args[i];
        } else if (std.mem.eql(u8, a, "-n")) {
            i += 1;
            if (i < args.len) n_predict = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--ctx")) {
            i += 1;
            if (i < args.len) ctx_len = try std.fmt.parseInt(usize, args[i], 10);
        }
    }

    if (raw_models.items.len == 0) {
        try raw_models.append("/opt/models/Qwen3.8-27B-FP8");
    }
    if (gpu_list_len == 0) {
        gpu_list_buf[0] = gpu_id;
        gpu_list_len = 1;
    }
    const default_gpus = gpu_list_buf[0..gpu_list_len];

    var specs = try allocator.alloc(model.ModelSpec, raw_models.items.len);
    defer allocator.free(specs);
    for (raw_models.items, 0..) |rm, idx| {
        specs[idx] = try model.parseModelSpec(rm, default_gpus);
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
            .model_id = spec0.id,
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

    if (std.mem.eql(u8, mode, "serve")) {
        const pool = try server.model_pool.initSingleDirect(allocator, eng, &tok, spec0.id, model_path, gslice);
        defer server.model_pool.deinitPool(pool);
        var srv = try server.init(allocator, pool, host, port);
        defer server.deinit(&srv);
        try server.run(&srv);
        return;
    }

    if (std.mem.eql(u8, mode, "verify")) {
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
