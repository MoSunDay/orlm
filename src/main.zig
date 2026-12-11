const std = @import("std");
const build_options = @import("build_options");
const gguf = @import("format/gguf.zig");
const safetensors = @import("format/safetensors.zig");
const tokenizer = @import("text/tokenizer.zig");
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
    var model_path: []const u8 = "/opt/models/Qwen3.8-27B-FP8";
    var host: []const u8 = "0.0.0.0";
    var port: u16 = 9001;
    var gpu_id: i32 = 0;
    var gpu_list_buf: [4]i32 = .{ 0, 0, 0, 0 };
    var gpu_list_len: usize = 0;
    var host_ram_gb: usize = 28;
    var max_contexts: usize = 10;
    var spill_dir_arg: ?[]const u8 = null;
    var enable_mtp: bool = true;
    var mtp_draft_n: usize = 3;
    var adaptive_mtp: bool = true;
    var use_cuda_graph: bool = true;
    var max_batch: usize = 4;
    var fp8_lm_head: bool = true;
    var fp8_dense: bool = false;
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
            if (i < args.len) model_path = args[i];
        } else if (std.mem.eql(u8, a, "--host")) {
            i += 1;
            if (i < args.len) host = args[i];
        } else if (std.mem.eql(u8, a, "--port")) {
            i += 1;
            if (i < args.len) port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--gpu")) {
            i += 1;
            if (i < args.len) gpu_id = try std.fmt.parseInt(i32, args[i], 10);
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
            if (i < args.len) mtp_draft_n = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--host-ram-gb")) {
            i += 1;
            if (i < args.len) host_ram_gb = try std.fmt.parseInt(usize, args[i], 10);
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

    const t0 = std.time.milliTimestamp();
    const is_gguf = std.mem.endsWith(u8, model_path, ".gguf");

    var gf_opt: ?gguf.GgufFile = null;
    var st_opt: ?safetensors.SafetensorsDir = null;
    var tok: tokenizer.Tokenizer = undefined;
    var eng: *model.Engine = undefined;

    var default_spill_buf: [128]u8 = undefined;
    const spill_dir = spill_dir_arg orelse try std.fmt.bufPrint(&default_spill_buf, "/opt/orlm/spill/gpu{d}", .{gpu_id});

    if (is_gguf) {
        gf_opt = try gguf.open(allocator, model_path);
        tok = try tokenizer.init(allocator, &gf_opt.?);
        eng = try model.initFromGguf(allocator, &gf_opt.?, .{
            .device_id = gpu_id,
            .gpu_ids = gpu_list_buf[0..gpu_list_len],
            .host_ram_gb = host_ram_gb,
            .max_contexts = max_contexts,
            .spill_dir = spill_dir,
            .enable_mtp = enable_mtp,
            .mtp_draft_n = mtp_draft_n,
            .adaptive_mtp = adaptive_mtp,
            .use_cuda_graph = use_cuda_graph,
            .max_batch = max_batch,
        });
    } else {
        st_opt = try safetensors.open(allocator, model_path);
        tok = try tokenizer.initFromHfDir(allocator, model_path);
        eng = try model.initFromSafetensors(allocator, &st_opt.?, .{
            .device_id = gpu_id,
            .gpu_ids = gpu_list_buf[0..gpu_list_len],
            .host_ram_gb = host_ram_gb,
            .max_contexts = max_contexts,
            .spill_dir = spill_dir,
            .enable_mtp = enable_mtp,
            .mtp_draft_n = mtp_draft_n,
            .adaptive_mtp = adaptive_mtp,
            .use_cuda_graph = use_cuda_graph,
            .max_batch = max_batch,
            .fp8_lm_head = fp8_lm_head,
            .fp8_dense = fp8_dense,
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
        var srv = server.init(allocator, eng, &tok, eng.cfg.name, host, port);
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
                st_b.salt_evicted_other,                                                         st_b.evict_restore_ms,
                @as(f64, @floatFromInt(eng.salt_mgr.host_arena.used_bytes)) / (1024.0 * 1024.0),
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
