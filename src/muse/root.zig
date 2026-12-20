const std = @import("std");
const build_options = @import("build_options");
const tokenizer = @import("../text/tokenizer.zig");
const ct = @import("../text/chat_template.zig");

pub const pretokenize = @import("pretokenize.zig");
pub const chat_template = @import("chat_template.zig");
pub const tool_protocol = @import("tool_protocol.zig");
pub const global_review = @import("global_review.zig");
pub const think_suppress = @import("think_suppress.zig");
pub const types = if (!build_options.cpu_only) @import("types.zig") else struct {};
pub const loader = if (!build_options.cpu_only) @import("loader.zig") else struct {};
pub const forward = if (!build_options.cpu_only) @import("forward.zig") else struct {};
pub const dflash = if (!build_options.cpu_only) @import("dflash.zig") else struct {};
pub const cuda_graphs = if (!build_options.cpu_only) @import("cuda_graphs.zig") else struct {};
pub const mtp_loop = if (!build_options.cpu_only) @import("mtp_loop.zig") else struct {};
pub const server = if (!build_options.cpu_only) @import("server.zig") else struct {};

pub const MuseCliOpts = struct {
    mode: []const u8,
    model_path: []const u8,
    model_id: []const u8,
    gpu_id: i32,
    host: []const u8,
    port: u16,
    prompt: []const u8,
    max_tokens: usize,
    temperature: f32,
    enable_mtp: bool,
    mtp_draft_n: usize,
    use_cuda_graph: bool,
    enable_global_context_review: bool = false,
    enable_think_suppress: bool = false,
    think_budget: usize = 0,
    think_early_gap: f32 = 4.6,
    reasoning_effort: []const u8,
    dump_out: ?[]const u8,
    raw_prompt: bool,
};

pub fn runMuseCli(allocator: std.mem.Allocator, opts: MuseCliOpts) !void {
    if (build_options.cpu_only) return error.CpuOnlyBuild;

    var tok = try tokenizer.initFromHfDir(allocator, opts.model_path);
    defer tokenizer.deinit(&tok);

    const eff_draft: usize = if (opts.mtp_draft_n == 0) 0 else @min(opts.mtp_draft_n, 15);
    const eng = try loader.initMuseEngine(allocator, opts.model_path, .{
        .gpu_id = opts.gpu_id,
        .enable_mtp = opts.enable_mtp and eff_draft > 0,
        .mtp_draft_n = eff_draft,
        .use_cuda_graph = opts.use_cuda_graph,
        .enable_global_context_review = opts.enable_global_context_review,
        .enable_think_suppress = opts.enable_think_suppress,
        .think_budget = opts.think_budget,
        .think_early_gap = opts.think_early_gap,
    });
    defer loader.deinitMuseEngine(eng);

    if (std.mem.eql(u8, opts.mode, "serve")) {
        try server.runMuseServe(allocator, eng, &tok, opts.model_id, opts.host, opts.port);
        return;
    }

    const prompt_text = if (opts.raw_prompt)
        try allocator.dupe(u8, opts.prompt)
    else blk: {
        const msgs = [_]ct.ChatMessage{.{ .role = "user", .content = opts.prompt }};
        break :blk try chat_template.applyMuseChatTemplate(allocator, &msgs, .{
            .reasoning_effort = opts.reasoning_effort,
            .cutoff_date = "2026-02-28",
            .current_date = null,
            .add_generation_prompt = true,
        });
    };
    defer allocator.free(prompt_text);

    const prompt_ids = try tokenizer.encode(&tok, allocator, prompt_text, true);
    defer allocator.free(prompt_ids);

    if (std.mem.eql(u8, opts.mode, "dump-hidden")) {
        const out_dir = opts.dump_out orelse "/tmp/muse_parity_dump";
        try forward.runTargetParityDump(eng, allocator, prompt_ids, out_dir);
        std.debug.print("[MUSE] Dumped layers 0,3,25,51 + logits_last to {s} (prompt_len={d})\n", .{ out_dir, prompt_ids.len });
        return;
    }

    // verify or bench
    const res = try mtp_loop.generateMuse(eng, allocator, prompt_ids, .{
        .max_tokens = opts.max_tokens,
        .temperature = opts.temperature,
        .use_mtp = eng.enable_mtp,
        .mtp_draft_n = eng.mtp_draft_n,
        .stop_on_eos = !std.mem.eql(u8, opts.mode, "bench"),
        .collect_telemetry = eng.enable_global_context_review,
        .think_suppress = eng.enable_think_suppress,
        .think_budget = eng.think_budget,
        .think_early_gap = eng.think_early_gap,
        .tokenizer = &tok,
    }, null, null);
    defer allocator.free(res.tokens);

    var final_stats = res.stats;
    var decoded = try tokenizer.decode(&tok, allocator, res.tokens);
    defer allocator.free(decoded);

    if (eng.enable_global_context_review and std.mem.eql(u8, opts.mode, "verify") and !opts.raw_prompt) {
        var review_arena = std.heap.ArenaAllocator.init(allocator);
        defer review_arena.deinit();
        const ra = review_arena.allocator();
        const msgs = [_]ct.ChatMessage{.{ .role = "user", .content = opts.prompt }};
        const split = chat_template.splitMuseAssistantOutput(decoded);
        if (final_stats.think_tokens == 0 and split.content.len == 0 and split.reasoning.len > 0) {
            final_stats.think_tokens = res.tokens.len;
        }
        const rres = try global_review.maybeRunMuseCleanKvReview(eng, &tok, ra, .{
            .msgs = &msgs,
            .effort = opts.reasoning_effort,
            .max_tokens = opts.max_tokens,
            .use_mtp = eng.enable_mtp,
            .has_tools = false,
            .pass1_tokens = res.tokens,
            .pass1_raw = decoded,
            .pass1_content = split.content,
            .pass1_stats = final_stats,
            .cfg = .{ .enabled = true },
        });
        if (rres.ran) {
            allocator.free(decoded);
            decoded = try allocator.dupe(u8, rres.raw_text);
            final_stats = rres.stats;
        }
    }

    const stdout = std.io.getStdOut().writer();
    if (std.mem.eql(u8, opts.mode, "verify")) {
        try stdout.print("{s}\n", .{decoded});
    }
    if (opts.dump_out) |p| {
        var jbuf = std.ArrayList(u8).init(allocator);
        defer jbuf.deinit();
        var jw = std.json.writeStream(jbuf.writer(), .{});
        try jw.beginObject();
        try jw.objectField("prompt_tokens");
        try jw.write(final_stats.prompt_tokens);
        try jw.objectField("generated_tokens");
        try jw.write(final_stats.generated_tokens);
        try jw.objectField("prefill_ms");
        try jw.write(final_stats.prefill_ms);
        try jw.objectField("decode_ms");
        try jw.write(final_stats.decode_ms);
        try jw.objectField("verify_ms");
        try jw.write(final_stats.verify_ms);
        try jw.objectField("draft_ms");
        try jw.write(final_stats.draft_ms);
        try jw.objectField("inject_ms");
        try jw.write(final_stats.inject_ms);
        try jw.objectField("prefill_tok_s");
        try jw.write(final_stats.prefillTokPerSec());
        try jw.objectField("decode_tok_s");
        try jw.write(final_stats.decodeTokPerSec());
        try jw.objectField("mtp_active");
        try jw.write(final_stats.mtp_active);
        try jw.objectField("cuda_graph_active");
        try jw.write(final_stats.cuda_graph_active);
        try jw.objectField("mtp_steps");
        try jw.write(final_stats.mtp_steps);
        try jw.objectField("mtp_drafted");
        try jw.write(final_stats.mtp_drafted);
        try jw.objectField("mtp_accepted");
        try jw.write(final_stats.mtp_accepted);
        try jw.objectField("avg_tokens_per_step");
        try jw.write(final_stats.avgTokensPerStep());
        try jw.objectField("accept_rate");
        try jw.write(final_stats.acceptRate());
        try jw.objectField("think_tokens");
        try jw.write(final_stats.think_tokens);
        try jw.objectField("think_suppressed");
        try jw.write(final_stats.think_suppressed);
        try jw.objectField("think_suppress_reason");
        try jw.write(types.suppressReasonName(final_stats.think_suppress_reason));
        try jw.objectField("avg_token_entropy");
        try jw.write(final_stats.avg_token_entropy);
        try jw.objectField("avg_token_margin");
        try jw.write(final_stats.avg_token_margin);
        try jw.objectField("review_ran");
        try jw.write(final_stats.review_ran);
        try jw.objectField("review_kind");
        try jw.write(final_stats.review_kind);
        try jw.objectField("used_vram_mb");
        try jw.write(final_stats.used_vram_mb);
        try jw.objectField("token_ids");
        try jw.beginArray();
        for (res.tokens) |tid| try jw.write(tid);
        try jw.endArray();
        try jw.objectField("text");
        try jw.write(decoded);
        try jw.endObject();
        try std.fs.cwd().writeFile(.{ .sub_path = p, .data = jbuf.items });
    }

    std.debug.print(
        "[MUSE {s}] prompt={d} ({d:.1} tok/s) | gen={d} ({d:.2} tok/s) | mtp={s}(d={d}) cg={s} steps={d} avg_tok/step={d:.2} acc={d:.1}% | thk={d} sup={s} ent={d:.3} rev={s} | vram={d:.0}MB\n",
        .{
            opts.mode,
            final_stats.prompt_tokens,
            final_stats.prefillTokPerSec(),
            final_stats.generated_tokens,
            final_stats.decodeTokPerSec(),
            if (final_stats.mtp_active) "on" else "off",
            eng.mtp_draft_n,
            if (final_stats.cuda_graph_active) "on" else "off",
            final_stats.mtp_steps,
            final_stats.avgTokensPerStep(),
            final_stats.acceptRate() * 100.0,
            final_stats.think_tokens,
            if (final_stats.think_suppressed) types.suppressReasonName(final_stats.think_suppress_reason) else "no",
            final_stats.avg_token_entropy,
            if (final_stats.review_ran) final_stats.review_kind else "off",
            final_stats.used_vram_mb,
        },
    );
}
