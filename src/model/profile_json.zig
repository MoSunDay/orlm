const std = @import("std");
const types = @import("types.zig");

pub const MoeHistCounts = struct {
    n_uniq: usize = 0,
    c1: usize = 0,
    c2: usize = 0,
    c3p: usize = 0,
};

/// Pure-functional MoE routing histogram over `topk_ids[0..M*top_k]` (expert IDs < 512).
pub fn countMoeHistogram(topk_ids: []const i32) MoeHistCounts {
    var counts: [512]u16 = .{0} ** 512;
    var uniq_ids: [128]u16 = undefined;
    var n_u: usize = 0;
    for (topk_ids) |raw_id| {
        if (raw_id < 0 or raw_id >= 512) continue;
        const eid: usize = @intCast(raw_id);
        if (counts[eid] == 0 and n_u < uniq_ids.len) {
            uniq_ids[n_u] = @intCast(eid);
            n_u += 1;
        }
        counts[eid] +|= 1;
    }
    var out = MoeHistCounts{ .n_uniq = n_u };
    for (0..n_u) |k| {
        const c = counts[uniq_ids[k]];
        if (c == 1) {
            out.c1 += 1;
        } else if (c == 2) {
            out.c2 += 1;
        } else if (c >= 3) {
            out.c3p += 1;
        }
    }
    return out;
}

pub fn resetCounters(self: *types.Engine) void {
    self.prof_steps = 0;
    self.prof_us_embed = 0;
    self.prof_us_ple_cpu = 0;
    self.prof_us_ple_wait = 0;
    self.prof_us_ple_gpu = 0;
    self.prof_us_hc = 0;
    self.prof_us_gdn_proj = 0;
    self.prof_us_gdn_core = 0;
    self.prof_us_attn_proj = 0;
    self.prof_us_attn_core = 0;
    self.prof_us_ffn = 0;
    self.prof_us_moe_router = 0;
    self.prof_us_moe_fp8 = 0;
    self.prof_us_moe_shared = 0;
    self.prof_us_p2p = 0;
    self.prof_us_lm_head = 0;
    self.prof_us_mtp_draft = 0;
    self.prof_us_mtp_extend = 0;
    self.prof_us_commit = 0;
    self.prof_us_argmax = 0;
    self.prof_us_d2h_sync = 0;
    self.prof_moe_calls = 0;
    self.prof_moe_n_uniq_sum = 0;
    self.prof_moe_c1_sum = 0;
    self.prof_moe_c2_sum = 0;
    self.prof_moe_c3p_sum = 0;
}

fn usToMsPerStep(us: i64, steps: f64) f64 {
    return @as(f64, @floatFromInt(us)) / (1000.0 * steps);
}

pub fn printAndExport(self: *const types.Engine, stats: types.GenerateStats) void {
    if (!self.prof_enabled or self.prof_steps == 0) return;
    const ns: f64 = @floatFromInt(self.prof_steps);
    const total_ms_step = stats.decode_ms / ns;

    const m_embed = usToMsPerStep(self.prof_us_embed, ns);
    const m_ple_cpu = usToMsPerStep(self.prof_us_ple_cpu, ns);
    const m_ple_wait = usToMsPerStep(self.prof_us_ple_wait, ns);
    const m_ple_gpu = usToMsPerStep(self.prof_us_ple_gpu, ns);
    const m_hc = usToMsPerStep(self.prof_us_hc, ns);
    const m_gdn_proj = usToMsPerStep(self.prof_us_gdn_proj, ns);
    const m_gdn_core = usToMsPerStep(self.prof_us_gdn_core, ns);
    const m_attn_proj = usToMsPerStep(self.prof_us_attn_proj, ns);
    const m_attn_core = usToMsPerStep(self.prof_us_attn_core, ns);
    const m_ffn = usToMsPerStep(self.prof_us_ffn, ns);
    const m_moe_router = usToMsPerStep(self.prof_us_moe_router, ns);
    const m_moe_fp8 = usToMsPerStep(self.prof_us_moe_fp8, ns);
    const m_moe_shared = usToMsPerStep(self.prof_us_moe_shared, ns);
    const m_p2p = usToMsPerStep(self.prof_us_p2p, ns);
    const m_lm_head = usToMsPerStep(self.prof_us_lm_head, ns);
    const m_argmax = usToMsPerStep(self.prof_us_argmax, ns);
    const m_d2h_sync = usToMsPerStep(self.prof_us_d2h_sync, ns);
    const m_mtp_draft = usToMsPerStep(self.prof_us_mtp_draft, ns);
    const m_mtp_extend = usToMsPerStep(self.prof_us_mtp_extend, ns);
    const m_commit = usToMsPerStep(self.prof_us_commit, ns);

    const sum_ops_ms = m_embed + m_ple_cpu + m_ple_gpu + m_hc +
        m_gdn_proj + m_gdn_core + m_attn_proj + m_attn_core + m_ffn +
        m_moe_router + m_moe_fp8 + m_moe_shared + m_p2p +
        m_lm_head + m_argmax + m_d2h_sync + m_mtp_draft + m_mtp_extend + m_commit;
    const unacc_ms = total_ms_step - sum_ops_ms;
    const err_pct = if (total_ms_step > 0.0) (@abs(unacc_ms) / total_ms_step) * 100.0 else 0.0;

    std.debug.print(
        \\
        \\=== DECODE PROFILE (avg ms / step over {d} steps, total {d:.2} ms/step, sum_ops={d:.2} ms, diff={d:.2}%) ===
        \\  embed:      {d:6.2} ms   ple_cpu:    {d:6.2} ms   ple_gpu:    {d:6.2} ms
        \\  hc:         {d:6.2} ms   ffn_dense:  {d:6.2} ms
        \\  gdn_proj:   {d:6.2} ms   gdn_core:   {d:6.2} ms
        \\  attn_proj:  {d:6.2} ms   attn_core:  {d:6.2} ms
        \\  moe_router: {d:6.2} ms   moe_fp8:    {d:6.2} ms   moe_shared: {d:6.2} ms
        \\  p2p_copy:   {d:6.2} ms   lm_head:    {d:6.2} ms   argmax:     {d:6.2} ms
        \\  d2h_sync:   {d:6.2} ms   mtp_draft:  {d:6.2} ms   mtp_extend: {d:6.2} ms   commit: {d:6.2} ms
        \\
    , .{
        self.prof_steps, total_ms_step, sum_ops_ms, err_pct,
        m_embed,         m_ple_cpu,     m_ple_gpu,  m_hc,
        m_ffn,           m_gdn_proj,    m_gdn_core, m_attn_proj,
        m_attn_core,     m_moe_router,  m_moe_fp8,  m_moe_shared,
        m_p2p,           m_lm_head,     m_argmax,   m_d2h_sync,
        m_mtp_draft,     m_mtp_extend,  m_commit,
    });

    const avg_n_uniq: f64 = if (self.prof_moe_calls > 0)
        @as(f64, @floatFromInt(self.prof_moe_n_uniq_sum)) / @as(f64, @floatFromInt(self.prof_moe_calls))
    else
        0.0;
    const uniq_tot_f: f64 = @floatFromInt(@max(self.prof_moe_n_uniq_sum, 1));
    const c1_ratio: f64 = if (self.prof_moe_calls > 0) @as(f64, @floatFromInt(self.prof_moe_c1_sum)) / uniq_tot_f else 0.0;
    const c2_ratio: f64 = if (self.prof_moe_calls > 0) @as(f64, @floatFromInt(self.prof_moe_c2_sum)) / uniq_tot_f else 0.0;
    const c3p_ratio: f64 = if (self.prof_moe_calls > 0) @as(f64, @floatFromInt(self.prof_moe_c3p_sum)) / uniq_tot_f else 0.0;
    if (self.prof_moe_calls > 0) {
        std.debug.print(
            "  moe_hist ({d} layer-calls): avg_n_uniq={d:.2} | cnt==1: {d:.1}% | cnt==2: {d:.1}% | cnt>=3: {d:.1}%\n",
            .{ self.prof_moe_calls, avg_n_uniq, c1_ratio * 100.0, c2_ratio * 100.0, c3p_ratio * 100.0 },
        );
    }

    const out_path = self.prof_json_path orelse return;
    if (std.fs.path.dirname(out_path)) |dir| {
        if (dir.len > 0) std.fs.cwd().makePath(dir) catch {};
    }
    const f = std.fs.cwd().createFile(out_path, .{ .truncate = true }) catch |err| {
        std.debug.print("[ORLM] Warning: failed to create profile JSON {s}: {s}\n", .{ out_path, @errorName(err) });
        return;
    };
    defer f.close();
    const tok_s = if (stats.decode_ms > 0.0) @as(f64, @floatFromInt(stats.generated_tokens)) * 1000.0 / stats.decode_ms else 0.0;
    const acc_ratio = if (stats.draft_total > 0) @as(f64, @floatFromInt(stats.draft_accepted)) / @as(f64, @floatFromInt(stats.draft_total)) else 0.0;
    const w = f.writer();
    w.print(
        \\{{
        \\  "model": "{s}",
        \\  "n_stages": {d},
        \\  "steps": {d},
        \\  "prompt_tokens": {d},
        \\  "prefill_tokens": {d},
        \\  "prefill_ms": {d:.3},
        \\  "generated_tokens": {d},
        \\  "decode_ms": {d:.3},
        \\  "tok_per_s": {d:.3},
        \\  "ms_per_step": {d:.4},
        \\  "draft_accepted": {d},
        \\  "draft_total": {d},
        \\  "accept_ratio": {d:.4},
        \\  "avg_draft_len": {d:.3},
        \\  "sum_ops_ms": {d:.4},
        \\  "unaccounted_ms": {d:.4},
        \\  "sum_err_pct": {d:.3},
        \\
    , .{
        self.cfg.name,          self.stages.len,      self.prof_steps,
        stats.prompt_tokens,    stats.prefill_tokens, stats.prefill_ms,
        stats.generated_tokens, stats.decode_ms,      tok_s,
        total_ms_step,          stats.draft_accepted, stats.draft_total,
        acc_ratio,              stats.avg_mtp_draft,  sum_ops_ms,
        unacc_ms,               err_pct,
    }) catch |err| {
        std.debug.print("[ORLM] Warning: failed writing profile JSON {s}: {s}\n", .{ out_path, @errorName(err) });
        return;
    };
    w.print(
        \\  "ops_ms_per_step": {{
        \\    "embed": {d:.4},
        \\    "ple_cpu": {d:.4},
        \\    "ple_wait": {d:.4},
        \\    "ple_gpu": {d:.4},
        \\    "hc": {d:.4},
        \\    "gdn_proj": {d:.4},
        \\    "gdn_core": {d:.4},
        \\    "attn_proj": {d:.4},
        \\    "attn_core": {d:.4},
        \\    "ffn": {d:.4},
        \\    "moe_router": {d:.4},
        \\    "moe_fp8": {d:.4},
        \\    "moe_shared": {d:.4},
        \\    "p2p_copy": {d:.4},
        \\    "lm_head": {d:.4},
        \\    "argmax": {d:.4},
        \\    "d2h_sync": {d:.4},
        \\    "mtp_draft": {d:.4},
        \\    "mtp_extend": {d:.4},
        \\    "commit": {d:.4}
        \\  }},
        \\
    , .{
        m_embed,      m_ple_cpu,   m_ple_wait,   m_ple_gpu,
        m_hc,         m_gdn_proj,  m_gdn_core,   m_attn_proj,
        m_attn_core,  m_ffn,       m_moe_router, m_moe_fp8,
        m_moe_shared, m_p2p,       m_lm_head,    m_argmax,
        m_d2h_sync,   m_mtp_draft, m_mtp_extend, m_commit,
    }) catch |err| {
        std.debug.print("[ORLM] Warning: failed writing profile JSON {s}: {s}\n", .{ out_path, @errorName(err) });
        return;
    };
    w.print(
        \\  "moe_hist": {{
        \\    "calls": {d},
        \\    "avg_n_uniq": {d:.3},
        \\    "c1_ratio": {d:.4},
        \\    "c2_ratio": {d:.4},
        \\    "c3p_ratio": {d:.4},
        \\    "c1_total": {d},
        \\    "c2_total": {d},
        \\    "c3p_total": {d}
        \\  }}
        \\}}
        \\
    , .{
        self.prof_moe_calls,  avg_n_uniq,            c1_ratio,
        c2_ratio,             c3p_ratio,             self.prof_moe_c1_sum,
        self.prof_moe_c2_sum, self.prof_moe_c3p_sum,
    }) catch |err| {
        std.debug.print("[ORLM] Warning: failed writing profile JSON {s}: {s}\n", .{ out_path, @errorName(err) });
        return;
    };
    std.debug.print("[ORLM] Wrote profile JSON -> {s}\n", .{out_path});
}
