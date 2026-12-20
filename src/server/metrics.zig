const std = @import("std");

pub const Endpoint = enum(usize) {
    chat = 0,
    completion = 1,
    responses = 2,
};

pub const TTFT_BOUNDS = [_]f64{ 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0 };

pub const KvSaltSnapshot = struct {
    max_context_tokens: usize = 0,
    max_contexts: usize = 0,
    active_contexts: usize = 0,
    gpu_kv_pages_used: usize = 0,
    gpu_kv_pages_total: usize = 0,
    host_ram_used_bytes: usize = 0,
    host_ram_capacity_bytes: usize = 0,
    disk_spill_used_bytes: usize = 0,
    salt_evictions_total: u64 = 0,
    salt_restores_total: u64 = 0,
    salt_disk_spills_total: u64 = 0,
    salt_disk_restores_total: u64 = 0,
    salt_lru_purges_total: u64 = 0,
    salt_prefix_hits_total: u64 = 0,
    salt_prefix_tokens_saved_total: u64 = 0,
    models_registered: usize = 1,
    models_gpu_resident: usize = 1,
    models_ram_cached: usize = 0,
    cross_model_sessions: usize = 0,
    cross_model_session_switches_total: u64 = 0,
};

pub const RequestObservation = struct {
    endpoint: Endpoint,
    ok: bool,
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    prefill_tokens: usize = 0,
    generated_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    evict_restore_ms: f64 = 0.0,
    draft_total: usize = 0,
    draft_accepted: usize = 0,
    effective_mtp_draft: usize = 0,
};

/// Thread-safe Prometheus metrics registry state for ORLM.
pub const MetricsRegistry = struct {
    mu: std.Thread.Mutex = .{},
    start_ms: i64,
    model_name: []const u8,
    use_mtp: bool,
    n_stages: usize,

    requests_inflight: i64 = 0,
    requests_ok: [3]u64 = .{ 0, 0, 0 },
    requests_err: [3]u64 = .{ 0, 0, 0 },

    prompt_tokens_total: u64 = 0,
    cached_tokens_total: u64 = 0,
    prefill_tokens_total: u64 = 0,
    generated_tokens_total: u64 = 0,

    prefill_seconds_total: f64 = 0.0,
    decode_seconds_total: f64 = 0.0,
    evict_restore_seconds_total: f64 = 0.0,

    last_prefill_tps: f64 = 0.0,
    last_decode_tps: f64 = 0.0,
    ema_decode_tps: f64 = 0.0,
    last_ttft_seconds: f64 = 0.0,

    ttft_buckets: [TTFT_BOUNDS.len]u64 = .{0} ** TTFT_BOUNDS.len,
    ttft_count: u64 = 0,
    ttft_sum: f64 = 0.0,

    mtp_draft_tokens_total: u64 = 0,
    mtp_accepted_tokens_total: u64 = 0,
    mtp_last_acceptance_ratio: f64 = 0.0,
    mtp_current_draft_length: usize = 0,

    model_switches_total: u64 = 0,
    model_switch_seconds_total: f64 = 0.0,
    last_model_switch_seconds: f64 = 0.0,

    vision_tokens_total: u64 = 0,
    vision_encode_seconds_total: f64 = 0.0,
    vision_cache_hits_total: u64 = 0,
    vision_cache_misses_total: u64 = 0,

    kv_salt: KvSaltSnapshot = .{},
};

pub fn init(model_name: []const u8, use_mtp: bool, mtp_draft_n: usize, n_stages: usize, initial_snap: KvSaltSnapshot) MetricsRegistry {
    return .{
        .start_ms = std.time.milliTimestamp(),
        .model_name = model_name,
        .use_mtp = use_mtp,
        .n_stages = n_stages,
        .mtp_current_draft_length = if (use_mtp) mtp_draft_n else 0,
        .kv_salt = initial_snap,
    };
}

pub fn incInflight(reg: *MetricsRegistry) void {
    reg.mu.lock();
    defer reg.mu.unlock();
    reg.requests_inflight += 1;
}

pub fn decInflight(reg: *MetricsRegistry) void {
    reg.mu.lock();
    defer reg.mu.unlock();
    if (reg.requests_inflight > 0) reg.requests_inflight -= 1;
}

pub fn getInflight(reg: *MetricsRegistry) i64 {
    reg.mu.lock();
    defer reg.mu.unlock();
    return reg.requests_inflight;
}

pub fn recordVision(reg: *MetricsRegistry, vision_tokens: usize, encode_ms: f64, cache_hits: u64, cache_misses: u64) void {
    reg.mu.lock();
    defer reg.mu.unlock();
    reg.vision_tokens_total += @as(u64, @intCast(vision_tokens));
    reg.vision_encode_seconds_total += encode_ms / 1000.0;
    reg.vision_cache_hits_total += cache_hits;
    reg.vision_cache_misses_total += cache_misses;
}

pub fn recordModelSwitch(reg: *MetricsRegistry, switch_ms: f64, active_model: []const u8, snap_opt: ?KvSaltSnapshot) void {
    reg.mu.lock();
    defer reg.mu.unlock();
    reg.model_switches_total += 1;
    const s = switch_ms / 1000.0;
    reg.model_switch_seconds_total += s;
    reg.last_model_switch_seconds = s;
    if (active_model.len > 0) reg.model_name = active_model;
    if (snap_opt) |sn| reg.kv_salt = sn;
}

pub fn updateSnapshot(reg: *MetricsRegistry, snap: KvSaltSnapshot) void {
    reg.mu.lock();
    defer reg.mu.unlock();
    reg.kv_salt = snap;
}

pub fn recordRequest(reg: *MetricsRegistry, obs: RequestObservation, snap_opt: ?KvSaltSnapshot) void {
    reg.mu.lock();
    defer reg.mu.unlock();

    const idx = @intFromEnum(obs.endpoint);
    if (obs.ok) {
        reg.requests_ok[idx] += 1;
    } else {
        reg.requests_err[idx] += 1;
    }

    if (snap_opt) |s| reg.kv_salt = s;
    if (!obs.ok) return;

    reg.prompt_tokens_total += obs.prompt_tokens;
    reg.cached_tokens_total += obs.cached_tokens;
    reg.prefill_tokens_total += obs.prefill_tokens;
    reg.generated_tokens_total += obs.generated_tokens;

    reg.prefill_seconds_total += obs.prefill_ms / 1000.0;
    reg.decode_seconds_total += obs.decode_ms / 1000.0;
    reg.evict_restore_seconds_total += obs.evict_restore_ms / 1000.0;

    if (obs.prefill_ms > 0.0) {
        reg.last_prefill_tps = @as(f64, @floatFromInt(obs.prefill_tokens)) * 1000.0 / obs.prefill_ms;
    }
    if (obs.decode_ms > 0.0 and obs.generated_tokens > 0) {
        const cur_tps = @as(f64, @floatFromInt(obs.generated_tokens)) * 1000.0 / obs.decode_ms;
        reg.last_decode_tps = cur_tps;
        reg.ema_decode_tps = if (reg.ema_decode_tps == 0.0) cur_tps else (0.3 * cur_tps + 0.7 * reg.ema_decode_tps);
    }

    const ttft_s = (obs.evict_restore_ms + obs.prefill_ms) / 1000.0;
    reg.last_ttft_seconds = ttft_s;
    reg.ttft_count += 1;
    reg.ttft_sum += ttft_s;
    for (TTFT_BOUNDS, 0..) |b, bi| {
        if (ttft_s <= b) reg.ttft_buckets[bi] += 1;
    }

    if (obs.draft_total > 0) {
        reg.mtp_draft_tokens_total += obs.draft_total;
        reg.mtp_accepted_tokens_total += obs.draft_accepted;
        reg.mtp_last_acceptance_ratio = @as(f64, @floatFromInt(obs.draft_accepted)) / @as(f64, @floatFromInt(obs.draft_total));
    }
    if (obs.effective_mtp_draft > 0) {
        reg.mtp_current_draft_length = obs.effective_mtp_draft;
    }
}

pub fn formatPrometheus(reg: *MetricsRegistry, allocator: std.mem.Allocator) ![]u8 {
    reg.mu.lock();
    const copy = reg.*;
    reg.mu.unlock();

    const now_ms = std.time.milliTimestamp();
    const uptime_s: f64 = @as(f64, @floatFromInt(@max(@as(i64, 0), now_ms - copy.start_ms))) / 1000.0;
    const avg_dec_tps: f64 = if (copy.decode_seconds_total > 0.0)
        @as(f64, @floatFromInt(copy.generated_tokens_total)) / copy.decode_seconds_total
    else
        0.0;
    const mtp_acc_ratio: f64 = if (copy.mtp_draft_tokens_total > 0)
        @as(f64, @floatFromInt(copy.mtp_accepted_tokens_total)) / @as(f64, @floatFromInt(copy.mtp_draft_tokens_total))
    else
        0.0;
    const kv_util: f64 = if (copy.kv_salt.gpu_kv_pages_total > 0)
        @as(f64, @floatFromInt(copy.kv_salt.gpu_kv_pages_used)) / @as(f64, @floatFromInt(copy.kv_salt.gpu_kv_pages_total))
    else
        0.0;
    const salt_hit_ratio: f64 = if (copy.prompt_tokens_total > 0)
        @as(f64, @floatFromInt(copy.cached_tokens_total)) / @as(f64, @floatFromInt(copy.prompt_tokens_total))
    else
        0.0;

    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();
    const w = buf.writer();

    try w.print(
        \\# HELP orlm_info Static metadata about the running ORLM engine.
        \\# TYPE orlm_info gauge
        \\orlm_info{{model="{s}",mtp="{}",gpu_stages="{d}"}} 1
        \\# HELP orlm_uptime_seconds Seconds since ORLM HTTP server started.
        \\# TYPE orlm_uptime_seconds gauge
        \\orlm_uptime_seconds {d:.3}
        \\# HELP orlm_requests_inflight Number of currently active/queued generation requests.
        \\# TYPE orlm_requests_inflight gauge
        \\orlm_requests_inflight {d}
        \\# HELP orlm_requests_total Total HTTP inference requests by endpoint and status.
        \\# TYPE orlm_requests_total counter
        \\orlm_requests_total{{endpoint="chat",status="ok"}} {d}
        \\orlm_requests_total{{endpoint="chat",status="error"}} {d}
        \\orlm_requests_total{{endpoint="completion",status="ok"}} {d}
        \\orlm_requests_total{{endpoint="completion",status="error"}} {d}
        \\orlm_requests_total{{endpoint="responses",status="ok"}} {d}
        \\orlm_requests_total{{endpoint="responses",status="error"}} {d}
        \\# HELP orlm_prompt_tokens_total Cumulative prompt tokens received.
        \\# TYPE orlm_prompt_tokens_total counter
        \\orlm_prompt_tokens_total {d}
        \\# HELP orlm_cached_tokens_total Cumulative prompt tokens served from prefix/salt cache.
        \\# TYPE orlm_cached_tokens_total counter
        \\orlm_cached_tokens_total {d}
        \\# HELP orlm_prefill_tokens_total Cumulative uncached prompt tokens prefilled.
        \\# TYPE orlm_prefill_tokens_total counter
        \\orlm_prefill_tokens_total {d}
        \\# HELP orlm_generated_tokens_total Cumulative output tokens generated.
        \\# TYPE orlm_generated_tokens_total counter
        \\orlm_generated_tokens_total {d}
        \\# HELP orlm_prefill_seconds_total Cumulative time spent in prefill (seconds).
        \\# TYPE orlm_prefill_seconds_total counter
        \\orlm_prefill_seconds_total {d:.6}
        \\# HELP orlm_decode_seconds_total Cumulative time spent in decode (seconds).
        \\# TYPE orlm_decode_seconds_total counter
        \\orlm_decode_seconds_total {d:.6}
        \\# HELP orlm_evict_restore_seconds_total Cumulative time spent in salt eviction/restore (seconds).
        \\# TYPE orlm_evict_restore_seconds_total counter
        \\orlm_evict_restore_seconds_total {d:.6}
        \\# HELP orlm_last_prefill_tokens_per_second Prefill throughput of the most recent request.
        \\# TYPE orlm_last_prefill_tokens_per_second gauge
        \\orlm_last_prefill_tokens_per_second {d:.2}
        \\# HELP orlm_last_decode_tokens_per_second Decode throughput of the most recent request.
        \\# TYPE orlm_last_decode_tokens_per_second gauge
        \\orlm_last_decode_tokens_per_second {d:.2}
        \\# HELP orlm_ema_decode_tokens_per_second Exponential moving average decode throughput (tok/s).
        \\# TYPE orlm_ema_decode_tokens_per_second gauge
        \\orlm_ema_decode_tokens_per_second {d:.2}
        \\# HELP orlm_avg_decode_tokens_per_second Cumulative average decode throughput (tok/s).
        \\# TYPE orlm_avg_decode_tokens_per_second gauge
        \\orlm_avg_decode_tokens_per_second {d:.2}
        \\# HELP orlm_last_ttft_seconds Time to first token of the most recent request (seconds).
        \\# TYPE orlm_last_ttft_seconds gauge
        \\orlm_last_ttft_seconds {d:.6}
        \\# HELP orlm_ttft_seconds Time to first token histogram (evict_restore + prefill, seconds).
        \\# TYPE orlm_ttft_seconds histogram
        \\
    , .{
        copy.model_name,
        copy.use_mtp,
        copy.n_stages,
        uptime_s,
        copy.requests_inflight,
        copy.requests_ok[0],
        copy.requests_err[0],
        copy.requests_ok[1],
        copy.requests_err[1],
        copy.requests_ok[2],
        copy.requests_err[2],
        copy.prompt_tokens_total,
        copy.cached_tokens_total,
        copy.prefill_tokens_total,
        copy.generated_tokens_total,
        copy.prefill_seconds_total,
        copy.decode_seconds_total,
        copy.evict_restore_seconds_total,
        copy.last_prefill_tps,
        copy.last_decode_tps,
        copy.ema_decode_tps,
        avg_dec_tps,
        copy.last_ttft_seconds,
    });

    for (TTFT_BOUNDS, 0..) |b, bi| {
        try w.print("orlm_ttft_seconds_bucket{{le=\"{d:.2}\"}} {d}\n", .{ b, copy.ttft_buckets[bi] });
    }
    try w.print(
        \\orlm_ttft_seconds_bucket{{le="+Inf"}} {d}
        \\orlm_ttft_seconds_sum {d:.6}
        \\orlm_ttft_seconds_count {d}
        \\# HELP orlm_mtp_draft_tokens_total Cumulative speculative MTP draft tokens proposed.
        \\# TYPE orlm_mtp_draft_tokens_total counter
        \\orlm_mtp_draft_tokens_total {d}
        \\# HELP orlm_mtp_accepted_tokens_total Cumulative speculative MTP draft tokens accepted.
        \\# TYPE orlm_mtp_accepted_tokens_total counter
        \\orlm_mtp_accepted_tokens_total {d}
        \\# HELP orlm_mtp_acceptance_ratio Cumulative MTP draft acceptance rate [0..1].
        \\# TYPE orlm_mtp_acceptance_ratio gauge
        \\orlm_mtp_acceptance_ratio {d:.4}
        \\# HELP orlm_mtp_last_acceptance_ratio MTP draft acceptance rate of the most recent request [0..1].
        \\# TYPE orlm_mtp_last_acceptance_ratio gauge
        \\orlm_mtp_last_acceptance_ratio {d:.4}
        \\# HELP orlm_mtp_draft_length Effective MTP speculative draft length.
        \\# TYPE orlm_mtp_draft_length gauge
        \\orlm_mtp_draft_length {d}
        \\# HELP orlm_max_context_tokens Maximum supported context length in tokens.
        \\# TYPE orlm_max_context_tokens gauge
        \\orlm_max_context_tokens {d}
        \\# HELP orlm_max_contexts Maximum tracked cache_salt contexts.
        \\# TYPE orlm_max_contexts gauge
        \\orlm_max_contexts {d}
        \\# HELP orlm_active_contexts Currently tracked cache_salt contexts.
        \\# TYPE orlm_active_contexts gauge
        \\orlm_active_contexts {d}
        \\# HELP orlm_gpu_kv_pages_used Currently allocated FP8 KV cache pages on GPU.
        \\# TYPE orlm_gpu_kv_pages_used gauge
        \\orlm_gpu_kv_pages_used {d}
        \\# HELP orlm_gpu_kv_pages_total Total FP8 KV cache pages available on GPU.
        \\# TYPE orlm_gpu_kv_pages_total gauge
        \\orlm_gpu_kv_pages_total {d}
        \\# HELP orlm_gpu_kv_utilization_ratio GPU FP8 KV cache utilization ratio [0..1].
        \\# TYPE orlm_gpu_kv_utilization_ratio gauge
        \\orlm_gpu_kv_utilization_ratio {d:.4}
        \\# HELP orlm_host_ram_used_bytes Host RAM bytes used by evicted salt contexts.
        \\# TYPE orlm_host_ram_used_bytes gauge
        \\orlm_host_ram_used_bytes {d}
        \\# HELP orlm_host_ram_capacity_bytes Host RAM arena capacity for salt contexts.
        \\# TYPE orlm_host_ram_capacity_bytes gauge
        \\orlm_host_ram_capacity_bytes {d}
        \\# HELP orlm_disk_spill_used_bytes Disk spill bytes used by evicted salt contexts.
        \\# TYPE orlm_disk_spill_used_bytes gauge
        \\orlm_disk_spill_used_bytes {d}
        \\# HELP orlm_salt_evictions_total Total GPU-to-Host salt context evictions.
        \\# TYPE orlm_salt_evictions_total counter
        \\orlm_salt_evictions_total {d}
        \\# HELP orlm_salt_restores_total Total Host-to-GPU salt context restores.
        \\# TYPE orlm_salt_restores_total counter
        \\orlm_salt_restores_total {d}
        \\# HELP orlm_salt_disk_spills_total Total Host-to-Disk salt spills.
        \\# TYPE orlm_salt_disk_spills_total counter
        \\orlm_salt_disk_spills_total {d}
        \\# HELP orlm_salt_disk_restores_total Total Disk-to-GPU salt restores.
        \\# TYPE orlm_salt_disk_restores_total counter
        \\orlm_salt_disk_restores_total {d}
        \\# HELP orlm_salt_lru_purges_total Total LRU salt context purges.
        \\# TYPE orlm_salt_lru_purges_total counter
        \\orlm_salt_lru_purges_total {d}
        \\# HELP orlm_salt_prefix_hits_total Total salt prefix cache hits.
        \\# TYPE orlm_salt_prefix_hits_total counter
        \\orlm_salt_prefix_hits_total {d}
        \\# HELP orlm_salt_prefix_tokens_saved_total Cumulative prompt tokens saved by salt prefix reuse.
        \\# TYPE orlm_salt_prefix_tokens_saved_total counter
        \\orlm_salt_prefix_tokens_saved_total {d}
        \\# HELP orlm_salt_cache_hit_token_ratio Ratio of cached prompt tokens to total prompt tokens [0..1].
        \\# TYPE orlm_salt_cache_hit_token_ratio gauge
        \\orlm_salt_cache_hit_token_ratio {d:.4}
        \\
    , .{
        copy.ttft_count,
        copy.ttft_sum,
        copy.ttft_count,
        copy.mtp_draft_tokens_total,
        copy.mtp_accepted_tokens_total,
        mtp_acc_ratio,
        copy.mtp_last_acceptance_ratio,
        copy.mtp_current_draft_length,
        copy.kv_salt.max_context_tokens,
        copy.kv_salt.max_contexts,
        copy.kv_salt.active_contexts,
        copy.kv_salt.gpu_kv_pages_used,
        copy.kv_salt.gpu_kv_pages_total,
        kv_util,
        copy.kv_salt.host_ram_used_bytes,
        copy.kv_salt.host_ram_capacity_bytes,
        copy.kv_salt.disk_spill_used_bytes,
        copy.kv_salt.salt_evictions_total,
        copy.kv_salt.salt_restores_total,
        copy.kv_salt.salt_disk_spills_total,
        copy.kv_salt.salt_disk_restores_total,
        copy.kv_salt.salt_lru_purges_total,
        copy.kv_salt.salt_prefix_hits_total,
        copy.kv_salt.salt_prefix_tokens_saved_total,
        salt_hit_ratio,
    });
    try w.print(
        \\# HELP orlm_models_registered Total models registered in this ORLM instance.
        \\# TYPE orlm_models_registered gauge
        \\orlm_models_registered {d}
        \\# HELP orlm_models_gpu_resident Number of models currently loaded on GPU VRAM.
        \\# TYPE orlm_models_gpu_resident gauge
        \\orlm_models_gpu_resident {d}
        \\# HELP orlm_models_ram_cached Number of models pre-baked and resident in Host RAM ready for fast GPU load.
        \\# TYPE orlm_models_ram_cached gauge
        \\orlm_models_ram_cached {d}
        \\# HELP orlm_model_switches_total Total GPU model swap/load transitions from Host RAM.
        \\# TYPE orlm_model_switches_total counter
        \\orlm_model_switches_total {d}
        \\# HELP orlm_model_switch_seconds_total Cumulative seconds spent swapping models between Host RAM and GPU.
        \\# TYPE orlm_model_switch_seconds_total counter
        \\orlm_model_switch_seconds_total {d:.6}
        \\# HELP orlm_last_model_switch_seconds Duration of the most recent GPU model switch (seconds).
        \\# TYPE orlm_last_model_switch_seconds gauge
        \\orlm_last_model_switch_seconds {d:.6}
        \\# HELP orlm_cross_model_sessions Active logical cross-model salt_context sessions.
        \\# TYPE orlm_cross_model_sessions gauge
        \\orlm_cross_model_sessions {d}
        \\# HELP orlm_cross_model_session_switches_total Total cross-model switches recorded across salt sessions.
        \\# TYPE orlm_cross_model_session_switches_total counter
        \\orlm_cross_model_session_switches_total {d}
        \\# HELP orlm_vision_tokens_total Total multimodal visual tokens processed.
        \\# TYPE orlm_vision_tokens_total counter
        \\orlm_vision_tokens_total {d}
        \\# HELP orlm_vision_encode_seconds_total Cumulative seconds spent in native ViT visual encoding.
        \\# TYPE orlm_vision_encode_seconds_total counter
        \\orlm_vision_encode_seconds_total {d:.6}
        \\# HELP orlm_vision_cache_hits_total Total Vision Embedding LRU cache hits.
        \\# TYPE orlm_vision_cache_hits_total counter
        \\orlm_vision_cache_hits_total {d}
        \\# HELP orlm_vision_cache_misses_total Total Vision Embedding LRU cache misses.
        \\# TYPE orlm_vision_cache_misses_total counter
        \\orlm_vision_cache_misses_total {d}
        \\
    , .{
        copy.kv_salt.models_registered,
        copy.kv_salt.models_gpu_resident,
        copy.kv_salt.models_ram_cached,
        copy.model_switches_total,
        copy.model_switch_seconds_total,
        copy.last_model_switch_seconds,
        copy.kv_salt.cross_model_sessions,
        copy.kv_salt.cross_model_session_switches_total,
        copy.vision_tokens_total,
        copy.vision_encode_seconds_total,
        copy.vision_cache_hits_total,
        copy.vision_cache_misses_total,
    });

    return buf.toOwnedSlice();
}
