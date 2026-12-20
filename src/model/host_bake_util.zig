const std = @import("std");
const safetensors = @import("../format/safetensors.zig");
const types = @import("types.zig");
const stage_plan = @import("stage_plan.zig");
const host_slab = @import("host_slab.zig");

pub fn memAvailableBytes() usize {
    const file = std.fs.openFileAbsolute("/proc/meminfo", .{}) catch return 0;
    defer file.close();
    var buf: [4096]u8 = undefined;
    const n = file.readAll(&buf) catch return 0;
    var it = std.mem.splitScalar(u8, buf[0..n], '\n');
    while (it.next()) |line| {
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

fn prefaultWorker(shards: []const []const u8, embed: []const u8, tid: usize, n_thr: usize) void {
    if (tid == 0) {
        host_slab.adviseSlice(embed, std.posix.MADV.WILLNEED);
        host_slab.touchSlice(embed);
    }
    var idx: usize = tid;
    while (idx < shards.len) : (idx += n_thr) {
        host_slab.adviseSlice(shards[idx], std.posix.MADV.WILLNEED);
        host_slab.touchSlice(shards[idx]);
        host_slab.adviseSlice(shards[idx], std.posix.MADV.RANDOM);
    }
}

pub fn releaseRawShardsAndPrefaultHostTables(
    st: *const safetensors.SafetensorsDir,
    host_embed_bf16: []const u8,
    ple_shards: []const []const u8,
    host_ram_gb: usize,
) void {
    for (st.shards.items) |sh| {
        host_slab.dropFilePageCache(sh.fd, 0, sh.mapped.len);
    }
    var ple_bytes: usize = host_embed_bf16.len;
    for (ple_shards) |sh| ple_bytes += sh.len;
    const avail = memAvailableBytes();
    const need_headroom = host_ram_gb * 1024 * 1024 * 1024 + 4 * 1024 * 1024 * 1024;
    if (avail >= ple_bytes + need_headroom) {
        var threads: [4]?std.Thread = .{null} ** 4;
        for (0..threads.len) |ti| {
            threads[ti] = std.Thread.spawn(.{}, prefaultWorker, .{ ple_shards, host_embed_bf16, ti, threads.len }) catch null;
        }
        for (threads) |th| if (th) |h| h.join();
    } else {
        host_slab.adviseSlice(host_embed_bf16, std.posix.MADV.WILLNEED);
        host_slab.touchSlice(host_embed_bf16);
        for (ple_shards) |sh| host_slab.adviseSlice(sh, std.posix.MADV.RANDOM);
    }
}

pub fn estimateStageBytes(
    st: *const safetensors.SafetensorsDir,
    stage_ranges: []const types.StageRange,
    has_mtp: bool,
    upload_mtp_embd: bool,
    upload_mtp_q4_head: bool,
    embed_t: safetensors.StTensor,
    fp8_lm_head: bool,
) [types.MAX_GPUS]usize {
    const cfg = st.config;
    const n_embd: usize = cfg.embedding_length;
    const vocab_size: usize = cfg.vocab_size;
    const n_stages = stage_ranges.len;

    var est_bytes: [types.MAX_GPUS]usize = .{64 * 1024 * 1024} ** types.MAX_GPUS;
    if (upload_mtp_embd) {
        est_bytes[n_stages - 1] += safetensors.nBytes(embed_t) + 256;
    }
    if (upload_mtp_q4_head) {
        est_bytes[n_stages - 1] += vocab_size * (n_embd / 2) + vocab_size * (n_embd / 32) * 2 + 1024;
    }
    const use_fp8_lm = fp8_lm_head and (vocab_size % 128) == 0 and (n_embd % 128) == 0;
    if (safetensors.isTiedLmHead(st)) {
        est_bytes[n_stages - 1] += if (use_fp8_lm and embed_t.dtype == .bf16)
            (vocab_size * n_embd + (vocab_size / 128) * (n_embd / 128) * 4 + 512)
        else
            (safetensors.nBytes(embed_t) + 256);
    }
    var tit = st.tensors.iterator();
    while (tit.next()) |ent| {
        const name = ent.key_ptr.*;
        const t = ent.value_ptr.*;
        const owner = stage_plan.tensorOwnerStage(name, stage_ranges, has_mtp) orelse continue;
        if (std.mem.eql(u8, name, "lm_head.weight")) {
            est_bytes[owner] += if (use_fp8_lm and t.dtype == .bf16)
                (vocab_size * n_embd + (vocab_size / 128) * (n_embd / 128) * 4 + 512)
            else
                (safetensors.nBytes(t) + 256);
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
            est_bytes[owner] += safetensors.nElems(t) * @sizeOf(f32) + 256;
        } else {
            est_bytes[owner] += safetensors.nBytes(t) + 256;
        }
    }
    for (0..n_stages) |s| {
        est_bytes[s] = std.mem.alignForward(usize, est_bytes[s], 4096);
    }
    return est_bytes;
}
