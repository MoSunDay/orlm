const std = @import("std");
const gguf = @import("gguf.zig");

pub const StDtype = enum {
    f32,
    f16,
    bf16,
    f8_e4m3,
    i64,
    i32,
    unknown,
};

pub const StTensor = struct {
    shard_idx: usize,
    dtype: StDtype,
    n_dims: usize,
    shape: [5]usize,
    data_start: usize, // byte offset inside shard mmap
    data_end: usize,
};

pub const ShardMap = struct {
    fd: std.posix.fd_t,
    mapped: []align(std.heap.page_size_min) const u8,
};

/// Zero-copy mmap multi-shard Safetensors directory state.
pub const SafetensorsDir = struct {
    allocator: std.mem.Allocator,
    dir_path: []u8,
    config: gguf.ModelConfig,
    shards: std.ArrayList(ShardMap),
    tensors: std.StringHashMap(StTensor),
    arena: std.heap.ArenaAllocator,
};

pub const Fp8Quantized = struct {
    fp8: []u8,
    scales: []f32,
};

pub const Int4Quantized = struct {
    q4: []u8,
    scales_f16: []u16,
};

const Fp8QuantWork = struct {
    bf16_raw: []const u8,
    fp8: []u8,
    scales: []f32,
    K: usize,
    n_kb: usize,
    nb_start: usize,
    nb_end: usize,
};

const Int4QuantWork = struct {
    bf16_raw: []const u8,
    q4: []u8,
    scales_f16: []u16,
    K: usize,
    n_grp: usize,
    half_k: usize,
    r_start: usize,
    r_end: usize,
};

pub fn nBytes(t: StTensor) usize {
    return t.data_end - t.data_start;
}

pub fn nElems(t: StTensor) usize {
    var n: usize = 1;
    for (0..@min(t.n_dims, t.shape.len)) |i| n *= t.shape[i];
    return n;
}

fn lessStr(_: void, a: []u8, b: []u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn jsonU32(obj: std.json.ObjectMap, k: []const u8, def: u32) u32 {
    if (obj.get(k)) |v| {
        return switch (v) {
            .integer => |n| @intCast(n),
            else => def,
        };
    }
    return def;
}

fn jsonF32(obj: std.json.ObjectMap, k: []const u8, def: f32) f32 {
    if (obj.get(k)) |v| {
        return switch (v) {
            .float => |n| @floatCast(n),
            .integer => |n| @floatFromInt(n),
            else => def,
        };
    }
    return def;
}

fn jsonStr(obj: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    if (obj.get(k)) |v| {
        return switch (v) {
            .string => |s| s,
            else => null,
        };
    }
    return null;
}

fn jsonBool(obj: std.json.ObjectMap, k: []const u8, def: bool) bool {
    if (obj.get(k)) |v| {
        return switch (v) {
            .bool => |b| b,
            else => def,
        };
    }
    return def;
}

pub fn open(allocator: std.mem.Allocator, dir_path: []const u8) !SafetensorsDir {
    var dir_state = SafetensorsDir{
        .allocator = allocator,
        .dir_path = try allocator.dupe(u8, dir_path),
        .config = .{},
        .shards = std.ArrayList(ShardMap).init(allocator),
        .tensors = std.StringHashMap(StTensor).init(allocator),
        .arena = std.heap.ArenaAllocator.init(allocator),
    };
    errdefer close(&dir_state);

    try loadConfigJson(&dir_state);

    var dir = try std.fs.cwd().openDir(dir_path, .{ .iterate = true });
    defer dir.close();

    var shard_names = std.ArrayList([]u8).init(allocator);
    defer {
        for (shard_names.items) |n| allocator.free(n);
        shard_names.deinit();
    }

    var it = dir.iterate();
    while (try it.next()) |ent| {
        if (ent.kind == .file and std.mem.endsWith(u8, ent.name, ".safetensors")) {
            try shard_names.append(try allocator.dupe(u8, ent.name));
        }
    }
    std.mem.sort([]u8, shard_names.items, {}, lessStr);

    for (shard_names.items) |name| {
        const full_path = try std.fs.path.join(allocator, &.{ dir_path, name });
        defer allocator.free(full_path);
        try loadShard(&dir_state, full_path);
    }

    return dir_state;
}

pub fn close(st: *SafetensorsDir) void {
    st.tensors.deinit();
    for (st.shards.items) |sh| {
        std.posix.munmap(sh.mapped);
        std.posix.close(sh.fd);
    }
    st.shards.deinit();
    st.arena.deinit();
    st.allocator.free(st.dir_path);
}

fn loadConfigJson(st: *SafetensorsDir) !void {
    const cfg_path = try std.fs.path.join(st.allocator, &.{ st.dir_path, "config.json" });
    defer st.allocator.free(cfg_path);

    const data = try std.fs.cwd().readFileAlloc(st.allocator, cfg_path, 4 * 1024 * 1024);
    defer st.allocator.free(data);

    const parsed = try std.json.parseFromSlice(std.json.Value, st.allocator, data, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const tc = if (root.get("text_config")) |v| v.object else root;
    const aa = st.arena.allocator();

    const root_mt = jsonStr(root, "model_type") orelse "";
    const text_mt = jsonStr(tc, "model_type") orelse "";
    const is_qwen4 = std.mem.startsWith(u8, root_mt, "qwen4") or std.mem.startsWith(u8, text_mt, "qwen4") or (tc.get("hc_count") != null);

    st.config.is_qwen4 = is_qwen4;
    st.config.arch = if (is_qwen4) "qwen4_moe" else "qwen35";
    const base_name = std.fs.path.basename(std.mem.trimRight(u8, st.dir_path, "/"));
    st.config.name = if (base_name.len > 0) try aa.dupe(u8, base_name) else (if (is_qwen4) "Qwen4-35B-A3B-FP8" else "Qwen3.8-27B-FP8");
    st.config.block_count = jsonU32(tc, "num_hidden_layers", if (is_qwen4) 40 else 64);
    st.config.nextn_predict_layers = jsonU32(tc, "mtp_num_hidden_layers", 1);
    st.config.total_block_count = st.config.block_count + st.config.nextn_predict_layers;
    st.config.context_length = jsonU32(tc, "max_position_embeddings", 262144);
    st.config.embedding_length = jsonU32(tc, "hidden_size", if (is_qwen4) 2048 else 5120);
    st.config.feed_forward_length = jsonU32(tc, "intermediate_size", if (is_qwen4) 512 else 17408);
    st.config.head_count = jsonU32(tc, "num_attention_heads", if (is_qwen4) 16 else 24);
    st.config.head_count_kv = jsonU32(tc, "num_key_value_heads", if (is_qwen4) 2 else 4);
    st.config.key_length = jsonU32(tc, "head_dim", 256);
    st.config.value_length = st.config.key_length;
    st.config.rms_eps = jsonF32(tc, "rms_norm_eps", 1e-6);
    st.config.full_attention_interval = jsonU32(tc, "full_attention_interval", 4);
    st.config.ssm_conv_kernel = jsonU32(tc, "linear_conv_kernel_dim", 4);
    st.config.ssm_state_size = jsonU32(tc, "linear_key_head_dim", 128);
    st.config.ssm_group_count = jsonU32(tc, "linear_num_key_heads", 16);
    st.config.ssm_time_step_rank = jsonU32(tc, "linear_num_value_heads", if (is_qwen4) 32 else 48);
    const linear_v_dim = jsonU32(tc, "linear_value_head_dim", st.config.ssm_state_size);
    st.config.ssm_inner_size = st.config.ssm_time_step_rank * linear_v_dim;
    st.config.vocab_size = jsonU32(tc, "vocab_size", 248320);
    st.config.bos_token_id = @intCast(jsonU32(tc, "bos_token_id", 248044));
    st.config.ngram_eos_token_id = @intCast(jsonU32(tc, "eos_token_id", 248044));
    st.config.eos_token_id = 248046;
    const root_tie = jsonBool(root, "tie_word_embeddings", false);
    st.config.tie_word_embeddings = jsonBool(tc, "tie_word_embeddings", root_tie);

    if (tc.get("layer_types")) |lt_val| {
        if (lt_val == .array) {
            st.config.has_layer_types = true;
            var mask: u64 = 0;
            for (lt_val.array.items, 0..) |item, idx| {
                if (idx < 64 and item == .string and std.mem.eql(u8, item.string, "linear_attention")) {
                    mask |= (@as(u64, 1) << @intCast(idx));
                }
            }
            st.config.layer_types_mask = mask;
        }
    }

    if (is_qwen4) {
        st.config.hc_count = jsonU32(tc, "hc_count", 4);
        st.config.hc_lowrank = jsonU32(tc, "hc_lowrank", 256);
        st.config.num_experts = jsonU32(tc, "num_experts", 256);
        st.config.num_experts_per_tok = jsonU32(tc, "num_experts_per_tok", 8);
        st.config.moe_intermediate_size = jsonU32(tc, "moe_intermediate_size", 512);
        st.config.shared_expert_intermediate_size = jsonU32(tc, "shared_expert_intermediate_size", 512);
        if (st.config.feed_forward_length == 0) {
            st.config.feed_forward_length = st.config.moe_intermediate_size;
        }
        if (jsonStr(tc, "output_gate_type")) |ogt| {
            st.config.gdn_gate_sigmoid = std.mem.eql(u8, ogt, "sigmoid");
        }
        if (tc.get("ple_layer_ids")) |pl_val| {
            if (pl_val == .array and pl_val.array.items.len > 0) {
                const one_based: i32 = @intCast(pl_val.array.items[0].integer);
                st.config.ple_layer_id = one_based - 1;
            }
        }
        st.config.ple_embed_dim = jsonU32(tc, "ple_embed_dim", st.config.embedding_length);
        st.config.ple_conv_kernel_size = jsonU32(tc, "ple_conv_kernel_size", 4);
        st.config.ngram_size = jsonU32(tc, "ngram_size", 3);
        st.config.heads_per_ngram = jsonU32(tc, "heads_per_ngram", 8);
        st.config.split_ngram_parts = jsonU32(tc, "split_ngram_parts", 128);
        st.config.make_ngram_vocab_size_divisible_by = jsonU32(tc, "make_ngram_vocab_size_divisible_by", 512);
        st.config.indexer_n_heads = jsonU32(tc, "indexer_n_heads", 0);
        st.config.indexer_kv_heads = jsonU32(tc, "indexer_kv_heads", 1);
        st.config.indexer_head_dim = jsonU32(tc, "indexer_head_dim", 128);
        st.config.indexer_budget = jsonU32(tc, "indexer_budget", 0);
        st.config.indexer_compress_ratio = jsonU32(tc, "indexer_compress_ratio", 4);
    }

    if (tc.get("rope_parameters")) |rp| {
        if (rp == .object) {
            st.config.rope_freq_base = jsonF32(rp.object, "rope_theta", 10000000.0);
            const pf = jsonF32(rp.object, "partial_rotary_factor", 0.25);
            st.config.rope_dim_count = @intFromFloat(@as(f32, @floatFromInt(st.config.key_length)) * pf);
        }
    }
}

fn loadShard(st: *SafetensorsDir, path: []const u8) !void {
    const file = try std.fs.cwd().openFile(path, .{});
    const stat = try file.stat();
    const file_size: usize = @intCast(stat.size);
    const mapped = try std.posix.mmap(
        null,
        file_size,
        std.posix.PROT.READ,
        .{ .TYPE = .SHARED },
        file.handle,
        0,
    );
    errdefer {
        std.posix.munmap(mapped);
        file.close();
    }

    if (mapped.len < 8) return error.InvalidSafetensors;
    const hlen: usize = @intCast(std.mem.readInt(u64, mapped[0..8], .little));
    if (8 + hlen > mapped.len) return error.InvalidSafetensors;
    const header_json = mapped[8 .. 8 + hlen];
    const data_base = 8 + hlen;

    const shard_idx = st.shards.items.len;
    try st.shards.append(.{ .fd = file.handle, .mapped = mapped });

    const parsed = try std.json.parseFromSlice(std.json.Value, st.allocator, header_json, .{});
    defer parsed.deinit();

    const aa = st.arena.allocator();
    var it = parsed.value.object.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;

        const obj = entry.value_ptr.*.object;
        const dtype_str = obj.get("dtype").?.string;
        const dtype: StDtype = if (std.mem.eql(u8, dtype_str, "F8_E4M3"))
            .f8_e4m3
        else if (std.mem.eql(u8, dtype_str, "BF16"))
            .bf16
        else if (std.mem.eql(u8, dtype_str, "F16"))
            .f16
        else if (std.mem.eql(u8, dtype_str, "F32"))
            .f32
        else if (std.mem.eql(u8, dtype_str, "I64"))
            .i64
        else if (std.mem.eql(u8, dtype_str, "I32"))
            .i32
        else
            .unknown;

        const shape_arr = obj.get("shape").?.array;
        var shape: [5]usize = .{ 1, 1, 1, 1, 1 };
        for (shape_arr.items, 0..) |sv, d| {
            if (d < 5) shape[d] = @intCast(sv.integer);
        }
        const offs = obj.get("data_offsets").?.array;
        const d0: usize = @intCast(offs.items[0].integer);
        const d1: usize = @intCast(offs.items[1].integer);

        const owned_name = try aa.dupe(u8, name);
        try st.tensors.put(owned_name, .{
            .shard_idx = shard_idx,
            .dtype = dtype,
            .n_dims = shape_arr.items.len,
            .shape = shape,
            .data_start = data_base + d0,
            .data_end = data_base + d1,
        });
    }
}

pub fn get(st: *const SafetensorsDir, name: []const u8) ?StTensor {
    return st.tensors.get(name);
}

pub fn isTiedLmHead(st: *const SafetensorsDir) bool {
    return get(st, "lm_head.weight") == null and st.config.tie_word_embeddings;
}

pub fn resolveLmHead(st: *const SafetensorsDir) ?StTensor {
    if (get(st, "lm_head.weight")) |t| return t;
    if (st.config.tie_word_embeddings) {
        return get(st, "model.language_model.embed_tokens.weight");
    }
    return null;
}

pub fn lmHeadBaseName(st: *const SafetensorsDir) []const u8 {
    return if (get(st, "lm_head.weight") != null) "lm_head" else "model.language_model.embed_tokens";
}

pub fn getBytes(st: *const SafetensorsDir, t: StTensor) []const u8 {
    return st.shards.items[t.shard_idx].mapped[t.data_start..t.data_end];
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn fp8E4M3ToF32(b: u8) f32 {
    if ((b & 0x7F) == 0x7F) return 0.0;
    const sign: u32 = @as(u32, b & 0x80) << 24;
    const em: u32 = b & 0x7F;
    if (em >= 8) {
        return @bitCast(sign | ((em + 960) << 20));
    }
    const sub_scale: f32 = @bitCast(sign | 0x3B000000);
    return @as(f32, @floatFromInt(em)) * sub_scale;
}

pub fn readAsI64(st: *const SafetensorsDir, allocator: std.mem.Allocator, name: []const u8) ![]i64 {
    const t = get(st, name) orelse {
        std.debug.print("Missing safetensors I64 tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
    const raw = getBytes(st, t);
    const n = nElems(t);
    const out = try allocator.alloc(i64, n);
    switch (t.dtype) {
        .i64 => {
            for (0..n) |i| out[i] = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
        },
        .i32 => {
            for (0..n) |i| out[i] = @intCast(std.mem.readInt(i32, raw[i * 4 ..][0..4], .little));
        },
        else => return error.UnsupportedDtype,
    }
    return out;
}

pub fn readAsF32(st: *const SafetensorsDir, allocator: std.mem.Allocator, name: []const u8, add_one: bool, neg_exp: bool) ![]f32 {
    const t = get(st, name) orelse {
        std.debug.print("Missing safetensors tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
    const raw = getBytes(st, t);
    const n = nElems(t);
    const out = try allocator.alloc(f32, n);
    switch (t.dtype) {
        .bf16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                var v = bf16ToF32(bits);
                if (add_one) v += 1.0;
                if (neg_exp) v = -@exp(v);
                out[i] = v;
            }
        },
        .f32 => {
            for (0..n) |i| {
                var v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                if (add_one) v += 1.0;
                if (neg_exp) v = -@exp(v);
                out[i] = v;
            }
        },
        else => return error.UnsupportedDtype,
    }
    return out;
}

fn runFp8QuantWorker(w: Fp8QuantWork) void {
    for (w.nb_start..w.nb_end) |nb| {
        for (0..w.n_kb) |kb| {
            var amax: f32 = 0.0;
            for (0..128) |dr| {
                const r = nb * 128 + dr;
                const row_off = (r * w.K + kb * 128) * 2;
                for (0..128) |dc| {
                    const bits = std.mem.readInt(u16, w.bf16_raw[row_off + dc * 2 ..][0..2], .little);
                    const v = @abs(bf16ToF32(bits));
                    if (v > amax) amax = v;
                }
            }
            const sc = @max(amax / 448.0, 1e-12);
            const inv_sc = 1.0 / sc;
            w.scales[nb * w.n_kb + kb] = sc;

            for (0..128) |dr| {
                const r = nb * 128 + dr;
                const row_off = (r * w.K + kb * 128) * 2;
                const dst_off = r * w.K + kb * 128;
                for (0..128) |dc| {
                    const bits = std.mem.readInt(u16, w.bf16_raw[row_off + dc * 2 ..][0..2], .little);
                    w.fp8[dst_off + dc] = f32ToFp8E4M3(bf16ToF32(bits) * inv_sc);
                }
            }
        }
    }
}

pub fn quantizeBf16ToFp8B128(allocator: std.mem.Allocator, bf16_raw: []const u8, N: usize, K: usize) !Fp8Quantized {
    const n_nb = N / 128;
    const n_kb = K / 128;
    const fp8 = try allocator.alloc(u8, N * K);
    errdefer allocator.free(fp8);
    const scales = try allocator.alloc(f32, n_nb * n_kb);
    errdefer allocator.free(scales);

    const n_threads: usize = @min(16, @max(1, n_nb));
    var threads: [16]?std.Thread = [_]?std.Thread{null} ** 16;
    const per = (n_nb + n_threads - 1) / n_threads;
    for (0..n_threads) |t| {
        const s = t * per;
        if (s >= n_nb) break;
        const e = @min(n_nb, s + per);
        const w = Fp8QuantWork{
            .bf16_raw = bf16_raw,
            .fp8 = fp8,
            .scales = scales,
            .K = K,
            .n_kb = n_kb,
            .nb_start = s,
            .nb_end = e,
        };
        threads[t] = std.Thread.spawn(.{}, runFp8QuantWorker, .{w}) catch blk: {
            runFp8QuantWorker(w);
            break :blk null;
        };
    }
    for (threads) |th| {
        if (th) |h| h.join();
    }
    return .{ .fp8 = fp8, .scales = scales };
}

fn quantNibble(v: f32, inv_sc: f32) u8 {
    const s = @round(v * inv_sc);
    const c = @max(@as(f32, -7.0), @min(@as(f32, 7.0), s));
    const qi: i32 = @as(i32, @intFromFloat(c)) + 8;
    return @intCast(qi);
}

fn runInt4QuantWorker(w: Int4QuantWork) void {
    var vals: [32]f32 = undefined;
    for (w.r_start..w.r_end) |r| {
        const row_in = r * w.K * 2;
        const row_q4 = r * w.half_k;
        const row_sc = r * w.n_grp;
        for (0..w.n_grp) |g| {
            const base = row_in + g * 64;
            var amax: f32 = 0.0;
            for (0..32) |i| {
                const bits = std.mem.readInt(u16, w.bf16_raw[base + i * 2 ..][0..2], .little);
                const v = bf16ToF32(bits);
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc_f16: f16 = @floatCast(amax / 7.0);
            const sc_round: f32 = @floatCast(sc_f16);
            const inv_sc: f32 = if (sc_round > 0.0) (1.0 / sc_round) else 0.0;
            w.scales_f16[row_sc + g] = @bitCast(sc_f16);

            const dst = row_q4 + g * 16;
            for (0..16) |j| {
                const lo = quantNibble(vals[j * 2], inv_sc);
                const hi = quantNibble(vals[j * 2 + 1], inv_sc);
                w.q4[dst + j] = lo | (hi << 4);
            }
        }
    }
}

pub fn quantizeBf16ToInt4G32(allocator: std.mem.Allocator, bf16_raw: []const u8, N: usize, K: usize) !Int4Quantized {
    const n_grp = K / 32;
    const half_k = K / 2;
    const q4 = try allocator.alloc(u8, N * half_k);
    errdefer allocator.free(q4);
    const scales_f16 = try allocator.alloc(u16, N * n_grp);
    errdefer allocator.free(scales_f16);

    const n_threads: usize = @min(16, @max(1, N / 256));
    var threads: [16]?std.Thread = [_]?std.Thread{null} ** 16;
    const per = (N + n_threads - 1) / n_threads;
    for (0..n_threads) |t| {
        const s = t * per;
        if (s >= N) break;
        const e = @min(N, s + per);
        const w = Int4QuantWork{
            .bf16_raw = bf16_raw,
            .q4 = q4,
            .scales_f16 = scales_f16,
            .K = K,
            .n_grp = n_grp,
            .half_k = half_k,
            .r_start = s,
            .r_end = e,
        };
        threads[t] = std.Thread.spawn(.{}, runInt4QuantWorker, .{w}) catch blk: {
            runInt4QuantWorker(w);
            break :blk null;
        };
    }
    for (threads) |th| {
        if (th) |h| h.join();
    }
    return .{ .q4 = q4, .scales_f16 = scales_f16 };
}

const Fp8ToInt4Work = struct {
    fp8_raw: []const u8,
    scales_f32: []const f32,
    q4: []u8,
    scales_f16: []u16,
    K: usize,
    n_kb: usize,
    n_grp: usize,
    half_k: usize,
    r_start: usize,
    r_end: usize,
};

fn runFp8ToInt4Worker(w: Fp8ToInt4Work) void {
    var vals: [32]f32 = undefined;
    for (w.r_start..w.r_end) |r| {
        const row_in = r * w.K;
        const row_q4 = r * w.half_k;
        const row_sc = r * w.n_grp;
        const rb = r / 128;
        for (0..w.n_grp) |g| {
            const sc_b128 = w.scales_f32[rb * w.n_kb + (g / 4)];
            const base = row_in + g * 32;
            var amax: f32 = 0.0;
            for (0..32) |i| {
                const v = fp8E4M3ToF32(w.fp8_raw[base + i]) * sc_b128;
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc_f16: f16 = @floatCast(amax / 7.0);
            const sc_round: f32 = @floatCast(sc_f16);
            const inv_sc: f32 = if (sc_round > 0.0) (1.0 / sc_round) else 0.0;
            w.scales_f16[row_sc + g] = @bitCast(sc_f16);
            const dst = row_q4 + g * 16;
            for (0..16) |j| {
                const lo = quantNibble(vals[j * 2], inv_sc);
                const hi = quantNibble(vals[j * 2 + 1], inv_sc);
                w.q4[dst + j] = lo | (hi << 4);
            }
        }
    }
}

pub fn quantizeFp8B128ToInt4G32(
    allocator: std.mem.Allocator,
    fp8_raw: []const u8,
    scales_f32: []const f32,
    N: usize,
    K: usize,
) !Int4Quantized {
    const n_grp = K / 32;
    const half_k = K / 2;
    const n_kb = K / 128;
    const q4 = try allocator.alloc(u8, N * half_k);
    errdefer allocator.free(q4);
    const scales_f16 = try allocator.alloc(u16, N * n_grp);
    errdefer allocator.free(scales_f16);

    const n_threads: usize = @min(16, @max(1, N / 256));
    var threads: [16]?std.Thread = [_]?std.Thread{null} ** 16;
    const per = (N + n_threads - 1) / n_threads;
    for (0..n_threads) |t| {
        const s = t * per;
        if (s >= N) break;
        const e = @min(N, s + per);
        const w = Fp8ToInt4Work{
            .fp8_raw = fp8_raw,
            .scales_f32 = scales_f32,
            .q4 = q4,
            .scales_f16 = scales_f16,
            .K = K,
            .n_kb = n_kb,
            .n_grp = n_grp,
            .half_k = half_k,
            .r_start = s,
            .r_end = e,
        };
        threads[t] = std.Thread.spawn(.{}, runFp8ToInt4Worker, .{w}) catch blk: {
            runFp8ToInt4Worker(w);
            break :blk null;
        };
    }
    for (threads) |th| {
        if (th) |h| h.join();
    }
    return .{ .q4 = q4, .scales_f16 = scales_f16 };
}

pub fn f32ToFp8E4M3(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const abs_bits: u32 = bits & 0x7FFFFFFF;
    if (abs_bits >= 0x43E00000) return sign | 0x7E;
    if (abs_bits < 0x3A800000) return sign;
    const exp: i32 = @as(i32, @intCast((abs_bits >> 23) & 0xFF)) - 127;
    const mant: u32 = abs_bits & 0x7FFFFF;
    if (exp < -6) {
        const shift: u5 = @intCast(-6 - exp);
        const full_m: u32 = 0x800000 | mant;
        const rshift: u5 = @intCast(20 + @as(u32, shift));
        const round_bit: u32 = @as(u32, 1) << (rshift - 1);
        const sticky = full_m & (round_bit - 1);
        var q = full_m >> rshift;
        if ((full_m & round_bit) != 0 and (sticky != 0 or (q & 1) != 0)) q += 1;
        if (q >= 8) return sign | 0x08;
        return sign | @as(u8, @intCast(q));
    }
    var biased_exp: u32 = @intCast(exp + 7);
    var q: u32 = mant >> 20;
    const rem: u32 = mant & 0xFFFFF;
    if (rem > 0x80000 or (rem == 0x80000 and (q & 1) != 0)) {
        q += 1;
        if (q == 8) {
            q = 0;
            biased_exp += 1;
        }
    }
    if (biased_exp >= 15 and q >= 7) return sign | 0x7E;
    return sign | @as(u8, @intCast((biased_exp << 3) | q));
}
