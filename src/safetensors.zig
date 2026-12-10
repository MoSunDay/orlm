const std = @import("std");
const gguf = @import("gguf.zig");
const cuda = @import("cuda_ffi.zig");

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
    shape: [4]usize,
    data_start: usize, // byte offset inside shard mmap
    data_end: usize,

    pub fn nBytes(self: StTensor) usize {
        return self.data_end - self.data_start;
    }

    pub fn nElems(self: StTensor) usize {
        var n: usize = 1;
        for (0..self.n_dims) |i| n *= self.shape[i];
        return n;
    }
};

pub const ShardMap = struct {
    fd: std.posix.fd_t,
    mapped: []align(std.heap.page_size_min) const u8,
};

/// Zero-copy mmap multi-shard Safetensors loader for Official `Qwen/Qwen3.8-27B-FP8`.
pub const SafetensorsDir = struct {
    allocator: std.mem.Allocator,
    dir_path: []u8,
    config: gguf.ModelConfig,
    shards: std.ArrayList(ShardMap),
    tensors: std.StringHashMap(StTensor),
    // Backing arena for tensor name strings
    arena: std.heap.ArenaAllocator,

    pub fn open(allocator: std.mem.Allocator, dir_path: []const u8) !SafetensorsDir {
        var self = SafetensorsDir{
            .allocator = allocator,
            .dir_path = try allocator.dupe(u8, dir_path),
            .config = .{},
            .shards = std.ArrayList(ShardMap).init(allocator),
            .tensors = std.StringHashMap(StTensor).init(allocator),
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
        errdefer self.close();

        // 1. Parse config.json
        try self.loadConfigJson();

        // 2. Discover & mmap all non-vision *.safetensors shards in dir_path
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
        std.mem.sort([]u8, shard_names.items, {}, struct {
            fn cmp(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.cmp);

        for (shard_names.items) |name| {
            const full_path = try std.fs.path.join(allocator, &.{ dir_path, name });
            defer allocator.free(full_path);
            try self.loadShard(full_path);
        }

        return self;
    }

    pub fn close(self: *SafetensorsDir) void {
        self.tensors.deinit();
        for (self.shards.items) |sh| {
            std.posix.munmap(sh.mapped);
            std.posix.close(sh.fd);
        }
        self.shards.deinit();
        self.arena.deinit();
        self.allocator.free(self.dir_path);
    }

    fn loadConfigJson(self: *SafetensorsDir) !void {
        const cfg_path = try std.fs.path.join(self.allocator, &.{ self.dir_path, "config.json" });
        defer self.allocator.free(cfg_path);

        const data = try std.fs.cwd().readFileAlloc(self.allocator, cfg_path, 4 * 1024 * 1024);
        defer self.allocator.free(data);

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, data, .{});
        defer parsed.deinit();

        const root = parsed.value.object;
        const tc = if (root.get("text_config")) |v| v.object else root;
        const aa = self.arena.allocator();

        const getU32 = struct {
            fn f(obj: std.json.ObjectMap, k: []const u8, def: u32) u32 {
                if (obj.get(k)) |v| {
                    return switch (v) {
                        .integer => |n| @intCast(n),
                        else => def,
                    };
                }
                return def;
            }
        }.f;

        const getF32 = struct {
            fn f(obj: std.json.ObjectMap, k: []const u8, def: f32) f32 {
                if (obj.get(k)) |v| {
                    return switch (v) {
                        .float => |n| @floatCast(n),
                        .integer => |n| @floatFromInt(n),
                        else => def,
                    };
                }
                return def;
            }
        }.f;

        const getStr = struct {
            fn f(obj: std.json.ObjectMap, k: []const u8) ?[]const u8 {
                if (obj.get(k)) |v| {
                    return switch (v) {
                        .string => |s| s,
                        else => null,
                    };
                }
                return null;
            }
        }.f;

        const root_mt = getStr(root, "model_type") orelse "";
        const text_mt = getStr(tc, "model_type") orelse "";
        const is_qwen4 = std.mem.startsWith(u8, root_mt, "qwen4") or std.mem.startsWith(u8, text_mt, "qwen4") or (tc.get("hc_count") != null);

        self.config.is_qwen4 = is_qwen4;
        self.config.arch = if (is_qwen4) "qwen4_moe" else "qwen35";
        const base_name = std.fs.path.basename(std.mem.trimRight(u8, self.dir_path, "/"));
        self.config.name = if (base_name.len > 0) try aa.dupe(u8, base_name) else (if (is_qwen4) "Qwen4-35B-A3B-FP8" else "Qwen3.8-27B-FP8");
        self.config.block_count = getU32(tc, "num_hidden_layers", if (is_qwen4) 40 else 64);
        self.config.nextn_predict_layers = getU32(tc, "mtp_num_hidden_layers", 1);
        self.config.total_block_count = self.config.block_count + self.config.nextn_predict_layers;
        self.config.context_length = getU32(tc, "max_position_embeddings", 262144);
        self.config.embedding_length = getU32(tc, "hidden_size", if (is_qwen4) 2048 else 5120);
        self.config.feed_forward_length = getU32(tc, "intermediate_size", if (is_qwen4) 512 else 17408);
        self.config.head_count = getU32(tc, "num_attention_heads", if (is_qwen4) 16 else 24);
        self.config.head_count_kv = getU32(tc, "num_key_value_heads", if (is_qwen4) 2 else 4);
        self.config.key_length = getU32(tc, "head_dim", 256);
        self.config.value_length = self.config.key_length;
        self.config.rms_eps = getF32(tc, "rms_norm_eps", 1e-6);
        self.config.full_attention_interval = getU32(tc, "full_attention_interval", 4);
        self.config.ssm_conv_kernel = getU32(tc, "linear_conv_kernel_dim", 4);
        self.config.ssm_state_size = getU32(tc, "linear_key_head_dim", 128);
        self.config.ssm_group_count = getU32(tc, "linear_num_key_heads", 16);
        self.config.ssm_time_step_rank = getU32(tc, "linear_num_value_heads", if (is_qwen4) 32 else 48);
        self.config.ssm_inner_size = self.config.ssm_time_step_rank * self.config.ssm_state_size;
        self.config.vocab_size = getU32(tc, "vocab_size", 248320);
        self.config.bos_token_id = @intCast(getU32(tc, "bos_token_id", 248044));
        self.config.ngram_eos_token_id = @intCast(getU32(tc, "eos_token_id", 248044));
        // Qwen3.8 / Qwen4 chat EOS is <|im_end|> = 248046 (config eos_token_id is <|endoftext|> = 248044)
        self.config.eos_token_id = 248046;

        // Parse layer_types array if present
        if (tc.get("layer_types")) |lt_val| {
            if (lt_val == .array) {
                self.config.has_layer_types = true;
                var mask: u64 = 0;
                for (lt_val.array.items, 0..) |item, idx| {
                    if (idx < 64 and item == .string and std.mem.eql(u8, item.string, "linear_attention")) {
                        mask |= (@as(u64, 1) << @intCast(idx));
                    }
                }
                self.config.layer_types_mask = mask;
            }
        }

        // Qwen4-specific parameters
        if (is_qwen4) {
            self.config.hc_count = getU32(tc, "hc_count", 4);
            self.config.hc_lowrank = getU32(tc, "hc_lowrank", 256);
            self.config.num_experts = getU32(tc, "num_experts", 256);
            self.config.num_experts_per_tok = getU32(tc, "num_experts_per_tok", 8);
            self.config.moe_intermediate_size = getU32(tc, "moe_intermediate_size", 512);
            self.config.shared_expert_intermediate_size = getU32(tc, "shared_expert_intermediate_size", 512);
            if (self.config.feed_forward_length == 0) {
                self.config.feed_forward_length = self.config.moe_intermediate_size;
            }
            if (getStr(tc, "output_gate_type")) |ogt| {
                self.config.gdn_gate_sigmoid = std.mem.eql(u8, ogt, "sigmoid");
            }
            if (tc.get("ple_layer_ids")) |pl_val| {
                if (pl_val == .array and pl_val.array.items.len > 0) {
                    const one_based: i32 = @intCast(pl_val.array.items[0].integer);
                    self.config.ple_layer_id = one_based - 1; // 1-based in config -> 0-based layer index!
                }
            }
            self.config.ple_embed_dim = getU32(tc, "ple_embed_dim", self.config.embedding_length);
            self.config.ple_conv_kernel_size = getU32(tc, "ple_conv_kernel_size", 4);
            self.config.ngram_size = getU32(tc, "ngram_size", 3);
            self.config.heads_per_ngram = getU32(tc, "heads_per_ngram", 8);
            self.config.split_ngram_parts = getU32(tc, "split_ngram_parts", 128);
            self.config.make_ngram_vocab_size_divisible_by = getU32(tc, "make_ngram_vocab_size_divisible_by", 512);
            self.config.indexer_n_heads = getU32(tc, "indexer_n_heads", 0);
            self.config.indexer_kv_heads = getU32(tc, "indexer_kv_heads", 1);
            self.config.indexer_head_dim = getU32(tc, "indexer_head_dim", 128);
            self.config.indexer_budget = getU32(tc, "indexer_budget", 0);
            self.config.indexer_compress_ratio = getU32(tc, "indexer_compress_ratio", 4);
        }

        if (tc.get("rope_parameters")) |rp| {
            if (rp == .object) {
                self.config.rope_freq_base = getF32(rp.object, "rope_theta", 10000000.0);
                const pf = getF32(rp.object, "partial_rotary_factor", 0.25);
                self.config.rope_dim_count = @intFromFloat(@as(f32, @floatFromInt(self.config.key_length)) * pf);
            }
        }
    }

    fn loadShard(self: *SafetensorsDir, path: []const u8) !void {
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

        const shard_idx = self.shards.items.len;
        try self.shards.append(.{ .fd = file.handle, .mapped = mapped });

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, header_json, .{});
        defer parsed.deinit();

        const aa = self.arena.allocator();
        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            // Skip vision encoder tensors completely — text-only inference saves ~1 GB VRAM!
            if (std.mem.indexOf(u8, name, "visual.") != null) continue;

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
            var shape: [4]usize = .{ 1, 1, 1, 1 };
            for (shape_arr.items, 0..) |sv, d| {
                if (d < 4) shape[d] = @intCast(sv.integer);
            }
            const offs = obj.get("data_offsets").?.array;
            const d0: usize = @intCast(offs.items[0].integer);
            const d1: usize = @intCast(offs.items[1].integer);

            const owned_name = try aa.dupe(u8, name);
            try self.tensors.put(owned_name, .{
                .shard_idx = shard_idx,
                .dtype = dtype,
                .n_dims = shape_arr.items.len,
                .shape = shape,
                .data_start = data_base + d0,
                .data_end = data_base + d1,
            });
        }
    }

    pub fn get(self: *const SafetensorsDir, name: []const u8) ?StTensor {
        return self.tensors.get(name);
    }

    pub fn getBytes(self: *const SafetensorsDir, t: StTensor) []const u8 {
        return self.shards.items[t.shard_idx].mapped[t.data_start..t.data_end];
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

    pub fn readAsI64(self: *const SafetensorsDir, allocator: std.mem.Allocator, name: []const u8) ![]i64 {
        const t = self.get(name) orelse {
            std.debug.print("Missing safetensors I64 tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const raw = self.getBytes(t);
        const n = t.nElems();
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

    /// Convert a BF16 or F32 safetensors tensor to an F32 host slice with optional transform!
    pub fn readAsF32(self: *const SafetensorsDir, allocator: std.mem.Allocator, name: []const u8, add_one: bool, neg_exp: bool) ![]f32 {
        const t = self.get(name) orelse {
            std.debug.print("Missing safetensors tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const raw = self.getBytes(t);
        const n = t.nElems();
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

    /// Quantize a BF16 [N, K] matrix (e.g. lm_head) to FP8 E4M3FN Block-128x128 on CPU!
    /// Saves 1.27 GiB VRAM and doubles LM head decode throughput on V100!
    pub fn quantizeBf16ToFp8B128(
        allocator: std.mem.Allocator,
        bf16_raw: []const u8,
        N: usize,
        K: usize,
    ) !struct { fp8: []u8, scales: []f32 } {
        const n_nb = N / 128;
        const n_kb = K / 128;
        const fp8 = try allocator.alloc(u8, N * K);
        errdefer allocator.free(fp8);
        const scales = try allocator.alloc(f32, n_nb * n_kb);
        errdefer allocator.free(scales);

        const Worker = struct {
            bf16_raw: []const u8,
            fp8: []u8,
            scales: []f32,
            K: usize,
            n_kb: usize,
            nb_start: usize,
            nb_end: usize,

            fn run(w: @This()) void {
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
        };

        const n_threads: usize = @min(16, @max(1, n_nb));
        var threads: [16]?std.Thread = [_]?std.Thread{null} ** 16;
        const per = (n_nb + n_threads - 1) / n_threads;
        for (0..n_threads) |t| {
            const s = t * per;
            if (s >= n_nb) break;
            const e = @min(n_nb, s + per);
            const w = Worker{
                .bf16_raw = bf16_raw,
                .fp8 = fp8,
                .scales = scales,
                .K = K,
                .n_kb = n_kb,
                .nb_start = s,
                .nb_end = e,
            };
            threads[t] = std.Thread.spawn(.{}, Worker.run, .{w}) catch blk: {
                w.run();
                break :blk null;
            };
        }
        for (threads) |th| {
            if (th) |h| h.join();
        }
        return .{ .fp8 = fp8, .scales = scales };
    }

    /// Multithreaded symmetric Group-32 INT4 quantizer for ultra-fast speculative MTP draft lm_head (831 GB/s on V100!).
    /// Packs pairs of 4-bit nibbles (q + 8 in [1..15], representing [-7..+7]) with FP16 per-32-element scales.
    pub fn quantizeBf16ToInt4G32(
        allocator: std.mem.Allocator,
        bf16_raw: []const u8,
        N: usize,
        K: usize,
    ) !struct { q4: []u8, scales_f16: []u16 } {
        const n_grp = K / 32;
        const half_k = K / 2;
        const q4 = try allocator.alloc(u8, N * half_k);
        errdefer allocator.free(q4);
        const scales_f16 = try allocator.alloc(u16, N * n_grp);
        errdefer allocator.free(scales_f16);

        const Worker = struct {
            bf16_raw: []const u8,
            q4: []u8,
            scales_f16: []u16,
            K: usize,
            n_grp: usize,
            half_k: usize,
            r_start: usize,
            r_end: usize,

            fn quantNib(v: f32, inv_sc: f32) u8 {
                const s = @round(v * inv_sc);
                const c = @max(@as(f32, -7.0), @min(@as(f32, 7.0), s));
                const qi: i32 = @as(i32, @intFromFloat(c)) + 8;
                return @intCast(qi);
            }

            fn run(w: @This()) void {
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
                            const lo = quantNib(vals[j * 2], inv_sc);
                            const hi = quantNib(vals[j * 2 + 1], inv_sc);
                            w.q4[dst + j] = lo | (hi << 4);
                        }
                    }
                }
            }
        };

        const n_threads: usize = @min(16, @max(1, N / 256));
        var threads: [16]?std.Thread = [_]?std.Thread{null} ** 16;
        const per = (N + n_threads - 1) / n_threads;
        for (0..n_threads) |t| {
            const s = t * per;
            if (s >= N) break;
            const e = @min(N, s + per);
            const w = Worker{
                .bf16_raw = bf16_raw,
                .q4 = q4,
                .scales_f16 = scales_f16,
                .K = K,
                .n_grp = n_grp,
                .half_k = half_k,
                .r_start = s,
                .r_end = e,
            };
            threads[t] = std.Thread.spawn(.{}, Worker.run, .{w}) catch blk: {
                w.run();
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
};
