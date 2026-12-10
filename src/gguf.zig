const std = @import("std");

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    _,

    pub fn blockSize(self: GgmlType) usize {
        return switch (self) {
            .f32, .f16, .bf16, .i8, .i16, .i32, .i64, .f64 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .iq4_nl => 32,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq1_s, .iq3_s, .iq2_s, .iq4_xs, .iq1_m => 256,
            _ => 1,
        };
    }

    pub fn typeSize(self: GgmlType) usize {
        return switch (self) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .q4_0 => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q8_1 => 36,
            .q2_k => 84,
            .q3_k => 110,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .q8_k => 292,
            .iq4_nl => 18,
            .iq3_s => 110,
            .iq4_xs => 136,
            .i8 => 1,
            .i16 => 2,
            .i32 => 4,
            .i64, .f64 => 8,
            else => 0,
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    offset: u64, // relative to tensor data base
    n_bytes: usize,

    pub fn nElements(self: TensorInfo) u64 {
        var n: u64 = 1;
        for (0..self.n_dims) |i| {
            n *= self.dims[i];
        }
        return n;
    }
};

pub const ModelConfig = struct {
    arch: []const u8 = "qwen35",
    name: []const u8 = "Qwen3.8-27B",
    block_count: u32 = 64,       // trunk layers (total - nextn)
    total_block_count: u32 = 65, // including MTP layers
    nextn_predict_layers: u32 = 1,
    context_length: u32 = 262144,
    embedding_length: u32 = 5120,
    feed_forward_length: u32 = 17408,
    head_count: u32 = 24,
    head_count_kv: u32 = 4,
    key_length: u32 = 256,
    value_length: u32 = 256,
    rms_eps: f32 = 1e-6,
    rope_freq_base: f32 = 10000000.0,
    rope_dim_count: u32 = 64,
    full_attention_interval: u32 = 4,
    // Gated DeltaNet SSM params
    ssm_conv_kernel: u32 = 4,
    ssm_state_size: u32 = 128,
    ssm_group_count: u32 = 16,
    ssm_time_step_rank: u32 = 48,
    ssm_inner_size: u32 = 6144,
    // Tokenizer
    vocab_size: u32 = 248320,
    bos_token_id: i32 = 248044,
    eos_token_id: i32 = 248046,
    pad_token_id: i32 = 248055,
    // Qwen4 MoE / Hyper-Connection / PLE / QSA fields
    is_qwen4: bool = false,
    hc_count: u32 = 1,
    hc_lowrank: u32 = 0,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_expert_intermediate_size: u32 = 0,
    gdn_gate_sigmoid: bool = false,
    ple_layer_id: i32 = -1, // 0-indexed layer id (e.g. 1 when ple_layer_ids=[2])
    ple_embed_dim: u32 = 0,
    ple_conv_kernel_size: u32 = 4,
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    ngram_eos_token_id: i32 = 248044,
    split_ngram_parts: u32 = 128,
    make_ngram_vocab_size_divisible_by: u32 = 512,
    indexer_n_heads: u32 = 0,
    indexer_kv_heads: u32 = 0,
    indexer_head_dim: u32 = 0,
    indexer_budget: u32 = 0,
    indexer_compress_ratio: u32 = 4,
    has_layer_types: bool = false,
    layer_types_mask: u64 = 0, // bit il = 1 => linear_attention (recurrent), 0 => full_attention

    pub fn isRecurrent(self: ModelConfig, il: u32) bool {
        if (il >= self.block_count) return false; // MTP layers are full attention
        if (self.has_layer_types and il < 64) {
            return ((self.layer_types_mask >> @intCast(il)) & 1) != 0;
        }
        return ((il + 1) % self.full_attention_interval) != 0;
    }

    pub fn isMoe(self: ModelConfig) bool {
        return self.num_experts > 0;
    }

    pub fn hasQsa(self: ModelConfig) bool {
        return self.indexer_n_heads > 0 and self.indexer_budget > 0;
    }

    pub fn hcDim(self: ModelConfig) usize {
        return @as(usize, self.hc_count) * self.embedding_length;
    }

    pub fn numAttnLayers(self: ModelConfig) u32 {
        var c: u32 = 0;
        for (0..self.block_count) |il| {
            if (!self.isRecurrent(@intCast(il))) c += 1;
        }
        return c;
    }

    pub fn numRecrLayers(self: ModelConfig) u32 {
        return self.block_count - self.numAttnLayers();
    }
};

pub const GgufFile = struct {
    allocator: std.mem.Allocator,
    fd: std.posix.fd_t,
    mapped: []align(std.heap.page_size_min) const u8,
    data_offset: usize,
    alignment: usize,
    config: ModelConfig,
    tensors: std.StringHashMap(TensorInfo),
    // Tokenizer arrays (slices directly into mmap!)
    vocab_tokens: [][]const u8,
    vocab_token_types: []i32,
    vocab_merges: [][]const u8,
    chat_template: []const u8,

    const Reader = struct {
        buf: []const u8,
        pos: usize = 0,

        fn readInt(self: *Reader, comptime T: type) !T {
            const sz = @sizeOf(T);
            if (self.pos + sz > self.buf.len) return error.UnexpectedEof;
            const val = std.mem.readInt(T, self.buf[self.pos..][0..sz], .little);
            self.pos += sz;
            return val;
        }

        fn readF32(self: *Reader) !f32 {
            return @bitCast(try self.readInt(u32));
        }

        fn readF64(self: *Reader) !f64 {
            return @bitCast(try self.readInt(u64));
        }

        fn readStr(self: *Reader) ![]const u8 {
            const len: usize = @intCast(try self.readInt(u64));
            if (self.pos + len > self.buf.len) return error.UnexpectedEof;
            const s = self.buf[self.pos .. self.pos + len];
            self.pos += len;
            return s;
        }

        fn skipValue(self: *Reader, vtype: u32) !void {
            switch (vtype) {
                0, 1, 7 => self.pos += 1,
                2, 3 => self.pos += 2,
                4, 5, 6 => self.pos += 4,
                10, 11, 12 => self.pos += 8,
                8 => _ = try self.readStr(),
                9 => {
                    const elem_type = try self.readInt(u32);
                    const count: usize = @intCast(try self.readInt(u64));
                    const fixed: usize = switch (elem_type) {
                        0, 1, 7 => 1,
                        2, 3 => 2,
                        4, 5, 6 => 4,
                        10, 11, 12 => 8,
                        else => 0,
                    };
                    if (fixed > 0) {
                        self.pos += fixed * count;
                    } else {
                        for (0..count) |_| {
                            try self.skipValue(elem_type);
                        }
                    }
                },
                else => return error.InvalidGgufValueType,
            }
            if (self.pos > self.buf.len) return error.UnexpectedEof;
        }

        fn readU32Any(self: *Reader, vtype: u32) !u32 {
            return switch (vtype) {
                0 => @intCast(try self.readInt(u8)),
                2 => @intCast(try self.readInt(u16)),
                4 => try self.readInt(u32),
                5 => @intCast(try self.readInt(i32)),
                10 => @intCast(try self.readInt(u64)),
                else => return error.UnexpectedValueType,
            };
        }
    };

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !GgufFile {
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

        var r = Reader{ .buf = mapped };
        if (mapped.len < 24 or !std.mem.eql(u8, mapped[0..4], "GGUF")) {
            return error.InvalidGgufMagic;
        }
        r.pos = 4;
        const version = try r.readInt(u32);
        if (version < 2 or version > 3) return error.UnsupportedGgufVersion;

        const n_tensors: usize = @intCast(try r.readInt(u64));
        const n_kv: usize = @intCast(try r.readInt(u64));

        var cfg = ModelConfig{};
        var alignment: usize = 32;
        var vocab_tokens: [][]const u8 = &.{};
        var vocab_token_types: []i32 = &.{};
        var vocab_merges: [][]const u8 = &.{};
        var chat_template: []const u8 = "";

        errdefer {
            if (vocab_tokens.len > 0) allocator.free(vocab_tokens);
            if (vocab_token_types.len > 0) allocator.free(vocab_token_types);
            if (vocab_merges.len > 0) allocator.free(vocab_merges);
        }

        for (0..n_kv) |_| {
            const key = try r.readStr();
            const vtype = try r.readInt(u32);

            if (std.mem.eql(u8, key, "general.alignment")) {
                alignment = @intCast(try r.readU32Any(vtype));
            } else if (std.mem.eql(u8, key, "general.architecture")) {
                cfg.arch = try r.readStr();
            } else if (std.mem.eql(u8, key, "general.name")) {
                cfg.name = try r.readStr();
            } else if (std.mem.endsWith(u8, key, ".block_count")) {
                cfg.total_block_count = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".nextn_predict_layers")) {
                cfg.nextn_predict_layers = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".context_length")) {
                cfg.context_length = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".embedding_length")) {
                cfg.embedding_length = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".feed_forward_length")) {
                cfg.feed_forward_length = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".attention.head_count")) {
                cfg.head_count = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".attention.head_count_kv")) {
                cfg.head_count_kv = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".attention.key_length")) {
                cfg.key_length = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".attention.value_length")) {
                cfg.value_length = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".attention.layer_norm_rms_epsilon")) {
                cfg.rms_eps = try r.readF32();
            } else if (std.mem.endsWith(u8, key, ".rope.freq_base")) {
                cfg.rope_freq_base = try r.readF32();
            } else if (std.mem.endsWith(u8, key, ".rope.dimension_count")) {
                cfg.rope_dim_count = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".full_attention_interval")) {
                cfg.full_attention_interval = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".ssm.conv_kernel")) {
                cfg.ssm_conv_kernel = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".ssm.state_size")) {
                cfg.ssm_state_size = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".ssm.group_count")) {
                cfg.ssm_group_count = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".ssm.time_step_rank")) {
                cfg.ssm_time_step_rank = try r.readU32Any(vtype);
            } else if (std.mem.endsWith(u8, key, ".ssm.inner_size")) {
                cfg.ssm_inner_size = try r.readU32Any(vtype);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.bos_token_id")) {
                cfg.bos_token_id = @intCast(try r.readU32Any(vtype));
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) {
                cfg.eos_token_id = @intCast(try r.readU32Any(vtype));
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.padding_token_id")) {
                cfg.pad_token_id = @intCast(try r.readU32Any(vtype));
            } else if (std.mem.eql(u8, key, "tokenizer.chat_template")) {
                chat_template = try r.readStr();
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
                const et = try r.readInt(u32);
                const cnt: usize = @intCast(try r.readInt(u64));
                if (et != 8) return error.UnexpectedValueType;
                vocab_tokens = try allocator.alloc([]const u8, cnt);
                for (0..cnt) |i| {
                    vocab_tokens[i] = try r.readStr();
                }
                cfg.vocab_size = @intCast(cnt);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.token_type") and vtype == 9) {
                const et = try r.readInt(u32);
                const cnt: usize = @intCast(try r.readInt(u64));
                if (et != 5) return error.UnexpectedValueType;
                vocab_token_types = try allocator.alloc(i32, cnt);
                for (0..cnt) |i| {
                    vocab_token_types[i] = try r.readInt(i32);
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.merges") and vtype == 9) {
                const et = try r.readInt(u32);
                const cnt: usize = @intCast(try r.readInt(u64));
                if (et != 8) return error.UnexpectedValueType;
                vocab_merges = try allocator.alloc([]const u8, cnt);
                for (0..cnt) |i| {
                    vocab_merges[i] = try r.readStr();
                }
            } else {
                try r.skipValue(vtype);
            }
        }

        cfg.block_count = cfg.total_block_count - cfg.nextn_predict_layers;

        var tensors = std.StringHashMap(TensorInfo).init(allocator);
        errdefer tensors.deinit();
        try tensors.ensureTotalCapacity(@intCast(n_tensors));

        for (0..n_tensors) |_| {
            const name = try r.readStr();
            const n_dims = try r.readInt(u32);
            var dims: [4]u64 = .{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                const dv = try r.readInt(u64);
                if (d < 4) dims[d] = dv;
            }
            const ttype: GgmlType = @enumFromInt(try r.readInt(u32));
            const offset = try r.readInt(u64);

            var n_elems: u64 = 1;
            for (0..n_dims) |d| n_elems *= dims[d];
            const bs = ttype.blockSize();
            const ts = ttype.typeSize();
            const n_bytes: usize = @intCast((n_elems / bs) * ts);

            try tensors.put(name, .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = ttype,
                .offset = offset,
                .n_bytes = n_bytes,
            });
        }

        const data_offset = std.mem.alignForward(usize, r.pos, alignment);

        return GgufFile{
            .allocator = allocator,
            .fd = file.handle,
            .mapped = mapped,
            .data_offset = data_offset,
            .alignment = alignment,
            .config = cfg,
            .tensors = tensors,
            .vocab_tokens = vocab_tokens,
            .vocab_token_types = vocab_token_types,
            .vocab_merges = vocab_merges,
            .chat_template = chat_template,
        };
    }

    pub fn close(self: *GgufFile) void {
        self.tensors.deinit();
        if (self.vocab_tokens.len > 0) self.allocator.free(self.vocab_tokens);
        if (self.vocab_token_types.len > 0) self.allocator.free(self.vocab_token_types);
        if (self.vocab_merges.len > 0) self.allocator.free(self.vocab_merges);
        std.posix.munmap(self.mapped);
        std.posix.close(self.fd);
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn getTensorBytes(self: *const GgufFile, info: TensorInfo) []const u8 {
        const start = self.data_offset + @as(usize, @intCast(info.offset));
        return self.mapped[start .. start + info.n_bytes];
    }
};
