const std = @import("std");
const gguf = @import("../format/gguf.zig");
const safetensors = @import("../format/safetensors.zig");

pub const ParallelMode = enum { pp, tp };

pub const TpRankSpec = struct { rank: usize, world_size: usize };

pub const SliceKind = enum {
    replicate,
    row_shard,
    col_shard,
    gdn_qkv_head_shard,
    qsa_q_gate_shard,
    vocab_shard,
};

pub const TensorSliceSpec = struct {
    kind: SliceKind,
    rank: usize,
    world_size: usize,
    gdn_hk: usize = 0,
    gdn_hv: usize = 0,
    head_dim: usize = 128,
    n_heads: usize = 0,
};

pub const MatrixSliceInfo = struct { local_rows: usize, local_cols: usize };

pub fn parseParallelMode(s: []const u8) !ParallelMode {
    if (std.mem.eql(u8, s, "tp")) return .tp;
    if (std.mem.eql(u8, s, "pp")) return .pp;
    return error.InvalidParallelMode;
}

pub fn specRep(rs: TpRankSpec) TensorSliceSpec {
    return .{ .kind = .replicate, .rank = rs.rank, .world_size = rs.world_size };
}
pub fn specRow(rs: TpRankSpec) TensorSliceSpec {
    return .{ .kind = .row_shard, .rank = rs.rank, .world_size = rs.world_size };
}
pub fn specCol(rs: TpRankSpec) TensorSliceSpec {
    return .{ .kind = .col_shard, .rank = rs.rank, .world_size = rs.world_size };
}
pub fn specVocab(rs: TpRankSpec) TensorSliceSpec {
    return .{ .kind = .vocab_shard, .rank = rs.rank, .world_size = rs.world_size };
}
pub fn specGdnQkv(rs: TpRankSpec, cfg: gguf.ModelConfig) TensorSliceSpec {
    return .{
        .kind = .gdn_qkv_head_shard,
        .rank = rs.rank,
        .world_size = rs.world_size,
        .gdn_hk = cfg.ssm_group_count,
        .gdn_hv = cfg.ssm_time_step_rank,
        .head_dim = cfg.ssm_state_size,
    };
}
pub fn specQsaQGate(rs: TpRankSpec, cfg: gguf.ModelConfig) TensorSliceSpec {
    return .{
        .kind = .qsa_q_gate_shard,
        .rank = rs.rank,
        .world_size = rs.world_size,
        .n_heads = cfg.head_count,
        .head_dim = cfg.key_length,
    };
}

/// Derive per-rank local ModelConfig for symmetric Tensor Parallelism (`world_size` GPUs).
/// Validates exact head divisibility and FP8 Block-128 scale alignment on sharded dimensions.
pub fn computeTpLocalConfig(cfg: gguf.ModelConfig, world_size: usize) !gguf.ModelConfig {
    if (world_size == 0) return error.InvalidTpWorldSize;
    if (world_size == 1) return cfg;

    if ((cfg.head_count % world_size) != 0) return error.TpHeadNotDivisible;
    if ((cfg.head_count_kv % world_size) != 0) return error.TpKvHeadNotDivisible;
    if ((cfg.vocab_size % world_size) != 0) return error.TpVocabNotDivisible;
    if (((cfg.vocab_size / world_size) % 128) != 0) return error.TpVocabNotBlock128Aligned;

    if (cfg.ssm_time_step_rank > 0) {
        if ((cfg.ssm_group_count % world_size) != 0) return error.TpGdnHkNotDivisible;
        if ((cfg.ssm_time_step_rank % world_size) != 0) return error.TpGdnHvNotDivisible;
        if ((cfg.ssm_inner_size % world_size) != 0) return error.TpGdnInnerNotDivisible;
    }

    if (gguf.isMoe(cfg)) {
        if ((cfg.moe_intermediate_size % world_size) != 0) return error.TpMoeInterNotDivisible;
        if (((cfg.moe_intermediate_size / world_size) % 128) != 0) return error.TpMoeNotBlock128Aligned;
        if (cfg.shared_expert_intermediate_size > 0 and (cfg.shared_expert_intermediate_size % world_size) != 0) {
            return error.TpSharedInterNotDivisible;
        }
    } else if (cfg.feed_forward_length > 0 and (cfg.feed_forward_length % world_size) != 0) {
        return error.TpFfnNotDivisible;
    }

    var local = cfg;
    local.head_count = @intCast(@as(usize, cfg.head_count) / world_size);
    local.head_count_kv = @intCast(@as(usize, cfg.head_count_kv) / world_size);
    local.vocab_size = @intCast(@as(usize, cfg.vocab_size) / world_size);
    if (cfg.ssm_time_step_rank > 0) {
        local.ssm_group_count = @intCast(@as(usize, cfg.ssm_group_count) / world_size);
        local.ssm_time_step_rank = @intCast(@as(usize, cfg.ssm_time_step_rank) / world_size);
        local.ssm_inner_size = @intCast(@as(usize, cfg.ssm_inner_size) / world_size);
    }
    if (gguf.isMoe(cfg)) {
        local.moe_intermediate_size = @intCast(@as(usize, cfg.moe_intermediate_size) / world_size);
        if (cfg.shared_expert_intermediate_size > 0) {
            local.shared_expert_intermediate_size = @intCast(@as(usize, cfg.shared_expert_intermediate_size) / world_size);
        }
    }
    if (cfg.feed_forward_length > 0) {
        local.feed_forward_length = @intCast(@as(usize, cfg.feed_forward_length) / world_size);
    }
    return local;
}

pub fn vocabOffset(cfg: gguf.ModelConfig, spec: TpRankSpec) usize {
    return if (spec.world_size <= 1) 0 else spec.rank * (@as(usize, cfg.vocab_size) / spec.world_size);
}

pub fn computeLocalShape(full_rows: usize, full_cols: usize, spec: TensorSliceSpec) !MatrixSliceInfo {
    if (spec.world_size == 0 or spec.rank >= spec.world_size) return error.InvalidTpRank;
    if (spec.world_size == 1 or spec.kind == .replicate) return .{ .local_rows = full_rows, .local_cols = full_cols };
    return switch (spec.kind) {
        .replicate => .{ .local_rows = full_rows, .local_cols = full_cols },
        .row_shard, .vocab_shard => blk: {
            if ((full_rows % spec.world_size) != 0) return error.TpDimNotDivisible;
            break :blk .{ .local_rows = full_rows / spec.world_size, .local_cols = full_cols };
        },
        .col_shard => blk: {
            if ((full_cols % spec.world_size) != 0) return error.TpDimNotDivisible;
            break :blk .{ .local_rows = full_rows, .local_cols = full_cols / spec.world_size };
        },
        .qsa_q_gate_shard => blk: {
            if (spec.n_heads == 0 or (spec.n_heads % spec.world_size) != 0) return error.TpHeadNotDivisible;
            if (full_rows != spec.n_heads * 2 * spec.head_dim) return error.TpUnexpectedQGateShape;
            break :blk .{ .local_rows = (spec.n_heads / spec.world_size) * 2 * spec.head_dim, .local_cols = full_cols };
        },
        .gdn_qkv_head_shard => blk: {
            if (spec.gdn_hk == 0 or spec.gdn_hv == 0) return error.TpUnexpectedGdnShape;
            if ((spec.gdn_hk % spec.world_size) != 0 or (spec.gdn_hv % spec.world_size) != 0) return error.TpGdnHvNotDivisible;
            if (full_rows != (2 * spec.gdn_hk + spec.gdn_hv) * spec.head_dim) return error.TpUnexpectedGdnShape;
            const l_hk = spec.gdn_hk / spec.world_size;
            const l_hv = spec.gdn_hv / spec.world_size;
            break :blk .{ .local_rows = (2 * l_hk + l_hv) * spec.head_dim, .local_cols = full_cols };
        },
    };
}

/// Pure-functional zero-alloc matrix slicer into a caller-provided buffer (1B FP8, 2B BF16, 4B F32).
pub fn sliceMatrixBytesInto(
    dst: []u8,
    raw: []const u8,
    full_rows: usize,
    full_cols: usize,
    elem_bytes: usize,
    spec: TensorSliceSpec,
) !MatrixSliceInfo {
    const info = try computeLocalShape(full_rows, full_cols, spec);
    if (raw.len != full_rows * full_cols * elem_bytes) return error.TpSourceSizeMismatch;
    const dst_bytes = info.local_rows * info.local_cols * elem_bytes;
    if (dst.len < dst_bytes) return error.TpDestTooSmall;

    const row_bytes = full_cols * elem_bytes;
    switch (spec.kind) {
        .replicate => @memcpy(dst[0..dst_bytes], raw),
        .row_shard, .vocab_shard => {
            const r0 = spec.rank * info.local_rows;
            @memcpy(dst[0..dst_bytes], raw[r0 * row_bytes .. (r0 + info.local_rows) * row_bytes]);
        },
        .qsa_q_gate_shard => {
            // Verified in cuda/attention/kv_write.cu:35: per-head interleaved [Q_h(D), Gate_h(D)].
            const local_heads = spec.n_heads / spec.world_size;
            const r0 = spec.rank * local_heads * (2 * spec.head_dim);
            @memcpy(dst[0..dst_bytes], raw[r0 * row_bytes .. (r0 + info.local_rows) * row_bytes]);
        },
        .col_shard => {
            const local_row_bytes = info.local_cols * elem_bytes;
            const col_off_bytes = spec.rank * local_row_bytes;
            for (0..full_rows) |r| {
                const src_off = r * row_bytes + col_off_bytes;
                @memcpy(dst[r * local_row_bytes .. (r + 1) * local_row_bytes], raw[src_off .. src_off + local_row_bytes]);
            }
        },
        .gdn_qkv_head_shard => {
            // Verified in cuda/deltanet/decode.cu:185,198-200 (gdn_head_grouped = 1):
            // 3 segments: Q[H_k*D], K[H_k*D], V[H_v*D]; rank r owns hk, hv blocks in each segment.
            const q_rows = spec.gdn_hk * spec.head_dim;
            const lq = q_rows / spec.world_size;
            const lv = (spec.gdn_hv * spec.head_dim) / spec.world_size;
            const q_b = lq * row_bytes;
            const v_b = lv * row_bytes;
            const q_src = (spec.rank * lq) * row_bytes;
            const k_src = (q_rows + spec.rank * lq) * row_bytes;
            const v_src = (2 * q_rows + spec.rank * lv) * row_bytes;
            @memcpy(dst[0..q_b], raw[q_src .. q_src + q_b]);
            @memcpy(dst[q_b .. 2 * q_b], raw[k_src .. k_src + q_b]);
            @memcpy(dst[2 * q_b .. 2 * q_b + v_b], raw[v_src .. v_src + v_b]);
        },
    }
    return info;
}

pub fn sliceMatrixBytes(
    alloc: std.mem.Allocator,
    raw: []const u8,
    full_rows: usize,
    full_cols: usize,
    elem_bytes: usize,
    spec: TensorSliceSpec,
) ![]u8 {
    const info = try computeLocalShape(full_rows, full_cols, spec);
    const out = try alloc.alloc(u8, info.local_rows * info.local_cols * elem_bytes);
    errdefer alloc.free(out);
    _ = try sliceMatrixBytesInto(out, raw, full_rows, full_cols, elem_bytes, spec);
    return out;
}

/// Slice FP8 Block-128 `weight_scale_inv` `[full_rows/128, full_cols/128]` into caller buffer.
pub fn sliceFp8ScalesInto(
    dst: []f32,
    scales: []const f32,
    full_rows: usize,
    full_cols: usize,
    spec: TensorSliceSpec,
) !MatrixSliceInfo {
    if ((full_rows % 128) != 0 or (full_cols % 128) != 0) return error.TpScaleNotBlock128Aligned;
    const s_rows = full_rows / 128;
    const s_cols = full_cols / 128;
    if (scales.len != s_rows * s_cols) return error.TpScaleSizeMismatch;

    const m_info = try computeLocalShape(full_rows, full_cols, spec);
    if ((m_info.local_rows % 128) != 0 or (m_info.local_cols % 128) != 0) return error.TpScaleNotBlock128Aligned;

    var s_spec = spec;
    if (spec.kind == .gdn_qkv_head_shard) {
        const q_rows = spec.gdn_hk * spec.head_dim;
        const v_rows = spec.gdn_hv * spec.head_dim;
        if (((q_rows / spec.world_size) % 128) != 0 or ((v_rows / spec.world_size) % 128) != 0) {
            return error.TpScaleNotBlock128Aligned;
        }
        s_spec.gdn_hk = q_rows / 128;
        s_spec.gdn_hv = v_rows / 128;
        s_spec.head_dim = 1;
    } else if (spec.kind == .qsa_q_gate_shard) {
        s_spec.kind = .row_shard;
    }
    return sliceMatrixBytesInto(std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(scales), s_rows, s_cols, @sizeOf(f32), s_spec);
}

pub fn sliceFp8Scales(
    alloc: std.mem.Allocator,
    scales: []const f32,
    full_rows: usize,
    full_cols: usize,
    spec: TensorSliceSpec,
) ![]f32 {
    const m_info = try computeLocalShape(full_rows, full_cols, spec);
    if ((m_info.local_rows % 128) != 0 or (m_info.local_cols % 128) != 0) return error.TpScaleNotBlock128Aligned;
    const out = try alloc.alloc(f32, (m_info.local_rows / 128) * (m_info.local_cols / 128));
    errdefer alloc.free(out);
    _ = try sliceFp8ScalesInto(out, scales, full_rows, full_cols, spec);
    return out;
}

/// Slice 1D vectors (`A_log`, `dt_bias`) or GDN `conv1d.weight` (`[conv_dim, d_conv]`).
pub fn sliceF32Vec(alloc: std.mem.Allocator, vec: []const f32, spec: TensorSliceSpec) ![]f32 {
    const rows = if (spec.kind == .gdn_qkv_head_shard) (2 * spec.gdn_hk + spec.gdn_hv) * spec.head_dim else vec.len;
    if (rows == 0 or (vec.len % rows) != 0) return error.TpUnexpectedGdnShape;
    const cols = vec.len / rows;
    const info = try computeLocalShape(rows, cols, spec);
    const out = try alloc.alloc(f32, info.local_rows * info.local_cols);
    errdefer alloc.free(out);
    _ = try sliceMatrixBytesInto(std.mem.sliceAsBytes(out), std.mem.sliceAsBytes(vec), rows, cols, @sizeOf(f32), spec);
    return out;
}

/// Classify a HuggingFace Safetensors tensor name into its TP SliceKind (or null if unused on GPU).
pub fn classifyTensorSlice(name: []const u8) ?SliceKind {
    if (std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "visual.")) return null;
    if (std.mem.indexOf(u8, name, ".ngram_embedding.") != null or std.mem.indexOf(u8, name, ".ple_embedding.") != null) return null;
    if (std.mem.eql(u8, name, "lm_head.weight") or std.mem.eql(u8, name, "model.language_model.embed_tokens.weight")) return .vocab_shard;
    if (std.mem.indexOf(u8, name, ".linear_attn.in_proj_qkv.") != null or std.mem.endsWith(u8, name, ".linear_attn.conv1d.weight")) return .gdn_qkv_head_shard;
    if (std.mem.indexOf(u8, name, ".linear_attn.in_proj_z.") != null or
        std.mem.indexOf(u8, name, ".linear_attn.in_proj_a.") != null or
        std.mem.indexOf(u8, name, ".linear_attn.in_proj_b.") != null or
        std.mem.endsWith(u8, name, ".linear_attn.A_log") or
        std.mem.endsWith(u8, name, ".linear_attn.dt_bias")) return .row_shard;
    if (std.mem.indexOf(u8, name, ".linear_attn.out_proj.") != null) return .col_shard;
    if (std.mem.indexOf(u8, name, ".self_attn.q_proj.") != null) return .qsa_q_gate_shard;
    if (std.mem.indexOf(u8, name, ".self_attn.k_proj.") != null or std.mem.indexOf(u8, name, ".self_attn.v_proj.") != null) return .row_shard;
    if (std.mem.indexOf(u8, name, ".self_attn.o_proj.") != null) return .col_shard;
    if (std.mem.indexOf(u8, name, ".gate_proj.") != null or std.mem.indexOf(u8, name, ".up_proj.") != null) return .row_shard;
    if (std.mem.indexOf(u8, name, ".down_proj.") != null) return .col_shard;
    return .replicate;
}

fn isF32ExpandedTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "weight_scale_inv") or
        std.mem.endsWith(u8, name, "layernorm.weight") or std.mem.endsWith(u8, name, "norm.weight") or
        std.mem.endsWith(u8, name, "norm_key.weight") or std.mem.endsWith(u8, name, "norm_query.weight") or
        std.mem.endsWith(u8, name, "norm_conv.weight") or std.mem.endsWith(u8, name, "A_log") or
        std.mem.endsWith(u8, name, "dt_bias") or std.mem.endsWith(u8, name, "conv1d.weight") or
        std.mem.startsWith(u8, name, "mtp.pre_fc_norm");
}

/// Compute exact per-rank GPU weight slab bytes for symmetric TP=`world_size`.
pub fn computeTpSlabBytes(
    st: *const safetensors.SafetensorsDir,
    world_size: usize,
    has_mtp: bool,
    upload_embed_shard: bool,
    upload_mtp_q4_head: bool,
    fp8_lm_head: bool,
) !usize {
    const local_cfg = try computeTpLocalConfig(st.config, world_size);
    const local_vocab: usize = local_cfg.vocab_size;
    const n_embd: usize = local_cfg.embedding_length;

    var bytes: usize = 64 * 1024 * 1024;
    if (upload_mtp_q4_head) bytes += local_vocab * (n_embd / 2) + local_vocab * (n_embd / 32) * 2 + 1024;
    const use_fp8_lm = fp8_lm_head and (local_vocab % 128) == 0 and (n_embd % 128) == 0;
    if (safetensors.isTiedLmHead(st) and !(upload_embed_shard and !use_fp8_lm)) {
        bytes += if (use_fp8_lm)
            (local_vocab * n_embd + (local_vocab / 128) * (n_embd / 128) * 4 + 512)
        else
            (local_vocab * n_embd * 2 + 256);
    }

    var tit = st.tensors.iterator();
    while (tit.next()) |ent| {
        const name = ent.key_ptr.*;
        const t = ent.value_ptr.*;
        if (!has_mtp and std.mem.startsWith(u8, name, "mtp.")) continue;
        const kind = classifyTensorSlice(name) orelse continue;

        if (std.mem.eql(u8, name, "model.language_model.embed_tokens.weight")) {
            if (upload_embed_shard) bytes += local_vocab * n_embd * 2 + 256;
            continue;
        }
        if (std.mem.eql(u8, name, "lm_head.weight")) {
            bytes += if (use_fp8_lm and t.dtype == .bf16)
                (local_vocab * n_embd + (local_vocab / 128) * (n_embd / 128) * 4 + 512)
            else
                (safetensors.nBytes(t) / world_size + 256);
            continue;
        }
        const div: usize = if (kind == .replicate) 1 else world_size;
        const raw_b: usize = if (t.dtype == .bf16 and isF32ExpandedTensor(name))
            safetensors.nElems(t) * @sizeOf(f32)
        else
            safetensors.nBytes(t);
        bytes += (raw_b + div - 1) / div + 256;
    }
    return std.mem.alignForward(usize, bytes, 4096);
}
