const std = @import("std");
const cuda = @import("../ffi/cuda.zig");
const gguf = @import("../format/gguf.zig");

/// Contiguous GPU-resident multi-slot recurrent state slab for a stage's GDN + PLE + QSA rings + MTP h_nextn.
/// Each slot `s` in `0..n_slots-1` occupies `[s * slot_stride .. s * slot_stride + total_bytes)` so
/// GPU <-> Pinned Host RAM eviction is a single async PCIe DMA transfer and batched kernels index by stride.
pub const RecurrentSlot = struct {
    device_id: i32,
    dev_base: [*]u8,
    n_slots: usize,
    slot_stride: usize,
    total_bytes: usize,
    n_recr_layers: usize,
    ssm_layer_bytes: usize,
    conv_layer_bytes: usize,
    ple_conv_bytes: usize,
    ple_channels: usize,
    ple_state_len: usize,
    n_qsa_layers: usize,
    qsa_ring_layer_bytes: usize,
    h_nextn_bytes: usize,

    conv_offset: usize,
    ple_conv_offset: usize,
    qsa_ring_offset: usize,
    h_nextn_offset: usize,

    pend_base: ?[*]u8,
    pend_bytes: usize,
    conv_bak_base: ?[*]u8,
    conv_bak_bytes: usize,
    ple_conv_bak: ?[*]f32,
    ple_conv_save: ?[*]f32,
    qsa_ring_bak: ?[*]f32,
    qsa_k_raw_save: ?[*]f32,
    pk_layer_floats: usize,
    pv_layer_floats: usize,
    pg_layer_floats: usize,
    pb_layer_floats: usize,
    max_pend: usize,
};

pub fn init(cfg: gguf.ModelConfig, max_pend: usize) !RecurrentSlot {
    return initStage(
        cfg,
        0,
        gguf.numRecrLayers(cfg),
        cfg.ple_layer_id >= 0,
        if (gguf.hasQsa(cfg)) gguf.numAttnLayers(cfg) + 1 else 0,
        gguf.hcDim(cfg),
        max_pend,
    );
}

pub fn initStage(
    cfg: gguf.ModelConfig,
    device_id: i32,
    n_recr_layers: usize,
    has_ple: bool,
    n_qsa_layers: usize,
    h_nextn_dim: usize,
    max_pend: usize,
) !RecurrentSlot {
    return initStageSlots(cfg, device_id, 1, n_recr_layers, has_ple, n_qsa_layers, h_nextn_dim, max_pend);
}

pub fn initStageSlots(
    cfg: gguf.ModelConfig,
    device_id: i32,
    n_slots: usize,
    n_recr_layers: usize,
    has_ple: bool,
    n_qsa_layers: usize,
    h_nextn_dim: usize,
    max_pend: usize,
) !RecurrentSlot {
    const eff_slots = @max(n_slots, 1);
    const d_state = cfg.ssm_state_size;
    const h_v = cfg.ssm_time_step_rank;
    const h_k = cfg.ssm_group_count;
    const conv_dim = 2 * h_k * d_state + h_v * d_state;

    const ssm_layer_bytes = @as(usize, h_v) * d_state * d_state * @sizeOf(f32);
    const conv_layer_bytes = @as(usize, cfg.ssm_conv_kernel - 1) * conv_dim * @sizeOf(f32);
    const ple_channels: usize = if (has_ple) gguf.hcDim(cfg) else 0;
    const ple_state_len: usize = if (has_ple) @as(usize, cfg.ple_conv_kernel_size - 1) * cfg.ngram_size else 0;
    const ple_conv_bytes: usize = ple_channels * ple_state_len * @sizeOf(f32);
    const qsa_ring_layer_bytes: usize = if (n_qsa_layers > 0) @as(usize, cfg.indexer_compress_ratio) * cfg.indexer_head_dim * @sizeOf(f32) else 0;
    const h_nextn_bytes = h_nextn_dim * @sizeOf(f32);

    const ssm_total = n_recr_layers * ssm_layer_bytes;
    const conv_total = n_recr_layers * conv_layer_bytes;
    const qsa_ring_total = n_qsa_layers * qsa_ring_layer_bytes;

    const conv_offset = ssm_total;
    const ple_conv_offset = conv_offset + conv_total;
    const qsa_ring_offset = ple_conv_offset + ple_conv_bytes;
    const h_nextn_offset = qsa_ring_offset + qsa_ring_total;
    const total_bytes = @max(h_nextn_offset + h_nextn_bytes, 256);
    const slot_stride = std.mem.alignForward(usize, total_bytes, 256);

    const dev_raw = try cuda.mallocOn(device_id, eff_slots * slot_stride);
    errdefer cuda.freeOn(device_id, dev_raw);

    const pk_lf = max_pend * @as(usize, h_k) * d_state;
    const pv_lf = max_pend * @as(usize, h_v) * d_state;
    const pg_lf = max_pend * @as(usize, h_v);
    const pb_lf = max_pend * @as(usize, h_v);
    const pend_layer_bytes = (pk_lf + pv_lf + pg_lf + pb_lf) * @sizeOf(f32);
    const pend_bytes = n_recr_layers * pend_layer_bytes;
    const pend_base: ?[*]u8 = if (pend_bytes > 0) @ptrCast(try cuda.mallocOn(device_id, pend_bytes * 2)) else null;
    errdefer if (pend_base) |p| cuda.freeOn(device_id, @ptrCast(p));

    const conv_bak_base: ?[*]u8 = if (conv_total > 0) @ptrCast(try cuda.mallocOn(device_id, conv_total)) else null;
    errdefer if (conv_bak_base) |p| cuda.freeOn(device_id, @ptrCast(p));

    const ple_conv_bak: ?[*]f32 = if (ple_conv_bytes > 0) @ptrCast(@alignCast(try cuda.mallocOn(device_id, ple_conv_bytes))) else null;
    errdefer if (ple_conv_bak) |p| cuda.freeOn(device_id, @ptrCast(p));

    const ple_conv_save: ?[*]f32 = if (has_ple) @ptrCast(@alignCast(try cuda.mallocOn(device_id, max_pend * ple_channels * @sizeOf(f32)))) else null;
    errdefer if (ple_conv_save) |p| cuda.freeOn(device_id, @ptrCast(p));

    const qsa_ring_bak: ?[*]f32 = if (qsa_ring_total > 0) @ptrCast(@alignCast(try cuda.mallocOn(device_id, qsa_ring_total))) else null;
    errdefer if (qsa_ring_bak) |p| cuda.freeOn(device_id, @ptrCast(p));

    const qsa_k_raw_save: ?[*]f32 = if (n_qsa_layers > 0)
        @ptrCast(@alignCast(try cuda.mallocOn(device_id, n_qsa_layers * max_pend * cfg.indexer_head_dim * @sizeOf(f32))))
    else
        null;
    errdefer if (qsa_k_raw_save) |p| cuda.freeOn(device_id, @ptrCast(p));

    return RecurrentSlot{
        .device_id = device_id,
        .dev_base = @ptrCast(dev_raw),
        .n_slots = eff_slots,
        .slot_stride = slot_stride,
        .total_bytes = total_bytes,
        .n_recr_layers = n_recr_layers,
        .ssm_layer_bytes = ssm_layer_bytes,
        .conv_layer_bytes = conv_layer_bytes,
        .ple_conv_bytes = ple_conv_bytes,
        .ple_channels = ple_channels,
        .ple_state_len = ple_state_len,
        .n_qsa_layers = n_qsa_layers,
        .qsa_ring_layer_bytes = qsa_ring_layer_bytes,
        .h_nextn_bytes = h_nextn_bytes,
        .conv_offset = conv_offset,
        .ple_conv_offset = ple_conv_offset,
        .qsa_ring_offset = qsa_ring_offset,
        .h_nextn_offset = h_nextn_offset,
        .pend_base = pend_base,
        .pend_bytes = pend_bytes,
        .conv_bak_base = conv_bak_base,
        .conv_bak_bytes = conv_total,
        .ple_conv_bak = ple_conv_bak,
        .ple_conv_save = ple_conv_save,
        .qsa_ring_bak = qsa_ring_bak,
        .qsa_k_raw_save = qsa_k_raw_save,
        .pk_layer_floats = pk_lf,
        .pv_layer_floats = pv_lf,
        .pg_layer_floats = pg_lf,
        .pb_layer_floats = pb_lf,
        .max_pend = max_pend,
    };
}

pub fn deinit(rs: *RecurrentSlot) void {
    if (rs.qsa_k_raw_save) |p| cuda.freeOn(rs.device_id, @ptrCast(p));
    if (rs.qsa_ring_bak) |p| cuda.freeOn(rs.device_id, @ptrCast(p));
    if (rs.ple_conv_save) |p| cuda.freeOn(rs.device_id, @ptrCast(p));
    if (rs.ple_conv_bak) |p| cuda.freeOn(rs.device_id, @ptrCast(p));
    if (rs.conv_bak_base) |p| cuda.freeOn(rs.device_id, @ptrCast(p));
    if (rs.pend_base) |p| cuda.freeOn(rs.device_id, @ptrCast(p));
    cuda.freeOn(rs.device_id, @ptrCast(rs.dev_base));
}

pub fn slotBase(rs: *const RecurrentSlot, slot_idx: usize) [*]u8 {
    return rs.dev_base + slot_idx * rs.slot_stride;
}

pub fn resetZero(rs: *RecurrentSlot, ctx: *cuda.CudaCtx) !void {
    try resetSlotZero(rs, 0, ctx);
}

pub fn resetSlotZero(rs: *RecurrentSlot, slot_idx: usize, ctx: *cuda.CudaCtx) !void {
    try cuda.memset(ctx, @ptrCast(slotBase(rs, slot_idx)), 0, rs.total_bytes);
}

pub fn ssmPtr(rs: *const RecurrentSlot, recr_idx: usize) [*]f32 {
    return ssmPtrSlot(rs, 0, recr_idx);
}

pub fn ssmPtrSlot(rs: *const RecurrentSlot, slot_idx: usize, recr_idx: usize) [*]f32 {
    return @ptrCast(@alignCast(slotBase(rs, slot_idx) + recr_idx * rs.ssm_layer_bytes));
}

pub fn convPtr(rs: *const RecurrentSlot, recr_idx: usize) [*]f32 {
    return convPtrSlot(rs, 0, recr_idx);
}

pub fn convPtrSlot(rs: *const RecurrentSlot, slot_idx: usize, recr_idx: usize) [*]f32 {
    return @ptrCast(@alignCast(slotBase(rs, slot_idx) + rs.conv_offset + recr_idx * rs.conv_layer_bytes));
}

pub fn convBakPtr(rs: *const RecurrentSlot, recr_idx: usize) [*]f32 {
    return @ptrCast(@alignCast(rs.conv_bak_base.? + recr_idx * rs.conv_layer_bytes));
}

pub fn pleConvPtr(rs: *const RecurrentSlot) [*]f32 {
    return pleConvPtrSlot(rs, 0);
}

pub fn pleConvPtrSlot(rs: *const RecurrentSlot, slot_idx: usize) [*]f32 {
    return @ptrCast(@alignCast(slotBase(rs, slot_idx) + rs.ple_conv_offset));
}

pub fn qsaRingPtr(rs: *const RecurrentSlot, qsa_idx: usize) [*]f32 {
    return qsaRingPtrSlot(rs, 0, qsa_idx);
}

pub fn qsaRingPtrSlot(rs: *const RecurrentSlot, slot_idx: usize, qsa_idx: usize) [*]f32 {
    return @ptrCast(@alignCast(slotBase(rs, slot_idx) + rs.qsa_ring_offset + qsa_idx * rs.qsa_ring_layer_bytes));
}

pub fn qsaRingBakPtr(rs: *const RecurrentSlot, qsa_idx: usize) [*]f32 {
    return rs.qsa_ring_bak.? + qsa_idx * (rs.qsa_ring_layer_bytes / @sizeOf(f32));
}

pub fn qsaKRawSavePtr(rs: *const RecurrentSlot, qsa_idx: usize, idx_head_dim: usize) [*]f32 {
    return rs.qsa_k_raw_save.? + qsa_idx * rs.max_pend * idx_head_dim;
}

pub fn hNextnPtr(rs: *const RecurrentSlot) [*]f32 {
    return hNextnPtrSlot(rs, 0);
}

pub fn hNextnPtrSlot(rs: *const RecurrentSlot, slot_idx: usize) [*]f32 {
    return @ptrCast(@alignCast(slotBase(rs, slot_idx) + rs.h_nextn_offset));
}

pub fn replayArgs(rs: *const RecurrentSlot, recr_idx: usize, n_replay: i32, save_pending: i32) cuda.GdnReplay {
    return replayArgsPingPong(rs, recr_idx, n_replay, save_pending, 0);
}

pub fn replayArgsPingPong(rs: *const RecurrentSlot, recr_idx: usize, n_replay: i32, save_pending: i32, read_phase: usize) cuda.GdnReplay {
    const layer_floats = rs.pk_layer_floats + rs.pv_layer_floats + rs.pg_layer_floats + rs.pb_layer_floats;
    const rp = read_phase & 1;
    const wp = 1 - rp;
    const r_base: [*]const f32 = @ptrCast(@alignCast(rs.pend_base.? + rp * rs.pend_bytes + recr_idx * layer_floats * @sizeOf(f32)));
    const w_base: [*]f32 = @ptrCast(@alignCast(rs.pend_base.? + wp * rs.pend_bytes + recr_idx * layer_floats * @sizeOf(f32)));
    return .{
        .pk = w_base,
        .pv = w_base + rs.pk_layer_floats,
        .pg = w_base + rs.pk_layer_floats + rs.pv_layer_floats,
        .pb = w_base + rs.pk_layer_floats + rs.pv_layer_floats + rs.pg_layer_floats,
        .r_pk = r_base,
        .r_pv = r_base + rs.pk_layer_floats,
        .r_pg = r_base + rs.pk_layer_floats + rs.pv_layer_floats,
        .r_pb = r_base + rs.pk_layer_floats + rs.pv_layer_floats + rs.pg_layer_floats,
        .n_replay = n_replay,
        .n_replay_dev = null,
        .save_pending = save_pending,
    };
}

pub fn replayArgsPingPongRange(rs: *const RecurrentSlot, recr_idx: usize, start_t: usize, count: i32, read_phase: usize) cuda.GdnReplay {
    var rep = replayArgsPingPong(rs, recr_idx, count, 0, read_phase);
    if (start_t > 0) {
        rep.r_pk = rep.r_pk.? + start_t * (rs.pk_layer_floats / rs.max_pend);
        rep.r_pv = rep.r_pv.? + start_t * (rs.pv_layer_floats / rs.max_pend);
        rep.r_pg = rep.r_pg.? + start_t * (rs.pg_layer_floats / rs.max_pend);
        rep.r_pb = rep.r_pb.? + start_t * (rs.pb_layer_floats / rs.max_pend);
    }
    return rep;
}
