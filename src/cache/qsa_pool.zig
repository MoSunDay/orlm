const std = @import("std");
const cuda = @import("../ffi/cuda.zig");

/// Contiguous GPU-resident QSA Compressed-K Cache for a stage's full-attention layers.
/// Layout: [n_slots, n_qsa_layers, max_blocks, idx_head_dim] FP16 (256 bytes per 4 tokens/layer).
pub const QsaCompressedKPool = struct {
    device_id: i32,
    dev_ptr: [*]u8,
    n_slots: usize,
    n_layers: usize,
    max_blocks: usize,
    idx_head_dim: usize,
    layer_bytes: usize,
    slot_stride: usize,
    total_bytes: usize,
};

pub fn initOn(device_id: i32, n_layers: usize, max_blocks: usize, idx_head_dim: usize) !QsaCompressedKPool {
    return initOnSlots(device_id, 1, n_layers, max_blocks, idx_head_dim);
}

pub fn initOnSlots(device_id: i32, n_slots: usize, n_layers: usize, max_blocks: usize, idx_head_dim: usize) !QsaCompressedKPool {
    const eff_slots = @max(n_slots, 1);
    const layer_bytes = max_blocks * idx_head_dim * 2; // FP16
    const slot_stride = std.mem.alignForward(usize, @max(n_layers * layer_bytes, 256), 256);
    const total_bytes = @max(eff_slots * slot_stride, 4096);
    const raw = try cuda.mallocOn(device_id, total_bytes);
    return QsaCompressedKPool{
        .device_id = device_id,
        .dev_ptr = @ptrCast(raw),
        .n_slots = eff_slots,
        .n_layers = n_layers,
        .max_blocks = max_blocks,
        .idx_head_dim = idx_head_dim,
        .layer_bytes = layer_bytes,
        .slot_stride = slot_stride,
        .total_bytes = total_bytes,
    };
}

pub fn deinit(pool: *QsaCompressedKPool) void {
    cuda.freeOn(pool.device_id, @ptrCast(pool.dev_ptr));
}

pub fn layerPtr(pool: *const QsaCompressedKPool, layer_idx: usize) *anyopaque {
    return layerPtrSlot(pool, 0, layer_idx);
}

pub fn layerPtrSlot(pool: *const QsaCompressedKPool, slot_idx: usize, layer_idx: usize) *anyopaque {
    return @ptrCast(pool.dev_ptr + slot_idx * pool.slot_stride + layer_idx * pool.layer_bytes);
}
