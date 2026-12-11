const std = @import("std");
const build_options = @import("build_options");
const cuda = @import("../../ffi/cuda.zig");

pub const Span = struct {
    offset: usize,
    size: usize,
};

/// Pinned Host RAM Coalescing Slab Arena.
pub const PinnedHostArena = struct {
    allocator: std.mem.Allocator,
    base: [*]u8,
    capacity: usize,
    committed_tail: usize,
    used_bytes: usize,
    free_list: std.ArrayList(Span),
    use_cuda_pinned: bool,
};

pub fn init(allocator: std.mem.Allocator, capacity: usize, use_cuda_pinned: bool) !PinnedHostArena {
    const base: [*]u8 = if (!build_options.cpu_only and use_cuda_pinned) blk: {
        const p = try cuda.hostAlloc(capacity);
        break :blk @ptrCast(p);
    } else blk: {
        const slice = try allocator.alloc(u8, capacity);
        break :blk slice.ptr;
    };
    return PinnedHostArena{
        .allocator = allocator,
        .base = base,
        .capacity = capacity,
        .committed_tail = 0,
        .used_bytes = 0,
        .free_list = std.ArrayList(Span).init(allocator),
        .use_cuda_pinned = use_cuda_pinned,
    };
}

pub fn deinit(arena: *PinnedHostArena) void {
    arena.free_list.deinit();
    if (!build_options.cpu_only and arena.use_cuda_pinned) {
        cuda.hostFree(@ptrCast(arena.base));
    } else {
        arena.allocator.free(arena.base[0..arena.capacity]);
    }
}

pub fn alloc(arena: *PinnedHostArena, raw_size: usize) ?Span {
    const size = std.mem.alignForward(usize, raw_size, 4096);
    var best_idx: ?usize = null;
    var best_size: usize = std.math.maxInt(usize);
    for (arena.free_list.items, 0..) |sp, idx| {
        if (sp.size >= size and sp.size < best_size) {
            best_size = sp.size;
            best_idx = idx;
        }
    }
    if (best_idx) |idx| {
        const sp = arena.free_list.items[idx];
        if (sp.size == size) {
            _ = arena.free_list.orderedRemove(idx);
        } else {
            arena.free_list.items[idx] = .{
                .offset = sp.offset + size,
                .size = sp.size - size,
            };
        }
        arena.used_bytes += size;
        return .{ .offset = sp.offset, .size = size };
    }
    if (arena.committed_tail + size > arena.capacity) return null;
    const off = arena.committed_tail;
    arena.committed_tail += size;
    arena.used_bytes += size;
    return .{ .offset = off, .size = size };
}

pub fn free(arena: *PinnedHostArena, span: Span) void {
    if (span.size == 0) return;
    arena.used_bytes -|= span.size;

    var insert_idx: usize = 0;
    while (insert_idx < arena.free_list.items.len and arena.free_list.items[insert_idx].offset < span.offset) {
        insert_idx += 1;
    }
    arena.free_list.insert(insert_idx, span) catch return;

    if (insert_idx + 1 < arena.free_list.items.len) {
        const cur = arena.free_list.items[insert_idx];
        const nxt = arena.free_list.items[insert_idx + 1];
        if (cur.offset + cur.size == nxt.offset) {
            arena.free_list.items[insert_idx].size += nxt.size;
            _ = arena.free_list.orderedRemove(insert_idx + 1);
        }
    }
    if (insert_idx > 0) {
        const prev = arena.free_list.items[insert_idx - 1];
        const cur = arena.free_list.items[insert_idx];
        if (prev.offset + prev.size == cur.offset) {
            arena.free_list.items[insert_idx - 1].size += cur.size;
            _ = arena.free_list.orderedRemove(insert_idx);
        }
    }
    if (arena.free_list.items.len > 0) {
        const last = arena.free_list.items[arena.free_list.items.len - 1];
        if (last.offset + last.size == arena.committed_tail) {
            arena.committed_tail = last.offset;
            _ = arena.free_list.pop();
        }
    }
}

pub fn slicePtr(arena: *const PinnedHostArena, span: Span) [*]u8 {
    return arena.base + span.offset;
}
