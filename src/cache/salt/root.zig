pub const arena = @import("arena.zig");
pub const types = @import("types.zig");
pub const host_tier = @import("host_tier.zig");
pub const disk_tier = @import("disk_tier.zig");
pub const manager = @import("manager.zig");

pub const Span = arena.Span;
pub const PinnedHostArena = arena.PinnedHostArena;
pub const ContextLocation = types.ContextLocation;
pub const StageCacheHandle = types.StageCacheHandle;
pub const SaltContext = types.SaltContext;
pub const SaltStats = types.SaltStats;
pub const MAX_RS_SLOTS = types.MAX_RS_SLOTS;
pub const SaltContextManager = types.SaltContextManager;

pub const init = manager.init;
pub const deinit = manager.deinit;
pub const evictToHost = host_tier.evictToHost;
pub const saveRecurrentCheckpoint = host_tier.saveRecurrentCheckpoint;
pub const restoreToGpu = host_tier.restoreToGpu;
pub const restoreFromDisk = disk_tier.restoreFromDisk;
pub const releaseGpuResources = types.releaseGpuResources;
pub const acquireForRequest = manager.acquireForRequest;
pub const acquireForBatch = manager.acquireForBatch;
pub const ensurePagesForTokens = manager.ensurePagesForTokens;
pub const resetContext = manager.resetContext;
pub const matchPrefixOrReset = manager.matchPrefixOrReset;
pub const finishRequest = manager.finishRequest;
