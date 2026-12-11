const std = @import("std");

pub const MAX_BATCH: usize = 6;

pub fn clampMaxBatch(n: usize) usize {
    return @max(@as(usize, 1), @min(MAX_BATCH, n));
}

pub fn trimSalt(salt_opt: ?[]const u8) []const u8 {
    return if (salt_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
}

/// Returns true if `candidate_salt` collides with any currently active sequence's non-empty salt.
/// Un-salted requests (`""`) never conflict and can always batch concurrently.
pub fn saltConflictsWithActive(candidate_salt: ?[]const u8, active_salts: []const []const u8) bool {
    const cs = trimSalt(candidate_salt);
    if (cs.len == 0) return false;
    for (active_salts) |as| {
        if (as.len > 0 and std.mem.eql(u8, cs, as)) return true;
    }
    return false;
}

/// Pick the first admissible pending request index (FIFO) given currently active salts & max_batch capacity.
pub fn pickNextAdmissible(
    pending_salts: []const ?[]const u8,
    active_salts: []const []const u8,
    max_batch: usize,
) ?usize {
    if (active_salts.len >= max_batch) return null;
    for (pending_salts, 0..) |ps, idx| {
        if (!saltConflictsWithActive(ps, active_salts)) return idx;
    }
    return null;
}

/// True when a newly admitted single request should enable MTP speculative drafting + CUDA Graphs:
/// only when it is the ONLY active request AND no other admissible request is already waiting in the queue!
pub fn shouldAllowMtpOnAdmit(
    engine_use_mtp: bool,
    active_before_admit: usize,
    pending_salts_after_pop: []const ?[]const u8,
    admitted_salt: ?[]const u8,
    max_batch: usize,
) bool {
    if (!engine_use_mtp) return false;
    if (active_before_admit > 0) return false;
    if (max_batch <= 1) return true;
    const active_one = [_][]const u8{trimSalt(admitted_salt)};
    return pickNextAdmissible(pending_salts_after_pop, &active_one, max_batch) == null;
}
