const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const trunk = @import("trunk.zig");
const mtp = @import("mtp.zig");

pub fn warmupGraphs(self: *types.Engine) !void {
    const t0 = std.time.milliTimestamp();
    var n_captured: usize = 0;
    const dummy_toks: [types.MAX_VERIFY_M]i32 = .{0} ** types.MAX_VERIFY_M;
    const dummy_one = [_]i32{0};
    const sparse_modes: usize = if (gguf.hasQsa(self.cfg)) 2 else 1;

    for (self.stages, 0..) |*st, s_idx| {
        cuda.bindThread(st.cuda_ctx);
        if (self.use_mtp) {
            const m_min: usize = if (self.adaptive_mtp_enabled) 2 else (1 + self.mtp_draft_n);
            const m_max: usize = 1 + self.mtp_draft_n;
            for (m_min..m_max + 1) |m| {
                for (0..2) |phase| {
                    for (0..sparse_modes) |sp_i| {
                        const gslot = &st.trunk_graphs[m][phase][sp_i][1];
                        if (gslot.* == null) {
                            const g = try cuda.graphBegin(st.cuda_ctx);
                            var ended = false;
                            errdefer {
                                if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                                cuda.graphDestroy(g);
                            }
                            try trunk.enqueueTrunkStage(
                                self,
                                st,
                                s_idx,
                                null,
                                0,
                                dummy_toks[0..m],
                                0,
                                st.d_step_params,
                                st.d_step_params + 1,
                                sp_i != 0,
                                true,
                                m,
                                true,
                                0,
                                1,
                                phase,
                            );
                            ended = true;
                            try cuda.graphEnd(st.cuda_ctx, g);
                            gslot.* = g;
                            n_captured += 1;
                        }
                    }
                }
            }
            // Final 1-token decode step (M=1, save_pending=0)
            for (0..sparse_modes) |sp_i| {
                const gslot = &st.trunk_graphs[1][0][sp_i][0];
                if (gslot.* == null) {
                    const g = try cuda.graphBegin(st.cuda_ctx);
                    var ended = false;
                    errdefer {
                        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                        cuda.graphDestroy(g);
                    }
                    try trunk.enqueueTrunkStage(
                        self,
                        st,
                        s_idx,
                        null,
                        0,
                        dummy_toks[0..1],
                        0,
                        st.d_step_params,
                        st.d_step_params + 1,
                        sp_i != 0,
                        true,
                        1,
                        self.use_mtp,
                        0,
                        0,
                        0,
                    );
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    gslot.* = g;
                    n_captured += 1;
                }
            }
            // Commit graphs for n_committed = 1 .. 1 + mtp_draft_n
            for (1..m_max + 1) |nc| {
                const gslot = &st.commit_graphs[nc];
                if (gslot.* == null) {
                    const g = try cuda.graphBegin(st.cuda_ctx);
                    var ended = false;
                    errdefer {
                        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                        cuda.graphDestroy(g);
                    }
                    try mtp.enqueueCommitStage(self, st, 0, st.d_step_params, @intCast(nc));
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    gslot.* = g;
                    n_captured += 1;
                }
            }
        } else {
            for (0..sparse_modes) |sp_i| {
                const gslot = &st.trunk_graphs[1][0][sp_i][0];
                if (gslot.* == null) {
                    const g = try cuda.graphBegin(st.cuda_ctx);
                    var ended = false;
                    errdefer {
                        if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                        cuda.graphDestroy(g);
                    }
                    try trunk.enqueueTrunkStage(
                        self,
                        st,
                        s_idx,
                        null,
                        0,
                        dummy_toks[0..1],
                        0,
                        st.d_step_params,
                        st.d_step_params + 1,
                        sp_i != 0,
                        true,
                        1,
                        false,
                        0,
                        0,
                        0,
                    );
                    ended = true;
                    try cuda.graphEnd(st.cuda_ctx, g);
                    gslot.* = g;
                    n_captured += 1;
                }
            }
        }
    }

    if (self.use_mtp and self.mtp_token_embd != null) {
        const last_st = &self.stages[self.stages.len - 1];
        const last_slot = &last_st.rs_slot;
        const mtp_qsa_idx: usize = last_st.qsa_count;
        cuda.bindThread(last_st.cuda_ctx);

        const d_min: usize = if (self.adaptive_mtp_enabled) 2 else self.mtp_draft_n;
        for (d_min..self.mtp_draft_n + 1) |n_draft| {
            if (n_draft <= 1) continue;
            for (0..sparse_modes) |sp_i| {
                const gslot = &last_st.mtp_draft_graphs[n_draft][sp_i];
                if (gslot.* == null) {
                    const g = try cuda.graphBegin(last_st.cuda_ctx);
                    var ended = false;
                    errdefer {
                        if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                        cuda.graphDestroy(g);
                    }
                    if (gguf.hasQsa(self.cfg)) {
                        try cuda.d2d(
                            last_st.cuda_ctx,
                            @ptrCast(recurrent_slot.qsaRingBakPtr(last_slot, mtp_qsa_idx)),
                            @ptrCast(recurrent_slot.qsaRingPtr(last_slot, mtp_qsa_idx)),
                            last_slot.qsa_ring_layer_bytes,
                        );
                    }
                    for (1..n_draft) |d| {
                        try mtp.forwardMtp(
                            self,
                            &dummy_one,
                            last_st.d_mtp_draft_ids + (d - 1),
                            last_st.d_mtp_h_draft,
                            d,
                            last_st.d_step_params + 2,
                            sp_i != 0,
                            last_st.d_mtp_h_draft,
                            true,
                            true,
                            last_st.d_mtp_draft_ids + d,
                            true,
                        );
                    }
                    if (gguf.hasQsa(self.cfg)) {
                        try cuda.d2d(
                            last_st.cuda_ctx,
                            @ptrCast(recurrent_slot.qsaRingPtr(last_slot, mtp_qsa_idx)),
                            @ptrCast(recurrent_slot.qsaRingBakPtr(last_slot, mtp_qsa_idx)),
                            last_slot.qsa_ring_layer_bytes,
                        );
                    }
                    ended = true;
                    try cuda.graphEnd(last_st.cuda_ctx, g);
                    gslot.* = g;
                    n_captured += 1;
                }
            }
        }

        for (1..1 + self.mtp_draft_n + 1) |nc| {
            for (0..sparse_modes) |sp_i| {
                const gslot = &last_st.mtp_extend_graphs[nc][sp_i];
                if (gslot.* == null) {
                    const g = try cuda.graphBegin(last_st.cuda_ctx);
                    var ended = false;
                    errdefer {
                        if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                        cuda.graphDestroy(g);
                    }
                    try mtp.forwardMtp(
                        self,
                        dummy_toks[0..nc],
                        last_st.d_tok_ids,
                        last_st.d_h_nextn_batch,
                        0,
                        last_st.d_step_params + 3,
                        sp_i != 0,
                        last_st.d_mtp_h_draft,
                        true,
                        true,
                        last_st.d_mtp_draft_ids,
                        true,
                    );
                    ended = true;
                    try cuda.graphEnd(last_st.cuda_ctx, g);
                    gslot.* = g;
                    n_captured += 1;
                }
            }
        }
    }

    const dt = std.time.milliTimestamp() - t0;
    std.debug.print("[ORLM] CUDA Graphs pre-warmed: {d} graphs in {d} ms\n", .{ n_captured, dt });
}
