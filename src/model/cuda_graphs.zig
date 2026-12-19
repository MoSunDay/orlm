const std = @import("std");
const gguf = @import("../format/gguf.zig");
const cuda = @import("../ffi/cuda.zig");
const recurrent_slot = @import("../cache/recurrent_slot.zig");
const types = @import("types.zig");
const trunk = @import("trunk.zig");
const mtp = @import("mtp.zig");

fn captureTrunkPair(
    self: *types.Engine,
    st: *types.GpuStage,
    s_idx: usize,
    dummy_toks: []const i32,
    phase: usize,
    tier: usize,
    save_pending: i32,
    save_mtp_h: bool,
    n_replay_dev: ?[*]const i32,
    warm_fused: bool,
    warm_fidx: usize,
    embed_in_graph: bool,
    n_captured: *usize,
) !void {
    const m = dummy_toks.len;
    const save_i: usize = @intCast(save_pending & 1);
    const split_ple = self.cfg.is_qwen4 and st.has_ple;
    if (split_ple) {
        const pre_slot = &st.trunk_pre_ple_graphs[m][phase][tier][save_i];
        if (pre_slot.* == null) {
            const g = try cuda.graphBegin(st.cuda_ctx);
            var ended = false;
            errdefer {
                if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
                cuda.graphDestroy(g);
            }
            try trunk.enqueueTrunkStageSplit(
                self,
                st,
                s_idx,
                null,
                0,
                dummy_toks,
                0,
                st.d_step_params,
                n_replay_dev,
                tier,
                true,
                m,
                save_mtp_h,
                0,
                save_pending,
                phase,
                warm_fused,
                -1,
                null,
                embed_in_graph,
                .pre_ple,
            );
            ended = true;
            try cuda.graphEnd(st.cuda_ctx, g);
            pre_slot.* = g;
            n_captured.* += 1;
        }
    }

    const gslot = &st.trunk_graphs[m][phase][tier][save_i][warm_fidx];
    if (gslot.* == null) {
        const g = try cuda.graphBegin(st.cuda_ctx);
        var ended = false;
        errdefer {
            if (!ended) cuda.graphEnd(st.cuda_ctx, g) catch {};
            cuda.graphDestroy(g);
        }
        try trunk.enqueueTrunkStageSplit(
            self,
            st,
            s_idx,
            null,
            0,
            dummy_toks,
            0,
            st.d_step_params,
            n_replay_dev,
            tier,
            true,
            m,
            save_mtp_h,
            0,
            save_pending,
            phase,
            warm_fused,
            -1,
            if (warm_fused and st.is_last) st.d_step_params + 15 else null,
            if (split_ple) false else embed_in_graph,
            if (split_ple) .post_ple else .full,
        );
        ended = true;
        try cuda.graphEnd(st.cuda_ctx, g);
        gslot.* = g;
        n_captured.* += 1;
    }
}

pub fn warmupGraphs(self: *types.Engine) !void {
    if (self.parallel_mode == .tp and (self.tp_ctx == null or self.tp_ctx.?.mode == cuda.c.ORLM_TP_EVENT_BOUNCE)) return;
    const t0 = std.time.milliTimestamp();
    var n_captured: usize = 0;
    const dummy_toks: [types.MAX_VERIFY_M]i32 = .{0} ** types.MAX_VERIFY_M;
    const dummy_one = [_]i32{0};
    const attn_tiers: usize = if (gguf.hasQsa(self.cfg)) 3 else 2;
    const warm_fused: bool = trunk.canFuseLmHead(self);
    const warm_fidx: usize = @intFromBool(warm_fused);

    for (self.stages, 0..) |*st, s_idx| {
        cuda.bindThread(st.cuda_ctx);
        const stage_embed_in_graph = (s_idx == 0 or self.parallel_mode == .tp) and (self.token_embd != null);
        if (self.use_mtp) {
            const m_min: usize = if (self.adaptive_mtp_enabled) 2 else (1 + self.mtp_draft_n);
            const m_max: usize = 1 + self.mtp_draft_n;
            for (m_min..m_max + 1) |m| {
                for (0..2) |phase| {
                    for (0..attn_tiers) |tier| {
                        try captureTrunkPair(self, st, s_idx, dummy_toks[0..m], phase, tier, 1, true, st.d_step_params + 1, warm_fused, warm_fidx, stage_embed_in_graph, &n_captured);
                    }
                }
            }
            // Final 1-token decode step (M=1, save_pending=0)
            for (0..attn_tiers) |tier| {
                try captureTrunkPair(self, st, s_idx, dummy_toks[0..1], 0, tier, 0, self.use_mtp, st.d_step_params + 1, warm_fused, warm_fidx, stage_embed_in_graph, &n_captured);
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
            for (0..attn_tiers) |tier| {
                try captureTrunkPair(self, st, s_idx, dummy_toks[0..1], 0, tier, 0, false, null, warm_fused, warm_fidx, stage_embed_in_graph, &n_captured);
            }
        }
    }

    if (self.use_mtp and self.mtp_token_embd != null) {
        for (self.stages) |*last_st| {
            if (!last_st.has_mtp) continue;
            const last_slot = &last_st.rs_slot;
            const mtp_qsa_idx: usize = last_st.qsa_count;
            cuda.bindThread(last_st.cuda_ctx);

            const d_min: usize = if (self.adaptive_mtp_enabled) 2 else self.mtp_draft_n;
            for (d_min..self.mtp_draft_n + 1) |n_draft| {
                if (n_draft <= 1) continue;
                for (0..attn_tiers) |tier| {
                    const gslot = &last_st.mtp_draft_graphs[n_draft][tier];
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
                            try mtp.forwardMtpTierOnStage(
                                self,
                                last_st,
                                &dummy_one,
                                last_st.d_mtp_draft_ids + (d - 1),
                                last_st.d_mtp_h_draft,
                                d,
                                last_st.d_step_params + 2,
                                tier,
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
                for (0..attn_tiers) |tier| {
                    const gslot = &last_st.mtp_extend_graphs[nc][tier];
                    if (gslot.* == null) {
                        const g = try cuda.graphBegin(last_st.cuda_ctx);
                        var ended = false;
                        errdefer {
                            if (!ended) cuda.graphEnd(last_st.cuda_ctx, g) catch {};
                            cuda.graphDestroy(g);
                        }
                        try mtp.forwardMtpTierOnStage(
                            self,
                            last_st,
                            dummy_toks[0..nc],
                            last_st.d_tok_ids,
                            last_st.d_h_nextn_batch,
                            0,
                            last_st.d_step_params + 3,
                            tier,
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
    }

    const dt = std.time.milliTimestamp() - t0;
    std.debug.print("[ORLM] CUDA Graphs pre-warmed: {d} graphs in {d} ms\n", .{ n_captured, dt });
}
