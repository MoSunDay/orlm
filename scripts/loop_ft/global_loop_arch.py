"""Pure-functional PyTorch Round-2 Read-Only [20..40) Global Context Review Loop Architecture.
Zero classes. 1:1 aligned with ORLM global_loop.zig + attention.zig + decode.cu + loop_gate.cu."""
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file

import qwen4_ops as qo


def _param(tensor):
    return tensor.detach().clone().requires_grad_(True)


def init_global_loop_params(
    review_start=20,
    review_end=40,
    hc_dim=8192,
    hc_count=4,
    hidden_size=2048,
    gate_rank=64,
    lora_rank=32,
    device="cuda:0",
    seed=42,
    gate_bias_init=-2.0,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale_dn = 1.0 / math.sqrt(float(hc_dim))
    scale_la = 1.0 / math.sqrt(float(hidden_size))

    def randn_mat(r, c, std):
        return _param((torch.randn(r, c, generator=gen) * std).to(device=device, dtype=torch.float32))

    p = {
        "fb_cond.norm_start.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "fb_cond.norm_end.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "fb_cond.down_start.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "fb_cond.down_end.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "fb_cond.up.weight": _param(torch.zeros(hc_dim, gate_rank, device=device, dtype=torch.float32)),
        "fb_cond.stream_scale": _param(torch.ones(hc_count, device=device, dtype=torch.float32)),
        "out_gate.norm_h.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "out_gate.norm_d.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "out_gate.down_h.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "out_gate.down_d.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "out_gate.up.weight": _param(torch.zeros(hc_dim, gate_rank, device=device, dtype=torch.float32)),
        # Healthy gradient flow start (sigmoid(-2.0)=0.119, 2.3x larger g(1-g) than -3.0; out_gate.up=0)
        "out_gate.bias": _param(torch.full((hc_dim,), float(gate_bias_init), device=device, dtype=torch.float32)),
    }
    for il in range(review_start, review_end):
        p[f"layers.{il}.attn_lora_a"] = randn_mat(lora_rank, hidden_size, scale_la)
        p[f"layers.{il}.attn_lora_b"] = _param(torch.zeros(hidden_size, lora_rank, device=device, dtype=torch.float32))
        p[f"layers.{il}.mlp_lora_a"] = randn_mat(lora_rank, hidden_size, scale_la)
        p[f"layers.{il}.mlp_lora_b"] = _param(torch.zeros(hidden_size, lora_rank, device=device, dtype=torch.float32))
        p[f"layers.{il}.attn_scale"] = _param(torch.ones(hc_count, device=device, dtype=torch.float32))
        p[f"layers.{il}.mlp_scale"] = _param(torch.ones(hc_count, device=device, dtype=torch.float32))
    return p


def load_global_loop_safetensors(path, device="cuda:0"):
    raw = load_file(path, device="cpu")
    return {k: v.to(device=device, dtype=torch.float32) for k, v in raw.items()}


def save_global_loop_safetensors(params, path, review_start=20, review_end=40, gate_rank=64, lora_rank=32):
    bf16_suffixes = (".down_start.weight", ".down_end.weight", ".down_h.weight", ".down_d.weight", ".up.weight", "_lora_a", "_lora_b")
    out = {}
    for k, v in params.items():
        t = v.detach().cpu().contiguous()
        out[k] = t.to(torch.bfloat16) if any(k.endswith(s) for s in bf16_suffixes) else t.to(torch.float32)
    meta = {
        "loop_mode": "global_review_r2",
        "review_start": str(review_start),
        "review_end": str(review_end),
        "gate_rank": str(gate_rank),
        "lora_rank": str(lora_rank),
    }
    save_file(out, path, metadata=meta)


def apply_partial_neox_rope_at_pos(x, positions, n_rot=64, theta=1e7):
    """x: [N, H, D], positions: [N] int64. Applies exact NeoX half-split RoPE at `positions`."""
    half = n_rot // 2
    pos = positions.to(device=x.device, dtype=torch.float32)
    j = torch.arange(half, device=x.device, dtype=torch.float32)
    freqs = theta ** (-2.0 * j / float(n_rot))
    ang = pos[:, None] * freqs[None, :]
    c = torch.cos(ang).unsqueeze(1)
    s = torch.sin(ang).unsqueeze(1)
    x0, x1 = x[:, :, :half], x[:, :, half:n_rot]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c, x[:, :, n_rot:]], dim=-1)


@torch.no_grad()
def forward_pass1_and_cache(h_start, frozen):
    """Run frozen Pass-1 [review_start..review_end) -> (h_end, base_logits, layer_caches).

    Stores compact FP16 Pass-1 KV caches (QSA) and (qkv_1, k, v, g, beta) (GDN) for exact
    read-only Pass-2 Global Context Review!
    """
    rs, re, eps = frozen["loop_start"], frozen["loop_end"], frozen["eps"]
    dev = frozen["dev_loop"]
    h = h_start.to(dev, dtype=torch.float32)
    t = h.shape[0]
    caches = {}

    for il in range(rs, re):
        lw = frozen["layers"][il]
        h_norm, sub = qo.hc_mix(h, lw["attn_hc"], eps)
        if lw["is_recurrent"]:
            qkv = qo.linear_f16(sub, lw["in_proj_qkv"])
            z = qo.linear_f16(sub, lw["in_proj_z"]).view(t, 32, 128)
            alpha = qo.linear_f16(sub, lw["in_proj_a"])
            beta_raw = qo.linear_f16(sub, lw["in_proj_b"])

            conv_w = lw["conv1d"].view(8192, 1, 4).float()
            qkv_pad = F.pad(qkv.transpose(0, 1).unsqueeze(0), (3, 0))
            qkv_s = F.silu(F.conv1d(qkv_pad, conv_w, groups=8192).squeeze(0).transpose(0, 1))

            q = qkv_s[:, :2048].view(t, 16, 128)
            k = qkv_s[:, 2048:4096].view(t, 16, 128)
            v = qkv_s[:, 4096:].view(t, 32, 128)
            q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps)
            k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)
            q_rep = q.repeat_interleave(2, dim=1)
            k_rep = k.repeat_interleave(2, dim=1)
            g = F.softplus(alpha + lw["dt_bias"].float().unsqueeze(0)) * lw["ssm_a"].float().unsqueeze(0)
            beta = torch.sigmoid(beta_raw)

            o = qo.gdn_chunkwise_wy(q_rep, k_rep, v, g, beta, chunk_size=64)
            o = qo.rmsnorm(o * (1.0 / math.sqrt(128.0)), lw["ssm_norm"], eps) * torch.sigmoid(z)
            delta = qo.linear_f16(o.reshape(t, 4096), lw["out_proj"])
            caches[il] = {
                "is_recurrent": True,
                "qkv_1": qkv.to(torch.float16),
                "k_rep": k_rep.to(torch.float16),
                "v": v.to(torch.float16),
                "g": g.to(torch.float16),
                "beta": beta.to(torch.float16),
            }
        else:
            qg = qo.linear_f16(sub, lw["q_proj"]).view(t, 16, 2, 256)
            q, gate = qg[:, :, 0, :], qg[:, :, 1, :]
            k = qo.linear_f16(sub, lw["k_proj"]).view(t, 2, 256)
            v = qo.linear_f16(sub, lw["v_proj"]).view(t, 2, 256)
            q = qo.apply_partial_neox_rope(qo.rmsnorm(q, lw["q_norm"], eps))
            k = qo.ste_fp8_kv(qo.apply_partial_neox_rope(qo.rmsnorm(k, lw["k_norm"], eps)))
            v = qo.ste_fp8_kv(v)
            k_rep = k.repeat_interleave(8, dim=1)
            v_rep = v.repeat_interleave(8, dim=1)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0).to(torch.float16),
                k_rep.transpose(0, 1).unsqueeze(0).to(torch.float16),
                v_rep.transpose(0, 1).unsqueeze(0).to(torch.float16),
                is_causal=True,
                scale=1.0 / 16.0,
            )
            out = out.squeeze(0).transpose(0, 1).float() * torch.sigmoid(gate)
            delta = qo.linear_f16(out.reshape(t, 4096), lw["o_proj"])
            caches[il] = {
                "is_recurrent": False,
                "k_fp16": k.to(torch.float16),
                "v_fp16": v.to(torch.float16),
            }

        h = qo.hc_combine(h, delta, h_norm, lw["attn_hc"], None)
        h_norm2, sub2 = qo.hc_mix(h, lw["mlp_hc"], eps)
        delta2 = qo.moe_layer_forward(sub2, lw)
        h = qo.hc_combine(h, delta2, h_norm2, lw["mlp_hc"], None)

    _, h_sub = qo.hc_mix(h, frozen["mixer"], eps)
    base_logits = qo.linear_f16(h_sub, frozen["lm_head"])
    return h, base_logits, caches


@torch.no_grad()
def extract_gdn_states_at_indices(cache, trig_idx_list):
    """Exact post-Pass-1 GDN states S_t [N_trig, 32, 128, 128] & conv taps [N_trig, 3, 8192] for `trig_idx_list`.

    Uses exact chunkwise WY to jump over chunks and single-step recurrence ONLY inside chunks
    containing at least one triggered index -> exact match to `k_gdn_decode_core` in ~1-2 ms!
    """
    k_rep = cache["k_rep"].float()  # [T, 32, 128]
    v_all = cache["v"].float()      # [T, 32, 128]
    g_all = cache["g"].float()      # [T, 32]
    b_all = cache["beta"].float()   # [T, 32]
    qkv_1 = cache["qkv_1"].float()  # [T, 8192]
    t_len, hv, d = v_all.shape
    dev = v_all.device

    n_trig = len(trig_idx_list)
    # Build conv_prev [N_trig, 3, 8192]: taps [t-2, t-1, t] (0-padded for negative positions)
    conv_prev = torch.zeros(n_trig, 3, 8192, device=dev, dtype=torch.float32)
    idx_t = torch.tensor(trig_idx_list, device=dev, dtype=torch.long)
    for slot, off in enumerate((-2, -1, 0)):
        pos = idx_t + off
        valid = pos >= 0
        if valid.any():
            conv_prev[valid, slot] = qkv_1[pos[valid]]

    # Group triggered indices by 64-token chunk
    c = 64
    by_chunk = {}
    for out_i, pos_i in enumerate(trig_idx_list):
        by_chunk.setdefault(pos_i // c, []).append((pos_i % c, out_i))
    max_chunk = max(by_chunk.keys())
    need_len = min(t_len, (max_chunk + 1) * c)
    pad = (c - (need_len % c)) % c
    nc = (need_len + pad) // c

    k_sub = F.pad(k_rep[:need_len], (0, 0, 0, 0, 0, pad)) if pad else k_rep[:need_len]
    v_sub = F.pad(v_all[:need_len], (0, 0, 0, 0, 0, pad)) if pad else v_all[:need_len]
    g_sub = F.pad(g_all[:need_len], (0, 0, 0, pad)) if pad else g_all[:need_len]
    b_sub = F.pad(b_all[:need_len], (0, 0, 0, pad)) if pad else b_all[:need_len]

    kc = k_sub.view(nc, c, hv, d).permute(0, 2, 1, 3)
    vc = v_sub.view(nc, c, hv, d).permute(0, 2, 1, 3)
    gc = g_sub.view(nc, c, hv).permute(0, 2, 1)
    bc = b_sub.view(nc, c, hv).permute(0, 2, 1)

    g_cum = torch.cumsum(gc, dim=-1)
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    tril_strict = torch.tril(torch.ones(c, c, device=dev, dtype=torch.bool), diagonal=-1)
    a_mat = bc.unsqueeze(-1) * (torch.exp(g_diff.clamp(-30.0, 30.0) * tril_strict) * tril_strict) * torch.matmul(kc, kc.transpose(-1, -2))
    l_mat = torch.eye(c, device=dev, dtype=torch.float32).view(1, 1, c, c) + a_mat
    bk = kc * (bc * torch.exp(g_cum.clamp(-30.0, 30.0))).unsqueeze(-1)
    bv = vc * bc.unsqueeze(-1)
    wu = torch.linalg.solve_triangular(l_mat, torch.cat([bk, bv], dim=-1), upper=False, unitriangular=True)
    w_all, u_all = wu[..., :d], wu[..., d:]
    g_last = g_cum[:, :, -1:]
    k_dec = kc * torch.exp((g_last - g_cum).clamp(-30.0, 30.0)).unsqueeze(-1)
    g_last_exp = torch.exp(g_last.clamp(-30.0, 30.0)).unsqueeze(-1)

    states_out = torch.empty(n_trig, hv, d, d, device=dev, dtype=torch.float16)
    state = torch.zeros(hv, d, d, device=dev, dtype=torch.float32)
    for ci in range(nc):
        if ci in by_chunk:
            s_cur = state.clone()
            targets_in_c = {}
            for loc_t, out_i in by_chunk[ci]:
                targets_in_c.setdefault(loc_t, []).append(out_i)
            max_loc = max(targets_in_c.keys())
            base_t = ci * c
            for loc_t in range(max_loc + 1):
                tt = base_t + loc_t
                kt = k_rep[tt]  # [32, 128]
                vt = v_all[tt]  # [32, 128]
                gvt = torch.exp(g_all[tt].clamp(-30.0, 30.0))  # [32]
                bvt = b_all[tt]  # [32]
                kv_col = torch.einsum("hk,hkv->hv", kt, s_cur)
                delta_t = (vt - gvt.unsqueeze(-1) * kv_col) * bvt.unsqueeze(-1)
                s_cur = s_cur * gvt[:, None, None] + kt[:, :, None] * delta_t[:, None, :]
                if loc_t in targets_in_c:
                    s_half = s_cur.to(torch.float16)
                    for oi in targets_in_c[loc_t]:
                        states_out[oi] = s_half
        if ci < nc - 1:
            delta_c = u_all[ci] - torch.matmul(w_all[ci], state)
            state = state * g_last_exp[ci] + torch.matmul(k_dec[ci].transpose(-1, -2), delta_c)
    return states_out, conv_prev


def gdn_readonly_review_layer(sub, lw, s_prev_f16, conv_prev, eps=1e-6):
    """Differentiable Read-Only 1-step GDN review matching ORLM `global_loop.zig` bit-for-bit."""
    n = sub.shape[0]
    qkv = qo.linear_f16(sub, lw["in_proj_qkv"])       # [N, 8192]
    z = qo.linear_f16(sub, lw["in_proj_z"]).view(n, 32, 128)
    alpha = qo.linear_f16(sub, lw["in_proj_a"])       # [N, 32]
    beta_raw = qo.linear_f16(sub, lw["in_proj_b"])    # [N, 32]

    w_c = lw["conv1d"].view(8192, 4).float()  # [8192, 4]
    acc = (
        conv_prev[:, 0, :] * w_c[:, 0].unsqueeze(0)
        + conv_prev[:, 1, :] * w_c[:, 1].unsqueeze(0)
        + conv_prev[:, 2, :] * w_c[:, 2].unsqueeze(0)
        + qkv * w_c[:, 3].unsqueeze(0)
    )
    qkv_s = F.silu(acc)
    q = qkv_s[:, :2048].view(n, 16, 128)
    k = qkv_s[:, 2048:4096].view(n, 16, 128)
    v = qkv_s[:, 4096:].view(n, 32, 128)
    q = (q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps)).repeat_interleave(2, dim=1)
    k = (k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)).repeat_interleave(2, dim=1)

    g_log = F.softplus(alpha + lw["dt_bias"].float().unsqueeze(0)) * lw["ssm_a"].float().unsqueeze(0)
    gv = torch.exp(g_log.clamp(-30.0, 30.0))  # [N, 32]
    bv = torch.sigmoid(beta_raw)              # [N, 32]

    # Exact algebraic identity avoiding [N, 32, 128, 128] S_new materialization in autograd!
    s_f32 = s_prev_f16.float()
    kv_col = torch.einsum("nhk,nhkv->nhv", k, s_f32)
    qs_col = torch.einsum("nhk,nhkv->nhv", q, s_f32)
    qk_dot = (q * k).sum(dim=-1, keepdim=True)  # [N, 32, 1]
    delta = (v - gv.unsqueeze(-1) * kv_col) * bv.unsqueeze(-1)
    o = (gv.unsqueeze(-1) * qs_col + qk_dot * delta) * (1.0 / math.sqrt(128.0))
    o = qo.rmsnorm(o, lw["ssm_norm"], eps) * torch.sigmoid(z)
    return qo.linear_f16(o.reshape(n, 4096), lw["out_proj"])


def qsa_readonly_review_layer(sub, lw, k_fp16, v_fp16, trig_idx_t, causal_mask, eps=1e-6):
    """Differentiable Read-Only Global QSA Attention over Pass-1 KV `[0..trig_idx[i]]` inclusive."""
    n = sub.shape[0]
    qg = qo.linear_f16(sub, lw["q_proj"]).view(n, 16, 2, 256)
    q, gate = qg[:, :, 0, :], qg[:, :, 1, :]
    q = apply_partial_neox_rope_at_pos(qo.rmsnorm(q, lw["q_norm"], eps), trig_idx_t)

    k_rep = k_fp16.repeat_interleave(8, dim=1).transpose(0, 1).unsqueeze(0)  # [1, 16, T, 256]
    v_rep = v_fp16.repeat_interleave(8, dim=1).transpose(0, 1).unsqueeze(0)
    q_bh = q.transpose(0, 1).unsqueeze(0).to(torch.float16)                # [1, 16, N, 256]
    out = F.scaled_dot_product_attention(q_bh, k_rep, v_rep, attn_mask=causal_mask, scale=1.0 / 16.0)
    out = out.squeeze(0).transpose(0, 1).float() * torch.sigmoid(gate)
    return qo.linear_f16(out.reshape(n, 4096), lw["o_proj"])


def apply_fb_cond(h_start_sub, h_cur_sub, params, eps=1e-6):
    n = h_start_sub.shape[0]
    ns = qo.grouped_rmsnorm(h_start_sub, params["fb_cond.norm_start.weight"].view(4, 2048), eps)
    ne = qo.grouped_rmsnorm(h_cur_sub, params["fb_cond.norm_end.weight"].view(4, 2048), eps)
    z = F.silu((F.linear(ns, params["fb_cond.down_start.weight"]) + F.linear(ne, params["fb_cond.down_end.weight"])) * 0.25)
    delta = F.linear(z, params["fb_cond.up.weight"])
    ss = params["fb_cond.stream_scale"].view(1, 4, 1)
    return (h_start_sub.view(n, 4, 2048) * ss).view(n, 8192) + delta


def apply_out_gate(h_cur_sub, h_cand_sub, params, eps=1e-6):
    diff = h_cand_sub - h_cur_sub
    nh = qo.grouped_rmsnorm(h_cur_sub, params["out_gate.norm_h.weight"].view(4, 2048), eps)
    nd = qo.grouped_rmsnorm(diff, params["out_gate.norm_d.weight"].view(4, 2048), eps)
    z = F.silu((F.linear(nh, params["out_gate.down_h.weight"]) + F.linear(nd, params["out_gate.down_d.weight"])) * 0.25)
    gl = F.linear(z, params["out_gate.up.weight"]) + params["out_gate.bias"].unsqueeze(0)
    g = torch.sigmoid(gl)
    return h_cur_sub + g * diff, {"g_mean": float(g.detach().mean().item()), "g_max": float(g.detach().max().item())}


def forward_global_review_sparse(h_start, h_end, caches, trig_idx_list, frozen, params, k_iters=1, use_checkpoint=True):
    """Differentiable Pass-2 Read-Only Global Review on sparse `trig_idx_list` ONLY -> (logits [N, V], stats)."""
    rs, re, eps = frozen["loop_start"], frozen["loop_end"], frozen["eps"]
    dev = frozen["dev_loop"]
    t_len = h_start.shape[0]
    trig_idx_t = torch.tensor(trig_idx_list, device=dev, dtype=torch.long)
    j_pos = torch.arange(t_len, device=dev, dtype=torch.long).unsqueeze(0)
    causal_mask = (j_pos <= trig_idx_t.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # [1, 1, N, T]

    # Pre-extract per-GDN-layer exact Pass-1 states S_t once (compact FP16; reused across k_iters & checkpoints!)
    gdn_extracted = {}
    for il in range(rs, re):
        if caches[il]["is_recurrent"]:
            gdn_extracted[il] = extract_gdn_states_at_indices(caches[il], trig_idx_list)

    h_s_sub = h_start.to(dev, dtype=torch.float32)[trig_idx_t]
    h_cur = h_end[trig_idx_t].float()
    g_stats = {"g_mean": 0.0, "g_max": 0.0}

    for _ in range(k_iters):
        h_rev = apply_fb_cond(h_s_sub, h_cur, params, eps)
        for il in range(rs, re):
            lw = frozen["layers"][il]
            aa, ab = params[f"layers.{il}.attn_lora_a"], params[f"layers.{il}.attn_lora_b"]
            ma, mb = params[f"layers.{il}.mlp_lora_a"], params[f"layers.{il}.mlp_lora_b"]
            sa, sm = params[f"layers.{il}.attn_scale"], params[f"layers.{il}.mlp_scale"]
            if lw["is_recurrent"]:
                s_f16, c_prev = gdn_extracted[il]

                def _gdn_step(x, _aa, _ab, _ma, _mb, _sa, _sm, _lw=lw, _sf=s_f16, _cp=c_prev):
                    hn, sub = qo.hc_mix(x, _lw["attn_hc"], eps)
                    d1 = gdn_readonly_review_layer(sub, _lw, _sf, _cp, eps) + F.linear(F.linear(sub, _aa), _ab)
                    x = qo.hc_combine(x, d1, hn, _lw["attn_hc"], _sa)
                    hn2, sub2 = qo.hc_mix(x, _lw["mlp_hc"], eps)
                    d2 = qo.moe_layer_forward(sub2, _lw) + F.linear(F.linear(sub2, _ma), _mb)
                    return qo.hc_combine(x, d2, hn2, _lw["mlp_hc"], _sm)

                h_rev = checkpoint(_gdn_step, h_rev, aa, ab, ma, mb, sa, sm, use_reentrant=False) if use_checkpoint else _gdn_step(h_rev, aa, ab, ma, mb, sa, sm)
            else:
                kf, vf = caches[il]["k_fp16"], caches[il]["v_fp16"]

                def _qsa_step(x, _aa, _ab, _ma, _mb, _sa, _sm, _lw=lw, _kf=kf, _vf=vf):
                    hn, sub = qo.hc_mix(x, _lw["attn_hc"], eps)
                    d1 = qsa_readonly_review_layer(sub, _lw, _kf, _vf, trig_idx_t, causal_mask, eps) + F.linear(F.linear(sub, _aa), _ab)
                    x = qo.hc_combine(x, d1, hn, _lw["attn_hc"], _sa)
                    hn2, sub2 = qo.hc_mix(x, _lw["mlp_hc"], eps)
                    d2 = qo.moe_layer_forward(sub2, _lw) + F.linear(F.linear(sub2, _ma), _mb)
                    return qo.hc_combine(x, d2, hn2, _lw["mlp_hc"], _sm)

                h_rev = checkpoint(_qsa_step, h_rev, aa, ab, ma, mb, sa, sm, use_reentrant=False) if use_checkpoint else _qsa_step(h_rev, aa, ab, ma, mb, sa, sm)

        h_cur, g_stats = apply_out_gate(h_cur, h_rev, params, eps)

    _, h_sub = qo.hc_mix(h_cur, frozen["mixer"], eps)
    logits = qo.linear_f16(h_sub, frozen["lm_head"])
    return logits, g_stats
