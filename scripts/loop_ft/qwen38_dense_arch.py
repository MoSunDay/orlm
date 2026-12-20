"""Pure-functional PyTorch Dense Qwen3.8-27B-FP8 [48..64) Global Context Review Architecture.

Zero classes. Strictly <= 400 lines.
1:1 numerically aligned with ORLM global_loop.zig + global_loop_dense.zig + decode.cu + loop_gate.cu:
  - hidden_size=5120, intermediate_size=17408, hc_count=1, eps=1e-6
  - GDN layers (12/16): h_k=16, h_v=48, d_state=128, conv_dim=10240, gdn_head_grouped=1, SiLU gate
  - Full Attn layers (4/16): n_q=24, n_kv=4, head_dim=256, partial NeoX RoPE (64, theta=1e7), sigmoid gate
  - Keeps FP8 Block-128 weights compact on GPU (~6.5 GB) and dequantizes on-the-fly for 0-OOM V100 training!
"""
import json
import math
import os
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open

import qwen4_ops as qo
import global_loop_arch as gla


def _load_st_tensor(model_dir, wmap, name, device, dtype=None):
    fpath = os.path.join(model_dir, wmap[name])
    with safe_open(fpath, framework="pt", device="cpu") as f:
        t = f.get_tensor(name)
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t.to(device=device, non_blocking=True)


def _load_linear_spec(model_dir, wmap, prefix, device):
    w_name = f"{prefix}.weight"
    s_name = f"{prefix}.weight_scale_inv"
    if s_name in wmap:
        w = _load_st_tensor(model_dir, wmap, w_name, device).view(torch.uint8)
        s = _load_st_tensor(model_dir, wmap, s_name, device, dtype=torch.float32)
        return {"fp8": True, "w": w, "s": s}
    w = _load_st_tensor(model_dir, wmap, w_name, device, dtype=torch.float16)
    return {"fp8": False, "w": w}


def linear_spec(x_f32, spec):
    w_f16 = qo.dequant_fp8_b128(spec["w"], spec["s"]) if spec["fp8"] else spec["w"]
    return qo.linear_f16(x_f32, w_f16)


def load_frozen_qwen38_tail(model_dir, review_start=48, review_end=64, device="cuda:0"):
    cfg = json.load(open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    layer_types = tc["layer_types"]
    eps = float(tc.get("rms_norm_eps", 1e-6))
    wmap = json.load(open(os.path.join(model_dir, "model.safetensors.index.json"), "r", encoding="utf-8"))["weight_map"]

    layers = {}
    for il in range(review_start, review_end):
        p = f"model.language_model.layers.{il}"
        is_recr = (layer_types[il] == "linear_attention")
        lw = {
            "is_recurrent": is_recr,
            "attn_norm": _load_st_tensor(model_dir, wmap, f"{p}.input_layernorm.weight", device, torch.float32) + 1.0,
            "post_attn_norm": _load_st_tensor(model_dir, wmap, f"{p}.post_attention_layernorm.weight", device, torch.float32) + 1.0,
            "gate_proj": _load_linear_spec(model_dir, wmap, f"{p}.mlp.gate_proj", device),
            "up_proj": _load_linear_spec(model_dir, wmap, f"{p}.mlp.up_proj", device),
            "down_proj": _load_linear_spec(model_dir, wmap, f"{p}.mlp.down_proj", device),
        }
        if is_recr:
            lw["in_proj_qkv"] = _load_linear_spec(model_dir, wmap, f"{p}.linear_attn.in_proj_qkv", device)
            lw["in_proj_z"] = _load_linear_spec(model_dir, wmap, f"{p}.linear_attn.in_proj_z", device)
            lw["in_proj_a"] = _load_linear_spec(model_dir, wmap, f"{p}.linear_attn.in_proj_a", device)
            lw["in_proj_b"] = _load_linear_spec(model_dir, wmap, f"{p}.linear_attn.in_proj_b", device)
            lw["out_proj"] = _load_linear_spec(model_dir, wmap, f"{p}.linear_attn.out_proj", device)
            lw["conv1d"] = _load_st_tensor(model_dir, wmap, f"{p}.linear_attn.conv1d.weight", device, torch.float32)
            lw["dt_bias"] = _load_st_tensor(model_dir, wmap, f"{p}.linear_attn.dt_bias", device, torch.float32)
            a_log = _load_st_tensor(model_dir, wmap, f"{p}.linear_attn.A_log", device, torch.float32)
            lw["ssm_a"] = -torch.exp(a_log)
            lw["ssm_norm"] = _load_st_tensor(model_dir, wmap, f"{p}.linear_attn.norm.weight", device, torch.float32)
        else:
            lw["q_proj"] = _load_linear_spec(model_dir, wmap, f"{p}.self_attn.q_proj", device)
            lw["k_proj"] = _load_linear_spec(model_dir, wmap, f"{p}.self_attn.k_proj", device)
            lw["v_proj"] = _load_linear_spec(model_dir, wmap, f"{p}.self_attn.v_proj", device)
            lw["o_proj"] = _load_linear_spec(model_dir, wmap, f"{p}.self_attn.o_proj", device)
            lw["q_norm"] = _load_st_tensor(model_dir, wmap, f"{p}.self_attn.q_norm.weight", device, torch.float32) + 1.0
            lw["k_norm"] = _load_st_tensor(model_dir, wmap, f"{p}.self_attn.k_norm.weight", device, torch.float32) + 1.0
        layers[il] = lw

    out_norm = _load_st_tensor(model_dir, wmap, "model.language_model.norm.weight", device, torch.float32) + 1.0
    lm_head = _load_st_tensor(model_dir, wmap, "lm_head.weight", device, torch.float16)
    print(
        f"[Qwen3.8 Tail] Loaded layers [{review_start}..{review_end}) ({len(layers)}L) + out_norm + lm_head "
        f"| VRAM={torch.cuda.memory_allocated(device)/(1024**3):.2f} GB",
        flush=True,
    )
    return {
        "loop_start": review_start,
        "loop_end": review_end,
        "hidden_size": int(tc["hidden_size"]),
        "eps": eps,
        "dev_loop": device,
        "layers": layers,
        "out_norm": out_norm,
        "lm_head": lm_head,
    }


def dense_ffn_forward(x_norm, lw):
    g = linear_spec(x_norm, lw["gate_proj"])
    u = linear_spec(x_norm, lw["up_proj"])
    return linear_spec(F.silu(g) * u, lw["down_proj"])


@torch.no_grad()
def forward_pass1_and_cache_q38(h_start, frozen):
    """Frozen Pass-1 [review_start..review_end) -> (h_end [T,5120], base_logits [T,V], caches)."""
    rs, re, eps = frozen["loop_start"], frozen["loop_end"], frozen["eps"]
    dev = frozen["dev_loop"]
    h = h_start.to(dev, dtype=torch.float32)
    t = h.shape[0]
    caches = {}

    for il in range(rs, re):
        lw = frozen["layers"][il]
        sub = qo.rmsnorm(h, lw["attn_norm"], eps)
        if lw["is_recurrent"]:
            qkv = linear_spec(sub, lw["in_proj_qkv"])
            z = linear_spec(sub, lw["in_proj_z"]).view(t, 48, 128)
            alpha = linear_spec(sub, lw["in_proj_a"])
            beta_raw = linear_spec(sub, lw["in_proj_b"])

            conv_w = lw["conv1d"].view(10240, 1, 4).float()
            qkv_pad = F.pad(qkv.transpose(0, 1).unsqueeze(0), (3, 0))
            qkv_s = F.silu(F.conv1d(qkv_pad, conv_w, groups=10240).squeeze(0).transpose(0, 1))

            q = qkv_s[:, :2048].view(t, 16, 128)
            k = qkv_s[:, 2048:4096].view(t, 16, 128)
            v = qkv_s[:, 4096:].view(t, 48, 128)
            q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps)
            k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)
            q_rep = q.repeat_interleave(3, dim=1)
            k_rep = k.repeat_interleave(3, dim=1)
            g = F.softplus(alpha + lw["dt_bias"].float().unsqueeze(0)) * lw["ssm_a"].float().unsqueeze(0)
            beta = torch.sigmoid(beta_raw)

            o = qo.gdn_chunkwise_wy(q_rep, k_rep, v, g, beta, chunk_size=64)
            o = qo.rmsnorm(o * (1.0 / math.sqrt(128.0)), lw["ssm_norm"], eps) * F.silu(z)
            delta = linear_spec(o.reshape(t, 6144), lw["out_proj"])
            caches[il] = {
                "is_recurrent": True,
                "qkv_1": qkv.to(torch.float16),
                "k_rep": k_rep.to(torch.float16),
                "v": v.to(torch.float16),
                "g": g.to(torch.float16),
                "beta": beta.to(torch.float16),
            }
        else:
            qg = linear_spec(sub, lw["q_proj"]).view(t, 24, 2, 256)
            q, gate = qg[:, :, 0, :], qg[:, :, 1, :]
            k = linear_spec(sub, lw["k_proj"]).view(t, 4, 256)
            v = linear_spec(sub, lw["v_proj"]).view(t, 4, 256)
            q = qo.apply_partial_neox_rope(qo.rmsnorm(q, lw["q_norm"], eps))
            k = qo.ste_fp8_kv(qo.apply_partial_neox_rope(qo.rmsnorm(k, lw["k_norm"], eps)))
            v = qo.ste_fp8_kv(v)
            k_rep = k.repeat_interleave(6, dim=1)
            v_rep = v.repeat_interleave(6, dim=1)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0).to(torch.float16),
                k_rep.transpose(0, 1).unsqueeze(0).to(torch.float16),
                v_rep.transpose(0, 1).unsqueeze(0).to(torch.float16),
                is_causal=True,
                scale=1.0 / 16.0,
            )
            out = out.squeeze(0).transpose(0, 1).float() * torch.sigmoid(gate)
            delta = linear_spec(out.reshape(t, 6144), lw["o_proj"])
            caches[il] = {"is_recurrent": False, "k_fp16": k.to(torch.float16), "v_fp16": v.to(torch.float16)}

        h = h + delta
        x2 = qo.rmsnorm(h, lw["post_attn_norm"], eps)
        h = h + dense_ffn_forward(x2, lw)

    h_norm_out = qo.rmsnorm(h, frozen["out_norm"], eps)
    base_logits = torch.empty((t, frozen["lm_head"].shape[0]), device=dev, dtype=torch.float16)
    for s0 in range(0, t, 512):
        base_logits[s0 : s0 + 512] = F.linear(
            h_norm_out[s0 : s0 + 512].clamp(-65000.0, 65000.0).to(torch.float16), frozen["lm_head"]
        )
    return h, base_logits, caches


@torch.no_grad()
def extract_gdn_states_at_indices_q38(cache, trig_idx_list):
    """Exact post-Pass-1 GDN states S_t [N_trig, 48, 128, 128] & conv taps [N_trig, 3, 10240]."""
    k_rep = cache["k_rep"].float()
    v_all = cache["v"].float()
    g_all = cache["g"].float()
    b_all = cache["beta"].float()
    qkv_1 = cache["qkv_1"].float()
    t_len, hv, d = v_all.shape
    dev = v_all.device
    n_trig = len(trig_idx_list)

    conv_prev = torch.zeros(n_trig, 3, 10240, device=dev, dtype=torch.float32)
    idx_t = torch.tensor(trig_idx_list, device=dev, dtype=torch.long)
    for slot, off in enumerate((-2, -1, 0)):
        pos = idx_t + off
        valid = pos >= 0
        if valid.any():
            conv_prev[valid, slot] = qkv_1[pos[valid]]

    c = 64
    by_chunk = {}
    for out_i, pos_i in enumerate(trig_idx_list):
        by_chunk.setdefault(pos_i // c, []).append((pos_i % c, out_i))
    max_chunk = max(by_chunk.keys())
    need_len = min(t_len, (max_chunk + 1) * c)
    pad = (c - (need_len % c)) % c
    nc = (need_len + pad) // c

    kc = F.pad(k_rep[:need_len], (0, 0, 0, 0, 0, pad)).view(nc, c, hv, d).permute(0, 2, 1, 3)
    vc = F.pad(v_all[:need_len], (0, 0, 0, 0, 0, pad)).view(nc, c, hv, d).permute(0, 2, 1, 3)
    gc = F.pad(g_all[:need_len], (0, 0, 0, pad)).view(nc, c, hv).permute(0, 2, 1)
    bc = F.pad(b_all[:need_len], (0, 0, 0, pad)).view(nc, c, hv).permute(0, 2, 1)
    g_cum = torch.cumsum(gc, dim=-1)
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    tril_s = torch.tril(torch.ones(c, c, device=dev, dtype=torch.bool), diagonal=-1)
    eye_c = torch.eye(c, device=dev, dtype=torch.float32)

    # Batch WY precomputation across all chunks (exact lower-triangular inverse -> exact for any prefix 0..m!)
    decay_all = torch.exp(g_diff.clamp(max=0.0)) * tril_s
    a_all = torch.matmul(kc, kc.transpose(-1, -2)) * decay_all * bc.unsqueeze(-1)
    rhs_all = eye_c.view(1, 1, c, c).expand(nc, hv, c, c)
    t_all = torch.linalg.solve_triangular(eye_c.view(1, 1, c, c) + a_all, rhs_all, upper=False)
    w_all = torch.matmul(t_all, kc * (bc * torch.exp(g_cum)).unsqueeze(-1))
    u_all = torch.matmul(t_all, vc * bc.unsqueeze(-1))

    s_out = torch.empty(n_trig, hv, d, d, device=dev, dtype=torch.float16)
    s_cur = torch.zeros(hv, d, d, device=dev, dtype=torch.float32)

    for ci in range(nc):
        k_i, gc_i = kc[ci], g_cum[ci]
        v_new = u_all[ci] - torch.bmm(w_all[ci], s_cur)
        if ci in by_chunk:
            local_map = {}
            for loc_t, out_i in by_chunk[ci]:
                local_map.setdefault(loc_t, []).append(out_i)
            for loc_t, ois in local_map.items():
                m = loc_t + 1
                gm = gc_i[:, loc_t]
                k_dm = k_i[:, :m, :] * torch.exp((gm.unsqueeze(-1) - gc_i[:, :m]).clamp(max=0.0)).unsqueeze(-1)
                s_m = (s_cur * torch.exp(gm).view(hv, 1, 1) + torch.bmm(k_dm.transpose(-1, -2), v_new[:, :m, :])).to(torch.float16)
                for oi in ois:
                    s_out[oi] = s_m
        g_last = gc_i[:, -1]
        k_dec = k_i * torch.exp((g_last.unsqueeze(-1) - gc_i).clamp(max=0.0)).unsqueeze(-1)
        s_cur = s_cur * torch.exp(g_last).view(hv, 1, 1) + torch.bmm(k_dec.transpose(-1, -2), v_new)
    return s_out, conv_prev


def _apply_lora_bf16(x_f32, wa, wb):
    return F.linear(F.linear(x_f32, wa.to(torch.bfloat16).float()), wb.to(torch.bfloat16).float())


def _feedback_cond_q38(h_start, h_end, params, eps=1e-6):
    # hc_count = 1 -> inv_hc = 1.0, exact match to global_loop.zig applyFeedbackCond!
    ns = qo.rmsnorm(h_start, params["fb_cond.norm_start.weight"], eps)
    ne = qo.rmsnorm(h_end, params["fb_cond.norm_end.weight"], eps)
    low = F.silu(
        F.linear(ns, params["fb_cond.down_start.weight"].to(torch.bfloat16).float())
        + F.linear(ne, params["fb_cond.down_end.weight"].to(torch.bfloat16).float())
    )
    delta = F.linear(low, params["fb_cond.up.weight"].to(torch.bfloat16).float())
    return h_start * params["fb_cond.stream_scale"].float()[0] + delta


def _out_gate_q38(h_cur, h_cand, params, eps=1e-6):
    diff = h_cand - h_cur
    nh = qo.rmsnorm(h_cur, params["out_gate.norm_h.weight"], eps)
    nd = qo.rmsnorm(diff, params["out_gate.norm_d.weight"], eps)
    low = F.silu(
        F.linear(nh, params["out_gate.down_h.weight"].to(torch.bfloat16).float())
        + F.linear(nd, params["out_gate.down_d.weight"].to(torch.bfloat16).float())
    )
    gl = F.linear(low, params["out_gate.up.weight"].to(torch.bfloat16).float()) + params["out_gate.bias"].float()
    g = torch.sigmoid(gl)
    return h_cur + g * diff, g


def _review_layer_q38(h, lw, cache, trig_idx_list, pos_t, il, params, eps, prompt_len=0, gdn_snap=None):
    sub = qo.rmsnorm(h, lw["attn_norm"], eps)
    n = h.shape[0]
    if lw["is_recurrent"]:
        s_prev, conv_prev = gdn_snap if gdn_snap is not None else extract_gdn_states_at_indices_q38(cache, trig_idx_list)
        qkv = linear_spec(sub, lw["in_proj_qkv"])
        z = linear_spec(sub, lw["in_proj_z"]).view(n, 48, 128)
        alpha = linear_spec(sub, lw["in_proj_a"])
        beta_raw = linear_spec(sub, lw["in_proj_b"])

        cw = lw["conv1d"].view(10240, 4).float()
        conv_acc = (
            conv_prev[:, 0] * cw[:, 0]
            + conv_prev[:, 1] * cw[:, 1]
            + conv_prev[:, 2] * cw[:, 2]
            + qkv * cw[:, 3]
        )
        qkv_s = F.silu(conv_acc)
        q = qkv_s[:, :2048].view(n, 16, 128)
        k = qkv_s[:, 2048:4096].view(n, 16, 128)
        v = qkv_s[:, 4096:].view(n, 48, 128)
        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps)
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)
        q_rep = q.repeat_interleave(3, dim=1)
        k_rep = k.repeat_interleave(3, dim=1)
        g = F.softplus(alpha + lw["dt_bias"].float().unsqueeze(0)) * lw["ssm_a"].float().unsqueeze(0)
        beta = torch.sigmoid(beta_raw)

        s_dec = s_prev.float() * torch.exp(g).view(n, 48, 1, 1)
        kv_t = torch.einsum("nhd,nhde->nhe", k_rep, s_dec)
        upd = (v - kv_t) * beta.unsqueeze(-1)
        s_new = s_dec + torch.einsum("nhd,nhe->nhde", k_rep, upd)
        o = torch.einsum("nhd,nhde->nhe", q_rep, s_new)
        o = qo.rmsnorm(o * (1.0 / math.sqrt(128.0)), lw["ssm_norm"], eps) * F.silu(z)
        delta = linear_spec(o.reshape(n, 6144), lw["out_proj"])
    else:
        qg = linear_spec(sub, lw["q_proj"]).view(n, 24, 2, 256)
        q, gate = qg[:, :, 0, :], qg[:, :, 1, :]
        q = gla.apply_partial_neox_rope_at_pos(qo.rmsnorm(q, lw["q_norm"], eps), pos_t)
        k_all = cache["k_fp16"].float()
        v_all = cache["v_fp16"].float()
        t_len = k_all.shape[0]
        k_rep = k_all.repeat_interleave(6, dim=1)
        v_rep = v_all.repeat_interleave(6, dim=1)
        scores = torch.einsum("nhd,thd->nht", q, k_rep) * (1.0 / 16.0)
        pb_key = f"layers.{il}.prompt_bias"
        if prompt_len > 0 and pb_key in params:
            p_mask = (torch.arange(t_len, device=h.device) < prompt_len).to(scores.dtype).view(1, 1, t_len)
            scores = scores + p_mask * params[pb_key].float().view(1, 24, 1)
        mask = torch.arange(t_len, device=h.device).unsqueeze(0) <= pos_t.unsqueeze(1)
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e4)
        attn_w = torch.softmax(scores, dim=-1)
        out = torch.einsum("nht,thd->nhd", attn_w, v_rep) * torch.sigmoid(gate)
        delta = linear_spec(out.reshape(n, 6144), lw["o_proj"])

    delta = delta + _apply_lora_bf16(sub, params[f"layers.{il}.attn_lora_a"], params[f"layers.{il}.attn_lora_b"])
    h = h + delta * params[f"layers.{il}.attn_scale"].float()[0]

    x2 = qo.rmsnorm(h, lw["post_attn_norm"], eps)
    delta2 = dense_ffn_forward(x2, lw)
    delta2 = delta2 + _apply_lora_bf16(x2, params[f"layers.{il}.mlp_lora_a"], params[f"layers.{il}.mlp_lora_b"])
    h = h + delta2 * params[f"layers.{il}.mlp_scale"].float()[0]
    return h


def forward_global_review_sparse_q38(
    h_start, h_end, caches, trig_idx_list, frozen, params, k_iters=1, use_checkpoint=True, prompt_len=0
):
    rs, re, eps = frozen["loop_start"], frozen["loop_end"], frozen["eps"]
    dev = frozen["dev_loop"]
    idx_t = torch.tensor(trig_idx_list, device=dev, dtype=torch.long)
    hs_sub = h_start.to(dev, dtype=torch.float32)[idx_t]
    h_cur = h_end[idx_t]
    g_last = None

    for _ in range(k_iters):
        h = _feedback_cond_q38(hs_sub, h_cur, params, eps)
        for il in range(rs, re):
            lw = frozen["layers"][il]
            if use_checkpoint and h.requires_grad:
                keys = [f"layers.{il}.{s}" for s in ("attn_lora_a", "attn_lora_b", "mlp_lora_a", "mlp_lora_b", "attn_scale", "mlp_scale")]
                pb_key = f"layers.{il}.prompt_bias"
                if (not lw["is_recurrent"]) and pb_key in params:
                    keys.append(pb_key)
                def _fn(h_in, *p_vals, _il=il, _lw=lw, _c=caches[il], _ks=keys):
                    loc_p = dict(zip(_ks, p_vals))
                    return _review_layer_q38(h_in, _lw, _c, trig_idx_list, idx_t, _il, loc_p, eps, prompt_len, None)

                h = checkpoint(_fn, h, *[params[k] for k in keys], use_reentrant=False)
            else:
                h = _review_layer_q38(h, lw, caches[il], trig_idx_list, idx_t, il, params, eps, prompt_len)
        h_cur, g_last = _out_gate_q38(h_cur, h, params, eps)

    h_out_norm = qo.rmsnorm(h_cur, frozen["out_norm"], eps)
    logits = qo.linear_f16(h_out_norm, frozen["lm_head"])
    g_stats = {"g_mean": float(g_last.detach().mean().item()), "g_max": float(g_last.detach().max().item())}
    return logits, g_stats
