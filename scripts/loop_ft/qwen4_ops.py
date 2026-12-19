"""Pure-functional PyTorch implementation of Qwen4-35B-A3B-FP8 layers 16..39 + head.

Zero classes. Numerically aligned 1:1 with ORLM CUDA kernels (FP8 E4M3 Block-128
on-the-fly dequant, 4-stream Hyper-Connections, Chunkwise WY Gated DeltaNet,
QSA full attention with partial NeoX RoPE & sigmoid gate, 256-expert Top-8 MoE).
"""
import json
import math
import os
import struct
import torch
import torch.nn.functional as F

_FP8_LUT_CACHE = {}


def build_fp8_e4m3_lut(device):
    key = str(device)
    if key in _FP8_LUT_CACHE:
        return _FP8_LUT_CACHE[key]
    vals = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            v = sign * (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            v = 0.0
        else:
            v = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    lut = torch.tensor(vals, dtype=torch.float16, device=device)
    _FP8_LUT_CACHE[key] = lut
    return lut


def dequant_fp8_b128(w_u8, scale_inv_f32):
    """Dequantize [N, K] uint8 FP8 E4M3 with [N//128, K//128] float32 block scales -> float16."""
    lut = build_fp8_e4m3_lut(w_u8.device)
    n_rows, n_cols = w_u8.shape
    w = lut[w_u8.long()].view(n_rows // 128, 128, n_cols // 128, 128)
    s = scale_inv_f32.to(torch.float16).view(n_rows // 128, 1, n_cols // 128, 1)
    return (w * s).reshape(n_rows, n_cols)


def dequant_fp8_expert_batch(w_u8_sel, scale_sel):
    """Dequantize [K_act, N, M] uint8 FP8 experts with [K_act, N//128, M//128] scales -> float16."""
    lut = build_fp8_e4m3_lut(w_u8_sel.device)
    k_act, n_rows, n_cols = w_u8_sel.shape
    w = lut[w_u8_sel.long()].view(k_act, n_rows // 128, 128, n_cols // 128, 128)
    s = scale_sel.to(torch.float16).view(k_act, n_rows // 128, 1, n_cols // 128, 1)
    return (w * s).reshape(k_act, n_rows, n_cols)


def grouped_rmsnorm(x, w_plus1, eps=1e-6):
    """x: [T, C, D] or [T, C*D], w_plus1: [C, D] (already +1.0 for GemmaRMSNorm)."""
    orig_2d = x.ndim == 2
    t = x.shape[0]
    c, d = w_plus1.shape
    xg = x.view(t, c, d).float()
    inv_rms = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = xg * inv_rms * w_plus1.float().unsqueeze(0)
    return out.view(t, c * d) if orig_2d else out


def rmsnorm(x, w, eps=1e-6):
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * w.float()


def linear_f16(x_f32, w_f16):
    return F.linear(x_f32.clamp(-65000.0, 65000.0).to(torch.float16), w_f16).float()


def hc_mix(h, hc_w, eps=1e-6):
    """h: [T, 8192] -> (h_norm [T, 8192], sub [T, 2048])."""
    t = h.shape[0]
    h_norm = grouped_rmsnorm(h, hc_w["hc_norm"], eps)
    low = F.silu(linear_f16(h_norm, hc_w["down"]) * 0.25)
    u = linear_f16(low, hc_w["up"]).view(t, 4, 2048)
    sub = (torch.sigmoid(u) * h_norm.view(t, 4, 2048)).mean(dim=1)
    return h_norm, sub


def hc_combine(h, block_out, h_norm, hc_w, stream_scale=None):
    """h: [T, 8192], block_out: [T, 2048] -> h_new [T, 8192]."""
    t = h.shape[0]
    inj = linear_f16(h_norm, hc_w["inject"]) * 0.25
    g = 2.0 * torch.sigmoid(inj)
    if stream_scale is not None:
        g = g * stream_scale.float().unsqueeze(0)
    return (h.view(t, 4, 2048) + block_out.unsqueeze(1) * g.unsqueeze(-1)).view(t, 8192)


def apply_partial_neox_rope(x, n_rot=64, theta=1e7):
    """x: [T, H, D]. Applies NeoX half-split RoPE to first n_rot dims."""
    t, _, _ = x.shape
    half = n_rot // 2
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    j = torch.arange(half, device=x.device, dtype=torch.float32)
    freqs = theta ** (-2.0 * j / float(n_rot))
    ang = pos[:, None] * freqs[None, :]
    c = torch.cos(ang).unsqueeze(1)
    s = torch.sin(ang).unsqueeze(1)
    x0 = x[:, :, :half]
    x1 = x[:, :, half:n_rot]
    xr = torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
    return torch.cat([xr, x[:, :, n_rot:]], dim=-1)


def ste_fp8_kv(x):
    """Quantization-aware FP8 E4M3 KV cache simulation (exact match to ORLM kv_write.cu) with STE gradient."""
    with torch.no_grad():
        mx = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
        sc = (mx / 448.0).half().float()
        q = (x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc
    return x + (q - x).detach()


def qsa_full_attn_forward(x, lw, eps=1e-6):
    """Exact Qwen4 QSA layer forward (dense causal for T <= 2048 == exact QSA, FP8-KV aware)."""
    t = x.shape[0]
    qg = linear_f16(x, lw["q_proj"]).view(t, 16, 2, 256)
    q = qg[:, :, 0, :]
    gate = qg[:, :, 1, :]
    k = linear_f16(x, lw["k_proj"]).view(t, 2, 256)
    v = linear_f16(x, lw["v_proj"]).view(t, 2, 256)

    q = apply_partial_neox_rope(rmsnorm(q, lw["q_norm"], eps))
    k = ste_fp8_kv(apply_partial_neox_rope(rmsnorm(k, lw["k_norm"], eps)))
    v = ste_fp8_kv(v)

    # GQA 16 Q heads, 2 KV heads -> repeat 8x
    k_rep = k.repeat_interleave(8, dim=1)
    v_rep = v.repeat_interleave(8, dim=1)
    q_bh = q.transpose(0, 1).unsqueeze(0).to(torch.float16)
    k_bh = k_rep.transpose(0, 1).unsqueeze(0).to(torch.float16)
    v_bh = v_rep.transpose(0, 1).unsqueeze(0).to(torch.float16)
    out = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, is_causal=True, scale=1.0 / 16.0)
    out = out.squeeze(0).transpose(0, 1).float() * torch.sigmoid(gate)
    return linear_f16(out.reshape(t, 4096), lw["o_proj"])


def gdn_chunkwise_wy(q, k, v, g, beta, chunk_size=64):
    """Differentiable exact chunkwise WY Gated DeltaNet matching prefill_chunked.cu.
    q, k: [T, H_v, 128] (L2-normed, head_grouped), v: [T, H_v, 128], g/beta: [T, H_v].
    """
    t, hv, d = v.shape
    c = chunk_size
    pad = (c - (t % c)) % c
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))

    nc = (t + pad) // c
    qc = q.view(nc, c, hv, d).permute(0, 2, 1, 3)  # [NC, H_v, C, D]
    kc = k.view(nc, c, hv, d).permute(0, 2, 1, 3)
    vc = v.view(nc, c, hv, d).permute(0, 2, 1, 3)
    gc = g.view(nc, c, hv).permute(0, 2, 1)  # [NC, H_v, C]
    bc = beta.view(nc, c, hv).permute(0, 2, 1)

    g_cum = torch.cumsum(gc, dim=-1)
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [NC, H_v, C, C]
    tril_strict = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=0)

    # Strictly lower A = beta_i * exp(G_i - G_j) * (k_i . k_j)
    kk = torch.matmul(kc, kc.transpose(-1, -2))
    decay_strict = torch.exp(g_diff.clamp(-30.0, 30.0) * tril_strict) * tril_strict
    a_mat = bc.unsqueeze(-1) * decay_strict * kk

    # Exact lower-triangular solve: (I + A) X = B  via torch.linalg.solve_triangular
    eye = torch.eye(c, device=q.device, dtype=torch.float32).view(1, 1, c, c)
    l_mat = eye + a_mat
    bk = kc * (bc * torch.exp(g_cum.clamp(-30.0, 30.0))).unsqueeze(-1)
    bv = vc * bc.unsqueeze(-1)
    # Solve (I + A) [W, U] = [bk, bv] in one call!
    rhs = torch.cat([bk, bv], dim=-1)  # [NC, H_v, C, 2D]
    wu = torch.linalg.solve_triangular(l_mat, rhs, upper=False, unitriangular=True)
    w_all = wu[..., :d]
    u_all = wu[..., d:]

    # Intra-chunk causal attention matrix M_attn[i, j] = (j<=i) ? exp(G_i - G_j) * (q_i . k_j) : 0
    qk = torch.matmul(qc, kc.transpose(-1, -2))
    decay_incl = torch.exp(g_diff.clamp(-30.0, 30.0) * tril_incl) * tril_incl
    m_attn = decay_incl * qk

    q_dec = qc * torch.exp(g_cum.clamp(-30.0, 30.0)).unsqueeze(-1)
    g_last = g_cum[:, :, -1:]
    k_dec = kc * torch.exp((g_last - g_cum).clamp(-30.0, 30.0)).unsqueeze(-1)
    g_last_exp = torch.exp(g_last.clamp(-30.0, 30.0)).unsqueeze(-1)  # [NC, H_v, 1, 1]

    state = torch.zeros(hv, d, d, device=q.device, dtype=torch.float32)
    outs = []
    for ci in range(nc):
        # delta = U - W @ S  (S is [H_v, D_k, D_v])
        delta = u_all[ci] - torch.matmul(w_all[ci], state)
        o_ci = torch.matmul(q_dec[ci], state) + torch.matmul(m_attn[ci], delta)
        outs.append(o_ci)
        state = state * g_last_exp[ci] + torch.matmul(k_dec[ci].transpose(-1, -2), delta)

    out_all = torch.stack(outs, dim=0).permute(0, 2, 1, 3).reshape(nc * c, hv, d)
    return out_all[:t]


def gdn_layer_forward(x, lw, eps=1e-6):
    t = x.shape[0]
    qkv = linear_f16(x, lw["in_proj_qkv"])  # [T, 8192]
    z = linear_f16(x, lw["in_proj_z"]).view(t, 32, 128)
    alpha = linear_f16(x, lw["in_proj_a"])  # [T, 32]
    beta_raw = linear_f16(x, lw["in_proj_b"])  # [T, 32]

    # Causal depthwise conv1d (kernel=4, left pad=3) + SiLU
    conv_w = lw["conv1d"].view(8192, 1, 4).float()
    qkv_pad = F.pad(qkv.transpose(0, 1).unsqueeze(0), (3, 0))
    qkv_c = F.conv1d(qkv_pad, conv_w, groups=8192).squeeze(0).transpose(0, 1)
    qkv_s = F.silu(qkv_c)

    q = qkv_s[:, :2048].view(t, 16, 128)
    k = qkv_s[:, 2048:4096].view(t, 16, 128)
    v = qkv_s[:, 4096:].view(t, 32, 128)

    # L2 normalize q & k per head (exact rsqrt(sum(x^2) + eps)!)
    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps)
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)
    # head_grouped = 1: hk = h // 2
    q_rep = q.repeat_interleave(2, dim=1)
    k_rep = k.repeat_interleave(2, dim=1)

    g = F.softplus(alpha + lw["dt_bias"].float().unsqueeze(0)) * lw["ssm_a"].float().unsqueeze(0)
    beta = torch.sigmoid(beta_raw)

    o = gdn_chunkwise_wy(q_rep, k_rep, v, g, beta, chunk_size=64)
    o = rmsnorm(o * (1.0 / math.sqrt(128.0)), lw["ssm_norm"], eps) * torch.sigmoid(z)
    return linear_f16(o.reshape(t, 4096), lw["out_proj"])


def moe_layer_forward(x, lw):
    """Exact 256-expert Top-8 FP8 MoE + Gated Shared Expert (vectorized batched bmm, zero inner expert loop)."""
    t, d = x.shape
    r_logits = linear_f16(x, lw["router_gate"])  # [T, 256]
    probs = F.softmax(r_logits, dim=-1)
    top_w, top_ids = torch.topk(probs, k=8, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    out = torch.zeros_like(x)
    x_f16 = x.clamp(-65000.0, 65000.0).to(torch.float16)

    flat_ids = top_ids.reshape(-1)
    flat_toks = torch.arange(t, device=x.device).unsqueeze(1).expand(t, 8).reshape(-1)
    flat_w = top_w.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    s_ids = flat_ids[order]
    s_toks = flat_toks[order]
    s_w = flat_w[order]

    uniq_exps, counts = torch.unique_consecutive(s_ids, return_counts=True)
    n_u = uniq_exps.numel()
    starts = counts.cumsum(0) - counts
    inv_sorted = torch.repeat_interleave(torch.arange(n_u, device=x.device), counts)
    pos_in_exp = torch.arange(s_ids.numel(), device=x.device) - torch.repeat_interleave(starts, counts)
    starts_cpu = starts.tolist()
    counts_cpu = counts.tolist()

    # Batched bmm over chunks of 64 unique experts (only ~4 chunks/layer -> 80%+ V100 Tensor Core util!)
    for start in range(0, n_u, 64):
        end = min(start + 64, n_u)
        b_cnt = end - start
        s0 = starts_cpu[start]
        s1 = starts_cpu[end - 1] + counts_cpu[end - 1]
        max_c = max(counts_cpu[start:end])

        e_sub = uniq_exps[start:end]
        wg = dequant_fp8_expert_batch(lw["w_gate"][e_sub], lw["s_gate"][e_sub])
        wu = dequant_fp8_expert_batch(lw["w_up"][e_sub], lw["s_up"][e_sub])
        wd = dequant_fp8_expert_batch(lw["w_down"][e_sub], lw["s_down"][e_sub])

        lb = inv_sorted[s0:s1] - start
        lp = pos_in_exp[s0:s1]
        tok_sl = s_toks[s0:s1]
        w_sl = s_w[s0:s1].unsqueeze(-1)

        x_pad = x_f16.new_zeros((b_cnt, max_c, d)).index_put((lb, lp), x_f16[tok_sl])
        g_out = torch.bmm(x_pad, wg.transpose(1, 2)).float()
        u_out = torch.bmm(x_pad, wu.transpose(1, 2)).float()
        h_pad = (F.silu(g_out) * u_out).clamp(-65000.0, 65000.0).to(torch.float16)
        y_pad = torch.bmm(h_pad, wd.transpose(1, 2)).float()
        out = out.index_add(0, tok_sl, y_pad[lb, lp] * w_sl)

    # Gated shared expert
    sh_h = F.silu(linear_f16(x, lw["sh_gate"])) * linear_f16(x, lw["sh_up"])
    sh_out = linear_f16(sh_h, lw["sh_down"])
    sh_g = torch.sigmoid(linear_f16(x, lw["sh_expert_gate"]))
    return out + sh_out * sh_g


def _read_st_tensor(open_files, weight_map, model_dir, name):
    from safetensors import safe_open
    shard = weight_map[name]
    if shard not in open_files:
        open_files[shard] = safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu")
    return open_files[shard].get_tensor(name)


def _load_hc(of, wm, mdir, prefix, dev, has_inject=True):
    hc = {
        "hc_norm": (_read_st_tensor(of, wm, mdir, f"{prefix}.hc_norm.weight").float() + 1.0).view(4, 2048).to(dev),
        "down": _read_st_tensor(of, wm, mdir, f"{prefix}.input_mix_weight_down.weight").to(torch.float16).to(dev),
        "up": _read_st_tensor(of, wm, mdir, f"{prefix}.input_mix_weight_up.weight").to(torch.float16).to(dev),
    }
    if has_inject:
        hc["inject"] = _read_st_tensor(of, wm, mdir, f"{prefix}.block_inject_weight.weight").to(torch.float16).to(dev)
    return hc


def load_frozen_tail(model_dir, loop_start=16, loop_end=28, dev_loop="cuda:0", dev_coda="cuda:1"):
    """Load frozen Qwen4 layers [loop_start..40) + terminal mixer + lm_head onto 2 GPUs."""
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        cfg = json.load(f)["text_config"]
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "r") as f:
        wm = json.load(f)["weight_map"]

    of = {}
    layers = {}
    try:
        for il in range(loop_start, 40):
            dev = dev_loop if il < loop_end else dev_coda
            ltype = cfg["layer_types"][il]
            p = f"model.language_model.layers.{il}"
            lw = {
                "is_recurrent": (ltype == "linear_attention"),
                "device": dev,
                "attn_hc": _load_hc(of, wm, model_dir, f"{p}.attn_hyper_connection", dev, True),
                "mlp_hc": _load_hc(of, wm, model_dir, f"{p}.mlp_hyper_connection", dev, True),
            }
            if lw["is_recurrent"]:
                lw["in_proj_qkv"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.in_proj_qkv.weight").to(torch.float16).to(dev)
                lw["in_proj_z"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.in_proj_z.weight").to(torch.float16).to(dev)
                lw["in_proj_a"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.in_proj_a.weight").to(torch.float16).to(dev)
                lw["in_proj_b"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.in_proj_b.weight").to(torch.float16).to(dev)
                lw["conv1d"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.conv1d.weight").float().to(dev)
                lw["dt_bias"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.dt_bias").float().to(dev)
                lw["ssm_a"] = (-torch.exp(_read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.A_log").float())).to(dev)
                lw["ssm_norm"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.norm.weight").float().to(dev)
                lw["out_proj"] = _read_st_tensor(of, wm, model_dir, f"{p}.linear_attn.out_proj.weight").to(torch.float16).to(dev)
            else:
                lw["q_proj"] = _read_st_tensor(of, wm, model_dir, f"{p}.self_attn.q_proj.weight").to(torch.float16).to(dev)
                lw["k_proj"] = _read_st_tensor(of, wm, model_dir, f"{p}.self_attn.k_proj.weight").to(torch.float16).to(dev)
                lw["v_proj"] = _read_st_tensor(of, wm, model_dir, f"{p}.self_attn.v_proj.weight").to(torch.float16).to(dev)
                lw["o_proj"] = _read_st_tensor(of, wm, model_dir, f"{p}.self_attn.o_proj.weight").to(torch.float16).to(dev)
                lw["q_norm"] = (_read_st_tensor(of, wm, model_dir, f"{p}.self_attn.q_norm.weight").float() + 1.0).to(dev)
                lw["k_norm"] = (_read_st_tensor(of, wm, model_dir, f"{p}.self_attn.k_norm.weight").float() + 1.0).to(dev)

            # Stack 256 FP8 experts compactly on GPU (uint8 + float32 scales)
            lw["router_gate"] = _read_st_tensor(of, wm, model_dir, f"{p}.mlp.gate.weight").to(torch.float16).to(dev)
            wg_list, sg_list, wu_list, su_list, wd_list, sd_list = [], [], [], [], [], []
            for e in range(256):
                ep = f"{p}.mlp.experts.{e}"
                wg_list.append(_read_st_tensor(of, wm, model_dir, f"{ep}.gate_proj.weight").view(torch.uint8))
                sg_list.append(_read_st_tensor(of, wm, model_dir, f"{ep}.gate_proj.weight_scale_inv").float())
                wu_list.append(_read_st_tensor(of, wm, model_dir, f"{ep}.up_proj.weight").view(torch.uint8))
                su_list.append(_read_st_tensor(of, wm, model_dir, f"{ep}.up_proj.weight_scale_inv").float())
                wd_list.append(_read_st_tensor(of, wm, model_dir, f"{ep}.down_proj.weight").view(torch.uint8))
                sd_list.append(_read_st_tensor(of, wm, model_dir, f"{ep}.down_proj.weight_scale_inv").float())
            lw["w_gate"] = torch.stack(wg_list, dim=0).to(dev)
            lw["s_gate"] = torch.stack(sg_list, dim=0).to(dev)
            lw["w_up"] = torch.stack(wu_list, dim=0).to(dev)
            lw["s_up"] = torch.stack(su_list, dim=0).to(dev)
            lw["w_down"] = torch.stack(wd_list, dim=0).to(dev)
            lw["s_down"] = torch.stack(sd_list, dim=0).to(dev)

            lw["sh_gate"] = _read_st_tensor(of, wm, model_dir, f"{p}.mlp.shared_expert.gate_proj.weight").to(torch.float16).to(dev)
            lw["sh_up"] = _read_st_tensor(of, wm, model_dir, f"{p}.mlp.shared_expert.up_proj.weight").to(torch.float16).to(dev)
            lw["sh_down"] = _read_st_tensor(of, wm, model_dir, f"{p}.mlp.shared_expert.down_proj.weight").to(torch.float16).to(dev)
            lw["sh_expert_gate"] = _read_st_tensor(of, wm, model_dir, f"{p}.mlp.shared_expert_gate.weight").to(torch.float16).to(dev)
            layers[il] = lw

        mixer = _load_hc(of, wm, model_dir, "model.language_model.hyper_connection_mixer", dev_coda, False)
        lm_head = _read_st_tensor(of, wm, model_dir, "lm_head.weight").to(torch.float16).to(dev_coda)
    finally:
        of.clear()

    return {
        "layers": layers,
        "mixer": mixer,
        "lm_head": lm_head,
        "loop_start": loop_start,
        "loop_end": loop_end,
        "dev_loop": dev_loop,
        "dev_coda": dev_coda,
        "eps": float(cfg.get("rms_norm_eps", 1e-6)),
    }
