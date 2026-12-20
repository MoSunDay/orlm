"""Pure-functional GLM-5.4 Loop Transformer architecture & Safetensors exporter.

Zero classes. Implements the exact math of `cuda/qwen4/loop_gate.cu` and
`src/model/loop_block.zig`:
  - Pass-0 Gated Progressive Update (initialized near identity, bias=+5.0)
  - Pass-1 Entry Conditioning
  - Per-layer Pass-1 LoRA (r=16) + Per-stream residual scale
  - Pass-1 Per-Token Gated Progressive Update (initialized conservative, bias=-4.0)
"""
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_file

import qwen4_ops as qo


def _param(tensor):
    return tensor.detach().clone().requires_grad_(True)


def init_loop_params(
    loop_start=16,
    loop_end=28,
    hc_dim=8192,
    hc_count=4,
    hidden_size=2048,
    gate_rank=128,
    lora_rank=16,
    device="cuda:0",
    seed=42,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale_dn = 1.0 / math.sqrt(float(hc_dim))
    scale_la = 1.0 / math.sqrt(float(hidden_size))

    def randn_mat(r, c, std):
        return _param((torch.randn(r, c, generator=gen) * std).to(device=device, dtype=torch.float32))

    p = {
        # GLM-5.4 Pass-0 progressive gate (bias=+5.0 -> sigmoid ≈ 0.9933 identity start)
        "pass0_gate.norm.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "pass0_gate.down.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "pass0_gate.up.weight": _param(torch.zeros(hc_dim, gate_rank, device=device, dtype=torch.float32)),
        "pass0_gate.bias": _param(torch.full((hc_dim,), 5.0, device=device, dtype=torch.float32)),
        # Pass-1 entry conditioning (identity start)
        "pass1_entry.norm.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "pass1_entry.down.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "pass1_entry.up.weight": _param(torch.zeros(hc_dim, gate_rank, device=device, dtype=torch.float32)),
        "pass1_entry.stream_scale": _param(torch.ones(hc_count, device=device, dtype=torch.float32)),
        # GLM-5.4 Pass-1 per-token progressive output gate (bias=-4.0 -> sigmoid ≈ 0.018 conservative start!)
        "pass1_gate.norm_h.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "pass1_gate.norm_d.weight": _param(torch.ones(hc_dim, device=device, dtype=torch.float32)),
        "pass1_gate.down_h.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "pass1_gate.down_d.weight": randn_mat(gate_rank, hc_dim, scale_dn),
        "pass1_gate.up.weight": _param(torch.zeros(hc_dim, gate_rank, device=device, dtype=torch.float32)),
        "pass1_gate.bias": _param(torch.full((hc_dim,), -4.0, device=device, dtype=torch.float32)),
    }

    for il in range(loop_start, loop_end):
        p[f"layers.{il}.attn_lora_a"] = randn_mat(lora_rank, hidden_size, scale_la)
        p[f"layers.{il}.attn_lora_b"] = _param(torch.zeros(hidden_size, lora_rank, device=device, dtype=torch.float32))
        p[f"layers.{il}.mlp_lora_a"] = randn_mat(lora_rank, hidden_size, scale_la)
        p[f"layers.{il}.mlp_lora_b"] = _param(torch.zeros(hidden_size, lora_rank, device=device, dtype=torch.float32))
        p[f"layers.{il}.attn_scale"] = _param(torch.ones(hc_count, device=device, dtype=torch.float32))
        p[f"layers.{il}.mlp_scale"] = _param(torch.ones(hc_count, device=device, dtype=torch.float32))

    return p


def run_frozen_layer(h, lw, eps, pass1_params=None):
    h_norm, sub = qo.hc_mix(h, lw["attn_hc"], eps)
    if lw["is_recurrent"]:
        delta = qo.gdn_layer_forward(sub, lw, eps)
    else:
        delta = qo.qsa_full_attn_forward(sub, lw, eps)

    if pass1_params is not None:
        mid = F.linear(sub, pass1_params["attn_lora_a"])
        delta = delta + F.linear(mid, pass1_params["attn_lora_b"])
        h = qo.hc_combine(h, delta, h_norm, lw["attn_hc"], pass1_params["attn_scale"])
    else:
        h = qo.hc_combine(h, delta, h_norm, lw["attn_hc"], None)

    h_norm2, sub2 = qo.hc_mix(h, lw["mlp_hc"], eps)
    delta2 = qo.moe_layer_forward(sub2, lw)
    if pass1_params is not None:
        mid2 = F.linear(sub2, pass1_params["mlp_lora_a"])
        delta2 = delta2 + F.linear(mid2, pass1_params["mlp_lora_b"])
        h = qo.hc_combine(h, delta2, h_norm2, lw["mlp_hc"], pass1_params["mlp_scale"])
    else:
        h = qo.hc_combine(h, delta2, h_norm2, lw["mlp_hc"], None)
    return h


def apply_pass0_gate(h0, h_cand, params, eps=1e-6):
    hn = qo.grouped_rmsnorm(h_cand, params["pass0_gate.norm.weight"].view(4, 2048), eps)
    low = F.silu(F.linear(hn, params["pass0_gate.down.weight"]) * 0.25)
    gl = F.linear(low, params["pass0_gate.up.weight"]) + params["pass0_gate.bias"].unsqueeze(0)
    g = torch.sigmoid(gl)
    return h0 + g * (h_cand - h0), g.detach().mean().item()


def apply_pass1_entry(h1, params, eps=1e-6):
    t = h1.shape[0]
    hn = qo.grouped_rmsnorm(h1, params["pass1_entry.norm.weight"].view(4, 2048), eps)
    low = F.silu(F.linear(hn, params["pass1_entry.down.weight"]) * 0.25)
    delta = F.linear(low, params["pass1_entry.up.weight"])
    ss = params["pass1_entry.stream_scale"].view(1, 4, 1)
    return (h1.view(t, 4, 2048) * ss).view(t, 8192) + delta


def apply_pass1_gate(h1, h_cand, params, eps=1e-6):
    diff = h_cand - h1
    nh = qo.grouped_rmsnorm(h1, params["pass1_gate.norm_h.weight"].view(4, 2048), eps)
    nd = qo.grouped_rmsnorm(diff, params["pass1_gate.norm_d.weight"].view(4, 2048), eps)
    low = F.silu((F.linear(nh, params["pass1_gate.down_h.weight"]) + F.linear(nd, params["pass1_gate.down_d.weight"])) * 0.25)
    gl = F.linear(low, params["pass1_gate.up.weight"]) + params["pass1_gate.bias"].unsqueeze(0)
    g = torch.sigmoid(gl)
    h_out = h1 + g * diff
    stats = {
        "g1_mean": float(g.detach().mean().item()),
        "g1_std": float(g.detach().std().item()),
        "g1_max": float(g.detach().max().item()),
    }
    return h_out, stats


def forward_base_tail(h16, frozen):
    """Base non-loop forward (layers 16..39 -> mixer -> lm_head) under no_grad for parity & KL anchor."""
    ls, le, eps = frozen["loop_start"], frozen["loop_end"], frozen["eps"]
    h = h16.to(frozen["dev_loop"], dtype=torch.float32)
    for il in range(ls, le):
        h = run_frozen_layer(h, frozen["layers"][il], eps, None)
    # Route cross-GPU hop via host RAM (or no-op when single-GPU) to avoid PCIe P2P DMAR IOMMU faults!
    if frozen["dev_loop"] != frozen["dev_coda"]:
        h = h.to("cpu").to(frozen["dev_coda"])
    for il in range(le, 40):
        h = run_frozen_layer(h, frozen["layers"][il], eps, None)
    _, h_sub = qo.hc_mix(h, frozen["mixer"], eps)
    logits = qo.linear_f16(h_sub, frozen["lm_head"])
    return logits


def forward_loop_tail(h16, frozen, params, use_checkpoint=True):
    """Differentiable GLM-5.4 2-Pass Loop + Coda forward pass."""
    ls, le, eps = frozen["loop_start"], frozen["loop_end"], frozen["eps"]
    h0 = h16.to(frozen["dev_loop"], dtype=torch.float32)

    # Pass 0: layers [ls..le) (base weights; frozen so no_grad produces exact h_cand0 fast!)
    with torch.no_grad():
        h_cand0 = h0
        for il in range(ls, le):
            h_cand0 = run_frozen_layer(h_cand0, frozen["layers"][il], eps, None)

    h1, g0_mean = apply_pass0_gate(h0, h_cand0, params, eps)
    h_p1 = apply_pass1_entry(h1, params, eps)

    # Pass 1: layers [ls..le) with Pass-1 LoRA + per-stream scale (gradient checkpointed!)
    for il in range(ls, le):
        lw = frozen["layers"][il]
        la_a = params[f"layers.{il}.attn_lora_a"]
        la_b = params[f"layers.{il}.attn_lora_b"]
        lm_a = params[f"layers.{il}.mlp_lora_a"]
        lm_b = params[f"layers.{il}.mlp_lora_b"]
        ascl = params[f"layers.{il}.attn_scale"]
        mscl = params[f"layers.{il}.mlp_scale"]

        def _p1_fn(x_in, aa, ab, ma, mb, s_a, s_m, _lw=lw):
            return run_frozen_layer(
                x_in,
                _lw,
                eps,
                {
                    "attn_lora_a": aa,
                    "attn_lora_b": ab,
                    "mlp_lora_a": ma,
                    "mlp_lora_b": mb,
                    "attn_scale": s_a,
                    "mlp_scale": s_m,
                },
            )

        if use_checkpoint:
            h_p1 = checkpoint(_p1_fn, h_p1, la_a, la_b, lm_a, lm_b, ascl, mscl, use_reentrant=False)
        else:
            h_p1 = _p1_fn(h_p1, la_a, la_b, lm_a, lm_b, ascl, mscl)

    h2, g1_stats = apply_pass1_gate(h1, h_p1, params, eps)
    g1_stats["g0_mean"] = g0_mean

    # Coda: layers [le..40) on dev_coda (bounce via CPU if multi-GPU; zero-copy if single-GPU!)
    hc = h2 if frozen["dev_loop"] == frozen["dev_coda"] else h2.to("cpu").to(frozen["dev_coda"])
    for il in range(le, 40):
        lw = frozen["layers"][il]

        def _coda_fn(x_in, _lw=lw):
            return run_frozen_layer(x_in, _lw, eps, None)

        if use_checkpoint:
            hc = checkpoint(_coda_fn, hc, use_reentrant=False)
        else:
            hc = _coda_fn(hc)

    _, h_sub = qo.hc_mix(hc, frozen["mixer"], eps)
    logits = qo.linear_f16(h_sub, frozen["lm_head"])
    return logits, g1_stats


def save_loop_safetensors(params, path, loop_start=16, loop_end=28, gate_rank=128, lora_rank=16):
    """Save in exact F32 / BF16 layout expected by ORLM `src/model/loop_block.zig`."""
    bf16_suffixes = (".down.weight", ".up.weight", ".down_h.weight", ".down_d.weight", "_lora_a", "_lora_b")
    out = {}
    for k, v in params.items():
        t = v.detach().cpu().contiguous()
        if any(k.endswith(suf) for suf in bf16_suffixes):
            out[k] = t.to(torch.bfloat16)
        else:
            out[k] = t.to(torch.float32)
    meta = {
        "loop_start": str(loop_start),
        "loop_end": str(loop_end),
        "loop_iters": "2",
        "gate_rank": str(gate_rank),
        "lora_rank": str(lora_rank),
        "architecture": "qwen4_glm54_loop_ft",
    }
    save_file(out, path, metadata=meta)
