"""Pure-functional parameter init & safetensors I/O for Global Context Review Loop.
Zero classes. 1:1 aligned with ORLM global_loop_weights.zig."""
import math
import torch
from safetensors.torch import load_file, save_file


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
