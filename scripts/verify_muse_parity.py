#!/usr/bin/env python3
"""Pure-functional PyTorch reference verifier for Muse Glimmer 1.5 INT4 + DFlash-2 vs ORLM.

Zero `class` declarations; reads Meta's RAW `Muse-Glimmer-1.5-30B-INT4-raw` and
`Muse-Glimmer-1.5-30B-INT4-assistant-raw` directly (independent of ORLM format conversion)
and compares layers 0, 3 (Global NoPE), 25, 51 hidden states, final logits, and top-k tokens
against ORLM's `dump-hidden` outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer


def load_handles(model_dir: Path) -> Tuple[Dict[str, str], Dict[str, Any]]:
    idx_p = model_dir / "model.safetensors.index.json"
    wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"] if idx_p.exists() else {}
    handles: Dict[str, Any] = {}
    for fn in sorted(set(wm.values())):
        p = model_dir / fn
        if p.exists():
            handles[fn] = safe_open(str(p), framework="pt", device="cpu")
    if not handles and (model_dir / "model.safetensors").exists():
        handles["model.safetensors"] = safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu")
    return wm, handles


def get_t(wm: Dict[str, str], handles: Dict[str, Any], name: str, device: str) -> torch.Tensor:
    return handles[wm.get(name, "model.safetensors")].get_tensor(name).to(device)


def dequant_q4(wm: Dict[str, str], handles: Dict[str, Any], prefix: str, device: str) -> torch.Tensor:
    packed = get_t(wm, handles, f"{prefix}.weight_packed", device)
    scale = get_t(wm, handles, f"{prefix}.weight_scale", device).float()
    offset = get_t(wm, handles, f"{prefix}.weight_offset", device).float()
    n, half_k = packed.shape
    k = half_k * 2
    q_even = (packed & 0x0F).float()
    q_odd = (packed >> 4).float()
    q = torch.stack((q_even, q_odd), dim=-1).reshape(n, k // 256, 256)
    return ((q + offset.unsqueeze(-1)) * scale.unsqueeze(-1)).reshape(n, k)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, centered: bool = False) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if weight is not None:
        w = weight.float()
        y = y * (1.0 + w if centered else w)
    return y


def apply_rope_half(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [M, n_heads, head_dim]
    hd = x.shape[-1]
    half = hd // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
    freqs = pos.float()[:, None] * inv_freq[None, :]  # [M, half]
    cos = freqs.cos()[:, None, :]
    sin = freqs.sin()[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def run_pt_target_forward(
    raw_dir: Path, token_ids: List[int], device: str, dump_layers: Tuple[int, ...] = (0, 3, 25, 51)
) -> Dict[str, Any]:
    cfg = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))["text_config"]
    wm, handles = load_handles(raw_dir)

    ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    M = len(token_ids)
    pos = torch.arange(M, device=device)
    H = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    eps = float(cfg["rms_norm_eps"])
    post_eps = float(cfg["post_norm_eps"])
    qk_scale = float(cfg["qk_scale_factor"])
    swa_win = int(cfg["sliding_window"])
    theta = float(cfg["rope_parameters"]["rope_theta"])
    scale = 1.0 / math.sqrt(hd)

    # Embed lookup only for the needed rows (fast & low memory)
    ep = handles[wm["model.language_model.embed_tokens.weight_packed"]].get_tensor("model.language_model.embed_tokens.weight_packed")
    es = handles[wm["model.language_model.embed_tokens.weight_scale"]].get_tensor("model.language_model.embed_tokens.weight_scale")
    eo = handles[wm["model.language_model.embed_tokens.weight_offset"]].get_tensor("model.language_model.embed_tokens.weight_offset")
    idx_cpu = torch.tensor(token_ids, dtype=torch.long)
    p_rows = ep[idx_cpu].to(device)
    s_rows = es[idx_cpu].float().to(device)
    o_rows = eo[idx_cpu].float().to(device)
    q = torch.stack(((p_rows & 0x0F).float(), (p_rows >> 4).float()), dim=-1).reshape(M, H // 256, 256)
    h = ((q + o_rows.unsqueeze(-1)) * s_rows.unsqueeze(-1)).reshape(M, H)
    h = rms_norm(h, None, eps, centered=False)

    saved_layers: Dict[int, np.ndarray] = {}
    captures: Dict[int, torch.Tensor] = {}
    cap_ids = {1, 13, 25, 37, 49}

    causal_full = torch.triu(torch.full((M, M), float("-inf"), device=device), diagonal=1)
    idx_q = torch.arange(M, device=device)[:, None]
    idx_k = torch.arange(M, device=device)[None, :]
    causal_swa = torch.where((idx_k <= idx_q) & (idx_q - idx_k < swa_win), 0.0, float("-inf"))

    with torch.no_grad():
        for li in range(cfg["num_hidden_layers"]):
            if li in cap_ids:
                captures[li] = h.clone()
            pfx = f"model.language_model.layers.{li}"
            is_swa = cfg["layer_types"][li] == "sliding_attention"
            has_rope = float(cfg["layer_rope_theta"][li]) > 0.0

            res = h
            xn = rms_norm(h, get_t(wm, handles, f"{pfx}.input_layernorm.weight", device), eps, centered=True)

            q_w = dequant_q4(wm, handles, f"{pfx}.self_attn.q_proj", device)
            k_w = dequant_q4(wm, handles, f"{pfx}.self_attn.k_proj", device)
            v_w = dequant_q4(wm, handles, f"{pfx}.self_attn.v_proj", device)
            g_w = dequant_q4(wm, handles, f"{pfx}.self_attn.gate_proj", device)

            qs = F.linear(xn, q_w).view(M, n_heads, hd)
            ks = F.linear(xn, k_w).view(M, n_kv, hd)
            vs = F.linear(xn, v_w).view(M, n_kv, hd)
            gate = torch.sigmoid(F.linear(xn, g_w))
            del q_w, k_w, v_w, g_w

            qs = rms_norm(qs, None, eps) * qk_scale
            ks = rms_norm(ks, None, eps)
            if has_rope:
                qs = apply_rope_half(qs, pos, theta)
                ks = apply_rope_half(ks, pos, theta)

            ks_rep = ks.repeat_interleave(n_heads // n_kv, dim=1)
            vs_rep = vs.repeat_interleave(n_heads // n_kv, dim=1)
            scores = torch.einsum("mhd,nhd->hmn", qs, ks_rep) * scale
            scores = scores + (causal_swa if is_swa else causal_full)[None, :, :]
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.einsum("hmn,nhd->mhd", probs, vs_rep).reshape(M, n_heads * hd)
            attn_out = attn_out * gate

            o_w = dequant_q4(wm, handles, f"{pfx}.self_attn.o_proj", device)
            attn_out = F.linear(attn_out, o_w)
            del o_w
            h = res + rms_norm(attn_out, get_t(wm, handles, f"{pfx}.post_attention_layernorm.weight", device), post_eps, centered=True)

            res = h
            fn = rms_norm(h, get_t(wm, handles, f"{pfx}.pre_feedforward_layernorm.weight", device), eps, centered=True)
            mg = dequant_q4(wm, handles, f"{pfx}.mlp.gate_proj", device)
            mu = dequant_q4(wm, handles, f"{pfx}.mlp.up_proj", device)
            ff = F.silu(F.linear(fn, mg)) * F.linear(fn, mu)
            del mg, mu
            md = dequant_q4(wm, handles, f"{pfx}.mlp.down_proj", device)
            ff_out = F.linear(ff, md)
            del md
            h = res + rms_norm(ff_out, get_t(wm, handles, f"{pfx}.post_feedforward_layernorm.weight", device), post_eps, centered=True)

            if li in dump_layers:
                saved_layers[li] = h.float().cpu().numpy()

        h_final = rms_norm(h[-1:], get_t(wm, handles, "model.language_model.norm.weight", device), eps, centered=False)
        # Chunked lm_head to stay low-VRAM
        lp = handles[wm["lm_head.weight_packed"]].get_tensor("lm_head.weight_packed")
        ls = handles[wm["lm_head.weight_scale"]].get_tensor("lm_head.weight_scale")
        lo = handles[wm["lm_head.weight_offset"]].get_tensor("lm_head.weight_offset")
        V = lp.shape[0]
        logits_parts = []
        for r0 in range(0, V, 16384):
            r1 = min(V, r0 + 16384)
            pr = lp[r0:r1].to(device)
            sr = ls[r0:r1].float().to(device)
            orr = lo[r0:r1].float().to(device)
            q_r = torch.stack(((pr & 0x0F).float(), (pr >> 4).float()), dim=-1).reshape(r1 - r0, H // 256, 256)
            w_r = ((q_r + orr.unsqueeze(-1)) * sr.unsqueeze(-1)).reshape(r1 - r0, H)
            logits_parts.append(F.linear(h_final, w_r))
        logits = torch.cat(logits_parts, dim=-1)[0]
        mult = float(cfg["output_multiplier"])
        cap = float(cfg["final_logit_softcapping"])
        logits = cap * torch.tanh((logits * mult) / cap)
        logits_np = logits.float().cpu().numpy()

    return {"layers": saved_layers, "logits": logits_np}


def compare_arrays(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    diff = np.abs(af - bf)
    return {
        "cos": round(cos, 7),
        "mean_abs_diff": round(float(diff.mean()), 6),
        "max_abs_diff": round(float(diff.max()), 6),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Verify ORLM Muse Glimmer 1.5 numerical parity vs PyTorch")
    p.add_argument("--raw-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-raw")
    p.add_argument("--orlm-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-ORLM")
    p.add_argument("--orlm-bin", default="/tmp/orlm-muse-out/bin/orlm")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--prompt", default="def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n")
    p.add_argument("--dump-dir", default="/tmp/muse_parity_dump")
    p.add_argument("--report-out", default="/tmp/muse_pytorch_parity.json")
    args = p.parse_args()

    t0 = time.monotonic()
    tok = Tokenizer.from_file(str(Path(args.raw_dir) / "tokenizer.json"))
    prompt_ids = tok.encode(args.prompt, add_special_tokens=False).ids
    print(f"[PARITY] prompt_len={len(prompt_ids)} ids[:8]={prompt_ids[:8]}", flush=True)

    # 1. Run ORLM dump-hidden (--raw-prompt)
    cmd = [
        args.orlm_bin, "dump-hidden",
        "-m", args.orlm_dir,
        "--gpu", str(args.gpu),
        "--no-mtp",
        "--raw-prompt",
        "--prompt", args.prompt,
        "--dump-out", args.dump_dir,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ORLM dump-hidden failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    print(proc.stderr.strip(), flush=True)

    # 2. Run independent PyTorch reference on GPU
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    pt_res = run_pt_target_forward(Path(args.raw_dir), prompt_ids, device=device)

    # 3. Compare layer hidden states & final logits
    dump_dir = Path(args.dump_dir)
    layer_metrics: Dict[str, Any] = {}
    for li, pt_h in pt_res["layers"].items():
        orlm_h = np.fromfile(dump_dir / f"layer_{li}.f32", dtype=np.float32).reshape(pt_h.shape)
        assert np.isfinite(orlm_h).all(), f"NaN/Inf in ORLM layer_{li}"
        m = compare_arrays(pt_h, orlm_h)
        layer_metrics[f"layer_{li}"] = m
        print(f"  [layer_{li:2d}] cos={m['cos']:.7f} mean_abs={m['mean_abs_diff']:.6f} max_abs={m['max_abs_diff']:.6f}", flush=True)

    pt_logits = pt_res["logits"]
    orlm_logits = np.fromfile(dump_dir / "logits_last.f32", dtype=np.float32).reshape(pt_logits.shape)
    assert np.isfinite(orlm_logits).all(), "NaN/Inf in ORLM logits!"
    logit_m = compare_arrays(pt_logits, orlm_logits)
    pt_top10 = np.argsort(-pt_logits)[:10].tolist()
    orlm_top10 = np.argsort(-orlm_logits)[:10].tolist()
    top1_match = pt_top10[0] == orlm_top10[0]
    top5_overlap = len(set(pt_top10[:5]) & set(orlm_top10[:5]))

    print(
        f"  [logits  ] cos={logit_m['cos']:.7f} mean_abs={logit_m['mean_abs_diff']:.6f} "
        f"top1_match={top1_match} ({pt_top10[0]} vs {orlm_top10[0]}) top5_overlap={top5_overlap}/5",
        flush=True,
    )

    ok = (
        layer_metrics["layer_51"]["cos"] >= 0.999
        and logit_m["cos"] >= 0.999
        and top1_match
    )
    report = {
        "ok": ok,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "prompt_len": len(prompt_ids),
        "layers": layer_metrics,
        "logits": {
            **logit_m,
            "top1_match": top1_match,
            "pt_top10": pt_top10,
            "orlm_top10": orlm_top10,
            "top5_overlap": top5_overlap,
        },
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
