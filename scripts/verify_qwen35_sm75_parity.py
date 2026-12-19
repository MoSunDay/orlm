#!/usr/bin/env python3
"""Verify PyTorch vs ORLM numerical & greedy-generation parity for Qwen3.5 on sm_75.

Pure-functional (zero `class`, <= 250 lines). Asserts:
  - 100% first-token (top-1) alignment across decode (M<=9) & prefill (M>9) prompts
  - 100% 32-step greedy alignment (`--no-mtp` & `--check-mtp`) with zero NaN/Inf
  - Logits cosine drift `1 - cos < max_cos_err` (1e-3) + FP8-KV-matched diff audit.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

DEFAULT_PROMPTS: Tuple[str, ...] = (
    "The capital of France is",
    "中国的首都是",
    "Solve step by step: A train travels at 60 km/h for 2 hours and then at 90 km/h for 3 hours. What is the total distance traveled?",
)


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify PyTorch vs ORLM parity for Qwen3.5 on sm_75.")
    p.add_argument("--model", required=True, help="Path to HF Safetensors model dir")
    p.add_argument("--orlm-bin", required=True, help="Path to compiled orlm binary")
    p.add_argument("--prompts", nargs="*", default=list(DEFAULT_PROMPTS))
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--max-cos-err", type=float, default=1e-3)
    p.add_argument("--max-fp8kv-cos-err", type=float, default=2e-4)
    p.add_argument("--max-clean-abs", type=float, default=0.35)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--check-mtp", action="store_true")
    p.add_argument("--out-json", default="")
    return p.parse_args(argv)


def read_text_cfg(model_dir: Path) -> Dict[str, Any]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    return dict(cfg.get("text_config", cfg))


def fp8_e4m3_roundtrip(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 448.0).clamp(min=1e-7).half().float()
    return (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale


def run_pytorch_references(
    model_dir: Path, prompts: List[str], max_tokens: int, device: str, n_kv: int, head_dim: int
) -> List[Dict[str, Any]]:
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.float32).to(device)
    model.eval()
    stop_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in stop_ids:
        stop_ids.append(im_end)

    refs: List[Dict[str, Any]] = []
    with torch.no_grad():
        for prompt in prompts:
            ids = tok.encode(prompt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits_clean = model(input_ids=inp, use_cache=False).logits[0, -1].detach().float().cpu().numpy()
            gen = model.generate(
                input_ids=inp, max_new_tokens=max_tokens, do_sample=False,
                eos_token_id=stop_ids, pad_token_id=tok.eos_token_id,
            )
            trimmed: List[int] = []
            for tid in gen[0, len(ids) :].detach().cpu().tolist():
                if tid in stop_ids:
                    break
                trimmed.append(int(tid))
            refs.append({
                "prompt": prompt, "prompt_ids": [int(x) for x in ids],
                "pt_logits": logits_clean.astype(np.float32), "pt_top1": int(np.argmax(logits_clean)),
                "pt_gen_text": tok.decode(trimmed, skip_special_tokens=False),
            })

        hooks = [
            layer.self_attn.v_proj.register_forward_hook(
                lambda _m, _i, out: fp8_e4m3_roundtrip(out.view(out.shape[0], out.shape[1], n_kv, head_dim)).view(out.shape)
            )
            for layer in model.model.language_model.layers if hasattr(layer, "self_attn")
        ]
        try:
            for ref in refs:
                inp = torch.tensor([ref["prompt_ids"]], dtype=torch.long, device=device)
                ref["pt_fp8kv_logits"] = model(input_ids=inp, use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float32)
        finally:
            for h in hooks:
                h.remove()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return refs


def run_orlm_logits(
    orlm_bin: Path, model_dir: Path, num_layers: int, token_ids: List[int], gpu: int
) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="orlm_parity_") as td:
        tmp = Path(td)
        in_bin, out_bin, logits_bin = tmp / "in.bin", tmp / "out.bin", tmp / "logits.bin"
        buf = bytearray(struct.pack("<II", 1, len(token_ids)))
        for tid in token_ids:
            buf.extend(struct.pack("<i", int(tid)))
        in_bin.write_bytes(bytes(buf))
        cmd = [
            str(orlm_bin), "dump-hidden", "-m", str(model_dir), "--gpu", str(gpu),
            "--dump-layer", str(num_layers), "--dump-in", str(in_bin), "--dump-out", str(out_bin),
            "--dump-ref-logits", str(logits_bin), "--bf16-lm-head", "--no-mtp", "--no-vision", "--no-cuda-graph",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"orlm dump-hidden failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        return np.frombuffer(logits_bin.read_bytes(), dtype=np.float32).copy()


def run_orlm_verify(
    orlm_bin: Path, model_dir: Path, prompt: str, max_tokens: int, gpu: int, with_mtp: bool
) -> Dict[str, Any]:
    cmd = [
        str(orlm_bin), "verify", "-m", str(model_dir), "--gpu", str(gpu),
        "-p", prompt, "-n", str(max_tokens), "--bf16-lm-head", "--no-vision",
    ]
    if not with_mtp:
        cmd.append("--no-mtp")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"orlm verify failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    combined = proc.stderr + "\n" + proc.stdout
    m_out = re.search(
        r"Output \((\d+) tok\): (.*?)\nPrefill:\s*[\d.]+ ms \(([\d.]+) tok/s\) \| Decode:\s*[\d.]+ ms \(([\d.]+) tok/s\)",
        combined, flags=re.DOTALL,
    )
    if not m_out:
        raise RuntimeError(f"Failed to parse orlm verify output:\n{combined}")
    return {"n_tokens": int(m_out.group(1)), "text": m_out.group(2), "prefill_tps": float(m_out.group(3)), "decode_tps": float(m_out.group(4))}


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0.0 else 0.0


def evaluate_case(
    ref: Dict[str, Any], orlm_logits: np.ndarray, orlm_gen: Dict[str, Any],
    orlm_mtp: Optional[Dict[str, Any]], max_cos_err: float, max_fp8kv_cos_err: float, max_clean_abs: float,
) -> Dict[str, Any]:
    pt_l, fp8_l = ref["pt_logits"], ref["pt_fp8kv_logits"]
    if orlm_logits.shape != pt_l.shape or not bool(np.isfinite(orlm_logits).all()):
        raise AssertionError("Invalid shape or non-finite values in ORLM logits")
    diff_clean, diff_fp8kv = np.abs(pt_l - orlm_logits), np.abs(fp8_l - orlm_logits)
    cos_clean, cos_fp8kv = cosine_sim(pt_l, orlm_logits), cosine_sim(fp8_l, orlm_logits)
    orlm_top1 = int(np.argmax(orlm_logits))
    top1_match = orlm_top1 == int(ref["pt_top1"])
    greedy_match = orlm_gen["text"] == ref["pt_gen_text"]
    mtp_match = True if orlm_mtp is None else (orlm_mtp["text"] == orlm_gen["text"])
    clean_cos_err, fp8kv_cos_err = 1.0 - cos_clean, 1.0 - cos_fp8kv
    clean_max = float(np.max(diff_clean))
    return {
        "prompt": ref["prompt"], "prompt_len": len(ref["prompt_ids"]),
        "pt_top1": int(ref["pt_top1"]), "orlm_top1": orlm_top1, "top1_match": top1_match,
        "clean_max_abs_diff": clean_max, "clean_mean_abs_diff": float(np.mean(diff_clean)),
        "clean_cos_err": clean_cos_err, "fp8kv_max_abs_diff": float(np.max(diff_fp8kv)),
        "fp8kv_mean_abs_diff": float(np.mean(diff_fp8kv)), "fp8kv_cos_err": fp8kv_cos_err,
        "greedy_tokens": int(orlm_gen["n_tokens"]), "greedy_match": greedy_match, "mtp_match": mtp_match,
        "decode_tps": float(orlm_gen["decode_tps"]), "mtp_decode_tps": float(orlm_mtp["decode_tps"]) if orlm_mtp else 0.0,
        "pt_gen_text": ref["pt_gen_text"], "orlm_gen_text": orlm_gen["text"],
        "passed": top1_match and greedy_match and mtp_match and (clean_cos_err < max_cos_err) and (fp8kv_cos_err < max_fp8kv_cos_err) and (clean_max < max_clean_abs),
    }


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    model_dir, orlm_bin = Path(args.model), Path(args.orlm_bin)
    tc = read_text_cfg(model_dir)
    refs = run_pytorch_references(
        model_dir, list(args.prompts), args.max_tokens, args.device,
        int(tc["num_key_value_heads"]), int(tc["head_dim"]),
    )

    results: List[Dict[str, Any]] = []
    for ref in refs:
        orlm_logits = run_orlm_logits(orlm_bin, model_dir, int(tc["num_hidden_layers"]), ref["prompt_ids"], args.gpu)
        orlm_gen = run_orlm_verify(orlm_bin, model_dir, ref["prompt"], args.max_tokens, args.gpu, False)
        orlm_mtp = run_orlm_verify(orlm_bin, model_dir, ref["prompt"], args.max_tokens, args.gpu, True) if args.check_mtp else None
        res = evaluate_case(ref, orlm_logits, orlm_gen, orlm_mtp, args.max_cos_err, args.max_fp8kv_cos_err, args.max_clean_abs)
        results.append(res)
        tag = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{tag}] len={res['prompt_len']:2d} top1={res['orlm_top1']}/{res['pt_top1']} "
            f"cos_err={res['clean_cos_err']:.2e} clean_max={res['clean_max_abs_diff']:.4f} "
            f"fp8kv_max={res['fp8kv_max_abs_diff']:.4f} greedy={res['greedy_match']} "
            f"mtp={res['mtp_match']} dec={res['decode_tps']:.1f} mtp_dec={res['mtp_decode_tps']:.1f} tok/s"
        )
        if not res["greedy_match"]:
            print(f"  PT  : {res['pt_gen_text']!r}\n  ORLM: {res['orlm_gen_text']!r}")

    all_passed = all(r["passed"] for r in results)
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps({"model": str(model_dir), "all_passed": all_passed, "cases": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"SUMMARY: {sum(1 for r in results if r['passed'])}/{len(results)} passed (all_passed={all_passed})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
