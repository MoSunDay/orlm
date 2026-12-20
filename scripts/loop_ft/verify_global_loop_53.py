#!/usr/bin/env python3
"""TODO 5.3 Verification:
1. Build two Round-2 [20..40) Global Context Loop test safetensors (pure functional, zero class):
   - identity_nonzero_r2.safetensors: random non-zero fb_cond + 20-layer LoRA, out_gate.up=0, bias=-40.0
     (forces 0-ULP identity output while exercising EVERY Pass-2 kernel with non-zero activations!).
   - active_dummy_r2.safetensors: small non-zero out_gate (bias=-4.0) for real sparse throughput gating.
2. Run Identity Gate Exactness Test (c=1 MTP-5 + c=4 batched + long-context >2048 QSA sparse) under
   --loop-force-all (100% token trigger!) vs Native Baseline -> assert 100% token-for-token match.
3. Run Throughput Gate on Easy/Hard sample + c=4 probe with calibrated default trigger.
"""
import argparse
import concurrent.futures
import json
import os
import time
import urllib.request
import numpy as np
import torch
from safetensors.torch import save_file


def make_global_loop_weights(
    out_path: str,
    review_start: int = 20,
    review_end: int = 40,
    hc_count: int = 4,
    hidden_size: int = 2048,
    gate_rank: int = 64,
    lora_rank: int = 32,
    identity_mode: bool = True,
    seed: int = 2026,
) -> dict:
    gen = torch.Generator().manual_seed(seed)
    hc_dim = hc_count * hidden_size
    tensors = {}

    # Global Feedback Conditioner: intentionally NON-ZERO even in identity mode so every layer sees perturbed H_rev!
    tensors["fb_cond.norm_start.weight"] = torch.ones(hc_dim, dtype=torch.float32)
    tensors["fb_cond.norm_end.weight"] = torch.ones(hc_dim, dtype=torch.float32)
    tensors["fb_cond.down_start.weight"] = (torch.randn(gate_rank, hc_dim, generator=gen) * 0.02).to(torch.bfloat16)
    tensors["fb_cond.down_end.weight"] = (torch.randn(gate_rank, hc_dim, generator=gen) * 0.02).to(torch.bfloat16)
    tensors["fb_cond.up.weight"] = (torch.randn(hc_dim, gate_rank, generator=gen) * 0.05).to(torch.bfloat16)
    tensors["fb_cond.stream_scale"] = torch.tensor([1.0, 0.95, 1.05, 0.98], dtype=torch.float32)

    # Output Gate: exact 0-ULP identity when identity_mode=True (up=0, bias=-40 => sigmoid=-40 => 4.2e-18 -> 0 ULP in F32)
    tensors["out_gate.norm_h.weight"] = torch.ones(hc_dim, dtype=torch.float32)
    tensors["out_gate.norm_d.weight"] = torch.ones(hc_dim, dtype=torch.float32)
    tensors["out_gate.down_h.weight"] = (torch.randn(gate_rank, hc_dim, generator=gen) * 0.02).to(torch.bfloat16)
    tensors["out_gate.down_d.weight"] = (torch.randn(gate_rank, hc_dim, generator=gen) * 0.02).to(torch.bfloat16)
    if identity_mode:
        tensors["out_gate.up.weight"] = torch.zeros(hc_dim, gate_rank, dtype=torch.bfloat16)
        tensors["out_gate.bias"] = torch.full((hc_dim,), -40.0, dtype=torch.float32)
    else:
        tensors["out_gate.up.weight"] = (torch.randn(hc_dim, gate_rank, generator=gen) * 0.005).to(torch.bfloat16)
        tensors["out_gate.bias"] = torch.full((hc_dim,), -4.0, dtype=torch.float32)

    # 20-layer adapters [review_start..review_end): NON-ZERO LoRA in both modes!
    for il in range(review_start, review_end):
        tensors[f"layers.{il}.attn_lora_a"] = (torch.randn(lora_rank, hidden_size, generator=gen) * 0.02).to(torch.bfloat16)
        tensors[f"layers.{il}.attn_lora_b"] = (torch.randn(hidden_size, lora_rank, generator=gen) * 0.02).to(torch.bfloat16)
        tensors[f"layers.{il}.mlp_lora_a"] = (torch.randn(lora_rank, hidden_size, generator=gen) * 0.02).to(torch.bfloat16)
        tensors[f"layers.{il}.mlp_lora_b"] = (torch.randn(hidden_size, lora_rank, generator=gen) * 0.02).to(torch.bfloat16)
        tensors[f"layers.{il}.attn_scale"] = torch.full((hc_count,), 1.0, dtype=torch.float32)
        tensors[f"layers.{il}.mlp_scale"] = torch.full((hc_count,), 1.0, dtype=torch.float32)

    meta = {
        "loop_mode": "global_review_r2",
        "review_start": str(review_start),
        "review_end": str(review_end),
        "gate_rank": str(gate_rank),
        "lora_rank": str(lora_rank),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(tensors, out_path, metadata=meta)
    n_params = sum(t.numel() for t in tensors.values())
    n_bytes = os.path.getsize(out_path)
    return {"path": out_path, "n_params": n_params, "mb": round(n_bytes / (1024 * 1024), 2)}


def call_chat(url: str, prompt: str, max_tokens: int, extra: dict | None = None) -> dict:
    payload = {
        "model": "Qwen4-35B-A3B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    u = data.get("usage", {})
    tm = data.get("timings", {})
    rc = str(msg.get("reasoning_content") or "")
    ct = str(msg.get("content") or "")
    return {
        "reasoning": rc,
        "content": ct,
        "full": rc + "\n<SEP>\n" + ct,
        "prompt_tokens": u.get("prompt_tokens", tm.get("prompt_n", 0)),
        "completion_tokens": u.get("completion_tokens", tm.get("predicted_n", 0)),
        "decode_tok_s": tm.get("predicted_per_second", 0.0),
        "loop_triggered_tokens": tm.get("loop_triggered_tokens", 0),
        "loop_total_tokens": tm.get("loop_total_tokens", 0),
        "loop_k2_tokens": tm.get("loop_k2_tokens", 0),
        "wall_s": round(dt, 3),
    }


def load_identity_suite(eval_path: str) -> list[dict]:
    items = [json.loads(line) for line in open(eval_path)]
    easy = [x for x in items if x["tier"] == "easy"][:7]
    hard = [x for x in items if x["tier"] == "hard"][:7]
    # Add 2 long-context (>2200 tokens) prompts to explicitly exercise QSA sparse indexing (pos* > 2048) in Pass-2!
    filler = " ".join([f"Constraint_{i}: value({i}) = {(i * 37 + 13) % 97}." for i in range(1, 240)])
    long_items = [
        {
            "id": "long_qsa_1",
            "tier": "hard",
            "prompt": f"Carefully read the following table of constraints:\n{filler}\n\nQuestion: What is Constraint_17 + Constraint_199? Compute step by step.",
            "max_tokens": 160,
        },
        {
            "id": "long_qsa_2",
            "tier": "hard",
            "prompt": f"Reference log:\n{filler}\n\nQuestion: Which of Constraint_42 or Constraint_210 is larger, and by how much?",
            "max_tokens": 160,
        },
    ]
    suite = []
    for x in easy:
        suite.append({"id": x["id"], "tier": "easy", "prompt": x["prompt"], "max_tokens": 160})
    for x in hard:
        suite.append({"id": x["id"], "tier": "hard", "prompt": x["prompt"], "max_tokens": 220})
    suite.extend(long_items)
    return suite


def run_suite(url: str, suite: list[dict], concurrency: int = 1, extra: dict | None = None) -> list[dict]:
    if concurrency <= 1:
        return [{**item, **call_chat(url, item["prompt"], item["max_tokens"], extra)} for item in suite]
    results = [None] * len(suite)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {
            ex.submit(call_chat, url, item["prompt"], item["max_tokens"], extra): idx
            for idx, item in enumerate(suite)
        }
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            results[idx] = {**suite[idx], **fut.result()}
    return results


def compare_exact(base_rows: list[dict], test_rows: list[dict], label: str) -> dict:
    exact = 0
    mismatches = []
    tot_trig = 0
    tot_tok = 0
    max_prompt_toks = 0
    for b, t in zip(base_rows, test_rows):
        tot_trig += t["loop_triggered_tokens"]
        tot_tok += t["loop_total_tokens"]
        max_prompt_toks = max(max_prompt_toks, t["prompt_tokens"])
        if b["full"] == t["full"]:
            exact += 1
        else:
            mismatches.append({"id": b["id"], "base_len": len(b["full"]), "test_len": len(t["full"])})
    res = {
        "label": label,
        "exact": exact,
        "total": len(base_rows),
        "trig_pct": round(100.0 * tot_trig / max(tot_tok, 1), 2),
        "max_prompt_tokens": max_prompt_toks,
        "mismatches": mismatches[:5],
    }
    print(json.dumps(res, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make-weights", "capture-base", "check-identity", "bench-throughput"])
    ap.add_argument("--url", default="http://127.0.0.1:9001")
    ap.add_argument("--eval-path", default="/root/orlm/eval_data/eval_r2_100.jsonl")
    ap.add_argument("--out", default="/root/orlm/eval_results/r2_53_out.json")
    ap.add_argument("--base-file", default="/root/orlm/eval_results/r2_53_base.json")
    ap.add_argument("--weights-dir", default="/root/orlm/weights")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--label", default="test")
    ap.add_argument("--extra-json", default="")
    args = ap.parse_args()
    extra = json.loads(args.extra_json) if args.extra_json else None

    if args.action == "make-weights":
        r1 = make_global_loop_weights(os.path.join(args.weights_dir, "identity_nonzero_r2.safetensors"), identity_mode=True)
        r2 = make_global_loop_weights(os.path.join(args.weights_dir, "active_dummy_r2.safetensors"), identity_mode=False)
        print(json.dumps({"identity": r1, "active_dummy": r2}, indent=2))
        return

    if args.action == "capture-base":
        suite = load_identity_suite(args.eval_path)
        c1 = run_suite(args.url, suite, concurrency=1, extra=extra)
        c4 = run_suite(args.url, suite[:8], concurrency=4, extra=extra)
        with open(args.out, "w") as f:
            json.dump({"c1": c1, "c4": c4}, f)
        print(json.dumps({"saved": args.out, "c1_n": len(c1), "c4_n": len(c4), "max_prompt": max(x["prompt_tokens"] for x in c1)}))
        return

    if args.action == "check-identity":
        base = json.load(open(args.base_file))
        suite = load_identity_suite(args.eval_path)
        c1 = run_suite(args.url, suite, concurrency=1, extra=extra)
        c4 = run_suite(args.url, suite[:8], concurrency=4, extra=extra)
        r1 = compare_exact(base["c1"], c1, f"{args.label}_c1_mtp5")
        r4 = compare_exact(base["c4"], c4, f"{args.label}_c4_batched")
        with open(args.out, "w") as f:
            json.dump({"c1_summary": r1, "c4_summary": r4}, f, indent=2)
        if r1["exact"] != r1["total"] or r4["exact"] != r4["total"]:
            raise SystemExit(1)
        return

    if args.action == "bench-throughput":
        items = [json.loads(line) for line in open(args.eval_path)]
        easy_16 = [{"id": x["id"], "tier": "easy", "prompt": x["prompt"], "max_tokens": 16384} for x in items if x["tier"] == "easy"][:16]
        hard_8 = [{"id": x["id"], "tier": "hard", "prompt": x["prompt"], "max_tokens": 4096} for x in items if x["tier"] == "hard"][:8]
        probe_c4 = easy_16[:8] + hard_8[:8]

        # Warmup 1 short call
        _ = call_chat(args.url, "What is 2+2?", 32)

        t0 = time.perf_counter()
        re = run_suite(args.url, easy_16, concurrency=1)
        te = time.perf_counter() - t0
        rh = run_suite(args.url, hard_8, concurrency=1)
        th = time.perf_counter() - t0 - te

        tc0 = time.perf_counter()
        rc4 = run_suite(args.url, probe_c4, concurrency=4)
        tc4 = time.perf_counter() - tc0

        def summarize(rows: list[dict], wall: float) -> dict:
            toks = sum(r["completion_tokens"] for r in rows)
            trig = sum(r["loop_triggered_tokens"] for r in rows)
            ltot = sum(r["loop_total_tokens"] for r in rows)
            mean_tps = float(np.mean([r["decode_tok_s"] for r in rows if r["decode_tok_s"] > 0]))
            return {
                "n": len(rows),
                "toks": toks,
                "wall_s": round(wall, 2),
                "agg_tok_s": round(toks / max(wall, 1e-6), 2),
                "mean_decode_tok_s": round(mean_tps, 2),
                "trig_pct": round(100.0 * trig / max(ltot, 1), 2),
            }

        out = {
            "label": args.label,
            "easy_c1": summarize(re, te),
            "hard_c1": summarize(rh, th),
            "probe_c4": summarize(rc4, tc4),
        }
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
