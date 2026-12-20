#!/usr/bin/env python3
"""Pure-functional A/B throughput profiler for Muse Glimmer 1.5 + DFlash-2 on V100.

Zero `class` declarations; compares --no-mtp vs --mtp-draft 15 (eager) vs --mtp-draft 15 --cuda-graph
across coding, math, Chinese, and structured workloads with per-stage timing breakdown.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List


BENCH_PROMPTS = [
    ("coding_quicksort", "Write a complete Python module implementing merge sort, quicksort, and heapsort with type annotations and unit tests."),
    ("coding_rust_lru", "Implement a thread-safe LRU cache in Rust using std::collections::HashMap and explain memory safety guarantees."),
    ("math_proof", "Prove that there are infinitely many prime numbers of the form 4k + 3, then compute the first ten such primes."),
    ("chinese_sys", "请系统地介绍 NVIDIA Volta V100 的 Tensor Core 架构、HBM2 内存带宽优化方法以及大语言模型投机解码的工程实现要点。"),
]


def run_one(
    orlm_bin: str, model_dir: str, gpu: int, prompt: str, max_tokens: int,
    mtp_draft: int, cuda_graph: bool, out_json: Path,
) -> Dict[str, Any]:
    cmd = [
        orlm_bin, "bench",
        "-m", model_dir,
        "--gpu", str(gpu),
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--reasoning-effort", "low",
        "--dump-out", str(out_json),
    ]
    if mtp_draft <= 0:
        cmd.append("--no-mtp")
    else:
        cmd += ["--mtp-draft", str(mtp_draft)]
    if not cuda_graph:
        cmd.append("--no-cuda-graph")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"bench failed: {proc.stderr}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark Muse Glimmer 1.5 ORLM throughput matrix")
    p.add_argument("--orlm-bin", default="/tmp/orlm-muse-out/bin/orlm")
    p.add_argument("--model-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-ORLM")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--report-out", default="/tmp/muse_perf_profile.json")
    args = p.parse_args()

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for name, prompt in BENCH_PROMPTS:
            r_base = run_one(args.orlm_bin, args.model_dir, args.gpu, prompt, args.max_tokens, 0, False, tdp / f"{name}_base.json")
            r_eager = run_one(args.orlm_bin, args.model_dir, args.gpu, prompt, args.max_tokens, 15, False, tdp / f"{name}_eager.json")
            r_cg = run_one(args.orlm_bin, args.model_dir, args.gpu, prompt, args.max_tokens, 15, True, tdp / f"{name}_cg.json")
            exact_cg = r_base["token_ids"] == r_cg["token_ids"]
            row = {
                "workload": name,
                "prompt_tokens": r_cg["prompt_tokens"],
                "generated_tokens": r_cg["generated_tokens"],
                "exact_vs_base": exact_cg,
                "base_tok_s": round(r_base["decode_tok_s"], 2),
                "mtp_eager_tok_s": round(r_eager["decode_tok_s"], 2),
                "mtp_cg_tok_s": round(r_cg["decode_tok_s"], 2),
                "speedup_vs_base": round(r_cg["decode_tok_s"] / max(r_base["decode_tok_s"], 1e-6), 2),
                "prefill_tok_s": round(r_cg["prefill_tok_s"], 1),
                "avg_tokens_per_step": round(r_cg["avg_tokens_per_step"], 2),
                "accept_rate": round(r_cg["accept_rate"], 4),
                "verify_ms": round(r_cg["verify_ms"], 1),
                "draft_ms": round(r_cg["draft_ms"], 1),
                "inject_ms": round(r_cg["inject_ms"], 1),
                "used_vram_mb": round(r_cg["used_vram_mb"], 0),
            }
            rows.append(row)
            print(
                f"[{name:18s}] base={row['base_tok_s']:6.2f} | eager={row['mtp_eager_tok_s']:6.2f} | "
                f"cg={row['mtp_cg_tok_s']:6.2f} tok/s ({row['speedup_vs_base']:.2f}x) | "
                f"avg={row['avg_tokens_per_step']:.2f} tok/step | exact={exact_cg} | "
                f"v={row['verify_ms']}ms d={row['draft_ms']}ms i={row['inject_ms']}ms",
                flush=True,
            )

    avg_base = round(sum(r["base_tok_s"] for r in rows) / len(rows), 2)
    avg_eager = round(sum(r["mtp_eager_tok_s"] for r in rows) / len(rows), 2)
    avg_cg = round(sum(r["mtp_cg_tok_s"] for r in rows) / len(rows), 2)
    all_exact = all(r["exact_vs_base"] for r in rows)
    report = {
        "ok": avg_cg >= 100.0 and all_exact,
        "target_tok_s": 100.0,
        "avg_base_tok_s": avg_base,
        "avg_mtp_eager_tok_s": avg_eager,
        "avg_mtp_cg_tok_s": avg_cg,
        "all_exact_vs_base": all_exact,
        "workloads": rows,
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SUMMARY] avg_base={avg_base} -> avg_mtp_cg={avg_cg} tok/s (target >= 100, exact={all_exact})", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
