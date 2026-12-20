#!/usr/bin/env python3
"""Pure-functional DFlash-2 vs --no-mtp 100% greedy token equivalence & sampling verifier.

Zero `class` declarations; zero hardcoded credentials.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List


def build_cases() -> List[Dict[str, Any]]:
    long_block = (
        "Section {i}: In distributed inference systems, sliding window attention bounds local KV "
        "cache memory to 2048 tokens while periodic global NoPE layers preserve long-range retrieval. "
        "Code identifier: ALPHA_{i}_BETA_{j}.\n"
    )
    long_ctx = "".join(long_block.format(i=i, j=i * 7) for i in range(95))
    long_ctx += "\nQuestion: What is the exact code identifier in Section 12 and Section 88? Answer concisely."

    return [
        {
            "name": "python_quicksort",
            "prompt": "Write a clean, well-typed Python implementation of in-place quicksort and explain its time complexity.",
            "max_tokens": 192,
            "effort": "low",
        },
        {
            "name": "math_reasoning",
            "prompt": "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square. Show steps clearly.",
            "max_tokens": 192,
            "effort": "low",
        },
        {
            "name": "chinese_qa",
            "prompt": "请用清晰简洁的中文解释投机解码（Speculative Decoding）以及 DFlash-2 的核心加速原理。",
            "max_tokens": 192,
            "effort": "low",
        },
        {
            "name": "long_ctx_swa2048",
            "prompt": long_ctx,
            "max_tokens": 128,
            "effort": "low",
        },
        {
            "name": "json_structured",
            "prompt": "Output a valid JSON object listing 5 programming languages with fields: name, typing, year, primary_use.",
            "max_tokens": 192,
            "effort": "low",
        },
        {
            "name": "low_entropy_repeat",
            "prompt": "Count from 1 to 60 separated by commas, with no extra commentary.",
            "max_tokens": 192,
            "effort": "low",
        },
    ]


def run_orlm(
    orlm_bin: str,
    model_dir: str,
    gpu: int,
    prompt: str,
    max_tokens: int,
    effort: str,
    mtp_draft: int,
    cuda_graph: bool,
    temperature: float,
    out_json: Path,
) -> Dict[str, Any]:
    cmd = [
        orlm_bin, "verify",
        "-m", model_dir,
        "--gpu", str(gpu),
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--reasoning-effort", effort,
        "--temperature", str(temperature),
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
        raise RuntimeError(f"orlm verify failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Muse Glimmer 1.5 DFlash-2 vs --no-mtp exact equivalence")
    p.add_argument("--orlm-bin", default="/tmp/orlm-muse-out/bin/orlm")
    p.add_argument("--model-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-ORLM")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--report-out", default="/tmp/muse_dflash_equiv_report.json")
    args = p.parse_args()

    cases = build_cases()
    results: List[Dict[str, Any]] = []
    all_exact = True

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for idx, c in enumerate(cases):
            base = run_orlm(
                args.orlm_bin, args.model_dir, args.gpu, c["prompt"], c["max_tokens"],
                c["effort"], 0, False, 0.0, tdp / f"base_{idx}.json",
            )
            mtp = run_orlm(
                args.orlm_bin, args.model_dir, args.gpu, c["prompt"], c["max_tokens"],
                c["effort"], 15, True, 0.0, tdp / f"mtp_{idx}.json",
            )
            exact = base["token_ids"] == mtp["token_ids"]
            if not exact:
                all_exact = False
            first_diff = -1
            if not exact:
                for k in range(min(len(base["token_ids"]), len(mtp["token_ids"]))):
                    if base["token_ids"][k] != mtp["token_ids"][k]:
                        first_diff = k
                        break
            rec = {
                "name": c["name"],
                "prompt_tokens": base["prompt_tokens"],
                "generated_tokens": len(base["token_ids"]),
                "exact_token_match": exact,
                "first_diff_idx": first_diff,
                "base_tok_s": round(base["decode_tok_s"], 2),
                "mtp_tok_s": round(mtp["decode_tok_s"], 2),
                "speedup": round(mtp["decode_tok_s"] / max(base["decode_tok_s"], 1e-6), 2),
                "avg_tokens_per_step": round(mtp["avg_tokens_per_step"], 2),
                "accept_rate": round(mtp["accept_rate"], 4),
            }
            results.append(rec)
            print(
                f"[{c['name']:18s}] prompt={rec['prompt_tokens']:4d} gen={rec['generated_tokens']:3d} "
                f"exact={str(exact):5s} base={rec['base_tok_s']:6.2f} mtp={rec['mtp_tok_s']:6.2f} tok/s "
                f"({rec['speedup']:.2f}x, avg={rec['avg_tokens_per_step']:.2f} tok/step)",
                flush=True,
            )

        # Also test stochastic rejection sampling (temperature=0.7) + draft_n=7 boundary
        samp = run_orlm(
            args.orlm_bin, args.model_dir, args.gpu,
            "Explain three benefits of memory-mapped model loading in systems programming.",
            128, "low", 15, False, 0.7, tdp / "samp.json",
        )
        d7 = run_orlm(
            args.orlm_bin, args.model_dir, args.gpu, cases[0]["prompt"], 128,
            "low", 7, True, 0.0, tdp / "d7.json",
        )
        d7_exact = d7["token_ids"] == run_orlm(
            args.orlm_bin, args.model_dir, args.gpu, cases[0]["prompt"], 128,
            "low", 0, False, 0.0, tdp / "d7_base.json",
        )["token_ids"]

    sampling_ok = len(samp["token_ids"]) >= 16 and len(samp["text"].strip()) > 20
    report = {
        "ok": all_exact and d7_exact and sampling_ok,
        "greedy_cases_exact": f"{sum(1 for r in results if r['exact_token_match'])}/{len(results)}",
        "draft7_exact": d7_exact,
        "sampling_temp07": {
            "ok": sampling_ok,
            "generated_tokens": len(samp["token_ids"]),
            "decode_tok_s": round(samp["decode_tok_s"], 2),
            "avg_tokens_per_step": round(samp["avg_tokens_per_step"], 2),
            "sample_text": samp["text"][:300],
        },
        "cases": results,
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EQUIV DONE] ok={report['ok']} greedy={report['greedy_cases_exact']} d7={d7_exact} samp={sampling_ok}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
