#!/usr/bin/env python3
"""Compare 2 or 3 ORLM public benchmark runs (Baseline vs Opt1 vs Opt1+Opt2 Loop FT).

Pure functional design (no classes). Outputs Markdown summary tables +
side-by-side before/after thinking trace comparisons.
"""
import argparse
import json
import sys

DATASETS = [
    "ARC-Easy",
    "GSM8K",
    "MATH-500",
    "AIME-2024",
    "MMLU-Pro",
    "BFCL-v3-Agentic",
    "HumanEval-Coding",
]


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def agg(rows):
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "correct": sum(1 for r in rows if r["correct"]),
        "acc": sum(1 for r in rows if r["correct"]) * 100.0 / n,
        "uncl": sum(1 for r in rows if r["unclosed_think"]),
        "thk": sum(r["think_tokens"] for r in rows) / n,
        "tot": sum(r["completion_tokens"] for r in rows) / n,
        "ms": sum(r["wall_ms"] for r in rows) / n,
        "tot_s": sum(r["wall_ms"] for r in rows) / 1000.0,
        "tps": sum(r["decode_tps"] for r in rows) / n,
        "rep6": sum(r["rep_6grams"] for r in rows),
        "meta": sum(r["meta_chatter_hits"] for r in rows),
        "sup": sum(1 for r in rows if r.get("think_suppressed")),
    }


def group_by_ds(rows):
    out = {}
    for r in rows:
        out.setdefault(r["dataset"], []).append(r)
    return out


def pct_delta(new_v, base_v):
    if base_v == 0:
        return "0.0%"
    return f"{(new_v - base_v) / base_v * 100.0:+.1f}%"


def print_comparison(runs):
    labels = [lb for lb, _ in runs]
    print("## Overall Comparison (All Public Benchmarks)\n")
    print("| Stage | N | Accuracy | Unclosed | Avg Think Tok | Think Delta | Avg Total Tok | Avg Wall ms | Wall Delta | Rep 6-grams |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    base_ov = agg(runs[0][1])
    for lb, rows in runs:
        s = agg(rows)
        acc_d = f" ({s['acc'] - base_ov['acc']:+.2f}pp)" if lb != labels[0] else ""
        print(
            f"| {lb} | {s['n']} | **{s['acc']:.2f}%**{acc_d} ({s['correct']}/{s['n']}) | {s['uncl']} | "
            f"{s['thk']:.1f} | {pct_delta(s['thk'], base_ov['thk']) if lb != labels[0] else '—'} | "
            f"{s['tot']:.1f} | {s['ms']:.1f} ms | "
            f"{pct_delta(s['ms'], base_ov['ms']) if lb != labels[0] else '—'} | {s['rep6']} |"
        )

    print("\n## Per-Dataset Breakdown\n")
    print("| Dataset | Stage | Acc% | Uncl | Avg Think | Think Δ | Avg Total | Avg Wall ms | Wall Δ | Rep6 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    grouped = [(lb, group_by_ds(rows)) for lb, rows in runs]
    for ds in DATASETS:
        if ds not in grouped[0][1]:
            continue
        b_s = agg(grouped[0][1][ds])
        for lb, gmap in grouped:
            if ds not in gmap:
                continue
            s = agg(gmap[ds])
            thk_d = pct_delta(s["thk"], b_s["thk"]) if lb != labels[0] else "—"
            ms_d = pct_delta(s["ms"], b_s["ms"]) if lb != labels[0] else "—"
            print(
                f"| {ds} | {lb} | {s['acc']:.2f}% ({s['correct']}/{s['n']}) | {s['uncl']} | "
                f"{s['thk']:.1f} | {thk_d} | {s['tot']:.1f} | {s['ms']:.1f} | {ms_d} | {s['rep6']} |"
            )

    if len(runs) >= 2:
        b_map = {r["id"]: r for r in runs[0][1]}
        o1_map = {r["id"]: r for r in runs[1][1]}
        o2_map = {r["id"]: r for r in runs[2][1]} if len(runs) >= 3 else None

        print("\n## Highlighted Before/After Examples\n")
        # 1. Biggest thinking-token reductions while staying correct
        saved = []
        for qid, br in b_map.items():
            r1 = o1_map.get(qid)
            if r1 and br["correct"] and r1["correct"] and br["think_tokens"] >= 60:
                diff = br["think_tokens"] - r1["think_tokens"]
                if diff > 30:
                    saved.append((diff, qid))
        saved.sort(reverse=True)
        print("### Top Useless-Thinking Reductions (Accuracy Preserved)")
        for diff, qid in saved[:5]:
            br, r1 = b_map[qid], o1_map[qid]
            r2 = o2_map.get(qid) if o2_map else None
            extra = f" -> Opt2: thk={r2['think_tokens']} ok={r2['correct']} ({r2['wall_ms']:.0f}ms)" if r2 else ""
            print(
                f"- **{qid}** ({br['dataset']}): Base thk={br['think_tokens']} ({br['wall_ms']:.0f}ms) -> "
                f"Opt1 thk={r1['think_tokens']} ({r1['wall_ms']:.0f}ms, reason={r1.get('think_suppress_reason')}, -{diff} tok){extra}"
            )

        # 2. Questions flipped False -> True by Opt1 or Opt2
        print("\n### Questions Flipped Wrong -> Correct")
        for qid, br in b_map.items():
            r1 = o1_map.get(qid)
            r2 = o2_map.get(qid) if o2_map else None
            if not br["correct"] and ((r1 and r1["correct"]) or (r2 and r2["correct"])):
                s2 = f" | Opt2 ok={r2['correct']} pred={r2['pred']!r} thk={r2['think_tokens']} ({r2['wall_ms']:.0f}ms)" if r2 else ""
                print(
                    f"- **{qid}** ({br['dataset']}, gold={br['gold']!r}): Base ok=False pred={br['pred']!r} uncl={br['unclosed_think']} thk={br['think_tokens']} "
                    f"| Opt1 ok={r1['correct']} pred={r1['pred']!r} thk={r1['think_tokens']} ({r1['wall_ms']:.0f}ms){s2}"
                )

        if o2_map:
            print("\n### Questions Specifically Improved by GLM-5.4 Loop FT (Opt1 Wrong -> Opt2 Correct)")
            for qid, r1 in o1_map.items():
                r2 = o2_map.get(qid)
                if r2 and (not r1["correct"]) and r2["correct"]:
                    br = b_map[qid]
                    print(
                        f"- **{qid}** ({br['dataset']}, gold={br['gold']!r}): "
                        f"Base pred={br['pred']!r} (ok={br['correct']}) -> "
                        f"Opt1 pred={r1['pred']!r} (ok=False, thk={r1['think_tokens']}) -> "
                        f"**Opt2 pred={r2['pred']!r} (ok=True, thk={r2['think_tokens']}, {r2['wall_ms']:.0f}ms)**"
                    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="Label=path.jsonl")
    args = ap.parse_args()
    runs = []
    for spec in args.run:
        lb, path = spec.split("=", 1)
        runs.append((lb, load_jsonl(path)))
    print_comparison(runs)


if __name__ == "__main__":
    main()
