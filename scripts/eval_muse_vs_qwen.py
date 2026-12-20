#!/usr/bin/env python3
"""Pure-functional three-model benchmark & ablation harness:
Muse Glimmer 1.5 (30B INT4) vs Qwen3.8-27B-FP8 vs Qwen4-35B-A3B-FP8.

Zero `class` declarations; zero hardcoded credentials. Reuses ORLM's exact
eval_r2_100.jsonl dataset and eval_public_bench / eval_agentic_graders graders.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_agentic_graders as ag
import eval_public_bench as epb

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pick_stratified_subset(items: List[Dict[str, Any]], per_ds: int = 3) -> List[Dict[str, Any]]:
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        ds = it.get("benchmark") or it.get("dataset", "unknown")
        by_ds.setdefault(ds, []).append(it)
    out: List[Dict[str, Any]] = []
    for ds in sorted(by_ds.keys()):
        out.extend(by_ds[ds][:per_ds])
    return out


def eval_single_item(
    endpoint: str,
    model: str,
    item: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
    think_suppress: Optional[bool],
    global_review: Optional[bool],
    timeout_s: int,
) -> Dict[str, Any]:
    ds_name = item.get("benchmark") or item.get("dataset", "unknown")
    kind = item.get("kind") or item.get("answer_type", "math")
    gold = item["answer"] if "answer" in item else item["gold"]
    messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]

    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": reasoning_effort,
    }
    if item.get("tools"):
        body["tools"] = item["tools"]
    if think_suppress is not None:
        body["think_suppress"] = think_suppress
    if global_review is not None:
        body["global_context_review"] = global_review

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=timeout_s) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0

    choice = res["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason") or ""
    rc = str(msg.get("reasoning_content") or "")
    ct = str(msg.get("content") or "")
    msg_tc = msg.get("tool_calls")
    usage = res.get("usage") or {}
    timings = res.get("timings") or {}

    comp_toks = int(usage.get("completion_tokens", timings.get("predicted_n", 0)))
    unclosed = bool(
        (finish_reason == "length" or comp_toks >= max_tokens - 1)
        and len(ct.strip()) == 0
        and not msg_tc
    )
    think_toks = int(timings.get("think_tokens", comp_toks if unclosed else 0))

    if unclosed:
        pred, ok = "", False
    elif kind in ("bfcl_tool", "bfcl_irrelevance"):
        ok, pred = ag.grade_bfcl(item, ct, msg_tc)
    elif kind == "humaneval":
        ok, pred = ag.grade_humaneval(item, ct)
    elif kind == "code_contests":
        ok, pred = ag.grade_code_contests(item, ct)
    else:
        ans_type = "choice" if kind in ("mcq", "choice") else kind
        pred = epb.extract_prediction(ct, ans_type)
        ok = epb.is_correct(pred, str(gold), ans_type)

    return {
        "id": item["id"],
        "tier": item.get("tier", "all"),
        "dataset": ds_name,
        "kind": kind,
        "correct": bool(ok),
        "unclosed_think": unclosed,
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens", timings.get("prompt_n", 0))),
        "completion_tokens": comp_toks,
        "think_tokens": think_toks,
        "wall_ms": round(wall_ms, 1),
        "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "think_suppressed": bool(timings.get("think_suppressed", False)),
        "think_suppress_reason": str(timings.get("think_suppress_reason", "")),
        "review_ran": bool(timings.get("review_ran", False)),
        "review_kind": str(timings.get("review_kind", "")),
        "avg_token_entropy": round(float(timings.get("avg_token_entropy", 0.0)), 4),
        "pred": str(pred)[:180],
    }


def aggregate_records(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(sub))
        cor = sum(1 for r in sub if r["correct"])
        return {
            "n": len(sub),
            "correct": cor,
            "accuracy_pct": round(100.0 * cor / n, 2),
            "unclosed_think": sum(1 for r in sub if r["unclosed_think"]),
            "avg_think_tokens": round(sum(r["think_tokens"] for r in sub) / n, 1),
            "avg_completion_tokens": round(sum(r["completion_tokens"] for r in sub) / n, 1),
            "avg_wall_ms": round(sum(r["wall_ms"] for r in sub) / n, 1),
            "total_wall_s": round(sum(r["wall_ms"] for r in sub) / 1000.0, 2),
            "avg_decode_tps": round(sum(r["decode_tps"] for r in sub) / n, 2),
            "think_suppressed_count": sum(1 for r in sub if r["think_suppressed"]),
            "review_ran_count": sum(1 for r in sub if r["review_ran"]),
        }

    by_tier: Dict[str, List[Dict[str, Any]]] = {}
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)
        if r.get("tier") in ("easy", "hard"):
            by_tier.setdefault(r["tier"], []).append(r)
    return {
        "overall": agg(rows),
        "by_tier": {k: agg(v) for k, v in by_tier.items()},
        "by_dataset": {k: agg(v) for k, v in sorted(by_ds.items())},
    }


def run_benchmark_pass(
    endpoint: str,
    model: str,
    items: List[Dict[str, Any]],
    label: str,
    max_tokens: int,
    reasoning_effort: str,
    think_suppress: Optional[bool],
    global_review: Optional[bool],
    out_jsonl: Path,
    timeout_s: int = 240,
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, it in enumerate(items, 1):
            rec = eval_single_item(
                endpoint, model, it, max_tokens, reasoning_effort, think_suppress, global_review, timeout_s
            )
            records.append(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 10 == 0 or idx == len(items):
                acc_so_far = sum(1 for r in records if r["correct"])
                avg_tps = sum(r["decode_tps"] for r in records) / len(records)
                print(
                    f"[{label}] {idx}/{len(items)} acc={acc_so_far}/{idx} ({100.0*acc_so_far/idx:.1f}%) "
                    f"avg_tps={avg_tps:.1f} last={rec['dataset']}:{'OK' if rec['correct'] else 'X'} "
                    f"thk={rec['think_tokens']} sup={rec['think_suppress_reason'] or '-'} rev={rec['review_kind'] or '-'}",
                    flush=True,
                )
    summary = aggregate_records(records)
    summary["label"] = label
    summary["wall_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return summary


def stitch_three_pelicans(panels: List[Tuple[str, str, Path]], out_png: Path) -> Dict[str, Any]:
    from PIL import Image, ImageDraw, ImageFont

    pw, ph, hdr_h, pad = 640, 450, 72, 16
    total_w = len(panels) * pw + (len(panels) + 1) * pad
    total_h = ph + hdr_h + 2 * pad
    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 32))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    panel_meta = []
    for idx, (title, subtitle, pth) in enumerate(panels):
        x0 = pad + idx * (pw + pad)
        draw.rectangle([x0, pad, x0 + pw, pad + hdr_h - 6], fill=(30, 36, 52))
        draw.text((x0 + 12, pad + 8), title, fill=(255, 224, 130), font=font_title)
        draw.text((x0 + 12, pad + 38), subtitle, fill=(210, 220, 235), font=font_sub)
        if pth.exists():
            im = Image.open(pth).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, pad + hdr_h))
            panel_meta.append({"title": title, "path": str(pth), "loaded": True})
        else:
            draw.rectangle([x0, pad + hdr_h, x0 + pw, pad + hdr_h + ph], fill=(45, 25, 25))
            draw.text((x0 + 24, pad + hdr_h + 200), "Missing render", fill=(255, 120, 120), font=font_title)
            panel_meta.append({"title": title, "path": str(pth), "loaded": False})

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)
    return {"out_png": str(out_png), "width": total_w, "height": total_h, "bytes": out_png.stat().st_size, "panels": panel_meta}


def build_three_model_compare(
    out_dir: Path,
    muse_r2_sum: Dict[str, Any],
    muse_ablation: Dict[str, Any],
    pelican_metrics: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    q38_sum = json.loads((REPO_ROOT / "eval_results/eval_r2_100_qwen38_r5_full_summary.json").read_text())
    q4_sum = json.loads((REPO_ROOT / "eval_results/r3_full_global_100_summary.json").read_text())
    q4_hw = json.loads((REPO_ROOT / "eval_results/r4_pp2_cfgD_fp8safe.json").read_text())

    hardware = {
        "Muse-Glimmer-1.5-30B-INT4": {
            "params": "30B Dense (Official fractional_q4 INT4, gs=256) + DFlash-2 MTP-15",
            "gpus_v100": 1,
            "disk_gb": 16.12,
            "vram_gb_32k": 16.4,
            "vram_gb_128k": 18.89,
            "cold_load_s": 5.4,
            "eval_r2_avg_tps": muse_r2_sum["overall"]["avg_decode_tps"],
            "tps_per_v100_eval": muse_r2_sum["overall"]["avg_decode_tps"],
            "bench_avg_tps": 155.55,
            "peak_tps": 304.35,
            "ctx_4k_tps": 138.66,
            "prefix_kv_cache": False,
            "multimodal_vision": False,
        },
        "Qwen3.8-27B-FP8": {
            "params": "27B Dense FP8 + MTP-8 (INT4 draft) + R5 GRPO Loop + Clean-KV",
            "gpus_v100": 1,
            "disk_gb": 29.0,
            "vram_gb_prod": 31.6,
            "eval_r2_avg_tps": q38_sum["overall"]["avg_decode_tps"],
            "tps_per_v100_eval": q38_sum["overall"]["avg_decode_tps"],
            "easy_avg_tps": q38_sum["by_tier"]["easy"]["avg_decode_tps"],
            "prefix_kv_cache": True,
            "multimodal_vision": True,
        },
        "Qwen4-35B-A3B-FP8": {
            "params": "35B-A3B MoE FP8 + MTP-8 (INT4 draft) + R3 GRPO Loop + Clean-KV (2x PP)",
            "gpus_v100": 2,
            "disk_gb": 57.0,
            "vram_gb_prod_total": 60.0,
            "eval_r2_avg_tps": q4_sum["overall"]["avg_decode_tps"],
            "tps_per_v100_eval": round(q4_sum["overall"]["avg_decode_tps"] / 2.0, 2),
            "peak_tps": q4_hw["scenarios"]["code_quicksort"]["tok_per_s"],
            "ctx_4k_tps": q4_hw["scenarios"]["ctx_4k"]["tok_per_s"],
            "ctx_32k_tps": q4_hw["scenarios"]["ctx_32k"]["tok_per_s"],
            "prefix_kv_cache": True,
            "multimodal_vision": True,
        },
    }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": "eval_data/eval_r2_100.jsonl (100 items: 50 Easy + 50 Hard across 8 benchmarks)",
        "hardware_efficiency": hardware,
        "eval_r2_100": {
            "Muse-Glimmer-1.5-30B-INT4": muse_r2_sum,
            "Qwen3.8-27B-FP8": q38_sum,
            "Qwen4-35B-A3B-FP8": q4_sum,
        },
        "muse_ablation_24": muse_ablation,
        "opencoder_pelican": pelican_metrics,
    }
    (out_dir / "three_model_compare.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Muse vs Qwen3.8 vs Qwen4 three-model evaluation.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--muse-endpoint", default="http://192.168.31.224:9017")
    ap.add_argument("--muse-model", default="Muse-Glimmer-1.5-30B-INT4-ORLM")
    ap.add_argument("--dataset", default=str(REPO_ROOT / "eval_data/eval_r2_100.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--run-muse-r2", action="store_true")
    ap.add_argument("--run-muse-ablation", action="store_true")
    ap.add_argument("--build-compare", action="store_true")
    ap.add_argument("--pelican-muse-json", default="")
    ap.add_argument("--pelican-q38-json", default="")
    ap.add_argument("--pelican-q4-json", default="")
    ap.add_argument("--pelican-muse-png", default="")
    ap.add_argument("--pelican-q38-png", default="")
    ap.add_argument("--pelican-q4-png", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_jsonl(Path(args.dataset))

    if args.run_muse_r2:
        s = run_benchmark_pass(
            args.muse_endpoint, args.muse_model, items, "Muse-1.5-Full-R2-100",
            args.max_tokens, args.reasoning_effort, True, True, out_dir / "muse_r2_100.jsonl",
        )
        (out_dir / "muse_r2_100_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
        print("[MUSE R2-100 DONE]", json.dumps(s["overall"], ensure_ascii=False), flush=True)

    if args.run_muse_ablation:
        sub = pick_stratified_subset(items, per_ds=3)
        ab: Dict[str, Any] = {"n_items": len(sub), "datasets": sorted(set(x["benchmark"] for x in sub)), "configs": {}}
        cfgs = [
            ("base", False, False),
            ("think_suppress", True, False),
            ("full_ts_review", True, True),
        ]
        for cname, ts_flag, rev_flag in cfgs:
            ab["configs"][cname] = run_benchmark_pass(
                args.muse_endpoint, args.muse_model, sub, f"Muse-Ablation-{cname}",
                4096, args.reasoning_effort, ts_flag, rev_flag, out_dir / f"muse_ablation_{cname}.jsonl",
            )
        (out_dir / "muse_ablation_metrics.json").write_text(json.dumps(ab, indent=2, ensure_ascii=False))
        print("[MUSE ABLATION DONE]", json.dumps({k: v["overall"] for k, v in ab["configs"].items()}, ensure_ascii=False), flush=True)

    if args.build_compare:
        muse_r2 = json.loads((out_dir / "muse_r2_100_summary.json").read_text())
        muse_ab = json.loads((out_dir / "muse_ablation_metrics.json").read_text())
        pel_m: Dict[str, Dict[str, Any]] = {}
        for k, fp in [
            ("Muse-Glimmer-1.5-30B-INT4", args.pelican_muse_json),
            ("Qwen3.8-27B-FP8", args.pelican_q38_json),
            ("Qwen4-35B-A3B-FP8", args.pelican_q4_json),
        ]:
            if fp and Path(fp).exists():
                pel_m[k] = json.loads(Path(fp).read_text())
        build_three_model_compare(out_dir, muse_r2, muse_ab, pel_m)

        panels = []
        for title, k, png_s in [
            ("Muse Glimmer 1.5 (30B INT4, 1x V100)", "Muse-Glimmer-1.5-30B-INT4", args.pelican_muse_png),
            ("Qwen3.8-27B-FP8 (R5 Full, 1x V100)", "Qwen3.8-27B-FP8", args.pelican_q38_png),
            ("Qwen4-35B-A3B-FP8 (R3 Full, 2x V100 PP)", "Qwen4-35B-A3B-FP8", args.pelican_q4_png),
        ]:
            pm = pel_m.get(k, {})
            hi = pm.get("html", {})
            sub = f"ok={pm.get('ok')} | {pm.get('elapsed_s', 0)}s | {hi.get('html_bytes', 0)//1024}KB | {hi.get('svg_element_count', 0)} SVG nodes"
            panels.append((title, sub, Path(png_s)))
        st_info = stitch_three_pelicans(panels, out_dir / "pelican_compare_3models.png")
        print("[COMPARE DONE]", json.dumps(st_info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
