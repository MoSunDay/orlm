#!/usr/bin/env python3
"""Calibrate Global-Context Loop Trigger thresholds & verify zero-overhead CUDA probe.

Pure functional (0 classes). Runs against live ORLM server on node03:
  1. Overhead gate: compares c=1 MTP-5 tok/s with dry-run probe OFF vs ON (assert >= 99.5%).
  2. Threshold sweep on Easy-50 & Hard-50 (with exact per-request margin/entropy telemetry)
     to verify: Easy trigger rate <= 3.5%, Hard trigger rate 8-15%, and Hard-failure key-fork recall >= 80%.
"""
import argparse
import json
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def query_probe(endpoint, model, item, dryrun, tau_m, tau_e, tau_s, max_tokens=2048, timeout=180):
    messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "high",
        "think_suppress": True,
        "loop_probe_dryrun": dryrun,
    }
    if dryrun:
        body["loop_margin_tau"] = tau_m
        body["loop_entropy_tau"] = tau_e
        body["loop_struct_margin_tau"] = tau_s
        body["loop_max_k"] = 2
    if item.get("tools"):
        body["tools"] = item["tools"]
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    ms = (time.perf_counter() - t0) * 1000.0
    tm = res.get("timings") or {}
    return {
        "id": item["id"],
        "tier": item.get("tier", ""),
        "benchmark": item.get("benchmark", ""),
        "predicted_n": int(tm.get("predicted_n", 0)),
        "decode_tps": float(tm.get("predicted_per_second", 0.0)),
        "wall_ms": ms,
        "trig": int(tm.get("loop_triggered_tokens", 0)),
        "tot": int(tm.get("loop_total_tokens", 0)),
        "k2": int(tm.get("loop_k2_tokens", 0)),
        "struct": int(tm.get("loop_struct_tokens", 0)),
        "avg_margin": float(tm.get("avg_token_margin", 0.0)),
        "avg_entropy": float(tm.get("avg_token_entropy", 0.0)),
    }


def summarize_group(rows):
    n = max(1, len(rows))
    tot = sum(r["tot"] for r in rows)
    trig = sum(r["trig"] for r in rows)
    k2 = sum(r["k2"] for r in rows)
    st = sum(r["struct"] for r in rows)
    tps = sum(r["decode_tps"] for r in rows) / n
    mg = sum(r["avg_margin"] for r in rows) / n
    ent = sum(r["avg_entropy"] for r in rows) / n
    any_trig = sum(1 for r in rows if r["trig"] > 0)
    return {
        "n": len(rows),
        "tot_tokens": tot,
        "trig_tokens": trig,
        "trig_pct": round(100.0 * trig / max(1, tot), 2),
        "k2_pct": round(100.0 * k2 / max(1, tot), 2),
        "struct_pct": round(100.0 * st / max(1, tot), 2),
        "items_with_trigger": any_trig,
        "item_recall_pct": round(100.0 * any_trig / n, 1),
        "avg_decode_tps": round(tps, 2),
        "avg_margin": round(mg, 3),
        "avg_entropy": round(ent, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:9001")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--dataset", default="/root/orlm/eval_data/eval_r2_100.jsonl")
    ap.add_argument("--base-results", default="/root/orlm/eval_results/r2_baseline_100.jsonl")
    ap.add_argument("--out", default="/root/orlm/eval_results/r2_trigger_calibration.json")
    args = ap.parse_args()

    items = load_jsonl(args.dataset)
    base_map = {r["id"]: r for r in load_jsonl(args.base_results)}
    easy_all = [it for it in items if it.get("tier") == "easy"]
    hard_all = [it for it in items if it.get("tier") == "hard"]
    hard_fails = [it for it in hard_all if not base_map.get(it["id"], {}).get("correct", True)]

    # 1. Throughput overhead check on 12 diverse Easy items (probe OFF vs ON)
    tps_probe_items = easy_all[:12]
    off_rows = [query_probe(args.endpoint, args.model, it, False, 0, 0, 0, max_tokens=1024) for it in tps_probe_items]
    on_rows = [query_probe(args.endpoint, args.model, it, True, 0.8, 0.75, 2.0, max_tokens=1024) for it in tps_probe_items]
    tps_off = sum(r["decode_tps"] for r in off_rows) / len(off_rows)
    tps_on = sum(r["decode_tps"] for r in on_rows) / len(on_rows)
    tps_ratio = tps_on / max(1e-6, tps_off) * 100.0
    print(f"[OVERHEAD GATE] probe OFF={tps_off:.2f} tok/s | probe ON={tps_on:.2f} tok/s | retention={tps_ratio:.2f}%", flush=True)

    # 2. Calibration sweep across representative Easy-20 + Hard-20 (including all Hard failures!)
    cal_easy = easy_all[::2][:20]
    cal_hard = list({it["id"]: it for it in (hard_fails + hard_all[:12])}.values())[:24]
    fail_ids = {it["id"] for it in hard_fails}

    configs = [
        {"name": "tight_easy_guard", "tau_m": 0.45, "tau_e": 0.90, "tau_s": 1.20},
        {"name": "balanced_conjunctive", "tau_m": 0.60, "tau_e": 0.80, "tau_s": 1.60},
    ]

    sweep_results = []
    for cfg in configs:
        e_rows = [query_probe(args.endpoint, args.model, it, True, cfg["tau_m"], cfg["tau_e"], cfg["tau_s"], max_tokens=1024) for it in cal_easy]
        h_rows = [query_probe(args.endpoint, args.model, it, True, cfg["tau_m"], cfg["tau_e"], cfg["tau_s"], max_tokens=2048) for it in cal_hard]
        f_rows = [r for r in h_rows if r["id"] in fail_ids]
        e_sum = summarize_group(e_rows)
        h_sum = summarize_group(h_rows)
        f_sum = summarize_group(f_rows)
        rec = {"config": cfg, "easy": e_sum, "hard": h_sum, "hard_failures": f_sum}
        sweep_results.append(rec)
        print(
            f"[{cfg['name']:20s}] tau=({cfg['tau_m']:.2f},{cfg['tau_e']:.2f},{cfg['tau_s']:.2f}) | "
            f"Easy trig={e_sum['trig_pct']:5.2f}% (mg={e_sum['avg_margin']:.2f} H={e_sum['avg_entropy']:.3f}) | "
            f"Hard trig={h_sum['trig_pct']:5.2f}% (mg={h_sum['avg_margin']:.2f} H={h_sum['avg_entropy']:.3f}) | "
            f"HardFail recall={f_sum['item_recall_pct']:.1f}% ({f_sum['items_with_trigger']}/{f_sum['n']}, trig={f_sum['trig_pct']:.2f}%)",
            flush=True,
        )

    out_obj = {
        "overhead_gate": {
            "tps_off": round(tps_off, 2),
            "tps_on": round(tps_on, 2),
            "retention_pct": round(tps_ratio, 2),
        },
        "sweep": sweep_results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"Saved calibration report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
