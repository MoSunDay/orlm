#!/usr/bin/env python3
"""Pure-functional 3-GPU independent Qwen3.8-27B-FP8 throughput & saturation benchmark.

Zero classes. Strictly <= 400 lines.
Measures c=1 (single GPU MTP), c=3 (3 GPUs x 1 req MTP), c=12 (3 GPUs x 4 batch),
and optional c=18 (3 GPUs x 6 batch), recording live nvidia-smi GPU/memory utilization.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import threading
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPTS = (
    "Write a clean, well-documented Python implementation of quicksort, mergesort, and heapsort with type hints and complexity analysis.",
    "Explain the mathematical derivation of FlashAttention-2 tiling and online softmax, including pseudocode and memory complexity.",
    "Write a complete Python 3 implementation of a red-black tree with insert, search, and in-order traversal plus unit tests.",
    "Derive the closed-form solution to the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} + 4^n with a_0 = 1, a_1 = 2, verifying each step.",
    "Implement a lock-free ring buffer and an LRU cache in C++17 with clear invariants and edge-case handling.",
    "Explain how DeltaNet linear attention with gated decay differs from standard softmax attention in state size, FLOPs, and recall.",
)


def post_one(endpoint, model, prompt, max_tokens, reasoning_effort="none"):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=300) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    usage = res.get("usage") or {}
    timings = res.get("timings") or {}
    return {
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_ms": wall_ms,
        "decode_tps": float(timings.get("predicted_per_second", 0.0)),
        "avg_draft": float(timings.get("avg_draft_len", 0.0)),
        "draft_n": int(timings.get("draft_n", 0)),
        "draft_acc": int(timings.get("draft_n_accepted", 0)),
    }


def sample_nvidia_smi(stop_ev, samples):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,utilization.memory,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                timeout=3,
            ).decode("utf-8")
            snap = []
            for ln in out.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 4:
                    snap.append({
                        "gpu": int(parts[0]),
                        "gpu_util": float(parts[1]),
                        "mem_util": float(parts[2]),
                        "power_w": float(parts[3]),
                    })
            if snap:
                samples.append(snap)
        except Exception:
            pass
        stop_ev.wait(0.35)


def summarize_gpu_samples(samples):
    if not samples:
        return {}
    by_gpu = {}
    for snap in samples:
        for row in snap:
            by_gpu.setdefault(row["gpu"], []).append(row)
    out = {}
    for gid, rows in sorted(by_gpu.items()):
        out[f"gpu{gid}"] = {
            "avg_gpu_util_pct": round(sum(r["gpu_util"] for r in rows) / len(rows), 1),
            "peak_gpu_util_pct": round(max(r["gpu_util"] for r in rows), 1),
            "avg_mem_util_pct": round(sum(r["mem_util"] for r in rows) / len(rows), 1),
            "peak_power_w": round(max(r["power_w"] for r in rows), 1),
        }
    return out


def run_wave(name, endpoints, model, n_reqs, max_tokens, reasoning_effort):
    stop_ev = threading.Event()
    samples = []
    mon = threading.Thread(target=sample_nvidia_smi, args=(stop_ev, samples), daemon=True)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_reqs) as ex:
        futs = [
            ex.submit(
                post_one,
                endpoints[i % len(endpoints)],
                model,
                PROMPTS[i % len(PROMPTS)],
                max_tokens,
                reasoning_effort,
            )
            for i in range(n_reqs)
        ]
        recs = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    stop_ev.set()
    mon.join(timeout=2.0)

    tot_tok = sum(r["completion_tokens"] for r in recs)
    agg_tps = tot_tok / max(1e-6, wall_s)
    avg_req_tps = sum(r["decode_tps"] for r in recs) / max(1, len(recs))
    d_tot = sum(r["draft_n"] for r in recs)
    d_acc = sum(r["draft_acc"] for r in recs)
    gpu_stats = summarize_gpu_samples(samples)
    res = {
        "name": name,
        "concurrency": n_reqs,
        "endpoints": len(endpoints),
        "total_tokens": tot_tok,
        "wall_s": round(wall_s, 3),
        "agg_tok_per_s": round(agg_tps, 2),
        "avg_per_req_tps": round(avg_req_tps, 2),
        "accept_ratio_pct": round(100.0 * d_acc / d_tot, 1) if d_tot > 0 else 0.0,
        "gpu_util": gpu_stats,
    }
    util_str = " ".join(
        f"G{k[-1]}={v['avg_gpu_util_pct']:.0f}%(pk{v['peak_gpu_util_pct']:.0f}%)"
        for k, v in gpu_stats.items()
    )
    print(
        f"  {name:<18} | c={n_reqs:<2} | tok={tot_tok:<5} | wall={wall_s:5.2f}s | "
        f"AGG={agg_tps:7.2f} tok/s | per_req={avg_req_tps:6.2f} | {util_str}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", default="http://127.0.0.1:9001,http://127.0.0.1:9002,http://127.0.0.1:9003")
    ap.add_argument("--model", default="Qwen3.8-27B-FP8")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--waves", default="1,3,6,12,18")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    # Warm up all endpoints
    for ep in eps:
        post_one(ep, args.model, "Hi", 8, "none")

    print(f"\n=== 3-GPU INDEPENDENT {args.model} SATURATION BENCH (max_tokens={args.max_tokens}) ===")
    results = []
    for w in [int(x.strip()) for x in args.waves.split(",") if x.strip()]:
        use_eps = [eps[0]] if w == 1 else eps
        results.append(run_wave(f"wave_c{w}", use_eps, args.model, w, args.max_tokens, args.reasoning_effort))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "endpoints": eps, "waves": results}, f, indent=2)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
