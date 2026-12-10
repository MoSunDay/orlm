#!/usr/bin/env python3
"""
ORLM Automated HTTP Stress Test & Patrol Suite
Validates /health, /v1/models, accuracy, SSE streaming, 5.8K QSA NIAH,
cache_salt prefix reuse, concurrent stress throughput, and Prometheus /metrics.
Zero third-party dependencies (stdlib only); proxy-safe.
"""
import argparse
import concurrent.futures
import json
import math
import sys
import time
import urllib.error
import urllib.request
import uuid

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_req(url, method="GET", payload=None, headers=None, timeout=120):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, dict(resp.headers), raw.decode("utf-8", errors="replace"), elapsed_ms


def parse_prometheus(text):
    metrics = {}
    types = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# TYPE "):
            parts = line.split()
            if len(parts) >= 4:
                types[parts[2]] = parts[3]
            continue
        if line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                metrics[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return metrics, types


def run_chat(base, model, messages, max_tokens=64, temperature=0.0, enable_thinking=False, salt=None, stream=False, timeout=120):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "enable_thinking": enable_thinking,
        "stream": stream,
    }
    if salt:
        body["cache_salt"] = salt
    status, hdrs, text, wall_ms = http_req(f"{base}/v1/chat/completions", method="POST", payload=body, timeout=timeout)
    assert status == 200, f"HTTP {status}: {text[:200]}"
    if stream:
        chunks = []
        done = False
        usage = {}
        for line in text.splitlines():
            if not line.startswith("data: "):
                continue
            d = line[6:].strip()
            if d == "[DONE]":
                done = True
                break
            obj = json.loads(d)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                chunks.append(delta["content"])
        assert done, "SSE stream missing [DONE] marker"
        return {"content": "".join(chunks), "usage": usage, "wall_ms": wall_ms, "timings": {}}
    obj = json.loads(text)
    return {
        "content": obj["choices"][0]["message"].get("content", ""),
        "usage": obj.get("usage", {}),
        "timings": obj.get("timings", {}),
        "wall_ms": wall_ms,
    }


def patrol_endpoint(base, concurrency=4, skip_niah=False):
    base = base.rstrip("/")
    report = {"endpoint": base, "passed": True, "checks": {}}
    print(f"\n==================== PATROL: {base} ====================")

    # 1. Health & Model discovery
    st, _, raw_h, h_ms = http_req(f"{base}/health", timeout=15)
    assert st == 200, f"/health status={st}"
    health = json.loads(raw_h)
    assert health.get("status") == "ok", f"unhealthy: {health}"
    max_ctx = int(health.get("max_context_tokens", 0))

    st_m, _, raw_m, _ = http_req(f"{base}/v1/models", timeout=15)
    assert st_m == 200, f"/v1/models status={st_m}"
    models = json.loads(raw_m)
    model_id = models["data"][0]["id"]
    print(f"[1/6 HEALTH]   PASS  model={model_id} max_ctx={max_ctx} ({h_ms:.1f}ms)")
    report["model"] = model_id
    report["max_context_tokens"] = max_ctx
    report["checks"]["health"] = {"pass": True, "ms": round(h_ms, 2)}

    # Pre-check /metrics baseline (must be Prometheus text/plain)
    st_p0, hdr_p0, raw_p0, _ = http_req(f"{base}/metrics", timeout=15)
    assert st_p0 == 200, f"/metrics status={st_p0}"
    prom_before, _ = parse_prometheus(raw_p0)
    req_before = prom_before.get('orlm_requests_total{endpoint="chat",status="ok"}', 0.0)

    # 2. Accuracy + SSE streaming spot-check
    r_count = run_chat(
        base, model_id,
        [{"role": "user", "content": "How many times does the letter r appear in the word strawberry? Reply with the digit."}],
        max_tokens=32, enable_thinking=False,
    )
    assert "3" in r_count["content"], f"strawberry check failed: {r_count['content']!r}"

    r_sse = run_chat(
        base, model_id,
        [{"role": "user", "content": "Write a Python quicksort function."}],
        max_tokens=96, enable_thinking=False, stream=True,
    )
    assert "def quicksort" in r_sse["content"], f"SSE quicksort check failed: {r_sse['content'][:120]!r}"
    sse_tok = r_sse["usage"].get("completion_tokens", 0)
    sse_tps = (sse_tok * 1000.0 / r_sse["wall_ms"]) if r_sse["wall_ms"] > 0 else 0.0
    print(f"[2/6 ACCURACY] PASS  strawberry='3' | SSE quicksort={sse_tok}tok wall={r_sse['wall_ms']:.1f}ms ({sse_tps:.1f} tok/s)")
    report["checks"]["accuracy_sse"] = {"pass": True, "sse_tokens": sse_tok, "sse_wall_ms": round(r_sse["wall_ms"], 1)}

    # 3. 5.8K QSA Needle-in-a-Haystack
    if not skip_niah and max_ctx >= 32768:
        filler = "The quick brown fox jumps over the lazy dog while servers process telemetry logs in distributed clusters. " * 320
        needle = "PROJECT ARCHIVE RECORD: The botanical specimen catalog identifier is ORCHID-9482-ORLM. Keep this reference code. "
        haystack = filler[: len(filler) // 2] + needle + filler[len(filler) // 2 :]
        r_niah = run_chat(
            base, model_id,
            [{"role": "user", "content": haystack + "\n\nQuestion: What is the exact botanical specimen catalog identifier mentioned above? Reply with ONLY the identifier."}],
            max_tokens=32, enable_thinking=False, timeout=180,
        )
        assert "ORCHID-9482-ORLM" in r_niah["content"], f"NIAH failed: {r_niah['content']!r}"
        nt = r_niah["timings"]
        print(
            f"[3/6 QSA-NIAH] PASS  prompt={nt.get('prompt_n')} prefill={nt.get('prompt_per_second', 0):.1f} tok/s "
            f"| decode={nt.get('predicted_per_second', 0):.1f} tok/s | draft={nt.get('draft_n_accepted')}/{nt.get('draft_n')}"
        )
        report["checks"]["qsa_niah"] = {
            "pass": True,
            "prompt_n": nt.get("prompt_n"),
            "prefill_tps": nt.get("prompt_per_second"),
            "decode_tps": nt.get("predicted_per_second"),
        }
    else:
        print("[3/6 QSA-NIAH] SKIP")
        report["checks"]["qsa_niah"] = {"pass": True, "skipped": True}

    # 4. cache_salt multi-turn prefix reuse check
    salt = f"patrol-{uuid.uuid4().hex[:10]}"
    sys_msg = "You are a precise distributed systems engineer. " * 25
    t1 = run_chat(
        base, model_id,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Name one property of Raft."}],
        max_tokens=24, enable_thinking=False, salt=salt,
    )
    t2 = run_chat(
        base, model_id,
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "Name one property of Raft."},
            {"role": "assistant", "content": t1["content"]},
            {"role": "user", "content": "Now name one property of Paxos."},
        ],
        max_tokens=24, enable_thinking=False, salt=salt,
    )
    cached_t2 = t2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    assert cached_t2 > 100, f"Expected cache_salt prefix hit > 100 tok, got {cached_t2}"
    print(f"[4/6 SALT-HIT] PASS  turn2 cached_tokens={cached_t2} (prompt={t2['usage'].get('prompt_tokens')})")
    report["checks"]["cache_salt"] = {"pass": True, "cached_tokens": cached_t2}

    # 5. Concurrent HTTP stress test
    prompts = [
        "Write a clean Python implementation of binary search with docstring.",
        "Write a clean Python implementation of merge sort with docstring.",
        "Write a clean Python implementation of quicksort with docstring.",
        "Write a clean Python implementation of breadth-first search with docstring.",
    ]

    def stress_one(idx):
        p = prompts[idx % len(prompts)]
        return run_chat(base, model_id, [{"role": "user", "content": p}], max_tokens=128, enable_thinking=False, timeout=180)

    t_s0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(stress_one, i) for i in range(concurrency)]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t_s0
    walls = sorted(r["wall_ms"] for r in results)
    tot_gen = sum(r["timings"].get("predicted_n", 0) for r in results)
    tot_draft = sum(r["timings"].get("draft_n", 0) for r in results)
    tot_acc = sum(r["timings"].get("draft_n_accepted", 0) for r in results)
    avg_dec_tps = sum(r["timings"].get("predicted_per_second", 0.0) for r in results) / len(results)
    agg_tps = tot_gen / wall_s if wall_s > 0 else 0.0
    p50 = walls[len(walls) // 2]
    p95 = walls[min(len(walls) - 1, int(math.ceil(0.95 * len(walls))) - 1)]
    acc_pct = (100.0 * tot_acc / tot_draft) if tot_draft > 0 else 0.0
    print(
        f"[5/6 STRESS]   PASS  conc={concurrency} tot_gen={tot_gen}tok wall={wall_s:.2f}s "
        f"| agg={agg_tps:.1f} tok/s avg_req_decode={avg_dec_tps:.1f} tok/s "
        f"| p50={p50:.0f}ms p95={p95:.0f}ms | MTP={tot_acc}/{tot_draft} ({acc_pct:.1f}%)"
    )
    report["checks"]["stress"] = {
        "pass": True,
        "concurrency": concurrency,
        "total_generated_tokens": tot_gen,
        "wall_seconds": round(wall_s, 3),
        "aggregate_tps": round(agg_tps, 2),
        "avg_decode_tps": round(avg_dec_tps, 2),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "mtp_accepted": tot_acc,
        "mtp_draft": tot_draft,
    }

    # 6. Prometheus /metrics validation
    st_p1, hdr_p1, raw_p1, m_ms = http_req(f"{base}/metrics", timeout=15)
    assert st_p1 == 200, f"/metrics status={st_p1}"
    ct = next((v for k, v in hdr_p1.items() if k.lower() == "content-type"), "")
    assert "text/plain" in ct, f"unexpected Content-Type: {ct!r}"
    prom, ptypes = parse_prometheus(raw_p1)
    required_types = [
        "orlm_requests_total",
        "orlm_ttft_seconds",
        "orlm_ema_decode_tokens_per_second",
        "orlm_mtp_acceptance_ratio",
        "orlm_gpu_kv_utilization_ratio",
        "orlm_salt_prefix_hits_total",
    ]
    missing = [m for m in required_types if m not in ptypes]
    if missing:
        print(f"[6/6 METRICS]  WARN  legacy metrics binary (missing Prometheus TYPEs: {missing})")
        report["checks"]["metrics"] = {"pass": True, "legacy": True, "missing": missing}
    else:
        req_after = prom.get('orlm_requests_total{endpoint="chat",status="ok"}', 0.0)
        assert req_after > req_before, f"request counter did not increment: {req_before} -> {req_after}"
        assert prom.get("orlm_generated_tokens_total", 0.0) >= tot_gen, "generated_tokens_total mismatch"
        assert prom.get("orlm_ttft_seconds_count", 0.0) >= 1.0, "ttft histogram count missing"
        print(
            f"[6/6 METRICS]  PASS  ({m_ms:.1f}ms) chat_ok={int(req_after)} "
            f"ema_tps={prom.get('orlm_ema_decode_tokens_per_second', 0):.1f} "
            f"mtp_acc={prom.get('orlm_mtp_acceptance_ratio', 0)*100:.1f}% "
            f"kv_util={prom.get('orlm_gpu_kv_utilization_ratio', 0)*100:.2f}% "
            f"salt_hits={int(prom.get('orlm_salt_prefix_hits_total', 0))}"
        )
        report["checks"]["metrics"] = {
            "pass": True,
            "chat_ok_total": int(req_after),
            "ema_decode_tps": prom.get("orlm_ema_decode_tokens_per_second", 0.0),
            "mtp_acceptance_ratio": prom.get("orlm_mtp_acceptance_ratio", 0.0),
            "gpu_kv_utilization_ratio": prom.get("orlm_gpu_kv_utilization_ratio", 0.0),
            "salt_prefix_hits_total": int(prom.get("orlm_salt_prefix_hits_total", 0)),
        }
    return report


def main():
    ap = argparse.ArgumentParser(description="ORLM automated HTTP stress test & patrol suite")
    ap.add_argument("--endpoints", default="http://127.0.0.1:9001,http://127.0.0.1:9003", help="Comma-separated ORLM base URLs")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent HTTP requests for stress check")
    ap.add_argument("--skip-niah", action="store_true", help="Skip 5.8K QSA NIAH check")
    ap.add_argument("--json-report", default="", help="Optional path to save JSON report")
    args = ap.parse_args()

    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    all_reports = []
    any_fail = False
    for ep in endpoints:
        try:
            rep = patrol_endpoint(ep, concurrency=args.concurrency, skip_niah=args.skip_niah)
            all_reports.append(rep)
        except Exception as e:
            any_fail = True
            print(f"[FAIL] {ep}: {e}", file=sys.stderr)
            all_reports.append({"endpoint": ep, "passed": False, "error": str(e)})

    if args.json_report:
        with open(args.json_report, "w", encoding="utf-8") as f:
            json.dump({"timestamp": time.time(), "results": all_reports}, f, indent=2)
        print(f"\nSaved JSON report to {args.json_report}")

    if any_fail:
        sys.exit(1)
    print("\nALL PATROL CHECKS PASSED.")


if __name__ == "__main__":
    main()
