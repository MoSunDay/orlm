#!/usr/bin/env python3
"""Pure-functional end-to-end HTTP acceptance test for ORLM Muse Glimmer 1.5 + DFlash-2 serve mode.

Zero `class` declarations; tests /health, /v1/models, non-streaming & SSE streaming /v1/chat/completions
across 5 real quality + throughput scenarios and verifies >= 100 tok/s aggregate decode throughput.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


TASKS = [
    {
        "name": "python_code",
        "prompt": "Write a Python function `binary_search(arr, target)` returning the index or -1, and include 3 assertions.",
        "expect_sub": ["def binary_search", "return -1"],
        "effort": "low",
        "max_tokens": 384,
    },
    {
        "name": "math_calc",
        "prompt": "Calculate 37 * 43 step by step and give the final integer answer.",
        "expect_sub": ["1591"],
        "effort": "low",
        "max_tokens": 256,
    },
    {
        "name": "chinese_tech",
        "prompt": "请用中文简述 KV Cache 在大模型解码阶段的作用，分 3 点说明。",
        "expect_sub": ["KV"],
        "effort": "low",
        "max_tokens": 384,
    },
    {
        "name": "json_gen",
        "prompt": "Return a JSON array of 4 planets in our solar system with keys `name` and `order_from_sun`.",
        "expect_sub": ["name", "order_from_sun"],
        "effort": "low",
        "max_tokens": 320,
    },
    {
        "name": "summary_algo",
        "prompt": "Summarize the difference between TCP and UDP in 4 bullet points covering reliability, ordering, and overhead.",
        "expect_sub": ["TCP", "UDP"],
        "effort": "low",
        "max_tokens": 384,
    },
]


def http_get(url: str) -> Dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_sse(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft_ms = 0.0
    chunks = 0
    text_parts: List[str] = []
    timings: Dict[str, Any] = {}
    with opener.open(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_s = line[6:]
            if data_s == "[DONE]":
                break
            obj = json.loads(data_s)
            if "timings" in obj:
                timings = obj["timings"]
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
            if delta:
                if ttft_ms == 0.0:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                chunks += 1
                text_parts.append(delta)
    return {
        "chunks": chunks,
        "ttft_ms": round(ttft_ms, 1),
        "text_preview": "".join(text_parts)[:240],
        "timings": timings,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="E2E HTTP acceptance test for ORLM Muse Glimmer 1.5")
    p.add_argument("--base-url", default="http://127.0.0.1:9015")
    p.add_argument("--report-out", default="/tmp/muse_e2e_acceptance.json")
    args = p.parse_args()

    health = http_get(f"{args.base_url}/health")
    models = http_get(f"{args.base_url}/v1/models")
    assert health.get("status") == "ok" and health.get("mtp_active") is True, f"Bad health: {health}"
    model_id = models["data"][0]["id"]
    print(f"[HEALTH] {health} | model={model_id}", flush=True)

    # Warmup (triggers CUDA graph capture on first call)
    _ = http_post_json(f"{args.base_url}/v1/chat/completions", {
        "model": model_id,
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })

    task_reports: List[Dict[str, Any]] = []
    for t in TASKS:
        resp = http_post_json(f"{args.base_url}/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": t["prompt"]}],
            "max_tokens": t["max_tokens"],
            "temperature": 0.0,
            "reasoning_effort": t["effort"],
        })
        msg = resp["choices"][0]["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content", "")
        combined = content + "\n" + reasoning
        timings = resp.get("timings", {})
        quality_ok = all(sub in combined for sub in t["expect_sub"]) and len(content.strip()) > 0
        tps = float(timings.get("predicted_per_second", 0.0))
        rec = {
            "name": t["name"],
            "quality_ok": quality_ok,
            "prompt_n": timings.get("prompt_n", 0),
            "predicted_n": timings.get("predicted_n", 0),
            "decode_tok_s": round(tps, 2),
            "prefill_tok_s": round(float(timings.get("prompt_per_second", 0.0)), 1),
            "avg_tokens_per_step": round(float(timings.get("avg_tokens_per_step", 0.0)), 2),
            "mtp_accept_rate": round(float(timings.get("mtp_accept_rate", 0.0)), 4),
            "content_preview": content[:220],
            "reasoning_len": len(reasoning),
        }
        task_reports.append(rec)
        print(
            f"[{t['name']:14s}] ok={str(quality_ok):5s} gen={rec['predicted_n']:3d} "
            f"decode={rec['decode_tok_s']:6.2f} tok/s avg_step={rec['avg_tokens_per_step']:.2f} "
            f"content={rec['content_preview'][:70]!r}",
            flush=True,
        )

    # Streaming SSE verification
    sse = http_post_sse(f"{args.base_url}/v1/chat/completions", {
        "model": model_id,
        "messages": [{"role": "user", "content": "Write a 5-line poem about GPUs and speed."}],
        "max_tokens": 160,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "stream": True,
    })
    print(f"[SSE] chunks={sse['chunks']} ttft={sse['ttft_ms']}ms timings={sse['timings']}", flush=True)

    avg_tps = round(sum(r["decode_tok_s"] for r in task_reports) / len(task_reports), 2)
    all_q = all(r["quality_ok"] for r in task_reports)
    sse_ok = sse["chunks"] >= 10 and float(sse["timings"].get("predicted_per_second", 0.0)) > 0.0
    report = {
        "ok": all_q and sse_ok and avg_tps >= 100.0,
        "health": health,
        "avg_decode_tok_s": avg_tps,
        "target_tok_s": 100.0,
        "quality_passed": f"{sum(1 for r in task_reports if r['quality_ok'])}/{len(task_reports)}",
        "tasks": task_reports,
        "sse": sse,
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[E2E DONE] ok={report['ok']} avg_decode={avg_tps} tok/s quality={report['quality_passed']}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
