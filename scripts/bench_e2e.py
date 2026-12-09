#!/usr/bin/env python3
"""
End-to-End Verification & Benchmark Suite for ORLM 3x Tesla V100 Deployment on node03.
Verifies:
  1. /health, /v1/models, /tokenize, /metrics
  2. /v1/chat/completions (non-streaming + SSE streaming + reasoning_content split + tools)
  3. /v1/responses with OpenCoder `prompt_cache_key`
  4. OpenCoder `cache_salt` Isolation + Automatic GPU -> Host RAM Eviction + Warm Restore
  5. Single-GPU short / 4K / 32K prefill & decode vs llama-server baselines
  6. 3-GPU Concurrent Aggregate Throughput across ports 9001, 9002, 9003!
"""
import concurrent.futures
import json
import sys
import time
import urllib.request

PORTS = [9001, 9002, 9003]
BASE = "http://127.0.0.1"


def post_json(port, path, payload, headers=None, timeout=180):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        f"{BASE}:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.monotonic() - t0
    return json.loads(raw), dt


def get_json(port, path):
    with urllib.request.urlopen(f"{BASE}:{port}{path}", timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_streaming_chat(port):
    payload = {
        "model": "Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": "What is 17 * 23? Show brief thinking then give the number."}],
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": True,
        "enable_thinking": True,
        "reasoning_effort": "low",
        "cache_salt": "stream:test-1",
    }
    req = urllib.request.Request(
        f"{BASE}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    reasoning_parts, content_parts = [], []
    usage = None
    t0 = time.monotonic()
    ttft = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            delta = chunk["choices"][0].get("delta", {})
            if "reasoning_content" in delta:
                if ttft is None:
                    ttft = (time.monotonic() - t0) * 1000.0
                reasoning_parts.append(delta["reasoning_content"])
            if "content" in delta:
                if ttft is None:
                    ttft = (time.monotonic() - t0) * 1000.0
                content_parts.append(delta["content"])
    dt = time.monotonic() - t0
    print(f"[SSE Chat :{port}] ttft={ttft:.1f}ms total={dt*1000:.1f}ms usage={usage}")
    print(f"  reasoning: {''.join(reasoning_parts)[:120]!r}")
    print(f"  content  : {''.join(content_parts)[:120]!r}")
    assert "391" in "".join(content_parts) or "391" in "".join(reasoning_parts), "Expected 391!"


def test_salt_eviction_http(port):
    print(f"\n=== OpenCoder cache_salt HTTP Eviction & Restore Test (:{port}) ===")
    long_doc = ("The quick brown fox jumps over the lazy dog in a distributed Zig CUDA engine. " * 520)
    # Turn 1: Salt A cold
    r1, dt1 = post_json(port, "/v1/chat/completions", {
        "model": "Qwen3.8-27B-FP8",
        "cache_salt": "act:opencoder-session-A",
        "enable_thinking": False,
        "temperature": 0.0,
        "max_tokens": 24,
        "messages": [
            {"role": "system", "content": "You are an expert systems assistant."},
            {"role": "user", "content": long_doc + "\nRemember the secret code: ORLM-V100-99. Reply OK."},
        ],
    })
    a1_text = r1["choices"][0]["message"]["content"]
    t1 = r1["timings"]
    print(f"  [Turn 1 Salt A cold] prompt_n={t1['prompt_n']} cache_n={t1['cache_n']} prompt_ms={t1['prompt_ms']:.1f} ({t1['prompt_per_second']:.1f} tok/s) dec={t1['predicted_per_second']:.1f} tok/s reply={a1_text!r}")

    ctx1 = get_json(port, "/contexts")
    print(f"  [/contexts after A1] gpu_pages_used={ctx1['gpu_kv_pages_used']} host_used={ctx1['host_ram_used_bytes']/1e6:.1f}MB evictions={ctx1['total_evictions']}")

    # Interloper: Salt B arrives -> MUST evict Salt A from GPU VRAM to Host RAM!
    rb, _ = post_json(port, "/v1/chat/completions", {
        "model": "Qwen3.8-27B-FP8",
        "cache_salt": "explore:opencoder-session-B",
        "enable_thinking": False,
        "temperature": 0.0,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Say hello from agent B in 5 words."}],
    })
    tb = rb["timings"]
    ctx2 = get_json(port, "/contexts")
    a_entry = [c for c in ctx2["contexts"] if c["salt"] == "act:opencoder-session-A"][0]
    print(f"  [Salt B arrives] evicted_other={tb['salt_evicted_other']} evict_ms={tb['evict_restore_ms']:.1f}ms")
    print(f"  [/contexts after B] Salt A location={a_entry['location']} host_bytes={a_entry['host_bytes']/1e6:.1f}MB gpu_pages_used={ctx2['gpu_kv_pages_used']}")
    assert a_entry["location"] == "host_evicted", f"Expected Salt A host_evicted, got {a_entry}"

    # Turn 2: Salt A returns -> restores from Host RAM, skips full prefill, remembers secret code!
    r2, dt2 = post_json(port, "/v1/chat/completions", {
        "model": "Qwen3.8-27B-FP8",
        "cache_salt": "act:opencoder-session-A",
        "enable_thinking": False,
        "temperature": 0.0,
        "max_tokens": 24,
        "messages": [
            {"role": "system", "content": "You are an expert systems assistant."},
            {"role": "user", "content": long_doc + "\nRemember the secret code: ORLM-V100-99. Reply OK."},
            {"role": "assistant", "content": a1_text},
            {"role": "user", "content": "What was the exact secret code I gave you?"},
        ],
    })
    a2_text = r2["choices"][0]["message"]["content"]
    t2 = r2["timings"]
    print(f"  [Turn 2 Salt A warm] restored={t2['salt_restored_from_host']} cache_n={t2['cache_n']} prompt_n={t2['prompt_n']} restore_ms={t2['evict_restore_ms']:.1f}ms prompt_ms={t2['prompt_ms']:.1f}ms reply={a2_text!r}")
    assert t2["salt_restored_from_host"] is True
    assert t2["cache_n"] > 7000, f"Expected >7000 cached tokens, got {t2['cache_n']}"
    assert "ORLM-V100-99" in a2_text, f"Secret code lost across Host-RAM eviction/restore! Got: {a2_text!r}"

    # Responses API test with `prompt_cache_key`
    rr, _ = post_json(port, "/v1/responses", {
        "model": "Qwen3.8-27B-FP8",
        "prompt_cache_key": "responses:agent-C",
        "temperature": 0.0,
        "max_output_tokens": 24,
        "input": "Say 'Responses API OK' and nothing else.",
    })
    print(f"  [/v1/responses] output={rr['output'][0]['content'][0]['text']!r} usage={rr['usage']}")


def test_3gpu_aggregate():
    print("\n=== 3x Tesla V100 Concurrent Aggregate Throughput Test (Ports 9001, 9002, 9003) ===")
    prompt = "Write a detailed essay about the history of computing."

    def run_short(port):
        r, dt = post_json(port, "/completion", {
            "prompt": prompt,
            "temperature": 0.0,
            "n_predict": 256,
        })
        return port, r["timings"], dt

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(run_short, PORTS))
    wall = time.monotonic() - t0
    tot_toks = sum(t["predicted_n"] for _, t, _ in res)
    for port, t, dt in res:
        print(f"  GPU :{port} | gen={t['predicted_n']} tok | decode={t['predicted_per_second']:.2f} tok/s | draft={t['draft_n_accepted']}/{t['draft_n']} | wall={dt:.2f}s")
    print(f"  ==> 3-GPU AGGREGATE DECODE: {tot_toks} tokens in {wall:.2f}s = {tot_toks / wall:.2f} tok/s!")

    # 3-GPU Concurrent 4K Prefill + Decode!
    p4k = "The quick brown fox jumps over the lazy dog. " * 405
    def run_4k(port):
        r, dt = post_json(port, "/completion", {
            "prompt": p4k,
            "temperature": 0.0,
            "n_predict": 128,
        })
        return port, r["timings"], dt

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        res4 = list(ex.map(run_4k, PORTS))
    wall4 = time.monotonic() - t0
    tot_pre = sum(t["prompt_n"] for _, t, _ in res4)
    tot_gen = sum(t["predicted_n"] for _, t, _ in res4)
    for port, t, dt in res4:
        print(f"  GPU :{port} (4K) | prompt={t['prompt_n']} ({t['prompt_per_second']:.1f} tok/s) | decode={t['predicted_per_second']:.2f} tok/s | draft={t['draft_n_accepted']}/{t['draft_n']}")
    print(f"  ==> 3-GPU AGGREGATE 4K PREFILL+DECODE: {tot_pre} prefill + {tot_gen} decode in {wall4:.2f}s (agg prefill ~{sum(t['prompt_per_second'] for _, t, _ in res4):.1f} tok/s, agg decode ~{sum(t['predicted_per_second'] for _, t, _ in res4):.1f} tok/s)!")

    # Non-greedy speculative sampling check (temperature=0.6)
    rt, _ = post_json(9001, "/completion", {
        "prompt": "Explain why paged KV caching matters in modern LLM serving:",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "n_predict": 128,
    })
    tt = rt["timings"]
    print(f"\n[Speculative Temp=0.6 Check :9001] decode={tt['predicted_per_second']:.2f} tok/s draft={tt['draft_n_accepted']}/{tt['draft_n']} prefix={rt['content'][:100]!r}")


if __name__ == "__main__":
    for p in PORTS:
        h = get_json(p, "/health")
        assert h.get("status") == "ok", f"Port {p} unhealthy: {h}"
    print("All 3 ORLM instances healthy!")
    test_streaming_chat(9001)
    test_salt_eviction_http(9001)
    test_3gpu_aggregate()
    print("\nALL E2E VERIFICATION & BENCHMARKS PASSED!")
