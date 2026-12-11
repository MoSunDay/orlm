#!/usr/bin/env python3
"""
ORLM Multi-Model Host-RAM Fast Swap & Cross-Model salt_context Verification Suite.
Zero third-party dependencies (stdlib only); proxy-safe.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_req(url, method="GET", payload=None, headers=None, timeout=300):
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


def run_chat(base, model, messages, max_tokens=48, enable_thinking=False, salt=None, continue_session=False, stream=False, timeout=300):
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "enable_thinking": enable_thinking,
        "stream": stream,
    }
    if model is not None:
        body["model"] = model
    if salt:
        body["cache_salt"] = salt
    if continue_session:
        body["continue_session"] = True
    st, _, text, wall_ms = http_req(f"{base}/v1/chat/completions", method="POST", payload=body, timeout=timeout)
    assert st == 200, f"HTTP {st}: {text[:300]}"
    if stream:
        chunks = []
        done = False
        usage = {}
        resp_model = ""
        for line in text.splitlines():
            if not line.startswith("data: "):
                continue
            d = line[6:].strip()
            if d == "[DONE]":
                done = True
                break
            obj = json.loads(d)
            if obj.get("model"):
                resp_model = obj["model"]
            if obj.get("usage"):
                usage = obj["usage"]
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                chunks.append(delta["content"])
        assert done, "SSE missing [DONE]"
        return {"model": resp_model, "content": "".join(chunks), "usage": usage, "timings": {}, "wall_ms": wall_ms}
    obj = json.loads(text)
    return {
        "model": obj.get("model", ""),
        "content": obj["choices"][0]["message"].get("content", ""),
        "usage": obj.get("usage", {}),
        "timings": obj.get("timings", {}),
        "wall_ms": wall_ms,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify ORLM multi-model RAM swap & cross-model salt_context")
    ap.add_argument("--base", default="http://127.0.0.1:9105", help="ORLM server base URL")
    ap.add_argument("--model-a", default="", help="First model id (default: data[0])")
    ap.add_argument("--model-b", default="", help="Second model id (default: data[1])")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    # 1. Health & multi-model discovery
    st, _, raw_h, _ = http_req(f"{base}/health")
    assert st == 200
    health = json.loads(raw_h)
    assert health["status"] == "ok", f"unhealthy: {health}"

    st, _, raw_m, _ = http_req(f"{base}/v1/models")
    assert st == 200
    models_resp = json.loads(raw_m)
    mdata = models_resp["data"]
    assert len(mdata) >= 2, f"Expected >=2 models registered, got {mdata}"
    model_a = args.model_a or mdata[0]["id"]
    model_b = args.model_b or mdata[1]["id"]
    print(f"[1/6 DISCOVERY] PASS  registered={[m['id'] + ':' + m['status'] for m in mdata]}")

    # 2. Unknown model returns 404 with available_models
    try:
        http_req(f"{base}/v1/chat/completions", method="POST", payload={
            "model": "nonexistent-model-xyz",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        })
        raise AssertionError("Expected 404 for unknown model")
    except urllib.error.HTTPError as e:
        assert e.code == 404, f"Expected 404, got {e.code}"
        print("[2/6 ROUTING]   PASS  unknown model cleanly returns HTTP 404")

    # 3. Cross-model full-history switch (A -> B -> A -> B) verifying fast RAM swap & bidirectional KV restore!
    salt_full = f"xmodel-full-{uuid.uuid4().hex[:8]}"
    sys_msg = (
        "You are an expert distributed systems engineer working on ORLM multi-model inference. "
        "Always answer concisely and accurately based on conversation context. "
    ) * 28

    r1 = run_chat(
        base, model_a,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Remember codename ORION-7742. Reply with OK."}],
        max_tokens=24, salt=salt_full,
    )
    assert r1["model"] == model_a
    print(f"[3a A Turn1]    model={model_a} switch={r1['timings'].get('model_switch_ms', 0):.1f}ms "
          f"prefill={r1['timings'].get('prompt_n')} cached={r1['timings'].get('cache_n')} wall={r1['wall_ms']:.1f}ms")

    msgs_t2 = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Remember codename ORION-7742. Reply with OK."},
        {"role": "assistant", "content": r1["content"]},
        {"role": "user", "content": "Also remember secondary code VEGA-3319. What are both codes?"},
    ]
    r2 = run_chat(base, model_b, msgs_t2, max_tokens=48, salt=salt_full)
    assert r2["model"] == model_b
    assert "ORION-7742" in r2["content"] and "VEGA-3319" in r2["content"], f"B missed codes: {r2['content']!r}"
    sw_ab = r2["timings"].get("model_switch_ms", 0.0)
    print(f"[3b A->B Turn2] model={model_b} switch={sw_ab:.1f}ms prefill={r2['timings'].get('prompt_n')} "
          f"dec={r2['timings'].get('predicted_per_second', 0):.1f}tok/s wall={r2['wall_ms']:.1f}ms")

    msgs_t3 = msgs_t2 + [
        {"role": "assistant", "content": r2["content"]},
        {"role": "user", "content": "Confirm both codes again in one line."},
    ]
    r3 = run_chat(base, model_a, msgs_t3, max_tokens=48, salt=salt_full)
    assert r3["model"] == model_a
    assert "ORION-7742" in r3["content"] and "VEGA-3319" in r3["content"], f"A missed codes: {r3['content']!r}"
    cached_a = r3["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    assert cached_a > 200, f"Expected Model A prefix cache hit > 200 after B->A swap, got {cached_a} ({r3['timings']})"
    sw_ba = r3["timings"].get("model_switch_ms", 0.0)
    print(f"[3c B->A Turn3] PASS  model={model_a} switch={sw_ba:.1f}ms restored_host={r3['timings'].get('salt_restored_from_host')} "
          f"cached={cached_a}/{r3['usage'].get('prompt_tokens')} evict_restore={r3['timings'].get('evict_restore_ms', 0):.1f}ms")

    msgs_t4 = msgs_t3 + [
        {"role": "assistant", "content": r3["content"]},
        {"role": "user", "content": "Reply with just the first code."},
    ]
    r4 = run_chat(base, model_b, msgs_t4, max_tokens=32, salt=salt_full)
    assert r4["model"] == model_b
    assert "ORION-7742" in r4["content"], f"B Turn4 failed: {r4['content']!r}"
    cached_b = r4["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    assert cached_b > 200, f"Expected Model B prefix cache hit > 200 after A->B swap, got {cached_b} ({r4['timings']})"
    print(f"[3d A->B Turn4] PASS  model={model_b} switch={r4['timings'].get('model_switch_ms', 0):.1f}ms "
          f"restored_host={r4['timings'].get('salt_restored_from_host')} cached={cached_b}/{r4['usage'].get('prompt_tokens')}")

    # 4. Stateful incremental cross-model continuation (`continue_session: true`) + sticky `"model": "auto"` + SSE!
    salt_cont = f"xmodel-cont-{uuid.uuid4().hex[:8]}"
    c1 = run_chat(
        base, model_b,
        [{"role": "user", "content": "My vault passphrase is TITAN-9012. Reply with ONLY 'SAVED'."}],
        max_tokens=16, salt=salt_cont,
    )
    c2 = run_chat(
        base, model_a,
        [{"role": "user", "content": "What is my vault passphrase? Reply with ONLY the passphrase."}],
        max_tokens=24, salt=salt_cont, continue_session=True, stream=True,
    )
    assert c2["model"] == model_a
    assert "TITAN-9012" in c2["content"], f"continue_session cross-model SSE failed: {c2['content']!r}"

    # Omit model -> sticky routing to last_model (model_a) with 0ms switch!
    c3 = run_chat(
        base, None,
        [{"role": "user", "content": "Repeat that passphrase once more."}],
        max_tokens=24, salt=salt_cont, continue_session=True,
    )
    assert c3["model"] == model_a, f"Expected sticky routing to {model_a}, got {c3['model']}"
    assert "TITAN-9012" in c3["content"], f"sticky auto continuation failed: {c3['content']!r}"
    assert c3["timings"].get("model_switch_ms", 0.0) == 0.0, f"Expected 0ms switch on sticky model, got {c3['timings']}"
    print(f"[4/6 CONTINUE]  PASS  B->A SSE continue_session='TITAN-9012' | sticky auto->'{c3['model']}' (0ms switch)")

    # 5. Inspect /sessions, /sessions/<salt>, /contexts, and /v1/models/load
    st, _, raw_s, _ = http_req(f"{base}/sessions/{urllib.parse.quote(salt_full, safe='')}")
    assert st == 200
    s_detail = json.loads(raw_s)
    assert s_detail["model_switches"] >= 3, f"Expected >=3 switches, got {s_detail['model_switches']}"
    assert len(s_detail["models"]) >= 2, f"Expected >=2 per-model contexts, got {s_detail['models']}"
    assert len(s_detail["messages"]) >= 8, f"Expected >=8 recorded messages, got {len(s_detail['messages'])}"

    st, _, raw_c, _ = http_req(f"{base}/contexts")
    assert st == 200
    ctx_info = json.loads(raw_c)
    assert ctx_info["active_sessions"] >= 2
    assert ctx_info["cross_model_switches"] >= 4

    st, _, raw_l, _ = http_req(f"{base}/v1/models/load", method="POST", payload={"model": model_b})
    assert st == 200
    load_resp = json.loads(raw_l)
    assert load_resp["status"] == "gpu_resident" and load_resp["model"] == model_b
    print(f"[5/6 SESSIONS]  PASS  salt={salt_full} switches={s_detail['model_switches']} "
          f"msgs={len(s_detail['messages'])} models={len(s_detail['models'])} | explicit load {model_b}={load_resp['switch_ms']:.1f}ms")

    # 6. Prometheus /metrics verification
    st, _, raw_p, _ = http_req(f"{base}/metrics")
    assert st == 200
    for needle in [
        "orlm_models_registered ",
        "orlm_models_gpu_resident ",
        "orlm_models_ram_cached ",
        "orlm_model_switches_total ",
        "orlm_last_model_switch_seconds ",
        "orlm_cross_model_sessions ",
        "orlm_cross_model_session_switches_total ",
    ]:
        assert needle in raw_p, f"Missing metric {needle!r}"
    print("[6/6 METRICS]   PASS  all multi-model & cross-model Prometheus metrics verified")
    print("\nALL MULTI-MODEL RAM SWAP & CROSS-MODEL SALT_CONTEXT CHECKS PASSED!")


if __name__ == "__main__":
    main()
