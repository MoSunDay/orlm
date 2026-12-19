#!/usr/bin/env python3
"""Pure-functional PP vs TP=2 numerical parity, cache_salt, and soak verifier (0 class)."""
import argparse, difflib, json, os, shutil, subprocess, sys, time, urllib.request, uuid

FILLER = "Distributed compute nodes verify deterministic telemetry streams across PCIe links with checksums. "
PROMPTS = {
    "golden_64": ("List the capitals of France, Germany, Italy, Spain, Portugal, Greece, UK, and Ireland, one per line.", 64),
    "quicksort_256": ("Write a clean Python implementation of in-place Quicksort with brief comments and unit tests.", 256),
    "sample_t06": ("Explain why hash tables achieve O(1) average lookup in 3 concise bullet points.", 64),
}


def make_haystack(target_tokens: int, passkey: str, tag: str) -> str:
    n = max(16, target_tokens // 15)
    half = n // 2
    needle = f"The {tag} verification passkey is {passkey}. Remember this exact six-digit number. "
    return (FILLER * half) + needle + (FILLER * (n - half))


def http_json(url: str, payload=None, timeout: int = 180) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data else "GET")
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat(base: str, model: str, messages: list, max_tokens: int, temp: float = 0.0, salt: str = None) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temp, "enable_thinking": False, "stream": False}
    if temp > 0.0:
        body["top_p"] = 0.9
    if salt:
        body["cache_salt"] = salt
    t0 = time.perf_counter()
    res = http_json(f"{base}/v1/chat/completions", body, timeout=240)
    dt = max(time.perf_counter() - t0, 1e-6)
    txt = res["choices"][0]["message"].get("content") or ""
    if isinstance(txt, list):
        txt = bytes(txt).decode("utf-8", errors="replace")
    u = res.get("usage", {})
    comp = int(u.get("completion_tokens", 0))
    cached = int(u.get("prompt_tokens_details", {}).get("cached_tokens", 0))
    tps = float(res.get("timings", {}).get("predicted_per_second", comp / dt))
    return {"text": txt, "comp_toks": comp, "prompt_toks": int(u.get("prompt_tokens", 0)), "cached_toks": cached, "tps": round(tps, 2), "wall_s": round(dt, 3)}


def detect_model(base: str, explicit: str) -> str:
    return explicit if explicit else http_json(f"{base}/v1/models", timeout=15)["data"][0]["id"]


def run_suite_on_server(base: str, model_arg: str, soak_tokens: int = 0) -> dict:
    model = detect_model(base, model_arg)
    out = {"model": model}
    for name in ("golden_64", "quicksort_256"):
        p, n = PROMPTS[name]
        out[name] = chat(base, model, [{"role": "user", "content": p}], n, 0.0)
    q58 = make_haystack(5800, "739418", "audit-5k8") + "\nQuestion: What is the exact six-digit audit-5k8 verification passkey? Reply concisely."
    r58 = chat(base, model, [{"role": "user", "content": q58}], 64, 0.0)
    r58["passkey_ok"] = ("739418" in r58["text"])
    out["niah_5k8"] = r58

    ps, ns = PROMPTS["sample_t06"]
    rs = chat(base, model, [{"role": "user", "content": ps}], ns, 0.6)
    rs["valid"] = (len(rs["text"].strip()) >= 20 and rs["comp_toks"] >= 16 and "\ufffd" not in rs["text"])
    out["sample_t06"] = rs

    salt_a, salt_b = f"tp-salt-a-{uuid.uuid4().hex[:8]}", f"tp-salt-b-{uuid.uuid4().hex[:8]}"
    m1 = [{"role": "user", "content": make_haystack(4096, "842915", "salt-evict") + "\nAcknowledge with OK only."}]
    t1 = chat(base, model, m1, 16, 0.0, salt=salt_a)
    _ = chat(base, model, [{"role": "user", "content": "Say hello in one word."}], 16, 0.0, salt=salt_b)
    m2 = m1 + [{"role": "assistant", "content": t1["text"] or "OK"}, {"role": "user", "content": "Now state the exact six-digit salt-evict verification passkey."}]
    t2 = chat(base, model, m2, 32, 0.0, salt=salt_a)
    out["cache_salt"] = {
        "turn1_prompt": t1["prompt_toks"], "turn2_cached": t2["cached_toks"], "turn2_text": t2["text"],
        "passkey_ok": ("842915" in t2["text"]), "restored_ok": (t2["cached_toks"] >= 3000),
    }

    if soak_tokens > 0:
        done_toks, reqs, errs, t0 = 0, 0, 0, time.perf_counter()
        short_p = "Count from 1 to 60 separated by commas."
        long_p = (FILLER * 36) + "\nSummarize the repeated theme and list 20 numbered checkpoints."
        while done_toks < soak_tokens:
            p_cur, n_cur = (long_p, 256) if (reqs % 5 == 0) else (short_p, 192)
            r = chat(base, model, [{"role": "user", "content": p_cur}], n_cur, 0.0)
            if r["comp_toks"] == 0 or not r["text"].strip():
                errs += 1
            done_toks += r["comp_toks"]
            reqs += 1
        dt = max(time.perf_counter() - t0, 1e-6)
        out["soak"] = {"tokens": done_toks, "requests": reqs, "errors": errs, "wall_s": round(dt, 2), "avg_tps": round(done_toks / dt, 2)}
    return out


def spawn_and_run(args, mode: str, gpus: str, soak_tokens: int) -> dict:
    tmp_bin, log_path = f"/tmp/orlm_parity_{mode}_{os.getpid()}", f"/tmp/orlm_parity_{mode}_{os.getpid()}.log"
    shutil.copy2(args.bin, tmp_bin)
    cmd = [
        tmp_bin, "serve", "-m", args.model_path, "--gpus", gpus, "--parallel", mode,
        "--tp-allreduce", args.tp_allreduce, "--mtp-draft", str(args.mtp_draft),
        "--max-batch", str(args.max_batch), "--port", str(args.spawn_port),
    ]
    if not args.cuda_graph:
        cmd.append("--no-cuda-graph")
    if args.no_mtp:
        cmd.append("--no-mtp")
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    base = f"http://{args.host}:{args.spawn_port}"
    try:
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                break
            try:
                if http_json(f"{base}/health", timeout=2).get("status") == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise RuntimeError(f"Server ({mode}) failed to start; see {log_path}")
        return run_suite_on_server(base, args.model, soak_tokens=soak_tokens)
    finally:
        proc.kill()
        proc.wait()
        log_f.close()
        for p in (tmp_bin, log_path):
            if os.path.exists(p):
                os.remove(p)


def compare_runs(pp: dict, tp: dict) -> dict:
    sims = {}
    for k in ("golden_64", "quicksort_256", "niah_5k8"):
        a, b = pp[k]["text"], tp[k]["text"]
        sims[k] = {"match_ratio": round(difflib.SequenceMatcher(None, a, b).ratio(), 5), "exact": (a == b), "pp_tps": pp[k]["tps"], "tp_tps": tp[k]["tps"]}
    passed = (
        sims["golden_64"]["match_ratio"] >= 0.995 and sims["quicksort_256"]["match_ratio"] >= 0.995
        and pp["niah_5k8"]["passkey_ok"] and tp["niah_5k8"]["passkey_ok"]
        and pp["sample_t06"]["valid"] and tp["sample_t06"]["valid"]
        and pp["cache_salt"]["passkey_ok"] and tp["cache_salt"]["passkey_ok"] and tp["cache_salt"]["restored_ok"]
        and tp.get("soak", {}).get("errors", 0) == 0
    )
    return {"passed": passed, "parity": sims, "pp": pp, "tp": tp}


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify PP vs TP=2 parity, cache_salt, and soak")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--pp-port", type=int, default=9001)
    ap.add_argument("--tp-port", type=int, default=9002)
    ap.add_argument("--model", default="")
    ap.add_argument("--auto-spawn", action="store_true")
    ap.add_argument("--bin", default="./zig-out/bin/orlm")
    ap.add_argument("--model-path", default="/opt/models/Qwen3.8-27B-FP8")
    ap.add_argument("--pp-gpus", default="0")
    ap.add_argument("--tp-gpus", default="0,0")
    ap.add_argument("--tp-allreduce", default="host")
    ap.add_argument("--mtp-draft", type=int, default=3)
    ap.add_argument("--max-batch", type=int, default=1)
    ap.add_argument("--spawn-port", type=int, default=9092)
    ap.add_argument("--cuda-graph", action="store_true", default=True)
    ap.add_argument("--no-cuda-graph", dest="cuda_graph", action="store_false")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--soak-tokens", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.auto_spawn:
        pp = spawn_and_run(args, "pp", args.pp_gpus, soak_tokens=0)
        tp = spawn_and_run(args, "tp", args.tp_gpus, soak_tokens=args.soak_tokens)
    else:
        pp = run_suite_on_server(f"http://{args.host}:{args.pp_port}", args.model, soak_tokens=0)
        tp = run_suite_on_server(f"http://{args.host}:{args.tp_port}", args.model, soak_tokens=args.soak_tokens)

    rep = compare_runs(pp, tp)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps({"passed": rep["passed"], "parity": rep["parity"], "niah_ok": [pp["niah_5k8"]["passkey_ok"], tp["niah_5k8"]["passkey_ok"]], "salt_tp": tp["cache_salt"], "soak": tp.get("soak")}, indent=2, ensure_ascii=False))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
