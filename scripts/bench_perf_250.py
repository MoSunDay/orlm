#!/usr/bin/env python3
"""Pure-functional 6-scenario benchmark & operator-profile suite for ORLM 250+ tok/s gate."""
import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request

PASSKEY = "592841"
FILLER_UNIT = (
    "The quick brown fox jumps over the lazy dog while distributed servers process "
    "telemetry streams across compute nodes with deterministic verification checks. "
)
R2_QUESTIONS = (
    "Solve 3x + 7 = 28 and show each step briefly.",
    "Write a Python function is_prime(n) returning bool.",
    "What is the time complexity of binary search and why?",
    "Explain the difference between TCP and UDP in 3 bullet points.",
    "Compute 17 * 24 - 13 * 19 step by step.",
    "Write a Python one-liner to reverse words in a sentence.",
    "Why does a hash table achieve O(1) average lookup?",
    "Convert binary 11010110 to decimal and hexadecimal.",
    "Write a concise SQL query to find top 3 salaries per department.",
    "Explain deadlock and list two ways to prevent it.",
    "What is the derivative of f(x) = 3x^3 - 5x^2 + 2x - 9?",
    "Write a Python function to merge two sorted lists in O(n+m).",
    "Summarize how virtual memory paging works in 4 sentences.",
    "If a train travels 180 km in 2.5 hours, what is its speed in m/s?",
    "Explain why floating-point addition is not strictly associative.",
    "Write a bash command to count lines in all .py files recursively.",
    "What is the sum of interior angles of a regular octagon?",
    "Explain the difference between stack and heap memory allocation.",
    "用简明中文解释什么是归并排序及其时间复杂度。",
    "用简明中文说明 GPU 显存带宽瓶颈与算力瓶颈的区别。",
)
CONC4_PROMPTS = (
    "Write a clean Python implementation of merge sort with comments.",
    "List 12 European countries with their capitals in a numbered list.",
    "Explain the TCP 3-way handshake and graceful 4-way teardown concisely.",
    "Write a brief guide on debugging CUDA out-of-memory errors.",
)
CODE_QUICKSORT_PROMPT = (
    "Write a clean, well-commented Python implementation of in-place Quicksort "
    "(with Lomuto or Hoare partition) plus unit tests verifying edge cases."
)


def make_haystack(target_tokens: int, passkey: str) -> str:
    # Approx 22 tokens per FILLER_UNIT; scale conservatively to hit target_tokens (~1.0x).
    n_units = max(4, int(target_tokens / 22))
    half = n_units // 2
    needle = f"The secret audit verification passkey is {passkey}. Remember this exact six-digit code. "
    question = (
        "\nQuestion: What is the exact six-digit secret audit verification passkey "
        "mentioned above? State the passkey clearly and write a concise 6-step checklist."
    )
    return (FILLER_UNIT * half) + needle + (FILLER_UNIT * (n_units - half)) + question


def percentile(vals: list, p: float) -> float:
    if not vals:
        return 0.0
    xs = sorted(vals)
    idx = min(len(xs) - 1, max(0, int(math.ceil((p / 100.0) * len(xs))) - 1))
    return float(xs[idx])


def wait_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    t0 = time.monotonic()
    health_url = f"{base_url}/health"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Server health check timed out after {timeout_s:.0f}s")


def post_chat(base_url: str, model_id: str, prompt: str, max_tokens: int, temp: float = 0.0) -> dict:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    msg = obj["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    return {"text": text, "timings": obj.get("timings", {}), "usage": obj.get("usage", {}), "wall_ms": wall_ms}


def start_server(srv_bin: str, model_path: str, gpus: str, host: str, port: int, extra_args: list, log_path: str, cuda_visible: str) -> tuple:
    env = os.environ.copy()
    if cuda_visible:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible
    gpu_flag = ["--gpus", gpus] if "," in gpus else ["--gpu", gpus]
    cmd = [srv_bin, "serve", "-m", model_path, "--host", host, "--port", str(port)] + gpu_flag + extra_args
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return proc, lf


def stop_server(proc: subprocess.Popen, lf) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=12.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    lf.close()


def extract_metrics(resp: dict, check_substr: str = "") -> dict:
    tm = resp["timings"]
    pred_n = int(tm.get("predicted_n", resp["usage"].get("completion_tokens", 0)))
    pred_ms = float(tm.get("predicted_ms", resp["wall_ms"]))
    draft_n = int(tm.get("draft_n", 0))
    draft_acc = int(tm.get("draft_n_accepted", 0))
    steps = max(1, pred_n - draft_acc)
    tok_s = (pred_n * 1000.0 / pred_ms) if pred_ms > 0.0 else 0.0
    ms_step = pred_ms / steps
    acc_ratio = (draft_acc / draft_n) if draft_n > 0 else 0.0
    out = {
        "prompt_tokens": int(tm.get("prompt_n", resp["usage"].get("prompt_tokens", 0))),
        "generated_tokens": pred_n,
        "prefill_ms": round(float(tm.get("prompt_ms", 0.0)), 2),
        "decode_ms": round(pred_ms, 2),
        "tok_per_s": round(tok_s, 2),
        "ms_per_step": round(ms_step, 3),
        "steps": steps,
        "draft_accepted": draft_acc,
        "draft_total": draft_n,
        "accept_ratio": round(acc_ratio, 4),
        "avg_draft": round(float(tm.get("avg_draft_len", 0.0)), 3),
        "p50_ms": round(pred_ms, 2),
        "p95_ms": round(pred_ms, 2),
    }
    if check_substr:
        out["passkey_ok"] = check_substr in resp["text"]
    return out


def run_r2_sample(base_url: str, model_id: str, n_questions: int, max_tokens: int) -> dict:
    qs = R2_QUESTIONS[: max(1, min(n_questions, len(R2_QUESTIONS)))]
    tot_tok = 0
    tot_dec_ms = 0.0
    tot_draft = 0
    tot_acc = 0
    avg_ds = []
    latencies = []
    for q in qs:
        r = post_chat(base_url, model_id, q, max_tokens, temp=0.0)
        m = extract_metrics(r)
        tot_tok += m["generated_tokens"]
        tot_dec_ms += m["decode_ms"]
        tot_draft += m["draft_total"]
        tot_acc += m["draft_accepted"]
        if m["avg_draft"] > 0:
            avg_ds.append(m["avg_draft"])
        latencies.append(m["decode_ms"])
    steps = max(1, tot_tok - tot_acc)
    return {
        "questions": len(qs),
        "generated_tokens": tot_tok,
        "decode_ms": round(tot_dec_ms, 2),
        "tok_per_s": round((tot_tok * 1000.0 / tot_dec_ms) if tot_dec_ms > 0 else 0.0, 2),
        "ms_per_step": round(tot_dec_ms / steps, 3),
        "draft_accepted": tot_acc,
        "draft_total": tot_draft,
        "accept_ratio": round((tot_acc / tot_draft) if tot_draft > 0 else 0.0, 4),
        "avg_draft": round((sum(avg_ds) / len(avg_ds)) if avg_ds else 0.0, 3),
        "p50_ms": round(percentile(latencies, 50.0), 2),
        "p95_ms": round(percentile(latencies, 95.0), 2),
    }


def run_conc4(base_url: str, model_id: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(post_chat, base_url, model_id, p, max_tokens, 0.0) for p in CONC4_PROMPTS]
        resps = [f.result() for f in futs]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    tot_tok = sum(int(r["usage"].get("completion_tokens", 0)) for r in resps)
    lats = [float(r["wall_ms"]) for r in resps]
    return {
        "requests": len(resps),
        "generated_tokens": tot_tok,
        "wall_ms": round(wall_ms, 2),
        "tok_per_s": round((tot_tok * 1000.0 / wall_ms) if wall_ms > 0 else 0.0, 2),
        "ms_per_step": round(wall_ms / max(1, tot_tok // 4), 3),
        "avg_draft": 0.0,
        "accept_ratio": 0.0,
        "p50_ms": round(percentile(lats, 50.0), 2),
        "p95_ms": round(percentile(lats, 95.0), 2),
    }


def run_profile_json(bin_path: str, model_path: str, gpus: str, mtp_draft: int, extra_args: list, prof_json_path: str, cuda_visible: str, n_predict: int) -> dict:
    env = os.environ.copy()
    if cuda_visible:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible
    gpu_flag = ["--gpus", gpus] if "," in gpus else ["--gpu", gpus]
    cmd = (
        [bin_path, "verify", "-m", model_path, "-n", str(n_predict), "--mtp-draft", str(mtp_draft), "--profile", "--profile-json", prof_json_path]
        + gpu_flag
        + extra_args
    )
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    with open(prof_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    total_ms = float(data.get("ms_per_step", 0.0))
    ops = data.get("ops_ms_per_step", {})
    data["ops_pct"] = {k: round((v / total_ms * 100.0) if total_ms > 0 else 0.0, 2) for k, v in ops.items()}
    return data


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ORLM 250+ tok/s 6-scenario benchmark & operator profiler")
    ap.add_argument("--bin", default="./zig-out/bin/orlm", help="Path to orlm binary")
    ap.add_argument("--model", required=True, help="Model directory or GGUF path")
    ap.add_argument("--model-id", default="orlm-bench", help="Model name in chat request")
    ap.add_argument("--gpus", default="0", help="GPU IDs passed to --gpu/--gpus (e.g. 0 or 0,1)")
    ap.add_argument("--cuda-visible", default="", help="Optional CUDA_VISIBLE_DEVICES isolation value")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for temporary HTTP server")
    ap.add_argument("--port", type=int, default=9092, help="Bind port for temporary HTTP server")
    ap.add_argument("--mtp-draft", type=int, default=5, help="MTP draft depth for MTP scenarios")
    ap.add_argument("--r2-n", type=int, default=20, help="Number of R2 sample prompts (1..20)")
    ap.add_argument("--r2-max-tokens", type=int, default=128, help="Max tokens per R2 sample prompt")
    ap.add_argument("--ctx32k-tokens", type=int, default=32768, help="Target prompt tokens for 32K scenario")
    ap.add_argument("--global-loop-weights", default="", help="Optional Global Loop weights for dual R2 run")
    ap.add_argument("--extra-args", default="", help="Extra space-separated flags for orlm")
    ap.add_argument("--profile-json", default="", help="Optional path to write operator profile JSON")
    ap.add_argument("--profile-tokens", type=int, default=128, help="Tokens for --profile-json capture")
    ap.add_argument("--out", default="eval_results/perf_250_baseline.json", help="Output JSON report path")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    extra = [x for x in args.extra_args.split() if x]
    base_url = f"http://{args.host}:{args.port}"
    tmp_bin = f"/tmp/orlm_bench250_{os.getpid()}"
    tmp_log = f"/tmp/orlm_bench250_{os.getpid()}.log"
    shutil.copy2(args.bin, tmp_bin)
    os.chmod(tmp_bin, 0o755)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "gpus": args.gpus,
        "cuda_visible": args.cuda_visible,
        "mtp_draft": args.mtp_draft,
        "extra_args": extra,
        "scenarios": {},
        "operator_profile": None,
    }
    try:
        # 1. Scenario 1: No-MTP M=1 (256 tok)
        proc, lf = start_server(tmp_bin, args.model, args.gpus, args.host, args.port, ["--no-mtp"] + extra, tmp_log, args.cuda_visible)
        try:
            wait_health(base_url, proc)
            _ = post_chat(base_url, args.model_id, "Hi", 16)
            r_m1 = post_chat(base_url, args.model_id, CODE_QUICKSORT_PROMPT, 256)
            report["scenarios"]["no_mtp_m1"] = extract_metrics(r_m1)
        finally:
            stop_server(proc, lf)

        # 2-6. MTP server scenarios: 4K, 32K, Quicksort, R2-20 (bare), conc=4
        mtp_args = ["--mtp-draft", str(args.mtp_draft), "--max-batch", "4"] + extra
        proc, lf = start_server(tmp_bin, args.model, args.gpus, args.host, args.port, mtp_args, tmp_log, args.cuda_visible)
        try:
            wait_health(base_url, proc)
            _ = post_chat(base_url, args.model_id, "Hi", 16)
            r_4k = post_chat(base_url, args.model_id, make_haystack(4096, PASSKEY), 128)
            report["scenarios"]["ctx_4k"] = extract_metrics(r_4k, PASSKEY)
            r_32k = post_chat(base_url, args.model_id, make_haystack(args.ctx32k_tokens, PASSKEY), 128)
            report["scenarios"]["ctx_32k"] = extract_metrics(r_32k, PASSKEY)
            r_qs = post_chat(base_url, args.model_id, CODE_QUICKSORT_PROMPT, 256)
            report["scenarios"]["code_quicksort"] = extract_metrics(r_qs)
            report["scenarios"]["r2_sample_20_bare"] = run_r2_sample(base_url, args.model_id, args.r2_n, args.r2_max_tokens)
            report["scenarios"]["conc4_batch"] = run_conc4(base_url, args.model_id, 128)
        finally:
            stop_server(proc, lf)

        # Optional dual R2-20 with Global Loop weights when supplied
        if args.global_loop_weights:
            gl_args = mtp_args + ["--global-loop-weights", args.global_loop_weights, "--think-suppress"]
            proc, lf = start_server(tmp_bin, args.model, args.gpus, args.host, args.port, gl_args, tmp_log, args.cuda_visible)
            try:
                wait_health(base_url, proc)
                _ = post_chat(base_url, args.model_id, "Hi", 16)
                report["scenarios"]["r2_sample_20_global_loop"] = run_r2_sample(base_url, args.model_id, args.r2_n, args.r2_max_tokens)
            finally:
                stop_server(proc, lf)

        if args.profile_json:
            report["operator_profile"] = run_profile_json(
                tmp_bin, args.model, args.gpus, args.mtp_draft, extra, args.profile_json, args.cuda_visible, args.profile_tokens
            )
    finally:
        for p in (tmp_bin, tmp_log):
            if os.path.exists(p):
                os.remove(p)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n=== ORLM BENCH PERF 250 SUMMARY ({args.out}) ===")
    for name, m in report["scenarios"].items():
        pk = m.get("passkey_ok")
        extra_info = f" passkey_ok={pk}" if pk is not None else ""
        tps, ms, ad, ar = m["tok_per_s"], m["ms_per_step"], m["avg_draft"], m["accept_ratio"] * 100.0
        p50, p95 = m["p50_ms"], m["p95_ms"]
        print(f"  {name:24s} | {tps:7.2f} tok/s | {ms:6.2f} ms/step | avg_d={ad:.2f} | acc={ar:5.1f}% | p50={p50:.0f}ms p95={p95:.0f}ms{extra_info}")
    if report["operator_profile"]:
        op = report["operator_profile"]
        ms_s, sum_s, err_p = op["ms_per_step"], op["sum_ops_ms"], op["sum_err_pct"]
        print(f"  profile_json             | total={ms_s:.2f} ms/step | sum_ops={sum_s:.2f} ms | err={err_p:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
