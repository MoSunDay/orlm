#!/usr/bin/env python3
"""On-Policy Verified Rejection Sampling (RFT) + Best-of-N trajectory miner for GLM-5.4 Loop FT.

Pure functional design (no classes). Runs Base Qwen4-35B-A3B-FP8 on strictly-disjoint
verifiable public training prompts:
  1. Greedy pass (temp=0.0, c=4): separates verified-correct anchors from hard failures.
  2. Best-of-4 Rejection Sampling (temp=0.7, c=4) ONLY on greedy failures to discover
     verified-correct on-policy reasoning trajectories (`is_hard_flip=True`).
  3. Tokenizes using Qwen4's exact `applyQwen4ChatTemplate` (bit-exact with ORLM
     `src/text/chat_template.zig`, including native `<tools>` + `<tool_call>` XML!)
     and exports `train_tokens.bin` + `train_meta.json` for `orlm dump-hidden`.
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_SCRIPTS = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, PARENT_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_public_bench as epb
import eval_agentic_graders as ag

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

IM_START = 248045
IM_END = 248046
THINK_O = 248068
THINK_C = 248069


def load_hf_fast_tokenizer(model_dir):
    from tokenizers import Tokenizer
    cand1 = os.path.join(model_dir, "tokenizer.json")
    cand2 = os.path.join(model_dir, "tokenizer-compat", "tokenizer.json")
    return Tokenizer.from_file(cand1 if os.path.exists(cand1) else cand2)


def encode_plain(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def grade_mbpp_code(content, test_imports, test_list, timeout_s=3):
    code = ag._extract_python_code(content)
    if not code or len(code.strip()) < 10:
        return False, "empty_code"
    parts = list(test_imports or []) + [code] + list(test_list or [])
    script = "\n\n".join(parts) + "\n"
    tf_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tf_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        return proc.returncode == 0, ("pass" if proc.returncode == 0 else "fail")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception:
        return False, "exec_err"
    finally:
        if tf_path and os.path.exists(tf_path):
            try:
                os.unlink(tf_path)
            except OSError:
                pass


def grade_item_output(item, content, msg_tool_calls=None):
    kind = item["kind"]
    gold = item["answer"]
    if kind == "mbpp":
        ok, _ = grade_mbpp_code(content, item.get("test_imports"), item.get("test_list"))
        return ok
    if kind in ("bfcl_tool", "bfcl_irrelevance"):
        ok, _ = ag.grade_bfcl(item, content, msg_tool_calls)
        return ok
    ans_type = "choice" if kind == "mcq" else "math"
    pred = epb.extract_prediction(content, ans_type)
    return epb.is_correct(pred, str(gold), ans_type)


def query_raw(endpoint, model, item, temperature, max_tokens, seed, timeout):
    messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "high",
        "think_suppress": True,
        "seed": seed,
    }
    if item.get("tools"):
        body["tools"] = item["tools"]
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ch = data["choices"][0]
        msg = ch.get("message", {})
        usage = data.get("usage", {})
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        finish = ch.get("finish_reason") or ""
        ok = False
        if finish == "stop" and (content.strip() or msg.get("tool_calls")):
            ok = grade_item_output(item, content, msg.get("tool_calls"))
        return {
            "ok": ok,
            "finish_reason": finish,
            "reasoning": reasoning,
            "content": content,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        }
    except Exception as e:
        print(f"[RFT WARN] {item.get('id')} error: {type(e).__name__}: {e}", flush=True)
        return {"ok": False, "finish_reason": "error", "reasoning": "", "content": "", "error": str(e)}


def build_exact_qwen4_tokens(tok, item, reasoning, content, max_seq_len):
    """Exact bit-for-bit replica of ORLM `src/text/chat_template.zig::applyQwen4ChatTemplate`."""
    sys_body = "system\nReasoning effort is set to high."
    tools = item.get("tools") or []
    if tools:
        tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        sys_body += (
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tool_lines}\n</tools>\n\n"
            "If you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        )

    prompt_ids = [IM_START] + encode_plain(tok, sys_body) + [IM_END] + encode_plain(tok, "\n")
    messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    for m in messages:
        role = "system" if m.get("role") == "developer" else m.get("role", "user")
        txt = m.get("content") or ""
        if role in ("system", "user"):
            prompt_ids += [IM_START] + encode_plain(tok, f"{role}\n{txt}") + [IM_END] + encode_plain(tok, "\n")
        elif role == "assistant":
            prompt_ids += (
                [IM_START]
                + encode_plain(tok, "assistant\n")
                + [THINK_O]
                + encode_plain(tok, (m.get("reasoning_content") or "").strip())
                + [THINK_C]
                + encode_plain(tok, txt.strip())
                + [IM_END]
                + encode_plain(tok, "\n")
            )
    prompt_ids += [IM_START] + encode_plain(tok, "assistant\n") + [THINK_O]

    think_ids = encode_plain(tok, reasoning)
    ans_ids = encode_plain(tok, content)
    full_ids = prompt_ids + think_ids + [THINK_C] + ans_ids + [IM_END]
    if len(full_ids) > max_seq_len or len(ans_ids) < 1:
        return None
    return {
        "prompt_len": len(prompt_ids),
        "think_end_pos": len(prompt_ids) + len(think_ids),
        "seq_len": len(full_ids),
        "tokens": full_ids,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:9001")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--model-dir", default="/opt/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--prompts", default="/root/orlm/eval_data/rft_train_prompts.jsonl")
    ap.add_argument("--out-dir", default="/root/orlm/loop_ft_rft_data")
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--max-seq-len", type=int, default=1280)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--bon-k", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = load_hf_fast_tokenizer(args.model_dir)
    items = [json.loads(l) for l in open(args.prompts, "r", encoding="utf-8") if l.strip()]
    print(f"[RFT] Loaded {len(items)} strictly-disjoint verifiable train prompts", flush=True)

    # Pass 1: Greedy temp=0.0 across all disjoint prompts
    t0 = time.time()
    greedy_ok = []
    greedy_fail = []
    done = 0

    def _run_greedy(it):
        return it, query_raw(args.endpoint, args.model, it, 0.0, args.max_tokens, 42, args.timeout)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for it, res in ex.map(_run_greedy, items):
            done += 1
            if res["ok"]:
                greedy_ok.append((it, res))
            else:
                greedy_fail.append(it)
            if done % 80 == 0 or done == len(items):
                print(
                    f"[RFT Pass 1 Greedy] {done}/{len(items)} | ok={len(greedy_ok)} fail={len(greedy_fail)} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    # Pass 2: Best-of-K Rejection Sampling (temp=0.7) on greedy failures to mine hard_flips!
    t1 = time.time()
    hard_flips = []
    remaining = list(greedy_fail)
    for attempt in range(args.bon_k):
        if not remaining:
            break
        next_rem = []
        seed_now = 1000 + attempt * 97

        def _run_sample(it, _sd=seed_now):
            return it, query_raw(args.endpoint, args.model, it, 0.7, args.max_tokens, _sd, args.timeout)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for it, res in ex.map(_run_sample, remaining):
                if res["ok"]:
                    hard_flips.append((it, res))
                else:
                    next_rem.append(it)
        print(
            f"[RFT Pass 2 BoN try {attempt+1}/{args.bon_k}] recovered={len(hard_flips)}/{len(greedy_fail)} still_fail={len(next_rem)} ({time.time()-t1:.0f}s)",
            flush=True,
        )
        remaining = next_rem

    # Save raw mined trajectories for reproducibility
    raw_out = os.path.join(args.out_dir, "rft_mined_raw.jsonl")
    with open(raw_out, "w", encoding="utf-8") as rf:
        for tag, lst in [("hard_flip", hard_flips), ("anchor_ok", greedy_ok)]:
            for it, res in lst:
                rf.write(json.dumps({
                    "id": it["id"], "benchmark": it["benchmark"], "category": it.get("category", ""),
                    "tag": tag, "reasoning": res["reasoning"], "content": res["content"],
                }, ensure_ascii=False) + "\n")

    # Tokenize into exact Qwen4 ChatML + <tools> format!
    flip_samples = []
    anchor_samples = []
    skipped_len = 0
    for it, res in hard_flips:
        tk = build_exact_qwen4_tokens(tok, it, res["reasoning"], res["content"], args.max_seq_len)
        if tk is None:
            skipped_len += 1
            continue
        flip_samples.append({
            "id": it["id"], "dataset": it["benchmark"], "is_hard_flip": True,
            "ce_scale": 2.5, "sample_kl_weight": 0.25, **tk,
        })

    for it, res in greedy_ok:
        tk = build_exact_qwen4_tokens(tok, it, res["reasoning"], res["content"], args.max_seq_len)
        if tk is None:
            skipped_len += 1
            continue
        anchor_samples.append({
            "id": it["id"], "dataset": it["benchmark"], "is_hard_flip": False,
            "ce_scale": 1.0, "sample_kl_weight": 0.70, **tk,
        })

    rng = random.Random(args.seed)
    rng.shuffle(flip_samples)
    rng.shuffle(anchor_samples)

    # Reserve balanced val set at head of list (train_loop_ft.py uses indices 0..val_n-1):
    # up to 16 hard_flips + 24 anchors = 40 val samples!
    val_flips_n = min(16, max(4, len(flip_samples) // 5)) if len(flip_samples) >= 8 else len(flip_samples) // 2
    val_anchors_n = min(24, max(8, len(anchor_samples) // 15))
    val_set = [{**s, "is_val": True} for s in (flip_samples[:val_flips_n] + anchor_samples[:val_anchors_n])]
    tr_flips = [{**s, "is_val": False} for s in flip_samples[val_flips_n:]]
    tr_anchors = [{**s, "is_val": False} for s in anchor_samples[val_anchors_n:]]

    # Duplicate hard_flips 2x in train pool so hard reasoning corrections get strong representation!
    tr_pool = tr_flips + tr_flips + tr_anchors
    rng.shuffle(tr_pool)
    all_samples = val_set + tr_pool

    bin_path = os.path.join(args.out_dir, "train_tokens.bin")
    with open(bin_path, "wb") as bf:
        bf.write(struct.pack("<I", len(all_samples)))
        for s in all_samples:
            bf.write(struct.pack("<I", s["seq_len"]))
            bf.write(struct.pack(f"<{s['seq_len']}i", *s["tokens"]))

    meta_path = os.path.join(args.out_dir, "train_meta.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(all_samples, mf, ensure_ascii=False)

    from collections import Counter
    tot_tok = sum(s["seq_len"] for s in all_samples)
    print(
        f"[RFT DONE] val={len(val_set)} (flips={val_flips_n}, anchors={val_anchors_n}) | "
        f"train={len(tr_pool)} (unique_flips={len(tr_flips)}x2, anchors={len(tr_anchors)}) | "
        f"skipped_len={skipped_len} | total_toks={tot_tok} (~{tot_tok*8192*2/1e9:.2f}GB FP16 H20)",
        flush=True,
    )
    print("  Flips by dataset:", dict(Counter(s["dataset"] for s in flip_samples)), flush=True)
    print("  Anchors by dataset:", dict(Counter(s["dataset"] for s in anchor_samples)), flush=True)


if __name__ == "__main__":
    main()
