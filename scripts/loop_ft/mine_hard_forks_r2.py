#!/usr/bin/env python3
"""Round-2 Counterfactual Hard-Fork Miner (pure functional, zero classes).

Runs Base Qwen4-35B-A3B-FP8 on strictly-disjoint hard verifiable training prompts:
  1. Pass 1 Greedy (temp=0.0, c=4): captures verified anchors + exact greedy `wrong_trace` failures.
  2. Pass 2 Best-of-N Rejection Sampling (temp=0.7, c=4, early-stop + incremental JSONL save) ONLY on
     greedy failures to mine verified-correct `(wrong_trace, good_trace)` Hard-Fork counterfactual pairs!
  3. Packs exact Qwen4 ChatML + <tools> token IDs (`max_seq_len <= 2304`), annotates exact LCP
     `fork_pos`, `y_wrong_id`, `y_good_id`, reserves balanced val split, and writes `train_tokens.bin`
     + `train_meta.json` ready for `orlm dump-hidden --dump-layer 20`.
"""
import argparse
import concurrent.futures
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter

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
        return False
    script = "\n\n".join(list(test_imports or []) + [code] + list(test_list or [])) + "\n"
    tf_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tf_path = tf.name
        proc = subprocess.run([sys.executable, "-I", tf_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s)
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        if tf_path and os.path.exists(tf_path):
            try:
                os.unlink(tf_path)
            except OSError:
                pass


def grade_item_output(item, content, msg_tool_calls=None):
    kind = item["kind"]
    gold = item["answer"]
    if kind == "code_contests":
        ok, _ = ag.grade_code_contests(item, content)
        return ok
    if kind == "mbpp":
        return grade_mbpp_code(content, item.get("test_imports"), item.get("test_list"))
    if kind in ("bfcl_tool", "bfcl_irrelevance"):
        ok, _ = ag.grade_bfcl(item, content, msg_tool_calls)
        return ok
    ans_type = "choice" if kind == "mcq" else "math"
    pred = epb.extract_prediction(content, ans_type)
    return epb.is_correct(pred, str(gold), ans_type)


def query_raw(endpoint, model, item, temperature, max_tokens, seed, timeout, think_suppress=True):
    messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "high",
        "think_suppress": think_suppress,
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
        reasoning = str(msg.get("reasoning_content") or "")
        content = str(msg.get("content") or "")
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
        print(f"[MINE WARN] {item.get('id')} error: {type(e).__name__}: {e}", flush=True)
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


def compute_lcp_fork(tok, item, wrong_res, good_tk):
    """Find exact Longest Common Prefix divergence point between greedy `wrong_trace` and `good_trace`."""
    p_len = good_tk["prompt_len"]
    good_resp = good_tk["tokens"][p_len:]
    w_think = encode_plain(tok, wrong_res.get("reasoning") or "")
    w_ans = encode_plain(tok, wrong_res.get("content") or "")
    wrong_resp = w_think + [THINK_C] + w_ans + [IM_END]
    if not wrong_resp or not good_resp:
        return {"fork_pos": -1, "y_wrong_id": -1, "y_good_id": -1, "lcp_len": 0}
    lcp = 0
    lim = min(len(good_resp), len(wrong_resp))
    while lcp < lim and good_resp[lcp] == wrong_resp[lcp]:
        lcp += 1
    if lcp >= lim:
        return {"fork_pos": -1, "y_wrong_id": -1, "y_good_id": -1, "lcp_len": lcp}
    # Autoregressive position predicting token at index (p_len + lcp) is (p_len + lcp - 1)!
    return {
        "fork_pos": p_len + lcp - 1,
        "y_wrong_id": int(wrong_resp[lcp]),
        "y_good_id": int(good_resp[lcp]),
        "lcp_len": lcp,
    }


def pack_from_raw(raw_path, items_by_id, tok, out_dir, max_seq_len, max_anchors, seed):
    rows = [json.loads(l) for l in open(raw_path, "r", encoding="utf-8") if l.strip()]
    flip_samples, anchor_samples = [], []
    skipped_len = 0
    lcp_nonzero = 0
    for r in rows:
        it = items_by_id.get(r["id"])
        if it is None:
            continue
        tk = build_exact_qwen4_tokens(tok, it, r["reasoning"], r["content"], max_seq_len)
        if tk is None:
            skipped_len += 1
            continue
        if r["tag"] == "hard_flip":
            fk = compute_lcp_fork(tok, it, r.get("wrong_trace") or {}, tk)
            if fk["lcp_len"] >= 3:
                lcp_nonzero += 1
            flip_samples.append({
                "id": it["id"], "dataset": it["benchmark"], "tier": it.get("tier", "hard"),
                "is_hard_flip": True, "ce_scale": 2.5, "sample_kl_weight": 0.15, **fk, **tk,
            })
        elif r["tag"] == "anchor_ok":
            anchor_samples.append({
                "id": it["id"], "dataset": it["benchmark"], "tier": it.get("tier", "hard"),
                "is_hard_flip": False, "ce_scale": 1.0, "sample_kl_weight": 0.50,
                "fork_pos": -1, "y_wrong_id": -1, "y_good_id": -1, "lcp_len": 0, **tk,
            })

    rng = random.Random(seed)
    rng.shuffle(flip_samples)
    rng.shuffle(anchor_samples)
    if max_anchors > 0 and len(anchor_samples) > max_anchors:
        # Stratified cap preserving Easy + all Hard anchor domains
        by_ds = {}
        for s in anchor_samples:
            by_ds.setdefault(s["dataset"], []).append(s)
        kept_a = []
        idx = 0
        ds_keys = sorted(by_ds.keys())
        while len(kept_a) < max_anchors:
            prog = False
            for dk in ds_keys:
                if idx < len(by_ds[dk]) and len(kept_a) < max_anchors:
                    kept_a.append(by_ds[dk][idx])
                    prog = True
            if not prog:
                break
            idx += 1
        anchor_samples = kept_a

    val_flips_n = min(16, max(4, len(flip_samples) // 6)) if len(flip_samples) >= 8 else len(flip_samples) // 2
    val_anchors_n = min(16, max(4, len(anchor_samples) // 10))
    val_set = [{**s, "is_val": True} for s in (flip_samples[:val_flips_n] + anchor_samples[:val_anchors_n])]
    tr_flips = [{**s, "is_val": False} for s in flip_samples[val_flips_n:]]
    tr_anchors = [{**s, "is_val": False} for s in anchor_samples[val_anchors_n:]]

    # 2x upsample hard_flips so counterfactual fork supervision dominates training steps
    tr_pool = tr_flips + tr_flips + tr_anchors
    rng.shuffle(tr_pool)
    all_samples = val_set + tr_pool

    bin_path = os.path.join(out_dir, "train_tokens.bin")
    with open(bin_path, "wb") as bf:
        bf.write(struct.pack("<I", len(all_samples)))
        for s in all_samples:
            bf.write(struct.pack("<I", s["seq_len"]))
            bf.write(struct.pack(f"<{s['seq_len']}i", *s["tokens"]))

    meta_path = os.path.join(out_dir, "train_meta.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(all_samples, mf, ensure_ascii=False)

    tot_tok = sum(s["seq_len"] for s in all_samples)
    summary = {
        "val_n": len(val_set),
        "val_flips": val_flips_n,
        "val_anchors": val_anchors_n,
        "train_n": len(tr_pool),
        "unique_flips": len(flip_samples),
        "flips_lcp_ge3": lcp_nonzero,
        "anchors": len(anchor_samples),
        "skipped_len": skipped_len,
        "total_tokens": tot_tok,
        "est_h20_gb": round(tot_tok * 8192 * 2 / (1024 ** 3), 2),
        "flips_by_ds": dict(Counter(s["dataset"] for s in flip_samples)),
        "anchors_by_ds": dict(Counter(s["dataset"] for s in anchor_samples)),
    }
    with open(os.path.join(out_dir, "pack_summary.json"), "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print("[PACK DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:9001")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--model-dir", default="/opt/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--prompts", default="/root/orlm/eval_data/hard_train_pool_r2.jsonl")
    ap.add_argument("--out-dir", default="/root/orlm/loop_ft_r2_data")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--max-anchors", type=int, default=160)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--bon-k", type=int, default=6)
    ap.add_argument("--target-flips", type=int, default=180)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pack-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = load_hf_fast_tokenizer(args.model_dir)
    items = [json.loads(l) for l in open(args.prompts, "r", encoding="utf-8") if l.strip()]
    items_by_id = {it["id"]: it for it in items}
    raw_out = os.path.join(args.out_dir, "r2_mined_raw.jsonl")

    if args.pack_only:
        pack_from_raw(raw_out, items_by_id, tok, args.out_dir, args.max_seq_len, args.max_anchors, args.seed)
        return

    print(f"[R2 MINE] Loaded {len(items)} strictly-disjoint hard prompts (max_tok={args.max_tokens}, bon={args.bon_k})", flush=True)
    t0 = time.time()
    greedy_ok = []
    greedy_fail = []  # list of (item, wrong_res)
    done = 0

    def _run_greedy(it):
        return it, query_raw(args.endpoint, args.model, it, 0.0, args.max_tokens, 42, args.timeout, True)

    with open(raw_out, "w", encoding="utf-8") as rf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for it, res in ex.map(_run_greedy, items):
                done += 1
                if res["ok"]:
                    greedy_ok.append((it, res))
                    rf.write(json.dumps({
                        "id": it["id"], "benchmark": it["benchmark"], "category": it.get("category", ""),
                        "tag": "anchor_ok", "reasoning": res["reasoning"], "content": res["content"],
                    }, ensure_ascii=False) + "\n")
                else:
                    greedy_fail.append((it, res))
                if done % 50 == 0 or done == len(items):
                    rf.flush()
                    print(
                        f"[R2 Pass 1 Greedy] {done}/{len(items)} | ok={len(greedy_ok)} fail={len(greedy_fail)} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

        # Pass 2: Best-of-K (temp=0.7) ONLY on greedy failures, early stopping when recovered or target reached!
        t1 = time.time()
        hard_flips = 0
        remaining = list(greedy_fail)
        for attempt in range(args.bon_k):
            if not remaining or hard_flips >= args.target_flips:
                break
            next_rem = []
            seed_now = 2000 + attempt * 131
            temp_now = 0.65 if attempt < 3 else 0.80

            def _run_sample(pair, _sd=seed_now, _tp=temp_now):
                it, wres = pair
                return it, wres, query_raw(args.endpoint, args.model, it, _tp, args.max_tokens, _sd, args.timeout, True)

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                for it, wres, gres in ex.map(_run_sample, remaining):
                    if gres["ok"]:
                        hard_flips += 1
                        rf.write(json.dumps({
                            "id": it["id"], "benchmark": it["benchmark"], "category": it.get("category", ""),
                            "tag": "hard_flip", "reasoning": gres["reasoning"], "content": gres["content"],
                            "wrong_trace": {"reasoning": wres["reasoning"], "content": wres["content"], "finish_reason": wres.get("finish_reason", "")},
                        }, ensure_ascii=False) + "\n")
                    else:
                        next_rem.append((it, wres))
            rf.flush()
            print(
                f"[R2 Pass 2 BoN {attempt+1}/{args.bon_k}] recovered={hard_flips}/{len(greedy_fail)} still_fail={len(next_rem)} ({time.time()-t1:.0f}s)",
                flush=True,
            )
            remaining = next_rem

    pack_from_raw(raw_out, items_by_id, tok, args.out_dir, args.max_seq_len, args.max_anchors, args.seed)


if __name__ == "__main__":
    main()
