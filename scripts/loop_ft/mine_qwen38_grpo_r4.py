#!/usr/bin/env python3
"""Round-4 TODO 7.4: 3-GPU Work-Stealing On-Policy GRPO Miner & Packer for Qwen3.8-27B-FP8.

Pure functional (0 classes, <= 400 lines).
Enforces strict ZERO overlap against eval_r2_100.jsonl, eval_hard_90_v2.jsonl, and public_eval_500.jsonl.
Mines G=4 mixed-outcome groups across 3 independent Qwen3.8-27B-FP8 endpoints (:9001,:9002,:9003)
and packs exact Qwen3.8 ChatML token streams into `loop_ft_qwen38_r4_data/`.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import queue
import random
import re
import struct
import sys
import threading
import time
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
for d in (SCRIPT_DIR, PARENT_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import build_hard_train_pool_r2 as pool2
import mine_hard_forks_r2 as mine2
import mine_grpo_groups_r3 as grpo3

QWEN38_XHIGH = (
    "Reasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer."
)
TOOLS_INSTR = (
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)


def norm_key(text):
    return hashlib.sha1(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8")).hexdigest()


def filter_strict_zero_eval_overlap(pool, eval_paths):
    ex_prompts, ex_prefixes, ex_bfcl, ex_cc = set(), set(), set(), set()
    for ep in eval_paths:
        for r in pool2.load_jsonl(ep):
            if r.get("prompt"):
                ex_prompts.add(norm_key(r["prompt"]))
                ex_prefixes.add(norm_key(r["prompt"][:160]))
            if r.get("bfcl_id"):
                ex_bfcl.add(r["bfcl_id"])
            if r.get("cc_name"):
                ex_cc.add(str(r["cc_name"]).strip())
    clean, dropped = [], 0
    for it in pool:
        p = it.get("prompt", "")
        if (
            norm_key(p) in ex_prompts
            or norm_key(p[:160]) in ex_prefixes
            or (it.get("bfcl_id") and it["bfcl_id"] in ex_bfcl)
            or (it.get("cc_name") and str(it["cc_name"]).strip() in ex_cc)
        ):
            dropped += 1
            continue
        clean.append(it)
    print(f"[R4 ZERO-LEAK] pool_in={len(pool)} dropped_overlap={dropped} clean_train={len(clean)}", flush=True)
    return clean


HARD_BENCHMARKS = (
    "MathHard-Olympiad", "MathHard-aime25", "MathHard-brumo25", "MathHard-smt25",
    "BFCL-Hard-train", "CodeContests-train", "SuperGPQA-Hard-train",
)


def select_balanced_frontier(clean_pool, seed=2026, hard_only=False):
    rng = random.Random(seed)
    by_bm = {}
    for it in clean_pool:
        bm = it.get("benchmark", "other")
        if hard_only and bm not in HARD_BENCHMARKS:
            continue
        by_bm.setdefault(bm, []).append(it)
    for lst in by_bm.values():
        rng.shuffle(lst)
    priority = [
        "MathHard-Olympiad", "MathHard-aime25", "MathHard-brumo25", "MathHard-smt25",
        "BFCL-Hard-train", "CodeContests-train", "SuperGPQA-Hard-train",
        "MATH-train", "MBPP-train", "BFCL-v3-train", "MMLU-Pro-val", "GSM8K-train",
    ]
    ordered = [b for b in priority if b in by_bm] + [b for b in sorted(by_bm) if b not in priority]
    out, idx = [], 0
    while True:
        prog = False
        for b in ordered:
            if idx < len(by_bm[b]):
                out.append(by_bm[b][idx])
                prog = True
        if not prog:
            break
        idx += 1
    return out


def render_qwen38_prompt(item):
    msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    sys_parts, num_sys = [], 0
    for idx, m in enumerate(msgs):
        if idx == num_sys and m.get("role") in ("system", "developer"):
            t = (m.get("content") or "").strip()
            if t:
                sys_parts.append(t)
            num_sys += 1
    sys_txt = "\n".join(sys_parts)
    tools = item.get("tools") or []
    parts = []
    if tools:
        t_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        block = f"{QWEN38_XHIGH}\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{t_lines}{TOOLS_INSTR}"
        if sys_txt:
            block += f"\n\n{sys_txt}"
        parts.append(f"<|im_start|>system\n{block}<|im_end|>\n")
    elif sys_txt:
        parts.append(f"<|im_start|>system\n{QWEN38_XHIGH}\n\n{sys_txt}<|im_end|>\n")
    else:
        parts.append(f"<|im_start|>system\n{QWEN38_XHIGH}<|im_end|>\n")
    for m in msgs[num_sys:]:
        c = (m.get("content") or "").strip()
        if m.get("role") == "user":
            parts.append(f"<|im_start|>user\n{c}<|im_end|>\n")
        elif m.get("role") == "assistant":
            parts.append(f"<|im_start|>assistant\n{c}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n")
    return "".join(parts)


def build_exact_qwen38_tokens(tok, item, reasoning, content, max_seq_len=2800):
    prompt_str = render_qwen38_prompt(item)
    p_ids = tok.encode(prompt_str, add_special_tokens=False).ids
    r_txt = (reasoning or "").strip()
    c_txt = (content or "").strip()
    if not c_txt:
        return None
    full_reply = f"{r_txt}\n</think>\n\n{c_txt}<|im_end|>" if r_txt else f"</think>\n\n{c_txt}<|im_end|>"
    r_ids = tok.encode(full_reply, add_special_tokens=False).ids
    full = p_ids + r_ids
    if len(full) > max_seq_len or len(r_ids) < 8:
        return None
    think_end_id = tok.token_to_id("</think>")
    te_pos = -1
    for i in range(len(p_ids), len(full)):
        if full[i] == think_end_id:
            te_pos = i
            break
    return {"prompt_len": len(p_ids), "seq_len": len(full), "think_end_pos": te_pos, "tokens": full}


def mine_3gpu_grpo(
    endpoints, model, prompts, raw_out_path, group_size=4, max_tokens=2600, target_mixed=40, max_items=360, workers_per_gpu=4
):
    t0 = time.time()
    seen_ids = set()
    n_mixed = n_all_ok = n_all_fail = 0
    if os.path.exists(raw_out_path):
        for r in pool2.load_jsonl(raw_out_path):
            seen_ids.add(r["id"])
            tag = r.get("tag")
            if tag == "grpo_mixed":
                n_mixed += 1
            elif tag == "grpo_all_ok":
                n_all_ok += 1
            else:
                n_all_fail += 1
    todo = [it for it in prompts if it["id"] not in seen_ids][:max_items]
    print(f"[R4 3GPU MINE] eps={len(endpoints)} resume={len(seen_ids)} mixed={n_mixed}/{target_mixed} todo={len(todo)}", flush=True)
    if not todo or n_mixed >= target_mixed:
        return

    temps = (0.0, 0.70, 0.78, 0.85)[:group_size]
    seeds = (42, 4101, 4209, 4313)[:group_size]
    q = queue.Queue()
    for it in todo:
        q.put(it)
    lock = threading.Lock()
    state = {"done": len(seen_ids), "mixed": n_mixed, "ok": n_all_ok, "fail": n_all_fail}

    with open(raw_out_path, "a", encoding="utf-8") as rf:
        def worker(ep):
            while True:
                with lock:
                    if state["mixed"] >= target_mixed:
                        return
                try:
                    it = q.get_nowait()
                except queue.Empty:
                    return
                rollouts = []
                for g in range(group_size):
                    if g == 2 and len(rollouts) == 2:
                        r0, r1 = rollouts[0], rollouts[1]
                        if r0["ok"] and r1["ok"]:
                            break
                        if (not r0["ok"]) and (not r1["ok"]) and r0["finish_reason"] == "length" and r1["finish_reason"] == "length":
                            break
                    try:
                        res = mine2.query_raw(ep, model, it, temps[g], max_tokens, seeds[g], 300, False)
                    except Exception:
                        continue
                    rollouts.append({
                        "ok": bool(res["ok"]), "reasoning": res["reasoning"], "content": res["content"],
                        "finish_reason": res.get("finish_reason", ""), "temp": temps[g],
                    })
                if not rollouts:
                    continue
                wins = [r for r in rollouts if r["ok"]]
                loses = [r for r in rollouts if not r["ok"]]
                tag = "grpo_mixed" if (wins and loses) else ("grpo_all_ok" if wins else "grpo_all_fail")
                rec = {
                    "id": it["id"], "benchmark": it["benchmark"], "category": it.get("category", ""),
                    "tag": tag, "n_win": len(wins), "n_lose": len(loses),
                    "rollouts": rollouts if tag != "grpo_all_fail" else [],
                }
                with lock:
                    rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    state["done"] += 1
                    if tag == "grpo_mixed":
                        state["mixed"] += 1
                    elif tag == "grpo_all_ok":
                        state["ok"] += 1
                    else:
                        state["fail"] += 1
                    if state["done"] % 6 == 0 or state["mixed"] >= target_mixed:
                        rf.flush()
                        print(
                            f"[R4 3GPU MINE] done={state['done']} mixed={state['mixed']}/{target_mixed} "
                            f"ok={state['ok']} fail={state['fail']} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )

        total_workers = max(1, len(endpoints) * workers_per_gpu)
        with concurrent.futures.ThreadPoolExecutor(max_workers=total_workers) as ex:
            futs = [ex.submit(worker, endpoints[w % len(endpoints)]) for w in range(total_workers)]
            for f in futs:
                f.result()


def pack_qwen38_dataset(raw_path, items_by_id, tok, out_dir, max_seq_len=2800, max_anchors=90, seed=42, extra_r3_raw="", extra_r2_merged=""):
    rng = random.Random(seed)
    groups, anchors, skipped = {}, [], 0
    # 1. Pure on-policy Qwen3.8-27B mined mixed groups & anchors (highest priority)
    for r in pool2.load_jsonl(raw_path):
        it = items_by_id.get(r["id"])
        if not it:
            continue
        if r["tag"] == "grpo_mixed":
            wins, loses = [], []
            for ro in r["rollouts"]:
                tk = build_exact_qwen38_tokens(tok, it, ro.get("reasoning", ""), ro.get("content", ""), max_seq_len)
                if tk is None:
                    skipped += 1
                    continue
                (wins if ro["ok"] else loses).append(tk)
            if wins and loses:
                groups[r["id"]] = {"dataset": r["benchmark"], "wins": wins[:2], "loses": loses[:2]}
        elif r["tag"] == "grpo_all_ok" and r.get("rollouts"):
            tk = build_exact_qwen38_tokens(tok, it, r["rollouts"][0].get("reasoning", ""), r["rollouts"][0].get("content", ""), max_seq_len)
            if tk is not None:
                anchors.append({"id": r["id"], "dataset": r["benchmark"], "tk": tk})

    # 2. Supplement with strictly zero-leak filtered hard win/lose groups (re-tokenized to exact Qwen3.8 ChatML)
    if extra_r3_raw and os.path.exists(extra_r3_raw):
        for r in pool2.load_jsonl(extra_r3_raw):
            it = items_by_id.get(r["id"])
            if not it or r["id"] in groups or r.get("tag") != "grpo_mixed":
                continue
            wins, loses = [], []
            for ro in r.get("rollouts", []):
                tk = build_exact_qwen38_tokens(tok, it, ro.get("reasoning", ""), ro.get("content", ""), max_seq_len)
                if tk is not None:
                    (wins if ro.get("ok") else loses).append(tk)
            if wins and loses:
                groups[r["id"]] = {"dataset": r["benchmark"], "wins": wins[:1], "loses": loses[:1]}
    if extra_r2_merged and os.path.exists(extra_r2_merged):
        for r in pool2.load_jsonl(extra_r2_merged):
            it = items_by_id.get(r["id"])
            if not it or r["id"] in groups or r.get("tag") != "hard_flip":
                continue
            w_tk = build_exact_qwen38_tokens(tok, it, r.get("reasoning", ""), r.get("content", ""), max_seq_len)
            wt = r.get("wrong_trace") or {}
            l_tk = build_exact_qwen38_tokens(tok, it, wt.get("reasoning", ""), wt.get("content", ""), max_seq_len) if wt else None
            if w_tk is not None and l_tk is not None:
                groups[r["id"]] = {"dataset": r["benchmark"], "wins": [w_tk], "loses": [l_tk]}

    kept_a = grpo3._select_balanced_anchors(anchors, max_anchors, rng)
    gids = list(groups.keys())
    rng.shuffle(gids)
    val_gids = set(gids[: min(12, max(4, len(gids) // 6))])
    val_a_n = min(12, max(4, len(kept_a) // 7))

    val_recs, tr_recs = [], []
    for gid in gids:
        (val_recs if gid in val_gids else tr_recs).extend(grpo3._expand_group(gid, groups[gid], gid in val_gids))
    for ai, a in enumerate(kept_a):
        tk = a["tk"]
        rec = {
            "id": f"anc_{a['id']}", "group_id": a["id"], "dataset": a["dataset"],
            "prompt_len": tk["prompt_len"], "seq_len": tk["seq_len"], "think_end_pos": tk["think_end_pos"],
            "is_grpo": False, "is_anchor": True, "reward": 1.0, "advantage": 0.0,
            "fork_pos": -1, "y_wrong_id": -1, "y_good_id": -1, "is_val": ai < val_a_n, "tokens": tk["tokens"],
        }
        (val_recs if ai < val_a_n else tr_recs).append(rec)

    rng.shuffle(tr_recs)
    all_recs = val_recs + tr_recs
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "train_tokens.bin"), "wb") as bf:
        bf.write(struct.pack("<I", len(all_recs)))
        for s in all_recs:
            bf.write(struct.pack("<I", s["seq_len"]))
            bf.write(struct.pack(f"<{s['seq_len']}i", *s["tokens"]))
    with open(os.path.join(out_dir, "train_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(all_recs, mf, ensure_ascii=False)
    tot_tok = sum(s["seq_len"] for s in all_recs)
    summary = {
        "mixed_win_lose_groups": len(gids), "val_groups": len(val_gids),
        "val_samples": len(val_recs), "train_samples": len(tr_recs),
        "win_samples": sum(1 for s in all_recs if s["is_grpo"] and s["reward"] > 0.5),
        "lose_samples": sum(1 for s in all_recs if s["is_grpo"] and s["reward"] < 0.5),
        "anchor_samples": sum(1 for s in all_recs if s["is_anchor"]), "skipped_len": skipped,
        "total_tokens": tot_tok, "est_h48_gb": round(tot_tok * 5120 * 2 / (1024 ** 3), 2),
        "groups_by_ds": dict(Counter(groups[g]["dataset"] for g in gids)),
    }
    with open(os.path.join(out_dir, "grpo_pack_summary.json"), "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print("[R4 QWEN38 PACK DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", default="http://127.0.0.1:9001,http://127.0.0.1:9002,http://127.0.0.1:9003")
    ap.add_argument("--model", default="Qwen3.8-27B-FP8")
    ap.add_argument("--model-dir", default="/opt/models/Qwen3.8-27B-FP8")
    ap.add_argument("--pool", default="/root/orlm/eval_data/hard_train_pool_r3.jsonl")
    ap.add_argument("--eval-dir", default="/root/orlm/eval_data")
    ap.add_argument("--out-dir", default="/root/orlm/loop_ft_qwen38_r4_data")
    ap.add_argument("--target-mixed", type=int, default=40)
    ap.add_argument("--max-items", type=int, default=360)
    ap.add_argument("--max-tokens", type=int, default=2600)
    ap.add_argument("--max-seq-len", type=int, default=2800)
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--hard-only", action="store_true")
    ap.add_argument("--extra-r3-raw", default="/root/orlm/loop_ft_r3_grpo_data/r3_grpo_raw.jsonl")
    ap.add_argument("--extra-r2-merged", default="/root/orlm/loop_ft_r2_data/r2_merged_raw.jsonl")
    ap.add_argument("--pack-only", action="store_true")
    args = ap.parse_args()

    pool = pool2.load_jsonl(args.pool)
    eval_paths = [os.path.join(args.eval_dir, f) for f in ("eval_r2_100.jsonl", "eval_hard_90_v2.jsonl", "eval_frontier_90.jsonl", "public_eval_500.jsonl")]
    clean_pool = filter_strict_zero_eval_overlap(pool, eval_paths)
    frontier = select_balanced_frontier(clean_pool, hard_only=args.hard_only)
    os.makedirs(args.out_dir, exist_ok=True)
    raw_out = os.path.join(args.out_dir, "qwen38_grpo_raw.jsonl")
    if not args.pack_only:
        eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
        mine_3gpu_grpo(
            eps, args.model, frontier, raw_out,
            target_mixed=args.target_mixed, max_items=args.max_items,
            max_tokens=args.max_tokens, workers_per_gpu=args.workers_per_gpu,
        )
    tok = mine2.load_hf_fast_tokenizer(args.model_dir)
    items_by_id = {it["id"]: it for it in clean_pool}
    pack_qwen38_dataset(
        raw_out, items_by_id, tok, args.out_dir,
        max_seq_len=args.max_seq_len, extra_r3_raw=args.extra_r3_raw, extra_r2_merged=args.extra_r2_merged,
    )


if __name__ == "__main__":
    main()
