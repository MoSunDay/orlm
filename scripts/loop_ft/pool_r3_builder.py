#!/usr/bin/env python3
"""Round-3 TODO 6.1: Strictly-disjoint Hard training pool expansion (>=800 prompts) and
balanced cross-domain GRPO frontier selection. Pure functional (0 classes)."""
import json
import os
import random
import sys
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
for d in (SCRIPT_DIR, PARENT_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import build_hard_train_pool_r2 as pool2


def _add_to_blocked(blocked, item):
    blocked["hashes"].add(pool2.norm_key(item.get("prompt", "")))
    for k, bk in (("bfcl_id", "bfcl_ids"), ("uuid", "uuids"), ("cc_name", "cc_names")):
        if item.get(k):
            blocked[bk].add(str(item[k]))


def expand_pool_r3(r2_pool_path, eval_r2_path, eval_500_path, out_pool_path, rft_pool_path="", seed=2026):
    rng = random.Random(seed)
    eval_paths = [p for p in (eval_r2_path, eval_500_path) if os.path.exists(p)]
    blocked_eval = pool2.load_blocked_sets(eval_paths)
    base_items = pool2.load_jsonl(r2_pool_path)

    blocked_all = {k: set(v) for k, v in blocked_eval.items()}
    for it in base_items:
        _add_to_blocked(blocked_all, it)

    extra = []
    # 0. Merge strictly-disjoint verifiable items from rft_train_prompts (MATH, MMLU-Pro, MBPP, BFCL-v3)
    if rft_pool_path and os.path.exists(rft_pool_path):
        for it in pool2.load_jsonl(rft_pool_path):
            if it.get("benchmark") in ("MATH-train", "MMLU-Pro-val", "MBPP-train", "BFCL-v3-train"):
                if not pool2.is_blocked(it, blocked_all):
                    extra.append(it)
                    _add_to_blocked(blocked_all, it)
    # 1. Expand BFCL-v3 hard splits (parallel_multiple, irrelevance, parallel, multiple)
    bfcl_quotas = [
        ("live_parallel_multiple", True, 24),
        ("parallel_multiple", True, 55),
        ("live_irrelevance", False, 45),
        ("irrelevance", False, 45),
        ("live_parallel", True, 30),
        ("live_multiple", True, 35),
    ]
    for split_name, has_ans, take in bfcl_quotas:
        try:
            qs = pool2.curl_jsonl(f"{pool2.BFCL_BASE}/BFCL_v3_{split_name}.json")
            ans_map = {}
            if has_ans:
                ans_rows = pool2.curl_jsonl(f"{pool2.BFCL_BASE}/possible_answer/BFCL_v3_{split_name}.json")
                ans_map = {r["id"]: r["ground_truth"] for r in ans_rows}
        except Exception as e:
            print(f"[WARN] R3 BFCL {split_name} fetch error: {e}", flush=True)
            continue
        idxs = list(range(len(qs)))
        rng.shuffle(idxs)
        kept = 0
        for i in idxs:
            if kept >= take:
                break
            q = qs[i]
            qid = q["id"]
            if has_ans and qid not in ans_map:
                continue
            turns = q.get("question", [])
            if not turns or not turns[0]:
                continue
            msgs = turns[0]
            user_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user").strip()
            if not user_text:
                continue
            item = {
                "id": f"r3_bfcl_{split_name}_{kept:03d}",
                "bfcl_id": qid,
                "benchmark": "BFCL-Hard-train",
                "category": split_name,
                "kind": "bfcl_irrelevance" if not has_ans else "bfcl_tool",
                "tier": "hard",
                "prompt": user_text,
                "messages": msgs,
                "tools": pool2.convert_bfcl_schema_to_openai_tools(q.get("function", [])),
                "answer": [] if not has_ans else ans_map[qid],
            }
            if not pool2.is_blocked(item, blocked_all):
                extra.append(item)
                _add_to_blocked(blocked_all, item)
                kept += 1

    # 2. Expand SuperGPQA-Hard (offset 1800..2600, strictly disjoint from eval & R2 train!)
    try:
        sg_raw = pool2.fetch_hf_rows("m-a-p/SuperGPQA", "default", "train", 800, offset=1800)
        sg_cands = [
            r for r in sg_raw
            if str(r.get("difficulty", "")).lower() == "hard"
            and isinstance(r.get("options"), list)
            and len(r["options"]) >= 6
            and r.get("answer_letter")
        ]
        rng.shuffle(sg_cands)
        sg_kept = 0
        for r in sg_cands:
            if sg_kept >= 60:
                break
            item = {
                "id": f"r3_supergpqa_{sg_kept:03d}",
                "uuid": str(r.get("uuid", f"sg_r3_{sg_kept}")),
                "benchmark": "SuperGPQA-Hard-train",
                "category": f"{r.get('discipline', 'STEM')}/{r.get('field', '')}",
                "kind": "mcq",
                "tier": "hard",
                "prompt": pool2.format_supergpqa_mcq(r["question"], r["options"]),
                "answer": str(r["answer_letter"]).strip().upper(),
            }
            if not pool2.is_blocked(item, blocked_all):
                extra.append(item)
                _add_to_blocked(blocked_all, item)
                sg_kept += 1
    except Exception as e:
        print(f"[WARN] R3 SuperGPQA fetch error: {e}", flush=True)

    full_pool = base_items + extra
    eval_overlap = sum(1 for it in full_pool if pool2.is_blocked(it, blocked_eval))
    assert eval_overlap == 0, f"FATAL: eval_overlap={eval_overlap} > 0!"

    os.makedirs(os.path.dirname(os.path.abspath(out_pool_path)), exist_ok=True)
    with open(out_pool_path, "w", encoding="utf-8") as f:
        for it in full_pool:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(
        f"[R3 POOL] total={len(full_pool)} (r2={len(base_items)} + new={len(extra)}), "
        f"eval_overlap=0 | new_by_bm={dict(Counter(x['benchmark'] for x in extra))}",
        flush=True,
    )
    return full_pool, extra


def select_grpo_frontier(full_pool, r2_mined_path, extra_items, r2_merged_path="", seed=2026):
    rng = random.Random(seed)
    r2_ok_ids, r2_flip_ids, r1_flip_ids = set(), set(), set()
    for r in pool2.load_jsonl(r2_mined_path):
        if r.get("tag") == "anchor_ok":
            r2_ok_ids.add(r["id"])
        elif r.get("tag") == "hard_flip":
            r2_flip_ids.add(r["id"])
    for r in pool2.load_jsonl(r2_merged_path):
        if r.get("tag") == "hard_flip" and r["id"].startswith("r1flip_"):
            r1_flip_ids.add(r["id"][len("r1flip_"):])

    # Only mine fresh unseen prompts (extra_items) + known R1 flips (high mixed yield, zero 5/5 R2 deadwood!)
    extra_ids = {x["id"] for x in extra_items}
    priority_r1 = [x for x in full_pool if x["id"] in r1_flip_ids]
    rng.shuffle(priority_r1)
    p1_ids = {x["id"] for x in priority_r1}

    buckets = {"bfcl": [], "stem": [], "math": [], "code": []}
    for it in full_pool:
        if it["id"] in r2_ok_ids or it["id"] in r2_flip_ids or it["id"] in p1_ids:
            continue
        if it["id"] not in extra_ids:
            continue
        bm = it.get("benchmark", "")
        if "BFCL" in bm:
            buckets["bfcl"].append(it)
        elif "SuperGPQA" in bm or "MMLU-Pro" in bm:
            buckets["stem"].append(it)
        elif "Math" in bm or "MATH" in bm:
            buckets["math"].append(it)
        elif "MBPP" in bm or "CodeContests" in bm:
            buckets["code"].append(it)

    quotas = {"bfcl": 220, "stem": 130, "math": 180, "code": 80}
    per_bucket = {}
    for k, q in quotas.items():
        lst = list(buckets[k])
        rng.shuffle(lst)
        per_bucket[k] = lst[:q]

    chosen = list(priority_r1)
    idx = 0
    while True:
        added = False
        for k in ("stem", "math", "code", "bfcl"):
            if idx < len(per_bucket[k]):
                chosen.append(per_bucket[k][idx])
                added = True
        if not added:
            break
        idx += 1
    print(
        f"[R3 FRONTIER] Selected {len(chosen)} high-yield prompts "
        f"(r1_known_flips={len(priority_r1)}, fresh_extra={len(chosen)-len(priority_r1)}) "
        f"| by_bm={dict(Counter(x['benchmark'] for x in chosen))}",
        flush=True,
    )
    return chosen


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2-pool", default="/home/m/orlm/eval_data/hard_train_pool_r2.jsonl")
    ap.add_argument("--rft-pool", default="/home/m/orlm/eval_data/rft_train_prompts.jsonl")
    ap.add_argument("--eval-r2", default="/home/m/orlm/eval_data/eval_r2_100.jsonl")
    ap.add_argument("--eval-500", default="/home/m/orlm/eval_data/public_eval_500.jsonl")
    ap.add_argument("--out-pool", default="/home/m/orlm/eval_data/hard_train_pool_r3.jsonl")
    a = ap.parse_args()
    expand_pool_r3(a.r2_pool, a.eval_r2, a.eval_500, a.out_pool, rft_pool_path=a.rft_pool)

