#!/usr/bin/env python3
"""Build strictly-disjoint 90-question hard validation suite (Math-30 + Agentic-30 + Multimodal-30).

Pure functional design (0 classes, <= 400 lines).
Enforces ZERO overlap against ALL training pools and eval_r2_100:
  - Math-30 (30): AIME-2026 (10) + HMMT-Feb-2026 (10) + HMMT-Nov-2025 (5) + CMIMC-2025 (5)
  - Agentic-30 (30): BFCL-v3 Hard unseen splits (18) + CodeContests CF 1500-2400 unseen (12)
  - Multimodal-30 (30): MMMU-Pro 10-choice (12) + OlympiadBench-MM (10) + MathVista-Hard (8)
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import build_eval_hard_90_mm as mm

BFCL_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
DEFAULT_EVAL_DIR = "/home/m/orlm/eval_data"
DEFAULT_OUT = "/home/m/orlm/eval_data/eval_hard_90_v2.jsonl"
DEFAULT_IMG_DIR = "/home/m/orlm/eval_data/multimodal_hard30_images"

TRAIN_POOLS = (
    "hard_train_pool_r3.jsonl",
    "hard_train_pool_r2.jsonl",
    "rft_train_prompts.jsonl",
    "public_train_pool.jsonl",
    "public_train_pool_v2.jsonl",
)


def norm_key(text):
    return hashlib.sha1(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8")).hexdigest()


def load_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def curl_jsonl(url, timeout=60):
    raw = mm.curl_bytes(url, timeout=timeout).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def collect_exclusion_keys(eval_dir, include_eval_sets=True):
    files = list(TRAIN_POOLS)
    if include_eval_sets:
        files.extend(["eval_r2_100.jsonl", "public_eval_500.jsonl"])
    prompts, prefixes, bfcl, cc = set(), set(), set(), set()
    for fname in files:
        for r in load_jsonl(os.path.join(eval_dir, fname)):
            if r.get("prompt"):
                prompts.add(norm_key(r["prompt"]))
                prefixes.add(norm_key(r["prompt"][:160]))
            if r.get("bfcl_id"):
                bfcl.add(r["bfcl_id"])
            if r.get("cc_name"):
                cc.add(str(r["cc_name"]).strip())
    return {"prompts": prompts, "prefixes": prefixes, "bfcl": bfcl, "cc": cc}


def build_math_30(excl, seed=2026):
    rng = random.Random(seed)
    items = []
    specs = [
        ("MathArena/aime_2026", "AIME-2026", "aime26", 10, True),
        ("MathArena/hmmt_feb_2026", "HMMT-Feb-2026", "hmmt26f", 10, False),
        ("MathArena/hmmt_nov_2025", "HMMT-Nov-2025", "hmmt25n", 5, False),
        ("MathArena/cmimc_2025", "CMIMC-2025", "cmimc25", 5, False),
    ]
    for ds, bm, prefix, quota, is_aime in specs:
        print(f"[Math] Fetching {ds} (quota={quota})...", flush=True)
        rows = mm.fetch_hf_rows(ds, "default", "train", 60)
        hard_rows = [r for i, r in enumerate(rows) if (i % 15) >= 5] if is_aime else [
            r for i, r in enumerate(rows) if (i % 10) >= 3
        ]
        pool = hard_rows if len(hard_rows) >= quota else rows
        rng.shuffle(pool)
        picked = 0
        for r in pool:
            prob = str(r.get("problem") or "").strip()
            ans = str(r.get("answer") if r.get("answer") is not None else "").strip()
            if not prob or not ans or "\\includegraphics" in prob:
                continue
            suffix = (
                "\n\nGive the exact integer answer (0-999) inside \\boxed{}."
                if is_aime
                else "\n\nPut your exact final answer inside \\boxed{}."
            )
            prompt = prob + suffix
            if norm_key(prompt) in excl["prompts"] or norm_key(prob[:160]) in excl["prefixes"]:
                continue
            ptype = r.get("problem_type")
            cat = "/".join(ptype) if isinstance(ptype, list) else str(ptype or "competition_math")
            items.append({
                "id": f"math90_{prefix}_{picked:02d}",
                "domain": "math",
                "tier": "hard",
                "benchmark": bm,
                "category": cat,
                "kind": "numeric" if is_aime else "math",
                "orig_idx": str(r.get("problem_idx", picked)),
                "prompt": prompt,
                "answer": ans,
            })
            excl["prompts"].add(norm_key(prompt))
            picked += 1
            if picked >= quota:
                break
        assert picked == quota, f"{ds}: expected {quota}, got {picked}"
    return items


def convert_bfcl_schema_to_openai_tools(functions):
    type_map = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}

    def fix_node(node):
        if isinstance(node, dict):
            return {
                k: (type_map.get(v.lower(), v.lower()) if k == "type" and isinstance(v, str) else fix_node(v))
                for k, v in node.items()
            }
        if isinstance(node, list):
            return [fix_node(x) for x in node]
        return node

    return [
        {
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fix_node(fn.get("parameters", {"type": "object", "properties": {}})),
            },
        }
        for fn in functions
    ]


def extract_cc_tests(row, max_tests=8):
    cases = []
    for key in ("public_tests", "private_tests", "generated_tests"):
        blk = row.get(key) or {}
        for inp, out in zip(blk.get("input") or [], blk.get("output") or []):
            if isinstance(inp, str) and isinstance(out, str) and len(inp) <= 8000 and len(out) <= 4000 and out.strip():
                cases.append({"input": inp, "output": out})
                if len(cases) >= max_tests:
                    return cases
    return cases


def build_agentic_30(excl, seed=2026):
    rng = random.Random(seed + 7)
    items = []
    bf_specs = [
        ("parallel_multiple", True, 5),
        ("live_irrelevance", False, 4),
        ("irrelevance", False, 2),
        ("parallel", True, 3),
        ("live_multiple", True, 4),
    ]
    bf_idx = 0
    for split_name, has_ans, quota in bf_specs:
        print(f"[Agentic] Fetching BFCL-v3 {split_name} (quota={quota})...", flush=True)
        qs = curl_jsonl(f"{BFCL_BASE}/BFCL_v3_{split_name}.json")
        ans_map = {}
        if has_ans:
            ans_rows = curl_jsonl(f"{BFCL_BASE}/possible_answer/BFCL_v3_{split_name}.json")
            ans_map = {r["id"]: r["ground_truth"] for r in ans_rows}
        idxs = list(range(len(qs)))
        rng.shuffle(idxs)
        picked = 0
        for i in idxs:
            q = qs[i]
            qid = q["id"]
            if qid in excl["bfcl"] or (has_ans and qid not in ans_map):
                continue
            turns = q.get("question", [])
            if not turns or not turns[0]:
                continue
            msgs = turns[0]
            user_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user").strip()
            if not user_text or norm_key(user_text) in excl["prompts"]:
                continue
            items.append({
                "id": f"agent90_bfcl_{bf_idx:02d}",
                "domain": "agentic",
                "tier": "hard",
                "benchmark": "BFCL-Hard-v4",
                "category": split_name,
                "kind": "bfcl_tool" if has_ans else "bfcl_irrelevance",
                "bfcl_id": qid,
                "prompt": user_text,
                "messages": msgs,
                "tools": convert_bfcl_schema_to_openai_tools(q.get("function", [])),
                "answer": ans_map[qid] if has_ans else [],
            })
            excl["bfcl"].add(qid)
            excl["prompts"].add(norm_key(user_text))
            bf_idx += 1
            picked += 1
            if picked >= quota:
                break
        assert picked == quota, f"BFCL {split_name}: expected {quota}, got {picked}"

    print("[Agentic] Fetching CodeContests test+valid (quota=12)...", flush=True)
    cc_rows = mm.fetch_hf_rows("deepmind/code_contests", "default", "test", 165, offset=0)
    cc_rows.extend(mm.fetch_hf_rows("deepmind/code_contests", "default", "valid", 117, offset=0))
    cc_cands = []
    for r in cc_rows:
        name = str(r.get("name") or "").strip()
        rating = int(r.get("cf_rating") or 0)
        desc = (r.get("description") or "").strip()
        if not name or name in excl["cc"] or not (1500 <= rating <= 2400):
            continue
        if len(desc) < 80 or len(desc) > 5500 or r.get("input_file") or r.get("output_file"):
            continue
        low = desc.lower()
        if any(bad in low for bad in ("interactive", "any valid", "print any", "any order", "special judge")):
            continue
        tcs = extract_cc_tests(r, max_tests=8)
        if len(tcs) < 3:
            continue
        prompt = (
            "Solve the following competitive programming problem in Python 3. "
            "Read from standard input (sys.stdin) and write the exact answer to standard output. "
            "Output ONLY the complete executable Python 3 code inside a single ```python ... ``` block.\n\n"
            f"{desc}"
        )
        if norm_key(prompt) in excl["prompts"]:
            continue
        cc_cands.append((r, prompt, tcs))
    rng.shuffle(cc_cands)
    assert len(cc_cands) >= 12, f"Only {len(cc_cands)} CodeContests candidates found"
    for k, (r, prompt, tcs) in enumerate(cc_cands[:12]):
        items.append({
            "id": f"agent90_cc_{k:02d}",
            "domain": "agentic",
            "tier": "hard",
            "benchmark": "CodeContests-v4",
            "category": f"CF_{r.get('cf_rating', 0)}",
            "kind": "code_contests",
            "cc_name": r.get("name", f"cc_{k}"),
            "cf_rating": int(r.get("cf_rating") or 0),
            "prompt": prompt,
            "test_cases": tcs,
            "answer": f"PASS:{len(tcs)}/{len(tcs)}",
        })
        excl["cc"].add(str(r.get("name") or "").strip())
        excl["prompts"].add(norm_key(prompt))
    return items


def verify_suite(out_path, eval_dir):
    items = load_jsonl(out_path)
    domains = Counter(it.get("domain") for it in items)
    assert len(items) == 90, f"Expected 90 items, got {len(items)}"
    assert domains == {"math": 30, "agentic": 30, "multimodal": 30}, f"Bad domains: {dict(domains)}"
    assert len({it["id"] for it in items}) == 90, "Duplicate IDs"

    tr_excl = collect_exclusion_keys(eval_dir, include_eval_sets=False)
    ev_excl = collect_exclusion_keys(eval_dir, include_eval_sets=True)
    count_ov = lambda ex: sum(
        1 for it in items
        if norm_key(it["prompt"]) in ex["prompts"]
        or (it.get("bfcl_id") and it["bfcl_id"] in ex["bfcl"])
        or (it.get("cc_name") and it["cc_name"] in ex["cc"])
    )
    tr_ov = count_ov(tr_excl)
    ev_ov = count_ov(ev_excl)
    assert tr_ov == 0, f"train_overlap={tr_ov}"
    assert ev_ov == 0, f"eval_r2_or_eval500_overlap={ev_ov}"

    valid_imgs = mm.verify_multimodal_images(items, eval_dir)
    assert valid_imgs == 30, f"valid_images={valid_imgs}"
    print(
        f"VERIFY PASS: total={len(items)} (math={domains['math']}, agentic={domains['agentic']}, "
        f"multimodal={domains['multimodal']}), train_overlap={tr_ov}, eval_r2_overlap={ev_ov}, "
        f"valid_images={valid_imgs}/30"
    )
    print("Benchmark breakdown:", dict(Counter(it["benchmark"] for it in items)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=DEFAULT_EVAL_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--img-dir", default=DEFAULT_IMG_DIR)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--reuse-existing", action="store_true")
    args = ap.parse_args()

    if args.verify_only:
        verify_suite(args.out, args.eval_dir)
        return

    existing = load_jsonl(args.out) if args.reuse_existing else []
    excl = collect_exclusion_keys(args.eval_dir, include_eval_sets=True)
    math30 = [x for x in existing if x.get("domain") == "math"]
    if len(math30) != 30:
        math30 = build_math_30(excl, seed=args.seed)
    agent30 = [x for x in existing if x.get("domain") == "agentic"]
    if len(agent30) != 30:
        agent30 = build_agentic_30(excl, seed=args.seed)
    mm30 = mm.build_multimodal_30(
        args.img_dir,
        seed=args.seed,
        existing_mm=[x for x in existing if x.get("domain") == "multimodal"],
    )
    all_items = math30 + agent30 + mm30

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    verify_suite(args.out, args.eval_dir)


if __name__ == "__main__":
    main()
