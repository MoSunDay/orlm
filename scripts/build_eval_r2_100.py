#!/usr/bin/env python3
"""Build strictly-disjoint Round 2 Easy-50 + Hard-50 (100-question) public benchmark suite.

Pure functional design (no classes). Zero overlap with any training pool:
  - Easy-50 (50): ARC-Easy (14), GSM8K (14), MATH-Easy L1-2 (10), HumanEval-Easy (12)
  - Hard-50 (50): HMMT-Feb-2025 (12), SuperGPQA-Hard 10-choice (14), BFCL-v3 Hard (12), CodeContests CF 1500-2200 (12)
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
from collections import Counter

HF_ROWS = "https://datasets-server.huggingface.co/rows"


def norm_key(text):
    return hashlib.sha1(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8")).hexdigest()


def curl_json(url, timeout=60):
    out = subprocess.check_output(["curl", "-sfL", "--max-time", str(timeout), url]).decode("utf-8")
    return json.loads(out)


def fetch_hf_rows(dataset, config, split, total, offset=0):
    rows = []
    cur = offset
    while len(rows) < total:
        length = min(100, total - len(rows))
        url = f"{HF_ROWS}?dataset={dataset}&config={config}&split={split}&offset={cur}&length={length}"
        data = curl_json(url)
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        cur += len(batch)
    return rows


def load_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_easy_50(eval500):
    by_bm = {}
    for it in eval500:
        by_bm.setdefault(it["benchmark"], []).append(it)

    easy = []
    # 1. ARC-Easy (14)
    for it in by_bm["ARC-Easy"][:14]:
        easy.append({**it, "tier": "easy"})
    # 2. GSM8K (14)
    for it in by_bm["GSM8K"][:14]:
        easy.append({**it, "tier": "easy"})
    # 3. MATH-500 L1-L2 (10: 5 L1 + 5 L2)
    m_l1 = [x for x in by_bm["MATH-500"] if x["id"].startswith("math500_L1_")][:5]
    m_l2 = [x for x in by_bm["MATH-500"] if x["id"].startswith("math500_L2_")][:5]
    for it in m_l1 + m_l2:
        easy.append({**it, "tier": "easy", "benchmark": "MATH-Easy"})
    # 4. HumanEval Basic (12)
    for it in by_bm["HumanEval-Coding"][:12]:
        easy.append({**it, "tier": "easy", "benchmark": "HumanEval-Easy"})
    return easy


def format_supergpqa_mcq(question, options):
    letters = "ABCDEFGHIJ"
    lines = [question.strip(), ""]
    for i, opt in enumerate(options[:10]):
        lines.append(f"{letters[i]}. {str(opt).strip()}")
    lines.append("\nReason carefully and end with the single best option letter in \\boxed{}.")
    return "\n".join(lines)


def extract_cc_tests(row, max_tests=8):
    cases = []
    for key in ("public_tests", "private_tests", "generated_tests"):
        blk = row.get(key) or {}
        inps = blk.get("input") or []
        outs = blk.get("output") or []
        for inp, out in zip(inps, outs):
            if isinstance(inp, str) and isinstance(out, str) and len(inp) <= 8000 and len(out) <= 4000 and out.strip():
                cases.append({"input": inp, "output": out})
                if len(cases) >= max_tests:
                    return cases
    return cases


def build_hard_50(eval500, seed=2026):
    hard = []
    rng = random.Random(seed)

    # 1. HMMT-Feb-2025 Competition Math (12: harder Olympiad problems from Harvard-MIT Feb 2025)
    print("Fetching HMMT-Feb-2025 (MathArena/hmmt_feb_2025)...", flush=True)
    hmmt = fetch_hf_rows("MathArena/hmmt_feb_2025", "default", "train", 30)
    # Prefer the harder half of each 10-problem round (indices 4..9, 14..19, 24..29 = 18 hardest problems)
    hmmt_hard = [hmmt[i] for i in range(len(hmmt)) if (i % 10) >= 4]
    rng.shuffle(hmmt_hard)
    for k, r in enumerate(hmmt_hard[:12]):
        hard.append({
            "id": f"hmmt25_hard_{k:02d}",
            "orig_idx": str(r.get("problem_idx", k)),
            "tier": "hard",
            "benchmark": "HMMT-2025",
            "category": str(r.get("problem_type", "olympiad_math")),
            "kind": "math",
            "prompt": r["problem"].strip() + "\n\nPut your exact final answer inside \\boxed{}.",
            "answer": str(r["answer"]).strip(),
        })

    # 2. SuperGPQA-Hard 10-Option PhD Reasoning (14: strictly difficulty == "hard", diverse disciplines)
    print("Fetching SuperGPQA (m-a-p/SuperGPQA, filtering difficulty==hard)...", flush=True)
    sg_raw = fetch_hf_rows("m-a-p/SuperGPQA", "default", "train", 400, offset=0)
    sg_hard = [r for r in sg_raw if str(r.get("difficulty", "")).lower() == "hard" and isinstance(r.get("options"), list) and len(r["options"]) >= 6]
    by_disc = {}
    for r in sg_hard:
        by_disc.setdefault(r.get("discipline", "STEM"), []).append(r)
    discs = sorted(by_disc.keys())
    for d in discs:
        rng.shuffle(by_disc[d])
    picked_sg = []
    idx_d = 0
    while len(picked_sg) < 14:
        progressed = False
        for d in discs:
            if idx_d < len(by_disc[d]) and len(picked_sg) < 14:
                picked_sg.append(by_disc[d][idx_d])
                progressed = True
        if not progressed:
            break
        idx_d += 1
    for k, r in enumerate(picked_sg):
        hard.append({
            "id": f"supergpqa_hard_{k:02d}",
            "uuid": r.get("uuid", f"sg_{k}"),
            "tier": "hard",
            "benchmark": "SuperGPQA-Hard",
            "category": f"{r.get('discipline', 'STEM')}/{r.get('field', '')}",
            "kind": "mcq",
            "prompt": format_supergpqa_mcq(r["question"], r["options"]),
            "answer": str(r["answer_letter"]).strip().upper(),
        })

    # 3. BFCL-v3 Hard Agentic Tool-Calling (12: live_parallel_multiple, live_irrelevance, live_multiple, live_parallel)
    by_bf_cat = {}
    for it in eval500:
        if it["benchmark"] == "BFCL-v3-Agentic":
            by_bf_cat.setdefault(it.get("category"), []).append(it)
    bf_quotas = [
        ("live_parallel_multiple", 4),
        ("live_irrelevance", 4),
        ("live_multiple", 2),
        ("live_parallel", 2),
    ]
    for cat, take in bf_quotas:
        for it in by_bf_cat.get(cat, [])[:take]:
            hard.append({**it, "tier": "hard", "benchmark": "BFCL-Hard"})

    # 4. CodeContests Competitive Programming (12: CF rating 1500..2200, pure Python stdin/stdout test execution)
    print("Fetching CodeContests test (deepmind/code_contests, CF 1500..2200)...", flush=True)
    cc_raw = fetch_hf_rows("deepmind/code_contests", "default", "test", 165, offset=0)
    cc_cands = []
    for r in cc_raw:
        rating = int(r.get("cf_rating") or 0)
        desc = (r.get("description") or "").strip()
        if not (1500 <= rating <= 2200) or len(desc) < 80 or len(desc) > 5500:
            continue
        if r.get("input_file") or r.get("output_file"):
            continue
        # Skip interactive or special-judge multi-valid-output problems
        low_d = desc.lower()
        if "interactive" in low_d or "any valid" in low_d or "print any" in low_d or "any order" in low_d:
            continue
        tcs = extract_cc_tests(r, max_tests=8)
        if len(tcs) < 3:
            continue
        cc_cands.append((r, tcs))
    rng.shuffle(cc_cands)
    for k, (r, tcs) in enumerate(cc_cands[:12]):
        prompt_text = (
            "Solve the following competitive programming problem in Python 3. "
            "Read from standard input (sys.stdin) and write the exact answer to standard output. "
            "Output ONLY the complete executable Python 3 code inside a single ```python ... ``` block.\n\n"
            f"{r['description'].strip()}"
        )
        hard.append({
            "id": f"codecontests_hard_{k:02d}",
            "cc_name": r.get("name", f"cc_{k}"),
            "cf_rating": int(r.get("cf_rating") or 0),
            "tier": "hard",
            "benchmark": "CodeContests",
            "category": f"CF_{r.get('cf_rating', 0)}",
            "kind": "code_contests",
            "prompt": prompt_text,
            "test_cases": tcs,
            "answer": f"PASS:{len(tcs)}/{len(tcs)}",
        })

    return hard


def verify_zero_train_overlap(eval_items, train_paths):
    eval_hashes = {norm_key(it["prompt"]) for it in eval_items}
    eval_bfcl = {it.get("bfcl_id") for it in eval_items if it.get("bfcl_id")}
    overlap_p = 0
    overlap_bf = 0
    total_tr = 0
    for tp in train_paths:
        rows = load_jsonl(tp)
        total_tr += len(rows)
        for r in rows:
            if norm_key(r.get("prompt", "")) in eval_hashes:
                overlap_p += 1
            if r.get("bfcl_id") and r.get("bfcl_id") in eval_bfcl:
                overlap_bf += 1
    assert overlap_p == 0, f"Prompt overlap with train pool: {overlap_p}"
    assert overlap_bf == 0, f"BFCL ID overlap with train pool: {overlap_bf}"
    return total_tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--eval500",
        default="/home/m/.gemini/antigravity-cli/brain/4503e7ff-1937-47dd-8177-b025475fd3b4/scratch/bench_v2/public_eval_500.jsonl",
    )
    ap.add_argument(
        "--out",
        default="/home/m/.gemini/antigravity-cli/brain/4503e7ff-1937-47dd-8177-b025475fd3b4/scratch/bench_v2/eval_r2_100.jsonl",
    )
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--verify-disjoint", action="store_true")
    args = ap.parse_args()

    eval500 = load_jsonl(args.eval500)
    easy = build_easy_50(eval500)
    hard = build_hard_50(eval500, seed=args.seed)
    all_items = easy + hard

    assert len(easy) == 50, f"Expected 50 easy, got {len(easy)}"
    assert len(hard) == 50, f"Expected 50 hard, got {len(hard)}"
    assert len({it["id"] for it in all_items}) == 100, "Duplicate IDs detected!"

    scratch_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.eval500)))
    train_paths = [
        os.path.join(scratch_dir, "eval_data/public_train_pool.jsonl"),
        os.path.join(scratch_dir, "bench_v2/public_train_pool_v2.jsonl"),
        os.path.join(scratch_dir, "bench_v2/rft_train_prompts.jsonl"),
    ]
    checked_tr = verify_zero_train_overlap(all_items, train_paths)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(
        f"OK: easy={len(easy)}, hard={len(hard)}, total={len(all_items)}, "
        f"train_checked={checked_tr}, train_overlap=0 -> {args.out}"
    )
    print("Easy breakdown:", dict(Counter(it["benchmark"] for it in easy)))
    print("Hard breakdown:", dict(Counter(it["benchmark"] for it in hard)))


if __name__ == "__main__":
    main()
