#!/usr/bin/env python3
"""Build strictly-disjoint Round-2 Hard-Fork training prompt pool across all 4 Hard-50 domains.

Pure functional design (zero classes). Enforces strict 0-overlap against BOTH:
  - eval_r2_100.jsonl (Round 2 Easy-50 + Hard-50 benchmark)
  - public_eval_500.jsonl (Round 1 500-question benchmark)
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
BFCL_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"


def norm_key(text):
    return hashlib.sha1(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8")).hexdigest()


def curl_json(url, timeout=60):
    out = subprocess.check_output(["curl", "-sfL", "--max-time", str(timeout), url]).decode("utf-8")
    return json.loads(out)


def curl_jsonl(url, timeout=60):
    out = subprocess.check_output(["curl", "-sfL", "--max-time", str(timeout), url]).decode("utf-8")
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def fetch_hf_rows(dataset, config, split, total, offset=0, batch_len=100):
    rows, cur = [], offset
    while len(rows) < total:
        length = min(batch_len, total - len(rows))
        url = f"{HF_ROWS}?dataset={dataset}&config={config}&split={split}&offset={cur}&length={length}"
        try:
            data = curl_json(url)
        except Exception as e:
            print(f"[WARN] HF fetch stopped at {dataset}:{split} offset={cur}: {e}", flush=True)
            break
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


def load_blocked_sets(eval_paths):
    hashes, bfcl_ids, uuids, cc_names = set(), set(), set(), set()
    for p in eval_paths:
        for r in load_jsonl(p):
            hashes.add(norm_key(r.get("prompt", "")))
            if r.get("bfcl_id"): bfcl_ids.add(str(r["bfcl_id"]))
            if r.get("uuid"): uuids.add(str(r["uuid"]))
            if r.get("cc_name"): cc_names.add(str(r["cc_name"]))
    return {"hashes": hashes, "bfcl_ids": bfcl_ids, "uuids": uuids, "cc_names": cc_names}


def is_blocked(item, blocked):
    if norm_key(item.get("prompt", "")) in blocked["hashes"]: return True
    if item.get("bfcl_id") and str(item["bfcl_id"]) in blocked["bfcl_ids"]: return True
    if item.get("uuid") and str(item["uuid"]) in blocked["uuids"]: return True
    if item.get("cc_name") and str(item["cc_name"]) in blocked["cc_names"]: return True
    return False


def format_supergpqa_mcq(question, options):
    letters = "ABCDEFGHIJ"
    lines = [question.strip(), ""]
    for i, opt in enumerate(options[:10]):
        lines.append(f"{letters[i]}. {str(opt).strip()}")
    lines.append("\nReason carefully and end with the single best option letter in \\boxed{}.")
    return "\n".join(lines)


def convert_bfcl_schema_to_openai_tools(functions):
    type_map = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}

    def fix_schema(node):
        if isinstance(node, dict):
            return {k: (type_map.get(v.lower(), v.lower()) if k == "type" and isinstance(v, str) else fix_schema(v)) for k, v in node.items()}
        if isinstance(node, list):
            return [fix_schema(x) for x in node]
        return node

    return [
        {
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fix_schema(fn.get("parameters", {"type": "object", "properties": {}})),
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


def build_math_hard(blocked, rft_rows, rng):
    out = []
    for ds_name, tag in [
        ("MathArena/brumo_2025", "brumo25"),
        ("MathArena/smt_2025", "smt25"),
        ("MathArena/aime_2025", "aime25"),
    ]:
        print(f"Fetching {ds_name}...", flush=True)
        rows = fetch_hf_rows(ds_name, "default", "train", 60)
        for k, r in enumerate(rows):
            prob = str(r.get("problem") or "").strip()
            ans = str(r.get("answer") or "").strip()
            if not prob or not ans:
                continue
            item = {
                "id": f"tr_{tag}_{k:03d}",
                "benchmark": f"MathHard-{tag}",
                "category": str(r.get("problem_type") or "olympiad_math"),
                "kind": "math",
                "tier": "hard",
                "prompt": prob + "\n\nPut your exact final answer inside \\boxed{}.",
                "answer": ans,
            }
            if not is_blocked(item, blocked):
                out.append(item)

    print("Fetching Hothan/OlympiadBench (OE_TO_maths_en_COMP)...", flush=True)
    ob_rows = fetch_hf_rows("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", "train", 300, offset=0)
    rng.shuffle(ob_rows)
    ob_kept = 0
    for k, r in enumerate(ob_rows):
        if ob_kept >= 80:
            break
        if r.get("image_1") or r.get("image_2") or r.get("image_3"):
            continue
        fa = r.get("final_answer")
        if not isinstance(fa, list) or len(fa) != 1:
            continue
        ans = str(fa[0]).strip().strip("$")
        q = str(r.get("question") or "").strip()
        if not q or not ans or len(ans) > 24 or len(q) > 2500:
            continue
        ctx = str(r.get("context") or "").strip()
        full_q = f"{ctx}\n\n{q}" if ctx else q
        item = {
            "id": f"tr_olympiad_{ob_kept:03d}",
            "benchmark": "MathHard-Olympiad",
            "category": "olympiad_math",
            "kind": "math",
            "tier": "hard",
            "prompt": full_q + "\n\nPut your exact final answer inside \\boxed{}.",
            "answer": ans,
        }
        if not is_blocked(item, blocked):
            out.append(item)
            ob_kept += 1

    # Add 40 hard MATH-train prompts from existing disjoint pool
    math_rft = [r for r in rft_rows if r.get("benchmark") == "MATH-train"]
    rng.shuffle(math_rft)
    m_kept = 0
    for r in math_rft:
        if m_kept >= 40:
            break
        item = {**r, "id": f"tr_math_rft_{m_kept:03d}", "tier": "hard"}
        if not is_blocked(item, blocked):
            out.append(item)
            m_kept += 1
    return out


def build_supergpqa_hard(blocked, rng, target_n=140):
    print("Fetching SuperGPQA-Hard (offset=600..1800)...", flush=True)
    sg_raw = fetch_hf_rows("m-a-p/SuperGPQA", "default", "train", 1200, offset=600)
    cands = [
        r for r in sg_raw
        if str(r.get("difficulty", "")).lower() == "hard"
        and isinstance(r.get("options"), list)
        and len(r["options"]) >= 6
        and r.get("answer_letter")
    ]
    rng.shuffle(cands)
    out = []
    for r in cands:
        if len(out) >= target_n:
            break
        item = {
            "id": f"tr_supergpqa_{len(out):03d}",
            "uuid": str(r.get("uuid", f"sg_tr_{len(out)}")),
            "benchmark": "SuperGPQA-Hard-train",
            "category": f"{r.get('discipline', 'STEM')}/{r.get('field', '')}",
            "kind": "mcq",
            "tier": "hard",
            "prompt": format_supergpqa_mcq(r["question"], r["options"]),
            "answer": str(r["answer_letter"]).strip().upper(),
        }
        if not is_blocked(item, blocked):
            out.append(item)
    return out


def build_bfcl_hard(blocked, rng):
    quotas = [
        ("live_parallel_multiple", True, 20),
        ("live_irrelevance", False, 35),
        ("live_multiple", True, 35),
        ("live_parallel", True, 20),
        ("parallel_multiple", True, 20),
        ("irrelevance", False, 20),
    ]
    out = []
    for split_name, has_ans, take in quotas:
        print(f"Fetching BFCL_v3_{split_name}...", flush=True)
        try:
            qs = curl_jsonl(f"{BFCL_BASE}/BFCL_v3_{split_name}.json")
            ans_map = {}
            if has_ans:
                ans_rows = curl_jsonl(f"{BFCL_BASE}/possible_answer/BFCL_v3_{split_name}.json")
                ans_map = {r["id"]: r["ground_truth"] for r in ans_rows}
        except Exception as e:
            print(f"[WARN] BFCL {split_name} failed: {e}", flush=True)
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
                "id": f"tr_bfcl_{split_name}_{kept:03d}",
                "bfcl_id": qid,
                "benchmark": "BFCL-Hard-train",
                "category": split_name,
                "kind": "bfcl_irrelevance" if not has_ans else "bfcl_tool",
                "tier": "hard",
                "prompt": user_text,
                "messages": msgs,
                "tools": convert_bfcl_schema_to_openai_tools(q.get("function", [])),
                "answer": [] if not has_ans else ans_map[qid],
            }
            if not is_blocked(item, blocked):
                out.append(item)
                kept += 1
    return out


def build_codecontests_hard(blocked, rng, target_n=120):
    print("Fetching CodeContests valid + TACO-verified (HARD/MEDIUM_HARD Codeforces/AtCoder)...", flush=True)
    raw = fetch_hf_rows("deepmind/code_contests", "default", "valid", 117, offset=0)
    out = []
    for r in raw:
        rating = int(r.get("cf_rating") or 0)
        desc = (r.get("description") or "").strip()
        if not (1400 <= rating <= 2200) or len(desc) < 80 or len(desc) > 5200 or r.get("input_file") or r.get("output_file"):
            continue
        low_d = desc.lower()
        if any(w in low_d for w in ("interactive", "any valid", "print any", "any order")):
            continue
        tcs = extract_cc_tests(r, max_tests=6)
        if len(tcs) < 3:
            continue
        prompt_text = (
            "Solve the following competitive programming problem in Python 3. "
            "Read from standard input (sys.stdin) and write the exact answer to standard output. "
            "Output ONLY the complete executable Python 3 code inside a single ```python ... ``` block.\n\n"
            f"{desc}"
        )
        item = {
            "id": f"tr_cc_{len(out):03d}",
            "cc_name": str(r.get("name", f"cc_tr_{len(out)}")),
            "benchmark": "CodeContests-train",
            "category": f"CF_{rating}",
            "kind": "code_contests",
            "tier": "hard",
            "prompt": prompt_text,
            "test_cases": tcs,
            "answer": f"PASS:{len(tcs)}/{len(tcs)}",
        }
        if not is_blocked(item, blocked):
            out.append(item)

    taco_raw = fetch_hf_rows("likaixin/TACO-verified", "default", "train", 400, offset=0, batch_len=25)
    rng.shuffle(taco_raw)
    for r in taco_raw:
        if len(out) >= target_n: break
        diff, src = str(r.get("difficulty") or "").upper(), str(r.get("source") or "").lower()
        if diff not in ("MEDIUM", "MEDIUM_HARD", "HARD") or src not in ("codeforces", "atcoder", "codechef"): continue
        if (r.get("starter_code") or "").strip(): continue
        desc = str(r.get("question") or "").strip()
        if len(desc) < 80 or len(desc) > 4800 or any(w in desc.lower() for w in ("interactive", "any valid", "print any", "any order")): continue
        try: io_obj = json.loads(r.get("input_output") or "{}")
        except Exception: continue
        if io_obj.get("fn_name"): continue
        tcs = [{"input": i, "output": o} for i, o in zip(io_obj.get("inputs") or [], io_obj.get("outputs") or []) if isinstance(i, str) and isinstance(o, str) and len(i) <= 6000 and len(o) <= 3000 and o.strip()][:6]
        if len(tcs) < 3: continue
        item = {
            "id": f"tr_taco_{len(out):03d}", "cc_name": str(r.get("name") or f"taco_{r.get('id', len(out))}"),
            "benchmark": "CodeContests-train", "category": f"TACO_{src}_{diff}", "kind": "code_contests", "tier": "hard",
            "prompt": f"Solve the following competitive programming problem in Python 3. Read from standard input (sys.stdin) and write the exact answer to standard output. Output ONLY the complete executable Python 3 code inside a single ```python ... ``` block.\n\n{desc}",
            "test_cases": tcs, "answer": f"PASS:{len(tcs)}/{len(tcs)}",
        }
        if not is_blocked(item, blocked): out.append(item)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-r2", default="/home/m/.gemini/antigravity-cli/brain/4503e7ff-1937-47dd-8177-b025475fd3b4/scratch/bench_v2/eval_r2_100.jsonl")
    ap.add_argument("--eval-500", default="/home/m/.gemini/antigravity-cli/brain/4503e7ff-1937-47dd-8177-b025475fd3b4/scratch/bench_v2/public_eval_500.jsonl")
    ap.add_argument("--rft-prev", default="/home/m/.gemini/antigravity-cli/brain/4503e7ff-1937-47dd-8177-b025475fd3b4/scratch/bench_v2/rft_train_prompts.jsonl")
    ap.add_argument("--out", default="/home/m/.gemini/antigravity-cli/brain/4503e7ff-1937-47dd-8177-b025475fd3b4/scratch/bench_v2/hard_train_pool_r2.jsonl")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    blocked = load_blocked_sets([args.eval_r2, args.eval_500])
    rft_rows = load_jsonl(args.rft_prev)

    math_items = build_math_hard(blocked, rft_rows, rng)
    sg_items = build_supergpqa_hard(blocked, rng, target_n=140)
    bf_items = build_bfcl_hard(blocked, rng)
    cc_items = build_codecontests_hard(blocked, rng, target_n=130)

    # Include 36 Easy anchors (GSM8K/ARC/MBPP) to keep Easy distribution anchored
    easy_cands = [r for r in rft_rows if r.get("benchmark") in ("GSM8K-train", "ARC-Easy-train", "MBPP-train")]
    rng.shuffle(easy_cands)
    easy_items = []
    for r in easy_cands:
        if len(easy_items) >= 36:
            break
        item = {**r, "id": f"tr_easy_{len(easy_items):03d}", "tier": "easy"}
        if not is_blocked(item, blocked):
            easy_items.append(item)

    # Deduplicate internal prompt hashes & strictly assert zero eval overlap
    seen_h = set()
    final_items = []
    for it in math_items + sg_items + bf_items + cc_items + easy_items:
        h = norm_key(it["prompt"])
        if h in seen_h:
            continue
        assert not is_blocked(it, blocked), f"LEAK DETECTED: {it['id']}"
        seen_h.add(h)
        final_items.append(it)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in final_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"OK: total={len(final_items)}, eval_overlap=0 -> {args.out}")
    print("Breakdown:", dict(Counter(it["benchmark"] for it in final_items)))


if __name__ == "__main__":
    main()
