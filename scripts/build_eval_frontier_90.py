#!/usr/bin/env python3
"""Round-5 TODO 9.1: Build Zero-Water Hard-Frontier-90 Benchmark (`eval_frontier_90.jsonl`).

Pure-functional (0 classes, <= 400 lines).
Selects 90 objectively hard problems strictly by benchmark difficulty metadata (NEVER by model outcome!)
targeting ~25%-50% Native Baseline pass rate across all 3 domains:
  - Math-30: AIME-2026 (10) + HMMT-Feb-2026 (10) + HMMT-Nov-2025 (5) + CMIMC-2025 (5)
  - Code/Agentic-30: CodeContests CF 1500-2400 (22) + BFCL-Hard live_parallel_multiple & live_irrelevance (8)
  - Hard-MM-30: MMMU-Pro-Vision 10-option pure-vision (18) + OlympiadBench-MM-Phys competition physics (12)
Enforces strict ZERO overlap against all training pools and verifies 30/30 real images with PIL.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import build_eval_hard_90_mm as mmb


def norm_key(text):
    return hashlib.sha1(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8")).hexdigest()


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_train_exclusions(eval_dir, root_dir):
    ex_p, ex_pref, ex_ids = set(), set(), set()
    train_paths = [
        os.path.join(eval_dir, "hard_train_pool_r3.jsonl"),
        os.path.join(root_dir, "loop_ft_qwen38_r4_data", "qwen38_grpo_raw.jsonl"),
        os.path.join(root_dir, "loop_ft_r3_grpo_data", "r3_grpo_raw.jsonl"),
        os.path.join(root_dir, "loop_ft_r2_data", "r2_merged_raw.jsonl"),
    ]
    for p in train_paths:
        for r in load_jsonl(p):
            if r.get("id"):
                ex_ids.add(r["id"])
            if r.get("prompt"):
                ex_p.add(norm_key(r["prompt"]))
                ex_pref.add(norm_key(r["prompt"][:160]))
    return ex_p, ex_pref, ex_ids


def fetch_extra_mmmu_pro_vision(img_dir, existing_shas, quota=12, seed=2026):
    print(f"[Frontier-MM] Fetching {quota} unseen MMMU-Pro-Vision (10-option pure vision)...", flush=True)
    raw = mmb.fetch_hf_rows("MMMU/MMMU_Pro", "vision", "test", 300, offset=200)
    rng = random.Random(seed + 501)
    hard_subjs = {
        "Physics", "Mechanical_Engineering", "Electronics", "Math", "Computer_Science",
        "Chemistry", "Materials", "Finance", "Accounting", "Economics", "Energy_and_Power",
    }
    by_s = {}
    for r in raw:
        subj = str(r.get("subject") or "Other")
        opts = mmb.parse_options_list(r.get("options"))
        ans = str(r.get("answer") or "").strip().upper()
        img_obj = r.get("image")
        url = img_obj.get("src") if isinstance(img_obj, dict) else None
        if len(opts) >= 8 and len(ans) == 1 and ans in "ABCDEFGHIJ" and url:
            by_s.setdefault(subj, []).append((r, opts, ans, url))
    for v in by_s.values():
        rng.shuffle(v)
    ordered = [s for s in sorted(by_s) if s in hard_subjs] + [s for s in sorted(by_s) if s not in hard_subjs]

    out, idx = [], 0
    while len(out) < quota and idx < 40:
        prog = False
        for s in ordered:
            if len(out) >= quota:
                break
            if idx < len(by_s[s]):
                r, opts, ans, url = by_s[s][idx]
                prog = True
                iid = f"fmm90_mmmupro_vis_{len(out):02d}"
                try:
                    meta = mmb.download_and_verify_image(url, img_dir, iid)
                except Exception:
                    continue
                if meta["image_sha256"] in existing_shas:
                    continue
                existing_shas.add(meta["image_sha256"])
                meta["image_rel_path"] = os.path.join("multimodal_frontier30_images", os.path.basename(meta["image_rel_path"]))
                q_txt = (
                    f"Subject: {s}. Read the full question, equations, diagram, and all 10 options directly from the image. "
                    f"Solve step-by-step and output ONLY the single best option letter (A-J) inside \\boxed{{}}."
                )
                out.append({
                    "id": iid, "tier": "hard", "domain": "multimodal", "benchmark": "MMMU-Pro-Vision",
                    "kind": "multimodal_mcq", "category": f"mmmu_pro_vis_{s.lower()}",
                    "prompt": q_txt, "answer": ans, "orig_id": str(r.get("id", "")), **meta,
                })
        if not prog:
            break
        idx += 1
    print(f"  -> collected {len(out)}/{quota} unseen MMMU-Pro-Vision", flush=True)
    return out


def fetch_extra_olympiad_phys(img_dir, existing_shas, existing_prompts, quota=8, seed=2026):
    print(f"[Frontier-MM] Fetching {quota} unseen OlympiadBench-MM-Phys...", flush=True)
    raw = mmb.fetch_hf_rows("Hothan/OlympiadBench", "OE_MM_physics_en_COMP", "train", 200, offset=0)
    rng = random.Random(seed + 709)
    rng.shuffle(raw)
    out = []
    for r in raw:
        if len(out) >= quota:
            break
        q = str(r.get("question") or "").strip()
        if not q or norm_key(q) in existing_prompts:
            continue
        ans_list = r.get("final_answer") or []
        if not isinstance(ans_list, list) or len(ans_list) != 1:
            continue
        ans = str(ans_list[0]).strip()
        if not ans or len(ans) > 64 or "," in ans:
            continue
        img_obj = r.get("image_1")
        url = img_obj.get("src") if isinstance(img_obj, dict) else None
        if not url or r.get("image_2"):
            continue
        iid = f"fmm90_obphys_{len(out):02d}"
        try:
            meta = mmb.download_and_verify_image(url, img_dir, iid)
        except Exception:
            continue
        if meta["image_sha256"] in existing_shas:
            continue
        existing_shas.add(meta["image_sha256"])
        existing_prompts.add(norm_key(q))
        meta["image_rel_path"] = os.path.join("multimodal_frontier30_images", os.path.basename(meta["image_rel_path"]))
        unit = str(r.get("unit") or "").strip()
        u_hint = f" Express the final value in units of {unit}." if unit and unit.lower() != "none" else ""
        prompt = f"{q}\n\nAnalyze the physics diagram carefully.{u_hint} Put your final exact expression or numerical answer inside \\boxed{{}}."
        out.append({
            "id": iid, "tier": "hard", "domain": "multimodal", "benchmark": "OlympiadBench-MM-Phys",
            "kind": "multimodal_math", "category": "olympiad_mm_phys",
            "prompt": prompt, "answer": ans, "orig_id": str(r.get("id", "")), **meta,
        })
    print(f"  -> collected {len(out)}/{quota} unseen OlympiadBench-MM-Phys", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="/home/m/orlm/eval_data")
    ap.add_argument("--root-dir", default="/home/m/orlm")
    ap.add_argument("--out", default="/home/m/orlm/eval_data/eval_frontier_90.jsonl")
    args = ap.parse_args()

    h90 = load_jsonl(os.path.join(args.eval_dir, "eval_hard_90_v2.jsonl"))
    r2 = load_jsonl(os.path.join(args.eval_dir, "eval_r2_100.jsonl"))
    ex_p, ex_pref, ex_ids = build_train_exclusions(args.eval_dir, args.root_dir)

    # 1. Math-30 (all 30 competition math items from eval_hard_90_v2: objective Base = 33.3%)
    math_30 = [dict(it) for it in h90 if it.get("domain") == "math"]
    assert len(math_30) == 30, f"Expected 30 math, got {len(math_30)}"

    # 2. Code/Agentic-30: 22 hard CodeContests (12 from h90 + 10 from r2) + 8 hardest BFCL (parallel_multiple & irrelevance)
    cc_h90 = [dict(it) for it in h90 if it.get("benchmark") == "CodeContests-v4"]
    cc_r2 = [dict(it) for it in r2 if it.get("benchmark") == "CodeContests"][:10]
    for it in cc_r2:
        it["domain"] = "agentic"
    bfcl_hard_cats = [
        dict(it) for it in h90
        if it.get("benchmark") == "BFCL-Hard-v4"
        and any(k in str(it.get("category", "")).lower() for k in ("irrelevance", "parallel_multiple"))
    ]
    bfcl_8 = bfcl_hard_cats[:8]
    if len(bfcl_8) < 8:
        seen_b = {x["id"] for x in bfcl_8}
        for it in h90:
            if it.get("benchmark") == "BFCL-Hard-v4" and it["id"] not in seen_b:
                bfcl_8.append(dict(it))
                seen_b.add(it["id"])
                if len(bfcl_8) >= 8:
                    break
    agentic_30 = cc_h90 + cc_r2 + bfcl_8
    assert len(agentic_30) == 30, f"Expected 30 agentic, got {len(agentic_30)}"

    # 3. Hard-MM-30: 18 MMMU-Pro-Vision (6 existing + 12 unseen) + 12 OlympiadBench-MM-Phys (4 existing + 8 unseen)
    exist_mm_vis = [dict(it) for it in h90 if it.get("benchmark") == "MMMU-Pro-Vision"]
    exist_mm_phys = [dict(it) for it in h90 if it.get("benchmark") == "OlympiadBench-MM-Phys"]
    exist_shas = {it.get("image_sha256", "") for it in h90 if it.get("image_sha256")}
    exist_prompts = {norm_key(it.get("prompt", "")) for it in h90} | ex_p

    img_dir = os.path.join(args.eval_dir, "multimodal_frontier30_images")
    os.makedirs(img_dir, exist_ok=True)
    new_vis = fetch_extra_mmmu_pro_vision(img_dir, exist_shas, quota=18 - len(exist_mm_vis))
    new_phys = fetch_extra_olympiad_phys(img_dir, exist_shas, exist_prompts, quota=12 - len(exist_mm_phys))
    mm_30 = exist_mm_vis + new_vis + exist_mm_phys + new_phys
    assert len(mm_30) == 30, f"Expected 30 hard MM, got {len(mm_30)}"

    all_90 = math_30 + agentic_30 + mm_30
    # Strict zero-overlap + 30/30 PIL image check
    seen_ids = set()
    valid_imgs = 0
    for it in all_90:
        assert it["id"] not in seen_ids, f"Duplicate id: {it['id']}"
        seen_ids.add(it["id"])
        assert it["id"] not in ex_ids, f"Train ID overlap: {it['id']}"
        assert norm_key(it.get("prompt", "")) not in ex_p, f"Train prompt overlap: {it['id']}"
        if it.get("domain") == "multimodal":
            ip = os.path.join(args.eval_dir, it["image_rel_path"])
            with Image.open(ip) as im:
                im.verify()
            valid_imgs += 1

    with open(args.out, "w", encoding="utf-8") as f:
        for it in all_90:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(
        f"[FRONTIER-90 VERIFY PASS] total={len(all_90)} domains={dict(Counter(it['domain'] for it in all_90))} "
        f"benchmarks={dict(Counter(it['benchmark'] for it in all_90))} valid_images={valid_imgs}/30 train_overlap=0 -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
