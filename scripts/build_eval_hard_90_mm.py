#!/usr/bin/env python3
"""Pure-functional Multimodal-30 builder and image verifier for eval_hard_90_v2.

Zero classes. Strictly <= 400 lines.
Sources (30 real-image hard multimodal items):
  - MMMU-Pro 10-option STEM/Visual Reasoning (12)
  - OlympiadBench-MM Competition Math (6) + Physics (4)
  - MathVista-Hard College/High-School Visual Math (8)
"""
import ast
import hashlib
import json
import os
import random
import subprocess
import urllib.parse
from PIL import Image

HF_ROWS = "https://datasets-server.huggingface.co/rows"


def curl_bytes(url, timeout=60):
    return subprocess.check_output(["curl", "-sfL", "--max-time", str(timeout), url])


def fetch_hf_rows(dataset, config, split, total, offset=0):
    rows = []
    cur = offset
    q_ds = urllib.parse.quote(dataset, safe="/")
    q_cfg = urllib.parse.quote(config, safe="")
    q_sp = urllib.parse.quote(split, safe="")
    while len(rows) < total:
        length = min(100, total - len(rows))
        url = f"{HF_ROWS}?dataset={q_ds}&config={q_cfg}&split={q_sp}&offset={cur}&length={length}"
        data = json.loads(curl_bytes(url).decode("utf-8"))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        cur += len(batch)
    return rows


def parse_options_list(raw):
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        try:
            v = json.loads(s)
            if isinstance(v, list):
                return v
        except Exception:
            pass
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return v
        except Exception:
            pass
    return []


def format_10_mcq(question, options):
    letters = "ABCDEFGHIJ"
    lines = [question.strip(), ""]
    for i, opt in enumerate(options[:10]):
        lines.append(f"{letters[i]}. {str(opt).strip()}")
    lines.append("\nAnalyze the image and question carefully, and put the single best option letter inside \\boxed{}.")
    return "\n".join(lines)


def download_and_verify_image(url, out_dir, item_id):
    os.makedirs(out_dir, exist_ok=True)
    raw = curl_bytes(url, timeout=60)
    tmp_path = os.path.join(out_dir, f"{item_id}.tmp")
    with open(tmp_path, "wb") as f:
        f.write(raw)
    try:
        with Image.open(tmp_path) as im:
            im.verify()
        with Image.open(tmp_path) as im2:
            w, h = im2.size
            fmt = (im2.format or "PNG").upper()
            ext = "jpg" if fmt == "JPEG" else fmt.lower()
            if ext not in ("png", "jpg", "webp"):
                final_name = f"{item_id}.png"
                final_path = os.path.join(out_dir, final_name)
                im2.convert("RGB").save(final_path, format="PNG")
                os.remove(tmp_path)
            else:
                final_name = f"{item_id}.{ext}"
                final_path = os.path.join(out_dir, final_name)
                os.replace(tmp_path, final_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    assert w >= 32 and h >= 32, f"Image too small: {w}x{h}"
    with open(final_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {
        "image_rel_path": os.path.join("multimodal_hard30_images", final_name),
        "image_width": w,
        "image_height": h,
        "image_format": fmt,
        "image_sha256": sha,
    }


def fetch_mmmu_pro_12(img_dir, seed=2026):
    """Fetch 6 MMMU-Pro pure-vision 10-choice items + 6 MMMU STEM Hard/Medium diagram items."""
    rng = random.Random(seed + 19)
    items = []

    # Part A: 6 MMMU-Pro Vision (10-option pure-vision rendered question+diagram)
    print("[Multimodal] Fetching MMMU/MMMU_Pro vision (quota=6)...", flush=True)
    vis_raw = fetch_hf_rows("MMMU/MMMU_Pro", "vision", "test", 200, offset=0)
    by_subj = {}
    for r in vis_raw:
        opts = parse_options_list(r.get("options"))
        ans = str(r.get("answer") or "").strip().upper()
        img = r.get("image")
        if isinstance(img, dict) and img.get("src") and len(opts) >= 8 and ans in "ABCDEFGHIJ":
            by_subj.setdefault(str(r.get("subject") or "STEM"), []).append((r, opts, ans))
    for lst in by_subj.values():
        rng.shuffle(lst)
    ordered, round_i = [], 0
    subjs = sorted(by_subj.keys())
    while True:
        progressed = False
        for s in subjs:
            if round_i < len(by_subj[s]):
                ordered.append(by_subj[s][round_i])
                progressed = True
        if not progressed:
            break
        round_i += 1
    picked_v = 0
    for r, opts, ans in ordered:
        item_id = f"mm90_mmmupro_vis_{picked_v:02d}"
        try:
            meta = download_and_verify_image(r["image"]["src"], img_dir, item_id)
        except Exception:
            continue
        q_txt = "Read the question and diagram in the image carefully, then choose the single best option."
        items.append({
            "id": item_id,
            "domain": "multimodal",
            "tier": "hard",
            "benchmark": "MMMU-Pro-Vision",
            "category": str(r.get("subject") or "STEM"),
            "kind": "multimodal_mcq",
            "orig_id": str(r.get("id", picked_v)),
            "prompt": format_10_mcq(q_txt, opts),
            "answer": ans,
            **meta,
        })
        picked_v += 1
        if picked_v >= 6:
            break
    assert picked_v == 6, f"MMMU-Pro Vision: expected 6, got {picked_v}"

    # Part B: 6 MMMU STEM Hard/Medium (Math, Physics, Computer_Science, Chemistry, Electronics, Mechanical_Engineering)
    stem_cfgs = ["Math", "Physics", "Computer_Science", "Chemistry", "Electronics", "Mechanical_Engineering"]
    picked_s = 0
    for cfg in stem_cfgs:
        print(f"[Multimodal] Fetching MMMU/MMMU {cfg} validation (quota=1)...", flush=True)
        rows = fetch_hf_rows("MMMU/MMMU", cfg, "validation", 30, offset=0)
        cands = []
        for r in rows:
            opts = parse_options_list(r.get("options"))
            ans = str(r.get("answer") or "").strip().upper()
            img1 = r.get("image_1")
            diff = str(r.get("topic_difficulty") or "").lower()
            if (
                isinstance(img1, dict) and img1.get("src") and not r.get("image_2")
                and len(opts) >= 4 and ans in "ABCDEFGHIJ" and diff in ("hard", "medium")
            ):
                cands.append((0 if diff == "hard" else 1, rng.random(), r, opts, ans))
        cands.sort(key=lambda x: (x[0], x[1]))
        got = False
        for _, _, r, opts, ans in cands:
            item_id = f"mm90_mmmu_stem_{picked_s:02d}"
            try:
                meta = download_and_verify_image(r["image_1"]["src"], img_dir, item_id)
            except Exception:
                continue
            items.append({
                "id": item_id,
                "domain": "multimodal",
                "tier": "hard",
                "benchmark": "MMMU-STEM-Hard",
                "category": f"{cfg}/{r.get('topic_difficulty', 'Hard')}",
                "kind": "multimodal_mcq",
                "orig_id": str(r.get("id", picked_s)),
                "prompt": format_10_mcq(str(r.get("question") or ""), opts),
                "answer": ans,
                **meta,
            })
            picked_s += 1
            got = True
            break
        assert got, f"MMMU/MMMU {cfg}: failed to pick 1 valid hard/medium item"
    return items


def fetch_olympiad_mm_10(img_dir, seed=2026):
    rng = random.Random(seed + 23)
    items = []
    specs = [
        ("OE_MM_maths_en_COMP", "OlympiadBench-MM-Math", "obmath", 6),
        ("OE_MM_physics_en_COMP", "OlympiadBench-MM-Phys", "obphys", 4),
    ]
    for cfg, bm, tag, quota in specs:
        print(f"[Multimodal] Fetching Hothan/OlympiadBench {cfg} (quota={quota})...", flush=True)
        rows = fetch_hf_rows("Hothan/OlympiadBench", cfg, "train", 120, offset=0)
        cands = [
            r for r in rows
            if isinstance(r.get("image_1"), dict) and r["image_1"].get("src") and not r.get("image_2")
            and not r.get("is_multiple_answer")
            and isinstance(r.get("final_answer"), list) and len(r["final_answer"]) == 1
            and 0 < len(str(r["final_answer"][0]).strip()) <= 48
        ]
        rng.shuffle(cands)
        picked = 0
        for r in cands:
            item_id = f"mm90_{tag}_{picked:02d}"
            try:
                meta = download_and_verify_image(r["image_1"]["src"], img_dir, item_id)
            except Exception:
                continue
            q_txt = str(r.get("question") or "").strip()
            unit = str(r.get("unit") or "").strip()
            unit_note = f" (unit: {unit})" if unit else ""
            prompt = f"{q_txt}\n\nUse the provided diagram and put your exact final answer{unit_note} inside \\boxed{{}}."
            items.append({
                "id": item_id,
                "domain": "multimodal",
                "tier": "hard",
                "benchmark": bm,
                "category": str(r.get("subfield") or cfg),
                "kind": "multimodal_math",
                "orig_id": str(r.get("id", picked)),
                "prompt": prompt,
                "answer": str(r["final_answer"][0]).strip(),
                **meta,
            })
            picked += 1
            if picked >= quota:
                break
        assert picked == quota, f"OlympiadBench {cfg}: expected {quota}, got {picked}"
    return items


def fetch_mathvista_8(img_dir, seed=2026):
    rng = random.Random(seed + 29)
    print("[Multimodal] Fetching AI4Math/MathVista testmini (quota=8)...", flush=True)
    mv_raw = fetch_hf_rows("AI4Math/MathVista", "default", "testmini", 300, offset=0)
    cands = []
    for r in mv_raw:
        md = r.get("metadata") or {}
        grade = str(md.get("grade") or "").lower()
        img_obj = r.get("decoded_image") or {}
        ans = str(r.get("answer") or "").strip()
        if not (isinstance(img_obj, dict) and img_obj.get("src") and ans):
            continue
        if grade not in ("college", "high school"):
            continue
        if r.get("question_type") == "free_form" and r.get("answer_type") in ("integer", "float"):
            cands.append(r)
        elif r.get("question_type") == "multi_choice" and isinstance(r.get("choices"), list) and len(r["choices"]) >= 4:
            if ans in r["choices"]:
                cands.append(r)
    rng.shuffle(cands)
    items, picked = [], 0
    for r in cands:
        item_id = f"mm90_mathvista_{picked:02d}"
        try:
            meta = download_and_verify_image(r["decoded_image"]["src"], img_dir, item_id)
        except Exception:
            continue
        if r.get("question_type") == "multi_choice":
            choices = r["choices"]
            letter = "ABCDEFGHIJ"[choices.index(str(r["answer"]).strip())]
            prompt = format_10_mcq(str(r["question"]), choices)
            kind, ans = "multimodal_mcq", letter
        else:
            prompt = str(r["question"]).strip() + "\n\nUse the image and put your final numeric answer inside \\boxed{}."
            kind, ans = "multimodal_math", str(r["answer"]).strip()
        md = r.get("metadata") or {}
        items.append({
            "id": item_id,
            "domain": "multimodal",
            "tier": "hard",
            "benchmark": "MathVista-Hard",
            "category": f"{md.get('grade', '')}/{md.get('task', 'visual_math')}",
            "kind": kind,
            "orig_id": str(r.get("pid", picked)),
            "prompt": prompt,
            "answer": ans,
            **meta,
        })
        picked += 1
        if picked >= 8:
            break
    assert picked == 8, f"MathVista: expected 8, got {picked}"
    return items


def build_multimodal_30(img_dir, seed=2026, existing_mm=None):
    existing = list(existing_mm or [])
    by_bm = {}
    for it in existing:
        by_bm.setdefault(it["benchmark"], []).append(it)
    mmmu = by_bm.get("MMMU-Pro-Vision", []) + by_bm.get("MMMU-STEM-Hard", [])
    if len(mmmu) < 12:
        mmmu = fetch_mmmu_pro_12(img_dir, seed=seed)
    ob = by_bm.get("OlympiadBench-MM-Math", []) + by_bm.get("OlympiadBench-MM-Phys", [])
    if len(ob) < 10:
        ob = fetch_olympiad_mm_10(img_dir, seed=seed)
    mv = by_bm.get("MathVista-Hard", [])
    if len(mv) < 8:
        mv = fetch_mathvista_8(img_dir, seed=seed)
    return mmmu[:12] + ob[:10] + mv[:8]


def verify_multimodal_images(items, eval_dir):
    valid = 0
    for it in items:
        if it.get("domain") == "multimodal":
            p = os.path.join(eval_dir, it["image_rel_path"])
            assert os.path.exists(p), f"Missing image {p}"
            with Image.open(p) as im:
                im.verify()
            valid += 1
    return valid
