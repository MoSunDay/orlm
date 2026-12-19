#!/usr/bin/env python3
"""Public benchmark evaluation harness for ORLM Qwen4-35B-A3B-FP8.

Pure functional design (no classes). Supports GSM8K, MATH-500, ARC-Easy,
and MMLU-Pro with exact boxed/math/choice equivalence checking, detailed
thinking-token pathology metrics, and per-item JSONL logging.
"""
import argparse
import concurrent.futures
import json
import math
import os
import queue
import re
import sys
import threading
import time
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import eval_agentic_graders as ag
import eval_hard_90_graders as h90

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

META_CHATTER_RE = re.compile(
    r"(?i)(format:|formatting:|use markdown|keep it concise|brief intro|"
    r"answer in chinese|answer directly|simple factual|provide explanation|"
    r"i should explain|let me double[- ]check|let me recheck|let me verify again|"
    r"wait, let me|hold on, let me)"
)


def extract_last_boxed(text):
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def strip_latex_wrappers(s):
    s = (s or "").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("{,}", "").replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac\{", r"\\frac{", s)
    s = re.sub(r"\\tfrac\{", r"\\frac{", s)
    s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s)
    # Strip leading variable assignment like "x = 83" or "v = \begin{pmatrix}..."
    if "=" in s and not s.startswith("\\begin"):
        lhs, rhs = s.rsplit("=", 1)
        if len(lhs.strip()) <= 16 and rhs.strip():
            s = rhs.strip()
    s = s.rstrip(".")
    return re.sub(r"\s+", "", s)


def try_parse_float(s):
    raw = strip_latex_wrappers(s).replace(",", "")
    if not raw:
        return None
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", raw)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        den = float(m_frac.group(3))
        return sign * float(m_frac.group(2)) / den if den != 0 else None
    m_slash = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", raw)
    if m_slash:
        den = float(m_slash.group(2))
        return float(m_slash.group(1)) / den if den != 0 else None
    try:
        return float(raw)
    except ValueError:
        pass
    # Handle trailing unit words inside boxed number e.g. "160 minutes", "45 miles", "8 years old"
    m_unit = re.match(r"^(-?\d+(?:\.\d+)?)[a-zA-Z/]+$", raw)
    if m_unit:
        try:
            return float(m_unit.group(1))
        except ValueError:
            return None
    return None


def normalize_choice(raw):
    if not raw:
        return ""
    s = strip_latex_wrappers(raw).upper()
    m = re.match(r"^\(?([A-J1-5])\)?[\.\):]?$", s)
    if m:
        return m.group(1)
    m2 = re.search(r"\b([A-J])\b", raw.upper())
    return m2.group(1) if m2 else s[:1]


def extract_prediction(content, answer_type):
    boxed = extract_last_boxed(content)
    if boxed is not None:
        return normalize_choice(boxed) if answer_type == "choice" else boxed
    if answer_type == "choice":
        for pat in [
            r"(?i)(?:final\s+answer|answer|option)\s*(?:is|:)\s*\*?\*?([A-J1-5])\b",
            r"\*\*([A-J1-5])\*\*",
            r"(?:^|\n)\s*([A-J1-5])\s*[\.\)]",
        ]:
            ms = re.findall(pat, content or "")
            if ms:
                return ms[-1].upper()
        return ""
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", content or "")
    return nums[-1].replace(",", "") if nums else ""


def is_correct(pred, gold, answer_type):
    if not pred:
        return False
    if answer_type == "choice":
        return normalize_choice(pred) == normalize_choice(gold)
    p_norm = strip_latex_wrappers(pred)
    g_norm = strip_latex_wrappers(gold)
    if p_norm == g_norm or p_norm.lower() == g_norm.lower():
        return True
    # Comma-separated unordered list of roots/numbers e.g. "-2,1" == "1,-2"
    if "," in p_norm and "," in g_norm and not p_norm.startswith("(") and not g_norm.startswith("("):
        ps = sorted(x.strip() for x in p_norm.split(","))
        gs = sorted(x.strip() for x in g_norm.split(","))
        if ps == gs:
            return True
    pf = try_parse_float(pred)
    gf = try_parse_float(gold)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= 1e-4 * max(1.0, abs(gf))
    return h90.grade_math_equivalence(pred, gold)


def count_repeated_ngrams(text, n=6):
    toks = re.findall(r"\S+", (text or "").lower())
    if len(toks) < n:
        return 0
    seen = {}
    reps = 0
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i : i + n])
        c = seen.get(g, 0)
        if c >= 1:
            reps += 1
        seen[g] = c + 1
    return reps


def query_one(endpoint, model, item, args):
    ds_name = item.get("benchmark") or item["dataset"]
    kind = item.get("kind") or item["answer_type"]
    gold = item["answer"] if "answer" in item else item["gold"]
    if item.get("image_rel_path"):
        messages = h90.build_openai_multimodal_messages(item, os.path.dirname(os.path.abspath(args.dataset)))
    else:
        messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]

    body = {
        "model": model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
    }
    if item.get("tools"):
        body["tools"] = item["tools"]
    if args.think_suppress:
        body["think_suppress"] = True
    if args.think_budget > 0:
        body["max_thinking_tokens"] = args.think_budget
    if args.presence_penalty > 0.0:
        body["presence_penalty"] = args.presence_penalty

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=args.timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0

    choice = res["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason") or ""
    rc = str(msg.get("reasoning_content") or "")
    ct = str(msg.get("content") or "")
    msg_tc = msg.get("tool_calls")
    usage = res.get("usage") or {}
    timings = res.get("timings") or {}

    comp_toks = int(usage.get("completion_tokens", 0))
    # Unclosed <think> truncation: hit max_tokens with empty reasoning_content (still inside <think>)
    unclosed_think = (
        (finish_reason == "length" or comp_toks >= args.max_tokens - 1)
        and len(rc) == 0
        and "<tool_call>" not in ct
        and "```" not in ct
        and extract_last_boxed(ct) is None
    )
    total_chars = max(1, len(rc) + len(ct))
    if "think_tokens" in timings:
        think_toks = int(timings["think_tokens"])
    elif unclosed_think:
        think_toks = comp_toks
    else:
        think_toks = int(round(comp_toks * (len(rc) / total_chars)))
    ans_toks = max(0, comp_toks - think_toks)

    if unclosed_think:
        pred, ok = "", False
    elif kind in ("bfcl_tool", "bfcl_irrelevance"):
        ok, pred = ag.grade_bfcl(item, ct, msg_tc)
    elif kind == "humaneval":
        ok, pred = ag.grade_humaneval(item, ct)
    elif kind == "code_contests":
        ok, pred = ag.grade_code_contests(item, ct)
    elif kind in ("multimodal_mcq", "multimodal_math"):
        ok, pred = h90.grade_item(item, ct, msg_tc)
    else:
        ans_type = "choice" if kind in ("mcq", "choice") else kind
        pred = extract_prediction(ct, ans_type)
        ok = is_correct(pred, str(gold), ans_type)

    meta_hits = len(META_CHATTER_RE.findall(rc))
    rep_ngrams = count_repeated_ngrams(rc if rc else (ct if unclosed_think else ""))

    return {
        "id": item["id"],
        "tier": item.get("tier", "all"),
        "dataset": ds_name,
        "category": item.get("category", ""),
        "gold": gold if isinstance(gold, str) else json.dumps(gold, ensure_ascii=False)[:240],
        "pred": pred[:240],
        "correct": ok,
        "unclosed_think": unclosed_think,
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": comp_toks,
        "think_tokens": think_toks,
        "answer_tokens": ans_toks,
        "wall_ms": round(wall_ms, 2),
        "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "meta_chatter_hits": meta_hits,
        "rep_6grams": rep_ngrams,
        "think_suppressed": bool(timings.get("think_suppressed", False)),
        "think_suppress_reason": timings.get("think_suppress_reason", ""),
        "loop_triggered_tokens": int(timings.get("loop_triggered_tokens", 0)),
        "loop_total_tokens": int(timings.get("loop_total_tokens", 0)),
        "loop_k2_tokens": int(timings.get("loop_k2_tokens", 0)),
        "reasoning_preview": rc[:500],
        "content_preview": ct[:500],
        "reasoning_chars": len(rc),
        "content_chars": len(ct),
    }


def summarize_results(records):
    by_ds = {}
    by_tier = {}
    for r in records:
        by_ds.setdefault(r["dataset"], []).append(r)
        t = r.get("tier", "all")
        if t in ("easy", "hard"):
            by_tier.setdefault(t, []).append(r)

    def agg(rows):
        n = max(1, len(rows))
        acc = sum(1 for r in rows if r["correct"]) / n
        unclosed = sum(1 for r in rows if r["unclosed_think"])
        avg_think = sum(r["think_tokens"] for r in rows) / n
        avg_comp = sum(r["completion_tokens"] for r in rows) / n
        avg_ms = sum(r["wall_ms"] for r in rows) / n
        tot_s = sum(r["wall_ms"] for r in rows) / 1000.0
        avg_tps = sum(r["decode_tps"] for r in rows) / n
        tot_meta = sum(r["meta_chatter_hits"] for r in rows)
        tot_rep = sum(r["rep_6grams"] for r in rows)
        sup_n = sum(1 for r in rows if r.get("think_suppressed"))
        lt_trig = sum(int(r.get("loop_triggered_tokens", 0)) for r in rows)
        lt_tot = sum(int(r.get("loop_total_tokens", 0)) for r in rows)
        lt_k2 = sum(int(r.get("loop_k2_tokens", 0)) for r in rows)
        trig_pct = (100.0 * lt_trig / lt_tot) if lt_tot > 0 else 0.0
        return {
            "n": len(rows),
            "correct": sum(1 for r in rows if r["correct"]),
            "accuracy_pct": round(acc * 100.0, 2),
            "unclosed_think": unclosed,
            "avg_think_tokens": round(avg_think, 1),
            "avg_completion_tokens": round(avg_comp, 1),
            "avg_wall_ms": round(avg_ms, 1),
            "total_wall_s": round(tot_s, 2),
            "avg_decode_tps": round(avg_tps, 2),
            "meta_chatter_hits": tot_meta,
            "rep_6grams": tot_rep,
            "think_suppressed_count": sup_n,
            "loop_triggered_tokens": lt_trig,
            "loop_total_tokens": lt_tot,
            "loop_k2_tokens": lt_k2,
            "loop_trigger_pct": round(trig_pct, 2),
        }

    summary = {"overall": agg(records), "by_tier": {}, "by_dataset": {}}
    for t in ("easy", "hard"):
        if t in by_tier:
            summary["by_tier"][t] = agg(by_tier[t])
    order = [
        "ARC-Easy",
        "GSM8K",
        "MATH-Easy",
        "BFCL-Easy",
        "HumanEval-Easy",
        "MATH-500",
        "AIME-2024",
        "AIME-2025",
        "HMMT-2025",
        "GPQA-Diamond",
        "SuperGPQA-Hard",
        "MMLU-Pro",
        "BFCL-v3-Agentic",
        "BFCL-Hard",
        "HumanEval-Coding",
        "HumanEval+",
        "CodeContests",
    ]
    for ds in order + [k for k in sorted(by_ds.keys()) if k not in order]:
        if ds in by_ds:
            summary["by_dataset"][ds] = agg(by_ds[ds])
    return summary


def print_table(label, summary):
    print(f"\n==================== {label} ====================")
    hdr = f"{'Dataset':<17} {'N':>4} {'Acc%':>7} {'Uncl':>5} {'AvgThk':>8} {'AvgTot':>8} {'AvgMs':>8} {'Tok/s':>7} {'Trig%':>6} {'Rep6':>6}"
    print(hdr)
    print("-" * len(hdr))
    for ds, s in summary["by_dataset"].items():
        print(
            f"{ds:<17} {s['n']:>4} {s['accuracy_pct']:>6.2f}% {s['unclosed_think']:>5} "
            f"{s['avg_think_tokens']:>8.1f} {s['avg_completion_tokens']:>8.1f} "
            f"{s['avg_wall_ms']:>8.1f} {s['avg_decode_tps']:>7.2f} "
            f"{s['loop_trigger_pct']:>5.1f}% {s['rep_6grams']:>6}"
        )
    if summary.get("by_tier"):
        print("-" * len(hdr))
        for t in ("easy", "hard"):
            if t in summary["by_tier"]:
                s = summary["by_tier"][t]
                lbl = "TIER-EASY-50" if t == "easy" else "TIER-HARD-50"
                print(
                    f"{lbl:<17} {s['n']:>4} {s['accuracy_pct']:>6.2f}% {s['unclosed_think']:>5} "
                    f"{s['avg_think_tokens']:>8.1f} {s['avg_completion_tokens']:>8.1f} "
                    f"{s['avg_wall_ms']:>8.1f} {s['avg_decode_tps']:>7.2f} "
                    f"{s['loop_trigger_pct']:>5.1f}% {s['rep_6grams']:>6}"
                )
    o = summary["overall"]
    print("-" * len(hdr))
    print(
        f"{'OVERALL':<17} {o['n']:>4} {o['accuracy_pct']:>6.2f}% {o['unclosed_think']:>5} "
        f"{o['avg_think_tokens']:>8.1f} {o['avg_completion_tokens']:>8.1f} "
        f"{o['avg_wall_ms']:>8.1f} {o['avg_decode_tps']:>7.2f} "
        f"{o['loop_trigger_pct']:>5.1f}% {o['rep_6grams']:>6}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:9001")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="Run")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--think-suppress", action="store_true")
    ap.add_argument("--think-budget", type=int, default=0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--domains", default="", help="Optional comma-separated domain filter (e.g. math,agentic)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if args.domains.strip():
        allowed_domains = {d.strip().lower() for d in args.domains.split(",") if d.strip()}
        items = [it for it in items if str(it.get("domain", "")).lower() in allowed_domains]
    if args.limit > 0:
        items = items[: args.limit]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    records = []
    done_ids = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as rf:
            for line in rf:
                if line.strip():
                    r = json.loads(line)
                    records.append(r)
                    done_ids.add(r["id"])
        print(f"[{args.label}] Resumed {len(done_ids)} completed items from {args.out}", flush=True)

    endpoints = [e.strip() for e in args.endpoint.split(",") if e.strip()]
    todo = [it for it in items if it["id"] not in done_ids]
    mode = "a" if (args.resume and done_ids) else "w"
    t_all = time.perf_counter()
    with open(args.out, mode, encoding="utf-8") as out_f:
        if args.concurrency <= 1 and len(endpoints) == 1:
            for it in todo:
                rec = query_one(endpoints[0], args.model, it, args)
                records.append(rec)
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                idx = len(records)
                if idx % 20 == 0 or idx == len(items):
                    ok_n = sum(1 for r in records if r["correct"])
                    print(
                        f"[{args.label}] {idx}/{len(items)} acc={ok_n/idx*100:.1f}% "
                        f"last={rec['id']} ok={rec['correct']} thk={rec['think_tokens']} "
                        f"tot={rec['completion_tokens']} ms={rec['wall_ms']:.0f}",
                        flush=True,
                    )
        else:
            workers = max(args.concurrency, len(endpoints))
            q = queue.Queue()
            for it in todo:
                q.put(it)
            write_lock = threading.Lock()
            errors = []

            def worker_loop(ep):
                while True:
                    try:
                        it = q.get_nowait()
                    except queue.Empty:
                        return
                    rec = None
                    last_err = None
                    for attempt in range(3):
                        try:
                            rec = query_one(ep, args.model, it, args)
                            break
                        except Exception as e:
                            last_err = e
                            time.sleep(2.0 * (attempt + 1))
                    if rec is None:
                        with write_lock:
                            errors.append((it["id"], str(last_err)))
                        continue
                    with write_lock:
                        records.append(rec)
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                        idx = len(records)
                        if idx % 10 == 0 or idx == len(items):
                            ok_n = sum(1 for r in records if r["correct"])
                            print(
                                f"[{args.label}] {idx}/{len(items)} acc={ok_n/idx*100:.1f}% "
                                f"last={rec['id']} ok={rec['correct']} thk={rec['think_tokens']} "
                                f"tot={rec['completion_tokens']} tps={rec['decode_tps']}",
                                flush=True,
                            )

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(worker_loop, endpoints[w % len(endpoints)]) for w in range(workers)]
                for fut in futs:
                    fut.result()
            if errors:
                raise RuntimeError(f"Failed items ({len(errors)}): {errors[:5]}")

    summary = summarize_results(records)
    summary["label"] = args.label
    summary["max_tokens"] = args.max_tokens
    summary["wall_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    print_table(args.label, summary)

    sum_path = args.out.rsplit(".", 1)[0] + "_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved -> {args.out} & {sum_path}")


if __name__ == "__main__":
    main()
