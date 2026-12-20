#!/usr/bin/env python3
"""Round-3 TODO 6.1: On-Policy G=4 Mixed-Outcome GRPO Group Miner & Dataset Packer.
Merges fresh On-Policy G=4 groups with R2 counterfactual pairs up to max_seq_len=2688,
computes exact group-normalized +A/-A advantages & LCP fork points, and writes
`loop_ft_r3_grpo_data/` ready for `orlm dump-hidden`. Pure functional (0 classes)."""
import argparse
import concurrent.futures
import json
import math
import os
import random
import struct
import sys
import time
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
for d in (SCRIPT_DIR, PARENT_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import build_hard_train_pool_r2 as pool2
import mine_hard_forks_r2 as mine2
import pool_r3_builder as r3pool


def mine_grpo_groups(
    endpoint, model, prompts, raw_out_path, group_size=4, max_tokens=2400, concurrency=4, timeout=240, target_mixed=70
):
    t0 = time.time()
    seen_ids = set()
    n_mixed = n_all_ok = n_all_fail = 0
    if os.path.exists(raw_out_path):
        for r in pool2.load_jsonl(raw_out_path):
            seen_ids.add(r["id"])
            if r.get("tag") == "grpo_mixed":
                n_mixed += 1
            elif r.get("tag") == "grpo_all_ok":
                n_all_ok += 1
            else:
                n_all_fail += 1
    todo = [it for it in prompts if it["id"] not in seen_ids]
    print(f"[R3 GRPO MINE] total={len(prompts)} resume_done={len(seen_ids)} mixed={n_mixed}/{target_mixed} todo={len(todo)}", flush=True)
    if not todo or n_mixed >= target_mixed:
        return {"mixed": n_mixed, "all_ok": n_all_ok, "all_fail": n_all_fail}

    temps = (0.0, 0.70, 0.75, 0.82)[:group_size]
    seeds = (42, 3101, 3209, 3313)[:group_size]

    def _run_group(it):
        rollouts = []
        for g in range(group_size):
            if g == 2 and len(rollouts) == 2:
                r0, r1 = rollouts[0], rollouts[1]
                if r0["ok"] and r1["ok"]:
                    break
                if (not r0["ok"]) and (not r1["ok"]) and r0["finish_reason"] == "length" and r1["finish_reason"] == "length":
                    break
            res = mine2.query_raw(endpoint, model, it, temps[g], max_tokens, seeds[g], timeout, True)
            rollouts.append({
                "ok": bool(res["ok"]),
                "reasoning": res["reasoning"],
                "content": res["content"],
                "finish_reason": res.get("finish_reason", ""),
                "temp": temps[g],
            })
        return it, rollouts

    done = len(seen_ids)
    next_idx = 0
    with open(raw_out_path, "a", encoding="utf-8") as rf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            in_flight = {}
            while next_idx < len(todo) and len(in_flight) < concurrency:
                in_flight[ex.submit(_run_group, todo[next_idx])] = todo[next_idx]
                next_idx += 1
            while in_flight:
                done_futs, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done_futs:
                    in_flight.pop(fut)
                    it, rollouts = fut.result()
                    done += 1
                    wins = [r for r in rollouts if r["ok"]]
                    loses = [r for r in rollouts if not r["ok"]]
                    if wins and loses:
                        n_mixed += 1
                        tag = "grpo_mixed"
                    elif wins:
                        n_all_ok += 1
                        tag = "grpo_all_ok"
                    else:
                        n_all_fail += 1
                        tag = "grpo_all_fail"
                    rf.write(json.dumps({
                        "id": it["id"], "benchmark": it["benchmark"], "category": it.get("category", ""),
                        "tag": tag, "n_win": len(wins), "n_lose": len(loses),
                        "rollouts": rollouts if tag != "grpo_all_fail" else [],
                    }, ensure_ascii=False) + "\n")
                    if done % 4 == 0 or n_mixed >= target_mixed:
                        rf.flush()
                        print(
                            f"[R3 GRPO MINE] {done}/{len(prompts)} | mixed={n_mixed}/{target_mixed} "
                            f"all_ok={n_all_ok} all_fail={n_all_fail} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )
                    if n_mixed < target_mixed and next_idx < len(todo):
                        in_flight[ex.submit(_run_group, todo[next_idx])] = todo[next_idx]
                        next_idx += 1
    return {"mixed": n_mixed, "all_ok": n_all_ok, "all_fail": n_all_fail}


def _compute_pair_lcp(win_tk, lose_tk):
    p_len = win_tk["prompt_len"]
    wa = win_tk["tokens"][p_len:]
    la = lose_tk["tokens"][p_len:]
    lcp = 0
    lim = min(len(wa), len(la))
    while lcp < lim and wa[lcp] == la[lcp]:
        lcp += 1
    if lcp >= lim:
        return -1, -1, -1
    return p_len + lcp - 1, int(la[lcp]), int(wa[lcp])


def _expand_group(gid, g, is_val):
    wins, loses = g["wins"], g["loses"]
    nw, nl = len(wins), len(loses)
    mean_r = nw / float(nw + nl)
    std_r = max(0.25, math.sqrt(mean_r * (1.0 - mean_r)))
    adv_w = min(1.5, (1.0 - mean_r) / std_r) if nl > 0 else 1.0
    adv_l = max(-1.5, (0.0 - mean_r) / std_r) if nl > 0 else 0.0
    fork_pos, y_wrong, y_good = _compute_pair_lcp(wins[0], loses[0]) if (wins and loses) else (-1, -1, -1)

    recs = []
    for wi, tk in enumerate(wins):
        recs.append({
            "id": f"{gid}_w{wi}", "group_id": gid, "dataset": g["dataset"],
            "prompt_len": tk["prompt_len"], "seq_len": tk["seq_len"], "think_end_pos": tk["think_end_pos"],
            "is_grpo": True, "is_anchor": False, "reward": 1.0, "advantage": round(adv_w, 4),
            "fork_pos": fork_pos if wi == 0 else -1,
            "y_wrong_id": y_wrong if wi == 0 else -1,
            "y_good_id": y_good if wi == 0 else -1,
            "is_val": is_val, "tokens": tk["tokens"],
        })
    for li, tk in enumerate(loses):
        recs.append({
            "id": f"{gid}_l{li}", "group_id": gid, "dataset": g["dataset"],
            "prompt_len": tk["prompt_len"], "seq_len": tk["seq_len"], "think_end_pos": tk["think_end_pos"],
            "is_grpo": True, "is_anchor": False, "reward": 0.0, "advantage": round(adv_l, 4),
            "fork_pos": fork_pos if li == 0 else -1, "y_wrong_id": -1, "y_good_id": -1,
            "is_val": is_val, "tokens": tk["tokens"],
        })
    return recs


def _select_balanced_anchors(anchors, max_anchors, rng):
    by_ds = {}
    for a in anchors:
        by_ds.setdefault(a["dataset"], []).append(a)
    for lst in by_ds.values():
        rng.shuffle(lst)
    kept, idx = [], 0
    while len(kept) < min(max_anchors, len(anchors)):
        prog = False
        for dk in sorted(by_ds.keys()):
            if idx < len(by_ds[dk]) and len(kept) < max_anchors:
                kept.append(by_ds[dk][idx])
                prog = True
        if not prog:
            break
        idx += 1
    return kept


def pack_grpo_dataset(grpo_raw_path, r2_merged_path, items_by_id, tok, out_dir, max_seq_len=2688, max_anchors=140, seed=42):
    rng = random.Random(seed)
    groups, anchors = {}, []
    skipped_len = 0

    # 1. Load freshly mined On-Policy G=4 GRPO groups (highest priority!)
    for r in pool2.load_jsonl(grpo_raw_path):
        it = items_by_id.get(r["id"])
        if not it:
            continue
        if r["tag"] == "grpo_mixed":
            wins, loses = [], []
            for ro in r["rollouts"]:
                tk = mine2.build_exact_qwen4_tokens(tok, it, ro.get("reasoning", ""), ro.get("content", ""), max_seq_len)
                if tk is None:
                    skipped_len += 1
                    continue
                (wins if ro["ok"] else loses).append(tk)
            if wins and loses:
                groups[r["id"]] = {"dataset": r["benchmark"], "wins": wins[:2], "loses": loses[:2]}
        elif r["tag"] == "grpo_all_ok" and r.get("rollouts"):
            ro0 = r["rollouts"][0]
            tk = mine2.build_exact_qwen4_tokens(tok, it, ro0.get("reasoning", ""), ro0.get("content", ""), max_seq_len)
            if tk is not None:
                anchors.append({"id": r["id"], "dataset": r["benchmark"], "tk": tk})

    # 2. Merge R2 verified (good, wrong) counterfactual pairs (recovering long 1600..2688 traces!)
    for r in pool2.load_jsonl(r2_merged_path):
        it = items_by_id.get(r["id"])
        if not it:
            continue
        if r.get("tag") == "hard_flip" and r["id"] not in groups:
            w_tk = mine2.build_exact_qwen4_tokens(tok, it, r.get("reasoning", ""), r.get("content", ""), max_seq_len)
            wt = r.get("wrong_trace") or {}
            l_tk = mine2.build_exact_qwen4_tokens(tok, it, wt.get("reasoning", ""), wt.get("content", ""), max_seq_len) if wt else None
            if w_tk is not None:
                groups[r["id"]] = {"dataset": r["benchmark"], "wins": [w_tk], "loses": [l_tk] if l_tk is not None else []}
            else:
                skipped_len += 1
        elif r.get("tag") == "anchor_ok" and r["id"] not in groups:
            tk = mine2.build_exact_qwen4_tokens(tok, it, r.get("reasoning", ""), r.get("content", ""), max_seq_len)
            if tk is not None:
                anchors.append({"id": r["id"], "dataset": r["benchmark"], "tk": tk})

    kept_a = _select_balanced_anchors(anchors, max_anchors, rng)
    g_ids = list(groups.keys())
    rng.shuffle(g_ids)
    both_gids = [g for g in g_ids if groups[g]["wins"] and groups[g]["loses"]]
    win_only_gids = [g for g in g_ids if g not in set(both_gids)]
    val_gids = set(both_gids[: min(16, max(4, len(both_gids) // 7))])
    val_a_n = min(16, max(4, len(kept_a) // 8))

    val_recs, tr_recs = [], []
    for gid in both_gids + win_only_gids:
        (val_recs if gid in val_gids else tr_recs).extend(_expand_group(gid, groups[gid], gid in val_gids))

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
        "total_groups": len(groups),
        "mixed_win_lose_groups": len(both_gids),
        "val_groups": len(val_gids),
        "val_samples": len(val_recs),
        "train_samples": len(tr_recs),
        "win_samples": sum(1 for s in all_recs if s["is_grpo"] and s["reward"] > 0.5),
        "lose_samples": sum(1 for s in all_recs if s["is_grpo"] and s["reward"] < 0.5),
        "anchor_samples": sum(1 for s in all_recs if s["is_anchor"]),
        "long_gt1600_samples": sum(1 for s in all_recs if s["seq_len"] > 1600),
        "skipped_len": skipped_len,
        "total_tokens": tot_tok,
        "est_h20_gb": round(tot_tok * 4096 * 4 / (1024 ** 3), 2),
        "groups_by_ds": dict(Counter(groups[g]["dataset"] for g in groups)),
    }
    with open(os.path.join(out_dir, "grpo_pack_summary.json"), "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print("[R3 GRPO PACK DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:9001")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--model-dir", default="/opt/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--r2-pool", default="/root/orlm/eval_data/hard_train_pool_r2.jsonl")
    ap.add_argument("--r2-mined", default="/root/orlm/loop_ft_r2_data/r2_mined_raw.jsonl")
    ap.add_argument("--r2-merged", default="/root/orlm/loop_ft_r2_data/r2_merged_raw.jsonl")
    ap.add_argument("--eval-r2", default="/root/orlm/eval_data/eval_r2_100.jsonl")
    ap.add_argument("--eval-500", default="/root/orlm/eval_data/public_eval_500.jsonl")
    ap.add_argument("--out-pool", default="/root/orlm/eval_data/hard_train_pool_r3.jsonl")
    ap.add_argument("--out-dir", default="/root/orlm/loop_ft_r3_grpo_data")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2400)
    ap.add_argument("--max-seq-len", type=int, default=2688)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--target-mixed", type=int, default=70)
    ap.add_argument("--skip-expand", action="store_true")
    ap.add_argument("--pack-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_out = os.path.join(args.out_dir, "r3_grpo_raw.jsonl")
    if args.pack_only:
        full_pool = pool2.load_jsonl(args.out_pool)
    elif args.skip_expand:
        full_pool = pool2.load_jsonl(args.out_pool)
        r2_ids = {x["id"] for x in pool2.load_jsonl(args.r2_pool)}
        extra = [x for x in full_pool if x["id"] not in r2_ids]
        frontier = r3pool.select_grpo_frontier(full_pool, args.r2_mined, extra, r2_merged_path=args.r2_merged)
        mine_grpo_groups(
            args.endpoint, args.model, frontier, raw_out,
            args.group_size, args.max_tokens, args.concurrency, target_mixed=args.target_mixed,
        )
    else:
        full_pool, extra = r3pool.expand_pool_r3(args.r2_pool, args.eval_r2, args.eval_500, args.out_pool)
        frontier = r3pool.select_grpo_frontier(full_pool, args.r2_mined, extra, r2_merged_path=args.r2_merged)
        mine_grpo_groups(
            args.endpoint, args.model, frontier, raw_out,
            args.group_size, args.max_tokens, args.concurrency, target_mixed=args.target_mixed,
        )

    items_by_id = {it["id"]: it for it in full_pool}
    tok = mine2.load_hf_fast_tokenizer(args.model_dir)
    pack_grpo_dataset(raw_out, args.r2_merged, items_by_id, tok, args.out_dir, max_seq_len=args.max_seq_len)


if __name__ == "__main__":
    main()
