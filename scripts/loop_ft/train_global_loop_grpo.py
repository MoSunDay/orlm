#!/usr/bin/env python3
"""Round-3 TODO 6.2: Single-GPU V100 Online Outcome-Reward Clipped GRPO Trainer (zero classes).

Trains Read-Only Global Context Review [20..40) on On-Policy G=4 Mixed-Outcome GRPO groups
(+A win / -A lose) + Anchor preservation, gated by ORLM<->PyTorch Dual Parity (Pass-1 + Pass-2).
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import qwen4_ops as qo
import global_loop_arch as gla
import train_global_loop as tgl
import grpo_global_loss as grpo_l


def evaluate_grpo_val(val_indices, meta, offsets, h20_fp, frozen, params, filler_ids, args):
    torch.cuda.empty_cache()
    tot_kl = win_logr_s = lose_logr_s = gm_w = gm_l = gm_a = 0.0
    n_ok = n_w = n_l = n_a = flip_ok = flip_tot = anc_ok = anc_tot = 0
    with torch.no_grad():
        for idx in val_indices:
            h20 = tgl.read_h20_sample(h20_fp, offsets[idx])
            m = meta[idx]
            is_anc = bool(m.get("is_anchor", False))
            adv = float(m.get("advantage", 0.0))
            h_end, base_logits, caches = gla.forward_pass1_and_cache(h20, frozen)
            trig_idx, pg_w, y_t, y_w = grpo_l.select_grpo_sparse_indices(base_logits, m, filler_ids, max_trig=args.max_trig)
            if not trig_idx:
                del h_end, base_logits, caches
                continue
            idx_t = torch.tensor(trig_idx, device=base_logits.device, dtype=torch.long)
            base_sub = base_logits[idx_t].float().clone()
            del base_logits
            loop_logits, gs = gla.forward_global_review_sparse(
                h20, h_end, caches, trig_idx, frozen, params, k_iters=1, use_checkpoint=False,
                prompt_len=int(m.get("prompt_len", 0)),
            )
            _, st = grpo_l.compute_grpo_sparse_loss(
                loop_logits, base_sub, pg_w, y_t, y_w, is_anc, adv,
                clip_eps=args.clip_eps, pg_scale=args.pg_scale, kl_grpo=args.kl_grpo,
                kl_anchor=args.kl_anchor, margin_w=args.margin_weight, anchor_pres_w=args.anchor_preserve_w,
            )
            tot_kl += st["kl_loss"]
            n_ok += 1
            if is_anc:
                gm_a += gs["g_mean"]; n_a += 1
            elif adv > 0.0 and st["pg_tok_n"] > 0:
                win_logr_s += st["mean_logr"]; gm_w += gs["g_mean"]; n_w += 1
            elif adv < 0.0 and st["pg_tok_n"] > 0:
                lose_logr_s += st["mean_logr"]; gm_l += gs["g_mean"]; n_l += 1
            flip_ok += st["flip_ok"]; flip_tot += st["flip_tot"]
            anc_ok += st["anc_ok"]; anc_tot += st["anc_tot"]
            del h_end, caches, base_sub, loop_logits
    w_lr = win_logr_s / max(1, n_w)
    l_lr = lose_logr_s / max(1, n_l)
    return {
        "val_win_logr": round(w_lr, 5),
        "val_lose_logr": round(l_lr, 5),
        "val_grpo_win_margin": round(w_lr - l_lr, 5),
        "val_kl": round(tot_kl / max(1, n_ok), 5),
        "val_fork_flip": round(100.0 * flip_ok / max(1, flip_tot), 2),
        "val_fork_n": f"{flip_ok}/{flip_tot}",
        "val_anchor_keep": round(100.0 * anc_ok / max(1, anc_tot), 2),
        "val_anchor_n": f"{anc_ok}/{anc_tot}",
        "g_win": round(gm_w / max(1, n_w), 4),
        "g_lose": round(gm_l / max(1, n_l), 4),
        "g_anchor": round(gm_a / max(1, n_a), 4),
    }


def _init_or_warmstart(args, hc_dim, frozen):
    if args.init_weights and os.path.exists(args.init_weights):
        params = gla.load_global_loop_safetensors(args.init_weights, device="cuda:0")
        for v in params.values():
            v.requires_grad_(True)
        print(f"[GRPO R3/R5] Warm-started from {args.init_weights}", flush=True)
    else:
        params = gla.init_global_loop_params(
            args.review_start, args.review_end, hc_dim, 4, 2048,
            args.gate_rank, args.lora_rank, "cuda:0", args.seed, gate_bias_init=args.gate_bias_init,
        )
    if args.prompt_bias_init > 0.0:
        attn_layers = [il for il in range(args.review_start, args.review_end) if not frozen["layers"][il]["is_recurrent"]]
        for il in attn_layers:
            k = f"layers.{il}.prompt_bias"
            if k not in params:
                params[k] = torch.full((16,), float(args.prompt_bias_init), device="cuda:0", dtype=torch.float32, requires_grad=True)
        print(f"[GRPO R5] Enabled Prompt-Bias on {len(attn_layers)} FullAttn layers {attn_layers} (init={args.prompt_bias_init})", flush=True)
    return params


def build_group_paired_batches(train_indices, meta, rng, target_batch=8):
    """Keep every GRPO group's (+A win, -A lose) traces together inside the SAME optimizer step!"""
    grpo_by_gid, anchors = {}, []
    for idx in train_indices:
        m = meta[idx]
        if m.get("is_anchor", False):
            anchors.append(idx)
        else:
            grpo_by_gid.setdefault(m["group_id"], []).append(idx)
    gids = list(grpo_by_gid.keys())
    rng.shuffle(gids)
    rng.shuffle(anchors)
    batches, cur, a_ptr = [], [], 0
    for gid in gids:
        g_list = grpo_by_gid[gid]
        if cur and len(cur) + len(g_list) > target_batch - 1:
            if a_ptr < len(anchors):
                cur.append(anchors[a_ptr]); a_ptr += 1
            batches.append(cur)
            cur = []
        cur.extend(g_list)
        if len(cur) >= target_batch - 2:
            for _ in range(2):
                if a_ptr < len(anchors) and len(cur) < target_batch:
                    cur.append(anchors[a_ptr]); a_ptr += 1
            batches.append(cur)
            cur = []
    while a_ptr < len(anchors):
        cur.append(anchors[a_ptr]); a_ptr += 1
        if len(cur) >= target_batch:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--data-dir", default="/root/orlm/loop_ft_r3_grpo_data")
    ap.add_argument("--out-weights", default="/root/orlm/weights/qwen4_glm54_global_loop20_40_r3_grpo.safetensors")
    ap.add_argument("--out-log", default="/root/orlm/weights/global_loop_r3_grpo_train_log.json")
    ap.add_argument("--parity-weights", default="/root/orlm/weights/active_dummy_r2.safetensors")
    ap.add_argument("--init-weights", default="")
    ap.add_argument("--review-start", type=int, default=20)
    ap.add_argument("--review-end", type=int, default=40)
    ap.add_argument("--gate-rank", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--gate-bias-init", type=float, default=-1.6)
    ap.add_argument("--prompt-bias-init", type=float, default=0.0)
    ap.add_argument("--gate-lr-mult", type=float, default=4.0)
    ap.add_argument("--max-trig", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--clip-eps", type=float, default=0.25)
    ap.add_argument("--pg-scale", type=float, default=2.5)
    ap.add_argument("--kl-grpo", type=float, default=0.15)
    ap.add_argument("--kl-anchor", type=float, default=1.20)
    ap.add_argument("--margin-weight", type=float, default=0.85)
    ap.add_argument("--anchor-preserve-w", type=float, default=0.80)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_weights)), exist_ok=True)
    torch.manual_seed(args.seed)
    filler_ids = grpo_l.load_filler_ids(args.model_dir)
    print(f"[GRPO R3] Loaded {len(filler_ids)} filler/hesitation token IDs", flush=True)

    meta = json.load(open(os.path.join(args.data_dir, "train_meta.json"), "r", encoding="utf-8"))
    h20_path = os.path.join(args.data_dir, "train_h20.bin")
    offsets, hc_dim = tgl.index_h20_file(h20_path)
    assert len(meta) == len(offsets), f"meta={len(meta)} vs h20={len(offsets)}"

    t0 = time.time()
    frozen = qo.load_frozen_tail(args.model_dir, args.review_start, args.review_end, "cuda:0", "cuda:0")
    print(f"[GRPO R3] Loaded frozen [{args.review_start}..{args.review_end}) in {time.time()-t0:.1f}s | GPU0={torch.cuda.memory_allocated(0)/1e9:.2f}GB", flush=True)

    h20_fp = open(h20_path, "rb")
    try:
        parity_res = tgl.verify_dual_parity(
            tgl.read_h20_sample(h20_fp, offsets[0]), frozen,
            os.path.join(args.data_dir, "ref_logits0.bin"),
            os.path.join(args.data_dir, "ref_logits0.bin.global"),
            args.parity_weights,
        )
        if args.parity_only:
            return

        params = _init_or_warmstart(args, hc_dim, frozen)
        gate_ps = [v for k, v in params.items() if k.startswith(("out_gate.", "fb_cond.")) or k.endswith(".prompt_bias")]
        lora_ps = [v for k, v in params.items() if not (k.startswith(("out_gate.", "fb_cond.")) or k.endswith(".prompt_bias"))]
        plist = gate_ps + lora_ps
        print(f"[GRPO R3] Params: total={sum(p.numel() for p in plist):,} (gate/cond={sum(p.numel() for p in gate_ps):,}, lora={sum(p.numel() for p in lora_ps):,})", flush=True)

        val_indices = [i for i, m in enumerate(meta) if m.get("is_val")]
        train_indices = [i for i, m in enumerate(meta) if not m.get("is_val")]
        val0 = evaluate_grpo_val(val_indices, meta, offsets, h20_fp, frozen, params, filler_ids, args)
        print(f"[STEP 0 VAL] {json.dumps(val0)}", flush=True)

        best_margin = -1e9
        best_step = 0
        opt = torch.optim.AdamW(
            [{"params": gate_ps, "lr": args.lr * args.gate_lr_mult}, {"params": lora_ps, "lr": args.lr}],
            betas=(0.9, 0.95), weight_decay=0.03,
        )
        rng = np.random.default_rng(args.seed)
        ep_batches = [build_group_paired_batches(train_indices, meta, rng, target_batch=args.grad_accum) for _ in range(args.epochs)]
        total_steps = max(1, sum(len(b) for b in ep_batches))
        warmup_steps = max(4, total_steps // 10)
        history = [{"step": 0, **val0}]
        opt_step, t_tr0 = 0, time.time()

        for ep in range(args.epochs):
            for batch in ep_batches[ep]:
                opt.zero_grad(set_to_none=True)
                a_pg = a_ml = a_kl = a_wlr = a_llr = 0.0
                a_nw = a_nl = a_fok = a_ftot = a_aok = a_atot = a_cnt = 0
                bsz = max(1, len(batch))
                for idx in batch:
                    h20 = tgl.read_h20_sample(h20_fp, offsets[idx])
                    m = meta[idx]
                    is_anc = bool(m.get("is_anchor", False))
                    adv = float(m.get("advantage", 0.0))
                    h_end, base_logits, caches = gla.forward_pass1_and_cache(h20, frozen)
                    trig_idx, pg_w, y_t, y_w = grpo_l.select_grpo_sparse_indices(base_logits, m, filler_ids, max_trig=args.max_trig)
                    if not trig_idx:
                        del h_end, base_logits, caches
                        continue
                    idx_t = torch.tensor(trig_idx, device=base_logits.device, dtype=torch.long)
                    base_sub = base_logits[idx_t].float().clone()
                    del base_logits
                    loop_logits, _ = gla.forward_global_review_sparse(
                        h20, h_end, caches, trig_idx, frozen, params, k_iters=1, use_checkpoint=True,
                        prompt_len=int(m.get("prompt_len", 0)),
                    )
                    loss, st = grpo_l.compute_grpo_sparse_loss(
                        loop_logits, base_sub, pg_w, y_t, y_w, is_anc, adv,
                        clip_eps=args.clip_eps, pg_scale=args.pg_scale, kl_grpo=args.kl_grpo,
                        kl_anchor=args.kl_anchor, margin_w=args.margin_weight, anchor_pres_w=args.anchor_preserve_w,
                    )
                    (loss / float(bsz)).backward()
                    del h_end, caches, base_sub, loop_logits, loss

                    a_pg += st["pg_loss"]; a_ml += st["margin_loss"]; a_kl += st["kl_loss"]
                    if not is_anc and adv > 0.0 and st["pg_tok_n"] > 0:
                        a_wlr += st["mean_logr"]; a_nw += 1
                    elif not is_anc and adv < 0.0 and st["pg_tok_n"] > 0:
                        a_llr += st["mean_logr"]; a_nl += 1
                    a_fok += st["flip_ok"]; a_ftot += st["flip_tot"]
                    a_aok += st["anc_ok"]; a_atot += st["anc_tot"]; a_cnt += 1

                if a_cnt == 0:
                    continue
                lr_now = tgl.cosine_lr(opt_step, total_steps, args.lr, warmup_steps)
                opt.param_groups[0]["lr"] = lr_now * args.gate_lr_mult
                opt.param_groups[1]["lr"] = lr_now
                gn = float(torch.nn.utils.clip_grad_norm_(plist, 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 5 == 0 or opt_step == total_steps:
                    wm = (a_wlr / max(1, a_nw)) - (a_llr / max(1, a_nl))
                    fr = 100.0 * a_fok / max(1, a_ftot)
                    ak = 100.0 * a_aok / max(1, a_atot)
                    print(
                        f"[EP {ep+1}/{args.epochs} step {opt_step:3d}/{total_steps}] lr={lr_now:.2e} "
                        f"pg={a_pg/a_cnt:+.3f} w_mrg={wm:+.4f} kl={a_kl/a_cnt:.4f} "
                        f"flip={fr:.1f}%({a_fok}/{a_ftot}) keep={ak:.1f}%({a_aok}/{a_atot}) gn={gn:.2f} ({time.time()-t_tr0:.0f}s)",
                        flush=True,
                    )

                if opt_step % args.val_every == 0 or opt_step == total_steps:
                    vm = evaluate_grpo_val(val_indices, meta, offsets, h20_fp, frozen, params, filler_ids, args)
                    history.append({"step": opt_step, "epoch": ep + 1, **vm})
                    sc = vm["val_grpo_win_margin"] + 0.0005 * vm["val_fork_flip"]
                    imp = (vm["val_kl"] <= 0.035) and (vm["val_anchor_keep"] >= 93.0) and (sc > best_margin)
                    print(f"  >>> [VAL step {opt_step}] {json.dumps(vm)}" + (" [NEW BEST]" if imp else ""), flush=True)
                    if imp:
                        best_margin = sc
                        best_step = opt_step
                        gla.save_global_loop_safetensors(
                            params, args.out_weights, args.review_start, args.review_end, args.gate_rank, args.lora_rank
                        )
                    if opt_step in (20, 30, 40, 50, total_steps):
                        sp = args.out_weights.replace(".safetensors", f"_step{opt_step}.safetensors")
                        gla.save_global_loop_safetensors(
                            params, sp, args.review_start, args.review_end, args.gate_rank, args.lora_rank
                        )

        if not os.path.exists(args.out_weights):
            gla.save_global_loop_safetensors(
                params, args.out_weights, args.review_start, args.review_end, args.gate_rank, args.lora_rank
            )
        with open(args.out_log, "w", encoding="utf-8") as lf:
            json.dump({"args": vars(args), "parity": parity_res, "best_step": best_step, "best_margin": best_margin, "history": history}, lf, indent=2)
        print(f"[GRPO R3] COMPLETE! best_step={best_step} best_margin={best_margin:.5f} | Saved -> {args.out_weights}", flush=True)
    finally:
        h20_fp.close()


if __name__ == "__main__":
    main()
