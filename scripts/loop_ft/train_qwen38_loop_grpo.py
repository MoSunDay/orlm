#!/usr/bin/env python3
"""Round-4 TODO 7.4: Single-GPU V100 GRPO Trainer for Qwen3.8-27B-FP8 [48..64) Global Context Review.

Pure functional (0 classes, <= 400 lines).
Reuses exact Post-Fork Group-Paired Clipped GRPO loss + ORLM<->PyTorch Dual Parity Gate (Pass-1 + Pass-2).
"""
import argparse
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import global_loop_arch as gla
import qwen38_dense_arch as q38
import train_global_loop as tgl
import train_global_loop_grpo as tgrpo
import grpo_global_loss as grpo_l


def evaluate_grpo_val_q38(val_indices, meta, offsets, h_fp, frozen, params, filler_ids, args):
    torch.cuda.empty_cache()
    tot_kl = win_lr_s = lose_lr_s = gm_w = gm_l = gm_a = 0.0
    n_ok = n_w = n_l = n_a = flip_ok = flip_tot = anc_ok = anc_tot = 0
    with torch.no_grad():
        for idx in val_indices:
            h48 = tgl.read_h20_sample(h_fp, offsets[idx])
            m = meta[idx]
            is_anc = bool(m.get("is_anchor", False))
            adv = float(m.get("advantage", 0.0))
            h_end, base_logits, caches = q38.forward_pass1_and_cache_q38(h48, frozen)
            trig_idx, pg_w, y_t, y_w = grpo_l.select_grpo_sparse_indices(base_logits, m, filler_ids, max_trig=args.max_trig)
            if not trig_idx:
                del h_end, base_logits, caches
                continue
            idx_t = torch.tensor(trig_idx, device=base_logits.device, dtype=torch.long)
            base_sub = base_logits[idx_t].float().clone()
            del base_logits
            loop_logits, gs = q38.forward_global_review_sparse_q38(
                h48, h_end, caches, trig_idx, frozen, params, k_iters=1, use_checkpoint=False, prompt_len=int(m.get("prompt_len", 0))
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
                win_lr_s += st["mean_logr"]; gm_w += gs["g_mean"]; n_w += 1
            elif adv < 0.0 and st["pg_tok_n"] > 0:
                lose_lr_s += st["mean_logr"]; gm_l += gs["g_mean"]; n_l += 1
            flip_ok += st["flip_ok"]; flip_tot += st["flip_tot"]
            anc_ok += st["anc_ok"]; anc_tot += st["anc_tot"]
            del h_end, caches, base_sub, loop_logits
    w_lr = win_lr_s / max(1, n_w)
    l_lr = lose_lr_s / max(1, n_l)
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


def check_dual_parity_q38(h0, frozen, data_dir, parity_weights_path):
    ref_p1_path = os.path.join(data_dir, "ref_logits0.bin")
    ref_p2_path = os.path.join(data_dir, "ref_logits0.bin.global")
    with torch.no_grad():
        h_end, base_logits, caches = q38.forward_pass1_and_cache_q38(h0, frozen)
        pt_p1 = base_logits[-1].float().cpu()
        ref_p1 = torch.from_numpy(np.fromfile(ref_p1_path, dtype=np.float32).copy())
        cos1 = float(torch.nn.functional.cosine_similarity(pt_p1.unsqueeze(0), ref_p1.unsqueeze(0)).item())
        p1_ref = torch.softmax(ref_p1, dim=-1)
        kl1 = float((p1_ref * (torch.log(p1_ref.clamp_min(1e-12)) - torch.log_softmax(pt_p1, dim=-1))).sum().item())
        top1_eq1 = int(pt_p1.argmax().item() == ref_p1.argmax().item())
        print(f"[PARITY Pass-1] cos={cos1:.6f} KL={kl1:.6f} top1_match={top1_eq1}", flush=True)
        assert cos1 >= 0.999 and kl1 < 1e-3, f"Pass-1 parity FAILED: cos={cos1}, kl={kl1}"

        res = {"pass1_cos": round(cos1, 6), "pass1_kl": round(kl1, 6), "pass1_top1": top1_eq1}
        if parity_weights_path and os.path.exists(parity_weights_path) and os.path.exists(ref_p2_path):
            pp = gla.load_global_loop_safetensors(parity_weights_path, device=frozen["dev_loop"])
            p_len0 = max(1, h0.shape[0] // 2)
            loop_l, _ = q38.forward_global_review_sparse_q38(
                h0, h_end, caches, [h0.shape[0] - 1], frozen, pp, k_iters=1, use_checkpoint=False, prompt_len=p_len0
            )
            pt_p2 = loop_l[-1].float().cpu()
            ref_p2 = torch.from_numpy(np.fromfile(ref_p2_path, dtype=np.float32).copy())
            cos2 = float(torch.nn.functional.cosine_similarity(pt_p2.unsqueeze(0), ref_p2.unsqueeze(0)).item())
            p2_ref = torch.softmax(ref_p2, dim=-1)
            kl2 = float((p2_ref * (torch.log(p2_ref.clamp_min(1e-12)) - torch.log_softmax(pt_p2, dim=-1))).sum().item())
            d_pt, d_ref = pt_p2 - pt_p1, ref_p2 - ref_p1
            d_cos = float(torch.nn.functional.cosine_similarity(d_pt.unsqueeze(0), d_ref.unsqueeze(0)).item())
            print(f"[PARITY Pass-2] cos={cos2:.6f} KL={kl2:.6f} delta_cos={d_cos:.6f}", flush=True)
            assert cos2 >= 0.999 and kl2 < 1e-3 and d_cos >= 0.99, f"Pass-2 parity FAILED: cos2={cos2} d_cos={d_cos}"
            res.update({"pass2_cos": round(cos2, 6), "pass2_kl": round(kl2, 6), "delta_cos": round(d_cos, 6)})
        del h_end, base_logits, caches
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/models/Qwen3.8-27B-FP8")
    ap.add_argument("--data-dir", default="/root/orlm/loop_ft_qwen38_r5_data")
    ap.add_argument("--out-weights", default="/root/orlm/weights/qwen38_27b_global_loop32_64_r5_grpo.safetensors")
    ap.add_argument("--out-log", default="/root/orlm/weights/qwen38_r5_grpo_train_log.json")
    ap.add_argument("--parity-weights", default="/root/orlm/weights/qwen38_active_dummy_r5.safetensors")
    ap.add_argument("--review-start", type=int, default=32)
    ap.add_argument("--review-end", type=int, default=64)
    ap.add_argument("--gate-rank", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--gate-bias-init", type=float, default=-1.50)
    ap.add_argument("--prompt-bias-init", type=float, default=0.25)
    ap.add_argument("--gate-lr-mult", type=float, default=4.0)
    ap.add_argument("--max-trig", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--clip-eps", type=float, default=0.30)
    ap.add_argument("--pg-scale", type=float, default=3.5)
    ap.add_argument("--kl-grpo", type=float, default=0.06)
    ap.add_argument("--kl-anchor", type=float, default=1.60)
    ap.add_argument("--margin-weight", type=float, default=2.50)
    ap.add_argument("--anchor-preserve-w", type=float, default=1.20)
    ap.add_argument("--val-every", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--make-parity-dummy", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg_tc = json.load(open(os.path.join(args.model_dir, "config.json"), "r", encoding="utf-8"))
    layer_types = cfg_tc.get("text_config", cfg_tc)["layer_types"]
    attn_layers = [il for il in range(args.review_start, args.review_end) if layer_types[il] != "linear_attention"]

    if args.make_parity_dummy:
        p = gla.init_global_loop_params(
            args.review_start, args.review_end, 5120, 1, 5120, args.gate_rank, args.lora_rank, "cpu", args.seed, -0.5
        )
        with torch.no_grad():
            p["fb_cond.up.weight"].normal_(0.0, 0.02)
            p["out_gate.up.weight"].normal_(0.0, 0.02)
            for il in range(args.review_start, args.review_end):
                p[f"layers.{il}.attn_lora_b"].normal_(0.0, 0.02)
                p[f"layers.{il}.mlp_lora_b"].normal_(0.0, 0.02)
            for il in attn_layers:
                p[f"layers.{il}.prompt_bias"] = torch.linspace(0.8, 2.0, 24, dtype=torch.float32)
        os.makedirs(os.path.dirname(args.parity_weights), exist_ok=True)
        gla.save_global_loop_safetensors(p, args.parity_weights, args.review_start, args.review_end, args.gate_rank, args.lora_rank)
        print(f"Wrote active parity dummy ({len(attn_layers)} prompt_bias layers) ->", args.parity_weights, flush=True)
        return

    meta = json.load(open(os.path.join(args.data_dir, "train_meta.json"), "r", encoding="utf-8"))
    h_path = os.path.join(args.data_dir, f"train_h{args.review_start}.bin")
    offsets, hc_dim = tgl.index_h20_file(h_path)
    assert len(offsets) == len(meta) and hc_dim == 5120, f"Mismatch: n={len(offsets)}/{len(meta)}, d={hc_dim}"

    frozen = q38.load_frozen_qwen38_tail(args.model_dir, args.review_start, args.review_end, device="cuda:0")
    h_fp = open(h_path, "rb")
    parity_info = check_dual_parity_q38(tgl.read_h20_sample(h_fp, offsets[0]), frozen, args.data_dir, args.parity_weights)
    if args.parity_only:
        h_fp.close()
        return

    params = gla.init_global_loop_params(
        args.review_start, args.review_end, 5120, 1, 5120, args.gate_rank, args.lora_rank,
        "cuda:0", args.seed, gate_bias_init=args.gate_bias_init,
    )
    with torch.no_grad():
        params["out_gate.up.weight"].normal_(0.0, 2e-3)
    for il in attn_layers:
        params[f"layers.{il}.prompt_bias"] = torch.nn.Parameter(
            torch.full((24,), float(args.prompt_bias_init), device="cuda:0", dtype=torch.float32)
        )
    gate_ps = [v for k, v in params.items() if k.startswith(("fb_cond.", "out_gate.")) or k.endswith(".prompt_bias")]
    lora_ps = [v for k, v in params.items() if not (k.startswith(("fb_cond.", "out_gate.")) or k.endswith(".prompt_bias"))]
    opt = torch.optim.AdamW(
        [{"params": gate_ps, "lr": args.lr * args.gate_lr_mult}, {"params": lora_ps, "lr": args.lr}],
        weight_decay=0.01, betas=(0.9, 0.95),
    )

    val_idx = [i for i, m in enumerate(meta) if m.get("is_val")]
    tr_idx = [i for i, m in enumerate(meta) if not m.get("is_val")]
    filler_ids = grpo_l.load_filler_ids(args.model_dir)
    rng = random.Random(args.seed)

    base_val = evaluate_grpo_val_q38(val_idx, meta, offsets, h_fp, frozen, params, filler_ids, args)
    print("[GRPO Q38 Step 0 Val]", json.dumps(base_val), flush=True)

    history = [{"step": 0, **base_val}]
    best_score = -1e9
    best_step = 0
    best_snap = {k: v.detach().cpu().clone() for k, v in params.items()}

    all_batches = []
    for _ in range(args.epochs):
        all_batches.extend(tgrpo.build_group_paired_batches(tr_idx, meta, rng, target_batch=args.grad_accum))
    total_steps = max(1, len(all_batches))
    print(f"[GRPO Q38] train={len(tr_idx)} val={len(val_idx)} epochs={args.epochs} total_steps={total_steps}", flush=True)

    t0 = time.time()
    for step, batch in enumerate(all_batches, 1):
        frac = (step - 1) / float(max(1, total_steps - 1))
        lr_mult = min(1.0, step / 4.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.param_groups[0]["lr"] = args.lr * args.gate_lr_mult * lr_mult
        opt.param_groups[1]["lr"] = args.lr * lr_mult
        opt.zero_grad(set_to_none=True)

        valid_n = 0
        acc_loss = acc_pg = acc_kl = 0.0
        for idx in batch:
            h48 = tgl.read_h20_sample(h_fp, offsets[idx])
            m = meta[idx]
            is_anc = bool(m.get("is_anchor", False))
            adv = float(m.get("advantage", 0.0))
            with torch.no_grad():
                h_end, base_logits, caches = q38.forward_pass1_and_cache_q38(h48, frozen)
                trig_idx, pg_w, y_t, y_w = grpo_l.select_grpo_sparse_indices(base_logits, m, filler_ids, max_trig=args.max_trig)
                if not trig_idx:
                    del h_end, base_logits, caches
                    continue
                idx_t = torch.tensor(trig_idx, device=base_logits.device, dtype=torch.long)
                base_sub = base_logits[idx_t].float().clone()
                del base_logits
            loop_logits, _ = q38.forward_global_review_sparse_q38(
                h48, h_end, caches, trig_idx, frozen, params, k_iters=1, use_checkpoint=True, prompt_len=int(m.get("prompt_len", 0))
            )
            loss, st = grpo_l.compute_grpo_sparse_loss(
                loop_logits, base_sub, pg_w, y_t, y_w, is_anc, adv,
                clip_eps=args.clip_eps, pg_scale=args.pg_scale, kl_grpo=args.kl_grpo,
                kl_anchor=args.kl_anchor, margin_w=args.margin_weight, anchor_pres_w=args.anchor_preserve_w,
            )
            (loss / float(len(batch))).backward()
            valid_n += 1
            acc_loss += float(loss.detach().item()); acc_pg += st["pg_loss"]; acc_kl += st["kl_loss"]
            del h_end, caches, base_sub, loop_logits, loss

        if valid_n > 0:
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
            opt.step()
            if step % 2 == 0 and step % args.val_every != 0 and step != total_steps:
                print(
                    f"[GRPO Q38 Train {step}/{total_steps}] loss={acc_loss/valid_n:.4f} pg={acc_pg/valid_n:.4f} "
                    f"kl={acc_kl/valid_n:.5f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

        if step % args.val_every == 0 or step == total_steps:
            vm = evaluate_grpo_val_q38(val_idx, meta, offsets, h_fp, frozen, params, filler_ids, args)
            # Composite score favoring fork_flip + positive GRPO win margin inside safe KL sweet spot [0.008..0.040]
            kl_pen = max(0.0, vm["val_kl"] - 0.040) * 80.0 + max(0.0, 90.0 - vm["val_anchor_keep"]) * 1.5
            score = vm["val_fork_flip"] * 1.5 + vm["val_grpo_win_margin"] * 600.0 - kl_pen
            pb_mean = sum(float(params[f"layers.{il}.prompt_bias"].detach().mean().item()) for il in attn_layers) / max(1, len(attn_layers))
            vm["pbias_mean"] = round(pb_mean, 4)
            if score > best_score and vm["val_anchor_keep"] >= 84.0 and vm["val_kl"] <= 0.055:
                best_score = score
                best_step = step
                best_snap = {k: v.detach().cpu().clone() for k, v in params.items()}
                os.makedirs(os.path.dirname(args.out_weights), exist_ok=True)
                gla.save_global_loop_safetensors(
                    best_snap, args.out_weights, args.review_start, args.review_end, args.gate_rank, args.lora_rank
                )
            row = {
                "step": step,
                "train_loss": round(acc_loss / max(1, valid_n), 4),
                "train_pg": round(acc_pg / max(1, valid_n), 4),
                "train_kl": round(acc_kl / max(1, valid_n), 5),
                "elapsed_s": round(time.time() - t0, 1),
                **vm,
            }
            history.append(row)
            print(f"[GRPO Q38 Step {step}/{total_steps}] {json.dumps(row)}", flush=True)

    h_fp.close()
    os.makedirs(os.path.dirname(args.out_weights), exist_ok=True)
    for k, v in best_snap.items():
        assert torch.isfinite(v).all(), f"Non-finite parameter in {k}"
    gla.save_global_loop_safetensors(
        best_snap, args.out_weights, args.review_start, args.review_end, args.gate_rank, args.lora_rank
    )
    out_summary = {
        "best_step": best_step,
        "best_score": round(best_score, 4),
        "parity": parity_info,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated("cuda:0") / (1024 ** 3), 2),
        "total_params": sum(v.numel() for v in best_snap.values()),
        "history": history,
    }
    with open(args.out_log, "w", encoding="utf-8") as lf:
        json.dump(out_summary, lf, indent=2)
    print(f"[GRPO Q38 DONE] best_step={best_step} peak_vram={out_summary['peak_vram_gb']}GB -> {args.out_weights}", flush=True)


if __name__ == "__main__":
    main()
