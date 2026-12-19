#!/usr/bin/env python3
"""Round-2 v2 Sparse Anchor-Preserved Global Context Loop FT (pure functional, zero classes).
Single-GPU V100, Dual Parity Gate, Anti-Hesitation LCP Counterfactual Forks + Anchor Keep Gate + K=1/2."""
import argparse
import json
import math
import os
import struct
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import qwen4_ops as qo
import global_loop_arch as gla
import global_loop_loss as gll


def index_h20_file(h20_path):
    offsets = []
    with open(h20_path, "rb") as f:
        n_samples, hc_dim = struct.unpack("<II", f.read(8))
        for _ in range(n_samples):
            seq_len = struct.unpack("<I", f.read(4))[0]
            data_pos = f.tell()
            offsets.append((data_pos, seq_len, hc_dim))
            f.seek(data_pos + seq_len * hc_dim * 2)
    return offsets, hc_dim


def read_h20_sample(fp, offset_info):
    data_pos, seq_len, hc_dim = offset_info
    fp.seek(data_pos)
    arr = np.frombuffer(fp.read(seq_len * hc_dim * 2), dtype=np.float16).copy()
    return torch.from_numpy(arr.reshape(seq_len, hc_dim))


def _check_one_parity(tag, pt_vec, ref_path, min_cos=0.994, max_kl=0.01):
    ref = torch.from_numpy(np.fromfile(ref_path, dtype=np.float32).copy())
    cos = F.cosine_similarity(pt_vec.unsqueeze(0), ref.unsqueeze(0)).item()
    kl = (F.softmax(ref, dim=-1) * (F.log_softmax(ref, dim=-1) - F.log_softmax(pt_vec, dim=-1))).sum().item()
    pt_top1, ref_top1 = int(pt_vec.argmax().item()), int(ref.argmax().item())
    top5_ov = len(set(pt_vec.topk(5).indices.tolist()) & set(ref.topk(5).indices.tolist()))
    print(f"[PARITY {tag}] cos={cos:.6f} KL={kl:.5f} top1(PT={pt_top1} vs ORLM={ref_top1}) top5={top5_ov}/5", flush=True)
    if cos < min_cos or kl > max_kl or pt_top1 != ref_top1:
        raise RuntimeError(f"Parity {tag} FAILED: cos={cos:.6f}, kl={kl:.5f}, top1 PT={pt_top1} vs ORLM={ref_top1}")
    return {"cos": round(cos, 6), "kl": round(kl, 6), "top1_match": True, "top5_overlap": top5_ov}


def verify_dual_parity(h20_sample0, frozen, ref_p1_path, ref_p2_path, parity_weights_path):
    with torch.no_grad():
        h_end, base_logits, caches = gla.forward_pass1_and_cache(h20_sample0, frozen)
        p1_res = _check_one_parity("Pass-1 Base", base_logits[-1].detach().cpu().float(), ref_p1_path)
        p2_res = None
        if ref_p2_path and os.path.exists(ref_p2_path) and parity_weights_path and os.path.exists(parity_weights_path):
            test_p = gla.load_global_loop_safetensors(parity_weights_path, device=frozen["dev_loop"])
            p2_logits, _ = gla.forward_global_review_sparse(
                h20_sample0, h_end, caches, [h20_sample0.shape[0] - 1], frozen, test_p, k_iters=1, use_checkpoint=False
            )
            p2_res = _check_one_parity("Pass-2 GlobalReview", p2_logits[-1].detach().cpu().float(), ref_p2_path)
            ref1 = torch.from_numpy(np.fromfile(ref_p1_path, dtype=np.float32).copy())
            ref2 = torch.from_numpy(np.fromfile(ref_p2_path, dtype=np.float32).copy())
            d_pt = p2_logits[-1].detach().cpu().float() - base_logits[-1].detach().cpu().float()
            d_orlm = ref2 - ref1
            d_cos = F.cosine_similarity(d_pt.unsqueeze(0), d_orlm.unsqueeze(0)).item()
            print(f"[PARITY Pass-2 DELTA (P2-P1)] cos={d_cos:.6f} norm(PT={d_pt.norm():.3f} vs ORLM={d_orlm.norm():.3f})", flush=True)
            p2_res["delta_cos"] = round(d_cos, 6)
    print("[DUAL PARITY GATE] PASSED!", flush=True)
    return {"pass1": p1_res, "pass2": p2_res}


def evaluate_val(val_indices, meta, offsets, h20_fp, frozen, params, filler_ids, args):
    torch.cuda.empty_cache()
    tot_cl = tot_cb = tot_kl = tot_gm_f = tot_gm_a = 0.0
    flip_ok = flip_tot = anc_ok = anc_tot = n_ok = n_f = n_a = 0
    with torch.no_grad():
        for idx in val_indices:
            h20 = read_h20_sample(h20_fp, offsets[idx])
            m = meta[idx]
            is_anc = not bool(m.get("is_hard_flip", False))
            h_end, base_logits, caches = gla.forward_pass1_and_cache(h20, frozen)
            trig_idx, ce_w, y_g, y_w = gll.select_sparse_review_indices(base_logits, m, filler_ids, max_trig=args.max_trig)
            if not trig_idx:
                del h_end, base_logits, caches
                continue
            idx_t = torch.tensor(trig_idx, device=base_logits.device, dtype=torch.long)
            base_sub = base_logits[idx_t].float().clone()
            del base_logits
            loop_logits, gs = gla.forward_global_review_sparse(
                h20, h_end, caches, trig_idx, frozen, params, k_iters=1, use_checkpoint=False
            )
            kl_w = args.kl_anchor if is_anc else args.kl_flip
            _, st = gll.compute_sparse_fork_loss(
                loop_logits, base_sub, ce_w, y_g, y_w, is_anc,
                kl_w, args.margin_weight, args.anchor_preserve_w, float(m.get("ce_scale", 1.0)),
            )
            tot_cl += st["ce_loop"]; tot_cb += st["ce_base"]; tot_kl += st["kl_loss"]
            if is_anc:
                tot_gm_a += gs["g_mean"]; n_a += 1
            else:
                tot_gm_f += gs["g_mean"]; n_f += 1
            flip_ok += st["flip_ok"]; flip_tot += st["flip_tot"]
            anc_ok += st["anc_ok"]; anc_tot += st["anc_tot"]; n_ok += 1
            del h_end, caches, base_sub, loop_logits
    d = max(1, n_ok)
    return {
        "val_ce_loop": round(tot_cl / d, 4), "val_ce_base": round(tot_cb / d, 4),
        "val_ce_gain": round((tot_cb - tot_cl) / d, 4), "val_kl": round(tot_kl / d, 5),
        "val_fork_flip": round(100.0 * flip_ok / max(1, flip_tot), 2),
        "val_fork_n": f"{flip_ok}/{flip_tot}",
        "val_anchor_keep": round(100.0 * anc_ok / max(1, anc_tot), 2),
        "val_anchor_n": f"{anc_ok}/{anc_tot}",
        "g_flip": round(tot_gm_f / max(1, n_f), 4),
        "g_anchor": round(tot_gm_a / max(1, n_a), 4),
    }


def cosine_lr(step, total_steps, base_lr, warmup_steps):
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--data-dir", default="/root/orlm/loop_ft_r2_data")
    ap.add_argument("--out-weights", default="/root/orlm/weights/qwen4_glm54_global_loop20_40_r2_v2.safetensors")
    ap.add_argument("--out-log", default="/root/orlm/weights/global_loop_r2_v2_train_log.json")
    ap.add_argument("--parity-weights", default="/root/orlm/weights/active_dummy_r2.safetensors")
    ap.add_argument("--review-start", type=int, default=20)
    ap.add_argument("--review-end", type=int, default=40)
    ap.add_argument("--gate-rank", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--gate-bias-init", type=float, default=-2.0)
    ap.add_argument("--gate-lr-mult", type=float, default=4.0)
    ap.add_argument("--max-trig", type=int, default=112)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--margin-weight", type=float, default=0.55)
    ap.add_argument("--kl-flip", type=float, default=0.65)
    ap.add_argument("--kl-anchor", type=float, default=2.20)
    ap.add_argument("--anchor-preserve-w", type=float, default=1.50)
    ap.add_argument("--k2-prob", type=float, default=0.25)
    ap.add_argument("--val-every", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_weights)), exist_ok=True)
    torch.manual_seed(args.seed)
    filler_ids = gll.load_filler_token_ids(args.model_dir)
    print(f"[GLOBAL LOOP FT v2] Loaded {len(filler_ids)} filler/hesitation token IDs", flush=True)
    meta = json.load(open(os.path.join(args.data_dir, "train_meta.json"), "r", encoding="utf-8"))
    h20_path = os.path.join(args.data_dir, "train_h20.bin")
    offsets, hc_dim = index_h20_file(h20_path)
    assert len(meta) == len(offsets), f"meta={len(meta)} vs h20={len(offsets)}"

    t0 = time.time()
    frozen = qo.load_frozen_tail(args.model_dir, args.review_start, args.review_end, "cuda:0", "cuda:0")
    print(f"[GLOBAL LOOP FT v2] Loaded frozen [{args.review_start}..{args.review_end}) in {time.time()-t0:.1f}s | GPU0={torch.cuda.memory_allocated(0)/1e9:.2f}GB", flush=True)

    h20_fp = open(h20_path, "rb")
    try:
        parity_res = verify_dual_parity(
            read_h20_sample(h20_fp, offsets[0]), frozen,
            os.path.join(args.data_dir, "ref_logits0.bin"),
            os.path.join(args.data_dir, "ref_logits0.bin.global"),
            args.parity_weights,
        )
        if args.parity_only:
            return

        params = gla.init_global_loop_params(
            args.review_start, args.review_end, hc_dim, 4, 2048,
            args.gate_rank, args.lora_rank, "cuda:0", args.seed, gate_bias_init=args.gate_bias_init,
        )
        gate_ps = [v for k, v in params.items() if k.startswith(("out_gate.", "fb_cond."))]
        lora_ps = [v for k, v in params.items() if not k.startswith(("out_gate.", "fb_cond."))]
        plist = gate_ps + lora_ps
        print(f"[GLOBAL LOOP FT v2] Params: total={sum(p.numel() for p in plist):,} (gate/cond={sum(p.numel() for p in gate_ps):,}, lora={sum(p.numel() for p in lora_ps):,})", flush=True)

        val_indices = [i for i, m in enumerate(meta) if m.get("is_val")]
        train_indices = [i for i, m in enumerate(meta) if not m.get("is_val")]
        val0 = evaluate_val(val_indices, meta, offsets, h20_fp, frozen, params, filler_ids, args)
        print(f"[STEP 0 VAL] {json.dumps(val0)}", flush=True)

        best_score = 1e9
        opt = torch.optim.AdamW(
            [{"params": gate_ps, "lr": args.lr * args.gate_lr_mult}, {"params": lora_ps, "lr": args.lr}],
            betas=(0.9, 0.95), weight_decay=0.03,
        )
        total_steps = max(1, (len(train_indices) * args.epochs + args.grad_accum - 1) // args.grad_accum)
        warmup_steps = max(4, total_steps // 10)
        history = [{"step": 0, **val0}]
        opt_step, t_tr0 = 0, time.time()
        rng = np.random.default_rng(args.seed)

        for ep in range(args.epochs):
            order = train_indices.copy()
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            a_cl = a_cb = a_ml = a_kl = 0.0
            a_fok = a_ftot = a_aok = a_atot = a_cnt = 0

            for si, idx in enumerate(order):
                h20 = read_h20_sample(h20_fp, offsets[idx])
                m = meta[idx]
                is_anc = not bool(m.get("is_hard_flip", False))
                h_end, base_logits, caches = gla.forward_pass1_and_cache(h20, frozen)
                trig_idx, ce_w, y_g, y_w = gll.select_sparse_review_indices(base_logits, m, filler_ids, max_trig=args.max_trig)
                if not trig_idx:
                    del h_end, base_logits, caches
                    continue
                idx_t = torch.tensor(trig_idx, device=base_logits.device, dtype=torch.long)
                base_sub = base_logits[idx_t].float().clone()
                del base_logits
                k_it = 2 if ((not is_anc) and (rng.random() < args.k2_prob)) else 1
                loop_logits, _ = gla.forward_global_review_sparse(
                    h20, h_end, caches, trig_idx, frozen, params, k_iters=k_it, use_checkpoint=True
                )
                kl_w = args.kl_anchor if is_anc else args.kl_flip
                loss, st = gll.compute_sparse_fork_loss(
                    loop_logits, base_sub, ce_w, y_g, y_w, is_anc,
                    kl_w, args.margin_weight, args.anchor_preserve_w, float(m.get("ce_scale", 1.0)),
                )
                (loss / float(args.grad_accum)).backward()
                del h_end, caches, base_sub, loop_logits, loss

                a_cl += st["ce_loop"]; a_cb += st["ce_base"]; a_ml += st["margin_loss"]; a_kl += st["kl_loss"]
                a_fok += st["flip_ok"]; a_ftot += st["flip_tot"]; a_aok += st["anc_ok"]; a_atot += st["anc_tot"]; a_cnt += 1

                if a_cnt >= args.grad_accum or (si + 1) == len(order):
                    lr_now = cosine_lr(opt_step, total_steps, args.lr, warmup_steps)
                    opt.param_groups[0]["lr"] = lr_now * args.gate_lr_mult
                    opt.param_groups[1]["lr"] = lr_now
                    gn = float(torch.nn.utils.clip_grad_norm_(plist, 1.0).item())
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    if opt_step % 4 == 0 or opt_step == total_steps:
                        fr = 100.0 * a_fok / max(1, a_ftot)
                        ak = 100.0 * a_aok / max(1, a_atot)
                        print(
                            f"[EP {ep+1}/{args.epochs} step {opt_step:3d}/{total_steps}] lr={lr_now:.2e} "
                            f"gain={(a_cb-a_cl)/a_cnt:+.3f} m={a_ml/a_cnt:.3f} kl={a_kl/a_cnt:.4f} "
                            f"flip={fr:.1f}%({a_fok}/{a_ftot}) keep={ak:.1f}%({a_aok}/{a_atot}) gn={gn:.2f} ({time.time()-t_tr0:.0f}s)",
                            flush=True,
                        )
                    a_cl = a_cb = a_ml = a_kl = 0.0
                    a_fok = a_ftot = a_aok = a_atot = a_cnt = 0

                    if opt_step % args.val_every == 0 or opt_step == total_steps:
                        vm = evaluate_val(val_indices, meta, offsets, h20_fp, frozen, params, filler_ids, args)
                        history.append({"step": opt_step, "epoch": ep + 1, **vm})
                        sc = vm["val_ce_loop"] - 0.004 * vm["val_fork_flip"]
                        imp = (vm["val_anchor_keep"] >= 97.5) and (vm["val_kl"] <= 0.08) and (sc < best_score)
                        print(f"  >>> [VAL step {opt_step}] {json.dumps(vm)}" + (" [NEW BEST]" if imp else ""), flush=True)
                        if imp:
                            best_score = sc
                            gla.save_global_loop_safetensors(
                                params, args.out_weights, args.review_start, args.review_end, args.gate_rank, args.lora_rank
                            )
                        if opt_step in (32, 48, 64, total_steps):
                            sp = args.out_weights.replace(".safetensors", f"_step{opt_step}.safetensors")
                            gla.save_global_loop_safetensors(
                                params, sp, args.review_start, args.review_end, args.gate_rank, args.lora_rank
                            )

        if not os.path.exists(args.out_weights):
            gla.save_global_loop_safetensors(
                params, args.out_weights, args.review_start, args.review_end, args.gate_rank, args.lora_rank
            )
        with open(args.out_log, "w", encoding="utf-8") as lf:
            json.dump({"args": vars(args), "parity": parity_res, "best_score": best_score, "history": history}, lf, indent=2)
        print(f"[GLOBAL LOOP FT v2] COMPLETE! Saved -> {args.out_weights}", flush=True)
    finally:
        h20_fp.close()


if __name__ == "__main__":
    main()
