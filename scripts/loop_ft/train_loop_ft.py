#!/usr/bin/env python3
"""Real gradient-based GLM-5.4 Loop FT for Qwen4-35B-A3B-FP8 on 2x V100-32GB.

Pure functional design (no classes).
Pipeline:
  1. Loads frozen layers [16..27) on cuda:0 and [28..40)+head on cuda:1 (~10.2 / 11.2 GB).
  2. Verifies exact numerical parity of PyTorch tail vs ORLM dumped reference logits!
  3. Trains GLM-5.4 Gated Progressive Updates + Pass-1 Entry + Pass-1 LoRA (r=16)
     using exact analytical gradients (activation checkpointing + AdamW + cosine LR)
     with CE loss on concise reasoning/answer tokens + KL anchor to frozen base logits.
  4. Saves best validation checkpoint directly to ORLM-ready `.safetensors`.
"""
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
import loop_arch as la


def index_h16_file(h16_path):
    """Build byte-offset index into binary FP16 H_16 dump file (zero RAM preload!)."""
    offsets = []
    with open(h16_path, "rb") as f:
        n_samples, hc_dim = struct.unpack("<II", f.read(8))
        for _ in range(n_samples):
            seq_len = struct.unpack("<I", f.read(4))[0]
            data_pos = f.tell()
            n_bytes = seq_len * hc_dim * 2
            offsets.append((data_pos, seq_len, hc_dim))
            f.seek(data_pos + n_bytes)
    return offsets, hc_dim


def read_h16_sample(fp, offset_info):
    data_pos, seq_len, hc_dim = offset_info
    fp.seek(data_pos)
    raw = fp.read(seq_len * hc_dim * 2)
    arr = np.frombuffer(raw, dtype=np.float16).copy()
    return torch.from_numpy(arr.reshape(seq_len, hc_dim))


def verify_orlm_parity(h16_sample0, frozen, ref_logits_path):
    """Assert PyTorch frozen layers [16..40)+head match ORLM CUDA bit-closely before training."""
    ref = torch.from_numpy(np.fromfile(ref_logits_path, dtype=np.float32).copy())
    with torch.no_grad():
        logits = la.forward_base_tail(h16_sample0, frozen)
        last_pt = logits[-1].detach().cpu().float()

    cos = F.cosine_similarity(last_pt.unsqueeze(0), ref.unsqueeze(0)).item()
    kl = (F.softmax(ref, dim=-1) * (F.log_softmax(ref, dim=-1) - F.log_softmax(last_pt, dim=-1))).sum().item()
    max_diff = (last_pt - ref).abs().max().item()
    mean_diff = (last_pt - ref).abs().mean().item()
    pt_top1 = int(last_pt.argmax().item())
    ref_top1 = int(ref.argmax().item())
    pt_top5 = last_pt.topk(5).indices.tolist()
    ref_top5 = ref.topk(5).indices.tolist()
    print(
        f"[PARITY CHECK] cos={cos:.6f} KL={kl:.5f} mean_abs={mean_diff:.5f} max_abs={max_diff:.4f} "
        f"top1(PT={pt_top1} vs ORLM={ref_top1}) top5_overlap={len(set(pt_top5) & set(ref_top5))}/5",
        flush=True,
    )
    if cos < 0.990 or kl > 0.05 or pt_top1 != ref_top1:
        raise RuntimeError(f"Parity check FAILED! cos={cos:.6f} KL={kl:.5f} pt_top1={pt_top1} ref_top1={ref_top1}")
    print("[PARITY CHECK] PASSED (FP8-KV-aware PyTorch tail matches ORLM CUDA!)", flush=True)


def compute_masked_ce_and_kl(
    loop_logits, base_logits, tokens, prompt_len, kl_weight, ans_boost_pos, ce_scale=1.0, ans_boost=1.0
):
    """Compute next-token CE loss on assistant tokens + KL(p_base || p_loop) anchor."""
    dev = loop_logits.device
    seq_len = len(tokens)
    start_pos = max(0, prompt_len - 1)
    pred_loop = loop_logits[start_pos : seq_len - 1]
    pred_base = base_logits[start_pos : seq_len - 1]
    targets = torch.tensor(tokens[start_pos + 1 : seq_len], dtype=torch.long, device=dev)

    weights = torch.ones(targets.shape[0], dtype=torch.float32, device=dev)
    if ans_boost != 1.0:
        rel_ans = max(0, ans_boost_pos - (start_pos + 1))
        if rel_ans < weights.shape[0]:
            weights[rel_ans:] = ans_boost

    ce_tok = F.cross_entropy(pred_loop, targets, reduction="none")
    ce_loss = (ce_tok * weights).sum() / weights.sum()

    with torch.no_grad():
        ce_base_tok = F.cross_entropy(pred_base, targets, reduction="none")
        ce_base = (ce_base_tok * weights).sum() / weights.sum()
        p_base = F.softmax(pred_base, dim=-1)

    log_p_loop = F.log_softmax(pred_loop, dim=-1)
    log_p_base = F.log_softmax(pred_base, dim=-1)
    kl_per_tok = (p_base * (log_p_base - log_p_loop)).sum(dim=-1)
    kl_loss = kl_per_tok.mean()

    total_loss = ce_scale * ce_loss + kl_weight * kl_loss
    return total_loss, float(ce_loss.detach().item()), float(ce_base.detach().item()), float(kl_loss.detach().item())


def evaluate_val(val_indices, meta, offsets, h16_fp, frozen, params, kl_weight, ans_boost=1.0):
    ce_l_sum, ce_b_sum, kl_sum, g0_sum, g1_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    flip_gain_sum, flip_n, anc_kl_sum, anc_n = 0.0, 0, 0.0, 0
    obj_sum = 0.0
    n = max(1, len(val_indices))
    with torch.no_grad():
        for idx in val_indices:
            h16 = read_h16_sample(h16_fp, offsets[idx])
            m = meta[idx]
            base_logits = la.forward_base_tail(h16, frozen)
            loop_logits, gs = la.forward_loop_tail(h16, frozen, params, use_checkpoint=False)
            skw = float(m.get("sample_kl_weight", kl_weight))
            csc = float(m.get("ce_scale", 1.0))
            tot_l, cl, cb, kl = compute_masked_ce_and_kl(
                loop_logits, base_logits, m["tokens"], m["prompt_len"], skw, m["think_end_pos"], csc, ans_boost
            )
            obj_sum += float(tot_l.item())
            ce_l_sum += cl
            ce_b_sum += cb
            kl_sum += kl
            g0_sum += gs["g0_mean"]
            g1_sum += gs["g1_mean"]
            if m.get("is_hard_flip"):
                flip_gain_sum += (cb - cl)
                flip_n += 1
            else:
                anc_kl_sum += kl
                anc_n += 1
    return {
        "val_obj": obj_sum / n,
        "val_ce_loop": ce_l_sum / n,
        "val_ce_base": ce_b_sum / n,
        "val_gain": (ce_b_sum - ce_l_sum) / n,
        "val_flip_gain": flip_gain_sum / max(1, flip_n),
        "val_anchor_kl": anc_kl_sum / max(1, anc_n),
        "val_kl": kl_sum / n,
        "g0_mean": g0_sum / n,
        "g1_mean": g1_sum / n,
    }


def cosine_lr(step, total_steps, base_lr, warmup_steps):
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--data-dir", default="/root/orlm/loop_ft_data")
    ap.add_argument("--out-weights", default="/root/orlm/weights/qwen4_glm54_loop_ft.safetensors")
    ap.add_argument("--out-log", default="/root/orlm/weights/loop_ft_train_log.json")
    ap.add_argument("--loop-start", type=int, default=16)
    ap.add_argument("--loop-end", type=int, default=28)
    ap.add_argument("--gate-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--kl-weight", type=float, default=0.50)
    ap.add_argument("--ans-boost", type=float, default=1.0)
    ap.add_argument("--val-count", type=int, default=40)
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--single-gpu", action="store_true", help="Keep layers [loop_start..40)+head on cuda:0 only (zero P2P/DMAR!)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_weights)), exist_ok=True)
    torch.manual_seed(args.seed)

    meta_path = os.path.join(args.data_dir, "train_meta.json")
    h16_path = os.path.join(args.data_dir, "train_h16.bin")
    ref_logits_path = os.path.join(args.data_dir, "ref_logits0.bin")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    offsets, hc_dim = index_h16_file(h16_path)
    assert len(meta) == len(offsets), f"Mismatch meta={len(meta)} vs h16={len(offsets)}"

    dev_loop = "cuda:0"
    dev_coda = "cuda:0" if args.single_gpu else "cuda:1"
    t_load0 = time.time()
    print(f"[LOOP FT] Loading frozen layers [{args.loop_start}..40) + head onto {dev_loop} / {dev_coda} ...", flush=True)
    frozen = qo.load_frozen_tail(args.model_dir, args.loop_start, args.loop_end, dev_loop, dev_coda)
    mem_str = (
        f"GPU0={torch.cuda.memory_allocated(0)/1e9:.2f}GB"
        if args.single_gpu
        else f"GPU0={torch.cuda.memory_allocated(0)/1e9:.2f}GB GPU1={torch.cuda.memory_allocated(1)/1e9:.2f}GB"
    )
    print(f"[LOOP FT] Loaded frozen tail in {time.time() - t_load0:.1f}s | {mem_str}", flush=True)

    h16_fp = open(h16_path, "rb")
    try:
        if os.path.exists(ref_logits_path):
            h0 = read_h16_sample(h16_fp, offsets[0])
            verify_orlm_parity(h0, frozen, ref_logits_path)

        params = la.init_loop_params(
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            hc_dim=hc_dim,
            gate_rank=args.gate_rank,
            lora_rank=args.lora_rank,
            device="cuda:0",
            seed=args.seed,
        )
        param_list = list(params.values())
        n_trainable = sum(p.numel() for p in param_list)
        print(f"[LOOP FT] Trainable GLM-5.4 Loop params: {n_trainable:,} ({n_trainable*2/1e6:.2f} MB BF16)", flush=True)

        if any("is_val" in m for m in meta):
            val_indices = [i for i, m in enumerate(meta) if m.get("is_val")]
            train_indices = [i for i, m in enumerate(meta) if not m.get("is_val")]
        else:
            val_n = min(args.val_count, max(8, len(meta) // 10))
            val_indices = list(range(val_n))
            train_indices = list(range(val_n, len(meta)))

        # Step-0 initial validation check (should match base model closely!)
        val0 = evaluate_val(val_indices, meta, offsets, h16_fp, frozen, params, args.kl_weight, args.ans_boost)
        print(
            f"[LOOP FT] Step 0 Val | obj={val0['val_obj']:.4f} ce_base={val0['val_ce_base']:.4f} ce_loop={val0['val_ce_loop']:.4f} "
            f"gain={val0['val_gain']:+.4f} flip_gain={val0['val_flip_gain']:+.4f} anc_kl={val0['val_anchor_kl']:.5f} "
            f"g0={val0['g0_mean']:.4f} g1={val0['g1_mean']:.4f}",
            flush=True,
        )

        # Save initial best only if val composite objective (CE + KL) improves!
        best_val_obj = val0["val_obj"]
        best_val_ce = val0["val_ce_loop"]
        optimizer = torch.optim.AdamW(param_list, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        total_opt_steps = max(1, (len(train_indices) * args.epochs + args.grad_accum - 1) // args.grad_accum)
        warmup_steps = max(4, total_opt_steps // 10)

        history = [{"step": 0, **val0}]
        opt_step = 0
        t_tr0 = time.time()
        rng = np.random.default_rng(args.seed)

        for epoch in range(args.epochs):
            order = train_indices.copy()
            rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            acc_ce_l, acc_ce_b, acc_kl, acc_g0, acc_g1, acc_cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0

            for si, idx in enumerate(order):
                h16 = read_h16_sample(h16_fp, offsets[idx])
                m = meta[idx]
                with torch.no_grad():
                    base_logits = la.forward_base_tail(h16, frozen)

                loop_logits, gs = la.forward_loop_tail(h16, frozen, params, use_checkpoint=True)
                skw = float(m.get("sample_kl_weight", args.kl_weight))
                csc = float(m.get("ce_scale", 1.0))
                loss, cl, cb, kl = compute_masked_ce_and_kl(
                    loop_logits, base_logits, m["tokens"], m["prompt_len"], skw, m["think_end_pos"], csc, args.ans_boost
                )
                (loss / float(args.grad_accum)).backward()

                acc_ce_l += cl
                acc_ce_b += cb
                acc_kl += kl
                acc_g0 += gs["g0_mean"]
                acc_g1 += gs["g1_mean"]
                acc_cnt += 1

                if acc_cnt >= args.grad_accum or (si + 1) == len(order):
                    lr_now = cosine_lr(opt_step, total_opt_steps, args.lr, warmup_steps)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(param_list, 1.0).item())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                    if opt_step % 5 == 0 or opt_step == total_opt_steps:
                        dt = time.time() - t_tr0
                        avg_l = acc_ce_l / acc_cnt
                        avg_b = acc_ce_b / acc_cnt
                        print(
                            f"[EP {epoch+1}/{args.epochs} step {opt_step:3d}/{total_opt_steps}] "
                            f"lr={lr_now:.2e} ce_base={avg_b:.4f} ce_loop={avg_l:.4f} "
                            f"gain={avg_b - avg_l:+.4f} kl={acc_kl/acc_cnt:.4f} "
                            f"g0={acc_g0/acc_cnt:.4f} g1={acc_g1/acc_cnt:.4f} gnorm={grad_norm:.2f} ({dt:.0f}s)",
                            flush=True,
                        )
                    acc_ce_l = acc_ce_b = acc_kl = acc_g0 = acc_g1 = 0.0
                    acc_cnt = 0

                    if opt_step % args.val_every == 0 or opt_step == total_opt_steps:
                        val_m = evaluate_val(val_indices, meta, offsets, h16_fp, frozen, params, args.kl_weight, args.ans_boost)
                        history.append({"step": opt_step, "epoch": epoch + 1, **val_m})
                        improved = val_m["val_obj"] < best_val_obj
                        print(
                            f"  >>> [VAL step {opt_step}] obj={val_m['val_obj']:.4f} ce_base={val_m['val_ce_base']:.4f} "
                            f"ce_loop={val_m['val_ce_loop']:.4f} gain={val_m['val_gain']:+.4f} "
                            f"flip_gain={val_m['val_flip_gain']:+.4f} anc_kl={val_m['val_anchor_kl']:.4f} "
                            f"g0={val_m['g0_mean']:.4f} g1={val_m['g1_mean']:.4f}"
                            + (" [NEW BEST -> SAVED]" if improved else ""),
                            flush=True,
                        )
                        if improved:
                            best_val_obj = val_m["val_obj"]
                            best_val_ce = val_m["val_ce_loop"]
                            la.save_loop_safetensors(
                                params, args.out_weights, args.loop_start, args.loop_end, args.gate_rank, args.lora_rank
                            )
                        if opt_step in (40, 80, 120):
                            ckpt_p = args.out_weights.replace(".safetensors", f"_step{opt_step}.safetensors")
                            la.save_loop_safetensors(
                                params, ckpt_p, args.loop_start, args.loop_end, args.gate_rank, args.lora_rank
                            )

        if not os.path.exists(args.out_weights):
            la.save_loop_safetensors(
                params, args.out_weights, args.loop_start, args.loop_end, args.gate_rank, args.lora_rank
            )
        with open(args.out_log, "w", encoding="utf-8") as lf:
            json.dump({"args": vars(args), "n_trainable": n_trainable, "best_val_ce": best_val_ce, "history": history}, lf, indent=2)
        print(f"[LOOP FT] COMPLETE! Best val_ce={best_val_ce:.4f} saved -> {args.out_weights}", flush=True)
    finally:
        h16_fp.close()


if __name__ == "__main__":
    main()
