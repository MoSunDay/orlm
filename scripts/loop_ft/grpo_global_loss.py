"""Round-3 TODO 6.2: Pure-functional Sparse Outcome-Reward Clipped GRPO Loss (zero classes).

Applies PPO/GRPO clipped policy gradient exclusively on sparse ambiguous / LCP-fork decision tokens:
  - Positive advantage (+A) win traces: reinforce non-filler semantic decision & answer/tool tokens;
  - Negative advantage (-A) lose traces: suppress exact LCP divergence & ambiguous error tokens;
  - Anchor traces (A=0): strong exact Reference KL + Anchor Argmax Preservation Hinge.
"""
import numpy as np
import torch
import torch.nn.functional as F

import global_loop_loss as gll


@torch.no_grad()
def select_grpo_sparse_indices(base_logits, m, filler_ids, max_trig=96):
    """Select sparse decision/fork tokens matching ORLM runtime trigger distribution."""
    tokens = m["tokens"]
    seq_len = len(tokens)
    p_start = max(0, int(m["prompt_len"]) - 1)
    end_pos = seq_len - 1
    if p_start >= end_pos:
        return [], [], [], []

    asst_logits = base_logits[p_start:end_pos]
    n_asst = asst_logits.shape[0]
    margins_l, preds_l, ents_l = [], [], []
    for s0 in range(0, n_asst, 256):
        blk = asst_logits[s0 : s0 + 256].float()
        top2 = torch.topk(blk, k=2, dim=-1)
        margins_l.append((top2.values[:, 0] - top2.values[:, 1]).cpu().numpy())
        preds_l.append(top2.indices[:, 0].cpu().numpy())
        lse = torch.logsumexp(blk, dim=-1)
        probs = torch.exp(blk - lse.unsqueeze(-1))
        ents_l.append((lse - (probs * blk).sum(dim=-1)).clamp_min(0.0).cpu().numpy())
    margins = np.concatenate(margins_l)
    base_preds = np.concatenate(preds_l)
    entropies = np.concatenate(ents_l)

    targets = np.asarray(tokens[p_start + 1 : seq_len], dtype=np.int64)
    is_grpo = bool(m.get("is_grpo", False))
    adv = float(m.get("advantage", 0.0))
    lcp_fork = int(m.get("fork_pos", -1))
    lcp_wrong = int(m.get("y_wrong_id", -1))
    think_end_pos = int(m.get("think_end_pos", seq_len))

    # selected[pos] = (grpo_weight, y_wrong_id_or_-1)
    # grpo_weight == 0.0 means KL/anchor-only (do NOT apply PG on filler or anchor tokens).
    selected = {}

    # 1. Exact LCP divergence fork (highest priority on both win and lose traces!)
    if is_grpo and p_start <= lcp_fork < end_pos:
        yt = int(tokens[lcp_fork + 1])
        if adv > 0.0:
            yw = lcp_wrong if (lcp_wrong >= 0 and lcp_wrong != yt) else -1
            selected[lcp_fork] = (4.0 if yt not in filler_ids else 1.5, yw)
        elif adv < 0.0:
            selected[lcp_fork] = (3.5 if yt not in filler_ids else 1.2, -1)

    # 2. Sparse high-uncertainty semantic decision tokens STRICTLY AT/AFTER LCP fork!
    #    (Tokens before lcp_fork are identical in win & lose traces -> applying +A/-A there cancels out!)
    if is_grpo and adv != 0.0:
        causal_start = max(p_start, lcp_fork) if (p_start <= lcp_fork < end_pos) else p_start
        rel_min = causal_start - p_start
        amb_rel = np.where(((margins < 0.65) & (entropies >= 0.60)) | (entropies > 1.15) | (base_preds != targets))[0]
        amb_rel = amb_rel[amb_rel >= rel_min]
        score = margins[amb_rel] - 0.55 * entropies[amb_rel]
        n_pg = 0
        max_pg = 40 if adv > 0.0 else 36
        for r in amb_rel[np.argsort(score)]:
            if n_pg >= max_pg or len(selected) >= max_trig:
                break
            pos = p_start + int(r)
            yt = int(targets[r])
            if pos in selected or yt in filler_ids:
                continue
            in_ans = pos >= think_end_pos - 1
            if in_ans or (margins[r] < 0.60 and entropies[r] >= 0.65) or entropies[r] > 1.20 or base_preds[r] != yt:
                w = 2.4 if in_ans else 1.35
                selected[pos] = (w, -1)
                n_pg += 1
        # Guarantee at least some post-fork PG tokens even on very short/confident divergences
        if n_pg < 6:
            tail_rel = np.arange(rel_min, n_asst)
            for r in tail_rel[np.argsort(margins[tail_rel] - 0.4 * entropies[tail_rel])]:
                if n_pg >= 10 or len(selected) >= max_trig:
                    break
                pos = p_start + int(r)
                yt = int(targets[r])
                if pos not in selected and yt not in filler_ids:
                    selected[pos] = (1.2, -1)
                    n_pg += 1

    # 3. Always include think-end boundary token (KL + decision stabilization)
    if p_start <= think_end_pos - 1 < end_pos and (think_end_pos - 1) not in selected:
        selected[think_end_pos - 1] = (1.2 if (is_grpo and adv != 0.0) else 0.0, -1)

    # 4. Fill remaining budget up to max_trig with ambiguous runtime-like tokens (KL / anchor guard)
    amb_all = np.where(((margins < 0.55) & (entropies >= 0.65)) | (entropies > 1.20))[0]
    for r in amb_all[np.argsort(margins[amb_all] - 0.5 * entropies[amb_all])]:
        if len(selected) >= max_trig:
            break
        pos = p_start + int(r)
        if pos not in selected:
            selected[pos] = (0.0, -1)

    target_min = min(24, end_pos - p_start)
    if len(selected) < target_min:
        for r in np.argsort(margins - 0.4 * entropies):
            if len(selected) >= target_min:
                break
            pos = p_start + int(r)
            if pos not in selected:
                selected[pos] = (0.0, -1)

    trig_idx = sorted(selected.keys())
    return (
        trig_idx,
        [selected[p][0] for p in trig_idx],
        [int(tokens[p + 1]) for p in trig_idx],
        [selected[p][1] for p in trig_idx],
    )


def compute_grpo_sparse_loss(
    loop_logits,
    base_logits_sub,
    pg_weights,
    y_targets,
    y_wrongs,
    is_anchor,
    advantage,
    clip_eps=0.25,
    pg_scale=2.5,
    kl_grpo=0.15,
    kl_anchor=1.20,
    margin_w=0.85,
    anchor_pres_w=0.80,
    beta_margin=1.4,
):
    """Compute Sparse Clipped GRPO PG + Exact LCP Margin + Reference KL + Anchor Preservation."""
    dev = loop_logits.device
    w_t = torch.tensor(pg_weights, dtype=torch.float32, device=dev)
    yt_t = torch.tensor(y_targets, dtype=torch.long, device=dev)
    yw_t = torch.tensor(y_wrongs, dtype=torch.long, device=dev)

    logp_loop = F.log_softmax(loop_logits, dim=-1)
    with torch.no_grad():
        p_ref = F.softmax(base_logits_sub, dim=-1)
        logp_ref = F.log_softmax(base_logits_sub, dim=-1)
        base_top1 = base_logits_sub.argmax(dim=-1)
        loop_top1 = loop_logits.argmax(dim=-1)

    ar = torch.arange(loop_logits.shape[0], device=dev)
    log_ratio = logp_loop[ar, yt_t] - logp_ref[ar, yt_t]

    # 1. Sparse Clipped GRPO Policy Gradient on weighted decision tokens (w_t > 0)
    pg_loss = torch.zeros((), device=dev, dtype=torch.float32)
    pg_mask = (w_t > 0.0) & (abs(advantage) > 1e-6)
    mean_logr = 0.0
    pg_tok_n = 0
    if not is_anchor and pg_mask.any():
        idx_p = torch.nonzero(pg_mask, as_tuple=False).squeeze(-1)
        lr_p = log_ratio[idx_p]
        w_p = w_t[idx_p]
        ratio = torch.exp(lr_p.clamp(-4.0, 4.0))
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        adv_t = torch.tensor(float(advantage), dtype=torch.float32, device=dev)
        surr = torch.minimum(ratio * adv_t, clipped * adv_t)
        pg_loss = -(surr * w_p).sum() / w_p.sum().clamp_min(1e-6)
        with torch.no_grad():
            mean_logr = float((lr_p * w_p).sum().item() / w_p.sum().clamp_min(1e-6).item())
            pg_tok_n = int(idx_p.numel())

    # 2. Exact LCP Counterfactual Fork Margin (win trace exact bifurcation point)
    fork_mask = yw_t >= 0
    margin_loss = torch.zeros((), device=dev, dtype=torch.float32)
    flip_ok = flip_tot = 0
    if fork_mask.any():
        idx_f = torch.nonzero(fork_mask, as_tuple=False).squeeze(-1)
        yg_f, yw_f = yt_t[idx_f], yw_t[idx_f]
        d_good = loop_logits[idx_f, yg_f] - base_logits_sub[idx_f, yg_f]
        d_wrong = loop_logits[idx_f, yw_f] - base_logits_sub[idx_f, yw_f]
        margin_loss = -F.logsigmoid(beta_margin * (d_good - d_wrong)).mean()
        with torch.no_grad():
            flip_ok = int((loop_top1[idx_f] == yg_f).sum().item())
            flip_tot = int(idx_f.numel())

    # 3. Exact Reference KL Regularization across all sparse tokens (anchor uses strong kl_anchor)
    kl_per_tok = (p_ref * (logp_ref - logp_loop)).sum(dim=-1)
    kl_loss = kl_per_tok.mean()
    kl_w = kl_anchor if is_anchor else kl_grpo

    # 4. Explicit Anchor Argmax Preservation Hinge
    pres_loss = torch.zeros((), device=dev, dtype=torch.float32)
    anc_ok = anc_tot = 0
    if is_anchor:
        keep_mask = base_top1 == yt_t
        if keep_mask.any():
            km_i = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
            pl_k, yg_k = loop_logits[km_i], yt_t[km_i]
            with torch.no_grad():
                top2_idx = torch.topk(pl_k, k=2, dim=-1).indices
                rival = torch.where(top2_idx[:, 0] == yg_k, top2_idx[:, 1], top2_idx[:, 0])
                anc_ok = int((loop_top1[km_i] == yg_k).sum().item())
                anc_tot = int(km_i.numel())
            ar_k = torch.arange(pl_k.shape[0], device=dev)
            pres_loss = F.relu(0.45 - (pl_k[ar_k, yg_k] - pl_k[ar_k, rival])).mean()

    total = pg_scale * pg_loss + margin_w * margin_loss + kl_w * kl_loss + anchor_pres_w * pres_loss
    return total, {
        "pg_loss": float(pg_loss.detach().item()),
        "margin_loss": float(margin_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "pres_loss": float(pres_loss.detach().item()),
        "mean_logr": mean_logr,
        "pg_tok_n": pg_tok_n,
        "flip_ok": flip_ok,
        "flip_tot": flip_tot,
        "anc_ok": anc_ok,
        "anc_tot": anc_tot,
    }


def load_filler_ids(model_dir):
    return gll.load_filler_token_ids(model_dir)
