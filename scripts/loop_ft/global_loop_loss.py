"""Pure-functional sparse fork selection, anti-hesitation filtering, and anchor-preserved loss (zero classes)."""
import json
import os
import numpy as np
import torch
import torch.nn.functional as F

FILLER_WORDS = {
    "wait", "actually", "hmm", "let", "let's", "lets", "hold", "check", "recheck",
    "double", "verify", "okay", "ok", "well", "so", "thus", "hence", "now", "then",
    "also", "maybe", "perhaps", "again", "sure", "first", "next", "the", "a", "an",
    "we", "i", "it", "to", "of", "in", "on", "at", "for", "and", "or", "but", "is",
}


def load_filler_token_ids(model_dir):
    cands = [
        os.path.join(model_dir, "tokenizer-compat", "vocab.json"),
        os.path.join(model_dir, "tokenizer-compat", "tokenizer.json"),
        os.path.join(model_dir, "vocab.json"),
        os.path.join(model_dir, "tokenizer.json"),
    ]
    vocab = {}
    for p in cands:
        if os.path.exists(p):
            data = json.load(open(p, "r", encoding="utf-8"))
            vocab = data["model"].get("vocab", {}) if isinstance(data.get("model"), dict) else data
            if vocab:
                break
    ids = set()
    for tok_str, tid in vocab.items():
        if not isinstance(tid, int):
            continue
        clean = tok_str.replace("Ġ", " ").replace("Ċ", "\n").strip().lower()
        if not clean or all(ch in ".,;:!?()[]{}\"'`-—–\n\t " for ch in clean) or clean in FILLER_WORDS:
            ids.add(tid)
    return ids


@torch.no_grad()
def select_sparse_review_indices(base_logits, m, filler_ids, max_trig=112):
    """Select clean LCP + semantic decision forks (anti-hesitation) and anchor preservation positions."""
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
    is_flip = bool(m.get("is_hard_flip", False))
    lcp_fork = int(m.get("fork_pos", -1))
    lcp_wrong = int(m.get("y_wrong_id", -1))
    think_end_pos = int(m.get("think_end_pos", seq_len))

    selected = {}
    if is_flip and p_start <= lcp_fork < end_pos and lcp_wrong >= 0 and lcp_wrong != tokens[lcp_fork + 1]:
        selected[lcp_fork] = (8.0 if int(tokens[lcp_fork + 1]) not in filler_ids else 3.0, lcp_wrong)

    if is_flip:
        dis_rel = np.where(base_preds != targets)[0]
        dis_order = dis_rel[np.argsort(margins[dis_rel] - 0.5 * entropies[dis_rel])]
        n_sem = 0
        for r in dis_order:
            if n_sem >= 24:
                break
            pos = p_start + int(r)
            yt = int(targets[r])
            if pos in selected or yt in filler_ids:
                continue
            in_ans = pos >= think_end_pos - 1
            if in_ans or (margins[r] < 0.45 and entropies[r] >= 0.85):
                selected[pos] = (3.2 if in_ans else 2.2, int(base_preds[r]))
                n_sem += 1

    if p_start <= think_end_pos - 1 < end_pos and (think_end_pos - 1) not in selected:
        selected[think_end_pos - 1] = (1.6, -1)

    amb_mask = ((margins < 0.55) & (entropies >= 0.65)) | (entropies > 1.20)
    amb_rel = np.where(amb_mask)[0]
    for r in amb_rel[np.argsort(margins[amb_rel] - 0.5 * entropies[amb_rel])]:
        if len(selected) >= max_trig:
            break
        pos = p_start + int(r)
        if pos not in selected:
            selected[pos] = (1.4 if pos >= think_end_pos else 1.0, -1)

    target_min = min(24, end_pos - p_start)
    if len(selected) < target_min:
        for r in np.argsort(margins - 0.4 * entropies):
            if len(selected) >= target_min:
                break
            pos = p_start + int(r)
            if pos not in selected:
                selected[pos] = (1.0, -1)

    trig_idx = sorted(selected.keys())
    return trig_idx, [selected[p][0] for p in trig_idx], [int(tokens[p + 1]) for p in trig_idx], [selected[p][1] for p in trig_idx]


def compute_sparse_fork_loss(
    loop_logits, base_logits_sub, ce_weights, y_goods, y_wrongs,
    is_anchor, kl_w, margin_w, anchor_pres_w, ce_scale, beta=1.2,
):
    dev = loop_logits.device
    w_t = torch.tensor(ce_weights, dtype=torch.float32, device=dev)
    yg_t = torch.tensor(y_goods, dtype=torch.long, device=dev)
    yw_t = torch.tensor(y_wrongs, dtype=torch.long, device=dev)

    ce_tok = F.cross_entropy(loop_logits, yg_t, reduction="none")
    ce_loss = (ce_tok * w_t).sum() / w_t.sum().clamp_min(1e-6)
    with torch.no_grad():
        ce_base = (F.cross_entropy(base_logits_sub, yg_t, reduction="none") * w_t).sum() / w_t.sum().clamp_min(1e-6)
        base_top1 = base_logits_sub.argmax(dim=-1)
        loop_top1 = loop_logits.argmax(dim=-1)

    fork_mask = yw_t >= 0
    margin_loss = torch.zeros((), device=dev, dtype=torch.float32)
    flip_ok = flip_tot = 0
    if fork_mask.any():
        idx_f = torch.nonzero(fork_mask, as_tuple=False).squeeze(-1)
        yg_f, yw_f = yg_t[idx_f], yw_t[idx_f]
        d_good = loop_logits[idx_f, yg_f] - base_logits_sub[idx_f, yg_f]
        d_wrong = loop_logits[idx_f, yw_f] - base_logits_sub[idx_f, yw_f]
        margin_loss = -F.logsigmoid(beta * (d_good - d_wrong)).mean()
        with torch.no_grad():
            flip_ok = int((loop_top1[idx_f] == yg_f).sum().item())
            flip_tot = int(idx_f.numel())

    non_fork = ~fork_mask
    kl_loss = torch.zeros((), device=dev, dtype=torch.float32)
    pres_loss = torch.zeros((), device=dev, dtype=torch.float32)
    anc_ok = anc_tot = 0
    if non_fork.any():
        idx_nf = torch.nonzero(non_fork, as_tuple=False).squeeze(-1)
        pl, pb = loop_logits[idx_nf], base_logits_sub[idx_nf]
        if kl_w > 0.0:
            with torch.no_grad():
                p_b = F.softmax(pb, dim=-1)
                lp_b = F.log_softmax(pb, dim=-1)
            kl_loss = (p_b * (lp_b - F.log_softmax(pl, dim=-1))).sum(dim=-1).mean()
        if is_anchor:
            keep_mask = base_top1[idx_nf] == yg_t[idx_nf]
            if keep_mask.any():
                km_i = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
                pl_k, yg_k = pl[km_i], yg_t[idx_nf][km_i]
                with torch.no_grad():
                    top2_idx = torch.topk(pl_k, k=2, dim=-1).indices
                    rival = torch.where(top2_idx[:, 0] == yg_k, top2_idx[:, 1], top2_idx[:, 0])
                    anc_ok = int((loop_top1[idx_nf][km_i] == yg_k).sum().item())
                    anc_tot = int(km_i.numel())
                ar = torch.arange(pl_k.shape[0], device=dev)
                pres_loss = F.relu(0.45 - (pl_k[ar, yg_k] - pl_k[ar, rival])).mean()

    total = ce_scale * ce_loss + margin_w * margin_loss + kl_w * kl_loss + anchor_pres_w * pres_loss
    return total, {
        "ce_loop": float(ce_loss.detach().item()), "ce_base": float(ce_base.detach().item()),
        "margin_loss": float(margin_loss.detach().item()), "kl_loss": float(kl_loss.detach().item()),
        "flip_ok": flip_ok, "flip_tot": flip_tot, "anc_ok": anc_ok, "anc_tot": anc_tot,
    }
