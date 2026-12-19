#!/usr/bin/env python3
"""Prepare strictly-disjoint Qwen4 Loop FT tokenized dataset for ORLM dump-hidden + PyTorch Loop FT.

Pure functional design (no classes). Uses Qwen4's exact ChatML control token IDs
(<|im_start|>=248045, <|im_end|>=248046, <think>=248068, </think>=248069) and
writes `train_tokens.bin` + `train_meta.json` (with exact loss-mask boundary!).
"""
import argparse
import json
import os
import random
import re
import struct
import sys


IM_START = 248045
IM_END = 248046
THINK_O = 248068
THINK_C = 248069


def load_hf_fast_tokenizer(model_dir):
    from tokenizers import Tokenizer
    cand1 = os.path.join(model_dir, "tokenizer.json")
    cand2 = os.path.join(model_dir, "tokenizer-compat", "tokenizer.json")
    path = cand1 if os.path.exists(cand1) else cand2
    return Tokenizer.from_file(path)


def encode_plain(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def extract_boxed(text):
    idx = (text or "").rfind("\\boxed{")
    if idx < 0:
        return None
    start = text.find("{", idx)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def split_think_and_answer(item):
    ds = item.get("dataset") or item.get("source") or "MATH-train"
    if ds in ("mbpp_train", "toolace_train"):
        return (item.get("thought") or "").strip(), (item.get("response") or "").strip()
    sol = (item.get("solution") or "").strip()
    gold = (item.get("gold") or "").strip()
    if not gold:
        gold = extract_boxed(sol) or ""

    if ds == "ARC-Easy-train":
        # Ultra-concise 1-sentence think + direct boxed answer
        think = sol.split("\n")[0].strip()
        ans = f"\\boxed{{{gold}}}"
        return think, ans
    if ds == "ARC-Challenge-train":
        think = sol.split("\n")[0].strip()
        ans = f"{think}\n\n\\boxed{{{gold}}}"
        return think, ans
    if ds == "MMLU-Pro-val":
        # Official MMLU-Pro CoT (clean, concise, ends with gold letter)
        body = re.sub(r"\\boxed\{[^}]*\}", "", sol).strip()
        think = body if body else f"Analyze the options carefully; option {gold} is correct."
        ans = f"The correct answer is {gold}.\n\n\\boxed{{{gold}}}"
        return think, ans
    if ds == "GSM8K-train":
        # Strip <<...>> scratch annotations from GSM8K train solutions
        clean = re.sub(r"<<[^>]*>>", "", sol)
        clean = re.sub(r"Therefore,\s*the answer is.*", "", clean, flags=re.S).strip()
        think = clean
        ans = f"{clean}\n\nTherefore, the answer is \\boxed{{{gold}}}."
        return think, ans
    # MATH-train (Hendrycks MATH Levels 2-5): concise derivation inside <think>, clean final boxed answer
    think = sol
    if gold:
        ans = f"Following the derivation above, the final answer is \\boxed{{{gold}}}."
    else:
        ans = sol
    return think, ans


def build_qwen4_sample(tok, item, max_seq_len=576):
    ds = item.get("dataset") or item.get("source") or "MATH-train"
    think, ans = split_think_and_answer(item)
    sys_extra = (item.get("system") or "").strip()
    sys_text = (
        f"system\nReasoning effort is set to high.\n\n{sys_extra}"
        if sys_extra
        else "system\nReasoning effort is set to high."
    )

    # Exact Qwen4 chat_template.zig token sequence!
    prompt_ids = (
        [IM_START]
        + encode_plain(tok, sys_text)
        + [IM_END]
        + encode_plain(tok, "\n")
        + [IM_START]
        + encode_plain(tok, f"user\n{item['prompt']}")
        + [IM_END]
        + encode_plain(tok, "\n")
        + [IM_START]
        + encode_plain(tok, "assistant\n")
        + [THINK_O]
    )
    think_ids = encode_plain(tok, think)
    ans_ids = encode_plain(tok, ans)

    # Bound total length so every sample fits comfortably inside 1 prefill chunk & fast V100 training
    budget_resp = max_seq_len - len(prompt_ids) - 2  # -2 for THINK_C and IM_END
    if budget_resp < 32:
        return None
    if len(think_ids) + len(ans_ids) > budget_resp:
        if len(ans_ids) > budget_resp - 24:
            return None
        return None

    full_ids = prompt_ids + think_ids + [THINK_C] + ans_ids + [IM_END]
    return {
        "id": item.get("id") or f"{ds}_{abs(hash(item['prompt'])) % 1000000}",
        "dataset": ds,
        "prompt_len": len(prompt_ids),
        "think_end_pos": len(prompt_ids) + len(think_ids),
        "seq_len": len(full_ids),
        "tokens": full_ids,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--train-jsonl", default="/root/orlm/eval_data/public_train_pool.jsonl")
    ap.add_argument("--extra-jsonl", default="/root/orlm/eval_data/public_train_pool_v2.jsonl")
    ap.add_argument("--out-dir", default="/root/orlm/loop_ft_data")
    ap.add_argument("--max-samples", type=int, default=800)
    ap.add_argument("--max-seq-len", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = load_hf_fast_tokenizer(args.model_dir)

    with open(args.train_jsonl, "r", encoding="utf-8") as f:
        raw_items = [json.loads(l) for l in f if l.strip()]
    if args.extra_jsonl and os.path.exists(args.extra_jsonl):
        with open(args.extra_jsonl, "r", encoding="utf-8") as f:
            raw_items.extend(json.loads(l) for l in f if l.strip())

    # Stratified selection balancing Hard Math, GSM8K, MMLU-Pro-val, Coding (MBPP), Tool-Use (ToolACE), & Concise ARC
    by_ds = {}
    for it in raw_items:
        by_ds.setdefault(it.get("dataset") or it.get("source") or "MATH-train", []).append(it)

    rng = random.Random(args.seed)
    quotas = {
        "MATH-train": 300,
        "GSM8K-train": 150,
        "MMLU-Pro-val": 70,
        "mbpp_train": 120,
        "toolace_train": 65,
        "ARC-Challenge-train": 55,
        "ARC-Easy-train": 55,
    }
    samples = []
    for ds, q in quotas.items():
        pool = list(by_ds.get(ds, []))
        rng.shuffle(pool)
        kept = 0
        for it in pool:
            if kept >= q:
                break
            s = build_qwen4_sample(tok, it, max_seq_len=args.max_seq_len)
            if s is not None:
                samples.append(s)
                kept += 1
        print(f"  {ds:<22}: kept {kept}/{len(pool)}")

    rng.shuffle(samples)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    # Write binary token file for `orlm dump-hidden`
    bin_path = os.path.join(args.out_dir, "train_tokens.bin")
    with open(bin_path, "wb") as bf:
        bf.write(struct.pack("<I", len(samples)))
        for s in samples:
            bf.write(struct.pack("<I", s["seq_len"]))
            bf.write(struct.pack(f"<{s['seq_len']}i", *s["tokens"]))

    meta_path = os.path.join(args.out_dir, "train_meta.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(samples, mf, ensure_ascii=False)

    tot_tok = sum(s["seq_len"] for s in samples)
    est_gb = (tot_tok * 8192 * 2) / (1024.0 ** 3)
    print(f"Prepared {len(samples)} samples ({tot_tok} tokens, ~{est_gb:.2f} GB FP16 H_16) -> {bin_path}")


if __name__ == "__main__":
    main()
