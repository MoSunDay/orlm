#!/usr/bin/env python3
"""Verify ORLM native Vision Encoder parity & OpenAI multimodal HTTP E2E on sm_75.

Pure-functional (zero `class`, <= 220 lines). Checks:
  1. ViT embedding parity (`orlm vision-dump` vs PyTorch FP32 `get_image_features`):
     `cosine >= 0.999`, `mean_abs_diff < 2e-3`, zero NaN/Inf across frozen screenshots.
  2. Live `/v1/chat/completions` multimodal E2E (PyTorch VQA parity, base64 PNG/JPEG,
     whitelisted local `file://`, blocked traversal, Vision LRU cache hit, pure-text 0 overhead).
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration

EMBED_ASSETS: Tuple[str, ...] = ("term_01.png", "topo_01.png", "bar_01.png", "table_01.png")


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify ORLM vision parity and HTTP multimodal E2E.")
    p.add_argument("--model", required=True)
    p.add_argument("--orlm-bin", required=True)
    p.add_argument("--assets-dir", required=True)
    p.add_argument("--port", type=int, default=19042)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--min-cos", type=float, default=0.999)
    p.add_argument("--max-mean-abs", type=float, default=2e-3)
    p.add_argument("--out-json", default="")
    return p.parse_args(argv)


def encode_b64_data_uri(img_path: Path, fmt: str) -> str:
    im = Image.open(img_path).convert("RGB")
    buf = io.BytesIO()
    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    im.save(buf, format="JPEG" if fmt == "jpeg" else "PNG", **({"quality": 95} if fmt == "jpeg" else {}))
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def compute_pytorch_vision_refs(model_dir: Path, img_paths: List[Path]) -> Tuple[Dict[str, np.ndarray], str]:
    ip = AutoImageProcessor.from_pretrained(str(model_dir))
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.float32).to("cuda").eval()
    refs: Dict[str, np.ndarray] = {}
    pt_term_ans = ""
    with torch.no_grad():
        for p in img_paths:
            ins = ip(images=Image.open(p).convert("RGB"), return_tensors="pt")
            pv, thw = ins["pixel_values"].to("cuda", dtype=torch.float32), ins["image_grid_thw"].to("cuda")
            feats = model.get_image_features(pixel_values=pv, image_grid_thw=thw)
            arr = feats.pooler_output[0] if hasattr(feats, "pooler_output") else feats[0]
            refs[p.name] = arr.detach().float().cpu().numpy().astype(np.float32)
            if p.name == "term_01.png":
                n_vis = int(ins["image_grid_thw"][0, 1] * ins["image_grid_thw"][0, 2] // 4)
                pr = "<|im_start|>user\n<|vision_start|>" + ("<|image_pad|>" * n_vis) + "<|vision_end|>Read the terminal screenshot and output the exact error code inside brackets.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ids = tok.encode(pr, add_special_tokens=False)
                out = model.generate(input_ids=torch.tensor([ids], device="cuda"), pixel_values=pv, image_grid_thw=thw, max_new_tokens=32, do_sample=False)
                pt_term_ans = tok.decode(out[0, len(ids) :], skip_special_tokens=True).strip()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return refs, pt_term_ans


def run_orlm_vision_dump(orlm_bin: Path, model_dir: Path, img_path: Path, gpu: int, out_dim: int) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="orlm_vis_") as td:
        out_f16 = Path(td) / "vis.f16"
        cmd = [str(orlm_bin), "vision-dump", "-m", str(model_dir), "--gpu", str(gpu), "--image", str(img_path), "--dump-out", str(out_f16), "--bf16-lm-head", "--no-mtp"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"vision-dump failed for {img_path.name}:\n{proc.stderr}")
        return np.frombuffer(out_f16.read_bytes(), dtype=np.float16).astype(np.float32).reshape(-1, out_dim)


def post_json(url: str, payload: Dict[str, Any], timeout: float = 60.0) -> Tuple[int, Dict[str, Any]]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, {"raw": raw}


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 60.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"orlm server exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Timed out waiting for orlm server /health")


def run_http_e2e(orlm_bin: Path, model_dir: Path, assets_dir: Path, port: int, gpu: int, pt_term_ans: str) -> List[Dict[str, Any]]:
    env = {**os.environ, "ORLM_VISION_ALLOW_DIR": str(assets_dir), "ORLM_PYTHON_BIN": sys.executable}
    cmd = [str(orlm_bin), "serve", "-m", str(model_dir), "--host", "127.0.0.1", "--port", str(port), "--gpu", str(gpu), "--bf16-lm-head", "--no-mtp"]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    base_url = f"http://127.0.0.1:{port}"
    chat_url = f"{base_url}/v1/chat/completions"
    checks: List[Dict[str, Any]] = []
    try:
        wait_server_ready(base_url, proc)
        term_png = encode_b64_data_uri(assets_dir / "term_01.png", "png")
        topo_jpg = encode_b64_data_uri(assets_dir / "topo_01.png", "jpeg")
        bar_jpg = encode_b64_data_uri(assets_dir / "bar_01.png", "jpeg")
        qa_specs = [
            ("png_b64_en_pt", term_png, "Read the terminal screenshot and output the exact error code inside brackets.", [pt_term_ans], False),
            ("png_b64_zh_cache", term_png, "读取终端截图中的进程退出状态码（status），只输出整数。", ["2"], True),
            ("jpg_b64_en", topo_jpg, "From the diagram, what TCP port connects the first two boxes? Reply with an integer.", ["7100"], False),
            ("jpg_b64_zh", bar_jpg, "柱状图中延迟最低的节点标签是哪一个？只输出标签名。", ["node-A"], False),
            ("whitelist_file", f"file://{assets_dir / 'table_01.png'}", "Describe the table headers or key metric shown in one short sentence.", ["svc-alpha-0", "DOWN"], False),
        ]
        for name, uri, prompt, expected_subs, expect_hit in qa_specs:
            status, body = post_json(chat_url, {
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": prompt}]}],
                "temperature": 0.0, "max_tokens": 64, "enable_thinking": False,
            })
            content = body.get("choices", [{}])[0].get("message", {}).get("content", "") if status == 200 else ""
            vis_toks = int(body.get("usage", {}).get("vision_tokens", 0))
            cache_hits = int(body.get("timings", {}).get("vision_cache_hits", 0))
            sub_ok = all(s.lower() in content.lower() for s in expected_subs) if expected_subs else bool(content.strip())
            ok = (status == 200) and (vis_toks > 0) and sub_ok and ((cache_hits >= 1) if expect_hit else True)
            checks.append({"name": name, "status": status, "vision_tokens": vis_toks, "cache_hits": cache_hits, "answer": content.strip(), "passed": ok})
            print(f"[HTTP {'PASS' if ok else 'FAIL'}] {name:16s} status={status} vis_tok={vis_toks} cache_hit={cache_hits} ans={content.strip()!r}")

        blk_st, _ = post_json(chat_url, {
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}, {"type": "text", "text": "describe"}]}],
            "temperature": 0.0, "max_tokens": 16, "enable_thinking": False,
        })
        checks.append({"name": "blocked_traversal", "status": blk_st, "passed": blk_st >= 400})
        print(f"[HTTP {'PASS' if blk_st >= 400 else 'FAIL'}] blocked_traversal status={blk_st}")

        txt_st, txt_body = post_json(chat_url, {"messages": [{"role": "user", "content": "Reply with the word OK."}], "temperature": 0.0, "max_tokens": 16, "enable_thinking": False})
        txt_vis = int(txt_body.get("usage", {}).get("vision_tokens", -1))
        txt_ans = txt_body.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        txt_ok = (txt_st == 200) and (txt_vis == 0) and bool(txt_ans)
        checks.append({"name": "pure_text_zero_vis", "status": txt_st, "vision_tokens": txt_vis, "answer": txt_ans, "passed": txt_ok})
        print(f"[HTTP {'PASS' if txt_ok else 'FAIL'}] pure_text_zero_vis status={txt_st} vis_tok={txt_vis} ans={txt_ans!r}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    return checks


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    model_dir, orlm_bin, assets_dir = Path(args.model), Path(args.orlm_bin), Path(args.assets_dir)
    out_dim = int(json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["vision_config"]["out_hidden_size"])
    img_paths = [assets_dir / n for n in EMBED_ASSETS]

    pt_refs, pt_term_ans = compute_pytorch_vision_refs(model_dir, img_paths)
    embed_results: List[Dict[str, Any]] = []
    for p in img_paths:
        pt, ol = pt_refs[p.name], run_orlm_vision_dump(orlm_bin, model_dir, p, args.gpu, out_dim)
        if pt.shape != ol.shape or not bool(np.isfinite(ol).all()):
            raise AssertionError(f"Shape/NaN failure for {p.name}: pt={pt.shape} ol={ol.shape}")
        diff = np.abs(pt - ol)
        cos = float(np.dot(pt.ravel(), ol.ravel()) / (np.linalg.norm(pt) * np.linalg.norm(ol)))
        mean_abs, max_abs = float(diff.mean()), float(diff.max())
        ok = (cos >= args.min_cos) and (mean_abs < args.max_mean_abs)
        embed_results.append({"image": p.name, "tokens": int(ol.shape[0]), "cosine": cos, "mean_abs_diff": mean_abs, "max_abs_diff": max_abs, "passed": ok})
        print(f"[VIT  {'PASS' if ok else 'FAIL'}] {p.name:12s} toks={ol.shape[0]:3d} cos={cos:.8f} mean_abs={mean_abs:.6f} max_abs={max_abs:.6f}")

    http_results = run_http_e2e(orlm_bin, model_dir, assets_dir, args.port, args.gpu, pt_term_ans)
    all_passed = all(r["passed"] for r in embed_results) and all(r["passed"] for r in http_results)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"all_passed": all_passed, "pt_term_ans": pt_term_ans, "embed": embed_results, "http": http_results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SUMMARY: embed={sum(r['passed'] for r in embed_results)}/{len(embed_results)} http={sum(r['passed'] for r in http_results)}/{len(http_results)} all_passed={all_passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
