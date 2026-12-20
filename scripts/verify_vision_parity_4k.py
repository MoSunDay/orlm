#!/usr/bin/env python3
"""Verify ORLM native 27-layer ViT numerical parity (>= 0.999 cosine vs HF Qwen3VLVisionModel)
and 1080p/4K multimodal E2E inference + Salt KV hit + same-resolution anti-corruption.
Pure functional Python (0 classes).
"""

import argparse
import base64
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw


def draw_test_scene(width: int, height: int, badge_text: str, frame_color: tuple) -> Image.Image:
    """Render a crisp synthetic scene (pelican on bicycle + high-contrast micro-badge)."""
    img = Image.new("RGB", (width, height), (235, 246, 255))
    draw = ImageDraw.Draw(img)
    sx, sy = width / 1920.0, height / 1080.0
    # Ground & sky horizon
    draw.rectangle([0, int(780 * sy), width, height], fill=(110, 175, 95))
    draw.rectangle([0, int(810 * sy), width, int(920 * sy)], fill=(80, 86, 92))
    # Bicycle wheels
    for cx in (680, 1240):
        r = int(170 * min(sx, sy))
        x0, y0 = int(cx * sx) - r, int(760 * sy) - r
        draw.ellipse([x0, y0, x0 + 2 * r, y0 + 2 * r], outline=(35, 35, 40), width=max(6, int(14 * sx)))
    # Frame
    w_line = max(6, int(14 * sx))
    draw.line([(int(680 * sx), int(760 * sy)), (int(960 * sx), int(580 * sy)),
               (int(1240 * sx), int(760 * sy)), (int(940 * sx), int(760 * sy)),
               (int(680 * sx), int(760 * sy))], fill=frame_color, width=w_line)
    # Pelican body, neck, head, orange pouch beak
    draw.ellipse([int(770 * sx), int(420 * sy), int(1120 * sx), int(620 * sy)], fill=(252, 250, 244), outline=(45, 45, 50), width=max(3, int(6 * sx)))
    draw.polygon([(int(1050 * sx), int(480 * sy)), (int(1140 * sx), int(300 * sy)), (int(1200 * sx), int(320 * sy)), (int(1120 * sx), int(510 * sy))], fill=(252, 250, 244), outline=(45, 45, 50))
    draw.ellipse([int(1110 * sx), int(245 * sy), int(1245 * sx), int(360 * sy)], fill=(252, 250, 244), outline=(45, 45, 50), width=max(3, int(5 * sx)))
    draw.polygon([(int(1235 * sx), int(295 * sy)), (int(1460 * sx), int(315 * sy)), (int(1360 * sx), int(395 * sy)), (int(1225 * sx), int(345 * sy))], fill=(245, 165, 35), outline=(140, 75, 10))
    draw.ellipse([int(1180 * sx), int(278 * sy), int(1202 * sx), int(300 * sy)], fill=(20, 20, 25))
    # High-contrast signpost badge
    bx0, by0, bx1, by1 = int(120 * sx), int(110 * sy), int(680 * sx), int(270 * sy)
    draw.rectangle([bx0, by0, bx1, by1], fill=(255, 255, 255), outline=(20, 20, 30), width=max(4, int(8 * sx)))
    draw.text((bx0 + int(32 * sx), by0 + int(56 * sy)), badge_text, fill=(15, 15, 20))
    return img


def load_hf_vit(model_dir: str, device: str):
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    cfg_raw = json.load(open(os.path.join(model_dir, "config.json")))
    vc = cfg_raw["vision_config"]
    vis_cfg = Qwen3VLVisionConfig(
        depth=vc["depth"],
        hidden_size=vc["hidden_size"],
        num_heads=vc["num_heads"],
        intermediate_size=vc["intermediate_size"],
        out_hidden_size=vc["out_hidden_size"],
        patch_size=vc["patch_size"],
        spatial_merge_size=vc["spatial_merge_size"],
        temporal_patch_size=vc["temporal_patch_size"],
        in_channels=vc["in_channels"],
        num_position_embeddings=vc["num_position_embeddings"],
        hidden_act=vc.get("hidden_act", "gelu_pytorch_tanh"),
        deepstack_visual_indexes=vc.get("deepstack_visual_indexes", []),
    )
    vis_cfg._attn_implementation = "sdpa"
    vit = Qwen3VLVisionModel(vis_cfg)
    state = {}
    for fn in sorted(os.listdir(model_dir)):
        if not fn.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    state[k[len("model.visual."):]] = f.get_tensor(k)
    missing, unexpected = vit.load_state_dict(state, strict=False)
    assert not missing, f"Missing HF ViT keys: {missing}"
    vit = vit.to(device=device, dtype=torch.float16).eval()
    return vit, vc


def run_hf_vit(vit, vc: dict, img: Image.Image, detail: str, device: str) -> tuple:
    import torch
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    max_map = {"low": 262_144, "high": 2_097_152, "original": 16_777_216, "auto": 8_388_608}
    factor = vc["patch_size"] * vc["spatial_merge_size"]
    rh, rw = smart_resize(img.height, img.width, factor=factor, min_pixels=65_536, max_pixels=max_map[detail])
    resized = img.resize((rw, rh), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    # [C, T=2, H, W] -> merged patches [N, 1536]
    ps, ms, tp = vc["patch_size"], vc["spatial_merge_size"], vc["temporal_patch_size"]
    gh, gw = rh // ps, rw // ps
    mh, mw = gh // ms, gw // ms
    x = np.transpose(arr, (2, 0, 1))  # [3, H, W]
    x = np.stack([x, x], axis=1)  # [3, 2, H, W]
    x = x.reshape(3, tp, mh, ms, ps, mw, ms, ps)
    x = x.transpose(2, 5, 3, 6, 0, 1, 4, 7).reshape(gh * gw, 3 * tp * ps * ps)
    pv = torch.from_numpy(x).to(device=device, dtype=torch.float16)
    grid_thw = torch.tensor([[1, gh, gw]], dtype=torch.long, device=device)
    with torch.no_grad():
        out, _ = vit(pv, grid_thw)
    return out.float().cpu().numpy(), (1, gh, gw)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def run_orlm_vision_dump(orlm_bin: str, model_dir: str, gpu_id: int, img_path: str, detail: str, out_path: str) -> str:
    cmd = [
        orlm_bin, "vision-dump",
        "-m", model_dir,
        "--gpu", str(gpu_id),
        "--image", img_path,
        "--detail", detail,
        "--dump-out", out_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout + res.stderr


def run_parity_suite(args) -> dict:
    cases = [
        ("std_512x384", 512, 384, "auto"),
        ("fhd_1080p", 1920, 1080, "high"),
        ("uhd_4k", 3840, 2160, "original"),
    ]
    results = {}
    with tempfile.TemporaryDirectory(prefix="orlm_vis_parity_") as td:
        # Phase 1: run ORLM vision-dump with full GPU VRAM available
        case_files = []
        for name, w, h, detail in cases:
            img = draw_test_scene(w, h, f"TEST-{name}", (220, 45, 45))
            img_path = os.path.join(td, f"{name}.png")
            out_bin = os.path.join(td, f"{name}.f16")
            img.save(img_path, format="PNG")
            t0 = time.monotonic()
            log = run_orlm_vision_dump(args.orlm_bin, args.model, args.gpu, img_path, detail, out_bin)
            wall_s = time.monotonic() - t0
            case_files.append((name, w, h, detail, img, out_bin, log, wall_s))

        # Phase 2: load HF Qwen3VLVisionModel reference and compare
        vit, vc = load_hf_vit(args.model, f"cuda:{args.gpu}")
        for name, w, h, detail, img, out_bin, log, wall_s in case_files:
            hf_out, grid = run_hf_vit(vit, vc, img, detail, f"cuda:{args.gpu}")
            orlm_out = np.fromfile(out_bin, dtype=np.float16).astype(np.float32).reshape(hf_out.shape)
            cos = cosine_sim(hf_out, orlm_out)
            mae = float(np.mean(np.abs(hf_out - orlm_out)))
            max_abs = float(np.max(np.abs(hf_out - orlm_out)))
            enc_line = [ln for ln in log.splitlines() if "[ORLM-Vision] Dumped" in ln]
            results[name] = {
                "resolution": f"{w}x{h}",
                "detail": detail,
                "grid_thw": list(grid),
                "tokens": int(hf_out.shape[0]),
                "out_dim": int(hf_out.shape[1]),
                "cosine": round(cos, 6),
                "mae": round(mae, 6),
                "max_abs": round(max_abs, 4),
                "orlm_log": enc_line[-1] if enc_line else "",
                "wall_s": round(wall_s, 2),
            }
            print(f"[PARITY {name}] grid={grid} tokens={hf_out.shape[0]} cos={cos:.6f} mae={mae:.5f} max_abs={max_abs:.3f} | {results[name]['orlm_log']}")
            assert cos >= 0.999, f"Cosine parity below 0.999 for {name}: {cos}"
    return results


def post_chat(endpoint: str, payload: dict, timeout: int = 240) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_http_e2e(endpoint: str, model_id: str) -> dict:
    img_4k_a = draw_test_scene(3840, 2160, "VELO-4K-792", (215, 35, 35))
    img_4k_b = draw_test_scene(3840, 2160, "ORLM-999-BLUE", (25, 95, 225))
    uri_a = img_to_data_uri(img_4k_a)
    uri_b = img_to_data_uri(img_4k_b)

    salt = f"mm-parity-{int(time.time())}"
    m1 = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri_a, "detail": "original"}},
        {"type": "text", "text": "Briefly describe the animal, vehicle, and frame color in this image in 2 sentences."},
    ]}]
    r1 = post_chat(endpoint, {
        "model": model_id, "messages": m1, "cache_salt": salt,
        "temperature": 0.0, "max_tokens": 96, "enable_thinking": False,
    })
    a1 = r1["choices"][0]["message"]["content"]
    u1, t1 = r1["usage"], r1["timings"]
    print(f"[E2E 4K Turn1] vision_tok={u1.get('vision_tokens')} prompt_tok={u1['prompt_tokens']} cached={u1['prompt_tokens_details']['cached_tokens']} vit_ms={t1.get('vision_encode_ms')} ans={a1!r}")
    assert u1.get("vision_tokens") == 8160, f"Expected 8160 4K vision tokens, got {u1}"

    m2 = m1 + [
        {"role": "assistant", "content": a1},
        {"role": "user", "content": "What color is the bicycle frame? Answer in one short sentence."},
    ]
    r2 = post_chat(endpoint, {
        "model": model_id, "messages": m2, "cache_salt": salt,
        "temperature": 0.0, "max_tokens": 64, "enable_thinking": False,
    })
    a2 = r2["choices"][0]["message"]["content"]
    u2, t2 = r2["usage"], r2["timings"]
    print(f"[E2E 4K Turn2] prompt_tok={u2['prompt_tokens']} cached={u2['prompt_tokens_details']['cached_tokens']} vit_ms={t2.get('vision_encode_ms')} hits={t2.get('vision_cache_hits')} ans={a2!r}")
    assert u2["prompt_tokens_details"]["cached_tokens"] >= 8160, f"Expected 4K KV cache hit >= 8160, got {u2}"
    assert float(t2.get("vision_encode_ms", 999)) == 0.0, f"Expected 0ms ViT on Turn2 hit, got {t2}"

    # Anti-corruption check: DIFFERENT 3840x2160 image under SAME cache_salt!
    m3 = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri_b, "detail": "original"}},
        {"type": "text", "text": "What color is the bicycle frame in this new image? Answer in one short sentence."},
    ]}]
    r3 = post_chat(endpoint, {
        "model": model_id, "messages": m3, "cache_salt": salt,
        "temperature": 0.0, "max_tokens": 64, "enable_thinking": False,
    })
    a3 = r3["choices"][0]["message"]["content"]
    u3, t3 = r3["usage"], r3["timings"]
    print(f"[E2E 4K Anti-Corrupt] prompt_tok={u3['prompt_tokens']} cached={u3['prompt_tokens_details']['cached_tokens']} vit_ms={t3.get('vision_encode_ms')} ans={a3!r}")
    assert u3["prompt_tokens_details"]["cached_tokens"] < 128, f"Same-res diff image MUST reset visual KV, got {u3}"
    return {"turn1": {"usage": u1, "timings": t1, "answer": a1},
            "turn2": {"usage": u2, "timings": t2, "answer": a2},
            "turn3_diff_img": {"usage": u3, "timings": t3, "answer": a3}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orlm-bin", default="/tmp/orlm-mm-src/zig-out/bin/orlm")
    ap.add_argument("--model", default="/opt/models/Qwen3.8-27B-FP8")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--endpoint", default="")
    ap.add_argument("--model-id", default="Qwen3.8-27B-FP8")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    out = {}
    if not args.skip_parity:
        out["parity"] = run_parity_suite(args)
    if args.endpoint:
        out["http_e2e"] = run_http_e2e(args.endpoint, args.model_id)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
