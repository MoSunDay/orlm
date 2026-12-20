#!/usr/bin/env python3
"""Pure-functional Bit-Exact lossless converter for Muse Glimmer 1.5 INT4 + DFlash-2 -> ORLM format.

Zero `class` declarations; zero re-quantization (preserves exact Meta QAT fractional_q4 gs=256 codes).
Fuses q+k+v+gate -> qkvg_proj and mlp.gate+up -> gate_up_proj, interleaves (scale, offset) into
F16 [N, K/256, 2] weight_so, pre-folds (1.0 + w) centered RMSNorms into F32, and bundles DFlash-2
into `dflash.safetensors` inside a single unified ORLM directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_SPLITS: Tuple[Tuple[str, range], ...] = (
    ("model-text-00001-of-00003.safetensors", range(0, 16)),
    ("model-text-00002-of-00003.safetensors", range(16, 36)),
    ("model-text-00003-of-00003.safetensors", range(36, 52)),
)

COPY_FILES = (
    "config.json",
    "generation_config.json",
    "packed_quant_config.json",
    "qat_quantization_spec.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def load_index(raw_dir: Path) -> Dict[str, str]:
    idx_path = raw_dir / "model.safetensors.index.json"
    if idx_path.exists():
        return json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    return {}


def open_shard_cache(raw_dir: Path, weight_map: Dict[str, str]) -> Dict[str, Any]:
    handles: Dict[str, Any] = {}
    for fname in sorted(set(weight_map.values())):
        p = raw_dir / fname
        if p.exists():
            handles[fname] = safe_open(str(p), framework="pt", device="cpu")
    if not handles and (raw_dir / "model.safetensors").exists():
        handles["model.safetensors"] = safe_open(str(raw_dir / "model.safetensors"), framework="pt", device="cpu")
    return handles


def get_tensor(handles: Dict[str, Any], weight_map: Dict[str, str], name: str) -> torch.Tensor:
    fname = weight_map.get(name, "model.safetensors")
    return handles[fname].get_tensor(name)


def pack_so(scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    if scale.dtype != torch.float16 or offset.dtype != torch.float16:
        raise ValueError(f"Expected float16 scale/offset, got {scale.dtype}/{offset.dtype}")
    if scale.shape != offset.shape:
        raise ValueError(f"Shape mismatch scale={scale.shape} offset={offset.shape}")
    return torch.stack((scale, offset), dim=-1).contiguous()


def fuse_q4_modules(
    handles: Dict[str, Any], weight_map: Dict[str, str], prefixes: Sequence[str]
) -> Tuple[torch.Tensor, torch.Tensor]:
    packed_list = [get_tensor(handles, weight_map, f"{p}.weight_packed") for p in prefixes]
    so_list = [
        pack_so(
            get_tensor(handles, weight_map, f"{p}.weight_scale"),
            get_tensor(handles, weight_map, f"{p}.weight_offset"),
        )
        for p in prefixes
    ]
    w_packed = torch.cat(packed_list, dim=0).contiguous()
    w_so = torch.cat(so_list, dim=0).contiguous()
    return w_packed, w_so


def convert_target_layer(handles: Dict[str, Any], weight_map: Dict[str, str], layer_idx: int) -> Dict[str, torch.Tensor]:
    src = f"model.language_model.layers.{layer_idx}"
    dst = f"layers.{layer_idx}"
    out: Dict[str, torch.Tensor] = {}

    # Pre-fold centered RMSNorm (1.0 + w) into F32
    for nname in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ):
        w = get_tensor(handles, weight_map, f"{src}.{nname}.weight").float() + 1.0
        out[f"{dst}.{nname}.weight"] = w.contiguous()

    # Lossless fused q+k+v+gate -> qkvg_proj [8704, 6656]
    wp, wso = fuse_q4_modules(
        handles,
        weight_map,
        (
            f"{src}.self_attn.q_proj",
            f"{src}.self_attn.k_proj",
            f"{src}.self_attn.v_proj",
            f"{src}.self_attn.gate_proj",
        ),
    )
    out[f"{dst}.self_attn.qkvg_proj.weight_packed"] = wp
    out[f"{dst}.self_attn.qkvg_proj.weight_so"] = wso

    # o_proj [6656, 4096]
    op, oso = fuse_q4_modules(handles, weight_map, (f"{src}.self_attn.o_proj",))
    out[f"{dst}.self_attn.o_proj.weight_packed"] = op
    out[f"{dst}.self_attn.o_proj.weight_so"] = oso

    # Lossless fused mlp.gate+up -> gate_up_proj [39936, 6656]
    gp, gso = fuse_q4_modules(handles, weight_map, (f"{src}.mlp.gate_proj", f"{src}.mlp.up_proj"))
    out[f"{dst}.mlp.gate_up_proj.weight_packed"] = gp
    out[f"{dst}.mlp.gate_up_proj.weight_so"] = gso

    # mlp.down_proj [6656, 19968]
    dp, dso = fuse_q4_modules(handles, weight_map, (f"{src}.mlp.down_proj",))
    out[f"{dst}.mlp.down_proj.weight_packed"] = dp
    out[f"{dst}.mlp.down_proj.weight_so"] = dso
    return out


def convert_target_shards(raw_dir: Path, out_dir: Path) -> Dict[str, Any]:
    weight_map = load_index(raw_dir)
    handles = open_shard_cache(raw_dir, weight_map)
    out_weight_map: Dict[str, str] = {}
    shard_stats: List[Dict[str, Any]] = []

    for shard_idx, (shard_name, layer_range) in enumerate(SHARD_SPLITS):
        t0 = time.monotonic()
        tensors: Dict[str, torch.Tensor] = {}
        if shard_idx == 0:
            ep, eso = fuse_q4_modules(handles, weight_map, ("model.language_model.embed_tokens",))
            tensors["embed_tokens.weight_packed"] = ep
            tensors["embed_tokens.weight_so"] = eso
            lp, lso = fuse_q4_modules(handles, weight_map, ("lm_head",))
            tensors["lm_head.weight_packed"] = lp
            tensors["lm_head.weight_so"] = lso
            # Final norm is standard MuseGlimmerRMSNorm (NOT centered +1.0!)
            tensors["norm.weight"] = get_tensor(handles, weight_map, "model.language_model.norm.weight").float().contiguous()

        for lid in layer_range:
            tensors.update(convert_target_layer(handles, weight_map, lid))

        out_path = out_dir / shard_name
        save_file(tensors, str(out_path))
        for k in tensors:
            out_weight_map[k] = shard_name
        sz = out_path.stat().st_size
        shard_stats.append({
            "file": shard_name,
            "layers": [layer_range.start, layer_range.stop - 1],
            "n_tensors": len(tensors),
            "size_bytes": sz,
            "elapsed_s": round(time.monotonic() - t0, 2),
        })
        print(f"[target] wrote {shard_name} ({len(tensors)} tensors, {sz/1e9:.2f} GB, {shard_stats[-1]['elapsed_s']}s)", flush=True)

    index_obj = {"metadata": {"format": "orlm_muse_q4_g256_v1"}, "weight_map": out_weight_map}
    (out_dir / "model-text.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2), encoding="utf-8"
    )
    return {"shards": shard_stats, "total_tensors": len(out_weight_map)}


def convert_dflash(draft_dir: Path, out_dir: Path) -> Dict[str, Any]:
    t0 = time.monotonic()
    weight_map = load_index(draft_dir)
    handles = open_shard_cache(draft_dir, weight_map)
    tensors: Dict[str, torch.Tensor] = {}

    fcp, fcso = fuse_q4_modules(handles, weight_map, ("fc",))
    tensors["fc.weight_packed"] = fcp
    tensors["fc.weight_so"] = fcso
    tensors["hidden_norm.weight"] = get_tensor(handles, weight_map, "hidden_norm.weight").float().contiguous()
    tensors["norm.weight"] = get_tensor(handles, weight_map, "norm.weight").float().contiguous()

    # Candidate selector tables -> FP16 for fast Volta loads & matmul
    tensors["candidate_selector.hidden_projection.weight"] = (
        get_tensor(handles, weight_map, "candidate_selector.hidden_projection.weight").to(torch.float16).contiguous()
    )
    tensors["candidate_selector.predecessor_codebook"] = (
        get_tensor(handles, weight_map, "candidate_selector.predecessor_codebook").to(torch.float16).contiguous()
    )
    tensors["candidate_selector.successor_codebook"] = (
        get_tensor(handles, weight_map, "candidate_selector.successor_codebook").to(torch.float16).contiguous()
    )

    for i in range(5):
        p = f"layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = get_tensor(handles, weight_map, f"{p}.input_layernorm.weight").float().contiguous()
        tensors[f"{p}.post_attention_layernorm.weight"] = get_tensor(handles, weight_map, f"{p}.post_attention_layernorm.weight").float().contiguous()
        tensors[f"{p}.self_attn.q_norm.weight"] = get_tensor(handles, weight_map, f"{p}.self_attn.q_norm.weight").float().contiguous()
        tensors[f"{p}.self_attn.k_norm.weight"] = get_tensor(handles, weight_map, f"{p}.self_attn.k_norm.weight").float().contiguous()

        for cname in ("attention_conv", "mlp_conv"):
            tensors[f"{p}.{cname}.base_kernel"] = get_tensor(handles, weight_map, f"{p}.{cname}.base_kernel").float().contiguous()
            tensors[f"{p}.{cname}.kernel_projection.weight"] = (
                get_tensor(handles, weight_map, f"{p}.{cname}.kernel_projection.weight").to(torch.float16).contiguous()
            )

        qkvp, qkvso = fuse_q4_modules(
            handles, weight_map, (f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj")
        )
        tensors[f"{p}.self_attn.qkv_proj.weight_packed"] = qkvp
        tensors[f"{p}.self_attn.qkv_proj.weight_so"] = qkvso

        op, oso = fuse_q4_modules(handles, weight_map, (f"{p}.self_attn.o_proj",))
        tensors[f"{p}.self_attn.o_proj.weight_packed"] = op
        tensors[f"{p}.self_attn.o_proj.weight_so"] = oso

        gp, gso = fuse_q4_modules(handles, weight_map, (f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"))
        tensors[f"{p}.mlp.gate_up_proj.weight_packed"] = gp
        tensors[f"{p}.mlp.gate_up_proj.weight_so"] = gso

        dp, dso = fuse_q4_modules(handles, weight_map, (f"{p}.mlp.down_proj",))
        tensors[f"{p}.mlp.down_proj.weight_packed"] = dp
        tensors[f"{p}.mlp.down_proj.weight_so"] = dso

    out_path = out_dir / "dflash.safetensors"
    save_file(tensors, str(out_path))
    shutil.copy2(draft_dir / "config.json", out_dir / "dflash_config.json")
    sz = out_path.stat().st_size
    dt = round(time.monotonic() - t0, 2)
    print(f"[dflash] wrote dflash.safetensors ({len(tensors)} tensors, {sz/1e9:.2f} GB, {dt}s)", flush=True)
    return {"file": "dflash.safetensors", "n_tensors": len(tensors), "size_bytes": sz, "elapsed_s": dt}


def dequant_q4_g256(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    n, half_k = packed.shape
    k = half_k * 2
    q_even = (packed & 0x0F).to(torch.float32)
    q_odd = (packed >> 4).to(torch.float32)
    q = torch.stack((q_even, q_odd), dim=-1).reshape(n, k // 256, 256)
    return ((q + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)).reshape(n, k)


def verify_conversion(raw_dir: Path, draft_dir: Path, out_dir: Path) -> Dict[str, Any]:
    raw_wm = load_index(raw_dir)
    raw_h = open_shard_cache(raw_dir, raw_wm)
    out_wm = json.loads((out_dir / "model-text.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    out_h = open_shard_cache(out_dir, out_wm)
    draft_wm = load_index(draft_dir)
    draft_h = open_shard_cache(draft_dir, draft_wm)
    df_out = safe_open(str(out_dir / "dflash.safetensors"), framework="pt", device="cpu")

    checks: List[Dict[str, Any]] = []

    def check_diff(label: str, a: torch.Tensor, b: torch.Tensor) -> None:
        diff = float((a.float() - b.float()).abs().max().item())
        checks.append({"name": label, "shape": list(a.shape), "max_abs_diff": diff, "bit_exact": diff == 0.0})
        if diff != 0.0:
            raise AssertionError(f"Non-zero diff for {label}: {diff}")

    # Check embed_tokens (first 64 rows), lm_head (last 64 rows), final norm
    for raw_k, out_k, sl in [
        ("model.language_model.embed_tokens", "embed_tokens", slice(0, 64)),
        ("lm_head", "lm_head", slice(-64, None)),
    ]:
        orig = dequant_q4_g256(
            get_tensor(raw_h, raw_wm, f"{raw_k}.weight_packed")[sl],
            get_tensor(raw_h, raw_wm, f"{raw_k}.weight_scale")[sl],
            get_tensor(raw_h, raw_wm, f"{raw_k}.weight_offset")[sl],
        )
        oso = get_tensor(out_h, out_wm, f"{out_k}.weight_so")[sl]
        conv = dequant_q4_g256(get_tensor(out_h, out_wm, f"{out_k}.weight_packed")[sl], oso[..., 0], oso[..., 1])
        check_diff(out_k, orig, conv)

    check_diff(
        "norm.weight",
        get_tensor(raw_h, raw_wm, "model.language_model.norm.weight").float(),
        get_tensor(out_h, out_wm, "norm.weight"),
    )

    # Check sampled target layers across all 3 shards (0, 3, 16, 25, 36, 51)
    for lid in (0, 3, 16, 25, 36, 51):
        src = f"model.language_model.layers.{lid}"
        dst = f"layers.{lid}"
        # Centered norm check
        check_diff(
            f"{dst}.input_layernorm",
            get_tensor(raw_h, raw_wm, f"{src}.input_layernorm.weight").float() + 1.0,
            get_tensor(out_h, out_wm, f"{dst}.input_layernorm.weight"),
        )
        # Fused qkvg_proj slices (q[0:16], k[4096:4112], v[4352:4368], gate[4608:4624])
        qkvg_p = get_tensor(out_h, out_wm, f"{dst}.self_attn.qkvg_proj.weight_packed")
        qkvg_so = get_tensor(out_h, out_wm, f"{dst}.self_attn.qkvg_proj.weight_so")
        for sub, row0 in (("q_proj", 0), ("k_proj", 4096), ("v_proj", 4352), ("gate_proj", 4608)):
            orig = dequant_q4_g256(
                get_tensor(raw_h, raw_wm, f"{src}.self_attn.{sub}.weight_packed")[:16],
                get_tensor(raw_h, raw_wm, f"{src}.self_attn.{sub}.weight_scale")[:16],
                get_tensor(raw_h, raw_wm, f"{src}.self_attn.{sub}.weight_offset")[:16],
            )
            conv = dequant_q4_g256(
                qkvg_p[row0 : row0 + 16], qkvg_so[row0 : row0 + 16, :, 0], qkvg_so[row0 : row0 + 16, :, 1]
            )
            check_diff(f"{dst}.qkvg.{sub}", orig, conv)
        # Fused mlp.gate_up_proj slices
        gu_p = get_tensor(out_h, out_wm, f"{dst}.mlp.gate_up_proj.weight_packed")
        gu_so = get_tensor(out_h, out_wm, f"{dst}.mlp.gate_up_proj.weight_so")
        for sub, row0 in (("gate_proj", 0), ("up_proj", 19968)):
            orig = dequant_q4_g256(
                get_tensor(raw_h, raw_wm, f"{src}.mlp.{sub}.weight_packed")[:16],
                get_tensor(raw_h, raw_wm, f"{src}.mlp.{sub}.weight_scale")[:16],
                get_tensor(raw_h, raw_wm, f"{src}.mlp.{sub}.weight_offset")[:16],
            )
            conv = dequant_q4_g256(gu_p[row0 : row0 + 16], gu_so[row0 : row0 + 16, :, 0], gu_so[row0 : row0 + 16, :, 1])
            check_diff(f"{dst}.gate_up.{sub}", orig, conv)

    # Check DFlash-2 fc + layer 0 & 4 qkv_proj
    fc_orig = dequant_q4_g256(
        get_tensor(draft_h, draft_wm, "fc.weight_packed")[:16],
        get_tensor(draft_h, draft_wm, "fc.weight_scale")[:16],
        get_tensor(draft_h, draft_wm, "fc.weight_offset")[:16],
    )
    fc_so = df_out.get_tensor("fc.weight_so")[:16]
    fc_conv = dequant_q4_g256(df_out.get_tensor("fc.weight_packed")[:16], fc_so[..., 0], fc_so[..., 1])
    check_diff("dflash.fc", fc_orig, fc_conv)

    for lid in (0, 4):
        qkv_p = df_out.get_tensor(f"layers.{lid}.self_attn.qkv_proj.weight_packed")
        qkv_so = df_out.get_tensor(f"layers.{lid}.self_attn.qkv_proj.weight_so")
        for sub, row0 in (("q_proj", 0), ("k_proj", 4096), ("v_proj", 5120)):
            orig = dequant_q4_g256(
                get_tensor(draft_h, draft_wm, f"layers.{lid}.self_attn.{sub}.weight_packed")[:16],
                get_tensor(draft_h, draft_wm, f"layers.{lid}.self_attn.{sub}.weight_scale")[:16],
                get_tensor(draft_h, draft_wm, f"layers.{lid}.self_attn.{sub}.weight_offset")[:16],
            )
            conv = dequant_q4_g256(qkv_p[row0 : row0 + 16], qkv_so[row0 : row0 + 16, :, 0], qkv_so[row0 : row0 + 16, :, 1])
            check_diff(f"dflash.layers.{lid}.{sub}", orig, conv)

    max_diff = max(c["max_abs_diff"] for c in checks)
    return {"ok": max_diff == 0.0, "checks_count": len(checks), "max_abs_diff": max_diff, "checks": checks}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lossless Muse Glimmer 1.5 INT4 + DFlash-2 -> ORLM converter")
    p.add_argument("--raw-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-raw")
    p.add_argument("--draft-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-assistant-raw")
    p.add_argument("--out-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-ORLM")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--report-out", default="/tmp/muse_convert_report.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw_dir, draft_dir, out_dir = Path(args.raw_dir), Path(args.draft_dir), Path(args.out_dir)
    t0 = time.monotonic()

    target_meta: Dict[str, Any] = {}
    draft_meta: Dict[str, Any] = {}
    if not args.verify_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in COPY_FILES:
            src = raw_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)
        target_meta = convert_target_shards(raw_dir, out_dir)
        draft_meta = convert_dflash(draft_dir, out_dir)
        manifest = {
            "format": "orlm_muse_q4_g256_v1",
            "model_type": "muse_glimmer",
            "group_size": 256,
            "target": target_meta,
            "dflash": draft_meta,
        }
        (out_dir / "orlm_muse.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    verify_res = verify_conversion(raw_dir, draft_dir, out_dir)
    report = {
        "ok": verify_res["ok"],
        "out_dir": str(out_dir),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "target": target_meta,
        "dflash": draft_meta,
        "verify": verify_res,
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Bit-exact verify: {verify_res['checks_count']} checks, max_abs_diff={verify_res['max_abs_diff']}", flush=True)
    return 0 if verify_res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
