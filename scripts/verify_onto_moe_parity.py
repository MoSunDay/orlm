#!/usr/bin/env python3
"""Pure-functional end-to-end parity & integration harness for ORLM Hybrid Ontology-MoE (0 class)."""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _write_safetensors_raw(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    dtype_map = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16", torch.uint8: "U8"}
    header: dict[str, Any] = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    blobs: list[bytes] = []
    off = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        raw = t.view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": dtype_map[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def _save_hooks_safetensors(
    path: Path, hook_layers: list[int], layer_params_map: dict[int, dict[str, Any]],
    *, d_model: int, router_dim: int, rank_rule: int, fact_dim: int, core_sha: str,
) -> None:
    tensors: dict[str, torch.Tensor] = {}
    for lid in hook_layers:
        lp = layer_params_map[lid]
        for sub, keys in (("router", ("q_proj", "null_key", "log_tau", "null_bias")), ("fact_query", ("q_subj", "q_rel", "log_tau", "bias"))):
            for k in keys:
                t = lp[sub][k].float()
                tensors[f"hook.{lid}.{sub}.{k}"] = t.reshape(1) if t.ndim == 0 else t
        tensors[f"hook.{lid}.gamma"] = lp["gamma"].float().reshape(1)
    meta = {
        "d_model": str(d_model), "router_dim": str(router_dim), "rank_rule": str(rank_rule),
        "fact_dim": str(fact_dim), "hook_layers": ",".join(str(x) for x in hook_layers),
        "compatible_core_sha256": core_sha,
    }
    _write_safetensors_raw(path, tensors, meta)


def _make_synthetic_shards(
    num_shards: int, *, num_layers: int, d_model: int, router_dim: int,
    rank_rule: int, fact_dim: int, num_facts: int, weight_dtype: torch.dtype, seed: int = 100,
) -> dict[str, dict[str, Any]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    shards: dict[str, dict[str, Any]] = {}
    for i in range(num_shards):
        sid = f"onto_shard_{i:04d}"
        rk = torch.randn(router_dim, generator=g, dtype=torch.float32)
        rk = rk / rk.norm().clamp(min=1e-8)
        ks = torch.randn(num_facts, fact_dim, generator=g, dtype=torch.float32)
        kr = torch.randn(num_facts, fact_dim, generator=g, dtype=torch.float32)
        mask = torch.ones(num_facts, dtype=torch.uint8)
        if num_facts > 2 and (i % 3 == 0):
            mask[-1] = 0
        shards[sid] = {
            "shard_id": sid,
            "tensors": {
                "router_key": rk,
                "rule_u_gate": (torch.randn(num_layers, rank_rule, d_model, generator=g) * 0.08).to(weight_dtype),
                "rule_u_up": (torch.randn(num_layers, rank_rule, d_model, generator=g) * 0.08).to(weight_dtype),
                "rule_v_down": (torch.randn(num_layers, d_model, rank_rule, generator=g) * 0.08).to(weight_dtype),
                "fact_k_subj": (ks / ks.norm(dim=-1, keepdim=True).clamp(min=1e-8)).to(weight_dtype),
                "fact_k_rel": (kr / kr.norm(dim=-1, keepdim=True).clamp(min=1e-8)).to(weight_dtype),
                "fact_v_obj": (torch.randn(num_facts, d_model, generator=g) * 0.15).to(weight_dtype),
                "fact_mask": mask,
            },
        }
    return shards


def _run_orlm(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = (res.stdout or "") + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{out}")
    return out


def _parse_parity_log(text: str) -> dict[str, Any]:
    m = re.search(r"experts=(\d+)\s+reused=(\d+)\s+kb_sha=([0-9a-f]{64})\s+elapsed_us=(\d+)", text)
    if not m:
        raise RuntimeError(f"Failed to parse [ORLM-OntoParity] line from:\n{text}")
    return {"experts": int(m.group(1)), "reused": int(m.group(2)), "kb_sha": m.group(3), "elapsed_us": int(m.group(4))}


def _check_bank_case(
    orlm_bin: str,
    gpu_id: int,
    tmp_dir: Path,
    *,
    num_shards: int,
    weight_dtype_name: str,
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    hook_layers: list[int],
    m_tokens: int,
    top_k: int,
    abstain_threshold: float = 0.0,
    test_dkwp: bool = False,
    empty_bank: bool = False,
) -> dict[str, Any]:
    from dynareason_v2.moe.hook_layer import (
        forward_ontology_moe_hook,
        init_hook_layer_params,
        pack_bank_for_forward,
    )
    from dynareason_v2.protocol.dkw_v2 import (
        apply_dkwp_v2,
        load_and_verify_dkw_v2,
        pack_dkw_v2,
        pack_dkwp_v2,
    )

    dt = torch.bfloat16 if weight_dtype_name == "BF16" else torch.float32
    core_sha = "3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7"
    onto_sha = "11" * 32
    layer_params = {
        lid: init_hook_layer_params(
            d_model, router_dim, fact_dim, seed=42 + lid, init_gamma=0.35,
            init_tau_router=12.0, init_tau_fact=24.0, init_bias_fact=-10.0,
        )
        for lid in hook_layers
    }

    tag = f"n{num_shards}_{weight_dtype_name}_abs{int(abstain_threshold * 100)}_p{int(test_dkwp)}_e{int(empty_bank)}"
    hooks_path = tmp_dir / f"hooks_{tag}.safetensors"
    _save_hooks_safetensors(
        hooks_path, hook_layers, layer_params,
        d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, core_sha=core_sha,
    )

    g_h = torch.Generator(device="cpu").manual_seed(777 + num_shards)
    h_in = torch.randn(m_tokens, d_model, generator=g_h, dtype=torch.float32) * 0.5
    h_path = tmp_dir / f"h_{tag}.bin"
    out_path = tmp_dir / f"out_{tag}.bin"
    h_path.write_bytes(h_in.numpy().astype(np.float32).tobytes())

    dkw_path: Path | None = None
    dkwp_path: Path | None = None
    expected_kb_sha = "0" * 64
    expected_reused = 0
    bank_py: dict[str, Any] | None = None

    if not empty_bank:
        shards = _make_synthetic_shards(
            num_shards, num_layers=len(hook_layers), d_model=d_model,
            router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
            num_facts=12, weight_dtype=dt, seed=500 + num_shards,
        )
        dkw_bytes, dkw_hdr = pack_dkw_v2(
            shards=shards, compatible_core_sha256=core_sha, hook_layers=hook_layers,
            d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
            ontology_sha256=onto_sha, weight_dtype=weight_dtype_name,
        )
        dkw_path = tmp_dir / f"bank_{tag}.dkw"
        dkw_path.write_bytes(dkw_bytes)
        bundle = load_and_verify_dkw_v2(dkw_bytes, expected_core_sha256=core_sha)
        expected_kb_sha = dkw_hdr["kb_sha256"]

        if test_dkwp:
            dirty = _make_synthetic_shards(
                2, num_layers=len(hook_layers), d_model=d_model,
                router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
                num_facts=16, weight_dtype=dt, seed=9999,
            )
            tomb = [f"onto_shard_{num_shards - 1:04d}"]
            patch_bytes, patch_hdr = pack_dkwp_v2(
                base_bundle=bundle, upsert_shards=dirty, tombstone_shard_ids=tomb,
                ontology_sha256="22" * 32,
            )
            dkwp_path = tmp_dir / f"patch_{tag}.dkwp"
            dkwp_path.write_bytes(patch_bytes)
            bundle = apply_dkwp_v2(bundle, patch_bytes, expected_core_sha256=core_sha)
            expected_kb_sha = patch_hdr["target_kb_sha256"]
            expected_reused = num_shards - 3

        bank_py = pack_bank_for_forward(bundle)

    target_layer_pos = 1 if len(hook_layers) > 1 else 0
    target_layer_id = hook_layers[target_layer_pos]
    zero_base = torch.zeros_like(h_in)
    h_out_py, _ = forward_ontology_moe_hook(
        h_in, zero_base, layer_params[target_layer_id], bank_py,
        layer_idx=target_layer_pos, top_k=top_k, abstain_threshold=abstain_threshold,
    )
    delta_py = (h_out_py - h_in).numpy().astype(np.float32)

    cmd = [
        orlm_bin, "onto-parity", "--gpu", str(gpu_id),
        "--dynareason-hooks", str(hooks_path),
        "--dynareason-h-in", str(h_path),
        "--dynareason-out", str(out_path),
        "--dynareason-layer", str(target_layer_id),
        "--dynareason-top-k", str(top_k),
        "--dynareason-abstain", str(abstain_threshold),
    ]
    if dkw_path is not None:
        cmd.extend(["--dynareason-dkw", str(dkw_path)])
    if dkwp_path is not None:
        cmd.extend(["--dynareason-dkwp", str(dkwp_path)])

    log = _run_orlm(cmd)
    info = _parse_parity_log(log)
    delta_gpu = np.frombuffer(out_path.read_bytes(), dtype=np.float32).reshape(m_tokens, d_model)
    max_abs = float(np.max(np.abs(delta_gpu - delta_py)))
    mean_abs = float(np.mean(np.abs(delta_gpu - delta_py)))

    if not empty_bank and info["kb_sha"] != expected_kb_sha:
        raise AssertionError(f"[{tag}] kb_sha mismatch: gpu={info['kb_sha']} py={expected_kb_sha}")
    if test_dkwp and info["reused"] != expected_reused:
        raise AssertionError(f"[{tag}] CoW reused mismatch: gpu={info['reused']} expected={expected_reused}")

    tol = 0.0 if (empty_bank or abstain_threshold > 1.0) else (1e-4 if weight_dtype_name == "F32" else 1e-3)
    if max_abs > tol:
        raise AssertionError(f"[{tag}] parity failed: max_abs={max_abs:.6e} > tol={tol:.1e}")
    return {"case": tag, "max_abs": max_abs, "mean_abs": mean_abs, **info}


def _check_qwen35_live(orlm_bin: str, model_dir: str, gpu_id: int, tmp_dir: Path) -> dict[str, Any]:
    from dynareason_v2.moe.hook_layer import init_hook_layer_params
    from dynareason_v2.protocol.dkw_v2 import pack_dkw_v2

    d_model, router_dim, rank_rule, fact_dim = 1024, 64, 16, 64
    hook_layers = [8, 16]
    core_sha = "3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7"
    lp = {lid: init_hook_layer_params(d_model, router_dim, fact_dim, seed=10 + lid, init_gamma=0.25) for lid in hook_layers}
    hooks_p = tmp_dir / "qwen35_hooks.safetensors"
    _save_hooks_safetensors(
        hooks_p, hook_layers, lp,
        d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, core_sha=core_sha,
    )
    shards = _make_synthetic_shards(
        64, num_layers=2, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule,
        fact_dim=fact_dim, num_facts=8, weight_dtype=torch.bfloat16, seed=2026,
    )
    dkw_bytes, _ = pack_dkw_v2(
        shards=shards, compatible_core_sha256=core_sha, hook_layers=hook_layers,
        d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
        ontology_sha256="33" * 32, weight_dtype="BF16",
    )
    dkw_p = tmp_dir / "qwen35_64.dkw"
    dkw_p.write_bytes(dkw_bytes)

    # Real Qwen3.5 token IDs covering BOTH decode (M=3) and prefill (M=12, M=16) deterministic paths
    toks_dec = np.array([760, 6511, 314], dtype=np.int32)
    toks_pre = np.array([760, 6511, 314, 9338, 369, 11751, 321, 279, 6511, 314, 9564, 369], dtype=np.int32)
    in_p = tmp_dir / "qwen35_in.bin"
    in_p.write_bytes(
        struct.pack("<II", 2, len(toks_pre)) + toks_pre.tobytes() + struct.pack("<I", len(toks_dec)) + toks_dec.tobytes()
    )
    h_u, l_u = tmp_dir / "q35_hu.bin", tmp_dir / "q35_lu.bin"
    h_a, l_a = tmp_dir / "q35_ha.bin", tmp_dir / "q35_la.bin"
    h_m, l_m = tmp_dir / "q35_hm.bin", tmp_dir / "q35_lm.bin"

    base_cmd = [orlm_bin, "dump-hidden", "-m", model_dir, "--gpu", str(gpu_id), "--no-mtp", "--no-vision", "--bf16-lm-head", "--no-cuda-graph", "--dump-layer", "24", "--dump-in", str(in_p)]
    _run_orlm(base_cmd + ["--dump-out", str(h_u), "--dump-ref-logits", str(l_u)])
    _run_orlm(base_cmd + ["--dump-out", str(h_a), "--dump-ref-logits", str(l_a), "--dynareason-hooks", str(hooks_p), "--dynareason-dkw", str(dkw_p), "--dynareason-abstain", "1.01"])
    _run_orlm(base_cmd + ["--dump-out", str(h_m), "--dump-ref-logits", str(l_m), "--dynareason-hooks", str(hooks_p), "--dynareason-dkw", str(dkw_p), "--dynareason-abstain", "0.0"])

    arr_u = np.frombuffer(l_u.read_bytes(), dtype=np.float32)
    arr_a = np.frombuffer(l_a.read_bytes(), dtype=np.float32)
    arr_m = np.frombuffer(l_m.read_bytes(), dtype=np.float32)
    raw_hu, raw_ha = h_u.read_bytes(), h_a.read_bytes()
    abstain_logits_diff = float(np.max(np.abs(arr_u - arr_a)))
    abstain_hidden_exact = (raw_hu == raw_ha)
    active_diff = float(np.max(np.abs(arr_u - arr_m)))
    if not np.all(np.isfinite(arr_u)) or abstain_logits_diff != 0.0 or not abstain_hidden_exact:
        raise AssertionError(f"Qwen3.5 mounted-abstain drift != 0.0: logits={abstain_logits_diff} hidden_exact={abstain_hidden_exact}")
    if not np.all(np.isfinite(arr_m)) or active_diff < 1e-3:
        raise AssertionError(f"Qwen3.5 mounted-active invalid shift: finite={np.all(np.isfinite(arr_m))} diff={active_diff}")

    v_base = _run_orlm([orlm_bin, "verify", "-m", model_dir, "--gpu", str(gpu_id), "--no-mtp", "--no-vision", "--bf16-lm-head", "-n", "32", "-p", "The capital of France is"])
    v_mnt = _run_orlm([orlm_bin, "verify", "-m", model_dir, "--gpu", str(gpu_id), "--no-mtp", "--no-vision", "--bf16-lm-head", "-n", "32", "-p", "The capital of France is", "--dynareason-hooks", str(hooks_p), "--dynareason-dkw", str(dkw_p)])
    m_base = re.search(r"Decode:.*?\(([\d.]+)\s+tok/s\)", v_base)
    m_mnt = re.search(r"Decode:.*?\(([\d.]+)\s+tok/s\)", v_mnt)
    return {
        "qwen35_logits_len": int(arr_u.size),
        "qwen35_abstain_logits_max_abs": abstain_logits_diff,
        "qwen35_abstain_hidden_bit_exact": abstain_hidden_exact,
        "qwen35_active_max_abs": active_diff,
        "unmounted_decode_tps": float(m_base.group(1)) if m_base else 0.0,
        "mounted64_decode_tps": float(m_mnt.group(1)) if m_mnt else 0.0,
    }


def _check_golden_manifest(orlm_bin: str, dynareason_root: Path, gpu_id: int, tmp_dir: Path) -> dict[str, Any]:
    from dynareason_v2.moe.hook_layer import init_hook_layer_params
    from dynareason_v2.protocol.aligned_st import sha256_bytes
    from dynareason_v2.protocol.dkw_v2 import load_and_verify_dkw_v2, pack_dkw_v2, pack_dkwp_v2

    manifest = json.loads((dynareason_root / "tests" / "fixtures" / "dkw_v2_golden_manifest.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(dynareason_root / "tests"))
    from test_dkw_v2_protocol import _make_deterministic_shard  # type: ignore

    core_sha = manifest["compatible_core_sha256"]
    s0 = {
        "shard:golden:b00": _make_deterministic_shard(202601, num_layers=2, d_model=32, router_dim=16, rank_rule=4, fact_dim=16, num_facts=4, dtype=torch.float32),
        "shard:golden:b01": _make_deterministic_shard(202602, num_layers=2, d_model=32, router_dim=16, rank_rule=4, fact_dim=16, num_facts=3, dtype=torch.float32),
    }
    raw_full, _ = pack_dkw_v2(
        shards=s0, compatible_core_sha256=core_sha, hook_layers=[0, 2],
        d_model=32, router_dim=16, rank_rule=4, fact_dim=16,
        ontology_sha256=sha256_bytes(b"golden-onto-v0"), kb_version="golden-v0",
        weight_dtype="F32", router_collision_max_cos=0.25,
    )
    b0 = load_and_verify_dkw_v2(raw_full, expected_core_sha256=core_sha)
    raw_patch, _ = pack_dkwp_v2(
        base_bundle=b0,
        upsert_shards={"shard:golden:b01": _make_deterministic_shard(202603, num_layers=2, d_model=32, router_dim=16, rank_rule=4, fact_dim=16, num_facts=5, dtype=torch.float32)},
        tombstone_shard_ids=[], ontology_sha256=sha256_bytes(b"golden-onto-v1"), kb_version="golden-v1",
        router_collision_max_cos=0.26,
    )
    lp = {lid: init_hook_layer_params(32, 16, 16, seed=lid) for lid in [0, 2]}
    hp, fp, pp, hin, hout = tmp_dir / "g_h.st", tmp_dir / "g.dkw", tmp_dir / "g.dkwp", tmp_dir / "g_in.bin", tmp_dir / "g_out.bin"
    _save_hooks_safetensors(hp, [0, 2], lp, d_model=32, router_dim=16, rank_rule=4, fact_dim=16, core_sha=core_sha)
    fp.write_bytes(raw_full)
    pp.write_bytes(raw_patch)
    hin.write_bytes(np.ones((2, 32), dtype=np.float32).tobytes())

    i_full = _parse_parity_log(_run_orlm([orlm_bin, "onto-parity", "--gpu", str(gpu_id), "--dynareason-hooks", str(hp), "--dynareason-dkw", str(fp), "--dynareason-h-in", str(hin), "--dynareason-out", str(hout), "--dynareason-layer", "2"]))
    i_patch = _parse_parity_log(_run_orlm([orlm_bin, "onto-parity", "--gpu", str(gpu_id), "--dynareason-hooks", str(hp), "--dynareason-dkw", str(fp), "--dynareason-dkwp", str(pp), "--dynareason-h-in", str(hin), "--dynareason-out", str(hout), "--dynareason-layer", "2"]))
    if i_full["kb_sha"] != manifest["full_kb_sha256"] or i_patch["kb_sha"] != manifest["merged_kb_sha256"] or i_patch["reused"] != 1:
        raise AssertionError(f"Golden manifest mismatch: full={i_full} patch={i_patch} manifest={manifest}")
    return {"golden_full_kb_sha": i_full["kb_sha"], "golden_merged_kb_sha": i_patch["kb_sha"], "golden_reused": i_patch["reused"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orlm-bin", default="/root/orlm/zig-out/bin/orlm")
    ap.add_argument("--dynareason-src", default="/root/dynareason/src")
    ap.add_argument("--model", default="/root/models/Qwen3.5-0.8B")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--skip-live-model", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.dynareason_src).resolve()))
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="orlm_onto_parity_") as td:
        tmp_dir = Path(td)
        cases = [
            (16, "F32", 0.0, False, False),
            (16, "BF16", 0.0, False, False),
            (64, "F32", 0.0, False, False),
            (64, "BF16", 0.0, False, False),
            (64, "BF16", 0.0, True, False),
            (256, "F32", 0.0, False, False),
            (256, "BF16", 0.0, False, False),
            (64, "BF16", 1.01, False, False),
            (0, "BF16", 0.0, False, True),
        ]
        for n_sh, dt_s, abs_th, do_patch, is_empty in cases:
            r = _check_bank_case(
                args.orlm_bin, args.gpu, tmp_dir,
                num_shards=n_sh, weight_dtype_name=dt_s,
                d_model=1024, router_dim=64, rank_rule=16, fact_dim=64,
                hook_layers=[8, 16], m_tokens=16, top_k=2,
                abstain_threshold=abs_th, test_dkwp=do_patch, empty_bank=is_empty,
            )
            results.append(r)
            print(f"[PASS] {r['case']:28s} max_abs={r['max_abs']:.3e} mean_abs={r['mean_abs']:.3e} experts={r['experts']} reused={r['reused']} us={r['elapsed_us']}")

        golden_info = _check_golden_manifest(args.orlm_bin, Path(args.dynareason_src).resolve().parent, args.gpu, tmp_dir)
        print(f"[PASS] Golden manifest Zig<->Python parity: {json.dumps(golden_info)}")

        live_info: dict[str, Any] = {}
        if not args.skip_live_model and os.path.isdir(args.model):
            live_info = _check_qwen35_live(args.orlm_bin, args.model, args.gpu, tmp_dir)
            print(f"[PASS] Qwen3.5-0.8B live: {json.dumps(live_info)}")

    print(json.dumps({"parity_cases": results, "golden_manifest": golden_info, "live_qwen35": live_info}, indent=2))


if __name__ == "__main__":
    main()
