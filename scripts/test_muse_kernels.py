#!/usr/bin/env python3
"""Pure-functional CUDA kernel parity & Volta sm_70 bandwidth bench for Muse Glimmer 1.5 + DFlash-2.

Zero `class` declarations; compiles a tiny shared library over `cuda/build/liborlm_cuda.a`
and validates every kernel in TODO 02-1, 02-2, 02-3 against PyTorch FP32 reference,
plus benchmarks real V100 HBM2 bandwidth & 52-layer M=16 verify latency.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def build_shared_lib(orlm_dir: Path, so_path: Path) -> ctypes.CDLL:
    cmd = [
        "g++", "-shared", "-fPIC", "-O2",
        "-Wl,--whole-archive", str(orlm_dir / "cuda/build/liborlm_cuda.a"), "-Wl,--no-whole-archive",
        "-L/usr/local/cuda/lib64", "-lcudart", "-lcublas", "-o", str(so_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Link shared lib failed:\n{proc.stderr}")
    lib = ctypes.CDLL(str(so_path))
    lib.orlm_cuda_init.argtypes = [ctypes.c_int]
    lib.orlm_cuda_init.restype = ctypes.c_void_p
    lib.orlm_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.orlm_cuda_sync.argtypes = [ctypes.c_void_p]
    lib.orlm_cuda_sync.restype = ctypes.c_int
    return lib


def make_random_q4_g256(n: int, k: int, device: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(1234)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device, generator=g)
    scale = (torch.rand((n, k // 256), device=device, generator=g) * 0.04 + 0.005).to(torch.float16)
    offset = (torch.rand((n, k // 256), device=device, generator=g) * -2.0 - 6.5).to(torch.float16)
    so = torch.stack((scale, offset), dim=-1).contiguous()
    q_e = (packed & 0x0F).float()
    q_o = (packed >> 4).float()
    q = torch.stack((q_e, q_o), dim=-1).reshape(n, k // 256, 256)
    w_ref = ((q + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)).reshape(n, k)
    return packed, so, w_ref


def cos_and_err(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    diff = (af - bf).abs()
    return {"cos": round(cos, 7), "mean_abs": round(float(diff.mean().item()), 6), "max_abs": round(float(diff.max().item()), 6)}


def test_q4_g256_and_bench(lib: ctypes.CDLL, ctx: int, device: str) -> Dict[str, Any]:
    lib.orlm_muse_q4_g256_matmul.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.orlm_muse_lm_head_argmax_q4_g256.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]

    scratch = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    parity: Dict[str, Any] = {}

    for m, n, k in [(1, 8704, 6656), (4, 8704, 6656), (8, 6656, 4096), (16, 39936, 6656), (16, 6656, 19968), (64, 8704, 6656)]:
        packed, so, w_ref = make_random_q4_g256(n, k, device)
        x = torch.randn((m, k), dtype=torch.float32, device=device) * 0.25
        y = torch.zeros((m, n), dtype=torch.float32, device=device)
        torch.cuda.synchronize()
        lib.orlm_muse_q4_g256_matmul(ctx, packed.data_ptr(), so.data_ptr(), x.data_ptr(), y.data_ptr(),
                                     scratch.data_ptr(), scratch.numel(), m, n, k, 0)
        lib.orlm_cuda_sync(ctx)
        ref = F.linear(x, w_ref)
        met = cos_and_err(ref, y)
        parity[f"M{m}_N{n}_K{k}"] = met
        assert met["cos"] >= 0.9999 and met["max_abs"] < 0.05, f"Q4 matmul parity failed: {met}"
        del packed, so, w_ref

    # Fused lm_head argmax check (M=16, V=8192, H=6656)
    V_test = 8192
    packed, so, w_ref = make_random_q4_g256(V_test, 6656, device)
    x = torch.randn((16, 6656), dtype=torch.float32, device=device) * 0.25
    d_am = torch.zeros(16, dtype=torch.int32, device=device)
    d_bv = torch.zeros(16 * 128, dtype=torch.float32, device=device)
    d_bi = torch.zeros(16 * 128, dtype=torch.int32, device=device)
    torch.cuda.synchronize()
    lib.orlm_muse_lm_head_argmax_q4_g256(ctx, packed.data_ptr(), so.data_ptr(), x.data_ptr(),
                                         d_am.data_ptr(), d_bv.data_ptr(), d_bi.data_ptr(), 16, V_test, 6656)
    lib.orlm_cuda_sync(ctx)
    ref_am = F.linear(x, w_ref).argmax(dim=-1).to(torch.int32)
    am_match = int((ref_am == d_am).sum().item())
    parity["lm_head_argmax_M16"] = {"matched": am_match, "total": 16}
    assert am_match == 16, f"lm_head_argmax mismatch: {ref_am.tolist()} vs {d_am.tolist()}"
    del packed, so, w_ref

    # Real Volta V100 bandwidth benchmark across the exact 4 Muse layer shapes for M=1 and M=16
    layer_shapes = [("qkvg", 8704, 6656), ("o", 6656, 4096), ("gate_up", 39936, 6656), ("down", 6656, 19968)]
    bench: Dict[str, Any] = {}
    for m_test in (1, 16):
        total_layer_ms = 0.0
        total_bytes = 0
        per_op = {}
        for name, n, k in layer_shapes:
            g_b = torch.Generator(device=device).manual_seed(42)
            packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device, generator=g_b)
            so = torch.ones((n, k // 256, 2), dtype=torch.float16, device=device)
            x = torch.randn((m_test, k), dtype=torch.float32, device=device)
            y = torch.zeros((m_test, n), dtype=torch.float32, device=device)
            torch.cuda.synchronize()
            nbytes = packed.numel() + so.numel() * 2
            total_bytes += nbytes
            # Warmup
            for _ in range(10):
                lib.orlm_muse_q4_g256_matmul(ctx, packed.data_ptr(), so.data_ptr(), x.data_ptr(), y.data_ptr(),
                                             scratch.data_ptr(), scratch.numel(), m_test, n, k, 0)
            lib.orlm_cuda_sync(ctx)
            iters = 60
            t0 = time.monotonic()
            for _ in range(iters):
                lib.orlm_muse_q4_g256_matmul(ctx, packed.data_ptr(), so.data_ptr(), x.data_ptr(), y.data_ptr(),
                                             scratch.data_ptr(), scratch.numel(), m_test, n, k, 0)
            lib.orlm_cuda_sync(ctx)
            ms = (time.monotonic() - t0) * 1000.0 / iters
            gb_s = (nbytes / 1e9) / (ms / 1000.0)
            per_op[name] = {"ms": round(ms, 4), "eff_gb_s": round(gb_s, 1)}
            total_layer_ms += ms
            del packed, so
        est_52_ms = total_layer_ms * 52.0
        agg_gb_s = (total_bytes / 1e9) / (total_layer_ms / 1000.0)
        bench[f"M{m_test}"] = {
            "per_op": per_op,
            "layer_ms": round(total_layer_ms, 4),
            "est_52_layers_ms": round(est_52_ms, 2),
            "agg_eff_gb_s": round(agg_gb_s, 1),
        }
    return {"ok": True, "parity": parity, "bench": bench}


def test_muse_backbone_ops(lib: ctypes.CDLL, ctx: int, device: str) -> Dict[str, Any]:
    lib.orlm_muse_qkvg_prep_and_kv_write.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.orlm_muse_attn_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.orlm_muse_attn_gate_mul_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.orlm_muse_logit_softcap_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
    ]

    results: Dict[str, Any] = {}
    # Test both SWA (crossing 2048 boundary at pos_start=2040, M=16 -> 2040..2055!) and Global NoPE
    n_h, n_kv, hd = 32, 2, 128
    q_dim, kv_dim = n_h * hd, n_kv * hd
    for mode_name, is_swa, apply_rope, cap, p0 in [
        ("swa_cross_2048", 1, 1, 4096, 2040),
        ("global_nope", 0, 0, 4096, 64),
    ]:
        M = 16
        k_cache = torch.randn((cap, kv_dim), dtype=torch.float16, device=device) * 0.2
        v_cache = torch.randn((cap, kv_dim), dtype=torch.float16, device=device) * 0.2
        k_ref = k_cache.clone()
        v_ref = v_cache.clone()
        qkvg = torch.randn((M, q_dim + 2 * kv_dim + q_dim), dtype=torch.float32, device=device) * 0.3
        q_out = torch.zeros((M, q_dim), dtype=torch.float32, device=device)
        a_out = torch.zeros((M, q_dim), dtype=torch.float32, device=device)

        torch.cuda.synchronize()
        lib.orlm_muse_qkvg_prep_and_kv_write(
            ctx, qkvg.data_ptr(), q_out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
            M, n_h, n_kv, hd, cap, is_swa, apply_rope, 500000.0, 1e-5, 3.87, p0, 0,
        )
        lib.orlm_muse_attn_f32(
            ctx, q_out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), a_out.data_ptr(),
            M, n_h, n_kv, hd, cap, is_swa, 2048, p0, 0,
        )
        lib.orlm_muse_attn_gate_mul_f32(ctx, a_out.data_ptr(), qkvg.data_ptr(), M, q_dim, kv_dim)
        lib.orlm_cuda_sync(ctx)

        # PyTorch reference
        pos = torch.arange(p0, p0 + M, device=device)
        q_r = qkvg[:, :q_dim].view(M, n_h, hd)
        k_r = qkvg[:, q_dim : q_dim + kv_dim].view(M, n_kv, hd)
        v_r = qkvg[:, q_dim + kv_dim : q_dim + 2 * kv_dim].view(M, n_kv, hd)
        g_r = torch.sigmoid(qkvg[:, q_dim + 2 * kv_dim :])
        q_r = q_r * torch.rsqrt(q_r.pow(2).mean(-1, keepdim=True) + 1e-5) * 3.87
        k_r = k_r * torch.rsqrt(k_r.pow(2).mean(-1, keepdim=True) + 1e-5)
        if apply_rope:
            inv_f = 1.0 / (500000.0 ** (torch.arange(0, hd, 2, device=device).float() / hd))
            fr = pos.float()[:, None] * inv_f[None, :]
            c, s = fr.cos()[:, None, :], fr.sin()[:, None, :]
            q_r = torch.cat((q_r[..., :64] * c - q_r[..., 64:] * s, q_r[..., 64:] * c + q_r[..., :64] * s), dim=-1)
            k_r = torch.cat((k_r[..., :64] * c - k_r[..., 64:] * s, k_r[..., 64:] * c + k_r[..., :64] * s), dim=-1)
        for mi in range(M):
            sl = (p0 + mi) % cap if is_swa else (p0 + mi)
            k_ref[sl] = k_r[mi].reshape(kv_dim).to(torch.float16)
            v_ref[sl] = v_r[mi].reshape(kv_dim).to(torch.float16)
        ref_outs = []
        for mi in range(M):
            pq = p0 + mi
            st = max(0, pq + 1 - 2048) if is_swa else 0
            idxs = [(t % cap if is_swa else t) for t in range(st, pq + 1)]
            kt = k_ref[idxs].float().view(-1, n_kv, hd).repeat_interleave(n_h // n_kv, dim=1)
            vt = v_ref[idxs].float().view(-1, n_kv, hd).repeat_interleave(n_h // n_kv, dim=1)
            sc = torch.einsum("hd,thd->ht", q_r[mi], kt) / math.sqrt(hd)
            pr = torch.softmax(sc, dim=-1)
            ref_outs.append(torch.einsum("ht,thd->hd", pr, vt).reshape(q_dim))
        ref_a = torch.stack(ref_outs, dim=0) * g_r
        met = cos_and_err(ref_a, a_out)
        results[mode_name] = met
        assert met["max_abs"] < 2e-3, f"Attn parity failed ({mode_name}): {met}"

    # Softcap + argmax
    logits = torch.randn((4, 4096), dtype=torch.float32, device=device) * 40.0
    ref_l = 20.0 * torch.tanh((logits * 0.19611613513818404) / 20.0)
    d_am = torch.zeros(4, dtype=torch.int32, device=device)
    torch.cuda.synchronize()
    lib.orlm_muse_logit_softcap_f32(ctx, logits.data_ptr(), d_am.data_ptr(), 4, 4096, 0.19611613513818404, 20.0)
    lib.orlm_cuda_sync(ctx)
    met_sc = cos_and_err(ref_l, logits)
    assert met_sc["max_abs"] < 1e-4 and (d_am == ref_l.argmax(dim=-1).int()).all()
    results["softcap"] = met_sc
    return {"ok": True, "ops": results}


def test_dflash_ops(lib: ctypes.CDLL, ctx: int, device: str) -> Dict[str, Any]:
    lib.orlm_dflash_grouped_conv_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.orlm_dflash_block_attn_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.orlm_dflash_lm_head_topk16_q4_g256.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.orlm_dflash_select_path.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]

    results: Dict[str, Any] = {}
    # 1. Grouped 2-tap conv (side=0 & side=1)
    B, H, taps, gs = 16, 6656, 2, 16
    ng = H // gs
    x = torch.randn((B, H), device=device)
    delta = torch.randn((B, 2, taps, ng), device=device) * 0.1
    base = torch.randn((2, taps, H), device=device) * 0.2
    for side in (0, 1):
        out = torch.zeros_like(x)
        torch.cuda.synchronize()
        lib.orlm_dflash_grouped_conv_f32(ctx, x.data_ptr(), delta.data_ptr(), base.data_ptr(), out.data_ptr(), B, H, taps, gs, side)
        lib.orlm_cuda_sync(ctx)
        blk = x.view(B, ng, gs)
        c = base[side].view(1, taps, ng, gs) + delta[:, side].unsqueeze(-1)
        ref = c[:, 0] * blk
        shifted = F.pad(blk[:-1], (0, 0, 0, 0, 1, 0))
        ref = (ref + c[:, 1] * shifted).reshape(B, H)
        met = cos_and_err(ref, out)
        results[f"grouped_conv_side{side}"] = met
        assert met["max_abs"] < 1e-4, f"conv parity failed: {met}"

    # 2. Non-causal block attention over ctx_end=2100 (SWA-2048!) + B=16 block KV
    n_h, n_kv, hd, cap, ctx_end = 32, 8, 128, 4096, 2100
    q = torch.randn((B, n_h * hd), device=device) * 0.3
    ctx_k = torch.randn((cap, n_kv * hd), dtype=torch.float16, device=device) * 0.2
    ctx_v = torch.randn((cap, n_kv * hd), dtype=torch.float16, device=device) * 0.2
    blk_k = torch.randn((B, n_kv * hd), dtype=torch.float16, device=device) * 0.2
    blk_v = torch.randn((B, n_kv * hd), dtype=torch.float16, device=device) * 0.2
    out_a = torch.zeros_like(q)
    torch.cuda.synchronize()
    lib.orlm_dflash_block_attn_f32(ctx, q.data_ptr(), ctx_k.data_ptr(), ctx_v.data_ptr(),
                                   blk_k.data_ptr(), blk_v.data_ptr(), out_a.data_ptr(),
                                   B, n_h, n_kv, hd, cap, ctx_end, 0)
    lib.orlm_cuda_sync(ctx)
    ref_list = []
    for bi in range(B):
        st = max(0, ctx_end + bi + 1 - 2048)
        c_idxs = [t % cap for t in range(st, ctx_end)]
        kt = torch.cat((ctx_k[c_idxs], blk_k), dim=0).float().view(-1, n_kv, hd).repeat_interleave(n_h // n_kv, dim=1)
        vt = torch.cat((ctx_v[c_idxs], blk_v), dim=0).float().view(-1, n_kv, hd).repeat_interleave(n_h // n_kv, dim=1)
        sc = torch.einsum("hd,thd->ht", q[bi].view(n_h, hd), kt) / math.sqrt(hd)
        ref_list.append(torch.einsum("ht,thd->hd", torch.softmax(sc, dim=-1), vt).reshape(n_h * hd))
    met_ba = cos_and_err(torch.stack(ref_list, dim=0), out_a)
    results["block_attn_swa2048"] = met_ba
    assert met_ba["max_abs"] < 2e-3, f"block_attn failed: {met_ba}"

    # 3. Top-16 LM-Head + CandidateSelector path walk
    V, n_slots, rank, top_k = 4096, 15, 256, 16
    packed, so, w_ref = make_random_q4_g256(V, H, device)
    xh = torch.randn((n_slots, H), device=device) * 0.2
    c_ids = torch.zeros((n_slots, top_k), dtype=torch.int32, device=device)
    u_val = torch.zeros((n_slots, top_k), dtype=torch.float32, device=device)
    nb = (V + 127) // 128
    sv = torch.zeros((n_slots, nb * top_k), dtype=torch.float32, device=device)
    si = torch.zeros((n_slots, nb * top_k), dtype=torch.int32, device=device)
    torch.cuda.synchronize()
    lib.orlm_dflash_lm_head_topk16_q4_g256(ctx, packed.data_ptr(), so.data_ptr(), xh.data_ptr(),
                                           c_ids.data_ptr(), u_val.data_ptr(), sv.data_ptr(), si.data_ptr(),
                                           n_slots, V, H)
    lib.orlm_cuda_sync(ctx)
    ref_logits = F.linear(xh, w_ref)
    ref_vals, ref_ids = torch.topk(ref_logits, top_k, dim=-1)
    met_tk = cos_and_err(ref_vals, u_val)
    id_eq = int((ref_ids.int() == c_ids).sum().item())
    results["lm_head_topk16"] = {**met_tk, "id_matches": f"{id_eq}/{n_slots * top_k}"}
    assert met_tk["cos"] >= 0.9999, f"topk16 failed: {met_tk}"

    # CandidateSelector exact greedy path match
    pred_cb = (torch.randn((V, rank), device=device) * 0.2).to(torch.float16)
    succ_cb = (torch.randn((V, rank), device=device) * 0.2).to(torch.float16)
    gate = torch.randn((n_slots, rank), device=device) * 0.3
    anchor = torch.tensor([77], dtype=torch.int32, device=device)
    d_out = torch.zeros(n_slots, dtype=torch.int32, device=device)
    torch.cuda.synchronize()
    lib.orlm_dflash_select_path(ctx, pred_cb.data_ptr(), succ_cb.data_ptr(), gate.data_ptr(),
                                c_ids.data_ptr(), u_val.data_ptr(), anchor.data_ptr(), 0,
                                d_out.data_ptr(), 0, n_slots, top_k, rank, 0.0)
    lib.orlm_cuda_sync(ctx)

    prev = int(anchor.item())
    ref_path = []
    for s in range(n_slots):
        p_vec = pred_cb[prev].float() * gate[s]
        c_vecs = succ_cb[c_ids[s].long()].float()
        scores = u_val[s] + (c_vecs @ p_vec)
        prev = int(c_ids[s, int(scores.argmax().item())].item())
        ref_path.append(prev)
    path_match = ref_path == d_out.cpu().tolist()
    results["selector_path_greedy"] = {"exact_match": path_match, "len": n_slots}
    assert path_match, f"Selector path mismatch: {ref_path} vs {d_out.cpu().tolist()}"
    return {"ok": True, "dflash_ops": results}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--orlm-dir", default="/root/orlm")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out-dir", default="/tmp/muse_kernel_reports")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    lib = build_shared_lib(Path(args.orlm_dir), out_dir / "liborlm_muse_test.so")
    ctx = lib.orlm_cuda_init(args.gpu)
    try:
        r021 = test_q4_g256_and_bench(lib, ctx, device)
        (out_dir / "q4_g256_kernel_bench.json").write_text(json.dumps(r021, indent=2), encoding="utf-8")
        print("[02-1] Q4-G256 GEMV/WMMA/Prefill:", json.dumps(r021["bench"], indent=2), flush=True)

        r022 = test_muse_backbone_ops(lib, ctx, device)
        (out_dir / "muse_ops_parity.json").write_text(json.dumps(r022, indent=2), encoding="utf-8")
        print("[02-2] Muse Backbone Ops:", json.dumps(r022, indent=2), flush=True)

        r023 = test_dflash_ops(lib, ctx, device)
        (out_dir / "dflash_ops_parity.json").write_text(json.dumps(r023, indent=2), encoding="utf-8")
        print("[02-3] DFlash-2 Ops:", json.dumps(r023, indent=2), flush=True)
    finally:
        lib.orlm_cuda_destroy(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
