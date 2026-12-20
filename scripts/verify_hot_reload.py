#!/usr/bin/env python3
"""Pure-functional live HTTP + SIGHUP nginx-reload verification harness for ORLM 04-4 (0 class)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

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
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def _save_hooks(path: Path, hook_layers: list[int], d_model: int, router_dim: int, rank_rule: int, fact_dim: int, core_sha: str) -> None:
    from dynareason_v2.moe.hook_layer import init_hook_layer_params

    tensors: dict[str, torch.Tensor] = {}
    for lid in hook_layers:
        lp = init_hook_layer_params(d_model, router_dim, fact_dim, seed=30 + lid, init_gamma=0.15)
        for sub, keys in (("router", ("q_proj", "null_key", "log_tau", "null_bias")), ("fact_query", ("q_subj", "q_rel", "log_tau", "bias"))):
            for k in keys:
                t = lp[sub][k].float()
                tensors[f"hook.{lid}.{sub}.{k}"] = t.reshape(1) if t.ndim == 0 else t
        tensors[f"hook.{lid}.gamma"] = lp["gamma"].float().reshape(1)
    _write_safetensors_raw(path, tensors, {
        "d_model": str(d_model), "router_dim": str(router_dim), "rank_rule": str(rank_rule),
        "fact_dim": str(fact_dim), "hook_layers": ",".join(str(x) for x in hook_layers),
        "compatible_core_sha256": core_sha,
    })


def _make_shards(n: int, *, num_layers: int, d_model: int, router_dim: int, rank_rule: int, fact_dim: int, seed: int) -> dict[str, dict[str, Any]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out: dict[str, dict[str, Any]] = {}
    for i in range(n):
        sid = f"onto_s{i:03d}"
        rk = torch.randn(router_dim, generator=g, dtype=torch.float32)
        rk = rk / rk.norm().clamp(min=1e-8)
        ks = torch.randn(6, fact_dim, generator=g, dtype=torch.float32)
        kr = torch.randn(6, fact_dim, generator=g, dtype=torch.float32)
        out[sid] = {
            "shard_id": sid,
            "tensors": {
                "router_key": rk,
                "rule_u_gate": (torch.randn(num_layers, rank_rule, d_model, generator=g) * 0.04).to(torch.bfloat16),
                "rule_u_up": (torch.randn(num_layers, rank_rule, d_model, generator=g) * 0.04).to(torch.bfloat16),
                "rule_v_down": (torch.randn(num_layers, d_model, rank_rule, generator=g) * 0.04).to(torch.bfloat16),
                "fact_k_subj": (ks / ks.norm(dim=-1, keepdim=True).clamp(min=1e-8)).to(torch.bfloat16),
                "fact_k_rel": (kr / kr.norm(dim=-1, keepdim=True).clamp(min=1e-8)).to(torch.bfloat16),
                "fact_v_obj": (torch.randn(6, d_model, generator=g) * 0.05).to(torch.bfloat16),
                "fact_mask": torch.ones(6, dtype=torch.uint8),
            },
        }
    return out


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _http_text(url: str, timeout: float = 15.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8")


def _stream_chat(base_url: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "enable_thinking": False,
    }
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    chunks = 0
    text_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=90.0) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            delta = obj["choices"][0]["delta"]
            if "content" in delta:
                chunks += 1
                text_parts.append(delta["content"])
    return {"status": status, "chunks": chunks, "text": "".join(text_parts)}


def _wait_ready(base_url: str, timeout_s: float = 60.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            code, obj = _http_json(f"{base_url}/health", timeout=2.0)
            if code == 200 and obj.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"ORLM server at {base_url} did not become ready within {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orlm-bin", default="/root/orlm/zig-out/bin/orlm")
    ap.add_argument("--dynareason-src", default="/root/dynareason/src")
    ap.add_argument("--model", default="/root/models/Qwen3.5-0.8B")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=19044)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.dynareason_src).resolve()))
    from dynareason_v2.protocol.dkw_v2 import apply_dkwp_v2, load_and_verify_dkw_v2, pack_dkw_v2, pack_dkwp_v2

    core_sha = "3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7"
    hook_layers = [8, 16]
    d_model, router_dim, rank_rule, fact_dim = 1024, 64, 16, 64

    with tempfile.TemporaryDirectory(prefix="orlm_hot_reload_") as td:
        tmp = Path(td)
        watch_dir = tmp / "watch"
        watch_dir.mkdir()
        hooks_p = tmp / "hooks.safetensors"
        _save_hooks(hooks_p, hook_layers, d_model, router_dim, rank_rule, fact_dim, core_sha)

        # Build 128-shard v0 full .dkw + v0->v1 2-dirty .dkwp + v1->v2 2-dirty .dkwp + v0->v_hup 2-dirty .dkwp
        s128 = _make_shards(128, num_layers=2, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, seed=100)
        dkw0_bytes, hdr0 = pack_dkw_v2(
            shards=s128, compatible_core_sha256=core_sha, hook_layers=hook_layers,
            d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
            ontology_sha256="11" * 32, weight_dtype="BF16",
        )
        dkw0_p = tmp / "v0_128.dkw"
        dkw0_p.write_bytes(dkw0_bytes)
        b0 = load_and_verify_dkw_v2(dkw0_bytes, expected_core_sha256=core_sha)

        d1 = _make_shards(2, num_layers=2, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, seed=200)
        p1_bytes, p1_hdr = pack_dkwp_v2(base_bundle=b0, upsert_shards=d1, tombstone_shard_ids=[], ontology_sha256="22" * 32)
        p1_p = tmp / "v0_to_v1.dkwp"
        p1_p.write_bytes(p1_bytes)
        b1 = apply_dkwp_v2(b0, p1_bytes, expected_core_sha256=core_sha)

        d2 = _make_shards(2, num_layers=2, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, seed=300)
        p2_bytes, p2_hdr = pack_dkwp_v2(base_bundle=b1, upsert_shards=d2, tombstone_shard_ids=[], ontology_sha256="33" * 32)
        p2_p = tmp / "v1_to_v2.dkwp"
        p2_p.write_bytes(p2_bytes)

        bad_p = tmp / "corrupt.dkwp"
        bad_bytes = bytearray(p1_bytes)
        bad_bytes[-1] ^= 0xFF
        bad_p.write_bytes(bytes(bad_bytes))

        d_hup = _make_shards(2, num_layers=2, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, seed=400)
        hup_bytes, hup_hdr = pack_dkwp_v2(base_bundle=b0, upsert_shards=d_hup, tombstone_shard_ids=[], ontology_sha256="44" * 32)

        cmd = [
            args.orlm_bin, "serve", "-m", args.model, "--gpu", str(args.gpu),
            "--host", "127.0.0.1", "--port", str(args.port), "--no-vision", "--bf16-lm-head",
            "--dynareason-hooks", str(hooks_p), "--dynareason-dkw", str(dkw0_p),
            "--dynareason-watch-dir", str(watch_dir), "--dynareason-session-policy", "sticky",
        ]
        log_path = tmp / "orlm_serve.log"
        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{args.port}"
        try:
            _wait_ready(base_url, timeout_s=60.0)

            # 1. Status & /metrics
            c_st, st0 = _http_json(f"{base_url}/v1/dynareason/status")
            assert c_st == 200 and st0["enabled"] and st0["active_gen_id"] == 1 and st0["active_experts"] == 128, st0
            c_m, m_txt = _http_text(f"{base_url}/metrics")
            assert c_m == 200 and "orlm_dynareason_active_gen_id 1" in m_txt and "orlm_dynareason_active_experts 128" in m_txt

            # 2. nginx -t validate: valid passes & corrupt fails WITHOUT touching active_gen
            c_v1, v1 = _http_json(f"{base_url}/v1/dynareason/validate", {"path": str(p1_p)})
            assert c_v1 == 200 and v1["valid"] and v1["dirty_shards"] == 2 and v1["reused_shards"] == 126 and v1["cow_reuse_ratio"] >= 0.98, v1
            c_vb, vb = _http_json(f"{base_url}/v1/dynareason/validate", {"path": str(bad_p)})
            assert c_vb == 400 and not vb["valid"], vb
            _, st_after_val = _http_json(f"{base_url}/v1/dynareason/status")
            assert st_after_val["active_gen_id"] == 1

            # 3. Concurrent 4 streaming requests + live 128->2 incremental reload mid-flight!
            prompts = [
                "Explain in 3 short sentences how TCP congestion control works.",
                "List 4 common Linux shell utilities and one sentence for each.",
                "Summarize the difference between stack and heap memory briefly.",
                "Explain what an immutable snapshot means in databases briefly.",
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                stream_futs = [ex.submit(_stream_chat, base_url, pr, 48) for pr in prompts]
                time.sleep(0.08)
                c_rl1, rl1 = _http_json(f"{base_url}/v1/dynareason/reload", {"path": str(p1_p)})
                stream_res = [f.result() for f in stream_futs]
            assert c_rl1 == 200 and rl1["new_gen_id"] == 2 and rl1["dirty_shards"] == 2 and rl1["reused_shards"] == 126, rl1
            assert rl1["cow_reuse_ratio"] >= 0.98 and rl1["switch_ms"] < 5.0, rl1
            assert all(r["status"] == 200 and r["chunks"] > 0 and len(r["text"].strip()) > 0 for r in stream_res), stream_res

            # Verify drain: zero inflight remaining across all generations
            _, st_drain = _http_json(f"{base_url}/v1/dynareason/status")
            assert st_drain["active_gen_id"] == 2 and all(h["inflight"] == 0 for h in st_drain["history"]), st_drain

            # 4. cache_salt sticky vs latest policy across reload G_2 -> G_3
            long_sys = "You are a precise systems assistant. " + ("Context padding token sequence. " * 12)
            base_msgs = [{"role": "system", "content": long_sys}, {"role": "user", "content": "Say OK."}]
            for salt_id in ("sess-sticky-044", "sess-latest-044"):
                c0, r0 = _http_json(f"{base_url}/v1/chat/completions", {
                    "messages": base_msgs, "max_tokens": 8, "temperature": 0.0, "cache_salt": salt_id, "enable_thinking": False,
                })
                assert c0 == 200 and r0["timings"]["dynareason_gen_id"] == 2, r0

            c_rl2, rl2 = _http_json(f"{base_url}/v1/dynareason/reload", {"path": str(p2_p)})
            assert c_rl2 == 200 and rl2["new_gen_id"] == 3 and rl2["cow_reuse_ratio"] >= 0.98, rl2

            turn2_msgs = base_msgs + [{"role": "assistant", "content": "OK"}, {"role": "user", "content": "Repeat OK."}]
            c_st2, r_st2 = _http_json(f"{base_url}/v1/chat/completions", {
                "messages": turn2_msgs, "max_tokens": 8, "temperature": 0.0, "cache_salt": "sess-sticky-044",
                "dynareason_policy": "sticky", "enable_thinking": False,
            })
            assert c_st2 == 200 and r_st2["timings"]["dynareason_gen_id"] == 2 and r_st2["timings"]["cache_n"] > 0, r_st2

            c_lt2, r_lt2 = _http_json(f"{base_url}/v1/chat/completions", {
                "messages": turn2_msgs, "max_tokens": 8, "temperature": 0.0, "cache_salt": "sess-latest-044",
                "dynareason_policy": "latest", "enable_thinking": False,
            })
            assert c_lt2 == 200 and r_lt2["timings"]["dynareason_gen_id"] == 3 and r_lt2["timings"]["cache_n"] == 0, r_lt2

            # 5. O(1) rollback G_3 -> G_1 (< 0.5 ms)
            c_rb, rb = _http_json(f"{base_url}/v1/dynareason/rollback", {"gen_id": 1})
            assert c_rb == 200 and rb["new_gen_id"] == 1 and rb["kb_sha256"] == hdr0["kb_sha256"] and rb["rollback_ms"] < 0.5, rb

            # 6. SIGHUP reload from watch_dir (applying v0 -> v_hup patch on top of rolled-back G_1!)
            hup_p = watch_dir / "v0_to_hup.dkwp"
            hup_p.write_bytes(hup_bytes)
            os.kill(proc.pid, signal.SIGHUP)
            t_wait = time.monotonic()
            st_hup: dict[str, Any] = {}
            while time.monotonic() - t_wait < 5.0:
                _, st_hup = _http_json(f"{base_url}/v1/dynareason/status")
                if st_hup.get("sighup_reloads_total", 0) >= 1:
                    break
                time.sleep(0.05)
            assert st_hup.get("sighup_reloads_total") == 1 and st_hup["active_kb_sha256"] == hup_hdr["target_kb_sha256"], st_hup
            assert st_hup["last_cow_reuse_ratio"] >= 0.98, st_hup

            report = {
                "validate_ok": {"dirty": v1["dirty_shards"], "reused": v1["reused_shards"], "cow_ratio": v1["cow_reuse_ratio"]},
                "validate_corrupt_http": c_vb,
                "reload_v1": {"dirty": rl1["dirty_shards"], "reused": rl1["reused_shards"], "cow_ratio": rl1["cow_reuse_ratio"], "dma_ms": rl1["dma_ms"], "switch_ms": rl1["switch_ms"], "old_inflight": rl1["old_gen_inflight"]},
                "concurrent_streams_ok": len(stream_res),
                "sticky_turn2": {"gen_id": r_st2["timings"]["dynareason_gen_id"], "cached_tokens": r_st2["timings"]["cache_n"]},
                "latest_turn2": {"gen_id": r_lt2["timings"]["dynareason_gen_id"], "cached_tokens": r_lt2["timings"]["cache_n"]},
                "rollback_v1": {"new_gen_id": rb["new_gen_id"], "rollback_ms": rb["rollback_ms"]},
                "sighup_reload": {"active_gen_id": st_hup["active_gen_id"], "sighup_total": st_hup["sighup_reloads_total"], "cow_ratio": st_hup["last_cow_reuse_ratio"]},
            }
            print("[PASS] 04-4 nginx reload E2E verification:\n" + json.dumps(report, indent=2))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            log_f.close()


if __name__ == "__main__":
    main()
