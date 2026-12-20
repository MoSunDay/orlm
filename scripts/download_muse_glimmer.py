#!/usr/bin/env python3
"""Pure-functional downloader & integrity verifier for Muse Glimmer 1.5 INT4 + DFlash-2.

Zero `class` declarations; zero hardcoded tokens/credentials.
Downloads via aria2c (16 connections, resumable) from a configurable HF mirror
(default: https://hf-mirror.com) and verifies exact byte sizes + safetensors headers.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

DEFAULT_MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
MAIN_REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
DRAFT_REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"

MAIN_TEXT_FILES = (
    "config.json",
    "generation_config.json",
    "packed_quant_config.json",
    "qat_quantization_spec.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
)
MAIN_VISION_FILES = ("model-00004-of-00004.safetensors",)
DRAFT_FILES = (
    "config.json",
    "packed_quant_config.json",
    "model.safetensors.index.json",
    "model.safetensors",
)


def clean_proxy_env() -> Dict[str, str]:
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    return env


def fetch_repo_sizes(mirror: str, repo: str) -> Dict[str, int]:
    url = f"{mirror}/api/models/{repo}?blobs=true"
    proc = subprocess.run(
        ["curl", "-fsSL", "--noproxy", "*", "--connect-timeout", "15", "-m", "45", url],
        capture_output=True,
        text=True,
        env=clean_proxy_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to query {url}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    return {s["rfilename"]: int(s.get("size", 0)) for s in data.get("siblings", [])}


def verify_safetensors_file(path: Path) -> Dict[str, Any]:
    fsize = path.stat().st_size
    if fsize < 8:
        raise ValueError(f"{path}: file too small ({fsize} bytes)")
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len == 0 or 8 + hdr_len > fsize:
            raise ValueError(f"{path}: invalid safetensors header length {hdr_len} (file={fsize})")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    payload_size = fsize - 8 - hdr_len
    n_tensors = 0
    max_end = 0
    dtypes: Dict[str, int] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        n_tensors += 1
        dt = str(meta.get("dtype", "?"))
        dtypes[dt] = dtypes.get(dt, 0) + 1
        beg, end = meta["data_offsets"]
        if beg > end or end > payload_size:
            raise ValueError(f"{path}: tensor {k} offsets [{beg},{end}] exceed payload {payload_size}")
        if end > max_end:
            max_end = end
    return {
        "file": path.name,
        "size_bytes": fsize,
        "header_bytes": hdr_len,
        "n_tensors": n_tensors,
        "dtypes": dtypes,
        "max_data_end": max_end,
        "payload_bytes": payload_size,
    }


def download_one(url: str, dest: Path, expected_size: int, conns: int, retries: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
        print(f"[skip] {dest.name} already complete ({expected_size:,} B)", flush=True)
        return
    for attempt in range(1, retries + 1):
        t0 = time.monotonic()
        print(f"[dl {attempt}/{retries}] {dest.name} ({expected_size/1e6:.2f} MB) ...", flush=True)
        cmd = [
            "aria2c",
            f"-x{conns}",
            f"-s{conns}",
            "-k4M",
            "--continue=true",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--file-allocation=none",
            "--max-tries=5",
            "--retry-wait=3",
            "--timeout=60",
            "--connect-timeout=20",
            "--summary-interval=15",
            "--console-log-level=notice",
            "-d",
            str(dest.parent),
            "-o",
            dest.name,
            url,
        ]
        proc = subprocess.run(cmd, env=clean_proxy_env())
        actual = dest.stat().st_size if dest.exists() else 0
        dt = max(time.monotonic() - t0, 1e-3)
        if proc.returncode == 0 and (expected_size <= 0 or actual == expected_size):
            print(f"[ok] {dest.name} ({actual:,} B in {dt:.1f}s, {actual/dt/1e6:.1f} MB/s)", flush=True)
            return
        print(
            f"[retry] {dest.name}: rc={proc.returncode}, got={actual:,}, expected={expected_size:,}",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(3)
    raise RuntimeError(f"Failed to download {dest.name} after {retries} attempts")


def process_repo(
    mirror: str,
    repo: str,
    files: Tuple[str, ...],
    out_dir: Path,
    conns: int,
    retries: int,
    verify_only: bool,
) -> Dict[str, Any]:
    sizes = fetch_repo_sizes(mirror, repo)
    records: List[Dict[str, Any]] = []
    st_checks: List[Dict[str, Any]] = []
    for fname in files:
        exp = sizes.get(fname, 0)
        if exp <= 0:
            raise RuntimeError(f"Missing expected size for {repo}/{fname} from mirror API")
        dest = out_dir / fname
        if not verify_only:
            url = f"{mirror}/{repo}/resolve/main/{fname}"
            download_one(url, dest, exp, conns, retries)
        if not dest.exists():
            raise FileNotFoundError(f"Missing file: {dest}")
        act = dest.stat().st_size
        if act != exp:
            raise ValueError(f"Size mismatch for {dest}: got {act}, expected {exp}")
        rec: Dict[str, Any] = {"file": fname, "size_bytes": act, "size_match": True}
        if fname.endswith(".safetensors"):
            st_info = verify_safetensors_file(dest)
            rec["safetensors"] = st_info
            st_checks.append(st_info)
        records.append(rec)
    return {
        "repo": repo,
        "dir": str(out_dir),
        "total_bytes": sum(r["size_bytes"] for r in records),
        "file_count": len(records),
        "safetensors_count": len(st_checks),
        "files": records,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download & verify Muse Glimmer 1.5 INT4 + DFlash-2")
    p.add_argument("--mirror", default=DEFAULT_MIRROR, help="HF mirror base URL")
    p.add_argument("--main-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-raw")
    p.add_argument("--draft-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-assistant-raw")
    p.add_argument("--include-vision", action="store_true", help="Also download shard 4 (vision encoder)")
    p.add_argument("--conns", type=int, default=16, help="aria2c parallel connections per file")
    p.add_argument("--retries", type=int, default=5, help="Retries per file")
    p.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files")
    p.add_argument("--manifest-out", default="/tmp/muse_download_manifest.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    main_files = MAIN_TEXT_FILES + (MAIN_VISION_FILES if args.include_vision else ())
    t0 = time.monotonic()
    # Download smaller assistant repo first so we can inspect DFlash-2 weights immediately!
    draft_report = process_repo(
        args.mirror, DRAFT_REPO, DRAFT_FILES, Path(args.draft_dir), args.conns, args.retries, args.verify_only
    )
    main_report = process_repo(
        args.mirror, MAIN_REPO, main_files, Path(args.main_dir), args.conns, args.retries, args.verify_only
    )
    manifest = {
        "ok": True,
        "mirror": args.mirror,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "main": main_report,
        "draft": draft_report,
        "grand_total_bytes": main_report["total_bytes"] + draft_report["total_bytes"],
    }
    Path(args.manifest_out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Total verified: {manifest['grand_total_bytes']/1e9:.2f} GB -> {args.manifest_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
