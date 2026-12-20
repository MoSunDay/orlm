#!/usr/bin/env python3
"""Pure-functional OpenCoder E2E runner & headless browser screenshot verifier for HTML+SVG pelican tasks.

Zero `class` declarations; zero hardcoded credentials.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROXY_KEYS = (
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
    "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY",
)


def build_clean_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in PROXY_KEYS}
    env["NO_PROXY"] = "*"
    return env


def write_isolated_config(workdir: Path, base_url: str, model: str, provider_name: str, reasoning_effort: str = "medium") -> Path:
    cfg_dir = workdir / ".opencoder"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.json"
    full_id = f"{provider_name}/{model}"
    cfg = {
        "model": full_id,
        "modes": {
            "act": {"model": full_id},
            "plan": {"model": full_id},
        },
        "reasoning_effort": reasoning_effort,
        "max_tokens": 16384,
        "network": {"proxy": ""},
        "providers": {
            provider_name: {
                "base_url": base_url.rstrip("/"),
                "model": model,
                "protocol": "chat_completions",
                "api_key": os.environ.get("ORLM_LOCAL_AUTH", "none"),
            }
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    os.chmod(cfg_path, 0o600)
    return cfg_path


def find_generated_html(workdir: Path) -> Optional[Path]:
    cands: List[Path] = []
    for ext in ("*.html", "*.htm", "*.svg"):
        for p in workdir.rglob(ext):
            if ".opencoder" in p.parts:
                continue
            cands.append(p)
    if not cands:
        return None
    cands.sort(key=lambda p: (0 if p.suffix == ".html" else 1, -p.stat().st_size))
    return cands[0]


def inspect_html_svg(html_path: Path) -> Dict[str, Any]:
    text = html_path.read_text(encoding="utf-8", errors="replace")
    lower = text.lower()
    svg_tags = re.findall(
        r"<(?:path|circle|ellipse|rect|polygon|polyline|line|g|lineargradient|radialgradient|filter)\b",
        lower,
    )
    has_anim = any(k in lower for k in ("@keyframes", "<animate", "requestanimationframe", "transition:"))
    return {
        "html_file": html_path.name,
        "html_bytes": len(text.encode("utf-8")),
        "html_lines": text.count("\n") + 1,
        "has_doctype_or_html": ("<html" in lower or "<!doctype" in lower),
        "has_svg_open": "<svg" in lower,
        "has_svg_close": "</svg>" in lower,
        "svg_element_count": len(svg_tags),
        "has_animation": has_anim,
    }


def render_html_to_png(html_path: Path, png_path: Path, width: int = 1280, height: int = 900) -> Dict[str, Any]:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    if png_path.exists():
        png_path.unlink()
    ff = shutil.which("firefox") or ("/snap/bin/firefox" if Path("/snap/bin/firefox").exists() else None)
    if not ff:
        return {"rendered": False, "error": "firefox not found"}
    # Snap Firefox cannot read /tmp or dotfiles (e.g. ~/.gemini); serve via ephemeral localhost HTTP
    # and write screenshot into ~/ff-shots with profile in ~/snap/firefox/common/orlm_ffprof!
    home = Path.home()
    prof_dir = home / "snap" / "firefox" / "common" / "orlm_ffprof"
    shot_dir = home / "ff-shots"
    prof_dir.mkdir(parents=True, exist_ok=True)
    shot_dir.mkdir(parents=True, exist_ok=True)
    tmp_shot = shot_dir / f"orlm_shot_{os.getpid()}.png"
    if tmp_shot.exists():
        tmp_shot.unlink()

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(html_path.parent.resolve()))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/{html_path.name}"
        cmd = [
            ff,
            "--headless",
            "--no-remote",
            "--profile", str(prof_dir),
            f"--window-size={width},{height}",
            "--screenshot", str(tmp_shot),
            url,
        ]
        env = build_clean_env()
        env["MOZ_HEADLESS"] = "1"
        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        ms = round((time.monotonic() - t0) * 1000.0, 1)
    finally:
        httpd.shutdown()
        httpd.server_close()

    ok = tmp_shot.exists() and tmp_shot.stat().st_size > 2048
    if ok:
        shutil.copy2(tmp_shot, png_path)
        tmp_shot.unlink()
    return {
        "rendered": ok,
        "renderer": "firefox-headless",
        "render_ms": ms,
        "png_bytes": png_path.stat().st_size if png_path.exists() else 0,
        "rc": proc.returncode,
    }


def parse_opencoder_trace(stdout: str, stderr: str) -> Dict[str, Any]:
    combined = stdout + "\n" + stderr
    tool_hits = re.findall(r"(?:tool_call|Tool:|Calling|write|edit|read|bash)\b", combined, re.I)
    errors = re.findall(r"(?:error|failed|exception|invalid json|bad request).*", combined, re.I)
    return {
        "tool_mentions": len(tool_hits),
        "error_lines_sample": errors[:8],
        "stdout_chars": len(stdout),
        "stderr_chars": len(stderr),
    }


def run_pelican_e2e(
    base_url: str,
    model: str,
    prompt: str,
    workdir: Path,
    out_json: Optional[Path],
    out_png: Optional[Path],
    out_html: Optional[Path],
    timeout_s: int,
) -> Dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    provider_name = "node03-orlm"
    write_isolated_config(workdir, base_url, model, provider_name)
    op_bin = shutil.which("opencoder")
    if not op_bin:
        raise RuntimeError("opencoder binary not found in PATH")

    cmd = [
        op_bin,
        "--workdir", str(workdir),
        "--model", f"{provider_name}/{model}",
        "--agent", "act",
        "--verbose",
        "run",
        prompt,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=build_clean_env(), capture_output=True, text=True, timeout=timeout_s)
    elapsed_s = round(time.monotonic() - t0, 2)

    html_path = find_generated_html(workdir)
    html_info: Dict[str, Any] = inspect_html_svg(html_path) if html_path else {"html_file": None, "has_svg_open": False, "has_svg_close": False}
    if html_path and out_html:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(html_path, out_html)

    render_info: Dict[str, Any] = {"rendered": False}
    if html_path and out_png:
        render_info = render_html_to_png(html_path, out_png)

    trace_info = parse_opencoder_trace(proc.stdout, proc.stderr)
    result = {
        "ok": bool(
            proc.returncode == 0
            and html_path is not None
            and html_info.get("has_svg_open")
            and html_info.get("has_svg_close")
            and (out_png is None or render_info.get("rendered"))
        ),
        "base_url": base_url,
        "model": model,
        "prompt": prompt,
        "workdir": str(workdir),
        "exit_code": proc.returncode,
        "elapsed_s": elapsed_s,
        "html": html_info,
        "render": render_info,
        "trace": trace_info,
        "stdout_tail": proc.stdout[-1200:],
        "stderr_tail": proc.stderr[-800:],
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run OpenCoder HTML+SVG pelican E2E test and render PNG.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="html+svg鹈鹕骑车, 尽可能的精美")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-png", default="")
    ap.add_argument("--out-html", default="")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    res = run_pelican_e2e(
        base_url=args.base_url,
        model=args.model,
        prompt=args.prompt,
        workdir=Path(args.workdir),
        out_json=Path(args.out_json) if args.out_json else None,
        out_png=Path(args.out_png) if args.out_png else None,
        out_html=Path(args.out_html) if args.out_html else None,
        timeout_s=args.timeout,
    )
    print(json.dumps({k: v for k, v in res.items() if k not in ("stdout_tail", "stderr_tail")}, indent=2, ensure_ascii=False))
    if not res["ok"]:
        print("STDOUT_TAIL:\n", res["stdout_tail"])
        print("STDERR_TAIL:\n", res["stderr_tail"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
