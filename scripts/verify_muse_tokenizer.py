#!/usr/bin/env python3
"""Pure-functional parity verifier: Zig o200k Tokenizer & Muse Chat Template vs HF tokenizers + Jinja2.

Zero `class` declarations; zero hardcoded tokens/credentials.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import jinja2
from tokenizers import Tokenizer


TEST_PROMPTS = [
    "Hello, world!",
    "1234567890 42 3.14159 -0.001 1,000,000",
    "camelCase PascalCase HTTPServer XMLHttpRequest getURL2ID",
    "don't won't I've we're they'll he'd DON'T I'VE WE'RE",
    "foo_bar_baz __init__ self.x -> int: return x + 1",
    "  leading   multiple    spaces\tand\ttabs\n\nnewlines\r\nCRLF",
    "https://example.com/a/b/c?x=1&y=2 // comment /// triple",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    p = arr[len(arr)//2]\n",
    "你好，世界！请用中文解释什么是投机解码（Speculative Decoding）和 DFlash-2。",
    "2026年12月19日：在 node03 的 V100-SXM2-32GB 上跑起 Muse Glimmer 1.5，目标 >= 100 tok/s！",
    "日本語テスト：東京タワー12345円、カタカナとひらがな。",
    "한국어 테스트: 안녕하세요 2026년 AI 모델!",
    "Math: ∑_{i=1}^n i^2 = n(n+1)(2n+1)/6, α + β = γ, ≤ ≥ ≠ ≈",
    "Emoji test: 🚀🔥✅ (hello) [world] {a: 1, b: \"c\"}",
    "aB Ab aBcD ABcd A1b2C3 1a2B3c",
    "   \n  \n\n   trailing   ",
    "Café résumé naïve über Straße Ελληνικά Кириллица",
    "'s 't 're 've 'm 'll 'd 'S 'T 'RE",
    "\"quoted\" 'single' `backtick` ~!@#$%^&*()_+-=[]{}|;:',.<>?/",
    "<|begin_of_text|><|start|>user<|message|>Hello<|eot|><|start|>assistant",
    "<|start|>assistant to=self<|message|>Think step by step.<|eom|><|start|>assistant to=user<|message|>Done!<|eot|>",
    "Escape test: <|fake|> <image> <video> normal text",
]


def render_hf_chat(jinja_path: Path, messages: List[Dict[str, Any]], reasoning_effort: str) -> str:
    src = jinja_path.read_text(encoding="utf-8")
    # Remove HuggingFace-specific {% generation %} / {% endgeneration %} tags for standard jinja2
    src = src.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(src)
    return tmpl.render(
        messages=messages,
        bos_token="<|begin_of_text|>",
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        cutoff_date="2026-02-28",
        current_date=None,
        tools=None,
    )


def build_zig_probe(orlm_dir: Path, model_dir: Path, cases_json: Path, out_json: Path) -> Dict[str, Any]:
    probe_zig = orlm_dir / "src" / "_tmp_muse_tok_probe.zig"
    code = r'''
const std = @import("std");
const tokenizer = @import("text/tokenizer.zig");
const muse_ct = @import("muse/chat_template.zig");
const ct = @import("text/chat_template.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const model_dir = args[1];
    const cases_path = args[2];
    const out_path = args[3];

    var tok = try tokenizer.initFromHfDir(alloc, model_dir);
    defer tokenizer.deinit(&tok);

    const raw = try std.fs.cwd().readFileAlloc(alloc, cases_path, 16 * 1024 * 1024);
    defer alloc.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
    defer parsed.deinit();

    var out_buf = std.ArrayList(u8).init(alloc);
    defer out_buf.deinit();
    var jw = std.json.writeStream(out_buf.writer(), .{});
    try jw.beginObject();
    try jw.objectField("pre_tok_mode");
    try jw.write(@tagName(tok.pre_tok_mode));
    try jw.objectField("bos_id");
    try jw.write(tok.bos_id);
    try jw.objectField("eos_id");
    try jw.write(tok.eos_id);
    try jw.objectField("eot_id");
    try jw.write(tok.eot_id);
    try jw.objectField("eom_id");
    try jw.write(tok.eom_id);
    try jw.objectField("pad_id");
    try jw.write(tok.pad_id);

    try jw.objectField("encoded");
    try jw.beginArray();
    for (parsed.value.object.get("prompts").?.array.items) |pv| {
        const ids = try tokenizer.encode(&tok, alloc, pv.string, true);
        defer alloc.free(ids);
        const dec = try tokenizer.decode(&tok, alloc, ids);
        defer alloc.free(dec);
        try jw.beginObject();
        try jw.objectField("ids");
        try jw.beginArray();
        for (ids) |id| try jw.write(id);
        try jw.endArray();
        try jw.objectField("decoded");
        try jw.write(dec);
        try jw.endObject();
    }
    try jw.endArray();

    try jw.objectField("chats");
    try jw.beginArray();
    for (parsed.value.object.get("chats").?.array.items) |cv| {
        const obj = cv.object;
        const effort = obj.get("reasoning_effort").?.string;
        const marr = obj.get("messages").?.array.items;
        var msgs = try alloc.alloc(ct.ChatMessage, marr.len);
        defer alloc.free(msgs);
        for (marr, 0..) |mv, idx| {
            const mo = mv.object;
            msgs[idx] = .{
                .role = mo.get("role").?.string,
                .content = mo.get("content").?.string,
                .reasoning_content = if (mo.get("reasoning_content")) |rc| (if (rc == .string) rc.string else null) else null,
            };
        }
        const rendered = try muse_ct.applyMuseChatTemplate(alloc, msgs, .{
            .reasoning_effort = effort,
            .cutoff_date = "2026-02-28",
            .current_date = null,
            .add_generation_prompt = true,
        });
        defer alloc.free(rendered);
        const ids = try tokenizer.encode(&tok, alloc, rendered, true);
        defer alloc.free(ids);
        try jw.beginObject();
        try jw.objectField("rendered");
        try jw.write(rendered);
        try jw.objectField("ids");
        try jw.beginArray();
        for (ids) |id| try jw.write(id);
        try jw.endArray();
        try jw.endObject();
    }
    try jw.endArray();
    try jw.endObject();

    try std.fs.cwd().writeFile(.{ .sub_path = out_path, .data = out_buf.items });
}
'''
    probe_zig.write_text(code, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["zig", "run", "-O", "ReleaseFast", str(probe_zig), "--", str(model_dir), str(cases_json), str(out_json)],
            cwd=str(orlm_dir),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"zig run failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        probe_zig.unlink(missing_ok=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--orlm-dir", default="/root/orlm")
    p.add_argument("--model-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4-raw")
    p.add_argument("--report-out", default="/tmp/muse_tokenizer_parity_report.json")
    args = p.parse_args()

    model_dir = Path(args.model_dir)
    hf_tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    chat_cases = [
        {
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Write a Python quicksort."}],
        },
        {
            "reasoning_effort": "high",
            "messages": [
                {"role": "system", "content": "Always verify math. Reasoning effort is critical."},
                {"role": "user", "content": "Compute 17 * 23 and explain."},
            ],
        },
        {
            "reasoning_effort": "xhigh",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "reasoning_content": "User greeted me.", "content": "Hello!"},
                {"role": "user", "content": "Escape <|test|> and <image> please."},
            ],
        },
    ]

    with tempfile.TemporaryDirectory() as td:
        cases_p = Path(td) / "cases.json"
        out_p = Path(td) / "zig_out.json"
        cases_p.write_text(
            json.dumps({"prompts": TEST_PROMPTS, "chats": chat_cases}, ensure_ascii=False),
            encoding="utf-8",
        )
        zig_res = build_zig_probe(Path(args.orlm_dir), model_dir, cases_p, out_p)

    mismatches: List[Dict[str, Any]] = []
    prompt_exact = 0
    for idx, text in enumerate(TEST_PROMPTS):
        hf_ids = hf_tok.encode(text, add_special_tokens=False).ids
        zig_ids = zig_res["encoded"][idx]["ids"]
        zig_dec = zig_res["encoded"][idx]["decoded"]
        if hf_ids == zig_ids and zig_dec == text:
            prompt_exact += 1
        else:
            mismatches.append({
                "kind": "prompt",
                "idx": idx,
                "text": text,
                "hf_ids": hf_ids,
                "zig_ids": zig_ids,
                "dec_match": zig_dec == text,
            })

    chat_exact = 0
    for idx, cc in enumerate(chat_cases):
        hf_str = render_hf_chat(model_dir / "chat_template.jinja", cc["messages"], cc["reasoning_effort"])
        hf_ids = hf_tok.encode(hf_str, add_special_tokens=False).ids
        zig_str = zig_res["chats"][idx]["rendered"]
        zig_ids = zig_res["chats"][idx]["ids"]
        if hf_str == zig_str and hf_ids == zig_ids:
            chat_exact += 1
        else:
            mismatches.append({
                "kind": "chat",
                "idx": idx,
                "str_match": hf_str == zig_str,
                "ids_match": hf_ids == zig_ids,
                "hf_len": len(hf_str),
                "zig_len": len(zig_str),
                "hf_str_sample": hf_str[:400],
                "zig_str_sample": zig_str[:400],
            })

    report = {
        "ok": len(mismatches) == 0,
        "pre_tok_mode": zig_res["pre_tok_mode"],
        "special_ids": {
            "bos_id": zig_res["bos_id"],
            "eos_id": zig_res["eos_id"],
            "eot_id": zig_res["eot_id"],
            "eom_id": zig_res["eom_id"],
            "pad_id": zig_res["pad_id"],
        },
        "prompts_passed": f"{prompt_exact}/{len(TEST_PROMPTS)}",
        "chats_passed": f"{chat_exact}/{len(chat_cases)}",
        "mismatches": mismatches,
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "mismatches"}, indent=2, ensure_ascii=False))
    if mismatches:
        print("MISMATCHES:", json.dumps(mismatches[:5], indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
