#!/usr/bin/env python3
"""Pure-functional graders for public Agentic Tool-Use (BFCL v3) and Executable Coding (HumanEval).
Zero classes. Strictly <= 400 lines.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile


def _parse_param_value(raw):
    s = raw.strip()
    if s == "":
        return ""
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() in ("null", "none"):
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return s


def parse_qwen4_tool_calls(content, msg_tool_calls=None):
    """Extract [(func_name, args_dict), ...] from OpenAI `tool_calls` OR Qwen4 `<tool_call>` XML/JSON."""
    calls = []
    if msg_tool_calls and isinstance(msg_tool_calls, list):
        for tc in msg_tool_calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name", "")).strip()
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except Exception:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if name:
                calls.append((name, args))
        if calls:
            return calls

    text = content or ""
    # 1. Qwen4 native XML: <tool_call> <function=name> <parameter=k>v</parameter> </function> </tool_call>
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.S)
    if not blocks and "<function=" in text:
        blocks = [text]
    for blk in blocks:
        fn_matches = re.findall(r"<function=([^>\n]+)>\s*(.*?)</function>", blk, flags=re.S)
        if fn_matches:
            for fn_name, body in fn_matches:
                args = {}
                for pk, pv in re.findall(r"<parameter=([^>\n]+)>(.*?)</parameter>", body, flags=re.S):
                    args[pk.strip()] = _parse_param_value(pv)
                calls.append((fn_name.strip(), args))
            continue
        # Fallback: JSON inside <tool_call>{...}</tool_call>
        bs = blk.strip()
        try:
            obj = json.loads(bs)
            objs = obj if isinstance(obj, list) else [obj]
            for o in objs:
                if isinstance(o, dict) and "name" in o:
                    a = o.get("arguments", o.get("parameters", {}))
                    if isinstance(a, str):
                        try:
                            a = json.loads(a)
                        except Exception:
                            a = {}
                    calls.append((str(o["name"]).strip(), a if isinstance(a, dict) else {}))
        except Exception:
            pass
    return calls


def _std_str(s):
    """Official BFCL string standardization: lowercase, remove spaces & minor punctuation."""
    s = str(s).strip().lower()
    s = re.sub(r"[\s,.\-_'\"`]+", "", s)
    return s


def _val_matches_one(pred, expected):
    if expected == "":
        return pred in ("", None, [], {})
    if pred is None and expected is None:
        return True
    if isinstance(expected, bool):
        if isinstance(pred, bool):
            return pred == expected
        if isinstance(pred, str):
            return pred.strip().lower() == str(expected).lower()
        return False
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            pf = float(pred)
            return abs(pf - float(expected)) <= 1e-4 * max(1.0, abs(float(expected)))
        except Exception:
            return False
    if isinstance(expected, dict):
        if not isinstance(pred, dict):
            return False
        return _dict_matches_bfcl(pred, expected)
    if isinstance(expected, list):
        if not isinstance(pred, list):
            if isinstance(pred, tuple):
                pred = list(pred)
            else:
                return False
        if len(pred) != len(expected):
            return False
        return all(_val_matches_one(pv, ev) for pv, ev in zip(pred, expected))
    if isinstance(expected, str):
        if isinstance(pred, (int, float)) and not isinstance(pred, bool):
            try:
                return abs(float(pred) - float(expected)) <= 1e-4
            except Exception:
                pass
        return _std_str(pred) == _std_str(expected)
    return pred == expected


def _val_matches_possible(pred, allowed_list):
    """In BFCL possible_answer, each parameter maps to a list of acceptable values."""
    if not isinstance(allowed_list, list):
        return _val_matches_one(pred, allowed_list)
    for opt in allowed_list:
        if _val_matches_one(pred, opt):
            return True
    return False


def _dict_matches_bfcl(pred_args, exp_param_map):
    if not isinstance(pred_args, dict):
        return False
    # Every predicted key must exist in expected schema (unless value is empty/None)
    for k, v in pred_args.items():
        if k not in exp_param_map:
            if v in ("", None):
                continue
            return False
    # Every expected key must either match or be optional ("" / None in allowed_list)
    for k, allowed in exp_param_map.items():
        is_opt = isinstance(allowed, list) and any(x in ("", None) for x in allowed)
        if k not in pred_args or pred_args[k] is None:
            if not is_opt:
                return False
        else:
            if not _val_matches_possible(pred_args[k], allowed):
                return False
    return True


def _fn_name_match(pred_name, exp_name):
    p = pred_name.strip()
    e = exp_name.strip()
    if p == e:
        return True
    # BFCL occasionally uses dot vs underscore for namespaced functions
    return p.replace(".", "_") == e.replace(".", "_")


def _match_call_to_gt(pred_call, gt_obj):
    pred_name, pred_args = pred_call
    if not isinstance(gt_obj, dict) or len(gt_obj) != 1:
        return False
    exp_name, exp_params = next(iter(gt_obj.items()))
    if not _fn_name_match(pred_name, exp_name):
        return False
    return _dict_matches_bfcl(pred_args, exp_params)


def grade_bfcl(item, content, msg_tool_calls=None):
    """Grade BFCL v3 official tool-calling or irrelevance item -> (ok: bool, pred_summary: str)."""
    calls = parse_qwen4_tool_calls(content, msg_tool_calls)
    kind = item.get("kind", "bfcl_tool")
    pred_str = "; ".join(f"{n}({json.dumps(a, ensure_ascii=False)})" for n, a in calls) if calls else "<no_tool_call>"
    if kind == "bfcl_irrelevance":
        return (len(calls) == 0), pred_str

    gt_list = item.get("answer", [])
    if len(calls) != len(gt_list):
        return False, pred_str

    # Order-insensitive matching for parallel calls (backtracking bipartite match)
    used = [False] * len(calls)

    def _bt(gi):
        if gi == len(gt_list):
            return True
        for ci in range(len(calls)):
            if not used[ci] and _match_call_to_gt(calls[ci], gt_list[gi]):
                used[ci] = True
                if _bt(gi + 1):
                    return True
                used[ci] = False
        return False

    return _bt(0), pred_str


def _extract_python_code(content):
    text = content or ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        # Prefer the last/longest block defining a function
        def_blocks = [b for b in blocks if "def " in b]
        return (def_blocks[-1] if def_blocks else blocks[-1]).rstrip()
    return text.strip()


def _extract_prompt_imports(code_prompt):
    lines = []
    for ln in (code_prompt or "").splitlines():
        st = ln.strip()
        if st.startswith("import ") or st.startswith("from "):
            lines.append(ln)
    return "\n".join(lines)


def grade_humaneval(item, content):
    """Execute official HumanEval unit tests in an isolated subprocess -> (ok: bool, summary: str)."""
    extracted = _extract_python_code(content)
    entry = item["entry_point"]
    code_prompt = item["code_prompt"]
    test_code = item["test_code"]

    if not extracted:
        return False, "<empty_code>"

    if re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", extracted, flags=re.M):
        # Model emitted full function; prepend prompt imports in case model omitted e.g. `from typing import List`
        imports = _extract_prompt_imports(code_prompt)
        candidate = (imports + "\n\n" + extracted) if imports else extracted
    else:
        # Model emitted body continuation; indent if needed and append to code_prompt
        first_nonempty = next((ln for ln in extracted.splitlines() if ln.strip()), "")
        body = extracted if first_nonempty.startswith((" ", "\t")) else "\n".join(
            ("    " + ln if ln.strip() else ln) for ln in extracted.splitlines()
        )
        candidate = code_prompt.rstrip() + "\n" + body

    full_prog = f"{candidate}\n\n{test_code}\n\ncheck({entry})\n"
    tf_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(full_prog)
            tf_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if proc.returncode == 0:
            return True, f"PASS:{entry}"
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[-1][:120] if err_tail else f"rc={proc.returncode}"
        return False, f"FAIL:{msg}"
    except subprocess.TimeoutExpired:
        return False, "FAIL:Timeout(6s)"
    except Exception as e:
        return False, f"FAIL:{str(e)[:100]}"
    finally:
        if tf_path and os.path.exists(tf_path):
            try:
                os.remove(tf_path)
            except OSError:
                pass


def _norm_stdout(text):
    lines = [ln.rstrip() for ln in (text or "").replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines)


def grade_code_contests(item, content):
    """Execute competitive programming stdin/stdout test cases in isolated subprocess -> (ok, summary)."""
    code = _extract_python_code(content)
    tests = item.get("test_cases") or []
    if not code or len(code.strip()) < 10:
        return False, "<empty_code>"
    if not tests:
        return False, "<no_tests>"

    tf_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code + "\n")
            tf_path = tf.name
        passed = 0
        for idx, tc in enumerate(tests):
            inp = tc.get("input", "")
            exp = _norm_stdout(tc.get("output", ""))
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", tf_path],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
            except subprocess.TimeoutExpired:
                return False, f"FAIL:TLE(case {idx+1}/{len(tests)})"
            if proc.returncode != 0:
                err_tail = (proc.stderr or "").strip().splitlines()
                msg = err_tail[-1][:90] if err_tail else f"rc={proc.returncode}"
                return False, f"FAIL:RE(case {idx+1}):{msg}"
            got = _norm_stdout(proc.stdout)
            if got != exp:
                # Allow whitespace-collapsed token match for competitive programming output formatting
                if got.split() != exp.split():
                    return False, f"FAIL:WA(case {idx+1}/{len(tests)} got={got[:40]!r} exp={exp[:40]!r})"
            passed += 1
        return True, f"PASS:{passed}/{len(tests)}"
    except Exception as e:
        return False, f"FAIL:{str(e)[:100]}"
    finally:
        if tf_path and os.path.exists(tf_path):
            try:
                os.remove(tf_path)
            except OSError:
                pass
