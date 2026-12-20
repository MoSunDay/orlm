#!/usr/bin/env python3
"""Pure-functional unified graders for the 90-question hard validation suite.

Supports:
  - math / multimodal_math: LaTeX normalization + numeric tolerance + SymPy symbolic equivalence
  - mcq / choice / multimodal_mcq: 10-option (A-J) choice extraction & comparison
  - bfcl_tool / bfcl_irrelevance: delegates to eval_agentic_graders.grade_bfcl
  - code_contests: delegates to eval_agentic_graders.grade_code_contests
  - OpenAI multimodal `image_url` message builder for local verified images

Zero classes. Strictly <= 400 lines.
"""
import argparse
import base64
import json
import mimetypes
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import eval_agentic_graders as ag


def extract_last_boxed(text):
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def strip_latex_wrappers(s):
    s = (s or "").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("{,}", "").replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac\{", r"\\frac{", s)
    s = re.sub(r"\\tfrac\{", r"\\frac{", s)
    s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s)
    if "=" in s and not s.startswith("\\begin"):
        lhs, rhs = s.rsplit("=", 1)
        if len(lhs.strip()) <= 16 and rhs.strip():
            s = rhs.strip()
    s = s.rstrip(".")
    return re.sub(r"\s+", "", s)


def _replace_latex_frac_sqrt(expr):
    """Pure-functional recursive LaTeX -> SymPy-friendly infix converter for common competition math."""
    s = expr
    # Alternate sqrt and frac inner-to-outer so both \frac{\sqrt{12}}{2} and \sqrt{\frac{3}{4}} resolve
    for _ in range(10):
        prev = s
        s = re.sub(r"\\sqrt\[([^{}]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s == prev:
            break
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    s = s.replace("\\infty", "oo").replace("\\ln", "log").replace("\\log", "log")
    s = s.replace("\\sin", "sin").replace("\\cos", "cos").replace("\\tan", "tan")
    s = s.replace("^", "**").replace("{", "(").replace("}", ")")
    return s


def _to_sympy_expr(raw):
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return None
    cleaned = strip_latex_wrappers(raw).replace(",", "")
    if not cleaned or len(cleaned) > 160 or "\\" in _replace_latex_frac_sqrt(cleaned):
        return None
    conv = _replace_latex_frac_sqrt(cleaned)
    try:
        trans = standard_transformations + (implicit_multiplication_application,)
        return parse_expr(conv, local_dict={"pi": sp.pi, "e": sp.E, "sqrt": sp.sqrt, "oo": sp.oo}, transformations=trans)
    except Exception:
        return None


def try_parse_float(s):
    raw = strip_latex_wrappers(s).replace(",", "")
    if not raw:
        return None
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", raw)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        den = float(m_frac.group(3))
        return sign * float(m_frac.group(2)) / den if den != 0 else None
    m_slash = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", raw)
    if m_slash:
        den = float(m_slash.group(2))
        return float(m_slash.group(1)) / den if den != 0 else None
    try:
        return float(raw)
    except ValueError:
        pass
    m_unit = re.match(r"^(-?\d+(?:\.\d+)?)[a-zA-Z/]+$", raw)
    if m_unit:
        try:
            return float(m_unit.group(1))
        except ValueError:
            return None
    return None


def grade_math_equivalence(pred, gold, tol=1e-4):
    """Check mathematical equivalence via normalized string, unordered list, float, and SymPy."""
    if not pred or not gold:
        return False
    p_norm = strip_latex_wrappers(pred)
    g_norm = strip_latex_wrappers(gold)
    if p_norm == g_norm or p_norm.lower() == g_norm.lower():
        return True
    if "," in p_norm and "," in g_norm and not p_norm.startswith("(") and not g_norm.startswith("("):
        ps = sorted(x.strip() for x in p_norm.split(","))
        gs = sorted(x.strip() for x in g_norm.split(","))
        if ps == gs:
            return True
    pf = try_parse_float(pred)
    gf = try_parse_float(gold)
    if pf is not None and gf is not None:
        if abs(pf - gf) <= tol * max(1.0, abs(gf)):
            return True
    ep = _to_sympy_expr(pred)
    eg = _to_sympy_expr(gold)
    if ep is not None and eg is not None:
        try:
            import sympy as sp
            diff = sp.simplify(ep - eg)
            if diff == 0:
                return True
            if diff.is_number:
                val = complex(diff.evalf())
                ref = complex(eg.evalf())
                if abs(val.imag) < 1e-6 and abs(val.real) <= tol * max(1.0, abs(ref.real)):
                    return True
        except Exception:
            pass
    return False


def normalize_choice(raw):
    if not raw:
        return ""
    s = strip_latex_wrappers(raw).upper()
    m = re.match(r"^\(?([A-J1-5])\)?[\.\):]?$", s)
    if m:
        return m.group(1)
    m2 = re.search(r"\b([A-J])\b", raw.upper())
    return m2.group(1) if m2 else s[:1]


def extract_prediction(content, kind):
    boxed = extract_last_boxed(content)
    is_mcq = kind in ("mcq", "choice", "multimodal_mcq")
    if boxed is not None:
        return normalize_choice(boxed) if is_mcq else boxed
    if is_mcq:
        for pat in (
            r"(?i)(?:final\s+answer|answer|option)\s*(?:is|:)\s*\*?\*?([A-J1-5])\b",
            r"\*\*([A-J1-5])\*\*",
            r"(?:^|\n)\s*([A-J1-5])\s*[\.\)]",
        ):
            ms = re.findall(pat, content or "")
            if ms:
                return ms[-1].upper()
        return ""
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", content or "")
    return nums[-1].replace(",", "") if nums else ""


def grade_item(item, content, msg_tool_calls=None):
    """Unified pure-functional grader returning (ok: bool, pred_summary: str)."""
    kind = item.get("kind") or item.get("answer_type") or "math"
    gold = item["answer"] if "answer" in item else item.get("gold", "")
    if kind in ("bfcl_tool", "bfcl_irrelevance"):
        return ag.grade_bfcl(item, content, msg_tool_calls)
    if kind == "code_contests":
        return ag.grade_code_contests(item, content)
    if kind == "humaneval":
        return ag.grade_humaneval(item, content)
    pred = extract_prediction(content, kind)
    if kind in ("mcq", "choice", "multimodal_mcq"):
        return normalize_choice(pred) == normalize_choice(str(gold)), pred
    tol = float(item.get("tolerance", 1e-4))
    return grade_math_equivalence(pred, str(gold), tol=tol), pred


def build_openai_multimodal_messages(item, image_root, mode="base64"):
    """Build OpenAI `/v1/chat/completions` messages containing `image_url` for multimodal items."""
    rel = item.get("image_rel_path")
    if not rel:
        return item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    abs_path = rel if os.path.isabs(rel) else os.path.join(image_root, rel)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Missing multimodal image: {abs_path}")
    if mode == "base64":
        mime, _ = mimetypes.guess_type(abs_path)
        mime = mime or "image/png"
        with open(abs_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        url_val = f"data:{mime};base64,{b64}"
    else:
        url_val = f"file://{os.path.abspath(abs_path)}"
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url_val}},
                {"type": "text", "text": item["prompt"]},
            ],
        }
    ]


def run_self_tests():
    # 1. Exact & symbolic math equivalence
    assert grade_math_equivalence(r"-\frac{1}{21}", r"-1/21")
    assert grade_math_equivalence(r"\frac{\sqrt{12}}{2}", r"\sqrt{3}")
    assert grade_math_equivalence(r"\dfrac{2\pi}{4}", r"\frac{\pi}{2}")
    assert grade_math_equivalence("0.5", r"\frac{1}{2}")
    assert not grade_math_equivalence("1/3", "1/2")
    ok, pred = grade_item({"kind": "math", "answer": r"\frac{13}{32}"}, r"Therefore the value is \boxed{13/32}.")
    assert ok and pred == "13/32"

    # 2. 10-option MCQ (text & multimodal)
    ok, pred = grade_item({"kind": "multimodal_mcq", "answer": "H"}, r"Looking at the figure, the answer is \boxed{H}.")
    assert ok and pred == "H"
    ok2, _ = grade_item({"kind": "multimodal_mcq", "answer": "H"}, "Final answer: G")
    assert not ok2

    # 3. BFCL tool & irrelevance
    bfcl_item = {"kind": "bfcl_tool", "answer": [{"get_weather": {"city": ["Boston"], "unit": ["C", ""]}}]}
    ok, _ = grade_item(
        bfcl_item,
        "<tool_call><function=get_weather><parameter=city>Boston</parameter></function></tool_call>",
    )
    assert ok
    irr_item = {"kind": "bfcl_irrelevance", "answer": []}
    assert grade_item(irr_item, "I cannot answer this with the provided functions.")[0]
    assert not grade_item(irr_item, "<tool_call><function=foo></function></tool_call>")[0]

    # 4. CodeContests execution
    cc_item = {
        "kind": "code_contests",
        "test_cases": [{"input": "2 3\n", "output": "5\n"}, {"input": "10 20\n", "output": "30\n"}],
    }
    ok, msg = grade_item(cc_item, "```python\nimport sys\na,b=map(int,sys.stdin.read().split())\nprint(a+b)\n```")
    assert ok and msg == "PASS:2/2"
    ok_bad, _ = grade_item(cc_item, "```python\nprint(0)\n```")
    assert not ok_bad

    # 5. Multimodal math with tolerance
    mm_math = {"kind": "multimodal_math", "answer": r"\frac{1}{2}", "tolerance": 1e-3}
    assert grade_item(mm_math, r"The minimum length is \boxed{0.500}.")[0]

    print("SELF-TEST PASS: all 5 grader families verified (math/SymPy, MCQ-10, BFCL, CodeContests, Multimodal).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_tests()


if __name__ == "__main__":
    main()
