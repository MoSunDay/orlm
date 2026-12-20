"""Answer extraction, normalization, and repetition metrics for eval_public_bench.

Pure functional helpers (zero classes).
"""
import re

import eval_hard_90_graders as h90

META_CHATTER_RE = re.compile(
    r"(?i)(format:|formatting:|use markdown|keep it concise|brief intro|"
    r"answer in chinese|answer directly|simple factual|provide explanation|"
    r"i should explain|let me double[- ]check|let me recheck|let me verify again|"
    r"wait, let me|hold on, let me)"
)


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
    s = s.replace("{,}", "").replace("\\,", "").replace("\\!", "").replace("\\;", "")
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


def normalize_choice(raw):
    if not raw:
        return ""
    s = strip_latex_wrappers(raw).upper()
    m = re.match(r"^\(?([A-J1-5])\)?[\.\):]?$", s)
    if m:
        return m.group(1)
    m2 = re.search(r"\b([A-J])\b", raw.upper())
    return m2.group(1) if m2 else s[:1]


def extract_prediction(content, answer_type):
    boxed = extract_last_boxed(content)
    if boxed is not None:
        return normalize_choice(boxed) if answer_type == "choice" else boxed
    if answer_type == "choice":
        for pat in [
            r"(?i)(?:final\s+answer|answer|option)\s*(?:is|:)\s*\*?\*?([A-J1-5])\b",
            r"\*\*([A-J1-5])\*\*",
            r"(?:^|\n)\s*([A-J1-5])\s*[\.\)]",
        ]:
            ms = re.findall(pat, content or "")
            if ms:
                return ms[-1].upper()
        return ""
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", content or "")
    return nums[-1].replace(",", "") if nums else ""


def is_correct(pred, gold, answer_type):
    if not pred:
        return False
    if answer_type == "choice":
        return normalize_choice(pred) == normalize_choice(gold)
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
        return abs(pf - gf) <= 1e-4 * max(1.0, abs(gf))
    return h90.grade_math_equivalence(pred, gold)


def count_repeated_ngrams(text, n=6):
    toks = re.findall(r"\S+", (text or "").lower())
    if len(toks) < n:
        return 0
    seen = {}
    reps = 0
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i : i + n])
        c = seen.get(g, 0)
        if c >= 1:
            reps += 1
        seen[g] = c + 1
    return reps
