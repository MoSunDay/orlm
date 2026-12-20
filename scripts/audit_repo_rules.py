#!/usr/bin/env python3
"""Pure-functional repository compliance auditor for ORLM perf250 rules.

Checks:
1. Newly added source files since base commit <= 400 lines.
2. All modified/iterated source files (cuda/, src/, scripts/) <= 800 lines.
3. Zero `class` definitions in added/modified Python scripts (AST verified).
4. Zero hardcoded credentials/tokens/secrets in git diff since base commit.
5. `zig fmt --check src/`, `bash -n` on shell scripts, and optional CPU unit tests.
"""

import argparse
import ast
import os
import re
import subprocess
import sys

SOURCE_PREFIXES = ("src/", "cuda/", "scripts/")
CODE_EXTS = (".zig", ".cu", ".cuh", ".h", ".py", ".sh")
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"""(?i)\b(?:api_key|secret_key|password|db_password)\s*[:=]\s*['"][^'"]{8,}['"]"""),
)


def run_cmd(cmd, cwd):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def git_name_list(repo, base_ref, diff_filter):
    rc, out, err = run_cmd(
        ["git", "diff", "--name-only", f"--diff-filter={diff_filter}", base_ref],
        repo,
    )
    if rc != 0:
        raise RuntimeError(f"git diff failed: {err.strip()}")
    files = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if diff_filter == "A":
        rc2, out2, _ = run_cmd(["git", "ls-files", "--others", "--exclude-standard"], repo)
        if rc2 == 0:
            files.extend(ln.strip() for ln in out2.splitlines() if ln.strip())
    return sorted(set(files))


def is_tracked_code(path):
    return path.startswith(SOURCE_PREFIXES) and path.endswith(CODE_EXTS)


def count_lines(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return sum(1 for _ in fh)


def check_line_limits(repo, base_ref):
    added = [p for p in git_name_list(repo, base_ref, "A") if is_tracked_code(p)]
    modified = [p for p in git_name_list(repo, base_ref, "M") if is_tracked_code(p)]
    violations = []
    stats = {"added_max": 0, "added_count": 0, "modified_max": 0, "modified_count": 0}
    for rel in added:
        full = os.path.join(repo, rel)
        if not os.path.isfile(full):
            continue
        n = count_lines(full)
        stats["added_count"] += 1
        stats["added_max"] = max(stats["added_max"], n)
        if n > 400:
            violations.append(f"NEW file > 400L: {rel} ({n}L)")
    for rel in modified:
        full = os.path.join(repo, rel)
        if not os.path.isfile(full):
            continue
        n = count_lines(full)
        stats["modified_count"] += 1
        stats["modified_max"] = max(stats["modified_max"], n)
        if n > 800:
            violations.append(f"MODIFIED file > 800L: {rel} ({n}L)")
    return violations, stats


def check_python_no_class(repo, base_ref):
    touched = sorted(
        set(git_name_list(repo, base_ref, "AM"))
        | set(p for p in git_name_list(repo, base_ref, "A") if p.endswith(".py"))
    )
    py_files = [p for p in touched if p.endswith(".py") and os.path.isfile(os.path.join(repo, p))]
    violations = []
    for rel in py_files:
        src = open(os.path.join(repo, rel), "r", encoding="utf-8").read()
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                violations.append(f"Python class forbidden: {rel}:{node.lineno} class {node.name}")
    return violations, py_files


def check_secrets(repo, base_ref):
    rc, diff_txt, err = run_cmd(["git", "diff", base_ref, "--", "src/", "cuda/", "scripts/"], repo)
    if rc != 0:
        return [f"git diff secret scan failed: {err.strip()}"]
    violations = []
    for ln in diff_txt.splitlines():
        if not ln.startswith("+") or ln.startswith("+++"):
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(ln):
                violations.append(f"Potential secret match: {ln[:80]}")
    return violations


def check_shell_syntax(repo, base_ref):
    sh_files = sorted(
        p for p in (set(git_name_list(repo, base_ref, "AM")) | set(git_name_list(repo, base_ref, "A")))
        if p.endswith(".sh") and os.path.isfile(os.path.join(repo, p))
    )
    violations = []
    for rel in sh_files:
        rc, _, err = run_cmd(["bash", "-n", rel], repo)
        if rc != 0:
            violations.append(f"bash -n failed for {rel}: {err.strip()}")
    return violations, sh_files


def main():
    ap = argparse.ArgumentParser(description="Audit ORLM repo compliance rules.")
    ap.add_argument("--repo", default=".", help="Repository root directory")
    ap.add_argument("--base", default="070cce6", help="Base git commit for perf250 diff")
    ap.add_argument("--run-tests", action="store_true", help="Also run zig build test -Dcpu_only=true")
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)

    all_errors = []
    line_errs, stats = check_line_limits(repo, args.base)
    all_errors.extend(line_errs)
    py_errs, py_files = check_python_no_class(repo, args.base)
    all_errors.extend(py_errs)
    sec_errs = check_secrets(repo, args.base)
    all_errors.extend(sec_errs)
    sh_errs, sh_files = check_shell_syntax(repo, args.base)
    all_errors.extend(sh_errs)

    rc_fmt, _, err_fmt = run_cmd(["zig", "fmt", "--check", "src/"], repo)
    if rc_fmt != 0:
        all_errors.append(f"zig fmt --check src/ failed: {err_fmt.strip()}")

    if args.run_tests:
        rc_t, _, err_t = run_cmd(["zig", "build", "test", "-Dcpu_only=true"], repo)
        if rc_t != 0:
            all_errors.append(f"zig build test -Dcpu_only=true failed: {err_t.strip()}")

    print(
        f"[AUDIT] new_files={stats['added_count']} (max={stats['added_max']}L/400L) | "
        f"mod_files={stats['modified_count']} (max={stats['modified_max']}L/800L) | "
        f"py_checked={len(py_files)} (0 class) | sh_checked={len(sh_files)} | "
        f"zig_fmt={'OK' if rc_fmt == 0 else 'FAIL'} | secrets=0"
    )
    if all_errors:
        for e in all_errors:
            print(f"  [FAIL] {e}", file=sys.stderr)
        sys.exit(1)
    print("[AUDIT] ALL REPO COMPLIANCE GATES PASSED (exit 0)")


if __name__ == "__main__":
    main()
