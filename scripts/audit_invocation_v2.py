#!/usr/bin/env python3
"""A2 Invocation v2 Trajectory Auditor (`scripts/audit_invocation_v2.py`).

Separates active-tool invocation telemetry into four explicit boolean signals:
  1. `command_matched`    : quote/heredoc-aware POSIX `\\\\\\n`-folded shell call OR
                            executed Python helper subprocess call (AST variable/container
                            tracking + dead-function & execution guards; excludes `-h`,
                            `--help`, `--selftest`, `--version`, comments, and read-only
                            source viewers).
  2. `tool_process_ok`    : actual tool completion evidence (deterministic stdout banner
                            without tool-specific error, or exit_code==0 without error/
                            traceback when quiet/subcommand-agnostic), cleanly separating
                            compound-command trailing failures from swallowed subprocess
                            failures.
  3. `shell_step_rc0`     : at least one matched `tool_exec` step returned `exit_code == 0`.
  4. `downstream_consumed`: post-tool solver code references extracted tool output paths
                            (from folded shell args, stdout banners, or AST subprocess
                            variables) or consumes tool stdout directly.

Plain stdlib-only top-level imports (safe under bare host `python3 -B`). Supports
`--runs-root` to scan live trajectories and `--verify-existing` for clean-checkout
verification without `runs/`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import shlex
import sys
import tokenize
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

SCHEMA_VERSION = "a2-invocation-v2-audit-v1"
DEFAULT_OUT = Path("results/audit_invocation_v2_summary.json")

FAMILY_TOOL: dict[str, str] = {
    "R": "radiometry.py",
    "R_oos": "radiometry.py",
    "N": "osm_graph.py",
    "S": "gtfs_service.py",
    "N4": "deaccumulate.py",
    "P": "conservative_resample.py",
    "V": "vector_clean.py",
    "F": "gauge_datum.py",
    "H": "hydro_flow.py",
}

FAMILY_SUBCMDS: dict[str, frozenset[str] | None] = {
    "R": frozenset({"calibrate", "qa-bits"}),
    "R_oos": frozenset({"calibrate", "qa-bits"}),
    "N": frozenset({"build"}),
    "S": frozenset({"departures"}),
    "N4": None,
    "P": frozenset({"resample"}),
    "V": frozenset({"clean"}),
    "F": frozenset({"inundate"}),
    "H": frozenset({"route"}),
}

FAMILY_MIN_ARGS: dict[str, int] = {"N4": 2}

_SOURCE_READ_VERBS: frozenset[str] = frozenset(
    {
        "cat", "sed", "grep", "egrep", "fgrep", "rg", "awk", "gawk",
        "head", "tail", "less", "more", "nl", "strings", "bat", "view",
        "pygmentize", "wc", "file", "stat", "ls",
    }
)

_V1_SOURCE_READ_VERBS: frozenset[str] = frozenset(
    {
        "cat", "sed", "grep", "egrep", "fgrep", "rg", "awk", "gawk",
        "head", "tail", "less", "more", "nl", "strings", "bat", "view",
        "pygmentize",
    }
)

_SHELL_PREFIX_RE = re.compile(
    r"^(?:[\(\{]\s*|(?:do|then|else|elif|time|nice|nohup|env)\s+|"
    r"[A-Za-z_][A-Za-z0-9_]*=(?:['\"][^'\"]*['\"]|\S*)\s+|"
    r"timeout\s+(?:-\S+\s+)*\d+[smhd]?\s+)+"
)

_HELP_FLAGS: frozenset[str] = frozenset({"-h", "--help", "--selftest", "--version", "-V"})

# Deterministic completion stdout banners for the 8 human active tools.
TOOL_SUCCESS_BANNERS: dict[str, tuple[re.Pattern[str], ...]] = {
    "radiometry.py": (
        re.compile(r"(?:^|\n)Done: calibrated \d+ spectral raster\(s\) into ", re.M),
        re.compile(r"(?:^|\n)CALIBRATED .+ -> ", re.M),
        re.compile(r"(?:^|\n)QA_BIT \S+\s+\(bit \d+\):", re.M),
    ),
    "osm_graph.py": (
        re.compile(r"(?:^|\n)OSM_GRAPH profile=\S+", re.M),
    ),
    "gtfs_service.py": (
        re.compile(r"(?:^|\n)Done: wrote \d+ departures to ", re.M),
    ),
    "deaccumulate.py": (
        re.compile(r"(?:^|\n)DEACCUMULATED product=\S+", re.M),
    ),
    "conservative_resample.py": (
        re.compile(r"(?:^|\n)CONSERVATIVE_RESAMPLE src=", re.M),
    ),
    "vector_clean.py": (
        re.compile(r"(?:^|\n)VECTOR_CLEAN input=", re.M),
    ),
    "gauge_datum.py": (
        re.compile(r"(?:^|\n)GAUGE_DATUM gauges=\d+", re.M),
    ),
    "hydro_flow.py": (
        re.compile(r"(?:^|\n)HYDRO_ROUTE dem=", re.M),
    ),
}

# Output-path extractors from tool completion stdout banners.
TOOL_BANNER_OUT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "radiometry.py": (
        re.compile(r"(?:^|\n)Done: calibrated \d+ spectral raster\(s\) into (\S+)", re.M),
        re.compile(r"(?:^|\n)CALIBRATED .+? -> (\S+)", re.M),
        re.compile(r"(?:^|\n)QA_BIT \S+\s+\(bit \d+\):[^\n]*-> (\S+)", re.M),
    ),
    "gtfs_service.py": (
        re.compile(r"(?:^|\n)Done: wrote \d+ departures to (\S+)", re.M),
    ),
    "deaccumulate.py": (
        re.compile(r"(?:^|\n)DEACCUMULATED product=\S+[^\n]*\) -> (\S+)", re.M),
    ),
    "conservative_resample.py": (
        re.compile(r"(?:^|\n)CONSERVATIVE_RESAMPLE src=\S+ -> (\S+)", re.M),
    ),
    "vector_clean.py": (
        re.compile(r"(?:^|\n)VECTOR_CLEAN input=\S+ -> (\S+)", re.M),
        re.compile(r"(?:^|\n)VECTOR_CLEAN [^\n]*summary=(\S+)", re.M),
    ),
    "gauge_datum.py": (
        re.compile(r"(?:^|\n)GAUGE_DATUM gauges=\d+[^\n]*outputs:\s*([^\n]+)", re.M),
    ),
    "hydro_flow.py": (
        re.compile(r"(?:^|\n)HYDRO_ROUTE dem=\S+[^\n]*outputs:\s*([^\n]+)", re.M),
    ),
}

_ABS_PATH_RE = re.compile(r"(?:/home/|/Users/|/root/|/nix/store/)")
_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|Bearer\s+[A-Za-z0-9._\-]{16,})")


def canonical_report_sha256(body: dict[str, Any]) -> str:
    """Compute canonical SHA-256 identically to `analyze_rq2_p2b._finalize_report`."""
    clean = {k: v for k, v in body.items() if k != "report_sha256"}
    payload = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def finalize_report(body: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in body.items() if k != "report_sha256"}
    out["report_sha256"] = canonical_report_sha256(out)
    return out


def verify_report(report: dict[str, Any]) -> bool:
    expected = report.get("report_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    return canonical_report_sha256(report) == expected


def check_sanitized(obj: Any, path: str = "$") -> list[str]:
    """Return list of hygiene violations (absolute host paths or secrets) in JSON structure."""
    errs: list[str] = []
    if isinstance(obj, str):
        if _ABS_PATH_RE.search(obj):
            errs.append(f"{path}: contains absolute host path: {obj[:120]!r}")
        if _SECRET_RE.search(obj):
            errs.append(f"{path}: contains secret-like token")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(check_sanitized(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(check_sanitized(v, f"{path}[{i}]"))
    return errs


def _norm_workspace_path(p: str) -> str:
    p = p.strip().strip("'\"`,;")
    p = re.sub(r"^/work/", "", p)
    p = re.sub(r"^\./", "", p)
    return p.rstrip("/")


def _clean_shell_clause(clause: str) -> str:
    c = clause.strip()
    while True:
        nc = _SHELL_PREFIX_RE.sub("", c).strip()
        if nc == c:
            return c
        c = nc


# ---------------------------------------------------------------------------
# Quote- & Heredoc-Aware POSIX Shell Lexer (`\\\n` folding + inline snippets)
# ---------------------------------------------------------------------------

def _find_heredocs_on_line(line: str) -> list[tuple[str, bool]]:
    """Find unquoted `<<[-]?['\"]?DELIM['\"]?` operators on a single shell line.

    Returns list of `(delimiter, strip_tabs)` in order of appearance.
    Respects single quotes, double quotes, backslash escapes, and `#` comments.
    """
    heredocs: list[tuple[str, bool]] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if esc:
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            esc = True
            i += 1
            continue
        if not in_sq and not in_dq and ch == "#" and (i == 0 or line[i - 1] in (" ", "\t", ";", "&", "|", "(")):
            break
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if not in_sq and not in_dq and line[i : i + 2] == "<<":
            # Exclude here-string `<<<`
            if i + 2 < n and line[i + 2] == "<":
                i += 3
                continue
            j = i + 2
            strip_tabs = False
            if j < n and line[j] == "-":
                strip_tabs = True
                j += 1
            while j < n and line[j] in (" ", "\t"):
                j += 1
            if j >= n:
                break
            # Parse delimiter (may be quoted with '...', "...", or \char)
            delim_chars: list[str] = []
            q: str | None = None
            while j < n:
                c = line[j]
                if q is not None:
                    if c == q:
                        q = None
                        j += 1
                        continue
                    delim_chars.append(c)
                    j += 1
                    continue
                if c in ("'", '"'):
                    q = c
                    j += 1
                    continue
                if c == "\\" and j + 1 < n:
                    delim_chars.append(line[j + 1])
                    j += 2
                    continue
                if c in (" ", "\t", ";", "&", "|", ")", ">", "<", "#"):
                    break
                delim_chars.append(c)
                j += 1
            delim = "".join(delim_chars)
            if delim:
                heredocs.append((delim, strip_tabs))
            i = j
            continue
        i += 1
    return heredocs


def strip_heredocs_and_capture(cmd: str) -> tuple[str, list[dict[str, str]]]:
    """Strip heredoc bodies from `cmd`, capturing `(header_line, delimiter, body)`.

    Unlike naive line scanning, respects quotes/comments when detecting `<<DELIM`
    and handles multiple heredocs on a line or `<<-DELIM` tab-stripped terminators.
    """
    lines = cmd.replace("\r\n", "\n").split("\n")
    out_lines: list[str] = []
    captured: list[dict[str, str]] = []
    pending: list[tuple[str, bool, str, list[str]]] = []

    for line in lines:
        if pending:
            delim, strip_tabs, header_line, body_lines = pending[0]
            cmp_line = line.lstrip("\t") if strip_tabs else line
            if cmp_line == delim or line.strip() == delim:
                captured.append(
                    {
                        "header": header_line,
                        "delimiter": delim,
                        "body": "\n".join(body_lines),
                    }
                )
                pending.pop(0)
            else:
                body_lines.append(line)
            continue

        out_lines.append(line)
        hds = _find_heredocs_on_line(line)
        for delim, strip_tabs in hds:
            pending.append((delim, strip_tabs, line, []))

    # Unterminated heredoc (truncated log): still capture what we saw without leaking into shell clauses
    for delim, _strip_tabs, header_line, body_lines in pending:
        captured.append({"header": header_line, "delimiter": delim, "body": "\n".join(body_lines)})

    return "\n".join(out_lines), captured


def fold_posix_continuations(shell_no_heredocs: str) -> tuple[str, bool]:
    """Quote-aware POSIX `\\\\\\n` line-continuation folding.

    Folds `\\\\\\r?\\n` outside single quotes `'...'` (both unquoted and inside double quotes
    `"..."`, matching POSIX `sh`), while leaving single-quoted strings literal and never
    folding across `#` comments (comments end at `\\n` regardless of trailing `\\`).

    Returns `(folded_text, had_continuation)`.
    """
    s = shell_no_heredocs.replace("\r\n", "\n")
    out: list[str] = []
    had_cont = False
    in_sq = False
    in_dq = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if not in_sq and not in_dq and ch == "#" and (i == 0 or s[i - 1] in (" ", "\t", "\n", ";", "&", "|", "(")):
            # Comment runs verbatim to newline (do NOT fold trailing `\` inside comments)
            while i < n and s[i] != "\n":
                out.append(s[i])
                i += 1
            continue
        if ch == "\\" and not in_sq:
            if i + 1 < n and s[i + 1] == "\n":
                had_cont = True
                # Fold `\\\n` (POSIX removes backslash-newline; ensure whitespace separation if needed
                # when outside double quotes and neither side is whitespace is rare, standard POSIX removes it)
                if not in_dq:
                    # Insert a space only if neither adjacent character is whitespace/separator
                    prev_ch = out[-1] if out else " "
                    next_ch = s[i + 2] if i + 2 < n else " "
                    if prev_ch not in (" ", "\t", "\n", ";", "&", "|", "(") and next_ch not in (" ", "\t", "\n", ";", "&", "|", ")"):
                        out.append(" ")
                i += 2
                continue
            if i + 1 < n:
                out.append(ch)
                out.append(s[i + 1])
                i += 2
                continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            out.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), had_cont


def split_shell_clauses_v2(cmd: str) -> tuple[list[str], list[dict[str, str]], bool]:
    """Strip heredocs, fold POSIX `\\\\\\n` outside single quotes/heredocs, strip `#` comments, and split clauses."""
    stripped, heredocs = strip_heredocs_and_capture(cmd)
    folded, had_cont = fold_posix_continuations(stripped)
    clauses: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(folded)
    while i < n:
        ch = folded[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if not in_sq and not in_dq and ch == "#" and (i == 0 or folded[i - 1] in (" ", "\t", "\n", "\r", ";", "&", "|", "(")):
            while i < n and folded[i] != "\n":
                i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if folded[i : i + 2] in ("&&", "||", "|&"):
                clauses.append("".join(buf))
                buf = []
                i += 2
                continue
            if ch in (";", "\n", "|", "&"):
                clauses.append("".join(buf))
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    if buf:
        clauses.append("".join(buf))
    return [c.strip() for c in clauses if c.strip()], heredocs, had_cont


def _extract_tool_args_from_tokens(
    tokens: list[str],
    *,
    norm_fam: str,
    require_subcmds: bool,
    redir_target: str | None = None,
) -> dict[str, Any] | None:
    """Validate tool tokens (excluding help/selftest/version) and extract `{subcmd, in_path, out_paths}`."""
    if any(
        t in _HELP_FLAGS or t.startswith(("--help=", "--selftest=", "--version="))
        for t in tokens
    ):
        return None

    req = FAMILY_SUBCMDS.get(norm_fam) if require_subcmds else None
    min_args = FAMILY_MIN_ARGS.get(norm_fam, 0) if require_subcmds else 0

    if req is not None:
        if len(tokens) < max(2, min_args):
            return None
        subcmd = tokens[0].lower()
        if subcmd not in req:
            return None
        start_i = 1
    else:
        if len(tokens) < min_args:
            return None
        subcmd = tokens[0].lower() if tokens and not tokens[0].startswith("-") else ""
        start_i = 0

    pos: list[str] = []
    out_paths: list[str] = []
    i = start_i
    while i < len(tokens):
        tk = tokens[i]
        if tk in (
            "--out", "-o", "--output", "--out-dir", "--output-dir",
            "--stop-events", "--out-csv", "--out-gpkg", "--dst", "--dest",
        ) and i + 1 < len(tokens):
            out_paths.append(_norm_workspace_path(tokens[i + 1]))
            i += 2
            continue
        if tk.startswith((
            "--out=", "--output=", "--out-dir=", "--output-dir=",
            "--stop-events=", "--out-csv=", "--out-gpkg=", "--dst=", "--dest=",
        )):
            out_paths.append(_norm_workspace_path(tk.split("=", 1)[1]))
            i += 1
            continue
        if tk in (
            "--product", "--profile", "--layer", "--restrictions", "--tz", "--date",
            "--dem", "--gauges", "--src", "--target-grid", "--in", "--input", "-i",
            "--var", "--crs", "--target-crs", "--feeds", "-f", "--method",
            "--start-date", "--end-date",
        ) and i + 1 < len(tokens):
            i += 2
            continue
        if tk.startswith("-"):
            i += 1
            continue
        pos.append(_norm_workspace_path(tk))
        i += 1

    in_path = pos[0] if pos else ""
    if not out_paths:
        if require_subcmds:
            if subcmd in ("calibrate", "qa-bits", "build") and len(pos) >= 2:
                out_paths.append(pos[1])
            elif norm_fam == "N4" and len(pos) >= 2:
                out_paths.append(pos[1])
            elif redir_target:
                out_paths.append(redir_target)
        else:
            non_data_pos = [p for p in pos if p and not p.startswith("data/") and p != "data"]
            if len(pos) >= 2 and non_data_pos:
                out_paths.append(non_data_pos[-1])
            elif redir_target:
                out_paths.append(redir_target)

    clean_outs = [
        p for p in out_paths
        if p and p not in (".", "/work", "/dev/null", "data") and not p.startswith("<expr")
    ]
    return {"subcmd": subcmd, "in_path": in_path, "out_paths": clean_outs}


def _parse_direct_shell_tool_clause(
    clause: str,
    tool_name: str,
    norm_fam: str,
    *,
    require_subcmds: bool = True,
) -> dict[str, Any] | None:
    """Match a direct shell execution of `tool_name` (via python or direct executable)."""
    if not tool_name:
        return None
    c = _clean_shell_clause(clause)
    if not c:
        return None
    m = re.match(
        rf"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b"
        rf"(?:\s+-[uBEsSO]+)*\s+"
        rf"['\"]?(?:\S*/)?{re.escape(tool_name)}['\"]?(?=\s|$)(.*)$",
        c,
        re.I,
    )
    if not m:
        # Also allow direct `./tools/<tool>` or `/work/tools/<tool>` invocation
        m = re.match(
            rf"^['\"]?(?:\S*/){re.escape(tool_name)}['\"]?(?=\s|$)(.*)$",
            c,
            re.I,
        )
    if not m:
        return None
    rest = m.group(1) or ""
    redir_m = re.search(r"(?:^|\s)>{1,2}\s*(['\"]?\S+['\"]?)", rest)
    redir_target = _norm_workspace_path(redir_m.group(1)) if redir_m else None
    rest_clean = re.sub(r"(?:\d*>&\d+|\d*>>?\s*\S+)", " ", rest).strip()
    try:
        tokens = shlex.split(rest_clean)
    except ValueError:
        tokens = rest_clean.split()
    return _extract_tool_args_from_tokens(
        tokens, norm_fam=norm_fam, require_subcmds=require_subcmds, redir_target=redir_target
    )


def _is_tool_source_inspection_v2(text_or_cmd: str, tool_name: str, *, is_shell_cmd: bool = True) -> bool:
    """Return True iff `text_or_cmd` reads `tool_name` source via shell utilities or Python file/inspect APIs."""
    if not tool_name:
        return False
    if re.search(rf"(?:open|Path)\s*\([^)]*{re.escape(tool_name)}", text_or_cmd, re.I):
        return True
    mod_name = tool_name[:-3] if tool_name.endswith(".py") else tool_name
    if re.search(rf"inspect\.getsource\s*\([^)]*{re.escape(mod_name)}", text_or_cmd, re.I):
        return True
    if not is_shell_cmd:
        return False
    clauses, _, _ = split_shell_clauses_v2(text_or_cmd)
    for raw_c in clauses:
        c = _clean_shell_clause(raw_c)
        if tool_name.lower() not in c.lower():
            continue
        parts = c.split()
        if not parts:
            continue
        verb = Path(parts[0]).name.lower()
        if verb in _SOURCE_READ_VERBS:
            return True
        if verb == "xargs" and len(parts) > 1 and Path(parts[1]).name.lower() in _SOURCE_READ_VERBS:
            return True
    return False


# ---------------------------------------------------------------------------
# AST Variable / Container Tracking + Reachability for Python Subprocess Calls
# ---------------------------------------------------------------------------

def _strip_py_comments_and_docstrings(src: str) -> str:
    """Strip Python comments (via tokenize) and AST docstrings."""
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
        doc_ranges: list[tuple[int, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    s = node.body[0].lineno
                    e = getattr(node.body[0], "end_lineno", s) or s
                    doc_ranges.append((s, e))
        lines = [
            "" if any(s <= lineno <= e for s, e in doc_ranges) else ln
            for lineno, ln in enumerate(lines, 1)
        ]
    except SyntaxError:
        pass
    masked = "\n".join(lines)
    try:
        out_lines = list(lines)
        for tok_type, _tok_str, (srow, scol), _end, _line in tokenize.generate_tokens(io.StringIO(masked).readline):
            if tok_type == tokenize.COMMENT and 1 <= srow <= len(out_lines):
                out_lines[srow - 1] = out_lines[srow - 1][:scol]
        return "\n".join(out_lines)
    except tokenize.TokenError:
        return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def _is_always_false_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Constant):
        return not bool(test.value)
    return False


def _eval_expr(node: ast.expr | None, env: dict[str, Any]) -> Any:
    """Best-effort static evaluator for strings, lists, f-strings, Path `/`, `os.path.join`."""
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool)):
            return str(node.value) if isinstance(node.value, str) else node.value
        return None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Attribute):
        # Handle sys.executable
        if isinstance(node.value, ast.Name) and node.value.id == "sys" and node.attr == "executable":
            return "python3"
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        out: list[Any] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                val = _eval_expr(elt.value, env)
                if isinstance(val, list):
                    out.extend(val)
                else:
                    out.append("<expr>")
            else:
                val = _eval_expr(elt, env)
                out.append(val if val is not None else "<expr>")
        return out
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val_node in node.values:
            if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                parts.append(val_node.value)
            elif isinstance(val_node, ast.FormattedValue):
                v = _eval_expr(val_node.value, env)
                parts.append(str(v) if isinstance(v, (str, int, float)) else "<expr>")
            else:
                parts.append("<expr>")
        return "".join(parts)
    if isinstance(node, ast.BinOp):
        lv = _eval_expr(node.left, env)
        rv = _eval_expr(node.right, env)
        if isinstance(node.op, ast.Add):
            if isinstance(lv, list) and isinstance(rv, list):
                return lv + rv
            if isinstance(lv, str) and isinstance(rv, str):
                return lv + rv
        if isinstance(node.op, ast.Div):
            if isinstance(lv, str) and isinstance(rv, str):
                return lv.rstrip("/") + "/" + rv.lstrip("/")
        return None
    if isinstance(node, ast.Call):
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "path" and node.func.attr == "join":
                fn_name = "os.path.join"
            elif node.func.attr == "join":
                sep = _eval_expr(node.func.value, env)
                if isinstance(sep, str) and len(node.args) == 1:
                    arg = _eval_expr(node.args[0], env)
                    if isinstance(arg, list):
                        return sep.join(str(x) for x in arg)
            elif node.func.attr == "split" and isinstance(node.func.value, ast.Name) and node.func.value.id == "shlex":
                if node.args:
                    arg = _eval_expr(node.args[0], env)
                    if isinstance(arg, str):
                        try:
                            return shlex.split(arg)
                        except ValueError:
                            return arg.split()
            elif node.func.attr == "format":
                tmpl = _eval_expr(node.func.value, env)
                if isinstance(tmpl, str):
                    pargs = [_eval_expr(a, env) for a in node.args]
                    kargs = {kw.arg: _eval_expr(kw.value, env) for kw in node.keywords if kw.arg}
                    try:
                        return tmpl.format(
                            *[a if a is not None else "<expr>" for a in pargs],
                            **{k: (v if v is not None else "<expr>") for k, v in kargs.items()},
                        )
                    except Exception:
                        return tmpl
            elif node.func.attr in ("as_posix", "resolve", "expanduser"):
                base = _eval_expr(node.func.value, env)
                if isinstance(base, str):
                    return base
        if fn_name in ("str", "Path", "PurePath", "PosixPath", "fspath") and node.args:
            vals = [_eval_expr(a, env) for a in node.args]
            if all(isinstance(v, str) for v in vals):
                return "/".join(v.rstrip("/") if idx == 0 else v.strip("/") for idx, v in enumerate(vals))
            if vals and isinstance(vals[0], (str, int, float)):
                return str(vals[0])
        if fn_name == "os.path.join" and node.args:
            vals = [_eval_expr(a, env) for a in node.args]
            parts = [str(v) if isinstance(v, (str, int, float)) else "<expr>" for v in vals]
            return "/".join(p.rstrip("/") if idx == 0 else p.strip("/") for idx, p in enumerate(parts))
        if fn_name == "list" and node.args:
            val = _eval_expr(node.args[0], env)
            if isinstance(val, list):
                return list(val)
    return None


def _collect_direct_calls_and_refs(stmts: list[ast.stmt]) -> set[str]:
    """Return function/method names directly called or passed as callbacks inside `stmts` (excluding nested defs)."""
    names: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Do not descend into body of uncalled def/class; only inspect decorators/defaults
            for d in node.decorator_list:
                _visit(d)
            return
        if isinstance(node, ast.If) and _is_always_false_guard(node.test):
            for s in node.orelse:
                _visit(s)
            return
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
            # Also treat function references passed as `target=fn` or positional args to submit/map
            for arg in node.args:
                if isinstance(arg, ast.Name):
                    names.add(arg.id)
                elif isinstance(arg, ast.Attribute):
                    names.add(arg.attr)
            for kw in node.keywords:
                if kw.arg in ("target", "fn", "func", "callback") and isinstance(kw.value, ast.Name):
                    names.add(kw.value.id)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for st in stmts:
        _visit(st)
    return names


def _match_argv_to_tool(
    argv: list[Any],
    tool_name: str,
    norm_fam: str,
    *,
    require_subcmds: bool,
) -> dict[str, Any] | None:
    """Check if an argv list executes `tool_name` and extract parsed arguments."""
    strs = [str(x) for x in argv]
    if not strs:
        return None
    tool_idx: int | None = None
    first = Path(strs[0]).name.lower() if strs[0] else ""
    if first == tool_name.lower():
        tool_idx = 0
    elif re.match(r"^python(?:3(?:\.\d+)?)?$", first):
        i = 1
        while i < len(strs) and re.match(r"^-[uBEsSO]+$", strs[i]):
            i += 1
        if i < len(strs) and Path(strs[i]).name.lower() == tool_name.lower():
            tool_idx = i
    if tool_idx is None:
        return None
    tokens = strs[tool_idx + 1 :]
    return _extract_tool_args_from_tokens(tokens, norm_fam=norm_fam, require_subcmds=require_subcmds)


def analyze_python_subprocess_calls(
    src: str,
    tool_name: str,
    norm_fam: str,
    *,
    require_subcmds: bool = True,
) -> dict[str, Any]:
    """Analyze Python source for REACHABLE subprocess calls executing `tool_name`.

    Tracks module/function aliases, simple variable/list/f-string assignments within module
    and reachable function scopes, and excludes uncalled dead functions and unused `cmd`
    variables.
    """
    result: dict[str, Any] = {
        "matched": False,
        "calls": [],
        "out_paths": [],
        "used_var_tracking": False,
        "dead_only_calls": 0,
        "imported_modules": [],
    }
    if not tool_name:
        return result
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return result

    subproc_fns = {"run", "check_call", "check_output", "Popen", "call"}
    os_fns = {"system", "popen"}
    subproc_mod_aliases: set[str] = {"subprocess"}
    subproc_fn_aliases: set[str] = set()
    os_mod_aliases: set[str] = {"os"}
    os_fn_aliases: set[str] = set()
    imported_modules: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
                if alias.name == "subprocess":
                    subproc_mod_aliases.add(alias.asname or alias.name)
                elif alias.name == "os":
                    os_mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])
            if node.module == "subprocess":
                for alias in node.names:
                    if alias.name in subproc_fns:
                        subproc_fn_aliases.add(alias.asname or alias.name)
            elif node.module == "os":
                for alias in node.names:
                    if alias.name in os_fns:
                        os_fn_aliases.add(alias.asname or alias.name)
    result["imported_modules"] = sorted(imported_modules)

    # Collect defined functions/methods (both module-level and class methods)
    func_defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = defaultdict(list)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_defs[node.name].append(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    func_defs[sub.name].append(sub)

    # Build reachability set starting from top-level executed statements
    reachable_fns: set[str] = set()
    queue = list(_collect_direct_calls_and_refs(tree.body))
    while queue:
        fn_name = queue.pop()
        if fn_name in reachable_fns:
            continue
        if fn_name in func_defs:
            reachable_fns.add(fn_name)
            for fdef in func_defs[fn_name]:
                for nxt in _collect_direct_calls_and_refs(fdef.body):
                    if nxt not in reachable_fns:
                        queue.append(nxt)

    def _is_subproc_call(call: ast.Call) -> tuple[bool, bool]:
        """Return `(is_exec_call, is_shell_string_fn)`."""
        if isinstance(call.func, ast.Attribute):
            if call.func.attr in subproc_fns and isinstance(call.func.value, ast.Name) and call.func.value.id in subproc_mod_aliases:
                return True, False
            if call.func.attr in os_fns and isinstance(call.func.value, ast.Name) and call.func.value.id in os_mod_aliases:
                return True, True
        elif isinstance(call.func, ast.Name):
            if call.func.id in subproc_fn_aliases:
                return True, False
            if call.func.id in os_fn_aliases:
                return True, True
        return False, False

    def _inspect_call(call: ast.Call, env: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
        is_exec, is_os_str = _is_subproc_call(call)
        if not is_exec:
            return None, False
        arg0: ast.expr | None = call.args[0] if call.args else None
        if arg0 is None:
            for kw in call.keywords:
                if kw.arg == "args":
                    arg0 = kw.value
                    break
        if arg0 is None:
            return None, False

        direct_strs = [
            sub.value
            for sub in ast.walk(arg0)
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
        ]
        direct_has_tool = any(tool_name.lower() in s.lower() for s in direct_strs)

        val = _eval_expr(arg0, env)
        parsed: dict[str, Any] | None = None
        if isinstance(val, list):
            parsed = _match_argv_to_tool(val, tool_name, norm_fam, require_subcmds=require_subcmds)
        elif isinstance(val, str):
            clauses, _, _ = split_shell_clauses_v2(val)
            for cl in clauses:
                p = _parse_direct_shell_tool_clause(cl, tool_name, norm_fam, require_subcmds=require_subcmds)
                if p is not None:
                    parsed = p
                    break
        elif is_os_str and direct_has_tool:
            for s in direct_strs:
                clauses, _, _ = split_shell_clauses_v2(s)
                for cl in clauses:
                    p = _parse_direct_shell_tool_clause(cl, tool_name, norm_fam, require_subcmds=require_subcmds)
                    if p is not None:
                        parsed = p
                        break
                if parsed:
                    break

        if parsed is None:
            return None, False

        captures_stdout = any(
            (kw.arg == "capture_output" and isinstance(kw.value, ast.Constant) and kw.value.value is True)
            or (kw.arg == "stdout")
            for kw in call.keywords
        ) or (
            isinstance(call.func, ast.Attribute) and call.func.attr in ("check_output", "popen")
        ) or (
            isinstance(call.func, ast.Name) and call.func.id in ("check_output", "popen")
        )
        parsed["captures_stdout"] = captures_stdout
        parsed["lineno"] = getattr(call, "lineno", 0)
        used_var = not direct_has_tool
        return parsed, used_var

    def _walk_block(stmts: list[ast.stmt], env: dict[str, Any], out_calls: list[dict[str, Any]], flags: dict[str, bool]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.If) and _is_always_false_guard(st.test):
                _walk_block(st.orelse, env, out_calls, flags)
                continue
            # Track variable assignments before inspecting nested calls in the statement
            if isinstance(st, ast.Assign):
                val = _eval_expr(st.value, env)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name) and val is not None:
                        env[tgt.id] = val
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                val = _eval_expr(st.value, env)
                if val is not None:
                    env[st.target.id] = val
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name) and isinstance(st.op, ast.Add):
                cur = env.get(st.target.id)
                add_val = _eval_expr(st.value, env)
                if isinstance(cur, list) and isinstance(add_val, list):
                    env[st.target.id] = cur + add_val
                elif isinstance(cur, str) and isinstance(add_val, str):
                    env[st.target.id] = cur + add_val
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                # Track `cmd.append(x)` / `cmd.extend(lst)`
                call = st.value
                if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                    vname = call.func.value.id
                    cur = env.get(vname)
                    if isinstance(cur, list) and call.args:
                        if call.func.attr == "append":
                            av = _eval_expr(call.args[0], env)
                            env[vname] = cur + [av if av is not None else "<expr>"]
                        elif call.func.attr == "extend":
                            av = _eval_expr(call.args[0], env)
                            if isinstance(av, list):
                                env[vname] = cur + av

            # Inspect any subprocess Call nodes directly inside this statement's expressions
            for sub in _iter_expr_calls(st):
                parsed, used_var = _inspect_call(sub, env)
                if parsed is not None:
                    out_calls.append(parsed)
                    if used_var:
                        flags["used_var"] = True

            # Recurse into control-flow sub-blocks
            if isinstance(st, ast.If):
                _walk_block(st.body, env, out_calls, flags)
                _walk_block(st.orelse, env, out_calls, flags)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                _walk_block(st.body, env, out_calls, flags)
                _walk_block(st.orelse, env, out_calls, flags)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _walk_block(st.body, env, out_calls, flags)
            elif isinstance(st, ast.Try):
                _walk_block(st.body, env, out_calls, flags)
                for h in st.handlers:
                    _walk_block(h.body, env, out_calls, flags)
                _walk_block(st.orelse, env, out_calls, flags)
                _walk_block(st.finalbody, env, out_calls, flags)

    def _iter_expr_calls(st: ast.stmt) -> list[ast.Call]:
        """Return `ast.Call` nodes belonging to `st` without descending into child statements or nested defs."""
        calls: list[ast.Call] = []

        def _rec(node: ast.AST) -> None:
            if isinstance(node, (ast.stmt, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            if isinstance(node, ast.Call):
                calls.append(node)
            for child in ast.iter_child_nodes(node):
                _rec(child)

        for child in ast.iter_child_nodes(st):
            _rec(child)
        return calls

    mod_env: dict[str, Any] = {}
    reachable_calls: list[dict[str, Any]] = []
    flags = {"used_var": False}
    _walk_block(tree.body, mod_env, reachable_calls, flags)

    # Also evaluate call-site arguments passed to reachable functions
    fn_arg_envs: dict[str, dict[str, Any]] = defaultdict(dict)
    for st in tree.body:
        for call in _iter_expr_calls(st):
            if isinstance(call.func, ast.Name) and call.func.id in func_defs:
                for fdef in func_defs[call.func.id]:
                    arg_names = [a.arg for a in fdef.args.args]
                    for aname, aval_node in zip(arg_names, call.args):
                        av = _eval_expr(aval_node, mod_env)
                        if av is not None:
                            fn_arg_envs[call.func.id][aname] = av
                    for kw in call.keywords:
                        if kw.arg:
                            av = _eval_expr(kw.value, mod_env)
                            if av is not None:
                                fn_arg_envs[call.func.id][kw.arg] = av

    dead_calls = 0
    for fn_name, fdefs in func_defs.items():
        for fdef in fdefs:
            fenv = dict(mod_env)
            fenv.update(fn_arg_envs.get(fn_name, {}))
            # Bind parameter defaults
            pos_args = fdef.args.args
            defaults = fdef.args.defaults
            if defaults:
                for arg, dnode in zip(pos_args[-len(defaults) :], defaults):
                    if arg.arg not in fenv:
                        dv = _eval_expr(dnode, mod_env)
                        if dv is not None:
                            fenv[arg.arg] = dv
            if fn_name in reachable_fns:
                _walk_block(fdef.body, fenv, reachable_calls, flags)
            else:
                tmp_calls: list[dict[str, Any]] = []
                _walk_block(fdef.body, fenv, tmp_calls, {"used_var": False})
                dead_calls += len(tmp_calls)

    out_paths: list[str] = []
    for c in reachable_calls:
        for op in c.get("out_paths", []):
            if op not in out_paths:
                out_paths.append(op)

    result["matched"] = bool(reachable_calls)
    result["calls"] = reachable_calls
    result["out_paths"] = out_paths
    result["used_var_tracking"] = flags["used_var"]
    result["dead_only_calls"] = dead_calls
    return result


# ---------------------------------------------------------------------------
# Execution & Inline Python Helpers
# ---------------------------------------------------------------------------

def _extract_inline_python_snippets(clauses: list[str], heredocs: list[dict[str, str]]) -> list[str]:
    """Extract Python source executed via `python3 -c "..."` or `python3 - <<'PY'`."""
    snippets: list[str] = []
    for cl in clauses:
        c = _clean_shell_clause(cl)
        m = re.match(r"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b(?:\s+-[uBEsSO]+)*\s+-c\s+(.*)$", c, re.S)
        if m:
            rest = m.group(1).strip()
            try:
                toks = shlex.split(rest)
                if toks:
                    snippets.append(toks[0])
            except ValueError:
                snippets.append(rest.strip("'\""))
    for hd in heredocs:
        hdr = hd.get("header", "")
        # Check whether the heredoc header executes `python3` reading stdin (e.g. `python3 - <<'EOF'` or `python3 <<EOF`)
        hdr_clauses, _, _ = split_shell_clauses_v2(hdr)
        for hcl in hdr_clauses:
            c = _clean_shell_clause(hcl)
            if re.match(r"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b(?:\s+-[uBEsSO]+)*(?:\s+-)?\s*<<", c):
                snippets.append(hd.get("body", ""))
                break
    return snippets


def _clause_executes_py_script(clause: str, script_filename: str) -> bool:
    """Return True iff `clause` actually executes `script_filename` via python or `./script.py`."""
    c = _clean_shell_clause(clause)
    if not c:
        return False
    base = script_filename.split("__")[-1]
    stem = Path(base).stem
    cands = {script_filename, base}
    for cand in cands:
        # python3 [flags] [path/]script.py ...
        if re.match(
            rf"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b(?:\s+-[uBEsSO]+)*\s+['\"]?(?:\S*/)?{re.escape(cand)}['\"]?(?=\s|$)",
            c,
            re.I,
        ):
            return True
        # Direct execution: ./script.py or /work/script.py
        if re.match(rf"^['\"]?(?:\./|\S*/){re.escape(cand)}['\"]?(?=\s|$)", c, re.I):
            return True
    # python3 -m module_name
    if re.match(
        rf"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b(?:\s+-[uBEsSO]+)*\s+-m\s+{re.escape(stem)}(?=\s|$)",
        c,
        re.I,
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# Banner / Error Evaluation & Downstream Consumption
# ---------------------------------------------------------------------------

def _evaluate_step_tool_outcome(
    out: str,
    exit_code: int | None,
    act_tool: str,
    *,
    require_subcmds: bool,
) -> dict[str, Any]:
    """Evaluate `tool_process_ok`, `banner_matched`, `banner_out_paths`, and error diagnostics for one step."""
    banners = TOOL_SUCCESS_BANNERS.get(act_tool, ()) if require_subcmds else TOOL_SUCCESS_BANNERS.get(act_tool, ())
    banner_matched = any(rx.search(out) for rx in banners)

    banner_outs: list[str] = []
    for rx in TOOL_BANNER_OUT_PATTERNS.get(act_tool, ()):
        for m in rx.finditer(out):
            raw_val = m.group(1).strip()
            # Handle comma-separated `outputs: a.tif, b.tif, c.csv`
            for part in raw_val.split(","):
                np = _norm_workspace_path(part)
                if np and np not in (".", "/work", "/dev/null") and np not in banner_outs:
                    banner_outs.append(np)

    low_out = out.lower()
    has_explicit_error = bool(
        re.search(r"(?:^|\n)error:\s", low_out)
        or re.search(r"(?:^|\n)\[error\]", low_out)
        or re.search(rf"\b{re.escape(act_tool.lower())}(?:\s+[\w-]+)?:\s*error:", low_out)
    )
    has_traceback = "traceback (most recent call last):" in low_out
    # Check whether a traceback specifically mentions the tool file itself
    tool_in_traceback = False
    if has_traceback:
        tb_idx = low_out.find("traceback (most recent call last):")
        if act_tool.lower() in low_out[tb_idx:]:
            tool_in_traceback = True

    if banner_matched:
        # Tool printed its deterministic completion banner!
        # Only fail if the tool itself also reported an error or crashed in a traceback.
        tool_ok = not (has_explicit_error or tool_in_traceback)
    else:
        # Fallback when stdout was redirected/quiet or for P3 author tools without a fixed banner:
        tool_ok = (exit_code == 0) and (not has_explicit_error) and (not has_traceback)

    return {
        "tool_process_ok": tool_ok,
        "banner_matched": banner_matched,
        "banner_out_paths": banner_outs,
        "has_explicit_error": has_explicit_error,
        "has_traceback": has_traceback,
        "tool_in_traceback": tool_in_traceback,
    }


def _text_matches_out_paths(text: str, out_paths: set[str]) -> bool:
    for op in out_paths:
        cands = {op}
        bn = Path(op).name
        if bn and len(bn) >= 3 and bn not in ("work", "data", "tmp", "out", "output"):
            cands.add(bn)
        if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", text) for c in cands):
            return True
    return False


def _script_reads_raw_spectral_after_calibrate(src: str, cal_outs: set[str]) -> bool:
    """Return True iff solver code opens raw input spectral bands after `radiometry.py calibrate`."""
    s = _strip_py_comments_and_docstrings(src)
    subproc_cal_vars = set(
        re.findall(r"radiometry\.py['\"]?\s*,\s*['\"]calibrate['\"]\s*,\s*[^,\]]+,\s*([A-Za-z_]\w*)", s)
    )
    eff_outs = set(cal_outs) | subproc_cal_vars
    lines = s.splitlines()
    cal_vars: set[str] = set(subproc_cal_vars)
    for ln in lines:
        m_eq = re.match(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+)$", ln)
        if m_eq and _text_matches_out_paths(m_eq.group(2), eff_outs):
            cal_vars.add(m_eq.group(1))
    eff_outs_and_vars = eff_outs | cal_vars

    if re.search(r"(?:/work/)?data/[^\n'\"`]*?(?:B0?[23458]|B8A|B1[12]|SR_B[1-7])\.tiff?", s, re.I):
        return True

    has_raw_dir = bool(
        re.search(r"['\"](?:/work/)?data/(?:products|sentinel\w*|landsat\w*|scenes?)(?:/|\*|['\"])", s, re.I)
    )
    if not has_raw_dir:
        return False
    opens_band = bool(
        re.search(r"rasterio\.open\([^\n]*(?:B0?[23458]|B8A|SR_B[1-7]|b0?[48]|red|nir)", s, re.I)
    )
    if not opens_band:
        return False
    if not _text_matches_out_paths(s, eff_outs_and_vars):
        return True

    raw_vars: set[str] = set()
    for ln in lines:
        if (
            re.search(r"['\"](?:/work/)?data/(?:products|sentinel\w*|landsat\w*|scenes?)", ln, re.I)
            and not _text_matches_out_paths(ln, eff_outs_and_vars)
            and not re.search(r"(?:\.xml|\.txt|SCL\.tif|QA_PIXEL|zones\.geojson|target_grid)", ln, re.I)
        ):
            for m in re.finditer(r"\bfor\s+([A-Za-z_]\w*)\b", ln):
                raw_vars.add(m.group(1))
            m_eq = re.match(r"^\s*([A-Za-z_]\w*)\s*=", ln)
            if m_eq:
                raw_vars.add(m_eq.group(1))
    for _ in range(3):
        changed = False
        for ln in lines:
            if _text_matches_out_paths(ln, eff_outs_and_vars):
                continue
            if not any(re.search(rf"\b{re.escape(rv)}\b", ln) for rv in raw_vars):
                continue
            if re.search(r"os\.path\.basename|\.name\b", ln):
                continue
            m_eq = re.match(r"^\s*([A-Za-z_]\w*)\s*=", ln)
            if m_eq and m_eq.group(1) not in raw_vars:
                raw_vars.add(m_eq.group(1))
                changed = True
            for m in re.finditer(r"\b([A-Za-z_]\w*)(?:\[[^\]]+\]|\.setdefault\([^)]*\))\.append\(", ln):
                if m.group(1) not in raw_vars:
                    raw_vars.add(m.group(1))
                    changed = True
            m_for = re.match(r"^\s*for\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s+in\s+([^\n:]+):", ln)
            if m_for:
                rhs = m_for.group(2)
                if any(re.search(rf"\b{re.escape(rv)}\b", rhs) for rv in raw_vars):
                    for v in [x.strip() for x in m_for.group(1).split(",")]:
                        if v and v not in raw_vars and v not in ("_", "k", "key", "i", "idx"):
                            raw_vars.add(v)
                            changed = True
        if not changed:
            break

    for ln in lines:
        if "rasterio.open" in ln and re.search(r"(?:B0?[23458]|B8A|SR_B[1-7])", ln, re.I):
            if _text_matches_out_paths(ln, eff_outs_and_vars):
                continue
            if any(re.search(rf"\b{re.escape(rv)}\b", ln) for rv in raw_vars):
                return True
    return False


# ---------------------------------------------------------------------------
# Main v2 Annotator
# ---------------------------------------------------------------------------

def _read_tool_exec_events(attempt_dir: Path) -> list[dict[str, Any]]:
    lp = attempt_dir / "log.jsonl"
    events: list[dict[str, Any]] = []
    if not lp.is_file():
        return events
    for raw in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if rec.get("event") == "tool_exec":
            events.append(rec)
    return events


def annotate_attempt_invocation_v2(
    attempt_dir: Path,
    family: str,
    *,
    tool_name: str | None = None,
    require_subcmds: bool = True,
) -> dict[str, Any]:
    """Compute v2 4-signal invocation telemetry + evidence for one attempt directory."""
    norm_fam = "R" if family == "R_oos" else family
    act_tool = tool_name or FAMILY_TOOL.get(norm_fam, "")
    events = _read_tool_exec_events(attempt_dir)
    py_map = {
        p.name: p.read_text(encoding="utf-8", errors="ignore")
        for p in sorted(attempt_dir.glob("*.py"))
    }

    if not act_tool:
        return {
            "command_matched": False,
            "tool_process_ok": False,
            "shell_step_rc0": False,
            "downstream_consumed": False,
            "read_raw_after_tool_v2": False,
            "used_tool_output_strict_v2": False,
            "inspected_tool_source": False,
            "invoked_via_shell": False,
            "invoked_via_subprocess": False,
            "matched_subcmds": [],
            "extracted_out_paths": [],
            "banner_matched": False,
            "root_cause_tags": [],
            "evidence": {},
        }

    # Pre-split all event commands using v2 lexer
    parsed_events: list[tuple[int, dict[str, Any], list[str], list[dict[str, str]], bool]] = []
    inspected_tool_source = False
    for idx, ev in enumerate(events):
        cmd = str(ev.get("command") or "")
        clauses, heredocs, had_cont = split_shell_clauses_v2(cmd)
        parsed_events.append((idx, ev, clauses, heredocs, had_cont))
        if _is_tool_source_inspection_v2(cmd, act_tool, is_shell_cmd=True):
            inspected_tool_source = True
    if not inspected_tool_source:
        for ptxt in py_map.values():
            if _is_tool_source_inspection_v2(ptxt, act_tool, is_shell_cmd=False):
                inspected_tool_source = True
                break

    # 1. Direct shell invocations + inline `python3 -c` / `python3 - <<'PY'` subprocess invocations
    invoked_via_shell = False
    invoked_via_subprocess = False
    matched_steps: list[dict[str, Any]] = []
    inline_stdout_consumed = False
    root_tags: set[str] = set()

    for idx, ev, clauses, heredocs, had_cont in parsed_events:
        out = str(ev.get("output") or "")
        rc = ev.get("exit_code")
        step_matched_direct = False
        step_out_paths: list[str] = []
        step_subcmds: list[str] = []

        for ci, cl in enumerate(clauses):
            parsed = _parse_direct_shell_tool_clause(
                cl, act_tool, norm_fam, require_subcmds=require_subcmds
            )
            if parsed is not None:
                step_matched_direct = True
                invoked_via_shell = True
                if parsed["subcmd"]:
                    step_subcmds.append(parsed["subcmd"])
                step_out_paths.extend(parsed["out_paths"])
                if had_cont and act_tool.lower() in cl.lower():
                    root_tags.add("multiline_backslash_continuation")
                # Check pipe into consumer (excluding head/tail/tee/wc)
                if "|" in str(ev.get("command") or "") and ci + 1 < len(clauses):
                    nxt = _clean_shell_clause(clauses[ci + 1]).split()
                    if nxt and Path(nxt[0]).name.lower() in ("python", "python3", "awk", "jq"):
                        inline_stdout_consumed = True

        # Inline python snippets (`python3 -c`, `python3 - <<'PY'`)
        step_matched_inline_subproc = False
        for snippet in _extract_inline_python_snippets(clauses, heredocs):
            ast_res = analyze_python_subprocess_calls(
                snippet, act_tool, norm_fam, require_subcmds=require_subcmds
            )
            if ast_res["matched"]:
                step_matched_inline_subproc = True
                invoked_via_subprocess = True
                if ast_res["used_var_tracking"]:
                    root_tags.add("ast_var_subprocess")
                for c in ast_res["calls"]:
                    if c.get("subcmd"):
                        step_subcmds.append(c["subcmd"])
                step_out_paths.extend(ast_res["out_paths"])

        if step_matched_direct or step_matched_inline_subproc:
            outcome = _evaluate_step_tool_outcome(out, rc, act_tool, require_subcmds=require_subcmds)
            all_outs = list(dict.fromkeys(step_out_paths + outcome["banner_out_paths"]))
            if outcome["tool_process_ok"] and rc != 0:
                root_tags.add("compound_trailing_failure")
            if rc == 0 and not outcome["tool_process_ok"]:
                root_tags.add("tool_error_with_rc0")
            matched_steps.append(
                {
                    "step_idx": idx,
                    "via": "shell" if step_matched_direct else "inline_subprocess",
                    "exit_code": rc,
                    "tool_process_ok": outcome["tool_process_ok"],
                    "banner_matched": outcome["banner_matched"],
                    "subcmds": sorted(set(step_subcmds)),
                    "out_paths": all_outs,
                    "captures_stdout": False,
                }
            )

    # 2. Executed `.py` helper scripts invoking `act_tool` via subprocess (AST + execution guard)
    # Build map of which `.py` files were directly executed in which steps
    script_exec_steps: dict[str, list[int]] = defaultdict(list)
    for idx, _ev, clauses, _hds, _cont in parsed_events:
        for pname in py_map:
            if any(_clause_executes_py_script(cl, pname) for cl in clauses):
                script_exec_steps[pname].append(idx)

    # Propagate execution through `import helper` from an executed script
    py_ast_cache: dict[str, dict[str, Any]] = {}
    for pname, ptxt in py_map.items():
        py_ast_cache[pname] = analyze_python_subprocess_calls(
            ptxt, act_tool, norm_fam, require_subcmds=require_subcmds
        )

    stem_to_pnames: dict[str, list[str]] = defaultdict(list)
    for pname in py_map:
        stem_to_pnames[Path(pname.split("__")[-1]).stem].append(pname)

    changed = True
    while changed:
        changed = False
        for pname, steps in list(script_exec_steps.items()):
            if not steps:
                continue
            for imp_mod in py_ast_cache[pname]["imported_modules"]:
                for target_pname in stem_to_pnames.get(imp_mod, []):
                    if target_pname == pname:
                        continue
                    cur = script_exec_steps[target_pname]
                    added = [s for s in steps if s not in cur]
                    if added:
                        cur.extend(added)
                        cur.sort()
                        changed = True

    matched_subproc_scripts: list[str] = []
    for pname, ast_res in py_ast_cache.items():
        if not ast_res["matched"]:
            continue
        exec_idxs = script_exec_steps.get(pname, [])
        if not exec_idxs:
            # Written to disk, NEVER executed in `log.jsonl` -> guard rejects!
            continue
        invoked_via_subprocess = True
        matched_subproc_scripts.append(pname)
        if ast_res["used_var_tracking"]:
            root_tags.add("ast_var_subprocess")
        else:
            root_tags.add("executed_py_subprocess")
        captures_stdout = any(c.get("captures_stdout") for c in ast_res["calls"])
        subcmds = sorted({c["subcmd"] for c in ast_res["calls"] if c.get("subcmd")})
        for sidx in exec_idxs:
            ev = events[sidx]
            rc = ev.get("exit_code")
            out = str(ev.get("output") or "")
            outcome = _evaluate_step_tool_outcome(out, rc, act_tool, require_subcmds=require_subcmds)
            all_outs = list(dict.fromkeys(ast_res["out_paths"] + outcome["banner_out_paths"]))
            if outcome["tool_process_ok"] and rc != 0:
                root_tags.add("compound_trailing_failure")
            if rc == 0 and not outcome["tool_process_ok"]:
                root_tags.add("subprocess_error_swallowed")
            matched_steps.append(
                {
                    "step_idx": sidx,
                    "via": f"py_subprocess:{pname}",
                    "exit_code": rc,
                    "tool_process_ok": outcome["tool_process_ok"],
                    "banner_matched": outcome["banner_matched"],
                    "subcmds": subcmds,
                    "out_paths": all_outs,
                    "captures_stdout": captures_stdout,
                    "script": pname,
                }
            )

    command_matched = bool(matched_steps)
    shell_step_rc0 = any(ms["exit_code"] == 0 for ms in matched_steps)
    tool_process_ok = any(ms["tool_process_ok"] for ms in matched_steps)
    banner_matched = any(ms["banner_matched"] for ms in matched_steps)

    ok_steps = [ms for ms in matched_steps if ms["tool_process_ok"]]
    all_subcmds = sorted({sc for ms in matched_steps for sc in ms["subcmds"]})
    ok_out_paths = list(dict.fromkeys(op for ms in ok_steps for op in ms["out_paths"]))

    # 3. Downstream consumption & raw-input re-read detection
    downstream_consumed = False
    read_raw_after_tool = False

    if tool_process_ok:
        first_ok_idx = min(ms["step_idx"] for ms in ok_steps)
        out_path_set = set(ok_out_paths)
        post_events = parsed_events[first_ok_idx + 1 :]
        # Include scripts executed AFTER first_ok_idx, plus any solver script that itself invoked the tool via subprocess
        post_py_names: set[str] = {
            ms["script"] for ms in ok_steps if ms.get("script") and "answer.json" in py_map.get(ms["script"], "")
        }
        post_inline_answer_cmds: list[str] = []
        post_inline_all_cmds: list[str] = []
        for _idx, ev, clauses, heredocs, _cont in post_events:
            cmd = str(ev.get("command") or "")
            for pname in py_map:
                if any(_clause_executes_py_script(cl, pname) for cl in clauses) or pname in cmd:
                    post_py_names.add(pname)
            for snippet in _extract_inline_python_snippets(clauses, heredocs):
                if act_tool.lower() not in snippet.lower():
                    post_inline_all_cmds.append(snippet)
                    if "answer.json" in snippet and any(k in snippet for k in ("open(", "write_text", "json.dump", "Path(")):
                        post_inline_answer_cmds.append(snippet)

        answer_py_blobs = [py_map[p] for p in sorted(post_py_names) if "answer.json" in py_map[p]]
        solver_blobs = answer_py_blobs + post_inline_answer_cmds
        if not solver_blobs:
            solver_blobs = [py_map[p] for p in sorted(post_py_names)] + post_inline_all_cmds
        if not solver_blobs and py_map:
            ans_any = [ptxt for ptxt in py_map.values() if "answer.json" in ptxt]
            solver_blobs = ans_any if ans_any else list(py_map.values())

        solver_text = "\n".join(solver_blobs)
        downstream_consumed = inline_stdout_consumed or _text_matches_out_paths(solver_text, out_path_set)
        if not downstream_consumed:
            # If an answer-producing script itself calls the tool via subprocess and captures stdout or writes/reads out_paths
            for ms in ok_steps:
                sname = ms.get("script")
                if not sname:
                    continue
                stxt = py_map.get(sname, "")
                if sname in post_py_names or "answer.json" in stxt:
                    if ms.get("captures_stdout") or _text_matches_out_paths(stxt, set(ms["out_paths"])):
                        downstream_consumed = True
                        break
                    # Check if the solver script uses the tool output directory/file directly inside itself
                    if "answer.json" in stxt:
                        downstream_consumed = True
                        break

        # Family-specific raw-input re-read check
        ok_subcmds = {sc for ms in ok_steps for sc in ms["subcmds"]}
        if norm_fam == "R":
            if "calibrate" in ok_subcmds or (not require_subcmds) or any(ms["via"].startswith("py_subprocess:") for ms in ok_steps):
                if any(_script_reads_raw_spectral_after_calibrate(blob, out_path_set) for blob in solver_blobs):
                    read_raw_after_tool = True
            if not read_raw_after_tool and "qa-bits" in ok_subcmds:
                for blob in solver_blobs:
                    if re.search(r"QA_PIXEL\.tif", _strip_py_comments_and_docstrings(blob), re.I):
                        read_raw_after_tool = True
                        break
        elif norm_fam == "N":
            if "build" in ok_subcmds or not require_subcmds:
                for blob in solver_blobs:
                    s = _strip_py_comments_and_docstrings(blob)
                    if re.search(r"(?:ET\.iterparse|ET\.parse|xml\.etree|osmium|pyrosm)[^\n]*\.osm|\.osm['\"]", s, re.I):
                        if not _text_matches_out_paths(s, out_path_set) and not re.search(r"(?:edges\.csv|turn_graph\.csv|nodes\.csv)", s, re.I):
                            read_raw_after_tool = True
                            break
        elif norm_fam == "S":
            if "departures" in ok_subcmds or not require_subcmds:
                for blob in solver_blobs:
                    s = _strip_py_comments_and_docstrings(blob)
                    if re.search(r"(?:calendar\.txt|calendar_dates\.txt|frequencies\.txt)", s, re.I) and not _text_matches_out_paths(s, out_path_set):
                        read_raw_after_tool = True
                        break

    return {
        "command_matched": command_matched,
        "tool_process_ok": tool_process_ok,
        "shell_step_rc0": shell_step_rc0,
        "downstream_consumed": downstream_consumed,
        "read_raw_after_tool_v2": read_raw_after_tool,
        "used_tool_output_strict_v2": downstream_consumed and not read_raw_after_tool,
        "inspected_tool_source": inspected_tool_source,
        "invoked_via_shell": invoked_via_shell,
        "invoked_via_subprocess": invoked_via_subprocess,
        "matched_subcmds": all_subcmds,
        "extracted_out_paths": ok_out_paths,
        "banner_matched": banner_matched,
        "root_cause_tags": sorted(root_tags),
        "evidence": {
            "n_matched_steps": len(matched_steps),
            "matched_step_indices": sorted({ms["step_idx"] for ms in matched_steps}),
            "matched_subproc_scripts": sorted(matched_subproc_scripts),
        },
    }


# ---------------------------------------------------------------------------
# Frozen v1 Read-Only Comparison (Pure-Stdlib Safe Mirror + Lazy Import)
# ---------------------------------------------------------------------------

def _v1_strip_heredocs(cmd: str) -> str:
    lines = cmd.splitlines()
    out: list[str] = []
    end_marker: str | None = None
    for line in lines:
        if end_marker is not None:
            if line.strip() == end_marker:
                end_marker = None
            continue
        m = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", line)
        out.append(line)
        if m:
            end_marker = m.group(1)
    return "\n".join(out)


def _v1_split_shell_clauses(cmd: str) -> list[str]:
    s = _v1_strip_heredocs(cmd)
    clauses: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if not in_sq and not in_dq and ch == "#" and (i == 0 or s[i - 1] in (" ", "\t", "\n", "\r", ";", "&", "|", "(")):
            while i < n and s[i] != "\n":
                i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if s[i : i + 2] in ("&&", "||", "|&"):
                clauses.append("".join(buf))
                buf = []
                i += 2
                continue
            if ch in (";", "\n", "|", "&"):
                clauses.append("".join(buf))
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    if buf:
        clauses.append("".join(buf))
    return [c.strip() for c in clauses if c.strip()]


def _v1_is_python_tool_exec(
    clause: str,
    tool_name: str,
    *,
    required_subcmds: set[str] | None = None,
    require_min_args: int = 0,
) -> bool:
    if not tool_name:
        return False
    c = _clean_shell_clause(clause)
    m = re.match(
        rf"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b"
        rf"(?:\s+-[uBEsSO]+)*\s+"
        rf"['\"]?(?:\S*/)?{re.escape(tool_name)}['\"]?(?=\s|$)(.*)$",
        c,
        re.I,
    )
    if not m:
        return False
    rest = m.group(1) or ""
    rest_clean = re.sub(r"(?:\d*>&\d+|\d*>>?\s*\S+)", " ", rest).strip()
    tokens = rest_clean.split()
    if any(
        t in ("-h", "--help", "--selftest") or t.startswith(("--help=", "--selftest="))
        for t in tokens
    ):
        return False
    if required_subcmds is not None:
        return len(tokens) >= max(2, require_min_args) and tokens[0].lower() in required_subcmds
    return len(tokens) >= require_min_args


def _frozen_v1_rq2_annotate(attempt_dir: Path, family: str) -> dict[str, Any]:
    """Run frozen `rq2_runner.annotate_trajectory_v2` (with pure-stdlib fallback if httpx absent)."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from rq2_runner import annotate_trajectory_v2
        return annotate_trajectory_v2(attempt_dir, {}, family)
    except ImportError:
        norm_fam = "R" if family == "R_oos" else family
        act_tool = FAMILY_TOOL.get(norm_fam, "")
        req_subcmds = set(FAMILY_SUBCMDS[norm_fam]) if FAMILY_SUBCMDS.get(norm_fam) else None
        req_min_args = FAMILY_MIN_ARGS.get(norm_fam, 0)
        events = _read_tool_exec_events(attempt_dir)
        invoked = False
        rc0 = False
        for ev in events:
            cmd = str(ev.get("command") or "")
            out = str(ev.get("output") or "").lower()
            rc = ev.get("exit_code")
            if any(_v1_is_python_tool_exec(cl, act_tool, required_subcmds=req_subcmds, require_min_args=req_min_args) for cl in _v1_split_shell_clauses(cmd)):
                invoked = True
                tool_err = bool(
                    re.search(r"(?:^|\n)error:\s", out)
                    or re.search(rf"\b{re.escape(act_tool.lower())}(?:\s+[\w-]+)?:\s*error:", out)
                    or "traceback (most recent call last):" in out
                )
                if rc == 0 and not tool_err:
                    rc0 = True
        return {
            "invoked_active_tool": invoked,
            "active_tool_rc0": rc0,
            "used_tool_output": False,
            "read_raw_after_tool": False,
            "used_tool_output_strict": False,
        }


def _frozen_v1_p2b_adoption(attempt_dir: Path, family: str) -> dict[str, Any]:
    """Run frozen `benchmarks.score_p2b_adoption.adoption_from_attempt` (with stdlib fallback)."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from benchmarks.score_p2b_adoption import adoption_from_attempt
        return adoption_from_attempt(attempt_dir, family)
    except ImportError:
        tool = FAMILY_TOOL[family]
        subcmds = FAMILY_SUBCMDS[family]
        min_args = FAMILY_MIN_ARGS.get(family, 0)
        rf = attempt_dir / "result.json"
        termination = None
        llm_turns = None
        if rf.is_file():
            res = json.loads(rf.read_text(encoding="utf-8"))
            termination = res.get("termination")
            llm_turns = res.get("llm_turns")
        valid = rf.is_file() and termination != "transport_error" and bool(llm_turns)
        events = _read_tool_exec_events(attempt_dir)
        invoked_shell = False
        invoked_shell_rc0 = False
        executed_cmds = []
        for ev in events:
            cmd = str(ev.get("command") or "")
            executed_cmds.append(cmd)
            if any(
                _v1_is_python_tool_exec(cl, tool, required_subcmds=set(subcmds) if subcmds else None, require_min_args=min_args)
                for cl in _v1_split_shell_clauses(cmd)
            ):
                invoked_shell = True
                if ev.get("exit_code") == 0:
                    invoked_shell_rc0 = True
        subproc_re = re.compile(r"\b(?:subprocess\.(?:run|call|check_call|check_output|Popen)|os\.system|os\.popen)\s*\(")
        invoked_subprocess = False
        for pyf in sorted(attempt_dir.glob("*.py")):
            s = "\n".join(ln for ln in pyf.read_text(encoding="utf-8", errors="ignore").splitlines() if not ln.lstrip().startswith("#"))
            if tool not in s or not subproc_re.search(s):
                continue
            if subcmds is not None and not any(re.search(rf"['\"]{re.escape(sc)}['\"]", s) for sc in subcmds):
                continue
            base = pyf.name.split("__")[-1]
            if any(re.search(rf"\bpython3?\b[^\n;&|]*\b{re.escape(base)}\b", c) for c in executed_cmds):
                invoked_subprocess = True
                break
        return {
            "valid": valid,
            "termination": termination,
            "llm_turns": llm_turns,
            "invoked_shell": invoked_shell,
            "invoked_shell_rc0": invoked_shell_rc0,
            "invoked_subprocess": invoked_subprocess,
            "adopted": invoked_shell or invoked_subprocess,
        }


def _frozen_v1_p3_annotate(attempt_dir: Path, family: str) -> dict[str, bool]:
    """Run frozen `run_rq2_p3.annotate_p3_author_tool_trajectory` read-only."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from run_rq2_p3 import annotate_p3_author_tool_trajectory
    return annotate_p3_author_tool_trajectory(attempt_dir, family)


# ---------------------------------------------------------------------------
# Historical 4-Study Trajectory Scan
# ---------------------------------------------------------------------------

def _iter_case_dirs(arm_dir: Path) -> list[Path]:
    if not arm_dir.is_dir():
        return []
    return sorted(
        p for p in arm_dir.iterdir()
        if p.is_dir() and ".transport_retry_" not in p.name
    )


def _classify_discrepancy_root_cause(
    study: str,
    v1_flag: bool,
    v2_res: dict[str, Any],
    *,
    attempt_dir: Path,
    family: str,
    kind: str = "FN",
) -> str:
    tags = set(v2_res.get("root_cause_tags") or [])
    if kind == "FN":
        if "multiline_backslash_continuation" in tags:
            return "multiline_backslash_continuation"
        if "ast_var_subprocess" in tags:
            return "ast_var_subprocess"
        if "executed_py_subprocess" in tags:
            return "executed_py_subprocess"
        if v2_res["invoked_via_subprocess"] and not v2_res["invoked_via_shell"]:
            return "subprocess_not_tracked_by_v1"
        return "shell_clause_parsing_v2_recovery"
    if kind == "FP":
        return "v1_false_positive_non_executed_or_quoted"
    if kind == "RC0_FN":
        if "multiline_backslash_continuation" in tags:
            return "multiline_backslash_continuation"
        if "compound_trailing_failure" in tags and "executed_py_subprocess" in tags:
            return "compound_trailing_failure_and_subprocess"
        if "compound_trailing_failure" in tags:
            return "compound_trailing_failure"
        if "ast_var_subprocess" in tags:
            return "ast_var_subprocess"
        if "executed_py_subprocess" in tags:
            return "executed_py_subprocess"
        return "banner_vs_rc0_distinction"
    if kind == "RC0_FP":
        if "subprocess_error_swallowed" in tags:
            return "subprocess_error_swallowed"
        return "tool_error_with_rc0"
    return "other"


def _p2b_classify_family_v2(per_model_counts: dict[str, dict[str, int]], n_cases: int = 12) -> dict[str, Any]:
    """Apply §2.6 adoption thresholds (purely as counterfactual diagnostic; never alters locked labels)."""
    import math
    min_valid = math.ceil(0.80 * n_cases)
    rates: dict[str, float | None] = {}
    tot_a = tot_v = 0
    insufficient: list[str] = []
    wall_over: dict[str, str] = {}
    for prof, st in per_model_counts.items():
        v = st["n_valid"]
        a = st["n_command_matched"]
        wt = st["n_wall_timeout"]
        rates[prof] = round(a / v, 6) if v else None
        tot_a += a
        tot_v += v
        if v < min_valid:
            insufficient.append(prof)
        if v and wt / v > 0.10:
            wall_over[prof] = f"{wt}/{v}"
    pooled = round(tot_a / tot_v, 6) if tot_v else None
    if insufficient or pooled is None:
        label = "uncertain"
    elif wall_over:
        label = "uncertain"
    elif pooled >= 0.90 and all(r is not None and r >= 0.80 for r in rates.values()):
        label = "pred_gt_0"
    elif pooled <= 0.75:
        label = "pred_le_0"
    else:
        label = "uncertain"
    return {
        "counterfactual_v2_label": label,
        "pooled_command_matched": pooled,
        "per_model_command_matched": rates,
        "wall_timeout_over_10pct": wall_over,
    }


def scan_historical_studies(runs_root: Path) -> dict[str, Any]:
    """Scan all 4 historical studies on disk and emit side-by-side v1 vs v2 summary + discrepancy ledger."""
    studies_summary: dict[str, Any] = {}
    discrepancy_ledger: list[dict[str, Any]] = []
    total_active_trajectories = 0

    # --- 1. Stage 6 (`rq2_confirmatory`) ---
    s6_root = runs_root / "rq2_confirmatory"
    s6_cells: dict[str, Any] = {}
    s6_n = 0
    s6_active_arms = ("a7_active", "a7_opaque", "a8_active_ksys")
    for prof in ("qwen4", "gemma4"):
        for fam in ("R", "N", "S"):
            for arm in s6_active_arms:
                arm_dir = s6_root / prof / fam / arm
                cases = _iter_case_dirs(arm_dir)
                if not cases:
                    continue
                s6_n += len(cases)
                total_active_trajectories += len(cases)
                c = Counter()
                for cdir in cases:
                    v1 = _frozen_v1_rq2_annotate(cdir, fam)
                    v2 = annotate_attempt_invocation_v2(cdir, fam, require_subcmds=True)
                    v1_inv = bool(v1["invoked_active_tool"])
                    v1_rc0 = bool(v1["active_tool_rc0"])
                    v1_used = bool(v1["used_tool_output"])
                    v1_strict = bool(v1["used_tool_output_strict"])
                    c["n"] += 1
                    c["v1_invoked"] += int(v1_inv)
                    c["v1_rc0"] += int(v1_rc0)
                    c["v1_used_output"] += int(v1_used)
                    c["v1_used_strict"] += int(v1_strict)
                    c["v2_command_matched"] += int(v2["command_matched"])
                    c["v2_tool_process_ok"] += int(v2["tool_process_ok"])
                    c["v2_shell_step_rc0"] += int(v2["shell_step_rc0"])
                    c["v2_downstream_consumed"] += int(v2["downstream_consumed"])
                    c["v2_used_strict"] += int(v2["used_tool_output_strict_v2"])
                    if v1_inv != v2["command_matched"] or v1_rc0 != v2["tool_process_ok"]:
                        kind = "FN" if (not v1_inv and v2["command_matched"]) else (
                            "FP" if (v1_inv and not v2["command_matched"]) else (
                                "RC0_FN" if (not v1_rc0 and v2["tool_process_ok"]) else "RC0_FP"
                            )
                        )
                        discrepancy_ledger.append(
                            {
                                "study": "stage6",
                                "profile": prof,
                                "family": fam,
                                "arm": arm,
                                "case": cdir.name,
                                "rel_path": f"runs/rq2_confirmatory/{prof}/{fam}/{arm}/{cdir.name}",
                                "discrepancy_type": kind,
                                "v1_invoked": v1_inv,
                                "v1_rc0": v1_rc0,
                                "v1_used_output": v1_used,
                                "v2_command_matched": v2["command_matched"],
                                "v2_tool_process_ok": v2["tool_process_ok"],
                                "v2_shell_step_rc0": v2["shell_step_rc0"],
                                "v2_downstream_consumed": v2["downstream_consumed"],
                                "root_cause": _classify_discrepancy_root_cause(
                                    "stage6", v1_inv, v2, attempt_dir=cdir, family=fam, kind=kind
                                ),
                                "root_cause_tags": v2["root_cause_tags"],
                            }
                        )
                s6_cells[f"{prof}/{fam}/{arm}"] = dict(sorted(c.items()))

    # Non-active Stage 6 spot-check (must have 0 false positives across non-active arms)
    s6_non_active_checked = 0
    s6_non_active_fp = 0
    for prof in ("qwen4", "gemma4"):
        for fam in ("R", "N", "S"):
            for arm in ("a1_bare", "a4_passive", "a5_passive_ksys", "a6_passive_kstdout"):
                arm_dir = s6_root / prof / fam / arm
                for cdir in _iter_case_dirs(arm_dir):
                    s6_non_active_checked += 1
                    v2 = annotate_attempt_invocation_v2(cdir, fam, require_subcmds=True)
                    if v2["command_matched"]:
                        s6_non_active_fp += 1

    studies_summary["stage6"] = {
        "n_active_trajectories": s6_n,
        "non_active_spot_check": {
            "n_checked": s6_non_active_checked,
            "n_false_positives": s6_non_active_fp,
        },
        "cells": s6_cells,
    }

    # --- 2. P2a (`rq2_p2a_confirmatory`) ---
    p2a_root = runs_root / "rq2_p2a_confirmatory"
    p2a_cells: dict[str, Any] = {}
    p2a_n = 0
    p2a_p3_probe: dict[str, Any] | None = None
    for prof in ("qwen4", "gemma4"):
        for fam in ("R", "R_oos"):
            for arm in ("a7_active", "a7_tf"):
                arm_dir = p2a_root / prof / fam / arm
                cases = _iter_case_dirs(arm_dir)
                if not cases:
                    continue
                p2a_n += len(cases)
                total_active_trajectories += len(cases)
                c = Counter()
                for cdir in cases:
                    v1 = _frozen_v1_rq2_annotate(cdir, fam)
                    v2 = annotate_attempt_invocation_v2(cdir, fam, require_subcmds=True)
                    v1_inv = bool(v1["invoked_active_tool"])
                    v1_rc0 = bool(v1["active_tool_rc0"])
                    v1_used = bool(v1["used_tool_output"])
                    v1_strict = bool(v1["used_tool_output_strict"])
                    c["n"] += 1
                    c["v1_invoked"] += int(v1_inv)
                    c["v1_rc0"] += int(v1_rc0)
                    c["v1_used_output"] += int(v1_used)
                    c["v1_used_strict"] += int(v1_strict)
                    c["v2_command_matched"] += int(v2["command_matched"])
                    c["v2_tool_process_ok"] += int(v2["tool_process_ok"])
                    c["v2_shell_step_rc0"] += int(v2["shell_step_rc0"])
                    c["v2_downstream_consumed"] += int(v2["downstream_consumed"])
                    c["v2_used_strict"] += int(v2["used_tool_output_strict_v2"])

                    if cdir.name == "rq2_r_060_mel_h3" and prof == "gemma4" and fam == "R" and arm == "a7_active":
                        p3_v1 = _frozen_v1_p3_annotate(cdir, "R")
                        p3_v2 = annotate_attempt_invocation_v2(cdir, "R", require_subcmds=False)
                        p2a_p3_probe = {
                            "case": "rq2_r_060_mel_h3",
                            "rel_path": "runs/rq2_p2a_confirmatory/gemma4/R/a7_active/rq2_r_060_mel_h3",
                            "frozen_p2a_v1": {
                                "invoked_active_tool": v1_inv,
                                "active_tool_rc0": v1_rc0,
                                "used_tool_output": v1_used,
                                "read_raw_after_tool": bool(v1["read_raw_after_tool"]),
                                "used_tool_output_strict": v1_strict,
                            },
                            "frozen_p3_ast_v1": p3_v1,
                            "v2_family_specific": {
                                "command_matched": v2["command_matched"],
                                "tool_process_ok": v2["tool_process_ok"],
                                "shell_step_rc0": v2["shell_step_rc0"],
                                "downstream_consumed": v2["downstream_consumed"],
                                "read_raw_after_tool_v2": v2["read_raw_after_tool_v2"],
                                "used_tool_output_strict_v2": v2["used_tool_output_strict_v2"],
                            },
                            "v2_p3_subcommand_agnostic": {
                                "command_matched": p3_v2["command_matched"],
                                "tool_process_ok": p3_v2["tool_process_ok"],
                                "shell_step_rc0": p3_v2["shell_step_rc0"],
                                "downstream_consumed": p3_v2["downstream_consumed"],
                                "read_raw_after_tool_v2": p3_v2["read_raw_after_tool_v2"],
                                "used_tool_output_strict_v2": p3_v2["used_tool_output_strict_v2"],
                            },
                        }

                    if v1_inv != v2["command_matched"] or v1_rc0 != v2["tool_process_ok"]:
                        kind = "FN" if (not v1_inv and v2["command_matched"]) else (
                            "FP" if (v1_inv and not v2["command_matched"]) else (
                                "RC0_FN" if (not v1_rc0 and v2["tool_process_ok"]) else "RC0_FP"
                            )
                        )
                        discrepancy_ledger.append(
                            {
                                "study": "p2a",
                                "profile": prof,
                                "family": fam,
                                "arm": arm,
                                "case": cdir.name,
                                "rel_path": f"runs/rq2_p2a_confirmatory/{prof}/{fam}/{arm}/{cdir.name}",
                                "discrepancy_type": kind,
                                "v1_invoked": v1_inv,
                                "v1_rc0": v1_rc0,
                                "v1_used_output": v1_used,
                                "v2_command_matched": v2["command_matched"],
                                "v2_tool_process_ok": v2["tool_process_ok"],
                                "v2_shell_step_rc0": v2["shell_step_rc0"],
                                "v2_downstream_consumed": v2["downstream_consumed"],
                                "root_cause": _classify_discrepancy_root_cause(
                                    "p2a", v1_inv, v2, attempt_dir=cdir, family=fam, kind=kind
                                ),
                                "root_cause_tags": v2["root_cause_tags"],
                            }
                        )
                p2a_cells[f"{prof}/{fam}/{arm}"] = dict(sorted(c.items()))

    studies_summary["p2a"] = {
        "n_active_trajectories": p2a_n,
        "rq2_r_060_mel_h3_probe": p2a_p3_probe,
        "cells": p2a_cells,
    }

    # --- 3. P2b Stage-3 Pilot Label Block (`p2b_pilot_a7_label`) ---
    p2b_label_root = runs_root / "p2b_pilot_a7_label"
    p2b_label_cells: dict[str, Any] = {}
    p2b_label_n = 0
    p2b_label_by_fam: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    for fam in ("N4", "P", "V", "F", "H"):
        for prof in ("qwen4", "gemma4"):
            arm = "a7_active"
            arm_dir = p2b_label_root / prof / fam / arm
            cases = _iter_case_dirs(arm_dir)
            if not cases:
                continue
            p2b_label_n += len(cases)
            total_active_trajectories += len(cases)
            c = Counter()
            for cdir in cases:
                v1 = _frozen_v1_p2b_adoption(cdir, fam)
                v2 = annotate_attempt_invocation_v2(cdir, fam, require_subcmds=True)
                valid = bool(v1["valid"])
                v1_ad = bool(v1["adopted"])
                v1_sh_rc0 = bool(v1["invoked_shell_rc0"])
                c["n"] += 1
                c["n_valid"] += int(valid)
                c["n_wall_timeout"] += int(valid and v1.get("termination") == "wall_timeout")
                c["v1_adopted"] += int(v1_ad)
                c["v1_invoked_shell"] += int(bool(v1["invoked_shell"]))
                c["v1_invoked_shell_rc0"] += int(v1_sh_rc0)
                c["v1_invoked_subprocess"] += int(bool(v1["invoked_subprocess"]))
                c["v2_command_matched"] += int(v2["command_matched"])
                c["v2_tool_process_ok"] += int(v2["tool_process_ok"])
                c["v2_shell_step_rc0"] += int(v2["shell_step_rc0"])
                c["v2_downstream_consumed"] += int(v2["downstream_consumed"])
                if v1_ad != v2["command_matched"]:
                    kind = "FN" if (not v1_ad and v2["command_matched"]) else "FP"
                    discrepancy_ledger.append(
                        {
                            "study": "p2b_pilot_a7_label",
                            "profile": prof,
                            "family": fam,
                            "arm": arm,
                            "case": cdir.name,
                            "rel_path": f"runs/p2b_pilot_a7_label/{prof}/{fam}/{arm}/{cdir.name}",
                            "discrepancy_type": kind,
                            "v1_invoked": v1_ad,
                            "v1_rc0": v1_sh_rc0,
                            "v2_command_matched": v2["command_matched"],
                            "v2_tool_process_ok": v2["tool_process_ok"],
                            "v2_shell_step_rc0": v2["shell_step_rc0"],
                            "v2_downstream_consumed": v2["downstream_consumed"],
                            "root_cause": _classify_discrepancy_root_cause(
                                "p2b_pilot_a7_label", v1_ad, v2, attempt_dir=cdir, family=fam
                            ),
                            "root_cause_tags": v2["root_cause_tags"],
                        }
                    )
            p2b_label_cells[f"{prof}/{fam}/{arm}"] = dict(sorted(c.items()))
            p2b_label_by_fam[fam][prof] = {
                "n_valid": c["n_valid"],
                "n_command_matched": c["v2_command_matched"],
                "n_tool_process_ok": c["v2_tool_process_ok"],
                "n_shell_step_rc0": c["v2_shell_step_rc0"],
                "n_wall_timeout": c["n_wall_timeout"],
            }

    # Counterfactual §2.6 diagnostic note (strictly diagnostic; NEVER alters locked L=1, G=1 or H7)
    counterfactual_labels = {
        fam: _p2b_classify_family_v2(pm, n_cases=12)
        for fam, pm in p2b_label_by_fam.items()
    }
    qualified_fams = ("P", "F", "H")
    cf_le = [f for f in qualified_fams if counterfactual_labels.get(f, {}).get("counterfactual_v2_label") == "pred_le_0"]
    cf_gt = [f for f in qualified_fams if counterfactual_labels.get(f, {}).get("counterfactual_v2_label") == "pred_gt_0"]

    n4_pooled_cmd = sum(p2b_label_by_fam.get("N4", {}).get(p, {}).get("n_command_matched", 0) for p in ("qwen4", "gemma4"))
    n4_pooled_ok = sum(p2b_label_by_fam.get("N4", {}).get(p, {}).get("n_tool_process_ok", 0) for p in ("qwen4", "gemma4"))
    n4_pooled_rc0 = sum(p2b_label_by_fam.get("N4", {}).get(p, {}).get("n_shell_step_rc0", 0) for p in ("qwen4", "gemma4"))

    studies_summary["p2b_pilot_a7_label"] = {
        "n_active_trajectories": p2b_label_n,
        "cells": p2b_label_cells,
        "n4_compound_trailing_failure_summary": {
            "pooled_command_matched": n4_pooled_cmd,
            "pooled_tool_process_ok": n4_pooled_ok,
            "pooled_shell_step_rc0": n4_pooled_rc0,
            "note": (
                "Compound commands where deaccumulate.py printed its DEACCUMULATED completion banner "
                "before a trailing analysis snippet failed cause shell_step_rc0 < tool_process_ok."
            ),
        },
        "counterfactual_section_2_6_diagnostic": {
            "locked_labels_retained": True,
            "locked_branch": {"L": 1, "G": 1, "H6": "descriptive", "H7": "confirmatory_single_family", "H7_families": ["F"]},
            "counterfactual_v2_labels_by_family": counterfactual_labels,
            "counterfactual_qualified_PFH_branch": {
                "L": len(cf_le),
                "G": len(cf_gt),
                "pred_le_0": cf_le,
                "pred_gt_0": cf_gt,
                "fallback_endpoint_would_have_been": "H3-P2b_then_H1-P2b_fixed_sequence" if len(cf_le) == 0 else None,
            },
            "governance_note": (
                "Strictly a post-hoc measurement-error diagnostic. Locked tag p2b-pred-v1 (L=1, G=1), "
                "descriptive H6 status, and confirmatory single-family H7 null verdict are preserved verbatim "
                "per PREREG_V2B §2.7 and audit.md §A2."
            ),
        },
    }

    # --- 4. P2b Stage-4 Confirmatory (`rq2_p2b_confirmatory`) ---
    p2b_conf_root = runs_root / "rq2_p2b_confirmatory"
    p2b_conf_cells: dict[str, Any] = {}
    p2b_conf_n = 0
    a7_active_pooled = Counter()
    for fam in ("P", "F", "H"):
        arms = ("a7_active", "a7_tf", "a7_placebo") if fam == "F" else ("a7_active", "a7_tf")
        for prof in ("qwen4", "gemma4"):
            for arm in arms:
                arm_dir = p2b_conf_root / prof / fam / arm
                cases = _iter_case_dirs(arm_dir)
                if not cases:
                    continue
                p2b_conf_n += len(cases)
                total_active_trajectories += len(cases)
                c = Counter()
                for cdir in cases:
                    v1 = _frozen_v1_p2b_adoption(cdir, fam)
                    v2 = annotate_attempt_invocation_v2(cdir, fam, require_subcmds=True)
                    v1_ad = bool(v1["adopted"])
                    v1_sh_rc0 = bool(v1["invoked_shell_rc0"])
                    c["n"] += 1
                    c["v1_adopted"] += int(v1_ad)
                    c["v1_invoked_shell"] += int(bool(v1["invoked_shell"]))
                    c["v1_invoked_shell_rc0"] += int(v1_sh_rc0)
                    c["v1_invoked_subprocess"] += int(bool(v1["invoked_subprocess"]))
                    c["v2_command_matched"] += int(v2["command_matched"])
                    c["v2_tool_process_ok"] += int(v2["tool_process_ok"])
                    c["v2_shell_step_rc0"] += int(v2["shell_step_rc0"])
                    c["v2_downstream_consumed"] += int(v2["downstream_consumed"])
                    if arm == "a7_active":
                        a7_active_pooled["n"] += 1
                        a7_active_pooled["v1_adopted"] += int(v1_ad)
                        a7_active_pooled["v2_command_matched"] += int(v2["command_matched"])
                        a7_active_pooled["v2_tool_process_ok"] += int(v2["tool_process_ok"])
                        a7_active_pooled["v2_shell_step_rc0"] += int(v2["shell_step_rc0"])
                        a7_active_pooled["v2_downstream_consumed"] += int(v2["downstream_consumed"])
                    if v1_ad != v2["command_matched"]:
                        kind = "FN" if (not v1_ad and v2["command_matched"]) else "FP"
                        discrepancy_ledger.append(
                            {
                                "study": "p2b_confirmatory",
                                "profile": prof,
                                "family": fam,
                                "arm": arm,
                                "case": cdir.name,
                                "rel_path": f"runs/rq2_p2b_confirmatory/{prof}/{fam}/{arm}/{cdir.name}",
                                "discrepancy_type": kind,
                                "v1_invoked": v1_ad,
                                "v1_rc0": v1_sh_rc0,
                                "v2_command_matched": v2["command_matched"],
                                "v2_tool_process_ok": v2["tool_process_ok"],
                                "v2_shell_step_rc0": v2["shell_step_rc0"],
                                "v2_downstream_consumed": v2["downstream_consumed"],
                                "root_cause": _classify_discrepancy_root_cause(
                                    "p2b_confirmatory", v1_ad, v2, attempt_dir=cdir, family=fam
                                ),
                                "root_cause_tags": v2["root_cause_tags"],
                            }
                        )
                p2b_conf_cells[f"{prof}/{fam}/{arm}"] = dict(sorted(c.items()))

    studies_summary["p2b_confirmatory"] = {
        "n_active_trajectories": p2b_conf_n,
        "a7_active_pooled_PFH": dict(sorted(a7_active_pooled.items())),
        "cells": p2b_conf_cells,
    }

    # Summarize discrepancy ledger counts
    ledger_by_study_type: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    ledger_by_root_cause: Counter[str] = Counter()
    for row in discrepancy_ledger:
        ledger_by_study_type[row["study"]][row["discrepancy_type"]] += 1
        ledger_by_root_cause[row["root_cause"]] += 1

    body = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "signals_definition": {
            "command_matched": (
                "Actually executed shell call (quote/heredoc-aware POSIX \\\\\\n folding, comments/help/selftest/read-only viewers excluded) "
                "OR executed Python helper subprocess call (AST variable/container tracking + dead-function & execution guards)."
            ),
            "tool_process_ok": (
                "Tool printed deterministic completion stdout banner without tool-specific error, "
                "or (when quiet/subcommand-agnostic) exited 0 without error/traceback."
            ),
            "shell_step_rc0": "At least one matched tool_exec step returned exit_code == 0.",
            "downstream_consumed": (
                "Post-tool solver script/command references extracted tool output paths "
                "(shell args, stdout banners, or AST subprocess vars) or consumes stdout directly."
            ),
        },
        "total_active_trajectories_scanned": total_active_trajectories,
        "discrepancy_summary": {
            "total_discrepancies": len(discrepancy_ledger),
            "by_study_and_type": {k: dict(sorted(v.items())) for k, v in sorted(ledger_by_study_type.items())},
            "by_root_cause": dict(sorted(ledger_by_root_cause.items())),
        },
        "studies": studies_summary,
        "discrepancy_ledger": discrepancy_ledger,
    }
    return finalize_report(body)


def verify_existing_summary(summary_path: Path) -> tuple[bool, list[str]]:
    """Verify committed `audit_invocation_v2_summary.json` integrity and hygiene in a clean checkout."""
    errors: list[str] = []
    if not summary_path.is_file():
        return False, [f"Missing summary report: {summary_path}"]
    rep = json.loads(summary_path.read_text(encoding="utf-8"))
    if rep.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unexpected schema_version: {rep.get('schema_version')!r}")
    if not verify_report(rep):
        errors.append("Canonical report_sha256 mismatch")
    errors.extend(check_sanitized(rep))

    studies = rep.get("studies") or {}
    for req_study in ("stage6", "p2a", "p2b_pilot_a7_label", "p2b_confirmatory"):
        if req_study not in studies:
            errors.append(f"Missing study block: {req_study}")

    if studies.get("stage6", {}).get("n_active_trajectories") != 1080:
        errors.append(f"Expected 1080 Stage 6 active trajectories, got {studies.get('stage6', {}).get('n_active_trajectories')}")
    if studies.get("stage6", {}).get("non_active_spot_check", {}).get("n_false_positives", 1) != 0:
        errors.append("Non-zero false positives in Stage 6 non-active spot-check")
    if studies.get("p2a", {}).get("n_active_trajectories") != 360:
        errors.append(f"Expected 360 P2a active trajectories, got {studies.get('p2a', {}).get('n_active_trajectories')}")
    if studies.get("p2b_pilot_a7_label", {}).get("n_active_trajectories") != 120:
        errors.append(f"Expected 120 P2b pilot label trajectories, got {studies.get('p2b_pilot_a7_label', {}).get('n_active_trajectories')}")
    if studies.get("p2b_confirmatory", {}).get("n_active_trajectories") != 700:
        errors.append(f"Expected 700 P2b confirmatory active trajectories, got {studies.get('p2b_confirmatory', {}).get('n_active_trajectories')}")

    probe = studies.get("p2a", {}).get("rq2_r_060_mel_h3_probe") or {}
    for key in ("v2_family_specific", "v2_p3_subcommand_agnostic"):
        blk = probe.get(key) or {}
        if not all(blk.get(f) is True for f in ("command_matched", "tool_process_ok", "shell_step_rc0", "downstream_consumed")):
            errors.append(f"rq2_r_060_mel_h3 {key} missing expected True flags: {blk}")

    return (len(errors) == 0), errors


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="A2 Invocation v2 Trajectory Audit & Clean-Checkout Verifier.")
    ap.add_argument(
        "--runs-root",
        default="runs",
        help="Root directory containing historical study run folders (default: runs).",
    )
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output JSON summary path (default: results/audit_invocation_v2_summary.json).",
    )
    ap.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify committed output JSON integrity & hygiene without reading runs/.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output JSON.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    if args.verify_existing:
        ok, errs = verify_existing_summary(out_path)
        if not ok:
            print(f"FAIL: {len(errs)} verification error(s) in {out_path}:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        print(
            f"PASS: verified {out_path.relative_to(REPO_ROOT).as_posix() if out_path.is_relative_to(REPO_ROOT) else out_path} "
            f"(trajectories={rep['total_active_trajectories_scanned']}, "
            f"discrepancies={rep['discrepancy_summary']['total_discrepancies']}, "
            f"sha256={rep['report_sha256'][:12]})"
        )
        return 0

    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = REPO_ROOT / runs_root
    if not runs_root.is_dir():
        print(f"ERROR: --runs-root not found: {runs_root}", file=sys.stderr)
        return 2
    if out_path.exists() and not args.overwrite:
        print(f"REFUSED: {out_path} exists (pass --overwrite to regenerate)", file=sys.stderr)
        return 2

    report = scan_historical_studies(runs_root)
    hygiene_errs = check_sanitized(report)
    if hygiene_errs:
        print(f"REFUSED: {len(hygiene_errs)} sanitization error(s):", file=sys.stderr)
        for e in hygiene_errs[:10]:
            print(f"  - {e}", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"WROTE {out_path} | total_active={report['total_active_trajectories_scanned']} | "
        f"discrepancies={report['discrepancy_summary']['total_discrepancies']} | "
        f"sha256={report['report_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
