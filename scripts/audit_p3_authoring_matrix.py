#!/usr/bin/env python3
"""A3 P3 Authoring 5-Signal Quality Matrix & Governance Auditor (`scripts/audit_p3_authoring_matrix.py`).

Builds and verifies `results/rq2_p3_self_authoring_matrix_interim.json` separating five
distinct quality signals for every P3 authored tool artifact (`tool_F` and `tool_SelfCompile`):
  1. `syntax_help_ok`                 : `help_rc == 0 and syntax_rc == 0` (`gate2_help_passed`).
  2. `gate2_import_probe_ok`          : `gate2_passed` / `dev_data_probe_passed` (documenting
                                        the PEP 563 `@dataclass` `sys.modules` false negative
                                        and `help_stdout_masked_probe_err`).
  3. `real_cli_exec_probe_ok`         : unpatched CLI execution on real authoring-dev data
                                        (`benchmarks/rq2_p3_author_dev/rq2_{r,n,s}_001_vie_h1`)
                                        via `$GIS_PY` in an isolated temp dir (and verifier logs)
                                        exiting `0` without `Traceback`/`error:` and emitting
                                        valid non-empty output files.
  4. `dev_examples_passed`            : `k / 6` on the 6 zero-leak dev examples (`None` for
                                        Frontier `tool_F`).
  5. `verifier_self_patch_or_fallback`: counts across the 6 `verify_round_<selected_round>` logs
                                        quantifying unpatched CLI success vs verifier patch/import
                                        vs standalone fallback and passes achieved via patch/fallback.

Plain stdlib-only top-level imports (safe under bare host `python3 -B`). Supports
`--verify-existing` for clean-checkout verification with zero `runs/` or `.work/`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_invocation_v2 as A2  # noqa: E402
from repo_ops import resolve_gis_python  # noqa: E402

SCHEMA_VERSION = "a3-p3-authoring-matrix-v1"
DEFAULT_OUT = Path("results/rq2_p3_self_authoring_matrix_interim.json")

EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

P3_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P3_ARTIFACT_IDS: tuple[str, ...] = ("art_0", "art_1", "art_2")
P3_PROFILES: tuple[str, ...] = ("gemma4", "qwen4")
P3_TOOL_FILENAMES: dict[str, str] = {
    "R": "radiometry.py",
    "N": "osm_graph.py",
    "S": "gtfs_service.py",
}
DEV_SMOKE_CASES: dict[str, str] = {
    "R": "rq2_r_001_vie_h1",
    "N": "rq2_n_001_vie_h1",
    "S": "rq2_s_001_vie_h1",
}
DEV_S_SMOKE_DATE = "20510504"  # Active Thursday in rq2_s_001_vie_h1/input/data/feeds/op_alpha/calendar.txt

_ABS_PATH_RE = re.compile(r"(?:/home/|/Users/|/root/|/nix/store/)")
_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|Bearer\s+[A-Za-z0-9._\-]{16,})")


def canonical_report_sha256(body: dict[str, Any]) -> str:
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


def _sanitize_snippet(text: str, *, redact_paths: tuple[Path, ...] = ()) -> str:
    s = text
    for p in redact_paths:
        sp = str(p)
        if sp:
            s = s.replace(sp, "<temp_or_root>")
    s = re.sub(r"/home/[^\s'\"]+", "<host_path>", s)
    s = re.sub(r"/nix/store/[^\s'\"]+", "<nix_store>", s)
    s = re.sub(r"/tmp/[^\s'\"]+", "<tmp_path>", s)
    return s.strip()[:500]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Signal 2 & O2 Linter Diagnostics
# ---------------------------------------------------------------------------

def detect_gate2_import_probe_note(tool_source: str, gate2_detail: dict[str, Any] | None) -> str | None:
    """Detect known Gate-2 import-probe artifacts (PEP 563 @dataclass & help-stdout masking)."""
    gd = gate2_detail or {}
    help_ok = bool(gd.get("gate2_help_passed") or (gd.get("help_rc") == 0 and gd.get("syntax_rc") == 0))
    probe_ok = bool(gd.get("dev_data_probe_passed", gd.get("gate2_passed", False)))
    notes: list[str] = []
    if help_ok and not probe_ok:
        has_future_ann = bool(re.search(r"^\s*from\s+__future__\s+import\s+[^\n]*\bannotations\b", tool_source, re.M))
        has_dataclass = bool(re.search(r"@(?:dataclasses\.)?dataclass\b", tool_source))
        if has_future_ann and has_dataclass:
            notes.append(
                "pep563_dataclass_sys_modules_false_negative: tool uses `from __future__ import annotations` "
                "with `@dataclass`; run_p3_authoring.py Gate-2 `spec.loader.exec_module(mod)` does not register "
                "`sys.modules[name] = mod` beforehand, triggering AttributeError on `sys.modules.get(cls.__module__)`."
            )
        snip = str(gd.get("output_snippet") or "")
        if snip.lstrip().startswith("usage:"):
            notes.append(
                "help_stdout_masked_probe_err: `gate2_detail.output_snippet` kept `--help` stdout via "
                "`(out_help or syntax_out or dev_probe_out)`, masking `dev_probe_out` traceback."
            )
    return "; ".join(notes) if notes else None


def detect_o2_false_positive_note(tool_source: str, linter_report: dict[str, Any] | None) -> str | None:
    """Identify when O2 `o2_oracle_file_access` flagged a benign exclusion/skip-list or docstring."""
    lr = linter_report or {}
    hard_errors = [str(e) for e in (lr.get("hard_errors") or [])]
    if lr.get("ok", True) or not hard_errors:
        return None
    oracle_errs = [e for e in hard_errors if "o2_oracle_file_access" in e]
    if not oracle_errs or len(oracle_errs) != len(hard_errors):
        return None
    # Check whether `prompt.md` is only referenced in comments/docstrings or skip/exclusion sets, never opened/read
    if "prompt.md" in " ".join(oracle_errs) and tool_source.strip():
        reads_prompt = bool(
            re.search(r"(?:open|Path|read_text|read_bytes)\s*\([^)]*prompt\.md", tool_source, re.I)
        )
        has_skip_guard = bool(
            re.search(r"(?:SKIP|EXCLUDE|FORBIDDEN|IGNORE)[^\n]*prompt\.md|in\s*\{[^}]*prompt\.md", tool_source, re.I)
        )
        if not reads_prompt and has_skip_guard:
            return (
                "o2_linter_false_positive_skip_list: tool only lists 'prompt.md' inside a defensive "
                "SKIP/exclusion guard and docstring ('NEVER reads prompt.md'), never opening or reading it."
            )
    return None


# ---------------------------------------------------------------------------
# Signal 3: Real CLI Execution Smoke Probe (Isolated Temp Dir + $GIS_PY)
# ---------------------------------------------------------------------------

def _build_smoke_cli_args(
    help_text: str,
    family: str,
    dev_data_dir: Path,
    out_dir: Path,
) -> tuple[list[str], Path]:
    """Derive concrete CLI arguments from `--help` usage text for real data smoke testing."""
    # Extract usage section (lines from `usage:` up to first blank line)
    usage_lines: list[str] = []
    in_usage = False
    for ln in help_text.splitlines():
        if ln.lower().startswith("usage:"):
            in_usage = True
        if in_usage:
            if not ln.strip():
                break
            usage_lines.append(ln.strip())
    usage = " ".join(usage_lines)
    full_low = help_text.lower()

    if family == "R":
        in_path = dev_data_dir / "products"
        if not in_path.is_dir():
            in_path = dev_data_dir
        args: list[str] = []
        if re.search(r"(?:^|[\s\[])(-i|--input)\s+", usage):
            flag = "-i" if re.search(r"(?:^|[\s\[])-i\s+", usage) else "--input"
            args.extend([flag, str(in_path)])
        else:
            args.append(str(in_path))

        if re.search(r"(?:^|[\s\[])(-o|--output|--output-dir)\s+", usage):
            if re.search(r"(?:^|[\s\[])-o\s+", usage):
                args.extend(["-o", str(out_dir)])
            elif "--output-dir" in usage:
                args.extend(["--output-dir", str(out_dir)])
            else:
                args.extend(["--output", str(out_dir)])
        else:
            args.append(str(out_dir))
        return args, out_dir

    if family == "N":
        osm_path = dev_data_dir / "roads.osm"
        args = [str(osm_path)]
        if re.search(r"(?:^|[\s\[])(--out|-o|--output)\s+", usage) and "output_dir" not in usage.lower():
            flag = "--out" if "--out" in usage else ("-o" if re.search(r"(?:^|[\s\[])-o\s+", usage) else "--output")
            args.extend([flag, str(out_dir)])
        else:
            args.append(str(out_dir))
        return args, out_dir

    if family == "S":
        feed_dir = dev_data_dir / "feeds" / "op_alpha"
        if not feed_dir.is_dir():
            feed_dir = dev_data_dir / "feeds"
        # Decide whether output expects a CSV file path or a directory
        wants_csv = bool(
            re.search(r"output[^\n]*\.csv|csv\s+file|output_path|departures\.csv", full_low)
        )
        out_target = (out_dir / "departures.csv") if wants_csv else out_dir
        if not wants_csv:
            # Many GTFS CLIs take `-o OUTPUT` as a CSV file unless `--out-dir` is explicit
            if "--out-dir" not in full_low and "--output-dir" not in full_low and "output directory" not in full_low:
                out_target = out_dir / "departures.csv"

        args = []
        # Feeds flag vs positional
        has_feeds_flag = bool(re.search(r"(?:^|[\s\[])(--feeds|-f)\s+", usage))
        has_date_flag = bool(re.search(r"(?:^|[\s\[])(--date|-d)\s+", usage))
        has_out_flag = bool(re.search(r"(?:^|[\s\[])(--output|-o|--out)\s+", usage))

        if has_date_flag:
            dflag = "-d" if re.search(r"(?:^|[\s\[])-d\s+", usage) else "--date"
            args.extend([dflag, DEV_S_SMOKE_DATE])
        if has_out_flag:
            if re.search(r"(?:^|[\s\[])-o\s+", usage):
                oflag = "-o"
            elif "--output" in usage:
                oflag = "--output"
            else:
                oflag = "--out"
            args.extend([oflag, str(out_target)])
        if has_feeds_flag:
            fflag = "--feeds" if "--feeds" in usage else "-f"
            args.extend([fflag, str(feed_dir)])
        else:
            args.append(str(feed_dir))

        if not has_date_flag:
            args.append(DEV_S_SMOKE_DATE)
        if not has_out_flag:
            args.append(str(out_target))
        return args, out_dir

    raise ValueError(f"Unsupported P3 family: {family!r}")


def _output_has_nonempty_files(out_dir: Path) -> tuple[int, list[str]]:
    if not out_dir.exists():
        return 0, []
    files = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.stat().st_size > 0
    )
    return len(files), files


def _text_has_runtime_error(combined_out: str) -> bool:
    low = combined_out.lower()
    if "traceback (most recent call last):" in low:
        return True
    # Catch tracebacks truncated at the top by `| tail -N`
    if re.search(r'file "[^"]+\.py", line \d+, in ', low):
        return True
    if re.search(r"(?:^|\n)\s*(?:\[[^\]]*error[^\]]*\]|error:)\s*", low):
        return True
    if "warning: no legal motor-vehicle ways found" in low or "kept 0/" in low:
        return True
    return False


def run_real_cli_exec_probe(
    tool_path: Path,
    family: str,
    dev_data_dir: Path,
    *,
    gis_python: Path | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """Execute an unpatched P3 tool CLI on real dev data inside an isolated TemporaryDirectory."""
    if not tool_path.is_file() or tool_path.stat().st_size == 0:
        return {
            "ok": False,
            "mode": "empty_or_missing_tool",
            "rc": -1,
            "n_output_files": 0,
            "error_snippet": "tool artifact is 0 bytes or missing",
        }
    py = gis_python or resolve_gis_python(REPO_ROOT) or Path(sys.executable)
    with tempfile.TemporaryDirectory(prefix="p3_cli_smoke_") as td:
        td_path = Path(td)
        out_dir = td_path / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            help_res = subprocess.run(
                [str(py), "-B", str(tool_path), "--help"],
                cwd=td_path,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "mode": "gis_python_tempdir",
                "rc": -1,
                "n_output_files": 0,
                "error_snippet": f"--help timed out after {timeout}s",
            }
        help_text = (help_res.stdout or "") + "\n" + (help_res.stderr or "")
        if help_res.returncode != 0 or not help_text.strip():
            return {
                "ok": False,
                "mode": "gis_python_tempdir",
                "rc": help_res.returncode,
                "n_output_files": 0,
                "error_snippet": _sanitize_snippet(help_text, redact_paths=(td_path, tool_path.parent, dev_data_dir)),
            }

        cli_args, check_dir = _build_smoke_cli_args(help_text, family, dev_data_dir, out_dir)
        candidate_runs: list[tuple[str, list[str], Path]] = [("default_input", cli_args, check_dir)]
        # For Family R, some tools expect an individual scene directory rather than parent `products/`
        if family == "R" and (dev_data_dir / "products").is_dir():
            scene_dirs = sorted(p for p in (dev_data_dir / "products").iterdir() if p.is_dir())
            if scene_dirs:
                out_dir_scene = td_path / "out_scene"
                out_dir_scene.mkdir(parents=True, exist_ok=True)
                scene_args = [
                    str(scene_dirs[0]) if a == str(dev_data_dir / "products") else (str(out_dir_scene) if a == str(out_dir) else a)
                    for a in cli_args
                ]
                candidate_runs.append(("single_scene_dir", scene_args, out_dir_scene))

        last_detail: dict[str, Any] = {}
        for mode_label, run_args, run_check_dir in candidate_runs:
            try:
                run_res = subprocess.run(
                    [str(py), "-B", str(tool_path), *run_args],
                    cwd=td_path,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                last_detail = {
                    "ok": False,
                    "mode": "gis_python_tempdir",
                    "input_variant": mode_label,
                    "rc": -1,
                    "n_output_files": 0,
                    "error_snippet": f"CLI execution timed out after {timeout}s",
                }
                continue

            combined = (run_res.stdout or "") + ("\n" + run_res.stderr if run_res.stderr else "")
            n_files, rel_files = _output_has_nonempty_files(run_check_dir)
            has_err = _text_has_runtime_error(combined)
            ok = (run_res.returncode == 0) and (not has_err) and (n_files > 0)

            err_lines = [
                ln for ln in combined.splitlines()
                if any(k in ln.lower() for k in ("error", "traceback", "exception", "nameerror", "attributeerror", "typeerror", "keyerror", "valueerror"))
            ]
            raw_snip = "\n".join(err_lines[-4:]) if err_lines else "\n".join(combined.splitlines()[-3:])
            last_detail = {
                "ok": ok,
                "mode": "gis_python_tempdir",
                "input_variant": mode_label,
                "fixture_case": DEV_SMOKE_CASES.get(family, "custom"),
                "rc": run_res.returncode,
                "has_runtime_error_in_output": has_err,
                "n_output_files": n_files,
                "sample_output_files": rel_files[:6],
                "error_snippet": "" if ok else _sanitize_snippet(raw_snip, redact_paths=(td_path, tool_path.parent, dev_data_dir)),
            }
            if ok:
                return last_detail
        return last_detail


# ---------------------------------------------------------------------------
# Signal 5: Verifier Self-Patch / Import / Fallback Classifier
# ---------------------------------------------------------------------------

def _parse_pass_map_from_round(round_entry: dict[str, Any]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    fb = str(round_entry.get("feedback_text") or "")
    for ln in fb.splitlines():
        s = ln.strip()
        if s.startswith("- ") and ":" in s:
            cid, rest = s[2:].split(":", 1)
            out[cid.strip()] = rest.strip().startswith("PASS")
    return out


def _py_code_imports_or_patches_tool(src: str, tool_filename: str) -> bool:
    """AST-based check for importing or patching `/work/tools/<tool_filename>` in Python code."""
    tool_stem = tool_filename[:-3] if tool_filename.endswith(".py") else tool_filename
    try:
        tree = ast.parse(src)
    except SyntaxError:
        clean = A2._strip_py_comments_and_docstrings(src)
        return bool(
            re.search(rf"\b(?:import|from)\s+{re.escape(tool_stem)}\b", clean)
            or (tool_filename in clean and any(k in clean for k in ("spec_from_file_location", "replace(", "write_text")))
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == tool_stem or alias.name.endswith(f".{tool_stem}"):
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == tool_stem or node.module.endswith(f".{tool_stem}"):
                return True
        elif isinstance(node, ast.Call):
            # importlib.util.spec_from_file_location(..., '/work/tools/<tool>')
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if attr == "spec_from_file_location":
                strs = [
                    sub.value for a in node.args for sub in ast.walk(a)
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                ]
                if any(tool_filename in s for s in strs):
                    return True
            # Reading & patching /work/tools/<tool>
            if attr in ("read_text", "open"):
                strs = [
                    sub.value for sub in ast.walk(node)
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                ]
                if any(tool_filename in s for s in strs):
                    # Only treat as patch if same snippet also writes a patched script
                    if re.search(r"\b(?:write_text|replace\(|exec\()", src):
                        return True
    return False


def _shell_cmd_copies_or_patches_tool(cmd: str, tool_filename: str) -> bool:
    """Return True if a shell command copies or patches `/work/tools/<tool_filename>` into workspace."""
    clauses, heredocs, _ = A2.split_shell_clauses_v2(cmd)
    for cl in clauses:
        c = A2._clean_shell_clause(cl)
        if tool_filename not in c:
            continue
        # `cp /work/tools/radiometry.py ./radiometry_fixed.py` or `sed ... tools/radiometry.py > ...`
        if re.match(r"^(?:cp|install)\b", c):
            return True
        if re.match(r"^(?:sed|awk|cat)\b", c) and ">" in c:
            return True
    for snippet in A2._extract_inline_python_snippets(clauses, heredocs):
        if _py_code_imports_or_patches_tool(snippet, tool_filename):
            return True
    return False


def analyze_verifier_round(
    verify_round_dir: Path | None,
    family: str,
    tool_filename: str,
    pass_map: dict[str, bool],
    *,
    n_examples: int = 6,
) -> dict[str, Any]:
    """Classify all 6 examples in `verify_round_<selected_round>` for Signal 5.

    Returns:
      {
        "n_examples": 6,
        "n_unpatched_tool_cli_ok": int,
        "n_verifier_patched_or_imported_tool": int,
        "n_standalone_fallback_without_tool": int,
        "n_passed_via_patch_or_fallback": int,
        "per_example": [...]
      }
    """
    if verify_round_dir is None or not verify_round_dir.is_dir():
        return {
            "n_examples": n_examples,
            "n_unpatched_tool_cli_ok": 0,
            "n_verifier_patched_or_imported_tool": 0,
            "n_standalone_fallback_without_tool": 0,
            "n_passed_via_patch_or_fallback": 0,
        }

    case_dirs = sorted(p for p in verify_round_dir.iterdir() if p.is_dir())
    n_unpatched_ok = 0
    n_patched_or_imp = 0
    n_standalone = 0
    n_passed_via_pf = 0
    tool_stem = tool_filename[:-3] if tool_filename.endswith(".py") else tool_filename

    for cdir in case_dirs:
        cid = cdir.name
        passed = bool(pass_map.get(cid, False))

        # 1. Check whether unpatched CLI ran cleanly via v2 subcommand-agnostic annotator
        v2 = A2.annotate_attempt_invocation_v2(
            cdir, family, tool_name=tool_filename, require_subcmds=False
        )
        # Be extra strict on verifier logs: also ensure no `| tail` masked a runtime error or exit!=0
        unpatched_ok = bool(v2["command_matched"] and v2["tool_process_ok"] and v2["shell_step_rc0"])

        # Double-check step outputs directly so a tool printing `[error]` or `error:` on stdout with rc=0 never counts as ok
        events = A2._read_tool_exec_events(cdir)
        if unpatched_ok:
            # Verify at least one matched step actually exited 0 without any error/traceback
            matched_idxs = set(v2["evidence"].get("matched_step_indices") or [])
            clean_step_found = False
            for idx in matched_idxs:
                if idx < len(events):
                    ev = events[idx]
                    out = str(ev.get("output") or "")
                    if ev.get("exit_code") == 0 and not _text_has_runtime_error(out):
                        clean_step_found = True
                        break
            unpatched_ok = clean_step_found

        # 2. Check whether verifier copied/patched/imported the tool
        patched_or_imp = False
        for ev in events:
            cmd = str(ev.get("command") or "")
            if _shell_cmd_copies_or_patches_tool(cmd, tool_filename):
                patched_or_imp = True
                break
        if not patched_or_imp:
            for pyf in sorted(cdir.glob("*.py")):
                low_name = pyf.name.lower()
                if (
                    low_name == tool_filename.lower()
                    or (tool_stem in low_name and any(k in low_name for k in ("fix", "patch", "copy", "local")))
                    or (low_name == "rad.py" and family == "R")
                ):
                    patched_or_imp = True
                    break
                ptxt = pyf.read_text(encoding="utf-8", errors="ignore")
                if _py_code_imports_or_patches_tool(ptxt, tool_filename):
                    patched_or_imp = True
                    break

        if unpatched_ok:
            n_unpatched_ok += 1
        elif patched_or_imp:
            n_patched_or_imp += 1
        else:
            n_standalone += 1

        if passed and not unpatched_ok:
            n_passed_via_pf += 1

    return {
        "n_examples": len(case_dirs) if case_dirs else n_examples,
        "n_unpatched_tool_cli_ok": n_unpatched_ok,
        "n_verifier_patched_or_imported_tool": n_patched_or_imp,
        "n_standalone_fallback_without_tool": n_standalone,
        "n_passed_via_patch_or_fallback": n_passed_via_pf,
    }


# ---------------------------------------------------------------------------
# Matrix Builder (Frontier + Local 30B + 12k Archive + Q3-3 Caveats)
# ---------------------------------------------------------------------------

def _file_stats(p: Path) -> tuple[str, int, int]:
    if not p.is_file():
        return EMPTY_FILE_SHA256, 0, 0
    raw = p.read_bytes()
    sha = _sha256_bytes(raw)
    n_bytes = len(raw)
    n_lines = len(raw.decode("utf-8", errors="ignore").splitlines()) if n_bytes else 0
    return sha, n_bytes, n_lines


def build_p3_authoring_matrix(
    *,
    frontier_dir: Path,
    runs_root: Path,
    author_dev_root: Path,
    work_dir: Path,
    skip_cli_probe: bool = False,
) -> dict[str, Any]:
    """Build the complete A3 interim 5-signal authoring matrix JSON."""
    gis_py = None if skip_cli_probe else resolve_gis_python(REPO_ROOT)
    if gis_py is None and not skip_cli_probe and runs_root.parent != REPO_ROOT:
        gis_py = resolve_gis_python(runs_root.parent)

    tool_matrix: list[dict[str, Any]] = []
    text_summary: list[dict[str, Any]] = []
    historical_12k: list[dict[str, Any]] = []

    completed_sessions = 0
    pending_sessions = 0

    # 1. Frontier Author (`results/rq2_p3_frontier_authoring/frontier/{R,N,S}/art_{0,1,2}/`)
    frontier_spend_path = frontier_dir / "frontier_spend.jsonl"
    frontier_total_spend_usd = 0.0
    if frontier_spend_path.is_file():
        spend_lines = [ln for ln in frontier_spend_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if spend_lines:
            frontier_total_spend_usd = float(json.loads(spend_lines[-1]).get("cumulative_usd", 0.0))

    for fam in P3_FAMILIES:
        dev_data_dir = author_dev_root / DEV_SMOKE_CASES[fam] / "input" / "data"
        for art in P3_ARTIFACT_IDS:
            sdir = frontier_dir / "frontier" / fam / art
            mp = sdir / "metadata.json"
            if not mp.is_file():
                continue
            completed_sessions += 1
            meta = json.loads(mp.read_text(encoding="utf-8"))
            t_meta = meta["tool_F"]
            x_meta = meta["text_F"]
            tool_path = sdir / "tool_F_artifact.py"
            text_path = sdir / "text_F_capsule.txt"

            sha, byte_size, line_count = _file_stats(tool_path)
            tool_src = tool_path.read_text(encoding="utf-8", errors="ignore") if tool_path.is_file() else ""
            gd = t_meta.get("gate2_detail") or {}
            syntax_help_ok = bool(gd.get("help_rc") == 0 and gd.get("syntax_rc") == 0)
            gate2_import_ok = bool(t_meta.get("gate2_passed") and gd.get("dev_data_probe_passed", True))
            if not skip_cli_probe and dev_data_dir.is_dir():
                cli_probe = run_real_cli_exec_probe(tool_path, fam, dev_data_dir, gis_python=gis_py)
                real_cli_ok = bool(cli_probe["ok"])
            else:
                cli_probe = {"ok": None, "mode": "skipped"}
                real_cli_ok = bool(gate2_import_ok)

            lr = t_meta.get("linter_report") or {}
            tool_matrix.append(
                {
                    "arm": "tool_F",
                    "author_type": "frontier",
                    "profile": "frontier",
                    "model": meta.get("model", "gemini-4-neon"),
                    "family": fam,
                    "tool_filename": meta.get("tool_filename", P3_TOOL_FILENAMES[fam]),
                    "artifact_id": art,
                    "generation_order": meta.get("generation_order"),
                    "status": "completed",
                    "artifact_rel_path": f"results/rq2_p3_frontier_authoring/frontier/{fam}/{art}/tool_F_artifact.py",
                    # 5 signals
                    "syntax_help_ok": syntax_help_ok,
                    "gate2_import_probe_ok": gate2_import_ok,
                    "gate2_import_probe_note": detect_gate2_import_probe_note(tool_src, gd),
                    "real_cli_exec_probe_ok": real_cli_ok,
                    "real_cli_exec_probe_detail": cli_probe,
                    "dev_examples_passed": None,
                    "dev_examples_total": int(t_meta.get("examples_total", 6)),
                    "verifier_self_patch_or_fallback": None,
                    # Provenance & protocol flags
                    "artifact_sha256": t_meta.get("artifact_sha256", sha),
                    "byte_size": byte_size,
                    "line_count": line_count,
                    "authoring_tag": "p3-plan-v1",
                    "max_tokens_cap": None,
                    "selected_round": int(meta.get("selected_round", 1)),
                    "rounds_used": int(meta.get("rounds_used", 1)),
                    "authoring_tokens": meta.get("authoring_tokens") or {},
                    "verification_eval_tokens": None,
                    "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                    "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                    "o2_linter_ok": bool(lr.get("ok", False)),
                    "o2_hard_errors": list(lr.get("hard_errors") or []),
                    "o2_false_positive_note": detect_o2_false_positive_note(tool_src, lr),
                    "itt_retained": bool(t_meta.get("itt_retained", True)),
                    "usable_tool": bool(t_meta.get("usable_tool", False)),
                    "strictly_runnable_unpatched_cli": bool(syntax_help_ok and real_cli_ok),
                }
            )

            x_sha, _x_bytes, _x_lines = _file_stats(text_path)
            text_summary.append(
                {
                    "arm": "text_F",
                    "author_type": "frontier",
                    "profile": "frontier",
                    "model": meta.get("model", "gemini-4-neon"),
                    "family": fam,
                    "artifact_id": art,
                    "generation_order": meta.get("generation_order"),
                    "artifact_rel_path": f"results/rq2_p3_frontier_authoring/frontier/{fam}/{art}/text_F_capsule.txt",
                    "artifact_sha256": x_meta.get("artifact_sha256", x_sha),
                    "word_count": int(x_meta.get("word_count", 0)),
                    "soft_word_cap": int(x_meta.get("soft_word_cap", 0)),
                    "exceeds_soft_word_cap": bool(x_meta.get("exceeds_soft_word_cap", False)),
                    "selected_round": int(meta.get("selected_round", 1)),
                    "rounds_used": int(meta.get("rounds_used", 1)),
                    "examples_passed": None,
                    "authoring_tokens": meta.get("authoring_tokens") or {},
                    "verification_eval_tokens": None,
                    "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                    "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                }
            )

    # 2. Local 30B `text_SelfRefine` (`runs/rq2_p3_artifacts/text_SelfRefine/{profile}/{fam}/art_{0,1,2}`)
    art_root = runs_root / "rq2_p3_artifacts"
    for prof in P3_PROFILES:
        for fam in P3_FAMILIES:
            for art in P3_ARTIFACT_IDS:
                sdir = art_root / "text_SelfRefine" / prof / fam / art
                mp = sdir / "metadata.json"
                if not mp.is_file():
                    continue
                completed_sessions += 1
                meta = json.loads(mp.read_text(encoding="utf-8"))
                text_summary.append(
                    {
                        "arm": "text_SelfRefine",
                        "author_type": "self_30b",
                        "profile": prof,
                        "model": meta.get("model"),
                        "family": fam,
                        "artifact_id": art,
                        "artifact_rel_path": f"runs/rq2_p3_artifacts/text_SelfRefine/{prof}/{fam}/{art}/capsule.txt",
                        "artifact_sha256": meta.get("artifact_sha256"),
                        "word_count": int(meta.get("word_count", 0)),
                        "soft_word_cap": int(meta.get("soft_word_cap", 0)),
                        "exceeds_soft_word_cap": bool(meta.get("exceeds_soft_word_cap", False)),
                        "selected_round": int(meta.get("selected_round", 1)),
                        "rounds_used": int(meta.get("rounds_used", 1)),
                        "examples_passed": int(meta.get("examples_passed", 0)),
                        "examples_total": int(meta.get("examples_total", 6)),
                        "authoring_tokens": meta.get("authoring_tokens") or {},
                        "verification_eval_tokens": meta.get("verification_eval_tokens") or {},
                        "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                        "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                    }
                )

    # 3. Local 30B `tool_SelfCompile` (`runs/rq2_p3_artifacts/tool_SelfCompile/{profile}/{fam}/art_{0,1,2}`)
    for prof in P3_PROFILES:
        for fam in P3_FAMILIES:
            dev_data_dir = author_dev_root / DEV_SMOKE_CASES[fam] / "input" / "data"
            for art in P3_ARTIFACT_IDS:
                sdir = art_root / "tool_SelfCompile" / prof / fam / art
                mp = sdir / "metadata.json"
                if not mp.is_file():
                    pending_sessions += 1
                    tool_matrix.append(
                        {
                            "arm": "tool_SelfCompile",
                            "author_type": "self_30b",
                            "profile": prof,
                            "model": "qwen4-35b-a3b" if prof == "qwen4" else "gemma4-26b-a4b-fp8",
                            "family": fam,
                            "tool_filename": P3_TOOL_FILENAMES[fam],
                            "artifact_id": art,
                            "status": "pending_next_vm",
                            "artifact_rel_path": f"runs/rq2_p3_artifacts/tool_SelfCompile/{prof}/{fam}/{art}/artifact.py",
                            "authoring_tag": "p3-plan-v1.1",
                            "max_tokens_cap": 32768,
                            "itt_retained": True,
                            "note": "Queued for next G4 VM under symmetric pre-eval p3-plan-v1.1 32,768 max_tokens cap.",
                        }
                    )
                    continue

                completed_sessions += 1
                meta = json.loads(mp.read_text(encoding="utf-8"))
                tool_path = sdir / "artifact.py"
                sha, byte_size, line_count = _file_stats(tool_path)
                tool_src = tool_path.read_text(encoding="utf-8", errors="ignore") if tool_path.is_file() else ""
                gd = meta.get("gate2_detail") or {}
                syntax_help_ok = bool(
                    meta.get("gate2_help_passed")
                    or (gd.get("help_rc") == 0 and gd.get("syntax_rc") == 0)
                )
                gate2_import_ok = bool(
                    meta.get("gate2_passed") and gd.get("dev_data_probe_passed", True)
                )

                sel_round = int(meta.get("selected_round", 1))
                rh_entry = next(
                    (r for r in (meta.get("round_history") or []) if int(r.get("round", -1)) == sel_round),
                    {},
                )
                pass_map = _parse_pass_map_from_round(rh_entry)
                vdir = sdir / f"verify_round_{sel_round}"
                sig5 = analyze_verifier_round(
                    vdir if vdir.is_dir() else None,
                    fam,
                    meta.get("tool_filename", P3_TOOL_FILENAMES[fam]),
                    pass_map,
                    n_examples=int(meta.get("examples_total", 6)),
                )

                if not skip_cli_probe and dev_data_dir.is_dir():
                    cli_probe = run_real_cli_exec_probe(tool_path, fam, dev_data_dir, gis_python=gis_py)
                    real_cli_ok = bool(cli_probe["ok"])
                else:
                    cli_probe = {"ok": None, "mode": "verifier_logs_only"}
                    real_cli_ok = bool(byte_size > 0 and sig5["n_unpatched_tool_cli_ok"] > 0)

                # Tag/cap provenance: qwen4 completed R/N are p3-plan-v1.1 (32,768); gemma4 current are p3-plan-v1 (12,288)
                is_v11 = (prof == "qwen4")
                authoring_tag = "p3-plan-v1.1" if is_v11 else "p3-plan-v1"
                max_tokens_cap = 32768 if is_v11 else 12288

                lr = meta.get("linter_report") or {}
                tool_matrix.append(
                    {
                        "arm": "tool_SelfCompile",
                        "author_type": "self_30b",
                        "profile": prof,
                        "model": meta.get("model"),
                        "family": fam,
                        "tool_filename": meta.get("tool_filename", P3_TOOL_FILENAMES[fam]),
                        "artifact_id": art,
                        "status": "completed",
                        "artifact_rel_path": f"runs/rq2_p3_artifacts/tool_SelfCompile/{prof}/{fam}/{art}/artifact.py",
                        # 5 signals
                        "syntax_help_ok": syntax_help_ok,
                        "gate2_import_probe_ok": gate2_import_ok,
                        "gate2_import_probe_note": detect_gate2_import_probe_note(tool_src, gd),
                        "real_cli_exec_probe_ok": real_cli_ok,
                        "real_cli_exec_probe_detail": cli_probe,
                        "dev_examples_passed": int(meta.get("examples_passed", 0)),
                        "dev_examples_total": int(meta.get("examples_total", 6)),
                        "verifier_self_patch_or_fallback": sig5,
                        # Provenance & protocol flags
                        "artifact_sha256": meta.get("artifact_sha256", sha),
                        "byte_size": byte_size,
                        "line_count": line_count,
                        "authoring_tag": authoring_tag,
                        "max_tokens_cap": max_tokens_cap,
                        "selected_round": sel_round,
                        "rounds_used": int(meta.get("rounds_used", 1)),
                        "authoring_tokens": meta.get("authoring_tokens") or {},
                        "verification_eval_tokens": meta.get("verification_eval_tokens") or {},
                        "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                        "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                        "o2_linter_ok": bool(lr.get("ok", False)),
                        "o2_hard_errors": list(lr.get("hard_errors") or []),
                        "o2_false_positive_note": detect_o2_false_positive_note(tool_src, lr),
                        "itt_retained": bool(meta.get("itt_retained", True)),
                        "usable_tool": bool(meta.get("usable_tool", False)),
                        "strictly_runnable_unpatched_cli": bool(syntax_help_ok and real_cli_ok),
                    }
                )

    # 4. Historical 12,288-cap truncated archive (`runs/rq2_p3_artifacts_v1_12k_truncated/tool_SelfCompile/`)
    hist_root = runs_root / "rq2_p3_artifacts_v1_12k_truncated" / "tool_SelfCompile"
    if hist_root.is_dir():
        for mp in sorted(hist_root.rglob("metadata.json")):
            meta = json.loads(mp.read_text(encoding="utf-8"))
            prof = str(meta.get("profile") or mp.parent.parent.parent.name)
            fam = str(meta.get("family") or mp.parent.parent.name)
            art = str(meta.get("artifact_id") or mp.parent.name)
            ap = mp.parent / "artifact.py"
            sha, byte_size, _lines = _file_stats(ap)
            historical_12k.append(
                {
                    "arm": "tool_SelfCompile",
                    "profile": prof,
                    "model": meta.get("model"),
                    "family": fam,
                    "artifact_id": art,
                    "archive_rel_path": f"runs/rq2_p3_artifacts_v1_12k_truncated/tool_SelfCompile/{prof}/{fam}/{art}/artifact.py",
                    "artifact_sha256": meta.get("artifact_sha256", sha),
                    "byte_size": byte_size,
                    "authoring_tag": "p3-plan-v1",
                    "max_tokens_cap": 12288,
                    "rounds_used": int(meta.get("rounds_used", 3)),
                    "selected_round": int(meta.get("selected_round", 1)),
                    "examples_passed": int(meta.get("examples_passed", 0)),
                    "authoring_tokens": meta.get("authoring_tokens") or {},
                    "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                }
            )

    # 5. ITT vs Conditional Reporting Plan (per author_arm x profile)
    itt_plan: dict[str, Any] = {
        "reporting_contract": (
            "Primary Q3-9 ITT retains all 9/9 tool artifacts per (author_arm, profile) including "
            "0-byte and runtime-broken tools (never dropping broken artifacts from the primary contrast). "
            "Conditional strata (`pass | usable_tool`, `pass | gate2_help_passed`, `pass | real_cli_exec_probe_ok`) "
            "are reported strictly as secondary decompositions."
        ),
        "strata_by_arm_profile": {},
    }
    for key, filt in (
        ("tool_F/frontier", lambda r: r["arm"] == "tool_F"),
        ("tool_SelfCompile/gemma4", lambda r: r["arm"] == "tool_SelfCompile" and r["profile"] == "gemma4"),
        ("tool_SelfCompile/qwen4", lambda r: r["arm"] == "tool_SelfCompile" and r["profile"] == "qwen4"),
    ):
        rows = [r for r in tool_matrix if filt(r)]
        comp = [r for r in rows if r.get("status") == "completed"]
        pend = [r for r in rows if r.get("status") != "completed"]
        itt_plan["strata_by_arm_profile"][key] = {
            "planned_slots": len(rows),
            "completed_slots": len(comp),
            "pending_slots": len(pend),
            "itt_retained_completed": sum(1 for r in comp if r.get("itt_retained")),
            "conditional_strata_counts": {
                "usable_tool": sum(1 for r in comp if r.get("usable_tool")),
                "syntax_help_ok": sum(1 for r in comp if r.get("syntax_help_ok")),
                "gate2_import_probe_ok": sum(1 for r in comp if r.get("gate2_import_probe_ok")),
                "real_cli_exec_probe_ok": sum(1 for r in comp if r.get("real_cli_exec_probe_ok")),
                "strictly_runnable_unpatched_cli": sum(1 for r in comp if r.get("strictly_runnable_unpatched_cli")),
                "zero_byte_empty": sum(1 for r in comp if r.get("byte_size", 0) == 0),
            },
        }

    # 6. Q3-3 Parity & Cross-Stage Caveats
    frontier_audit_path = frontier_dir / "clause_branch_audit_completed.json"
    frontier_audit_summary: dict[str, Any] = {}
    if frontier_audit_path.is_file():
        fa = json.loads(frontier_audit_path.read_text(encoding="utf-8"))
        fa_pairs = fa.get("pairs") or []
        frontier_audit_summary = {
            "source_rel_path": "results/rq2_p3_frontier_authoring/clause_branch_audit_completed.json",
            "n_pairs": len(fa_pairs),
            "audit_overview": fa.get("audit_overview") or {},
            "by_family_findings": {
                "R": "3/3 exact parity (1.0000); 0 hardcoded S2/Landsat constants; 0 unmatched tool branches.",
                "N": (
                    "3/3 intra-author aligned (1.0000 parity between text_F and tool_F), "
                    "but ALL 3 pairs symmetrically omit `<relation type='restriction'>` turn restrictions "
                    "(because Frontier never saw human K_N). Affects cross-author F vs H contrasts on h2, "
                    "NOT intra-author `tool_F - text_F`."
                ),
                "S": (
                    "3/3 pairs carry 1 prose-only caller reminder in text_F (`S/art_0 C14`, `S/art_1 C04`, "
                    "`S/art_2 C15`) noting multi-date `D-1 / D / D+1` UTC rollover, while tool_F is a single-date "
                    "CLI expander. Strictly conservative with respect to `tool_F - text_F`."
                ),
            },
            "per_pair": [
                {
                    "family": pr.get("family"),
                    "artifact_id": pr.get("artifact_id"),
                    "blind_pair_id": pr.get("blind_pair_id"),
                    "generation_order": pr.get("generation_order"),
                    "domain_parity_rate": pr.get("domain_parity_rate"),
                    "unmatched_prose_clauses": len(pr.get("unmatched_prose_clauses") or []),
                    "unmatched_tool_branches": len(pr.get("unmatched_tool_branches") or []),
                    "audit_status": pr.get("audit_status"),
                }
                for pr in fa_pairs
            ],
        }

    sc_pre_audits: dict[str, Any] = {"n_total_pre_audited_pairs": 0}
    g4_draft_path = work_dir / "q3_3_sc_gemma4_draft.json"
    if g4_draft_path.is_file():
        g4d = json.loads(g4_draft_path.read_text(encoding="utf-8"))
        sc_pre_audits["gemma4"] = {
            "source_rel_path": ".work/q3_3_sc_gemma4_draft.json",
            "n_pairs": int(g4d.get("n_pairs", len(g4d.get("pairs") or []))),
            "summary": g4d.get("summary") or {},
            "note": "8 non-empty gemma4 pairs (gemma4/S/art_0 was 0-byte under 12k cap and is queued for symmetric 32k rerun).",
        }
        sc_pre_audits["n_total_pre_audited_pairs"] += sc_pre_audits["gemma4"]["n_pairs"]

    q4_draft_path = work_dir / "q3_3_sc_qwen4_v11_draft.json"
    if q4_draft_path.is_file():
        q4d = json.loads(q4_draft_path.read_text(encoding="utf-8"))
        scl_unmatched = []
        for pr in q4d.get("pairs") or []:
            utb = pr.get("unmatched_tool_branches") or []
            if utb:
                scl_unmatched.append(
                    {
                        "family": pr.get("family"),
                        "artifact_id": pr.get("artifact_id"),
                        "n_unmatched_tool_branches": len(utb),
                        "branch_targets": [b.get("target") for b in utb],
                    }
                )
        sc_pre_audits["qwen4_v1_1"] = {
            "source_rel_path": ".work/q3_3_sc_qwen4_v11_draft.json",
            "n_pairs": int(q4d.get("n_pairs", len(q4d.get("pairs") or []))),
            "n_non_empty_pairs": int(q4d.get("n_non_empty_pairs", 5)),
            "summary": q4d.get("summary") or {},
            "scl_456_unmatched_branches_note": (
                "9 unmatched tool branches across qwen4/R/art_1 (5) and qwen4/R/art_2 (4) encode "
                "Sentinel-2 SCL {4,5,6} clear-class filtering absorbed from author-dev prompt rq2_r_003_hel_h2 "
                "rather than K_R (all P3 R eval tasks using SCL also state {4,5,6} in prompt.md; both tools "
                "also fail real CLI execution)."
            ),
            "scl_unmatched_by_pair": scl_unmatched,
        }
        sc_pre_audits["n_total_pre_audited_pairs"] += sc_pre_audits["qwen4_v1_1"]["n_pairs"]

    rerun_governance_policy = {
        "policy_id": "p3-plan-v1.1-symmetric-pre-eval-token-cap-rerun",
        "v1_1_tag": "p3-plan-v1.1",
        "v1_1_commit": "92e6e83",
        "rule_type": "mechanical_pre_eval_token_cap_truncation_only",
        "trigger_condition": (
            "Any tool_SelfCompile authoring session that hit max_tokens=12,288 mid-<think> under p3-plan-v1 "
            "and produced 0 content bytes (SHA-256 e3b0c442...) is eligible for a single symmetric re-run "
            "under LOCAL_SELF_AUTHOR_MAX_TOKENS=32,768 strictly before any P3 evaluation rollout."
        ),
        "v1_max_tokens_cap": 12288,
        "v1_1_max_tokens_cap": 32768,
        "eligible_12k_truncated_sessions": len(historical_12k),
        "eligible_breakdown": {"qwen4": 9, "gemma4": 1, "gemma4_session": "gemma4/S/art_0"},
        "historical_archive_rel_path": "runs/rq2_p3_artifacts_v1_12k_truncated/tool_SelfCompile",
        "completed_v1_1_reruns": ["qwen4/R/art_0", "qwen4/R/art_1", "qwen4/R/art_2", "qwen4/N/art_0", "qwen4/N/art_1", "qwen4/N/art_2"],
        "queued_next_vm_sessions": ["qwen4/S/art_0", "qwen4/S/art_1", "qwen4/S/art_2", "gemma4/S/art_0"],
        "eval_runs_executed_at_decision": 0,
        "downstream_eval_selection_prohibited": True,
        "governance_note": (
            "Re-run eligibility is determined purely by mechanical 0-byte 12,288-token truncation prior to "
            "0/1,440 P3 evaluation runs. Artifact versions are NEVER selected by downstream evaluation score, "
            "and all 10 historical 12,288-cap artifacts are archived verbatim."
        ),
    }

    p3_n_prompt_caveat = {
        "caveat_id": "p3_family_n_prompt_access_convention_change",
        "eval_seed_band": "7700-7819",
        "generator_rel_path": "benchmarks/gen_p3_eval.py",
        "prompt_block_symbol": "P3_N_ACCESS_CONVENTION_BLOCK",
        "description": (
            "P3 Family-N task prompts (seeds 7700-7819, gen_p3_eval.py) explicitly state road `access` "
            "tag exclusions and highway/oneway conventions directly inside `prompt.md`, whereas Stage 6 "
            "Family-N prompts omitted these conventions so models had to obtain them from K_N / osm_graph.py. "
            "Cross-stage Family-N pass-rate comparisons between Stage 6 and P3 MUST explicitly flag this "
            "prompt-specification change."
        ),
    }

    body = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "interim_42_of_45_sessions_0_of_1440_eval_runs",
        "eval_runs_executed": 0,
        "eval_runs_planned": 1440,
        "sessions_summary": {
            "completed_sessions": completed_sessions,
            "pending_sessions": pending_sessions,
            "total_planned_sessions": completed_sessions + pending_sessions,
            "frontier_sessions_completed": sum(1 for r in tool_matrix if r["arm"] == "tool_F"),
            "text_self_refine_completed": sum(1 for r in text_summary if r["arm"] == "text_SelfRefine"),
            "tool_self_compile_completed": sum(1 for r in tool_matrix if r["arm"] == "tool_SelfCompile" and r["status"] == "completed"),
            "tool_self_compile_pending": sum(1 for r in tool_matrix if r["arm"] == "tool_SelfCompile" and r["status"] != "completed"),
            "frontier_total_spend_usd": round(frontier_total_spend_usd, 6),
        },
        "rerun_governance_policy": rerun_governance_policy,
        "tool_artifacts_5signal_matrix": tool_matrix,
        "text_artifacts_summary": text_summary,
        "historical_12k_truncated_archive": historical_12k,
        "itt_vs_conditional_reporting_plan": itt_plan,
        "q3_3_parity_and_cross_stage_caveats": {
            "frontier_9_pairs_parity": frontier_audit_summary,
            "self_compile_14_pre_audited_pairs": sc_pre_audits,
            "p3_family_n_prompt_rule_change_caveat": p3_n_prompt_caveat,
        },
    }
    return finalize_report(body)


def verify_existing_matrix(matrix_path: Path) -> tuple[bool, list[str]]:
    """Verify committed `rq2_p3_self_authoring_matrix_interim.json` integrity in a clean checkout."""
    errors: list[str] = []
    if not matrix_path.is_file():
        return False, [f"Missing matrix report: {matrix_path}"]
    rep = json.loads(matrix_path.read_text(encoding="utf-8"))
    if rep.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unexpected schema_version: {rep.get('schema_version')!r}")
    if rep.get("status") != "interim_42_of_45_sessions_0_of_1440_eval_runs":
        errors.append(f"Unexpected status: {rep.get('status')!r}")
    if rep.get("eval_runs_executed") != 0:
        errors.append(f"Expected eval_runs_executed=0, got {rep.get('eval_runs_executed')}")
    if not verify_report(rep):
        errors.append("Canonical report_sha256 mismatch")
    errors.extend(check_sanitized(rep))

    ss = rep.get("sessions_summary") or {}
    if ss.get("completed_sessions") != 42 or ss.get("pending_sessions") != 3:
        errors.append(f"Expected 42 completed + 3 pending sessions, got {ss}")

    tools = rep.get("tool_artifacts_5signal_matrix") or []
    completed_tools = [t for t in tools if t.get("status") == "completed"]
    pending_tools = [t for t in tools if t.get("status") == "pending_next_vm"]
    if len(completed_tools) != 24 or len(pending_tools) != 3:
        errors.append(f"Expected 24 completed + 3 pending tool entries, got {len(completed_tools)} + {len(pending_tools)}")

    by_key = {(t.get("arm"), t.get("profile"), t.get("family"), t.get("artifact_id")): t for t in completed_tools}
    for key in (
        ("tool_SelfCompile", "qwen4", "R", "art_1"),
        ("tool_SelfCompile", "qwen4", "R", "art_2"),
        ("tool_SelfCompile", "qwen4", "N", "art_2"),
    ):
        row = by_key.get(key)
        if not row:
            errors.append(f"Missing expected tool entry {key}")
        elif row.get("real_cli_exec_probe_ok") is not False:
            errors.append(f"Expected real_cli_exec_probe_ok=False for {key}, got {row.get('real_cli_exec_probe_ok')}")

    texts = rep.get("text_artifacts_summary") or []
    if len(texts) != 27:
        errors.append(f"Expected 27 text capsules (9 text_F + 18 text_SelfRefine), got {len(texts)}")

    hist = rep.get("historical_12k_truncated_archive") or []
    if len(hist) != 10:
        errors.append(f"Expected 10 historical 12k truncated records, got {len(hist)}")
    for h in hist:
        if h.get("artifact_sha256") != EMPTY_FILE_SHA256 or h.get("byte_size") != 0:
            errors.append(f"Historical 12k entry not 0-byte empty SHA: {h.get('profile')}/{h.get('family')}/{h.get('artifact_id')}")

    caveats = rep.get("q3_3_parity_and_cross_stage_caveats") or {}
    if not caveats.get("frontier_9_pairs_parity") or caveats["frontier_9_pairs_parity"].get("n_pairs") != 9:
        errors.append("Missing or incomplete frontier_9_pairs_parity")
    if not caveats.get("self_compile_14_pre_audited_pairs") or caveats["self_compile_14_pre_audited_pairs"].get("n_total_pre_audited_pairs") != 14:
        errors.append("Missing or incomplete self_compile_14_pre_audited_pairs")
    if not (caveats.get("p3_family_n_prompt_rule_change_caveat") or {}).get("prompt_block_symbol"):
        errors.append("Missing p3_family_n_prompt_rule_change_caveat")

    return (len(errors) == 0), errors


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="A3 P3 Authoring 5-Signal Matrix Builder & Clean-Checkout Verifier.")
    ap.add_argument("--frontier-dir", default="results/rq2_p3_frontier_authoring", help="Frontier authoring archive dir.")
    ap.add_argument("--runs-root", default="runs", help="Root dir containing rq2_p3_artifacts*.")
    ap.add_argument("--author-dev-root", default="benchmarks/rq2_p3_author_dev", help="P3 author-dev fixture root.")
    ap.add_argument("--work-dir", default=".work", help="Directory containing draft Q3-3 self-compile audits.")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSON path.")
    ap.add_argument("--skip-cli-probe", action="store_true", help="Skip live $GIS_PY CLI smoke execution.")
    ap.add_argument("--verify-existing", action="store_true", help="Verify committed output JSON without runs/.")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output JSON.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    if args.verify_existing:
        ok, errs = verify_existing_matrix(out_path)
        if not ok:
            print(f"FAIL: {len(errs)} verification error(s) in {out_path}:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        ss = rep["sessions_summary"]
        print(
            f"PASS: verified {out_path.relative_to(REPO_ROOT).as_posix() if out_path.is_relative_to(REPO_ROOT) else out_path} "
            f"(sessions={ss['completed_sessions']}/{ss['total_planned_sessions']}, "
            f"hist12k={len(rep['historical_12k_truncated_archive'])}, "
            f"sha256={rep['report_sha256'][:12]})"
        )
        return 0

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (REPO_ROOT / p)

    frontier_dir = _resolve(args.frontier_dir)
    runs_root = _resolve(args.runs_root)
    author_dev_root = _resolve(args.author_dev_root)
    work_dir = _resolve(args.work_dir)

    if out_path.exists() and not args.overwrite:
        print(f"REFUSED: {out_path} exists (pass --overwrite to regenerate)", file=sys.stderr)
        return 2

    report = build_p3_authoring_matrix(
        frontier_dir=frontier_dir,
        runs_root=runs_root,
        author_dev_root=author_dev_root,
        work_dir=work_dir,
        skip_cli_probe=args.skip_cli_probe,
    )
    hygiene_errs = check_sanitized(report)
    if hygiene_errs:
        print(f"REFUSED: {len(hygiene_errs)} sanitization error(s):", file=sys.stderr)
        for e in hygiene_errs[:10]:
            print(f"  - {e}", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ss = report["sessions_summary"]
    print(
        f"WROTE {out_path} | sessions={ss['completed_sessions']}/{ss['total_planned_sessions']} "
        f"| hist12k={len(report['historical_12k_truncated_archive'])} | sha256={report['report_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
