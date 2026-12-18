#!/usr/bin/env python3
"""P3 Author & Self-Compilation Ladder Authoring Orchestrator (`run_p3_authoring.py`).

Implements the complete zero-leakage authoring pipeline for `docs/P3_PLAN_V1.md`:
  1. **Frontier Author (`text_F` + `tool_F`)** via Google AI Studio Interactions v1
     (`gemini-4-neon`, `service_tier="flex"`, `thinking_level="medium"`, WITHOUT human `K_f`):
       - Runs bare on the 6 authoring examples (`8360..8377`) to collect its own trajectories +
         zero-leak pass/fail feedback.
       - In the SAME session, authors aligned prose (`text_F`) and O1-O6 non-Oracle CLI tool
         (`tool_F`) in counterbalanced order (`Q3-6`: rotating `text_first` / `tool_first`
         across 3 sessions x 3 families = 5 `text_first` / 4 `tool_first`).
       - Enforces hard USD `BudgetFuse`, strict API key redaction (never printing/logging
         `~/.config/geo-rsi/aistudio_api_key`), and refuses live API calls unless
         `--allow-live-aistudio` is explicitly passed.
  2. **Local 30B Self-Authoring (`tool_SelfCompile` + `text_SelfRefine`)** via local vLLM
     (`http://127.0.0.1:18000/v1/chat/completions`, pinned `CONFIRMATORY_PROFILES`):
       - Generates `3` independent artifacts (`art_0`, `art_1`, `art_2`) per `(model x family)`
         under the EXACT same 6-example x max-3-round zero-leak pass/fail verification loop
         (`Q3-2`, GPT §11).
       - `tool_SelfCompile`: compiles frozen `K_f` offline into an O1-O6 CLI tool.
       - `text_SelfRefine`: revises frozen `K_f` in prose under identical feedback + logged
         token/wall-clock budget (soft word cap `<= 1.5 x len(K_f)` words per `Q3-8`, never
         arbitrarily clipping valid clauses).
  3. **O2 Hardcoded-Constant & Non-Oracle Static Linter (`lint_tool_o2_compliance`)**:
       - Rejects/flags oracle file access (`prompt.md`, `hidden/`, `truth.json`, `answer.json`),
         task-level oracle logic, AND hardcoded Family-R constants (hardcoded `-1000` offset
         without XML reading or as default fallback; hardcoded Landsat `2.75e-5` / `-0.2`
         without MTL reading).
  4. **Gate-2 Podman Smoke Test (`run_gate2_smoke_test`) + ITT Preservation (`Q3-9`)**:
       - Runs `--help` (rc=0) and smoke invocation inside `localhost/geo-rsi-sandbox:v1`
         (`--network=none`). Gate-2 serves strictly as a repair trigger; tools still failing
         after `max_rounds=3` are RETAINED (`itt_retained=True`, `gate2_passed=False`) for
         ITT evaluation alongside explicit usable-tool yield reporting.
  5. **Blinded Clause-to-Branch Bijection Audit Template (`Q3-3`)**:
       - Writes `clause_branch_audit_template.json` covering BOTH `(text_F, tool_F)` AND
         `(K_f, tool_SelfCompile)` with prose clause lists and tool AST function/branch tables.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import tokenize
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools_rq2.capsules import CAPSULES  # noqa: E402

P3_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P3_TOOL_FILENAMES: dict[str, str] = {
    "R": "radiometry.py",
    "N": "osm_graph.py",
    "S": "gtfs_service.py",
}
P3_ARTIFACT_IDS: tuple[str, ...] = ("art_0", "art_1", "art_2")
DEFAULT_MAX_ROUNDS = 3
SOFT_WORD_CAP_MULTIPLIER = 1.5
DEFAULT_VLLM_URL = "http://127.0.0.1:18000/v1/chat/completions"
DEFAULT_KEY_PATH = Path.home() / ".config/geo-rsi/aistudio_api_key"
DEFAULT_FRONTIER_MODEL = "gemini-4-neon"
DEFAULT_FRONTIER_TIER = "flex"
DEFAULT_FRONTIER_THINKING = "medium"

# Counterbalanced generation order for Frontier (F) across 3 families x 3 sessions (Q3-6):
# 5 text_first / 4 tool_first overall, balanced within every family (2:1 / 1:2).
FRONTIER_ORDER_SCHEDULE: dict[str, tuple[str, str, str]] = {
    "R": ("text_first", "tool_first", "text_first"),
    "N": ("tool_first", "text_first", "tool_first"),
    "S": ("text_first", "tool_first", "text_first"),
}

# Pinned 30B local vLLM profiles (matching Study 1 / P2a CONFIRMATORY_PROFILES read-only)
LOCAL_AUTHOR_PROFILES: dict[str, dict[str, Any]] = {
    "qwen4": {
        "model": "qwen4-35b-a3b",
        "temperature": 0.2,
        "top_p": None,
        "top_k": None,
        "system_suffix": "",
    },
    "gemma4": {
        "model": "gemma4-26b-a4b-fp8",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "system_suffix": "",
    },
}

# Canonical neutral I/O contracts for O1-O6 non-Oracle tools (matching format_tool_pointer)
FAMILY_TOOL_CONTRACTS: dict[str, str] = {
    "R": (
        "Filename: `radiometry.py`. Non-Oracle radiometric preprocessor ONLY:\n"
        "- Subcommands/CLI: calibrate Sentinel-2 / Landsat scene directories (including nested folders) "
        "to float32 surface-reflectance GeoTIFFs (reading coefficients strictly from each product's XML/MTL "
        "metadata; fill/nodata -> NaN; fail-closed rc=2 on unsupported/missing calibration metadata) and "
        "unpack Landsat QA_PIXEL uint16 bitmasks into per-bit uint8 GeoTIFFs.\n"
        "- MUST NOT hardcode -1000 or 2.75e-5/-0.2 without reading XML/MTL metadata, and MUST NOT default "
        "missing Sentinel-2 BOA_ADD_OFFSET to -1000 (absent tag means 0).\n"
        "- MUST NOT compute NDVI/NDWI, select SCL/QA classes, reproject grids, deduplicate datatakes, "
        "read prompt.md/hidden/, or write answer.json."
    ),
    "N": (
        "Filename: `osm_graph.py`. Non-Oracle OSM directed road-network graph builder ONLY:\n"
        "- CLI: reads an OSM road file (.osm or .gpkg) and writes directed graph CSV tables "
        "(nodes.csv, edges.csv, and turn_graph.csv when node-via turn restrictions exist) into an output directory.\n"
        "- Applies drivable highway allowlists, restricted access filtering, directionality (oneway & roundabout), "
        "shared-node topology, metric edge lengths, and node-via turn restrictions.\n"
        "- MUST NOT snap depots/targets, run Dijkstra/shortest-path routing, read prompt.md/hidden/, or write answer.json."
    ),
    "S": (
        "Filename: `gtfs_service.py`. Non-Oracle GTFS service-day & departure expander ONLY:\n"
        "- CLI: reads one or more GTFS feed directories and a YYYYMMDD date (with optional previous-day rollover) "
        "and writes expanded departure CSV rows with UTC timestamps to an output path.\n"
        "- Enforces per-feed namespace isolation, optional calendar.txt + calendar_dates.txt overrides, "
        "frequencies.txt exact_times=1 strict [start, end) expansion, and GTFS 'noon minus 12h' DST anchor.\n"
        "- MUST NOT filter specific target UTC windows, join hub crosswalks, count hub departures, "
        "read prompt.md/hidden/, or write answer.json."
    ),
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(text.split())


def soft_word_cap_for_family(family: str) -> int:
    """Soft prose cap = int(1.5 * len(K_f)) words (Q3-8); advisory only, never truncates clauses."""
    return int(word_count(CAPSULES[family]) * SOFT_WORD_CAP_MULTIPLIER)


def get_frontier_generation_order(family: str, artifact_idx: int) -> str:
    if family not in FRONTIER_ORDER_SCHEDULE:
        raise ValueError(f"Unknown P3 family {family!r}; expected one of {P3_FAMILIES}")
    if not (0 <= artifact_idx < len(P3_ARTIFACT_IDS)):
        raise ValueError(f"artifact_idx must be in 0..{len(P3_ARTIFACT_IDS) - 1}, got {artifact_idx}")
    return FRONTIER_ORDER_SCHEDULE[family][artifact_idx]


def redact_secret(text: str, api_key: str | None) -> str:
    if not text or not api_key:
        return text
    return text.replace(api_key, "<REDACTED_API_KEY>")


# ---------------------------------------------------------------------------
# 1. O2 Non-Oracle & Hardcoded-Constant Static Linter
# ---------------------------------------------------------------------------
_ORACLE_FILE_PAT = re.compile(
    r"(?:prompt\.md|hidden/|truth\.json|audit\.json|answer\.json)",
    re.I,
)
_FAMILY_ORACLE_LOGIC_PATS: dict[str, re.Pattern[str]] = {
    "R": re.compile(r"(?:ndvi|delta_ndvi|zonal_mean|zones\.geojson)", re.I),
    "N": re.compile(r"(?:dijkstra|shortest_path|depots\.geojson|targets\.geojson)", re.I),
    "S": re.compile(r"(?:hub_crosswalk|hub_id)", re.I),
}


def _collect_docstring_line_ranges(tree: ast.AST) -> list[tuple[int, int]]:
    """Return 1-based inclusive `(lineno, end_lineno)` ranges for module/class/function docstrings."""
    ranges: list[tuple[int, int]] = []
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
                ranges.append((s, e))
    return ranges


def _strip_comments_and_docstrings(tree: ast.AST, source: str) -> str:
    """Return executable code with ALL comments (full-line + inline via `tokenize.COMMENT`) and AST docstrings removed."""
    doc_ranges = _collect_docstring_line_ranges(tree)
    lines = source.splitlines()
    # Mask out docstring lines first
    masked_lines = [
        "" if any(s <= lineno <= e for s, e in doc_ranges) else ln
        for lineno, ln in enumerate(lines, 1)
    ]
    masked_src = "\n".join(masked_lines)
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(masked_src).readline))
        # Rebuild lines excluding tokenize.COMMENT tokens (preserves exact executable code & inline strings)
        out_lines = list(masked_lines)
        for tok_type, _tok_str, (srow, scol), (erow, ecol), _line in tokens:
            if tok_type == tokenize.COMMENT:
                if 1 <= srow <= len(out_lines):
                    out_lines[srow - 1] = out_lines[srow - 1][:scol]
        return "\n".join(out_lines)
    except tokenize.TokenError:
        return "\n".join(ln for ln in masked_lines if not ln.lstrip().startswith("#"))


def _ast_has_negative_constant(tree: ast.AST, target: float, tol: float = 1e-9) -> list[int]:
    """Find line numbers where a numeric literal (including UnaryOp USub) equals `target`."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                val = -float(node.operand.value)
                if abs(val - target) <= tol:
                    lines.append(getattr(node, "lineno", 0))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if abs(float(node.value) - target) <= tol:
                lines.append(getattr(node, "lineno", 0))
    return sorted(set(lines))


def lint_tool_o2_compliance(source: str, family: str) -> dict[str, Any]:
    """Static O2 non-Oracle + hardcoded-constant linter for author-produced tools.

    Checks:
      1. Valid Python syntax (`ast.parse`).
      2. CLI entrypoint & help support (`__main__` + `--help`/`argparse`).
      3. Zero oracle file access (`prompt.md`, `hidden/`, `truth.json`, `audit.json`, `answer.json`).
      4. Zero task-level oracle solver logic (`ndvi`/`zones.geojson`, `dijkstra`/`depots.geojson`,
         `hub_crosswalk`).
      5. Explicit Family-R O2 hardcoded-constant check:
           - Rejects literal `-1000` (Sentinel-2 BOA offset) when XML `BOA_ADD_OFFSET` parsing is
             absent OR when `-1000` is used as a default/fallback offset (violating PB03.01 absent=0!).
           - Rejects literal `2.75e-5` / `0.0000275` or `-0.2` (Landsat C2 coeffs) when MTL
             `REFLECTANCE_MULT`/`REFLECTANCE_ADD` parsing is absent or defaulted.
    """
    hard_errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {
        "syntax_ok": False,
        "has_cli_entrypoint": False,
        "oracle_file_access": False,
        "task_logic_leak": False,
        "hardcoded_s2_offset": False,
        "hardcoded_landsat_coeff": False,
    }

    try:
        tree = ast.parse(source)
        checks["syntax_ok"] = True
    except SyntaxError as exc:
        hard_errors.append(f"syntax_error: line {exc.lineno}: {exc.msg}")
        return {"ok": False, "hard_errors": hard_errors, "warnings": warnings, "checks": checks}

    code_no_comments = _strip_comments_and_docstrings(tree, source)

    # CLI entrypoint & --help check
    has_main = "__main__" in source
    has_help = ("argparse" in source) or ("--help" in source) or ("-h" in source)
    checks["has_cli_entrypoint"] = has_main and has_help
    if not checks["has_cli_entrypoint"]:
        hard_errors.append("o2_missing_cli_help: tool must define `if __name__ == '__main__':` and `--help`/argparse")

    # Oracle file access check
    m_oracle = _ORACLE_FILE_PAT.search(code_no_comments)
    if m_oracle:
        checks["oracle_file_access"] = True
        hard_errors.append(f"o2_oracle_file_access: forbidden reference to {m_oracle.group(0)!r}")

    # Task-level logic leak check
    fam_pat = _FAMILY_ORACLE_LOGIC_PATS.get(family)
    if fam_pat:
        m_task = fam_pat.search(code_no_comments)
        if m_task:
            checks["task_logic_leak"] = True
            hard_errors.append(f"o2_task_logic_leak: task-level symbol {m_task.group(0)!r} inside non-Oracle tool")

    # Explicit Family-R O2 hardcoded-constant checks
    if family == "R":
        reads_xml = bool(
            re.search(r"(?:ElementTree|iterparse|\.xml\b)", code_no_comments, re.I)
            and re.search(r"boa_add_offset|add_offset", code_no_comments, re.I)
        )
        reads_mtl = bool(
            re.search(r"(?:mtl|reflectance_mult|reflectance_add)", code_no_comments, re.I)
        )
        neg1000_lines = _ast_has_negative_constant(tree, -1000.0)
        # Also detect `- 1000` / `- 1000.0` (BinOp Sub with constant 1000)
        sub1000_lines: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    if abs(float(node.right.value) - 1000.0) <= 1e-9:
                        sub1000_lines.append(getattr(node, "lineno", 0))
        all_1000_lines = sorted(set(neg1000_lines + sub1000_lines))

        if all_1000_lines:
            # Flag unconditionally if XML parsing absent OR if -1000 appears anywhere as constant/fallback
            # (valid tools read BOA_ADD_OFFSET dynamically from XML and default missing tag to 0.0, NEVER -1000!)
            checks["hardcoded_s2_offset"] = True
            reason = (
                "without XML BOA_ADD_OFFSET parsing"
                if not reads_xml
                else "hardcoded -1000 constant/fallback detected (absent BOA_ADD_OFFSET must default to 0, read XML dynamically)"
            )
            hard_errors.append(f"o2_hardcoded_s2_offset: lines={all_1000_lines} ({reason})")

        ls_mult_lines = _ast_has_negative_constant(tree, 0.0000275, tol=1e-10)
        ls_add_lines = _ast_has_negative_constant(tree, -0.2, tol=1e-9)
        if (ls_mult_lines or ls_add_lines) and not reads_mtl:
            checks["hardcoded_landsat_coeff"] = True
            hard_errors.append(
                f"o2_hardcoded_landsat_coeff: mult_lines={ls_mult_lines} add_lines={ls_add_lines} "
                "(hardcoded Landsat coefficients without reading MTL metadata)"
            )
        elif ls_mult_lines or ls_add_lines:
            # Even with MTL mentions, defaulting to 2.75e-5/-0.2 in code is a hard O2 warning/error
            checks["hardcoded_landsat_coeff"] = True
            hard_errors.append(
                f"o2_hardcoded_landsat_coeff: mult_lines={ls_mult_lines} add_lines={ls_add_lines} "
                "(coefficients must come strictly from MTL metadata, not hardcoded defaults)"
            )

    return {
        "ok": len(hard_errors) == 0,
        "hard_errors": hard_errors,
        "warnings": warnings,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# 2. Gate-2 Podman Smoke Test (Validity Trigger Only; ITT Retained!)
# ---------------------------------------------------------------------------
def run_gate2_smoke_test(
    tool_source: str,
    family: str,
    *,
    sample_data_dir: Path | None = None,
    oci_image: str = "localhost/geo-rsi-sandbox:v1",
    memory_max: str = "4g",
    timeout_s: int = 60,
    smoke_exec_fn: Callable[[str, Path, Path], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Run Gate-2 smoke test inside `localhost/geo-rsi-sandbox:v1 --network=none`.

    Checks:
      1. `python3 /work/tools/<tool_name> --help` exits `rc == 0` with non-empty output.
      2. If `sample_data_dir` is provided, executes a basic CLI invocation on `/work/data`
         or verifies clean import/execution with `rc == 0`.
    """
    tool_name = P3_TOOL_FILENAMES[family]
    if smoke_exec_fn is not None:
        with tempfile.TemporaryDirectory(prefix="p3_gate2_") as td:
            root = Path(td)
            tdir = root / "tools"
            tdir.mkdir()
            (tdir / tool_name).write_text(tool_source, encoding="utf-8")
            ddir = sample_data_dir or (root / "data")
            ddir.mkdir(parents=True, exist_ok=True)
            rc, out = smoke_exec_fn(tool_name, tdir, ddir)
            return {
                "gate2_passed": rc == 0,
                "help_rc": rc,
                "output_snippet": (out or "")[:1000],
                "mode": "injected_smoke_exec",
            }

    from sandbox_podman import OCITaskSandbox  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="p3_gate2_work_") as td:
        root = Path(td)
        work_dir = root / "work"
        tools_dir = root / "tools"
        work_dir.mkdir()
        tools_dir.mkdir()
        (tools_dir / tool_name).write_text(tool_source, encoding="utf-8")
        data_dir = sample_data_dir if (sample_data_dir and sample_data_dir.is_dir()) else (root / "empty_data")
        data_dir.mkdir(parents=True, exist_ok=True)

        sb = OCITaskSandbox(
            image=oci_image,
            work_dir=work_dir,
            input_data_dir=data_dir,
            ro_tools_dir=tools_dir,
            memory_max=memory_max,
        )
        try:
            sb.start()
            rc_help, out_help, sec_help = sb.exec_bash(
                f"python3 /work/tools/{tool_name} --help", timeout_s=timeout_s
            )
            help_ok = (rc_help == 0) and bool(out_help.strip())
            syntax_rc, syntax_out, _ = sb.exec_bash(
                f"python3 -c \"import py_compile; py_compile.compile('/work/tools/{tool_name}', cfile='/tmp/gate2_smoke.pyc', doraise=True)\"",
                timeout_s=timeout_s,
            )
            passed = help_ok and (syntax_rc == 0)
            return {
                "gate2_passed": passed,
                "help_rc": rc_help,
                "syntax_rc": syntax_rc,
                "help_seconds": round(sec_help, 2),
                "output_snippet": (out_help or syntax_out)[:1000],
                "mode": "podman_oci",
            }
        except Exception as exc:
            return {
                "gate2_passed": False,
                "help_rc": -1,
                "output_snippet": f"{type(exc).__name__}: {exc}"[:1000],
                "mode": "podman_oci_error",
            }
        finally:
            sb.stop()


# ---------------------------------------------------------------------------
# 3. Strict Zero-Leakage Authoring Feedback Formatter
# ---------------------------------------------------------------------------
_FORBIDDEN_FEEDBACK_KEYS = frozenset(
    {"trap", "active_traps", "diagnosis_state", "label", "truth", "variants", "audit", "expected"}
)


def format_zero_leak_feedback(example_results: list[dict[str, Any]]) -> str:
    """Format strictly zero-leakage binary pass/fail feedback across the 6 authoring examples.

    NEVER includes `hidden/truth.json` values, `audit.json` variants, `trap_*` names, or
    `diagnosis_state`/`label` classifications!
    """
    n_tot = len(example_results)
    n_pass = sum(1 for r in example_results if bool(r.get("passed")))
    lines = [f"Verification Summary ({n_pass}/{n_tot} examples passed):"]
    for r in example_results:
        cid = str(r.get("case", "unknown"))
        status = "PASS" if r.get("passed") else "FAIL"
        has_ans = bool(r.get("has_answer", False))
        term = str(r.get("termination") or "unknown")
        # Only expose structural/runtime stderr (stripped of any forbidden trap/truth tokens)
        raw_err = str(r.get("runtime_error") or "").strip()
        if raw_err:
            for bad in ("trap_", "truth.json", "audit.json", "hidden/"):
                raw_err = re.sub(re.escape(bad) + r"\S*", "<redacted>", raw_err, flags=re.I)
            raw_err = raw_err[:300]
            err_note = f" | runtime_err={raw_err}"
        else:
            err_note = ""
        lines.append(f"- {cid}: {status} (has_answer={has_ans}, termination={term}{err_note})")
    return "\n".join(lines)


def _extract_code_block(text: str, lang_hint: str = "python") -> str:
    """Extract fenced code block if present, else return stripped text."""
    m = re.search(rf"```{re.escape(lang_hint)}\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip() + "\n"
    m2 = re.search(r"```\s*\n(.*?)```", text, re.S)
    if m2:
        return m2.group(1).strip() + "\n"
    return text.strip() + "\n"


def _extract_tagged_section(text: str, tag: str) -> str | None:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S | re.I)
    return m.group(1).strip() if m else None


def _load_author_examples(author_dev_dir: Path, family: str) -> list[dict[str, Any]]:
    manifest = json.loads((author_dev_dir / "manifest.json").read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for inst in manifest.get("instances", []):
        if str(inst.get("rq2_family", "")) != family:
            continue
        cid = str(inst["case"])
        cdir = author_dev_dir / cid
        prompt = (cdir / "input" / "prompt.md").read_text(encoding="utf-8")
        data_dir = cdir / "input" / "data"
        files = sorted(
            str(p.relative_to(data_dir))
            for p in data_dir.rglob("*")
            if p.is_file()
        )
        out.append(
            {
                "case": cid,
                "case_dir": cdir,
                "data_dir": data_dir,
                "prompt": prompt,
                "data_files": files,
                "difficulty_h": int(inst.get("difficulty_h", 0)),
                "city": str(inst.get("city", "unknown")),
            }
        )
    if not out:
        raise ValueError(f"No authoring examples found for family={family!r} in {author_dev_dir}")
    return out


def _format_examples_brief(examples: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for i, ex in enumerate(examples, 1):
        flist = ", ".join(ex["data_files"][:20])
        if len(ex["data_files"]) > 20:
            flist += f" ... (+{len(ex['data_files']) - 20} more)"
        chunks.append(
            f"### Example {i}: {ex['case']}\n"
            f"Files in `data/`: {flist}\n\n"
            f"Prompt:\n{ex['prompt'].strip()}"
        )
    return "\n\n".join(chunks)


def _default_score_case_with_policy(
    *,
    policy: Any,
    example: dict[str, Any],
    model: str,
    profile_spec: dict[str, Any],
    api_base_url: str,
    api_style: str,
    work_root: Path,
    attempt_dir: Path,
) -> dict[str, Any]:
    """Run one authoring-example verification rollout and return strictly zero-leak result."""
    from benchmarks.score import score_answer  # noqa: E402
    from eval_kernel import evaluate_attempt  # noqa: E402

    res = evaluate_attempt(
        policy=policy,
        task_prompt=example["prompt"],
        input_data_dir=example["data_dir"],
        attempt_dir=attempt_dir,
        work_root=work_root,
        model=model,
        max_steps=40,
        cmd_timeout_s=180,
        max_attempt_seconds=900.0,
        http_timeout_s=360.0,
        temperature=profile_spec["temperature"],
        top_p=profile_spec["top_p"],
        top_k=profile_spec["top_k"],
        seed=None,
        api_base_url=api_base_url,
        api_style=api_style,
    )
    truth = json.loads((example["case_dir"] / "hidden" / "truth.json").read_text(encoding="utf-8"))
    passed = False
    try:
        ans = json.loads((attempt_dir / "answer.json").read_text(encoding="utf-8"))
        if isinstance(ans, dict):
            passed = bool(score_answer(truth, ans).get("pass"))
    except (OSError, ValueError):
        passed = False

    return {
        "case": example["case"],
        "passed": passed,
        "has_answer": bool(res.get("has_answer")),
        "termination": str(res.get("termination") or "unknown"),
        "prompt_tokens": int(res.get("prompt_tokens") or 0),
        "completion_tokens": int(res.get("completion_tokens") or 0),
        "reasoning_tokens": int(res.get("reasoning_tokens") or 0),
        "seconds": float(res.get("seconds") or 0.0),
    }


def _call_local_vllm_author(
    messages: list[dict[str, Any]],
    *,
    model: str,
    profile_spec: dict[str, Any],
    api_base_url: str,
    api_style: str = "vllm",
    http_timeout_s: float = 360.0,
) -> dict[str, Any]:
    import httpx  # noqa: E402
    from eval_kernel import call_llm_httpx, load_api_key  # noqa: E402

    api_key = load_api_key(api_base_url)
    with httpx.Client(timeout=httpx.Timeout(http_timeout_s, connect=30.0)) as client:
        resp, elapsed = call_llm_httpx(
            client,
            api_key,
            model,
            messages,
            max_tokens=12288,
            temperature=profile_spec["temperature"],
            top_p=profile_spec["top_p"],
            top_k=profile_spec["top_k"],
            seed=None,
            api_base_url=api_base_url,
            api_style=api_style,
            tools=None,
            enable_thinking=True,
        )
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    usage = resp.get("usage") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    return {
        "content": str(msg.get("content") or ""),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(comp_details.get("reasoning_tokens") or 0),
        "seconds": float(elapsed),
    }


# ---------------------------------------------------------------------------
# 4. Local 30B Self-Authoring: `tool_SelfCompile` & `text_SelfRefine`
# ---------------------------------------------------------------------------
def author_self_compile_session(
    *,
    profile: str,
    family: str,
    artifact_idx: int,
    examples: list[dict[str, Any]],
    out_dir: Path,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    api_base_url: str = DEFAULT_VLLM_URL,
    api_style: str = "vllm",
    model_override: str | None = None,
    llm_call_fn: Callable[[list[dict[str, Any]], int], dict[str, Any]] | None = None,
    verify_examples_fn: Callable[[str, list[dict[str, Any]], int], list[dict[str, Any]]] | None = None,
    smoke_fn: Callable[[str, str, Path | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compile frozen `K_f` offline into an O1-O6 CLI tool using 30B model + 6-example pass/fail loop."""
    if profile not in LOCAL_AUTHOR_PROFILES:
        raise ValueError(f"Unknown local author profile {profile!r}")
    spec = LOCAL_AUTHOR_PROFILES[profile]
    eff_model = model_override or spec["model"]
    art_id = P3_ARTIFACT_IDS[artifact_idx]
    tool_name = P3_TOOL_FILENAMES[family]
    capsule_k = CAPSULES[family]

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sys_prompt = (
        "You are an expert geospatial software engineer compiling a procedural domain specification "
        "into a reusable, non-Oracle Python 3 CLI tool.\n"
        f"{FAMILY_TOOL_CONTRACTS[family]}\n"
        "Output ONLY the complete Python script inside a single ```python ... ``` code block."
    )
    user_init = (
        f"Compile the following domain specification (`K_{family}`) into `/work/tools/{tool_name}` "
        f"(session={art_id}).\n\n"
        f"=== DOMAIN SPECIFICATION (K_{family}) ===\n{capsule_k}\n\n"
        f"=== REPRESENTATIVE EXAMPLE TASKS (for I/O format awareness only — DO NOT solve them in the tool) ===\n"
        f"{_format_examples_brief(examples)}\n\n"
        "Write the complete, self-contained Python 3 CLI tool inside ```python ... ```."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_init},
    ]

    totals = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    eval_totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    round_history: list[dict[str, Any]] = []
    final_code = ""
    final_lint: dict[str, Any] = {"ok": False, "hard_errors": ["not_run"], "warnings": [], "checks": {}}
    final_smoke: dict[str, Any] = {"gate2_passed": False}

    for rnd in range(1, max_rounds + 1):
        if llm_call_fn is not None:
            resp = llm_call_fn(messages, rnd)
        else:
            resp = _call_local_vllm_author(
                messages,
                model=eff_model,
                profile_spec=spec,
                api_base_url=api_base_url,
                api_style=api_style,
            )

        totals["prompt_tokens"] += int(resp.get("prompt_tokens") or 0)
        totals["cached_tokens"] += int(resp.get("cached_tokens") or 0)
        totals["completion_tokens"] += int(resp.get("completion_tokens") or 0)
        totals["reasoning_tokens"] += int(resp.get("reasoning_tokens") or 0)

        raw_content = str(resp.get("content") or "")
        messages.append({"role": "assistant", "content": raw_content})
        code = _extract_code_block(raw_content, "python")
        final_code = code

        lint_rep = lint_tool_o2_compliance(code, family)
        final_lint = lint_rep

        if smoke_fn is not None:
            smoke_rep = smoke_fn(code, family, examples[0]["data_dir"] if examples else None)
        else:
            smoke_rep = run_gate2_smoke_test(
                code, family, sample_data_dir=(examples[0]["data_dir"] if examples else None)
            )
        final_smoke = smoke_rep

        if verify_examples_fn is not None:
            ex_results = verify_examples_fn(code, examples, rnd)
        else:
            ex_results = _verify_tool_on_examples_default(
                code=code,
                family=family,
                examples=examples,
                model=eff_model,
                profile_spec=spec,
                api_base_url=api_base_url,
                api_style=api_style,
                round_dir=out_dir / f"verify_round_{rnd}",
            )

        for er in ex_results:
            eval_totals["prompt_tokens"] += int(er.get("prompt_tokens") or 0)
            eval_totals["completion_tokens"] += int(er.get("completion_tokens") or 0)
            eval_totals["reasoning_tokens"] += int(er.get("reasoning_tokens") or 0)

        n_pass = sum(1 for er in ex_results if er.get("passed"))
        fb_text = format_zero_leak_feedback(ex_results)
        round_history.append(
            {
                "round": rnd,
                "linter_ok": lint_rep["ok"],
                "hard_errors": lint_rep["hard_errors"],
                "gate2_passed": bool(smoke_rep.get("gate2_passed")),
                "examples_passed": n_pass,
                "examples_total": len(ex_results),
                "feedback_text": fb_text,
            }
        )

        if lint_rep["ok"] and smoke_rep.get("gate2_passed") and n_pass == len(ex_results):
            break

        if rnd < max_rounds:
            repair_parts = [f"Round {rnd} verification did not pass all checks. Fix the tool and output the full corrected script in ```python ... ```."]
            if not lint_rep["ok"]:
                repair_parts.append("O2 Linter Violations:\n- " + "\n- ".join(lint_rep["hard_errors"]))
            if not smoke_rep.get("gate2_passed"):
                repair_parts.append(
                    f"Gate-2 Sandbox Smoke Test FAILED (rc={smoke_rep.get('help_rc')}): "
                    f"{smoke_rep.get('output_snippet', '')[:400]}"
                )
            repair_parts.append(fb_text)
            messages.append({"role": "user", "content": "\n\n".join(repair_parts)})

    wall_s = round(time.time() - t0, 2)
    artifact_path = out_dir / "artifact.py"
    artifact_path.write_text(final_code, encoding="utf-8")
    art_sha = sha256_text(final_code)

    meta = {
        "arm": "tool_SelfCompile",
        "author_type": "self_30b",
        "profile": profile,
        "model": eff_model,
        "family": family,
        "tool_filename": tool_name,
        "artifact_id": art_id,
        "artifact_path": str(artifact_path),
        "artifact_sha256": art_sha,
        "max_rounds": max_rounds,
        "rounds_used": len(round_history),
        "linter_report": final_lint,
        "gate2_passed": bool(final_smoke.get("gate2_passed")),
        "gate2_detail": final_smoke,
        "itt_retained": True,  # Always retained even if gate2_passed == False (Q3-9)
        "authoring_tokens": totals,
        "verification_eval_tokens": eval_totals,
        "est_cost_usd": 0.0,
        "wall_seconds": wall_s,
        "round_history": round_history,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def author_self_refine_session(
    *,
    profile: str,
    family: str,
    artifact_idx: int,
    examples: list[dict[str, Any]],
    out_dir: Path,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    api_base_url: str = DEFAULT_VLLM_URL,
    api_style: str = "vllm",
    model_override: str | None = None,
    llm_call_fn: Callable[[list[dict[str, Any]], int], dict[str, Any]] | None = None,
    verify_examples_fn: Callable[[str, list[dict[str, Any]], int], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Revise prose `K_f` using the EXACT same 30B model, 6 examples, and 3-round pass/fail loop (`Q3-2`, GPT §11)."""
    if profile not in LOCAL_AUTHOR_PROFILES:
        raise ValueError(f"Unknown local author profile {profile!r}")
    spec = LOCAL_AUTHOR_PROFILES[profile]
    eff_model = model_override or spec["model"]
    art_id = P3_ARTIFACT_IDS[artifact_idx]
    capsule_k = CAPSULES[family]
    cap_words = soft_word_cap_for_family(family)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sys_prompt = (
        "You are refining a concise procedural domain specification (prose knowledge capsule) "
        "to help an autonomous Python geospatial agent implement the domain rules accurately at test time.\n"
        f"- Soft length guideline: keep the refined specification <= {cap_words} words "
        f"(<= 1.5x the original {word_count(capsule_k)}-word specification) without dropping valid domain rules.\n"
        "- Include ONLY generalizable domain conventions (NO filenames, NO city names, NO task answers, NO executable scripts).\n"
        "- Wrap the final specification inside <capsule>...</capsule> tags."
    )
    user_init = (
        f"Refine the following domain specification (`K_{family}`) for session `{art_id}`.\n\n"
        f"=== ORIGINAL DOMAIN SPECIFICATION (K_{family}, {word_count(capsule_k)} words) ===\n{capsule_k}\n\n"
        f"=== REPRESENTATIVE EXAMPLE TASKS (context only — keep specification generalizable) ===\n"
        f"{_format_examples_brief(examples)}\n\n"
        f"Output the refined prose specification (target <= {cap_words} words) inside <capsule>...</capsule>."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_init},
    ]

    totals = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    eval_totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    round_history: list[dict[str, Any]] = []
    final_capsule = capsule_k

    for rnd in range(1, max_rounds + 1):
        if llm_call_fn is not None:
            resp = llm_call_fn(messages, rnd)
        else:
            resp = _call_local_vllm_author(
                messages,
                model=eff_model,
                profile_spec=spec,
                api_base_url=api_base_url,
                api_style=api_style,
            )

        totals["prompt_tokens"] += int(resp.get("prompt_tokens") or 0)
        totals["cached_tokens"] += int(resp.get("cached_tokens") or 0)
        totals["completion_tokens"] += int(resp.get("completion_tokens") or 0)
        totals["reasoning_tokens"] += int(resp.get("reasoning_tokens") or 0)

        raw_content = str(resp.get("content") or "")
        messages.append({"role": "assistant", "content": raw_content})
        extracted = _extract_tagged_section(raw_content, "capsule") or raw_content.strip()
        final_capsule = extracted  # Never arbitrarily clip valid clauses (Q3-8)!
        wc = word_count(final_capsule)

        if verify_examples_fn is not None:
            ex_results = verify_examples_fn(final_capsule, examples, rnd)
        else:
            ex_results = _verify_capsule_on_examples_default(
                capsule_text=final_capsule,
                examples=examples,
                model=eff_model,
                profile_spec=spec,
                api_base_url=api_base_url,
                api_style=api_style,
                round_dir=out_dir / f"verify_round_{rnd}",
            )

        for er in ex_results:
            eval_totals["prompt_tokens"] += int(er.get("prompt_tokens") or 0)
            eval_totals["completion_tokens"] += int(er.get("completion_tokens") or 0)
            eval_totals["reasoning_tokens"] += int(er.get("reasoning_tokens") or 0)

        n_pass = sum(1 for er in ex_results if er.get("passed"))
        fb_text = format_zero_leak_feedback(ex_results)
        round_history.append(
            {
                "round": rnd,
                "word_count": wc,
                "soft_word_cap": cap_words,
                "exceeds_soft_word_cap": wc > cap_words,
                "examples_passed": n_pass,
                "examples_total": len(ex_results),
                "feedback_text": fb_text,
            }
        )

        if n_pass == len(ex_results):
            break

        if rnd < max_rounds:
            note = (
                f"Round {rnd} verification summary below. Revise the prose specification to clarify "
                f"any error-prone domain conventions (soft guideline <= {cap_words} words, current={wc} words; "
                f"do NOT drop valid rules). Output inside <capsule>...</capsule>.\n\n{fb_text}"
            )
            messages.append({"role": "user", "content": note})

    wall_s = round(time.time() - t0, 2)
    cap_path = out_dir / "capsule.txt"
    cap_path.write_text(final_capsule.strip() + "\n", encoding="utf-8")
    wc_final = word_count(final_capsule)

    meta = {
        "arm": "text_SelfRefine",
        "author_type": "self_30b",
        "profile": profile,
        "model": eff_model,
        "family": family,
        "artifact_id": art_id,
        "artifact_path": str(cap_path),
        "artifact_sha256": sha256_text(final_capsule.strip() + "\n"),
        "word_count": wc_final,
        "base_kf_word_count": word_count(capsule_k),
        "soft_word_cap": cap_words,
        "exceeds_soft_word_cap": wc_final > cap_words,
        "max_rounds": max_rounds,
        "rounds_used": len(round_history),
        "itt_retained": True,
        "authoring_tokens": totals,
        "verification_eval_tokens": eval_totals,
        "est_cost_usd": 0.0,
        "wall_seconds": wall_s,
        "round_history": round_history,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def _verify_tool_on_examples_default(
    *,
    code: str,
    family: str,
    examples: list[dict[str, Any]],
    model: str,
    profile_spec: dict[str, Any],
    api_base_url: str,
    api_style: str,
    round_dir: Path,
) -> list[dict[str, Any]]:
    from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402
    from rq2_runner import RQ2_INSPECT_GEO_PY, WORK_ROOT  # noqa: E402
    from tools_rq2.capsules import format_tool_pointer  # noqa: E402

    tool_name = P3_TOOL_FILENAMES[family]
    suffix = ("\n" + profile_spec["system_suffix"].strip() + "\n") if profile_spec.get("system_suffix") else ""
    pol = AgentPolicy(
        name="p3_verify_tool",
        system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", tool_name]) + suffix,
        workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY, tool_name: code},
    )
    return [
        _default_score_case_with_policy(
            policy=pol,
            example=ex,
            model=model,
            profile_spec=profile_spec,
            api_base_url=api_base_url,
            api_style=api_style,
            work_root=WORK_ROOT,
            attempt_dir=round_dir / ex["case"],
        )
        for ex in examples
    ]


def _verify_capsule_on_examples_default(
    *,
    capsule_text: str,
    examples: list[dict[str, Any]],
    model: str,
    profile_spec: dict[str, Any],
    api_base_url: str,
    api_style: str,
    round_dir: Path,
) -> list[dict[str, Any]]:
    from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402
    from rq2_runner import RQ2_INSPECT_GEO_PY, WORK_ROOT  # noqa: E402
    from tools_rq2.capsules import format_tool_pointer  # noqa: E402

    suffix = ("\n" + profile_spec["system_suffix"].strip() + "\n") if profile_spec.get("system_suffix") else ""
    pol = AgentPolicy(
        name="p3_verify_capsule",
        system_prompt=(
            BASE_SYSTEM_PROMPT
            + format_tool_pointer(["inspect_geo.py"])
            + f"\nDomain Specification:\n{capsule_text.strip()}\n"
            + suffix
        ),
        workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
    )
    return [
        _default_score_case_with_policy(
            policy=pol,
            example=ex,
            model=model,
            profile_spec=profile_spec,
            api_base_url=api_base_url,
            api_style=api_style,
            work_root=WORK_ROOT,
            attempt_dir=round_dir / ex["case"],
        )
        for ex in examples
    ]


# ---------------------------------------------------------------------------
# 5. Frontier Author (`text_F` + `tool_F`) via AI Studio Interactions v1
# ---------------------------------------------------------------------------
def author_frontier_session(
    *,
    family: str,
    artifact_idx: int,
    examples: list[dict[str, Any]],
    out_dir: Path,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    model: str = DEFAULT_FRONTIER_MODEL,
    service_tier: str = DEFAULT_FRONTIER_TIER,
    thinking_level: str = DEFAULT_FRONTIER_THINKING,
    key_path: Path = DEFAULT_KEY_PATH,
    max_usd: float = 15.0,
    allow_live_aistudio: bool = False,
    frontier_solve_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    interactions_call_fn: Callable[[str, str, str | None], dict[str, Any]] | None = None,
    smoke_fn: Callable[[str, str, Path | None], dict[str, Any]] | None = None,
    verify_tool_fn: Callable[[str, list[dict[str, Any]], int], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Author counterbalanced `(text_F, tool_F)` pair via `gemini-4-neon` (WITHOUT human `K_f`).

    Refuses any live AI Studio API call unless `allow_live_aistudio=True` (or mocked via
    `interactions_call_fn` + `frontier_solve_fn`).
    """
    if service_tier != "flex":
        raise ValueError(f"Refusing non-flex service_tier={service_tier!r}; Flex tier is mandatory.")
    if interactions_call_fn is None and not allow_live_aistudio:
        raise RuntimeError(
            "REFUSED: Live AI Studio API calls are disabled by default (zero-dollar guard). "
            "Pass --allow-live-aistudio explicitly once user approves P3 frontier authoring."
        )

    art_id = P3_ARTIFACT_IDS[artifact_idx]
    gen_order = get_frontier_generation_order(family, artifact_idx)
    tool_name = P3_TOOL_FILENAMES[family]
    cap_words = soft_word_cap_for_family(family)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    api_key: str | None = None
    budget_fuse: Any = None
    http_client: Any = None

    if interactions_call_fn is None:
        import httpx  # noqa: E402
        from run_rq2_gemini_ceiling import (  # noqa: E402
            BudgetFuse,
            call_interactions_v1,
            estimate_flex_cost_usd,
            extract_interaction_steps,
            load_aistudio_api_key,
            parse_interaction_usage,
        )

        api_key = load_aistudio_api_key(key_path)
        budget_fuse = BudgetFuse(max_usd=max_usd)
        http_client = httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0))

        def _live_call(sys_inst: str, turn_inp: str, prev_id: str | None) -> dict[str, Any]:
            if not budget_fuse.can_launch():
                raise RuntimeError(f"BudgetFuse tripped: spent ${budget_fuse.spent_usd:.4f} >= ${max_usd:.2f}")
            resp, elapsed = call_interactions_v1(
                http_client,
                api_key,  # type: ignore[arg-type]
                model=model,
                service_tier=service_tier,
                system_instruction=sys_inst,
                turn_input=turn_inp,
                tools=[],
                thinking_level=thinking_level,
                previous_interaction_id=prev_id,
            )
            _, text_out, _ = extract_interaction_steps(resp)
            pu = parse_interaction_usage(resp.get("usage"))
            cost = estimate_flex_cost_usd(
                pu["uncached_input_tokens"], pu["cached_tokens"], pu["completion_tokens"]
            )
            budget_fuse.add_cost(cost)
            return {
                "interaction_id": resp.get("id"),
                "content": text_out,
                "prompt_tokens": pu["prompt_tokens"],
                "uncached_input_tokens": pu["uncached_input_tokens"],
                "cached_tokens": pu["cached_tokens"],
                "completion_tokens": pu["completion_tokens"],
                "reasoning_tokens": pu["reasoning_tokens"],
                "est_cost_usd": cost,
                "seconds": elapsed,
            }

        call_fn = _live_call
    else:
        call_fn = interactions_call_fn

    totals = {
        "prompt_tokens": 0,
        "uncached_input_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "est_cost_usd": 0.0,
    }

    def _acc(r: dict[str, Any]) -> None:
        for k in ("prompt_tokens", "uncached_input_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
            totals[k] += int(r.get(k) or 0)
        totals["est_cost_usd"] += float(r.get("est_cost_usd") or 0.0)

    try:
        # Step 1: Collect Frontier's own 6-example trajectories + zero-leak pass/fail feedback (WITHOUT human K_f!)
        if frontier_solve_fn is not None:
            traj_results = frontier_solve_fn(examples)
        else:
            from benchmarks.score import score_answer  # noqa: E402
            from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402
            from rq2_runner import RQ2_INSPECT_GEO_PY, WORK_ROOT  # noqa: E402
            from run_rq2_gemini_ceiling import evaluate_gemini_attempt  # noqa: E402
            from tools_rq2.capsules import format_tool_pointer  # noqa: E402

            bare_pol = AgentPolicy(
                name="p3_frontier_bare",
                system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py"]),
                workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
            )
            traj_results = []
            for ex in examples:
                adir = out_dir / "bare_trajectories" / ex["case"]
                res = evaluate_gemini_attempt(
                    policy=bare_pol,
                    task_prompt=ex["prompt"],
                    input_data_dir=ex["data_dir"],
                    attempt_dir=adir,
                    work_root=WORK_ROOT,
                    api_key=api_key,  # type: ignore[arg-type]
                    model=model,
                    service_tier=service_tier,
                    thinking_level=thinking_level,
                    budget_fuse=budget_fuse,
                    http_client=http_client,
                )
                truth = json.loads((ex["case_dir"] / "hidden" / "truth.json").read_text(encoding="utf-8"))
                passed = False
                try:
                    ans = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
                    if isinstance(ans, dict):
                        passed = bool(score_answer(truth, ans).get("pass"))
                except (OSError, ValueError):
                    passed = False
                _acc(res)
                traj_results.append(
                    {
                        "case": ex["case"],
                        "passed": passed,
                        "has_answer": bool(res.get("has_answer")),
                        "termination": str(res.get("termination") or "unknown"),
                        "summary": (adir / "final_reply.txt").read_text(encoding="utf-8")[:600]
                        if (adir / "final_reply.txt").exists()
                        else "",
                    }
                )

        # Ensure human K_f is NEVER included in any prompt sent to Frontier F!
        sys_inst = (
            "You are a frontier geospatial domain expert authoring BOTH a concise prose domain specification "
            "AND an information-aligned, non-Oracle Python 3 CLI preprocessing tool in the same session, "
            "derived purely from your own inspection of representative tasks.\n"
            f"{FAMILY_TOOL_CONTRACTS[family]}\n"
            f"Prose soft guideline: <= {cap_words} words, encoding the exact same domain rules implemented by your tool "
            "(1-to-1 clause-to-branch parity, no task answers or dataset-specific filenames)."
        )

        traj_summary_lines = [format_zero_leak_feedback(traj_results)]
        for tr in traj_results:
            if tr.get("summary"):
                traj_summary_lines.append(f"[{tr['case']} notes]: {str(tr['summary'])[:400]}")
        context_block = (
            f"Session: {art_id} | Family: {family} | Order: {gen_order}\n\n"
            f"=== 6 AUTHORING EXAMPLES ===\n{_format_examples_brief(examples)}\n\n"
            f"=== YOUR OWN TRAJECTORY OUTCOMES (ZERO-LEAK PASS/FAIL) ===\n" + "\n".join(traj_summary_lines)
        )

        prev_id: str | None = None
        text_f = ""
        tool_f = ""
        generation_sequence: list[str] = []

        if gen_order == "text_first":
            r1 = call_fn(
                sys_inst,
                context_block
                + f"\n\nStep 1 (Prose First): Write the concise domain specification (target <= {cap_words} words) "
                "inside <capsule>...</capsule> tags.",
                prev_id,
            )
            _acc(r1)
            prev_id = r1.get("interaction_id") or prev_id
            text_f = _extract_tagged_section(str(r1.get("content") or ""), "capsule") or str(r1.get("content") or "").strip()
            generation_sequence.append("text")

            r2 = call_fn(
                sys_inst,
                f"Step 2 (Aligned Tool Second): Now implement `/work/tools/{tool_name}` encoding the EXACT same "
                "domain rules as your prose specification above (1-to-1 clause-to-branch parity, O1-O6 non-Oracle). "
                "Output inside ```python ... ```.",
                prev_id,
            )
            _acc(r2)
            prev_id = r2.get("interaction_id") or prev_id
            tool_f = _extract_code_block(str(r2.get("content") or ""), "python")
            generation_sequence.append("tool")
        else:
            r1 = call_fn(
                sys_inst,
                context_block
                + f"\n\nStep 1 (Tool First): Implement `/work/tools/{tool_name}` (O1-O6 non-Oracle CLI tool) "
                "inside ```python ... ```.",
                prev_id,
            )
            _acc(r1)
            prev_id = r1.get("interaction_id") or prev_id
            tool_f = _extract_code_block(str(r1.get("content") or ""), "python")
            generation_sequence.append("tool")

            r2 = call_fn(
                sys_inst,
                f"Step 2 (Aligned Prose Second): Now write the concise domain specification (target <= {cap_words} words) "
                "encoding the EXACT same domain rules implemented in your tool above (1-to-1 clause-to-branch parity). "
                "Wrap inside <capsule>...</capsule> tags.",
                prev_id,
            )
            _acc(r2)
            prev_id = r2.get("interaction_id") or prev_id
            text_f = _extract_tagged_section(str(r2.get("content") or ""), "capsule") or str(r2.get("content") or "").strip()
            generation_sequence.append("text")

        # Up to max_rounds verification/repair loop on tool_F (+ synced text_F if updated).
        # When `verify_tool_fn` is None (standard CLI frontier mode), verification runs ONLY
        # O2 static linting + Gate-2 Podman smoke test (NEVER fabricating synthetic example passes!).
        round_history: list[dict[str, Any]] = []
        final_lint = lint_tool_o2_compliance(tool_f, family)
        final_smoke: dict[str, Any] = {"gate2_passed": False}

        for rnd in range(1, max_rounds + 1):
            final_lint = lint_tool_o2_compliance(tool_f, family)
            if smoke_fn is not None:
                final_smoke = smoke_fn(tool_f, family, examples[0]["data_dir"] if examples else None)
            else:
                final_smoke = run_gate2_smoke_test(
                    tool_f, family, sample_data_dir=(examples[0]["data_dir"] if examples else None)
                )

            if verify_tool_fn is not None:
                ex_results = verify_tool_fn(tool_f, examples, rnd)
                n_pass: int | None = sum(1 for er in ex_results if er.get("passed"))
                examples_ok = n_pass == len(ex_results)
                fb_text: str | None = format_zero_leak_feedback(ex_results)
                verif_mode = "custom_example_verifier"
            else:
                n_pass = None
                examples_ok = True
                fb_text = None
                verif_mode = "o2_lint_and_gate2_smoke"

            round_history.append(
                {
                    "round": rnd,
                    "verification_mode": verif_mode,
                    "linter_ok": final_lint["ok"],
                    "hard_errors": final_lint["hard_errors"],
                    "gate2_passed": bool(final_smoke.get("gate2_passed")),
                    "examples_passed": n_pass,
                    "examples_total": len(examples),
                }
            )
            if final_lint["ok"] and final_smoke.get("gate2_passed") and examples_ok:
                break
            if rnd < max_rounds:
                rep_parts = [
                    f"Repair round {rnd}: fix the issues below and return the updated tool in ```python ... ``` "
                    "(and updated <capsule>...</capsule> if any domain rule changed).",
                    f"O2 linter errors: {final_lint['hard_errors']}",
                    f"Gate-2 smoke test passed: {final_smoke.get('gate2_passed')} "
                    f"(rc={final_smoke.get('help_rc')}; snippet={final_smoke.get('output_snippet', '')[:300]})",
                ]
                if fb_text is not None:
                    rep_parts.append(fb_text)
                rr = call_fn(sys_inst, "\n".join(rep_parts), prev_id)
                _acc(rr)
                prev_id = rr.get("interaction_id") or prev_id
                rc_txt = str(rr.get("content") or "")
                tool_f = _extract_code_block(rc_txt, "python")
                maybe_cap = _extract_tagged_section(rc_txt, "capsule")
                if maybe_cap:
                    text_f = maybe_cap

        wall_s = round(time.time() - t0, 2)
        text_path = out_dir / "text_F_capsule.txt"
        tool_path = out_dir / "tool_F_artifact.py"
        text_clean = text_f.strip() + "\n"
        text_path.write_text(text_clean, encoding="utf-8")
        tool_path.write_text(tool_f, encoding="utf-8")

        wc_f = word_count(text_clean)
        meta = {
            "author_type": "frontier",
            "model": model,
            "service_tier": service_tier,
            "thinking_level": thinking_level,
            "saw_human_kf": False,
            "family": family,
            "tool_filename": tool_name,
            "artifact_id": art_id,
            "generation_order": gen_order,
            "generation_sequence": generation_sequence,
            "text_F": {
                "arm": "text_F",
                "artifact_path": str(text_path),
                "artifact_sha256": sha256_text(text_clean),
                "word_count": wc_f,
                "soft_word_cap": cap_words,
                "exceeds_soft_word_cap": wc_f > cap_words,
                "itt_retained": True,
            },
            "tool_F": {
                "arm": "tool_F",
                "artifact_path": str(tool_path),
                "artifact_sha256": sha256_text(tool_f),
                "linter_report": final_lint,
                "gate2_passed": bool(final_smoke.get("gate2_passed")),
                "gate2_detail": final_smoke,
                "itt_retained": True,
            },
            "max_rounds": max_rounds,
            "rounds_used": len(round_history),
            "authoring_tokens": {k: v for k, v in totals.items() if k != "est_cost_usd"},
            "est_cost_usd": round(float(totals["est_cost_usd"]), 6),
            "wall_seconds": wall_s,
            "round_history": round_history,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return meta
    finally:
        if http_client is not None:
            http_client.close()


# ---------------------------------------------------------------------------
# 6. Blinded Clause-to-Branch Bijection Audit Template (`Q3-3`)
# ---------------------------------------------------------------------------
def _segment_prose_clauses(text: str) -> list[dict[str, Any]]:
    raw = [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\n+", text.strip()) if s.strip()]
    return [{"clause_id": f"C{i:02d}", "text": s} for i, s in enumerate(raw, 1)]


def _extract_tool_branches(source: str) -> list[dict[str, Any]]:
    branches: list[dict[str, Any]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [{"branch_id": "B00", "kind": "syntax_error", "lineno": 0, "summary": "Unparseable Python source"}]
    idx = 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            branches.append(
                {"branch_id": f"B{idx:02d}", "kind": "function", "name": node.name, "lineno": node.lineno}
            )
            idx += 1
        elif isinstance(node, ast.If):
            test_src = ast.unparse(node.test) if hasattr(ast, "unparse") else "if_cond"
            branches.append(
                {"branch_id": f"B{idx:02d}", "kind": "if_branch", "condition": test_src[:120], "lineno": node.lineno}
            )
            idx += 1
    branches.sort(key=lambda b: (int(b["lineno"]), b["branch_id"]))
    return branches


def generate_clause_branch_audit_template(
    artifacts_manifest: dict[str, Any],
    *,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generate blinded clause-to-branch bijection audit table for BOTH `(text_F, tool_F)` and `(K_f, tool_SelfCompile)` (`Q3-3`)."""
    pairs: list[dict[str, Any]] = []

    # 1. Frontier pairs: (text_F, tool_F)
    for fam, art_map in sorted((artifacts_manifest.get("frontier") or {}).items()):
        for art_id, meta in sorted(art_map.items()):
            tp = Path(meta["text_F"]["artifact_path"])
            cp = Path(meta["tool_F"]["artifact_path"])
            text_src = tp.read_text(encoding="utf-8") if tp.is_file() else ""
            tool_src = cp.read_text(encoding="utf-8") if cp.is_file() else ""
            blind_id = "audit_" + hashlib.sha256(f"F:{fam}:{art_id}".encode()).hexdigest()[:10]
            pairs.append(
                {
                    "blind_pair_id": blind_id,
                    "pair_type": "frontier_text_F_vs_tool_F",
                    "family": fam,
                    "artifact_id": art_id,
                    "generation_order": meta.get("generation_order"),
                    "text_sha256": meta["text_F"]["artifact_sha256"],
                    "tool_sha256": meta["tool_F"]["artifact_sha256"],
                    "word_count": meta["text_F"]["word_count"],
                    "soft_word_cap": meta["text_F"]["soft_word_cap"],
                    "o2_linter_ok": meta["tool_F"]["linter_report"]["ok"],
                    "o2_hard_errors": meta["tool_F"]["linter_report"]["hard_errors"],
                    "gate2_passed": meta["tool_F"]["gate2_passed"],
                    "prose_clauses": _segment_prose_clauses(text_src),
                    "tool_branches": _extract_tool_branches(tool_src),
                    "bijection_mapping": [],
                    "unmatched_prose_clauses": [],
                    "unmatched_tool_branches": [],
                    "audit_status": "pending_blinded_review",
                }
            )

    # 2. Self-compile pairs: (K_f, tool_SelfCompile)
    for profile, fam_map in sorted((artifacts_manifest.get("tool_SelfCompile") or {}).items()):
        for fam, art_map in sorted(fam_map.items()):
            kf_text = CAPSULES[fam]
            kf_sha = sha256_text(kf_text)
            for art_id, meta in sorted(art_map.items()):
                cp = Path(meta["artifact_path"])
                tool_src = cp.read_text(encoding="utf-8") if cp.is_file() else ""
                blind_id = "audit_" + hashlib.sha256(f"SC:{profile}:{fam}:{art_id}".encode()).hexdigest()[:10]
                pairs.append(
                    {
                        "blind_pair_id": blind_id,
                        "pair_type": "human_Kf_vs_tool_SelfCompile",
                        "profile": profile,
                        "family": fam,
                        "artifact_id": art_id,
                        "text_sha256": kf_sha,
                        "tool_sha256": meta["artifact_sha256"],
                        "word_count": word_count(kf_text),
                        "soft_word_cap": soft_word_cap_for_family(fam),
                        "o2_linter_ok": meta["linter_report"]["ok"],
                        "o2_hard_errors": meta["linter_report"]["hard_errors"],
                        "gate2_passed": meta["gate2_passed"],
                        "prose_clauses": _segment_prose_clauses(kf_text),
                        "tool_branches": _extract_tool_branches(tool_src),
                        "bijection_mapping": [],
                        "unmatched_prose_clauses": [],
                        "unmatched_tool_branches": [],
                        "audit_status": "pending_blinded_review",
                    }
                )

    template = {
        "schema_version": 1,
        "audit_scope": "Q3-3_clause_to_branch_bijection",
        "n_pairs": len(pairs),
        "pairs": pairs,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return template


# ---------------------------------------------------------------------------
# 7. Full Authoring Orchestration Helper & CLI
# ---------------------------------------------------------------------------
def build_artifacts_manifest(
    artifacts_root: Path,
    *,
    frontier_metas: dict[str, dict[str, dict[str, Any]]] | None = None,
    self_compile_metas: dict[str, dict[str, dict[str, dict[str, Any]]]] | None = None,
    self_refine_metas: dict[str, dict[str, dict[str, dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Assemble and persist `artifacts_manifest.json` + `clause_branch_audit_template.json`."""
    manifest = {
        "schema_version": 1,
        "families": list(P3_FAMILIES),
        "artifact_ids": list(P3_ARTIFACT_IDS),
        "frontier_order_schedule": {k: list(v) for k, v in FRONTIER_ORDER_SCHEDULE.items()},
        "frontier": frontier_metas or {},
        "tool_SelfCompile": self_compile_metas or {},
        "text_SelfRefine": self_refine_metas or {},
    }
    artifacts_root.mkdir(parents=True, exist_ok=True)
    (artifacts_root / "artifacts_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    generate_clause_branch_audit_template(
        manifest, out_path=artifacts_root / "clause_branch_audit_template.json"
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="P3 Author & Self-Compilation Ladder Authoring Orchestrator")
    ap.add_argument(
        "--mode",
        choices=["frontier", "self-compile", "self-refine", "self-both", "audit-template"],
        required=True,
    )
    ap.add_argument("--author-dev-dir", default=str(REPO_ROOT / "benchmarks/rq2_p3_author_dev"))
    ap.add_argument("--artifacts-root", default=str(REPO_ROOT / "runs/rq2_p3_artifacts"))
    ap.add_argument("--families", default="R,N,S")
    ap.add_argument("--profile", choices=sorted(LOCAL_AUTHOR_PROFILES), default=None)
    ap.add_argument("--model", default=None, help="Optional served model override")
    ap.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    ap.add_argument("--api-base-url", default=DEFAULT_VLLM_URL)
    ap.add_argument("--api-style", default="vllm")
    ap.add_argument("--key-path", default=str(DEFAULT_KEY_PATH))
    ap.add_argument("--max-usd", type=float, default=15.0)
    ap.add_argument(
        "--allow-live-aistudio",
        action="store_true",
        help="Required explicit safety flag before spending USD on Google AI Studio",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    artifacts_root = Path(args.artifacts_root)
    dev_dir = Path(args.author_dev_dir)
    fams = [f.strip() for f in args.families.split(",") if f.strip()]

    man_path = artifacts_root / "artifacts_manifest.json"
    existing = (
        json.loads(man_path.read_text(encoding="utf-8"))
        if man_path.is_file()
        else {"frontier": {}, "tool_SelfCompile": {}, "text_SelfRefine": {}}
    )
    frontier_metas = existing.get("frontier") or {}
    sc_metas = existing.get("tool_SelfCompile") or {}
    sr_metas = existing.get("text_SelfRefine") or {}

    if args.mode == "audit-template":
        tpl = generate_clause_branch_audit_template(
            existing, out_path=artifacts_root / "clause_branch_audit_template.json"
        )
        print(f"Wrote clause-to-branch audit template with {tpl['n_pairs']} pairs.")
        return 0

    if args.mode == "frontier":
        for fam in fams:
            examples = _load_author_examples(dev_dir, fam)
            frontier_metas.setdefault(fam, {})
            for idx, art_id in enumerate(P3_ARTIFACT_IDS):
                meta = author_frontier_session(
                    family=fam,
                    artifact_idx=idx,
                    examples=examples,
                    out_dir=artifacts_root / "frontier" / fam / art_id,
                    max_rounds=args.max_rounds,
                    key_path=Path(args.key_path),
                    max_usd=args.max_usd,
                    allow_live_aistudio=args.allow_live_aistudio,
                )
                frontier_metas[fam][art_id] = meta
    else:
        if not args.profile:
            raise SystemExit("ERROR: --profile is required for local self-authoring modes.")
        prof = args.profile
        for fam in fams:
            examples = _load_author_examples(dev_dir, fam)
            if args.mode in ("self-compile", "self-both"):
                sc_metas.setdefault(prof, {}).setdefault(fam, {})
                for idx, art_id in enumerate(P3_ARTIFACT_IDS):
                    sc_metas[prof][fam][art_id] = author_self_compile_session(
                        profile=prof,
                        family=fam,
                        artifact_idx=idx,
                        examples=examples,
                        out_dir=artifacts_root / "tool_SelfCompile" / prof / fam / art_id,
                        max_rounds=args.max_rounds,
                        api_base_url=args.api_base_url,
                        api_style=args.api_style,
                        model_override=args.model,
                    )
            if args.mode in ("self-refine", "self-both"):
                sr_metas.setdefault(prof, {}).setdefault(fam, {})
                for idx, art_id in enumerate(P3_ARTIFACT_IDS):
                    sr_metas[prof][fam][art_id] = author_self_refine_session(
                        profile=prof,
                        family=fam,
                        artifact_idx=idx,
                        examples=examples,
                        out_dir=artifacts_root / "text_SelfRefine" / prof / fam / art_id,
                        max_rounds=args.max_rounds,
                        api_base_url=args.api_base_url,
                        api_style=args.api_style,
                        model_override=args.model,
                    )

    build_artifacts_manifest(
        artifacts_root,
        frontier_metas=frontier_metas,
        self_compile_metas=sc_metas,
        self_refine_metas=sr_metas,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
