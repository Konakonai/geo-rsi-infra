"""NPI ("Naive Pipeline Illusion") Pre-Pilot Scoring Harness (`benchmarks/score_p2b_npi.py`).

Implements the pre-pilot, outcome-blind family classification rubric from
`docs/gemini-review/10-1217-p1-and-p3-p2b-review.md` (B4, Q4-1):

Given a family's 3 burned/dev cases (e.g., `8000..8199` for R/N/S calibration or
`8390..8399` for P2b candidate families) and 2 independent naive scripts
(`naive_a.py`, `naive_b.py`):
  1. Executes each script on each dev case in an isolated workspace (by default
     inside `localhost/geo-rsi-sandbox:v1` with `--network=none` and read-only
     `data/` mount — zero visibility of `hidden/`).
  2. Measures three deterministic rubric metrics per script:
       - `E` in {0, 1}: executed cleanly (`rc == 0`, no timeout) AND wrote a
         syntactically valid JSON object `answer.json` on >= 2/3 dev cases.
       - `W` in {0, 1}: silent wrong — executed cleanly with valid `answer.json`
         AND failed `benchmarks.score.score_answer` on >= 2/3 dev cases.
       - `L` (int): non-empty, non-comment lines of code (excluding blank lines,
         `#` comments, and standalone docstring-only lines).
  3. Classifies the family deterministically:
       - `pred_le_0`: BOTH scripts satisfy `E == 1 and W == 1 and L <= 30`
       - `pred_gt_0`: BOTH scripts satisfy `E == 0 or L > 45`
       - `uncertain`: all other outcomes (excluded from confirmatory H6; descriptive only)
  4. Writes a timestamped, SHA-256-audited JSON report suitable for locking under
     git tag `p2b-pred-v1` prior to any P2b pilot run.

Note: Never edits any frozen Study-1/P2a files; imports `benchmarks.score` read-only.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.score import classify_failure, flatten, score_answer  # noqa: E402

DEFAULT_OCI_IMAGE = os.environ.get("GEO_RSI_OCI_IMAGE", "localhost/geo-rsi-sandbox:v1")
DEFAULT_MAX_LOC_LE_0 = 30
DEFAULT_MIN_LOC_GT_0 = 45
DEFAULT_MIN_CASE_FRAC = 2.0 / 3.0
DEFAULT_TIMEOUT_S = 60

EXPECTED_CALIBRATION_CLASSES: dict[str, str] = {
    "R": "pred_le_0",
    "N": "pred_gt_0",
    "S": "pred_gt_0",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _standalone_docstring_lines(source: str) -> set[int]:
    """Return 1-based line numbers occupied purely by standalone string-literal docstrings."""
    doc_lines: set[int] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return doc_lines
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                expr = node.body[0]
                start = getattr(expr, "lineno", None)
                end = getattr(expr, "end_lineno", start)
                if start is not None and end is not None:
                    for ln in range(start, end + 1):
                        doc_lines.add(ln)
    return doc_lines


def count_nonempty_noncomment_loc(source: str) -> int:
    """Count non-empty, non-comment code lines (excluding standalone docstrings).

    Falls back to simple line-based filtering if `source` has a syntax error.
    """
    doc_lines = _standalone_docstring_lines(source)
    code_lines: set[int] = set()
    try:
        toks = tokenize.generate_tokens(io.StringIO(source).readline)
        skip_types = {
            tokenize.COMMENT,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
            tokenize.ENCODING,
        }
        for tok in toks:
            if tok.type in skip_types:
                continue
            if not tok.string.strip():
                continue
            s_ln = tok.start[0]
            e_ln = tok.end[0]
            for ln in range(s_ln, e_ln + 1):
                if ln not in doc_lines:
                    code_lines.add(ln)
        return len(code_lines)
    except (tokenize.TokenError, IndentationError):
        cnt = 0
        for ln, raw in enumerate(source.splitlines(), 1):
            st = raw.strip()
            if not st or st.startswith("#") or ln in doc_lines:
                continue
            cnt += 1
        return cnt


def discover_dev_cases(cases_dir: Path, case_names: list[str] | None = None) -> list[Path]:
    """Discover valid benchmark case directories (containing input/data + hidden/truth.json)."""
    if not cases_dir.is_dir():
        raise FileNotFoundError(f"Cases directory not found: {cases_dir}")
    if case_names:
        out: list[Path] = []
        for cname in case_names:
            cdir = cases_dir / cname
            if not (cdir / "input" / "data").is_dir() or not (cdir / "hidden" / "truth.json").is_file():
                raise FileNotFoundError(f"Invalid case directory (missing input/data or hidden/truth.json): {cdir}")
            out.append(cdir)
        return out

    found = [
        d
        for d in sorted(cases_dir.iterdir())
        if d.is_dir()
        and (d / "input" / "data").is_dir()
        and (d / "hidden" / "truth.json").is_file()
    ]
    if not found:
        raise FileNotFoundError(f"No valid case directories found under: {cases_dir}")
    return found


def _resolve_runner_mode(runner: str) -> str:
    if runner in ("podman", "local"):
        return runner
    if runner != "auto":
        raise ValueError(f"Unsupported runner mode: {runner!r} (expected 'podman', 'local', or 'auto')")
    if shutil.which("podman") is not None:
        return "podman"
    return "local"


def execute_naive_script_on_case(
    script_path: Path,
    case_dir: Path,
    *,
    runner: str = "podman",
    oci_image: str = DEFAULT_OCI_IMAGE,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run `script_path` on a single case in an isolated workspace and score its `answer.json`."""
    mode = _resolve_runner_mode(runner)
    data_dir = (case_dir / "input" / "data").resolve()
    prompt_path = (case_dir / "input" / "prompt.md").resolve()
    truth = json.loads((case_dir / "hidden" / "truth.json").read_text(encoding="utf-8"))
    audit_p = case_dir / "hidden" / "audit.json"
    audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.is_file() else {"variants": {}}

    with tempfile.TemporaryDirectory(prefix="p2b_npi_") as td:
        work = Path(td) / "work"
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy2(script_path, work / "naive_solve.py")
        if prompt_path.is_file():
            shutil.copy2(prompt_path, work / "prompt.md")

        t0 = time.monotonic()
        timed_out = False
        rc = -1
        stdout_txt = ""
        stderr_txt = ""

        if mode == "podman":
            # Mount work rw and case input/data strictly ro (hidden/ never mounted!)
            cmd = [
                "podman",
                "run",
                "--rm",
                "--network=none",
                "--memory=4g",
                "--cpus=2",
                "-v",
                f"{work}:/work:rw",
                "-v",
                f"{data_dir}:/work/data:ro",
                "-w",
                "/work",
                oci_image,
                "python3",
                "/work/naive_solve.py",
            ]
            run_cwd = None
        else:
            # Isolated local subprocess (for running inside geo-rsi-sandbox container during unit tests)
            os.symlink(data_dir, work / "data", target_is_directory=True)
            cmd = [sys.executable, str(work / "naive_solve.py")]
            run_cwd = str(work)

        try:
            proc = subprocess.run(
                cmd,
                cwd=run_cwd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            rc = int(proc.returncode)
            stdout_txt = proc.stdout or ""
            stderr_txt = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = 124
            stdout_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr_txt = (exc.stderr or "") if isinstance(exc.stderr, str) else f"TIMEOUT after {timeout_s}s"
        elapsed_s = round(time.monotonic() - t0, 3)

        ans_path = work / "answer.json"
        ans_obj: dict[str, Any] | None = None
        valid_answer_json = False
        parse_error: str | None = None
        if ans_path.is_file():
            try:
                loaded = json.loads(ans_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and len(loaded) > 0:
                    ans_obj = loaded
                    valid_answer_json = True
                else:
                    parse_error = "answer.json is not a non-empty JSON object"
            except (OSError, ValueError) as exc:
                parse_error = f"JSON parse error: {exc}"
        else:
            parse_error = "answer.json not created"

        executed_cleanly = (rc == 0) and (not timed_out) and valid_answer_json

        if ans_obj is not None:
            verdict = score_answer(truth, ans_obj)
            got_flat = flatten({str(k): v for k, v in ans_obj.items()})
            diag = classify_failure(got_flat, verdict, truth, audit)
            scorer_pass = bool(verdict["pass"])
            diagnosis_state = diag["diagnosis_state"]
            diagnosis_label = diag["label"]
            n_ok = int(verdict["n_ok"])
            n_fields = int(verdict["n"])
        else:
            scorer_pass = False
            diagnosis_state = "no_valid_answer"
            diagnosis_label = "no_valid_answer"
            n_ok = 0
            n_fields = len(flatten(truth["answer"]))

        silent_wrong = executed_cleanly and (not scorer_pass)

        return {
            "case": case_dir.name,
            "runner": mode,
            "returncode": rc,
            "timed_out": timed_out,
            "elapsed_s": elapsed_s,
            "valid_answer_json": valid_answer_json,
            "executed_cleanly": executed_cleanly,
            "scorer_pass": scorer_pass,
            "silent_wrong": silent_wrong,
            "n_ok": n_ok,
            "n_fields": n_fields,
            "diagnosis_state": diagnosis_state,
            "diagnosis_label": diagnosis_label,
            "parse_error": parse_error,
            "stdout_tail": stdout_txt[-500:],
            "stderr_tail": stderr_txt[-500:],
        }


def evaluate_naive_script(
    script_path: Path,
    case_dirs: list[Path],
    *,
    rater_id: str,
    runner: str = "podman",
    oci_image: str = DEFAULT_OCI_IMAGE,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    min_case_frac: float = DEFAULT_MIN_CASE_FRAC,
) -> dict[str, Any]:
    """Evaluate one independent naive script across all dev cases and compute (E, W, L)."""
    if not script_path.is_file():
        raise FileNotFoundError(f"Naive script not found: {script_path}")
    src = script_path.read_text(encoding="utf-8")
    loc = count_nonempty_noncomment_loc(src)
    script_sha = sha256_file(script_path)

    case_results = [
        execute_naive_script_on_case(
            script_path,
            cdir,
            runner=runner,
            oci_image=oci_image,
            timeout_s=timeout_s,
        )
        for cdir in case_dirs
    ]
    n_cases = len(case_results)
    threshold = max(1, int(math.ceil(min_case_frac * n_cases - 1e-12)))

    n_executed_clean = sum(1 for r in case_results if r["executed_cleanly"])
    n_silent_wrong = sum(1 for r in case_results if r["silent_wrong"])
    n_scorer_pass = sum(1 for r in case_results if r["scorer_pass"])
    n_scorer_fail_any = sum(1 for r in case_results if not r["scorer_pass"])

    E = 1 if n_executed_clean >= threshold else 0
    W = 1 if n_silent_wrong >= threshold else 0

    return {
        "rater_id": rater_id,
        "script_path": str(script_path),
        "script_sha256": script_sha,
        "L": int(loc),
        "E": int(E),
        "W": int(W),
        "n_cases": n_cases,
        "threshold_cases": threshold,
        "n_executed_clean": n_executed_clean,
        "n_silent_wrong": n_silent_wrong,
        "n_scorer_pass": n_scorer_pass,
        "n_scorer_fail_any": n_scorer_fail_any,
        "cases": case_results,
    }


def classify_npi_pair(
    rater_a: dict[str, Any],
    rater_b: dict[str, Any],
    *,
    max_loc_le_0: int = DEFAULT_MAX_LOC_LE_0,
    min_loc_gt_0: int = DEFAULT_MIN_LOC_GT_0,
) -> dict[str, Any]:
    """Deterministic Q4-1 NPI classification rule on two independent naive raters."""
    def _is_le_0(r: dict[str, Any]) -> bool:
        return int(r["E"]) == 1 and int(r["W"]) == 1 and int(r["L"]) <= max_loc_le_0

    def _is_gt_0(r: dict[str, Any]) -> bool:
        return int(r["E"]) == 0 or int(r["L"]) > min_loc_gt_0

    a_le = _is_le_0(rater_a)
    b_le = _is_le_0(rater_b)
    a_gt = _is_gt_0(rater_a)
    b_gt = _is_gt_0(rater_b)

    if a_le and b_le:
        cls = "pred_le_0"
        eligible_h6 = True
        reason = f"Both raters satisfy E=1, W=1, L<={max_loc_le_0}"
    elif a_gt and b_gt:
        cls = "pred_gt_0"
        eligible_h6 = True
        reason = f"Both raters satisfy E=0 or L>{min_loc_gt_0}"
    else:
        cls = "uncertain"
        eligible_h6 = False
        reason = (
            f"Raters do not jointly meet pred_le_0 ({a_le}, {b_le}) "
            f"or pred_gt_0 ({a_gt}, {b_gt}); excluded from H6 (descriptive only)"
        )

    return {
        "classification": cls,
        "eligible_for_h6": eligible_h6,
        "reason": reason,
        "rater_a_flags": {"le_0": a_le, "gt_0": a_gt},
        "rater_b_flags": {"le_0": b_le, "gt_0": b_gt},
    }


def score_family_npi(
    *,
    family: str,
    cases_dir: Path,
    naive_a: Path,
    naive_b: Path,
    case_names: list[str] | None = None,
    runner: str = "podman",
    oci_image: str = DEFAULT_OCI_IMAGE,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    max_loc_le_0: int = DEFAULT_MAX_LOC_LE_0,
    min_loc_gt_0: int = DEFAULT_MIN_LOC_GT_0,
    min_case_frac: float = DEFAULT_MIN_CASE_FRAC,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run full NPI rubric for one family across 2 independent naive scripts and emit report."""
    case_dirs = discover_dev_cases(cases_dir, case_names=case_names)
    if len(case_dirs) < 3:
        raise ValueError(
            f"NPI rubric requires at least 3 dev cases (got {len(case_dirs)} in {cases_dir})"
        )

    res_a = evaluate_naive_script(
        naive_a,
        case_dirs,
        rater_id="naive_a",
        runner=runner,
        oci_image=oci_image,
        timeout_s=timeout_s,
        min_case_frac=min_case_frac,
    )
    res_b = evaluate_naive_script(
        naive_b,
        case_dirs,
        rater_id="naive_b",
        runner=runner,
        oci_image=oci_image,
        timeout_s=timeout_s,
        min_case_frac=min_case_frac,
    )
    verdict = classify_npi_pair(
        res_a,
        res_b,
        max_loc_le_0=max_loc_le_0,
        min_loc_gt_0=min_loc_gt_0,
    )

    body = {
        "schema_version": "p2b-npi-v1",
        "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "family": family,
        "cases_dir": str(cases_dir),
        "cases": [c.name for c in case_dirs],
        "runner": _resolve_runner_mode(runner),
        "oci_image": oci_image if _resolve_runner_mode(runner) == "podman" else None,
        "thresholds": {
            "max_loc_le_0": max_loc_le_0,
            "min_loc_gt_0": min_loc_gt_0,
            "min_case_frac": round(min_case_frac, 6),
            "timeout_s": timeout_s,
        },
        "raters": {
            "naive_a": res_a,
            "naive_b": res_b,
        },
        **verdict,
    }
    report_sha = sha256_bytes(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    report = {**body, "report_sha256": report_sha}

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def check_rns_calibration(family_reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Verify Q4-1 calibration gate on known families: R -> pred_le_0, N -> pred_gt_0, S -> pred_gt_0."""
    checks: dict[str, dict[str, Any]] = {}
    all_ok = True
    for fam, expected in EXPECTED_CALIBRATION_CLASSES.items():
        got = family_reports.get(fam, {}).get("classification")
        ok = got == expected
        if not ok:
            all_ok = False
        checks[fam] = {"expected": expected, "got": got, "ok": ok}
    return {"calibration_ok": all_ok, "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Score a candidate family with the pre-pilot NPI (Naive Pipeline Illusion) rubric."
    )
    ap.add_argument("--family", required=True, help="Family identifier (e.g., N4, P, V, F, H, R, N, S)")
    ap.add_argument("--cases-dir", required=True, help="Directory containing >= 3 burned/dev case subdirectories")
    ap.add_argument("--case", action="append", default=None, help="Optional explicit case subdirectory name(s) (repeatable)")
    ap.add_argument("--naive-a", required=True, help="Path to independent naive script A")
    ap.add_argument("--naive-b", required=True, help="Path to independent naive script B")
    ap.add_argument("--runner", choices=["podman", "local", "auto"], default="podman")
    ap.add_argument("--oci-image", default=DEFAULT_OCI_IMAGE)
    ap.add_argument("--timeout-s", type=int, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--max-loc-le-0", type=int, default=DEFAULT_MAX_LOC_LE_0)
    ap.add_argument("--min-loc-gt-0", type=int, default=DEFAULT_MIN_LOC_GT_0)
    ap.add_argument("--out", default=None, help="Optional output JSON report path")
    args = ap.parse_args()

    rep = score_family_npi(
        family=args.family,
        cases_dir=Path(args.cases_dir),
        naive_a=Path(args.naive_a),
        naive_b=Path(args.naive_b),
        case_names=args.case,
        runner=args.runner,
        oci_image=args.oci_image,
        timeout_s=args.timeout_s,
        max_loc_le_0=args.max_loc_le_0,
        min_loc_gt_0=args.min_loc_gt_0,
        out_json=Path(args.out) if args.out else None,
    )
    ra = rep["raters"]["naive_a"]
    rb = rep["raters"]["naive_b"]
    print(
        f"NPI [{rep['family']}] -> {rep['classification']} (H6_eligible={rep['eligible_for_h6']}) | "
        f"A:(E={ra['E']},W={ra['W']},L={ra['L']}) B:(E={rb['E']},W={rb['W']},L={rb['L']}) | "
        f"sha={rep['report_sha256'][:12]}"
    )


if __name__ == "__main__":
    main()
