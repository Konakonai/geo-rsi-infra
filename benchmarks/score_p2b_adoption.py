#!/usr/bin/env python3
"""P2b Amendment A2: outcome-blind tool-adoption probe for `H6` direction labels.

Replaces the void `C-B1` NPI instrument (`docs/PREREG_V2B.md` §2.6). For each family the
probe runs the study models (`qwen4`, `gemma4`) in arm `a7_active` and measures how often
they voluntarily run the family's active tool. Study 1 (Stage 6) located the sign of
`theta75 = pass(a7_active) - pass(a5_passive_ksys)` in exactly this behaviour: both models
ran the `N`/`S` tools in `400/400` rollouts (`theta75 > 0`), while on `R` `31%` (`qwen4`)
and `62%` (`gemma4`) of rollouts skipped `radiometry.py` (`theta75 < 0`).

Outcome blindness: this module reads only the per-attempt command log (`log.jsonl`), the
agent-written `*.py` scripts, and two non-outcome fields of `result.json`
(`termination`, `llm_turns`). It never opens `answer.json`, `hidden/`, or any scorer.

Per rollout:
  - `invoked_shell`: a logged shell command runs the active tool via Python with a real
    processing subcommand (help/selftest excluded), using the frozen Study-1 clause parser
    (`rq2_runner._is_python_tool_exec`).
  - `invoked_subprocess`: an agent script that was executed contains the tool name, the
    processing subcommand (if the tool has subcommands) and a subprocess call.
  - `adopted = invoked_shell or invoked_subprocess`.
  - Invalid (excluded) when `termination == "transport_error"` (after the runner's
    attempt-level retries) or `llm_turns == 0`.

Per family (pre-registered rule, §2.6):
  - Each model needs `>= ceil(0.8 * n_cases)` valid rollouts, else `uncertain`.
  - `pooled = adopted / valid` over both models.
  - `pred_gt_0` if `pooled >= 0.90` and every model `>= 0.80`;
    `pred_le_0` if `pooled <= 0.75`; `uncertain` otherwise.

Calibration (`--calibrate`, families `R`, `N`, `S` on `benchmarks/rq2_rns_pilot`) must give
`R -> pred_le_0`, `N -> pred_gt_0`, `S -> pred_gt_0`; candidate labelling (`--label`)
refuses to run without a passing, integrity-verified calibration report. No threshold
revision is allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from rq2_runner import _is_python_tool_exec, _split_shell_clauses, _strip_py_comments  # noqa: E402

SCHEMA_VERSION = "p2b-adoption-v1"
ARM = "a7_active"
PROFILES: tuple[str, ...] = ("qwen4", "gemma4")

FAMILY_TOOL: dict[str, str] = {
    "R": "radiometry.py",
    "N": "osm_graph.py",
    "S": "gtfs_service.py",
    "N4": "deaccumulate.py",
    "P": "conservative_resample.py",
    "V": "vector_clean.py",
    "F": "gauge_datum.py",
    "H": "hydro_flow.py",
}
# Processing subcommands (R/N/S identical to frozen rq2_runner._V2_ACTIVE_SUBCMDS; N4 has none).
FAMILY_SUBCMDS: dict[str, frozenset[str] | None] = {
    "R": frozenset({"calibrate", "qa-bits"}),
    "N": frozenset({"build"}),
    "S": frozenset({"departures"}),
    "N4": None,
    "P": frozenset({"resample"}),
    "V": frozenset({"clean"}),
    "F": frozenset({"inundate"}),
    "H": frozenset({"route"}),
}
FAMILY_MIN_ARGS: dict[str, int] = {"N4": 2}

CALIBRATION_FAMILIES: tuple[str, ...] = ("R", "N", "S")
CANDIDATE_FAMILIES: tuple[str, ...] = ("N4", "P", "V", "F", "H")
EXPECTED_CALIBRATION: dict[str, str] = {"R": "pred_le_0", "N": "pred_gt_0", "S": "pred_gt_0"}
FAMILY_ORDER: tuple[str, ...] = ("N4", "P", "V", "F", "H")

GT0_MIN_POOLED = 0.90
GT0_MIN_PER_MODEL = 0.80
LE0_MAX_POOLED = 0.75
MIN_VALID_FRAC = 0.80

_SUBPROC_RE = re.compile(r"\b(?:subprocess\.(?:run|call|check_call|check_output|Popen)|os\.system|os\.popen)\s*\(")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _read_events(attempt_dir: Path) -> list[dict[str, Any]]:
    log_path = attempt_dir / "log.jsonl"
    events: list[dict[str, Any]] = []
    if not log_path.exists():
        return events
    for raw in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if rec.get("event") == "tool_exec":
            events.append(rec)
    return events


def _script_runs_tool(src: str, tool: str, subcmds: frozenset[str] | None) -> bool:
    s = _strip_py_comments(src)
    if tool not in s or not _SUBPROC_RE.search(s):
        return False
    if subcmds is None:
        return True
    return any(re.search(rf"['\"]{re.escape(sc)}['\"]", s) for sc in subcmds)


def adoption_from_attempt(attempt_dir: Path, family: str) -> dict[str, Any]:
    """Outcome-blind adoption telemetry for one `a7_active` attempt directory."""
    if family not in FAMILY_TOOL:
        raise ValueError(f"Unknown family {family!r}")
    tool = FAMILY_TOOL[family]
    subcmds = FAMILY_SUBCMDS[family]
    min_args = FAMILY_MIN_ARGS.get(family, 0)

    termination = None
    llm_turns = None
    rf = attempt_dir / "result.json"
    if rf.exists():
        res = json.loads(rf.read_text(encoding="utf-8"))
        termination = res.get("termination")
        llm_turns = res.get("llm_turns")
    valid = rf.exists() and termination != "transport_error" and bool(llm_turns)

    events = _read_events(attempt_dir)
    invoked_shell = False
    invoked_shell_rc0 = False
    executed_cmds: list[str] = []
    for ev in events:
        cmd = ev.get("command") or ""
        executed_cmds.append(cmd)
        if any(
            _is_python_tool_exec(cl, tool, required_subcmds=set(subcmds) if subcmds else None, require_min_args=min_args)
            for cl in _split_shell_clauses(cmd)
        ):
            invoked_shell = True
            if ev.get("exit_code") == 0:
                invoked_shell_rc0 = True

    invoked_subprocess = False
    for pyf in sorted(attempt_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8", errors="ignore")
        if not _script_runs_tool(src, tool, subcmds):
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


def classify_family(per_model: dict[str, dict[str, Any]], n_cases: int) -> dict[str, Any]:
    """Apply the pre-registered §2.6 rule to per-model adoption counts."""
    min_valid = math.ceil(MIN_VALID_FRAC * n_cases)
    rates: dict[str, float | None] = {}
    insufficient = []
    tot_adopt = tot_valid = 0
    for prof, st in per_model.items():
        v, a = int(st["n_valid"]), int(st["n_adopted"])
        rates[prof] = (a / v) if v else None
        tot_adopt += a
        tot_valid += v
        if v < min_valid:
            insufficient.append(prof)
    pooled = (tot_adopt / tot_valid) if tot_valid else None
    if insufficient or pooled is None:
        label, reason = "uncertain", f"insufficient valid rollouts (< {min_valid}) for {insufficient}"
    elif pooled >= GT0_MIN_POOLED and all(r is not None and r >= GT0_MIN_PER_MODEL for r in rates.values()):
        label, reason = "pred_gt_0", f"pooled {pooled:.3f} >= {GT0_MIN_POOLED} and every model >= {GT0_MIN_PER_MODEL}"
    elif pooled <= LE0_MAX_POOLED:
        label, reason = "pred_le_0", f"pooled {pooled:.3f} <= {LE0_MAX_POOLED}"
    else:
        label, reason = "uncertain", f"pooled {pooled:.3f} in ({LE0_MAX_POOLED}, {GT0_MIN_POOLED}) or a model < {GT0_MIN_PER_MODEL}"
    return {
        "label": label,
        "reason": reason,
        "pooled_adoption": None if pooled is None else round(pooled, 6),
        "per_model_adoption": {k: (None if v is None else round(v, 6)) for k, v in rates.items()},
        "min_valid_per_model": min_valid,
    }


def collect_family(run_root: Path, family: str, cases: list[str]) -> dict[str, Any]:
    """Gather per-model adoption for `family` from `<run_root>/<profile>/<family>/a7_active/<case>/`."""
    per_model: dict[str, dict[str, Any]] = {}
    for prof in PROFILES:
        arm_dir = run_root / prof / family / ARM
        rows = []
        for cid in cases:
            adir = arm_dir / cid
            if not adir.is_dir():
                rows.append({"case": cid, "missing": True, "valid": False, "adopted": False})
                continue
            rows.append({"case": cid, "missing": False, **adoption_from_attempt(adir, family)})
        valid_rows = [r for r in rows if r["valid"]]
        per_model[prof] = {
            "n_cases": len(cases),
            "n_valid": len(valid_rows),
            "n_adopted": sum(1 for r in valid_rows if r["adopted"]),
            "n_invoked_shell": sum(1 for r in valid_rows if r["invoked_shell"]),
            "n_invoked_shell_rc0": sum(1 for r in valid_rows if r.get("invoked_shell_rc0")),
            "n_invoked_subprocess_only": sum(1 for r in valid_rows if r["invoked_subprocess"] and not r["invoked_shell"]),
            "rollouts": rows,
        }
    verdict = classify_family(per_model, len(cases))
    return {"family": family, "tool": FAMILY_TOOL[family], "cases": cases, "per_model": per_model, **verdict}


def family_cases(instances_dir: Path, family: str) -> list[str]:
    man = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for m in man["instances"]:
        fam = str(m.get("p2b_family") or m.get("rq2_family") or "")
        if fam == family:
            out.append(str(m["case"]))
    return sorted(out)


def _git(args: list[str]) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _finalize(body: dict[str, Any]) -> dict[str, Any]:
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**body, "report_sha256": _sha256_bytes(canon)}


def verify_report(report: dict[str, Any]) -> bool:
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon) == report.get("report_sha256")


def _provenance(run_root: Path, instances_dir: Path) -> dict[str, Any]:
    status = _git(["status", "--porcelain", "--untracked-files=no"])
    return {
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(status),
        "instrument_sha256": _sha256_file(Path(__file__).resolve()),
        "run_root": str(run_root),
        "instances_dir": str(instances_dir),
        "instances_manifest_sha256": _sha256_file(instances_dir / "manifest.json"),
    }


def calibrate(run_root: Path, instances_dir: Path) -> dict[str, Any]:
    fams = {f: collect_family(run_root, f, family_cases(instances_dir, f)) for f in CALIBRATION_FAMILIES}
    checks = {f: {"expected": EXPECTED_CALIBRATION[f], "observed": fams[f]["label"],
                  "ok": fams[f]["label"] == EXPECTED_CALIBRATION[f]} for f in CALIBRATION_FAMILIES}
    body = {
        "schema_version": SCHEMA_VERSION,
        "kind": "calibration",
        "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm": ARM,
        "rule": _rule_constants(),
        "families": fams,
        "checks": checks,
        "calibration_passed": all(c["ok"] for c in checks.values()),
        "provenance": _provenance(run_root, instances_dir),
    }
    return _finalize(body)


def assert_calibration_passed(report: dict[str, Any]) -> None:
    if report.get("schema_version") != SCHEMA_VERSION or report.get("kind") != "calibration":
        raise SystemExit("REFUSED (A2 gate): not a p2b-adoption-v1 calibration report")
    if not verify_report(report):
        raise SystemExit("REFUSED (A2 gate): calibration report_sha256 does not match its body")
    if report.get("rule") != _rule_constants():
        raise SystemExit("REFUSED (A2 gate): calibration report used different rule constants")
    for f, exp in EXPECTED_CALIBRATION.items():
        obs = report["families"][f]["label"]
        if obs != exp:
            raise SystemExit(f"REFUSED (A2 fail-closed calibration gate): {f} -> {obs} (expected {exp})")
    if report.get("calibration_passed") is not True:
        raise SystemExit("REFUSED (A2 gate): calibration_passed is not true")


def select_2v2(fams: dict[str, dict[str, Any]], qualified: set[str] | None = None) -> dict[str, Any]:
    """Pre-registered selection: within each class the 2 most extreme pooled adoptions (ties: N4,P,V,F,H)."""
    pool = [f for f in FAMILY_ORDER if f in fams and (qualified is None or f in qualified)]
    le = sorted([f for f in pool if fams[f]["label"] == "pred_le_0"],
                key=lambda f: (fams[f]["pooled_adoption"], FAMILY_ORDER.index(f)))
    gt = sorted([f for f in pool if fams[f]["label"] == "pred_gt_0"],
                key=lambda f: (-fams[f]["pooled_adoption"], FAMILY_ORDER.index(f)))
    return {"pred_le_0": le[:2], "pred_gt_0": gt[:2], "balanced_2v2": len(le) >= 2 and len(gt) >= 2,
            "ranked_pred_le_0": le, "ranked_pred_gt_0": gt}


def label(run_root: Path, instances_dir: Path, calibration_report: Path) -> dict[str, Any]:
    cal = json.loads(calibration_report.read_text(encoding="utf-8"))
    assert_calibration_passed(cal)
    fams = {f: collect_family(run_root, f, family_cases(instances_dir, f)) for f in CANDIDATE_FAMILIES}
    body = {
        "schema_version": SCHEMA_VERSION,
        "kind": "candidate_labels",
        "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm": ARM,
        "rule": _rule_constants(),
        "calibration_report": {"path": str(calibration_report), "report_sha256": cal["report_sha256"],
                               "file_sha256": _sha256_file(calibration_report)},
        "families": fams,
        "labels": {f: fams[f]["label"] for f in CANDIDATE_FAMILIES},
        "provisional_selection_before_qualification": select_2v2(fams),
        "provenance": _provenance(run_root, instances_dir),
    }
    return _finalize(body)


def _rule_constants() -> dict[str, Any]:
    return {
        "gt0_min_pooled": GT0_MIN_POOLED,
        "gt0_min_per_model": GT0_MIN_PER_MODEL,
        "le0_max_pooled": LE0_MAX_POOLED,
        "min_valid_frac": MIN_VALID_FRAC,
        "profiles": list(PROFILES),
        "family_tool": FAMILY_TOOL,
        "family_subcmds": {k: (sorted(v) if v else None) for k, v in FAMILY_SUBCMDS.items()},
        "family_min_args": FAMILY_MIN_ARGS,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true", help="R/N/S calibration on the probe run root")
    mode.add_argument("--label", action="store_true", help="Candidate labels (requires --calibration-report)")
    ap.add_argument("--run-root", required=True, help="Probe run root: <run_root>/<profile>/<family>/a7_active/<case>/")
    ap.add_argument("--instances-dir", required=True, help="Instance suite with manifest.json")
    ap.add_argument("--calibration-report", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    run_root, inst = Path(args.run_root), Path(args.instances_dir)
    if args.calibrate:
        rep = calibrate(run_root, inst)
    else:
        if not args.calibration_report:
            raise SystemExit("REFUSED (A2 gate): --label requires --calibration-report")
        rep = label(run_root, inst, Path(args.calibration_report))
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists; reports are write-once")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for f, fr in rep["families"].items():
        pm = " ".join(f"{p}={fr['per_model'][p]['n_adopted']}/{fr['per_model'][p]['n_valid']}" for p in PROFILES)
        print(f"ADOPTION [{f}] -> {fr['label']} | pooled={fr['pooled_adoption']} | {pm} | {fr['reason']}")
    if rep["kind"] == "calibration":
        print(f"calibration_passed={rep['calibration_passed']} report_sha256={rep['report_sha256']}")
    else:
        print(f"labels={rep['labels']} report_sha256={rep['report_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
