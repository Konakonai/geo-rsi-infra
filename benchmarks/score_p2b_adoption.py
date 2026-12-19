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

External-review fixes (REQ-005, `docs/PREREG_V2B.md` §2.7), all registered before any candidate
rollout:
  - `--label` accepts only the committed calibration report (`CALIBRATION_REPORT_SHA256`).
  - `--label` refuses unless every `(profile, family)` cell is the pinned label block: pinned
    study model, no model override, arm `a7_active` only, no other arm or stray entry in the
    cell, pinned execution contract, the suite's manifest, and runner / material / frozen-file
    digests equal to `PROBE_PROVENANCE_SHA256` (scorer digest equal to this file).
  - `labels.json` binds the labels to the data via `trajectory_tree`: SHA-256 over every file
    of the label block. The tree digest hashes file bytes (including `answer.json`) without
    decoding or parsing them; no outcome is computed or read.
  - Wall-clock guard: a family is `uncertain` when more than 10% of a model's valid rollouts
    ended `wall_timeout`.
  - `labels.json` carries Clopper-Pearson 95% intervals for every adoption rate and the
    pre-registered confirmatory plan for each `(L, G)` branch (`confirmatory_plan`).
  - `--check-lock` (required before any pilot rollout is scored) verifies the annotated tag
    `p2b-pred-v1`, that `labels.json` on disk equals the tagged file, and that the label
    block's tree digest is unchanged.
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
# N4 (REQ-005): wall-clock timeouts count as valid non-adoption; above this share of a model's valid
# rollouts the family is `uncertain` (slow serving must not push a family towards `pred_le_0`).
WALL_TIMEOUT_MAX_FRAC = 0.10

# B5(d): the committed A2 calibration report (`results/p2b_adoption/calibration.json`, PREREG_V2B §6.4).
CALIBRATION_REPORT_SHA256 = "d842501f821844da8d906c953bf76a6e7f690c77361e7f738d18bc642015bf8c"
LABEL_TAG = "p2b-pred-v1"

# B5(a): pinned study models and execution contract (equal to frozen `run_rq2_confirmatory`; see tests).
PINNED_MODELS: dict[str, str] = {"qwen4": "qwen4-35b-a3b", "gemma4": "gemma4-26b-a4b-fp8"}
PINNED_CONTRACT: dict[str, Any] = {
    "schedule_seed": 20261211, "max_steps": 40, "max_attempt_seconds": 900.0,
    "cmd_timeout_s": 180, "http_timeout_s": 360.0, "max_transport_retries": 2,
}
# B4/B5(a): every file `run_rq2_p2b.py` records in `config.json` provenance (the scorer itself is checked
# against this file at label time). Frozen before the pilot `a7_active` block (PREREG_V2B §6.1, §6.4).
PROBE_PROVENANCE_SHA256: dict[str, str] = {
    "run_rq2_p2b.py": "dddbf13e7d490b9ce051e1b95cd7ce2b87786c68c9bf5e8c7ec313cc3790fa7c",
    "tools_rq2/p2b_capsules.py": "3fa3c8633afe36d3f1f368381d20d557898359ac14418baec7ac948864c14061",
    "tools_rq2/capsules.py": "4c4e8e036c7a551011f336e1c41f363694cb79866d870d51d0a875f1176c85bb",
    "tools_rq2/radiometry.py": "452b0ac5c57c280b35909a0298f4d87be7e7e6426cf8d696f37d61e86bdb010f",
    "tools_rq2/osm_graph.py": "b06f6602f8589b7b8a9b1e8d577dd87dccb33d07fdd97e2ab7a63a9ab4ae86ec",
    "tools_rq2/gtfs_service.py": "4b9c490e6838c6b3e5c9fdfbdac6a6f2e3f647cc933c3584750d31443ee2039e",
    "tools_rq2/deaccumulate.py": "7ae7afcaed5cd809fb4cb2d5850a7f2ac0ed2828046c7e2d8e53f4eb8010be72",
    "tools_rq2/conservative_resample.py": "1d35b3005e44cba377e1c7bb1c55d84a1afff67d0cce3f737ba8f7f5aa8e8da3",
    "tools_rq2/vector_clean.py": "235abbd3628702ce8730878bf5b7b1fa780cb5edf2862945ac439c0b07da5579",
    "tools_rq2/gauge_datum.py": "730667f8a5ff11e5dbd8ea87e2c3bc0af03c516e22cc1f20e4cbb4a646458f59",
    "tools_rq2/hydro_flow.py": "8990ae471185efe85d93d8e913e9be5bbc2f176affdc87bda4caa1b0fba2ff4b",
    "benchmarks/gen_p2b_families.py": "587bb08ec8cdeef0aad142479833bf31cf442500f4d33cf23c9645bfaf668755",
    "rq2_runner.py": "b162700df144d919023ea6bf3b118388601e6ae71b8c707dd51f656aa08c3b1a",
    "run_rq2_p2a.py": "c99852fdcdb4d0dd9c47949a1028a6dfeefc8f5e9141fb3cc23c0d0b68e58784",
    "run_rq2_confirmatory.py": "d684715cbc493d24a25ae882fc3d4b2eb32ddb1fc09e553612613916a9cf8b17",
    "eval_kernel.py": "b1e59971280fafa1790c42e6578740f7270aea2c0e27527b10c98af4364eef42",
    "policy.py": "45b5af845f11f549bcafb62addaea158ade23f9a365eac0be463089db3da897c",
    "sandbox_podman.py": "e7f638bb9c0418ace74eff6ab5f9b311ce8e4d5fe11a06946878cb4df26bab78",
}
SCORER_REL = "benchmarks/score_p2b_adoption.py"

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
    out = {"family": family, "tool": FAMILY_TOOL[family], "cases": cases, "per_model": per_model, **verdict}
    return apply_wall_timeout_guard(out)


def apply_wall_timeout_guard(fr: dict[str, Any]) -> dict[str, Any]:
    """N4 guard: more than `WALL_TIMEOUT_MAX_FRAC` of a model's valid rollouts ended `wall_timeout` -> `uncertain`.

    A no-op (output unchanged) when no model crosses the limit, so the committed calibration
    report (0 wall timeouts) reproduces byte-for-byte.
    """
    over = {}
    for prof, st in fr["per_model"].items():
        n_valid = int(st["n_valid"])
        n_wt = sum(1 for r in st["rollouts"] if r.get("valid") and r.get("termination") == "wall_timeout")
        if n_valid and n_wt / n_valid > WALL_TIMEOUT_MAX_FRAC:
            over[prof] = f"{n_wt}/{n_valid}"
    if not over:
        return fr
    return {**fr, "label": "uncertain",
            "reason": f"wall_timeout above {WALL_TIMEOUT_MAX_FRAC:.0%} of valid rollouts {over}; rule alone gave "
                      f"{fr['label']} ({fr['reason']})"}


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1.0 - p) ** (n - i) for i in range(0, k + 1))


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float] | None:
    """Exact two-sided Clopper-Pearson interval for k/n (bisection on the binomial CDF)."""
    if n <= 0:
        return None
    a = (1.0 - conf) / 2.0

    def _solve(f, lo=0.0, hi=1.0) -> float:  # f increasing in p
        for _ in range(200):
            mid = (lo + hi) / 2.0
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0

    lower = 0.0 if k == 0 else _solve(lambda p: (1.0 - _binom_cdf(k - 1, n, p)) - a)
    upper = 1.0 if k == n else _solve(lambda p: a - _binom_cdf(k, n, p))
    return round(lower, 6), round(upper, 6)


def family_telemetry(fr: dict[str, Any]) -> dict[str, Any]:
    """Descriptive per-model telemetry (N1, N4): CP95 intervals, terminations, wall-clock timeouts."""
    per: dict[str, Any] = {}
    tot_a = tot_v = 0
    for prof, st in fr["per_model"].items():
        terms: dict[str, int] = {}
        for r in st["rollouts"]:
            if not r.get("missing"):
                terms[str(r.get("termination"))] = terms.get(str(r.get("termination")), 0) + 1
        a, v = int(st["n_adopted"]), int(st["n_valid"])
        tot_a, tot_v = tot_a + a, tot_v + v
        per[prof] = {
            "adopted": a, "valid": v, "missing": sum(1 for r in st["rollouts"] if r.get("missing")),
            "adoption_cp95": clopper_pearson(a, v),
            "n_wall_timeout": terms.get("wall_timeout", 0),
            "terminations": dict(sorted(terms.items())),
        }
    return {"per_model": per, "pooled": {"adopted": tot_a, "valid": tot_v, "adoption_cp95": clopper_pearson(tot_a, tot_v)}}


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


def confirmatory_plan(fams: dict[str, dict[str, Any]], qualified: set[str]) -> dict[str, Any]:
    """Pre-registered branch table (PREREG_V2B §2.7 B2/B3) for `L` / `G` = selected qualified le / gt families.

    - Selection: `select_2v2` (2 most extreme pooled adoptions per class).
    - Run set (<= 4 families, one 50-seed block each): the selected families, then the remaining
      qualified families in the order N4, P, V, F, H. Families outside the selection are descriptive.
    - `H6`: intersection-union test if `L = G = 2`; descriptive if `L, G >= 1`; otherwise not defined.
    - `H7`: on the selected le families if `L >= 1` (`L = 1` is reported as single-family); else not defined.
    - `L = 0` with a non-empty run set: fallback endpoint, fixed sequence `H3-P2b` (pooled `a5 - a4 > 0`)
      then `H1-P2b` (pooled `theta75 > -7.5 pp`) on the run families.
    - Alpha (one-sided, familywise 0.025): Holm over {H6, H7} when both are confirmatory; otherwise the
      single confirmatory test (or the fixed sequence) receives the full 0.025.
    """
    sel = select_2v2(fams, qualified)
    le, gt = list(sel["pred_le_0"]), list(sel["pred_gt_0"])
    pool = [f for f in FAMILY_ORDER if f in fams and f in qualified]
    run = le + gt
    run += [f for f in pool if f not in run][: max(0, 4 - len(run))]
    run = [f for f in FAMILY_ORDER if f in run]
    n_le, n_gt = len(le), len(gt)
    h6 = "confirmatory_iut" if (n_le == 2 and n_gt == 2) else ("descriptive" if n_le >= 1 and n_gt >= 1 else "not_defined")
    h7 = "confirmatory" if n_le == 2 else ("confirmatory_single_family" if n_le == 1 else "not_defined")
    fallback = "H3-P2b_then_H1-P2b_fixed_sequence" if (n_le == 0 and run) else None
    if h6 == "confirmatory_iut":
        alpha = "Holm over {H6 (p = max(p_H6a, p_H6b)), H7} at one-sided 0.025"
    elif h7 != "not_defined":
        alpha = "H7 alone at one-sided 0.025"
    elif fallback:
        alpha = "fixed sequence H3-P2b then H1-P2b, each at one-sided 0.025"
    else:
        alpha = "no confirmatory test"
    return {
        "qualified": [f for f in FAMILY_ORDER if f in qualified],
        "L": n_le, "G": n_gt,
        "h6_pred_le_0": le, "h6_pred_gt_0": gt,
        "run_families": run,
        "descriptive_only_families": [f for f in run if f not in le + gt],
        "H6": h6, "H7": h7, "H7_families": le,
        "fallback_endpoint": fallback,
        "alpha": alpha,
        "stage4_confirmatory_generation": bool(run),
    }


def verify_probe_cell(run_root: Path, profile: str, family: str, cases: list[str],
                      instances_manifest_sha256: str) -> dict[str, Any]:
    """B5(a)(b): refuse unless `<run_root>/<profile>/<family>` is exactly the pinned `a7_active` label block."""
    cell = run_root / profile / family
    cfg_path = cell / "config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"REFUSED (A2 label block): missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    errs: list[str] = []

    def _want(key: str, value: Any) -> None:
        if cfg.get(key) != value:
            errs.append(f"{key}={cfg.get(key)!r} (want {value!r})")

    _want("mode", "p2b_rollouts_unscored")
    _want("profile", profile)
    _want("family", family)
    _want("model", PINNED_MODELS[profile])
    _want("model_override", None)
    _want("arms", [ARM])
    _want("cases", cases)
    _want("instances_manifest_file_sha256", instances_manifest_sha256)
    for k, v in PINNED_CONTRACT.items():
        _want(k, v)
    prov = cfg.get("provenance") or {}
    if prov.get("git_dirty") is True:
        errs.append("provenance.git_dirty=True")
    fs = prov.get("file_sha256") or {}
    want_fs = {**PROBE_PROVENANCE_SHA256, SCORER_REL: _sha256_file(Path(__file__).resolve())}
    for rel in sorted(set(fs) | set(want_fs)):
        if fs.get(rel) != want_fs.get(rel):
            errs.append(f"provenance.file_sha256[{rel}]={str(fs.get(rel))[:12]} (want {str(want_fs.get(rel))[:12]})")
    for e in sorted(cell.iterdir()):
        if e.name not in ("config.json", ARM):
            errs.append(f"unexpected entry {e.name!r} in cell (another arm or stray file)")
    arm_dir = cell / ARM
    if arm_dir.is_dir():
        for e in sorted(arm_dir.iterdir()):
            m = re.fullmatch(r"(.+?)(?:\.transport_retry_\d+)?", e.name)
            if not e.is_dir() or not m or m.group(1) not in cases:
                errs.append(f"unexpected entry {ARM}/{e.name!r}")
    else:
        errs.append(f"missing {ARM}/")
    if errs:
        raise SystemExit(f"REFUSED (A2 label block) {profile}/{family}: " + "; ".join(errs))
    return {"config_sha256": _sha256_file(cfg_path), "run_label": cfg.get("run_label"),
            "git_head": prov.get("git_head"), "git_dirty": prov.get("git_dirty")}


def _hash_file_bytes(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:  # bytes are hashed only, never decoded or parsed
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trajectory_tree_sha256(run_root: Path, families: tuple[str, ...] | list[str],
                           profiles: tuple[str, ...] = PROFILES) -> dict[str, Any]:
    """B5(c): SHA-256 over `<relpath> TAB <sha256>` lines for every file of the given cells, sorted by path."""
    lines = []
    for prof in profiles:
        for fam in families:
            cell = run_root / prof / fam
            if not cell.is_dir():
                continue
            for p in cell.rglob("*"):
                if p.is_file():
                    lines.append(f"{p.relative_to(run_root).as_posix()}\t{_hash_file_bytes(p)}\n")
    lines.sort()
    return {"sha256": _sha256_bytes("".join(lines).encode("utf-8")), "n_files": len(lines),
            "profiles": list(profiles), "families": list(families)}


def label(run_root: Path, instances_dir: Path, calibration_report: Path) -> dict[str, Any]:
    cal = json.loads(calibration_report.read_text(encoding="utf-8"))
    assert_calibration_passed(cal)
    if cal.get("report_sha256") != CALIBRATION_REPORT_SHA256:
        raise SystemExit(f"REFUSED (A2 gate): calibration report_sha256 {cal.get('report_sha256')} is not the "
                         f"committed report {CALIBRATION_REPORT_SHA256}")
    man_sha = _sha256_file(instances_dir / "manifest.json")
    cells: dict[str, Any] = {}
    fam_cases: dict[str, list[str]] = {}
    for f in CANDIDATE_FAMILIES:
        fam_cases[f] = family_cases(instances_dir, f)
        if not fam_cases[f]:
            raise SystemExit(f"REFUSED (A2 label block): no {f} cases in {instances_dir / 'manifest.json'}")
        for prof in PROFILES:
            cells[f"{prof}/{f}"] = verify_probe_cell(run_root, prof, f, fam_cases[f], man_sha)
    fams = {f: collect_family(run_root, f, fam_cases[f]) for f in CANDIDATE_FAMILIES}
    body = {
        "schema_version": SCHEMA_VERSION,
        "kind": "candidate_labels",
        "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm": ARM,
        "rule": _rule_constants(),
        "guards": {"wall_timeout_max_frac": WALL_TIMEOUT_MAX_FRAC},
        "calibration_report": {"path": str(calibration_report), "report_sha256": cal["report_sha256"],
                               "file_sha256": _sha256_file(calibration_report)},
        "families": fams,
        "labels": {f: fams[f]["label"] for f in CANDIDATE_FAMILIES},
        "telemetry": {f: family_telemetry(fams[f]) for f in CANDIDATE_FAMILIES},
        "cells": cells,
        "trajectory_tree": trajectory_tree_sha256(run_root, CANDIDATE_FAMILIES),
        "provisional_plan_if_all_qualify": confirmatory_plan(fams, set(CANDIDATE_FAMILIES)),
        "provenance": _provenance(run_root, instances_dir),
    }
    return _finalize(body)


def assert_labels_locked(labels_path: Path, label_run_root: Path) -> dict[str, Any]:
    """B5 order gate: must pass before any pilot rollout is scored (PREREG_V2B §2.7).

    Requires the annotated tag `p2b-pred-v1`, `labels.json` on disk byte-identical to the tagged
    file, a passing integrity hash, the pinned calibration report, and an unchanged label block.
    """
    raw = labels_path.read_bytes()
    rep = json.loads(raw.decode("utf-8"))
    if rep.get("schema_version") != SCHEMA_VERSION or rep.get("kind") != "candidate_labels" or not verify_report(rep):
        raise SystemExit("REFUSED (A2 lock): not an integrity-verified candidate_labels report")
    if (rep.get("calibration_report") or {}).get("report_sha256") != CALIBRATION_REPORT_SHA256:
        raise SystemExit("REFUSED (A2 lock): labels were not computed against the committed calibration report")
    tag_type = _git(["cat-file", "-t", f"refs/tags/{LABEL_TAG}"])
    if tag_type != "tag":
        raise SystemExit(f"REFUSED (A2 lock): annotated tag {LABEL_TAG} not found (got {tag_type!r})")
    try:
        rel = labels_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"REFUSED (A2 lock): {labels_path} is not inside the repository") from None
    try:
        tagged = subprocess.run(["git", "show", f"{LABEL_TAG}:{rel}"], cwd=REPO_ROOT, capture_output=True,
                                check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit(f"REFUSED (A2 lock): {rel} is not in tag {LABEL_TAG}") from None
    if tagged != raw:
        raise SystemExit(f"REFUSED (A2 lock): {rel} differs from the file in tag {LABEL_TAG}")
    tree = trajectory_tree_sha256(label_run_root, rep["trajectory_tree"]["families"], tuple(rep["trajectory_tree"]["profiles"]))
    if tree != rep["trajectory_tree"]:
        raise SystemExit("REFUSED (A2 lock): the label block on disk changed since labelling "
                         f"({tree['sha256'][:12]} vs {rep['trajectory_tree']['sha256'][:12]})")
    return {"labels_report_sha256": rep["report_sha256"], "labels": rep["labels"], "trajectory_tree": tree}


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
    mode.add_argument("--check-lock", action="store_true", help="Order gate before scoring any pilot rollout")
    mode.add_argument("--plan", action="store_true", help="Confirmatory plan from labels.json + qualified families")
    mode.add_argument("--tree-digest", action="store_true", help="Print the trajectory tree digest of --run-root")
    ap.add_argument("--run-root", default=None, help="Probe run root: <run_root>/<profile>/<family>/a7_active/<case>/")
    ap.add_argument("--instances-dir", default=None, help="Instance suite with manifest.json")
    ap.add_argument("--calibration-report", default=None)
    ap.add_argument("--labels", default=None, help="labels.json (for --check-lock / --plan)")
    ap.add_argument("--qualified", default=None, help="Comma-separated families passing pilot qualification (--plan)")
    ap.add_argument("--families", default=None, help="Comma-separated families (--tree-digest)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.check_lock:
        if not (args.labels and args.run_root):
            raise SystemExit("--check-lock requires --labels and --run-root")
        res = assert_labels_locked(Path(args.labels), Path(args.run_root))
        print(f"LOCK OK labels={res['labels']} tree={res['trajectory_tree']['sha256']}")
        return 0
    if args.plan:
        if not (args.labels and args.qualified is not None):
            raise SystemExit("--plan requires --labels and --qualified")
        rep = json.loads(Path(args.labels).read_text(encoding="utf-8"))
        if rep.get("kind") != "candidate_labels" or not verify_report(rep):
            raise SystemExit("REFUSED: --labels is not an integrity-verified candidate_labels report")
        qual = {f.strip() for f in args.qualified.split(",") if f.strip()}
        print(json.dumps(confirmatory_plan(rep["families"], qual), indent=2))
        return 0
    if args.tree_digest:
        if not (args.run_root and args.families):
            raise SystemExit("--tree-digest requires --run-root and --families")
        fams = [f.strip() for f in args.families.split(",") if f.strip()]
        print(json.dumps(trajectory_tree_sha256(Path(args.run_root), fams), indent=2))
        return 0

    if not (args.run_root and args.instances_dir and args.out):
        raise SystemExit("--calibrate / --label require --run-root, --instances-dir and --out")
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
