#!/usr/bin/env python3
"""Unit tests for `analyze_rq2_p2b.py` (REQ-006 C1, N-c, pilot qualification, IUT H6, H7, Holm, fallback).

Runs standalone on host Python (`PYTHONDONTWRITEBYTECODE=1 python3 -B tests/test_analyze_rq2_p2b.py`)
with zero imports of `benchmarks.gen_p2b_families`, `netCDF4`, or `scipy`.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analyze_rq2_p2b as P2B  # noqa: E402
from benchmarks import score_p2b_adoption as A  # noqa: E402

CITIES = ("vienna", "berlin", "helsinki", "melbourne")
CITY_ABBR = {"vienna": "vie", "berlin": "ber", "helsinki": "hel", "melbourne": "mel"}

_TOOL_EXEC_CMD: dict[str, str] = {
    "N4": "python3 /work/tools/deaccumulate.py data/tp.nc --product era5-land --out out.nc",
    "P": "python3 /work/tools/conservative_resample.py resample --src data/pop.tif --target-grid data/g.tif --out out.tif",
    "V": "python3 /work/tools/vector_clean.py clean --input data/x.gpkg --target-crs EPSG:32633 --out out.gpkg",
    "F": "python3 /work/tools/gauge_datum.py inundate --dem data/dem.tif --datum-shift data/d.tif --gauges data/g.csv --river data/r.geojson --out-dir out",
    "H": "python3 /work/tools/hydro_flow.py route --dem data/dem.tif --out-dir out",
}


@contextlib.contextmanager
def _mock_valid_lock(repo_root: Path, labels_path: Path):
    """Patch `score_p2b_adoption` git helpers so `assert_labels_locked` passes in tempdir tests."""

    class _Proc:
        def __init__(self, out: bytes) -> None:
            self.stdout = out

    orig = (A.REPO_ROOT, A._git, A.subprocess.run)
    A.REPO_ROOT = repo_root.resolve()
    A._git = lambda args: "tag" if args[:2] == ["cat-file", "-t"] else "deadbeef"
    A.subprocess.run = lambda *a, **k: _Proc(labels_path.read_bytes())
    try:
        yield
    finally:
        A.REPO_ROOT, A._git, A.subprocess.run = orig


def _write_suite(
    suite_dir: Path,
    families: tuple[str, ...] | list[str],
    n_per_family: int,
    *,
    fixture_ok_counts: dict[str, int] | None = None,
) -> dict[str, list[str]]:
    """Create a synthetic P2b instance suite with truth.json + audit.json + manifest.json."""
    suite_dir.mkdir(parents=True, exist_ok=True)
    cases_by_fam: dict[str, list[str]] = {}
    instances_meta: list[dict[str, Any]] = []
    seed = 8200
    for fam in families:
        cids: list[str] = []
        valid_key = f"valid_via_{Path(A.FAMILY_TOOL[fam]).stem}_tool"
        n_fix_ok = (fixture_ok_counts or {}).get(fam, n_per_family)
        for i in range(n_per_family):
            city = CITIES[i % len(CITIES)]
            cid = f"p2b_{fam.lower()}_{i + 1:03d}_{CITY_ABBR[city]}"
            cids.append(cid)
            cdir = suite_dir / cid
            (cdir / "hidden").mkdir(parents=True, exist_ok=True)
            truth = {
                "case": cid,
                "tolerance": {"type": "abs", "value": 0.5},
                "answer": {"z1": 100.0},
            }
            is_fix_ok = i < n_fix_ok
            audit = {
                "variants": {
                    valid_key: {"values": {"z1": 100.0}},
                    "trap_main": {"values": {"z1": 50.0}},
                },
                "quality_gate": {
                    "ok": is_fix_ok,
                    "valid_ok": is_fix_ok,
                    "valid_details": {
                        valid_key: {
                            "ok": is_fix_ok,
                            "worst_norm_dev": 0.0 if is_fix_ok else 9.0,
                            "null_mismatch": 0,
                            "dist_from_ref": 0.0 if is_fix_ok else 9.0,
                        }
                    },
                },
            }
            (cdir / "hidden/truth.json").write_text(json.dumps(truth), encoding="utf-8")
            (cdir / "hidden/audit.json").write_text(json.dumps(audit), encoding="utf-8")
            instances_meta.append(
                {
                    "case": cid,
                    "p2b_family": fam,
                    "city": city,
                    "seed": seed,
                    "quality_ok": is_fix_ok,
                }
            )
            seed += 1
        cases_by_fam[fam] = cids
    (suite_dir / "manifest.json").write_text(
        json.dumps({"suite": suite_dir.name, "instances": instances_meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    return cases_by_fam


def _write_attempt(
    adir: Path,
    family: str,
    *,
    passed: bool = True,
    adopted: bool = True,
    tool_rc: int = 0,
    subprocess_mode: bool = False,
    termination: str = "final",
    llm_turns: int = 5,
    completion_tokens: int | None = 400,
    leaked: bool = False,
    answer_override: str | None = None,
) -> Path:
    adir.mkdir(parents=True, exist_ok=True)
    events: list[dict[str, Any]] = [{"step": 1, "event": "llm_turn"}]
    if adopted:
        if subprocess_mode:
            tool = A.FAMILY_TOOL[family]
            subcmds = A.FAMILY_SUBCMDS[family]
            sc = next(iter(subcmds)) if subcmds else "--product"
            script_src = (
                "import subprocess\n"
                f"subprocess.run(['python3', '/work/tools/{tool}', '{sc}', 'a', 'b'], check=True)\n"
            )
            (adir / "solve.py").write_text(script_src, encoding="utf-8")
            events.append({"step": 2, "event": "tool_exec", "command": "python3 solve.py", "exit_code": tool_rc})
        else:
            events.append({"step": 2, "event": "tool_exec", "command": _TOOL_EXEC_CMD[family], "exit_code": tool_rc})
    else:
        events.append({"step": 2, "event": "tool_exec", "command": "ls data", "exit_code": 0})
    (adir / "log.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events) + "\n", encoding="utf-8"
    )
    res: dict[str, Any] = {
        "termination": termination,
        "llm_turns": llm_turns,
        "completion_tokens": completion_tokens,
        "prompt_tokens": 1000,
        "seconds": 12.5,
        "leaked": leaked,
    }
    (adir / "result.json").write_text(json.dumps(res), encoding="utf-8")
    if answer_override is not None:
        (adir / "answer.json").write_text(answer_override, encoding="utf-8")
    elif termination not in ("transport_error", "no_answer"):
        ans = {"z1": 100.0} if passed else {"z1": 50.0}
        (adir / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
    return adir


def _build_locked_labels_report(
    label_run_root: Path,
    cases_by_fam: dict[str, list[str]],
    labels_path: Path,
) -> dict[str, Any]:
    """Compute a valid integrity-hashed `candidate_labels` report from `label_run_root`."""
    fams = {f: A.collect_family(label_run_root, f, cases_by_fam[f]) for f in A.CANDIDATE_FAMILIES}
    body = {
        "schema_version": A.SCHEMA_VERSION,
        "kind": "candidate_labels",
        "scored_at_utc": "2026-12-20T00:00:00Z",
        "arm": A.ARM,
        "rule": A._rule_constants(),
        "guards": {"wall_timeout_max_frac": A.WALL_TIMEOUT_MAX_FRAC},
        "calibration_report": {
            "path": "results/p2b_adoption/calibration.json",
            "report_sha256": A.CALIBRATION_REPORT_SHA256,
            "file_sha256": "0" * 64,
        },
        "families": fams,
        "labels": {f: fams[f]["label"] for f in A.CANDIDATE_FAMILIES},
        "telemetry": {f: A.family_telemetry(fams[f]) for f in A.CANDIDATE_FAMILIES},
        "cells": {},
        "trajectory_tree": A.trajectory_tree_sha256(label_run_root, A.CANDIDATE_FAMILIES),
        "provisional_plan_if_all_qualify": A.confirmatory_plan(fams, set(A.CANDIDATE_FAMILIES)),
        "provenance": {"run_root": str(label_run_root)},
    }
    rep = A._finalize(body)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def _build_dummy_label_block(
    label_root: Path,
    suite_dir: Path,
    adopt_spec: dict[str, tuple[int, int]],
    *,
    n_cases: int = 12,
    a7_pass_counts: dict[str, tuple[int, int]] | None = None,
    tool_rc0_counts: dict[str, tuple[int, int]] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any], Path]:
    """Populate `label_root` with `a7_active` runs for all 5 candidate families and write `labels.json`."""
    cases_by_fam = _write_suite(suite_dir, A.CANDIDATE_FAMILIES, n_cases)
    for fam in A.CANDIDATE_FAMILIES:
        cids = cases_by_fam[fam]
        q_ad, g_ad = adopt_spec[fam]
        q_pa, g_pa = (a7_pass_counts or {}).get(fam, (n_cases // 2, n_cases // 2))
        q_rc0, g_rc0 = (tool_rc0_counts or {}).get(fam, (q_ad, g_ad))
        for prof, n_ad, n_pa, n_rc0 in (
            ("qwen4", q_ad, q_pa, q_rc0),
            ("gemma4", g_ad, g_pa, g_rc0),
        ):
            for i, cid in enumerate(cids):
                is_ad = i < n_ad
                rc = 0 if (is_ad and i < n_rc0) else (1 if is_ad else 0)
                _write_attempt(
                    label_root / prof / fam / "a7_active" / cid,
                    fam,
                    passed=(i < n_pa),
                    adopted=is_ad,
                    tool_rc=rc,
                )
    labels_path = label_root.parent / "results/p2b_adoption/labels.json"
    rep = _build_locked_labels_report(label_root, cases_by_fam, labels_path)
    return cases_by_fam, rep, labels_path


# ===========================================================================
# Test 1: REQ-006 C1 Fail-Closed Lock Gate Strictly Before Any Outcome Read
# ===========================================================================
def test_c1_fail_closed_before_any_outcome_read() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        suite_dir = root / "suite"
        label_root = root / "runs/p2b_pilot_a7_label"
        pilot_root = root / "runs/p2b_pilot_arms"
        conf_root = root / "runs/rq2_p2b_confirmatory"
        pilot_root.mkdir(parents=True)
        conf_root.mkdir(parents=True)

        adopt_spec = {
            "N4": (4, 4),
            "P": (4, 4),
            "V": (9, 10),
            "F": (12, 12),
            "H": (12, 12),
        }
        _, rep, labels_path = _build_dummy_label_block(label_root, suite_dir, adopt_spec, n_cases=4)

        outcome_reads: list[str] = []
        orig_rt, orig_rb = Path.read_text, Path.read_bytes

        def _guard(p: Path) -> None:
            if (
                p.name in ("manifest.json", "truth.json", "audit.json", "answer.json", "result.json")
                or "hidden" in p.parts
            ):
                outcome_reads.append(str(p))
                raise AssertionError(f"C1 VIOLATION: outcome/manifest file read before lock check: {p}")

        Path.read_text = lambda self, *a, **k: (_guard(self), orig_rt(self, *a, **k))[1]  # type: ignore[method-assign]
        Path.read_bytes = lambda self: (_guard(self), orig_rb(self))[1]  # type: ignore[method-assign]

        def _expect_lock_abort(fn, desc: str) -> None:
            outcome_reads.clear()
            try:
                fn()
            except SystemExit as exc:
                assert "REFUSED (A2 lock)" in str(exc), f"{desc}: unexpected SystemExit {exc}"
                assert outcome_reads == [], f"{desc}: outcome files read: {outcome_reads}"
            else:
                raise AssertionError(f"{desc}: expected SystemExit from assert_labels_locked")

        orig_git = (A.REPO_ROOT, A._git, A.subprocess.run)
        A.REPO_ROOT = root.resolve()
        try:
            # Case A: p2b-pred-v1 tag missing
            A._git = lambda args: ""
            _expect_lock_abort(
                lambda: P2B.run_pilot_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    pilot_run_root=pilot_root,
                    instances_dir=suite_dir,
                    expected_n=4,
                ),
                "pilot missing tag",
            )
            _expect_lock_abort(
                lambda: P2B.run_confirmatory_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    run_root=conf_root,
                    instances_dir=suite_dir,
                    qualified="N4,P,F,H",
                    expected_n=4,
                ),
                "confirmatory missing tag",
            )
            _expect_lock_abort(
                lambda: P2B.main(
                    [
                        "--mode",
                        "pilot",
                        "--labels",
                        str(labels_path),
                        "--label-run-root",
                        str(label_root),
                        "--pilot-run-root",
                        str(pilot_root),
                        "--instances-dir",
                        str(suite_dir),
                        "--out",
                        str(root / "out_pilot.json"),
                        "--expected-n",
                        "4",
                    ]
                ),
                "CLI pilot missing tag",
            )
            _expect_lock_abort(
                lambda: P2B.main(
                    [
                        "--mode",
                        "confirmatory",
                        "--labels",
                        str(labels_path),
                        "--label-run-root",
                        str(label_root),
                        "--run-root",
                        str(conf_root),
                        "--instances-dir",
                        str(suite_dir),
                        "--qualified",
                        "N4,P,F,H",
                        "--out",
                        str(root / "out_conf.json"),
                        "--expected-n",
                        "4",
                    ]
                ),
                "CLI confirmatory missing tag",
            )

            # Case B: labels.json tampered on disk
            tampered = copy.deepcopy(rep)
            tampered["labels"]["N4"] = "pred_gt_0"
            labels_path.write_text(json.dumps(tampered), encoding="utf-8")
            A._git = lambda args: "tag"
            _expect_lock_abort(
                lambda: P2B.run_pilot_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    pilot_run_root=pilot_root,
                    instances_dir=suite_dir,
                    expected_n=4,
                ),
                "pilot tampered labels.json",
            )
            _expect_lock_abort(
                lambda: P2B.run_confirmatory_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    run_root=conf_root,
                    instances_dir=suite_dir,
                    qualified="N4,P,F,H",
                    expected_n=4,
                ),
                "confirmatory tampered labels.json",
            )

            # Restore valid labels.json, then Case C: extra file added to label_run_root
            labels_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

            class _Proc:
                def __init__(self, out: bytes) -> None:
                    self.stdout = out

            A.subprocess.run = lambda *a, **k: _Proc(labels_path.read_bytes())
            stray_file = label_root / "qwen4/N4/a7_active/stray_post_lock.txt"
            stray_file.write_text("tamper\n", encoding="utf-8")
            _expect_lock_abort(
                lambda: P2B.run_pilot_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    pilot_run_root=pilot_root,
                    instances_dir=suite_dir,
                    expected_n=4,
                ),
                "pilot mutated label_run_root",
            )
            _expect_lock_abort(
                lambda: P2B.run_confirmatory_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    run_root=conf_root,
                    instances_dir=suite_dir,
                    qualified="N4,P,F,H",
                    expected_n=4,
                ),
                "confirmatory mutated label_run_root",
            )
        finally:
            Path.read_text, Path.read_bytes = orig_rt, orig_rb  # type: ignore[method-assign]
            A.REPO_ROOT, A._git, A.subprocess.run = orig_git
    print("test_c1_fail_closed_before_any_outcome_read PASSED")


# ===========================================================================
# Test 2: REQ-006 N-c Strict Candidate Family Validation
# ===========================================================================
def test_nc_strict_candidate_family_validation() -> None:
    assert P2B.validate_candidate_families("H,N4,P") == ["N4", "P", "H"]
    assert P2B.validate_candidate_families("", allow_empty=True) == []
    assert P2B.validate_candidate_families([], allow_empty=True) == []

    bad_inputs: list[Any] = [
        "H_typo",
        "R",
        "N4,R",
        "N4,,P",
        ",N4",
        "N4,",
        ",",
        "N4,N4",
        ["N4", "N4"],
        ["N4", ""],
        ["S"],
        ["F", "V_bad"],
    ]
    for bad in bad_inputs:
        try:
            P2B.validate_candidate_families(bad, allow_empty=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_candidate_families failed to reject {bad!r}")

    try:
        P2B.validate_candidate_families("", allow_empty=False)
        raise AssertionError("Expected ValueError for empty list when allow_empty=False")
    except ValueError:
        pass

    # Also verify pure-Python confirmatory seed resolver matches gen_p2b_families rules
    s1 = P2B.resolve_confirmatory_seeds_pure(["N4", "P", "F", "H"])
    assert (s1["N4"][0], s1["P"][0], s1["F"][0], s1["H"][0]) == (7400, 7450, 7500, 7550)
    s2 = P2B.resolve_confirmatory_seeds_pure(["P", "V", "F", "H"])
    assert s2["P"][0] == 7450 and s2["V"][0] == 7400  # V takes first free slot (0), never collides with P
    assert len({x for sl in s2.values() for x in sl}) == 200
    try:
        P2B.resolve_confirmatory_seeds_pure(["N4", "P", "V", "F", "H"])
        raise AssertionError("Expected ValueError for 5 confirmatory families")
    except ValueError:
        pass

    # Verify confirmatory mode fails closed on bad --qualified AND tampered pilot_report
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        suite_dir = root / "suite"
        label_root = root / "runs/label"
        conf_root = root / "runs/conf"
        conf_root.mkdir(parents=True)
        adopt_spec = {f: (12, 12) for f in A.CANDIDATE_FAMILIES}
        _, rep, labels_path = _build_dummy_label_block(label_root, suite_dir, adopt_spec, n_cases=4)
        with _mock_valid_lock(root, labels_path):
            for bad_q in ("H_typo", "R", "N4,,P", "N4,N4"):
                try:
                    P2B.run_confirmatory_analysis(
                        labels_path=labels_path,
                        label_run_root=label_root,
                        run_root=conf_root,
                        instances_dir=suite_dir,
                        qualified=bad_q,
                        expected_n=4,
                    )
                    raise AssertionError(f"Expected ValueError for qualified={bad_q!r}")
                except ValueError:
                    pass

            bad_pilot_rep = P2B._finalize_report(
                {
                    "schema_version": P2B.PILOT_SCHEMA_VERSION,
                    "labels_report_sha256": rep["report_sha256"],
                    "qualified_families": ["N4", "R"],
                    "confirmatory_plan": {},
                }
            )
            bad_pilot_path = root / "bad_pilot.json"
            bad_pilot_path.write_text(json.dumps(bad_pilot_rep), encoding="utf-8")
            try:
                P2B.run_confirmatory_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    run_root=conf_root,
                    instances_dir=suite_dir,
                    pilot_report_path=bad_pilot_path,
                    expected_n=4,
                )
                raise AssertionError("Expected ValueError for pilot_report containing 'R'")
            except ValueError:
                pass
    print("test_nc_strict_candidate_family_validation PASSED")


# ===========================================================================
# Test 3: Read-Only Run-Root Invariant Preserved
# ===========================================================================
def test_read_only_run_roots_preserved() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        suite_dir = root / "suite"
        label_root = root / "runs/p2b_pilot_a7_label"
        pilot_root = root / "runs/p2b_pilot_arms"
        adopt_spec = {"N4": (4, 4), "P": (4, 4), "V": (9, 10), "F": (12, 12), "H": (12, 12)}
        cases_by_fam, _, labels_path = _build_dummy_label_block(
            label_root, suite_dir, adopt_spec, n_cases=12, a7_pass_counts={f: (8, 8) for f in A.CANDIDATE_FAMILIES}
        )
        for fam in A.CANDIDATE_FAMILIES:
            for prof in A.PROFILES:
                for i, cid in enumerate(cases_by_fam[fam]):
                    _write_attempt(pilot_root / prof / fam / "a4_inspect" / cid, fam, passed=(i < 4), adopted=False)
                    _write_attempt(pilot_root / prof / fam / "a5_passive_ksys" / cid, fam, passed=(i < 8), adopted=False)

        before_label = A.trajectory_tree_sha256(label_root, A.CANDIDATE_FAMILIES)
        before_pilot = A.trajectory_tree_sha256(pilot_root, A.CANDIDATE_FAMILIES)

        with _mock_valid_lock(root, labels_path):
            out_path = root / "results/pilot_report.json"
            rc = P2B.main(
                [
                    "--mode",
                    "pilot",
                    "--labels",
                    str(labels_path),
                    "--label-run-root",
                    str(label_root),
                    "--pilot-run-root",
                    str(pilot_root),
                    "--instances-dir",
                    str(suite_dir),
                    "--out",
                    str(out_path),
                ]
            )
            assert rc == 0 and out_path.is_file()

            after_label = A.trajectory_tree_sha256(label_root, A.CANDIDATE_FAMILIES)
            after_pilot = A.trajectory_tree_sha256(pilot_root, A.CANDIDATE_FAMILIES)
            assert after_label == before_label, "label_run_root was modified!"
            assert after_pilot == before_pilot, "pilot_run_root was modified!"

            # Reject --out inside label_run_root or pilot_run_root
            for bad_out in (label_root / "report.json", pilot_root / "sub/report.json"):
                try:
                    P2B.main(
                        [
                            "--mode",
                            "pilot",
                            "--labels",
                            str(labels_path),
                            "--label-run-root",
                            str(label_root),
                            "--pilot-run-root",
                            str(pilot_root),
                            "--instances-dir",
                            str(suite_dir),
                            "--out",
                            str(bad_out),
                        ]
                    )
                    raise AssertionError(f"Accepted --out inside run root: {bad_out}")
                except ValueError as exc:
                    assert "read-only run root" in str(exc)

            # Reject pilot_run_root == label_run_root
            try:
                P2B.run_pilot_analysis(
                    labels_path=labels_path,
                    label_run_root=label_root,
                    pilot_run_root=label_root,
                    instances_dir=suite_dir,
                    expected_n=12,
                )
                raise AssertionError("Accepted identical label_run_root and pilot_run_root")
            except ValueError as exc:
                assert "different directory" in str(exc)
    print("test_read_only_run_roots_preserved PASSED")


# ===========================================================================
# Test 4: Pilot Qualification Gates (i)-(iv) & Mandatory 5-Family Reporting
# ===========================================================================
def test_pilot_qualification_all_four_gates_and_descriptive_5_families() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        suite_dir = root / "suite"
        label_root = root / "runs/p2b_pilot_a7_label"
        pilot_root = root / "runs/p2b_pilot_arms"

        # Use n_cases = 100? No, n_cases = 20 gives exact 5% increments (60%=12/20, 62.5% via 13/20 or 12+13/40=62.5%, 10%=2/20, 9% via n=100 or 20*2=40 -> 9% not exact, wait: with n=20 across 2 models:
        # pooled a5-a4: qwen4 has 2/20=+10%, gemma4 has 2/20=+10% => +10.0pp;
        # qwen4 has 1/20=+5%, gemma4 has 2/20=+10% => +7.5pp (or n=100: +9pp vs +10pp; or n=20 with 1.8/20 not integer -> n=50 gives 2% steps, n=100 gives 1% steps; n=25 gives 4% steps, 2 models -> 2% steps; n=50 -> 1% steps!).
        # Let's use n_cases = 20 for fast exact boundaries OR n_cases = 50 (only 50*5*2*3 = 1500 tiny JSONs, <0.2s!).
        # Even better: n_cases = 50 across 2 models gives exact 1% pooled steps (e.g. +10.0pp vs +9.0pp, 60.0% vs 62.0%, 90.0%)!
        # Wait: let's check 62.5% specifically from spec: n_cases = 16 gives exact 62.5% (10/16 = 0.625) and n_cases = 20 gives 60.0% (12/20 = 0.600) and 62.5% = (12/20 + 13/20)/2 = 0.625!
        # And for +10.0pp vs +9.0pp: with n_cases = 50, (5+5)/100 = +10.0pp, (4+5)/100 = +9.0pp, and 60.0% = 30/50, 62.5% with n=40: (25/40)=62.5%, (24/40)=60.0%, and (4+4)/80 = 10.0pp, (3+4)/80 = 8.75pp.
        # With n_cases = 100? Actually n_cases = 20 is super fast, let's check n_cases = 20 vs 50:
        # Wait: 40 cases across 2 models = 80 runs per arm -> 60.0% = 24/40, 62.5% = 25/40, 90.0% = 36/40, +10.0pp = 4/40, +8.75pp = 7/80.
        # Or n_cases = 20 for pass case and 20 for fail cases:
        # Wait: with n_cases = 100? No, 100*5*2*3 = 3000 files takes ~0.5s; 20*5*2*3 = 600 files takes ~0.1s! Let's check exact values for n_cases = 40:
        #   40 cases:
        #   - N4 (PASS all 4, pred_le_0 with 0 pilot invocations!):
        #       a4: qwen4 24/40 (60.0%), gemma4 24/40 (60.0%) -> pooled 60.0% (exact boundary PASS)
        #       a5: qwen4 28/40 (70.0%), gemma4 28/40 (70.0%) -> a5 - a4 = +10.0pp (exact boundary PASS)
        #       a7: 0/40 adopted on both models -> pred_le_0; fixture_rc0 = 40/40, n_pilot_adopted=0 -> combined_rc0=1.0 >= 0.90 PASS!
        #   - P (FAIL gate (i) only: a5 - a4 = +9.0pp? Use n_cases=50? Wait: with n_cases=50, 62.5% is 31.25/50. With n_cases=40, 9% is 3.6/40. With n_cases=200 it's exact for BOTH 9.0% AND 62.5%, or we can run two small passes of n=20 or n=100!).
        # Let's run a crisp n_cases=20 suite for all 5 families (testing gate ii=62.5% = (12+13)/40, gate iii both>=90% vs one>=90%, gate iv 0-invocation pass vs broken-tool fail) AND a focused n_cases=50 check for exact +10.0pp vs +9.0pp!

        n_cases = 20
        cases_by_fam = _write_suite(suite_dir, A.CANDIDATE_FAMILIES, n_cases)

        # Configure the 5 families:
        # N4: pred_le_0 (0/20, 0/20 adopted) — PASSES all 4 gates at exact boundaries:
        #     a4 = 12/20 (60.0%), a5 = 14/20 (70.0%, +10.0pp), a7 = 10/20 (50.0%), 0 invocations + 20/20 fixture rc0 -> PASS
        # P:  pred_le_0 (10/20, 10/20 adopted) — FAILS gate (ii) ONLY:
        #     a4 = (12/20, 13/20) -> pooled 62.5% > 60.0% (FAIL), a5 = (15/20, 16/20) (+15.0pp), a7 = (12/20, 12/20)
        # V:  pred_gt_0 (20/20, 20/20 adopted) — FAILS gate (iii) ONLY:
        #     a4 = (10/20, 10/20) (50%), a5 = (18/20, 18/20) (90%, 90%), a7 = (19/20, 18/20) (95%, 90%) -> BOTH models >= 90% (FAIL)
        # F:  pred_gt_0 (20/20, 20/20 adopted) — PASSES all 4 gates even though ONE model is saturated >=90%:
        #     a4 = (8/20, 8/20) (40%), a5 = (18/20, 16/20) (90%, 80%), a7 = (19/20, 17/20) (95%, 85%) -> gemma4 < 90% (PASS)
        # H:  pred_gt_0 (20/20, 20/20 adopted) — FAILS gate (iv) ONLY (broken tool: only 10/20 rc0 per model -> combined (20+20)/(20+40) = 40/60 = 66.7% < 90%):
        #     a4 = (6/20, 6/20) (30%), a5 = (14/20, 14/20) (70%), a7 = (14/20, 14/20) (70%)
        specs = {
            "N4": {"ad": (0, 0), "rc0": (0, 0), "a4": (12, 12), "a5": (14, 14), "a7": (10, 10)},
            "P":  {"ad": (10, 10), "rc0": (10, 10), "a4": (12, 13), "a5": (15, 16), "a7": (12, 12)},
            "V":  {"ad": (20, 20), "rc0": (20, 20), "a4": (10, 10), "a5": (18, 18), "a7": (19, 18)},
            "F":  {"ad": (20, 20), "rc0": (20, 20), "a4": (8, 8), "a5": (18, 16), "a7": (19, 17)},
            "H":  {"ad": (20, 20), "rc0": (10, 10), "a4": (6, 6), "a5": (14, 14), "a7": (14, 14)},
        }
        for fam, sp in specs.items():
            cids = cases_by_fam[fam]
            for idx_p, prof in enumerate(A.PROFILES):
                for i, cid in enumerate(cids):
                    is_ad = i < sp["ad"][idx_p]
                    rc = 0 if (is_ad and i < sp["rc0"][idx_p]) else (1 if is_ad else 0)
                    _write_attempt(
                        label_root / prof / fam / "a7_active" / cid,
                        fam,
                        passed=(i < sp["a7"][idx_p]),
                        adopted=is_ad,
                        tool_rc=rc,
                    )
                    _write_attempt(
                        pilot_root / prof / fam / "a4_inspect" / cid,
                        fam,
                        passed=(i < sp["a4"][idx_p]),
                        adopted=False,
                    )
                    _write_attempt(
                        pilot_root / prof / fam / "a5_passive_ksys" / cid,
                        fam,
                        passed=(i < sp["a5"][idx_p]),
                        adopted=False,
                    )

        labels_path = root / "results/p2b_adoption/labels.json"
        _build_locked_labels_report(label_root, cases_by_fam, labels_path)

        with _mock_valid_lock(root, labels_path):
            rep, _ = P2B.run_pilot_analysis(
                labels_path=labels_path,
                label_run_root=label_root,
                pilot_run_root=pilot_root,
                instances_dir=suite_dir,
                expected_n=n_cases,
            )

        assert A.verify_report(rep)
        assert rep["schema_version"] == "p2b-pilot-v1"
        assert set(rep["families"].keys()) == set(A.CANDIDATE_FAMILIES)
        # All 5 families must emit adoption CP95 and descriptive theta75 (N2)
        for fam in A.CANDIDATE_FAMILIES:
            fd = rep["families"][fam]
            assert fd["pilot_adoption"]["telemetry"]["pooled"]["adoption_cp95"] is not None
            assert fd["theta75"] is not None and "theta" in fd["theta75"]

        assert rep["qualified_families"] == ["N4", "F"], rep["qualified_families"]
        assert rep["families"]["N4"]["gates"] == {
            "completeness_ok": True,
            "knowledge_manipulation_ge_10pp": True,
            "non_ceiling_a4_le_60pct": True,
            "non_saturated_a5_a7": True,
            "tool_validity_ok": True,
        }
        assert rep["families"]["N4"]["gate_metrics"]["n_pilot_adopted"] == 0
        assert rep["families"]["N4"]["gate_metrics"]["pilot_only_rc0_rate"] is None
        assert rep["families"]["N4"]["gate_metrics"]["combined_rc0_rate"] == 1.0

        assert rep["families"]["P"]["gates"]["non_ceiling_a4_le_60pct"] is False
        assert abs(rep["families"]["P"]["gate_metrics"]["pooled_a4"] - 0.625) < 1e-6
        assert rep["families"]["P"]["gates"]["knowledge_manipulation_ge_10pp"] is True

        assert rep["families"]["V"]["gates"]["non_saturated_a5_a7"] is False
        assert rep["families"]["F"]["gates"]["non_saturated_a5_a7"] is True

        assert rep["families"]["H"]["gates"]["tool_validity_ok"] is False
        assert abs(rep["families"]["H"]["gate_metrics"]["combined_rc0_rate"] - (40.0 / 60.0)) < 1e-5

        # Plan handoff check: L=1 (N4), G=1 (F) -> H6 descriptive, H7 confirmatory_single_family
        plan = rep["confirmatory_plan"]
        assert (plan["L"], plan["G"], plan["H6"], plan["H7"]) == (1, 1, "descriptive", "confirmatory_single_family")
        assert plan["run_families"] == ["N4", "F"]
        assert set(rep["confirmatory_seeds"].keys()) == {"N4", "F"}

        # Focused check for gate (i) boundary: +10.0pp PASS vs +9.0pp FAIL (n=50 -> 100 model-runs)
        suite_g1 = root / "suite_g1"
        lbl_g1 = root / "runs/lbl_g1"
        pil_g1 = root / "runs/pil_g1"
        cases_g1 = _write_suite(suite_g1, A.CANDIDATE_FAMILIES, 50, fixture_ok_counts={"H": 44})
        for fam in A.CANDIDATE_FAMILIES:
            for idx_p, prof in enumerate(A.PROFILES):
                # N4: +10.0pp exact (a4=20/50, a5=25/50 both models)
                # P:  +9.0pp exact (qwen4 a4=20,a5=25 (+10pp); gemma4 a4=20,a5=24 (+8pp) -> pooled +9.0pp FAIL)
                # H:  fixture_rc0 = 44/50 = 88% < 90% -> FAIL gate (iv)
                a4_n = 20
                a5_n = 24 if (fam == "P" and prof == "gemma4") else 25
                for i, cid in enumerate(cases_g1[fam]):
                    _write_attempt(lbl_g1 / prof / fam / "a7_active" / cid, fam, passed=(i < 25), adopted=True, tool_rc=0)
                    _write_attempt(pil_g1 / prof / fam / "a4_inspect" / cid, fam, passed=(i < a4_n), adopted=False)
                    _write_attempt(pil_g1 / prof / fam / "a5_passive_ksys" / cid, fam, passed=(i < a5_n), adopted=False)
        lp_g1 = root / "results/labels_g1.json"
        _build_locked_labels_report(lbl_g1, cases_g1, lp_g1)
        with _mock_valid_lock(root, lp_g1):
            rep_g1, _ = P2B.run_pilot_analysis(
                labels_path=lp_g1,
                label_run_root=lbl_g1,
                pilot_run_root=pil_g1,
                instances_dir=suite_g1,
                expected_n=50,
            )
        assert rep_g1["families"]["N4"]["gates"]["knowledge_manipulation_ge_10pp"] is True
        assert abs(rep_g1["families"]["N4"]["a5_minus_a4"]["theta"] - 0.10) < 1e-6
        assert rep_g1["families"]["P"]["gates"]["knowledge_manipulation_ge_10pp"] is False
        assert abs(rep_g1["families"]["P"]["a5_minus_a4"]["theta"] - 0.09) < 1e-6
        assert rep_g1["families"]["H"]["gates"]["tool_validity_ok"] is False
        assert abs(rep_g1["families"]["H"]["gate_metrics"]["fixture_rc0_rate"] - 0.88) < 1e-6
    print("test_pilot_qualification_all_four_gates_and_descriptive_5_families PASSED")


# ===========================================================================
# Helper to build synthetic confirmatory datasets with exact controlled diffs
# ===========================================================================
def _setup_confirmatory_fixture(
    root: Path,
    *,
    pilot_adopt: dict[str, tuple[int, int]],
    qualified: list[str],
    arm_pass_patterns: dict[str, dict[str, dict[str, list[bool]]]],
    n_conf: int = 20,
    conf_adopt_override: dict[str, tuple[int, int]] | None = None,
    terminations_override: dict[tuple[str, str, str, int], str] | None = None,
    tokens_override: dict[tuple[str, str, str, int], int | None] | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Create locked pilot labels + confirmatory suite & runs for controlled statistical tests."""
    pilot_suite = root / "pilot_suite"
    label_root = root / "runs/label"
    _, _, labels_path = _build_dummy_label_block(label_root, pilot_suite, pilot_adopt, n_cases=12)

    conf_suite = root / "conf_suite"
    conf_root = root / "runs/conf"
    run_fams = sorted(arm_pass_patterns.keys(), key=lambda f: A.FAMILY_ORDER.index(f))
    conf_cases = _write_suite(conf_suite, run_fams, n_conf)

    for fam, arm_dict in arm_pass_patterns.items():
        cids = conf_cases[fam]
        for arm, prof_dict in arm_dict.items():
            for prof, flags in prof_dict.items():
                assert len(flags) == n_conf, f"{fam}/{arm}/{prof}: expected {n_conf}, got {len(flags)}"
                for i, cid in enumerate(cids):
                    term = (terminations_override or {}).get((fam, prof, arm, i), "final")
                    tok = (tokens_override or {}).get((fam, prof, arm, i), 400 if arm != "a7_active" else 320)
                    if arm == "a7_active" and conf_adopt_override and fam in conf_adopt_override:
                        ad_n = conf_adopt_override[fam][0 if prof == "qwen4" else 1]
                        is_ad = i < ad_n
                    else:
                        is_ad = arm in ("a7_active", "a7_tf", "a7_placebo")
                    _write_attempt(
                        conf_root / prof / fam / arm / cid,
                        fam,
                        passed=flags[i],
                        adopted=is_ad,
                        termination=term,
                        llm_turns=0 if term == "transport_error" else 5,
                        completion_tokens=tok,
                    )
    return labels_path, label_root, conf_root, conf_suite


def _pattern(n: int, k_true: int, *, shift: int = 0) -> list[bool]:
    out = [False] * n
    for j in range(k_true):
        out[(j + shift) % n] = True
    return out


# ===========================================================================
# Test 5: IUT H6 Prevents Old Delta False Positive + Zero-Variance Boundary
# ===========================================================================
def test_iut_h6_prevents_old_delta_false_positive() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        n = 40
        # L=2 (N4, P pred_le_0), G=2 (F, H pred_gt_0), V uncertain
        pilot_adopt = {"N4": (4, 4), "P": (5, 5), "V": (10, 10), "F": (12, 12), "H": (12, 12)}

        # Construct gt families with theta75 == 0.00 (with non-zero variance so p_H6a = 0.50):
        # a5 passes on indices 0..19 (20/40), a7 passes on indices 5..24 (20/40) -> 5 wins, 5 losses -> mean=0.0, se>0, p=0.50!
        # Construct le families with theta75 == -0.35 (a5 passes 30/40, a7 passes 16/40 -> 14 losses, 0 wins -> theta=-0.35, p_H6b < 0.0001)
        gt_a5 = _pattern(n, 20, shift=0)
        gt_a7 = _pattern(n, 20, shift=5)
        le_a5 = _pattern(n, 30, shift=0)
        le_a7 = _pattern(n, 16, shift=0)
        le_tf = _pattern(n, 28, shift=0)
        le_pl = _pattern(n, 16, shift=0)
        base_a4 = _pattern(n, 10, shift=0)

        arms = {}
        for fam in ("F", "H"):
            arms[fam] = {
                "a4_inspect": {"qwen4": base_a4, "gemma4": base_a4},
                "a5_passive_ksys": {"qwen4": gt_a5, "gemma4": gt_a5},
                "a7_active": {"qwen4": gt_a7, "gemma4": gt_a7},
                "a7_tf": {"qwen4": gt_a7, "gemma4": gt_a7},
            }
        for fam in ("N4", "P"):
            arms[fam] = {
                "a4_inspect": {"qwen4": base_a4, "gemma4": base_a4},
                "a5_passive_ksys": {"qwen4": le_a5, "gemma4": le_a5},
                "a7_active": {"qwen4": le_a7, "gemma4": le_a7},
                "a7_tf": {"qwen4": le_tf, "gemma4": le_tf},
                "a7_placebo": {"qwen4": le_pl, "gemma4": le_pl},
            }

        labels_path, label_root, conf_root, conf_suite = _setup_confirmatory_fixture(
            root, pilot_adopt=pilot_adopt, qualified=["N4", "P", "F", "H"], arm_pass_patterns=arms, n_conf=n
        )
        with _mock_valid_lock(root, labels_path):
            rep, _ = P2B.run_confirmatory_analysis(
                labels_path=labels_path,
                label_run_root=label_root,
                run_root=conf_root,
                instances_dir=conf_suite,
                qualified=["N4", "P", "F", "H"],
                expected_n=n,
            )

        h6 = rep["primary"]["H6"]
        assert h6["status"] == "confirmatory_iut"
        assert abs(h6["H6a_gt"]["theta"] - 0.0) < 1e-6
        assert abs(h6["p_H6a"] - 0.5) < 1e-6
        assert abs(h6["H6b_le"]["theta"] - (-0.35)) < 1e-6
        assert h6["p_H6b"] < 0.0001
        assert abs(h6["p_H6"] - 0.5) < 1e-6
        assert h6["rejected"] is False
        assert rep["primary"]["decisions"]["H6_rejected"] is False
        # Delta_H6 is large and positive with CI95 > 0, yet role is effect_size_only!
        de = h6["delta_effect_size"]
        assert de["role"] == "effect_size_only_not_confirmatory_test"
        assert abs(de["delta_h6"] - 0.35) < 1e-6
        assert de["ci95"][0] > 0.15

        # Opposite signs & zero-variance (se == 0) boundary helper checks
        d_unanimous_win = {("F", "qwen4"): {f"c{i}": 1.0 for i in range(10)}, ("F", "gemma4"): {f"c{i}": 1.0 for i in range(10)}}
        w_win = P2B._clean_wald(d_unanimous_win, margin=0.0, direction="greater")
        assert w_win["se"] == 0.0 and w_win["p_onesided"] is None and w_win["p_effective"] == 0.0

        d_unanimous_tie = {("F", "qwen4"): {f"c{i}": 0.0 for i in range(10)}, ("F", "gemma4"): {f"c{i}": 0.0 for i in range(10)}}
        w_tie = P2B._clean_wald(d_unanimous_tie, margin=0.0, direction="greater")
        assert w_tie["se"] == 0.0 and w_tie["p_onesided"] is None and w_tie["p_effective"] == 1.0

        d_unanimous_neg = {("N4", "qwen4"): {f"c{i}": -1.0 for i in range(10)}, ("N4", "gemma4"): {f"c{i}": -1.0 for i in range(10)}}
        w_neg_lt = P2B._clean_wald(d_unanimous_neg, margin=0.0, direction="less")
        w_neg_gt = P2B._clean_wald(d_unanimous_neg, margin=0.0, direction="greater")
        assert w_neg_lt["p_effective"] == 0.0 and w_neg_gt["p_effective"] == 1.0
    print("test_iut_h6_prevents_old_delta_false_positive PASSED")


# ===========================================================================
# Test 6: Holm Step-Down Allocation on (L=2, G=2) (All 4 Configurations)
# ===========================================================================
def test_holm_stepdown_allocation_2v2() -> None:
    """Verify exact Bretz/Holm step-down on {H6, H7} at alpha=0.025 across all 4 regimes."""
    # Helper to construct cell diffs giving an exact target one-sided p-value (using continuous diffs in unit test of _evaluate_confirmatory_branch!)
    # Wait: _evaluate_confirmatory_branch uses binary pass flags, so let's test BOTH:
    # (1) exact bretz_graphical_holm configurations directly on the 4 exact p-value pairs from spec §2.7(6), AND
    # (2) full end-to-end `_evaluate_confirmatory_branch` with binary pass records calibrated to land strictly inside each of the 4 Holm regimes!
    alpha = 0.025
    cases_exact = [
        (0.010, 0.020, True, True),    # (a) 0.010 <= 0.0125 -> H6 rejects -> H7 tested at 0.025 -> 0.020 <= 0.025 -> both reject
        (0.015, 0.020, False, False),  # (b) min(0.015, 0.020) > 0.0125 -> neither rejects
        (0.010, 0.030, True, False),   # (c) 0.010 <= 0.0125 -> H6 rejects -> 0.030 > 0.025 -> H7 fails
        (0.022, 0.011, True, True),    # (d) 0.011 <= 0.0125 -> H7 rejects -> unlocks 0.025 for H6 -> 0.022 <= 0.025 -> both reject
    ]
    for p6, p7, exp6, exp7 in cases_exact:
        h = P2B.bretz_graphical_holm(
            {"H6": p6, "H7": p7},
            alpha=alpha,
            weights={"H6": 0.5, "H7": 0.5},
            transitions={"H6": {"H7": 1.0}, "H7": {"H6": 1.0}},
        )
        assert h["rejected_set"] == {"H6": exp6, "H7": exp7}, (p6, p7, h)

    # Now build real binary records for `_evaluate_confirmatory_branch` hitting all 4 regimes!
    # For 2 families, each with N=50 identical across models:
    # Suppose each family has k wins (+1) and m losses (-1) out of N=50.
    # Let's compute exact p for (k, m) with N=50:
    def _make_pair_records(n: int, k_win: int, k_loss: int) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Return (arm_a, arm_b) where arm_a - arm_b has k_win (+1), k_loss (-1), rest 0."""
        ra, rb = {}, {}
        for i in range(n):
            cid = f"c{i:03d}"
            if i < k_win:
                pa, pb = True, False
            elif i < k_win + k_loss:
                pa, pb = False, True
            else:
                pa, pb = False, False
            ra[cid] = {"pass": pa, "termination": "final"}
            rb[cid] = {"pass": pb, "termination": "final"}
        return ra, rb

    # Calibrate exact binary counts (n=50 per family, 2 families => 100 paired instances):
    # (k=14, l=5): mean=9/50=0.18, var=(14+5 - 50*0.18^2)/49 = 17.38/49=0.3547, se_2f = sqrt(2*0.3547/50)/2 = 0.05956 -> z = 3.022 -> p = 0.00125 (strong <= 0.0125)
    # (k=12, l=5): mean=0.14, var=(17 - 0.98)/49=0.3269, se_2f=0.05718 -> z=2.448 -> p=0.00718 (<= 0.0125)
    # (k=11, l=5): mean=0.12, var=(16 - 0.72)/49=0.3118, se_2f=0.05584 -> z=2.149 -> p=0.0158 (in (0.0125, 0.025)!)
    # (k=10, l=5): mean=0.10, var=(15 - 0.50)/49=0.2959, se_2f=0.05440 -> z=1.838 -> p=0.0330 (> 0.025!)
    # Let's construct a helper for the 2v2 binary records:
    plan_2v2 = {
        "L": 2,
        "G": 2,
        "h6_pred_le_0": ["N4", "P"],
        "h6_pred_gt_0": ["F", "H"],
        "run_families": ["N4", "P", "F", "H"],
        "descriptive_only_families": [],
        "H6": "confirmatory_iut",
        "H7": "confirmatory",
        "H7_families": ["N4", "P"],
        "fallback_endpoint": None,
        "alpha": "Holm over {H6 (p = max(p_H6a, p_H6b)), H7} at one-sided 0.025",
    }

    def _run_2v2_counts(gt_km: tuple[int, int], le_km: tuple[int, int], h7_km: tuple[int, int]) -> dict[str, Any]:
        n = 50
        recs: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
        for fam in ("F", "H"):
            a7, a5 = _make_pair_records(n, gt_km[0], gt_km[1])
            for prof in A.PROFILES:
                recs[(fam, prof)] = {"a7_active": a7, "a5_passive_ksys": a5}
        for fam in ("N4", "P"):
            # For H6b (less): a7 - a5 negative => a5 wins le_km[0], a7 wins le_km[1]
            a5, a7 = _make_pair_records(n, le_km[0], le_km[1])
            # For H7: construct a7_tf relative to a7! Easier: construct a7_tf with exact diff vs a7
            a7_tf: dict[str, dict[str, Any]] = {}
            # Pick indices where a7 is False to flip True (wins) and True to flip False (losses)
            false_ids = [cid for cid, r in sorted(a7.items()) if not r["pass"]]
            true_ids = [cid for cid, r in sorted(a7.items()) if r["pass"]]
            win_set = set(false_ids[: h7_km[0]])
            loss_set = set(true_ids[: h7_km[1]])
            for cid, r in a7.items():
                if cid in win_set:
                    p = True
                elif cid in loss_set:
                    p = False
                else:
                    p = r["pass"]
                a7_tf[cid] = {"pass": p, "termination": "final"}
            for prof in A.PROFILES:
                recs[(fam, prof)] = {
                    "a5_passive_ksys": a5,
                    "a7_active": a7,
                    "a7_tf": a7_tf,
                    "a7_placebo": a7,
                }
        return P2B._evaluate_confirmatory_branch(
            recs, plan_2v2, A.PROFILES, alpha_onesided=0.025, ni_margin=0.075,
            drop_transport_missing=True, drop_wall_timeout=False
        )

    # (a) p_H6 ~ 0.0072 <= 0.0125, p_H7 ~ 0.0158 <= 0.025 -> both reject
    ra = _run_2v2_counts((12, 5), (14, 5), (11, 5))
    assert ra["H6"]["p_H6"] < 0.0125 and 0.0125 < ra["H7"]["p_H7"] < 0.025
    assert ra["decisions"]["H6_rejected"] is True and ra["decisions"]["H7_rejected"] is True

    # (b) p_H6 ~ 0.0158 > 0.0125, p_H7 ~ 0.0158 > 0.0125 -> NEITHER rejects!
    rb = _run_2v2_counts((11, 5), (14, 5), (11, 5))
    assert 0.0125 < rb["H6"]["p_H6"] < 0.025 and 0.0125 < rb["H7"]["p_H7"] < 0.025
    assert rb["decisions"]["H6_rejected"] is False and rb["decisions"]["H7_rejected"] is False

    # (c) p_H6 ~ 0.0072 <= 0.0125, p_H7 ~ 0.033 > 0.025 -> H6 rejects, H7 fails
    rc = _run_2v2_counts((12, 5), (14, 5), (10, 5))
    assert rc["H6"]["p_H6"] < 0.0125 and rc["H7"]["p_H7"] > 0.025
    assert rc["decisions"]["H6_rejected"] is True and rc["decisions"]["H7_rejected"] is False

    # (d) p_H7 ~ 0.0072 <= 0.0125, p_H6 ~ 0.0158 <= 0.025 -> H7 steps down and unlocks 0.025 for H6 -> BOTH reject!
    rd = _run_2v2_counts((11, 5), (14, 5), (12, 5))
    assert rd["H7"]["p_H7"] < 0.0125 and 0.0125 < rd["H6"]["p_H6"] < 0.025
    assert rd["decisions"]["H7_rejected"] is True and rd["decisions"]["H6_rejected"] is True
    print("test_holm_stepdown_allocation_2v2 PASSED")


# ===========================================================================
# Test 7: Exhaustive (L, G) Branches & L=0 Fixed-Sequence Fallback
# ===========================================================================
def test_exhaustive_lg_branches_and_l0_fallback() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        n = 50
        # Pilot labels: N4=pred_le_0, P=pred_le_0, V=uncertain, F=pred_gt_0, H=pred_gt_0
        pilot_adopt = {"N4": (4, 4), "P": (5, 5), "V": (10, 10), "F": (12, 12), "H": (12, 12)}

        # Helper to build arm patterns where H7 has p in (0.0125, 0.025) (~0.0158 for L=2, ~0.019 for L=1):
        # For L=2 (N=50 each): k_win=11, k_loss=5 => p_H7 = 0.0158 <= 0.025 (would FAIL 0.0125, PASSES full 0.025!)
        def _le_arms_p016() -> dict[str, dict[str, list[bool]]]:
            a4 = _pattern(n, 10)
            a5 = _pattern(n, 35)
            a7 = _pattern(n, 15, shift=0)  # indices 0..14 True, 15..49 False
            # a7_tf: 11 wins on 15..25, 5 losses on 0..4 => net +6/50
            a7_tf = [False] * n
            for i in range(5, 26):
                a7_tf[i] = True
            return {
                "a4_inspect": {"qwen4": a4, "gemma4": a4},
                "a5_passive_ksys": {"qwen4": a5, "gemma4": a5},
                "a7_active": {"qwen4": a7, "gemma4": a7},
                "a7_tf": {"qwen4": a7_tf, "gemma4": a7_tf},
                "a7_placebo": {"qwen4": a7, "gemma4": a7},
            }

        def _gt_arms() -> dict[str, dict[str, list[bool]]]:
            a4 = _pattern(n, 10)
            a5 = _pattern(n, 20)
            a7 = _pattern(n, 38)
            return {
                "a4_inspect": {"qwen4": a4, "gemma4": a4},
                "a5_passive_ksys": {"qwen4": a5, "gemma4": a5},
                "a7_active": {"qwen4": a7, "gemma4": a7},
                "a7_tf": {"qwen4": a7, "gemma4": a7},
            }

        # (a) L=2, G=1 (qualified = N4, P, V, F): H6 descriptive (rejected=False), H7 gets full 0.025 (p~0.0158 REJECTS!),
        #     V is in run_families as descriptive_only_families and excluded from H7.
        lp, lr, cr, cs = _setup_confirmatory_fixture(
            root / "b_21",
            pilot_adopt=pilot_adopt,
            qualified=["N4", "P", "V", "F"],
            arm_pass_patterns={"N4": _le_arms_p016(), "P": _le_arms_p016(), "V": _gt_arms(), "F": _gt_arms()},
            n_conf=n,
        )
        with _mock_valid_lock(root / "b_21", lp):
            r21, _ = P2B.run_confirmatory_analysis(
                labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs,
                qualified=["N4", "P", "V", "F"], expected_n=n,
            )
        assert r21["confirmatory_plan"]["descriptive_only_families"] == ["V"]
        assert r21["primary"]["H6"]["status"] == "descriptive" and r21["primary"]["H6"]["rejected"] is False
        assert r21["primary"]["H7"]["status"] == "confirmatory"
        assert 0.0125 < r21["primary"]["H7"]["p_H7"] < 0.025
        assert r21["primary"]["decisions"]["H7_rejected"] is True
        assert r21["primary"]["H7"]["families"] == ["N4", "P"]
        assert r21["per_family"]["V"]["descriptive_only"] is True
        assert r21["per_family"]["V"]["in_confirmatory_selection"] is False

        # (b) L=2, G=0 (qualified = N4, P, V): H6 not_defined, H7 confirmatory at full 0.025
        lp, lr, cr, cs = _setup_confirmatory_fixture(
            root / "b_20",
            pilot_adopt=pilot_adopt,
            qualified=["N4", "P", "V"],
            arm_pass_patterns={"N4": _le_arms_p016(), "P": _le_arms_p016(), "V": _gt_arms()},
            n_conf=n,
        )
        with _mock_valid_lock(root / "b_20", lp):
            r20, _ = P2B.run_confirmatory_analysis(
                labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs,
                qualified=["N4", "P", "V"], expected_n=n,
            )
        assert r20["primary"]["H6"]["status"] == "not_defined" and r20["primary"]["H6"]["rejected"] is False
        assert r20["primary"]["H7"]["status"] == "confirmatory" and r20["primary"]["decisions"]["H7_rejected"] is True

        # (c) L=1, G=2 (P, F, H), L=1, G=1 (P, F), L=1, G=0 (P, V): H7 confirmatory_single_family at full 0.025
        def _le_single_strong() -> dict[str, dict[str, list[bool]]]:
            a4 = _pattern(n, 10)
            a5 = _pattern(n, 35)
            a7 = _pattern(n, 15)
            a7_tf = _pattern(n, 30)
            return {
                "a4_inspect": {"qwen4": a4, "gemma4": a4},
                "a5_passive_ksys": {"qwen4": a5, "gemma4": a5},
                "a7_active": {"qwen4": a7, "gemma4": a7},
                "a7_tf": {"qwen4": a7_tf, "gemma4": a7_tf},
                "a7_placebo": {"qwen4": a7, "gemma4": a7},
            }

        for tag, qf, fdict, exp_h6 in (
            ("b_12", ["P", "F", "H"], {"P": _le_single_strong(), "F": _gt_arms(), "H": _gt_arms()}, "descriptive"),
            ("b_11", ["P", "F"], {"P": _le_single_strong(), "F": _gt_arms()}, "descriptive"),
            ("b_10", ["P", "V"], {"P": _le_single_strong(), "V": _gt_arms()}, "not_defined"),
        ):
            lp, lr, cr, cs = _setup_confirmatory_fixture(
                root / tag, pilot_adopt=pilot_adopt, qualified=qf, arm_pass_patterns=fdict, n_conf=n
            )
            with _mock_valid_lock(root / tag, lp):
                rx, _ = P2B.run_confirmatory_analysis(
                    labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs, qualified=qf, expected_n=n
                )
            assert rx["primary"]["H6"]["status"] == exp_h6 and rx["primary"]["H6"]["rejected"] is False
            assert rx["primary"]["H7"]["status"] == "confirmatory_single_family"
            assert rx["primary"]["H7"]["single_family"] is True
            assert rx["primary"]["H7"]["families"] == ["P"]
            assert rx["primary"]["decisions"]["H7_rejected"] is True

        # (d) L=0, G=2 (F, H) fallback H3-P2b -> H1-P2b:
        #     (i) H3 passes (+20pp) -> H1 tested & rejected (theta75 = +10pp > -7.5pp)
        def _l0_arms(h3_pass: bool) -> dict[str, dict[str, list[bool]]]:
            a4 = _pattern(n, 20)
            a5 = _pattern(n, 32) if h3_pass else _pattern(n, 20)  # 0 diff when h3_pass=False
            a7 = _pattern(n, 37) if h3_pass else _pattern(n, 25)  # +10pp over a5 either way!
            return {
                "a4_inspect": {"qwen4": a4, "gemma4": a4},
                "a5_passive_ksys": {"qwen4": a5, "gemma4": a5},
                "a7_active": {"qwen4": a7, "gemma4": a7},
            }

        lp, lr, cr, cs = _setup_confirmatory_fixture(
            root / "b_02_pass", pilot_adopt=pilot_adopt, qualified=["F", "H"],
            arm_pass_patterns={"F": _l0_arms(True), "H": _l0_arms(True)}, n_conf=n,
        )
        with _mock_valid_lock(root / "b_02_pass", lp):
            r02p, _ = P2B.run_confirmatory_analysis(
                labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs, qualified=["F", "H"], expected_n=n
            )
        assert r02p["primary"]["H6"]["status"] == "not_defined" and r02p["primary"]["H7"]["status"] == "not_defined"
        assert r02p["primary"]["decisions"]["H3_P2b_rejected"] is True
        assert r02p["primary"]["decisions"]["H1_P2b_tested"] is True
        assert r02p["primary"]["decisions"]["H1_P2b_rejected"] is True
        assert r02p["primary"]["fallback"]["descriptive_h1_superiority_ci95_gt_0"] is True

        #     (ii) L=0, G=0 with qualified `uncertain` family V AND H3 fails -> H1 gated off (rejected=False even though theta75 == +0.10!)
        lp, lr, cr, cs = _setup_confirmatory_fixture(
            root / "b_00_failh3", pilot_adopt=pilot_adopt, qualified=["V"],
            arm_pass_patterns={"V": _l0_arms(False)}, n_conf=n,
        )
        with _mock_valid_lock(root / "b_00_failh3", lp):
            r00f, _ = P2B.run_confirmatory_analysis(
                labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs, qualified=["V"], expected_n=n
            )
        assert r00f["primary"]["decisions"]["H3_P2b_rejected"] is False
        assert r00f["primary"]["decisions"]["H1_P2b_tested"] is False
        assert r00f["primary"]["decisions"]["H1_P2b_rejected"] is False
        assert r00f["primary"]["fallback"]["H1_P2b"]["blocked_by_h3_gate"] is True
        assert abs(r00f["primary"]["fallback"]["H1_P2b"]["theta"] - 0.10) < 1e-6

        # (e) 0 qualified families: pilot sets stage4_confirmatory_generation=False; confirmatory raises ValueError
        plan_empty = A.confirmatory_plan(
            json.loads(lp.read_text(encoding="utf-8"))["families"], set()
        )
        assert plan_empty["stage4_confirmatory_generation"] is False
        with _mock_valid_lock(root / "b_00_failh3", lp):
            try:
                P2B.run_confirmatory_analysis(
                    labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs, qualified="", expected_n=n
                )
                raise AssertionError("Expected ValueError when 0 families qualify")
            except ValueError as exc:
                assert "No qualified families" in str(exc)
    print("test_exhaustive_lg_branches_and_l0_fallback PASSED")


# ===========================================================================
# Test 8: Label Transfer, Placebo, City-Cluster t3, Missingness, Fail-Closed Tokens, B4 Drift
# ===========================================================================
def test_label_transfer_placebo_city_cluster_and_missingness() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        n = 16  # 4 cases per city (vienna, berlin, helsinki, melbourne)
        # Pilot: N4, P -> pred_le_0; F, H -> pred_gt_0
        pilot_adopt = {"N4": (4, 4), "P": (5, 5), "V": (10, 10), "F": (12, 12), "H": (12, 12)}

        # In confirmatory, force F's adoption to drop to 4/16 per model (pooled 0.25 -> pred_le_0)!
        # Must be flagged stayed_in_pilot_class=False WITHOUT changing F's confirmatory H6 assignment (pred_gt_0)!
        conf_adopt_override = {
            "F": (4, 4),     # shifts from pilot pred_gt_0 -> confirmatory pred_le_0
            "H": (16, 16),   # stays pred_gt_0
            "N4": (5, 5),    # stays pred_le_0
            "P": (6, 6),     # stays pred_le_0
        }

        arms = {}
        for fam in ("F", "H"):
            a4 = _pattern(n, 4)
            a5 = _pattern(n, 8)
            a7 = _pattern(n, 14)
            arms[fam] = {
                "a4_inspect": {"qwen4": a4, "gemma4": a4},
                "a5_passive_ksys": {"qwen4": a5, "gemma4": a5},
                "a7_active": {"qwen4": a7, "gemma4": a7},
                "a7_tf": {"qwen4": a7, "gemma4": a7},
            }
        for fam in ("N4", "P"):
            a4 = _pattern(n, 4)
            a5 = _pattern(n, 13)
            a7 = _pattern(n, 6)
            a7_pl = _pattern(n, 8)   # placebo +2/16 over a7
            a7_tf = _pattern(n, 14)  # tf +8/16 over a7, +6/16 over placebo
            arms[fam] = {
                "a4_inspect": {"qwen4": a4, "gemma4": a4},
                "a5_passive_ksys": {"qwen4": a5, "gemma4": a5},
                "a7_active": {"qwen4": a7, "gemma4": a7},
                "a7_tf": {"qwen4": a7_tf, "gemma4": a7_tf},
                "a7_placebo": {"qwen4": a7_pl, "gemma4": a7_pl},
            }

        # Inject 2 transport_error rows on F/qwen4/a7_active (indices 0,1 where a7 was True, a5 was True -> ITT codes a7=0 so theta shifts down!)
        # Inject 2 wall_timeout rows on N4/qwen4/a7_active (indices 14,15 where a5=False, a7=False -> dropping them shifts N4 theta!)
        terms_ov = {
            ("F", "qwen4", "a7_active", 0): "transport_error",
            ("F", "qwen4", "a7_active", 1): "transport_error",
            ("N4", "qwen4", "a7_active", 14): "wall_timeout",
            ("N4", "qwen4", "a7_active", 15): "wall_timeout",
        }

        lp, lr, cr, cs = _setup_confirmatory_fixture(
            root / "main",
            pilot_adopt=pilot_adopt,
            qualified=["N4", "P", "F", "H"],
            arm_pass_patterns=arms,
            n_conf=n,
            conf_adopt_override=conf_adopt_override,
            terminations_override=terms_ov,
        )
        with _mock_valid_lock(root / "main", lp):
            rep, _ = P2B.run_confirmatory_analysis(
                labels_path=lp,
                label_run_root=lr,
                run_root=cr,
                instances_dir=cs,
                qualified=["N4", "P", "F", "H"],
                expected_n=n,
            )

        assert A.verify_report(rep)
        # 1. Label-transfer check (N1): F drifted to pred_le_0 descriptively, but stays in h6_pred_gt_0!
        lt_f = rep["label_transfer_check"]["F"]
        assert lt_f["pilot_locked_label"] == "pred_gt_0"
        assert lt_f["confirmatory_observed_label"] == "pred_le_0"
        assert lt_f["stayed_in_pilot_class"] is False
        assert "F" in rep["primary"]["H6"]["pred_gt_0_families"]
        assert rep["label_transfer_check"]["H"]["stayed_in_pilot_class"] is True

        # 2. Placebo companion contrast: a7_tf (14/16) - a7_placebo (8/16) == +0.375
        pl_comp = rep["primary"]["H7"]["descriptive_companions"]["a7_tf_minus_a7_placebo"]
        assert abs(pl_comp["theta"] - 0.375) < 1e-6

        # 3. 4-city Student-t3 clustered sensitivity
        cc_delta = rep["city_clustered_sensitivity"]["Delta_H6"]
        assert cc_delta["n_cities"] == 4 and cc_delta["df"] == 3
        assert abs(cc_delta["t_crit_95"] - 3.182446) < 1e-5
        assert cc_delta["ci95_t"] is not None and cc_delta["n_cities_same_sign"] == 4

        # 4. Missingness sensitivities:
        #    - ITT codes F/qwen4/a7_active indices 0,1 as fail (0.0 instead of excluded), shifting H6a theta down
        th_primary_gt = rep["primary"]["H6"]["H6a_gt"]["theta"]
        th_itt_gt = rep["sensitivities"]["itt_transport_missing_as_fail"]["H6"]["H6a_gt"]["theta"]
        assert th_itt_gt < th_primary_gt, (th_itt_gt, th_primary_gt)
        #    - wall_timeout_as_missing drops N4/qwen4 indices 14,15 (dropped_pairs_by_cell["N4:qwen4"] == 2)
        wt_drop = rep["sensitivities"]["wall_timeout_as_missing"]["H6"]["H6b_le"]["dropped_pairs_by_cell"]
        assert wt_drop["N4:qwen4"] == 2
        assert rep["primary"]["H6"]["H6b_le"]["dropped_pairs_by_cell"]["N4:qwen4"] == 0
        #    - A10/A2/B4 encapsulation notes attached
        assert "A10" in rep["tool_encapsulation_notes"]["F"]["encapsulation_rationale"]
        assert "A2/B4" in rep["tool_encapsulation_notes"]["H"]["convention_notes"]

        # 5. Fail-closed ValueError on completion_tokens <= 0
        lp_tok, lr_tok, cr_tok, cs_tok = _setup_confirmatory_fixture(
            root / "bad_tok",
            pilot_adopt=pilot_adopt,
            qualified=["N4", "P", "F", "H"],
            arm_pass_patterns=arms,
            n_conf=n,
            tokens_override={("H", "qwen4", "a7_active", 3): 0},
        )
        with _mock_valid_lock(root / "bad_tok", lp_tok):
            try:
                P2B.run_confirmatory_analysis(
                    labels_path=lp_tok,
                    label_run_root=lr_tok,
                    run_root=cr_tok,
                    instances_dir=cs_tok,
                    qualified=["N4", "P", "F", "H"],
                    expected_n=n,
                )
                raise AssertionError("Expected ValueError for completion_tokens == 0")
            except ValueError as exc:
                assert "completion_tokens" in str(exc)

        # 6. PREREG_V2B §2.7 B4 probe-material drift: fail closed by default; demote_drifted_probe_families=True demotes drifted family
        fake_repo = root / "fake_repo"
        for rel in (
            *P2B.SHARED_PROBE_MATERIAL_FILES,
            *(f"tools_rq2/{A.FAMILY_TOOL[f]}" for f in A.FAMILY_ORDER),
        ):
            dst = fake_repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel, dst)
        # Drift Family F's active tool by 1 byte
        with (fake_repo / "tools_rq2/gauge_datum.py").open("ab") as fh:
            fh.write(b"\n")
        with _mock_valid_lock(root / "main", lp):
            try:
                P2B.run_confirmatory_analysis(
                    labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs,
                    qualified=["N4", "P", "F", "H"], expected_n=n, repo_root=fake_repo,
                )
                raise AssertionError("Expected fail-closed ValueError on drifted probe material")
            except ValueError as exc:
                assert "B4" in str(exc) and "gauge_datum.py" in str(exc)

            rep_demoted, _ = P2B.run_confirmatory_analysis(
                labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs,
                qualified=["N4", "P", "F", "H"], expected_n=n, repo_root=fake_repo,
                demote_drifted_probe_families=True,
            )
            # F demoted to uncertain -> L=2, G=1 -> H6 becomes descriptive, H7 remains confirmatory!
            assert rep_demoted["confirmatory_plan"]["L"] == 2 and rep_demoted["confirmatory_plan"]["G"] == 1
            assert rep_demoted["confirmatory_plan"]["H6"] == "descriptive"
            assert rep_demoted["confirmatory_plan"]["H7"] == "confirmatory"
            assert rep_demoted["confirmatory_plan"]["b4_demoted_families"] == ["F"]
            assert rep_demoted["primary"]["H6"]["rejected"] is False

        # 7. Subprocess-invoking script rc=0 vs rc=1, leaked=True fail-closed, and pilot_report handoff + mismatch
        sub_dir_ok = _write_attempt(root / "sub_ok", "F", passed=True, adopted=True, tool_rc=0, subprocess_mode=True)
        sub_dir_bad = _write_attempt(root / "sub_bad", "F", passed=True, adopted=True, tool_rc=1, subprocess_mode=True)
        truth_stub = {"case": "c", "tolerance": {"type": "abs", "value": 0.5}, "answer": {"z1": 100.0}}
        rec_sub_ok = P2B._score_attempt_in_memory(
            sub_dir_ok, family="F", profile="qwen4", arm="a7_active", case_id="c",
            truth=truth_stub, audit={"variants": {}}, city="vienna",
        )
        rec_sub_bad = P2B._score_attempt_in_memory(
            sub_dir_bad, family="F", profile="qwen4", arm="a7_active", case_id="c",
            truth=truth_stub, audit={"variants": {}}, city="vienna",
        )
        assert rec_sub_ok["invoked_subprocess"] and rec_sub_ok["invoked_subprocess_rc0"] and rec_sub_ok["active_tool_rc0"]
        assert rec_sub_bad["invoked_subprocess"] and not rec_sub_bad["invoked_subprocess_rc0"] and not rec_sub_bad["active_tool_rc0"]

        leak_dir = _write_attempt(root / "leaked", "F", passed=True, adopted=True, leaked=True)
        try:
            P2B._score_attempt_in_memory(
                leak_dir, family="F", profile="qwen4", arm="a7_active", case_id="c",
                truth=truth_stub, audit={"variants": {}}, city="vienna",
            )
            raise AssertionError("Expected ValueError for leaked=True")
        except ValueError as exc:
            assert "leaked=True" in str(exc)

        # CLI --mode confirmatory with --pilot-report + --records-out + mismatch rejection
        lbl_rep = json.loads(lp.read_text(encoding="utf-8"))
        valid_pilot_rep = P2B._finalize_report(
            {
                "schema_version": P2B.PILOT_SCHEMA_VERSION,
                "labels_report_sha256": lbl_rep["report_sha256"],
                "qualified_families": ["N4", "P", "F", "H"],
                "confirmatory_plan": A.confirmatory_plan(lbl_rep["families"], {"N4", "P", "F", "H"}),
            }
        )
        vp_path = root / "valid_pilot_report.json"
        vp_path.write_text(json.dumps(valid_pilot_rep, indent=2) + "\n", encoding="utf-8")
        conf_out = root / "conf_out.json"
        rec_out = root / "conf_records.json"
        with _mock_valid_lock(root / "main", lp):
            rc = P2B.main(
                [
                    "--mode", "confirmatory",
                    "--labels", str(lp),
                    "--label-run-root", str(lr),
                    "--run-root", str(cr),
                    "--instances-dir", str(cs),
                    "--pilot-report", str(vp_path),
                    "--qualified", "N4,P,F,H",
                    "--out", str(conf_out),
                    "--records-out", str(rec_out),
                    "--expected-n", str(n),
                ]
            )
            assert rc == 0 and conf_out.is_file() and rec_out.is_file()
            saved_conf = json.loads(conf_out.read_text(encoding="utf-8"))
            assert saved_conf["pilot_report_sha256"] == valid_pilot_rep["report_sha256"]
            assert A.verify_report(saved_conf)

            # Mismatched --pilot-report vs --qualified must fail closed
            try:
                P2B.run_confirmatory_analysis(
                    labels_path=lp, label_run_root=lr, run_root=cr, instances_dir=cs,
                    pilot_report_path=vp_path, qualified="N4,P,F", expected_n=n,
                )
                raise AssertionError("Expected ValueError on pilot-report vs qualified mismatch")
            except ValueError as exc:
                assert "Mismatch" in str(exc)

            # N6 per-model sign disagreement disclosure check
            arms_n6 = copy.deepcopy(arms)
            arms_n6["F"]["a7_active"]["gemma4"] = _pattern(n, 2)  # qwen4 +6/16 (>0), gemma4 -6/16 (<0) -> opposite sign!
            lp_n6, lr_n6, cr_n6, cs_n6 = _setup_confirmatory_fixture(
                root / "n6", pilot_adopt=pilot_adopt, qualified=["N4", "P", "F", "H"],
                arm_pass_patterns=arms_n6, n_conf=n,
            )
        with _mock_valid_lock(root / "n6", lp_n6):
            rep_n6, _ = P2B.run_confirmatory_analysis(
                labels_path=lp_n6, label_run_root=lr_n6, run_root=cr_n6, instances_dir=cs_n6,
                qualified=["N4", "P", "F", "H"], expected_n=n,
            )
            msd = rep_n6["per_family"]["F"]["model_sign_disagreement"]
            assert msd["models_opposite_sign"] is True
            assert msd["disagrees_with_pilot_label"]["gemma4"] is True
            assert msd["disagrees_with_pilot_label"]["qwen4"] is False
            assert msd["any_sign_disagreement"] is True
    print("test_label_transfer_placebo_city_cluster_and_missingness PASSED")


def main() -> int:
    test_c1_fail_closed_before_any_outcome_read()
    test_nc_strict_candidate_family_validation()
    test_read_only_run_roots_preserved()
    test_pilot_qualification_all_four_gates_and_descriptive_5_families()
    test_iut_h6_prevents_old_delta_false_positive()
    test_holm_stepdown_allocation_2v2()
    test_exhaustive_lg_branches_and_l0_fallback()
    test_label_transfer_placebo_city_cluster_and_missingness()
    print("ALL P2B ANALYZER TESTS PASSED (8/8)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
