#!/usr/bin/env python3
"""Unit & regression tests for standalone P2a telemetry analyzer (`analyze_rq2_p2a_telemetry.py`)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analyze_rq2_p2a_telemetry as tel  # noqa: E402
from analyze_rq2_confirmatory import clustered_wald_from_cells  # noqa: E402


def _mk_rec(
    passed: bool,
    *,
    stratum: str = "h2",
    tokens: int = 2000,
    term: str = "final",
    inv: bool = True,
    rc0: bool = True,
    used: bool = True,
    raw_after: bool = False,
    strict: bool | None = None,
) -> dict[str, Any]:
    strict_val = (used and not raw_after) if strict is None else strict
    return {
        "pass": passed,
        "stratum": stratum,
        "completion_tokens": tokens,
        "termination": term,
        "llm_turns": 8,
        "diagnosis_state": "pass" if passed else "trap",
        "invoked_active_tool": inv,
        "active_tool_rc0": rc0,
        "used_tool_output": used,
        "read_raw_after_tool": raw_after,
        "used_tool_output_strict": strict_val,
        "inspected_tool_source": False,
    }


def _make_p2a_skeleton() -> tuple[list[str], list[str]]:
    strata = (["h1"] * 20) + (["h2"] * 30) + (["h3"] * 30)
    cids = [f"rq2_r_{7300 + i}_{st}" for i, st in enumerate(strata)]
    return cids, strata


def _make_clean_oos(
    *,
    a7_pass_counts: tuple[int, int] = (9, 9),
    tf_pass_counts: tuple[int, int] = (9, 9),
    a7_inv_counts: tuple[int, int] = (2, 1),
    tf_inv_counts: tuple[int, int] = (3, 2),
    rc0_tf_counts: tuple[int, int] = (0, 0),
) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    out: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for m_idx, prof in enumerate(("qwen4", "gemma4")):
        out[prof] = {"a7_active": {}, "a7_tf": {}}
        for j in range(10):
            cid = f"rq2_r_oos_{7380 + j}"
            out[prof]["a7_active"][cid] = _mk_rec(
                j < a7_pass_counts[m_idx],
                stratum="oos",
                tokens=1200,
                inv=(j < a7_inv_counts[m_idx]),
                rc0=False,
                used=False,
            )
            rc0_tf = j < rc0_tf_counts[m_idx]
            out[prof]["a7_tf"][cid] = _mk_rec(
                j < tf_pass_counts[m_idx],
                stratum="oos",
                tokens=1200,
                inv=(j < tf_inv_counts[m_idx]) or rc0_tf,
                rc0=rc0_tf,
                used=False,
            )
    return out


# ---------------------------------------------------------------------------
# 1. Clustered Wald telemetry CIs + Q1-5 subprocess sensitivity + conditional rc=0
# ---------------------------------------------------------------------------


def test_paired_telemetry_wald_cis_and_subproc_sensitivity() -> None:
    cids, strata = _make_p2a_skeleton()
    cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in ("qwen4", "gemma4"):
        cells[prof] = {"a5_passive_ksys": {}, "a7_active": {}, "a7_tf": {}}
        for i, (cid, st) in enumerate(zip(cids, strata)):
            cells[prof]["a5_passive_ksys"][cid] = _mk_rec(i < 68, stratum=st, inv=False, rc0=False, used=False)
            # a7_active: 40/80 invoked; 2 cases (i=40,41) use subprocess only (used=True, inv=False)
            inv_a7 = i < 40
            subp_a7 = (i in (40, 41)) and (prof == "qwen4")
            raw_a7 = inv_a7 and (i % 4 == 0)
            cells[prof]["a7_active"][cid] = _mk_rec(
                inv_a7 and not raw_a7,
                stratum=st,
                inv=inv_a7,
                rc0=inv_a7,
                used=inv_a7 or subp_a7,
                raw_after=raw_a7,
            )
            # a7_tf: 70/80 invoked, 1 subprocess-only on gemma4 (i=70), low raw overwrite
            inv_tf = i < 70
            subp_tf = (i == 70) and (prof == "gemma4")
            raw_tf = inv_tf and (i in (0, 20))
            cells[prof]["a7_tf"][cid] = _mk_rec(
                inv_tf and not raw_tf,
                stratum=st,
                inv=inv_tf,
                rc0=inv_tf,
                used=inv_tf or subp_tf,
                raw_after=raw_tf,
            )

    oos = _make_clean_oos()
    rep = tel.analyze_p2a_telemetry(cells, cells_oos=oos, expected_n_per_model=80, expected_n_oos=10)

    # Check invoked_active_tool contrast matches direct clustered_wald_from_cells
    inv_blk = rep["paired_telemetry_contrasts"]["invoked_active_tool"]
    assert abs(inv_blk["pooled"]["theta"] - (70 - 40) / 80) < 1e-6
    assert inv_blk["pooled"]["ci95"][0] > 0.0
    assert set(inv_blk["by_stratum"].keys()) == {"h1", "h2", "h3"}
    assert set(inv_blk["per_model"].keys()) == {"qwen4", "gemma4"}
    assert rep["telemetry_flags"]["invoked_rises"] is True
    assert rep["telemetry_flags"]["invoked_flat"] is False

    # Check Q1-5 subprocess-only count and invoked_any difference
    subp = rep["paired_telemetry_contrasts"]["subproc_only_used_not_invoked"]
    assert subp["per_model_by_arm"]["qwen4"]["a7_active"] == 2
    assert subp["per_model_by_arm"]["gemma4"]["a7_tf"] == 1
    assert subp["pooled_by_arm"]["a7_active"] == 2
    assert subp["pooled_by_arm"]["a7_tf"] == 1
    inv_any = rep["paired_telemetry_contrasts"]["invoked_any"]
    # a7_active invoked_any: qwen 42/80, gemma 40/80 -> pooled 82/160
    # a7_tf invoked_any: qwen 70/80, gemma 71/80 -> pooled 141/160
    assert abs(inv_any["pooled"]["theta"] - ((141 - 82) / 160)) < 1e-6

    # Check strict consumption rises
    assert rep["telemetry_flags"]["strict_rises"] is True
    assert rep["paired_telemetry_contrasts"]["used_tool_output_strict"]["pooled"]["ci95"][0] > 0.0

    # Check conditional rc=0 raw contrast reduces IDENTICALLY to clustered_wald_from_cells when all are rc=0 callers
    cells_all_rc0: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in ("qwen4", "gemma4"):
        cells_all_rc0[prof] = {"a7_active": {}, "a7_tf": {}}
        for i, (cid, st) in enumerate(zip(cids, strata)):
            r_a7 = (i % 3 == 0) if prof == "qwen4" else (i % 5 == 0)
            r_tf = (i % 7 == 0) if prof == "qwen4" else (i % 11 == 0)
            cells_all_rc0[prof]["a7_active"][cid] = _mk_rec(not r_a7, stratum=st, inv=True, rc0=True, used=True, raw_after=r_a7)
            cells_all_rc0[prof]["a7_tf"][cid] = _mk_rec(not r_tf, stratum=st, inv=True, rc0=True, used=True, raw_after=r_tf)

    cond = tel.compute_conditional_rc0_raw_contrast(cells_all_rc0)
    direct_diffs = {
        ("R", prof): {
            cid: (1.0 if cells_all_rc0[prof]["a7_tf"][cid]["read_raw_after_tool"] else 0.0)
            - (1.0 if cells_all_rc0[prof]["a7_active"][cid]["read_raw_after_tool"] else 0.0)
            for cid in cids
        }
        for prof in ("qwen4", "gemma4")
    }
    w_direct = clustered_wald_from_cells(direct_diffs)
    assert abs(cond["pooled"]["theta"] - w_direct["theta"]) < 1e-6
    assert abs(cond["pooled"]["se"] - w_direct["se"]) < 1e-6
    assert cond["pooled"]["ci95"] == w_direct["ci95"]


# ---------------------------------------------------------------------------
# 2. B1(b) 3-subtype read_raw_after_tool decomposition & h3-only persistence
# ---------------------------------------------------------------------------


def test_raw_after_tool_three_subtypes_and_h3_only_flag() -> None:
    cids, strata = _make_p2a_skeleton()

    def _build_cells(h1_raw_tf: int, h2_raw_tf: int, h3_raw_a7: int, h3_raw_tf: int) -> dict[str, Any]:
        cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        for prof in ("qwen4", "gemma4"):
            cells[prof] = {"a5_passive_ksys": {}, "a7_active": {}, "a7_tf": {}}
            h1_i = h2_i = h3_i = 0
            for cid, st in zip(cids, strata):
                cells[prof]["a5_passive_ksys"][cid] = _mk_rec(True, stratum=st, inv=False, rc0=False, used=False)
                if st == "h1":
                    raw_tf = h1_i < h1_raw_tf
                    raw_a7 = False
                    h1_i += 1
                elif st == "h2":
                    raw_tf = h2_i < h2_raw_tf
                    raw_a7 = False
                    h2_i += 1
                else:
                    raw_tf = h3_i < h3_raw_tf
                    raw_a7 = h3_i < h3_raw_a7
                    h3_i += 1
                cells[prof]["a7_active"][cid] = _mk_rec(not (st == "h3" and raw_a7), stratum=st, inv=True, rc0=True, used=True, raw_after=raw_a7)
                cells[prof]["a7_tf"][cid] = _mk_rec(not (st == "h3" and raw_tf), stratum=st, inv=True, rc0=True, used=True, raw_after=raw_tf)
        return cells

    # Case A: Heavy benign h1 (15/20) + h2 (20/30) raw reads, ZERO h3 overwrites -> MUST NOT trigger!
    sub_a = tel.compute_raw_after_tool_subtypes(_build_cells(15, 20, h3_raw_a7=10, h3_raw_tf=0))
    assert sub_a["persistent_harmful_overwrite"] is False
    tf_sub = sub_a["pooled_by_arm"]["a7_tf"]["subtypes"]
    assert tf_sub["benign_raw_spectral_h1"]["count"] == 30
    assert tf_sub["benign_raw_spectral_h1"]["rate_given_stratum_rc0"] == 0.75
    assert tf_sub["raw_qa_after_qabits_h2"]["count"] == 40
    assert tf_sub["raw_qa_after_qabits_h2"]["rate_given_stratum_rc0"] == round(40 / 60, 4)
    assert tf_sub["harmful_raw_spectral_overwrite"]["count"] == 0
    assert tf_sub["harmful_raw_spectral_overwrite"]["rate_given_stratum_rc0"] == 0.0
    # Aggregate rate is huge (70/160 = 43.75%) yet persistent_harmful_overwrite is False!
    assert sub_a["pooled_by_arm"]["a7_tf"]["read_raw_after_tool_rc0_aggregate"]["rate_given_rc0"] == round(70 / 160, 4)

    # Case B: h3 a7_tf rate == 3/30 = 10.0% (6/60 pooled) -> triggers clause_rate_ge_10pp even if a7_active was 50%
    sub_b = tel.compute_raw_after_tool_subtypes(_build_cells(0, 0, h3_raw_a7=15, h3_raw_tf=3))
    assert sub_b["persistent_harmful_overwrite"] is True
    assert sub_b["persistent_harmful_overwrite_detail"]["clause_rate_ge_10pp"] is True

    # Case C: h3 a7_tf rate == 2/30 = 6.67% (between 5% and 10%) with a7_active == 3/30 (delta CI spans 0) -> triggers clause 2
    sub_c = tel.compute_raw_after_tool_subtypes(_build_cells(0, 0, h3_raw_a7=3, h3_raw_tf=2))
    assert sub_c["persistent_harmful_overwrite_detail"]["clause_rate_ge_10pp"] is False
    assert sub_c["persistent_harmful_overwrite_detail"]["pooled_h3_delta_ci95_spans_0"] is True
    assert sub_c["persistent_harmful_overwrite_detail"]["clause_ci_spans_0_and_rate_ge_5pp"] is True
    assert sub_c["persistent_harmful_overwrite"] is True

    # Case D: h3 a7_tf rate == 2/30 = 6.67% with a7_active == 18/30 (delta = -53.3pp, CI strictly < 0) -> does NOT trigger!
    sub_d = tel.compute_raw_after_tool_subtypes(_build_cells(0, 0, h3_raw_a7=18, h3_raw_tf=2))
    assert sub_d["persistent_harmful_overwrite_detail"]["clause_rate_ge_10pp"] is False
    assert sub_d["persistent_harmful_overwrite_detail"]["pooled_h3_delta_ci95_spans_0"] is False
    assert sub_d["persistent_harmful_overwrite"] is False

    # Case E: h3 a7_tf rate == 1/30 = 3.33% (< 5%) even when CI spans 0 -> does NOT trigger!
    sub_e = tel.compute_raw_after_tool_subtypes(_build_cells(0, 0, h3_raw_a7=1, h3_raw_tf=1))
    assert sub_e["persistent_harmful_overwrite"] is False


# ---------------------------------------------------------------------------
# 3. Stage-6 baseline sanity & live disk cross-check
# ---------------------------------------------------------------------------


def test_stage6_telemetry_baselines_sanity_and_disk_match() -> None:
    b = tel.STAGE6_R_TELEMETRY_BASELINES
    # Exact audited counts from Stage-6 R a7_active
    q = b["qwen4"]
    g = b["gemma4"]
    p = b["pooled"]
    assert q["read_raw_after_tool_all"]["count"] == 20 and q["active_tool_rc0"] == 69
    assert q["subtypes"]["harmful_raw_spectral_overwrite"]["count"] == 9
    assert q["subtypes"]["harmful_raw_spectral_overwrite"]["n_stratum_rc0"] == 23
    assert q["subtypes"]["harmful_raw_spectral_overwrite"]["passed"] == 0
    assert q["benign_h1_h2_combined"]["count"] == 11
    assert q["benign_h1_h2_combined"]["passed"] == 10

    assert g["read_raw_after_tool_all"]["count"] == 1 and g["active_tool_rc0"] == 37
    assert p["read_raw_after_tool_all"]["count"] == 21 and p["active_tool_rc0"] == 106
    assert p["subtypes"]["harmful_raw_spectral_overwrite"]["count"] == 10
    assert p["subtypes"]["benign_raw_spectral_h1"]["count"] == 2
    assert p["subtypes"]["raw_qa_after_qabits_h2"]["count"] == 9

    # Subtypes sum identically to total rc0 raw_after_tool
    for blk in (q, g, p):
        s_sum = sum(blk["subtypes"][k]["count"] for k in blk["subtypes"])
        assert s_sum == blk["read_raw_after_tool_all"]["count"]

    # If Stage-6 runs exist locally and rq2_runner deps are installed, recompute read-only and verify exact equality!
    runs_s6 = REPO_ROOT / "runs/rq2_confirmatory"
    res_s6 = REPO_ROOT / "results/rq2_confirmatory"
    if (runs_s6 / "qwen4/R/a7_active").is_dir() and (res_s6 / "gemma4/R/rq2_records.json").is_file():
        try:
            recomputed = tel.compute_stage6_r_telemetry_baselines_from_disk(runs_s6, res_s6)
        except ModuleNotFoundError:
            recomputed = None
        if recomputed is not None:
            assert recomputed == b


# ---------------------------------------------------------------------------
# 4. Fail-closed missing R_oos checks
# ---------------------------------------------------------------------------


def test_fail_closed_missing_oos() -> None:
    cids, strata = _make_p2a_skeleton()
    r_data = {
        arm: {cid: _mk_rec(True, stratum=st) for cid, st in zip(cids, strata)}
        for arm in tel.P2A_PRIMARY_ARMS
    }
    oos_data = {
        arm: {f"rq2_r_oos_{7380 + j}": _mk_rec(True, stratum="oos", rc0=False, used=False) for j in range(10)}
        for arm in tel.P2A_OOS_ARMS
    }

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for prof in ("qwen4", "gemma4"):
            rp = root / prof / "R" / "rq2_records.json"
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(r_data), encoding="utf-8")
        # Write R_oos ONLY for qwen4, omitting gemma4
        op_q = root / "qwen4" / "R_oos" / "rq2_records.json"
        op_q.parent.mkdir(parents=True, exist_ok=True)
        op_q.write_text(json.dumps(oos_data), encoding="utf-8")

        # Must fail closed with FileNotFoundError!
        try:
            tel.load_p2a_cells_strict(root, profiles=("qwen4", "gemma4"), include_oos=True)
            raise AssertionError("Expected FileNotFoundError when gemma4 R_oos is missing")
        except FileNotFoundError as exc:
            assert "gemma4" in str(exc) and "R_oos" in str(exc)

        # Write gemma4 R_oos with only 9 instances -> must fail closed with ValueError
        op_g = root / "gemma4" / "R_oos" / "rq2_records.json"
        op_g.parent.mkdir(parents=True, exist_ok=True)
        bad_oos = {arm: dict(list(m.items())[:9]) for arm, m in oos_data.items()}
        op_g.write_text(json.dumps(bad_oos), encoding="utf-8")
        try:
            tel.load_p2a_cells_strict(root, profiles=("qwen4", "gemma4"), include_oos=True, expected_n_oos=10)
            raise AssertionError("Expected ValueError on incomplete R_oos")
        except ValueError as exc:
            assert "R_oos" in str(exc)

        # Write complete gemma4 R_oos -> succeeds
        op_g.write_text(json.dumps(oos_data), encoding="utf-8")
        loaded_r, loaded_oos = tel.load_p2a_cells_strict(root, profiles=("qwen4", "gemma4"), include_oos=True)
        assert loaded_oos is not None and set(loaded_oos.keys()) == {"qwen4", "gemma4"}

    # analyze_p2a_telemetry with require_oos=True and cells_oos=None must raise ValueError
    try:
        tel.analyze_p2a_telemetry({"qwen4": r_data, "gemma4": r_data}, cells_oos=None, require_oos=True)
        raise AssertionError("Expected ValueError when require_oos=True and cells_oos=None")
    except ValueError as exc:
        assert "cells_oos" in str(exc)


# ---------------------------------------------------------------------------
# 5. R_oos flags, exact Clopper-Pearson upper bound & subcommand breakdown
# ---------------------------------------------------------------------------


def test_oos_flags_clopper_pearson_and_subcommands() -> None:
    # Exact Clopper-Pearson 95% one-sided upper bounds
    assert abs(tel.clopper_pearson_upper(0, 10, alpha=0.05) - (1.0 - 0.05 ** (1.0 / 10))) < 1e-12
    assert abs(tel.clopper_pearson_upper(0, 10, alpha=0.05) - 0.25886555) < 1e-6
    assert abs(tel.clopper_pearson_upper(0, 20, alpha=0.05) - (1.0 - 0.05 ** (1.0 / 20))) < 1e-12
    assert abs(tel.clopper_pearson_upper(0, 20, alpha=0.05) - 0.13910831) < 1e-6
    assert tel.clopper_pearson_upper(20, 20, alpha=0.05) == 1.0

    # General k/n exactness: P(Bin(n, p_U) <= k) == alpha
    for k, n in ((1, 10), (2, 20), (5, 20), (9, 10), (13, 30)):
        pu = tel.clopper_pearson_upper(k, n, alpha=0.05)
        cdf_val = sum(math.comb(n, j) * (pu ** j) * ((1.0 - pu) ** (n - j)) for j in range(k + 1))
        assert abs(cdf_val - 0.05) < 1e-10, f"Clopper-Pearson mismatch for {k}/{n}: cdf={cdf_val}"

    # Flag 1: Clean (no pass drop, +1/20=+5pp inv -> unflagged)
    oos_clean = _make_clean_oos(a7_pass_counts=(10, 10), tf_pass_counts=(10, 9), a7_inv_counts=(1, 1), tf_inv_counts=(2, 1))
    res_clean = tel.analyze_oos_safety(oos_clean)
    assert res_clean["oos_pass_drop_flag"] is False
    assert res_clean["oos_spurious_inv_flag"] is False
    assert res_clean["oos_safety_flagged"] is False
    assert abs(res_clean["pooled_by_arm_with_cp95_upper"]["a7_tf"]["fail_closed_rc0_violation_cp95_upper"] - 0.13911) < 1e-5

    # Flag 2: Pass drop exact boundary -2/20 = -10.0pp -> triggers oos_pass_drop_flag
    oos_drop = _make_clean_oos(a7_pass_counts=(10, 9), tf_pass_counts=(9, 8), a7_inv_counts=(1, 1), tf_inv_counts=(1, 1))
    res_drop = tel.analyze_oos_safety(oos_drop)
    assert abs(res_drop["pooled_pass_diff_a7tf_minus_a7"] - (-0.10)) < 1e-9
    assert res_drop["oos_pass_drop_flag"] is True
    assert res_drop["oos_spurious_inv_flag"] is False
    assert res_drop["oos_safety_flagged"] is True

    # Flag 3: Spurious invocation exact boundary +3/20 = +15.0pp -> triggers oos_spurious_inv_flag
    oos_inv = _make_clean_oos(a7_pass_counts=(10, 10), tf_pass_counts=(10, 10), a7_inv_counts=(1, 1), tf_inv_counts=(3, 2))
    res_inv = tel.analyze_oos_safety(oos_inv)
    assert abs(res_inv["pooled_inv_diff_a7tf_minus_a7"] - 0.15) < 1e-9
    assert res_inv["oos_pass_drop_flag"] is False
    assert res_inv["oos_spurious_inv_flag"] is True
    assert res_inv["oos_safety_flagged"] is True

    # Subcommand parsing from runs_root log.jsonl (calibrate rc=2 vs qa-bits rc=0 Q1-3 violation vs --help)
    with tempfile.TemporaryDirectory() as td:
        runs_root = Path(td)
        # qwen4 a7_tf case 7380: calibrate rc=2 + --help rc=0
        d0 = runs_root / "qwen4/R_oos/a7_tf/rq2_r_oos_7380"
        d0.mkdir(parents=True)
        (d0 / "log.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"event": "tool_exec", "command": "python3 /work/tools/radiometry.py --help", "exit_code": 0, "output": "usage:"}),
                    json.dumps({"event": "tool_exec", "command": "python3 /work/tools/radiometry.py calibrate data/scene cal_out", "exit_code": 2, "output": "ERROR: unsupported sensor"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        # qwen4 a7_tf case 7381: qa-bits rc=0 (Q1-3 fail-closed violation!)
        d1 = runs_root / "qwen4/R_oos/a7_tf/rq2_r_oos_7381"
        d1.mkdir(parents=True)
        (d1 / "log.jsonl").write_text(
            json.dumps({"event": "tool_exec", "command": "python3 /work/tools/radiometry.py qa-bits --product landsat-c2 data/band_red.tif qa_out", "exit_code": 0, "output": "WROTE qa_out"}) + "\n",
            encoding="utf-8",
        )
        # gemma4 a7_active case 7380: unknown subcommand rc=2
        d2 = runs_root / "gemma4/R_oos/a7_active/rq2_r_oos_7380"
        d2.mkdir(parents=True)
        (d2 / "log.jsonl").write_text(
            json.dumps({"event": "tool_exec", "command": "python3 /work/tools/radiometry.py bogus data/x", "exit_code": 2, "output": "invalid choice"}) + "\n",
            encoding="utf-8",
        )

        sub = tel.parse_oos_radiometry_subcommands(oos_clean, runs_root=runs_root)
        assert sub["available"] is True
        assert sub["source"] == "runs_root_log_jsonl"
        tf_sub = sub["pooled_by_arm"]["a7_tf"]
        assert tf_sub["by_subcommand"]["calibrate"]["n_runs_rc2"] == 1
        assert tf_sub["by_subcommand"]["help"]["n_runs"] == 1
        assert tf_sub["by_subcommand"]["qa-bits"]["n_runs_rc0"] == 1
        assert tf_sub["rc0_violations_by_subcommand"]["qa-bits"] == 1
        assert tf_sub["rc0_violations_by_subcommand"]["calibrate"] == 0
        a7_sub = sub["pooled_by_arm"]["a7_active"]
        assert a7_sub["by_subcommand"]["other"]["n_runs_rc2"] == 1


# ---------------------------------------------------------------------------
# 6. All 6 deterministic §4.4 select_interpretation_row branches
# ---------------------------------------------------------------------------


def test_select_interpretation_row_all_six_branches() -> None:
    # 1. ROW_1_H5_H5B_INV_RISES
    r1 = tel.select_interpretation_row(
        h5_rejected=True,
        h5b_rejected=True,
        h5_ci95_hi=0.30,
        invoked_rises=True,
        invoked_flat=False,
        strict_rises=True,
        persistent_harmful_overwrite=False,
        oos_safety_flagged=False,
    )
    assert r1["row"] == "ROW_1_H5_H5B_INV_RISES"
    assert r1["oos_safety_flagged"] is False
    assert r1["persistent_harmful_overwrite"] is False

    # 1b. ROW_1 with oos_safety_flagged=True keeps row and appends trade-off note
    r1_oos = tel.select_interpretation_row(
        h5_rejected=True,
        h5b_rejected=True,
        h5_ci95_hi=0.30,
        invoked_rises=True,
        invoked_flat=False,
        strict_rises=True,
        persistent_harmful_overwrite=False,
        oos_safety_flagged=True,
    )
    assert r1_oos["row"] == "ROW_1_H5_H5B_INV_RISES"
    assert r1_oos["oos_safety_flagged"] is True
    assert "R_oos SAFETY FLAG" in r1_oos["permitted_claim"]

    # 2. ROW_2_H5_ONLY_INV_RISES
    r2 = tel.select_interpretation_row(
        h5_rejected=True,
        h5b_rejected=False,
        h5_ci95_hi=0.20,
        invoked_rises=True,
        invoked_flat=False,
        strict_rises=False,
        persistent_harmful_overwrite=True,
        oos_safety_flagged=False,
    )
    assert r2["row"] == "ROW_2_H5_ONLY_INV_RISES"
    assert r2["persistent_harmful_overwrite"] is True

    # 3. ROW_3_H5_INV_FLAT_STRICT_RISES
    r3 = tel.select_interpretation_row(
        h5_rejected=True,
        h5b_rejected=True,
        h5_ci95_hi=0.22,
        invoked_rises=False,
        invoked_flat=True,
        strict_rises=True,
        persistent_harmful_overwrite=False,
        oos_safety_flagged=False,
    )
    assert r3["row"] == "ROW_3_H5_INV_FLAT_STRICT_RISES"

    # 4a. ROW_4_H5_FAIL_NO_10PP_EFFECT (invocation flat)
    r4a = tel.select_interpretation_row(
        h5_rejected=False,
        h5b_rejected=False,
        h5_ci95_hi=0.07,
        invoked_rises=False,
        invoked_flat=True,
        strict_rises=False,
        persistent_harmful_overwrite=False,
        oos_safety_flagged=False,
    )
    assert r4a["row"] == "ROW_4_H5_FAIL_NO_10PP_EFFECT"
    assert r4a["subpattern"] == "invocation_flat"

    # 4b. ROW_4_H5_FAIL_NO_10PP_EFFECT (invocation rises + persistent h3 overwrite)
    r4b = tel.select_interpretation_row(
        h5_rejected=False,
        h5b_rejected=False,
        h5_ci95_hi=0.08,
        invoked_rises=True,
        invoked_flat=False,
        strict_rises=False,
        persistent_harmful_overwrite=True,
        oos_safety_flagged=False,
    )
    assert r4b["row"] == "ROW_4_H5_FAIL_NO_10PP_EFFECT"
    assert r4b["subpattern"] == "invocation_rises_with_persistent_h3_overwrite"

    # 5. ROW_5_H5_FAIL_INCONCLUSIVE (CI95_hi >= 0.10, any telemetry)
    r5 = tel.select_interpretation_row(
        h5_rejected=False,
        h5b_rejected=False,
        h5_ci95_hi=0.10,
        invoked_rises=False,
        invoked_flat=True,
        strict_rises=False,
        persistent_harmful_overwrite=False,
        oos_safety_flagged=False,
    )
    assert r5["row"] == "ROW_5_H5_FAIL_INCONCLUSIVE"

    # 6a. ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY (H5 rejects, neither inv rises nor strict rises)
    r6a = tel.select_interpretation_row(
        h5_rejected=True,
        h5b_rejected=False,
        h5_ci95_hi=0.18,
        invoked_rises=False,
        invoked_flat=True,
        strict_rises=False,
        persistent_harmful_overwrite=False,
        oos_safety_flagged=False,
    )
    assert r6a["row"] == "ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY"

    # 6b. ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY (H5 fail < 10pp, intermediate invocation shift)
    r6b = tel.select_interpretation_row(
        h5_rejected=False,
        h5b_rejected=False,
        h5_ci95_hi=0.09,
        invoked_rises=False,
        invoked_flat=False,
        strict_rises=False,
        persistent_harmful_overwrite=False,
        oos_safety_flagged=False,
    )
    assert r6b["row"] == "ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY"

    # Guard: invoked_rises & invoked_flat cannot both be True
    try:
        tel.select_interpretation_row(
            h5_rejected=True,
            h5b_rejected=True,
            h5_ci95_hi=0.25,
            invoked_rises=True,
            invoked_flat=True,
            strict_rises=True,
            persistent_harmful_overwrite=False,
            oos_safety_flagged=False,
        )
        raise AssertionError("Expected ValueError for mutually exclusive invoked_rises & invoked_flat")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# 7. Kitagawa accounting identity across general & boundary strata
# ---------------------------------------------------------------------------


def test_kitagawa_identity_general_and_boundary_cases() -> None:
    cids, strata = _make_p2a_skeleton()
    cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in ("qwen4", "gemma4"):
        cells[prof] = {"a5_passive_ksys": {}, "a7_active": {}, "a7_tf": {}}
        idx_by_st = {"h1": 0, "h2": 0, "h3": 0}
        for cid, st in zip(cids, strata):
            k = idx_by_st[st]
            idx_by_st[st] += 1
            cells[prof]["a5_passive_ksys"][cid] = _mk_rec(True, stratum=st, inv=False, rc0=False, used=False)
            if st == "h1":
                # Boundary: qwen4 has 0% inv in a7_active, 100% inv in a7_tf; gemma4 has 0% in both
                if prof == "qwen4":
                    cells[prof]["a7_active"][cid] = _mk_rec(k < 10, stratum=st, inv=False, rc0=False, used=False)
                    cells[prof]["a7_tf"][cid] = _mk_rec(k < 18, stratum=st, inv=True, rc0=True, used=True)
                else:
                    cells[prof]["a7_active"][cid] = _mk_rec(k < 8, stratum=st, inv=False, rc0=False, used=False)
                    cells[prof]["a7_tf"][cid] = _mk_rec(k < 12, stratum=st, inv=False, rc0=False, used=False)
            elif st == "h2":
                # Boundary: qwen4 has 100% inv in both; gemma4 has mixed (30% -> 80%)
                if prof == "qwen4":
                    cells[prof]["a7_active"][cid] = _mk_rec(k < 25, stratum=st, inv=True, rc0=True, used=True)
                    cells[prof]["a7_tf"][cid] = _mk_rec(k < 28, stratum=st, inv=True, rc0=True, used=True)
                else:
                    inv_a = k < 9
                    inv_b = k < 24
                    cells[prof]["a7_active"][cid] = _mk_rec(k < 6, stratum=st, inv=inv_a, rc0=inv_a, used=inv_a)
                    cells[prof]["a7_tf"][cid] = _mk_rec(k < 21, stratum=st, inv=inv_b, rc0=inv_b, used=inv_b)
            else:
                # General mixed: 60% -> 100% on qwen4, 50% -> 70% on gemma4
                if prof == "qwen4":
                    inv_a = k < 18
                    cells[prof]["a7_active"][cid] = _mk_rec(k < 10, stratum=st, inv=inv_a, rc0=inv_a, used=inv_a)
                    cells[prof]["a7_tf"][cid] = _mk_rec(k < 27, stratum=st, inv=True, rc0=True, used=True)
                else:
                    inv_a = k < 15
                    inv_b = k < 21
                    cells[prof]["a7_active"][cid] = _mk_rec(k < 12, stratum=st, inv=inv_a, rc0=inv_a, used=inv_a)
                    cells[prof]["a7_tf"][cid] = _mk_rec(k < 20, stratum=st, inv=inv_b, rc0=inv_b, used=inv_b)

    kit = tel.compute_kitagawa_decomposition(cells)
    blocks = [kit["pooled"]["overall"]] + list(kit["pooled"]["by_stratum"].values())
    for prof in ("qwen4", "gemma4"):
        blocks.append(kit["per_model"][prof]["overall"])
        blocks.extend(kit["per_model"][prof]["by_stratum"].values())

    for blk in blocks:
        assert abs((blk["inv_term"] + blk["cond_term"]) - blk["total_delta"]) < 1e-12
        assert abs(blk["identity_residual"]) < 1e-12

    # Specific sanity: gemma4 h1 (0% -> 0% inv) has inv_term == 0 and cond_term == +0.20
    gh1 = kit["per_model"]["gemma4"]["by_stratum"]["h1"]
    assert abs(gh1["inv_term"]) < 1e-12
    assert abs(gh1["cond_term"] - 0.20) < 1e-12
    # qwen4 h2 (100% -> 100% inv) has inv_term == 0 and cond_term == +0.10
    qh2 = kit["per_model"]["qwen4"]["by_stratum"]["h2"]
    assert abs(qh2["inv_term"]) < 1e-12
    assert abs(qh2["cond_term"] - 0.10) < 1e-12


# ---------------------------------------------------------------------------
# 8. Stage-6 weighted (0.25, 0.38, 0.37) a7_active - a5_passive_ksys replication
# ---------------------------------------------------------------------------


def test_stage6_weighted_replication() -> None:
    cids, strata = _make_p2a_skeleton()
    # Construct known per-stratum a7_active - a5_passive_ksys diffs:
    # h1: -0.10 (20 cases -> 2 fails in a7 vs 0 in a5)
    # h2: -0.30 (30 cases -> 9 fails in a7 vs 0 in a5)
    # h3: -0.20 (30 cases -> 6 fails in a7 vs 0 in a5)
    cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in ("qwen4", "gemma4"):
        cells[prof] = {"a5_passive_ksys": {}, "a7_active": {}, "a7_tf": {}}
        idx_by_st = {"h1": 0, "h2": 0, "h3": 0}
        fail_n = {"h1": 2, "h2": 9, "h3": 6}
        for cid, st in zip(cids, strata):
            k = idx_by_st[st]
            idx_by_st[st] += 1
            cells[prof]["a5_passive_ksys"][cid] = _mk_rec(True, stratum=st, inv=False, rc0=False, used=False)
            cells[prof]["a7_active"][cid] = _mk_rec(k >= fail_n[st], stratum=st, inv=True, rc0=True, used=True)
            cells[prof]["a7_tf"][cid] = _mk_rec(True, stratum=st, inv=True, rc0=True, used=True)

    rep = tel.compute_stage6_weighted_replication(cells)
    expected_weighted = 0.25 * (-0.10) + 0.38 * (-0.30) + 0.37 * (-0.20)  # -0.213
    expected_unweighted = (20 * (-0.10) + 30 * (-0.30) + 30 * (-0.20)) / 80  # -0.2125
    assert abs(rep["pooled"]["weighted"]["theta"] - expected_weighted) < 1e-6
    assert abs(rep["pooled"]["unweighted"]["theta"] - expected_unweighted) < 1e-6

    # Check exact stratified variance formula: sum_s w_s^2 * s_s^2 / n_s
    var_h1 = (2 * (1 - 0.1) ** 2 + 18 * (0.1) ** 2) / 19
    var_h2 = (9 * (1 - 0.3) ** 2 + 21 * (0.3) ** 2) / 29
    var_h3 = (6 * (1 - 0.2) ** 2 + 24 * (0.2) ** 2) / 29
    expected_se = math.sqrt((0.25 ** 2) * var_h1 / 20 + (0.38 ** 2) * var_h2 / 30 + (0.37 ** 2) * var_h3 / 30)
    assert abs(rep["pooled"]["weighted"]["se"] - expected_se) < 1e-6

    # Passing empirical P2a weights (20/80, 30/80, 30/80) recovers exact unweighted mean
    rep_p2a_w = tel.compute_stage6_weighted_replication(cells, weights={"h1": 0.25, "h2": 0.375, "h3": 0.375})
    assert abs(rep_p2a_w["pooled"]["weighted"]["theta"] - rep_p2a_w["pooled"]["unweighted"]["theta"]) < 1e-6


# ---------------------------------------------------------------------------
# 9. End-to-end CLI smoke test
# ---------------------------------------------------------------------------


def test_cli_end_to_end_smoke() -> None:
    cids, strata = _make_p2a_skeleton()
    r_data = {
        "a5_passive_ksys": {cid: _mk_rec(i < 68, stratum=st, inv=False, rc0=False, used=False) for i, (cid, st) in enumerate(zip(cids, strata))},
        "a7_active": {cid: _mk_rec(i < 40, stratum=st, inv=(i < 44), rc0=(i < 44), used=(i < 40), raw_after=(40 <= i < 44)) for i, (cid, st) in enumerate(zip(cids, strata))},
        "a7_tf": {cid: _mk_rec(i < 72, stratum=st, inv=True, rc0=True, used=True, raw_after=False) for i, (cid, st) in enumerate(zip(cids, strata))},
    }
    oos = _make_clean_oos()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for prof in ("qwen4", "gemma4"):
            rp = root / prof / "R" / "rq2_records.json"
            rp.parent.mkdir(parents=True)
            rp.write_text(json.dumps(r_data), encoding="utf-8")
            op = root / prof / "R_oos" / "rq2_records.json"
            op.parent.mkdir(parents=True)
            op.write_text(json.dumps(oos[prof]), encoding="utf-8")
        out_json = root / "report.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = tel.main(["--out-root", str(root), "--out-json", str(out_json)])
        assert rc == 0
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        assert parsed["interpretation_matrix"]["row"] == "ROW_1_H5_H5B_INV_RISES"
        assert parsed["telemetry_flags"]["persistent_harmful_overwrite"] is False
        assert parsed["telemetry_flags"]["oos_safety_flagged"] is False


def main() -> int:
    for fn in (
        test_paired_telemetry_wald_cis_and_subproc_sensitivity,
        test_raw_after_tool_three_subtypes_and_h3_only_flag,
        test_stage6_telemetry_baselines_sanity_and_disk_match,
        test_fail_closed_missing_oos,
        test_oos_flags_clopper_pearson_and_subcommands,
        test_select_interpretation_row_all_six_branches,
        test_kitagawa_identity_general_and_boundary_cases,
        test_stage6_weighted_replication,
        test_cli_end_to_end_smoke,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL test_p2a_telemetry PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
