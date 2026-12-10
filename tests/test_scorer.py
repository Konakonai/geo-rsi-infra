"""Unit & historical regression tests for the five-state calibrated scorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.score import (
    audit_case_quality,
    classify_failure,
    flatten,
    score_answer,
    score_run_dir,
)


def _toy_truth_audit():
    truth = {
        "answer": {f"k{i}": round(0.50 + 0.01 * i, 3) for i in range(20)},
        "tolerance": {"type": "abs", "value": 0.01},
    }
    # Trap A shifts every key down by 0.15 (15x tol)
    trap_a = {k: round(v - 0.15, 3) for k, v in truth["answer"].items()}
    # Trap B shifts every key up by 0.20 (20x tol)
    trap_b = {k: round(v + 0.20, 3) for k, v in truth["answer"].items()}
    # Valid variant within 0.002 (0.2x tol)
    valid_v = {k: round(v + 0.002, 3) for k, v in truth["answer"].items()}
    audit = {
        "variants": {
            "valid_alt": {"values": valid_v},
            "trap_a": {"values": trap_a},
            "trap_b": {"values": trap_b},
        }
    }
    return truth, audit


def test_five_states():
    truth, audit = _toy_truth_audit()

    # 1. Exact pass
    ans_pass = dict(truth["answer"])
    v = score_answer(truth, ans_pass)
    d = classify_failure(flatten(ans_pass), v, truth, audit)
    assert v["pass"] is True and d["diagnosis_state"] == "pass" and d["label"] == "pass"

    # Extra bogus key fails pass and becomes near_miss (not pass!)
    ans_extra = {**truth["answer"], "bogus": 999.0}
    v_ex = score_answer(truth, ans_extra)
    assert v_ex["pass"] is False and v_ex["extra_keys"] == 1
    d_ex = classify_failure(flatten(ans_extra), v_ex, truth, audit)
    assert d_ex["diagnosis_state"] == "near_miss"

    # 2. Clean trap hit
    ans_ta = {k: round(v - 0.153, 3) for k, v in truth["answer"].items()}
    v_ta = score_answer(truth, ans_ta)
    d_ta = classify_failure(flatten(ans_ta), v_ta, truth, audit)
    assert d_ta["diagnosis_state"] == "trap" and d_ta["label"] == "trap_a"

    # 3. Near miss (19/20 within tol, 1 key off by 0.025)
    ans_nm = dict(truth["answer"])
    ans_nm["k0"] = round(ans_nm["k0"] + 0.025, 3)
    v_nm = score_answer(truth, ans_nm)
    d_nm = classify_failure(flatten(ans_nm), v_nm, truth, audit)
    assert v_nm["pass"] is False and d_nm["diagnosis_state"] == "near_miss" and d_nm["label"] == "near_miss"

    # 4. Unmatched (totally unrelated bug: every key = -5.0)
    ans_un = {k: -5.0 for k in truth["answer"]}
    v_un = score_answer(truth, ans_un)
    d_un = classify_failure(flatten(ans_un), v_un, truth, audit)
    assert d_un["diagnosis_state"] == "unmatched" and d_un["label"] == "unmatched"

    # 5. Ambiguous (two traps within 0.3x tol of each other)
    audit_amb = {
        "variants": {
            "trap_x": {"values": {k: round(v - 0.15, 3) for k, v in truth["answer"].items()}},
            "trap_y": {"values": {k: round(v - 0.153, 3) for k, v in truth["answer"].items()}},
        }
    }
    ans_amb = {k: round(v - 0.151, 3) for k, v in truth["answer"].items()}
    v_amb = score_answer(truth, ans_amb)
    d_amb = classify_failure(flatten(ans_amb), v_amb, truth, audit_amb)
    assert d_amb["diagnosis_state"] == "ambiguous" and d_amb["label"] == "ambiguous"
    assert set(d_amb["ambiguous_candidates"]) == {"trap_x", "trap_y"}

    # Quality gate check: clean audit passes, colliding audit fails
    q_ok = audit_case_quality(truth, audit)
    assert q_ok["ok"] is True and q_ok["n_active_traps"] == 2
    q_bad = audit_case_quality(truth, audit_amb)
    assert q_bad["ok"] is False and len(q_bad["colliding_pairs"]) == 1


def test_historical_evo_v1_regression():
    repo = Path(__file__).resolve().parents[1]
    evo = repo / "evolution" / "evo_v1"
    cases = repo / "benchmarks" / "cases"
    if not evo.exists() or not cases.exists():
        print("Skipping historical evo_v1 check (directories not present).")
        return

    # Verify old "reference" failure labels in gen_00/c05 and gen_01/c03 are now properly classified
    r_c05 = score_run_dir(evo / "gen_00/heldout/c05_pop_equity", cases / "c05_pop_equity", write_score=False)
    print("gen_00/c05:", r_c05["summary"])
    assert r_c05["summary"]["passed"] == 2
    assert "reference" not in r_c05["summary"]["labels"]

    r_c03 = score_run_dir(evo / "gen_01/train/c03_flood_dem", cases / "c03_flood_dem", write_score=False)
    print("gen_01/c03:", r_c03["summary"])
    assert r_c03["summary"]["passed"] == 2
    assert "reference" not in r_c03["summary"]["labels"]

    r_c01 = score_run_dir(evo / "gen_00/train/c01_park_ndvi", cases / "c01_park_ndvi", write_score=False)
    print("gen_00/c01:", r_c01["summary"])
    assert r_c01["summary"]["passed"] == 1
    assert r_c01["summary"]["labels"].get("trap_no_offset") == 2

    # Audit all 5 existing cases
    for cdir in sorted(cases.glob("c0*")):
        tr = json.loads((cdir / "hidden/truth.json").read_text(encoding="utf-8"))
        au = json.loads((cdir / "hidden/audit.json").read_text(encoding="utf-8"))
        rep = audit_case_quality(tr, au)
        print(
            f"AUDIT {cdir.name:18s}: ok={rep['ok']} active={rep['n_active_traps']} "
            f"weak={rep['weak_traps']} colliding={rep['colliding_pairs']} min_sep={rep['min_pairwise_sep']}"
        )


if __name__ == "__main__":
    test_five_states()
    test_historical_evo_v1_regression()
    print("ALL SCORER TESTS PASSED!")
