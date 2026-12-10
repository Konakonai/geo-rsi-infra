"""Unit tests for rq2_runner.py (5-arm policies, inspect tool, annotator, paired stats)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rq2_runner import (
    ARMS,
    RQ2_INSPECT_GEO_PY,
    _exact_mcnemar_p,
    _paired_bootstrap_ci,
    annotate_trajectory,
    make_rq2_policy,
)


def test_policies_and_tool_xml():
    for arm in ARMS:
        p = make_rq2_policy(arm)
        assert p.name == arm
        if arm in ("a4_tool", "a5_rules_tool"):
            assert "inspect_geo.py" in p.workspace_tools
        else:
            assert not p.workspace_tools
        if arm == "a3_rules_notrunc":
            assert p.obs_head >= 20000
            assert "head" in p.system_prompt.lower() and "elementtree" in p.system_prompt.lower()

    # Run RQ2_INSPECT_GEO_PY on real Vienna c01 data and ensure BOA_ADD_OFFSET = -1000 is surfaced!
    c01_data = Path(__file__).resolve().parents[1] / "benchmarks/cases/c01_park_ndvi/input/data"
    if c01_data.exists():
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "inspect_geo.py"
            tp.write_text(RQ2_INSPECT_GEO_PY, encoding="utf-8")
            proc = subprocess.run([sys.executable, str(tp), str(c01_data)], capture_output=True, text=True, check=True)
            assert "BOA_ADD_OFFSET" in proc.stdout and "-1000" in proc.stdout
            assert "BOA_QUANTIFICATION_VALUE" in proc.stdout and "10000" in proc.stdout
            print("RQ2_INSPECT_GEO_PY verified on real Vienna c01 XML (len=", len(proc.stdout), ")")


def test_mechanism_annotator():
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        # Case 1: self-truncation missed -500
        (ad / "log.jsonl").write_text(
            json.dumps(
                {
                    "event": "tool_exec",
                    "step": 1,
                    "command": "grep -i offset data/S2/MTD_MSIL2A.xml | head -40",
                    "output": "<GIPP_FILENAME>foo_B04</GIPP_FILENAME>",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        m1 = annotate_trajectory(ad, {"offset": -500.0, "quant": 10000.0})
        assert m1["attempted_meta_read"] is True
        assert m1["used_self_truncation"] is True
        assert m1["key_fact_in_obs"] is False
        assert m1["invoked_tool"] is False

        # Case 2: tool invoked, -500 surfaced, code uses it
        (ad / "log.jsonl").write_text(
            json.dumps(
                {
                    "event": "tool_exec",
                    "step": 1,
                    "command": "python3 /work/tools/inspect_geo.py data",
                    "output": "<BOA_ADD_OFFSET {'band_id': '3'}> = -500\n<BOA_QUANTIFICATION_VALUE> = 5000",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (ad / "solve.py").write_text("b4 = (raw - 500) / 5000.0\n", encoding="utf-8")
        m2 = annotate_trajectory(ad, {"offset": -500.0, "quant": 5000.0})
        assert m2["invoked_tool"] is True
        assert m2["used_self_truncation"] is False
        assert m2["key_fact_in_obs"] is True
        assert m2["quant_in_obs"] is True
        assert m2["used_fact_in_code"] is True


def test_paired_stats():
    # Exact McNemar: 20 discordant pairs (18 vs 2) -> p < 0.001
    p = _exact_mcnemar_p(18, 2)
    assert p < 0.001, f"Expected p < 0.001, got {p}"
    # Symmetric 10 vs 10 -> p = 1.0
    assert abs(_exact_mcnemar_p(10, 10) - 1.0) < 1e-9
    # Bootstrap CI on +0.25 paired diff (20 wins, 0 losses, 60 ties)
    diffs = [1] * 20 + [0] * 60
    lo, hi = _paired_bootstrap_ci(diffs)
    assert 0.14 < lo < 0.25 < hi < 0.36, f"Unexpected CI: {(lo, hi)}"
    print(f"Paired stats OK: McNemar(18,2)={p:.6f}, CI95(+25pp, n=80)={[lo, hi]}")


if __name__ == "__main__":
    test_policies_and_tool_xml()
    test_mechanism_annotator()
    test_paired_stats()
    print("ALL RQ2 RUNNER TESTS PASSED!")
