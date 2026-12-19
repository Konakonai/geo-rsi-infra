"""Tests for the Amendment-A2 adoption probe (`benchmarks/score_p2b_adoption.py`, `run_rq2_p2b.py`)."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks import score_p2b_adoption as A  # noqa: E402


def _attempt(root: Path, cmds: list[tuple[str, int]], *, scripts: dict[str, str] | None = None,
             termination: str = "final", llm_turns: int = 5) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "log.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"step": 1, "event": "llm_turn"}) + "\n")
        for i, (c, rc) in enumerate(cmds):
            f.write(json.dumps({"step": i + 1, "event": "tool_exec", "command": c, "exit_code": rc, "output": ""}) + "\n")
    for name, src in (scripts or {}).items():
        (root / name).write_text(src, encoding="utf-8")
    (root / "result.json").write_text(json.dumps({"termination": termination, "llm_turns": llm_turns}), encoding="utf-8")
    return root


def test_shell_invocation_detection() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        a = A.adoption_from_attempt(_attempt(t / "a", [("python3 /work/tools/hydro_flow.py route --dem data/dem.tif --out-dir out", 0)]), "H")
        assert a["adopted"] and a["invoked_shell"] and a["invoked_shell_rc0"] and a["valid"]
        b = A.adoption_from_attempt(_attempt(t / "b", [("python3 /work/tools/hydro_flow.py --help", 0),
                                                         ("python3 /work/tools/hydro_flow.py selftest", 0),
                                                         ("cat /work/tools/hydro_flow.py", 0)]), "H")
        assert not b["adopted"]
        c = A.adoption_from_attempt(_attempt(t / "c", [("cd /work && python /work/tools/conservative_resample.py resample "
                                                         "--src data/pop.tif --out out.tif 2>&1 | tail -5", 1)]), "P")
        assert c["adopted"] and not c["invoked_shell_rc0"]
        # wrong family tool does not count
        d = A.adoption_from_attempt(_attempt(t / "d", [("python3 /work/tools/vector_clean.py clean --in x.gpkg --out y.gpkg", 0)]), "F")
        assert not d["adopted"]
        # N4 has no subcommands: needs >= 2 argument tokens
        e = A.adoption_from_attempt(_attempt(t / "e", [("python3 /work/tools/deaccumulate.py data/tp.nc --product era5-land", 0)]), "N4")
        assert e["adopted"]
        f = A.adoption_from_attempt(_attempt(t / "f", [("python3 /work/tools/deaccumulate.py", 2)]), "N4")
        assert not f["adopted"]
        # Study-1 families use the frozen subcommands
        r = A.adoption_from_attempt(_attempt(t / "r", [("python3 /work/tools/radiometry.py calibrate data/products out", 0)]), "R")
        assert r["adopted"]
    print("test_shell_invocation_detection PASSED")


def test_subprocess_invocation_requires_execution() -> None:
    src = (
        "import subprocess\n"
        "subprocess.run(['python3', '/work/tools/gauge_datum.py', 'inundate', '--dem', 'data/dem.tif', '--out-dir', 'o'], check=True)\n"
    )
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        a = A.adoption_from_attempt(_attempt(t / "a", [("python3 solve.py", 0)], scripts={"solve.py": src}), "F")
        assert a["adopted"] and a["invoked_subprocess"] and not a["invoked_shell"]
        b = A.adoption_from_attempt(_attempt(t / "b", [("ls", 0)], scripts={"solve.py": src}), "F")
        assert not b["adopted"]
        commented = "import subprocess\n# subprocess.run(['python3','/work/tools/gauge_datum.py','inundate'])\n"
        c = A.adoption_from_attempt(_attempt(t / "c", [("python3 solve.py", 0)], scripts={"solve.py": commented}), "F")
        assert not c["adopted"]
        nosub = "import subprocess\nsubprocess.run(['python3','/work/tools/gauge_datum.py','--help'])\n"
        d = A.adoption_from_attempt(_attempt(t / "d", [("python3 solve.py", 0)], scripts={"solve.py": nosub}), "F")
        assert not d["adopted"]
    print("test_subprocess_invocation_requires_execution PASSED")


def test_validity_rules() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        assert not A.adoption_from_attempt(_attempt(t / "a", [], termination="transport_error", llm_turns=0), "H")["valid"]
        assert not A.adoption_from_attempt(_attempt(t / "b", [], termination="api_error", llm_turns=0), "H")["valid"]
        assert A.adoption_from_attempt(_attempt(t / "c", [], termination="max_steps", llm_turns=40), "H")["valid"]
        (t / "d").mkdir()
        assert not A.adoption_from_attempt(t / "d", "H")["valid"]
    print("test_validity_rules PASSED")


def test_outcome_blind_reads() -> None:
    """The extractor must not open answer.json or hidden/ (make them unreadable directories)."""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        adir = _attempt(t / "a", [("python3 /work/tools/hydro_flow.py route --dem d --out-dir o", 0)])
        (adir / "answer.json").mkdir()
        (adir / "hidden").mkdir()
        (adir / "hidden" / "truth.json").mkdir()
        orig_rt, orig_rb = Path.read_text, Path.read_bytes

        def guard(p: Path) -> None:
            if p.name in ("answer.json", "truth.json") or "hidden" in p.parts:
                raise AssertionError(f"outcome file opened: {p}")

        Path.read_text = lambda self, *a, **k: (guard(self), orig_rt(self, *a, **k))[1]  # type: ignore[method-assign]
        Path.read_bytes = lambda self: (guard(self), orig_rb(self))[1]  # type: ignore[method-assign]
        try:
            assert A.adoption_from_attempt(adir, "H")["adopted"]
        finally:
            Path.read_text, Path.read_bytes = orig_rt, orig_rb  # type: ignore[method-assign]
    print("test_outcome_blind_reads PASSED")


def _pm(q: tuple[int, int], g: tuple[int, int]) -> dict:
    return {"qwen4": {"n_adopted": q[0], "n_valid": q[1]}, "gemma4": {"n_adopted": g[0], "n_valid": g[1]}}


def test_classification_thresholds() -> None:
    c = A.classify_family
    assert c(_pm((12, 12), (12, 12)), 12)["label"] == "pred_gt_0"
    assert c(_pm((12, 12), (10, 12)), 12)["label"] == "pred_gt_0"        # pooled 22/24 = .917, min .833
    assert c(_pm((12, 12), (9, 12)), 12)["label"] == "uncertain"         # pooled .875
    assert c(_pm((12, 12), (9, 10)), 12)["label"] == "pred_gt_0"         # 21/22 = .955, min .90
    assert c(_pm((12, 12), (6, 12)), 12)["pooled_adoption"] == 0.75
    assert c(_pm((11, 12), (7, 12)), 12)["label"] == "pred_le_0"         # 18/24 = .75
    assert c(_pm((8, 12), (5, 12)), 12)["label"] == "pred_le_0"          # Study-1 R-like
    assert c(_pm((12, 12), (12, 9)), 12)["label"] == "uncertain"         # gemma valid 9 < ceil(9.6)=10
    assert c(_pm((16, 16), (13, 13)), 16)["label"] == "pred_gt_0"        # 13 >= ceil(12.8)=13
    # per-model floor: pooled >= .90 but one model < .80
    assert c({"qwen4": {"n_adopted": 40, "n_valid": 40}, "gemma4": {"n_adopted": 7, "n_valid": 9}}, 9)["label"] == "uncertain"
    print("test_classification_thresholds PASSED")


def _fake_fams(labels: dict[str, tuple[str, float]]) -> dict:
    return {f: {"label": lab, "pooled_adoption": p} for f, (lab, p) in labels.items()}


def test_selection_rule() -> None:
    fams = _fake_fams({"N4": ("pred_le_0", 0.5), "P": ("pred_le_0", 0.3), "V": ("pred_le_0", 0.5),
                       "F": ("pred_gt_0", 1.0), "H": ("pred_gt_0", 0.95)})
    s = A.select_2v2(fams)
    assert s["pred_le_0"] == ["P", "N4"] and s["pred_gt_0"] == ["F", "H"] and s["balanced_2v2"]
    s2 = A.select_2v2(fams, qualified={"N4", "V", "F"})
    assert s2["pred_le_0"] == ["N4", "V"] and s2["pred_gt_0"] == ["F"] and not s2["balanced_2v2"]
    print("test_selection_rule PASSED")


def _cal_report(labels: dict[str, str]) -> dict:
    body = {"schema_version": A.SCHEMA_VERSION, "kind": "calibration", "rule": A._rule_constants(),
            "families": {f: {"label": l} for f, l in labels.items()},
            "calibration_passed": all(labels[f] == A.EXPECTED_CALIBRATION[f] for f in A.CALIBRATION_FAMILIES)}
    return A._finalize(body)


def test_calibration_gate() -> None:
    ok = _cal_report({"R": "pred_le_0", "N": "pred_gt_0", "S": "pred_gt_0"})
    A.assert_calibration_passed(ok)
    for bad in (
        _cal_report({"R": "uncertain", "N": "pred_gt_0", "S": "pred_gt_0"}),
        _cal_report({"R": "pred_le_0", "N": "pred_gt_0", "S": "uncertain"}),
    ):
        try:
            A.assert_calibration_passed(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError("failed calibration accepted")
    tampered = copy.deepcopy(ok)
    tampered["families"]["R"]["label"] = "pred_gt_0"
    try:
        A.assert_calibration_passed(tampered)
    except SystemExit:
        pass
    else:
        raise AssertionError("tampered report accepted")
    other_rule = copy.deepcopy(ok)
    other_rule["rule"]["le0_max_pooled"] = 0.8
    other_rule = A._finalize({k: v for k, v in other_rule.items() if k != "report_sha256"})
    try:
        A.assert_calibration_passed(other_rule)
    except SystemExit:
        pass
    else:
        raise AssertionError("report with different rule constants accepted")
    print("test_calibration_gate PASSED")


def test_collect_family_layout() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cases = ["c1", "c2", "c3", "c4", "c5"]
        for prof in A.PROFILES:
            for i, cid in enumerate(cases):
                cmd = "python3 /work/tools/hydro_flow.py route --dem d --out-dir o" if (prof == "qwen4" or i < 2) else "ls"
                _attempt(root / prof / "H" / "a7_active" / cid, [(cmd, 0)])
        fr = A.collect_family(root, "H", cases)
        assert fr["per_model"]["qwen4"]["n_adopted"] == 5 and fr["per_model"]["gemma4"]["n_adopted"] == 2
        assert fr["pooled_adoption"] == 0.7 and fr["label"] == "pred_le_0"
        fr2 = A.collect_family(root, "H", cases + ["missing"])
        assert fr2["per_model"]["qwen4"]["n_valid"] == 5 and fr2["min_valid_per_model"] == 5
    print("test_collect_family_layout PASSED")


def test_p2b_policies() -> None:
    import run_rq2_p2b as R
    from rq2_runner import TOOL_FIRST_CUE
    from tools_rq2.p2b_capsules import P2B_ACTIVE_TOOLS, P2B_CAPSULES, PLACEBO_CUE

    for fam in R.P2B_FAMILIES:
        tool = P2B_ACTIVE_TOOLS[fam]
        cap = P2B_CAPSULES[fam]
        pols = {a: R.make_p2b_policy(a, fam) for a in R.P2B_ARMS}
        assert set(pols["a1_bare"].workspace_tools) == set()
        assert set(pols["a4_inspect"].workspace_tools) == {"inspect_geo.py"}
        assert set(pols["a5_passive_ksys"].workspace_tools) == {"inspect_geo.py"}
        for a in ("a7_active", "a7_tf", "a7_placebo"):
            assert set(pols[a].workspace_tools) == {"inspect_geo.py", tool}
            assert f"/work/tools/{tool}" in pols[a].system_prompt
            assert cap not in pols[a].system_prompt
        assert cap in pols["a5_passive_ksys"].system_prompt and cap not in pols["a4_inspect"].system_prompt
        assert TOOL_FIRST_CUE in pols["a7_tf"].system_prompt and TOOL_FIRST_CUE not in pols["a7_active"].system_prompt
        assert PLACEBO_CUE in pols["a7_placebo"].system_prompt and PLACEBO_CUE not in pols["a7_tf"].system_prompt
        # a7_tf and a7_placebo differ from a7_active only by the appended cue line
        base = pols["a7_active"].system_prompt
        assert pols["a7_tf"].system_prompt == base + "\n" + TOOL_FIRST_CUE + "\n"
        assert pols["a7_placebo"].system_prompt == base + "\n" + PLACEBO_CUE + "\n"
        assert A.FAMILY_TOOL[fam] == tool
    for fam in R.STUDY1_FAMILIES:
        assert R.make_policy("a7_active", fam).workspace_tools
        try:
            R.make_policy("a5_passive_ksys", fam)
        except ValueError:
            pass
        else:
            raise AssertionError("Study-1 families must be a7_active only")
    print("test_p2b_policies PASSED")


if __name__ == "__main__":
    test_shell_invocation_detection()
    test_subprocess_invocation_requires_execution()
    test_validity_rules()
    test_outcome_blind_reads()
    test_classification_thresholds()
    test_selection_rule()
    test_calibration_gate()
    test_collect_family_layout()
    test_p2b_policies()
    print("ALL P2B ADOPTION TESTS PASSED!")
