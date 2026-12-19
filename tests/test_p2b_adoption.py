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


def test_wall_timeout_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cases = [f"c{i}" for i in range(10)]
        for prof in A.PROFILES:
            for i, cid in enumerate(cases):
                if prof == "gemma4" and i < 2:  # 2/10 = 20% wall timeouts, no tool call
                    _attempt(root / prof / "H" / "a7_active" / cid, [("ls", 0)], termination="wall_timeout", llm_turns=9)
                elif prof == "gemma4" and i < 5:
                    _attempt(root / prof / "H" / "a7_active" / cid, [("ls", 0)])
                else:
                    _attempt(root / prof / "H" / "a7_active" / cid, [("python3 /work/tools/hydro_flow.py route --dem d --out-dir o", 0)])
        fr = A.collect_family(root, "H", cases)
        assert fr["pooled_adoption"] == 0.75 and fr["label"] == "uncertain" and "wall_timeout" in fr["reason"]
        tel = A.family_telemetry(fr)
        assert tel["per_model"]["gemma4"]["n_wall_timeout"] == 2 and tel["per_model"]["qwen4"]["n_wall_timeout"] == 0
        # one timeout in ten (10%) is not above the limit
        _attempt(root / "gemma4" / "H" / "a7_active" / "c0", [("ls", 0)])
        fr2 = A.collect_family(root, "H", cases)
        assert fr2["label"] == "pred_le_0" and fr2 == A.apply_wall_timeout_guard(fr2)
    print("test_wall_timeout_guard PASSED")


def test_clopper_pearson() -> None:
    lo, hi = A.clopper_pearson(0, 12)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / 12))) < 1e-5
    lo, hi = A.clopper_pearson(12, 12)
    assert hi == 1.0 and abs(lo - 0.025 ** (1 / 12)) < 1e-5
    for k, n in ((3, 16), (14, 16), (11, 24)):
        a, b = A.clopper_pearson(k, n)
        c, d = A.clopper_pearson(n - k, n)
        assert abs(a - (1 - d)) < 1e-5 and abs(b - (1 - c)) < 1e-5 and a < k / n < b
    assert A.clopper_pearson(0, 0) is None
    print("test_clopper_pearson PASSED")


def test_confirmatory_plan_branches() -> None:
    fams = _fake_fams({"N4": ("pred_le_0", 0.5), "P": ("pred_le_0", 0.3), "V": ("uncertain", 0.8),
                       "F": ("pred_gt_0", 1.0), "H": ("pred_gt_0", 0.95)})
    allq = {"N4", "P", "V", "F", "H"}
    p = A.confirmatory_plan(fams, allq)
    assert (p["L"], p["G"], p["H6"], p["H7"]) == (2, 2, "confirmatory_iut", "confirmatory")
    assert p["run_families"] == ["N4", "P", "F", "H"] and p["fallback_endpoint"] is None and "Holm" in p["alpha"]
    p = A.confirmatory_plan(fams, {"N4", "P", "V", "F"})            # L=2, G=1
    assert (p["H6"], p["H7"], p["run_families"], p["descriptive_only_families"]) == ("descriptive", "confirmatory", ["N4", "P", "V", "F"], ["V"])
    assert p["alpha"] == "H7 alone at one-sided 0.025"
    p = A.confirmatory_plan(fams, {"N4", "P", "V"})                 # L=2, G=0
    assert (p["H6"], p["H7"], p["run_families"]) == ("not_defined", "confirmatory", ["N4", "P", "V"])
    p = A.confirmatory_plan(fams, {"P", "V", "F", "H"})             # L=1, G=2
    assert (p["H6"], p["H7"], p["H7_families"], p["run_families"]) == ("descriptive", "confirmatory_single_family", ["P"], ["P", "V", "F", "H"])
    p = A.confirmatory_plan(fams, {"V", "F", "H"})                  # L=0
    assert (p["H6"], p["H7"], p["fallback_endpoint"]) == ("not_defined", "not_defined", "H3-P2b_then_H1-P2b_fixed_sequence")
    assert p["run_families"] == ["V", "F", "H"] and "fixed sequence" in p["alpha"]
    p = A.confirmatory_plan(fams, set())
    assert p["run_families"] == [] and not p["stage4_confirmatory_generation"] and p["alpha"] == "no confirmatory test"
    five_le = _fake_fams({f: ("pred_le_0", 0.1 * i) for i, f in enumerate(A.FAMILY_ORDER)})
    p = A.confirmatory_plan(five_le, allq)                           # extra le families fill by N4,P,V,F,H order
    assert p["h6_pred_le_0"] == ["N4", "P"] and p["run_families"] == ["N4", "P", "V", "F"] and p["H6"] == "not_defined"
    print("test_confirmatory_plan_branches PASSED")


def _probe_cell(root: Path, prof: str, fam: str, cases: list[str], man_sha: str, **over) -> Path:
    cell = root / prof / fam
    for cid in cases:
        _attempt(cell / "a7_active" / cid, [("ls", 0)])
    fs = {**A.PROBE_PROVENANCE_SHA256, A.SCORER_REL: A._sha256_file(Path(A.__file__).resolve())}
    cfg = {"mode": "p2b_rollouts_unscored", "profile": prof, "family": fam, "model": A.PINNED_MODELS[prof],
           "model_override": None, "arms": ["a7_active"], "cases": cases, "instances_manifest_file_sha256": man_sha,
           **A.PINNED_CONTRACT, "provenance": {"git_head": "x", "git_dirty": False, "file_sha256": fs}}
    for k, v in over.items():
        if k == "file_sha256":
            cfg["provenance"]["file_sha256"] = {**fs, **v}
        elif k == "git_dirty":
            cfg["provenance"]["git_dirty"] = v
        else:
            cfg[k] = v
    (cell / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return cell


def _refused(fn, *a) -> bool:
    try:
        fn(*a)
    except SystemExit:
        return True
    return False


def test_verify_probe_cell() -> None:
    cases = ["c1", "c2"]
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        _probe_cell(t / "ok", "qwen4", "H", cases, "m")
        (t / "ok" / "qwen4" / "H" / "a7_active" / "c1.transport_retry_0").mkdir()
        assert A.verify_probe_cell(t / "ok", "qwen4", "H", cases, "m")["git_dirty"] is False
        assert _refused(A.verify_probe_cell, t / "ok", "qwen4", "H", cases, "other-manifest")
        assert _refused(A.verify_probe_cell, t / "ok", "qwen4", "H", ["c1"], "m")          # case c2 not expected
        bad = {
            "override": {"model_override": "deepseek"},
            "model": {"model": "other"},
            "arms": {"arms": ["a7_active", "a5_passive_ksys"]},
            "contract": {"max_steps": 30},
            "dirty": {"git_dirty": True},
            "digest": {"file_sha256": {"tools_rq2/hydro_flow.py": "0" * 64}},
        }
        for name, over in bad.items():
            _probe_cell(t / name, "qwen4", "H", cases, "m", **over)
            assert _refused(A.verify_probe_cell, t / name, "qwen4", "H", cases, "m"), name
        _probe_cell(t / "extra", "qwen4", "H", cases, "m")
        (t / "extra" / "qwen4" / "H" / "a5_passive_ksys").mkdir()                          # another arm in the cell
        assert _refused(A.verify_probe_cell, t / "extra", "qwen4", "H", cases, "m")
        assert _refused(A.verify_probe_cell, t / "missing", "qwen4", "H", cases, "m")
    print("test_verify_probe_cell PASSED")


def test_trajectory_tree_digest() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        _probe_cell(t, "qwen4", "H", ["c1", "c2"], "m")
        _probe_cell(t, "gemma4", "H", ["c1", "c2"], "m")
        d1 = A.trajectory_tree_sha256(t, ["H"])
        assert d1 == A.trajectory_tree_sha256(t, ["H"]) and d1["n_files"] == 2 * (1 + 2 * 2)
        (t / "gemma4" / "H" / "a7_active" / "c2" / "answer.json").write_text("{}", encoding="utf-8")
        d2 = A.trajectory_tree_sha256(t, ["H"])
        assert d2["sha256"] != d1["sha256"] and d2["n_files"] == d1["n_files"] + 1
        (t / "gemma4" / "H" / "a7_active" / "c2" / "answer.json").unlink()
        assert A.trajectory_tree_sha256(t, ["H"]) == d1
        with (t / "qwen4" / "H" / "a7_active" / "c1" / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n")
        assert A.trajectory_tree_sha256(t, ["H"])["sha256"] != d1["sha256"]
    print("test_trajectory_tree_digest PASSED")


def test_label_requires_committed_calibration() -> None:
    with tempfile.TemporaryDirectory() as td:
        cal = Path(td) / "cal.json"
        cal.write_text(json.dumps(_cal_report({"R": "pred_le_0", "N": "pred_gt_0", "S": "pred_gt_0"})), encoding="utf-8")
        try:
            A.label(Path(td), Path(td), cal)
        except SystemExit as e:
            assert "committed report" in str(e)
        else:
            raise AssertionError("label accepted an uncommitted calibration report")
    print("test_label_requires_committed_calibration PASSED")


def test_check_lock() -> None:
    class _P:
        def __init__(self, out: bytes) -> None:
            self.stdout = out

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        runs = t / "runs"
        _probe_cell(runs, "qwen4", "H", ["c1"], "m")
        rep = A._finalize({"schema_version": A.SCHEMA_VERSION, "kind": "candidate_labels", "labels": {"H": "pred_gt_0"},
                           "calibration_report": {"report_sha256": A.CALIBRATION_REPORT_SHA256},
                           "trajectory_tree": A.trajectory_tree_sha256(runs, ["H"])})
        lp = t / "labels.json"
        lp.write_text(json.dumps(rep), encoding="utf-8")
        orig = (A.REPO_ROOT, A._git, A.subprocess.run)
        A.REPO_ROOT = t
        try:
            A._git = lambda args: ""                                            # no tag
            assert _refused(A.assert_labels_locked, lp, runs)
            A._git = lambda args: "tag"
            A.subprocess.run = lambda *a, **k: _P(lp.read_bytes())
            assert A.assert_labels_locked(lp, runs)["labels"] == {"H": "pred_gt_0"}
            A.subprocess.run = lambda *a, **k: _P(b"{}")                         # tagged file differs
            assert _refused(A.assert_labels_locked, lp, runs)
            A.subprocess.run = lambda *a, **k: _P(lp.read_bytes())
            (runs / "qwen4" / "H" / "a7_active" / "c1" / "extra.py").write_text("x", encoding="utf-8")
            assert _refused(A.assert_labels_locked, lp, runs)                    # label block changed
        finally:
            A.REPO_ROOT, A._git, A.subprocess.run = orig
    print("test_check_lock PASSED")


def test_pinned_constants_and_frozen_digests() -> None:
    """Tripwire: pinned models/contract equal the frozen runner; every probe file still has its frozen digest."""
    import run_rq2_confirmatory as C
    import run_rq2_p2b as R

    assert {p: C.CONFIRMATORY_PROFILES[p]["model"] for p in A.PROFILES} == A.PINNED_MODELS
    assert A.PINNED_CONTRACT == {
        "schedule_seed": C.DEFAULT_SCHEDULE_SEED, "max_steps": C.PINNED_MAX_STEPS,
        "max_attempt_seconds": C.PINNED_MAX_ATTEMPT_SECONDS, "cmd_timeout_s": C.PINNED_CMD_TIMEOUT_S,
        "http_timeout_s": C.PINNED_HTTP_TIMEOUT_S, "max_transport_retries": C.PINNED_MAX_TRANSPORT_RETRIES,
    }
    assert set(R.PROVENANCE_FILES) == set(A.PROBE_PROVENANCE_SHA256) | {A.SCORER_REL}
    for rel, sha in A.PROBE_PROVENANCE_SHA256.items():
        assert A._sha256_file(REPO_ROOT / rel) == sha, f"{rel} changed after the A2 probe-material freeze"
    print("test_pinned_constants_and_frozen_digests PASSED")


def test_run_identity_guard() -> None:
    import run_rq2_p2b as R

    with tempfile.TemporaryDirectory() as td:
        cell = Path(td)
        cfg = {k: None for k in R.RUN_IDENTITY_KEYS} | {"arms": ["a7_active"], "provenance": {"file_sha256": {"a": "1"}}}
        R.assert_same_run_identity(cell, cfg)                                   # no config yet
        (cell / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        R.assert_same_run_identity(cell, copy.deepcopy(cfg))                    # restart of the same block
        for change in ({"arms": ["a4_inspect", "a5_passive_ksys"]}, {"provenance": {"file_sha256": {"a": "2"}}}):
            try:
                R.assert_same_run_identity(cell, cfg | change)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"different block accepted: {change}")
    print("test_run_identity_guard PASSED")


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
    test_wall_timeout_guard()
    test_clopper_pearson()
    test_confirmatory_plan_branches()
    test_verify_probe_cell()
    test_trajectory_tree_digest()
    test_label_requires_committed_calibration()
    test_check_lock()
    test_pinned_constants_and_frozen_digests()
    test_run_identity_guard()
    print("ALL P2B ADOPTION TESTS PASSED!")
