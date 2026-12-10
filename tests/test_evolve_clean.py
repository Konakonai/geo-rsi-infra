"""Unit tests for clean evolve.py v2 (confound removal, SE gate, spatial fixture Gate 2)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolve import (
    HarnessGenome,
    build_meta_prompt,
    build_train_failure_digest,
    check_acceptance_se,
    lint_genome,
    smoke_test_tools,
)


def test_clean_meta_prompts_no_confounds():
    p_tools = build_meta_prompt("DIGEST", "HIST", "", mode="tools", legacy_mode=False)
    p_prompt = build_meta_prompt("DIGEST", "HIST", "", mode="prompt", legacy_mode=False)
    for txt in (p_tools, p_prompt):
        low = txt.lower()
        assert "metadata inspector" not in low
        assert "grep | head" not in low
        assert "prefer executable reusable tools" not in low
        assert "boa_add_offset" not in low
    assert "do not propose code files" in p_prompt.lower()
    assert "tools_patch" in p_tools


def test_lint_modes_and_optional_blacklist():
    g_prompt_with_tool = HarnessGenome(gen_id="g1", parent_id="g0", prompt_rules="ok", tools={"helper.py": "print(1)"})
    assert lint_genome(g_prompt_with_tool, mode="prompt")  # rejected in prompt mode
    assert not lint_genome(g_prompt_with_tool, mode="tools", with_linter=False)

    g_spoiler = HarnessGenome(gen_id="g2", parent_id="g0", prompt_rules="Subtract -1000 in Vienna.")
    # Clean main mode: NO blacklist (let metamorphic benchmark test overfitting naturally)
    assert not lint_genome(g_spoiler, mode="prompt", with_linter=False)
    # G-lint ablation: blacklist blocks spoilers
    issues = lint_genome(g_spoiler, mode="prompt", with_linter=True)
    assert issues and "vienna" in issues[0].lower()


def test_failure_digest_label_isolation():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        cdir = tdir / "c01_test"
        (cdir / "a01").mkdir(parents=True)
        (cdir / "a01" / "log.jsonl").write_text("", encoding="utf-8")
        (cdir / "a01" / "final_reply.txt").write_text("Done.", encoding="utf-8")
        (cdir / "score.json").write_text(
            json.dumps(
                {
                    "summary": {"attempts": 1, "passed": 0, "labels": {"trap_no_offset": 1}},
                    "attempts": [
                        {
                            "attempt": "a01",
                            "pass": False,
                            "label": "trap_no_offset",
                            "n_ok": 2,
                            "n": 10,
                            "values_over_tol": 8,
                            "null_mismatch": 0,
                            "worst_norm_dev": 12.5,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        g = HarnessGenome(gen_id="gen_00", parent_id=None)
        ts = {"total_passed": 0, "total_attempts": 1, "pass_rate": 0.0, "avg_turns": 5.0}
        clean_d = build_train_failure_digest(g, ["c01_test"], tdir, ts, leak_labels=False)
        leak_d = build_train_failure_digest(g, ["c01_test"], tdir, ts, leak_labels=True)
        assert "trap_no_offset" not in clean_d
        assert "worst_norm_dev=12.5" in clean_d
        assert "trap_no_offset" in leak_d


def test_se_acceptance_gate():
    def _mk(per_case_passes, att=2, turns=10.0, cost=0.04):
        pc = {f"c{i:02d}": {"passed": p, "attempts": att} for i, p in enumerate(per_case_passes)}
        tot_p = sum(per_case_passes)
        tot_a = att * len(per_case_passes)
        return {
            "total_passed": tot_p,
            "total_attempts": tot_a,
            "pass_rate": tot_p / tot_a,
            "avg_turns": turns,
            "avg_cost_rmb": cost,
            "per_case": pc,
        }

    # Noisy +1/24 gain on 12 selection cases should be REJECTED (< 1 SE)
    best = _mk([1] * 12, att=2)
    noisy = _mk([2] + [1] * 11, att=2)
    acc, reason, stats = check_acceptance_se(best, noisy, se_mult=1.0)
    print("Noisy +1/24:", acc, reason, stats)
    assert acc is False

    # Solid +6/24 gain across 6 cases (+25 pp) should be ACCEPTED (>= 1 SE)
    strong = _mk([2] * 6 + [1] * 6, att=2)
    acc2, reason2, stats2 = check_acceptance_se(best, strong, se_mult=1.0)
    print("Strong +6/24:", acc2, reason2, stats2)
    assert acc2 is True


def test_gate2_spatial_fixture():
    good_tool = {
        "check_fixture.py": (
            "import sys, os, rasterio, geopandas as gpd\n"
            "root = sys.argv[1]\n"
            "ds = rasterio.open(os.path.join(root, 'tiny_raster.tif'))\n"
            "gdf = gpd.read_file(os.path.join(root, 'tiny_polygons.geojson'))\n"
            "print('OK', ds.crs, ds.nodata, len(gdf))\n"
        )
    }
    assert smoke_test_tools(good_tool) == []

    # Silent empty output should fail
    empty_tool = {"silent.py": "import sys\nsys.exit(0)\n"}
    assert smoke_test_tools(empty_tool)

    # Crash with traceback should fail
    crash_tool = {"crash.py": "raise ValueError('boom')\n"}
    assert smoke_test_tools(crash_tool)

    # Argparse flag CLI returning rc=2 with --help support should pass
    cli_tool = {
        "flagcli.py": (
            "import argparse\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--input', required=True)\n"
            "ap.parse_args()\n"
        )
    }
    assert smoke_test_tools(cli_tool) == []


    # Neutral tool wording check & argparse active compute tool Gate 2 check
    g_active = HarnessGenome(
        gen_id="g_act",
        parent_id="gen_00",
        tools={
            "transform_grid.py": (
                "import argparse\n"
                "ap = argparse.ArgumentParser(description='Transform raster grid')\n"
                "ap.add_argument('--in', dest='inp', required=True)\n"
                "ap.add_argument('--out', dest='out', required=True)\n"
                "if __name__ == '__main__':\n"
                "    args = ap.parse_args()\n"
                "    print('OK', args.inp, args.out)\n"
            )
        },
    )
    pol = g_active.to_policy()
    assert "reusable read-only helper scripts" not in pol.system_prompt.lower()
    assert not smoke_test_tools(g_active.tools), "Argparse active compute tool should pass Gate 2 via --help"


if __name__ == "__main__":
    test_clean_meta_prompts_no_confounds()
    test_lint_modes_and_optional_blacklist()
    test_failure_digest_label_isolation()
    test_se_acceptance_gate()
    test_gate2_spatial_fixture()
    print("ALL EVOLVE V2 TESTS PASSED!")
