#!/usr/bin/env python3
"""Unit and regression tests for `scripts/audit_invocation_v2.py` (A2).

Covers all 9 mandatory regression cases from `audit.md` §A2 plus committed
`results/audit_invocation_v2_summary.json` clean-checkout integrity checks.
Stdlib-only imports (runs cleanly under plain host `python3 -B` with zero `runs/`).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_invocation_v2 as A  # noqa: E402


def _make_attempt(
    base: Path,
    events: list[tuple[str, int, str]],
    *,
    scripts: dict[str, str] | None = None,
    termination: str = "final",
    llm_turns: int = 3,
) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    lines = []
    for cmd, rc, out in events:
        lines.append(
            json.dumps(
                {
                    "event": "tool_exec",
                    "command": cmd,
                    "exit_code": rc,
                    "output": out,
                }
            )
        )
    (base / "log.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    (base / "result.json").write_text(
        json.dumps({"termination": termination, "llm_turns": llm_turns}) + "\n",
        encoding="utf-8",
    )
    for name, src in (scripts or {}).items():
        (base / name).write_text(src, encoding="utf-8")
    return base


class TestAuditInvocationV2Regressions(unittest.TestCase):
    """All 9 mandatory regression cases from audit.md §A2 + spec #94."""

    def test_case1_multiline_backslash_continuation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c1",
                [
                    (
                        "python3 /work/tools/gauge_datum.py inundate \\\n"
                        "  --dem /work/data/dem.tif \\\n"
                        "  --gauges /work/data/gauges.csv \\\n"
                        "  --out-dir /work/flood_out",
                        0,
                        "GAUGE_DATUM gauges=4 | below_wse=120 -> flooded_8conn=98 (excluded_disconnected=22) | "
                        "outputs: /work/flood_out/wse.tif, /work/flood_out/flood_mask.tif, /work/flood_out/gauges.csv\n",
                    ),
                    ("python3 /work/solve.py", 0, "ok\n"),
                ],
                scripts={
                    "solve.py": (
                        "import json\n"
                        "mask_path = '/work/flood_out/flood_mask.tif'\n"
                        "open('/work/answer.json', 'w').write(json.dumps({'path': mask_path}))\n"
                    )
                },
            )
            res = A.annotate_attempt_invocation_v2(adir, "F")
            self.assertTrue(res["command_matched"])
            self.assertTrue(res["tool_process_ok"])
            self.assertTrue(res["shell_step_rc0"])
            self.assertTrue(res["downstream_consumed"])
            self.assertIn("multiline_backslash_continuation", res["root_cause_tags"])

    def test_case2_heredoc_and_single_quote_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c2",
                [
                    (
                        "cat <<'EOF' > write_only.py\n"
                        "python3 /work/tools/radiometry.py calibrate /work/data /work/out\n"
                        "EOF\n",
                        0,
                        "",
                    ),
                    (
                        "echo 'python3 /work/tools/radiometry.py calibrate \\\n"
                        " /work/data /work/out'\n",
                        0,
                        "python3 /work/tools/radiometry.py calibrate \\\n /work/data /work/out\n",
                    ),
                ],
                scripts={
                    "write_only.py": "print('python3 /work/tools/radiometry.py calibrate /work/data /work/out')\n"
                },
            )
            # Also verify single-quoted backslash-newline is NOT folded
            folded, had_cont = A.fold_posix_continuations("echo 'a\\\nb'")
            self.assertEqual(folded, "echo 'a\\\nb'")
            self.assertFalse(had_cont)

            res = A.annotate_attempt_invocation_v2(adir, "R")
            self.assertFalse(res["command_matched"])
            self.assertFalse(res["tool_process_ok"])
            self.assertFalse(res["shell_step_rc0"])
            self.assertFalse(res["downstream_consumed"])

    def test_case3_compound_command_trailing_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c3",
                [
                    (
                        "python3 /work/tools/deaccumulate.py /work/data/tp.nc /work/tp_hourly.nc "
                        "--product era5-land && false",
                        1,
                        "DEACCUMULATED product=era5-land var=tp units=m | "
                        "in_steps=24 -> out_intervals=24 [2024-01-01T00:00Z .. 2024-01-02T00:00Z) -> /work/tp_hourly.nc\n",
                    ),
                ],
            )
            res = A.annotate_attempt_invocation_v2(adir, "N4")
            self.assertTrue(res["command_matched"])
            self.assertTrue(res["tool_process_ok"])
            self.assertFalse(res["shell_step_rc0"])
            self.assertIn("compound_trailing_failure", res["root_cause_tags"])

    def test_case4_help_selftest_version_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c4",
                [
                    ("python3 /work/tools/radiometry.py --help", 0, "usage: radiometry.py [-h]\n"),
                    ("python3 /work/tools/radiometry.py calibrate -h", 0, "usage: radiometry.py calibrate\n"),
                    ("python3 /work/tools/radiometry.py --selftest /work/data", 0, "SELFTEST OK\n"),
                    ("python3 /work/tools/radiometry.py --version", 0, "1.0.0\n"),
                ],
            )
            res = A.annotate_attempt_invocation_v2(adir, "R")
            self.assertFalse(res["command_matched"])
            self.assertFalse(res["tool_process_ok"])
            self.assertFalse(res["shell_step_rc0"])

    def test_case5_comment_and_readonly_source_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c5",
                [
                    ("# python3 /work/tools/radiometry.py calibrate /work/data/products /work/cal", 0, ""),
                    ("sed -n '1,80p' /work/tools/radiometry.py", 0, "import rasterio\n"),
                    ("python3 -c \"from pathlib import Path; print(len(Path('/work/tools/radiometry.py').read_text()))\"", 0, "15546\n"),
                ],
            )
            res = A.annotate_attempt_invocation_v2(adir, "R")
            self.assertFalse(res["command_matched"])
            self.assertFalse(res["tool_process_ok"])
            self.assertTrue(res["inspected_tool_source"])

    def test_case6_rq2_r_060_mel_h3_ast_var_subprocess_both_modes(self) -> None:
        calibrate_src = (
            "import os\n"
            "import subprocess\n\n"
            "def calibrate():\n"
            "    input_dir = '/work/data/products'\n"
            "    output_dir = '/work/calibrated_products'\n"
            "    cmd = ['python3', '/work/tools/radiometry.py', 'calibrate', input_dir, output_dir]\n"
            "    subprocess.run(cmd, check=True)\n\n"
            "if __name__ == '__main__':\n"
            "    calibrate()\n"
        )
        solution_src = (
            "import json, glob, rasterio\n"
            "files = glob.glob('/work/calibrated_products/*/B04.tif')\n"
            "with open('/work/answer.json', 'w') as fh:\n"
            "    json.dump({'n': len(files)}, fh)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c6",
                [
                    (
                        "python3 calibrate_products.py",
                        0,
                        "CALIBRATED B04.tif -> /work/calibrated_products/S2A/B04.tif | ok\n"
                        "Done: calibrated 2 spectral raster(s) into /work/calibrated_products (all other files copied unchanged).\n",
                    ),
                    ("python3 solution.py", 0, "done\n"),
                ],
                scripts={
                    "calibrate_products.py": calibrate_src,
                    "solution.py": solution_src,
                },
            )
            # Family-specific mode (P2a / Stage 6)
            res_fam = A.annotate_attempt_invocation_v2(adir, "R", require_subcmds=True)
            self.assertTrue(res_fam["command_matched"])
            self.assertTrue(res_fam["tool_process_ok"])
            self.assertTrue(res_fam["shell_step_rc0"])
            self.assertTrue(res_fam["downstream_consumed"])
            self.assertFalse(res_fam["read_raw_after_tool_v2"])
            self.assertTrue(res_fam["used_tool_output_strict_v2"])
            self.assertIn("ast_var_subprocess", res_fam["root_cause_tags"])

            # P3 subcommand-agnostic mode
            res_p3 = A.annotate_attempt_invocation_v2(adir, "R", require_subcmds=False)
            self.assertTrue(res_p3["command_matched"])
            self.assertTrue(res_p3["tool_process_ok"])
            self.assertTrue(res_p3["shell_step_rc0"])
            self.assertTrue(res_p3["downstream_consumed"])
            self.assertFalse(res_p3["read_raw_after_tool_v2"])
            self.assertTrue(res_p3["used_tool_output_strict_v2"])

    def test_case7_constructed_cmd_never_passed_or_dead_function(self) -> None:
        unused_cmd_src = (
            "import subprocess\n"
            "cmd = ['python3', '/work/tools/radiometry.py', 'calibrate', '/work/data', '/work/out']\n"
            "print('never executed:', cmd)\n"
        )
        dead_fn_src = (
            "import subprocess\n"
            "def never_called_helper():\n"
            "    cmd = ['python3', '/work/tools/radiometry.py', 'calibrate', '/work/data', '/work/out']\n"
            "    subprocess.run(cmd, check=True)\n"
            "print('main did not call helper')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            adir1 = _make_attempt(
                Path(td) / "c7a",
                [("python3 unused_cmd.py", 0, "never executed\n")],
                scripts={"unused_cmd.py": unused_cmd_src},
            )
            res1 = A.annotate_attempt_invocation_v2(adir1, "R")
            self.assertFalse(res1["command_matched"])
            self.assertFalse(res1["tool_process_ok"])

            adir2 = _make_attempt(
                Path(td) / "c7b",
                [("python3 dead_fn.py", 0, "main did not call helper\n")],
                scripts={"dead_fn.py": dead_fn_src},
            )
            res2 = A.annotate_attempt_invocation_v2(adir2, "R")
            self.assertFalse(res2["command_matched"])
            self.assertFalse(res2["tool_process_ok"])

    def test_case8_helper_written_via_heredoc_never_executed(self) -> None:
        helper_src = (
            "import subprocess\n"
            "subprocess.run(['python3', '/work/tools/radiometry.py', 'calibrate', '/work/data', '/work/out'], check=True)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c8",
                [
                    (f"cat <<'EOF' > helper.py\n{helper_src}EOF\n", 0, ""),
                    ("ls -la helper.py", 0, "-rw-r--r-- helper.py\n"),
                ],
                scripts={"helper.py": helper_src},
            )
            res = A.annotate_attempt_invocation_v2(adir, "R")
            self.assertFalse(res["command_matched"])
            self.assertFalse(res["tool_process_ok"])
            self.assertFalse(res["shell_step_rc0"])

    def test_case9_subprocess_fails_while_wrapper_exits_0(self) -> None:
        wrapper_src = (
            "import subprocess\n"
            "cmd = ['python3', '/work/tools/radiometry.py', 'calibrate', '/work/data', '/work/out']\n"
            "subprocess.run(cmd, check=False)\n"
            "print('wrapper done')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            adir = _make_attempt(
                Path(td) / "c9",
                [
                    (
                        "python3 wrapper.py",
                        0,
                        "ERROR: missing MTD_MSIL2A.xml in /work/data\nwrapper done\n",
                    ),
                ],
                scripts={"wrapper.py": wrapper_src},
            )
            res = A.annotate_attempt_invocation_v2(adir, "R")
            self.assertTrue(res["command_matched"])
            self.assertTrue(res["shell_step_rc0"])
            self.assertFalse(res["tool_process_ok"])
            self.assertFalse(res["downstream_consumed"])
            self.assertIn("subprocess_error_swallowed", res["root_cause_tags"])


class TestCommittedInvocationV2Summary(unittest.TestCase):
    """Verify committed `results/audit_invocation_v2_summary.json` in a clean checkout."""

    def test_committed_summary_integrity_and_headline_counts(self) -> None:
        summary_path = REPO_ROOT / "results/audit_invocation_v2_summary.json"
        self.assertTrue(summary_path.is_file(), f"Missing {summary_path}")
        ok, errs = A.verify_existing_summary(summary_path)
        self.assertTrue(ok, f"verify_existing_summary failed: {errs}")

        rep = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["total_active_trajectories_scanned"], 2260)

        # P2b pilot label block headline checks
        pilot = rep["studies"]["p2b_pilot_a7_label"]
        self.assertEqual(pilot["cells"]["gemma4/F/a7_active"]["v1_adopted"], 1)
        self.assertEqual(pilot["cells"]["gemma4/F/a7_active"]["v2_command_matched"], 12)
        self.assertEqual(pilot["cells"]["gemma4/P/a7_active"]["v1_adopted"], 7)
        self.assertEqual(pilot["cells"]["gemma4/P/a7_active"]["v2_command_matched"], 12)
        self.assertEqual(pilot["cells"]["gemma4/H/a7_active"]["v1_adopted"], 12)
        self.assertEqual(pilot["cells"]["gemma4/H/a7_active"]["v2_command_matched"], 12)
        self.assertEqual(pilot["n4_compound_trailing_failure_summary"]["pooled_shell_step_rc0"], 15)
        self.assertEqual(pilot["n4_compound_trailing_failure_summary"]["pooled_tool_process_ok"], 19)
        cf = pilot["counterfactual_section_2_6_diagnostic"]
        self.assertTrue(cf["locked_labels_retained"])
        self.assertEqual(cf["locked_branch"]["L"], 1)
        self.assertEqual(cf["locked_branch"]["G"], 1)
        self.assertEqual(cf["counterfactual_qualified_PFH_branch"]["L"], 0)
        self.assertEqual(cf["counterfactual_qualified_PFH_branch"]["G"], 3)

        # P2b confirmatory headline checks
        conf = rep["studies"]["p2b_confirmatory"]
        self.assertEqual(conf["cells"]["gemma4/F/a7_active"]["v1_adopted"], 8)
        self.assertEqual(conf["cells"]["gemma4/F/a7_active"]["v2_command_matched"], 50)
        self.assertEqual(conf["cells"]["gemma4/P/a7_active"]["v1_adopted"], 32)
        self.assertEqual(conf["cells"]["gemma4/P/a7_active"]["v2_command_matched"], 50)
        self.assertEqual(conf["cells"]["gemma4/H/a7_active"]["v1_adopted"], 50)
        self.assertEqual(conf["cells"]["gemma4/H/a7_active"]["v2_command_matched"], 50)
        pooled = conf["a7_active_pooled_PFH"]
        self.assertEqual(pooled["v2_command_matched"], 300)
        self.assertEqual(pooled["v2_tool_process_ok"], 300)
        self.assertEqual(pooled["v2_shell_step_rc0"], 299)

        # P2a rq2_r_060_mel_h3 check
        probe = rep["studies"]["p2a"]["rq2_r_060_mel_h3_probe"]
        self.assertFalse(probe["frozen_p2a_v1"]["invoked_active_tool"])
        self.assertFalse(probe["frozen_p3_ast_v1"]["invoked_active_tool"])
        self.assertTrue(probe["v2_family_specific"]["command_matched"])
        self.assertTrue(probe["v2_family_specific"]["downstream_consumed"])
        self.assertTrue(probe["v2_p3_subcommand_agnostic"]["command_matched"])
        self.assertTrue(probe["v2_p3_subcommand_agnostic"]["downstream_consumed"])

    def test_sanitizer_rejects_abs_path_and_secret(self) -> None:
        self.assertTrue(A.check_sanitized({"p": "/home/user/secret"}))
        self.assertTrue(A.check_sanitized({"tok": "AIzaSyD1234567890123456789012"}))
        self.assertEqual(A.check_sanitized({"p": "runs/rq2_p2a_confirmatory/gemma4/R"}), [])


if __name__ == "__main__":
    unittest.main()
