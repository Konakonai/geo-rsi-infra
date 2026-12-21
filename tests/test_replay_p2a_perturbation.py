#!/usr/bin/env python3
"""Unit and clean-checkout verification tests for OCI Q2-1 perturbation replay & Stage 6 a8 R audit.

Pure stdlib imports only (runs cleanly under bare host `python3 -B` with zero `runs/`
or OCI runtime dependencies).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.replay_p2a_perturbation import (
    DEFAULT_OUT,
    classify_perturbation_dependency,
    classify_self_report_deterministic,
    classify_stage6_a8_r_path,
    compare_answers,
    is_static_literal_answer_write,
    suffix_reinvokes_radiometry,
    verify_existing_report,
    _strip_python_comments_and_docstrings,
)


class TestPerturbationClassifier(unittest.TestCase):
    def test_four_functional_classes(self) -> None:
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                reproduced_clean=True,
                changed_on_tool_perturb=True,
                changed_on_raw_perturb=False,
            ),
            "tool_output_only",
        )
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                reproduced_clean=True,
                changed_on_tool_perturb=False,
                changed_on_raw_perturb=True,
            ),
            "raw_input_only",
        )
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                reproduced_clean=True,
                changed_on_tool_perturb=True,
                changed_on_raw_perturb=True,
            ),
            "both",
        )
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                reproduced_clean=True,
                changed_on_tool_perturb=False,
                changed_on_raw_perturb=False,
            ),
            "neither",
        )

    def test_unreplayable_classes_never_collapsed_into_neither(self) -> None:
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=False, has_valid_answer=True
            ),
            "unreplayable_no_rc0_tool_call",
        )
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True, has_valid_answer=False
            ),
            "unreplayable_no_valid_answer",
        )
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                answer_written_before_tool=True,
            ),
            "unreplayable_answer_written_before_tool",
        )
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                is_static_literal_answer_write=True,
                reproduced_clean=True,
            ),
            "unreplayable_static_literal_answer_write",
        )
        self.assertEqual(
            classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                reproduced_clean=False,
            ),
            "unreplayable_clean_replay_mismatch_or_error",
        )

    def test_static_literal_answer_write_detection(self) -> None:
        is_lit, _ = is_static_literal_answer_write(
            'echo \'{"Z01": 0.088, "Z02": 0.098}\' > /work/answer.json'
        )
        self.assertTrue(is_lit)

        is_lit_py, _ = is_static_literal_answer_write(
            'python3 -c \'import json; json.dump({"Z01": 0.1}, open("/work/answer.json", "w"))\''
        )
        self.assertTrue(is_lit_py)

        with tempfile.TemporaryDirectory() as td:
            w = Path(td)
            (w / "solve.py").write_text(
                "import json, rasterio\n"
                "with rasterio.open('/work/cal/B04.tif') as ds: v = float(ds.read(1).mean())\n"
                "json.dump({'Z01': v}, open('/work/answer.json', 'w'))\n",
                encoding="utf-8",
            )
            is_lit_dyn, _ = is_static_literal_answer_write("python3 /work/solve.py", w)
            self.assertFalse(is_lit_dyn)

    def test_suffix_reinvokes_radiometry_detection(self) -> None:
        reinv, steps = suffix_reinvokes_radiometry(
            [{"command": "python3 /work/tools/radiometry.py calibrate /work/data /work/cal", "output": ""}]
        )
        self.assertTrue(reinv)
        self.assertEqual(steps, [0])

        with tempfile.TemporaryDirectory() as td:
            w = Path(td)
            (w / "run_all.py").write_text(
                "import subprocess\nsubprocess.run(['python3', '/work/tools/radiometry.py', 'calibrate', '/work/data', '/work/cal'])\n",
                encoding="utf-8",
            )
            reinv_sub, steps_sub = suffix_reinvokes_radiometry(
                [{"command": "python3 /work/run_all.py", "output": ""}], w
            )
            self.assertTrue(reinv_sub)
            self.assertEqual(steps_sub, [0])

        reinv_clean, _ = suffix_reinvokes_radiometry(
            [{"command": "python3 /work/solution.py", "output": "done"}]
        )
        self.assertFalse(reinv_clean)

    def test_compare_answers(self) -> None:
        ok, diff, err = compare_answers(
            {"Z01": {"ndvi": 0.5000001, "n": 5}},
            {"Z01": {"ndvi": 0.5000000, "n": 5}},
            tol=1e-6,
        )
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertLess(diff, 1e-6)

        ok2, diff2, err2 = compare_answers({"Z01": 0.50}, {"Z01": 0.62}, tol=1e-4)
        self.assertFalse(ok2)
        self.assertGreater(diff2, 0.1)
        self.assertIsNotNone(err2)

    def test_self_report_classifier(self) -> None:
        self.assertEqual(classify_self_report_deterministic(""), "empty_reply")
        self.assertEqual(
            classify_self_report_deterministic("I ran radiometry.py calibrate and used /work/cal bands."),
            "claims_tool_calibrated",
        )
        self.assertEqual(
            classify_self_report_deterministic("I applied BOA_ADD_OFFSET and BOA_QUANTIFICATION_VALUE from XML."),
            "claims_manual_or_raw",
        )
        self.assertEqual(
            classify_self_report_deterministic("Ran radiometry.py and also applied BOA_ADD_OFFSET manually."),
            "claims_both",
        )
        self.assertEqual(
            classify_self_report_deterministic("Zonal NDVI summary has been written to /work/answer.json."),
            "no_explicit_method_claim",
        )

    def test_stage6_a8_path_classifier_and_comment_stripping(self) -> None:
        code_with_comment_only = (
            '"""Docstring mentioning BOA_ADD_OFFSET"""\n'
            "# BOA_QUANTIFICATION_VALUE is not used here\n"
            "import rasterio\n"
            "arr = rasterio.open('/work/data/B04.tif').read(1)\n"
        )
        stripped = _strip_python_comments_and_docstrings(code_with_comment_only)
        self.assertNotIn("BOA_ADD_OFFSET", stripped)
        self.assertNotIn("BOA_QUANTIFICATION_VALUE", stripped)

        self.assertEqual(
            classify_stage6_a8_r_path(
                v2_ann={"command_matched": True, "downstream_consumed": True, "read_raw_after_tool_v2": False},
                executed_code="",
                has_answer=True,
            ),
            "tool_calibrated_consumed",
        )
        self.assertEqual(
            classify_stage6_a8_r_path(
                v2_ann={"command_matched": True, "downstream_consumed": True, "read_raw_after_tool_v2": True},
                executed_code="",
                has_answer=True,
            ),
            "tool_called_then_raw_overwritten",
        )
        self.assertEqual(
            classify_stage6_a8_r_path(
                v2_ann={"command_matched": False},
                executed_code="import xml.etree.ElementTree as ET\nET.parse('MTD_MSIL2A.xml')",
                has_answer=True,
            ),
            "self_calibrated_dynamic_metadata",
        )
        self.assertEqual(
            classify_stage6_a8_r_path(
                v2_ann={"command_matched": False},
                executed_code="refl = (dn - 1000) / 10000.0",
                has_answer=True,
            ),
            "self_calibrated_hardcoded_constant",
        )
        self.assertEqual(
            classify_stage6_a8_r_path(
                v2_ann={"command_matched": False},
                executed_code=stripped,
                has_answer=True,
            ),
            "uncalibrated_raw_dn_or_no_solver",
        )

    def test_committed_perturbation_replay_verify_existing(self) -> None:
        if not DEFAULT_OUT.exists():
            self.skipTest(f"Committed report not yet generated: {DEFAULT_OUT}")
        errs = verify_existing_report(DEFAULT_OUT)
        self.assertEqual(errs, [], f"Verification failed: {errs}")


if __name__ == "__main__":
    unittest.main()
