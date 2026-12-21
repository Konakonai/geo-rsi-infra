#!/usr/bin/env python3
"""Pure-stdlib unit & clean-checkout verification tests for `scripts/audit_task_reuse_and_spatial_iou.py` (A5)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_task_reuse_and_spatial_iou as a5_iou  # noqa: E402


def _verify_canonical_report_sha256(report: dict) -> bool:
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest() == report.get("report_sha256")


class TestRectIoU(unittest.TestCase):
    def test_identical_rectangles(self) -> None:
        self.assertAlmostEqual(a5_iou.rect_iou([100, 200, 300, 300], [100, 200, 300, 300]), 1.0, places=12)

    def test_disjoint_rectangles(self) -> None:
        self.assertEqual(a5_iou.rect_iou([0, 0, 100, 100], [100, 0, 100, 100]), 0.0)
        self.assertEqual(a5_iou.rect_iou([0, 0, 100, 100], [200, 200, 50, 50]), 0.0)

    def test_partial_overlap_exact(self) -> None:
        # 100x100 shifted by 50 in x -> inter = 50*100 = 5000, union = 10000 + 10000 - 5000 = 15000 -> 1/3
        self.assertAlmostEqual(a5_iou.rect_iou([0, 0, 100, 100, 1], [50, 0, 100, 100, 2]), 1.0 / 3.0, places=12)
        # Nested rectangle: inner 50x50 inside 100x100 -> inter = 2500, union = 10000 -> 0.25
        self.assertAlmostEqual(a5_iou.rect_iou([0, 0, 100, 100], [25, 25, 50, 50]), 0.25, places=12)

    def test_ignores_trailing_elements_after_first_four(self) -> None:
        self.assertAlmostEqual(
            a5_iou.rect_iou([10, 20, 300, 300, "extra", 99], [10, 20, 300, 300, 1]),
            1.0,
            places=12,
        )

    def test_rejects_short_or_negative_rect(self) -> None:
        with self.assertRaises(ValueError):
            a5_iou.rect_iou([0, 0, 10], [0, 0, 10, 10])
        with self.assertRaises(ValueError):
            a5_iou.rect_iou([0, 0, -10, 10], [0, 0, 10, 10])


class TestPromptTemplateNormalizer(unittest.TestCase):
    def test_masks_dates_timestamps_and_cutoffs(self) -> None:
        p1 = (
            "Compute shortest driving distance (null if unreachable within `3500` m) "
            "for interval `[2024-05-02T22:15:00Z, 2024-05-03T01:45:00Z)` on 20240503."
        )
        p2 = (
            "Compute shortest driving distance (null if unreachable within `4500` m) "
            "for interval `[2024-03-30T22:15:00Z, 2024-03-31T01:45:00Z)` on 20240331."
        )
        self.assertEqual(
            a5_iou.normalize_prompt_template(p1),
            a5_iou.normalize_prompt_template(p2),
        )

    def test_preserves_distinct_structural_templates(self) -> None:
        t_all = "For all acquisitions in `data/products/`, report `n_clear_acq` and `ndvi_p50`."
        t_win = "For summer 2021 acquisitions sensed `2021-06-01` through `2021-08-31` UTC, report `n_clear_acq`."
        t_delta = "Paired 2021-to-2025 ΔNDVI between `landsat_t1/` and `sentinel2_t2/`."
        norms = {
            a5_iou.normalize_prompt_template(t_all),
            a5_iou.normalize_prompt_template(t_win),
            a5_iou.normalize_prompt_template(t_delta),
        }
        self.assertEqual(len(norms), 3)


class TestSanitizationAndDigest(unittest.TestCase):
    def test_rejects_local_paths_and_secrets(self) -> None:
        for bad in (
            {"p": "/home/lilya/Code/mine/geo-rsi-infra"},
            {"p": "/tmp/scratch.json"},
            {"p": "/var/log/test"},
            {"p": "/nix/store/abc-python3/bin/python3"},
            {"tok": "sk-abc123456"},
            {"api_key": "redacted"},
        ):
            with self.assertRaises(ValueError):
                a5_iou.assert_sanitized(bad)

    def test_finalize_and_verify_report_sha256(self) -> None:
        rep = a5_iou.finalize_report({"k": "v", "n": 42})
        self.assertTrue(a5_iou.verify_report_sha256(rep))
        self.assertTrue(_verify_canonical_report_sha256(rep))
        tampered = {**rep, "n": 43}
        self.assertFalse(a5_iou.verify_report_sha256(tampered))


class TestCommittedAuditReport(unittest.TestCase):
    def test_verify_existing_committed_report(self) -> None:
        report_path = REPO_ROOT / "results/audit_task_reuse_spatial_iou.json"
        p2a_root = REPO_ROOT / "results/rq2_p2a"
        rep = a5_iou.verify_existing_report(report_path, p2a_root)

        self.assertTrue(_verify_canonical_report_sha256(rep))
        self.assertIn("exploratory", rep["methodological_note"].lower())

        p1 = rep["part1_task_dedup_base_map_reuse_and_coverage"]
        self.assertEqual(p1["total_instances_across_5_suites"], 720)
        self.assertEqual(p1["held_out_fifth_city_tasks"], 0)
        self.assertEqual(p1["headline_checks"]["stage6_N_unique_roads_osm_sha256"], 8)
        self.assertEqual(p1["headline_checks"]["stage6_R_unique_raw_prompts"], 3)
        self.assertEqual(p1["headline_checks"]["stage6_R_unique_normalized_prompt_templates"], 3)
        self.assertEqual(p1["headline_checks"]["stage6_R_unique_input_bundles"], 100)
        self.assertEqual(p1["headline_checks"]["stage6_R_unique_truth_answers"], 100)

        # Verify RESEARCH_REVIEW.md#spatial strict-ITT table exact reproduction
        sens = rep["part2_exploratory_spatial_subgroup_sensitivity"]
        self.assertEqual(sens["status"], "exploratory_post_hoc_unadjusted")
        self.assertFalse(sens["preregistered"])
        self.assertFalse(sens["multiplicity_adjusted"])
        self.assertTrue(sens["research_review_spatial_table_verified"])

        s_itt = sens["conventions"]["strict_itt_in_budget"]
        self.assertEqual(s_itt["all_80"]["n_cases"], 80)
        self.assertEqual(s_itt["all_80"]["contrasts"]["H5_a7tf_minus_a7"]["theta_pp"], 23.75)
        self.assertEqual(s_itt["all_80"]["contrasts"]["H5_a7tf_minus_a7"]["ci95_pp_z196"], [13.29, 34.21])
        self.assertEqual(s_itt["all_80"]["contrasts"]["a7_minus_a5"]["theta_pp"], -26.88)
        self.assertEqual(s_itt["all_80"]["contrasts"]["a7_minus_a5"]["ci95_pp_z196"], [-37.33, -16.42])

        self.assertEqual(s_itt["iou_le_0_50"]["n_cases"], 45)
        self.assertEqual(s_itt["iou_le_0_50"]["contrasts"]["H5_a7tf_minus_a7"]["theta_pp"], 24.44)
        self.assertEqual(s_itt["iou_le_0_50"]["contrasts"]["H5_a7tf_minus_a7"]["ci95_pp_z196"], [8.99, 39.90])
        self.assertEqual(s_itt["iou_le_0_50"]["contrasts"]["a7_minus_a5"]["theta_pp"], -25.56)
        self.assertEqual(s_itt["iou_le_0_50"]["contrasts"]["a7_minus_a5"]["ci95_pp_z196"], [-39.00, -12.11])

        self.assertEqual(s_itt["iou_le_0_25"]["n_cases"], 18)
        self.assertEqual(s_itt["iou_le_0_25"]["contrasts"]["H5_a7tf_minus_a7"]["theta_pp"], 5.56)
        self.assertEqual(s_itt["iou_le_0_25"]["contrasts"]["H5_a7tf_minus_a7"]["ci95_pp_z196"], [-16.70, 27.81])
        self.assertEqual(s_itt["iou_le_0_25"]["contrasts"]["a7_minus_a5"]["theta_pp"], -16.67)
        self.assertEqual(s_itt["iou_le_0_25"]["contrasts"]["a7_minus_a5"]["ci95_pp_z196"], [-37.63, 4.30])

        # Verify all 6 slices present under both conventions
        for conv in ("strict_itt_in_budget", "archived_answer_only"):
            self.assertEqual(
                set(sens["conventions"][conv].keys()),
                {"all_80", "iou_le_0_50", "iou_gt_0_50", "iou_le_0_25", "iou_gt_0_25", "iou_eq_0"},
            )

    def test_cli_verify_existing_exits_zero(self) -> None:
        rc = a5_iou.main(["--verify-existing"])
        self.assertEqual(rc, 0)

    def test_cli_verify_existing_rejects_tampered_copy(self) -> None:
        report_path = REPO_ROOT / "results/audit_task_reuse_spatial_iou.json"
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        rep["part1_task_dedup_base_map_reuse_and_coverage"]["held_out_fifth_city_tasks"] = 1
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "tampered.json"
            bad_path.write_text(json.dumps(rep), encoding="utf-8")
            with self.assertRaises(AssertionError):
                a5_iou.verify_existing_report(bad_path, REPO_ROOT / "results/rq2_p2a")


if __name__ == "__main__":
    unittest.main()
