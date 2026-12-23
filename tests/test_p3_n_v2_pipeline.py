#!/usr/bin/env python3
"""Host-runnable unit tests for P3 Family-N v2 amendment generator (`benchmarks/gen_p3_n_v2.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import gen_p3_n_v2 as gnv2  # noqa: E402
from benchmarks.registry import assert_seed_band  # noqa: E402


class TestP3NV2Pipeline(unittest.TestCase):
    def test_convention_block_declares_turn_restrictions_without_algo_leakage(self) -> None:
        blk = gnv2.P3_N_V2_CONVENTION_BLOCK
        self.assertIn("authoritative for this dataset", blk)
        self.assertIn("type=restriction", blk)
        self.assertIn("no_*", blk)
        self.assertIn("only_*", blk)
        self.assertIn("except", blk)
        # Must not leak solver implementation details
        for forbidden in ("line-graph", "osm_graph.py", "pyproj.Geod", "edge-expanded"):
            self.assertNotIn(forbidden.lower(), blk.lower())

    def test_append_convention_is_idempotent(self) -> None:
        base = "Compute shortest road travel distance."
        once = gnv2.append_explicit_n_v2_convention(base)
        twice = gnv2.append_explicit_n_v2_convention(once)
        self.assertEqual(once, twice)
        self.assertEqual(once.count("Turn restrictions:"), 1)

    def test_seed_specs_fit_frozen_bands_and_zero_collision_with_prior_ledgers(self) -> None:
        dev_seeds = gnv2.P3_N_V2_AUTHOR_DEV_SPECS["n_seeds"]
        eval_seeds = gnv2.P3_N_V2_EVAL_SPECS["n_seeds"]
        self.assertEqual(dev_seeds, list(range(8378, 8384)))
        self.assertEqual(eval_seeds, list(range(7400, 7440)))
        self.assertEqual(len(gnv2.P3_N_V2_AUTHOR_DEV_SPECS["n_hs"]), 6)
        self.assertEqual(gnv2.P3_N_V2_EVAL_SPECS["n_hs"].count(1), 16)
        self.assertEqual(gnv2.P3_N_V2_EVAL_SPECS["n_hs"].count(2), 24)
        for s in dev_seeds:
            assert_seed_band(s, "p2_pilot")
        for s in eval_seeds:
            assert_seed_band(s, "p2b_conf")

        prior_seeds: set[int] = set()
        for lp in sorted((REPO_ROOT / "benchmarks").glob("BURNED_REGISTRY*.json")):
            if lp.name in ("BURNED_REGISTRY_P3_NV2_DEV.json", "BURNED_REGISTRY_P3_NV2.json"):
                continue
            data = json.loads(lp.read_text(encoding="utf-8"))
            for e in data.get("entries") or []:
                if e.get("seed") is not None:
                    prior_seeds.add(int(e["seed"]))
        self.assertEqual(set(dev_seeds) & prior_seeds, set())
        self.assertEqual(set(eval_seeds) & prior_seeds, set())

    def test_verify_n_prompt_preserves_struct_key(self) -> None:
        meta_before = {
            "family": "RQ2_N",
            "city": "vienna",
            "source_id": "osm_vienna_extract_v1",
            "window": [16.30, 48.18, 16.36, 48.22],
            "difficulty_h": 2,
            "depots": [1, 2],
            "targets": [3, 4],
        }
        meta_after = {
            **meta_before,
            "n_access_convention_explicit": True,
            "n_turn_restrictions_explicit": True,
        }
        sk = gnv2.verify_n_prompt_preserves_struct_key(meta_before, meta_after, "rq2_n_001_vie_h2")
        self.assertIsInstance(sk, str)
        self.assertTrue(len(sk) > 0)

    def test_eval_guard_fails_closed_without_allow_flag(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            gnv2.assert_p3_n_v2_plan_ready(False)
        self.assertIn("REFUSED", str(ctx.exception))

    def test_eval_guard_fails_closed_on_missing_tag(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            gnv2.assert_p3_n_v2_plan_ready(
                True,
                tag_name="nonexistent-p3-nv2-tag-99999",
                skip_nv2_dev_ledger_check=True,
            )
        self.assertIn("REFUSED", str(ctx.exception))

    def test_safe_overwrite_rejects_repo_and_non_nv2_dirs(self) -> None:
        with self.assertRaises(ValueError):
            gnv2._assert_safe_overwrite_target(REPO_ROOT)
        with self.assertRaises(ValueError):
            gnv2._assert_safe_overwrite_target(REPO_ROOT / "benchmarks" / "rq2_p3_eval")
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "scratch_out"
            target.mkdir()
            gnv2._assert_safe_overwrite_target(target)

    def test_init_empty_manifest_prevents_v1_frontier_autoseed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = gnv2.init_empty_p3_n_v2_manifest(Path(td) / "arts")
            self.assertTrue(mpath.is_file())
            data = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], 2)
            self.assertEqual(data["frontier"], {})
            self.assertEqual(data["tool_SelfCompile"], {})
            self.assertEqual(data["text_SelfRefine"], {})


if __name__ == "__main__":
    unittest.main()
