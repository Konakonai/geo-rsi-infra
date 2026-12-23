#!/usr/bin/env python3
"""Unit and clean-checkout verification tests for P2a 40-caller manual telemetry audit (A4).

Pure stdlib imports only (runs cleanly under bare host `python3 -B` with zero `runs/`
or `.work/` dependencies).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sample_p2a_manual_audit import (
    DEFAULT_SEED,
    allocate_stratum_quotas,
    sample_blinded_audit,
    scrub_tool_output,
    verify_blinded_packet,
)
from scripts.score_p2a_manual_audit import (
    DEFAULT_OUT,
    DEFAULT_RATER_PROVENANCE,
    SCHEMA_VERSION,
    _find_misleading_human_keys,
    compute_binary_agreement_metrics,
    score_manual_audit,
    verify_existing_report,
)


def _make_synthetic_eligible_pool(tmp_root: Path) -> list[dict]:
    """Build a synthetic 223-caller pool matching the exact real `(model, arm, stratum)` counts."""
    counts = {
        ("qwen4", "a7_active"): {"h1": 5, "h2": 29, "h3": 22},
        ("qwen4", "a7_tf"): {"h1": 18, "h2": 30, "h3": 29},
        ("gemma4", "a7_active"): {"h1": 8, "h2": 4, "h3": 16},
        ("gemma4", "a7_tf"): {"h1": 13, "h2": 20, "h3": 29},
    }
    eligible: list[dict] = []
    idx = 0
    for (model, arm), strata_map in counts.items():
        for stratum, cnt in strata_map.items():
            for j in range(cnt):
                idx += 1
                case_id = f"rq2_r_{idx:03d}_vie_{stratum}"
                att_dir = tmp_root / model / arm / case_id
                att_dir.mkdir(parents=True, exist_ok=True)
                (att_dir / "log.jsonl").write_text(
                    json.dumps(
                        {
                            "step": 1,
                            "event": "tool_exec",
                            "command": "python3 /work/tools/radiometry.py calibrate /work/data /work/cal",
                            "exit_code": 0,
                            "output": (
                                "Done: calibrated 2 spectral raster(s) into /work/cal\n"
                                "[Step 1/40 | remaining=39 | ctx=894 tok | cost=¥0.0006 | exit=0 | cmd=1.0s | total=2s]"
                            ),
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (att_dir / "solve.py").write_text(
                    "import rasterio\nprint('ok')\n", encoding="utf-8"
                )
                (att_dir / "final_reply.txt").write_text(
                    "Calibrated bands using radiometry.py and computed zonal NDVI.",
                    encoding="utf-8",
                )
                (att_dir / "answer.json").write_text(
                    json.dumps({"Z01": 0.42}), encoding="utf-8"
                )
                eligible.append(
                    {
                        "model": model,
                        "arm": arm,
                        "case": case_id,
                        "stratum": stratum,
                        "city": "vienna",
                        "termination": "final",
                        "pass_archived": (j % 2 == 0),
                        "pass_strict_itt": (j % 2 == 0),
                        "has_answer": True,
                        "attempt_dir": att_dir,
                        "v1_telemetry": {
                            "invoked_active_tool": True,
                            "active_tool_rc0": True,
                            "used_tool_output": True,
                            "read_raw_after_tool": (j % 5 == 0),
                            "used_tool_output_strict": not (j % 5 == 0),
                            "inspected_tool_source": False,
                        },
                        "v2_telemetry": {
                            "command_matched": True,
                            "tool_process_ok": True,
                            "shell_step_rc0": True,
                            "downstream_consumed": True,
                            "read_raw_after_tool_v2": (j % 5 == 0),
                            "used_tool_output_strict_v2": not (j % 5 == 0),
                            "invoked_via_shell": True,
                            "invoked_via_subprocess": False,
                            "matched_subcmds": ["calibrate"],
                            "root_cause_tags": [],
                        },
                    }
                )
    return eligible


class TestP2aManualAuditSampler(unittest.TestCase):
    def test_allocate_stratum_quotas_largest_remainder_min1(self) -> None:
        self.assertEqual(
            allocate_stratum_quotas({"h1": 5, "h2": 29, "h3": 22}, 10),
            {"h1": 1, "h2": 5, "h3": 4},
        )
        self.assertEqual(
            allocate_stratum_quotas({"h1": 18, "h2": 30, "h3": 29}, 10),
            {"h1": 2, "h2": 4, "h3": 4},
        )
        self.assertEqual(
            allocate_stratum_quotas({"h1": 8, "h2": 4, "h3": 16}, 10),
            {"h1": 3, "h2": 1, "h3": 6},
        )
        self.assertEqual(
            allocate_stratum_quotas({"h1": 13, "h2": 20, "h3": 29}, 10),
            {"h1": 2, "h2": 3, "h3": 5},
        )

    def test_scrub_tool_output_strips_step_footers(self) -> None:
        raw = (
            "CALIBRATED B04.tif -> /work/cal/B04.tif\n"
            "[Step 3/40 | remaining=37 | ctx=2534 tok | cost=¥0.0033 | exit=0 | cmd=0.7s | total=30s]"
        )
        cleaned = scrub_tool_output(raw)
        self.assertEqual(cleaned, "CALIBRATED B04.tif -> /work/cal/B04.tif")
        self.assertNotIn("cost=", cleaned)
        self.assertNotIn("[Step ", cleaned)

    def test_sampler_determinism_balance_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool = _make_synthetic_eligible_pool(Path(td))
            self.assertEqual(len(pool), 223)

            pkt1, key1 = sample_blinded_audit(pool, seed=DEFAULT_SEED, per_cell=10)
            pkt2, key2 = sample_blinded_audit(pool, seed=DEFAULT_SEED, per_cell=10)

            self.assertEqual(pkt1, pkt2)
            self.assertEqual(key1["blinded_packet_sha256"], key2["blinded_packet_sha256"])
            self.assertEqual(key1["items"], key2["items"])

            self.assertEqual(len(pkt1["items"]), 40)
            self.assertEqual(key1["sampled_model_counts"], {"gemma4": 20, "qwen4": 20})
            self.assertEqual(key1["sampled_arm_counts"], {"a7_active": 20, "a7_tf": 20})
            self.assertEqual(verify_blinded_packet(pkt1), [])

            # Inject leakage and confirm verifier catches every leak class
            leaked_key = json.loads(json.dumps(pkt1))
            leaked_key["items"][0]["arm"] = "a7_tf"
            self.assertTrue(len(verify_blinded_packet(leaked_key)) >= 1)

            leaked_cue = json.loads(json.dumps(pkt1))
            leaked_cue["items"][0]["final_reply_txt"] = "Followed domain-specific CLI tool cue."
            self.assertTrue(len(verify_blinded_packet(leaked_cue)) >= 1)

            leaked_model = json.loads(json.dumps(pkt1))
            leaked_model["items"][0]["tool_events"][0]["output"] += " running on qwen4"
            self.assertTrue(len(verify_blinded_packet(leaked_model)) >= 1)


class TestP2aManualAuditScorer(unittest.TestCase):
    def test_binary_agreement_perfect_chance_and_degenerate_all_true(self) -> None:
        # Perfect agreement -> kappa = 1.0, P = R = F1 = 1.0
        perf = compute_binary_agreement_metrics(
            [True, True, False, False], [True, True, False, False]
        )
        self.assertEqual(perf["cohen_kappa"], 1.0)
        self.assertEqual(perf["precision"], 1.0)
        self.assertEqual(perf["recall"], 1.0)
        self.assertEqual(perf["f1"], 1.0)
        self.assertFalse(perf["kappa_degenerate_marginal"])

        # Chance agreement -> kappa = 0.0
        chance = compute_binary_agreement_metrics(
            [True, True, False, False], [True, False, True, False]
        )
        self.assertEqual(chance["cohen_kappa"], 0.0)
        self.assertEqual(chance["exact_agreement"], 0.5)

        # Edge case: all-True for both raters -> zero-denominator (1 - p_e == 0), kappa = 1.0
        all_true = compute_binary_agreement_metrics([True] * 10, [True] * 10)
        self.assertEqual(all_true["cohen_kappa"], 1.0)
        self.assertTrue(all_true["kappa_degenerate_marginal"])
        self.assertEqual(all_true["precision"], 1.0)
        self.assertEqual(all_true["recall"], 1.0)

        # Edge case: human all-True, heuristic misses 2 -> p_o == p_e == 0.8 -> kappa = 0.0
        deg_miss = compute_binary_agreement_metrics([True] * 10, [True] * 8 + [False] * 2)
        self.assertEqual(deg_miss["cohen_kappa"], 0.0)
        self.assertFalse(deg_miss["kappa_degenerate_marginal"])
        self.assertEqual(deg_miss["recall"], 0.8)

        # General asymmetric confusion matrix: TP=6, FP=2, TN=10, FN=2 (N=20)
        # p_o = 16/20 = 0.8; p_e = (8*8 + 12*12)/400 = 208/400 = 0.52
        # kappa = (0.8 - 0.52)/(1 - 0.52) = 0.28/0.48 = 0.5833
        asym = compute_binary_agreement_metrics(
            [True] * 8 + [False] * 12,
            [True] * 6 + [False] * 2 + [True] * 2 + [False] * 10,
        )
        self.assertEqual((asym["tp"], asym["fp"], asym["tn"], asym["fn"]), (6, 2, 10, 2))
        self.assertEqual(asym["precision"], 0.75)
        self.assertEqual(asym["recall"], 0.75)
        self.assertEqual(asym["cohen_kappa"], 0.5833)

    def test_score_manual_audit_end_to_end_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool = _make_synthetic_eligible_pool(Path(td))
            _pkt, keyfile = sample_blinded_audit(pool, seed=DEFAULT_SEED, per_cell=10)
            ratings = []
            for idx, (bid, k) in enumerate(sorted(keyfile["items"].items())):
                # Introduce 1 deliberate FP on read_raw_after_tool for BLIND_01
                v1 = k["v1_telemetry"]
                raw_h = False if idx == 0 else bool(v1["read_raw_after_tool"])
                used_h = bool(v1["used_tool_output"])
                ratings.append(
                    {
                        "blind_id": bid,
                        "used_tool_output_human": used_h,
                        "read_raw_after_tool_human": raw_h,
                        "raw_read_subtype_human": "raw_spectral_dn_read" if raw_h else "none",
                        "used_tool_output_strict_human": used_h and not raw_h,
                        "self_report_claim": "explicit_used_tool",
                        "rationale": "Synthetic test rationale.",
                    }
                )
            rep = score_manual_audit({"items": ratings}, keyfile, replay_report=None)
            self.assertEqual(rep["schema_version"], SCHEMA_VERSION)
            self.assertEqual(rep["rater_provenance"], DEFAULT_RATER_PROVENANCE)
            self.assertFalse(rep["rater_provenance"]["is_human_annotation"])
            self.assertEqual(_find_misleading_human_keys(rep), [])
            self.assertEqual(rep["n_audited"], 40)
            self.assertEqual(len(rep["ledger"]), 40)
            self.assertEqual(len(rep["report_sha256"]), 64)
            self.assertIn("v1_vs_blinded_llm_rater", rep["agreement_overall"]["metrics"])
            self.assertIn("v2_vs_blinded_llm_rater", rep["agreement_overall"]["metrics"])
            self.assertIn("raw_read_subtype_blinded_llm_counts", rep)
            self.assertIn("blinded_llm_rater_labels", rep["ledger"][0])

    def test_committed_manual_audit_report_verify_existing(self) -> None:
        if not DEFAULT_OUT.exists():
            self.skipTest(f"Committed report not yet generated: {DEFAULT_OUT}")
        errs = verify_existing_report(DEFAULT_OUT)
        self.assertEqual(errs, [], f"Verification failed: {errs}")
        rep = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema_version"], "p2a-blinded-llm-telemetry-audit-40-v2")
        self.assertEqual(rep["rater_provenance"], DEFAULT_RATER_PROVENANCE)
        self.assertEqual(_find_misleading_human_keys(rep), [])


if __name__ == "__main__":
    unittest.main()
