#!/usr/bin/env python3
"""End-to-end compatibility test between run_rq2_p2b.run_cell and score_p2b_adoption.verify_probe_cell.

Closes REQ-006 N-d without modifying any SHA-pinned §6.1/§6.4 probe file.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import run_rq2_p2b  # noqa: E402
import score_p2b_adoption  # noqa: E402


def _make_fake_p2b_suite(suite_dir: Path, family: str = "N4", n_cases: int = 2) -> list[str]:
    cases: list[str] = []
    instances_meta = []
    for i in range(1, n_cases + 1):
        cid = f"p2b_{family.lower()}_{i:03d}_vie"
        cases.append(cid)
        cdir = suite_dir / cid
        (cdir / "input/data").mkdir(parents=True, exist_ok=True)
        (cdir / "input/prompt.md").write_text(f"Solve {cid}\n", encoding="utf-8")
        instances_meta.append({"case": cid, "p2b_family": family, "seed": 8200 + i - 1})
    (suite_dir / "manifest.json").write_text(
        json.dumps({"suite": "rq2_p2b_pilot_mock", "instances": instances_meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    return cases


def test_run_cell_output_passes_verify_probe_cell():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        suite_dir = root / "suite"
        out_root = root / "label_out"
        cases = _make_fake_p2b_suite(suite_dir, family="N4", n_cases=2)

        def fake_evaluate_attempt(*, attempt_dir: Path, model: str, policy, **kwargs):
            attempt_dir.mkdir(parents=True, exist_ok=True)
            log_rec = {
                "event": "tool_exec",
                "command": "python3 /work/tools/deaccumulate.py input.nc out.nc",
                "rc": 0,
            }
            (attempt_dir / "log.jsonl").write_text(json.dumps(log_rec) + "\n", encoding="utf-8")
            res = {
                "termination": "final",
                "model": model,
                "policy": policy.name,
                "llm_turns": 4,
            }
            (attempt_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            return res

        clean_prov = run_rq2_p2b.collect_provenance(REPO_ROOT)
        clean_prov["git_dirty"] = False
        clean_prov["git_dirty_files"] = []

        with (
            mock.patch.object(run_rq2_p2b, "collect_provenance", return_value=clean_prov),
            mock.patch.object(run_rq2_p2b, "evaluate_attempt", side_effect=fake_evaluate_attempt),
        ):
            summary = run_rq2_p2b.run_cell(
                suite_dir,
                out_root,
                family="N4",
                profile="qwen4",
                arms=["a7_active"],
                workers=1,
                run_label="e2e_compat_test",
            )
            assert summary["terminations"] == {"final": 2}, summary

        cell_dir = out_root / "qwen4" / "N4"
        expected_manifest_sha = score_p2b_adoption._sha256_file(suite_dir / "manifest.json")
        # Positive: real run_cell output MUST pass verify_probe_cell with zero errors.
        meta = score_p2b_adoption.verify_probe_cell(
            out_root,
            "qwen4",
            "N4",
            cases,
            expected_manifest_sha,
        )
        assert meta["git_dirty"] is False and len(meta["config_sha256"]) == 64, meta

        # Negative (REQ-006 C2): leaving a stray directory inside cell_dir MUST be rejected.
        stray = cell_dir / "partial_interrupted_dir"
        stray.mkdir()
        try:
            score_p2b_adoption.verify_probe_cell(
                out_root,
                "qwen4",
                "N4",
                cases,
                expected_manifest_sha,
            )
            raise AssertionError("Expected verify_probe_cell to reject stray dir inside cell_dir")
        except SystemExit as exc:
            assert "unexpected" in str(exc).lower() or "stray" in str(exc).lower() or "refused" in str(exc).lower(), str(exc)


def main() -> int:
    test_run_cell_output_passes_verify_probe_cell()
    print("ALL P2B E2E COMPAT TESTS PASSED (1/1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
