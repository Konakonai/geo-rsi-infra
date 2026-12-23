#!/usr/bin/env python3
"""Export sanitized Study 4 (P3) public records, dual-convention strict-ITT audit,
45/45 authoring matrix, v2 invocation diagnostic, and arithmetic break-even ledger.

Produces committed, self-contained Study 4 (P3) archival artifacts under `results/rq2_p3/`:
  1. `p3_descriptive_report.json`           - Verbatim sanitized copy of live P3 descriptive report.
  2. `serve_provenance_qwen4.json`          - Secret-free vLLM serving provenance (qwen4).
  3. `serve_provenance_gemma4.json`         - Secret-free vLLM serving provenance (gemma4).
  4. `clause_branch_audit_completed_27.json`- Sanitized 27/27 blinded Q3-3 audit + `report_sha256`.
  5. `p3_public_records.json`               - 1,440 sanitized evaluation rows (2 models x 3 families x 6 arms x 40 cases).
  6. `p3_report_strict_itt.json`            - Dual-convention strict-ITT companion (`audit_itt_strict.audit_p3_cells`).
  7. `p3_self_authoring_matrix_final.json`  - Final 45/45 sessions & 27/27 tools 5-signal matrix (with live $GIS_PY smoke probes).
  8. `p3_invocation_v2_summary.json`        - v2 4-signal trajectory audit across all 720 active + 720 prose trajectories.
  9. `p3_public_manifest.json`              - Public export manifest (`p3-public-export-v1`) with retry history,
                                              missingness summary, arithmetic break-even reuse table,
                                              sanitized artifacts manifest, SHA-256 manifest, and `report_sha256`.

Clean-checkout invariant:
  - Plain host `python3 -B` stdlib-only top-level imports (zero scipy/numpy/netCDF4/rasterio/geopandas).
  - `--verify-only` runs in any clean git checkout with ZERO `runs/`, `.work/`, or `benchmarks/rq2_p3_*` access,
    reconstructing BOTH `p3_descriptive_report.json` and `p3_report_strict_itt.json` bit-for-bit from
    `results/rq2_p3/p3_public_records.json` + `results/rq2_p3/p3_public_manifest.json`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_rq2_confirmatory import (  # noqa: E402
    ITT_FAIL_TERMINATIONS,
    TRANSPORT_MISSING_TERMINATIONS,
)
from analyze_rq2_p2b import _finalize_report  # noqa: E402
from analyze_rq2_p3 import (  # noqa: E402
    P3_ARMS,
    P3_ARTIFACT_IDS,
    P3_FAMILIES,
    analyze_p3_ladder,
    load_p3_cells_from_dir,
)
from benchmarks.score_p2b_adoption import verify_report  # noqa: E402
import audit_invocation_v2 as A2  # noqa: E402
import audit_itt_strict as A1  # noqa: E402
import audit_p3_authoring_matrix as A3  # noqa: E402
from compute_stage6_appendix_stats import compute_breakeven_reuse_k  # noqa: E402
from export_p2b_public_records import (  # noqa: E402
    assert_sanitized,
    relativize_or_reject_path,
    scan_forbidden_strings,
    scan_retry_history,
)
from repo_ops import resolve_gis_python  # noqa: E402

PUBLIC_EXPORT_SCHEMA_VERSION = "p3-public-export-v1"
FINAL_MATRIX_SCHEMA_VERSION = "a3-p3-authoring-matrix-final-v1"
INVOCATION_V2_P3_SCHEMA_VERSION = "a2-p3-invocation-v2-audit-v1"

P3_PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
P3_ACTIVE_ARMS: tuple[str, ...] = ("a7_H", "tool_F", "tool_SelfCompile")
P3_PROSE_ARMS: tuple[str, ...] = ("a5_H", "text_F", "text_SelfRefine")

# Exact 10 sessions re-run under p3-plan-v1.1 (32,768 max_tokens cap) after 0-byte 12,288-cap truncation.
P3_V11_RERUN_SESSIONS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("qwen4", "R", "art_0"),
        ("qwen4", "R", "art_1"),
        ("qwen4", "R", "art_2"),
        ("qwen4", "N", "art_0"),
        ("qwen4", "N", "art_1"),
        ("qwen4", "N", "art_2"),
        ("qwen4", "S", "art_0"),
        ("qwen4", "S", "art_1"),
        ("qwen4", "S", "art_2"),
        ("gemma4", "S", "art_0"),
    }
)

# Fields preserved per P3 evaluation row (zero truth answers, zero secrets, zero host paths).
REQUIRED_P3_ROW_FIELDS: tuple[str, ...] = (
    "case",
    "family",
    "profile",
    "model",
    "p3_arm",
    "city",
    "stratum",
    "artifact_slot",
    "artifact_id",
    "artifact_sha256",
    "generation_order",
    "gate2_passed",
    "usable_tool",
    "termination",
    "pass",
    "leaked",
    "llm_turns",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "seconds",
    "n_ok",
    "n",
    "worst_key",
    "worst_norm_dev",
    "diagnosis_state",
    "label",
    "has_answer",
    "invoked_active_tool",
    "invoked_active_tool_frozen",
    "invoked_active_tool_agnostic",
    "active_tool_rc0",
    "active_tool_rc0_frozen",
    "active_tool_rc0_agnostic",
    "used_tool_output",
    "used_tool_output_strict",
    "used_tool_output_strict_frozen",
    "used_tool_output_strict_agnostic",
    "read_raw_after_tool",
    "inspected_tool_source",
    "fps",
    "regressed",
    "n_snapshots",
    "attempt_retries_used",
)

REPRODUCE_COMMANDS: list[str] = [
    "PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/export_p3_public_records.py --verify-only",
    "PYTHONDONTWRITEBYTECODE=1 python3 -B tests/test_export_p3_public_records.py",
    "PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/check_repo.py",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _json_norm(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False))


def _write_json_checked(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"REFUSED: {path} already exists; pass --overwrite to replace")
    assert_sanitized(payload, context=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Public Record Normalization & Sanitized Artifacts Manifest
# ---------------------------------------------------------------------------
def normalize_p3_public_records(
    raw_cells: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    *,
    families: tuple[str, ...] = P3_FAMILIES,
    profiles: tuple[str, ...] = P3_PROFILES,
    arms: tuple[str, ...] = P3_ARMS,
    expected_rows: int | None = 1440,
) -> tuple[dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]], int]:
    """Validate and canonicalize `{family: {profile: {arm: {case_id: row_dict}}}}`."""
    if set(raw_cells.keys()) != set(families):
        raise ValueError(f"Families mismatch: got {sorted(raw_cells.keys())}, expected {list(families)}")

    out: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    total_rows = 0

    for fam in families:
        prof_map = raw_cells[fam]
        if set(prof_map.keys()) != set(profiles):
            raise ValueError(f"Family {fam} profiles mismatch: got {sorted(prof_map.keys())}, expected {list(profiles)}")
        out[fam] = {}
        for prof in profiles:
            arm_map = prof_map[prof]
            if set(arm_map.keys()) != set(arms):
                raise ValueError(
                    f"Cell {fam}/{prof} arms mismatch: got {sorted(arm_map.keys())}, expected {list(arms)}"
                )
            out[fam][prof] = {}
            for arm in arms:
                case_map = arm_map[arm]
                out[fam][prof][arm] = {}
                for cid in sorted(case_map.keys()):
                    row = case_map[cid]
                    if row.get("leaked") is True:
                        raise ValueError(f"REFUSED: leaked=True in {fam}/{prof}/{arm}/{cid}")
                    if row.get("case") != cid or row.get("family") != fam:
                        raise ValueError(
                            f"Row key mismatch at {fam}/{prof}/{arm}/{cid}: "
                            f"case={row.get('case')!r}, family={row.get('family')!r}"
                        )
                    p3_arm_val = row.get("p3_arm") or arm
                    if p3_arm_val != arm:
                        raise ValueError(f"Row p3_arm mismatch at {fam}/{prof}/{arm}/{cid}: {p3_arm_val!r}")

                    clean_row: dict[str, Any] = {}
                    for k in REQUIRED_P3_ROW_FIELDS:
                        if k == "profile":
                            clean_row[k] = str(row.get("profile") or prof)
                        elif k == "p3_arm":
                            clean_row[k] = arm
                        elif k in row:
                            clean_row[k] = row[k]
                        else:
                            # Optional telemetry keys absent on prose arms default to None (matching live JSON semantics)
                            clean_row[k] = None
                    out[fam][prof][arm][cid] = clean_row
                    total_rows += 1

    if expected_rows is not None and total_rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} total P3 rows, got {total_rows}")

    assert_sanitized(out, context="p3_public_records")
    return out, total_rows


def sanitize_artifacts_manifest_for_public(raw_manifest: dict[str, Any]) -> dict[str, Any]:
    """Extract the minimal, host-path-free artifacts_manifest subset needed by `analyze_p3_ladder`."""
    frontier_out: dict[str, dict[str, Any]] = {}
    for fam, art_map in sorted((raw_manifest.get("frontier") or {}).items()):
        frontier_out[fam] = {}
        for art, meta in sorted(art_map.items()):
            tf = meta.get("tool_F") or {}
            xf = meta.get("text_F") or {}
            frontier_out[fam][art] = {
                "model": meta.get("model"),
                "generation_order": meta.get("generation_order"),
                "selected_round": meta.get("selected_round"),
                "rounds_used": meta.get("rounds_used"),
                "authoring_tokens": copy.deepcopy(meta.get("authoring_tokens") or {}),
                "verification_eval_tokens": copy.deepcopy(meta.get("verification_eval_tokens") or {}),
                "est_cost_usd": meta.get("est_cost_usd", 0.0),
                "wall_seconds": meta.get("wall_seconds", 0.0),
                "tool_F": {
                    "artifact_sha256": tf.get("artifact_sha256"),
                    "gate2_passed": tf.get("gate2_passed"),
                    "gate2_help_passed": tf.get("gate2_help_passed", tf.get("gate2_passed")),
                    "usable_tool": tf.get("usable_tool"),
                    "examples_passed": tf.get("examples_passed"),
                },
                "text_F": {
                    "artifact_sha256": xf.get("artifact_sha256"),
                    "word_count": xf.get("word_count"),
                    "soft_word_cap": xf.get("soft_word_cap"),
                    "exceeds_soft_word_cap": xf.get("exceeds_soft_word_cap"),
                },
            }

    sc_out: dict[str, dict[str, dict[str, Any]]] = {}
    for prof, fam_map in sorted((raw_manifest.get("tool_SelfCompile") or {}).items()):
        sc_out[prof] = {}
        for fam, art_map in sorted(fam_map.items()):
            sc_out[prof][fam] = {}
            for art, meta in sorted(art_map.items()):
                sc_out[prof][fam][art] = {
                    "model": meta.get("model"),
                    "artifact_sha256": meta.get("artifact_sha256"),
                    "gate2_passed": meta.get("gate2_passed"),
                    "gate2_help_passed": meta.get("gate2_help_passed", meta.get("gate2_passed")),
                    "usable_tool": meta.get("usable_tool"),
                    "examples_passed": meta.get("examples_passed"),
                    "examples_total": meta.get("examples_total"),
                    "selected_round": meta.get("selected_round"),
                    "rounds_used": meta.get("rounds_used"),
                    "authoring_tokens": copy.deepcopy(meta.get("authoring_tokens") or {}),
                    "verification_eval_tokens": copy.deepcopy(meta.get("verification_eval_tokens") or {}),
                    "est_cost_usd": meta.get("est_cost_usd", 0.0),
                    "wall_seconds": meta.get("wall_seconds", 0.0),
                    "word_count": meta.get("word_count"),
                    "exceeds_soft_word_cap": meta.get("exceeds_soft_word_cap"),
                }

    sr_out: dict[str, dict[str, dict[str, Any]]] = {}
    for prof, fam_map in sorted((raw_manifest.get("text_SelfRefine") or {}).items()):
        sr_out[prof] = {}
        for fam, art_map in sorted(fam_map.items()):
            sr_out[prof][fam] = {}
            for art, meta in sorted(art_map.items()):
                sr_out[prof][fam][art] = {
                    "model": meta.get("model"),
                    "artifact_sha256": meta.get("artifact_sha256"),
                    "word_count": meta.get("word_count"),
                    "soft_word_cap": meta.get("soft_word_cap"),
                    "exceeds_soft_word_cap": meta.get("exceeds_soft_word_cap"),
                    "examples_passed": meta.get("examples_passed"),
                    "examples_total": meta.get("examples_total"),
                    "selected_round": meta.get("selected_round"),
                    "rounds_used": meta.get("rounds_used"),
                    "authoring_tokens": copy.deepcopy(meta.get("authoring_tokens") or {}),
                    "verification_eval_tokens": copy.deepcopy(meta.get("verification_eval_tokens") or {}),
                    "est_cost_usd": meta.get("est_cost_usd", 0.0),
                    "wall_seconds": meta.get("wall_seconds", 0.0),
                }

    sanitized = {
        "schema_version": raw_manifest.get("schema_version"),
        "families": list(raw_manifest.get("families") or list(P3_FAMILIES)),
        "artifact_ids": list(raw_manifest.get("artifact_ids") or list(P3_ARTIFACT_IDS)),
        "frontier_order_schedule": copy.deepcopy(raw_manifest.get("frontier_order_schedule") or {}),
        "frontier": frontier_out,
        "tool_SelfCompile": sc_out,
        "text_SelfRefine": sr_out,
    }
    assert_sanitized(sanitized, context="sanitized_artifacts_manifest")
    return sanitized


def compute_p3_missingness_summary(
    records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    *,
    families: tuple[str, ...] = P3_FAMILIES,
    profiles: tuple[str, ...] = P3_PROFILES,
    arms: tuple[str, ...] = P3_ARMS,
) -> dict[str, Any]:
    """Compute exact termination/missingness counts per arm, per model, and per cell."""
    term_keys = (
        "final",
        "max_steps",
        "wall_timeout",
        "context_overflow",
        "api_error",
        "transport_error",
        "no_answer",
    )

    def _zero_counts(n: int = 0) -> dict[str, int]:
        d = {"total": n}
        for k in term_keys:
            d[k] = 0
        d["other"] = 0
        return d

    def _accum(dst: dict[str, int], term: str) -> None:
        dst["total"] += 1
        if term in TRANSPORT_MISSING_TERMINATIONS:
            dst["transport_error"] += 1
        elif term in dst:
            dst[term] += 1
        else:
            dst["other"] += 1

    by_arm: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {p: _zero_counts() for p in profiles}
    by_model_arm: dict[str, dict[str, dict[str, int]]] = {
        p: {a: _zero_counts() for a in arms} for p in profiles
    }
    overall = _zero_counts()

    for arm in arms:
        arm_counts = _zero_counts()
        arm_cells: dict[str, dict[str, int]] = {}
        for fam in families:
            for prof in profiles:
                cname = f"{fam}:{prof}"
                cc = _zero_counts()
                for cid in sorted(records[fam][prof][arm].keys()):
                    term = str(records[fam][prof][arm][cid].get("termination") or "")
                    _accum(arm_counts, term)
                    _accum(cc, term)
                    _accum(by_model[prof], term)
                    _accum(by_model_arm[prof][arm], term)
                    _accum(overall, term)
                arm_cells[cname] = cc
        arm_counts["transport_missing_rate"] = round(
            arm_counts["transport_error"] / max(arm_counts["total"], 1), 6
        )
        arm_counts["by_cell"] = arm_cells
        by_arm[arm] = arm_counts

    any_gt_3pct = any(blk["transport_missing_rate"] > 0.03 for blk in by_arm.values())
    return {
        "taxonomy": {
            "itt_fail": sorted(ITT_FAIL_TERMINATIONS),
            "transport_missing": sorted(TRANSPORT_MISSING_TERMINATIONS),
        },
        "any_arm_transport_missing_gt_3pct": any_gt_3pct,
        "overall": overall,
        "by_arm": by_arm,
        "by_model": by_model,
        "by_model_arm": by_model_arm,
    }


# ---------------------------------------------------------------------------
# 2. Final 45/45 Authoring 5-Signal Matrix Builder (Reusing A3 Read-Only)
# ---------------------------------------------------------------------------
def build_p3_final_authoring_matrix(
    *,
    frontier_dir: Path,
    runs_root: Path,
    author_dev_root: Path,
    q33_complete_27: dict[str, Any],
    q33_archived_rel_path: str = "results/rq2_p3/clause_branch_audit_completed_27.json",
    skip_cli_probe: bool = False,
) -> dict[str, Any]:
    """Build the final 45/45-session, 27/27-tool P3 authoring 5-signal matrix."""
    gis_py = None if skip_cli_probe else resolve_gis_python(REPO_ROOT)
    if gis_py is None and not skip_cli_probe and runs_root.parent != REPO_ROOT:
        gis_py = resolve_gis_python(runs_root.parent)

    tool_matrix: list[dict[str, Any]] = []
    text_summary: list[dict[str, Any]] = []
    historical_12k: list[dict[str, Any]] = []

    completed_sessions = 0

    # Frontier ledger spend
    frontier_spend_path = frontier_dir / "frontier_spend.jsonl"
    frontier_ledger_usd = 0.0
    if frontier_spend_path.is_file():
        spend_lines = [ln for ln in frontier_spend_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if spend_lines:
            frontier_ledger_usd = float(json.loads(spend_lines[-1]).get("cumulative_usd", 0.0))

    # 1. Frontier Author (9 paired sessions -> 9 tool_F + 9 text_F)
    for fam in P3_FAMILIES:
        dev_data_dir = author_dev_root / A3.DEV_SMOKE_CASES[fam] / "input" / "data"
        for art in P3_ARTIFACT_IDS:
            sdir = frontier_dir / "frontier" / fam / art
            mp = sdir / "metadata.json"
            if not mp.is_file():
                raise FileNotFoundError(f"Missing Frontier metadata: {mp}")
            completed_sessions += 1
            meta = json.loads(mp.read_text(encoding="utf-8"))
            t_meta = meta["tool_F"]
            x_meta = meta["text_F"]
            tool_path = sdir / "tool_F_artifact.py"
            text_path = sdir / "text_F_capsule.txt"

            sha, byte_size, line_count = A3._file_stats(tool_path)
            tool_src = tool_path.read_text(encoding="utf-8", errors="ignore") if tool_path.is_file() else ""
            gd = t_meta.get("gate2_detail") or {}
            syntax_help_ok = bool(gd.get("help_rc") == 0 and gd.get("syntax_rc") == 0)
            gate2_import_ok = bool(t_meta.get("gate2_passed") and gd.get("dev_data_probe_passed", True))
            if not skip_cli_probe and dev_data_dir.is_dir():
                cli_probe = A3.run_real_cli_exec_probe(tool_path, fam, dev_data_dir, gis_python=gis_py)
                real_cli_ok = bool(cli_probe["ok"])
            else:
                cli_probe = {"ok": None, "mode": "skipped"}
                real_cli_ok = bool(gate2_import_ok)

            lr = t_meta.get("linter_report") or {}
            tool_matrix.append(
                {
                    "arm": "tool_F",
                    "author_type": "frontier",
                    "profile": "frontier",
                    "model": meta.get("model", "gemini-4-neon"),
                    "family": fam,
                    "tool_filename": meta.get("tool_filename", A3.P3_TOOL_FILENAMES[fam]),
                    "artifact_id": art,
                    "generation_order": meta.get("generation_order"),
                    "status": "completed",
                    "artifact_rel_path": f"results/rq2_p3_frontier_authoring/frontier/{fam}/{art}/tool_F_artifact.py",
                    "syntax_help_ok": syntax_help_ok,
                    "gate2_import_probe_ok": gate2_import_ok,
                    "gate2_import_probe_note": A3.detect_gate2_import_probe_note(tool_src, gd),
                    "real_cli_exec_probe_ok": real_cli_ok,
                    "real_cli_exec_probe_detail": cli_probe,
                    "dev_examples_passed": None,
                    "dev_examples_total": int(t_meta.get("examples_total", 6)),
                    "verifier_self_patch_or_fallback": None,
                    "artifact_sha256": t_meta.get("artifact_sha256", sha),
                    "byte_size": byte_size,
                    "line_count": line_count,
                    "authoring_tag": "p3-plan-v1",
                    "max_tokens_cap": None,
                    "selected_round": int(meta.get("selected_round", 1)),
                    "rounds_used": int(meta.get("rounds_used", 1)),
                    "authoring_tokens": meta.get("authoring_tokens") or {},
                    "verification_eval_tokens": None,
                    "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                    "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                    "o2_linter_ok": bool(lr.get("ok", False)),
                    "o2_hard_errors": list(lr.get("hard_errors") or []),
                    "o2_false_positive_note": A3.detect_o2_false_positive_note(tool_src, lr),
                    "itt_retained": bool(t_meta.get("itt_retained", True)),
                    "usable_tool": bool(t_meta.get("usable_tool", False)),
                    "strictly_runnable_unpatched_cli": bool(syntax_help_ok and real_cli_ok),
                }
            )

            x_sha, _x_bytes, _x_lines = A3._file_stats(text_path)
            text_summary.append(
                {
                    "arm": "text_F",
                    "author_type": "frontier",
                    "profile": "frontier",
                    "model": meta.get("model", "gemini-4-neon"),
                    "family": fam,
                    "artifact_id": art,
                    "generation_order": meta.get("generation_order"),
                    "artifact_rel_path": f"results/rq2_p3_frontier_authoring/frontier/{fam}/{art}/text_F_capsule.txt",
                    "artifact_sha256": x_meta.get("artifact_sha256", x_sha),
                    "word_count": int(x_meta.get("word_count", 0)),
                    "soft_word_cap": int(x_meta.get("soft_word_cap", 0)),
                    "exceeds_soft_word_cap": bool(x_meta.get("exceeds_soft_word_cap", False)),
                    "selected_round": int(meta.get("selected_round", 1)),
                    "rounds_used": int(meta.get("rounds_used", 1)),
                    "examples_passed": None,
                    "authoring_tokens": meta.get("authoring_tokens") or {},
                    "verification_eval_tokens": None,
                    "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                    "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                }
            )

    # 2. Local 30B text_SelfRefine (18 sessions)
    art_root = runs_root / "rq2_p3_artifacts"
    for prof in ("gemma4", "qwen4"):
        for fam in P3_FAMILIES:
            for art in P3_ARTIFACT_IDS:
                sdir = art_root / "text_SelfRefine" / prof / fam / art
                mp = sdir / "metadata.json"
                if not mp.is_file():
                    raise FileNotFoundError(f"Missing text_SelfRefine metadata: {mp}")
                completed_sessions += 1
                meta = json.loads(mp.read_text(encoding="utf-8"))
                text_summary.append(
                    {
                        "arm": "text_SelfRefine",
                        "author_type": "self_30b",
                        "profile": prof,
                        "model": meta.get("model"),
                        "family": fam,
                        "artifact_id": art,
                        "artifact_rel_path": f"runs/rq2_p3_artifacts/text_SelfRefine/{prof}/{fam}/{art}/capsule.txt",
                        "artifact_sha256": meta.get("artifact_sha256"),
                        "word_count": int(meta.get("word_count", 0)),
                        "soft_word_cap": int(meta.get("soft_word_cap", 0)),
                        "exceeds_soft_word_cap": bool(meta.get("exceeds_soft_word_cap", False)),
                        "selected_round": int(meta.get("selected_round", 1)),
                        "rounds_used": int(meta.get("rounds_used", 1)),
                        "examples_passed": int(meta.get("examples_passed", 0)),
                        "examples_total": int(meta.get("examples_total", 6)),
                        "authoring_tokens": meta.get("authoring_tokens") or {},
                        "verification_eval_tokens": meta.get("verification_eval_tokens") or {},
                        "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                        "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                    }
                )

    # 3. Local 30B tool_SelfCompile (18/18 completed sessions)
    for prof in ("gemma4", "qwen4"):
        for fam in P3_FAMILIES:
            dev_data_dir = author_dev_root / A3.DEV_SMOKE_CASES[fam] / "input" / "data"
            for art in P3_ARTIFACT_IDS:
                sdir = art_root / "tool_SelfCompile" / prof / fam / art
                mp = sdir / "metadata.json"
                if not mp.is_file():
                    raise FileNotFoundError(f"Missing tool_SelfCompile metadata (expected 18/18 complete): {mp}")
                completed_sessions += 1
                meta = json.loads(mp.read_text(encoding="utf-8"))
                tool_path = sdir / "artifact.py"
                sha, byte_size, line_count = A3._file_stats(tool_path)
                tool_src = tool_path.read_text(encoding="utf-8", errors="ignore") if tool_path.is_file() else ""
                gd = meta.get("gate2_detail") or {}
                syntax_help_ok = bool(
                    meta.get("gate2_help_passed")
                    or (gd.get("help_rc") == 0 and gd.get("syntax_rc") == 0)
                )
                gate2_import_ok = bool(
                    meta.get("gate2_passed") and gd.get("dev_data_probe_passed", True)
                )

                sel_round = int(meta.get("selected_round", 1))
                rh_entry = next(
                    (r for r in (meta.get("round_history") or []) if int(r.get("round", -1)) == sel_round),
                    {},
                )
                pass_map = A3._parse_pass_map_from_round(rh_entry)
                vdir = sdir / f"verify_round_{sel_round}"
                sig5 = A3.analyze_verifier_round(
                    vdir if vdir.is_dir() else None,
                    fam,
                    meta.get("tool_filename", A3.P3_TOOL_FILENAMES[fam]),
                    pass_map,
                    n_examples=int(meta.get("examples_total", 6)),
                )

                if not skip_cli_probe and dev_data_dir.is_dir():
                    cli_probe = A3.run_real_cli_exec_probe(tool_path, fam, dev_data_dir, gis_python=gis_py)
                    real_cli_ok = bool(cli_probe["ok"])
                else:
                    cli_probe = {"ok": None, "mode": "verifier_logs_only"}
                    real_cli_ok = bool(byte_size > 0 and sig5["n_unpatched_tool_cli_ok"] > 0)

                is_v11 = (prof, fam, art) in P3_V11_RERUN_SESSIONS
                authoring_tag = "p3-plan-v1.1" if is_v11 else "p3-plan-v1"
                max_tokens_cap = 32768 if is_v11 else 12288

                lr = meta.get("linter_report") or {}
                tool_matrix.append(
                    {
                        "arm": "tool_SelfCompile",
                        "author_type": "self_30b",
                        "profile": prof,
                        "model": meta.get("model"),
                        "family": fam,
                        "tool_filename": meta.get("tool_filename", A3.P3_TOOL_FILENAMES[fam]),
                        "artifact_id": art,
                        "status": "completed",
                        "artifact_rel_path": f"runs/rq2_p3_artifacts/tool_SelfCompile/{prof}/{fam}/{art}/artifact.py",
                        "syntax_help_ok": syntax_help_ok,
                        "gate2_import_probe_ok": gate2_import_ok,
                        "gate2_import_probe_note": A3.detect_gate2_import_probe_note(tool_src, gd),
                        "real_cli_exec_probe_ok": real_cli_ok,
                        "real_cli_exec_probe_detail": cli_probe,
                        "dev_examples_passed": int(meta.get("examples_passed", 0)),
                        "dev_examples_total": int(meta.get("examples_total", 6)),
                        "verifier_self_patch_or_fallback": sig5,
                        "artifact_sha256": meta.get("artifact_sha256", sha),
                        "byte_size": byte_size,
                        "line_count": line_count,
                        "authoring_tag": authoring_tag,
                        "max_tokens_cap": max_tokens_cap,
                        "selected_round": sel_round,
                        "rounds_used": int(meta.get("rounds_used", 1)),
                        "authoring_tokens": meta.get("authoring_tokens") or {},
                        "verification_eval_tokens": meta.get("verification_eval_tokens") or {},
                        "est_cost_usd": float(meta.get("est_cost_usd", 0.0)),
                        "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                        "o2_linter_ok": bool(lr.get("ok", False)),
                        "o2_hard_errors": list(lr.get("hard_errors") or []),
                        "o2_false_positive_note": A3.detect_o2_false_positive_note(tool_src, lr),
                        "itt_retained": bool(meta.get("itt_retained", True)),
                        "usable_tool": bool(meta.get("usable_tool", False)),
                        "strictly_runnable_unpatched_cli": bool(syntax_help_ok and real_cli_ok),
                    }
                )

    # 4. Historical 12,288-cap truncated archive (10 sessions: 9 qwen4 + gemma4/S/art_0)
    hist_root = runs_root / "rq2_p3_artifacts_v1_12k_truncated" / "tool_SelfCompile"
    if hist_root.is_dir():
        for mp in sorted(hist_root.rglob("metadata.json")):
            meta = json.loads(mp.read_text(encoding="utf-8"))
            prof = str(meta.get("profile") or mp.parent.parent.parent.name)
            fam = str(meta.get("family") or mp.parent.parent.name)
            art = str(meta.get("artifact_id") or mp.parent.name)
            ap = mp.parent / "artifact.py"
            sha, byte_size, _lines = A3._file_stats(ap)
            historical_12k.append(
                {
                    "arm": "tool_SelfCompile",
                    "profile": prof,
                    "model": meta.get("model"),
                    "family": fam,
                    "artifact_id": art,
                    "archive_rel_path": f"runs/rq2_p3_artifacts_v1_12k_truncated/tool_SelfCompile/{prof}/{fam}/{art}/artifact.py",
                    "artifact_sha256": meta.get("artifact_sha256", sha),
                    "byte_size": byte_size,
                    "authoring_tag": "p3-plan-v1",
                    "max_tokens_cap": 12288,
                    "rounds_used": int(meta.get("rounds_used", 3)),
                    "selected_round": int(meta.get("selected_round", 1)),
                    "examples_passed": int(meta.get("examples_passed", 0)),
                    "authoring_tokens": meta.get("authoring_tokens") or {},
                    "verification_eval_tokens": meta.get("verification_eval_tokens") or {},
                    "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                }
            )

    # 5. Signal-count rollup per (arm, profile) and per family
    itt_plan: dict[str, Any] = {
        "reporting_contract": (
            "Primary Q3-9 ITT retains all 9/9 tool artifacts per (author_arm, profile) including "
            "0-byte and runtime-broken tools. Conditional strata (`usable_tool`, `syntax_help_ok`, "
            "`gate2_import_probe_ok`, `real_cli_exec_probe_ok`) are secondary decompositions."
        ),
        "strata_by_arm_profile": {},
    }
    for key, filt in (
        ("tool_F/frontier", lambda r: r["arm"] == "tool_F"),
        ("tool_SelfCompile/gemma4", lambda r: r["arm"] == "tool_SelfCompile" and r["profile"] == "gemma4"),
        ("tool_SelfCompile/qwen4", lambda r: r["arm"] == "tool_SelfCompile" and r["profile"] == "qwen4"),
        ("tool_SelfCompile/pooled", lambda r: r["arm"] == "tool_SelfCompile"),
    ):
        rows = [r for r in tool_matrix if filt(r)]
        by_fam: dict[str, Any] = {}
        for fam in P3_FAMILIES:
            frows = [r for r in rows if r["family"] == fam]
            by_fam[fam] = {
                "total": len(frows),
                "syntax_help_ok": sum(1 for r in frows if r["syntax_help_ok"]),
                "gate2_import_probe_ok": sum(1 for r in frows if r["gate2_import_probe_ok"]),
                "real_cli_exec_probe_ok": sum(1 for r in frows if r["real_cli_exec_probe_ok"]),
                "usable_tool": sum(1 for r in frows if r["usable_tool"]),
                "zero_byte_empty": sum(1 for r in frows if r["byte_size"] == 0),
                "dev_examples_passed_sum": (
                    sum(int(r["dev_examples_passed"]) for r in frows)
                    if all(r["dev_examples_passed"] is not None for r in frows)
                    else None
                ),
            }
        verif_agg = None
        if all(r.get("verifier_self_patch_or_fallback") is not None for r in rows):
            verif_agg = {
                "total_dev_examples": sum(r["verifier_self_patch_or_fallback"]["n_examples"] for r in rows),
                "n_unpatched_tool_cli_ok": sum(r["verifier_self_patch_or_fallback"]["n_unpatched_tool_cli_ok"] for r in rows),
                "n_verifier_patched_or_imported_tool": sum(
                    r["verifier_self_patch_or_fallback"]["n_verifier_patched_or_imported_tool"] for r in rows
                ),
                "n_standalone_fallback_without_tool": sum(
                    r["verifier_self_patch_or_fallback"]["n_standalone_fallback_without_tool"] for r in rows
                ),
                "n_passed_via_patch_or_fallback": sum(
                    r["verifier_self_patch_or_fallback"]["n_passed_via_patch_or_fallback"] for r in rows
                ),
                "dev_examples_passed_sum": sum(int(r["dev_examples_passed"] or 0) for r in rows),
            }
        itt_plan["strata_by_arm_profile"][key] = {
            "planned_slots": len(rows),
            "completed_slots": len(rows),
            "pending_slots": 0,
            "itt_retained_completed": sum(1 for r in rows if r["itt_retained"]),
            "conditional_strata_counts": {
                "usable_tool": sum(1 for r in rows if r["usable_tool"]),
                "syntax_help_ok": sum(1 for r in rows if r["syntax_help_ok"]),
                "gate2_import_probe_ok": sum(1 for r in rows if r["gate2_import_probe_ok"]),
                "real_cli_exec_probe_ok": sum(1 for r in rows if r["real_cli_exec_probe_ok"]),
                "strictly_runnable_unpatched_cli": sum(1 for r in rows if r["strictly_runnable_unpatched_cli"]),
                "zero_byte_empty": sum(1 for r in rows if r["byte_size"] == 0),
                "o2_linter_ok": sum(1 for r in rows if r["o2_linter_ok"]),
            },
            "verifier_round_aggregate": verif_agg,
            "by_family": by_fam,
        }

    # 6. Complete 27/27 Q3-3 audit summary referencing archived results/rq2_p3/clause_branch_audit_completed_27.json
    q33_summary = {
        "source_rel_path": q33_archived_rel_path,
        "source_report_sha256": q33_complete_27.get("report_sha256"),
        "schema_version": q33_complete_27.get("schema_version"),
        "n_pairs": int(q33_complete_27.get("n_pairs", len(q33_complete_27.get("pairs") or []))),
        "audit_overview": copy.deepcopy(q33_complete_27.get("audit_overview") or {}),
    }

    rerun_governance_policy = {
        "policy_id": "p3-plan-v1.1-symmetric-pre-eval-token-cap-rerun",
        "v1_1_tag": "p3-plan-v1.1",
        "v1_1_commit": "92e6e83",
        "rule_type": "mechanical_pre_eval_token_cap_truncation_only",
        "v1_max_tokens_cap": 12288,
        "v1_1_max_tokens_cap": 32768,
        "eligible_12k_truncated_sessions": len(historical_12k),
        "eligible_breakdown": {"qwen4": 9, "gemma4": 1, "gemma4_session": "gemma4/S/art_0"},
        "historical_archive_rel_path": "runs/rq2_p3_artifacts_v1_12k_truncated/tool_SelfCompile",
        "completed_v1_1_reruns": sorted(f"{p}/{f}/{a}" for p, f, a in P3_V11_RERUN_SESSIONS),
        "queued_next_vm_sessions": [],
        "eval_runs_executed_at_decision": 0,
        "eval_runs_executed_final": 1440,
        "downstream_eval_selection_prohibited": True,
    }

    p3_n_prompt_caveat = {
        "caveat_id": "p3_family_n_prompt_access_convention_change",
        "eval_seed_band": "7700-7819",
        "generator_rel_path": "benchmarks/gen_p3_eval.py",
        "prompt_block_symbol": "P3_N_ACCESS_CONVENTION_BLOCK",
        "description": (
            "P3 Family-N task prompts (seeds 7700-7819, gen_p3_eval.py) explicitly state road `access` "
            "tag exclusions and highway/oneway conventions directly inside `prompt.md`, whereas Stage 6 "
            "Family-N prompts omitted these conventions so models had to obtain them from K_N / osm_graph.py."
        ),
    }

    frontier_meta_sum_usd = round(
        sum(float(r["est_cost_usd"]) for r in tool_matrix if r["arm"] == "tool_F"), 6
    )

    body = {
        "schema_version": FINAL_MATRIX_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "final_45_of_45_sessions_1440_of_1440_eval_runs",
        "eval_runs_executed": 1440,
        "eval_runs_planned": 1440,
        "sessions_summary": {
            "completed_sessions": completed_sessions,
            "pending_sessions": 0,
            "total_planned_sessions": 45,
            "frontier_sessions_completed": sum(1 for r in tool_matrix if r["arm"] == "tool_F"),
            "text_self_refine_completed": sum(1 for r in text_summary if r["arm"] == "text_SelfRefine"),
            "tool_self_compile_completed": sum(1 for r in tool_matrix if r["arm"] == "tool_SelfCompile"),
            "tool_self_compile_pending": 0,
            "frontier_total_spend_usd": round(frontier_ledger_usd, 6),
            "frontier_metadata_sum_usd": frontier_meta_sum_usd,
        },
        "rerun_governance_policy": rerun_governance_policy,
        "tool_artifacts_5signal_matrix": tool_matrix,
        "text_artifacts_summary": text_summary,
        "historical_12k_truncated_archive": historical_12k,
        "itt_vs_conditional_reporting_plan": itt_plan,
        "q3_3_parity_and_cross_stage_caveats": {
            "complete_27_pairs_audit": q33_summary,
            "p3_family_n_prompt_rule_change_caveat": p3_n_prompt_caveat,
        },
    }
    return _finalize_report(body)


# ---------------------------------------------------------------------------
# 3. P3 v2 Invocation Diagnostic & 3-Bucket Self-Compile Mechanism Breakdown
# ---------------------------------------------------------------------------
def _detect_executor_patched_or_imported_tool(attempt_dir: Path, tool_filename: str) -> bool:
    """Detect if the test-time executor copied, patched, or imported `/work/tools/<tool_filename>`."""
    events = A2._read_tool_exec_events(attempt_dir)
    for ev in events:
        if A3._shell_cmd_copies_or_patches_tool(str(ev.get("command") or ""), tool_filename):
            return True
    tool_stem = tool_filename[:-3] if tool_filename.endswith(".py") else tool_filename
    for pyf in sorted(attempt_dir.glob("*.py")):
        low = pyf.name.lower()
        if low == tool_filename.lower() or (
            tool_stem in low and any(k in low for k in ("fix", "patch", "copy", "local"))
        ):
            return True
        ptxt = pyf.read_text(encoding="utf-8", errors="ignore")
        if A3._py_code_imports_or_patches_tool(ptxt, tool_filename):
            return True
    return False


def build_p3_invocation_v2_summary(
    *,
    eval_root: Path,
    public_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    final_matrix: dict[str, Any],
) -> dict[str, Any]:
    """Scan all 1,440 P3 trajectories (720 active + 720 prose) with v2 4-signal annotator."""
    # Map (profile, family, artifact_id) -> authoring matrix entry for tool_SelfCompile
    sc_art_meta: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in final_matrix.get("tool_artifacts_5signal_matrix") or []:
        if entry.get("arm") == "tool_SelfCompile":
            sc_art_meta[(str(entry["profile"]), str(entry["family"]), str(entry["artifact_id"]))] = entry

    def _agg_signal_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        p_arch = sum(1 for r in rows if r["pass_archived"])
        p_itt = sum(1 for r in rows if r["pass_strict_itt"])
        v1_inv = sum(1 for r in rows if r["v1_invoked_active_tool"])
        v1_frz = sum(1 for r in rows if r["v1_invoked_frozen"])
        v1_ag = sum(1 for r in rows if r["v1_invoked_agnostic"])
        v1_rc0 = sum(1 for r in rows if r["v1_active_tool_rc0"])
        v1_str = sum(1 for r in rows if r["v1_used_tool_output_strict"])

        v2_cmd = sum(1 for r in rows if r["v2_command_matched"])
        v2_ok = sum(1 for r in rows if r["v2_tool_process_ok"])
        v2_rc0 = sum(1 for r in rows if r["v2_shell_step_rc0"])
        v2_cons = sum(1 for r in rows if r["v2_downstream_consumed"])
        v2_str = sum(1 for r in rows if r["v2_used_tool_output_strict"])
        v2_raw = sum(1 for r in rows if r["v2_read_raw_after_tool"])
        v2_insp = sum(1 for r in rows if r["v2_inspected_tool_source"])
        return {
            "n": n,
            "passed_archived": p_arch,
            "pass_rate_archived": round(p_arch / n, 4),
            "passed_strict_itt": p_itt,
            "pass_rate_strict_itt": round(p_itt / n, 4),
            "v1_frozen_ast": {
                "invoked_active_tool": v1_inv,
                "invoked_active_tool_rate": round(v1_inv / n, 4),
                "invoked_frozen": v1_frz,
                "invoked_agnostic": v1_ag,
                "active_tool_rc0": v1_rc0,
                "active_tool_rc0_rate": round(v1_rc0 / n, 4),
                "used_tool_output_strict": v1_str,
                "used_tool_output_strict_rate": round(v1_str / n, 4),
            },
            "v2_four_signal": {
                "command_matched": v2_cmd,
                "command_matched_rate": round(v2_cmd / n, 4),
                "tool_process_ok": v2_ok,
                "tool_process_ok_rate": round(v2_ok / n, 4),
                "shell_step_rc0": v2_rc0,
                "shell_step_rc0_rate": round(v2_rc0 / n, 4),
                "downstream_consumed": v2_cons,
                "downstream_consumed_rate": round(v2_cons / n, 4),
                "used_tool_output_strict_v2": v2_str,
                "used_tool_output_strict_v2_rate": round(v2_str / n, 4),
                "read_raw_after_tool_v2": v2_raw,
                "inspected_tool_source": v2_insp,
            },
            "delta_v2_minus_v1": {
                "command_matched_minus_v1_invoked": v2_cmd - v1_inv,
                "tool_process_ok_minus_v1_rc0": v2_ok - v1_rc0,
                "shell_step_rc0_minus_v1_rc0": v2_rc0 - v1_rc0,
                "downstream_consumed_minus_v1_strict": v2_cons - v1_str,
                "used_strict_v2_minus_v1_strict": v2_str - v1_str,
            },
        }

    active_rows: list[dict[str, Any]] = []
    prose_fp_check = {
        "n_prose_trajectories_scanned": 0,
        "false_positives_require_subcmds_true": 0,
        "false_positives_require_subcmds_false": 0,
        "by_arm": {a: {"n": 0, "fp_strict": 0, "fp_agnostic": 0} for a in P3_PROSE_ARMS},
    }
    root_cause_counts_by_arm: dict[str, Counter[str]] = {a: Counter() for a in P3_ACTIVE_ARMS}
    disagreement_examples_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in P3_ACTIVE_ARMS}

    for fam in P3_FAMILIES:
        tool_fn = A2.FAMILY_TOOL[fam]
        for prof in P3_PROFILES:
            for arm in P3_ARMS:
                req_sub = arm == "a7_H"
                for cid, row in sorted(public_records[fam][prof][arm].items()):
                    cdir = eval_root / prof / fam / arm / cid
                    if not cdir.is_dir():
                        raise FileNotFoundError(f"Missing P3 trajectory dir: {cdir}")

                    if arm in P3_PROSE_ARMS:
                        prose_fp_check["n_prose_trajectories_scanned"] += 1
                        prose_fp_check["by_arm"][arm]["n"] += 1
                        v2_ag = A2.annotate_attempt_invocation_v2(
                            cdir, fam, tool_name=tool_fn, require_subcmds=False
                        )
                        v2_st = A2.annotate_attempt_invocation_v2(
                            cdir, fam, tool_name=tool_fn, require_subcmds=True
                        )
                        if v2_st["command_matched"]:
                            prose_fp_check["false_positives_require_subcmds_true"] += 1
                            prose_fp_check["by_arm"][arm]["fp_strict"] += 1
                        if v2_ag["command_matched"]:
                            prose_fp_check["false_positives_require_subcmds_false"] += 1
                            prose_fp_check["by_arm"][arm]["fp_agnostic"] += 1
                        continue

                    v2 = A2.annotate_attempt_invocation_v2(
                        cdir, fam, tool_name=tool_fn, require_subcmds=req_sub
                    )
                    for tag in v2.get("root_cause_tags") or []:
                        root_cause_counts_by_arm[arm][tag] += 1

                    pass_arch = bool(row.get("pass"))
                    term = str(row.get("termination") or "")
                    pass_itt = bool(
                        pass_arch
                        and (term not in ITT_FAIL_TERMINATIONS)
                        and (term not in TRANSPORT_MISSING_TERMINATIONS)
                    )
                    slot = str(row.get("artifact_slot") or "art_0")
                    art_sha = str(row.get("artifact_sha256") or "")
                    is_empty_tool = (arm == "tool_SelfCompile") and (art_sha == A3.EMPTY_FILE_SHA256)
                    sc_meta = sc_art_meta.get((prof, fam, slot)) if arm == "tool_SelfCompile" else None
                    patched_by_exec = (
                        _detect_executor_patched_or_imported_tool(cdir, tool_fn)
                        if arm == "tool_SelfCompile"
                        else False
                    )

                    rec = {
                        "family": fam,
                        "profile": prof,
                        "arm": arm,
                        "case": cid,
                        "artifact_slot": slot,
                        "artifact_sha256": art_sha,
                        "termination": term,
                        "pass_archived": pass_arch,
                        "pass_strict_itt": pass_itt,
                        "is_empty_tool": is_empty_tool,
                        "real_cli_exec_probe_ok": (
                            bool(sc_meta["real_cli_exec_probe_ok"]) if sc_meta is not None else None
                        ),
                        "gate2_passed": row.get("gate2_passed"),
                        "usable_tool": row.get("usable_tool"),
                        "executor_patched_or_imported": patched_by_exec,
                        "v1_invoked_active_tool": bool(row.get("invoked_active_tool")),
                        "v1_invoked_frozen": bool(row.get("invoked_active_tool_frozen")),
                        "v1_invoked_agnostic": bool(row.get("invoked_active_tool_agnostic")),
                        "v1_active_tool_rc0": bool(row.get("active_tool_rc0")),
                        "v1_used_tool_output_strict": bool(row.get("used_tool_output_strict")),
                        "v2_command_matched": bool(v2["command_matched"]),
                        "v2_tool_process_ok": bool(v2["tool_process_ok"]),
                        "v2_shell_step_rc0": bool(v2["shell_step_rc0"]),
                        "v2_downstream_consumed": bool(v2["downstream_consumed"]),
                        "v2_used_tool_output_strict": bool(v2["used_tool_output_strict_v2"]),
                        "v2_read_raw_after_tool": bool(v2["read_raw_after_tool_v2"]),
                        "v2_inspected_tool_source": bool(v2["inspected_tool_source"]),
                        "root_cause_tags": list(v2.get("root_cause_tags") or []),
                    }
                    active_rows.append(rec)

                    if (
                        rec["v2_command_matched"] != rec["v1_invoked_active_tool"]
                        or rec["v2_tool_process_ok"] != rec["v1_active_tool_rc0"]
                    ):
                        disagreement_examples_by_arm[arm].append(
                            {
                                "family": fam,
                                "profile": prof,
                                "case": cid,
                                "artifact_slot": slot,
                                "v1_invoked": rec["v1_invoked_active_tool"],
                                "v1_rc0": rec["v1_active_tool_rc0"],
                                "v2_command_matched": rec["v2_command_matched"],
                                "v2_tool_process_ok": rec["v2_tool_process_ok"],
                                "v2_shell_step_rc0": rec["v2_shell_step_rc0"],
                                "pass_archived": pass_arch,
                                "root_cause_tags": rec["root_cause_tags"],
                            }
                        )

    # Aggregate active arms: pooled, by_arm, by_arm_family, by_arm_model, by_arm_cell
    by_arm = {arm: _agg_signal_rows([r for r in active_rows if r["arm"] == arm]) for arm in P3_ACTIVE_ARMS}
    by_arm_family = {
        arm: {
            fam: _agg_signal_rows([r for r in active_rows if r["arm"] == arm and r["family"] == fam])
            for fam in P3_FAMILIES
        }
        for arm in P3_ACTIVE_ARMS
    }
    by_arm_model = {
        arm: {
            prof: _agg_signal_rows([r for r in active_rows if r["arm"] == arm and r["profile"] == prof])
            for prof in P3_PROFILES
        }
        for arm in P3_ACTIVE_ARMS
    }
    by_arm_cell = {
        arm: {
            f"{fam}:{prof}": _agg_signal_rows(
                [r for r in active_rows if r["arm"] == arm and r["family"] == fam and r["profile"] == prof]
            )
            for fam in P3_FAMILIES
            for prof in P3_PROFILES
        }
        for arm in P3_ACTIVE_ARMS
    }

    # 3-Bucket Mechanism Decomposition for tool_SelfCompile (240 runs, mutually exclusive & exhaustive)
    sc_rows = [r for r in active_rows if r["arm"] == "tool_SelfCompile"]

    def _bucket_stat(grp: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(grp)
        pa = sum(1 for r in grp if r["pass_archived"])
        pi = sum(1 for r in grp if r["pass_strict_itt"])
        pt = sum(1 for r in grp if r["executor_patched_or_imported"])
        by_f = {}
        for fam in P3_FAMILIES:
            fg = [r for r in grp if r["family"] == fam]
            if fg:
                by_f[fam] = {
                    "n": len(fg),
                    "passed_archived": sum(1 for r in fg if r["pass_archived"]),
                    "passed_strict_itt": sum(1 for r in fg if r["pass_strict_itt"]),
                }
        return {
            "n": n,
            "share_of_240": round(n / len(sc_rows), 4) if sc_rows else 0.0,
            "passed_archived": pa,
            "pass_rate_archived": round(pa / n, 4) if n else None,
            "failed_archived": n - pa,
            "passed_strict_itt": pi,
            "pass_rate_strict_itt": round(pi / n, 4) if n else None,
            "executor_patched_or_imported_n": pt,
            "by_family": by_f,
        }

    # Partition 1 (Exhaustive 3-bucket trajectory partition, sum = 240):
    #   Bucket 1: Generation / Empty-Artifact Failure (0-byte tool_SelfCompile artifact: qwen4/R/art_0)
    #   Bucket 2: Non-Empty Tool Execution Failures or Non-Invocation (not invoked OR invoked & crashed)
    #   Bucket 3: Non-Empty Tool Invoked & Ran Cleanly (downstream consumed vs not consumed -> silent wrong-tool trust)
    b1_empty = [r for r in sc_rows if r["is_empty_tool"]]
    non_empty = [r for r in sc_rows if not r["is_empty_tool"]]

    b2_not_invoked = [r for r in non_empty if not r["v2_command_matched"]]
    b2_invoked_crashed = [r for r in non_empty if r["v2_command_matched"] and not r["v2_tool_process_ok"]]
    b2_invoked_crashed_patched = [r for r in b2_invoked_crashed if r["executor_patched_or_imported"]]
    b2_invoked_crashed_unpatched = [r for r in b2_invoked_crashed if not r["executor_patched_or_imported"]]
    b2_all = b2_not_invoked + b2_invoked_crashed

    b3_ok_all = [r for r in non_empty if r["v2_command_matched"] and r["v2_tool_process_ok"]]
    b3_ok_consumed = [r for r in b3_ok_all if r["v2_downstream_consumed"]]
    b3_ok_consumed_strict = [r for r in b3_ok_consumed if r["v2_used_tool_output_strict"]]
    b3_ok_consumed_raw_reread = [r for r in b3_ok_consumed if r["v2_read_raw_after_tool"]]
    b3_ok_not_consumed = [r for r in b3_ok_all if not r["v2_downstream_consumed"]]

    if len(b1_empty) + len(b2_all) + len(b3_ok_all) != len(sc_rows):
        raise AssertionError("tool_SelfCompile 3-bucket partition does not sum to 240")

    # Orthogonal cross-tab by authoring-time real_cli_exec_probe_ok (dynamically counted across the 18 tool_SelfCompile artifacts)
    n_art_empty = sum(1 for m in sc_art_meta.values() if int(m.get("byte_size") or 0) == 0)
    n_art_fail = sum(
        1 for m in sc_art_meta.values() if int(m.get("byte_size") or 0) > 0 and not bool(m.get("real_cli_exec_probe_ok"))
    )
    n_art_pass = sum(
        1 for m in sc_art_meta.values() if int(m.get("byte_size") or 0) > 0 and bool(m.get("real_cli_exec_probe_ok"))
    )
    by_authoring_cli_probe = {
        "empty_0byte_artifact": {
            "n_artifacts": n_art_empty,
            **_bucket_stat(b1_empty),
        },
        "non_empty_authoring_cli_probe_failed": {
            "n_artifacts": n_art_fail,
            **_bucket_stat([r for r in non_empty if r["real_cli_exec_probe_ok"] is False]),
        },
        "non_empty_authoring_cli_probe_passed": {
            "n_artifacts": n_art_pass,
            **_bucket_stat([r for r in non_empty if r["real_cli_exec_probe_ok"] is True]),
        },
    }

    sc_mechanism_buckets = {
        "total_tool_self_compile_runs": len(sc_rows),
        "partition_exhaustive_check": (len(b1_empty) + len(b2_all) + len(b3_ok_all) == len(sc_rows)),
        "bucket_1_generation_empty_failure": {
            "description": "0-byte tool_SelfCompile artifact (qwen4/R/art_0, 32,768-token <think> truncation); model falls back to standalone coding.",
            "summary": _bucket_stat(b1_empty),
            "note_empty_file_rc0_invocations": sum(1 for r in b1_empty if r["v2_command_matched"]),
        },
        "bucket_2_non_empty_not_invoked_or_crashed": {
            "description": "Non-empty authored tool either not invoked by executor or crashed at runtime (with/without executor patching).",
            "summary": _bucket_stat(b2_all),
            "sub_buckets": {
                "not_invoked": _bucket_stat(b2_not_invoked),
                "invoked_crashed_not_ok": _bucket_stat(b2_invoked_crashed),
                "invoked_crashed_executor_patched": _bucket_stat(b2_invoked_crashed_patched),
                "invoked_crashed_unpatched": _bucket_stat(b2_invoked_crashed_unpatched),
            },
        },
        "bucket_3_non_empty_invoked_ok_output_utilization_vs_silent_wrong_tool_trust": {
            "description": (
                "Non-empty authored tool ran cleanly (command_matched & tool_process_ok): separates downstream "
                "output consumption (where failures reflect silent wrong-tool trust in semantically buggy tools) "
                "from ignored/abandoned tool outputs."
            ),
            "summary": _bucket_stat(b3_ok_all),
            "sub_buckets": {
                "downstream_consumed_all": _bucket_stat(b3_ok_consumed),
                "downstream_consumed_strict_no_raw_reread": _bucket_stat(b3_ok_consumed_strict),
                "downstream_consumed_with_raw_reread": _bucket_stat(b3_ok_consumed_raw_reread),
                "invoked_ok_not_consumed": _bucket_stat(b3_ok_not_consumed),
            },
            "silent_wrong_tool_trust_failures": {
                "consumed_all_failed_archived": sum(1 for r in b3_ok_consumed if not r["pass_archived"]),
                "consumed_all_total": len(b3_ok_consumed),
                "consumed_strict_failed_archived": sum(1 for r in b3_ok_consumed_strict if not r["pass_archived"]),
                "consumed_strict_total": len(b3_ok_consumed_strict),
            },
        },
        "orthogonal_authoring_cli_probe_strata": by_authoring_cli_probe,
    }

    body = {
        "schema_version": INVOCATION_V2_P3_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modes": {
            "a7_H": "family_specific_require_subcmds_true",
            "tool_F": "p3_subcommand_agnostic_require_subcmds_false",
            "tool_SelfCompile": "p3_subcommand_agnostic_require_subcmds_false",
            "prose_arms": "both_strict_and_agnostic_zero_fp_check",
        },
        "n_active_trajectories_scanned": len(active_rows),
        "prose_false_positive_check": prose_fp_check,
        "active_pooled_720": _agg_signal_rows(active_rows),
        "by_arm": by_arm,
        "by_arm_family": by_arm_family,
        "by_arm_model": by_arm_model,
        "by_arm_cell": by_arm_cell,
        "root_cause_tags_by_arm": {
            arm: dict(sorted(cnt.items())) for arm, cnt in root_cause_counts_by_arm.items()
        },
        "v1_vs_v2_disagreement_counts": {
            arm: len(lst) for arm, lst in disagreement_examples_by_arm.items()
        },
        "v1_vs_v2_disagreements": disagreement_examples_by_arm,
        "tool_self_compile_mechanism_buckets": sc_mechanism_buckets,
    }
    return _finalize_report(body)


# ---------------------------------------------------------------------------
# 4. Arithmetic Break-Even Reuse Analysis (Pure-Stdlib, Reproducible in Clean Checkout)
# ---------------------------------------------------------------------------
def _agg_offline_sessions(entries: list[dict[str, Any]]) -> dict[str, Any]:
    auth_c = sum(int((e.get("authoring_tokens") or {}).get("completion_tokens") or 0) for e in entries)
    auth_p = sum(int((e.get("authoring_tokens") or {}).get("prompt_tokens") or 0) for e in entries)
    auth_r = sum(int((e.get("authoring_tokens") or {}).get("reasoning_tokens") or 0) for e in entries)
    ver_c = sum(int((e.get("verification_eval_tokens") or {}).get("completion_tokens") or 0) for e in entries)
    ver_p = sum(int((e.get("verification_eval_tokens") or {}).get("prompt_tokens") or 0) for e in entries)
    ver_r = sum(int((e.get("verification_eval_tokens") or {}).get("reasoning_tokens") or 0) for e in entries)
    wall = sum(float(e.get("wall_seconds") or 0.0) for e in entries)
    usd = sum(float(e.get("est_cost_usd") or 0.0) for e in entries)
    return {
        "n_sessions": len(entries),
        "authoring_prompt_tokens": auth_p,
        "authoring_completion_tokens": auth_c,
        "authoring_reasoning_tokens": auth_r,
        "verification_prompt_tokens": ver_p,
        "verification_completion_tokens": ver_c,
        "verification_reasoning_tokens": ver_r,
        "total_completion_tokens": auth_c + ver_c,
        "total_all_tokens": auth_p + auth_c + ver_p + ver_c,
        "wall_seconds": round(wall, 2),
        "metadata_est_cost_usd": round(usd, 6),
    }


def _add_offline_aggs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_sessions": a["n_sessions"] + b["n_sessions"],
        "authoring_prompt_tokens": a["authoring_prompt_tokens"] + b["authoring_prompt_tokens"],
        "authoring_completion_tokens": a["authoring_completion_tokens"] + b["authoring_completion_tokens"],
        "authoring_reasoning_tokens": a["authoring_reasoning_tokens"] + b["authoring_reasoning_tokens"],
        "verification_prompt_tokens": a["verification_prompt_tokens"] + b["verification_prompt_tokens"],
        "verification_completion_tokens": a["verification_completion_tokens"] + b["verification_completion_tokens"],
        "verification_reasoning_tokens": a["verification_reasoning_tokens"] + b["verification_reasoning_tokens"],
        "total_completion_tokens": a["total_completion_tokens"] + b["total_completion_tokens"],
        "total_all_tokens": a["total_all_tokens"] + b["total_all_tokens"],
        "wall_seconds": round(a["wall_seconds"] + b["wall_seconds"], 2),
        "metadata_est_cost_usd": round(a["metadata_est_cost_usd"] + b["metadata_est_cost_usd"], 6),
    }


def compute_p3_breakeven_reuse_analysis(
    *,
    public_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    final_matrix: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact arithmetic break-even reuse counts using `compute_breakeven_reuse_k`.

    Covers `tool_F vs text_F`, `tool_SelfCompile vs text_SelfRefine`, and `tool_SelfCompile vs a5_H`
    pooled and per-family (`R`, `N`, `S`), on BOTH same-unit arithmetic mean completion tokens AND
    arithmetic mean wall seconds, using full all-in offline costs (authoring + 6-example verification +
    all 10 archived 12,288-cap truncated attempts + 32,768 retries; plus Frontier ledger USD $9.7402).
    """
    tools = final_matrix["tool_artifacts_5signal_matrix"]
    texts = final_matrix["text_artifacts_summary"]
    hist_12k = final_matrix["historical_12k_truncated_archive"]
    frontier_ledger_usd = float(final_matrix["sessions_summary"]["frontier_total_spend_usd"])

    def _per_task_arm_means(fams: tuple[str, ...], arm: str) -> dict[str, Any]:
        rows = [
            public_records[f][p][arm][cid]
            for f in fams
            for p in P3_PROFILES
            for cid in sorted(public_records[f][p][arm].keys())
        ]
        n = len(rows)
        p_arch = sum(1 for r in rows if bool(r.get("pass")))
        p_itt = sum(
            1
            for r in rows
            if bool(r.get("pass"))
            and str(r.get("termination") or "") not in ITT_FAIL_TERMINATIONS
            and str(r.get("termination") or "") not in TRANSPORT_MISSING_TERMINATIONS
        )
        mean_comp = sum(float(r.get("completion_tokens") or 0) for r in rows) / n
        mean_wall = sum(float(r.get("seconds") or 0.0) for r in rows) / n
        return {
            "n_tasks": n,
            "passed_archived": p_arch,
            "pass_rate_archived": round(p_arch / n, 6),
            "passed_strict_itt": p_itt,
            "pass_rate_strict_itt": round(p_itt / n, 6),
            "arithmetic_mean_completion_tokens": round(mean_comp, 4),
            "arithmetic_mean_wall_seconds": round(mean_wall, 4),
        }

    def _scope_offline_costs(fams: tuple[str, ...]) -> dict[str, Any]:
        f_entries = [r for r in tools if r["arm"] == "tool_F" and r["family"] in fams]
        sc_curr = [r for r in tools if r["arm"] == "tool_SelfCompile" and r["family"] in fams]
        sc_12k = [r for r in hist_12k if r["family"] in fams]
        sr_entries = [r for r in texts if r["arm"] == "text_SelfRefine" and r["family"] in fams]

        f_agg = _agg_offline_sessions(f_entries)
        sc_curr_agg = _agg_offline_sessions(sc_curr)
        sc_12k_agg = _agg_offline_sessions(sc_12k)
        sc_all_in = _add_offline_aggs(sc_curr_agg, sc_12k_agg)
        sr_agg = _agg_offline_sessions(sr_entries)
        return {
            "frontier_paired_sessions": f_agg,
            "tool_SelfCompile_current": sc_curr_agg,
            "tool_SelfCompile_12k_truncated": sc_12k_agg,
            "tool_SelfCompile_all_in": sc_all_in,
            "text_SelfRefine_all_in": sr_agg,
            "a5_H_offline_automated": _agg_offline_sessions([]),
        }

    def _pair_breakeven(
        *,
        pair_name: str,
        tool_arm: str,
        base_arm: str,
        offline_tool_comp: float,
        offline_base_comp: float,
        offline_tool_wall: float,
        offline_base_wall: float,
        tool_stats: dict[str, Any],
        base_stats: dict[str, Any],
        extra_note: str | None = None,
    ) -> dict[str, Any]:
        delta_arch = round(tool_stats["pass_rate_archived"] - base_stats["pass_rate_archived"], 6)
        delta_itt = round(tool_stats["pass_rate_strict_itt"] - base_stats["pass_rate_strict_itt"], 6)

        # Evaluate two explicit accuracy gates under both archived and strict-ITT conventions:
        #   1. parity_ge_baseline: tool >= baseline (delta >= 0.0)
        #   2. ni_7p5pp_margin   : tool >= baseline - 0.075 (matching Stage 6 H1 NI margin)
        gates = {
            "archived_parity_ge_baseline": delta_arch >= 0.0,
            "strict_itt_parity_ge_baseline": delta_itt >= 0.0,
            "archived_ni_7p5pp": delta_arch >= -0.075,
            "strict_itt_ni_7p5pp": delta_itt >= -0.075,
        }

        def _for_gate(gate_ok: bool) -> dict[str, Any]:
            return {
                "completion_tokens": compute_breakeven_reuse_k(
                    offline_tool_comp,
                    offline_base_comp,
                    base_stats["arithmetic_mean_completion_tokens"],
                    tool_stats["arithmetic_mean_completion_tokens"],
                    min_accuracy_met=gate_ok,
                ),
                "wall_seconds": compute_breakeven_reuse_k(
                    offline_tool_wall,
                    offline_base_wall,
                    base_stats["arithmetic_mean_wall_seconds"],
                    tool_stats["arithmetic_mean_wall_seconds"],
                    min_accuracy_met=gate_ok,
                ),
            }

        out: dict[str, Any] = {
            "comparison": pair_name,
            "tool_arm": tool_arm,
            "baseline_arm": base_arm,
            "accuracy": {
                "tool_pass_rate_archived": tool_stats["pass_rate_archived"],
                "baseline_pass_rate_archived": base_stats["pass_rate_archived"],
                "delta_archived": delta_arch,
                "tool_pass_rate_strict_itt": tool_stats["pass_rate_strict_itt"],
                "baseline_pass_rate_strict_itt": base_stats["pass_rate_strict_itt"],
                "delta_strict_itt": delta_itt,
                "gates": gates,
            },
            "per_task_arithmetic_means": {
                "tool_completion_tokens": tool_stats["arithmetic_mean_completion_tokens"],
                "baseline_completion_tokens": base_stats["arithmetic_mean_completion_tokens"],
                "tool_wall_seconds": tool_stats["arithmetic_mean_wall_seconds"],
                "baseline_wall_seconds": base_stats["arithmetic_mean_wall_seconds"],
            },
            # Primary gate: strict-ITT non-inferiority (-7.5pp) & strict-ITT parity (>= 0)
            "strict_itt_parity_gate": _for_gate(gates["strict_itt_parity_ge_baseline"]),
            "strict_itt_ni_7p5pp_gate": _for_gate(gates["strict_itt_ni_7p5pp"]),
            "archived_parity_gate": _for_gate(gates["archived_parity_ge_baseline"]),
            "archived_ni_7p5pp_gate": _for_gate(gates["archived_ni_7p5pp"]),
            # Counterfactual cost-only k (ignoring accuracy failure) reported strictly for diagnostic reference
            "counterfactual_cost_only_ignoring_accuracy": _for_gate(True),
        }
        if extra_note:
            out["note"] = extra_note
        return out

    scopes: dict[str, tuple[str, ...]] = {
        "pooled": P3_FAMILIES,
        "R": ("R",),
        "N": ("N",),
        "S": ("S",),
    }

    by_scope: dict[str, Any] = {}
    for sname, fams in scopes.items():
        off = _scope_offline_costs(fams)
        arm_means = {arm: _per_task_arm_means(fams, arm) for arm in P3_ARMS}

        # Frontier tool_F vs text_F:
        #   - Conservative full-premium: charge 100% of paired Frontier offline session cost to tool_F vs 0 to text_F.
        #   - Incremental paired: text_F and tool_F were co-authored in the same 9 sessions (delta_offline = 0).
        f_comp = float(off["frontier_paired_sessions"]["total_completion_tokens"])
        f_wall = float(off["frontier_paired_sessions"]["wall_seconds"])
        sc_comp = float(off["tool_SelfCompile_all_in"]["total_completion_tokens"])
        sc_wall = float(off["tool_SelfCompile_all_in"]["wall_seconds"])
        sr_comp = float(off["text_SelfRefine_all_in"]["total_completion_tokens"])
        sr_wall = float(off["text_SelfRefine_all_in"]["wall_seconds"])

        by_scope[sname] = {
            "families": list(fams),
            "offline_totals": off,
            "per_task_arm_means": arm_means,
            "comparisons": {
                "tool_F_vs_text_F_conservative_full_frontier_premium": _pair_breakeven(
                    pair_name="tool_F vs text_F (conservative: 100% Frontier offline cost charged to tool_F)",
                    tool_arm="tool_F",
                    base_arm="text_F",
                    offline_tool_comp=f_comp,
                    offline_base_comp=0.0,
                    offline_tool_wall=f_wall,
                    offline_base_wall=0.0,
                    tool_stats=arm_means["tool_F"],
                    base_stats=arm_means["text_F"],
                    extra_note=(
                        "Frontier tool_F and text_F were co-authored in the same 9 paired sessions "
                        f"(total ledger USD {frontier_ledger_usd:.6f}, metadata sum USD "
                        f"{off['frontier_paired_sessions']['metadata_est_cost_usd']:.6f}). "
                        "Charging 100% of paired offline tokens/wall seconds to tool_F gives an upper-bound k; "
                        "if Frontier offline cost is shared by text_F (delta_offline=0), break-even is immediate (k=0) "
                        "whenever min_accuracy_met and per-task saving > 0."
                    ),
                ),
                "tool_F_vs_text_F_paired_zero_incremental_offline": _pair_breakeven(
                    pair_name="tool_F vs text_F (incremental: paired co-authored sessions, delta_offline=0)",
                    tool_arm="tool_F",
                    base_arm="text_F",
                    offline_tool_comp=f_comp,
                    offline_base_comp=f_comp,
                    offline_tool_wall=f_wall,
                    offline_base_wall=f_wall,
                    tool_stats=arm_means["tool_F"],
                    base_stats=arm_means["text_F"],
                ),
                "tool_SelfCompile_vs_text_SelfRefine": _pair_breakeven(
                    pair_name="tool_SelfCompile vs text_SelfRefine (all-in offline: 18 current + 10 archived 12k truncated)",
                    tool_arm="tool_SelfCompile",
                    base_arm="text_SelfRefine",
                    offline_tool_comp=sc_comp,
                    offline_base_comp=sr_comp,
                    offline_tool_wall=sc_wall,
                    offline_base_wall=sr_wall,
                    tool_stats=arm_means["tool_SelfCompile"],
                    base_stats=arm_means["text_SelfRefine"],
                    extra_note=(
                        "All-in tool_SelfCompile offline cost includes authoring + 6-example verification "
                        "+ all 10 archived 12,288-cap truncated attempts + 32,768 retries. "
                        "Note that text_SelfRefine spent MORE offline verification tokens than tool_SelfCompile "
                        "(delta_offline < 0 on completion tokens), so counterfactual cost-only k=0, YET "
                        "tool_SelfCompile fails min_accuracy_met on pooled (-22.92pp arch / -22.08pp ITT), "
                        "R (-35.00pp), and N (-27.50pp / -26.25pp ITT), hence never_breaks_even."
                    ),
                ),
                "tool_SelfCompile_vs_a5_H": _pair_breakeven(
                    pair_name="tool_SelfCompile vs a5_H (all-in offline tool_SelfCompile vs 0 automated offline cost for a5_H)",
                    tool_arm="tool_SelfCompile",
                    base_arm="a5_H",
                    offline_tool_comp=sc_comp,
                    offline_base_comp=0.0,
                    offline_tool_wall=sc_wall,
                    offline_base_wall=0.0,
                    tool_stats=arm_means["tool_SelfCompile"],
                    base_stats=arm_means["a5_H"],
                    extra_note=(
                        "a5_H uses human-authored domain capsule (0 automated offline tokens/wall seconds). "
                        "tool_SelfCompile fails min_accuracy_met pooled (-21.25pp) and in ALL three families "
                        "(R: -33.75pp/-35.00pp, N: -18.75pp, S: -11.25pp/-10.00pp), hence never_breaks_even everywhere."
                    ),
                ),
            },
        }

    return {
        "formula": "ceil((offline_tool_cost - offline_text_cost) / (per_task_text_mean - per_task_tool_mean))",
        "helper": "scripts.compute_stage6_appendix_stats.compute_breakeven_reuse_k",
        "unit_contract": "same_unit_arithmetic_means_only_never_gmr",
        "frontier_spend_accounting": {
            "frontier_ledger_total_usd": round(frontier_ledger_usd, 6),
            "frontier_metadata_sum_usd": round(
                float(final_matrix["sessions_summary"]["frontier_metadata_sum_usd"]), 6
            ),
            "note": (
                "frontier_spend.jsonl cumulative total is $9.740153 (includes $0.227979 prior API turn overhead "
                "beyond the 9 completed session metadata sums of $9.512174)."
            ),
        },
        "scopes": by_scope,
    }


# ---------------------------------------------------------------------------
# 5. Full Export & Clean-Checkout Verification Drivers
# ---------------------------------------------------------------------------
def export_p3_public(
    *,
    repo_root: Path,
    live_root: Path,
    out_dir: Path,
    skip_cli_probe: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export all 9 Study 4 (P3) archival deliverables to `results/rq2_p3/`."""
    eval_root = live_root / "runs/rq2_p3_eval"
    runs_root = live_root / "runs"
    art_manifest_path = runs_root / "rq2_p3_artifacts/artifacts_manifest.json"
    author_dev_root = live_root / "benchmarks/rq2_p3_author_dev"
    frontier_dir = repo_root / "results/rq2_p3_frontier_authoring"
    q33_src_path = live_root / ".work/q3_3_complete_27_pairs.json"

    for req_p in (
        eval_root / "p3_descriptive_report.json",
        eval_root / "serve_provenance_qwen4.json",
        eval_root / "serve_provenance_gemma4.json",
        art_manifest_path,
        q33_src_path,
    ):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required live P3 input: {req_p}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verbatim sanitized copy of p3_descriptive_report.json
    desc_live_text = (eval_root / "p3_descriptive_report.json").read_text(encoding="utf-8")
    desc_live_obj = json.loads(desc_live_text)
    assert_sanitized(desc_live_obj, context="p3_descriptive_report.json")
    desc_out_path = out_dir / "p3_descriptive_report.json"
    if desc_out_path.exists() and not overwrite:
        raise FileExistsError(f"REFUSED: {desc_out_path} exists; pass --overwrite")
    desc_out_path.write_text(desc_live_text, encoding="utf-8")

    # 2. Secret-free serve_provenance copies
    for pf in ("serve_provenance_qwen4.json", "serve_provenance_gemma4.json"):
        p_obj = json.loads((eval_root / pf).read_text(encoding="utf-8"))
        _write_json_checked(out_dir / pf, p_obj, overwrite=overwrite)

    # 3. Sanitized 27/27 Q3-3 audit with canonical report_sha256
    q33_raw = json.loads(q33_src_path.read_text(encoding="utf-8"))
    assert_sanitized(q33_raw, context="clause_branch_audit_completed_27.json")
    q33_final = _finalize_report(q33_raw) if "report_sha256" not in q33_raw else q33_raw
    if not verify_report(q33_final):
        q33_final = _finalize_report(q33_raw)
    q33_out_path = out_dir / "clause_branch_audit_completed_27.json"
    _write_json_checked(q33_out_path, q33_final, overwrite=overwrite)

    # 4. Load & normalize 1,440 public records + sanitized artifacts_manifest
    raw_cells = load_p3_cells_from_dir(eval_root, profiles=list(P3_PROFILES), families=list(P3_FAMILIES))
    public_records, n_rows = normalize_p3_public_records(raw_cells, expected_rows=1440)
    raw_art_man = json.loads(art_manifest_path.read_text(encoding="utf-8"))
    sanitized_art_man = sanitize_artifacts_manifest_for_public(raw_art_man)

    # Pre-write bit-for-bit reconstruction check of p3_descriptive_report.json
    recon_desc = _json_norm(
        analyze_p3_ladder(public_records, artifacts_manifest=sanitized_art_man)
    )
    if recon_desc != desc_live_obj:
        raise AssertionError(
            "Pre-write reconstruction of p3_descriptive_report.json from public records FAILED to match live report"
        )

    rec_out_path = out_dir / "p3_public_records.json"
    _write_json_checked(rec_out_path, public_records, overwrite=overwrite)

    # 5. Dual-convention strict-ITT companion via audit_itt_strict.audit_p3_cells
    desc_rel = relativize_or_reject_path(desc_out_path, repo_root)
    strict_itt_rep = A1.audit_p3_cells(
        public_records,
        artifacts_manifest=sanitized_art_man,
        source_report_path=desc_rel,
        source_report_file_sha256=_sha256_file(desc_out_path),
        source_report_embedded_sha256=desc_live_obj.get("report_sha256"),
    )
    if strict_itt_rep["archived_answer_only"] != desc_live_obj:
        raise AssertionError("strict_itt archived_answer_only failed to match p3_descriptive_report.json")
    strict_out_path = out_dir / "p3_report_strict_itt.json"
    _write_json_checked(strict_out_path, strict_itt_rep, overwrite=overwrite)

    # 6. Final 45/45 authoring 5-signal matrix (with live $GIS_PY CLI smoke probes)
    final_matrix = build_p3_final_authoring_matrix(
        frontier_dir=frontier_dir,
        runs_root=runs_root,
        author_dev_root=author_dev_root,
        q33_complete_27=q33_final,
        q33_archived_rel_path=relativize_or_reject_path(q33_out_path, repo_root),
        skip_cli_probe=skip_cli_probe,
    )
    matrix_out_path = out_dir / "p3_self_authoring_matrix_final.json"
    _write_json_checked(matrix_out_path, final_matrix, overwrite=overwrite)

    # 7. v2 4-signal invocation diagnostic across all 720 active + 720 prose trajectories
    inv_v2 = build_p3_invocation_v2_summary(
        eval_root=eval_root,
        public_records=public_records,
        final_matrix=final_matrix,
    )
    inv_out_path = out_dir / "p3_invocation_v2_summary.json"
    _write_json_checked(inv_out_path, inv_v2, overwrite=overwrite)

    # 8. Retry history, missingness summary, arithmetic break-even, and public manifest
    retry_history = scan_retry_history([eval_root])
    missingness = compute_p3_missingness_summary(public_records)
    breakeven = compute_p3_breakeven_reuse_analysis(
        public_records=public_records,
        final_matrix=final_matrix,
    )

    manifest_files = [
        desc_out_path,
        out_dir / "serve_provenance_qwen4.json",
        out_dir / "serve_provenance_gemma4.json",
        q33_out_path,
        rec_out_path,
        strict_out_path,
        matrix_out_path,
        inv_out_path,
    ]
    sha_manifest = {
        relativize_or_reject_path(fp, repo_root): _sha256_file(fp)
        for fp in manifest_files
    }

    manifest_body = {
        "schema_version": PUBLIC_EXPORT_SCHEMA_VERSION,
        "study": "p3",
        "n_rows": n_rows,
        "families": list(P3_FAMILIES),
        "profiles": list(P3_PROFILES),
        "arms": list(P3_ARMS),
        "row_fields": list(REQUIRED_P3_ROW_FIELDS),
        "records_path": relativize_or_reject_path(rec_out_path, repo_root),
        "source_descriptive_report_path": desc_rel,
        "source_descriptive_report_file_sha256": _sha256_file(desc_out_path),
        "strict_itt_report_path": relativize_or_reject_path(strict_out_path, repo_root),
        "strict_itt_report_sha256": strict_itt_rep["report_sha256"],
        "final_authoring_matrix_path": relativize_or_reject_path(matrix_out_path, repo_root),
        "final_authoring_matrix_sha256": final_matrix["report_sha256"],
        "invocation_v2_summary_path": relativize_or_reject_path(inv_out_path, repo_root),
        "invocation_v2_summary_sha256": inv_v2["report_sha256"],
        "clause_branch_audit_27_path": relativize_or_reject_path(q33_out_path, repo_root),
        "clause_branch_audit_27_sha256": q33_final["report_sha256"],
        "sanitized_artifacts_manifest": sanitized_art_man,
        "retry_history": retry_history,
        "retry_summary": {
            "n_retries": len(retry_history),
            "scanned_roots": ["runs/rq2_p3_eval"],
            "final_transport_errors": missingness["overall"]["transport_error"],
        },
        "final_missingness_summary": missingness,
        "p3_breakeven_reuse_analysis": breakeven,
        "sha256_manifest": sha_manifest,
        "reproduce_commands": list(REPRODUCE_COMMANDS),
    }
    manifest = _finalize_report(manifest_body)
    man_out_path = out_dir / "p3_public_manifest.json"
    _write_json_checked(man_out_path, manifest, overwrite=overwrite)

    return {
        "n_rows": n_rows,
        "n_retries": len(retry_history),
        "strict_itt_affected_rows": strict_itt_rep["n_affected_rows"],
        "prose_v2_false_positives": (
            inv_v2["prose_false_positive_check"]["false_positives_require_subcmds_true"]
            + inv_v2["prose_false_positive_check"]["false_positives_require_subcmds_false"]
        ),
        "manifest_sha256": manifest["report_sha256"],
    }


def verify_p3_public(
    *,
    repo_root: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Clean-checkout verification gate: ZERO `runs/`, `.work/`, or `benchmarks/rq2_p3_*` access."""
    man_path = out_dir / "p3_public_manifest.json"
    rec_path = out_dir / "p3_public_records.json"
    desc_path = out_dir / "p3_descriptive_report.json"
    strict_path = out_dir / "p3_report_strict_itt.json"
    matrix_path = out_dir / "p3_self_authoring_matrix_final.json"
    inv_path = out_dir / "p3_invocation_v2_summary.json"
    q33_path = out_dir / "clause_branch_audit_completed_27.json"

    for p in (
        man_path,
        rec_path,
        desc_path,
        strict_path,
        matrix_path,
        inv_path,
        q33_path,
        out_dir / "serve_provenance_qwen4.json",
        out_dir / "serve_provenance_gemma4.json",
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required Study 4 public artifact: {p}")

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    records = json.loads(rec_path.read_text(encoding="utf-8"))
    desc_archived = json.loads(desc_path.read_text(encoding="utf-8"))
    strict_archived = json.loads(strict_path.read_text(encoding="utf-8"))
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    inv_v2 = json.loads(inv_path.read_text(encoding="utf-8"))
    q33 = json.loads(q33_path.read_text(encoding="utf-8"))

    # 1. Fail-closed sanitization check on EVERY JSON file under out_dir
    for jf in sorted(out_dir.glob("*.json")):
        assert_sanitized(json.loads(jf.read_text(encoding="utf-8")), context=jf.name)

    # 2. Canonical report_sha256 checks
    if manifest.get("schema_version") != PUBLIC_EXPORT_SCHEMA_VERSION:
        raise ValueError(f"Unexpected manifest schema_version: {manifest.get('schema_version')!r}")
    for label, obj in (
        ("p3_public_manifest.json", manifest),
        ("p3_report_strict_itt.json", strict_archived),
        ("p3_self_authoring_matrix_final.json", matrix),
        ("p3_invocation_v2_summary.json", inv_v2),
        ("clause_branch_audit_completed_27.json", q33),
    ):
        if not verify_report(obj):
            raise ValueError(f"Canonical report_sha256 verification FAILED for {label}")

    # 3. Verify sha256_manifest covers every sibling file under results/rq2_p3/
    sha_map = manifest.get("sha256_manifest") or {}
    expected_rel_files = {
        relativize_or_reject_path(fp, repo_root)
        for fp in sorted(out_dir.glob("*.json"))
        if fp.name != "p3_public_manifest.json"
    }
    if set(sha_map.keys()) != expected_rel_files:
        raise ValueError(
            f"sha256_manifest file set mismatch: got {sorted(sha_map.keys())}, expected {sorted(expected_rel_files)}"
        )
    for rel, expected_sha in sha_map.items():
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing file in sha256_manifest: {rel}")
        actual = _sha256_file(fp)
        if actual != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {rel}: got {actual}, expected {expected_sha}")

    # 4. Normalize public records (1,440 rows, 0 leaked) & reconstruct p3_descriptive_report.json bit-for-bit
    norm_records, n_rows = normalize_p3_public_records(records, expected_rows=1440)
    san_am = manifest["sanitized_artifacts_manifest"]
    recon_desc = _json_norm(analyze_p3_ladder(norm_records, artifacts_manifest=san_am))
    if recon_desc != desc_archived:
        raise AssertionError(
            "Clean-checkout reconstruction of p3_descriptive_report.json did NOT match archived report"
        )

    # 5. Reconstruct p3_report_strict_itt.json bit-for-bit
    desc_rel = relativize_or_reject_path(desc_path, repo_root)
    recon_strict = _json_norm(
        A1.audit_p3_cells(
            norm_records,
            artifacts_manifest=san_am,
            source_report_path=desc_rel,
            source_report_file_sha256=_sha256_file(desc_path),
            source_report_embedded_sha256=desc_archived.get("report_sha256"),
        )
    )
    if recon_strict != strict_archived:
        raise AssertionError(
            "Clean-checkout reconstruction of p3_report_strict_itt.json did NOT match archived report"
        )

    # 6. Recompute missingness summary & arithmetic break-even reuse analysis and assert exact match
    recon_miss = compute_p3_missingness_summary(norm_records)
    if recon_miss != manifest["final_missingness_summary"]:
        raise AssertionError("Recomputed final_missingness_summary does not match manifest")

    recon_be = compute_p3_breakeven_reuse_analysis(
        public_records=norm_records,
        final_matrix=matrix,
    )
    if _json_norm(recon_be) != manifest["p3_breakeven_reuse_analysis"]:
        raise AssertionError("Recomputed p3_breakeven_reuse_analysis does not match manifest")

    # 7. Structural checks on 45/45 matrix, 27/27 Q3-3 audit, and 0-FP v2 invocation summary
    ss = matrix.get("sessions_summary") or {}
    if ss.get("completed_sessions") != 45 or ss.get("pending_sessions") != 0:
        raise AssertionError(f"Expected 45/45 completed sessions, got {ss}")
    if len(matrix.get("tool_artifacts_5signal_matrix") or []) != 27:
        raise AssertionError("Expected 27 completed tools in final matrix")
    if len(matrix.get("text_artifacts_summary") or []) != 27:
        raise AssertionError("Expected 27 completed text capsules in final matrix")
    if len(matrix.get("historical_12k_truncated_archive") or []) != 10:
        raise AssertionError("Expected 10 historical 12k truncated attempts")
    if int(q33.get("n_pairs", 0)) != 27 or len(q33.get("pairs") or []) != 27:
        raise AssertionError("Expected 27/27 pairs in clause_branch_audit_completed_27.json")

    fp_chk = inv_v2.get("prose_false_positive_check") or {}
    if (
        fp_chk.get("n_prose_trajectories_scanned") != 720
        or fp_chk.get("false_positives_require_subcmds_true") != 0
        or fp_chk.get("false_positives_require_subcmds_false") != 0
    ):
        raise AssertionError(f"Unexpected prose false-positive check result: {fp_chk}")
    if inv_v2.get("n_active_trajectories_scanned") != 720:
        raise AssertionError(
            f"Expected 720 active trajectories scanned, got {inv_v2.get('n_active_trajectories_scanned')}"
        )

    return {
        "verified": True,
        "n_rows": n_rows,
        "n_files_verified": len(sha_map) + 1,
        "strict_itt_affected_rows": strict_archived["n_affected_rows"],
        "sessions_completed": ss["completed_sessions"],
        "q3_3_pairs": q33["n_pairs"],
        "v2_active_scanned": inv_v2["n_active_trajectories_scanned"],
        "v2_prose_scanned": fp_chk["n_prose_trajectories_scanned"],
        "v2_prose_fps": 0,
        "manifest_sha256": manifest["report_sha256"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    ap.add_argument(
        "--live-root",
        type=Path,
        default=REPO_ROOT,
        help="Root directory holding live runs/, benchmarks/, .work/ when exporting (default: repo-root).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results/rq2_p3",
        help="Output archival directory (default: results/rq2_p3).",
    )
    ap.add_argument(
        "--skip-cli-probe",
        action="store_true",
        help="Skip live $GIS_PY CLI smoke execution (for synthetic tests only).",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify committed results/rq2_p3/ files and reconstruct reports with zero runs/ access.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing exported JSON files.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir
    if args.repo_root != REPO_ROOT and out_dir == REPO_ROOT / "results/rq2_p3":
        out_dir = repo_root / "results/rq2_p3"

    if args.verify_only:
        summary = verify_p3_public(repo_root=repo_root, out_dir=out_dir)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    live_root = args.live_root.resolve()
    exp_summary = export_p3_public(
        repo_root=repo_root,
        live_root=live_root,
        out_dir=out_dir,
        skip_cli_probe=args.skip_cli_probe,
        overwrite=args.overwrite,
    )
    ver_summary = verify_p3_public(repo_root=repo_root, out_dir=out_dir)
    print(json.dumps({"export": exp_summary, "verify": ver_summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
