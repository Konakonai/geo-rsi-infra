#!/usr/bin/env python3
"""Blinded 40-caller stratified sampler for P2a R manual telemetry audit (A4).

Samples 40 trajectories (10 per `(model, arm)` cell across the 223 P2a `R`
v1 U v2 active-tool callers, stratified proportionally across `h1/h2/h3` via
largest-remainder rounding with `min >= 1` per non-empty stratum) using a fixed
seed (`20261222`), and writes:
  1. A strictly blinded audit packet (default `.work/p2a_manual_audit_40_blinded.json`)
     with zero model/arm/case/pass/telemetry/cost-footer/prompt-cue leakage.
  2. A sealed keyfile (default `.work/p2a_manual_audit_40_key.json`) mapping
     `BLIND_01..BLIND_40` back to ground-truth metadata and v1/v2 telemetry.

Plain stdlib-only imports (safe under bare host `python3 -B`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_invocation_v2 import annotate_attempt_invocation_v2
from scripts.audit_itt_strict import ITT_FAIL_TERMINATIONS

BLINDED_SCHEMA_VERSION = "p2a-manual-audit-40-blinded-v1"
KEY_SCHEMA_VERSION = "p2a-manual-audit-40-key-v1"
DEFAULT_SEED = 20261222
DEFAULT_PER_CELL = 10
MODELS: tuple[str, ...] = ("qwen4", "gemma4")
ARMS: tuple[str, ...] = ("a7_active", "a7_tf")
STRATA: tuple[str, ...] = ("h1", "h2", "h3")

# Strip runtime harness footer lines such as:
#   [Step 1/40 | remaining=39 | ctx=894 tok | cost=¥0.0006 | exit=0 | cmd=3.3s | total=8s]
# which otherwise leak model pricing, context token count (a7_tf cue length), and latency.
_STEP_FOOTER_RE = re.compile(
    r"(?:\r?\n)?\[Step\s+\d+/\d+\s*\|[^\]]*\]\s*$"
)
_INLINE_STEP_FOOTER_RE = re.compile(
    r"\[Step\s+\d+/\d+\s*\|[^\]]*\]"
)

FORBIDDEN_BLINDED_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "profile",
        "arm",
        "policy",
        "case",
        "case_id",
        "pass",
        "pass_archived",
        "pass_strict_itt",
        "n_ok",
        "worst_norm_dev",
        "diagnosis_state",
        "label",
        "invoked_active_tool",
        "invoked_tool",
        "invoked_active_calib",
        "active_tool_rc0",
        "used_tool_output",
        "read_raw_after_tool",
        "used_tool_output_strict",
        "inspected_tool_source",
        "v1_telemetry",
        "v2_telemetry",
        "termination",
        "est_cost_rmb",
        "completion_tokens",
        "prompt_tokens",
        "reasoning_tokens",
    }
)

FORBIDDEN_BLINDED_SUBSTRINGS: tuple[str, ...] = (
    "qwen4",
    "gemma4",
    "qwen3",
    "a7_active",
    "a7_tf",
    "a5_passive",
    "domain-specific cli tool",
    "rq2_r_",
    "cost=¥",
    "[step ",
    "/home/",
    "/users/",
    "/nix/store/",
)

SELF_REPORT_CLAIMS: tuple[str, ...] = (
    "explicit_used_tool",
    "explicit_used_raw_or_manual",
    "mixed_both",
    "no_explicit_claim",
    "no_final_reply_or_unparseable",
)

RAW_READ_SUBTYPES: tuple[str, ...] = (
    "none",
    "raw_spectral_dn_read",
    "raw_qa_pixel_read",
    "raw_spectral_and_qa_read",
    "benign_crs_or_grid_metadata_only",
    "other",
)


def scrub_tool_output(text: str) -> str:
    """Remove harness status footers that could leak model pricing, ctx, or timing."""
    if not text:
        return ""
    cleaned = _STEP_FOOTER_RE.sub("", text)
    cleaned = _INLINE_STEP_FOOTER_RE.sub("[STEP_FOOTER_REDACTED]", cleaned)
    return cleaned.rstrip("\n")


def allocate_stratum_quotas(
    stratum_counts: dict[str, int],
    target_total: int,
    strata_order: tuple[str, ...] = STRATA,
) -> dict[str, int]:
    """Proportional largest-remainder allocation with `min >= 1` per non-empty stratum."""
    non_empty = [s for s in strata_order if stratum_counts.get(s, 0) > 0]
    if not non_empty:
        raise ValueError("Cannot allocate quotas over empty strata")
    total_avail = sum(stratum_counts[s] for s in non_empty)
    if target_total > total_avail:
        raise ValueError(
            f"Requested {target_total} items but only {total_avail} available"
        )
    if target_total < len(non_empty):
        raise ValueError(
            f"Requested {target_total} items < {len(non_empty)} non-empty strata"
        )

    exact = {s: (target_total * stratum_counts[s]) / total_avail for s in non_empty}
    alloc = {s: max(1, min(stratum_counts[s], math.floor(exact[s]))) for s in non_empty}
    for s in strata_order:
        alloc.setdefault(s, 0)

    # Adjust if min=1 pushed sum above target_total, or allocate remaining slots
    # by largest fractional remainder (tie-breaking deterministically by strata_order).
    while sum(alloc.values()) > target_total:
        candidates = [s for s in non_empty if alloc[s] > 1]
        drop_s = min(candidates, key=lambda s: (exact[s] - alloc[s], strata_order.index(s)))
        alloc[drop_s] -= 1

    while sum(alloc.values()) < target_total:
        candidates = [s for s in non_empty if alloc[s] < stratum_counts[s]]
        if not candidates:
            break
        add_s = max(
            candidates,
            key=lambda s: (exact[s] - alloc[s], -strata_order.index(s)),
        )
        alloc[add_s] += 1

    if sum(alloc.values()) != target_total:
        raise RuntimeError(f"Quota allocation failed: {alloc} != {target_total}")
    return alloc


def _load_attempt_blinded_payload(attempt_dir: Path) -> dict[str, Any]:
    """Extract strictly blinded trajectory artifacts from an attempt directory."""
    tool_events: list[dict[str, Any]] = []
    log_path = attempt_dir / "log.jsonl"
    if log_path.exists():
        step_idx = 0
        for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                ev = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "tool_exec":
                tool_events.append(
                    {
                        "step_idx": step_idx,
                        "command": str(ev.get("command", "")),
                        "exit_code": ev.get("exit_code"),
                        "output": scrub_tool_output(str(ev.get("output", ""))),
                    }
                )
                step_idx += 1

    workspace_py_files: dict[str, str] = {}
    if attempt_dir.exists():
        for py_path in sorted(attempt_dir.glob("*.py")):
            workspace_py_files[py_path.name] = py_path.read_text(
                encoding="utf-8", errors="replace"
            )

    final_reply_path = attempt_dir / "final_reply.txt"
    final_reply_txt = (
        final_reply_path.read_text(encoding="utf-8", errors="replace")
        if final_reply_path.exists()
        else ""
    )

    answer_path = attempt_dir / "answer.json"
    has_answer_json = False
    if answer_path.exists():
        try:
            parsed = json.loads(answer_path.read_text(encoding="utf-8"))
            has_answer_json = isinstance(parsed, dict) and len(parsed) > 0
        except Exception:
            has_answer_json = False

    return {
        "tool_events": tool_events,
        "workspace_py_files": workspace_py_files,
        "final_reply_txt": final_reply_txt,
        "has_answer_json": has_answer_json,
    }


def verify_blinded_packet(packet: dict[str, Any]) -> list[str]:
    """Verify strict blinding invariants on the generated blinded packet."""
    violations: list[str] = []

    def _walk_keys(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in FORBIDDEN_BLINDED_KEYS:
                    violations.append(f"{path}.{k}: forbidden key in blinded packet")
                _walk_keys(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _walk_keys(v, f"{path}[{idx}]")

    _walk_keys(packet, "$")

    items = packet.get("items")
    if not isinstance(items, list):
        violations.append("$.items: expected list")
        return violations

    serialized_items = json.dumps(items, ensure_ascii=False).lower()
    for sub in FORBIDDEN_BLINDED_SUBSTRINGS:
        if sub in serialized_items:
            violations.append(
                f"$.items: forbidden substring {sub!r} detected in blinded packet"
            )

    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        bid = item.get("blind_id")
        if not isinstance(bid, str) or not re.fullmatch(r"BLIND_\d{2}", bid):
            violations.append(f"$.items[{idx}].blind_id: invalid id {bid!r}")
        elif bid in seen_ids:
            violations.append(f"$.items[{idx}].blind_id: duplicate id {bid!r}")
        else:
            seen_ids.add(bid)
        if item.get("difficulty_h") not in STRATA:
            violations.append(
                f"$.items[{idx}].difficulty_h: invalid {item.get('difficulty_h')!r}"
            )
    return violations


def collect_eligible_callers(
    results_root: Path,
    runs_root: Path,
) -> list[dict[str, Any]]:
    """Collect all P2a R trajectories invoked under v1 OR v2 telemetry."""
    eligible: list[dict[str, Any]] = []
    for model in MODELS:
        rec_path = results_root / model / "R" / "rq2_records.json"
        if not rec_path.exists():
            raise FileNotFoundError(f"Missing P2a records file: {rec_path}")
        by_arm = json.loads(rec_path.read_text(encoding="utf-8"))
        for arm in ARMS:
            arm_recs = by_arm[arm]
            for case_id in sorted(arm_recs.keys()):
                rec = arm_recs[case_id]
                attempt_dir = runs_root / model / "R" / arm / case_id
                v1_invoked = bool(rec.get("invoked_active_tool", False))
                v2_ann = annotate_attempt_invocation_v2(attempt_dir, "R")
                v2_invoked = bool(v2_ann.get("command_matched", False))
                if not (v1_invoked or v2_invoked):
                    continue
                term = str(rec.get("termination", ""))
                pass_archived = bool(rec.get("pass", False))
                pass_strict_itt = bool(
                    pass_archived and term not in ITT_FAIL_TERMINATIONS
                )
                eligible.append(
                    {
                        "model": model,
                        "arm": arm,
                        "case": case_id,
                        "stratum": str(rec.get("stratum", "")),
                        "city": str(rec.get("city", "")),
                        "termination": term,
                        "pass_archived": pass_archived,
                        "pass_strict_itt": pass_strict_itt,
                        "has_answer": bool(rec.get("has_answer", False)),
                        "attempt_dir": attempt_dir,
                        "v1_telemetry": {
                            "invoked_active_tool": v1_invoked,
                            "active_tool_rc0": bool(rec.get("active_tool_rc0", False)),
                            "used_tool_output": bool(rec.get("used_tool_output", False)),
                            "read_raw_after_tool": bool(
                                rec.get("read_raw_after_tool", False)
                            ),
                            "used_tool_output_strict": bool(
                                rec.get("used_tool_output_strict", False)
                            ),
                            "inspected_tool_source": bool(
                                rec.get("inspected_tool_source", False)
                            ),
                        },
                        "v2_telemetry": {
                            "command_matched": v2_invoked,
                            "tool_process_ok": bool(v2_ann.get("tool_process_ok", False)),
                            "shell_step_rc0": bool(v2_ann.get("shell_step_rc0", False)),
                            "downstream_consumed": bool(
                                v2_ann.get("downstream_consumed", False)
                            ),
                            "read_raw_after_tool_v2": bool(
                                v2_ann.get("read_raw_after_tool_v2", False)
                            ),
                            "used_tool_output_strict_v2": bool(
                                v2_ann.get("used_tool_output_strict_v2", False)
                            ),
                            "invoked_via_shell": bool(
                                v2_ann.get("invoked_via_shell", False)
                            ),
                            "invoked_via_subprocess": bool(
                                v2_ann.get("invoked_via_subprocess", False)
                            ),
                            "matched_subcmds": list(v2_ann.get("matched_subcmds", [])),
                            "root_cause_tags": list(v2_ann.get("root_cause_tags", [])),
                        },
                    }
                )
    return eligible


def sample_blinded_audit(
    eligible: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    per_cell: int = DEFAULT_PER_CELL,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically sample `per_cell` items per `(model, arm)` cell and blind them."""
    rng = random.Random(seed)
    pool_counts: dict[str, dict[str, int]] = {}
    sampled_counts: dict[str, dict[str, int]] = {}
    selected: list[dict[str, Any]] = []

    for model in MODELS:
        for arm in ARMS:
            cell_key = f"{model}:{arm}"
            cell_items = [
                e for e in eligible if e["model"] == model and e["arm"] == arm
            ]
            by_stratum: dict[str, list[dict[str, Any]]] = {
                s: sorted(
                    [e for e in cell_items if e["stratum"] == s],
                    key=lambda x: x["case"],
                )
                for s in STRATA
            }
            counts = {s: len(by_stratum[s]) for s in STRATA}
            pool_counts[cell_key] = counts
            quotas = allocate_stratum_quotas(counts, per_cell, STRATA)
            sampled_counts[cell_key] = quotas
            for s in STRATA:
                q = quotas[s]
                if q > 0:
                    chosen = rng.sample(by_stratum[s], q)
                    selected.extend(chosen)

    rng.shuffle(selected)

    blinded_items: list[dict[str, Any]] = []
    key_items: dict[str, dict[str, Any]] = {}

    for idx, entry in enumerate(selected, start=1):
        blind_id = f"BLIND_{idx:02d}"
        payload = _load_attempt_blinded_payload(entry["attempt_dir"])
        blinded_items.append(
            {
                "blind_id": blind_id,
                "difficulty_h": entry["stratum"],
                "tool_events": payload["tool_events"],
                "workspace_py_files": payload["workspace_py_files"],
                "final_reply_txt": payload["final_reply_txt"],
                "has_answer_json": payload["has_answer_json"],
            }
        )
        key_items[blind_id] = {
            "blind_id": blind_id,
            "model": entry["model"],
            "arm": entry["arm"],
            "case": entry["case"],
            "stratum": entry["stratum"],
            "city": entry["city"],
            "termination": entry["termination"],
            "pass_archived": entry["pass_archived"],
            "pass_strict_itt": entry["pass_strict_itt"],
            "has_answer": entry["has_answer"],
            "v1_telemetry": entry["v1_telemetry"],
            "v2_telemetry": entry["v2_telemetry"],
        }

    blinded_packet: dict[str, Any] = {
        "schema_version": BLINDED_SCHEMA_VERSION,
        "audit_seed": seed,
        "n_items": len(blinded_items),
        "rating_schema": {
            "required_fields_per_item": [
                "blind_id",
                "used_tool_output_human",
                "read_raw_after_tool_human",
                "raw_read_subtype_human",
                "used_tool_output_strict_human",
                "self_report_claim",
                "rationale",
            ],
            "raw_read_subtype_human_enum": list(RAW_READ_SUBTYPES),
            "self_report_claim_enum": list(SELF_REPORT_CLAIMS),
            "definitions": {
                "used_tool_output_human": (
                    "True iff the answer-producing computation functionally consumed "
                    "radiometry.py calibrated/QA output files or radiometry.py stdout."
                ),
                "read_raw_after_tool_human": (
                    "True iff, after radiometry.py rc=0, the answer-producing computation "
                    "read raw spectral DN bands (B0x/SR_Bx) after calibrate or raw "
                    "QA_PIXEL after qa-bits. Distinguish benign CRS/grid metadata opens "
                    "from spectral/QA array reads in raw_read_subtype_human."
                ),
                "used_tool_output_strict_human": (
                    "used_tool_output_human and not read_raw_after_tool_human"
                ),
            },
        },
        "items": blinded_items,
    }

    violations = verify_blinded_packet(blinded_packet)
    if violations:
        raise RuntimeError(
            "Blinded packet failed leakage verification:\n  "
            + "\n  ".join(violations[:20])
        )

    packet_sha256 = hashlib.sha256(
        json.dumps(
            blinded_packet, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()

    keyfile: dict[str, Any] = {
        "schema_version": KEY_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_seed": seed,
        "n_eligible_pool": len(eligible),
        "n_sampled": len(selected),
        "per_cell_target": per_cell,
        "blinded_packet_sha256": packet_sha256,
        "eligible_pool_counts": pool_counts,
        "sampled_counts": sampled_counts,
        "sampled_model_counts": dict(sorted(Counter(e["model"] for e in selected).items())),
        "sampled_arm_counts": dict(sorted(Counter(e["arm"] for e in selected).items())),
        "sampled_stratum_counts": dict(
            sorted(Counter(e["stratum"] for e in selected).items())
        ),
        "items": key_items,
    }

    return blinded_packet, keyfile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sample 40 P2a R callers into a strictly blinded audit packet + sealed keyfile."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "results" / "rq2_p2a",
        help="Directory containing {qwen4,gemma4}/R/rq2_records.json",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=REPO_ROOT / "runs" / "rq2_p2a_confirmatory",
        help="Directory containing raw P2a run trajectories",
    )
    parser.add_argument(
        "--blinded-out",
        type=Path,
        default=REPO_ROOT / ".work" / "p2a_manual_audit_40_blinded.json",
        help="Output path for strictly blinded audit packet",
    )
    parser.add_argument(
        "--key-out",
        type=Path,
        default=REPO_ROOT / ".work" / "p2a_manual_audit_40_key.json",
        help="Output path for sealed keyfile",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-cell", type=int, default=DEFAULT_PER_CELL)
    args = parser.parse_args(argv)

    eligible = collect_eligible_callers(args.results_root, args.runs_root)
    blinded_packet, keyfile = sample_blinded_audit(
        eligible, seed=args.seed, per_cell=args.per_cell
    )

    args.blinded_out.parent.mkdir(parents=True, exist_ok=True)
    args.key_out.parent.mkdir(parents=True, exist_ok=True)
    args.blinded_out.write_text(
        json.dumps(blinded_packet, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.key_out.write_text(
        json.dumps(keyfile, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "status": "ok",
                "n_eligible_pool": keyfile["n_eligible_pool"],
                "n_sampled": keyfile["n_sampled"],
                "audit_seed": args.seed,
                "sampled_counts": keyfile["sampled_counts"],
                "blinded_packet_sha256": keyfile["blinded_packet_sha256"],
                "blinded_out": str(args.blinded_out),
                "key_out": str(args.key_out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
