"""Zero-Leakage Meta-Agent Self-Reflection (1-iteration Harness RSI).

Protocol:
1. Reads ONLY training-split execution traces & failure summaries (`t02_probe_offset`, `t01c_calendar`).
   STRICTLY blinded to held-out unseen tasks (`t01c_probe_oneway`, `t01c_probe_topology`).
2. Calls the SAME base model (`qwen4-35b-a3b`) to diagnose domain-general workflow/verification failures
   and propose a compact (<= 1,200 chars) policy update.
3. Programmatically enforces anti-overfitting & zero-leakage guardrails:
   - Character length <= 1,200
   - Rejects any mention of specific cities, datasets, filenames, formulas, or task constants.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval_kernel import API_BASE_URL, load_api_key  # noqa: E402
from tasks import REPO_ROOT  # noqa: E402

TRAIN_TASKS = ["t02_probe_offset", "t01c_calendar"]

FORBIDDEN_TERMS = [
    "vienna", "wien", "sentinel", "ndvi", "boa_add_offset", "boa_quantification",
    "1000", "10000", "gtfs", "calendar_dates", "stop_times", "osm", "oneway",
    "u-bahn", "tram", "bus", "park", "scl", "31256", "32633", "schönbrunn",
    "karlsplatz", "örok", "güteklassen", "b04", "b08", "mtd_msil2a",
]


def build_trace_digest(run_dir: Path) -> str:
    parts = []
    for task in TRAIN_TASKS:
        tdir = run_dir / task
        sc = json.loads((tdir / "score.json").read_text(encoding="utf-8"))
        parts.append(f"=== TRAIN TASK: {task} (summary: {sc['summary']}) ===")
        for att_row in sc["attempts"]:
            att = att_row["attempt"]
            res = json.loads((tdir / att / "result.json").read_text(encoding="utf-8"))
            rep = (tdir / att / "final_reply.txt").read_text(encoding="utf-8")[-500:]
            status = (
                "PASS"
                if att_row["pass"]
                else f"FAIL({att_row['label']}, ok={att_row.get('n_ok')}/{att_row.get('n')}, max_dev={att_row.get('max_abs_dev')})"
            )
            errs = []
            for line in (tdir / att / "log.jsonl").read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec.get("exit_code") not in (0, None):
                    errs.append(f"step {rec.get('step')} rc={rec.get('exit_code')}: {(rec.get('output') or '')[-150:]}")
            parts.append(
                f"- {att}: {status} | term={res['termination']} tools={res['tool_uses']} sec={res['seconds']}\n"
                f"  errors({len(errs)}): {errs[:3]}\n"
                f"  final_reply_tail: {rep.replace(chr(10), ' ')[:300]}"
            )
    return "\n".join(parts)


def lint_policy(text: str) -> list[str]:
    issues = []
    if len(text) > 1200:
        issues.append(f"Too long: {len(text)} chars (limit 1200).")
    low = text.lower()
    found = [
        w
        for w in FORBIDDEN_TERMS
        if re.search(rf"\b{re.escape(w)}\b", low) or (len(w) >= 5 and w in low)
    ]
    if found:
        issues.append(f"Overfitting / domain-spoiler terms found: {found}")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", default=str(REPO_ROOT / "runs/m0_baseline_native"))
    ap.add_argument("--out", default=str(REPO_ROOT / "policies/meta_rsi_v1.txt"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    args = ap.parse_args()

    api_key = load_api_key()
    digest = build_trace_digest(Path(args.source_run))
    print("=== TRAINING TRACE DIGEST ===")
    print(digest)

    meta_prompt = f"""You are a Meta-Agent improving an autonomous bash/Python data-analysis agent's general workflow policy.

Below are execution outcomes from two training tasks:
{digest}

Your job:
Diagnose the ROOT, DOMAIN-GENERAL failure patterns (for example: wasting step budget on tiny commands, flipping signs or ignoring authoritative metadata specifications, adding unrequested extra filters, rationalizing implausible sanity-check outputs instead of debugging upstream joins/filters, or failing to verify edge cases before finalizing).

Write a CONCISE, strictly DOMAIN-GENERAL policy addendum (5 to 7 bullet points, MAX 1,000 characters total) to append to the agent's system prompt.

STRICT CONSTRAINTS:
- Output ONLY the plain bulleted policy addendum (no preamble, no markdown fences).
- MUST be 100% domain-general: NEVER mention specific cities, datasets, filenames, GIS formulas, sensor names, constants, or task-specific entities (no Vienna, Sentinel, NDVI, 1000, GTFS, OSM, etc.).
- Every rule must generalize to ANY scientific/spatial Python data-processing task.
"""

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages = [{"role": "user", "content": meta_prompt}]
    out_path = Path(args.out)

    with httpx.Client(timeout=120.0) as client:
        for attempt in range(3):
            resp = client.post(
                API_BASE_URL,
                headers=headers,
                json={
                    "model": args.model,
                    "messages": messages,
                    "enable_thinking": True,
                    "thinking_budget": 4096,
                    "max_tokens": 6144,
                    "temperature": 0.2,
                },
            ).json()
            candidate = (resp["choices"][0]["message"].get("content") or "").strip()
            issues = lint_policy(candidate)
            print(f"\n=== META-AGENT CANDIDATE {attempt+1} ({len(candidate)} chars) ===")
            print(candidate)
            print("LINT ISSUES:", issues)
            if not issues:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(candidate + "\n", encoding="utf-8")
                print(f"\nSAVED VERIFIED ZERO-LEAKAGE POLICY -> {out_path}")
                return
            messages.append({"role": "assistant", "content": candidate})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your draft failed anti-overfitting lint checks: {issues}. "
                        "Revise it to fix ALL issues and output ONLY the clean bulleted policy."
                    ),
                }
            )
        raise RuntimeError("Meta-Agent failed to pass anti-overfitting lint after 3 attempts.")


if __name__ == "__main__":
    main()
