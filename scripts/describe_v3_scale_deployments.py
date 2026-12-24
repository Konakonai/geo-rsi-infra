#!/usr/bin/env python3
"""Deployment table of the third-model extension, by deployment name without project and region.

Replaces two descriptive fields of `analyze_rq2_v3_scale.py`, see `prereg/v3_scale/DEVIATIONS.md`. Reads the
request log only: no answers, no scores. Refuses until all 360 runs are settled.

  python -B scripts/describe_v3_scale_deployments.py [--out-root runs/rq2_v3_scale]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_v3_scale import PILOT_DEPLOYMENTS  # noqa: E402
from run_rq2_v3_scale import ARMS, DEFAULT_OUT, EXPECTED_JOBS, _lines  # noqa: E402


def table(requests: list[dict[str, Any]]) -> dict[str, Any]:
    """`run` is family/arm/case; `deployment` is projects/P/locations/REGION/models/NAME."""
    arms: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    times: dict[str, list[float]] = defaultdict(list)
    for q in requests:
        if q["event"] == "ok":
            name, region = q["deployment"].split("/")[-1], q["deployment"].split("/")[-3]
            arms[q["run"].split("/")[1]].append((q["run"], name, region))
            times[name].append(q["t"])
    out: dict[str, Any] = {"by_arm": {}, "deployments": {
        d: {"in_trial": d in PILOT_DEPLOYMENTS, "first": min(t), "last": max(t), "replies": len(t)} for d, t in sorted(times.items())}}
    for a in ARMS:
        seen: dict[str, set[str]] = defaultdict(set)
        for run, name, _ in arms[a]:
            seen[run].add(name)
        out["by_arm"][a] = {"replies": dict(Counter(n for _, n, _ in arms[a])), "regions": dict(Counter(r for _, _, r in arms[a])),
                            "runs": len(seen), "runs_with_two_deployments": sum(len(s) > 1 for s in seen.values())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    done = {x["run"] for x in _lines(args.out_root / "attempts.jsonl") if x["event"] == "end" and x["settled"]}
    if len(done) != EXPECTED_JOBS:
        raise SystemExit(f"REFUSED: {len(done)} of {EXPECTED_JOBS} runs are settled")
    print(json.dumps(table(_lines(args.out_root / "requests.jsonl")), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
