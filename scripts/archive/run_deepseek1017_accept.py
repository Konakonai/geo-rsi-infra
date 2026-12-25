#!/usr/bin/env python3
"""Gate 2 (operational acceptance) for DeepSeek V4.1 Flash 1017, draft v0.4 section 3.

8 of the 24 baseline cases (R 3, N 3, S 2) x text rules (`a5_passive_ksys`) and executable tool
(`a7_active`) = 16 runs, combined with the 24 finished baseline runs into six operational checks.

The answers of these 16 runs are NOT scored: this file never reads `hidden/` and only checks that
`answer.json` parses as an object. Model settings and request code come from
`run_deepseek1017_baseline_trial.py` unchanged.

  python -B scripts/archive/run_deepseek1017_accept.py --instances-dir <pool> --baseline <dir> --out <dir> --max-usd 3
  (--plan-only writes the plan; --report-only recomputes the report)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import run_deepseek1017_baseline_trial as ds
from run_deepseek1017_baseline_trial import eval_kernel
from run_helium_baseline_trial import ARM as BASELINE_ARM, select_cases
from run_rq2_gemini_ceiling import BudgetFuse
from rq2_runner import WORK_ROOT, make_rq2_policy

SEED = 20261225
ARMS = ("a5_passive_ksys", "a7_active")
PICK = {"R": {1: 1, 2: 1, 3: 1}, "N": {1: 1, 2: 2}, "S": {2: 1, 3: 1}}  # chosen by seed, not by outcome
INTERFACE_TERMS = ("transport_error", "api_error", "context_overflow")


def pick_cases(manifest: dict[str, Any]) -> dict[str, list[str]]:
    h = {i["case"]: i["difficulty_h"] for i in manifest["instances"]}
    out = {}
    for fam, cids in select_cases(manifest).items():
        rng = random.Random(f"{SEED}-{fam}")
        out[fam] = [c for d, q in PICK[fam].items() for c in rng.sample(sorted(x for x in cids if h[x] == d), q)]
    return out


def report(run_dirs: list[Path], request_logs: list[Path], expected: int) -> dict[str, Any]:
    """Six draft checks over all runs. No correctness information is read or produced."""
    terms, calls, invalid, turns, truncated, valid, overflow = Counter(), 0, 0, 0, 0, 0, []
    usd = secs = 0.0
    done = [d for d in run_dirs if (d / "result.json").exists()]
    for d in done:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        terms[res["termination"]] += 1
        usd += res["est_cost_usd"]
        secs += res["seconds"]
        try:
            valid += isinstance(json.loads((d / "answer.json").read_text(encoding="utf-8")), dict)
        except (OSError, ValueError):
            pass
        for line in (d / "log.jsonl").read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e["event"] == "llm_turn":
                turns += 1
                truncated += e.get("finish_reason") == "length"
            elif e["event"] == "tool_exec":
                calls += 1
                invalid += e["output"].find("Error: invalid tool call `") >= 0 and e["exit_code"] == 2
            elif e["event"] == "context_overflow":
                overflow.append({"run": f"{d.parent.name}/{d.name}", "error": e.get("error")})
    reqs = [json.loads(x) for p in request_logs for x in p.read_text(encoding="utf-8").splitlines()]
    n = max(len(done), 1)
    n_iface = sum(terms[t] for t in INTERFACE_TERMS)
    vals = {
        "runs_finished": [f"{len(done)}/{expected}", len(done) == expected],
        "runs_ended_by_interface_error": [n_iface, n_iface == 0],
        "valid_tool_call_format": [round(1 - invalid / max(calls, 1), 4), 1 - invalid / max(calls, 1) >= 0.98],
        "valid_answer_file": [f"{valid}/{len(done)}", valid / n >= 0.85],
        "wall_timeout_runs": [terms["wall_timeout"], terms["wall_timeout"] / n <= 0.15],
        "truncated_turns": [f"{truncated}/{turns}", truncated / max(turns, 1) <= 0.05],
    }
    return {"checks": vals, "gate2_pass": all(v[1] for v in vals.values()), "terminations": dict(terms),
            "tool_calls": calls, "invalid_tool_calls": invalid, "context_overflow_raw": overflow,
            "requests": dict(Counter(f"{r['event']}:{r.get('status') or r.get('finish_reason') or ''}" for r in reqs)),
            "returned_models": dict(Counter(r["returned_model"] for r in reqs if r["event"] == "ok")),
            "deployments": dict(Counter(r["deployment"].split("/")[-1] for r in reqs if r["event"] == "ok")),
            "est_usd": round(usd, 4), "mean_seconds": round(secs / n, 1), "mean_usd": round(usd / n, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances-dir", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    manifest = json.loads((args.instances_dir / "manifest.json").read_text(encoding="utf-8"))
    picked = pick_cases(manifest)
    jobs = [(f, a, c) for f, cids in picked.items() for c in cids for a in ARMS]
    random.Random(SEED).shuffle(jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan.json").write_text(json.dumps(
        {"seed": SEED, "cases": picked, "arms": ARMS, "model": ds.MODEL, "thinking": ds.THINKING,
         "max_output_tokens": ds.MAX_OUTPUT_TOKENS, "workers": args.workers, "max_usd": args.max_usd, "order": jobs},
        indent=2) + "\n", encoding="utf-8")
    print(f"{len(jobs)} runs", json.dumps(picked))
    if args.plan_only:
        return 0

    if not args.report_only:
        eval_kernel.call_llm_httpx = ds.call_deepseek
        ds._log_path = args.out / "requests.jsonl"
        prev = [args.out / f / a / c / "result.json" for f, a, c in jobs]
        ds._fuse = BudgetFuse(args.max_usd, sum(json.loads(p.read_text())["est_cost_usd"] for p in prev if p.exists()))
        policies = {(f, a): make_rq2_policy(a, family=f) for f in PICK for a in ARMS}
        WORK_ROOT.mkdir(parents=True, exist_ok=True)

        def run_one(job: tuple[str, str, str]) -> str:
            fam, arm, cid = job
            adir = args.out / fam / arm / cid
            if (adir / "result.json").exists():
                return f"{arm}/{cid}: cached"
            if ds._stop.is_set() or not ds._fuse.can_launch():
                return f"{arm}/{cid}: SKIPPED (budget or model change)"
            ds._ctx.case, ds._ctx.reasoning, ds._ctx.cost = f"{arm}/{cid}", [], 0.0
            cdir = args.instances_dir / cid / "input"
            s = eval_kernel.evaluate_attempt(
                policy=policies[(fam, arm)], task_prompt=(cdir / "prompt.md").read_text(encoding="utf-8"),
                input_data_dir=cdir / "data", attempt_dir=adir, work_root=WORK_ROOT, model=ds.MODEL, max_steps=40,
                max_tokens=ds.MAX_OUTPUT_TOKENS, max_attempt_seconds=900.0, http_timeout_s=360.0,
                max_transport_retries=2, api_base_url=ds.URL, api_style="vertex", api_key="unused")
            s["est_cost_usd"] = round(ds._ctx.cost, 6)
            (adir / "result.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return f"{arm}/{cid}: {s['termination']} turns={s['llm_turns']} {s['seconds']}s total=${ds._fuse.spent_usd:.2f}"

        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
            for i, fut in enumerate(concurrent.futures.as_completed([ex.submit(run_one, j) for j in jobs]), 1):
                print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)

    new = [args.out / f / a / c for f, a, c in jobs]
    old = [args.baseline / f / BASELINE_ARM / c for f, cids in select_cases(manifest).items() for c in cids]
    logs = [args.out / "requests.jsonl"]
    doc = {"note": "Text-rule and tool runs were not scored.",
           "combined_40": report(old + new, logs + [args.baseline / "requests.jsonl"], 40),
           "new_16_only": report(new, logs, 16)}
    (args.out / "accept_report.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
