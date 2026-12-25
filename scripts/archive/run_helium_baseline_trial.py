#!/usr/bin/env python3
"""Exploratory 24-run baseline trial of `gemini-helium` on burned pilot cases.

NOT part of any preregistered analysis. It follows gate 1 of the unfrozen draft
`PREREG_V3_SCALE_draft_v0.4.md` section 3: only the inspect-only arm (`a4_passive`) is run,
on 8 R + 8 N + 8 S cases from the already-used pool `benchmarks/rq2_rns_pilot_retry`.
The text-rule and tool arms are not run here.

Reuses the sandboxed loop of `run_rq2_gemini_ceiling.py` unchanged and swaps in its own
request function, because that runner only accepts the Flex tier. Settings from the draft:
thinking `high`, Standard tier, 16,384 output tokens per turn, no temperature/top_p/top_k/seed,
40 steps, 900 s per run, HTTP timeout 360 s with 2 retries (same as `eval_kernel.py`).

  python -B scripts/archive/run_helium_baseline_trial.py --instances-dir <pool> --out <dir> --select-only
  python -B scripts/archive/run_helium_baseline_trial.py --instances-dir <pool> --out <dir> --max-usd 12
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("GEO_RSI_SANDBOX_MODE", "podman")
os.environ.setdefault("GEO_RSI_OCI_IMAGE", "localhost/geo-rsi-sandbox:v1")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402

import run_rq2_gemini_ceiling as ceiling  # noqa: E402
from eval_kernel import ContextOverflowError, TransportAPIError, _is_context_overflow_error  # noqa: E402
from rq2_runner import WORK_ROOT, analyze_rq2, make_rq2_policy  # noqa: E402
from scripts.audit_review_remediation import _pass_under_convention  # noqa: E402

MODEL = "gemini-helium"
SERVICE_TIER = "standard"
THINKING_LEVEL = "high"
MAX_OUTPUT_TOKENS = 16384
ARM = "a4_passive"
SEED = 20261224
QUOTAS = {"R": {1: 2, 2: 3, 3: 3}, "N": {1: 3, 2: 5}, "S": {1: 2, 2: 3, 3: 3}}
CITIES = ("vienna", "berlin", "helsinki", "melbourne")
# Standard paid tier, USD per 1M tokens (input / cached / output incl. thinking),
# https://ai.google.dev/gemini-api/docs/pricing, read 2026-12-24.
PRICE = (1.50, 0.075, 7.50)
RETRY_HTTP = (429, 500, 502, 503, 504)

_ctx = threading.local()
_log_lock = threading.Lock()
_first_model: list[str] = []


class ModelChangedError(RuntimeError):
    """The API returned a different model name than on the first response."""


def select_cases(manifest: dict[str, Any]) -> dict[str, list[str]]:
    """Seeded pick per family with exact difficulty quotas and the most even city split."""
    out: dict[str, list[str]] = {}
    for fam, quotas in QUOTAS.items():
        rng = random.Random(f"{SEED}-{fam}")
        pool = [i for i in manifest["instances"] if i["family"] == f"RQ2_{fam}"]
        city = {i["case"]: i["city"] for i in pool}
        per_h = [
            list(itertools.combinations(sorted(i["case"] for i in pool if i["difficulty_h"] == h), q))
            for h, q in sorted(quotas.items())
        ]
        best, best_score = [], None
        for combo in itertools.product(*per_h):
            cids = [c for part in combo for c in part]
            cnt = Counter(city[c] for c in cids)
            score = sum(cnt.get(c, 0) ** 2 for c in CITIES)
            if best_score is None or score < best_score:
                best, best_score = [cids], score
            elif score == best_score:
                best.append(cids)
        out[fam] = rng.choice(best)
    return out


def call_helium(client: httpx.Client, api_key: str, **kw: Any) -> tuple[dict[str, Any], float]:
    """Drop-in for `ceiling.call_interactions_v1`: Standard tier, per-request log, model check."""
    payload: dict[str, Any] = {
        "model": kw["model"],
        "service_tier": SERVICE_TIER,
        "system_instruction": kw["system_instruction"],
        "input": kw["turn_input"],
        "tools": kw["tools"],
        "generation_config": {
            "thinking_level": kw["thinking_level"],
            "max_output_tokens": int(kw["max_output_tokens"]),
        },
        "store": True,
    }
    if kw.get("previous_interaction_id"):
        payload["previous_interaction_id"] = kw["previous_interaction_id"]

    def note(**rec: Any) -> None:
        rec = {"case": getattr(_ctx, "case", None), "t": round(time.time(), 1), "requested_model": kw["model"], **rec}
        with _log_lock, _ctx.request_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    t0 = time.time()
    last = ""
    attempts = int(kw["max_retries"]) + 1
    for k in range(attempts):
        t1 = time.time()
        try:
            r = client.post(kw["interactions_url"], headers={"x-goog-api-key": api_key}, json=payload)
        except httpx.HTTPError as e:
            last = ceiling.redact_secret(f"{type(e).__name__}: {e}", api_key)
            note(event="transport_retry", try_=k, seconds=round(time.time() - t1, 2), error=last)
            if k < attempts - 1:
                time.sleep(2.5 * (k + 1))
            continue
        secs = round(time.time() - t1, 2)
        if r.status_code >= 400:
            last = ceiling.redact_secret(f"HTTP {r.status_code}: {r.text[:600]}", api_key)
            note(event="http_error", try_=k, status=r.status_code, seconds=secs, error=last)
            if r.status_code in RETRY_HTTP:
                if k < attempts - 1:
                    time.sleep(2.5 * (k + 1))
                continue
            if r.status_code == 400 and _is_context_overflow_error(400, last):
                raise ContextOverflowError(last)
            raise RuntimeError(last)
        d = r.json()
        note(event="ok", try_=k, seconds=secs, returned_model=d.get("model"), service_tier=d.get("service_tier"),
             status=d.get("status"), usage=d.get("usage"))
        if d.get("status") == "failed":
            last = ceiling.redact_secret(f"status=failed: {str(d.get('error') or d)[:600]}", api_key)
            if k < attempts - 1:
                time.sleep(2.5 * (k + 1))
            continue
        with _log_lock:
            if not _first_model:
                _first_model.append(str(d.get("model")))
            if str(d.get("model")) != _first_model[0]:
                raise ModelChangedError(f"model changed: {_first_model[0]} -> {d.get('model')}")
        return d, time.time() - t0
    raise TransportAPIError(f"transport failed after {attempts} tries: {last}")


def summarize(instances_dir: Path, out: Path, chosen: dict[str, list[str]], info: dict[str, Any]) -> dict[str, Any]:
    """Score finished runs with the frozen scorer and apply gate 1 of the draft."""
    rows = []
    for fam in QUOTAS:
        analyze_rq2(instances_dir, out / fam, [ARM], family=fam)
        recs = json.loads((out / fam / "rq2_records.json").read_text(encoding="utf-8"))[ARM]
        for cid in chosen[fam]:
            if cid in recs:
                r = recs[cid]
                rows.append({"family": fam, "case": cid, "stratum": r["stratum"], "city": r["city"],
                             "strict_pass": _pass_under_convention(r, strict_itt=True),
                             **{k: r.get(k) for k in ("termination", "label", "diagnosis_state", "has_answer", "llm_turns",
                                "tool_uses", "seconds", "prompt_tokens", "cached_tokens", "completion_tokens",
                                "reasoning_tokens", "est_cost_usd")}})
    fails = {f: sum(1 for r in rows if r["family"] == f and not r["strict_pass"]) for f in QUOTAS}
    n_pass = sum(r["strict_pass"] for r in rows)
    n_transport = sum(r["termination"] in ("transport_error", "api_error") for r in rows)
    complete = len(rows) == 24 and n_transport == 0  # interface failures are missing data, not model failures
    summary = {**info, "arm": ARM, "n": len(rows), "strict_pass": n_pass, "fails_by_family": fails,
               "gate1_pass": (n_pass <= 17 and sum(v >= 2 for v in fails.values()) >= 2) if complete else None,
               "terminations": dict(Counter(r["termination"] for r in rows)),
               "total_usd": round(sum(r["est_cost_usd"] for r in rows), 4), "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-usd", type=float)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="Run just these case ids")
    ap.add_argument("--select-only", action="store_true")
    args = ap.parse_args()

    if PRICE != (ceiling.FLEX_INPUT_USD_PER_M, ceiling.FLEX_CACHED_USD_PER_M, ceiling.FLEX_OUTPUT_USD_PER_M):
        raise SystemExit("REFUSED: reused cost constants differ from the Helium Standard price")
    manifest = json.loads((args.instances_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = {i["case"]: i for i in manifest["instances"]}
    chosen = select_cases(manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(json.dumps(
        {"seed": SEED, "arm": ARM, "pool_manifest_sha256": manifest.get("manifest_sha256"), "by_family": chosen},
        indent=2) + "\n", encoding="utf-8")
    for fam, cids in chosen.items():
        print(fam, dict(Counter(meta[c]["city"] for c in cids)), cids)
    if args.select_only:
        return 0
    if args.max_usd is None:
        raise SystemExit("REFUSED: pass --max-usd")

    ceiling.call_interactions_v1 = call_helium
    api_key = ceiling.load_aistudio_api_key()
    jobs = [(f, c) for f, cids in chosen.items() for c in cids if not args.only or c in args.only]
    random.Random(SEED).shuffle(jobs)
    done = [args.out / f / ARM / c / "result.json" for f, cids in chosen.items() for c in cids]
    spent0 = sum(json.loads(p.read_text())["est_cost_usd"] for p in done if p.exists())
    fuse = ceiling.BudgetFuse(args.max_usd, spent0)
    policies = {f: make_rq2_policy(ARM, family=f) for f in QUOTAS}
    stop = threading.Event()

    def run_one(job: tuple[str, str]) -> str:
        fam, cid = job
        adir = args.out / fam / ARM / cid
        if (adir / "result.json").exists():
            return f"{cid}: cached"
        if stop.is_set() or not fuse.can_launch():
            return f"{cid}: SKIPPED (budget or model change)"
        _ctx.case, _ctx.request_log = cid, args.out / "requests.jsonl"
        cdir = args.instances_dir / cid / "input"
        s = ceiling.evaluate_gemini_attempt(
            policy=policies[fam], task_prompt=(cdir / "prompt.md").read_text(encoding="utf-8"),
            input_data_dir=cdir / "data", attempt_dir=adir, work_root=WORK_ROOT, api_key=api_key,
            model=MODEL, service_tier=SERVICE_TIER, thinking_level=THINKING_LEVEL,
            max_output_tokens=MAX_OUTPUT_TOKENS, max_steps=40, max_attempt_seconds=900.0,
            http_timeout_s=360.0, max_turn_retries=2, budget_fuse=fuse)
        if s["termination"] == "api_error" and "model changed" in (adir / "log.jsonl").read_text(encoding="utf-8"):
            stop.set()
        return (f"{cid}: {s['termination']} turns={s['llm_turns']} {s['seconds']}s "
                f"${s['est_cost_usd']:.3f} total=${fuse.spent_usd:.2f}")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(concurrent.futures.as_completed([ex.submit(run_one, j) for j in jobs]), 1):
            print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)

    summarize(args.instances_dir, args.out, chosen, {"model": MODEL, "returned_model": _first_model,
              "service_tier": SERVICE_TIER, "thinking_level": THINKING_LEVEL})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
