#!/usr/bin/env python3
"""Exploratory 24-run baseline trial of DeepSeek V4.1 Flash (1017 build) on Vertex AI.

NOT part of any preregistered analysis. Same 24 burned pilot cases, inspect-only arm
(`a4_passive`), scorer and gate as `run_helium_baseline_trial.py`; no other arm is run.

Runs the frozen loop `eval_kernel.evaluate_attempt` unchanged. Only its request function is
swapped in this process, for three things the kernel does not do:
  1. switch thinking on. Rule in the draft: use the developer's default level. DeepSeek documents
     thinking on at effort `high` as its default, but Vertex answers without thinking unless asked;
  2. send every earlier `reasoning_content` back, as DeepSeek requires for tool calls;
  3. log the returned model name and Vertex deployment id, and stop if either name changes.
Temperature, top_p, top_k and seed are not sent (temperature has no effect in thinking mode).

  python -B scripts/archive/run_deepseek1017_baseline_trial.py --instances-dir <pool> --out <dir> --max-usd 5
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ["GEO_RSI_SANDBOX_MODE"] = "podman"
os.environ.setdefault("GEO_RSI_OCI_IMAGE", "localhost/geo-rsi-sandbox:v1")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402

import eval_kernel  # noqa: E402
from eval_kernel import BASH_TOOL_SPEC, ContextOverflowError, TransportAPIError, _is_context_overflow_error  # noqa: E402
from rq2_runner import WORK_ROOT, make_rq2_policy  # noqa: E402
from run_helium_baseline_trial import ARM, QUOTAS, SEED, select_cases, summarize  # noqa: E402
from run_rq2_gemini_ceiling import BudgetFuse, redact_secret  # noqa: E402

PROJECT = "gen-lang-client-0280760265"
URL = f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi/chat/completions"
MODEL = "deepseek-ai/deepseek-v4.1-flash-1017-maas"
THINKING = {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}
MAX_OUTPUT_TOKENS = 16384
# USD per 1M tokens (input / cached / output). Google's published price for the September build;
# no separate 1017 price was found on 2026-12-24, so costs here are estimates.
PRICE = (0.30, 0.03, 1.20)
RETRY_HTTP = (401, 429, 500, 502, 503, 504)
# First pass (6 workers, kernel-style 2 retries) lost 16/24 runs to HTTP 429. 429 now waits longer:
# up to 10 tries, 5 s doubling to 60 s. The wait still counts toward the 900 s per run.
MAX_429_TRIES = 10

_ctx = threading.local()
_lock = threading.Lock()
_first: dict[str, str] = {}
_stop = threading.Event()
_fuse: BudgetFuse | None = None
_log_path: Path | None = None


def _note(**rec: Any) -> None:
    with _lock, _log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"case": _ctx.case, "t": round(time.time(), 1), **rec}, ensure_ascii=False) + "\n")


def with_reasoning(messages: list[dict[str, Any]], reasoning: list[str]) -> list[dict[str, Any]]:
    """Copy of `messages` with the n-th stored reasoning attached to the n-th assistant message."""
    out, n = [], 0
    for m in messages:
        if m["role"] == "assistant":
            m = {**m, "reasoning_content": reasoning[n]}
            n += 1
        out.append(m)
    if n != len(reasoning):
        raise RuntimeError(f"reasoning bookkeeping mismatch: {n} assistant messages, {len(reasoning)} stored")
    return out


def call_deepseek(client: httpx.Client, _api_key: str, model: str, messages: list[dict[str, Any]], *,
                  max_tokens: int, max_transport_retries: int = 2, **_unused: Any) -> tuple[dict[str, Any], float]:
    """Drop-in for `eval_kernel.call_llm_httpx` with the same retry count and error classes."""
    payload = {"model": model, "messages": with_reasoning(messages, _ctx.reasoning), "tools": BASH_TOOL_SPEC,
               "max_tokens": max_tokens, **THINKING}
    t0, last = time.time(), ""
    attempts, n429, k = max_transport_retries + 1, 0, -1
    while k < attempts - 1:
        k += 1
        t1 = time.time()
        tok = eval_kernel._get_gcloud_access_token(force_refresh=last.startswith("HTTP 401"))
        try:
            r = client.post(URL, headers={"Authorization": f"Bearer {tok}", "x-goog-user-project": PROJECT}, json=payload)
        except httpx.HTTPError as e:
            last = redact_secret(f"{type(e).__name__}: {e}", tok)
            _note(event="transport_retry", try_=k, seconds=round(time.time() - t1, 2), error=last)
            if k < attempts - 1:
                time.sleep(2.5 * (k + 1))
            continue
        secs = round(time.time() - t1, 2)
        if r.status_code >= 400:
            last = redact_secret(f"HTTP {r.status_code}: {r.text[:600]}", tok)
            _note(event="http_error", try_=k, status=r.status_code, seconds=secs, error=last)
            if r.status_code == 429 and n429 < MAX_429_TRIES:
                n429, k = n429 + 1, k - 1  # does not use up an ordinary retry
                time.sleep(min(60.0, 5.0 * 2 ** (n429 - 1)) * random.uniform(0.75, 1.25))
                continue
            if r.status_code in RETRY_HTTP:
                if k < attempts - 1:
                    time.sleep(2.5 * (k + 1))
                continue
            if r.status_code == 400 and _is_context_overflow_error(400, last):
                raise ContextOverflowError(last)
            raise RuntimeError(last)
        d = r.json()
        msg, u = d["choices"][0]["message"], d.get("usage") or {}
        names = {"returned_model": str(d.get("model")), "deployment": str(r.headers.get("x-vertex-ai-model"))}
        cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        cost = ((u["prompt_tokens"] - cached) * PRICE[0] + cached * PRICE[1] + u["completion_tokens"] * PRICE[2]) / 1e6
        _ctx.cost += cost
        _fuse.add_cost(cost)
        _note(event="ok", try_=k, seconds=secs, requested_model=model, **names, usage=u,
              finish_reason=d["choices"][0].get("finish_reason"), reasoning_chars=len(msg.get("reasoning_content") or ""))
        with _lock:
            changed = _first.setdefault("returned_model", names["returned_model"]) != names["returned_model"]
        if changed:
            _stop.set()
            raise RuntimeError(f"model changed: {_first['returned_model']} -> {names['returned_model']}")
        _ctx.reasoning.append(msg.get("reasoning_content") or "")
        return d, time.time() - t0
    raise TransportAPIError(f"transport failed after {attempts} tries: {last}")


def main() -> int:
    global _fuse, _log_path
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    manifest = json.loads((args.instances_dir / "manifest.json").read_text(encoding="utf-8"))
    chosen = select_cases(manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    info = {"model": MODEL, "thinking": THINKING, "max_output_tokens": MAX_OUTPUT_TOKENS, "price_usd_per_m": PRICE}
    (args.out / "settings.json").write_text(json.dumps(
        {**info, "arm": ARM, "seed": SEED, "max_steps": 40, "max_attempt_seconds": 900, "workers": args.workers,
         "pool_manifest_sha256": manifest.get("manifest_sha256"), "by_family": chosen}, indent=2) + "\n", encoding="utf-8")

    eval_kernel.call_llm_httpx = call_deepseek
    _log_path = args.out / "requests.jsonl"
    jobs = [(f, c) for f, cids in chosen.items() for c in cids]
    random.Random(SEED).shuffle(jobs)
    prev = [args.out / f / ARM / c / "result.json" for f, c in jobs]
    _fuse = BudgetFuse(args.max_usd, sum(json.loads(p.read_text()).get("est_cost_usd", 0.0) for p in prev if p.exists()))
    policies = {f: make_rq2_policy(ARM, family=f) for f in QUOTAS}

    def run_one(job: tuple[str, str]) -> str:
        fam, cid = job
        adir = args.out / fam / ARM / cid
        if (adir / "result.json").exists():
            return f"{cid}: cached"
        if _stop.is_set() or not _fuse.can_launch():
            return f"{cid}: SKIPPED (budget or model change)"
        _ctx.case, _ctx.reasoning, _ctx.cost = cid, [], 0.0
        cdir = args.instances_dir / cid / "input"
        s = eval_kernel.evaluate_attempt(
            policy=policies[fam], task_prompt=(cdir / "prompt.md").read_text(encoding="utf-8"),
            input_data_dir=cdir / "data", attempt_dir=adir, work_root=WORK_ROOT, model=MODEL, max_steps=40,
            max_tokens=MAX_OUTPUT_TOKENS, max_attempt_seconds=900.0, http_timeout_s=360.0, max_transport_retries=2,
            api_base_url=URL, api_style="vertex", api_key="unused")
        s["est_cost_usd"] = round(_ctx.cost, 6)
        (adir / "result.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return f"{cid}: {s['termination']} turns={s['llm_turns']} {s['seconds']}s ${_ctx.cost:.3f} total=${_fuse.spent_usd:.2f}"

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(concurrent.futures.as_completed([ex.submit(run_one, j) for j in jobs]), 1):
            print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)
    summarize(args.instances_dir, args.out, chosen, {**info, **_first})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
