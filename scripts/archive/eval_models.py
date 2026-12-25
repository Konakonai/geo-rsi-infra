"""Multi-Model Benchmark Evaluator for geo-rsi-infra (Phase 3).

Runs bare `gen_00` (`BASE_SYSTEM_PROMPT`, single `bash` tool, `max_steps=25`) across any
manifest-backed benchmark directory (e.g., `benchmarks/rq2_t1_paired80` or future 150-task
suite) against any OpenAI-compatible endpoint (local Colab vLLM, Vertex AI, Gemini, Azure,
Bailian), with idempotent checkpoint resume (`result.json`) and five-state scoring.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.score import classify_failure, flatten, score_answer  # noqa: E402
from eval_kernel import API_BASE_URL, API_STYLE, evaluate_attempt  # noqa: E402
from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402
from rq2_runner import annotate_trajectory  # noqa: E402

WORK_ROOT = REPO_ROOT / ".work"


def run_eval(
    instances_dir: Path,
    out_dir: Path,
    *,
    model: str,
    repeats: int = 1,
    workers: int = 8,
    max_steps: int = 25,
    temperature: float = 0.2,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    system_suffix: str = "",
    limit: int | None = None,
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
    memory_max: str = "4G",
) -> dict[str, Any]:
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    inst_list = manifest["instances"][:limit] if limit else manifest["instances"]
    meta_by_id = {m["case"]: m for m in inst_list}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "instances_dir": str(instances_dir),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "model": model,
                "repeats": repeats,
                "n_instances": len(inst_list),
                "max_steps": max_steps,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "system_suffix": system_suffix,
                "api_base_url": api_base_url,
                "api_style": api_style,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    sys_p = BASE_SYSTEM_PROMPT + (f"\n{system_suffix.strip()}\n" if system_suffix.strip() else "")
    pol = AgentPolicy(name="gen_00", system_prompt=sys_p)
    jobs = [(m["case"], f"a{r:02d}") for m in inst_list for r in range(1, repeats + 1)]
    t0 = time.time()
    done = 0

    def _one(job: tuple[str, str]):
        cid, att = job
        adir = out_dir / cid / att
        rf = adir / "result.json"
        if rf.exists():
            return cid, att, json.loads(rf.read_text(encoding="utf-8")), True
        cdir = instances_dir / cid
        prompt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
        att_seed = (seed * 100 + int(att[1:])) if seed is not None else None
        res = evaluate_attempt(
            policy=pol,
            task_prompt=prompt,
            input_data_dir=cdir / "input/data",
            attempt_dir=adir,
            work_root=WORK_ROOT,
            model=model,
            max_steps=max_steps,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=att_seed,
            memory_max=memory_max,
            api_base_url=api_base_url,
            api_style=api_style,
        )
        return cid, att, res, False

    print(f"=== Multi-Model Eval: {model} on {len(inst_list)} cases x {repeats} = {len(jobs)} jobs ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            cid, att, res, cached = fut.result()
            done += 1
            if done % 10 == 0 or done == len(jobs) or not cached:
                print(
                    f"  [{done:3d}/{len(jobs)}] {cid}/{att}: term={res['termination']:9s} "
                    f"turns={res['llm_turns']:2d} sec={res['seconds']:5.1f}s ans={res['has_answer']} "
                    f"(wall={time.time()-t0:.0f}s)",
                    flush=True,
                )

    # Score & aggregate
    rows = []
    for cid, att in jobs:
        adir = out_dir / cid / att
        cdir = instances_dir / cid
        res = json.loads((adir / "result.json").read_text(encoding="utf-8"))
        truth = json.loads((cdir / "hidden/truth.json").read_text(encoding="utf-8"))
        audit = json.loads((cdir / "hidden/audit.json").read_text(encoding="utf-8"))
        try:
            ans = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
            assert isinstance(ans, dict)
        except (OSError, ValueError, AssertionError):
            sc = {"pass": False, "diagnosis_state": "no_valid_answer", "label": "no_valid_answer"}
        else:
            v = score_answer(truth, ans)
            sc = {**v, **classify_failure(flatten({str(k): val for k, val in ans.items()}), v, truth, audit)}
        mech = annotate_trajectory(adir, meta_by_id[cid])
        rows.append({"case": cid, "attempt": att, **meta_by_id[cid], **res, **sc, **mech})

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        n_pass = sum(1 for r in sub if r["pass"])
        labels: dict[str, int] = {}
        states: dict[str, int] = {}
        for r in sub:
            labels[r["label"]] = labels.get(r["label"], 0) + 1
            states[r["diagnosis_state"]] = states.get(r["diagnosis_state"], 0) + 1
        return {
            "n": n,
            "passed": n_pass,
            "pass_rate": round(n_pass / max(n, 1), 4),
            "avg_turns": round(sum(r.get("llm_turns", 0) for r in sub) / max(n, 1), 2),
            "avg_seconds": round(sum(r.get("seconds", 0.0) for r in sub) / max(n, 1), 1),
            "total_cost_rmb": round(sum(r.get("est_cost_rmb", 0.0) for r in sub), 4),
            "obs_rate": round(sum(r["key_fact_in_obs"] for r in sub) / max(n, 1), 4),
            "self_trunc_rate": round(sum(r["used_self_truncation"] for r in sub) / max(n, 1), 4),
            "labels": labels,
            "states": states,
        }

    summary = {
        "model": model,
        "overall": _agg(rows),
        "by_stratum": {
            st: _agg([r for r in rows if r.get("stratum") == st])
            for st in sorted({r.get("stratum", "unknown") for r in rows})
        },
        "by_family": {
            fam: _agg([r for r in rows if r.get("family") == fam])
            for fam in sorted({r.get("family", "unknown") for r in rows})
        },
        "by_transfer_tier": {
            tr: _agg([r for r in rows if r.get("transfer_tier") == tr])
            for tr in sorted({r.get("transfer_tier", "unknown") for r in rows})
        },
        "by_city": {
            c: _agg([r for r in rows if r.get("city") == c])
            for c in sorted({r.get("city", "unknown") for r in rows})
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "records.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--system-suffix", default="", help="Optional suffix appended to BASE_SYSTEM_PROMPT (e.g. 'Reasoning strength: high')")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--api-base-url", default=API_BASE_URL)
    ap.add_argument("--api-style", default=API_STYLE)
    ap.add_argument("--memory-max", default="4G")
    args = ap.parse_args()
    run_eval(
        Path(args.instances_dir),
        Path(args.out_dir),
        model=args.model,
        repeats=args.repeats,
        workers=args.workers,
        max_steps=args.max_steps,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        system_suffix=args.system_suffix,
        limit=args.limit,
        api_base_url=args.api_base_url,
        api_style=args.api_style,
        memory_max=args.memory_max,
    )
