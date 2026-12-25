"""Parallel resumable benchmark runner + official scorer using immutable eval_kernel.py."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval_kernel import PYTHON_BIN, evaluate_attempt  # noqa: E402
from policy import INSPECT_GEO_PY, AgentPolicy, make_policy  # noqa: E402
from tasks import GWB_ROOT, REPO_ROOT, TASKS  # noqa: E402

RUNS_ROOT = REPO_ROOT / "runs"
WORK_ROOT = REPO_ROOT / ".work"


def score_run(run_dir: Path, instance_dir: Path) -> dict:
    py = str(Path(PYTHON_BIN) / "python3") if (Path(PYTHON_BIN) / "python3").exists() else sys.executable
    scorer = GWB_ROOT / "src/agent/score_subagent_runs.py"
    usage_path = run_dir / "usage.json"
    cmd = [py, "-I", str(scorer), str(run_dir), str(instance_dir)]
    if usage_path.exists():
        cmd.append(str(usage_path))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(f"\n=== SCORING {run_dir.name} ===", flush=True)
    if proc.stdout:
        print(proc.stdout.strip(), flush=True)
    if proc.stderr:
        print("[SCORER STDERR]", proc.stderr.strip(), flush=True)
    sp = run_dir / "score.json"
    return json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}


def run_suite(
    suite_name: str,
    task_counts: list[tuple[str, int]],
    *,
    policy: AgentPolicy,
    model: str = "qwen4-35b-a3b",
    max_steps: int = 25,
    thinking_budget: int = 6144,
    max_tokens: int = 12288,
    max_workers: int = 2,
    memory_max: str = "4G",
    temperature: float = 0.2,
) -> dict:
    suite_dir = RUNS_ROOT / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "config.json").write_text(
        json.dumps(
            {
                "suite_name": suite_name,
                "policy_name": policy.name,
                "policy_prompt_chars": len(policy.system_prompt),
                "workspace_tools": sorted(policy.workspace_tools.keys()),
                "model": model,
                "max_steps": max_steps,
                "thinking_budget": thinking_budget,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "memory_max": memory_max,
                "sandbox": f"systemd_cgroup_{memory_max}+bwrap_pid_net_ro_data",
                "tasks": task_counts,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (suite_dir / "policy_prompt.txt").write_text(policy.system_prompt, encoding="utf-8")

    jobs: list[tuple[str, str, Path]] = []
    for task_name, count in task_counts:
        assert task_name in TASKS, f"Unknown task {task_name}"
        run_dir = suite_dir / task_name
        run_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, count + 1):
            att = f"a{i:02d}"
            jobs.append((task_name, att, run_dir / att))

    t0 = time.time()
    usage_by_task: dict[str, dict] = {t: {} for t, _ in task_counts}
    total_cost = 0.0

    def _worker(job: tuple[str, str, Path]):
        task_name, att, att_dir = job
        res_file = att_dir / "result.json"
        if res_file.exists():
            res = json.loads(res_file.read_text(encoding="utf-8"))
            res["resumed"] = True
            return task_name, att, res
        spec = TASKS[task_name]
        prompt = spec.prompt_path.read_text(encoding="utf-8")
        res = evaluate_attempt(
            policy=policy,
            task_prompt=prompt,
            input_data_dir=spec.input_data_dir,
            attempt_dir=att_dir,
            work_root=WORK_ROOT,
            model=model,
            max_steps=max_steps,
            thinking_budget=thinking_budget,
            max_tokens=max_tokens,
            memory_max=memory_max,
            temperature=temperature,
        )
        return task_name, att, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            task_name, att, res = fut.result()
            usage_by_task[task_name][att] = {
                "llm_turns": res["llm_turns"],
                "tool_uses": res["tool_uses"],
                "seconds": res["seconds"],
                "tokens": res["completion_tokens"],
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "est_cost_rmb": res["est_cost_rmb"],
                "termination": res["termination"],
                "leaked": res["leaked"],
            }
            total_cost += res["est_cost_rmb"]
            print(
                f"DONE {task_name}/{att}: term={res['termination']} turns={res['llm_turns']} "
                f"tools={res['tool_uses']} sec={res['seconds']} cost=¥{res['est_cost_rmb']:.4f} ans={res['has_answer']}",
                flush=True,
            )

    scores = {}
    for task_name, _ in task_counts:
        run_dir = suite_dir / task_name
        (run_dir / "usage.json").write_text(
            json.dumps(usage_by_task[task_name], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        scores[task_name] = score_run(run_dir, TASKS[task_name].instance_dir)

    overall = {
        "suite_name": suite_name,
        "policy_name": policy.name,
        "sandbox": f"systemd_cgroup_{memory_max}+bwrap_pid_net_ro_data",
        "elapsed_seconds": round(time.time() - t0, 1),
        "total_runs": len(jobs),
        "total_est_cost_rmb": round(total_cost, 4),
        "tasks": {t: scores[t].get("summary", {}) for t, _ in task_counts},
    }
    (suite_dir / "summary.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n=== SUITE SUMMARY ===", flush=True)
    print(json.dumps(overall, indent=2, ensure_ascii=False), flush=True)
    return overall


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--mode", default="baseline", choices=["baseline", "toolkit", "meta_rsi"])
    ap.add_argument("--policy-file", default="", help="Path to text file with meta_rsi prompt suffix")
    ap.add_argument("--with-toolkit", action="store_true", help="Attach inspect_geo.py alongside meta_rsi")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--thinking-budget", type=int, default=6144)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--memory-max", default="4G")
    args = ap.parse_args()

    suffix = Path(args.policy_file).read_text(encoding="utf-8") if args.policy_file else ""
    pol = make_policy(args.mode, custom_prompt_suffix=suffix)
    if args.with_toolkit and not pol.workspace_tools:
        pol.workspace_tools["inspect_geo.py"] = INSPECT_GEO_PY
        pol.system_prompt += (
            "\n- A read-only generic workspace inspector is mounted at `/work/tools/inspect_geo.py`. "
            "Run `python3 /work/tools/inspect_geo.py data` in Step 1 to inspect all files, rasters, vectors, tables, and XML metadata in one call.\n"
        )
        pol.name = f"{pol.name}+toolkit"

    pairs = []
    for item in args.tasks.split(","):
        k, v = item.strip().split(":")
        pairs.append((k, int(v)))

    run_suite(
        args.suite,
        pairs,
        policy=pol,
        model=args.model,
        max_workers=args.workers,
        max_steps=args.max_steps,
        thinking_budget=args.thinking_budget,
        max_tokens=args.max_tokens,
        memory_max=args.memory_max,
    )
