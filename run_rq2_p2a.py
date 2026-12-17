#!/usr/bin/env python3
"""Confirmatory P2a Tool-First Cue Experiment Orchestrator (`run_rq2_p2a.py`).

Implements the pre-registered `PREREG_V2A` execution contract (`docs/PREREG_V2A.md`):
  - Primary Family `R` (`80` sealed instances `7300..7379`: `20 h1 / 30 h2 / 30 h3`,
    balanced `20/20/20/20` across `ber/hel/mel/vie`) × 3 arms
    (`a5_passive_ksys`, `a7_active`, `a7_tf`) = `240` interleaved jobs/model.
  - Secondary Negative Control `R_oos` (`10` instances `7380..7389`) × 2 arms
    (`a7_active`, `a7_tf`) = `20` interleaved jobs/model (`520` total across `qwen4` & `gemma4`).
  - Reuses Stage-6 pinned model profiles (`CONFIRMATORY_PROFILES`), decoding parameters,
    `http_timeout_s=360.0`, `cmd_timeout_s=180`, `max_attempt_seconds=900.0`, `max_steps=40`,
    `max_transport_retries=2`, `seed=None`, `schedule_seed=20261211`, clean-tree guard,
    attempt-level `transport_error` retry with `.transport_retry_{k}` backup, and
    restart-safe `CACHED` skip.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_p2a import (  # noqa: E402
    P2A_OOS_ARMS,
    P2A_PRIMARY_ARMS,
    analyze_p2a_confirmatory,
    load_p2a_cells_from_dir,
)
from eval_kernel import API_BASE_URL, API_STYLE, evaluate_attempt  # noqa: E402
from rq2_runner import WORK_ROOT, analyze_rq2, make_rq2_policy  # noqa: E402
from run_rq2_confirmatory import (  # noqa: E402
    CONFIRMATORY_PROFILES,
    DEFAULT_SCHEDULE_SEED,
    PINNED_CMD_TIMEOUT_S,
    PINNED_HTTP_TIMEOUT_S,
    PINNED_MAX_ATTEMPT_SECONDS,
    PINNED_MAX_STEPS,
    PINNED_MAX_TRANSPORT_RETRIES,
    _write_infra_failure_result,
)

P2A_FAMILIES: tuple[str, ...] = ("R", "R_oos")
P2A_ARMS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "R": P2A_PRIMARY_ARMS,
    "R_oos": P2A_OOS_ARMS,
}

P2A_FROZEN_PROVENANCE_FILES: tuple[str, ...] = (
    "benchmarks/score.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "policy.py",
    "sandbox_podman.py",
    "eval_kernel.py",
    "rq2_runner.py",
    "analyze_rq2_confirmatory.py",
    "analyze_rq2_p2a.py",
    "run_rq2_p2a.py",
    "colab/serve_model_local.sh",
    "colab/tool_chat_template_gemma4.jinja",
    "tools_rq2/capsules.py",
    "tools_rq2/radiometry.py",
)


def collect_p2a_code_integrity_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Collect git HEAD, dirty status, and exact SHA-256 digests of all P2a frozen files."""
    frozen_file_shas: dict[str, str] = {}
    for rel in P2A_FROZEN_PROVENANCE_FILES:
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing P2a frozen artifact: {fp}")
        frozen_file_shas[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()

    git_head: str | None = None
    git_dirty: bool | None = None
    git_dirty_files: list[str] = []
    try:
        head_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        git_head = head_proc.stdout.strip()
        st_tracked = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        st_frozen = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--", *P2A_FROZEN_PROVENANCE_FILES],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        dirty_lines = sorted(
            {
                ln.strip()
                for ln in (st_tracked.stdout.splitlines() + st_frozen.stdout.splitlines())
                if ln.strip()
            }
        )
        git_dirty = bool(dirty_lines)
        git_dirty_files = dirty_lines
    except (OSError, subprocess.SubprocessError):
        git_head = None
        git_dirty = None
        git_dirty_files = []

    return {
        "git_head": git_head,
        "git_dirty": git_dirty,
        "git_dirty_files": git_dirty_files,
        "frozen_file_shas": frozen_file_shas,
    }


def build_p2a_schedule(
    case_ids: list[str],
    arms: list[str] | tuple[str, ...],
    *,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
) -> list[tuple[str, str]]:
    """Block-randomized schedule: shuffle instance blocks and arm order inside each block."""
    rng = random.Random(schedule_seed)
    blocks = list(case_ids)
    rng.shuffle(blocks)
    jobs: list[tuple[str, str]] = []
    for cid in blocks:
        arm_order = list(arms)
        rng.shuffle(arm_order)
        for arm in arm_order:
            jobs.append((arm, cid))
    return jobs


def run_p2a_family(
    instances_dir: Path,
    out_dir: Path,
    *,
    family: str,
    profile: str,
    workers: int = 12,
    memory_max: str = "4G",
    model_override: str | None = None,
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    max_steps: int = PINNED_MAX_STEPS,
    max_attempt_seconds: float = PINNED_MAX_ATTEMPT_SECONDS,
    cmd_timeout_s: int = PINNED_CMD_TIMEOUT_S,
    http_timeout_s: float = PINNED_HTTP_TIMEOUT_S,
    max_transport_retries: int = PINNED_MAX_TRANSPORT_RETRIES,
    allow_dirty: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute one P2a `(family, profile)` cell with block-randomized arm interleaving."""
    if family not in P2A_ARMS_BY_FAMILY:
        raise ValueError(f"Unknown P2a family {family!r}; expected one of {P2A_FAMILIES}")
    if profile not in CONFIRMATORY_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(CONFIRMATORY_PROFILES)}")

    provenance = collect_p2a_code_integrity_provenance(repo_root)
    if provenance["git_dirty"] is True and not allow_dirty:
        raise RuntimeError(
            "REFUSED: live P2a confirmatory execution blocked on dirty git tree "
            f"({provenance['git_dirty_files'][:5]}). Commit/tag cleanly or pass --allow-dirty explicitly."
        )

    spec = CONFIRMATORY_PROFILES[profile]
    eff_model = model_override or spec["model"]
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    fam_insts = [m for m in manifest["instances"] if str(m.get("rq2_family", "")) == family]
    case_ids = [str(m["case"]) for m in fam_insts]
    if not case_ids:
        raise ValueError(f"No instances with rq2_family={family!r} found in {instances_dir / 'manifest.json'}")

    arms = list(P2A_ARMS_BY_FAMILY[family])
    policies = {
        arm: make_rq2_policy(arm, family=family, system_suffix=spec["system_suffix"])
        for arm in arms
    }
    jobs = build_p2a_schedule(case_ids, arms, schedule_seed=schedule_seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "mode": "p2a_confirmatory",
                "profile": profile,
                "model_spec": spec,
                "model": eff_model,
                "instances_dir": str(instances_dir),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "family": family,
                "n_instances": len(case_ids),
                "arms": arms,
                "interleaved_blocks": True,
                "seed": None,
                "schedule_seed": schedule_seed,
                "max_steps": max_steps,
                "max_attempt_seconds": max_attempt_seconds,
                "cmd_timeout_s": cmd_timeout_s,
                "http_timeout_s": http_timeout_s,
                "max_transport_retries": max_transport_retries,
                "workers": workers,
                "memory_max": memory_max,
                "api_base_url": api_base_url,
                "api_style": api_style,
                "git_head": provenance["git_head"],
                "git_dirty": provenance["git_dirty"],
                "git_dirty_files": provenance["git_dirty_files"],
                "frozen_file_shas": provenance["frozen_file_shas"],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    def _run_one(job: tuple[str, str]):
        arm, cid = job
        adir = out_dir / arm / cid
        rf = adir / "result.json"
        if rf.exists():
            cached_res = json.loads(rf.read_text(encoding="utf-8"))
            if cached_res.get("termination") != "transport_error" or int(
                cached_res.get("attempt_retries_used", 0)
            ) >= max_transport_retries:
                return arm, cid, cached_res, True

        cdir = instances_dir / cid
        prompt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
        last_res: dict[str, Any] | None = None
        for retry_idx in range(max_transport_retries + 1):
            if retry_idx > 0 and adir.exists():
                backup = adir.parent / f"{cid}.transport_retry_{retry_idx - 1}"
                if backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
                adir.rename(backup)
            try:
                res = evaluate_attempt(
                    policy=policies[arm],
                    task_prompt=prompt,
                    input_data_dir=cdir / "input/data",
                    attempt_dir=adir,
                    work_root=WORK_ROOT,
                    model=eff_model,
                    max_steps=max_steps,
                    cmd_timeout_s=cmd_timeout_s,
                    max_attempt_seconds=max_attempt_seconds,
                    http_timeout_s=http_timeout_s,
                    max_transport_retries=max_transport_retries,
                    memory_max=memory_max,
                    temperature=spec["temperature"],
                    top_p=spec["top_p"],
                    top_k=spec["top_k"],
                    seed=None,
                    api_base_url=api_base_url,
                    api_style=api_style,
                )
            except Exception as exc:
                res = _write_infra_failure_result(
                    adir,
                    model=eff_model,
                    policy_name=arm,
                    error=f"{type(exc).__name__}: {exc}",
                    retries_used=retry_idx,
                    cmd_timeout_s=cmd_timeout_s,
                    max_attempt_seconds=max_attempt_seconds,
                    http_timeout_s=http_timeout_s,
                )
            res["attempt_retries_used"] = retry_idx
            (adir / "result.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            last_res = res
            if res.get("termination") != "transport_error":
                break
            if retry_idx < max_transport_retries:
                time.sleep(5.0 * (retry_idx + 1))

        assert last_res is not None
        return arm, cid, last_res, False

    total_jobs = len(jobs)
    done_count = 0
    t0 = time.time()
    print(
        f"=== Confirmatory P2a [{profile} / {family}]: {len(case_ids)} instances x {len(arms)} arms "
        f"= {total_jobs} interleaved jobs (workers={workers}) ===",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            arm, cid, res, cached = fut.result()
            done_count += 1
            tag = "CACHED" if cached else f"{res['seconds']}s"
            if done_count % 10 == 0 or done_count == total_jobs or not cached:
                elapsed = time.time() - t0
                print(
                    f"  [{done_count:3d}/{total_jobs}] {arm:18s} {cid}: term={res['termination']:16s} "
                    f"turns={res['llm_turns']:2d} {tag:>7s} ans={res['has_answer']} (wall={elapsed:.0f}s)",
                    flush=True,
                )

    return analyze_rq2(instances_dir, out_dir, arms, family=family)


def run_p2a_analysis(
    out_root: Path,
    *,
    profiles: list[str] = ["qwen4", "gemma4"],
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    expected_n_per_model: int = 80,
    expected_n_oos: int = 10,
) -> dict[str, Any]:
    """Run final pre-registered P2a fixed-sequence analysis (`PREREG_V2A`)."""
    cells_r, cells_oos = load_p2a_cells_from_dir(out_root, profiles=profiles, include_oos=True)
    report = analyze_p2a_confirmatory(
        cells_r,
        cells_oos=cells_oos,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        expected_n_per_model=expected_n_per_model,
        expected_n_oos=expected_n_oos,
    )
    (out_root / "p2a_confirmatory_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Confirmatory P2a Tool-First Cue Orchestrator (PREREG_V2A)")
    ap.add_argument("--instances-dir", default=str(REPO_ROOT / "benchmarks/rq2_p2a_confirmatory"))
    ap.add_argument("--out-root", default=str(REPO_ROOT / "runs/rq2_p2a_confirmatory"))
    ap.add_argument("--profile", choices=sorted(CONFIRMATORY_PROFILES), default=None)
    ap.add_argument("--families", default="R,R_oos", help="Comma-separated P2a families (R,R_oos)")
    ap.add_argument("--schedule-seed", type=int, default=DEFAULT_SCHEDULE_SEED)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--model", default=None, help="Optional served model-name override")
    ap.add_argument("--api-base-url", default="http://127.0.0.1:18000/v1/chat/completions")
    ap.add_argument("--api-style", default="vllm")
    ap.add_argument("--allow-dirty", action="store_true", help="Override clean-tree guard explicitly")
    ap.add_argument("--analyze-p2a", action="store_true", help="Run final P2a fixed-sequence confirmatory SAP")
    ap.add_argument("--profiles", default="qwen4,gemma4", help="Profiles for --analyze-p2a")
    ap.add_argument("--alpha-onesided", type=float, default=0.025)
    ap.add_argument("--ni-margin", type=float, default=0.075)
    ap.add_argument("--expected-n", type=int, default=80)
    ap.add_argument("--expected-n-oos", type=int, default=10)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    inst_dir = Path(args.instances_dir)
    out_root = Path(args.out_root)

    if args.analyze_p2a:
        profs = [p.strip() for p in args.profiles.split(",") if p.strip()]
        rep = run_p2a_analysis(
            out_root,
            profiles=profs,
            alpha_onesided=args.alpha_onesided,
            ni_margin=args.ni_margin,
            expected_n_per_model=args.expected_n,
            expected_n_oos=args.expected_n_oos,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if not args.profile:
        raise SystemExit("ERROR: --profile is required unless --analyze-p2a is set.")

    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    for fam in fams:
        if fam not in P2A_FAMILIES:
            raise ValueError(f"Unknown P2a family {fam!r}; expected subset of {P2A_FAMILIES}")
        run_p2a_family(
            inst_dir,
            out_root / args.profile / fam,
            family=fam,
            profile=args.profile,
            workers=args.workers,
            memory_max=args.memory_max,
            model_override=args.model,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            schedule_seed=args.schedule_seed,
            allow_dirty=args.allow_dirty,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
