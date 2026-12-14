#!/usr/bin/env python3
"""Frozen Confirmatory RQ2 Orchestrator & Deterministic 40-Instance Anchor Selector (`run_rq2_confirmatory.py`).

Implements the pre-registered confirmatory RQ2 execution contract (`docs/PREREG_V1.md` §4):
  1. Deterministic 40-instance anchor subset selection (`select_anchor_subset_40`):
       - Exact proportional stratum quotas:
           R: h1=10, h2=15, h3=15 (total 40)
           N: h1=16, h2=24        (total 40)
           S: h1=10, h2=14, h3=16 (total 40; matches 25/35/40 confirmatory S strata)
       - Round-robin remainder cursor across canonical city order
         `(vienna, berlin, helsinki, melbourne)` guarantees exact 10/10/10/10 city balance
         in every family.
       - Writes `anchor_subset_40.json` with its canonical SHA-256 digest before any rollout.
  2. Interleaved block-randomized execution (`build_interleaved_confirmatory_schedule`):
       - All 100 instances/family execute the 4 core arms
         (`a4_passive`, `a5_passive_ksys`, `a6_passive_kstdout`, `a7_active`).
       - The 40 anchor instances execute all 9 arms (4 core + 5 anchor arms:
         `a1_bare`, `a2_ksys_only`, `a8_active_ksys`, `a7_opaque`, `a4_decoy`)
         interleaved within the SAME randomized instance block (zero temporal confound).
       - Pinned confirmatory parameters: `seed=None`, `schedule_seed=20261211`,
         `max_steps=40`, `max_attempt_seconds=900.0`, `cmd_timeout_s=180`,
         `http_timeout_s=180.0`, `max_transport_retries=2`.
  3. Attempt-level infrastructure retry (`<= 2` retries strictly on `transport_error` or
     sandbox launch exception) and final 6-cell confirmatory graphical Holm invocation
     (`expected_n_per_cell=100`).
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
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import analyze_confirmatory_rq2  # noqa: E402
from eval_kernel import API_BASE_URL, API_STYLE, evaluate_attempt  # noqa: E402
from rq2_runner import (  # noqa: E402
    V2_ANCHOR_ARMS,
    V2_CORE_ARMS,
    WORK_ROOT,
    analyze_rq2,
    make_rq2_policy,
)

CITIES_ORDER: tuple[str, ...] = ("vienna", "berlin", "helsinki", "melbourne")
CONFIRMATORY_FAMILIES: tuple[str, ...] = ("R", "N", "S")

# Exact proportional 40-instance anchor quotas per family (40% of 100 confirmatory instances):
# R: 25/38/37 -> 10/15/15; N: 40/60 -> 16/24; S: 25/35/40 -> 10/14/16.
# Stratum remainders mod 4 sum to a multiple of 4 in every family (R: 2+3+3=8, N: 0+0=0, S: 2+2+0=4),
# guaranteeing exact 10/10/10/10 city balance via the round-robin cursor.
ANCHOR_QUOTAS: dict[str, dict[int, int]] = {
    "R": {1: 10, 2: 15, 3: 15},
    "N": {1: 16, 2: 24},
    "S": {1: 10, 2: 14, 3: 16},
}

CONFIRMATORY_PROFILES: dict[str, dict[str, Any]] = {
    "qwen4": {
        "model": "qwen4-35b-a3b",
        "repo": "Qwen/Qwen4-35B-A3B-FP8",
        "revision": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
        "temperature": 0.2,
        "top_p": None,
        "top_k": None,
        "system_suffix": "",
        "vllm_max_num_seqs": 32,
    },
    "gemma4": {
        "model": "gemma4-26b-a4b-fp8",
        "repo": "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic",
        "revision": "24225d6fc3613bb4367d1b48953d2c35722c9135",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "system_suffix": "",
        "vllm_max_num_seqs": 24,
    },
}

DEFAULT_SCHEDULE_SEED = 20261211
DEFAULT_ANCHOR_SEED = 20261211
PINNED_MAX_STEPS = 40
PINNED_MAX_ATTEMPT_SECONDS = 900.0
PINNED_CMD_TIMEOUT_S = 180
PINNED_HTTP_TIMEOUT_S = 180.0
PINNED_MAX_TRANSPORT_RETRIES = 2

FROZEN_PROVENANCE_FILES: tuple[str, ...] = (
    "benchmarks/score.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "policy.py",
    "sandbox_podman.py",
    "eval_kernel.py",
    "rq2_runner.py",
    "analyze_rq2_confirmatory.py",
    "run_rq2_confirmatory.py",
    "colab/serve_model_local.sh",
    "colab/tool_chat_template_gemma4.jinja",
    "tools_rq2/capsules.py",
    "tools_rq2/radiometry.py",
    "tools_rq2/osm_graph.py",
    "tools_rq2/gtfs_service.py",
    "tools_rq2/deaccumulate.py",
    "tools_rq2/decoy_stats.py",
    "tools_rq2/opaque_pack.py",
)


def collect_code_integrity_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Collect git HEAD, dirty status, and exact SHA-256 digests of all frozen confirmatory files."""
    frozen_file_shas: dict[str, str] = {}
    for rel in FROZEN_PROVENANCE_FILES:
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing frozen confirmatory artifact: {fp}")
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
            ["git", "-C", str(repo_root), "status", "--porcelain", "--", *FROZEN_PROVENANCE_FILES],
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


def select_anchor_subset_40(
    manifest_or_path: dict[str, Any] | Path | str,
    *,
    seed: int = DEFAULT_ANCHOR_SEED,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministically select 40 anchor instances/family with exact 10/10/10/10 city balance."""
    if isinstance(manifest_or_path, (str, Path)):
        manifest = json.loads(Path(manifest_or_path).read_text(encoding="utf-8"))
    else:
        manifest = manifest_or_path

    instances = manifest.get("instances", [])
    by_family: dict[str, list[str]] = {}
    city_counts_by_family: dict[str, dict[str, int]] = {}
    stratum_counts_by_family: dict[str, dict[str, int]] = {}

    for fam in CONFIRMATORY_FAMILIES:
        rng = random.Random(seed)
        c_ptr = 0
        quotas = ANCHOR_QUOTAS[fam]
        fam_insts = [inst for inst in instances if str(inst.get("rq2_family", "")) == fam]
        buckets: dict[tuple[int, str], list[str]] = {}
        meta_by_cid: dict[str, dict[str, Any]] = {}
        for inst in fam_insts:
            cid = str(inst["case"])
            h = int(inst["difficulty_h"])
            city = str(inst["city"]).lower()
            buckets.setdefault((h, city), []).append(cid)
            meta_by_cid[cid] = inst

        picked: list[str] = []
        for h in sorted(quotas):
            q_h = quotas[h]
            base = q_h // len(CITIES_ORDER)
            rem = q_h % len(CITIES_ORDER)
            city_quota = {c: base for c in CITIES_ORDER}
            for k in range(rem):
                city_quota[CITIES_ORDER[(c_ptr + k) % len(CITIES_ORDER)]] += 1
            c_ptr = (c_ptr + rem) % len(CITIES_ORDER)

            for city in CITIES_ORDER:
                need = city_quota[city]
                bucket = sorted(buckets.get((h, city), []))
                if len(bucket) < need:
                    raise ValueError(
                        f"Insufficient instances for family={fam} h={h} city={city}: "
                        f"need {need}, have {len(bucket)}"
                    )
                rng.shuffle(bucket)
                picked.extend(bucket[:need])

        if len(picked) != 40 or len(set(picked)) != 40:
            raise ValueError(f"Family {fam} expected 40 unique anchor cases, got {len(picked)}")

        city_cnt = Counter(str(meta_by_cid[c]["city"]).lower() for c in picked)
        if any(city_cnt.get(c, 0) != 10 for c in CITIES_ORDER):
            raise ValueError(f"Family {fam} failed 10/10/10/10 city balance: {dict(city_cnt)}")

        strat_cnt = Counter(int(meta_by_cid[c]["difficulty_h"]) for c in picked)
        if any(strat_cnt.get(h, 0) != q for h, q in quotas.items()):
            raise ValueError(f"Family {fam} failed stratum quota {quotas}: {dict(strat_cnt)}")

        by_family[fam] = picked
        city_counts_by_family[fam] = {c: city_cnt[c] for c in CITIES_ORDER}
        stratum_counts_by_family[fam] = {f"h{h}": strat_cnt[h] for h in sorted(quotas)}

    canonical_payload = json.dumps(by_family, sort_keys=True, separators=(",", ":")).encode("utf-8")
    subset_sha = hashlib.sha256(canonical_payload).hexdigest()

    result = {
        "seed": seed,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "quotas": {f: {f"h{h}": q for h, q in qs.items()} for f, qs in ANCHOR_QUOTAS.items()},
        "cities_order": list(CITIES_ORDER),
        "total_anchor_cases": sum(len(v) for v in by_family.values()),
        "anchor_subset_sha256": subset_sha,
        "city_counts_by_family": city_counts_by_family,
        "stratum_counts_by_family": stratum_counts_by_family,
        "by_family": by_family,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def build_interleaved_confirmatory_schedule(
    case_ids: list[str],
    anchor_case_ids: list[str] | set[str],
    *,
    core_arms: list[str] = V2_CORE_ARMS,
    anchor_arms: list[str] = V2_ANCHOR_ARMS,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
) -> list[tuple[str, str]]:
    """Block-randomized schedule interleaving core and anchor arms within each anchor instance block.

    Eliminates temporal confounding between primary core arms (`a4_passive`, `a5_passive_ksys`,
    `a6_passive_kstdout`, `a7_active`) and anchor arms (`a1_bare`, `a2_ksys_only`, `a8_active_ksys`,
    `a7_opaque`, `a4_decoy`) on the 40 shared anchor instances.
    """
    anchor_set = set(anchor_case_ids)
    missing = sorted(anchor_set - set(case_ids))
    if missing:
        raise ValueError(f"Anchor case IDs not present in family case_ids: {missing[:5]}")

    rng = random.Random(schedule_seed)
    blocks = list(case_ids)
    rng.shuffle(blocks)
    jobs: list[tuple[str, str]] = []
    for cid in blocks:
        arm_order = list(core_arms) + (list(anchor_arms) if cid in anchor_set else [])
        rng.shuffle(arm_order)
        for arm in arm_order:
            jobs.append((arm, cid))
    return jobs


def _write_infra_failure_result(
    attempt_dir: Path,
    *,
    model: str,
    policy_name: str,
    error: str,
    retries_used: int,
    cmd_timeout_s: int,
    max_attempt_seconds: float,
    http_timeout_s: float,
) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": model,
        "policy": policy_name,
        "sandbox": "infra_failure",
        "termination": "transport_error",
        "infra_error": error,
        "attempt_retries_used": retries_used,
        "llm_turns": 0,
        "tool_uses": 0,
        "seconds": 0.0,
        "cmd_timeout_s": cmd_timeout_s,
        "max_attempt_seconds": max_attempt_seconds,
        "http_timeout_s": http_timeout_s,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "est_cost_rmb": 0.0,
        "has_answer": False,
        "leaked": False,
    }
    (attempt_dir / "result.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def run_confirmatory_family(
    instances_dir: Path,
    out_dir: Path,
    *,
    family: str,
    profile: str,
    anchor_case_ids: list[str],
    anchor_subset_sha256: str,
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
    """Execute one confirmatory `(family, profile)` cell with interleaved core+anchor scheduling."""
    provenance = collect_code_integrity_provenance(repo_root)
    if provenance["git_dirty"] is True and not allow_dirty:
        raise RuntimeError(
            "REFUSED: live confirmatory execution blocked on dirty git tree "
            f"({provenance['git_dirty_files'][:5]}). Commit/tag cleanly or pass --allow-dirty explicitly."
        )

    spec = CONFIRMATORY_PROFILES[profile]
    eff_model = model_override or spec["model"]
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    fam_insts = [m for m in manifest["instances"] if str(m.get("rq2_family", "")) == family]
    case_ids = [str(m["case"]) for m in fam_insts]

    all_arms = list(V2_CORE_ARMS) + list(V2_ANCHOR_ARMS)
    policies = {
        arm: make_rq2_policy(arm, family=family, system_suffix=spec["system_suffix"])
        for arm in all_arms
    }
    jobs = build_interleaved_confirmatory_schedule(
        case_ids,
        anchor_case_ids,
        core_arms=V2_CORE_ARMS,
        anchor_arms=V2_ANCHOR_ARMS,
        schedule_seed=schedule_seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "mode": "confirmatory",
                "profile": profile,
                "model_spec": spec,
                "model": eff_model,
                "instances_dir": str(instances_dir),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "anchor_subset_sha256": anchor_subset_sha256,
                "family": family,
                "n_instances": len(case_ids),
                "n_anchor_instances": len(anchor_case_ids),
                "core_arms": list(V2_CORE_ARMS),
                "anchor_arms": list(V2_ANCHOR_ARMS),
                "interleaved_anchor_blocks": True,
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
        f"=== Confirmatory RQ2 [{profile} / {family}]: {len(case_ids)} core x 4 + "
        f"{len(anchor_case_ids)} anchor x 5 = {total_jobs} interleaved jobs (workers={workers}) ===",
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

    # 1. Core 4-arm descriptive summary + canonical `rq2_records.json` (100 instances x 4 core arms)
    core_report = analyze_rq2(instances_dir, out_dir, list(V2_CORE_ARMS), family=family)
    # 2. Separate 9-arm anchor-subset summary on the 40 anchor instances (preserving `rq2_records.json`!)
    anchor_tmp = out_dir / "_anchor_analysis"
    anchor_tmp.mkdir(parents=True, exist_ok=True)
    # Build symlinks only for anchor arms/instances or analyze directly without overwriting core files
    core_recs_bak = (out_dir / "rq2_records.json").read_text(encoding="utf-8")
    core_ana_bak = (out_dir / "rq2_analysis.json").read_text(encoding="utf-8")
    anchor_rep = analyze_rq2(instances_dir, out_dir, all_arms, family=family)
    (out_dir / "rq2_anchors_analysis.json").write_text(
        json.dumps(anchor_rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    shutil.copy2(out_dir / "rq2_records.json", out_dir / "rq2_anchors_records.json")
    (out_dir / "rq2_records.json").write_text(core_recs_bak, encoding="utf-8")
    (out_dir / "rq2_analysis.json").write_text(core_ana_bak, encoding="utf-8")
    shutil.rmtree(anchor_tmp, ignore_errors=True)
    return core_report


def run_confirmatory_analysis(
    out_root: Path,
    *,
    profiles: list[str] = ["qwen4", "gemma4"],
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    expected_n_per_cell: int = 100,
) -> dict[str, Any]:
    """Run final frozen 6-cell confirmatory graphical weighted Holm analysis."""
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    for fam in CONFIRMATORY_FAMILIES:
        for prof in profiles:
            rp = out_root / prof / fam / "rq2_records.json"
            if not rp.exists():
                raise FileNotFoundError(f"Missing confirmatory cell records: {rp}")
            cells[(fam, prof)] = json.loads(rp.read_text(encoding="utf-8"))

    report = analyze_confirmatory_rq2(
        cells,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        expected_n_per_cell=expected_n_per_cell,
    )
    (out_root / "confirmatory_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Frozen Confirmatory RQ2 Orchestrator & 40-Instance Anchor Selector")
    ap.add_argument("--instances-dir", default=str(REPO_ROOT / "benchmarks/rq2_rns_confirmatory"))
    ap.add_argument("--out-root", default=str(REPO_ROOT / "runs/rq2_confirmatory"))
    ap.add_argument("--profile", choices=sorted(CONFIRMATORY_PROFILES), default=None)
    ap.add_argument("--families", default="R,N,S", help="Comma-separated confirmatory families (R,N,S)")
    ap.add_argument("--anchor-seed", type=int, default=DEFAULT_ANCHOR_SEED)
    ap.add_argument("--schedule-seed", type=int, default=DEFAULT_SCHEDULE_SEED)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--model", default=None, help="Optional served model-name override")
    ap.add_argument("--api-base-url", default="http://127.0.0.1:18000/v1/chat/completions")
    ap.add_argument("--api-style", default="vllm")
    ap.add_argument(
        "--select-anchors-only",
        "--emit-anchor-subset",
        dest="select_anchors_only",
        action="store_true",
        help="Deterministically generate and write anchor_subset_40.json (+ SHA-256) and exit",
    )
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Explicitly override clean-tree guard during live confirmatory execution",
    )
    ap.add_argument("--analyze-confirmatory", action="store_true", help="Run final 6-cell confirmatory Holm analysis")
    ap.add_argument("--profiles", default="qwen4,gemma4", help="Profiles for --analyze-confirmatory")
    ap.add_argument("--alpha-onesided", type=float, default=0.025)
    ap.add_argument("--ni-margin", type=float, default=0.075)
    ap.add_argument("--expected-n-per-cell", type=int, default=100)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    inst_dir = Path(args.instances_dir)
    out_root = Path(args.out_root)
    anchor_file = out_root / "anchor_subset_40.json"

    if args.analyze_confirmatory:
        profs = [p.strip() for p in args.profiles.split(",") if p.strip()]
        rep = run_confirmatory_analysis(
            out_root,
            profiles=profs,
            alpha_onesided=args.alpha_onesided,
            ni_margin=args.ni_margin,
            expected_n_per_cell=args.expected_n_per_cell,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return

    anchor_info = select_anchor_subset_40(
        inst_dir / "manifest.json",
        seed=args.anchor_seed,
        out_path=anchor_file,
    )
    if args.select_anchors_only:
        print(json.dumps(anchor_info, indent=2, ensure_ascii=False))
        return

    if not args.profile:
        raise SystemExit("ERROR: --profile is required unless --select-anchors-only or --analyze-confirmatory is set.")

    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    for fam in fams:
        if fam not in CONFIRMATORY_FAMILIES:
            raise ValueError(f"Unknown confirmatory family {fam!r}; expected subset of {CONFIRMATORY_FAMILIES}")
        run_confirmatory_family(
            inst_dir,
            out_root / args.profile / fam,
            family=fam,
            profile=args.profile,
            anchor_case_ids=anchor_info["by_family"][fam],
            anchor_subset_sha256=anchor_info["anchor_subset_sha256"],
            workers=args.workers,
            memory_max=args.memory_max,
            model_override=args.model,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            schedule_seed=args.schedule_seed,
            allow_dirty=args.allow_dirty,
        )


if __name__ == "__main__":
    main()
