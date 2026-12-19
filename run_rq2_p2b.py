#!/usr/bin/env python3
"""P2b rollout orchestrator (execution only, never scores).

Runs `qwen4` / `gemma4` agent rollouts for P2b families (`N4`, `P`, `V`, `F`, `H`) and, for the
Amendment-A2 calibration (`docs/PREREG_V2B.md` §2.6), the Study-1 families `R`, `N`, `S`.

- P2b arm policies (`docs/PREREG_V2B.md` §1.3): `a1_bare`, `a4_inspect`, `a5_passive_ksys`,
  `a7_active`, `a7_tf`, `a7_placebo`, built from `tools_rq2/p2b_capsules.py`
  (`format_p2b_tool_pointer`, `P2B_CAPSULES`, `P2B_ACTIVE_TOOLS`, `PLACEBO_CUE`) and the
  frozen Study-2a `TOOL_FIRST_CUE`.
- `R` / `N` / `S` use the frozen Study-1 policies (`rq2_runner.make_rq2_policy`) unchanged.
- Reuses the Stage-6 / P2a pinned execution contract: `CONFIRMATORY_PROFILES` decoding,
  `max_steps=40`, `max_attempt_seconds=900`, `cmd_timeout_s=180`, `http_timeout_s=360`,
  attempt-level `transport_error` retry (`<= 2`) with `.transport_retry_{k}` backups,
  block-randomized arm interleaving (`schedule_seed=20261211`), restart-safe skip.
- Output layout: `<out_root>/<profile>/<family>/<arm>/<case>/`. One rollout block per cell
  directory: re-running a cell with a different block identity (arms, model, cases, contract,
  file digests, run label) is refused, so the A2 label block and the other pilot arms must use
  separate `--out-root`s.
- This module never opens `hidden/`, never calls a scorer, and writes no pass/fail field.
  Scoring is a separate step so that Amendment-A2 direction labels can be computed from
  `a7_active` command logs (`benchmarks/score_p2b_adoption.py`) and locked before any
  pilot outcome exists.

Frozen Study-1/2a files are imported, never modified.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from eval_kernel import API_BASE_URL, API_STYLE, evaluate_attempt  # noqa: E402
from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402
from rq2_runner import RQ2_INSPECT_GEO_PY, TOOL_FIRST_CUE, WORK_ROOT, make_rq2_policy  # noqa: E402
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
from run_rq2_p2a import build_p2a_schedule  # noqa: E402
from tools_rq2.p2b_capsules import (  # noqa: E402
    P2B_ACTIVE_TOOLS,
    P2B_CAPSULES,
    PLACEBO_CUE,
    format_p2b_tool_pointer,
)

P2B_FAMILIES: tuple[str, ...] = ("N4", "P", "V", "F", "H")
STUDY1_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P2B_ARMS: tuple[str, ...] = ("a1_bare", "a4_inspect", "a5_passive_ksys", "a7_active", "a7_tf", "a7_placebo")

PROVENANCE_FILES: tuple[str, ...] = (
    "run_rq2_p2b.py",
    "benchmarks/score_p2b_adoption.py",
    "tools_rq2/p2b_capsules.py",
    "tools_rq2/capsules.py",
    "tools_rq2/radiometry.py",
    "tools_rq2/osm_graph.py",
    "tools_rq2/gtfs_service.py",
    "tools_rq2/deaccumulate.py",
    "tools_rq2/conservative_resample.py",
    "tools_rq2/vector_clean.py",
    "tools_rq2/gauge_datum.py",
    "tools_rq2/hydro_flow.py",
    "benchmarks/gen_p2b_families.py",
    "rq2_runner.py",
    "run_rq2_p2a.py",
    "run_rq2_confirmatory.py",
    "eval_kernel.py",
    "policy.py",
    "sandbox_podman.py",
)

# Keys of `config.json` that identify one rollout block. A cell directory holds exactly one block:
# re-running with any of these changed is refused (use a separate --out-root), so the provenance of
# the Amendment-A2 label block can never be overwritten by a later pilot arm (PREREG_V2B §2.6, B5).
RUN_IDENTITY_KEYS: tuple[str, ...] = (
    "mode", "run_label", "profile", "model", "model_override", "family", "arms",
    "instances_manifest_file_sha256", "cases", "schedule_seed", "max_steps", "max_attempt_seconds",
    "cmd_timeout_s", "http_timeout_s", "max_transport_retries", "system_prompt_sha256",
)


def assert_same_run_identity(cell_dir: Path, new_cfg: dict[str, Any]) -> None:
    """Refuse to reuse a cell directory for a different rollout block (restart of the same block is allowed)."""
    cfg_path = cell_dir / "config.json"
    if not cfg_path.exists():
        return
    old = json.loads(cfg_path.read_text(encoding="utf-8"))
    diffs = [k for k in RUN_IDENTITY_KEYS if old.get(k) != new_cfg.get(k)]
    if old.get("provenance", {}).get("file_sha256") != new_cfg.get("provenance", {}).get("file_sha256"):
        diffs.append("provenance.file_sha256")
    if diffs:
        raise RuntimeError(
            f"REFUSED: {cfg_path} belongs to a different rollout block (differs in {diffs}); "
            "write this block to a separate --out-root"
        )


def make_p2b_policy(arm: str, family: str, *, system_suffix: str = "") -> AgentPolicy:
    """Arm policies for P2b families (§1.3). Text layout mirrors the frozen Study-1 builder."""
    if family not in P2B_FAMILIES:
        raise ValueError(f"Unknown P2b family {family!r}; expected one of {P2B_FAMILIES}")
    act_name = P2B_ACTIVE_TOOLS[family]
    act_src = (REPO_ROOT / "tools_rq2" / act_name).read_text(encoding="utf-8")
    cap_block = f"\nDomain Specification:\n{P2B_CAPSULES[family]}\n"
    suffix = ("\n" + system_suffix.strip() + "\n") if system_suffix.strip() else ""
    inspect_only = {"inspect_geo.py": RQ2_INSPECT_GEO_PY}
    with_active = {"inspect_geo.py": RQ2_INSPECT_GEO_PY, act_name: act_src}

    if arm == "a1_bare":
        return AgentPolicy(name=arm, system_prompt=BASE_SYSTEM_PROMPT + suffix)
    if arm == "a4_inspect":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_p2b_tool_pointer(["inspect_geo.py"]) + suffix,
            workspace_tools=dict(inspect_only),
        )
    if arm == "a5_passive_ksys":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_p2b_tool_pointer(["inspect_geo.py"]) + cap_block + suffix,
            workspace_tools=dict(inspect_only),
        )
    if arm == "a7_active":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_p2b_tool_pointer(["inspect_geo.py", act_name]) + suffix,
            workspace_tools=dict(with_active),
        )
    if arm == "a7_tf":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT
            + format_p2b_tool_pointer(["inspect_geo.py", act_name], cue=TOOL_FIRST_CUE)
            + suffix,
            workspace_tools=dict(with_active),
        )
    if arm == "a7_placebo":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT
            + format_p2b_tool_pointer(["inspect_geo.py", act_name], cue=PLACEBO_CUE)
            + suffix,
            workspace_tools=dict(with_active),
        )
    raise ValueError(f"Unknown P2b arm {arm!r}; expected one of {P2B_ARMS}")


def make_policy(arm: str, family: str, *, system_suffix: str = "") -> AgentPolicy:
    if family in P2B_FAMILIES:
        return make_p2b_policy(arm, family, system_suffix=system_suffix)
    if family in STUDY1_FAMILIES:
        if arm != "a7_active":
            raise ValueError("Study-1 families are run here only in arm a7_active (A2 calibration)")
        return make_rq2_policy(arm, family=family, system_suffix=system_suffix)
    raise ValueError(f"Unknown family {family!r}")


def family_case_ids(instances_dir: Path, family: str) -> list[str]:
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    key = "p2b_family" if family in P2B_FAMILIES else "rq2_family"
    return sorted(str(m["case"]) for m in manifest["instances"] if str(m.get(key, "")) == family)


def collect_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    shas = {rel: hashlib.sha256((repo_root / rel).read_bytes()).hexdigest() for rel in PROVENANCE_FILES}

    def _git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True,
                              timeout=10, check=True).stdout

    try:
        head = _git("rev-parse", "HEAD").strip()
        dirty_files = sorted(
            {ln.strip() for ln in (_git("status", "--porcelain", "--untracked-files=no").splitlines()
                                   + _git("status", "--porcelain", "--", *PROVENANCE_FILES).splitlines()) if ln.strip()}
        )
    except (OSError, subprocess.SubprocessError):
        # Git-less copies (e.g. the Colab VM): same as run_rq2_p2a.py, provenance rests on file_sha256.
        return {"git_head": None, "git_dirty": None, "git_dirty_files": [], "file_sha256": shas}
    return {"git_head": head, "git_dirty": bool(dirty_files), "git_dirty_files": dirty_files, "file_sha256": shas}


def run_cell(
    instances_dir: Path,
    out_root: Path,
    *,
    family: str,
    profile: str,
    arms: list[str],
    cases: list[str] | None = None,
    workers: int = 12,
    memory_max: str = "4G",
    model_override: str | None = None,
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
    api_key: str | None = None,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    allow_dirty: bool = False,
    run_label: str = "",
) -> dict[str, Any]:
    """Execute one `(family, profile)` cell; returns a terminations summary (no outcomes)."""
    if profile not in CONFIRMATORY_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(CONFIRMATORY_PROFILES)}")
    prov = collect_provenance()
    if prov["git_dirty"] is True and not allow_dirty:
        raise RuntimeError(f"REFUSED: dirty git tree {prov['git_dirty_files'][:5]}; commit first or pass --allow-dirty")

    spec = CONFIRMATORY_PROFILES[profile]
    eff_model = model_override or spec["model"]
    case_ids = cases or family_case_ids(instances_dir, family)
    if not case_ids:
        raise ValueError(f"No {family} instances in {instances_dir / 'manifest.json'}")
    policies = {arm: make_policy(arm, family, system_suffix=spec["system_suffix"]) for arm in arms}
    jobs = build_p2a_schedule(case_ids, arms, schedule_seed=schedule_seed)

    cell_dir = out_root / profile / family
    cell_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha = hashlib.sha256((instances_dir / "manifest.json").read_bytes()).hexdigest()
    cfg = {
        "mode": "p2b_rollouts_unscored",
        "run_label": run_label,
        "profile": profile,
        "model_spec": spec,
        "model": eff_model,
        "model_override": model_override,
        "family": family,
        "arms": arms,
        "instances_dir": str(instances_dir),
        "instances_manifest_file_sha256": manifest_sha,
        "cases": case_ids,
        "seed": None,
        "schedule_seed": schedule_seed,
        "max_steps": PINNED_MAX_STEPS,
        "max_attempt_seconds": PINNED_MAX_ATTEMPT_SECONDS,
        "cmd_timeout_s": PINNED_CMD_TIMEOUT_S,
        "http_timeout_s": PINNED_HTTP_TIMEOUT_S,
        "max_transport_retries": PINNED_MAX_TRANSPORT_RETRIES,
        "workers": workers,
        "memory_max": memory_max,
        "api_base_url": api_base_url,
        "api_style": api_style,
        "system_prompt_sha256": {a: hashlib.sha256(p.system_prompt.encode()).hexdigest() for a, p in policies.items()},
        "provenance": prov,
    }
    assert_same_run_identity(cell_dir, cfg)
    (cell_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    retries = PINNED_MAX_TRANSPORT_RETRIES

    def _run_one(job: tuple[str, str]):
        arm, cid = job
        adir = cell_dir / arm / cid
        rf = adir / "result.json"
        if rf.exists():
            cached = json.loads(rf.read_text(encoding="utf-8"))
            if cached.get("termination") != "transport_error" or int(cached.get("attempt_retries_used", 0)) >= retries:
                return arm, cid, cached, True
        cdir = instances_dir / cid
        prompt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
        last: dict[str, Any] | None = None
        for k in range(retries + 1):
            if k > 0 and adir.exists():
                backup = adir.parent / f"{cid}.transport_retry_{k - 1}"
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
                    max_steps=PINNED_MAX_STEPS,
                    cmd_timeout_s=PINNED_CMD_TIMEOUT_S,
                    max_attempt_seconds=PINNED_MAX_ATTEMPT_SECONDS,
                    http_timeout_s=PINNED_HTTP_TIMEOUT_S,
                    max_transport_retries=retries,
                    memory_max=memory_max,
                    temperature=spec["temperature"],
                    top_p=spec["top_p"],
                    top_k=spec["top_k"],
                    seed=None,
                    api_base_url=api_base_url,
                    api_style=api_style,
                    api_key=api_key,
                )
            except Exception as exc:  # noqa: BLE001
                res = _write_infra_failure_result(
                    adir, model=eff_model, policy_name=arm, error=f"{type(exc).__name__}: {exc}",
                    retries_used=k, cmd_timeout_s=PINNED_CMD_TIMEOUT_S,
                    max_attempt_seconds=PINNED_MAX_ATTEMPT_SECONDS, http_timeout_s=PINNED_HTTP_TIMEOUT_S,
                )
            res["attempt_retries_used"] = k
            (adir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            last = res
            if res.get("termination") != "transport_error":
                break
            if k < retries:
                time.sleep(5.0 * (k + 1))
        assert last is not None
        return arm, cid, last, False

    print(f"=== P2b rollouts [{profile} / {family}] {len(case_ids)} cases x {len(arms)} arms = {len(jobs)} jobs "
          f"(workers={workers}, unscored) ===", flush=True)
    terms: dict[str, int] = {}
    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(_run_one, j) for j in jobs]):
            arm, cid, res, cached = fut.result()
            done += 1
            terms[str(res.get("termination"))] = terms.get(str(res.get("termination")), 0) + 1
            if not cached or done == len(jobs) or done % 10 == 0:
                print(f"  [{done:3d}/{len(jobs)}] {arm:16s} {cid}: term={res.get('termination')!s:16s} "
                      f"turns={res.get('llm_turns', 0):2d} {'CACHED' if cached else str(res.get('seconds')) + 's':>7s} "
                      f"(wall={time.time() - t0:.0f}s)", flush=True)
    return {"family": family, "profile": profile, "n_jobs": len(jobs), "terminations": terms}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--families", required=True, help="Comma-separated, e.g. R,N,S or N4,P,V,F,H")
    ap.add_argument("--profile", required=True, choices=sorted(CONFIRMATORY_PROFILES))
    ap.add_argument("--arms", default="a7_active")
    ap.add_argument("--cases", default=None, help="Optional comma-separated case ids (default: all of the family)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--model-override", default=None, help="Smoke tests only: non-study model id")
    ap.add_argument("--api-base-url", default=API_BASE_URL)
    ap.add_argument("--api-style", default=API_STYLE)
    ap.add_argument("--schedule-seed", type=int, default=DEFAULT_SCHEDULE_SEED)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--run-label", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    cases = [c.strip() for c in args.cases.split(",")] if args.cases else None
    out = []
    for fam in fams:
        out.append(run_cell(
            Path(args.instances_dir), Path(args.out_root), family=fam, profile=args.profile, arms=arms, cases=cases,
            workers=args.workers, memory_max=args.memory_max, model_override=args.model_override,
            api_base_url=args.api_base_url, api_style=args.api_style, schedule_seed=args.schedule_seed,
            allow_dirty=args.allow_dirty, run_label=args.run_label,
        ))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
