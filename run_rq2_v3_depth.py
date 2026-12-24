#!/usr/bin/env python3
"""Tool-depth study runner (execution only, never scores).

Arms:
  - `shallow`      : tool with the key-rule step deleted (`tools_rq2/shallow/`);
  - `deep`         : frozen reference tool (`tools_rq2/`), same mount path;
  - `shallow_clear`: `shallow` plus one extra sentence, only on S active instances, descriptive.

`shallow` and `deep` have byte-identical system prompts; both state the key rule. One profile runs
all its instances in a single schedule: pairs are shuffled across families, the two instances of a
pair stay adjacent in random order, and the arms of one instance run back to back in random order.

A live run starts only with the podman sandbox and a server on this machine (usually a tunnel) that lists
the model under test. Transport and API errors say nothing about the model: they are retried, and
repeated again on resume; `is_settled` states the exact rule.

This module reads `manifest.json` and `input/` only. It never opens `hidden/`, never scores, and
prints no pass rate. Layout: `<out_root>/<profile>/<family>/<arm>/<case>/`.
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
from urllib.parse import urlsplit

import httpx

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import eval_kernel  # noqa: E402
from benchmarks.gen_v3_depth import (  # noqa: E402
    DEFAULT_OUT_DIRS,
    FROZEN_PATHS,
    RUN_NAMES,
    assert_v3_depth_prereg_ready,
    planned_cases,
)
from eval_kernel import API_BASE_URL, evaluate_attempt  # noqa: E402
from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402
from rq2_runner import RQ2_INSPECT_GEO_PY, TOOL_FIRST_CUE, WORK_ROOT  # noqa: E402
from run_rq2_confirmatory import (  # noqa: E402
    CONFIRMATORY_PROFILES,
    DEFAULT_SCHEDULE_SEED,
    PINNED_CMD_TIMEOUT_S,
    PINNED_HTTP_TIMEOUT_S,
    PINNED_MAX_ATTEMPT_SECONDS,
    PINNED_MAX_STEPS,
    PINNED_MAX_TRANSPORT_RETRIES,
    _write_infra_failure_result,
    collect_code_integrity_provenance,
)
from tools_rq2.capsules import CAPSULES, format_tool_pointer  # noqa: E402

FAMILIES: tuple[str, ...] = ("N", "S")
PRIMARY_ARMS: tuple[str, ...] = ("shallow", "deep")
EXTRA_ARM = "shallow_clear"
TOOL_NAMES: dict[str, str] = {"N": "osm_graph.py", "S": "gtfs_service.py"}
# The pilot is the repeated transit half: 8 instances x 2 arms per model, 32 runs in all.
EXPECTED_JOBS_PER_PROFILE: dict[str, int] = {"pilot": 16, "formal": 288}

# Verbatim excerpts of the frozen capsules.
KEY_RULES: dict[str, str] = {
    "N": (
        "Enforce node-via turn-restriction relations (type = restriction): no_* forbids the "
        "from-way -> via-node -> to-way manoeuvre, whereas only_* forbids every other exit from "
        "that via-node after arriving along that from-way."
    ),
    "S": (
        "Stop and frequency times are measured forward from 'noon minus 12 hours' of service date D "
        "in agency_timezone (which equals local midnight except on daylight-saving transition days) "
        "and may exceed 24:00:00; times >= 24:00:00 belong to service date D even though they occur "
        "on calendar day D+1, and trips from service date D-1 with times >= 24:00:00 operate during "
        "the early hours of D."
    ),
}
for _f, _rule in KEY_RULES.items():
    assert _rule in CAPSULES[_f], f"KEY_RULES[{_f!r}] is not a verbatim excerpt of CAPSULES[{_f!r}]"

CLEAR_SENTENCE = (
    "To apply this rule, take local noon of service date D in agency_timezone, convert it to UTC, "
    "and only then subtract 12 hours."
)


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------
def tool_source(arm: str, family: str) -> str:
    base = REPO_ROOT / "tools_rq2"
    if arm in ("shallow", EXTRA_ARM):
        base = base / "shallow"
    elif arm != "deep":
        raise ValueError(f"Unknown arm {arm!r}")
    return (base / TOOL_NAMES[family]).read_text(encoding="utf-8")


def build_system_prompt(arm: str, family: str, *, system_suffix: str = "") -> str:
    rule = KEY_RULES[family]
    if arm == EXTRA_ARM:
        if family != "S":
            raise ValueError(f"{EXTRA_ARM} exists only for family S")
        rule = f"{rule} {CLEAR_SENTENCE}"
    rule_block = f"\nDomain Specification:\n{rule}\n"
    suffix = ("\n" + system_suffix.strip() + "\n") if system_suffix.strip() else ""
    return (
        BASE_SYSTEM_PROMPT
        + format_tool_pointer(["inspect_geo.py", TOOL_NAMES[family]])
        + "\n"
        + TOOL_FIRST_CUE
        + "\n"
        + rule_block
        + suffix
    )


def make_policy(arm: str, family: str, *, system_suffix: str = "") -> AgentPolicy:
    return AgentPolicy(
        name=arm,
        system_prompt=build_system_prompt(arm, family, system_suffix=system_suffix),
        workspace_tools={
            "inspect_geo.py": RQ2_INSPECT_GEO_PY,
            TOOL_NAMES[family]: tool_source(arm, family),
        },
    )


def assert_prompt_contract(*, system_suffix: str = "") -> dict[str, str]:
    """Hard checks on the arms; returns the prompt SHA-256 per `family/arm`."""
    shas: dict[str, str] = {}
    for fam in FAMILIES:
        for arm in PRIMARY_ARMS:
            text = build_system_prompt(arm, fam, system_suffix=system_suffix)
            shas[f"{fam}/{arm}"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if shas[f"{fam}/shallow"] != shas[f"{fam}/deep"]:
            raise AssertionError(f"{fam}: shallow and deep system prompts differ")
    clear = build_system_prompt(EXTRA_ARM, "S", system_suffix=system_suffix)
    if clear.count(CLEAR_SENTENCE) != 1 or clear.replace(" " + CLEAR_SENTENCE, "") != build_system_prompt(
        "shallow", "S", system_suffix=system_suffix
    ):
        raise AssertionError("shallow_clear differs from shallow by more than the one extra sentence")
    if tool_source(EXTRA_ARM, "S") != tool_source("shallow", "S"):
        raise AssertionError("shallow_clear must use the shallow tool")
    shas[f"S/{EXTRA_ARM}"] = hashlib.sha256(clear.encode("utf-8")).hexdigest()
    return shas


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------
def arms_for(family: str, role: str, mode: str) -> tuple[str, ...]:
    if mode == "formal" and family == "S" and role == "active":
        return ("shallow", EXTRA_ARM, "deep")
    return PRIMARY_ARMS


def build_schedule(
    cases: list[dict[str, Any]], mode: str, *, schedule_seed: int = DEFAULT_SCHEDULE_SEED
) -> list[tuple[str, str, str]]:
    """Return `(family, arm, case)` jobs in execution order."""
    rng = random.Random(schedule_seed)
    pairs: dict[str, list[dict[str, Any]]] = {}
    for c in sorted(cases, key=lambda x: x["case"]):
        pairs.setdefault(str(c["pair_id"]), []).append(c)
    bad = sorted(p for p, cs in pairs.items() if sorted(c["role"] for c in cs) != ["active", "twin"])
    if bad:
        raise ValueError(f"Incomplete pairs in manifest: {bad[:5]}")
    order = sorted(pairs)
    rng.shuffle(order)
    jobs: list[tuple[str, str, str]] = []
    for pid in order:
        members = list(pairs[pid])
        rng.shuffle(members)
        for c in members:
            arms = list(arms_for(c["rq2_family"], c["role"], mode))
            rng.shuffle(arms)
            jobs.extend((c["rq2_family"], arm, c["case"]) for arm in arms)
    return jobs


def assert_job_count(jobs: list[tuple[str, str, str]], mode: str) -> None:
    if len(jobs) != EXPECTED_JOBS_PER_PROFILE[mode] or len(set(jobs)) != len(jobs):
        raise RuntimeError(f"{mode}: {len(jobs)} jobs per model, expected {EXPECTED_JOBS_PER_PROFILE[mode]}")


def load_cases(instances_dir: Path, mode: str) -> tuple[list[dict[str, Any]], str]:
    raw = (instances_dir / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest.get("mode") != f"v3_depth_{mode}":
        raise RuntimeError(f"REFUSED: {instances_dir} holds {manifest.get('mode')!r}, not a {mode} pool")
    return manifest["instances"], hashlib.sha256(raw).hexdigest()


def dry_run(mode: str, profiles: list[str], *, schedule_seed: int, instances_dir: Path | None = None) -> dict[str, Any]:
    """Count jobs from the seed plan (or a manifest) without generating or running anything."""
    cases = load_cases(instances_dir, mode)[0] if instances_dir else planned_cases(mode)
    role = {c["case"]: c["role"] for c in cases}
    shas = assert_prompt_contract()
    jobs = build_schedule(cases, mode, schedule_seed=schedule_seed)
    assert_job_count(jobs, mode)
    primary = Counter(f"{f}/{role[c]}/{a}" for f, a, c in jobs if a != EXTRA_ARM)
    n_fam = {f: sum(1 for j in jobs if j[0] == f and j[1] != EXTRA_ARM) for f in FAMILIES}
    n_extra = sum(1 for j in jobs if j[1] == EXTRA_ARM)
    print(f"DRY RUN mode={mode} source={'manifest' if instances_dir else 'seed plan'} profiles={profiles}")
    print(f"  per model: {len(jobs)} (N {n_fam['N']} + S {n_fam['S']} + {EXTRA_ARM} {n_extra})")
    for key in sorted(primary):
        print(f"    {key}: {primary[key]}")
    print(f"  total over {len(profiles)} model(s): {len(jobs) * len(profiles)}")
    return {
        "mode": mode, "per_model": len(jobs), "by_family": n_fam, "extra": n_extra,
        "total": len(jobs) * len(profiles), "system_prompt_sha256": shas,
    }


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
RUN_IDENTITY_KEYS: tuple[str, ...] = (
    "mode", "profile", "model", "model_override", "instances_manifest_file_sha256", "schedule_seed",
    "max_steps", "max_attempt_seconds", "cmd_timeout_s", "http_timeout_s", "max_transport_retries",
    "system_prompt_sha256", "tool_sha256", "sandbox",
)
RETRY_TERMINATIONS = frozenset({"transport_error", "infra_error", "api_error"})
# How `eval_kernel.py` words a request that the server rejected for a reason other than context length.
HTTP_400_ERROR = "HTTP 400 API error:"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})


def is_settled(res: dict[str, Any]) -> bool:
    """False if a run must be repeated because its end says nothing about the model.

    That is a transport or API error, or a context overflow before the first reply of the model. One
    exception counts as a failed run: the first attempt and every retry ended in HTTP 400 after at least
    one reply. A rejected first request points to the server setup, not to the model.
    The runner (retry and resume) and the analysis (unblinding) all use this function.
    """
    overflow_at_once = res.get("termination") == "context_overflow" and not res.get("llm_turns")
    if res.get("termination") not in RETRY_TERMINATIONS and not overflow_at_once:
        return True
    errors = res.get("attempt_errors") or []
    return len(errors) == PINNED_MAX_TRANSPORT_RETRIES + 1 and all(
        e["error"].startswith(HTTP_400_ERROR) and e["llm_turns"] >= 1 for e in errors
    )


def _attempt_error(adir: Path, res: dict[str, Any]) -> str:
    """Error text of a failed attempt: the last error in its log, or the exception raised outside the kernel."""
    if "infra_error" in res:
        return str(res["infra_error"])
    events = [json.loads(ln) for ln in (adir / "log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return next((str(ev["error"])[:300] for ev in reversed(events) if "error" in ev), "")


def _set_aside(adir: Path) -> None:
    """Move an earlier attempt to the next free `<case>.transport_retry_<n>` folder; nothing is deleted."""
    if adir.exists():
        n = 0
        while (dst := adir.parent / f"{adir.name}.transport_retry_{n}").exists():
            n += 1
        adir.rename(dst)


def is_local_url(url: str) -> bool:
    try:
        return urlsplit(url).hostname in LOCAL_HOSTS
    except ValueError:
        return False


def preflight(model: str, *, api_base_url: str, api_key: str | None = None) -> dict[str, str]:
    """Refuse to start without the podman sandbox or a local server that lists `model`; return the sandbox identity."""
    mode, image = eval_kernel.SANDBOX_MODE, eval_kernel.OCI_IMAGE
    if mode != "podman":
        raise SystemExit(f"REFUSED: live runs need GEO_RSI_SANDBOX_MODE=podman, got {mode!r}")
    if shutil.which("podman") is None:
        raise SystemExit("REFUSED: `podman` is not on PATH")
    inspect = subprocess.run(["podman", "image", "inspect", "--format", "{{.Id}}", image],
                             capture_output=True, text=True, check=False)
    if inspect.returncode != 0 or not inspect.stdout.strip():
        raise SystemExit(f"REFUSED: sandbox image {image!r} was not found by podman")
    if not is_local_url(api_base_url):
        raise SystemExit(f"REFUSED: the API host must be one of {sorted(LOCAL_HOSTS)}; set GEO_RSI_API_URL or --api-base-url")
    if not api_base_url.endswith("/chat/completions"):
        raise SystemExit("REFUSED: the API base URL must end in /chat/completions")
    try:
        key = api_key if api_key is not None else eval_kernel.load_api_key(api_base_url)
        resp = httpx.get(api_base_url.removesuffix("/chat/completions") + "/models",
                         headers={"Authorization": f"Bearer {key}"}, timeout=30.0)
        if resp.status_code != 200:
            raise SystemExit(f"REFUSED: /v1/models answered HTTP {resp.status_code}")
        served = [m["id"] for m in resp.json()["data"]]
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"REFUSED: /v1/models could not be read ({type(exc).__name__})") from exc
    if model not in served:
        raise SystemExit(f"REFUSED: the server offers {served}, not {model!r}")
    return {"mode": mode, "image": image, "image_id": inspect.stdout.strip()}


def collect_provenance() -> dict[str, Any]:
    base = collect_code_integrity_provenance(REPO_ROOT)
    return {
        "git_head": base["git_head"],
        "git_dirty": base["git_dirty"],
        "git_dirty_files": base["git_dirty_files"],
        "file_sha256": {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in FROZEN_PATHS},
    }


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_profile(
    mode: str,
    instances_dir: Path,
    out_root: Path,
    profile: str,
    *,
    allow_pilot: bool = False,
    allow_formal: bool = False,
    workers: int = 12,
    memory_max: str = "4G",
    model_override: str | None = None,
    api_base_url: str = API_BASE_URL,
    api_style: str = "vllm",
    api_key: str | None = None,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
) -> dict[str, Any]:
    """Run every job of one model; returns a termination summary without outcomes."""
    if mode == "formal":
        assert_v3_depth_prereg_ready(allow_formal)
        if model_override:
            raise SystemExit("REFUSED: formal mode does not accept --model-override")
    elif not allow_pilot:
        raise SystemExit("REFUSED: pilot runs need --allow-pilot")
    prov = collect_provenance()
    if prov["git_dirty"] is not False:
        raise SystemExit(f"REFUSED: working tree is dirty or unverifiable: {prov['git_dirty_files'][:5]}")

    spec = CONFIRMATORY_PROFILES[profile]
    model = model_override or spec["model"]
    cases, manifest_sha = load_cases(instances_dir, mode)
    prompt_shas = assert_prompt_contract(system_suffix=spec["system_suffix"])
    jobs = build_schedule(cases, mode, schedule_seed=schedule_seed)
    assert_job_count(jobs, mode)
    policies = {
        (fam, arm): make_policy(arm, fam, system_suffix=spec["system_suffix"])
        for fam, arm in {(f, a) for f, a, _ in jobs}
    }

    sandbox = preflight(model, api_base_url=api_base_url, api_key=api_key)

    prof_dir = out_root / profile
    prof_dir.mkdir(parents=True, exist_ok=True)
    retries = PINNED_MAX_TRANSPORT_RETRIES
    cfg = {
        "mode": f"v3_depth_{mode}_unscored",
        "profile": profile,
        "model_spec": spec,
        "model": model,
        "model_override": model_override,
        "instances_manifest_file_sha256": manifest_sha,
        "n_jobs": len(jobs),
        "schedule": [list(j) for j in jobs],
        "seed": None,
        "schedule_seed": schedule_seed,
        "max_steps": PINNED_MAX_STEPS,
        "max_attempt_seconds": PINNED_MAX_ATTEMPT_SECONDS,
        "cmd_timeout_s": PINNED_CMD_TIMEOUT_S,
        "http_timeout_s": PINNED_HTTP_TIMEOUT_S,
        "max_transport_retries": retries,
        "workers": workers,
        "memory_max": memory_max,
        "api_style": api_style,
        "api_base_url": api_base_url,  # not compared on resume: the port of the tunnel may change
        "sandbox": sandbox,
        "system_prompt_sha256": prompt_shas,
        "tool_sha256": {
            f"{fam}/{arm}": hashlib.sha256(tool_source(arm, fam).encode("utf-8")).hexdigest()
            for fam, arm in sorted(policies)
        },
        "provenance": prov,
    }
    cfg_path = prof_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        diffs = [k for k in RUN_IDENTITY_KEYS if old.get(k) != cfg.get(k)]
        if old.get("provenance", {}).get("file_sha256") != prov["file_sha256"]:
            diffs.append("provenance.file_sha256")
        if diffs:
            raise RuntimeError(f"REFUSED: {profile}/config.json belongs to a different run (differs in {diffs})")
    _write_json(cfg_path, cfg)

    def run_one(job: tuple[str, str, str]) -> tuple[tuple[str, str, str], dict[str, Any], bool]:
        fam, arm, cid = job
        adir = prof_dir / fam / arm / cid
        rf = adir / "result.json"
        if rf.exists():
            cached = json.loads(rf.read_text(encoding="utf-8"))
            if is_settled(cached):
                return job, cached, True
        cdir = instances_dir / cid
        prompt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
        res: dict[str, Any] = {}
        errors: list[dict[str, Any]] = []
        for k in range(retries + 1):
            _set_aside(adir)
            started = time.time()
            try:
                res = evaluate_attempt(
                    policy=policies[(fam, arm)],
                    task_prompt=prompt,
                    input_data_dir=cdir / "input/data",
                    attempt_dir=adir,
                    work_root=WORK_ROOT,
                    model=model,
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
                    adir, model=model, policy_name=arm, error=f"{type(exc).__name__}: {exc}", retries_used=k,
                    cmd_timeout_s=PINNED_CMD_TIMEOUT_S, max_attempt_seconds=PINNED_MAX_ATTEMPT_SECONDS,
                    http_timeout_s=PINNED_HTTP_TIMEOUT_S,
                )
            if not is_settled(res):
                errors.append({"error": _attempt_error(adir, res), "llm_turns": int(res.get("llm_turns") or 0)})
            res["attempt_retries_used"] = k
            res["attempt_errors"] = errors
            res["started_at"] = round(started, 1)
            res["finished_at"] = round(time.time(), 1)
            _write_json(adir / "result.json", res)
            if is_settled(res):
                break
            if k < retries:
                time.sleep(5.0 * (k + 1))
        return job, res, False

    print(f"=== v3_depth {mode} [{profile}] {len(jobs)} jobs (workers={workers}, unscored) ===", flush=True)
    t0 = time.time()
    terms: Counter[str] = Counter()
    unsettled = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            (fam, arm, cid), res, cached = fut.result()
            terms[str(res.get("termination"))] += 1
            unsettled += not is_settled(res)
            if not cached or done == len(jobs) or done % 10 == 0:
                tag = "CACHED" if cached else f"{res.get('seconds')}s"
                print(f"  [{done:3d}/{len(jobs)}] {fam} {arm:13s} {cid}: term={res.get('termination')!s:16s} "
                      f"turns={res.get('llm_turns', 0):2d} {tag:>7s} (wall={time.time() - t0:.0f}s)", flush=True)
    return {"mode": mode, "profile": profile, "n_jobs": len(jobs), "terminations": dict(terms), "n_to_rerun": unsettled}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tool-depth study runner (unscored)")
    ap.add_argument("--mode", choices=("pilot", "formal"), required=True)
    ap.add_argument("--dry-run", action="store_true", help="Print job counts only; generates and runs nothing")
    ap.add_argument("--profiles", default="qwen4,gemma4", help="Comma-separated model profiles")
    ap.add_argument("--instances-dir", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--allow-pilot", action="store_true")
    ap.add_argument("--allow-formal", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--model-override", default=None, help="Pilot smoke tests only")
    ap.add_argument("--api-base-url", default=API_BASE_URL)
    ap.add_argument("--api-style", default="vllm")
    ap.add_argument("--schedule-seed", type=int, default=DEFAULT_SCHEDULE_SEED)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    unknown = [p for p in profiles if p not in CONFIRMATORY_PROFILES]
    if unknown:
        raise SystemExit(f"ERROR: unknown profiles {unknown}")
    if args.dry_run:
        dry_run(args.mode, profiles, schedule_seed=args.schedule_seed,
                instances_dir=Path(args.instances_dir) if args.instances_dir else None)
        return 0
    if len(profiles) != 1:
        raise SystemExit("ERROR: a live run takes exactly one --profiles value (one served model at a time)")
    inst = Path(args.instances_dir) if args.instances_dir else DEFAULT_OUT_DIRS[args.mode]
    out = Path(args.out_root) if args.out_root else REPO_ROOT / "runs" / "rq2_v3_depth" / RUN_NAMES[args.mode]
    summary = run_profile(
        args.mode, inst, out, profiles[0], allow_pilot=args.allow_pilot, allow_formal=args.allow_formal,
        workers=args.workers, memory_max=args.memory_max, model_override=args.model_override,
        api_base_url=args.api_base_url, api_style=args.api_style, schedule_seed=args.schedule_seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
