#!/usr/bin/env python3
"""Tool-depth study runner (execution only, never scores).

Arms:
  - `shallow`      : tool with the key-rule step deleted (`tools_rq2/shallow/`);
  - `deep`         : frozen reference tool (`tools_rq2/`), same mount path; the transit tool writes its
                     `service_date` column as YYYY-MM-DD (`tools_rq2/deep/`), like the shallow one;
  - `shallow_clear`: `shallow` plus one extra sentence, only on S active instances, descriptive.

`shallow` and `deep` have byte-identical system prompts; both state the key rule. One profile runs
all its instances in a single schedule: pairs are shuffled across families, the two instances of a
pair stay adjacent in random order, and the arms of one instance run back to back in random order.

A live run starts only with the podman sandbox, a server on this machine (usually a tunnel) that lists
the model under test, and containers that show exactly the tools of their arm. A formal run also needs the
published Release and the receipts of the generator and of the blind check, see `benchmarks/v3_depth_gate.py`.

Every attempt is logged on disk before it starts and timed with a monotonic clock. An interface error before
the time limit says nothing about the model: the run is repeated, and repeated again on resume, up to 9
attempts in all. An interface error after the limit is a timeout of the model. `is_settled` has the exact rule.

Every launch first compares the `input/` files of all items with the digests in `manifest.json`, and holds a lock
on the folder of its model, so that a second runner cannot start there.

This module reads `manifest.json` and `input/` only. It never opens `hidden/`, never scores, and
prints no pass rate. Layout: `<out_root>/<profile>/<family>/<arm>/<case>/`, next to `config.json`,
`launches.jsonl` and `attempts.jsonl` of the profile.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import eval_kernel  # noqa: E402
import sandbox_podman  # noqa: E402
from benchmarks.gen_v3_depth import DEFAULT_OUT_DIRS, RUN_NAMES, planned_cases  # noqa: E402
from benchmarks.v3_depth_gate import FROZEN_PATHS, check_release, require_item_files, require_receipts, sha256_of  # noqa: E402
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
TOOLS: dict[tuple[str, str], Path] = {
    ("N", "shallow"): REPO_ROOT / "tools_rq2/shallow/osm_graph.py",
    ("N", "deep"): REPO_ROOT / "tools_rq2/osm_graph.py",
    ("S", "shallow"): REPO_ROOT / "tools_rq2/shallow/gtfs_service.py",
    ("S", "deep"): REPO_ROOT / "tools_rq2/deep/gtfs_service.py",
}
# Nowhere but in the deep arm: its two tools and the transit tool of the earlier studies, which does the same work.
DEEP_TOOLS: tuple[Path, ...] = (TOOLS["N", "deep"], TOOLS["S", "deep"], REPO_ROOT / "tools_rq2/gtfs_service.py")
# Pilot: 16 instances x 2 arms per model, 64 runs in all.
EXPECTED_JOBS_PER_PROFILE: dict[str, int] = {"pilot": 32, "formal": 288}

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
    if arm not in (*PRIMARY_ARMS, EXTRA_ARM):
        raise ValueError(f"Unknown arm {arm!r}")
    return TOOLS[family, "shallow" if arm == EXTRA_ARM else arm].read_text(encoding="utf-8")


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
    "system_prompt_sha256", "tool_sha256", "sandbox", "release", "generation_receipt", "blind_check_receipt",
)
RETRY_TERMINATIONS = frozenset({"transport_error", "infra_error", "api_error"})
# How `eval_kernel.py` words a request that the server rejected for a reason other than context length.
HTTP_400_ERROR = "HTTP 400 API error:"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
# Three launches with three attempts each; then a person has to look for the cause.
MAX_TOTAL_ATTEMPTS = 9


def interface_error_after_limit(res: dict[str, Any]) -> bool:
    """True if the interface failed when the time was already up, whatever the error was: that is a timeout."""
    return res.get("termination") in RETRY_TERMINATIONS and (res.get("error_elapsed_s") or 0.0) >= PINNED_MAX_ATTEMPT_SECONDS


def is_settled(res: dict[str, Any]) -> bool:
    """True if a run has a result, passed or failed; False if it must be repeated. The order matters:

    1. The model never replied, or the sandbox failed: repeat. This includes a rejected first request and a
       context overflow at once, which point to the server setup.
    2. The run ended without an interface error: a result.
    3. An interface error after the time limit: a result, a timeout.
    4. The first attempt and every retry of one launch ended in HTTP 400, each after at least one reply of the
       model: a result. Any other error in between, or a new launch, starts the count again.
    5. Any other interface error: repeat.

    The runner (retry and resume) and the analysis (unblinding) all use this function.
    """
    if "infra_error" in res or not res.get("llm_turns"):
        return False
    if res["termination"] not in RETRY_TERMINATIONS or interface_error_after_limit(res):
        return True
    errors = res.get("attempt_errors") or []
    return len(errors) == PINNED_MAX_TRANSPORT_RETRIES + 1 and len({e["launch_id"] for e in errors}) == 1 and all(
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


class RunLog:
    """Append-only record of all attempts of one model. Every line is on disk before the next step begins.

    An attempt with a start line but no end line was cut off: it counts as an attempt and is repeated,
    whatever files it left. A torn last line is the trace of such a cut and is ignored.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.started: Counter[str] = Counter()
        self._ended: dict[str, int] = {}
        for row in self.read(path):
            if row["event"] == "start":
                self.started[row["run"]] += 1
            else:
                self._ended[row["run"]] = row["attempt_number"]

    @staticmethod
    def read(path: Path) -> list[dict[str, Any]]:
        rows = []
        for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else ():
            with contextlib.suppress(ValueError):
                rows.append(json.loads(line))
        return rows

    @staticmethod
    def append(path: Path, row: dict[str, Any]) -> None:
        new = not path.exists()
        with path.open("ab+") as fh:
            torn = False
            if fh.tell():
                fh.seek(-1, os.SEEK_END)
                torn = fh.read(1) != b"\n"
            fh.write((("\n" if torn else "") + json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        if new:  # a new file is safe only once its folder entry is on disk too
            _sync(path.parent)

    def cut_off(self, run: str) -> bool:
        """True if the latest attempt of `run` has no end line."""
        return self._ended.get(run, 0) != self.started[run]

    def start(self, run: str, launch_id: str) -> int:
        with self._lock:
            number = self.started[run] + 1
            self.append(self.path, {"event": "start", "run": run, "attempt_number": number, "launch_id": launch_id,
                                    "started_at": _utc_now()})
            self.started[run] = number
        return number

    def end(self, run: str, number: int, launch_id: str, **fields: Any) -> None:
        with self._lock:
            self.append(self.path, {"event": "end", "run": run, "attempt_number": number, "launch_id": launch_id,
                                    "ended_at": _utc_now(), **fields})
            self._ended[run] = number


LOCK_FILE = "runner.lock"


@contextlib.contextmanager
def only_runner(prof_dir: Path) -> Iterator[None]:
    """Hold the lock on the folder of one model. The system drops it when this process ends, however it ends."""
    prof_dir.mkdir(parents=True, exist_ok=True)
    with (prof_dir / LOCK_FILE).open("a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit(f"REFUSED: no lock on {prof_dir} ({exc.strerror}); another runner is probably at work there") from exc
        yield


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class _Attempt:
    """What the wrappers below note about the one attempt that runs in a thread."""

    start: float
    last_reply_s: float | None = None
    error_elapsed_s: float | None = None
    tools_after: dict[str, str] | None = None


_thread = threading.local()  # `.attempt`: 12 attempts run side by side and must not see each other's times
_monotonic = time.monotonic


@contextlib.contextmanager
def observed_kernel() -> Iterator[None]:
    """Watch `eval_kernel.evaluate_attempt` from outside; the kernel itself stays as it is.

    Noted are the time of each reply, the time at which a request finally failed, and the digests of the tool
    files in the workspace when the container stops. A reply without a message is an interface error; the
    kernel would otherwise report it like a sandbox error.
    """
    inner, sandbox = eval_kernel.call_llm_httpx, sandbox_podman.OCITaskSandbox

    def timed(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], float]:
        attempt: _Attempt = _thread.attempt
        try:
            data, seconds = inner(*args, **kwargs)
            if not (data.get("choices") and isinstance(data["choices"][0].get("message"), dict)):
                raise RuntimeError("API error: the reply holds no message")
        except Exception:
            attempt.error_elapsed_s = _monotonic() - attempt.start
            raise
        attempt.last_reply_s = _monotonic() - attempt.start
        return data, seconds

    class Watched(sandbox):
        def stop(self) -> None:
            attempt = getattr(_thread, "attempt", None)
            if self._started and attempt is not None:
                attempt.tools_after = workspace_tools(self.work_dir, self.ro_tools_dir)
            super().stop()

    eval_kernel.call_llm_httpx, sandbox_podman.OCITaskSandbox = timed, Watched
    try:
        yield
    finally:
        eval_kernel.call_llm_httpx, sandbox_podman.OCITaskSandbox = inner, sandbox


def workspace_tools(work_dir: Path, tools_dir: Path | None) -> dict[str, str]:
    """SHA-256 of the mounted tools and of every other file in the workspace that has the name of a tool.

    A model may copy a tool and change the copy. That is recorded and has no consequence.
    """
    names = {"inspect_geo.py", *TOOL_NAMES.values()}
    files = {f"tools/{f.name}": f for f in (tools_dir.iterdir() if tools_dir else ())}
    out: dict[str, str] = {}
    try:
        files.update({str(f.relative_to(work_dir)): f for f in work_dir.rglob("*.py") if f.name in names})
        for rel, f in sorted(files.items()):
            out[rel] = sha256_of(f)
    except OSError as exc:
        out["error"] = type(exc).__name__  # recorded only, an attempt never fails because of this
    return out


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


# Lists everything a model can see below /work and looks for the deep tools in the rest of the container.
_PROBE = """python3 - <<'PROBE'
import hashlib, json, os
def sha(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()
deep, work, elsewhere = %s, {}, []  # deep: SHA-256 -> size
for top, dirs, files in os.walk('/'):
    if top == '/':
        dirs[:] = [d for d in dirs if d not in ('proc', 'sys', 'dev')]
    for name in files:
        p = os.path.join(top, name)
        if top.startswith('/work'):
            work[os.path.relpath(p, '/work')] = sha(p)
        elif name.endswith('.py') and os.path.isfile(p) and os.path.getsize(p) in deep.values():
            if sha(p) in deep:
                elsewhere.append(p)
print('PROBE ' + json.dumps([work, elsewhere]))
PROBE"""


def visible_files(policy: AgentPolicy, data_dir: Path, *, memory_max: str) -> tuple[dict[str, str], list[str]]:
    """Start a container the way `eval_kernel.evaluate_attempt` does; return what it shows below /work, with
    SHA-256, and the paths of deep tools anywhere else in it."""
    deep = {sha256_of(f): f.stat().st_size for f in DEEP_TOOLS}
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="probe_work_", dir=WORK_ROOT) as work, \
            tempfile.TemporaryDirectory(prefix="probe_tools_", dir=WORK_ROOT) as tools:
        for rel, content in policy.workspace_tools.items():
            fp = Path(tools) / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        with sandbox_podman.OCITaskSandbox(image=eval_kernel.OCI_IMAGE, work_dir=Path(work), input_data_dir=data_dir,
                                           ro_tools_dir=Path(tools), memory_max=memory_max) as box:
            rc, out, _ = box.exec_bash(_PROBE % repr(deep), timeout_s=120)
    line = next((ln for ln in out.splitlines() if ln.startswith("PROBE ")), None)
    if rc != 0 or line is None:
        raise SystemExit(f"REFUSED: the probe container failed: {out[-300:]}")
    files, elsewhere = json.loads(line.removeprefix("PROBE "))
    return files, elsewhere


def check_workspaces(policies: dict[tuple[str, str], AgentPolicy], tool_sha: dict[str, str], instances_dir: Path,
                     cases: list[dict[str, Any]], *, memory_max: str) -> None:
    """Refuse to start unless every arm sees exactly its own tool, and no input folder brings one along."""
    deep = {sha256_of(f) for f in DEEP_TOOLS}
    inspect_sha = hashlib.sha256(RQ2_INSPECT_GEO_PY.encode("utf-8")).hexdigest()
    problems: list[str] = []

    def data_files(case: str) -> dict[str, str]:
        root = instances_dir / case / "input" / "data"
        return {str(Path("data") / f.relative_to(root)): sha256_of(f) for f in sorted(root.rglob("*")) if f.is_file()}

    for c in cases:
        problems += [f"{c['case']}: input holds a tool or a script: {name}" for name, sha in data_files(c["case"]).items()
                     if sha in deep or name.endswith(".py")]
    for (fam, arm), policy in sorted(policies.items()):
        case = next(c["case"] for c in cases if c["rq2_family"] == fam)
        seen, elsewhere = visible_files(policy, instances_dir / case / "input" / "data", memory_max=memory_max)
        want = {"tools/inspect_geo.py": inspect_sha, f"tools/{TOOL_NAMES[fam]}": tool_sha[f"{fam}/{arm}"], **data_files(case)}
        problems += [f"{fam}/{arm}: {name} is missing, unexpected or not the recorded file"
                     for name in sorted(seen.keys() | want.keys()) if seen.get(name) != want.get(name)]
        copies = [*(n for n, sha in seen.items() if sha in deep), *elsewhere]
        if copies != ([f"tools/{TOOL_NAMES[fam]}"] if arm == "deep" else []):
            problems.append(f"{fam}/{arm}: deep tools visible at {copies}")
    if problems:
        raise SystemExit("REFUSED: the workspaces are not as planned:\n" + "\n".join(problems[:10]))


def check_frozen_settings(frozen: dict[str, Any], *, profile: str, sandbox: dict[str, str], schedule_seed: int) -> None:
    """The parts of the freeze manifest that only a run can compare."""
    problems = [f"{what}: frozen {want!r}, here {have!r}" for what, want, have in (
        ("sandbox image", frozen.get("sandbox_image", {}).get("id"), sandbox["image_id"]),
        ("schedule seed", frozen.get("schedule_seed"), schedule_seed),
        (f"settings of {profile}", frozen.get("models", {}).get(profile), CONFIRMATORY_PROFILES[profile]),
    ) if want != have]
    if problems:
        raise SystemExit("REFUSED: this is not the frozen study:\n" + "\n".join(problems))


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sync(path: Path) -> None:
    """Wait until a file, or the list of files in a folder, is on disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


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
    freeze_manifest: Path | None = None,
    release_record: Path | None = None,
    resume_reason: str | None = None,
) -> dict[str, Any]:
    """Run every job of one model; returns a termination summary without outcomes.

    `n_to_rerun` counts runs without a usable result that the next launch repeats, `n_blocked` those that
    already had `MAX_TOTAL_ATTEMPTS` attempts. A blocked run is never tried again and never counts as failed.
    """
    published: dict[str, Any] = {"release": None, "generation_receipt": None, "blind_check_receipt": None}
    frozen: dict[str, Any] = {}
    if mode == "formal":
        if model_override:
            raise SystemExit("REFUSED: formal mode does not accept --model-override")
        frozen, release = check_release(allow_formal, freeze_manifest, release_record)
        published = {"release": release, **require_receipts(instances_dir, release)}
    elif not allow_pilot:
        raise SystemExit("REFUSED: pilot runs need --allow-pilot")
    prov = collect_provenance()
    if prov["git_dirty"] is not False:
        raise SystemExit(f"REFUSED: working tree is dirty or unverifiable: {prov['git_dirty_files'][:5]}")

    spec = CONFIRMATORY_PROFILES[profile]
    model = model_override or spec["model"]
    cases, manifest_sha = load_cases(instances_dir, mode)
    require_item_files(instances_dir, cases, "input")
    prompt_shas = assert_prompt_contract(system_suffix=spec["system_suffix"])
    jobs = build_schedule(cases, mode, schedule_seed=schedule_seed)
    assert_job_count(jobs, mode)
    policies = {
        (fam, arm): make_policy(arm, fam, system_suffix=spec["system_suffix"])
        for fam, arm in {(f, a) for f, a, _ in jobs}
    }

    inspect_sha = hashlib.sha256(RQ2_INSPECT_GEO_PY.encode("utf-8")).hexdigest()
    tool_shas = {
        f"{fam}/{arm}": hashlib.sha256(tool_source(arm, fam).encode("utf-8")).hexdigest() for fam, arm in sorted(policies)
    }
    prof_dir = out_root / profile
    with only_runner(prof_dir):
        log = RunLog(prof_dir / "attempts.jsonl")
        if not log.started and any(prof_dir.glob("*/*/*")):
            raise SystemExit(f"REFUSED: {prof_dir} holds runs but no record of the attempts")
        if log.started and not (resume_reason or "").strip():
            raise SystemExit(f"REFUSED: {profile} was started before; give the reason for another launch with --resume-reason")
        sandbox = preflight(model, api_base_url=api_base_url, api_key=api_key)
        if mode == "formal":
            check_frozen_settings(frozen, profile=profile, sandbox=sandbox, schedule_seed=schedule_seed)
        check_workspaces(policies, tool_shas, instances_dir, cases, memory_max=memory_max)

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
            "tool_sha256": tool_shas,
            **published,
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
        launch_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
        RunLog.append(prof_dir / "launches.jsonl", {
            "launch_id": launch_id, "started_at": _utc_now(), "reason": (resume_reason or "").strip() or None,
            "attempts_before": sum(log.started.values()), "workers": workers, "git_head": prov["git_head"],
        })

        def run_one(job: tuple[str, str, str]) -> tuple[tuple[str, str, str], dict[str, Any], bool]:
            fam, arm, cid = job
            adir = prof_dir / fam / arm / cid
            rf = adir / "result.json"
            run = f"{fam}/{arm}/{cid}"
            res: dict[str, Any] = {"termination": "cut_off"}
            if log.started[run] and not log.cut_off(run):
                res = json.loads(rf.read_text(encoding="utf-8"))
            if is_settled(res) or log.started[run] >= MAX_TOTAL_ATTEMPTS:
                return job, res, True
            cdir = instances_dir / cid
            prompt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
            errors: list[dict[str, Any]] = []
            for k in range(retries + 1):
                if log.started[run] >= MAX_TOTAL_ATTEMPTS:
                    break
                number = log.start(run, launch_id)
                _set_aside(adir)
                started = time.time()
                noted = _thread.attempt = _Attempt(start=_monotonic())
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
                res.update(attempt_number=number, launch_id=launch_id, last_reply_s=noted.last_reply_s)
                if res["termination"] in RETRY_TERMINATIONS and "infra_error" not in res:
                    res["error_elapsed_s"] = noted.error_elapsed_s
                    res["interface_error_after_limit"] = interface_error_after_limit(res)
                if noted.tools_after is not None:
                    original = {TOOL_NAMES[fam]: tool_shas[f"{fam}/{arm}"], "inspect_geo.py": inspect_sha}
                    res["workspace_tools"] = {
                        "sha256": noted.tools_after,
                        "changed": sorted(f for f, sha in noted.tools_after.items() if original.get(Path(f).name) != sha),
                    }
                if res["termination"] in RETRY_TERMINATIONS or not is_settled(res):
                    errors.append({"error": _attempt_error(adir, res), "llm_turns": int(res.get("llm_turns") or 0),
                                   "launch_id": launch_id})
                res["attempt_retries_used"] = k
                res["attempt_errors"] = errors
                res["started_at"] = round(started, 1)
                res["finished_at"] = round(time.time(), 1)
                _write_json(rf, res)
                for p in (rf, *rf.parents[:4]):  # up to the folder of the model, before the end line says that there is a result
                    _sync(p)
                shown = {key: res.get(key) for key in ("termination", "llm_turns", "last_reply_s", "error_elapsed_s")}
                log.end(run, number, launch_id, settled=is_settled(res), error=errors[-1]["error"] if len(errors) > k else None, **shown)
                if is_settled(res):
                    break
                if k < retries:
                    time.sleep(5.0 * (k + 1))
            return job, res, False

        print(f"=== v3_depth {mode} [{profile}] {len(jobs)} jobs (workers={workers}, unscored) ===", flush=True)
        t0 = time.time()
        terms: Counter[str] = Counter()
        unsettled = 0
        blocked: list[str] = []
        with observed_kernel(), concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(run_one, j) for j in jobs]
            for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                (fam, arm, cid), res, cached = fut.result()
                terms[str(res.get("termination"))] += 1
                if not is_settled(res):
                    if log.started[f"{fam}/{arm}/{cid}"] >= MAX_TOTAL_ATTEMPTS:
                        blocked.append(f"{fam}/{arm}/{cid}")
                    else:
                        unsettled += 1
                if not cached or done == len(jobs) or done % 10 == 0:
                    tag = "CACHED" if cached else f"{res.get('seconds')}s"
                    print(f"  [{done:3d}/{len(jobs)}] {fam} {arm:13s} {cid}: term={res.get('termination')!s:16s} "
                          f"turns={res.get('llm_turns', 0):2d} {tag:>7s} (wall={time.time() - t0:.0f}s)", flush=True)
        return {"mode": mode, "profile": profile, "n_jobs": len(jobs), "terminations": dict(terms), "n_to_rerun": unsettled,
                "n_blocked": len(blocked), "blocked": sorted(blocked)}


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
    ap.add_argument("--freeze-manifest", type=Path, default=None, help="FREEZE_MANIFEST.json of the Release (formal mode)")
    ap.add_argument("--release-record", type=Path, default=None,
                    help="Unchanged reply of `gh api .../releases/tags/prereg-v3-depth` (formal mode)")
    ap.add_argument("--resume-reason", default=None, help="Why this model is started again; needed once an attempt is on record")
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
        freeze_manifest=args.freeze_manifest, release_record=args.release_record, resume_reason=args.resume_reason,
    )
    print(json.dumps(summary, indent=2))
    if summary["n_blocked"]:
        print(f"STOPPED: {summary['n_blocked']} runs have no usable result after {MAX_TOTAL_ATTEMPTS} attempts; "
              "find the cause before anything else. They are not failed runs.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
