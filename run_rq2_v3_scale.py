#!/usr/bin/env python3
"""Third-model extension: formal runner (execution only, never scores).

120 anchor cases of the main experiment (R 40, N 40, S 40) x three arms = 360 runs of
DeepSeek V4.1 Flash, 1017 build, on Vertex AI:
  `a4_passive` (inspect-only baseline), `a5_passive_ksys` (text rules), `a7_active` (executable tool).
Policies come from the frozen `rq2_runner.make_rq2_policy`; the loop is the frozen
`eval_kernel.evaluate_attempt`. Only its request function is replaced in this process, to switch
thinking on, to send earlier `reasoning_content` back (required by DeepSeek for tool calls), to wait
out rate limits and to log every request.

This module reads `anchor_subset_40.json` and `input/` only. It never opens `hidden/`, never scores,
and prints neither pass rates nor anything per arm. Layout: `<out_root>/<family>/<arm>/<case>/`.

  python -B run_rq2_v3_scale.py --dry-run
  python -B run_rq2_v3_scale.py --formal --allow-formal --instances-dir <pool> --max-usd 22

Written next to the runs: `config.json` (settings), `sessions.jsonl` (one start and one end line per
launch), `attempts.jsonl` (one start and one end line per attempt, in dispatch order, across launches),
`requests.jsonl` (every request with time, usage, deployment and cost).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

# `eval_kernel` reads the sandbox settings when it is imported.
os.environ.setdefault("GEO_RSI_SANDBOX_MODE", "podman")
os.environ.setdefault("GEO_RSI_OCI_IMAGE", "localhost/geo-rsi-sandbox:v1")

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402

import eval_kernel  # noqa: E402
from eval_kernel import BASH_TOOL_SPEC, ContextOverflowError, TransportAPIError  # noqa: E402
from rq2_runner import WORK_ROOT, make_rq2_policy  # noqa: E402

TAG_NAME = "prereg-v3-scale"
PREREG_DOC = "docs/PREREG_V3_SCALE.md"
MANIFEST = "prereg/v3_scale/FREEZE_MANIFEST.json"  # written by scripts/make_v3_scale_manifest.py
GITHUB_API = "https://api.github.com/repos/Konakonai/geo-rsi-infra"
FAMILIES: tuple[str, ...] = ("R", "N", "S")
ARMS: tuple[str, ...] = ("a4_passive", "a5_passive_ksys", "a7_active")
EXPECTED_JOBS = 360
ANCHOR_SHA256 = "4d6bb499b13092fbee25eb82110d4c91aec275143ba93d38eff54926aa9544a2"
SCHEDULE_SEED = 20261226
DEFAULT_POOL = REPO_ROOT / "benchmarks/rq2_rns_confirmatory"
DEFAULT_OUT = REPO_ROOT / "runs/rq2_v3_scale"

PROJECT = os.environ.get("GEO_RSI_VERTEX_PROJECT", "gen-lang-client-0280760265")
URL = f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi/chat/completions"
MODEL = "deepseek-ai/deepseek-v4.1-flash-1017-maas"
# DeepSeek's documented default (thinking on, effort high). Vertex does not think unless asked.
THINKING: dict[str, Any] = {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}
MAX_OUTPUT_TOKENS = 16384
MAX_STEPS = 40
MAX_ATTEMPT_SECONDS = 900.0
CMD_TIMEOUT_S = 180
HTTP_TIMEOUT_S = 360.0
MAX_TRANSPORT_RETRIES = 2  # per request, and also extra attempts per run in one session
MAX_429_WAITS = 10  # 5 s doubling to 60 s; the waiting counts toward the 900 s of the run
WORKERS = 3
MAX_TOTAL_USD = 100.0  # approved total; a launch starts at 22 and may be raised, unseen, up to this
MAX_ATTEMPTS_PER_RUN = 9  # over all launches; then stop and look, never score it as failed
MAX_FAILED_IN_A_ROW = 6  # attempts without a usable end, over all workers: the interface is down, stop
START_MARGIN_USD = 1.0  # no new attempt once less than this is left, so that the running ones can finish
# USD per 1M tokens (input / cached / output): Google's price list for DeepSeek-V4.1-Flash-1017, read 2026-12-24.
PRICE = (0.30, 0.006, 1.20)

FROZEN_PATHS: tuple[str, ...] = (
    "run_rq2_v3_scale.py",
    "analyze_rq2_v3_scale.py",
    "scripts/make_v3_scale_manifest.py",
    "scripts/stress_v3_scale_tests.py",
    "eval_kernel.py",
    "policy.py",
    "sandbox_podman.py",
    "rq2_runner.py",
    "analyze_rq2_confirmatory.py",
    "scripts/audit_review_remediation.py",
    "benchmarks/__init__.py",
    "benchmarks/score.py",
    "tools_rq2/__init__.py",
    "tools_rq2/capsules.py",
    "tools_rq2/opaque_pack.py",
    "tools_rq2/radiometry.py",
    "tools_rq2/osm_graph.py",
    "tools_rq2/gtfs_service.py",
    "benchmarks/rq2_rns_confirmatory/manifest.json",
    "benchmarks/rq2_rns_confirmatory/anchor_subset_40.json",
    *(f"results/rq2_confirmatory/{m}/{f}/rq2_anchors_records.json" for m in ("qwen4", "gemma4") for f in ("R", "N", "S")),
)
RETRY_TERMINATIONS = frozenset({"transport_error", "infra_error", "api_error"})
HTTP_400_ERROR = "HTTP 400 API error:"  # same wording as `eval_kernel.py`
RATE_LIMIT_STOP = "rate limit"
FATAL_HTTP = (401, 403, 404)  # access or endpoint gone: stop everything instead of burning through runs

_ctx = threading.local()
_lock = threading.Lock()


class Session:
    """State shared by the worker threads of one launch, and the only writer of the logs.

    Everything that belongs to one run (clock, errors, cost) lives in the thread-local `_ctx` instead.
    """

    def __init__(self, out_root: Path, max_usd: float) -> None:
        self.out_root, self.max_usd = out_root, max_usd
        for f in out_root.glob("*.jsonl"):  # a killed process may have left half a line
            if (b := f.read_bytes()) and not b.endswith(b"\n"):
                f.write_bytes(b + b"\n")
        self.launch = 1 + sum(x["event"] == "start" for x in _lines(out_root / "sessions.jsonl"))
        self.starts = Counter(x["run"] for x in _lines(out_root / "attempts.jsonl") if x["event"] == "start")
        self.spent = logged_spend(out_root / "requests.jsonl")
        self.reserved = 0.0
        self.stop_reason: str | None = None
        self._failed: list[str] = []

    def log(self, name: str, **rec: Any) -> None:
        with _lock, (self.out_root / f"{name}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 1), "launch": self.launch, **rec}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def note(self, **rec: Any) -> None:
        self.log("requests", run=_ctx.run, attempt=_ctx.attempt, elapsed_s=round(time.monotonic() - _ctx.t0, 1), **rec)

    def reserve(self, usd: float) -> bool:
        """Set the largest possible price of one request aside before it is sent."""
        with _lock:
            if self.spent + self.reserved + usd > self.max_usd:
                self.stop_reason = self.stop_reason or f"budget of ${self.max_usd:.2f} reached"
                return False
            self.reserved += usd
            return True

    def settle(self, reserved: float, usd: float) -> None:
        with _lock:
            self.reserved -= reserved
            self.spent += usd

    def stop(self, reason: str) -> None:
        with _lock:
            self.stop_reason = self.stop_reason or reason

    def may_start(self) -> bool:
        with _lock:
            if self.spent + self.reserved + START_MARGIN_USD > self.max_usd:
                self.stop_reason = self.stop_reason or f"budget of ${self.max_usd:.2f} reached"
            return self.stop_reason is None

    def count(self, usable: bool, error: str) -> None:
        with _lock:
            self._failed = [] if usable else [*self._failed, error]
            if len(self._failed) >= MAX_FAILED_IN_A_ROW:
                kind = RATE_LIMIT_STOP if any("HTTP 429" in e for e in self._failed) else "interface"
                self.stop_reason = self.stop_reason or f"{kind}: {len(self._failed)} failed attempts in a row"


_session: Session | None = None


def usage_cost(u: dict[str, Any]) -> float:
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return ((int(u.get("prompt_tokens") or 0) - cached) * PRICE[0] + cached * PRICE[1]
            + int(u.get("completion_tokens") or 0) * PRICE[2]) / 1e6


def usage_ok(u: dict[str, Any]) -> bool:
    return all(isinstance(u.get(k), int) and u[k] > 0 for k in ("prompt_tokens", "completion_tokens"))


def highest_cost(body: bytes, max_tokens: int) -> float:
    """No token is shorter than one byte; 2,000 more cover what the chat template adds."""
    return ((len(body) + 2000) * PRICE[0] + max_tokens * PRICE[2]) / 1e6


# ---------------------------------------------------------------------------
# Request function
# ---------------------------------------------------------------------------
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


def call_vertex(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], float]:
    """Drop-in for `eval_kernel.call_llm_httpx`; notes when a request has finally failed."""
    try:
        return _request(*args, **kwargs)
    except Exception:
        _ctx.failed_s = time.monotonic() - _ctx.t0
        raise


def _request(client: httpx.Client, _api_key: str, model: str, messages: list[dict[str, Any]], *,
             max_tokens: int, max_transport_retries: int = MAX_TRANSPORT_RETRIES,
             **_unused: Any) -> tuple[dict[str, Any], float]:
    """Sends no temperature, top_p, top_k or seed."""
    s = _session
    body = json.dumps({"model": model, "messages": with_reasoning(messages, _ctx.reasoning), "tools": BASH_TOOL_SPEC,
                       "max_tokens": max_tokens, **THINKING}, ensure_ascii=False).encode()
    top = highest_cost(body, max_tokens)
    t0, last, tries, waits, refreshed = time.time(), "", 0, 0, False
    while tries <= max_transport_retries:
        t1 = time.time()
        tok = eval_kernel._get_gcloud_access_token(force_refresh=refreshed and last.startswith("HTTP 401"))

        def clean(text: str) -> str:
            return text.replace(tok, "<REDACTED>") if tok else text

        if not s.reserve(top):
            raise RuntimeError("stopped before the request: the budget would not cover it")
        try:
            r = client.post(URL, content=body, headers={"Authorization": f"Bearer {tok}", "x-goog-user-project": PROJECT,
                                                        "Content-Type": "application/json"})
        except httpx.HTTPError as e:
            # The server may have worked on it, so the highest price is booked.
            last = clean(f"{type(e).__name__}: {e}")
            s.settle(top, top)
            _ctx.cost_assumed += top
            s.note(event="transport_error", seconds=round(time.time() - t1, 2), error=last, usd_assumed=round(top, 7))
            tries += 1
            if tries <= max_transport_retries:
                time.sleep(2.5 * tries)
            continue
        secs = round(time.time() - t1, 2)
        if r.status_code != 200:
            last = clean(f"HTTP {r.status_code}: {r.text[:4000]}")
            assumed = top if r.status_code >= 500 else 0.0
            s.settle(top, assumed)
            _ctx.cost_assumed += assumed
            s.note(event="http_error", status=r.status_code, seconds=secs, error=last, usd_assumed=round(assumed, 7))
            if r.status_code == 429 and waits < MAX_429_WAITS:
                waits += 1
                pause = min(60.0, 5.0 * 2 ** (waits - 1)) * random.uniform(0.75, 1.25)
                _ctx.n_429 += 1
                _ctx.wait_429_s += pause
                time.sleep(pause)
                continue
            if r.status_code == 401 and not refreshed:
                refreshed = True
                continue
            if r.status_code in FATAL_HTTP:
                s.stop(f"HTTP {r.status_code} from the endpoint")
                raise RuntimeError(last)
            if r.status_code == 400:
                if "maximum context length" in last.lower() or "context_length_exceeded" in last.lower():
                    raise ContextOverflowError(last)
                raise RuntimeError(f"{HTTP_400_ERROR} {last}")
            tries += 1
            if tries <= max_transport_retries:
                time.sleep(2.5 * tries)
            continue
        try:
            d = r.json()
            choice, usage = d["choices"][0], d.get("usage") or {}
            message = choice["message"]
        except (ValueError, LookupError, TypeError):
            s.settle(top, top)
            _ctx.cost_assumed += top
            s.note(event="bad_reply", seconds=secs, usd_assumed=round(top, 7))
            raise
        known = usage_ok(usage)
        cost = usage_cost(usage) if known else top
        s.settle(top, cost)
        if known:
            _ctx.cost += cost
        else:
            _ctx.cost_assumed += cost
            _ctx.usage_missing += 1
        returned = str(d.get("model"))
        _ctx.last_reply_s = round(time.monotonic() - _ctx.t0, 3)
        s.note(event="ok", seconds=secs, requested_model=model, returned_model=returned,
               deployment=str(r.headers.get("x-vertex-ai-model") or ""), usage=usage, usage_ok=known,
               finish_reason=choice.get("finish_reason"), **{"usd" if known else "usd_assumed": round(cost, 7)})
        if returned != MODEL:
            s.stop(f"returned model is {returned!r}, not {MODEL!r}")
            raise RuntimeError(f"model changed: {returned}")
        _ctx.reasoning.append(message.get("reasoning_content") or "")
        return d, time.time() - t0
    raise TransportAPIError(f"transport failed after {tries} tries and {waits} rate-limit waits: {last}")


# ---------------------------------------------------------------------------
# Cases, schedule, digests
# ---------------------------------------------------------------------------
def load_anchor(pool: Path) -> dict[str, list[str]]:
    doc = json.loads((pool / "anchor_subset_40.json").read_text(encoding="utf-8"))
    by_family = doc["by_family"]
    sha = hashlib.sha256(json.dumps(by_family, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if sha != ANCHOR_SHA256 or doc.get("anchor_subset_sha256") != ANCHOR_SHA256:
        raise SystemExit(f"REFUSED: anchor subset digest is {sha}")
    return {f: list(by_family[f]) for f in FAMILIES}


def build_schedule(anchor: dict[str, list[str]], seed: int = SCHEDULE_SEED) -> list[tuple[str, str, str]]:
    """`(family, arm, case)`: cases shuffled across families, the three arms of a case back to back in random order."""
    rng = random.Random(seed)
    blocks = [(f, c) for f in FAMILIES for c in sorted(anchor[f])]
    rng.shuffle(blocks)
    jobs = []
    for fam, cid in blocks:
        arms = list(ARMS)
        rng.shuffle(arms)
        jobs.extend((fam, a, cid) for a in arms)
    if len(jobs) != EXPECTED_JOBS or len(set(jobs)) != EXPECTED_JOBS:
        raise RuntimeError(f"{len(jobs)} jobs, expected {EXPECTED_JOBS}")
    return jobs


def schedule_digest(anchor: dict[str, list[str]]) -> str:
    return hashlib.sha256(json.dumps(build_schedule(anchor)).encode()).hexdigest()


def pool_digest(pool: Path, anchor: dict[str, list[str]], part: str) -> str:
    """SHA-256 over path and content of every file in `<case>/<part>/` of the 120 cases."""
    h = hashlib.sha256()
    for cid in sorted(c for cs in anchor.values() for c in cs):
        files = sorted(p for p in (pool / cid / part).rglob("*") if p.is_file())
        if not files:
            raise SystemExit(f"REFUSED: {cid}/{part} is empty or missing")
        for p in files:
            h.update(f"{p.relative_to(pool).as_posix()}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def prompt_digests() -> dict[str, str]:
    out = {}
    for f in FAMILIES:
        for a in ARMS:
            p = make_rq2_policy(a, family=f)
            blob = json.dumps([p.system_prompt, sorted(p.workspace_tools.items()), p.obs_head, p.obs_tail])
            out[f"{f}/{a}"] = hashlib.sha256(blob.encode()).hexdigest()
    return out


def assert_prereg_ready(allow: bool, *, repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Fail closed unless flag, tag, manifest and a clean tree are all in place. Returns the registered digests."""
    if not allow:
        raise SystemExit(f"REFUSED: the formal run needs tag `{TAG_NAME}` and --allow-formal")

    def git(*a: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(repo_root), *a], capture_output=True, text=True, check=False)

    if git("rev-parse", "-q", "--verify", f"refs/tags/{TAG_NAME}").returncode != 0:
        raise SystemExit(f"REFUSED: git tag `{TAG_NAME}` does not exist")
    if not (repo_root / MANIFEST).is_file():
        raise SystemExit(f"REFUSED: {MANIFEST} is missing")
    want = json.loads((repo_root / MANIFEST).read_text(encoding="utf-8"))["sha256"]
    files = (PREREG_DOC, *FROZEN_PATHS)
    bad = [p for p in files if not (repo_root / p).is_file()
           or want.get(p) != hashlib.sha256((repo_root / p).read_bytes()).hexdigest()]
    bad += [p for p in ("pool:input", "pool:hidden", "schedule", "sandbox:image") if p not in want]
    if bad:
        raise SystemExit("REFUSED: digests missing from the manifest or not matching:\n" + "\n".join(bad))
    status = git("status", "--porcelain")
    if status.returncode != 0 or status.stdout.strip():
        raise SystemExit("REFUSED: working tree is not clean:\n" + (status.stdout or status.stderr).strip())
    if git("diff", "--quiet", f"refs/tags/{TAG_NAME}", "--", MANIFEST, *files).returncode != 0:
        raise SystemExit(f"REFUSED: frozen files changed after tag `{TAG_NAME}`")
    return want


def tag_commit(repo_root: Path = REPO_ROOT) -> str:
    return subprocess.run(["git", "-C", str(repo_root), "rev-parse", f"refs/tags/{TAG_NAME}^{{commit}}"], capture_output=True,
                          text=True, check=True).stdout.strip()


def release_record(*, repo_root: Path = REPO_ROOT, get: Any = httpx.get) -> dict[str, Any]:
    """The public GitHub Release of the tag, with the time set by GitHub's server. Refuses without it."""
    r = get(f"{GITHUB_API}/releases/tags/{TAG_NAME}", timeout=30.0)
    rel = r.json() if r.status_code == 200 else {}
    if not rel.get("published_at") or rel.get("draft") or rel.get("tag_name") != TAG_NAME:
        raise SystemExit(f"REFUSED: no published GitHub Release for `{TAG_NAME}` (HTTP {r.status_code})")
    local = "sha256:" + hashlib.sha256((repo_root / MANIFEST).read_bytes()).hexdigest()
    if local not in [a.get("digest") for a in rel.get("assets", []) if a.get("name") == Path(MANIFEST).name]:
        raise SystemExit("REFUSED: the Release does not carry this freeze manifest")
    commit = tag_commit(repo_root)
    c = get(f"{GITHUB_API}/commits/{TAG_NAME}", timeout=30.0)
    if c.status_code != 200 or c.json().get("sha") != commit:
        raise SystemExit(f"REFUSED: tag `{TAG_NAME}` on GitHub is not the local one")
    return {"url": rel["html_url"], "published_at": rel["published_at"], "immutable": rel.get("immutable"), "commit": commit}


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def is_settled(res: dict[str, Any]) -> bool:
    """False if the run must be repeated because its end says nothing about the model.

    That is a transport or API error, any end before the first reply of the model, or a process that was
    killed before the runner had written its own fields. One exception
    counts as a failed run: every attempt of a session ended in HTTP 400 after at least one reply.
    The runner (retry, resume) and the analysis (unblinding) share this function.
    """
    if "attempt_errors" not in res:
        return False
    if res["termination"] not in RETRY_TERMINATIONS:
        return bool(res["llm_turns"])
    errors = res["attempt_errors"]
    return len(errors) == MAX_TRANSPORT_RETRIES + 1 and all(
        e["error"].startswith(HTTP_400_ERROR) and e["llm_turns"] >= 1 for e in errors)


def _set_aside(adir: Path) -> int:
    """Rename an unfinished or repeated attempt; nothing is deleted. Returns the number of earlier attempts."""
    n = 0
    while (dst := adir.parent / f"{adir.name}.retry_{n}").exists():
        n += 1
    if adir.exists():
        adir.rename(dst)
        n += 1
    return n


def _last_error(adir: Path) -> str:
    log = adir / "log.jsonl"
    events = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return next((str(e["error"]) for e in reversed(events) if "error" in e), "")


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def count_late_error_as_timeout(res: dict[str, Any], failed_s: float | None) -> None:
    """Clock first, then the kind of error: once the model has replied and 900 s are over, the run has failed.

    Without this, waiting past the limit and then losing the connection would earn a slow run a fresh start.
    """
    late = (res["termination"] in ("transport_error", "api_error") and res["llm_turns"] >= 1
            and failed_s is not None and failed_s >= MAX_ATTEMPT_SECONDS)
    res["interface_error_after_limit"] = res["termination"] if late else None
    if late:
        res["termination"] = "wall_timeout"


def run_job(job: tuple[str, str, str], pool: Path, out_root: Path, session: Session) -> dict[str, Any] | None:
    """Run one case in one arm, repeating it while `is_settled` is false. None means not started or stopped."""
    fam, arm, cid = job
    adir = out_root / fam / arm / cid
    rf = adir / "result.json"
    if rf.exists() and is_settled(prev := json.loads(rf.read_text(encoding="utf-8"))):
        return prev
    policy = make_rq2_policy(arm, family=fam)
    inp = pool / cid / "input"
    prompt = (inp / "prompt.md").read_text(encoding="utf-8")
    errors: list[dict[str, Any]] = []
    for attempt in range(MAX_TRANSPORT_RETRIES + 1):
        if not session.may_start():
            return None
        run = f"{fam}/{arm}/{cid}"
        # The log counts too: a process killed right after the start line leaves no folder.
        number = max(_set_aside(adir), session.starts[run])
        if number >= MAX_ATTEMPTS_PER_RUN:
            session.stop(f"{cid}: {number} attempts without a usable result, see attempts.jsonl")
            return None
        _ctx.run, _ctx.attempt, _ctx.reasoning, _ctx.t0, _ctx.last_reply_s = run, number, [], time.monotonic(), None
        _ctx.failed_s = None
        _ctx.cost, _ctx.cost_assumed, _ctx.n_429, _ctx.wait_429_s, _ctx.usage_missing = 0.0, 0.0, 0, 0.0, 0
        session.starts[run] = number + 1
        session.log("attempts", event="start", run=run, attempt=number)  # on disk before any request
        try:
            res = eval_kernel.evaluate_attempt(
                policy=policy, task_prompt=prompt, input_data_dir=inp / "data", attempt_dir=adir, work_root=WORK_ROOT,
                model=MODEL, max_steps=MAX_STEPS, max_tokens=MAX_OUTPUT_TOKENS, cmd_timeout_s=CMD_TIMEOUT_S,
                max_attempt_seconds=MAX_ATTEMPT_SECONDS, http_timeout_s=HTTP_TIMEOUT_S,
                max_transport_retries=MAX_TRANSPORT_RETRIES, api_base_url=URL, api_style="vertex", api_key="unused")
        except Exception as exc:  # noqa: BLE001 - sandbox or disk failure, repeated like a transport error
            adir.mkdir(parents=True, exist_ok=True)
            res = {"model": MODEL, "policy": arm, "termination": "infra_error", "llm_turns": 0, "tool_uses": 0,
                   "seconds": 0.0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                   "has_answer": False, "sandbox": "", "infra_error": f"{type(exc).__name__}: {exc}"[:4000]}
        # An attempt that failed in the usual way still shows that the interface works.
        usable = res["termination"] not in RETRY_TERMINATIONS and bool(res["llm_turns"])
        count_late_error_as_timeout(res, _ctx.failed_s)
        if not usable:
            errors.append({"error": res.get("infra_error") or _last_error(adir) or res["termination"], "llm_turns": res["llm_turns"]})
        res.update(attempt_retries_used=attempt, attempt_errors=errors, earlier_attempts=number, est_cost_usd=round(_ctx.cost, 6),
                   assumed_cost_usd=round(_ctx.cost_assumed, 6), n_429=_ctx.n_429, wait_429_s=round(_ctx.wait_429_s, 1),
                   last_reply_s=_ctx.last_reply_s, usage_missing_turns=_ctx.usage_missing)
        _write_json(rf, res)
        settled = is_settled(res)
        error = "" if usable else errors[-1]["error"]
        fields = ("termination", "interface_error_after_limit", "llm_turns", "last_reply_s", "completion_tokens", "est_cost_usd",
                  "assumed_cost_usd", "n_429", "wait_429_s", "usage_missing_turns")
        session.log("attempts", event="end", run=run, attempt=number, settled=settled, error=error, **{k: res[k] for k in fields})
        session.count(usable, error)
        if settled:
            return res
        if attempt < MAX_TRANSPORT_RETRIES and session.stop_reason is None:
            time.sleep(5.0 * (attempt + 1))
    return res


def preflight() -> dict[str, str]:
    """Refuse to start without the podman sandbox and a working endpoint that answers as `MODEL`."""
    if eval_kernel.SANDBOX_MODE != "podman" or shutil.which("podman") is None:
        raise SystemExit("REFUSED: live runs need podman and GEO_RSI_SANDBOX_MODE=podman")
    insp = subprocess.run(["podman", "image", "inspect", "--format", "{{.Id}}", eval_kernel.OCI_IMAGE],
                          capture_output=True, text=True, check=False)
    if insp.returncode != 0 or not insp.stdout.strip():
        raise SystemExit(f"REFUSED: sandbox image {eval_kernel.OCI_IMAGE!r} not found")
    tok = eval_kernel._get_gcloud_access_token()
    r = httpx.post(URL, headers={"Authorization": f"Bearer {tok}", "x-goog-user-project": PROJECT}, timeout=60.0,
                   json={"model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "Reply with ok."}]})
    returned = r.json().get("model") if r.status_code == 200 else None
    if returned != MODEL:
        raise SystemExit(f"REFUSED: endpoint check gave HTTP {r.status_code}, model {returned!r}")
    return {"mode": "podman", "image": eval_kernel.OCI_IMAGE, "image_id": insp.stdout.strip()}


IDENTITY_KEYS = ("model", "thinking", "max_output_tokens", "max_steps", "max_attempt_seconds", "cmd_timeout_s",
                 "http_timeout_s", "schedule_seed", "anchor_subset_sha256", "pool_input_sha256", "policy_sha256",
                 "sandbox", "schedule_sha256", "host", "release", "frozen_sha256")


def build_config(pool: Path, anchor: dict[str, list[str]], sandbox: dict[str, str], release: dict[str, Any]) -> dict[str, Any]:
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return {
        "study": "v3_scale", "model": MODEL, "thinking": THINKING, "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_steps": MAX_STEPS, "max_attempt_seconds": MAX_ATTEMPT_SECONDS, "cmd_timeout_s": CMD_TIMEOUT_S,
        "http_timeout_s": HTTP_TIMEOUT_S, "max_transport_retries": MAX_TRANSPORT_RETRIES, "max_429_waits": MAX_429_WAITS,
        "schedule_seed": SCHEDULE_SEED, "schedule_sha256": schedule_digest(anchor),
        "host": {"python": platform.python_version(), "httpx": httpx.__version__}, "anchor_subset_sha256": ANCHOR_SHA256,
        "pool_input_sha256": pool_digest(pool, anchor, "input"), "policy_sha256": prompt_digests(), "sandbox": sandbox, "release": release,
        "frozen_sha256": {p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest() for p in FROZEN_PATHS},
        "price_usd_per_m": PRICE, "git_head": head.stdout.strip(),
    }


def _lines(path: Path) -> list[dict[str, Any]]:
    """Records of a log; a line cut off by a killed process is skipped."""
    out = []
    for x in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            out.append(json.loads(x))
        except ValueError:
            continue
    return out


def logged_spend(log: Path) -> float:
    """All money booked so far, repeated attempts included: known cost plus the highest price where it is unknown."""
    return sum(q.get("usd", 0.0) + q.get("usd_assumed", 0.0) for q in _lines(log))


def workers_for(out_root: Path) -> int:
    """3 at first; one fewer after every launch that the rate limit stopped. Results play no part."""
    stops = sum(str(x.get("stop_reason") or "").startswith(RATE_LIMIT_STOP) for x in _lines(out_root / "sessions.jsonl"))
    return max(1, WORKERS - stops)


def run_all(pool: Path, out_root: Path, config: dict[str, Any], *, max_usd: float) -> dict[str, Any]:
    global _session
    jobs = build_schedule(load_anchor(pool))
    out_root.mkdir(parents=True, exist_ok=True)
    lock = (out_root / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"REFUSED: another launch is writing to {out_root.name}") from None
    cfg = out_root / "config.json"
    if cfg.exists():
        old = json.loads(cfg.read_text(encoding="utf-8"))
        diff = [k for k in IDENTITY_KEYS if json.dumps(old.get(k), sort_keys=True) != json.dumps(config[k], sort_keys=True)]
        if diff:
            raise SystemExit(f"REFUSED: {out_root.name} was started with different settings: {diff}")
    else:
        _write_json(cfg, config)
    workers = workers_for(out_root)
    _session = session = Session(out_root, max_usd)
    session.log("sessions", event="start", workers=workers, max_usd=max_usd, spent_usd=round(session.spent, 4))
    eval_kernel.call_llm_httpx = call_vertex
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    t0, ends = time.time(), Counter()
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_job, j, pool, out_root, session): j for j in jobs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            state = "not run" if res is None else "settled" if is_settled(res) else "to repeat"
            ends[state] += 1
            if state != "not run":
                # The arm is left out on purpose: cost or length per arm would hint at the token result.
                print(f"[{i}/{len(jobs)}] {futs[fut][2]}: {state}, total ${session.spent:.2f}, {time.time() - t0:.0f}s", flush=True)
    out = {"settled": ends["settled"], "to_repeat": ends["to repeat"], "not_run": ends["not run"],
           "stop_reason": session.stop_reason, "spent_usd": round(session.spent, 4)}
    session.log("sessions", event="end", **out)
    lock.close()
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def dry_run(pool: Path) -> dict[str, Any]:
    anchor = load_anchor(pool)
    jobs = build_schedule(anchor)
    n = {"total": len(jobs), "per_family": dict(Counter(f for f, _, _ in jobs)), "per_arm": dict(Counter(a for _, a, _ in jobs))}
    print(json.dumps({"dry_run": n, "first_jobs": jobs[:3], "model": MODEL, "thinking": THINKING}, indent=2))
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="count jobs; no key, no network")
    mode.add_argument("--formal", action="store_true")
    ap.add_argument("--allow-formal", action="store_true")
    ap.add_argument("--instances-dir", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-usd", type=float, help="hard cap on all spending so far and to come; no default")
    args = ap.parse_args(argv)
    if args.dry_run:
        dry_run(args.instances_dir)
        return 0
    if args.max_usd is None:
        raise SystemExit("REFUSED: pass --max-usd")
    if not 0 < args.max_usd <= MAX_TOTAL_USD:
        raise SystemExit(f"REFUSED: --max-usd counts all money spent so far and must not exceed {MAX_TOTAL_USD:.0f}")
    want = assert_prereg_ready(args.allow_formal)
    anchor = load_anchor(args.instances_dir)
    if pool_digest(args.instances_dir, anchor, "input") != want["pool:input"]:
        raise SystemExit("REFUSED: case inputs differ from the pre-registration")
    if schedule_digest(anchor) != want["schedule"]:
        raise SystemExit("REFUSED: this Python shuffles the schedule differently from the pre-registration")
    release = release_record()
    sandbox = preflight()
    if sandbox["image_id"] != want["sandbox:image"]:
        raise SystemExit("REFUSED: the sandbox image is not the pre-registered one")
    out = run_all(args.instances_dir, args.out_root, build_config(args.instances_dir, anchor, sandbox, release), max_usd=args.max_usd)
    return 0 if out["settled"] == EXPECTED_JOBS else 1


if __name__ == "__main__":
    raise SystemExit(main())
