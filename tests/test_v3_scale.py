"""Offline tests of the third-model extension: runner, retry rules, guard and analysis. No key, no network."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import itertools
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import analyze_rq2_v3_scale as A
import eval_kernel
import run_rq2_v3_scale as R

SECRET = "ya29.test-token"
ANCHOR_DIR = REPO_ROOT / "benchmarks/rq2_rns_confirmatory"


class Clock(threading.local):
    """Time that moves only when somebody sleeps or the scripted server takes time; every thread has its own."""

    now = 1_800_000_000.0

    def time(self) -> float:
        return self.now

    monotonic = time

    def sleep(self, s: float) -> None:
        self.now += s


CLOCK = R.time = eval_kernel.time = Clock()
R.os.fsync = lambda _fd: None  # thousands of tiny writes; durability itself is not under test
eval_kernel._get_gcloud_access_token = lambda force_refresh=False: SECRET


def refused(fn, *a, **k) -> str:
    try:
        fn(*a, **k)
    except SystemExit as e:
        assert "REFUSED" in str(e), e
        return str(e)
    raise AssertionError("not refused")


def ok_body(**over: Any) -> dict[str, Any]:
    body = {"model": R.MODEL, "choices": [{"finish_reason": "stop", "message": {"content": "hi", "reasoning_content": "why"}}],
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "prompt_tokens_details": {"cached_tokens": 500_000}}}
    return {**body, **over}


def call(tmp: Path, replies: list[Any], messages: list[dict[str, Any]] | None = None, reasoning: list[str] | None = None):
    """Send one request against scripted replies `(status, body)` or exceptions."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        r = replies[min(len(seen), len(replies)) - 1]
        if isinstance(r, Exception):
            raise r
        return httpx.Response(r[0], json=r[1], headers={"x-vertex-ai-model": "dep-1"})

    out = tmp / str(len(list(tmp.iterdir())))
    out.mkdir()
    R._session = R.Session(out, 100.0)
    (out / "requests.jsonl").touch()
    c = R._ctx
    c.t0, c.last_reply_s, c.cost_assumed, c.usage_missing = CLOCK.now, None, 0.0, 0
    c.run, c.attempt, c.reasoning, c.cost, c.n_429, c.wait_429_s = "S/a7_active/x", 0, list(reasoning or []), 0.0, 0, 0.0
    err = None
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        try:
            R.call_vertex(client, "unused", R.MODEL, messages or [{"role": "user", "content": "q"}], max_tokens=16384,
                          temperature=0.2, seed=1)
        except Exception as e:  # noqa: BLE001
            err = e
    log = (out / "requests.jsonl").read_text(encoding="utf-8")
    assert abs(R._session.reserved) < 1e-12, "every reservation is released"
    assert SECRET not in log and SECRET not in str(err)
    return err, seen, [json.loads(x) for x in log.splitlines()]


def test_schedule() -> None:
    jobs = R.build_schedule(R.load_anchor(ANCHOR_DIR))
    assert jobs == R.build_schedule(R.load_anchor(ANCHOR_DIR)) and len(set(jobs)) == 360
    assert Counter((f, a) for f, a, _ in jobs) == {(f, a): 40 for f in R.FAMILIES for a in R.ARMS}
    assert all(len({c for _, _, c in jobs[i:i + 3]}) == 1 for i in range(0, 360, 3)), "arms of a case must be adjacent"
    assert len({tuple(a for _, a, _ in jobs[i:i + 3]) for i in range(0, 360, 3)}) == 6, "all arm orders occur"


def test_request_content() -> None:
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "tool_call_id": "1", "content": "o"}, {"role": "assistant", "content": "b"}]
    with tempfile.TemporaryDirectory() as d:
        err, seen, log = call(Path(d), [(200, ok_body())], msgs, ["r1", "r2"])
        assert err is None
        sent = json.loads(seen[0].content)
        assert set(sent) == {"model", "messages", "tools", "max_tokens", "thinking", "reasoning_effort"}, sorted(sent)
        assert sent["thinking"] == {"type": "enabled"} and sent["reasoning_effort"] == "high" and sent["max_tokens"] == 16384
        assert [m.get("reasoning_content") for m in sent["messages"]] == [None, "r1", None, "r2"]
        assert "reasoning_content" not in msgs[1], "the kernel's own messages must stay unchanged"
        assert R._ctx.reasoning == ["r1", "r2", "why"]
        assert abs(log[0]["usd"] - (0.5 * 0.30 + 0.5 * 0.006 + 0.1 * 1.20)) < 1e-9 and log[0]["deployment"] == "dep-1"
        err, _, _ = call(Path(d), [(200, ok_body())], msgs, ["only one"])
        assert isinstance(err, (RuntimeError, IndexError))


def test_error_handling() -> None:
    ok = (200, ok_body())
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        err, seen, _ = call(t, [(429, {}), (429, {}), (429, {}), (429, {}), ok])
        assert err is None and len(seen) == 5 and R._ctx.n_429 == 4 and R._ctx.wait_429_s > 50
        err, seen, _ = call(t, [(429, {})])
        assert isinstance(err, eval_kernel.TransportAPIError) and len(seen) == R.MAX_429_WAITS + R.MAX_TRANSPORT_RETRIES + 1
        err, seen, _ = call(t, [(401, {"e": SECRET}), ok])
        assert err is None and len(seen) == 2 and R._session.stop_reason is None
        for status in (401, 403, 404):
            err, _, _ = call(t, [(status, {})])
            assert isinstance(err, RuntimeError) and R._session.stop_reason, status
        err, seen, _ = call(t, [(400, {"error": "bad field `length` token context"})])
        assert str(err).startswith(R.HTTP_400_ERROR) and len(seen) == 1, "vague wording is not a context overflow"
        err, _, _ = call(t, [(400, {"error": "This model's maximum context length is 1048576 tokens"})])
        assert isinstance(err, eval_kernel.ContextOverflowError)
        for bad in ((504, {}), httpx.ReadTimeout("slow")):
            err, seen, log = call(t, [bad])
            assert isinstance(err, eval_kernel.TransportAPIError) and len(seen) == 3
            assert R._session.spent >= 3 * 16384 * 1.2e-6 and R._ctx.cost == 0, "unknown cost is booked at its maximum"
            assert call(t, [bad, bad, ok])[0] is None
        err, _, log = call(t, [(200, ok_body(model="deepseek-other"))])
        assert err and "deepseek-other" in R._session.stop_reason and log[-1]["usd"] > 0, "a renamed model stops the run"
        cut = ok_body(choices=[{"finish_reason": "length", "message": {"content": None}}])
        err, _, log = call(t, [(200, cut)])
        assert err is None and log[0]["finish_reason"] == "length" and R._ctx.reasoning == [""]


def res(term: str = "final", turns: int = 5, **over: Any) -> dict[str, Any]:
    return {"termination": term, "llm_turns": turns, "tool_uses": 1, "seconds": 1.0, "completion_tokens": 9, "attempt_errors": [], **over}


def test_is_settled() -> None:
    e400 = {"error": f"{R.HTTP_400_ERROR} HTTP 400: x", "llm_turns": 2}
    for term in ("final", "no_answer", "max_steps", "wall_timeout", "context_overflow"):
        assert R.is_settled(res(term)) and not R.is_settled(res(term, 0)), term
    for term in ("transport_error", "infra_error", "api_error"):
        assert not R.is_settled(res(term))
    assert not R.is_settled({"termination": "final", "llm_turns": 5}), "killed before the runner's own fields were written"
    assert R.is_settled(res("api_error", attempt_errors=[e400] * 3))
    assert not R.is_settled(res("api_error", attempt_errors=[e400] * 2))
    assert not R.is_settled(res("api_error", attempt_errors=[e400, e400, {**e400, "llm_turns": 0}]))
    assert not R.is_settled(res("api_error", attempt_errors=[e400, e400, {"error": "HTTP 403: x", "llm_turns": 2}]))


@contextlib.contextmanager
def fake_pool():
    """The 120 real case names with a dummy prompt each, and a scripted `evaluate_attempt`."""
    orig = eval_kernel.evaluate_attempt, eval_kernel.call_llm_httpx, R.WORK_ROOT
    with tempfile.TemporaryDirectory() as d:
        pool, out = Path(d) / "pool", Path(d) / "out"
        pool.mkdir()
        shutil.copy(ANCHOR_DIR / "anchor_subset_40.json", pool)
        for cs in R.load_anchor(pool).values():
            for c in cs:
                (pool / c / "input/data").mkdir(parents=True)
                (pool / c / "input/prompt.md").write_text(c)
        R.WORK_ROOT = Path(d) / "work"
        try:
            yield pool, out
        finally:
            eval_kernel.evaluate_attempt, eval_kernel.call_llm_httpx, R.WORK_ROOT = orig


def quiet_run(pool: Path, out: Path, config: dict[str, Any], **k: Any) -> tuple[dict[str, Any], str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        got = R.run_all(pool, out, config, **k)
    return got, buf.getvalue()


def test_run_resume_budget() -> None:
    calls: Counter[str] = Counter()
    script: dict[str, list[Any]] = {}

    def fake(**k: Any) -> dict[str, Any]:
        key = "/".join(k["attempt_dir"].parts[-3:])
        calls[key] += 1
        k["attempt_dir"].mkdir(parents=True)
        assert k["model"] == R.MODEL and k["max_steps"] == 40 and k["max_attempt_seconds"] == 900.0 and k["max_tokens"] == 16384
        assert R._session.reserve(0.01)
        R._session.settle(0.01, 0.01)
        R._session.note(event="ok", usd=0.01)
        step = script.get(key, [])
        r = step[min(calls[key], len(step)) - 1] if step else res()
        if isinstance(r, Exception):
            raise r
        (k["attempt_dir"] / "log.jsonl").write_text(json.dumps({"error": r.get("err", "HTTP 503")}) + "\n")
        return dict(r)

    cfg = {k: "x" for k in R.IDENTITY_KEYS}
    with fake_pool() as (pool, out):
        eval_kernel.evaluate_attempt = fake
        jobs = ["/".join(j) for j in R.build_schedule(R.load_anchor(pool))]
        e400 = res("api_error", err=f"{R.HTTP_400_ERROR} HTTP 400: x")
        # Far apart, so that they never look like an outage (six failed attempts in a row).
        flaky = jobs[0], jobs[15], jobs[30], jobs[45], jobs[60]
        script.update(zip(flaky, ([res("transport_error"), res()], [OSError("disk"), res()], [e400],
                                  [res("transport_error")] * 3 + [res()], [res("wall_timeout", 0), res()]), strict=True))
        # Budget: stops early, says so, and starts nothing new.
        got, text = quiet_run(pool, out, cfg, max_usd=2.0)
        assert got["not_run"] > 200 and "budget" in got["stop_reason"] and 0.95 <= got["spent_usd"] <= 1.0 + 3 * 0.01
        refused(R.run_all, pool, out, {**cfg, "model": "y"}, max_usd=9.0)
        n = sum(calls.values())
        got, text2 = quiet_run(pool, out, cfg, max_usd=50.0)
        assert got["settled"] == 360 and abs(got["spent_usd"] - 0.01 * sum(calls.values())) < 1e-6, "aborted attempts are paid for too"
        assert sum(calls.values()) > n
        assert [calls[j] for j in (*flaky, jobs[5])] == [2, 2, 3, 4, 2, 1]
        first = json.loads((out / flaky[2] / "result.json").read_text())
        assert [e["error"] for e in first["attempt_errors"]] == [e400["err"]] * 3, "all three messages are kept"
        assert first["termination"] == "api_error" and len(first["attempt_errors"]) == 3 and R.is_settled(first)
        assert (out / (jobs[0] + ".retry_0")).is_dir(), "earlier attempts are kept"
        log = R._lines(out / "attempts.jsonl")
        assert Counter(x["event"] for x in log) == {"start": sum(calls.values()), "end": sum(calls.values())}
        assert [x["attempt"] for x in log if x["run"] == flaky[3] and x["event"] == "end"] == [0, 1, 2, 3], "numbered across launches"
        assert [x["event"] for x in R._lines(out / "sessions.jsonl")] == ["start", "end"] * 2
        with (out / ".lock").open("w") as lock:
            R.fcntl.flock(lock, R.fcntl.LOCK_EX)
            assert "another launch" in refused(R.run_all, pool, out, cfg, max_usd=50.0)
        before = sum(calls.values())
        assert quiet_run(pool, out, cfg, max_usd=50.0)[0]["settled"] == 360 and sum(calls.values()) == before
        assert not any(w in (text + text2).lower() for w in (*R.ARMS, "pass", "token")), "runner output must stay blind"
        A.require_complete(out, R.load_anchor(pool))
        (out / jobs[7] / "result.json").unlink()
        assert "359/360" in refused(A.require_complete, out, R.load_anchor(pool))


def bash(cmd: str) -> dict[str, Any]:
    call = {"id": "c", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}
    return {"finish_reason": "tool_calls", "message": {"content": "", "reasoning_content": "r", "tool_calls": [call]}}


ANSWER = bash("echo '{\"x\": 1}' > answer.json")
DONE = {"finish_reason": "stop", "message": {"content": "done", "reasoning_content": "r"}}
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100}


@contextlib.contextmanager
def kernel(steps: list[tuple[float, Any]] | dict[str, list[tuple[float, Any]]]):
    """The real kernel and runner against scripted `(seconds, choice | status | exception)` replies, by case name."""
    orig = eval_kernel.SANDBOX_MODE, eval_kernel.PYTHON_BIN, eval_kernel.call_llm_httpx, R.WORK_ROOT
    left = steps if isinstance(steps, dict) else {"c": list(steps)}

    def handler(req: httpx.Request) -> httpx.Response:
        secs, r = left[json.loads(req.content)["messages"][1]["content"].split()[-1]].pop(0)
        if callable(r):
            r = r()
        CLOCK.now += secs
        if isinstance(r, BaseException):
            raise r
        if isinstance(r, int):
            return httpx.Response(r, json={"error": f"scripted {r}"})
        return httpx.Response(200, json={"model": R.MODEL, "choices": [r], "usage": r.get("usage", USAGE)})

    with tempfile.TemporaryDirectory() as d, httpx.Client(transport=httpx.MockTransport(handler)) as fake:
        root = Path(d)
        for c in left:
            (root / f"pool/{c}/input/data").mkdir(parents=True)
            (root / f"pool/{c}/input/prompt.md").write_text(c)
        (root / "out").mkdir()
        R.WORK_ROOT = root / "work"
        eval_kernel.SANDBOX_MODE = "subprocess"
        bash_path = shutil.which("bash")
        if bash_path:
            bash_dir = str(Path(bash_path).parent)
            if bash_dir not in ("/usr/local/bin", "/usr/bin", "/bin") and bash_dir not in eval_kernel.PYTHON_BIN.split(":"):
                eval_kernel.PYTHON_BIN = f"{eval_kernel.PYTHON_BIN}:{bash_dir}"
        eval_kernel.call_llm_httpx = lambda _c, *a, **k: R.call_vertex(fake, *a, **k)

        def launch(max_usd: float = 50.0) -> R.Session:
            R._session = R.Session(root / "out", max_usd)
            R._session.log("sessions", event="start")
            return R._session

        def run(max_usd: float = 50.0, case: str = "c", session: R.Session | None = None) -> dict[str, Any] | None:
            return R.run_job(("N", "a7_active", case), root / "pool", root / "out", session or launch(max_usd))

        run.launch, run.out = launch, root / "out"
        try:
            yield run, left if isinstance(steps, dict) else left["c"]
        finally:
            eval_kernel.SANDBOX_MODE, eval_kernel.PYTHON_BIN, eval_kernel.call_llm_httpx, R.WORK_ROOT = orig


class Killed(BaseException):
    """Stands for a process that dies: nothing after it is written."""


def test_kernel_edge_cases() -> None:
    """Each ending is checked twice: as it happens and after another launch, which must change nothing."""
    late400 = [(1, ANSWER), (1, 400)]
    cases: list[tuple[str, list[tuple[float, Any]], dict[str, Any]]] = [
        ("last request sent at 899 s, answered at 930 s", [(899, ANSWER), (31, DONE)],
         {"termination": "final", "last_reply_s": 930.0}),
        ("answer written, but the next step starts after 900 s", [(901, ANSWER)], {"termination": "wall_timeout", "has_answer": True}),
        ("waiting for 429 crosses 900 s", [(880, ANSWER), (0, 429), (0, 429), (0, 429), (0, ANSWER)],
         {"termination": "wall_timeout", "n_429": 3}),
        ("reply without usage", [(1, ANSWER), (1, {**DONE, "usage": {}})], {"termination": "final", "usage_missing_turns": 1}),
        ("first turn fails, second attempt works", [(1, 504)] * 3 + [(1, ANSWER), (1, DONE)],
         {"termination": "final", "earlier_attempts": 1}),
        ("interface error after 900 s, model had replied", [(890, ANSWER), (20, 503), (1, 503), (1, 503)],
         {"termination": "wall_timeout", "interface_error_after_limit": "transport_error", "earlier_attempts": 0}),
        ("interface error after 900 s, no reply yet", [(901, 503), (1, 503), (1, 503), (1, ANSWER), (1, DONE)],
         {"termination": "final", "interface_error_after_limit": None, "earlier_attempts": 1}),
        ("400 after a reply, three times", late400 * 3, {"termination": "api_error", "earlier_attempts": 2}),
        ("connection lost after a reply", [(1, ANSWER)] + [(1, 503)] * 3 + [(1, ANSWER), (1, DONE)],
         {"termination": "final", "earlier_attempts": 1}),
    ]
    for name, steps, want in cases:
        with kernel(steps) as (run, left):
            got = run()
            assert not left and got and R.is_settled(got), (name, got)
            assert {k: got[k] for k in want} == want, (name, got)
            assert run() == got, name
            if "usage" in name:
                assert got["assumed_cost_usd"] > 0.019 and got["completion_tokens"] == 100
    with kernel([(1, ANSWER), (1, 400), (1, ANSWER), (1, 400), (1, 400), (1, ANSWER), (1, DONE)]) as (run, left):
        got = run()
        assert got and not R.is_settled(got), "a 400 on the first request is no failure of the model"
        got = run()
        assert not left and got and R.is_settled(got) and got["earlier_attempts"] == 3
    # Too little money for the next request: the run stops, is not scored, and starts afresh when money is added.
    with kernel([(1, {**ANSWER, "usage": {"prompt_tokens": 4_000_000, "completion_tokens": 1}}), (1, ANSWER), (1, DONE)]) as (run, left):
        assert run(1.21) is None and len(left) == 2 and "budget" in R._session.stop_reason
        assert R._session.spent <= 1.21
        got = run()
        assert not left and got and R.is_settled(got) and got["earlier_attempts"] == 1


def test_interrupted_launches() -> None:
    """The start of an attempt is on disk before its first request, so no interruption loses count."""
    def interrupted(run: Any) -> None:
        try:
            run()
        except Killed:
            return
        raise AssertionError("not interrupted")

    # Killed after the second 400: the next launch counts the 400s anew, the attempts go on.
    with kernel([(1, ANSWER), (1, 400), (1, ANSWER), (1, 400), (1, Killed())] + [(1, ANSWER), (1, 400)] * 3) as (run, left):
        interrupted(run)
        got = run()
        assert not left and got and R.is_settled(got) and got["earlier_attempts"] == 5 and len(got["attempt_errors"]) == 3
        log = R._lines(run.out / "attempts.jsonl")
        assert [(x["launch"], x["attempt"]) for x in log if x["event"] == "start"] == [(1, 0), (1, 1), (1, 2), (2, 3), (2, 4), (2, 5)]
        assert sum(x["event"] == "end" for x in log) == 5, "the killed attempt has a start line only"
    # A 503 between the 400s: the launch ends without a result, the next one repeats the run.
    with kernel([(1, ANSWER), (1, 400), (1, ANSWER)] + [(1, 503)] * 3 + [(1, ANSWER), (1, 400), (1, ANSWER), (1, DONE)]) as (run, left):
        got = run()
        assert got and not R.is_settled(got) and [e["error"][:8] for e in got["attempt_errors"]] == ["HTTP 400", "transpor", "HTTP 400"]
        got = run()
        assert not left and got and R.is_settled(got) and got["termination"] == "final"
    # Exactly 900 s and a 400: the clock comes first.
    with kernel([(899, ANSWER), (1, 400)]) as (run, left):
        got = run()
        assert not left and got and got["termination"] == "wall_timeout" and got["interface_error_after_limit"] == "api_error"
    # The ninth attempt is killed: there is no tenth, even though it left no result.
    with kernel([(1, 503)] * 24 + [(1, Killed()), (1, DONE)]) as (run, left):
        run(), run()
        interrupted(run)
        assert run() is None and len(left) == 1 and "9 attempts" in R._session.stop_reason
    # Killed right after the start line, before the kernel made a folder; and half a line at the end of a log.
    with kernel([(1, ANSWER), (1, DONE)]) as (run, left):
        run.launch().log("attempts", event="start", run="N/a7_active/c", attempt=0)
        with (run.out / "requests.jsonl").open("a") as f:
            f.write('{"event": "ok", "usd": 0.')
        got = run()
        assert got and got["earlier_attempts"] == 1 and len(R._lines(run.out / "requests.jsonl")) == 2


def test_parallel_runs_keep_their_own_clock_and_errors() -> None:
    """Two runs take turns: one ends normally at 930 s, the other loses the connection at 300 s."""
    turn = threading.Barrier(2, timeout=10)

    def after_the_other(reply: Any) -> Any:
        def wait() -> Any:
            turn.wait()
            return reply
        return wait

    steps = {"slow": [(899, after_the_other(ANSWER)), (31, after_the_other(DONE))],
             "broken": [(290, after_the_other(ANSWER)), (0, after_the_other(503)), (1, 503), (1, 503), (1, ANSWER), (1, DONE)]}
    with kernel(steps) as (run, left):
        session = run.launch()
        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            slow, broken = [f.result() for f in [ex.submit(run, case=c, session=session) for c in ("slow", "broken")]]
        assert not any(left.values()) and slow["termination"] == "final" and slow["last_reply_s"] == 930.0
        assert slow["attempt_errors"] == [] and slow["earlier_attempts"] == 0 and slow["est_cost_usd"] > 0
        ends = {(x["run"], x["attempt"]): x for x in R._lines(run.out / "attempts.jsonl") if x["event"] == "end"}
        first = ends["N/a7_active/broken", 0]
        assert first["termination"] == "transport_error" and first["last_reply_s"] == 290.0 and "HTTP 503" in first["error"]
        assert broken["termination"] == "final" and broken["last_reply_s"] == 2.0 and broken["earlier_attempts"] == 1
        times = [q["elapsed_s"] for q in R._lines(run.out / "requests.jsonl") if q["run"].endswith("broken") and q["attempt"] == 0]
        assert times[0] == 290.0 and times[1] == 290.0 and times[-1] == 299.5, times


def test_nine_attempts_then_stop() -> None:
    with kernel([(1, 503)] * 27) as (run, left):
        for n in (1, 2, 3):
            got = run()
            assert got and not R.is_settled(got) and got["earlier_attempts"] == 3 * n - 1
        assert not left and run() is None and "9 attempts" in R._session.stop_reason
        assert not any(a in R._session.stop_reason for a in R.ARMS), "the reason is shown on screen, so it names no arm"


def test_outage_stops_the_launch() -> None:
    cfg = {k: "x" for k in R.IDENTITY_KEYS}
    for error, workers in (("HTTP 429", 2), ("HTTP 503", 3)):
        with fake_pool() as (pool, out):
            n = Counter()

            def fake(error: str = error, n: Counter = n, **k: Any) -> dict[str, Any]:
                n["calls"] += 1
                k["attempt_dir"].mkdir(parents=True)
                (k["attempt_dir"] / "log.jsonl").write_text(json.dumps({"error": f"transport failed: {error}: x"}) + "\n")
                return res("transport_error", 0)

            eval_kernel.evaluate_attempt = fake
            got, _ = quiet_run(pool, out, cfg, max_usd=20.0)
            assert 6 <= n["calls"] <= 9 and "in a row" in got["stop_reason"] and got["settled"] == 0
            assert R.workers_for(out) == workers, "only a stop by the rate limit lowers the number of workers"


def test_prereg_guard_and_release() -> None:
    assert "--allow-formal" in refused(R.assert_prereg_ready, False)
    assert "--max-usd" in refused(R.main, ["--formal"])
    assert "must not exceed 100" in refused(R.main, ["--formal", "--max-usd", "100.01"])
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        def git(*a: str) -> str:
            return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], check=True,
                                  capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()

        git("init", "-q")
        files = (R.PREREG_DOC, *R.FROZEN_PATHS)
        for p in files:
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            (root / p).write_text(p)
        full = {p: hashlib.sha256(p.encode()).hexdigest() for p in files}
        full |= {x: "0" * 64 for x in ("schedule", "sandbox:image", "pool:input", "pool:hidden")}
        manifest = root / R.MANIFEST
        manifest.parent.mkdir(parents=True)

        def state(want: dict[str, str], tag: bool = True) -> None:
            manifest.write_text(json.dumps({"sha256": want}))
            git("add", "-A")
            git("commit", "-qm", "x", "--allow-empty")
            if tag:
                git("tag", "-f", R.TAG_NAME)

        def check() -> dict[str, str]:
            return R.assert_prereg_ready(True, repo_root=root)

        state(full, tag=False)
        assert "does not exist" in refused(check)
        for gone in ("run_rq2_v3_scale.py", R.PREREG_DOC, "pool:hidden", "sandbox:image"):
            state({k: v for k, v in full.items() if k != gone})
            assert gone in refused(check)
        state(full)
        assert check() == full
        (root / "stray").write_text("x")
        assert "not clean" in refused(check)
        (root / "stray").unlink()

        good = {"tag_name": R.TAG_NAME, "immutable": True, "published_at": "2026-12-27T00:00:00Z", "html_url": "u",
                "assets": [{"name": "FREEZE_MANIFEST.json", "digest": "sha256:" + hashlib.sha256(manifest.read_bytes()).hexdigest()}]}
        head = git("rev-parse", "HEAD")

        def record(rel: tuple[int, Any], sha: str) -> Any:
            get = lambda url, timeout: httpx.Response(*((rel[0],) if "releases" in url else (200,)),  # noqa: E731
                                                      json=rel[1] if "releases" in url else {"sha": sha})
            return R.release_record(repo_root=root, get=get)

        assert record((200, good), head) == {
            "url": "u", "published_at": good["published_at"], "immutable": True, "commit": head}
        assert "no published" in refused(record, (404, {}), head)
        assert "no published" in refused(record, (200, {**good, "draft": True}), head)
        assert "no published" in refused(record, (200, {**good, "tag_name": "other"}), head)
        assert "does not carry" in refused(record, (200, {**good, "assets": []}), head)
        assert "not the local one" in refused(record, (200, good), "0" * 40)
        (root / R.PREREG_DOC).write_text("later edit")
        state({**full, R.PREREG_DOC: hashlib.sha256(b"later edit").hexdigest()}, tag=False)
        assert "changed after tag" in refused(check)


def test_every_imported_module_is_frozen() -> None:
    R.prompt_digests()
    used = {str(Path(m.__file__).resolve().relative_to(REPO_ROOT)) for m in list(sys.modules.values())
            if getattr(m, "__file__", None) and Path(m.__file__).resolve().is_relative_to(REPO_ROOT)}
    assert used - {"tests/test_v3_scale.py"} <= set(R.FROZEN_PATHS), used - set(R.FROZEN_PATHS)


def test_older_models_are_reproduced() -> None:
    old = A.restrict_old(R.load_anchor(ANCHOR_DIR))
    want = {"qwen4": (0.1167, 0.0480, 0.4530, 0.325, (-0.25, 0.30, 0.30)), "gemma4": (0.1583, 0.0569, 0.4744, 0.0833, (-0.325, 0.575, 0.225))}
    for m, (est, se, gmr, base, fam) in want.items():
        p = A.primary(old[m])
        assert abs(p["S1"]["est"] - est) < 1e-4 and abs(p["S1"]["se"] - se) < 1e-4 and abs(p["S2"]["ratio_gmr"] - gmr) < 1e-4
        assert abs(A.rates(old[m], A.BASE)["mean"] - base) < 1e-4 and p["verdict"]["row"] == "1"
        assert all(abs(p["S1"]["family_means"][f] - x) < 1e-9 for f, x in zip(A.FAMILIES, fam, strict=True))


def test_stratified_t() -> None:
    # One family is the ordinary one-sample t test: mean 0.5, sd 1, n 4 -> t 1, df 3, p 0.19550.
    x = [0.5 + d * (3 / 4) ** 0.5 for d in (-1, 1, -1, 1)]
    got = A.stratified_t({"R": x})
    assert abs(got["t"] - 1) < 1e-9 and abs(got["df"] - 3) < 1e-9 and abs(got["p"] - 0.195501) < 1e-5
    assert abs(A.stratified_t({"R": x}, greater=False)["p"] - (1 - 0.195501)) < 1e-5
    flat = A.stratified_t({"R": [0.0] * 4, "N": x})
    assert abs(flat["est"] - 0.25) < 1e-9 and abs(flat["se"] - 0.25) < 1e-9 and abs(flat["df"] - 3) < 1e-9
    # One constant family neither blocks nor decides the pooled test (example of the external review).
    mixed = A.stratified_t({"N": [0.5] * 32, "S": [0.0] * 16 + [0.5] * 16})
    assert abs(mixed["est"] - 0.375) < 1e-9 and abs(mixed["se"] - 0.022451) < 1e-6 and abs(mixed["df"] - 31) < 1e-9 and mixed["p"] < 1e-9
    assert A.stratified_t({"R": [0.0] * 4}, null=-0.075)["p"] == 0.0 and A.stratified_t({"R": [0.0] * 4})["p"] == 1.0


def test_holm_matches_closed_testing() -> None:
    # Weights of every intersection hypothesis, derived by hand from the ring S2 -> S1 -> S3 -> S2.
    inter = {("S1", "S2", "S3"): (0.8, 0.2, 0.0), ("S1", "S2"): (0.8, 0.2), ("S1", "S3"): (1.0, 0.0), ("S2", "S3"): (0.2, 0.8),
             ("S1",): (1.0,), ("S2",): (1.0,), ("S3",): (1.0,)}
    grid = (0.0001, 0.004, 0.006, 0.019, 0.021, 0.024, 0.026, 0.5)
    for ps in itertools.product(grid, repeat=3):
        p = dict(zip(("S1", "S2", "S3"), ps, strict=True))
        hit = {j: any(p[h] <= w * A.ALPHA for h, w in zip(j, ws, strict=True)) for j, ws in inter.items()}
        want = {h: all(v for j, v in hit.items() if h in j) for h in p}
        got = A.bretz_graphical_holm(p, alpha=A.ALPHA, weights=A.WEIGHTS, transitions=A.TRANSITIONS)["rejected_set"]
        assert got == want, (p, got, want)


def test_verdict_rows() -> None:
    def row(s1: float, s2: float, s3: float) -> str:
        h = A.bretz_graphical_holm({"S1": s1, "S2": s2, "S3": s3}, alpha=A.ALPHA, weights=A.WEIGHTS, transitions=A.TRANSITIONS)
        return A.verdict(h["rejected_set"])["row"]

    assert row(0.001, 0.001, 0.001) == "1" and row(0.001, 0.001, 0.4) == "2" and row(0.001, 0.4, 0.001) == "3"
    assert row(0.4, 0.001, 0.001) == "4" and row(0.4, 0.4, 0.001) == "5"
    assert row(0.026, 0.004, 0.001) == "4", "S2 at 0.005 stands although S1 misses 0.025"
    assert row(0.019, 0.024, 0.019) == "1" and row(0.021, 0.024, 0.001) == "5", "S2 is tested again at 0.025 only after S1 and S3"
    every = {(a, b, c): A.verdict({"S1": a, "S2": b, "S3": c}) for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    assert [k for k, v in every.items() if "获得复现" in v["text"]] == [(1, 1, 1)], "replicated only with all three"


def made_up(tool: int, text: int, base: int, **over: Any) -> dict[str, Any]:
    """40 cases per family; the first `n` of each arm pass. Tool runs use about 60% of the tokens."""
    def arm(name: str, n: int, tok: int) -> dict[str, Any]:
        return {f"c{i:02}": {"case": f"c{i:02}", "policy": name, "pass": i < n, "termination": "final", "completion_tokens": tok + i,
                             "last_reply_s": 100.0, "earlier_attempts": 0, "usage_missing_turns": 0, "n_429": 0,
                             "interface_error_after_limit": None, "city": f"city{i % 4}"} for i in range(40)}
    return {f: {A.TOOL: arm(A.TOOL, tool, 600), A.TEXT: arm(A.TEXT, text, 1000), A.BASE: arm(A.BASE, base, 900)} for f in A.FAMILIES}


def test_missing_usage_and_levels() -> None:
    rec = made_up(30, 28, 10)
    p = A.primary(rec)
    assert p["verdict"]["row"] == "1" and p["level_used"] == {"S1": 0.025, "S2": 0.005, "S3": 0.025} and p["not_tested"] == []
    rec["N"][A.TEXT]["c05"]["usage_missing_turns"] = 1
    rec["N"][A.BASE]["c05"]["usage_missing_turns"] = 1
    assert A.missing_usage(rec) == [f"{A.TEXT}/c05"], "S2 uses the 240 tool and text runs only"
    p = A.primary(rec, tokens_known=False)
    assert p["S2"]["p"] == 1.0 and p["holm"]["rejected"] == ["S1", "S3"] and abs(p["level_used"]["S1"] - 0.02) < 1e-9
    p = A.primary(made_up(10, 30, 10))
    assert p["verdict"]["row"] == "4" and p["not_tested"] == ["S3"]


def test_sensitivity() -> None:
    rec = made_up(30, 30, 10)
    rec["R"][A.TOOL]["c00"]["last_reply_s"] = 930.0
    rec["R"][A.TOOL]["c01"]["earlier_attempts"] = 1
    for c, n, late in (("c37", 2, None), ("c38", 0, "transport_error"), ("c39", 0, None)):
        rec["R"][A.TEXT][c].update(termination="wall_timeout", n_429=n, interface_error_after_limit=late)
    s = A.sensitivity(rec)
    for k, cases in (("S1_last_reply_after_900_s_counts_as_failed", 1), ("S1_repeated_runs_count_as_failed", 1),
                     ("S1_text_timeouts_with_429_or_interface_error_count_as_passed", 2)):
        assert abs(s[k]["est"] + cases / 120) < 1e-9, k
    assert s["S1_margin_5_points"]["est"] == 0 and s["discordant_pairs"]["N"] == {"tool_only": 0, "text_only": 0, "same": 40}
    assert sorted(s["S1_without_one_city"]) == ["city0", "city1", "city2", "city3"]
    assert A.primary(rec)["S1"]["est"] == 0, "the main test does not change"


def test_bounded_mean_p() -> None:
    # By hand for one case x = 1, null 0, low -1: factors 1.25, 1.5, 1.75, 1.95.
    assert abs(A.bounded_mean_p({"R": [1.0]}, 0.0) - 4 / (1.25 + 1.5 + 1.75 + 1.95)) < 1e-12
    assert A.bounded_mean_p({"R": [0.0, -1.0]}, 0.0) == 1.0
    # Exact size at the margin: every case is -1 with probability 7.5%, else 0 (the t test rejects in 4.86%).
    size = sum(math.comb(120, k) * 0.075**k * 0.925 ** (120 - k)
               for k in range(121) if A.bounded_mean_p({"R": [-1.0] * k + [0.0] * (120 - k)}, -0.075) <= 0.025)
    assert 0 < size <= 0.025, size
    ok = A.conservative_check(made_up(40, 20, 0))
    assert ok["S1"]["passed"] and ok["S3"]["passed"] and abs(ok["level"] - 0.02) < 1e-12
    gate = A.conservative_check(made_up(0, 20, 0))
    assert gate["S3"]["p"] < 0.02 and not gate["S3"]["passed"], "S3 waits for S1"


def test_no_local_paths() -> None:
    for p in ("run_rq2_v3_scale.py", "analyze_rq2_v3_scale.py", "scripts/verify_v3_scale_offline.py",
              "scripts/stress_v3_scale_tests.py", "scripts/make_v3_scale_manifest.py", "tests/test_v3_scale.py"):
        assert "/ho" + "me/" not in (REPO_ROOT / p).read_text(encoding="utf-8"), p


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} passed")
    print("ALL V3 SCALE TESTS PASSED!")
