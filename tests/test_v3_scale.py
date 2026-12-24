"""Offline tests of the third-model extension: runner, retry rules, guard and analysis. No key, no network."""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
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
R.time = type("NoSleep", (), {"time": staticmethod(R.time.time), "sleep": staticmethod(lambda _s: None)})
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

    R._session = R.Session(tmp / f"req{len(list(tmp.iterdir()))}.jsonl", 100.0)
    R._session.log_path.touch()
    c = R._ctx
    c.run, c.attempt, c.reasoning, c.cost, c.n_429, c.wait_429_s = "S/a7_active/x", 0, list(reasoning or []), 0.0, 0, 0.0
    err = None
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        try:
            R.call_vertex(client, "unused", R.MODEL, messages or [{"role": "user", "content": "q"}], max_tokens=16384,
                          temperature=0.2, seed=1)
        except Exception as e:  # noqa: BLE001
            err = e
    log = R._session.log_path.read_text(encoding="utf-8")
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
        assert abs(log[0]["usd"] - (0.5 * 0.30 + 0.5 * 0.03 + 0.1 * 1.20)) < 1e-9 and log[0]["deployment"] == "dep-1"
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
            err, seen, _ = call(t, [bad])
            assert isinstance(err, eval_kernel.TransportAPIError) and len(seen) == 3
            assert call(t, [bad, bad, ok])[0] is None
        err, _, log = call(t, [(200, ok_body(model="deepseek-other"))])
        assert err and "deepseek-other" in R._session.stop_reason and log[-1]["usd"] > 0, "a renamed model stops the run"
        cut = ok_body(choices=[{"finish_reason": "length", "message": {"content": None}}])
        err, _, log = call(t, [(200, cut)])
        assert err is None and log[0]["finish_reason"] == "length" and R._ctx.reasoning == [""]


def res(term: str = "final", turns: int = 5, **over: Any) -> dict[str, Any]:
    return {"termination": term, "llm_turns": turns, "tool_uses": 1, "seconds": 1.0, "completion_tokens": 9, **over}


def test_is_settled() -> None:
    e400 = {"error": f"{R.HTTP_400_ERROR} HTTP 400: x", "llm_turns": 2}
    for term in ("final", "no_answer", "max_steps", "wall_timeout", "context_overflow"):
        assert R.is_settled(res(term)) and not R.is_settled(res(term, 0)), term
    for term in ("transport_error", "infra_error", "api_error"):
        assert not R.is_settled(res(term))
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
        got = R.run_all(pool, out, config, workers=4, **k)
    return got, buf.getvalue()


def test_run_resume_budget() -> None:
    calls: Counter[str] = Counter()
    script: dict[str, list[Any]] = {}

    def fake(**k: Any) -> dict[str, Any]:
        key = "/".join(k["attempt_dir"].parts[-3:])
        calls[key] += 1
        k["attempt_dir"].mkdir(parents=True)
        assert k["model"] == R.MODEL and k["max_steps"] == 40 and k["max_attempt_seconds"] == 900.0 and k["max_tokens"] == 16384
        R._session.note(event="ok", usd=0.01)
        R._session.add(0.01)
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
        script.update({jobs[0]: [res("transport_error"), res()], jobs[1]: [OSError("disk"), res()], jobs[2]: [e400],
                       jobs[3]: [res("transport_error")] * 3 + [res()], jobs[4]: [res("wall_timeout", 0), res()]})
        # Budget: stops early, says so, and starts nothing new.
        got, text = quiet_run(pool, out, cfg, max_usd=1.0)
        assert got["not_run"] > 200 and "budget" in got["stop_reason"] and 1.0 <= got["spent_usd"] < 1.1
        refused(R.run_all, pool, out, {**cfg, "model": "y"}, workers=1, max_usd=9.0)
        n = sum(calls.values())
        got, text2 = quiet_run(pool, out, cfg, max_usd=50.0)
        assert got["settled"] == 360 and abs(got["spent_usd"] - 0.01 * sum(calls.values())) < 1e-6, "aborted attempts are paid for too"
        assert sum(calls.values()) > n
        assert [calls[j] for j in jobs[:6]] == [2, 2, 3, 4, 2, 1]
        first = json.loads((out / jobs[2] / "result.json").read_text())
        assert first["termination"] == "api_error" and len(first["attempt_errors"]) == 3 and R.is_settled(first)
        assert (out / (jobs[0] + ".retry_0")).is_dir(), "earlier attempts are kept"
        before = sum(calls.values())
        assert quiet_run(pool, out, cfg, max_usd=50.0)[0]["settled"] == 360 and sum(calls.values()) == before
        assert not any(w in (text + text2).lower() for w in (*R.ARMS, "pass", "token")), "runner output must stay blind"
        A.require_complete(out, R.load_anchor(pool))
        (out / jobs[7] / "result.json").unlink()
        assert "359/360" in refused(A.require_complete, out, R.load_anchor(pool))


def test_prereg_guard() -> None:
    assert "--allow-formal" in refused(R.assert_prereg_ready, False)
    assert "--max-usd" in refused(R.main, ["--formal"])
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        def git(*a: str) -> None:
            subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], check=True,
                           capture_output=True, stdin=subprocess.DEVNULL)

        git("init", "-q")
        for p in R.FROZEN_PATHS:
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            (root / p).write_text(p)
        rows = [f"| `{p}` | x | `{hashlib.sha256(p.encode()).hexdigest()}` |" for p in R.FROZEN_PATHS]
        rows += [f"| `pool:{x}` | `{'0' * 64}` |" for x in ("input", "hidden")]
        doc = root / R.PREREG_DOC
        doc.parent.mkdir(parents=True)

        def state(text: str, tag: bool = True) -> None:
            doc.write_text(text)
            git("add", "-A")
            git("commit", "-qm", "x", "--allow-empty")
            if tag:
                git("tag", "-f", R.TAG_NAME)

        check = lambda: R.assert_prereg_ready(True, repo_root=root)  # noqa: E731
        state("\n".join(rows), tag=False)
        assert "does not exist" in refused(check)
        state("\n".join(rows[1:]))
        assert "run_rq2_v3_scale.py" in refused(check)
        state("\n".join(rows[:-1]))
        assert "pool:hidden" in refused(check)
        state("\n".join(rows))
        assert check()["pool:input"] == "0" * 64
        (root / "stray").write_text("x")
        assert "not clean" in refused(check)
        (root / "stray").unlink()
        state("\n".join([*rows, "later edit"]), tag=False)
        assert "changed after tag" in refused(check)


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
    def row(s1: float, s2: float, s3: float, ci: tuple[float, float] = (-0.1, 0.1)) -> str:
        h = A.bretz_graphical_holm({"S1": s1, "S2": s2, "S3": s3}, alpha=A.ALPHA, weights=A.WEIGHTS, transitions=A.TRANSITIONS)
        return A.verdict(h["rejected_set"], list(ci))["row"]

    assert row(0.001, 0.001, 0.001) == "1" and row(0.001, 0.001, 0.4) == "2" and row(0.001, 0.4, 0.001) == "3"
    assert row(0.4, 0.001, 0.001) == "4" and row(0.4, 0.001, 0.001, (-0.3, -0.01)) == "5" and row(0.4, 0.4, 0.001) == "6"
    assert row(0.026, 0.004, 0.001) == "4", "S2 at 0.005 stands although S1 misses 0.025"
    assert row(0.019, 0.024, 0.019) == "1" and row(0.021, 0.024, 0.001) == "6", "S2 is tested again at 0.025 only after S1 and S3"


def test_no_local_paths() -> None:
    for p in ("run_rq2_v3_scale.py", "analyze_rq2_v3_scale.py", "scripts/verify_v3_scale_offline.py", "tests/test_v3_scale.py"):
        assert "/ho" + "me/" not in (REPO_ROOT / p).read_text(encoding="utf-8"), p


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} passed")
    print("ALL V3 SCALE TESTS PASSED!")
