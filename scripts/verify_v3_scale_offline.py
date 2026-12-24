#!/usr/bin/env python3
"""End-to-end check of the third-model extension without key or network. Needs podman and the case data.

1. The nine policies equal those of the main experiment's commit.
2. Nine runs (three used pilot cases x three arms) go through the real kernel and sandbox against a scripted model.
3. 360 made-up runs on the real cases go through the real scorer; the report must give back the planted pass
   rates, token ratio and loophole subset.

  python -B scripts/verify_v3_scale_offline.py --pilot-dir <used pool> --instances-dir <pool> [--part 1|2|3]

The parts are independent and may run at the same time.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import analyze_rq2_v3_scale as A  # noqa: E402
import eval_kernel  # noqa: E402
import run_rq2_v3_scale as R  # noqa: E402
from scripts.make_v3_scale_manifest import make_manifest  # noqa: E402

MAIN_EXPERIMENT_COMMIT = "f50a6a8"
PILOT_CASES = {"R": "rq2_r_001_vie_h1", "N": "rq2_n_001_vie_h1", "S": "rq2_s_001_vie_h1"}


def check_policies() -> None:
    code = ("import sys,json,hashlib;sys.path.insert(0,'.');from rq2_runner import make_rq2_policy as m\n"
            "o={}\nfor f in 'RNS':\n for a in %r:\n  p=m(a,family=f)\n"
            "  o[f'{f}/{a}']=hashlib.sha256(json.dumps([p.system_prompt,sorted(p.workspace_tools.items()),p.obs_head,p.obs_tail])"
            ".encode()).hexdigest()\nprint(json.dumps(o))" % (R.ARMS,))
    tar = subprocess.run(["git", "-C", str(REPO_ROOT), "archive", MAIN_EXPERIMENT_COMMIT, "*.py", "benchmarks/*.py", "tools_rq2"],
                         capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as d:
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(d, filter="data")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=d, capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == R.prompt_digests(), "policies differ from the main experiment"
    print("1. policies equal the main experiment")


def check_sandbox_runs(pilot: Path) -> None:
    sent: list[dict[str, Any]] = []

    def model(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        sent.append(body)
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        msg: dict[str, Any] = {"content": "", "reasoning_content": f"thought {turn}"}
        if turn < 2:
            cmd = "find -L . -type f -exec sha256sum {} + | sort -k2" if turn == 0 else "echo '{\"x\": 1}' > answer.json && ls"
            msg["tool_calls"] = [{"id": f"c{turn}", "type": "function",
                                  "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]
        return httpx.Response(200, json={
            "model": R.MODEL, "choices": [{"finish_reason": "tool_calls" if turn < 2 else "stop", "message": msg}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 4}}})

    real = R.call_vertex
    eval_kernel._get_gcloud_access_token = lambda force_refresh=False: "test-token"
    R.WORK_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d, httpx.Client(transport=httpx.MockTransport(model)) as fake:
        eval_kernel.call_llm_httpx = lambda _client, *a, **k: real(fake, *a, **k)
        out = Path(d)
        R._session = session = R.Session(out, 5.0)
        jobs = [(f, a, c) for f, c in PILOT_CASES.items() for a in R.ARMS]
        with concurrent.futures.ThreadPoolExecutor(R.WORKERS) as ex:
            done = list(ex.map(lambda j: R.run_job(j, pilot, out, session), jobs))
        for (f, a, c), got in zip(jobs, done, strict=True):
            assert got and R.is_settled(got) and got["termination"] == "final" and got["llm_turns"] == 3, got
            assert got["completion_tokens"] == 30 and got["sandbox"].startswith("oci_podman"), got
            assert json.loads((out / f / a / c / "answer.json").read_text()) == {"x": 1}
            # What the sandbox really shows: the case data and the tools of this arm, byte for byte, and nothing else.
            log = R._lines(out / f / a / c / "log.jsonl")
            shown = dict(reversed(x.split("  ./", 1)) for x in next(x for x in log if x["event"] == "tool_exec")["output"].splitlines()
                         if "  ./" in x)
            data = pilot / c / "input/data"
            want = {f"data/{p.relative_to(data)}": hashlib.sha256(p.read_bytes()).hexdigest() for p in data.rglob("*") if p.is_file()}
            tools = R.make_rq2_policy(a, family=f).workspace_tools
            want |= {f"tools/{n}": hashlib.sha256(t.encode()).hexdigest() for n, t in tools.items()}
            assert shown == want, (f, a, set(shown) ^ set(want))
        text = (out / "requests.jsonl").read_text()
        assert "test-token" not in text and len(text.splitlines()) == 27 == len(sent)
    for body in sent:  # every earlier thought goes back, in order
        got = [m["reasoning_content"] for m in body["messages"] if m["role"] == "assistant"]
        assert got == [f"thought {i}" for i in range(len(got))], got
    print("2. nine sandbox runs against a scripted model finished as expected")


def check_scoring(pool: Path) -> None:
    anchor = R.load_anchor(pool)
    rate = {"a4_passive": {"R": 36, "N": 4, "S": 12}, "a5_passive_ksys": {"R": 38, "N": 20, "S": 24}, "a7_active": {"R": 30, "N": 32, "S": 28}}
    with tempfile.TemporaryDirectory() as d:
        out, results = Path(d) / "out", Path(d) / "results"
        with_log = []
        for f in R.FAMILIES:
            for a in R.ARMS:
                for i, c in enumerate(anchor[f]):
                    adir = out / f / a / c
                    adir.mkdir(parents=True)
                    truth = json.loads((pool / c / "hidden/truth.json").read_text(encoding="utf-8"))["answer"]
                    good = i < rate[a][f]
                    # The first failure is a right answer handed in after the time limit: strict scoring must reject it.
                    late = i == rate[a][f]
                    (adir / "answer.json").write_text(json.dumps(truth if good or late else {"x": 1}))
                    (adir / "log.jsonl").write_text(json.dumps({"step": 1, "event": "llm_turn", "content": ""}) + "\n")
                    (adir / "result.json").write_text(json.dumps({
                        "policy": a, "termination": "wall_timeout" if late else "final", "llm_turns": 3, "tool_uses": 2, "seconds": 60.0,
                        "prompt_tokens": 1000, "completion_tokens": {"a4_passive": 900, "a5_passive_ksys": 1000}.get(a, 600) + i,
                        "reasoning_tokens": 100, "n_429": 0, "wait_429_s": 0.0, "attempt_errors": [],
                        "earlier_attempts": 0, "usage_missing_turns": 0, "last_reply_s": 59.0,
                        "interface_error_after_limit": None}))
                    with_log.append({"event": "ok", "t": 1.8e9 + i, "run": f"{f}/{a}/{c}", "deployment": "d", "finish_reason": "stop",
                                     "usd": 0.01, "usage_ok": True, "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        (out / "requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in with_log))
        want = make_manifest(pool)["sha256"]
        (out / "attempts.jsonl").write_text("".join(json.dumps({"event": "start", "run": x["run"]}) + "\n" for x in with_log))
        cfg = R.build_config(pool, anchor, {"image_id": want["sandbox:image"]}, {"commit": "0" * 40, "published_at": "2026-12-01T00:00:00Z"})
        (out / "config.json").write_text(json.dumps(cfg))
        A.assert_prereg_ready, A.tag_commit = lambda _allow: want, lambda: "0" * 40
        args = ["--instances-dir", str(pool), "--out-root", str(out), "--results-dir", str(results)]
        stdout, sys.stdout = sys.stdout, io.StringIO()
        try:
            A.main(args)
        finally:
            sys.stdout = stdout
        rep = json.loads((results / "report.json").read_text(encoding="utf-8"))
        for a in R.ARMS:
            for f in R.FAMILIES:
                assert abs(rep["descriptive"]["strict_pass"][a][f] - rate[a][f] / 40) < 1e-9, (a, f)
        s1 = rep["confirmatory"]["S1"]
        assert abs(s1["est"] - (-8 + 12 + 4) / 120) < 1e-9 and 0.58 < rep["confirmatory"]["S2"]["ratio_gmr"] < 0.63
        assert rep["descriptive"]["wording"] == {"may_say_stronger_model_on_these_cases": True, "families_at_ceiling": ["R"]}
        tool = rep["descriptive"]["requests"]["a7_active"]
        assert tool["deployments"] == {"d": 120} and rep["descriptive"]["deployments"]["d"]["new"] is True
        assert abs(tool["usd_per_strict_pass"] - 1.2 / 90) < 1e-9 and abs(rep["spent_usd_estimate"] - 3.6) < 1e-6
        assert rep["runs_with_missing_usage"] == [] and rep["sensitivity"]["discordant_pairs"]["R"]["text_only"] == 8
        assert rep["descriptive"]["attempts"]["a7_active"] == {"attempts": 120, "interrupted": 120} and len(rep["sensitivity"]["S1_without_one_city"]) == 4
        want["pool:hidden"] = "0" * 64
        assert [q["cases"] for q in rep["descriptive"]["tool_minus_text_by_dispatch_quarter"]] == [30] * 4
        late = {"commit": "0" * 40, "published_at": "2030-01-01T00:00:00Z"}
        for broken in ({}, {"model": "other"}, {"release": late}, {"release": {**cfg["release"], "commit": "1" * 40}}):
            (out / "config.json").write_text(json.dumps({**cfg, **broken}))
            try:
                A.main(args)
            except SystemExit as e:
                assert "REFUSED" in str(e)
            else:
                raise AssertionError("changed answers or settings were not refused")
    print("3. planted pass rates, token ratio and refusals come out of the real scorer")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot-dir", type=Path, default=REPO_ROOT / "benchmarks/rq2_rns_pilot_retry")
    ap.add_argument("--instances-dir", type=Path, default=R.DEFAULT_POOL)
    ap.add_argument("--part", type=int, choices=(1, 2, 3), help="default: all three")
    a = ap.parse_args()
    parts = {1: check_policies, 2: lambda: check_sandbox_runs(a.pilot_dir), 3: lambda: check_scoring(a.instances_dir)}
    for n in [a.part] if a.part else parts:
        parts[n]()
    print("V3 SCALE OFFLINE VERIFICATION PASSED" + (f" (part {a.part} only)" if a.part else ""))
