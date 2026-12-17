#!/usr/bin/env python3
"""Unit tests for Stage 7 Gemini 4 Neon (AI Studio Interactions v1 Flex) ceiling runner."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import run_rq2_gemini_ceiling as gc  # noqa: E402
from eval_kernel import BASH_TOOL_SPEC, ContextOverflowError, TransportAPIError  # noqa: E402
from rq2_runner import annotate_trajectory_v2, make_rq2_policy  # noqa: E402


def test_tool_conversion() -> None:
    tools = gc.build_interactions_bash_tool()
    assert len(tools) == 1
    t = tools[0]
    src = BASH_TOOL_SPEC[0]["function"]
    assert t["type"] == "function"
    assert t["name"] == "bash"
    assert t["description"] == src["description"]
    assert t["parameters"] == src["parameters"]


def test_usage_parsing_and_flex_cost() -> None:
    # Verified live pattern: total_tokens == input + output + thought (output excludes thought)
    u1 = gc.parse_interaction_usage(
        {
            "total_input_tokens": 1000,
            "total_cached_tokens": 600,
            "total_output_tokens": 200,
            "total_thought_tokens": 300,
            "total_tool_use_tokens": 0,
            "total_tokens": 1500,  # 1000 + 200 + 300 -> total_input_tokens INCLUDES cached
        }
    )
    assert u1["prompt_tokens"] == 1000
    assert u1["uncached_input_tokens"] == 400
    assert u1["cached_tokens"] == 600
    assert u1["raw_output_tokens"] == 200
    assert u1["reasoning_tokens"] == 300
    assert u1["completion_tokens"] == 500
    c1 = gc.estimate_flex_cost_usd(u1["uncached_input_tokens"], u1["cached_tokens"], u1["completion_tokens"])
    expected_c1 = (400 * 1.50 + 600 * 0.075 + 500 * 7.50) / 1_000_000.0
    assert abs(c1 - expected_c1) < 1e-12

    # Alternate case if total_input_tokens excluded cached_tokens
    u2 = gc.parse_interaction_usage(
        {
            "total_input_tokens": 400,
            "total_cached_tokens": 600,
            "total_output_tokens": 200,
            "total_thought_tokens": 300,
            "total_tool_use_tokens": 0,
            "total_tokens": 1500,  # 400 + 600 + 200 + 300 -> total_input_tokens EXCLUDES cached
        }
    )
    assert u2["uncached_input_tokens"] == 400
    assert u2["cached_tokens"] == 600
    assert u2["prompt_tokens"] == 1000
    assert u2["completion_tokens"] == 500


def test_budget_fuse_thread_safety() -> None:
    fuse = gc.BudgetFuse(max_usd=1.0, initial_usd=0.2)
    assert fuse.can_launch()
    assert not fuse.tripped

    def _worker() -> None:
        for _ in range(40):
            fuse.add_cost(0.005)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    # 0.2 + 4 * 40 * 0.005 = 1.0
    assert abs(fuse.spent_usd - 1.0) < 1e-9
    assert fuse.tripped
    assert not fuse.can_launch()


def test_flex_only_and_retries_and_redaction() -> None:
    fake_key = "AIzaSy-SUPER-SECRET-TEST-KEY-99999"
    attempts = {"n": 0}
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == fake_key
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return httpx.Response(503, text=f"overloaded for key {fake_key}")
        return httpx.Response(
            200,
            json={
                "id": "v1_ok_1",
                "status": "completed",
                "service_tier": "flex",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": "done"}]}],
                "usage": {"total_input_tokens": 10, "total_output_tokens": 5, "total_thought_tokens": 2, "total_tokens": 17},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # Must refuse non-flex
        try:
            gc.call_interactions_v1(
                client,
                fake_key,
                model="gemini-4-neon",
                service_tier="standard",
                system_instruction="sys",
                turn_input="hi",
                tools=gc.build_interactions_bash_tool(),
                sleep_fn=lambda _: None,
            )
            raise AssertionError("Should refuse standard tier")
        except ValueError:
            pass

        resp, _ = gc.call_interactions_v1(
            client,
            fake_key,
            model="gemini-4-neon",
            service_tier="flex",
            system_instruction="sys",
            turn_input="hi",
            tools=gc.build_interactions_bash_tool(),
            max_retries=6,
            sleep_fn=lambda _: None,
        )
        assert resp["id"] == "v1_ok_1"
        assert attempts["n"] == 3
        for p in seen_payloads:
            assert p["service_tier"] == "flex"
            assert "temperature" not in p["generation_config"]
            assert p["generation_config"]["thinking_level"] == "medium"
            assert p["store"] is True

    # Test exhausted retries redacts secret
    def always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text=f"quota error leaking {fake_key}")

    with httpx.Client(transport=httpx.MockTransport(always_429)) as client:
        try:
            gc.call_interactions_v1(
                client,
                fake_key,
                model="gemini-4-neon",
                service_tier="flex",
                system_instruction="sys",
                turn_input="hi",
                tools=gc.build_interactions_bash_tool(),
                max_retries=2,
                sleep_fn=lambda _: None,
            )
            raise AssertionError("Should raise TransportAPIError")
        except TransportAPIError as e:
            assert fake_key not in str(e)
            assert "<REDACTED_API_KEY>" in str(e)

    # Test HTTP 400 context overflow detection
    def ctx_400(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="input is too long: exceeds maximum context window tokens")

    with httpx.Client(transport=httpx.MockTransport(ctx_400)) as client:
        try:
            gc.call_interactions_v1(
                client,
                fake_key,
                model="gemini-4-neon",
                service_tier="flex",
                system_instruction="sys",
                turn_input="hi",
                tools=gc.build_interactions_bash_tool(),
                sleep_fn=lambda _: None,
            )
            raise AssertionError("Should raise ContextOverflowError")
        except ContextOverflowError:
            pass


def test_multiturn_attempt_and_annotator_compat() -> None:
    fake_key = "AIzaSy-MOCK-KEY-NEVER-LOG"
    captured_requests: list[dict[str, Any]] = []
    turn = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        turn["i"] += 1
        i = turn["i"]
        if i == 1:
            # Turn 1: call bash with >6000 char stdout to test .obs archiving + inspect_geo
            return httpx.Response(
                200,
                json={
                    "id": "v1_turn_1",
                    "status": "requires_action",
                    "service_tier": "flex",
                    "steps": [
                        {"type": "thought", "signature": "BASE64_SIG_1"},
                        {
                            "type": "function_call",
                            "id": "call_1",
                            "name": "bash",
                            "arguments": {"command": "python3 /work/tools/domain_ref.py && python3 -c \"print('X'*7000)\""},
                        },
                    ],
                    "usage": {
                        "total_input_tokens": 500,
                        "total_cached_tokens": 0,
                        "total_output_tokens": 30,
                        "total_thought_tokens": 70,
                        "total_tokens": 600,
                    },
                },
            )
        if i == 2:
            # Turn 2: reply without answer.json -> triggers 1 missing_answer_nudge
            return httpx.Response(
                200,
                json={
                    "id": "v1_turn_2",
                    "status": "completed",
                    "service_tier": "flex",
                    "steps": [
                        {"type": "thought", "signature": "BASE64_SIG_2"},
                        {"type": "model_output", "content": [{"type": "text", "text": "Almost done."}]},
                    ],
                    "usage": {
                        "total_input_tokens": 1200,
                        "total_cached_tokens": 400,
                        "total_output_tokens": 20,
                        "total_thought_tokens": 30,
                        "total_tokens": 1250,
                    },
                },
            )
        if i == 3:
            # Turn 3: write answer.json after nudge
            return httpx.Response(
                200,
                json={
                    "id": "v1_turn_3",
                    "status": "requires_action",
                    "service_tier": "flex",
                    "steps": [
                        {
                            "type": "function_call",
                            "id": "call_3",
                            "name": "bash",
                            "arguments": {"command": "python3 -c \"import json; open('answer.json','w').write(json.dumps({'ok': 1}))\""},
                        }
                    ],
                    "usage": {
                        "total_input_tokens": 1400,
                        "total_cached_tokens": 1000,
                        "total_output_tokens": 25,
                        "total_thought_tokens": 25,
                        "total_tokens": 1450,
                    },
                },
            )
        # Turn 4: final reply
        return httpx.Response(
            200,
            json={
                "id": "v1_turn_4",
                "status": "completed",
                "service_tier": "flex",
                "steps": [
                    {"type": "model_output", "content": [{"type": "text", "text": "Wrote answer.json."}]}
                ],
                "usage": {
                    "total_input_tokens": 1500,
                    "total_cached_tokens": 1200,
                    "total_output_tokens": 10,
                    "total_thought_tokens": 10,
                    "total_tokens": 1520,
                },
            },
        )

    old_mode = os.environ.get("GEO_RSI_SANDBOX_MODE")
    os.environ["GEO_RSI_SANDBOX_MODE"] = "subprocess"
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_dir = tdp / "data"
            data_dir.mkdir()
            (data_dir / "dummy.txt").write_text("hello\n", encoding="utf-8")
            attempt_dir = tdp / "attempt"
            work_root = tdp / "work"
            pol = make_rq2_policy("a6_passive_kstdout", family="R")
            fuse = gc.BudgetFuse(max_usd=5.0)

            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                summary = gc.evaluate_gemini_attempt(
                    policy=pol,
                    task_prompt="Solve the task.",
                    input_data_dir=data_dir,
                    attempt_dir=attempt_dir,
                    work_root=work_root,
                    api_key=fake_key,
                    budget_fuse=fuse,
                    http_client=client,
                )

            assert summary["termination"] == "final"
            assert summary["has_answer"] is True
            assert summary["llm_turns"] == 4
            assert summary["tool_uses"] == 2
            assert summary["observed_service_tiers"] == ["flex"]
            assert summary["prompt_tokens"] == 500 + 1200 + 1400 + 1500
            assert summary["cached_tokens"] == 0 + 400 + 1000 + 1200
            assert summary["uncached_input_tokens"] == 500 + 800 + 400 + 300
            assert summary["raw_output_tokens"] == 30 + 20 + 25 + 10
            assert summary["reasoning_tokens"] == 70 + 30 + 25 + 10
            assert summary["completion_tokens"] == 220
            assert fuse.spent_usd > 0 and abs(fuse.spent_usd - summary["est_cost_usd"]) < 1e-5

            # Verify interaction-scoped fields resent on EVERY turn + previous_interaction_id chaining
            assert len(captured_requests) == 4
            assert "previous_interaction_id" not in captured_requests[0]
            assert captured_requests[1]["previous_interaction_id"] == "v1_turn_1"
            assert captured_requests[2]["previous_interaction_id"] == "v1_turn_2"
            assert captured_requests[3]["previous_interaction_id"] == "v1_turn_3"
            for req in captured_requests:
                assert req["service_tier"] == "flex"
                assert req["system_instruction"] == pol.system_prompt
                assert req["tools"] == gc.build_interactions_bash_tool()
                assert req["generation_config"] == {"thinking_level": "medium", "max_output_tokens": 16384}
                assert req["store"] is True

            # Verify function_result payload format on turn 2
            assert isinstance(captured_requests[1]["input"], list)
            fr = captured_requests[1]["input"][0]
            assert fr["type"] == "function_result"
            assert fr["name"] == "bash"
            assert fr["call_id"] == "call_1"
            assert fr["result"][0]["type"] == "text"
            assert ".obs/step_01_0.txt" in fr["result"][0]["text"]

            # Verify missing_answer_nudge sent on turn 3
            assert isinstance(captured_requests[2]["input"], str)
            assert "answer.json" in captured_requests[2]["input"]

            # Verify annotate_trajectory_v2 seamlessly detects read_kstdout_capsule & invoked_tool!
            mech = annotate_trajectory_v2(attempt_dir, {"rq2_family": "R"}, "R")
            assert mech["invoked_tool"] is True
            assert mech["read_kstdout_capsule"] is True

            # Verify secret never leaked into any artifact
            for fp in attempt_dir.rglob("*"):
                if fp.is_file():
                    assert fake_key not in fp.read_text(encoding="utf-8", errors="ignore")
    finally:
        if old_mode is None:
            os.environ.pop("GEO_RSI_SANDBOX_MODE", None)
        else:
            os.environ["GEO_RSI_SANDBOX_MODE"] = old_mode


def test_schedule_modes() -> None:
    anchor = json.loads(gc.DEFAULT_ANCHOR_SUBSET.read_text(encoding="utf-8"))
    by_fam = anchor["by_family"]

    p12 = gc.build_ceiling_schedule(by_fam, mode="pilot12", schedule_seed=20261211)
    assert len(p12) == 12
    assert len(set(p12)) == 12
    assert {c for _, _, c in p12} == {by_fam["R"][0], by_fam["N"][0], by_fam["S"][0]}
    assert {a for _, a, _ in p12} == set(gc.CEILING_ARMS)

    f480 = gc.build_ceiling_schedule(by_fam, mode="full480", schedule_seed=20261211)
    assert len(f480) == 480
    assert len(set(f480)) == 480
    for fam in gc.CEILING_FAMILIES:
        fam_jobs = [j for j in f480 if j[0] == fam]
        assert len(fam_jobs) == 160
        assert {c for _, _, c in fam_jobs} == set(by_fam[fam])

    # Deterministic & verify all 120 anchor cases have input/prompt.md and input/data
    assert f480 == gc.build_ceiling_schedule(by_fam, mode="full480", schedule_seed=20261211)
    for fam in gc.CEILING_FAMILIES:
        for cid in by_fam[fam]:
            assert (gc.DEFAULT_INSTANCES_DIR / cid / "input/prompt.md").is_file(), cid
            assert (gc.DEFAULT_INSTANCES_DIR / cid / "input/data").is_dir(), cid


def test_bare36_selection_and_schedule() -> None:
    anchor = json.loads(gc.DEFAULT_ANCHOR_SUBSET.read_text(encoding="utf-8"))
    manifest = json.loads((gc.DEFAULT_INSTANCES_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_fam = anchor["by_family"]

    sel1 = gc.select_bare36_subset(by_fam, manifest, seed=20261211)
    sel2 = gc.select_bare36_subset(by_fam, manifest, seed=20261211)
    assert sel1 == sel2
    assert sel1["total_cases"] == 36

    # Exact city balance (3/3/3/3) and exact stratum quotas + pinned pilot12 cases
    expected_strata = {
        "R": {"h1": 3, "h2": 4, "h3": 5},
        "N": {"h1": 5, "h2": 7},
        "S": {"h1": 3, "h2": 4, "h3": 5},
    }
    expected_pinned = {
        "R": "rq2_r_017_vie_h1",
        "N": "rq2_n_037_vie_h1",
        "S": "rq2_s_017_vie_h1",
    }
    for fam in gc.CEILING_FAMILIES:
        cids = sel1["by_family"][fam]
        assert len(cids) == 12 and len(set(cids)) == 12
        assert set(cids).issubset(set(by_fam[fam]))
        assert expected_pinned[fam] in cids
        assert sel1["city_counts_by_family"][fam] == {"vienna": 3, "berlin": 3, "helsinki": 3, "melbourne": 3}
        assert sel1["stratum_counts_by_family"][fam] == expected_strata[fam]

    jobs = gc.build_ceiling_schedule(by_fam, mode="bare36", schedule_seed=20261211, manifest=manifest)
    assert len(jobs) == 36
    assert len(set(jobs)) == 36
    assert {arm for _, arm, _ in jobs} == {"a1_bare"}
    for fam in gc.CEILING_FAMILIES:
        fam_cids = {cid for f, _, cid in jobs if f == fam}
        assert fam_cids == set(sel1["by_family"][fam])


def main() -> int:
    for fn in (
        test_tool_conversion,
        test_usage_parsing_and_flex_cost,
        test_budget_fuse_thread_safety,
        test_flex_only_and_retries_and_redaction,
        test_multiturn_attempt_and_annotator_compat,
        test_schedule_modes,
        test_bare36_selection_and_schedule,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL test_gemini_ceiling PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
