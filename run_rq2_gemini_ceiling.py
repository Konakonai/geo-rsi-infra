#!/usr/bin/env python3
"""Stage 7 Closed-Weight Frontier Ceiling Control Runner (`gemini-4-neon` via Google AI Studio Interactions v1).

Standalone post-prereg runner (ZERO edits to any of the 21 frozen `prereg-v1.1` files):
- Calls Google AI Studio Interactions v1 (`POST https://generativelanguage.googleapis.com/v1/interactions`)
  with `model="gemini-4-neon"`, `service_tier="flex"` (strictly no fallback to Standard),
  `generation_config={"thinking_level": "medium", "max_output_tokens": 16384}` (canonical default
  temperature 1.0 omitted), `store=True`, and interaction-scoped fields resent on every turn
  alongside `previous_interaction_id`.
- Executes `bash` tool calls inside the exact same rootless Podman OCI 4 GB sandbox
  (`localhost/geo-rsi-sandbox:v1`, `--network=none`, `:ro` data/tools, `cmd_timeout_s=180`,
  `truncate_head_tail(3500, 3500)`, `.obs/step_XX_Y.txt` archiving, `answer_snapshots.jsonl`,
  and `log.jsonl` event schema) so `rq2_runner.analyze_rq2` and `annotate_trajectory_v2` work seamlessly.
- Enforces a thread-safe hard USD budget fuse (`--max-usd`) using official Flex pricing
  ($1.50/1M uncached input, $0.075/1M cached input, $7.50/1M output+thought).
- Strict key hygiene: reads `~/.config/geo-rsi/aistudio_api_key` in memory only; never prints,
  logs, echoes, or writes the key into any artifact or exception text.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from eval_kernel import (  # noqa: E402
    BASH_TOOL_SPEC,
    ContextOverflowError,
    TransportAPIError,
    _is_context_overflow_error,
    run_sandboxed_bash,
)
from policy import AgentPolicy  # noqa: E402
from rq2_runner import WORK_ROOT, analyze_rq2, make_rq2_policy  # noqa: E402

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1/interactions"
DEFAULT_MODEL = "gemini-4-neon"
DEFAULT_SERVICE_TIER = "flex"
DEFAULT_THINKING_LEVEL = "medium"
DEFAULT_MAX_OUTPUT_TOKENS = 16384
DEFAULT_HTTP_TIMEOUT_S = 600.0
DEFAULT_CMD_TIMEOUT_S = 180
DEFAULT_MAX_STEPS = 40
DEFAULT_MAX_ATTEMPT_SECONDS = 1800.0
DEFAULT_MAX_TURN_RETRIES = 6
DEFAULT_ATTEMPT_RETRIES = 2
DEFAULT_SCHEDULE_SEED = 20261211
DEFAULT_KEY_PATH = Path.home() / ".config/geo-rsi/aistudio_api_key"

DEFAULT_INSTANCES_DIR = REPO_ROOT / "benchmarks/rq2_rns_confirmatory"
DEFAULT_ANCHOR_SUBSET = DEFAULT_INSTANCES_DIR / "anchor_subset_40.json"
DEFAULT_OUT_ROOT = REPO_ROOT / "runs/rq2_gemini_ceiling/gemini4_neon"

CEILING_FAMILIES: tuple[str, ...] = ("R", "N", "S")
CITIES_ORDER: tuple[str, ...] = ("vienna", "berlin", "helsinki", "melbourne")
CEILING_ARMS: tuple[str, ...] = (
    "a1_bare",
    "a5_passive_ksys",
    "a6_passive_kstdout",
    "a7_active",
)
BARE36_QUOTAS: dict[str, dict[int, int]] = {
    "R": {1: 3, 2: 4, 3: 5},
    "N": {1: 5, 2: 7},
    "S": {1: 3, 2: 4, 3: 5},
}
DEFAULT_CONFIRMATORY_RESULTS_ROOT = REPO_ROOT / "results/rq2_confirmatory"

# Official Google AI Studio Flex tier rates for gemini-4-neon (USD per 1M tokens)
FLEX_INPUT_USD_PER_M = 1.50
FLEX_CACHED_USD_PER_M = 0.075
FLEX_OUTPUT_USD_PER_M = 7.50  # Output + thought tokens


class BudgetExceededError(RuntimeError):
    """Raised when the thread-safe hard USD budget fuse blocks launching a new attempt."""


def redact_secret(text: str, api_key: str | None) -> str:
    """Scrub API key from any diagnostic string before logging or raising."""
    if not text or not api_key:
        return text
    return text.replace(api_key, "<REDACTED_API_KEY>")


def load_aistudio_api_key(key_path: Path = DEFAULT_KEY_PATH) -> str:
    """Load AI Studio API key strictly in memory from `key_path`."""
    p = Path(key_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"AI Studio API key file not found at {p}")
    key = p.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"AI Studio API key file is empty: {p}")
    return key


def build_interactions_bash_tool() -> list[dict[str, Any]]:
    """Convert `eval_kernel.BASH_TOOL_SPEC` into Interactions v1 tool declaration."""
    fn = BASH_TOOL_SPEC[0]["function"]
    return [
        {
            "type": "function",
            "name": fn["name"],
            "description": fn["description"],
            "parameters": fn["parameters"],
        }
    ]


def parse_interaction_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    """Parse Interactions v1 usage object into canonical token counts.

    Verified against live `gemini-4-neon` Interactions v1 responses:
    - `total_output_tokens` excludes `total_thought_tokens` (`total_tokens ==
      total_input_tokens + total_output_tokens + total_thought_tokens + total_tool_use_tokens`).
    - Automatically detects whether `total_input_tokens` includes or excludes
      `total_cached_tokens` using the `total_tokens` identity when `total_cached_tokens > 0`.
    """
    u = usage or {}
    in_tok = int(u.get("total_input_tokens") or 0)
    cached_tok = int(u.get("total_cached_tokens") or 0)
    out_tok = int(u.get("total_output_tokens") or 0)
    thought_tok = int(u.get("total_thought_tokens") or 0)
    tool_use_tok = int(u.get("total_tool_use_tokens") or 0)
    total_tok = int(u.get("total_tokens") or 0)

    # Determine whether total_input_tokens includes cached_tok (standard Gemini behavior)
    # or excludes cached_tok.
    if total_tok > 0 and cached_tok > 0:
        err_inclusive = abs((in_tok + out_tok + thought_tok + tool_use_tok) - total_tok)
        err_exclusive = abs((in_tok + cached_tok + out_tok + thought_tok + tool_use_tok) - total_tok)
        if err_exclusive < err_inclusive:
            uncached_in = max(0, in_tok)
            prompt_tok = uncached_in + cached_tok
        else:
            prompt_tok = max(0, in_tok)
            uncached_in = max(0, prompt_tok - cached_tok)
    else:
        prompt_tok = max(0, in_tok)
        uncached_in = max(0, prompt_tok - cached_tok)

    # OpenAI-compatible completion_tokens includes reasoning/thought tokens;
    # AI Studio bills output + thought at the same Flex output rate ($7.50/1M).
    comp_tok = max(0, out_tok) + max(0, thought_tok)
    return {
        "prompt_tokens": prompt_tok,
        "uncached_input_tokens": uncached_in,
        "cached_tokens": max(0, cached_tok),
        "raw_output_tokens": max(0, out_tok),
        "reasoning_tokens": max(0, thought_tok),
        "completion_tokens": comp_tok,
        "tool_use_tokens": max(0, tool_use_tok),
        "total_tokens": total_tok or (prompt_tok + comp_tok + max(0, tool_use_tok)),
    }


def estimate_flex_cost_usd(
    uncached_input_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute exact USD cost at gemini-4-neon Flex rates ($1.50 / $0.075 / $7.50 per 1M)."""
    return (
        max(0, uncached_input_tokens) * FLEX_INPUT_USD_PER_M
        + max(0, cached_tokens) * FLEX_CACHED_USD_PER_M
        + max(0, completion_tokens) * FLEX_OUTPUT_USD_PER_M
    ) / 1_000_000.0


class BudgetFuse:
    """Thread-safe hard USD budget fuse refusing new launches once `spent_usd >= max_usd`."""

    def __init__(self, max_usd: float, initial_usd: float = 0.0) -> None:
        self.max_usd = float(max_usd)
        self._spent_usd = float(initial_usd)
        self._lock = threading.Lock()
        self._tripped = self._spent_usd >= self.max_usd

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def tripped(self) -> bool:
        with self._lock:
            return self._tripped

    def can_launch(self) -> bool:
        with self._lock:
            if self._spent_usd >= self.max_usd:
                self._tripped = True
                return False
            return True

    def add_cost(self, delta_usd: float) -> float:
        with self._lock:
            self._spent_usd += max(0.0, float(delta_usd))
            if self._spent_usd >= self.max_usd:
                self._tripped = True
            return self._spent_usd


def extract_interaction_steps(resp: dict[str, Any]) -> tuple[list[dict[str, Any]], str, int]:
    """Extract `(function_calls, model_text, thought_count)` from Interactions v1 response."""
    steps = resp.get("steps")
    if steps is None:
        steps = resp.get("outputs") or []
    function_calls: list[dict[str, Any]] = []
    text_parts: list[str] = []
    thought_count = 0

    for st in steps:
        if not isinstance(st, dict):
            continue
        stype = st.get("type")
        if stype == "function_call":
            function_calls.append(st)
        elif stype == "thought":
            thought_count += 1
        elif stype == "model_output":
            content = st.get("content")
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                        text_parts.append(str(part["text"]))
                    elif isinstance(part, str):
                        text_parts.append(part)
        elif stype == "text" and st.get("text"):
            text_parts.append(str(st["text"]))

    return function_calls, "\n".join(text_parts).strip(), thought_count


def call_interactions_v1(
    client: httpx.Client,
    api_key: str,
    *,
    model: str,
    service_tier: str,
    system_instruction: str,
    turn_input: Any,
    tools: list[dict[str, Any]],
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    previous_interaction_id: str | None = None,
    interactions_url: str = INTERACTIONS_URL,
    max_retries: int = DEFAULT_MAX_TURN_RETRIES,
    sleep_fn: Any = time.sleep,
) -> tuple[dict[str, Any], float]:
    """Call Google AI Studio Interactions v1 strictly on Flex tier with exponential backoff + jitter."""
    if service_tier != "flex":
        raise ValueError(f"Refusing non-flex service_tier={service_tier!r}; Flex tier is mandatory.")

    payload: dict[str, Any] = {
        "model": model,
        "service_tier": service_tier,
        "system_instruction": system_instruction,
        "input": turn_input,
        "tools": tools,
        "generation_config": {
            "thinking_level": thinking_level,
            "max_output_tokens": int(max_output_tokens),
        },
        "store": True,
    }
    if previous_interaction_id:
        payload["previous_interaction_id"] = previous_interaction_id

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    t0 = time.time()
    last_err = ""
    total_attempts = max(1, int(max_retries) + 1)

    for attempt in range(total_attempts):
        try:
            resp = client.post(interactions_url, headers=headers, json=payload)
            elapsed = time.time() - t0
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = redact_secret(f"HTTP {resp.status_code}: {resp.text[:350]}", api_key)
                if attempt < total_attempts - 1:
                    delay = min(60.0, 2.0 * (2 ** attempt)) * random.uniform(0.75, 1.25)
                    sleep_fn(delay)
                continue
            if resp.status_code == 400:
                body_txt = redact_secret(resp.text[:600], api_key)
                if _is_context_overflow_error(400, body_txt):
                    raise ContextOverflowError(f"HTTP 400 context overflow: {body_txt}")
                raise RuntimeError(f"HTTP 400 Interactions API error: {body_txt}")
            if resp.status_code >= 400:
                body_txt = redact_secret(resp.text[:600], api_key)
                raise RuntimeError(f"HTTP {resp.status_code} Interactions API error: {body_txt}")

            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                err_msg = redact_secret(str(data["error"]), api_key)
                if _is_context_overflow_error(resp.status_code, err_msg):
                    raise ContextOverflowError(f"API context overflow: {err_msg}")
                if any(
                    k in err_msg.lower()
                    for k in ("rate", "429", "500", "502", "503", "504", "timeout", "busy", "overloaded", "unavailable", "resource_exhausted")
                ):
                    last_err = err_msg
                    if attempt < total_attempts - 1:
                        delay = min(60.0, 2.0 * (2 ** attempt)) * random.uniform(0.75, 1.25)
                        sleep_fn(delay)
                    continue
                raise RuntimeError(f"Interactions API error: {err_msg}")

            status = str(data.get("status") or "")
            if status == "failed":
                err_msg = redact_secret(str(data.get("error") or data)[:600], api_key)
                if _is_context_overflow_error(resp.status_code, err_msg):
                    raise ContextOverflowError(f"Interaction failed (context overflow): {err_msg}")
                if any(k in err_msg.lower() for k in ("overloaded", "unavailable", "timeout", "deadline", "internal", "resource_exhausted", "503", "500", "429")):
                    last_err = f"Interaction status=failed: {err_msg}"
                    if attempt < total_attempts - 1:
                        delay = min(60.0, 2.0 * (2 ** attempt)) * random.uniform(0.75, 1.25)
                        sleep_fn(delay)
                    continue
                raise RuntimeError(f"Interaction status=failed: {err_msg}")

            return data, elapsed
        except ContextOverflowError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, ValueError) as e:
            last_err = redact_secret(f"{type(e).__name__}: {e}", api_key)
            if attempt < total_attempts - 1:
                delay = min(60.0, 2.0 * (2 ** attempt)) * random.uniform(0.75, 1.25)
                sleep_fn(delay)

    raise TransportAPIError(f"Interactions v1 transport failed after {max_retries} retries: {last_err}")


def evaluate_gemini_attempt(
    *,
    policy: AgentPolicy,
    task_prompt: str,
    input_data_dir: Path,
    attempt_dir: Path,
    work_root: Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    service_tier: str = DEFAULT_SERVICE_TIER,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_steps: int = DEFAULT_MAX_STEPS,
    cmd_timeout_s: int = DEFAULT_CMD_TIMEOUT_S,
    max_attempt_seconds: float = DEFAULT_MAX_ATTEMPT_SECONDS,
    http_timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
    max_turn_retries: int = DEFAULT_MAX_TURN_RETRIES,
    memory_max: str = "4G",
    interactions_url: str = INTERACTIONS_URL,
    budget_fuse: BudgetFuse | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute one RQ2 attempt using Google AI Studio Interactions v1 inside the OCI Podman sandbox."""
    sandbox_mode = os.environ.get("GEO_RSI_SANDBOX_MODE", "podman")
    oci_image = os.environ.get("GEO_RSI_OCI_IMAGE", "localhost/geo-rsi-sandbox:v1")
    use_podman = sandbox_mode == "podman"

    attempt_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="gemini_work_", dir=str(work_root)))
    (work_dir / "data").mkdir(exist_ok=True)

    ro_tools_dir: Path | None = None
    if policy.workspace_tools:
        ro_tools_dir = Path(tempfile.mkdtemp(prefix="gemini_tools_", dir=str(work_root)))
        (work_dir / "tools").mkdir(exist_ok=True)
        for rel_name, content in policy.workspace_tools.items():
            fp = ro_tools_dir / rel_name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

    t_start = time.time()
    prompt_tok = 0
    uncached_in_tok = 0
    cached_tok = 0
    comp_tok = 0
    reason_tok = 0
    raw_out_tok = 0
    attempt_cost_usd = 0.0
    tool_uses = 0
    llm_turns = 0
    termination = "max_steps"
    final_reply = ""
    observed_tiers: set[str] = set()

    log_path = attempt_dir / "log.jsonl"
    snap_path = attempt_dir / "answer_snapshots.jsonl"
    if log_path.exists():
        log_path.unlink()
    if snap_path.exists():
        snap_path.unlink()
    last_ans_sha: str | None = None

    def _log(rec: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _maybe_snapshot_answer(step_num: int, tool_idx: int) -> None:
        nonlocal last_ans_sha
        ap = work_dir / "answer.json"
        if not ap.exists() or not ap.is_file():
            return
        try:
            raw_b = ap.read_bytes()
        except OSError:
            return
        sha = hashlib.sha256(raw_b).hexdigest()
        if sha == last_ans_sha:
            return
        last_ans_sha = sha
        with snap_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "step": step_num,
                        "tool_idx": tool_idx,
                        "sha256": sha,
                        "content": raw_b[:200000].decode("utf-8", errors="replace"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    tools = build_interactions_bash_tool()
    oci_sb = None
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=httpx.Timeout(http_timeout_s, connect=30.0))

    try:
        if use_podman:
            from sandbox_podman import OCITaskSandbox

            oci_sb = OCITaskSandbox(
                image=oci_image,
                work_dir=work_dir,
                input_data_dir=input_data_dir,
                ro_tools_dir=ro_tools_dir,
                memory_max=memory_max,
            )
            oci_sb.start()

        prev_interaction_id: str | None = None
        next_input: Any = task_prompt
        length_nudges = 0
        no_answer_nudges = 0

        for step in range(1, max_steps + 1):
            if max_attempt_seconds > 0 and (time.time() - t_start) >= max_attempt_seconds:
                termination = "wall_timeout"
                _log({"step": step, "event": "wall_timeout", "elapsed_s": round(time.time() - t_start, 1)})
                break

            try:
                resp, lm_s = call_interactions_v1(
                    client,
                    api_key,
                    model=model,
                    service_tier=service_tier,
                    system_instruction=policy.system_prompt,
                    turn_input=next_input,
                    tools=tools,
                    thinking_level=thinking_level,
                    max_output_tokens=max_output_tokens,
                    previous_interaction_id=prev_interaction_id,
                    interactions_url=interactions_url,
                    max_retries=max_turn_retries,
                )
            except ContextOverflowError as e:
                termination = "context_overflow"
                _log({"step": step, "event": "context_overflow", "error": redact_secret(str(e), api_key)})
                break
            except TransportAPIError as e:
                termination = "transport_error"
                _log({"step": step, "event": "transport_error", "error": redact_secret(str(e), api_key)})
                break
            except Exception as e:
                termination = "api_error"
                _log({"step": step, "event": "api_error", "error": redact_secret(str(e), api_key)})
                break

            llm_turns += 1
            prev_interaction_id = resp.get("id") or prev_interaction_id
            resp_status = str(resp.get("status") or "")
            resp_tier = str(resp.get("service_tier") or "")
            if resp_tier:
                observed_tiers.add(resp_tier)

            raw_usage = resp.get("usage") or {}
            parsed_u = parse_interaction_usage(raw_usage)
            prompt_tok += parsed_u["prompt_tokens"]
            uncached_in_tok += parsed_u["uncached_input_tokens"]
            cached_tok += parsed_u["cached_tokens"]
            raw_out_tok += parsed_u["raw_output_tokens"]
            reason_tok += parsed_u["reasoning_tokens"]
            comp_tok += parsed_u["completion_tokens"]

            turn_cost_usd = estimate_flex_cost_usd(
                parsed_u["uncached_input_tokens"],
                parsed_u["cached_tokens"],
                parsed_u["completion_tokens"],
            )
            attempt_cost_usd += turn_cost_usd
            if budget_fuse is not None:
                budget_fuse.add_cost(turn_cost_usd)

            function_calls, content, thought_cnt = extract_interaction_steps(resp)

            _log(
                {
                    "step": step,
                    "event": "llm_turn",
                    "interaction_id": resp.get("id"),
                    "status": resp_status,
                    "service_tier": resp_tier,
                    "lm_seconds": round(lm_s, 2),
                    "usage": raw_usage,
                    "parsed_usage": parsed_u,
                    "turn_cost_usd": round(turn_cost_usd, 6),
                    "n_tool_calls": len(function_calls),
                    "thought_steps": thought_cnt,
                    "content": content[:2000],
                }
            )

            if function_calls:
                func_results: list[dict[str, Any]] = []
                for idx, fc in enumerate(function_calls):
                    fn_name = str(fc.get("name") or "")
                    call_id = str(fc.get("id") or f"call_{step}_{idx}")
                    raw_args = fc.get("arguments")
                    if raw_args is None:
                        raw_args = fc.get("args") or {}
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                        except ValueError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}

                    if fn_name != "bash" or "command" not in args:
                        raw_out = f"Error: invalid tool call `{fn_name}` or missing `command`."
                        rc, exec_s = 2, 0.0
                        cmd = str(raw_args)
                        obs_file_rel = None
                    else:
                        cmd = str(args["command"])
                        req_to = args.get("timeout_s")
                        eff_to = cmd_timeout_s
                        if isinstance(req_to, (int, float)) and not isinstance(req_to, bool):
                            eff_to = max(1, min(int(req_to), cmd_timeout_s))
                        tool_uses += 1
                        if oci_sb is not None:
                            rc, raw_out, exec_s = oci_sb.exec_bash(cmd, timeout_s=eff_to)
                        else:
                            rc, raw_out, exec_s = run_sandboxed_bash(
                                cmd,
                                work_dir,
                                input_data_dir,
                                ro_tools_dir=ro_tools_dir,
                                timeout_s=eff_to,
                                memory_max=memory_max,
                            )
                        obs_file_rel = None
                        if len(raw_out) > 6000:
                            obs_dir = work_dir / ".obs"
                            obs_dir.mkdir(exist_ok=True)
                            obs_name = f"step_{step:02d}_{idx}.txt"
                            (obs_dir / obs_name).write_text(raw_out, encoding="utf-8")
                            obs_file_rel = f"/work/.obs/{obs_name}" if use_podman else f".obs/{obs_name}"

                    obs = policy.format_observation(
                        raw_out,
                        step=step,
                        max_steps=max_steps,
                        exit_code=rc,
                        cmd_seconds=exec_s,
                        total_seconds=time.time() - t_start,
                        context_tokens=parsed_u["prompt_tokens"] + parsed_u["completion_tokens"],
                        cost_rmb=0.0,
                        full_output_path=obs_file_rel,
                    )
                    _log(
                        {
                            "step": step,
                            "tool_idx": idx,
                            "event": "tool_exec",
                            "command": cmd,
                            "exit_code": rc,
                            "exec_seconds": round(exec_s, 2),
                            "output": obs,
                        }
                    )
                    _maybe_snapshot_answer(step, idx)
                    func_results.append(
                        {
                            "type": "function_result",
                            "name": fn_name or "bash",
                            "call_id": call_id,
                            "result": [{"type": "text", "text": obs}],
                        }
                    )

                next_input = func_results
                continue

            if resp_status == "incomplete" and length_nudges < 2 and step < max_steps:
                length_nudges += 1
                next_input = policy.length_recovery_nudge(step, max_steps)
                _log({"step": step, "event": "length_recovery"})
                continue

            has_ans = (work_dir / "answer.json").exists()
            if not has_ans and no_answer_nudges < 1 and step < max_steps:
                no_answer_nudges += 1
                next_input = policy.missing_answer_nudge(step, max_steps)
                _log({"step": step, "event": "missing_answer_nudge"})
                continue

            final_reply = content
            termination = "final" if has_ans else "no_answer"
            _log({"step": step, "event": "final", "has_answer": has_ans})
            break

        if (work_dir / "answer.json").exists():
            shutil.copy2(work_dir / "answer.json", attempt_dir / "answer.json")
        for pyf in sorted(work_dir.rglob("*.py")):
            if not pyf.is_file():
                continue
            rel = pyf.relative_to(work_dir)
            if rel.parts[0] in ("data", "tools"):
                continue
            dst_name = "__".join(rel.parts)
            shutil.copy2(pyf, attempt_dir / dst_name)
        (attempt_dir / "final_reply.txt").write_text(final_reply, encoding="utf-8")

        elapsed = round(time.time() - t_start, 1)
        summary = {
            "model": model,
            "service_tier": service_tier,
            "observed_service_tiers": sorted(observed_tiers),
            "thinking_level": thinking_level,
            "max_output_tokens": max_output_tokens,
            "policy": policy.name,
            "sandbox": f"oci_podman_{memory_max}_reaper" if use_podman else f"fallback_{sandbox_mode}_{memory_max}",
            "termination": termination,
            "llm_turns": llm_turns,
            "tool_uses": tool_uses,
            "seconds": elapsed,
            "cmd_timeout_s": cmd_timeout_s,
            "max_attempt_seconds": max_attempt_seconds,
            "http_timeout_s": http_timeout_s,
            "prompt_tokens": prompt_tok,
            "uncached_input_tokens": uncached_in_tok,
            "cached_tokens": cached_tok,
            "completion_tokens": comp_tok,
            "raw_output_tokens": raw_out_tok,
            "reasoning_tokens": reason_tok,
            "est_cost_usd": round(attempt_cost_usd, 6),
            "est_cost_rmb": 0.0,
            "has_answer": (attempt_dir / "answer.json").exists(),
            "leaked": False,
        }
        (attempt_dir / "result.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        if own_client:
            client.close()
        if oci_sb is not None:
            oci_sb.stop()
        shutil.rmtree(work_dir, ignore_errors=True)
        if ro_tools_dir is not None:
            shutil.rmtree(ro_tools_dir, ignore_errors=True)


def select_bare36_subset(
    anchor_by_family: dict[str, list[str]],
    manifest: dict[str, Any],
    *,
    families: tuple[str, ...] = CEILING_FAMILIES,
    seed: int = DEFAULT_SCHEDULE_SEED,
) -> dict[str, Any]:
    """Deterministically select 12 cases/family (36 total) from anchor_subset_40.json.

    Guarantees:
    - Exact 3/3/3/3 city balance across (vienna, berlin, helsinki, melbourne) in each family.
    - Exact stratum quotas: R (h1=3, h2=4, h3=5), N (h1=5, h2=7), S (h1=3, h2=4, h3=5).
    - Always includes the 1st anchor case per family (the 3 cached pilot12 cases:
      rq2_r_017_vie_h1, rq2_n_037_vie_h1, rq2_s_017_vie_h1).
    """
    from collections import Counter

    meta_by_cid = {str(inst["case"]): inst for inst in manifest.get("instances", [])}
    by_family: dict[str, list[str]] = {}
    city_counts_by_family: dict[str, dict[str, int]] = {}
    stratum_counts_by_family: dict[str, dict[str, int]] = {}

    for fam in families:
        rng = random.Random(seed)
        c_ptr = 0
        quotas = BARE36_QUOTAS[fam]
        anchor_cids = list(anchor_by_family[fam])
        pinned_cid = anchor_cids[0]

        buckets: dict[tuple[int, str], list[str]] = {}
        for cid in anchor_cids:
            inst = meta_by_cid[cid]
            h = int(inst["difficulty_h"])
            city = str(inst["city"]).lower()
            buckets.setdefault((h, city), []).append(cid)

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
                if need == 0:
                    continue
                bucket = sorted(buckets.get((h, city), []))
                if len(bucket) < need:
                    raise ValueError(
                        f"Insufficient anchor cases for bare36 family={fam} h={h} city={city}: "
                        f"need {need}, have {len(bucket)}"
                    )
                if pinned_cid in bucket:
                    rest = [c for c in bucket if c != pinned_cid]
                    rng.shuffle(rest)
                    picked.extend([pinned_cid] + rest[: need - 1])
                else:
                    rng.shuffle(bucket)
                    picked.extend(bucket[:need])

        if len(picked) != 12 or len(set(picked)) != 12:
            raise ValueError(f"bare36 family={fam} expected 12 unique cases, got {len(picked)}")
        if pinned_cid not in picked:
            raise ValueError(f"bare36 family={fam} missing pinned pilot12 case {pinned_cid}")

        city_cnt = Counter(str(meta_by_cid[c]["city"]).lower() for c in picked)
        if any(city_cnt.get(c, 0) != 3 for c in CITIES_ORDER):
            raise ValueError(f"bare36 family={fam} failed 3/3/3/3 city balance: {dict(city_cnt)}")

        strat_cnt = Counter(int(meta_by_cid[c]["difficulty_h"]) for c in picked)
        if any(strat_cnt.get(h, 0) != q for h, q in quotas.items()):
            raise ValueError(f"bare36 family={fam} failed stratum quota {quotas}: {dict(strat_cnt)}")

        by_family[fam] = picked
        city_counts_by_family[fam] = {c: city_cnt[c] for c in CITIES_ORDER}
        stratum_counts_by_family[fam] = {f"h{h}": strat_cnt[h] for h in sorted(quotas)}

    canonical = json.dumps(by_family, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "seed": seed,
        "total_cases": sum(len(v) for v in by_family.values()),
        "subset_sha256": hashlib.sha256(canonical).hexdigest(),
        "by_family": by_family,
        "city_counts_by_family": city_counts_by_family,
        "stratum_counts_by_family": stratum_counts_by_family,
    }


def build_ceiling_schedule(
    anchor_by_family: dict[str, list[str]],
    *,
    families: tuple[str, ...] = CEILING_FAMILIES,
    arms: tuple[str, ...] = CEILING_ARMS,
    mode: str = "full480",
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    manifest: dict[str, Any] | None = None,
) -> list[tuple[str, str, str]]:
    """Build block-randomized interleaved `(family, arm, case_id)` schedule.

    - `pilot12`: 1st anchor case per family × 4 arms = 12 runs.
    - `bare36`: deterministic 12 cases/family (3/3/3/3 city, R 3/4/5, N 5/7, S 3/4/5) × `a1_bare` only = 36 runs.
    - `full480`: all 40 anchor cases per family × 4 arms × 3 families = 480 runs.
    """
    eff_arms = ("a1_bare",) if mode == "bare36" else arms
    blocks: list[tuple[str, str]] = []

    if mode == "bare36":
        if manifest is None:
            manifest = json.loads((DEFAULT_INSTANCES_DIR / "manifest.json").read_text(encoding="utf-8"))
        sel = select_bare36_subset(anchor_by_family, manifest, families=families, seed=schedule_seed)
        for fam in families:
            for cid in sel["by_family"][fam]:
                blocks.append((fam, cid))
    else:
        for fam in families:
            cases = list(anchor_by_family[fam])
            if mode == "pilot12":
                cases = cases[:1]
            elif mode != "full480":
                raise ValueError(f"Unknown mode {mode!r}; expected 'pilot12', 'bare36', or 'full480'")
            for cid in cases:
                blocks.append((fam, cid))

    rng = random.Random(schedule_seed)
    rng.shuffle(blocks)
    jobs: list[tuple[str, str, str]] = []
    for fam, cid in blocks:
        arm_order = list(eff_arms)
        rng.shuffle(arm_order)
        for arm in arm_order:
            jobs.append((fam, arm, cid))
    return jobs


def compute_existing_spend_usd(
    out_root: Path,
    families: tuple[str, ...] = CEILING_FAMILIES,
    *,
    jobs: list[tuple[str, str, str]] | None = None,
) -> float:
    """Sum `est_cost_usd` across already-completed non-backup `result.json` files (optionally restricted to `jobs`)."""
    total = 0.0
    if jobs is not None:
        for fam, arm, cid in jobs:
            rf = out_root / fam / arm / cid / "result.json"
            if not rf.exists():
                continue
            try:
                d = json.loads(rf.read_text(encoding="utf-8"))
                total += float(d.get("est_cost_usd") or 0.0)
            except (OSError, ValueError):
                continue
        return total

    for fam in families:
        fdir = out_root / fam
        if not fdir.exists():
            continue
        for rf in fdir.rglob("result.json"):
            if ".transport_retry_" in rf.parent.name:
                continue
            try:
                d = json.loads(rf.read_text(encoding="utf-8"))
                total += float(d.get("est_cost_usd") or 0.0)
            except (OSError, ValueError):
                continue
    return total


def build_bare36_summary(
    *,
    bare36_sel: dict[str, Any],
    out_root: Path,
    instances_dir: Path,
    confirmatory_results_root: Path = DEFAULT_CONFIRMATORY_RESULTS_ROOT,
    families: tuple[str, ...] = CEILING_FAMILIES,
    model: str = DEFAULT_MODEL,
    service_tier: str = DEFAULT_SERVICE_TIER,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    max_usd: float = 15.0,
    initial_usd: float = 0.0,
    budget_fuse_tripped: bool = False,
    jobs_cached: int = 0,
    jobs_skipped_budget: int = 0,
    wall_seconds: float = 0.0,
) -> dict[str, Any]:
    """Build compact bare36_summary.json with per-(family, h) Gemini vs matched qwen4/gemma4 a1_bare stats."""
    from collections import Counter

    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    meta_by_cid = {str(inst["case"]): inst for inst in manifest.get("instances", [])}

    # Load matched confirmatory qwen4 & gemma4 a1_bare records read-only
    matched_open: dict[str, dict[str, dict[str, Any]]] = {"qwen4": {}, "gemma4": {}}
    for open_prof in ("qwen4", "gemma4"):
        for fam in families:
            rec_path = confirmatory_results_root / open_prof / fam / "rq2_anchors_records.json"
            if rec_path.is_file():
                all_recs = json.loads(rec_path.read_text(encoding="utf-8"))
                matched_open[open_prof][fam] = all_recs.get("a1_bare", {})
            else:
                matched_open[open_prof][fam] = {}

    per_case: list[dict[str, Any]] = []
    by_family_h: dict[str, dict[str, Any]] = {}
    by_family: dict[str, dict[str, Any]] = {}
    gem_fail_states = Counter()
    gem_fail_labels = Counter()
    qwen_fail_states = Counter()
    gemma_fail_states = Counter()
    terminations = Counter()

    tot_n = 0
    tot_gem_pass = 0
    tot_qwen_pass = 0
    tot_gemma_pass = 0
    tot_usd = 0.0
    tot_prompt = 0
    tot_cached = 0
    tot_comp = 0
    tot_reason = 0
    tot_raw_out = 0
    tot_turns = 0

    for fam in families:
        # Load freshly computed rq2_records.json from out_root/fam
        rec_path = out_root / fam / "rq2_records.json"
        gem_recs = json.loads(rec_path.read_text(encoding="utf-8")).get("a1_bare", {}) if rec_path.is_file() else {}
        selected_cids = bare36_sel["by_family"][fam]

        fam_buckets: dict[str, list[dict[str, Any]]] = {}
        fam_rows: list[dict[str, Any]] = []

        for cid in selected_cids:
            meta = meta_by_cid[cid]
            h_str = f"h{int(meta['difficulty_h'])}"
            city = str(meta["city"]).lower()
            gr = gem_recs.get(cid)
            qr = matched_open["qwen4"][fam].get(cid, {})
            mr = matched_open["gemma4"][fam].get(cid, {})

            if gr is None:
                continue

            g_pass = bool(gr.get("pass"))
            q_pass = bool(qr.get("pass")) if qr else None
            m_pass = bool(mr.get("pass")) if mr else None
            g_state = str(gr.get("diagnosis_state") or "unknown")
            g_label = str(gr.get("label") or "unknown")
            usd = float(gr.get("est_cost_usd") or 0.0)
            term = str(gr.get("termination") or "unknown")

            terminations[term] += 1
            tot_n += 1
            tot_gem_pass += int(g_pass)
            tot_qwen_pass += int(bool(q_pass))
            tot_gemma_pass += int(bool(m_pass))
            tot_usd += usd
            tot_prompt += int(gr.get("prompt_tokens") or 0)
            tot_cached += int(gr.get("cached_tokens") or 0)
            tot_comp += int(gr.get("completion_tokens") or 0)
            tot_reason += int(gr.get("reasoning_tokens") or 0)
            tot_raw_out += int(gr.get("raw_output_tokens") or 0)
            tot_turns += int(gr.get("llm_turns") or 0)

            if not g_pass:
                gem_fail_states[g_state] += 1
                gem_fail_labels[g_label] += 1
            if q_pass is False:
                qwen_fail_states[str(qr.get("diagnosis_state") or "unknown")] += 1
            if m_pass is False:
                gemma_fail_states[str(mr.get("diagnosis_state") or "unknown")] += 1

            row = {
                "family": fam,
                "case": cid,
                "city": city,
                "stratum": h_str,
                "gemini4_neon": {
                    "pass": g_pass,
                    "diagnosis_state": g_state,
                    "label": g_label,
                    "termination": term,
                    "llm_turns": int(gr.get("llm_turns") or 0),
                    "seconds": float(gr.get("seconds") or 0.0),
                    "prompt_tokens": int(gr.get("prompt_tokens") or 0),
                    "cached_tokens": int(gr.get("cached_tokens") or 0),
                    "completion_tokens": int(gr.get("completion_tokens") or 0),
                    "raw_output_tokens": int(gr.get("raw_output_tokens") or 0),
                    "reasoning_tokens": int(gr.get("reasoning_tokens") or 0),
                    "est_cost_usd": round(usd, 6),
                },
                "qwen4_matched_a1_bare": {
                    "pass": q_pass,
                    "diagnosis_state": qr.get("diagnosis_state"),
                    "label": qr.get("label"),
                    "completion_tokens": qr.get("completion_tokens"),
                },
                "gemma4_matched_a1_bare": {
                    "pass": m_pass,
                    "diagnosis_state": mr.get("diagnosis_state"),
                    "label": mr.get("label"),
                    "completion_tokens": mr.get("completion_tokens"),
                },
            }
            per_case.append(row)
            fam_rows.append(row)
            fam_buckets.setdefault(h_str, []).append(row)

        def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(rows)
            gp = sum(1 for r in rows if r["gemini4_neon"]["pass"])
            qp = sum(1 for r in rows if r["qwen4_matched_a1_bare"]["pass"])
            mp = sum(1 for r in rows if r["gemma4_matched_a1_bare"]["pass"])
            fs = Counter(r["gemini4_neon"]["diagnosis_state"] for r in rows if not r["gemini4_neon"]["pass"])
            fl = Counter(r["gemini4_neon"]["label"] for r in rows if not r["gemini4_neon"]["pass"])
            usd_s = sum(r["gemini4_neon"]["est_cost_usd"] for r in rows)
            return {
                "n": n,
                "gemini4_neon_passed": gp,
                "gemini4_neon_pass_rate": round(gp / max(n, 1), 4),
                "qwen4_passed": qp,
                "qwen4_pass_rate": round(qp / max(n, 1), 4),
                "gemma4_passed": mp,
                "gemma4_pass_rate": round(mp / max(n, 1), 4),
                "gemini4_neon_fail_states": dict(fs),
                "gemini4_neon_fail_labels": dict(fl),
                "total_usd": round(usd_s, 6),
                "avg_usd": round(usd_s / max(n, 1), 6),
                "avg_turns": round(sum(r["gemini4_neon"]["llm_turns"] for r in rows) / max(n, 1), 2),
            }

        by_family[fam] = _agg(fam_rows)
        by_family_h[fam] = {h_k: _agg(fam_buckets[h_k]) for h_k in sorted(fam_buckets)}

    new_usd = max(0.0, tot_usd - initial_usd)
    n_new = max(0, tot_n - jobs_cached)
    return {
        "mode": "bare36",
        "arm": "a1_bare",
        "model": model,
        "service_tier": service_tier,
        "thinking_level": thinking_level,
        "selection": bare36_sel,
        "completed_total": tot_n,
        "jobs_cached": jobs_cached,
        "jobs_new": n_new,
        "jobs_skipped_budget": jobs_skipped_budget,
        "budget_fuse_tripped": budget_fuse_tripped,
        "max_usd": max_usd,
        "initial_cached_usd": round(initial_usd, 6),
        "new_runs_usd": round(new_usd, 6),
        "total_usd": round(tot_usd, 6),
        "avg_usd_per_rollout": round(tot_usd / max(tot_n, 1), 6),
        "avg_turns": round(tot_turns / max(tot_n, 1), 2),
        "wall_seconds": round(wall_seconds, 1),
        "terminations": dict(terminations),
        "tokens": {
            "prompt_tokens": tot_prompt,
            "cached_tokens": tot_cached,
            "completion_tokens": tot_comp,
            "raw_output_tokens": tot_raw_out,
            "reasoning_tokens": tot_reason,
            "cache_hit_rate": round(tot_cached / max(tot_prompt, 1), 4),
        },
        "overall": {
            "n": tot_n,
            "gemini4_neon_passed": tot_gem_pass,
            "gemini4_neon_pass_rate": round(tot_gem_pass / max(tot_n, 1), 4),
            "qwen4_passed": tot_qwen_pass,
            "qwen4_pass_rate": round(tot_qwen_pass / max(tot_n, 1), 4),
            "gemma4_passed": tot_gemma_pass,
            "gemma4_pass_rate": round(tot_gemma_pass / max(tot_n, 1), 4),
            "gemini4_neon_fail_states": dict(gem_fail_states),
            "gemini4_neon_fail_labels": dict(gem_fail_labels),
            "qwen4_fail_states": dict(qwen_fail_states),
            "gemma4_fail_states": dict(gemma_fail_states),
        },
        "by_family": by_family,
        "by_family_h": by_family_h,
        "per_case": per_case,
    }


def run_gemini_ceiling(
    *,
    mode: str,
    instances_dir: Path = DEFAULT_INSTANCES_DIR,
    anchor_subset_path: Path = DEFAULT_ANCHOR_SUBSET,
    out_root: Path = DEFAULT_OUT_ROOT,
    key_path: Path = DEFAULT_KEY_PATH,
    families: tuple[str, ...] = CEILING_FAMILIES,
    arms: tuple[str, ...] = CEILING_ARMS,
    workers: int = 4,
    max_usd: float = 5.0,
    model: str = DEFAULT_MODEL,
    service_tier: str = DEFAULT_SERVICE_TIER,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_steps: int = DEFAULT_MAX_STEPS,
    cmd_timeout_s: int = DEFAULT_CMD_TIMEOUT_S,
    max_attempt_seconds: float = DEFAULT_MAX_ATTEMPT_SECONDS,
    http_timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
    max_turn_retries: int = DEFAULT_MAX_TURN_RETRIES,
    attempt_retries: int = DEFAULT_ATTEMPT_RETRIES,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    memory_max: str = "4G",
    interactions_url: str = INTERACTIONS_URL,
) -> dict[str, Any]:
    """Run Stage 7 Gemini 4 Neon Flex ceiling control across anchor cases."""
    api_key = load_aistudio_api_key(key_path)
    anchor_data = json.loads(anchor_subset_path.read_text(encoding="utf-8"))
    anchor_by_family: dict[str, list[str]] = anchor_data["by_family"]
    anchor_sha = anchor_data.get("anchor_subset_sha256")
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))

    eff_arms: tuple[str, ...] = ("a1_bare",) if mode == "bare36" else arms
    bare36_sel: dict[str, Any] | None = None
    if mode == "bare36":
        bare36_sel = select_bare36_subset(anchor_by_family, manifest, families=families, seed=schedule_seed)

    jobs = build_ceiling_schedule(
        anchor_by_family,
        families=families,
        arms=eff_arms,
        mode=mode,
        schedule_seed=schedule_seed,
        manifest=manifest,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    initial_usd = compute_existing_spend_usd(out_root, families=families, jobs=jobs)
    budget_fuse = BudgetFuse(max_usd=max_usd, initial_usd=initial_usd)

    policies: dict[tuple[str, str], AgentPolicy] = {
        (fam, arm): make_rq2_policy(arm, family=fam)
        for fam in families
        for arm in eff_arms
    }

    # Write sanitized per-family config.json (ZERO secret fields)
    for fam in families:
        fdir = out_root / fam
        fdir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "stage": "stage7_gemini_ceiling",
            "mode": mode,
            "family": fam,
            "model": model,
            "service_tier": service_tier,
            "thinking_level": thinking_level,
            "max_output_tokens": max_output_tokens,
            "arms": list(eff_arms),
            "anchor_subset_sha256": anchor_sha,
            "schedule_seed": schedule_seed,
            "max_steps": max_steps,
            "cmd_timeout_s": cmd_timeout_s,
            "max_attempt_seconds": max_attempt_seconds,
            "http_timeout_s": http_timeout_s,
            "max_turn_retries": max_turn_retries,
            "attempt_retries": attempt_retries,
            "max_usd": max_usd,
            "flex_pricing_usd_per_m": {
                "input": FLEX_INPUT_USD_PER_M,
                "cached_input": FLEX_CACHED_USD_PER_M,
                "output_and_thought": FLEX_OUTPUT_USD_PER_M,
            },
            "interactions_url": interactions_url,
            "sandbox_mode": os.environ.get("GEO_RSI_SANDBOX_MODE", "podman"),
            "oci_image": os.environ.get("GEO_RSI_OCI_IMAGE", "localhost/geo-rsi-sandbox:v1"),
            "memory_max": memory_max,
        }
        (fdir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[gemini-ceiling] mode={mode} model={model} tier={service_tier} thinking={thinking_level} "
        f"jobs={len(jobs)} workers={workers} max_usd=${max_usd:.2f} initial_usd=${initial_usd:.4f}",
        flush=True,
    )

    t0_wall = time.time()
    completed = 0
    cached_cnt = 0
    skipped_budget = 0
    done_lock = threading.Lock()

    def _run_one(job: tuple[str, str, str]) -> dict[str, Any]:
        fam, arm, cid = job
        adir = out_root / fam / arm / cid
        rf = adir / "result.json"
        if rf.exists():
            try:
                prev = json.loads(rf.read_text(encoding="utf-8"))
                if prev.get("termination") != "transport_error":
                    return {"family": fam, "arm": arm, "case": cid, "cached": True, "summary": prev}
            except (OSError, ValueError):
                pass

        if not budget_fuse.can_launch():
            return {"family": fam, "arm": arm, "case": cid, "skipped_budget": True}

        cdir = instances_dir / cid
        task_prompt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
        input_data_dir = cdir / "input/data"
        pol = policies[(fam, arm)]

        last_summary: dict[str, Any] | None = None
        for r_idx in range(attempt_retries + 1):
            if r_idx > 0:
                if not budget_fuse.can_launch():
                    return {"family": fam, "arm": arm, "case": cid, "skipped_budget": True}
                bak = adir.parent / f"{cid}.transport_retry_{r_idx - 1}"
                if bak.exists():
                    shutil.rmtree(bak, ignore_errors=True)
                if adir.exists():
                    shutil.move(str(adir), str(bak))
                time.sleep(min(30.0, 5.0 * r_idx))

            last_summary = evaluate_gemini_attempt(
                policy=pol,
                task_prompt=task_prompt,
                input_data_dir=input_data_dir,
                attempt_dir=adir,
                work_root=WORK_ROOT,
                api_key=api_key,
                model=model,
                service_tier=service_tier,
                thinking_level=thinking_level,
                max_output_tokens=max_output_tokens,
                max_steps=max_steps,
                cmd_timeout_s=cmd_timeout_s,
                max_attempt_seconds=max_attempt_seconds,
                http_timeout_s=http_timeout_s,
                max_turn_retries=max_turn_retries,
                memory_max=memory_max,
                interactions_url=interactions_url,
                budget_fuse=budget_fuse,
            )
            last_summary["attempt_retries_used"] = r_idx
            (adir / "result.json").write_text(
                json.dumps(last_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            if last_summary.get("termination") != "transport_error":
                break

        return {"family": fam, "arm": arm, "case": cid, "cached": False, "summary": last_summary}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            with done_lock:
                completed += 1
                if res.get("skipped_budget"):
                    skipped_budget += 1
                    print(
                        f"  [{completed:3d}/{len(jobs)}] {res['family']}/{res['arm']:18s} {res['case']}: "
                        f"SKIPPED_BUDGET (spent=${budget_fuse.spent_usd:.4f} >= ${max_usd:.2f})",
                        flush=True,
                    )
                    continue
                if res.get("cached"):
                    cached_cnt += 1
                s = res["summary"]
                wall = int(time.time() - t0_wall)
                tag = "CACHED" if res.get("cached") else f"{s.get('seconds', 0.0):5.1f}s"
                print(
                    f"  [{completed:3d}/{len(jobs)}] {res['family']}/{res['arm']:18s} {res['case']}: "
                    f"term={s.get('termination', '?'):16s} turns={s.get('llm_turns', 0):2d} {tag} "
                    f"usd=${s.get('est_cost_usd', 0.0):.4f} cum=${budget_fuse.spent_usd:.4f} "
                    f"ans={s.get('has_answer')} (wall={wall}s)",
                    flush=True,
                )

    # Run per-family rq2_runner.analyze_rq2 for seamless scoring & trajectory annotation
    family_analyses: dict[str, Any] = {}
    for fam in families:
        fdir = out_root / fam
        rep = analyze_rq2(
            instances_dir,
            fdir,
            list(eff_arms),
            family=fam,
            primary_contrast=None,
        )
        family_analyses[fam] = {
            "n_paired_complete": rep["n_paired_complete"],
            "per_arm": rep["overall"]["per_arm"],
        }

    if mode == "bare36" and bare36_sel is not None:
        bare_doc = build_bare36_summary(
            bare36_sel=bare36_sel,
            out_root=out_root,
            instances_dir=instances_dir,
            families=families,
            model=model,
            service_tier=service_tier,
            thinking_level=thinking_level,
            max_usd=max_usd,
            initial_usd=initial_usd,
            budget_fuse_tripped=budget_fuse.tripped,
            jobs_cached=cached_cnt,
            jobs_skipped_budget=skipped_budget,
            wall_seconds=time.time() - t0_wall,
        )
        (out_root / "bare36_summary.json").write_text(
            json.dumps(bare_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        ov = bare_doc["overall"]
        print(
            f"[gemini-ceiling] DONE mode=bare36 completed={bare_doc['completed_total']}/36 "
            f"gemini={ov['gemini4_neon_passed']}/{ov['n']} ({100*ov['gemini4_neon_pass_rate']:.1f}%) "
            f"vs qwen4={ov['qwen4_passed']}/{ov['n']} ({100*ov['qwen4_pass_rate']:.1f}%) "
            f"gemma4={ov['gemma4_passed']}/{ov['n']} ({100*ov['gemma4_pass_rate']:.1f}%) "
            f"total_usd=${bare_doc['total_usd']:.4f} new_usd=${bare_doc['new_runs_usd']:.4f} "
            f"terms={bare_doc['terminations']}",
            flush=True,
        )
        return bare_doc

    # Aggregate USD & token stats across scheduled jobs
    n_done = 0
    total_usd = 0.0
    total_prompt = 0
    total_cached = 0
    total_comp = 0
    total_reason = 0
    total_raw_out = 0
    terms: dict[str, int] = {}
    for fam, arm, cid in jobs:
        rf = out_root / fam / arm / cid / "result.json"
        if not rf.exists():
            continue
        d = json.loads(rf.read_text(encoding="utf-8"))
        n_done += 1
        total_usd += float(d.get("est_cost_usd") or 0.0)
        total_prompt += int(d.get("prompt_tokens") or 0)
        total_cached += int(d.get("cached_tokens") or 0)
        total_comp += int(d.get("completion_tokens") or 0)
        total_reason += int(d.get("reasoning_tokens") or 0)
        total_raw_out += int(d.get("raw_output_tokens") or 0)
        t = str(d.get("termination") or "unknown")
        terms[t] = terms.get(t, 0) + 1

    avg_usd = (total_usd / n_done) if n_done else 0.0
    summary_doc = {
        "mode": mode,
        "model": model,
        "service_tier": service_tier,
        "thinking_level": thinking_level,
        "jobs_scheduled": len(jobs),
        "jobs_cached": cached_cnt,
        "jobs_skipped_budget": skipped_budget,
        "budget_fuse_tripped": budget_fuse.tripped,
        "max_usd": max_usd,
        "completed_total": n_done,
        "terminations": terms,
        "tokens": {
            "prompt_tokens": total_prompt,
            "cached_tokens": total_cached,
            "completion_tokens": total_comp,
            "raw_output_tokens": total_raw_out,
            "reasoning_tokens": total_reason,
        },
        "total_usd": round(total_usd, 6),
        "avg_usd_per_rollout": round(avg_usd, 6),
        "projected_480_usd": round(avg_usd * 480, 2),
        "wall_seconds": round(time.time() - t0_wall, 1),
        "family_analyses": family_analyses,
    }
    (out_root / f"ceiling_summary_{mode}.json").write_text(
        json.dumps(summary_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[gemini-ceiling] DONE mode={mode} completed={n_done}/{len(jobs)} "
        f"total_usd=${total_usd:.4f} avg=${avg_usd:.4f}/run proj480=${avg_usd * 480:.2f} "
        f"terms={terms}",
        flush=True,
    )
    return summary_doc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7 Gemini 4 Neon (Flex) RQ2 Ceiling Control Runner")
    p.add_argument("--mode", choices=["pilot12", "bare36", "full480"], default="pilot12")
    p.add_argument("--families", nargs="+", choices=list(CEILING_FAMILIES), default=list(CEILING_FAMILIES))
    p.add_argument("--workers", type=int, default=None, help="Worker threads (default: 4 pilot12, 6 bare36, 8 full480)")
    p.add_argument("--max-usd", type=float, default=None, help="Hard USD budget fuse (default: 5.0 pilot12, 15.0 bare36, 38.0 full480)")
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--instances-dir", type=Path, default=DEFAULT_INSTANCES_DIR)
    p.add_argument("--anchor-subset", type=Path, default=DEFAULT_ANCHOR_SUBSET)
    p.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--thinking-level", default=DEFAULT_THINKING_LEVEL)
    p.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    p.add_argument("--cmd-timeout-s", type=int, default=DEFAULT_CMD_TIMEOUT_S)
    p.add_argument("--max-attempt-seconds", type=float, default=DEFAULT_MAX_ATTEMPT_SECONDS)
    p.add_argument("--http-timeout-s", type=float, default=DEFAULT_HTTP_TIMEOUT_S)
    p.add_argument("--schedule-seed", type=int, default=DEFAULT_SCHEDULE_SEED)
    p.add_argument("--memory-max", default="4G")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    default_workers = {"pilot12": 4, "bare36": 6, "full480": 8}[args.mode]
    default_max_usd = {"pilot12": 5.0, "bare36": 15.0, "full480": 38.0}[args.mode]
    workers = args.workers if args.workers is not None else default_workers
    max_usd = args.max_usd if args.max_usd is not None else default_max_usd
    run_gemini_ceiling(
        mode=args.mode,
        instances_dir=args.instances_dir,
        anchor_subset_path=args.anchor_subset,
        out_root=args.out_root,
        key_path=args.key_path,
        families=tuple(args.families),
        workers=workers,
        max_usd=max_usd,
        model=args.model,
        thinking_level=args.thinking_level,
        max_output_tokens=args.max_output_tokens,
        max_steps=args.max_steps,
        cmd_timeout_s=args.cmd_timeout_s,
        max_attempt_seconds=args.max_attempt_seconds,
        http_timeout_s=args.http_timeout_s,
        schedule_seed=args.schedule_seed,
        memory_max=args.memory_max,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
