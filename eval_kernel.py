"""IMMUTABLE Evaluation Kernel for geo-rsi-infra.

Separation of concerns (RSI safety):
- This module is FROZEN during any automated Harness RSI / Meta-Agent loop.
- Enforces OS-level isolation per command:
    * `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0` (when available)
      to prevent runaway agent scripts from triggering host OOM kills.
    * `bwrap` (bubblewrap) with `--unshare-pid`, `--unshare-net`, `--clearenv`,
      `--die-with-parent`, and kernel-enforced `--ro-bind` for input `data/`
      (zero copy overhead, impossible to corrupt source files or read host `hidden/`).
- Calls the LLM API from the host process via `httpx.Client` (API key never enters
  the sandbox or process argv / `ps aux`).
- Records deduplicated per-turn logs (`llm_turn` once per step + `tool_exec` per command).
- Enforces hard step/time budgets and archives `answer.json` and agent-written `*.py`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from policy import AgentPolicy

PYTHON_BIN = os.environ.get("GEO_RSI_PYTHON_BIN") or str(Path(sys.executable).parent)
API_BASE_URL = os.environ.get(
    "GEO_RSI_API_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
)
# Provider payload style: "auto" | "dashscope" | "vllm" | "openai"
API_STYLE = os.environ.get("GEO_RSI_API_STYLE", "auto")
# Sandbox backend: "auto" (bwrap if available & functional, else isolated subprocess) | "bwrap" | "podman" | "subprocess"
SANDBOX_MODE = os.environ.get("GEO_RSI_SANDBOX_MODE", "auto")
OCI_IMAGE = os.environ.get("GEO_RSI_OCI_IMAGE", "geo-rsi-sandbox:v1")

# Default Bailian pricing for qwen4-35b-a3b (RMB per 1M tokens)
PRICE_INPUT_PER_M = float(os.environ.get("GEO_RSI_PRICE_IN", "0.40"))
PRICE_CACHED_PER_M = float(os.environ.get("GEO_RSI_PRICE_CACHED", "0.02"))
PRICE_OUTPUT_PER_M = float(os.environ.get("GEO_RSI_PRICE_OUT", "2.40"))

BASH_TOOL_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command inside the isolated task workspace. "
                "Read-only input files are in `data/` (mounted at `/work/data` under bwrap). "
                "Preinstalled python3 includes numpy, scipy, pandas, geopandas, shapely, "
                "pyproj, pyogrio, rasterio, xarray, netCDF4, networkx, and matplotlib. "
                "Full command output is saved to `.obs/step_XX_Y.txt` when truncated."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run in the workspace.",
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "Optional per-command timeout in seconds (1..180, default 180).",
                    },
                },
                "required": ["command"],
            },
        },
    }
]


def _resolve_api_style(api_base_url: str, api_style: str = API_STYLE) -> str:
    if api_style != "auto":
        return api_style
    low = api_base_url.lower()
    if "dashscope" in low or "aliyuncs.com" in low:
        return "dashscope"
    if "aiplatform.googleapis.com" in low:
        return "vertex"
    if "127.0.0.1" in low or "localhost" in low:
        return "vllm"
    return "openai"


_GCLOUD_TOK_LOCK = threading.Lock()
_GCLOUD_TOK_CACHE: tuple[str, float] = ("", 0.0)


def _get_gcloud_access_token(force_refresh: bool = False) -> str:
    global _GCLOUD_TOK_CACHE
    with _GCLOUD_TOK_LOCK:
        tok, ts = _GCLOUD_TOK_CACHE
        if (not force_refresh) and tok and (time.time() - ts) < 2700:
            return tok
        tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True, timeout=20).strip()
        _GCLOUD_TOK_CACHE = (tok, time.time())
        return tok


def load_api_key(api_base_url: str | None = None) -> str:
    """Resolve API key from env vars first, then ~/.bailian/config.json.
    Local vLLM endpoints default to `"EMPTY"`; Vertex AI uses live gcloud OAuth tokens.
    """
    url = api_base_url or API_BASE_URL
    if "aiplatform.googleapis.com" in url.lower():
        env_tok = os.environ.get("GEO_RSI_API_KEY", "").strip()
        return env_tok if env_tok else "__GCLOUD_ADC__"

    for env_name in ("GEO_RSI_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val

    if "127.0.0.1" in url or "localhost" in url:
        return "EMPTY"

    cfg_path = Path.home() / ".bailian" / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        def _find(obj: Any) -> str | None:
            if isinstance(obj, dict):
                for v in obj.values():
                    if isinstance(v, str) and v.startswith("sk-"):
                        return v
                    found = _find(v)
                    if found:
                        return found
            return None

        key = _find(cfg)
        if key:
            return key

    raise RuntimeError(
        "No API key found. Set GEO_RSI_API_KEY / DASHSCOPE_API_KEY or run `bl auth login --api-key`."
    )


def estimate_cost_rmb(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
    uncached = max(0, prompt_tokens - cached_tokens)
    return (
        uncached * PRICE_INPUT_PER_M
        + cached_tokens * PRICE_CACHED_PER_M
        + completion_tokens * PRICE_OUTPUT_PER_M
    ) / 1_000_000.0


_BWRAP_OK: bool | None = None


def _can_use_bwrap() -> bool:
    global _BWRAP_OK
    if SANDBOX_MODE == "subprocess":
        return False
    if SANDBOX_MODE == "bwrap":
        return True
    if _BWRAP_OK is not None:
        return _BWRAP_OK
    if not shutil.which("bwrap"):
        _BWRAP_OK = False
        return False
    # Quick probe (Colab containers may lack unprivileged user namespaces)
    try:
        r = subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--unshare-pid", "--proc", "/proc", "true"],
            capture_output=True,
            timeout=5,
        )
        _BWRAP_OK = r.returncode == 0
    except Exception:
        _BWRAP_OK = False
    return _BWRAP_OK


def _run_subprocess_isolated(
    command: str,
    work_dir: Path,
    input_data_dir: Path,
    *,
    ro_tools_dir: Path | None = None,
    timeout_s: int = 180,
    memory_max: str = "4G",
) -> tuple[int, str, float]:
    """Fallback isolated subprocess execution (used inside Colab containers where
    nested bwrap user namespaces are unavailable). Kills the entire process group
    on timeout/completion and strips all host secrets from the environment.
    """
    import signal

    data_link = work_dir / "data"
    if data_link.is_dir() and not data_link.is_symlink():
        try:
            data_link.rmdir()
        except OSError:
            pass
    if not data_link.exists():
        os.symlink(str(input_data_dir.resolve()), str(data_link))

    if ro_tools_dir is not None and ro_tools_dir.exists():
        tools_link = work_dir / "tools"
        if tools_link.is_dir() and not tools_link.is_symlink():
            try:
                tools_link.rmdir()
            except OSError:
                pass
        if not tools_link.exists():
            os.symlink(str(ro_tools_dir.resolve()), str(tools_link))

    # Rewrite literal `/work` workspace references safely for tool compatibility
    eff_cmd = re.sub(r"/work(?=/|\b)", str(work_dir), command)

    path_parts = [PYTHON_BIN, "/usr/local/bin", "/usr/bin", "/bin"]
    clean_env = {
        "PATH": ":".join(path_parts),
        "HOME": str(work_dir),
        "TMPDIR": "/tmp",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    t0 = time.time()
    proc = subprocess.Popen(
        ["bash", "-c", eff_cmd],
        cwd=str(work_dir),
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        elapsed = time.time() - t0
        # Ensure any lingering background process in the process group is reaped
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        combined = out or ""
        if err:
            combined += ("\n[STDERR]\n" if combined else "[STDERR]\n") + err
        if proc.returncode in (-9, 137):
            combined += f"\n[KILLED: likely exceeded sandbox MemoryMax={memory_max}]"
        return proc.returncode, combined.strip(), elapsed
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = "", ""
        elapsed = time.time() - t0
        return 124, f"[TIMEOUT after {timeout_s}s]\n{out or ''}\n{err or ''}".strip(), elapsed


def run_sandboxed_bash(
    command: str,
    work_dir: Path,
    input_data_dir: Path,
    *,
    ro_tools_dir: Path | None = None,
    timeout_s: int = 180,
    memory_max: str = "4G",
) -> tuple[int, str, float]:
    """Execute bash inside the configured sandbox (OCI Podman, OS-level cgroup +
    bubblewrap, or isolated process-group fallback)."""
    if SANDBOX_MODE == "podman":
        from sandbox_podman import OCITaskSandbox

        with OCITaskSandbox(
            image=OCI_IMAGE,
            work_dir=work_dir,
            input_data_dir=input_data_dir,
            ro_tools_dir=ro_tools_dir,
            memory_max=memory_max,
        ) as sb:
            return sb.exec_bash(command, timeout_s=timeout_s)
    if not _can_use_bwrap():
        return _run_subprocess_isolated(
            command,
            work_dir,
            input_data_dir,
            ro_tools_dir=ro_tools_dir,
            timeout_s=timeout_s,
            memory_max=memory_max,
        )
    if not shutil.which("bwrap"):
        raise RuntimeError("`bwrap` (bubblewrap) is required when GEO_RSI_SANDBOX_MODE=bwrap.")

    cmd: list[str] = []
    if shutil.which("systemd-run") and os.environ.get("GEO_RSI_NO_CGROUP") != "1":
        cmd += [
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "-p", f"MemoryMax={memory_max}",
            "-p", "MemorySwapMax=0",
        ]

    cmd += [
        "bwrap",
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-net",
        "--clearenv",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
    ]
    # Bind standard read-only system roots that exist on the host (NixOS + FHS Linux)
    for ro_root in ("/nix", "/run/current-system/sw", "/usr", "/bin", "/lib", "/lib64", "/etc"):
        if Path(ro_root).exists():
            cmd += ["--ro-bind", ro_root, ro_root]

    # Bind PYTHON_BIN's parent prefix if outside standard roots (e.g., a virtualenv)
    py_prefix = Path(PYTHON_BIN).resolve().parent
    if not any(str(py_prefix).startswith(r) for r in ("/nix", "/usr", "/run/current-system/sw")):
        cmd += ["--ro-bind", str(py_prefix), str(py_prefix)]

    cmd += [
        "--bind", str(work_dir), "/work",
        "--ro-bind", str(input_data_dir), "/work/data",
    ]
    if ro_tools_dir is not None and ro_tools_dir.exists():
        cmd += ["--ro-bind", str(ro_tools_dir), "/work/tools"]

    path_parts = [PYTHON_BIN, "/run/current-system/sw/bin", "/usr/bin", "/bin"]
    cmd += [
        "--chdir", "/work",
        "--setenv", "PATH", ":".join(path_parts),
        "--setenv", "HOME", "/work",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PYTHONUNBUFFERED", "1",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "bash", "-c", command,
    ]

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed = time.time() - t0
        combined = proc.stdout
        if proc.stderr:
            combined += ("\n[STDERR]\n" if combined else "[STDERR]\n") + proc.stderr
        # An OOM kill inside the scope can surface as SIGKILL (-9/137) or, because
        # systemd then stops the whole scope (default OOMPolicy=stop), as SIGTERM
        # (-15/143). Timeouts are handled separately below (rc 124).
        if proc.returncode in (-9, 137, -15, 143):
            combined += f"\n[KILLED: likely exceeded sandbox MemoryMax={memory_max}]"
        return proc.returncode, combined.strip(), elapsed
    except subprocess.TimeoutExpired as e:
        elapsed = time.time() - t0
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return 124, f"[TIMEOUT after {timeout_s}s]\n{out}\n{err}".strip(), elapsed


class ContextOverflowError(RuntimeError):
    """Agent-induced context window / max_model_len overflow (ITT failure, non-retryable)."""


class TransportAPIError(RuntimeError):
    """Infrastructure/transport LLM API failure after retries (timeout, connection, 5xx)."""


def _is_context_overflow_error(status_code: int | None, err_text: str) -> bool:
    low = (err_text or "").lower()
    if any(
        k in low
        for k in (
            "maximum context length",
            "context_length_exceeded",
            "context window",
            "prompt is too long",
            "input is too long",
            "decoder prompt",
        )
    ):
        return True
    if ("max_tokens" in low or "max_completion_tokens" in low) and "too large" in low:
        return True
    if "exceeds the maximum" in low and any(k in low for k in ("token", "context", "length")):
        return True
    if status_code == 400 and any(k in low for k in ("context", "token", "length")):
        return True
    return False


def call_llm_httpx(
    client: httpx.Client,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    thinking_budget: int = 6144,
    max_tokens: int = 12288,
    temperature: float = 0.2,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
    tools: list[dict[str, Any]] | None = BASH_TOOL_SPEC,
    enable_thinking: bool = True,
    max_transport_retries: int = 2,
) -> tuple[dict[str, Any], float]:
    style = _resolve_api_style(api_base_url, api_style)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if top_p is not None:
        payload["top_p"] = float(top_p)
    if top_k is not None and style == "vllm":
        payload["top_k"] = int(top_k)
    if tools:
        payload["tools"] = tools
    if style == "dashscope":
        payload["enable_thinking"] = enable_thinking
        if enable_thinking:
            payload["thinking_budget"] = thinking_budget
    elif style == "vllm":
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    t0 = time.time()
    last_err = None
    max_attempts = max(1, int(max_transport_retries) + 1)
    for attempt in range(max_attempts):
        try:
            bearer = _get_gcloud_access_token(force_refresh=(attempt > 0)) if api_key == "__GCLOUD_ADC__" else api_key
            headers = {
                "Authorization": f"Bearer {bearer}",
                "Content-Type": "application/json",
            }
            resp = client.post(api_base_url, headers=headers, json=payload)
            elapsed = time.time() - t0
            if resp.status_code == 401 and api_key == "__GCLOUD_ADC__" and attempt < max_attempts - 1:
                last_err = f"HTTP 401 (refreshing gcloud token): {resp.text[:200]}"
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if attempt < max_attempts - 1:
                    time.sleep(2.5 * (attempt + 1))
                continue
            if resp.status_code == 400:
                body_txt = resp.text[:500]
                if _is_context_overflow_error(400, body_txt):
                    raise ContextOverflowError(f"HTTP 400 context overflow: {body_txt}")
                raise RuntimeError(f"HTTP 400 API error: {body_txt}")
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], dict) and "error" in data[0]:
                data = data[0]
            if "error" in data:
                err_msg = str(data["error"])
                if _is_context_overflow_error(resp.status_code, err_msg):
                    raise ContextOverflowError(f"API context overflow: {err_msg}")
                if any(
                    k in err_msg.lower()
                    for k in ("rate", "429", "500", "502", "503", "504", "timeout", "busy", "overloaded", "resource_exhausted")
                ):
                    last_err = err_msg
                    if attempt < max_attempts - 1:
                        time.sleep(3.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"API error: {err_msg}")
            return data, elapsed
        except (ContextOverflowError,):
            raise
        except (httpx.TimeoutException, httpx.TransportError, ValueError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < max_attempts - 1:
                time.sleep(2.5 * (attempt + 1))
    raise TransportAPIError(f"LLM transport failed after {max_transport_retries} retries: {last_err}")


def evaluate_attempt(
    *,
    policy: AgentPolicy,
    task_prompt: str,
    input_data_dir: Path,
    attempt_dir: Path,
    work_root: Path,
    model: str = "qwen4-35b-a3b",
    max_steps: int = 25,
    thinking_budget: int = 6144,
    max_tokens: int = 12288,
    cmd_timeout_s: int = 180,
    max_attempt_seconds: float = 900.0,
    http_timeout_s: float = 180.0,
    max_transport_retries: int = 2,
    memory_max: str = "4G",
    temperature: float = 0.2,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Immutable evaluation loop executing a pluggable AgentPolicy inside OS sandbox."""
    api_key = api_key if api_key is not None else load_api_key(api_base_url)
    use_podman = SANDBOX_MODE == "podman"
    use_bwrap = (not use_podman) and _can_use_bwrap()
    attempt_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="bwrap_work_", dir=str(work_root)))
    (work_dir / "data").mkdir(exist_ok=True)

    ro_tools_dir: Path | None = None
    if policy.workspace_tools:
        ro_tools_dir = Path(tempfile.mkdtemp(prefix="bwrap_tools_", dir=str(work_root)))
        (work_dir / "tools").mkdir(exist_ok=True)
        for rel_name, content in policy.workspace_tools.items():
            fp = ro_tools_dir / rel_name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

    t_start = time.time()
    prompt_tok = 0
    cached_tok = 0
    comp_tok = 0
    reason_tok = 0
    tool_uses = 0
    llm_turns = 0
    termination = "max_steps"
    final_reply = ""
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
        import hashlib as _hl
        sha = _hl.sha256(raw_b).hexdigest()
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

    oci_sb = None
    try:
        if use_podman:
            from sandbox_podman import OCITaskSandbox

            oci_sb = OCITaskSandbox(
                image=OCI_IMAGE,
                work_dir=work_dir,
                input_data_dir=input_data_dir,
                ro_tools_dir=ro_tools_dir,
                memory_max=memory_max,
            )
            oci_sb.start()

        messages = policy.init_messages(task_prompt)
        length_nudges = 0
        no_answer_nudges = 0

        with httpx.Client(timeout=httpx.Timeout(http_timeout_s, connect=30.0)) as client:
            for step in range(1, max_steps + 1):
                if max_attempt_seconds > 0 and (time.time() - t_start) >= max_attempt_seconds:
                    termination = "wall_timeout"
                    _log({"step": step, "event": "wall_timeout", "elapsed_s": round(time.time() - t_start, 1)})
                    break
                try:
                    resp, lm_s = call_llm_httpx(
                        client,
                        api_key,
                        model,
                        messages,
                        thinking_budget=thinking_budget,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=seed,
                        api_base_url=api_base_url,
                        api_style=api_style,
                        max_transport_retries=max_transport_retries,
                    )
                except ContextOverflowError as e:
                    termination = "context_overflow"
                    _log({"step": step, "event": "context_overflow", "error": str(e)})
                    break
                except TransportAPIError as e:
                    termination = "transport_error"
                    _log({"step": step, "event": "transport_error", "error": str(e)})
                    break
                except Exception as e:
                    termination = "api_error"
                    _log({"step": step, "event": "api_error", "error": str(e)})
                    break

                llm_turns += 1
                choice = resp["choices"][0]
                msg = choice["message"]
                finish_reason = choice.get("finish_reason")
                usage = resp.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                cdt = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                prompt_tok += pt
                cached_tok += cdt
                comp_tok += ct
                reason_tok += rt

                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                tool_calls = msg.get("tool_calls") or []

                # Log LLM turn ONCE per step (no duplicate usage across multi-tool turns)
                _log(
                    {
                        "step": step,
                        "event": "llm_turn",
                        "finish_reason": finish_reason,
                        "lm_seconds": round(lm_s, 2),
                        "usage": usage,
                        "n_tool_calls": len(tool_calls),
                        "reasoning_len": len(reasoning),
                        "reasoning_tail": reasoning[-800:] if reasoning else "",
                        "content": content[:2000],
                    }
                )

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                if "extra_content" in msg:
                    assistant_msg["extra_content"] = msg["extra_content"]
                messages.append(assistant_msg)

                if tool_calls:
                    for idx, tc in enumerate(tool_calls):
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name")
                        raw_args = fn.get("arguments") or "{}"
                        tc_id = tc.get("id") or f"call_{step}_{idx}"

                        try:
                            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except ValueError:
                            args = {}

                        if fn_name != "bash" or "command" not in args:
                            raw_out = f"Error: invalid tool call `{fn_name}` or missing `command`."
                            rc, exec_s = 2, 0.0
                            cmd = raw_args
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
                            # Freehand-style full output persistence so truncated output is never silently lost
                            obs_file_rel = None
                            if len(raw_out) > 6000:
                                obs_dir = work_dir / ".obs"
                                obs_dir.mkdir(exist_ok=True)
                                obs_name = f"step_{step:02d}_{idx}.txt"
                                (obs_dir / obs_name).write_text(raw_out, encoding="utf-8")
                                obs_file_rel = (
                                    f"/work/.obs/{obs_name}" if (use_bwrap or use_podman) else f".obs/{obs_name}"
                                )

                        obs = policy.format_observation(
                            raw_out,
                            step=step,
                            max_steps=max_steps,
                            exit_code=rc,
                            cmd_seconds=exec_s,
                            total_seconds=time.time() - t_start,
                            context_tokens=pt + ct,
                            cost_rmb=estimate_cost_rmb(prompt_tok, cached_tok, comp_tok),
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
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": fn_name or "bash",
                                "content": obs,
                            }
                        )
                    continue

                if finish_reason == "length" and length_nudges < 2:
                    length_nudges += 1
                    nudge = policy.length_recovery_nudge(step, max_steps)
                    _log({"step": step, "event": "length_recovery"})
                    messages.append({"role": "user", "content": nudge})
                    continue

                has_ans = (work_dir / "answer.json").exists()
                if not has_ans and no_answer_nudges < 1 and step < max_steps:
                    no_answer_nudges += 1
                    nudge = policy.missing_answer_nudge(step, max_steps)
                    _log({"step": step, "event": "missing_answer_nudge"})
                    messages.append({"role": "user", "content": nudge})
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
        est_cost = round(estimate_cost_rmb(prompt_tok, cached_tok, comp_tok), 4)
        summary = {
            "model": model,
            "policy": policy.name,
            "sandbox": (
                f"oci_podman_{memory_max}_reaper"
                if use_podman
                else (
                    f"systemd_cgroup_{memory_max}+bwrap_pid_net_ro_data"
                    if use_bwrap
                    else "isolated_subprocess_pgkill"
                )
            ),
            "termination": termination,
            "llm_turns": llm_turns,
            "tool_uses": tool_uses,
            "seconds": elapsed,
            "cmd_timeout_s": cmd_timeout_s,
            "max_attempt_seconds": max_attempt_seconds,
            "http_timeout_s": http_timeout_s,
            "prompt_tokens": prompt_tok,
            "cached_tokens": cached_tok,
            "completion_tokens": comp_tok,
            "reasoning_tokens": reason_tok,
            "est_cost_rmb": est_cost,
            "has_answer": (attempt_dir / "answer.json").exists(),
            "leaked": False,
        }
        (attempt_dir / "result.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        if oci_sb is not None:
            oci_sb.stop()
        shutil.rmtree(work_dir, ignore_errors=True)
        if ro_tools_dir is not None:
            shutil.rmtree(ro_tools_dir, ignore_errors=True)
