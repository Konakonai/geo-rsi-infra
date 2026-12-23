# Architecture & Sandbox Hardening

This document records the core engineering architecture of `geo-rsi-infra` and the two production sandbox incidents that shaped its isolation design. Exact CLI parameters, timeouts, and pinned digests live in code and [PREREG_V2A.md](PREREG_V2A.md) / [PREREG_V2B.md](PREREG_V2B.md).

## 1. Immutable Evaluation Kernel vs. Mutable Policy Layer

Allowing an evolutionary or agentic loop to edit the evaluation harness risks silent corruption of logging, step budgets, or anti-leakage boundaries. The codebase enforces a strict two-layer boundary verified mechanically by [scripts/check_repo.py](../scripts/check_repo.py):

| Layer | Key Modules | Mutability | Responsibility |
| --- | --- | :---: | --- |
| **Evaluation Kernel** | [eval_kernel.py](../eval_kernel.py), [sandbox_podman.py](../sandbox_podman.py) | **Frozen** (`PREREG_V2A` §2.1) | Host `httpx.Client` LLM loop (secrets stay outside container), single native `bash` tool, hard step/wall/command budgets, deduplicated `llm_turn`/`tool_exec` JSONL logging, OCI/bwrap isolation. |
| **Benchmarks & Scoring** | [benchmarks/score.py](../benchmarks/score.py), [benchmarks/registry.py](../benchmarks/registry.py), [benchmarks/gen_rq2_rns.py](../benchmarks/gen_rq2_rns.py), [benchmarks/gen_p2b_families.py](../benchmarks/gen_p2b_families.py) | **Frozen** | 5-state threshold scorer (`pass`, `near_miss`, `trap_*`, `ambiguous`, `unmatched`), `hidden/truth.json` host-only separation, multi-ledger zero-overlap registry (`BURNED_REGISTRY*.json`). |
| **Policy & Carrier Surface** | [policy.py](../policy.py), [rq2_runner.py](../rq2_runner.py), [tools_rq2/](../tools_rq2/) | **Pre-registered / Mutable (RSI)** | Base system prompt, head/tail observation truncation, verbatim capsules (`capsules.py`, `p2b_capsules.py`), read-only `:ro /work/tools` mounts, O1–O6 non-oracle active tools. |
| **Experiment Orchestration** | [run_rq2_confirmatory.py](../run_rq2_confirmatory.py), [run_rq2_p2a.py](../run_rq2_p2a.py), [run_rq2_p2b.py](../run_rq2_p2b.py), [run_p3_authoring.py](../run_p3_authoring.py), [run_rq2_p3.py](../run_rq2_p3.py) | **Frozen (P1/P2a/P2b) / Active (P3)** | Interleaved paired scheduling, provenance/SHA guards, idempotent resume from `result.json`, operational blinding. |
| **Repo Guards** | [scripts/check_repo.py](../scripts/check_repo.py), [scripts/repo_ops.py](../scripts/repo_ops.py) | **Active CI** | Verifies frozen SHA tables, git-index hygiene, ops-safety rules, doc links, CLI flag drift, and full host + OCI test execution. |

## 2. Production Isolation Model (`sandbox_podman.py`)

All confirmatory and benchmark generation runs execute inside rootless Podman OCI containers (`localhost/geo-rsi-sandbox:v1`, built from [Containerfile](../Containerfile)):

- **One container per attempt** (`sleep infinity` PID 1) avoids per-step container cold-start overhead while isolating each attempt cleanly.
- **Kernel-enforced boundaries**: `--network=none`, `--read-only` rootfs with `512m` `/tmp` tmpfs, `--memory=4g --memory-swap=4g` (swap=0), `--pids-limit=256`, `--cap-drop=ALL --security-opt=no-new-privileges`.
- **Zero-copy read-only mounts**: `/work/data` and `/work/tools` are bind-mounted `:ro`; host directories (including `hidden/truth.json` and API credentials) do not exist inside the container mount namespace.
- **Native function calling**: Exposing only a single `bash` tool via OpenAI-compatible function calling eliminates Markdown code-fence parsing ambiguity.

## 3. Real Production Incidents That Shaped Sandbox Hardening

Two failures observed during early `bwrap` + `systemd-run` runs directly explain non-obvious code in [sandbox_podman.py](../sandbox_podman.py) and [eval_kernel.py](../eval_kernel.py):

1. **Cross-step timeout evasion via daemonized child processes**: In `e0_bwrap_baseline/t01c_probe_oneway/a03`, `Qwen4-35B-A3B` ran `setsid nohup python3 main.py > main.log 2>&1 < /dev/null & disown` followed by `sleep 170` to outlive the 180 s per-command timeout.
   - **Enforced fix**: Under `bwrap`, `--unshare-pid` terminates the PID namespace on step exit; under rootless Podman (`sandbox_podman.py`), a post-step `/proc` reaper `SIGKILL`s every process with `pid > 1` after every `exec` (normal or timed out) without requiring privileged nested namespaces.
2. **Host session OOM kill & `OOMPolicy=stop` signal masking**: Under 4-worker concurrency on a 600k-node road network, one generated script allocated 31.7 GB VSZ / 20.0 GB RSS + 8.1 GB Swap, causing Linux OOM Killer to terminate the parent user session scope. Later, compound bash commands killed by systemd `OOMPolicy=stop` returned `rc=-15`/`143` instead of `-9`/`137`, hiding OOM feedback from the agent.
   - **Enforced fix**: Hard cgroup v2 `MemoryMax=4G` / `MemorySwapMax=0` per attempt, and mapping `-9`, `137`, `-15`, `143` to explicit `[KILLED: likely exceeded sandbox MemoryMax=...]` observations ([tests/test_podman_sandbox.py](../tests/test_podman_sandbox.py)).
