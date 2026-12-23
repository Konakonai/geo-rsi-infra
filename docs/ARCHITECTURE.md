# Architecture & Sandbox Hardening

How the evaluation code and the sandbox are built, and the two incidents that shaped the sandbox. Exact parameters, timeouts and pinned digests live in the code and in the preregistration files [PREREG_V2A.md](PREREG_V2A.md) and [PREREG_V2B.md](PREREG_V2B.md). Names of studies and conditions follow the [glossary](GLOSSARY.md).

## 1. What Is Frozen and What Can Change

If an agent could edit the evaluation code, it could silently break logging, step budgets or the separation between the agent and the reference answers. The evaluation code is therefore kept apart from the prompts and tools under study. All planned studies are finished. The files whose hashes are listed in the preregistration files must stay unchanged, and [scripts/check_repo.py](../scripts/check_repo.py) checks this.

| Layer | Key modules | Responsibility |
| --- | --- | --- |
| **Evaluation loop** | [eval_kernel.py](../eval_kernel.py), [sandbox_podman.py](../sandbox_podman.py) | Calls the model from the host, so API keys never enter the container. Offers the agent a single `bash` tool, enforces the step, time and per-command budgets, and logs every turn. |
| **Tasks and scoring** | [benchmarks/score.py](../benchmarks/score.py), [benchmarks/registry.py](../benchmarks/registry.py), [benchmarks/gen_rq2_rns.py](../benchmarks/gen_rq2_rns.py), [benchmarks/gen_p2b_families.py](../benchmarks/gen_p2b_families.py) | Generates tasks, keeps the reference answers (`hidden/truth.json`) on the host, scores answers within fixed tolerances, and records used tasks so that no task is used twice (`BURNED_REGISTRY*.json`). |
| **Prompts, rules and tools** | [policy.py](../policy.py), [rq2_runner.py](../rq2_runner.py), [tools_rq2/](../tools_rq2/) | Base system prompt, truncation of long outputs, the rule texts (`capsules.py`, `p2b_capsules.py`) and the executable tools. Tools are mounted read-only at `/work/tools`; they process data but never output the final answer. |
| **Study runners** | [run_rq2_confirmatory.py](../run_rq2_confirmatory.py), [run_rq2_p2a.py](../run_rq2_p2a.py), [run_rq2_p2b.py](../run_rq2_p2b.py), [run_p3_authoring.py](../run_p3_authoring.py), [run_rq2_p3.py](../run_rq2_p3.py) | Interleave the conditions of each task, check the hashes of code and model server, resume from finished runs, and hide pass rates while a study is running. |
| **Repository checks** | [scripts/check_repo.py](../scripts/check_repo.py), [scripts/repo_ops.py](../scripts/repo_ops.py) | Check frozen hashes, files that must not be committed, unsafe commands in documents, document links and command-line flags. With `--run-tests` they also run all tests. |

## 2. Sandbox (`sandbox_podman.py`)

All formal runs execute inside rootless Podman containers (`localhost/geo-rsi-sandbox:v1`, built from [Containerfile](../Containerfile)):

- **One container per attempt** (`sleep infinity` PID 1) avoids per-step container cold-start overhead while isolating each attempt cleanly.
- **Kernel-enforced boundaries**: `--network=none`, `--read-only` rootfs with `512m` `/tmp` tmpfs, `--memory=4g --memory-swap=4g` (swap=0), `--pids-limit=256`, `--cap-drop=ALL --security-opt=no-new-privileges`.
- **Zero-copy read-only mounts**: `/work/data` and `/work/tools` are bind-mounted `:ro`; host directories (including `hidden/truth.json` and API credentials) do not exist inside the container mount namespace.
- **Native function calling**: Exposing only a single `bash` tool via OpenAI-compatible function calling eliminates Markdown code-fence parsing ambiguity.

## 3. Two Incidents That Shaped the Sandbox

Two failures observed during early `bwrap` + `systemd-run` runs directly explain non-obvious code in [sandbox_podman.py](../sandbox_podman.py) and [eval_kernel.py](../eval_kernel.py):

1. **Cross-step timeout evasion via daemonized child processes**: In an early road-routing run (`e0_bwrap_baseline/t01c_probe_oneway/a03`), `Qwen4-35B-A3B` ran `setsid nohup python3 main.py > main.log 2>&1 < /dev/null & disown` followed by `sleep 170` to outlive the 180 s per-command timeout.
   - **Enforced fix**: Under `bwrap`, `--unshare-pid` terminates the PID namespace on step exit; under rootless Podman (`sandbox_podman.py`), a post-step `/proc` reaper `SIGKILL`s every process with `pid > 1` after every `exec` (normal or timed out) without requiring privileged nested namespaces.
2. **Host session OOM kill & `OOMPolicy=stop` signal masking**: Under 4-worker concurrency on a 600k-node road network, one generated script allocated 31.7 GB VSZ / 20.0 GB RSS + 8.1 GB Swap, causing Linux OOM Killer to terminate the parent user session scope. Later, compound bash commands killed by systemd `OOMPolicy=stop` returned `rc=-15`/`143` instead of `-9`/`137`, hiding OOM feedback from the agent.
   - **Enforced fix**: Hard cgroup v2 `MemoryMax=4G` / `MemorySwapMax=0` per attempt, and mapping `-9`, `137`, `-15`, `143` to explicit `[KILLED: likely exceeded sandbox MemoryMax=...]` observations ([tests/test_podman_sandbox.py](../tests/test_podman_sandbox.py)).
