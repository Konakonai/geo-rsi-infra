# `geo-rsi-infra` Operational Quickref (`fish`)

> Only non-obvious operational invariants and failure modes live here. For CLI flags, pinned model/vLLM constants, and helper scripts, inspect `--help` directly:
> - `python3 scripts/check_repo.py --help` (frozen SHA check, git hygiene, doc/ops lint, full test runner)
> - `python3 scripts/repo_ops.py --help` (`transport-audit`, `extract-serve-provenance`, `find-gis-python`, `mihomo-proxy`)
> - [colab/serve_model_local.sh](../colab/serve_model_local.sh) & `colab/watchdog_vllm.sh --help`

## 1. Rules That Must Not Be Broken

- **Same hardware for every formal run of the open-weight models**: Run only on self-hosted **Colab G4 (RTX PRO 6000 96 GB)** via [colab/serve_model_local.sh](../colab/serve_model_local.sh) + local rootless Podman OCI (`localhost/geo-rsi-sandbox:v1`). Never mix commercial APIs (an early check found a 22.5-point gap in pass rate between a commercial API and our own server for the same model) or swap to non-G4 GPUs mid-study.
- **Closed-source APIs** (AI Studio Interactions v1, Vertex AI, `gemini-api` CLI) are only for the frontier check, for tools and texts written by the frontier model, and for offline research or audits. Never use them to run the two open-weight models in a formal study.
- **Frozen manifests**: Never modify files pinned in [PREREG_V2A.md](PREREG_V2A.md) §2.1 or [PREREG_V2B.md](PREREG_V2B.md) §6.1/§6.4. Verify anytime with `python3 scripts/check_repo.py`.

## 2. Local Verification & Ops Commands

```fish
# Run all repo guards (frozen SHAs, git hygiene, ops lint, doc links, CLI drift) + all 43 test suites
# (4 suites require untracked local task folders or benchmarks/.cache/cities/ basemaps; see README.md)
python3 scripts/check_repo.py --run-tests

# Clean-checkout statistical recomputation (no GPU, caches, or container needed)
python3 scripts/audit_itt_strict.py --mode all --verify       # needs httpx, imported through the frozen kernel
python3 scripts/audit_review3_remediation.py --verify-only    # stdlib only
python3 scripts/audit_transit_equivalent_origins.py --verify-only  # stdlib only

# Resolve host GIS Python dynamically (from GEO_RSI_GIS_PYTHON or .nix-env; never hardcode /nix/store hashes)
set -gx NIX_GIS_PY (python3 scripts/repo_ops.py find-gis-python)

# Count connection errors per condition without revealing results (never prints pass rates)
python3 scripts/repo_ops.py transport-audit runs/rq2_confirmatory/qwen4/S

# Split downloaded serve_ready.json into chmod-0600 key + secret-free provenance (validates Gemma-4 template SHA)
python3 scripts/repo_ops.py extract-serve-provenance .work/serve_ready_tmp.json \
    --key-out .work/g4_api_key \
    --prov-out runs/rq2_p2a_confirmatory/serve_provenance_gemma4.json \
    --profile gemma4 --delete-input
```

## 3. Colab G4 Platform Gotchas (Not in `--help`)

- **Headless stdin guard**: Always append `</dev/null` to `colab` commands and pass `-s <session>` explicitly so OAuth/TTY prompts never hang or hit unintended runtimes.
- **Single-G4 account concurrency cap (`HTTP 412`)**: Allocating a second G4 while one is active returns `HTTP 412 Precondition Failed`. Switch models **in place** on the live VM instead of stopping and reallocating.
- **Never self-kill remote `pkill -f`**: Inside `colab ssh ... -- '...'` or `bash -c`, always bracket the first character so `pkill -f` does not match its own shell command line (which previously burned ~14 CU idle):
  ```fish
  timeout 30 colab ssh -s $SESS -- 'pkill -f "[v]llm serve" || true; sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader' </dev/null
  ```
- **Single `colab ssh` connection cap (`HTTP 429`)**: Colab allows one active SSH connection per runtime. Temporarily stop the local `:18000` port-forward tunnel before running `colab ssh` hot-swap commands, then reopen it.
- **24 h hard VM reclaim & tunnel teardown order**: Colab Pro+ reclaims VMs at the 24 h mark. Pair the study runners with [colab/watchdog_vllm.sh](../colab/watchdog_vllm.sh) so tunnel drops halt the runner cleanly (`exit 10`, `0` transport errors); after any `exit 10` `SIGTERM` abort, reap idle `geo-rsi-*` containers (`podman ps -aq --filter 'name=^geo-rsi-' | xargs -r podman rm -f`) before resuming. **Kill any local SSH reconnect loop BEFORE `colab stop`**—otherwise `colab ssh --proxy-mode -s <sess>` auto-creates an orphan CPU VM. Always verify zero residual runtimes with `colab sessions </dev/null`.
- **G4/H100 shared quota & retry jitter**: G4 and H100 share the same upstream pool (switching to H100 does not bypass G4 HTTP 503). Space retries with `120–300 s` random jitter to avoid `outcome=5` cooldowns; distinguish quota exhaustion from account issues via `colab test-public-api </dev/null` or a brief T4/CPU probe stopped immediately.

## 4. External APIs & `mihomo`

- **`gemini-api` CLI keyring precedence**: A set `GEMINI_API_KEY` env var overrides `[keyring]`. Clear it first:
  ```fish
  set -e GEMINI_API_KEY
  gemini-api whoami
  ```
- **Vertex ADC auto-refresh**: When `GEO_RSI_API_KEY` is unset and `--api-base-url` points to `aiplatform.googleapis.com` (`--api-style vertex`), [eval_kernel.py](../eval_kernel.py) refreshes `gcloud auth print-access-token` every 45 min automatically.
- **`mihomo` proxy policy**: Never edit `/run/mihomo/config.yaml` or print its `secret`, and never route to `TR-URnetwork` (504). Use the memory-only helper:
  ```fish
  python3 scripts/repo_ops.py mihomo-proxy --nodes "US Fixed IP,JP-Azure"
  ```
