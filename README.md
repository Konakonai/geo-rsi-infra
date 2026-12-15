# geo-rsi-infra

**Immutable OCI-sandboxed evaluation kernel, pre-registered causal mechanism harness, and executable geospatial benchmark infrastructure (NeurIPS 2027 Evaluations & Datasets Track).**

> Continuation of [Konakonai/meta-rsi](https://github.com/Konakonai/meta-rsi). `geo-rsi-infra` separates an **immutable, OS/OCI-sandboxed evaluation kernel** from a **mutable agent policy and domain-tool layer** to test two questions on code-verifiable geospatial workflows:
> 1. **Confirmatory RQ2 (Primary under Plan A, frozen at `prereg-v1`)**: Under strict byte-level procedural knowledge alignment ($K_f$), does encapsulating domain conventions in non-oracle executable tools (`a7_active`) achieve non-inferior accuracy and lower token cost relative to system-prompt prose (`a5_passive_ksys`) and tool-stdout prose (`a6_passive_kstdout`) across heterogeneous open-weight models?
> 2. **Descriptive V2.1 Benchmark & RQ1 Evolution Diagnostics**: How do open-weight and frontier models perform on non-spoiler geospatial tasks with five-state calibrated trap attribution (`pass`, `near_miss`, `trap_*`, `ambiguous`, `unmatched`), and how do prompt-only vs. tool-building RSI loops behave under cross-city and selection gates?

---

## Current Project Snapshot (`2026-12-15`)

| Milestone | Status | Verified Artifact / Commit / Tag |
| --- | --- | --- |
| **E3 Stage-1 Fork Pilot** | **Locked Plan A** (`STOP_FUTILITY -> PLAN_A`, 1,170 rollouts; `evolve-tools +2.78 pp`, `evolve-prompt -16.66 pp` raw / `-12.50 pp` P1-imputed) | [results/e3_stage1_plan_a/](results/e3_stage1_plan_a/), [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md) §1 (`b134ff1`) |
| **RQ2 Pre-Registration Pilots** | **Complete** (Pilot v0 `264` + Retry v1 `624` + Retry v2 `364` = `1,252` rollouts; `380` burned instances across 9 suites; Model 2 locked to `gemma-4-26B-A4B` at `80.4 rph` after `Muse-30B` failed §4.4 at `27.8 rph`) | [results/rq2_pilot_v0_qwen4/](results/rq2_pilot_v0_qwen4/), [results/rq2_pilot_retry_v1/](results/rq2_pilot_retry_v1/), [results/rq2_pilot_retry_v2/](results/rq2_pilot_retry_v2/) |
| **Independent Pre-Tag Audit** | **`APPROVE_PREREG_V1`** (`opus-gate` / Claude Opus 5.5 two-pass audit; B1–B7 and 6 pre-tag polish items closed; 7/7 test suites passing) | [docs/PREREG_V1.md](docs/PREREG_V1.md) (`cdeeeef`) |
| **`prereg-v1` / `prereg-v1.1` Freeze Tags** | **Tagged & Amended Pre-Data (`0/3,600`)** (21 frozen SHA-256 digests; 4 `rq2-spec-v0` capsules unchanged at 0 bytes; `prereg-v1.1` raises solely `http_timeout_s: 180s -> 360s`) | `prereg-v1` (`2d0ad41` -> `cdeeeef`) + `prereg-v1.1` |
| **Confirmatory Pool (`7000–7299`)** | **Generated Post-Tag** (`300` instances: `R 25/38/37`, `N 40/60`, `S 25/35/40`; `300/300 quality_ok`, `0/380` burned overlap; `120`-case `anchor_subset_40.json`) | [benchmarks/rq2_rns_confirmatory/manifest.json](benchmarks/rq2_rns_confirmatory/manifest.json) (`df450f9`) |
| **Stage 6 Confirmatory Runs** | **Ready (`0 / 3,600` rollouts executed)**; parked cleanly with `0` active Colab sessions, **`764.95 CU`** remaining balance (est. `~300–390 CU` needed at `~12.35 CU/hr` on Colab G4) | [run_rq2_confirmatory.py](run_rq2_confirmatory.py), [colab/watchdog_vllm.sh](colab/watchdog_vllm.sh) |

---

## Confirmatory RQ2 Experimental Design (`prereg-v1`)

Full statistical analysis plan, SHA-256 integrity table, and serving pins are frozen in [docs/PREREG_V1.md](docs/PREREG_V1.md):

- **6 Equal-Weight Cells (`300` sealed instances × `2` models = `3,600` open-weight rollouts)**:
  - **Families (`100` instances each, 4 cities: Vienna, Berlin, Helsinki, Melbourne)**:
    - **R (`7000–7099`)**: Multi-sensor surface-reflectance radiometry & bitwise QA masks (`Sentinel-2` PB03/PB05/Collection-1 + `Landsat C2 L2`) -> `tools_rq2/radiometry.py`.
    - **N (`7100–7199`)**: Directed legal OSM motor-vehicle routing (`oneway`, roundabouts, `access`/`highway` filters, shared-node topology, node-`via` turn restrictions) -> `tools_rq2/osm_graph.py`.
    - **S (`7200–7299`)**: Multi-feed GTFS Schedule service-day semantics (`calendar_dates`, `>=24:00:00` previous-day rollover, exact-multiple `frequencies.txt` `[start, end)`, multi-timezone feeds, IANA DST `noon - 12h`) -> `tools_rq2/gtfs_service.py`.
  - **Models (self-hosted on Colab G4 `RTX PRO 6000 96 GB` via pinned `vllm==0.35.0rc1.dev910+g807e9d0be` + local rootless Podman `4 GB` OCI sandbox)**:
    - **Model 1 (`qwen4`)**: `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a85...`, MoE 35B/3B active, `T = 0.2`).
    - **Model 2 (`gemma4`)**: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6f...`, MoE 26B/3.8B active, `T = 1.0, top_p = 0.95, top_k = 64`, pinned local `colab/tool_chat_template_gemma4.jinja`).
- **9 Interleaved Arms (`600` rollouts per cell)**:
  - **4 Core Arms (`100` instances/cell)**: `a4_passive` (`inspect_geo.py` only), `a5_passive_ksys` (`inspect_geo.py` + verbatim $K_f$ in system prompt), `a6_passive_kstdout` (`inspect_geo.py` + `domain_ref.py` emitting verbatim $K_f$ on stdout), `a7_active` (`inspect_geo.py` + O1–O6 non-oracle active tool).
  - **5 Anchor Arms (`40` stratified city-balanced instances/cell, interleaved in the same instance blocks via `schedule_seed = 20261211`)**: `a1_bare`, `a2_ksys_only`, `a8_active_ksys`, `a7_opaque` (packed unreadable tool source), and `a4_decoy` (placebo 2nd tool `decoy_stats.py`).
- **Hypothesis Graph (Bretz et al. 2009 Graphical Weighted Holm, one-sided $\alpha = 0.025$)**:
  - **H1 (`w = 0.5`, primary)**: Non-inferiority of `a7_active` vs. `a5_passive_ksys` pass rate within margin $\delta = 7.5\text{ pp}$ (`5.0 pp` sensitivity; M2 reporting guard gated on `H3` rejection; descriptive superiority & Pigeot retention reported outside FWER).
  - **H2 (`w = 0.0`, gated by `H1 -> H2 = 1.0`)**: Completion-token geometric mean ratio `a7 / a5 < 1`.
  - **H3 (`w = 0.2`)**: Knowledge manipulation check `a5_passive_ksys - a4_passive > 0`.
  - **H4 (`w = 0.3`)**: Same-channel carrier contrast `a7_active - a6_passive_kstdout > 0`.
  - **Pre-Specified Sensitivity Suite**: `itt_transport_missing_as_fail`, `wall_timeout_as_missing`, and 6-cell `leave_one_cell_out_H1` (`drop_S_gemma4`, `drop_R_gemma4`).

---

## Why This Repo Exists: Public GIS Benchmark Audit & Sandbox Isolation

Prior to building V2/RQ2, we audited five public GIS agent benchmarks ([docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md)):

| Benchmark | Audit Verdict | Concrete Finding |
| --- | --- | --- |
| **GISAgentBench** | Closed | Code and benchmark unreleased at audit time. |
| **ScienceAgentBench (GIS)** | ~89% VLM-graded | 24/27 GIS tasks in `verified` are PNG plotting tasks judged by GPT-4o VLM; 3 numeric tasks. |
| **GABench** | ~93% VLM-graded | 53/57 tasks rely on visual VLM judging. |
| **GeoNatureAgent** | Saturated (>94%) & scorer defects | Audit of the authors' Claude Opus 5.5 log (`58/103`): **39/45 failures are scorer bugs** (17 regex table misses, 14 round-cap misses, 6 non-ASCII accent misses, 2 synonym misses). |
| **Earth-Bench** | Multiple-choice + cached outputs | Evaluates A–F multiple-choice over pre-cached tool outputs (`model_results.csv`), not live Python execution. |

### OS & OCI Sandbox Hardening ([eval_kernel.py](eval_kernel.py), [sandbox_podman.py](sandbox_podman.py), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))

```mermaid
flowchart LR
    subgraph Frozen["Immutable Evaluation Kernel (eval_kernel.py + sandbox_podman.py)"]
        LLM["Host httpx.Client\n(API key never enters container)"]
        BUD["40-Step / 900s Wall / 180s Cmd\nBudget & Deduplicated Logger"]
        OCI["Rootless Podman OCI (4 GB, Swap=0)\n--network=none --read-only\nper-step /proc PID>1 SIGKILL reaper"]
        SCORE["5-State Calibrated Host Scorer\n(hidden/ never mounted)"]
    end

    subgraph Arms["Pre-Registered Policy & Tool Surface (rq2_runner.py + tools_rq2/)"]
        CAPS["Frozen Verbatim Capsules K_f\n(K_R, K_N, K_S — rq2-spec-v0 SHA)"]
        PASSIVE["Read-Only Inspectors\n(inspect_geo.py, domain_ref.py)"]
        ACTIVE["O1-O6 Non-Oracle Active Tools\n(radiometry, osm_graph, gtfs_service)"]
    end

    CAPS --> LLM
    PASSIVE -. ":ro /work/tools" .-> OCI
    ACTIVE -. ":ro /work/tools" .-> OCI
    LLM <--> BUD --> OCI --> SCORE
```

- **Read-only mounts & hidden truth**: `/work/data` and `/work/tools` are mounted `:ro`; `hidden/truth.json` and `hidden/audit.json` remain strictly on the host.
- **Orphan process & timeout-evasion prevention**: Caught live `setsid nohup ... & disown` timeout evasion during early runs; blocked via PID namespace isolation and per-step `/proc` `PID > 1` `SIGKILL` reaping inside `sandbox_podman.py`.
- **4 GB hard memory cap (`Swap = 0`)**: Prevents 20+ GB spatial join / graph scripts from triggering host OOM kills (`rc = -9/137` or `rc = -15/143` returned cleanly as observations).

---

## Repository Map

- **Core Execution & Analysis (Frozen at `prereg-v1`)**:
  - [eval_kernel.py](eval_kernel.py) — Immutable evaluation loop (`context_overflow` vs. `transport_error` classification, timing pins, host `httpx` client).
  - [sandbox_podman.py](sandbox_podman.py) — Per-attempt rootless Podman 4 GB OCI sandbox (`localhost/geo-rsi-sandbox:v1`).
  - [policy.py](policy.py) — Base system prompt and head/tail observation truncation (`3500 + 3500` chars).
  - [tools_rq2/](tools_rq2/) — Frozen knowledge capsules (`capsules.py`), active non-oracle tools (`radiometry.py`, `osm_graph.py`, `gtfs_service.py`, backup `deaccumulate.py`), and construct-validity anchors (`opaque_pack.py`, `decoy_stats.py`).
  - [rq2_runner.py](rq2_runner.py) — 9-arm RQ2 policy builder and comment-safe trajectory mechanism annotator (`annotate_trajectory_v2`).
  - [run_rq2_confirmatory.py](run_rq2_confirmatory.py) — Frozen 40-instance stratified anchor selector, interleaved 9-arm block scheduler, and 18-file SHA-256 provenance guard.
  - [analyze_rq2_confirmatory.py](analyze_rq2_confirmatory.py) — Clustered Wald inference, Bretz graphical weighted Holm, missingness sensitivity, and leave-one-cell-out analysis.
- **Benchmarks & Scoring**:
  - [benchmarks/gen_rq2_rns.py](benchmarks/gen_rq2_rns.py) — Parameterized 4-city R/N/S generator with `prereg-v1` tag + 9-path SHA-256 pre-generation guard.
  - [benchmarks/score.py](benchmarks/score.py) — Five-state threshold scorer (`pass`, `near_miss`, `trap_*`, `ambiguous`, `unmatched`).
  - [benchmarks/registry.py](benchmarks/registry.py) & [benchmarks/BURNED_REGISTRY.json](benchmarks/BURNED_REGISTRY.json) — Disjoint seed-band enforcement and 380-instance burned pilot ledger.
  - [benchmarks/rq2_rns_confirmatory/](benchmarks/rq2_rns_confirmatory/) — Sealed post-`prereg-v1` 300-instance `manifest.json` and 120-case `anchor_subset_40.json`.
- **Colab Serving & Operational Guardrails**:
  - [colab/serve_model_local.sh](colab/serve_model_local.sh) & [colab/tool_chat_template_gemma4.jinja](colab/tool_chat_template_gemma4.jinja) — Pinned vLLM G4 server and SHA-verified Gemma-4 tool chat template.
  - [colab/watchdog_vllm.sh](colab/watchdog_vllm.sh) — External `/v1/models` tunnel health watchdog preventing `transport_error` queue drain on SSH drops.
- **Pre-Registration, Specifications & Documentation**:
  - [docs/PREREG_V1.md](docs/PREREG_V1.md) — Frozen `prereg-v1` specification and post-B4 pilot record.
  - [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md) — Pre-registration deviations, E3 P1/P6 disclosures, `prereg-v1` temporal witness, and pre-Stage-6 operational rules.
  - [docs/RQ2_SPEC_V0.md](docs/RQ2_SPEC_V0.md) & [docs/E3_PLAN_V1.md](docs/E3_PLAN_V1.md) — Pre-E3 frozen capsule/tool specification and E3 fork rules.
  - [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) — Full NeurIPS 2027 E&D research plan, compute budget, and post-Stage-6 RQ1/V2.1 backlog.
  - [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Complete empirical ledger from Phase-2 Vienna pilots (`62` ablation + `54` `evo_v1` runs; interactive viewer in [docs/evolution_report.html](docs/evolution_report.html)) through E1–E4, E3 Stage 1, and RQ2 Pilot v0/v1/v2.
  - [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md) — Practical `fish`-shell reference for `colab` CLI, `vllm` G4 serving, dual-GPU tunnels, `mihomo` egress checks, Podman, Vertex AI, and `gemini-api`.
  - [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md), [docs/FREEHAND_NOTES.md](docs/FREEHAND_NOTES.md), [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md).
  - [docs/learning-notes/](docs/learning-notes/) — Accessible Chinese ELI15 stage-by-stage research notes:
    - [stage-01-e3-plan-a-and-rq2-pilot-v0.md](docs/learning-notes/stage-01-e3-plan-a-and-rq2-pilot-v0.md)
    - [stage-02-pilot-calibration-and-model2.md](docs/learning-notes/stage-02-pilot-calibration-and-model2.md)
    - [stage-03-dual-model-pilot-retry-and-gemma4.md](docs/learning-notes/stage-03-dual-model-pilot-retry-and-gemma4.md)
    - [stage-04-rs-v2-qwen4-15of15-and-gemma4.md](docs/learning-notes/stage-04-rs-v2-qwen4-15of15-and-gemma4.md)
    - [stage-05-opus-gate-and-prereg-v1.md](docs/learning-notes/stage-05-opus-gate-and-prereg-v1.md)

---

## Quick Start (`fish` shell)

See [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md) for full Colab G4 provisioning, SSH proxy-mode port forwarding, and watchdog recipes.

```fish
# 1. Run all 7 local regression & integrity test suites (Nix GIS Python)
set -gx NIX_GIS_PY /nix/store/hpmkh1724akn227hdb88g842kjqsdzh9-python3-3.14.10-env/bin/python3
for t in tests/test_scorer.py tests/test_rq2_tools.py tests/test_rq2_runner.py \
         tests/test_rq2_confirmatory.py tests/test_evolve_clean.py \
         tests/test_e3_decision.py tests/test_podman_sandbox.py
    timeout 120 $NIX_GIS_PY $t; or break
end

# 2. Verify code-integrity provenance against frozen prereg-v1 SHAs
$NIX_GIS_PY -c "import run_rq2_confirmatory as r; p = r.collect_code_integrity_provenance(); print('dirty=', p['git_dirty'], 'frozen=', len(p['frozen_file_shas']))"

# 3. Launch Stage 6 confirmatory cell over forwarded Colab G4 vLLM (:18000) with Podman 4 GB + watchdog
set -gx GEO_RSI_SANDBOX_MODE podman
set -gx GEO_RSI_OCI_IMAGE localhost/geo-rsi-sandbox:v1
set -gx GEO_RSI_API_KEY (cat .work/g4_api_key)

$NIX_GIS_PY run_rq2_confirmatory.py \
    --profile qwen4 --families R --workers 12 \
    --api-base-url http://127.0.0.1:18000/v1/chat/completions --api-style vllm &
set -l RUNNER_PID $last_pid
bash colab/watchdog_vllm.sh --url http://127.0.0.1:18000/v1/models --pid $RUNNER_PID
```

## License

MIT License — see [LICENSE](LICENSE).
