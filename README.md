# geo-rsi-infra

**Immutable OCI-sandboxed evaluation kernel, pre-registered causal mechanism harness, and executable geospatial benchmark infrastructure (NeurIPS 2027 Evaluations & Datasets Track).**

> Continuation of [Konakonai/meta-rsi](https://github.com/Konakonai/meta-rsi). `geo-rsi-infra` separates an **immutable, OS/OCI-sandboxed evaluation kernel** from a **mutable agent policy and domain-tool layer** to study the **frontier-to-deployable-30B silent-convention gap** and test two questions on code-verifiable geospatial workflows:
> 1. **Confirmatory RQ2 (Primary under Plan A, frozen at `prereg-v1.1` & completed at `3,600 / 3,600` rollouts)**: Under strict byte-level procedural knowledge alignment ($K_f$), does encapsulating domain conventions in non-oracle executable tools (`a7_active`) close the 30B open-weight reliability gap with non-inferior accuracy and lower token cost relative to system-prompt prose (`a5_passive_ksys`) and tool-stdout prose (`a6_passive_kstdout`) across heterogeneous open-weight models?
> 2. **Descriptive Benchmark & RQ1 Evolution Diagnostics**: How do deployable ~30B open-weight models compare against late-2026 frontier models under five-state calibrated trap attribution (`pass`, `near_miss`, `trap_*`, `ambiguous`, `unmatched`), and how do prompt-only vs. tool-building RSI loops behave under cross-city and same-city selection controls?

---

## Current Project Snapshot (`2026-12-17`)

| Milestone | Status | Verified Artifact / Commit / Tag |
| --- | --- | --- |
| **E3 Stage-1 Fork Pilot** | **Locked Plan A** (`STOP_FUTILITY -> PLAN_A`, 1,170 rollouts; `evolve-tools +2.78 pp`, `evolve-prompt -16.66 pp` raw / `-12.50 pp` P1-imputed) | [results/e3_stage1_plan_a/](results/e3_stage1_plan_a/), [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md) §1 (`b134ff1`) |
| **RQ2 Pre-Registration Pilots** | **Complete** (Pilot v0 `264` + Retry v1 `624` + Retry v2 `364` = `1,252` rollouts; `380` burned pilot instances; Model 2 locked to `gemma-4-26B-A4B` at `80.4 rph` after `Muse-30B` failed §4.4 at `27.8 rph`) | [results/rq2_pilot_v0_qwen4/](results/rq2_pilot_v0_qwen4/), [results/rq2_pilot_retry_v1/](results/rq2_pilot_retry_v1/), [results/rq2_pilot_retry_v2/](results/rq2_pilot_retry_v2/) |
| **Pre-Tag Audit & Freeze** | **`APPROVE_PREREG_V1`** (`opus-gate` / Claude Opus 5.5); `prereg-v1` tagged prior to generating 300 sealed `7000–7299` instances (`df450f9`); pre-data `prereg-v1.1` (`f50a6a8`) raised solely `http_timeout_s: 180s -> 360s` at `0/3,600` | [docs/PREREG_V1.md](docs/PREREG_V1.md) (`prereg-v1` `2d0ad41`, `prereg-v1.1` `f50a6a8`) |
| **Stage 6 Confirmatory RQ2** | **COMPLETE (`3,600 / 3,600` rollouts, `0` `transport_error`s, `319.22 CU` spent, `445.73 CU` remaining)**: **All 4 confirmatory hypotheses rejected at $p < 10^{-16}$** (`H1 +17.67 pp`, `H2 -52.18%` completion tokens = Pareto dominance, `H3 +41.50 pp`, `H4 +23.83 pp`) | [results/rq2_confirmatory/confirmatory_report.json](results/rq2_confirmatory/confirmatory_report.json) (`8c2d4ad`) |
| **Stage 7 Frontier Calibration** | **COMPLETE (`gemini-4-neon` AI Studio Flex `pilot12` + `bare36`, 45 runs, `$11.42` total; Colab `445.73 CU` untouched)**: `a1_bare` scores **`30/36 = 83.3%`** (`R 12/12`, `S 12/12`, `N 6/12` `near_miss`, **`0/36` `trap_*`**) vs. matched `qwen4` **`19.4%`** (`17` traps) & `gemma4` **`8.3%`** (`18` traps), calibrating `R/N/S` as a **frontier-to-30B silent-failure gap & carrier testbed** | [results/rq2_gemini_ceiling/](results/rq2_gemini_ceiling/), [run_rq2_gemini_ceiling.py](run_rq2_gemini_ceiling.py) |
| **Post-Stage-6 Prep & Dual Ledger** | **Complete** (P2/P5/P10 `evolve.py` health guard & `gen_v2_hard8.py` fixes at `3eb5429`; P9 post-prereg burned ledger indexes all `300` confirmatory cases -> `680` protected instances; `2027-01-15` `GISAgentBench` practitioner-sourcing gate active) | [benchmarks/BURNED_REGISTRY_POSTPREG.json](benchmarks/BURNED_REGISTRY_POSTPREG.json), [tests/test_post_stage6_prep.py](tests/test_post_stage6_prep.py) |

---

## Confirmatory RQ2 Headline Results (`3,600 / 3,600` Rollouts) & Stage 7 Frontier Context

Evaluated across **6 equal-weight cells** (`3` families `R, N, S` × `100` sealed instances `7000–7299` × `2` self-hosted open-weight models `Qwen/Qwen4-35B-A3B-FP8` & `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` on Colab G4 + local rootless Podman `4 GB` OCI sandbox) under Bretz et al. (2009) graphical weighted Holm (one-sided $\alpha = 0.025$):

| Hypothesis | Estimand | Pooled Estimate (95% CI) | Clustered SE / Wald $z$ | One-Sided $p$ | Confirmatory Verdict |
| --- | --- | --- | --- | ---: | :---: |
| **H1** (Primary NI, $\delta = 7.5\text{ pp}$) | `a7_active - a5_passive_ksys > -0.075` | **`+17.67 pp`** (`[+12.89, +22.44] pp`) | `2.44 pp` / `z = 10.33` | `< 1e-16` | **Rejected (`H1` holds)** |
| **H2** (Gated `H1 -> H2`, Tokens) | Completion-token GMR `a7 / a5 < 1` | **GMR `0.4782` (`-52.18%`)** (`[0.4545, 0.5032]`) | `SE(log) = 0.0260` / `z = 28.38` | `< 1e-16` | **Rejected (Pareto dominance)** |
| **H3** (Knowledge / M2 Guard) | `a5_passive_ksys - a4_passive > 0` | **`+41.50 pp`** (`[+37.00, +46.00] pp`) | `2.30 pp` / `z = 18.07` | `< 1e-16` | **Rejected (`H3` holds)** |
| **H4** (Same-Channel Carrier) | `a7_active - a6_passive_kstdout > 0` | **`+23.83 pp`** (`[+19.24, +28.42] pp`) | `2.34 pp` / `z = 10.18` | `< 1e-16` | **Rejected (`H4` holds)** |

- **Construct-Validity Anchors (`N = 240` interleaved runs/arm across 120 stratified cases)**:
  - **Packed Unreadable Executable (`a7_opaque`)**: **`79.6%`** (`191/240`) vs. **`77.1%`** on `a7_active` (`+2.5 pp`), demonstrating that accuracy gains derive from executing encapsulated logic rather than inspecting `.py` source code.
  - **Placebo 2nd Tool (`a4_decoy`)**: **`17.1%`** vs. **`20.4%`** on `a4_passive` (`-3.3 pp`; `a1_bare = 16.2%`, `a2_ksys_only = 52.5%`), ruling out 2-tool prompt/workspace surface artifacts.
  - **Robustness**: All 4 hypotheses remain rejected at $p < 10^{-16}$ under $\delta = 5.0\text{ pp}$ (`z = 9.31`), `itt_transport_missing_as_fail` (identical: `0` transport errors), `wall_timeout_as_missing` (`H1 = +17.24 pp, z = 9.19`; `H2` GMR `0.4882`), and all 6 `leave_one_cell_out_H1` drops (`+14.00 pp` to `+21.33 pp`, `z >= 8.12`); Pigeot 3-arm retention is **`142.6%`** (`95% CI [129.1%, 159.3%]`).
- **Family-Level Boundary Condition & Hybrid Recovery (`a8_active_ksys = 88.8%`)**:
  - On high-boilerplate formats (**N** OSM routing & **S** GTFS schedules), voluntary `a7` tool invocation was **`100.0%` (`400/400`)**, lifting pass rates by **`+24.0` to `+56.0 pp`** over `a5` while cutting completion tokens by **`53.7%` to `79.5%`**.
  - On low-friction GeoTIFF rasters (**R** radiometry), **`31%` of `qwen4` and `62%` of `gemma4` runs voluntarily skipped `radiometry.py`** and hand-wrote `rasterio` math without `K_R`, yielding `a7 - a5 = -22.0 pp` (`qwen4`) and `-24.0 pp` (`gemma4`); descriptively, `R` tool callers passed **`81.2%` (`56/69`)** and **`84.2%` (`32/38`)** vs. **`35.5%`** and **`12.9%`** among non-callers, and pairing system-prompt $K_f$ with the active tool (`a8_active_ksys`) recovered `R` to **`82.5%` / `80.0%`** (**`88.8%`** pooled across all 6 cells).
- **Frontier Ceiling Context (`gemini-4-neon` `bare36`, `30/36 = 83.3%`, `0/36` `trap_*`)**:
  - On a stratified 36-case `a1_bare` subset (`12/family`, `3/3/3/3` city balance), `gemini-4-neon` solved **`12/12` `R`** (100% dynamic XML/MTL parsing), **`12/12` `S`**, and **`6/12` `N`** (`6` `near_miss`es with `104/120` targets exact to `0.0 m`, counterfactually resolved `6/6 -> 0.00 m` under `K_N`'s closed way-filter tags vs. OSM `vehicle=*` / `permit` / `parking_aisle`; `$0.49/run` avg on `N`, reduced 4× to `$0.125` under `a7_active` in `pilot12`).
  - Accordingly, `R/N/S` is positioned **not** as an unsolved frontier benchmark, but as a clean **frontier-to-deployable-30B silent-convention gap (`83.3%` vs. `8.3%–19.4%` bare)** where non-oracle executable tools bring ~30B open-weight models to frontier-comparable accuracy (`93%–97%` on `N`/`S`, `80%–89%` with `a8` on `R`) at lower token cost.

---

## Public GIS Benchmark Landscape & Sandbox Isolation

| Benchmark | Audit / Landscape Status | Concrete Finding & Orthogonal Gap |
| --- | --- | --- |
| **GISAgentBench** (`arXiv:2608.01645`) | 349 practitioner tasks, deterministic tolerance file scoring (release expected late Dec 2026 / early Jan 2027) | Note: its Aug 2026 `32.7%` SOTA was measured on mid-2026 pre-Gemini-4 models (Gemini 3.1 Pro era) and is **not** assumed frontier-proof under late-2026/2027 models; tracked under our **`2027-01-15` dual-track gate** strictly as an **independent practitioner task source for 30B open-weight RQ1** ([docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)), complementary to our 5-state trap attribution, `valid_*` invariance filtering, and $K_f$-aligned RQ2 causal decomposition. |
| **ScienceAgentBench (GIS)** | ~89% VLM-graded | 24/27 GIS tasks in `verified` are PNG plotting tasks judged by GPT-4o VLM; 3 numeric tasks ([docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md)). |
| **GABench** | ~93% VLM-graded | 53/57 tasks rely on visual VLM judging. |
| **GeoNatureAgent** | Saturated (>94%) & scorer defects | Audit of the authors' Claude Opus 5.5 log (`58/103`): **39/45 failures are scorer bugs** (17 regex table misses, 14 round-cap misses, 6 non-ASCII accent misses, 2 synonym misses). |
| **Earth-Bench** | Multiple-choice + cached outputs | Evaluates A–F multiple-choice over pre-cached tool outputs (`model_results.csv`), not live Python execution. |

### OS & OCI Sandbox Hardening ([eval_kernel.py](eval_kernel.py), [sandbox_podman.py](sandbox_podman.py), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))

```mermaid
flowchart LR
    subgraph Frozen["Immutable Evaluation Kernel (eval_kernel.py + sandbox_podman.py)"]
        LLM["Host httpx.Client\n(360s HTTP timeout, key outside container)"]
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

---

## Repository Map

- **Core Confirmatory Execution & Analysis (Frozen at `prereg-v1.1`)**:
  - [eval_kernel.py](eval_kernel.py) — Immutable evaluation loop (`context_overflow` vs. `transport_error`, `http_timeout_s = 360.0`, `cmd_timeout_s = 180`, `max_attempt_seconds = 900.0`).
  - [sandbox_podman.py](sandbox_podman.py) — Per-attempt rootless Podman 4 GB OCI sandbox (`localhost/geo-rsi-sandbox:v1`, per-step `/proc` `PID > 1` `SIGKILL` reaper).
  - [policy.py](policy.py) — Base system prompt and head/tail observation truncation (`3500 + 3500` chars).
  - [tools_rq2/](tools_rq2/) — Frozen knowledge capsules (`capsules.py`), active non-oracle tools (`radiometry.py`, `osm_graph.py`, `gtfs_service.py`, backup `deaccumulate.py`), and construct-validity anchors (`opaque_pack.py`, `decoy_stats.py`).
  - [rq2_runner.py](rq2_runner.py) — 9-arm RQ2 policy builder and comment-safe trajectory mechanism annotator (`annotate_trajectory_v2`).
  - [run_rq2_confirmatory.py](run_rq2_confirmatory.py) — Frozen 40-instance stratified anchor selector, interleaved 9-arm block scheduler, and 18-file SHA-256 provenance guard.
  - [analyze_rq2_confirmatory.py](analyze_rq2_confirmatory.py) — Clustered Wald inference, Bretz graphical weighted Holm, missingness sensitivity, and leave-one-cell-out analysis.
- **Frontier Ceiling Runner, Evolution & Benchmarks**:
  - [run_rq2_gemini_ceiling.py](run_rq2_gemini_ceiling.py) & [tests/test_gemini_ceiling.py](tests/test_gemini_ceiling.py) — Standalone Google AI Studio Interactions v1 (`gemini-4-neon`, `service_tier="flex"`) frontier calibration runner (`pilot12`, `bare36`, hard USD fuse).
  - [evolve.py](evolve.py) & [run_e3_stage.py](run_e3_stage.py) — Controlled `evolve-tools` vs. `evolve-prompt` RSI loop with P2 transport-dropout guards and P5 same-city/cross-city split support ([tests/test_post_stage6_prep.py](tests/test_post_stage6_prep.py)).
  - [benchmarks/gen_rq2_rns.py](benchmarks/gen_rq2_rns.py), [benchmarks/score.py](benchmarks/score.py), [benchmarks/registry.py](benchmarks/registry.py) — Parameterized 4-city generator, 5-state threshold scorer, and zero-overlap enforcer.
  - [benchmarks/BURNED_REGISTRY.json](benchmarks/BURNED_REGISTRY.json) & [benchmarks/BURNED_REGISTRY_POSTPREG.json](benchmarks/BURNED_REGISTRY_POSTPREG.json) — Frozen 380-instance pilot ledger + 300-instance post-confirmatory ledger (`680` protected instances total).
  - [results/rq2_confirmatory/](results/rq2_confirmatory/) & [results/rq2_gemini_ceiling/](results/rq2_gemini_ceiling/) — Reproducible Stage-6 confirmatory records (`confirmatory_report.json`) and Stage-7 `gemini-4-neon` `bare36` summary.
- **Colab Serving, Specifications & Learning Notes**:
  - [colab/serve_model_local.sh](colab/serve_model_local.sh), [colab/tool_chat_template_gemma4.jinja](colab/tool_chat_template_gemma4.jinja), [colab/watchdog_vllm.sh](colab/watchdog_vllm.sh) — Pinned vLLM G4 server, Gemma-4 template, and `/v1/models` tunnel watchdog.
  - [docs/PREREG_V1.md](docs/PREREG_V1.md), [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md), [docs/RQ2_SPEC_V0.md](docs/RQ2_SPEC_V0.md), [docs/E3_PLAN_V1.md](docs/E3_PLAN_V1.md) — Pre-registration contract and live deviation/completion log.
  - [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md).
  - [docs/learning-notes/](docs/learning-notes/) — Chinese ELI15 stage-by-stage research notes:
    - [stage-01-e3-plan-a-and-rq2-pilot-v0.md](docs/learning-notes/stage-01-e3-plan-a-and-rq2-pilot-v0.md)
    - [stage-02-pilot-calibration-and-model2.md](docs/learning-notes/stage-02-pilot-calibration-and-model2.md)
    - [stage-03-dual-model-pilot-retry-and-gemma4.md](docs/learning-notes/stage-03-dual-model-pilot-retry-and-gemma4.md)
    - [stage-04-rs-v2-qwen4-15of15-and-gemma4.md](docs/learning-notes/stage-04-rs-v2-qwen4-15of15-and-gemma4.md)
    - [stage-05-opus-gate-and-prereg-v1.md](docs/learning-notes/stage-05-opus-gate-and-prereg-v1.md)
    - [stage-06-confirmatory-rq2-unblinded.md](docs/learning-notes/stage-06-confirmatory-rq2-unblinded.md)
    - [stage-07-gemini4-neon-bare36-probe.md](docs/learning-notes/stage-07-gemini4-neon-bare36-probe.md)

---

## Quick Start (`fish` shell)

See [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md) for Colab G4 provisioning, warm-VM model hot-swap, SSH proxy-mode port forwarding, and watchdog recipes.

```fish
# 1. Run all 9 local regression & integrity test suites (Nix GIS Python)
set -gx NIX_GIS_PY /nix/store/hpmkh1724akn227hdb88g842kjqsdzh9-python3-3.14.10-env/bin/python3
for t in tests/test_scorer.py tests/test_rq2_tools.py tests/test_rq2_runner.py \
         tests/test_rq2_confirmatory.py tests/test_evolve_clean.py \
         tests/test_e3_decision.py tests/test_podman_sandbox.py \
         tests/test_post_stage6_prep.py tests/test_gemini_ceiling.py
    timeout 120 $NIX_GIS_PY $t; or break
end

# 2. Reproduce the unblinded Stage-6 confirmatory statistical report directly from archived records
$NIX_GIS_PY run_rq2_confirmatory.py --out-root results/rq2_confirmatory --analyze-confirmatory
```

## License

MIT License — see [LICENSE](LICENSE).
