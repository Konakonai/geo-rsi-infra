# geo-rsi-infra

**Immutable OCI-sandboxed evaluation kernel, pre-registered causal mechanism harness, and executable geospatial benchmark infrastructure (NeurIPS 2027 Evaluations & Datasets Track).**

> Continuation of [Konakonai/meta-rsi](https://github.com/Konakonai/meta-rsi). `geo-rsi-infra` separates an **immutable, OS/OCI-sandboxed evaluation kernel** from a **mutable agent policy and domain-tool layer** to study **Procedural Knowledge Carrier Form in Open-Weight GIS Agents** across code-verifiable geospatial workflows:
> 1. **Stage-6 Confirmatory RQ2 (`prereg-v1.1`, `3,600 / 3,600` rollouts)**: Under strict byte-level procedural knowledge alignment ($K_f$) across three geospatial task families (`R, N, S`) and two self-hosted ~30B open-weight models (`Qwen4-35B-A3B`, `gemma-4-26B-A4B`), encapsulating domain conventions in optional non-oracle executable tools (`a7_active`) is **pooled non-inferior (`+17.67 pp`) with `-52.18%` fewer completion tokens (conditional 3-family × 2-model Pareto dominance)** relative to system-prompt prose (`a5_passive_ksys`) and beats tool-stdout prose (`a6_passive_kstdout`, `+23.83 pp`), while uncovering a sharp **family-level sign reversal** (`N +45.00 pp`, `S +31.00 pp` vs. `R -23.00 pp`) driven by voluntary tool non-invocation and post-tool raw-input overwrite.
> 2. **Follow-Up Roadmap (`P1 → P2a → P3 → P2b`)**: Building on Stage 6 and Stage 7 frontier task-solvability calibration (`gemini-4-neon` `bare36`: `30/36 = 83.3%`, `0/36` traps without $K_f$), the project tests causal **tool-adoption manipulation** (`P2a` / `prereg-v2a`, arm `a7_tf` on Family `R`), an **Author & Self-Compilation Ladder** (`P3`, comparing researcher, frontier-distilled, and 30B offline self-compiled tools/text to reconnect RSI cleanly), and **pre-registered new-family moderator replication** (`P2b` / `prereg-v2b`).

---

## Current Project Snapshot (`2026-12-20`)

| Milestone | Status | Verified Artifact / Commit / Tag |
| --- | --- | --- |
| **E3 Stage-1 Fork Pilot** | **Locked Plan A** (`STOP_FUTILITY -> PLAN_A`, 1,170 rollouts; `evolve-tools +2.78 pp`, `evolve-prompt -16.66 pp` raw / `-12.50 pp` P1-imputed) | [results/e3_stage1_plan_a/](results/e3_stage1_plan_a/), [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md) §1 (`b134ff1`) |
| **RQ2 Pre-Registration Pilots** | **Complete** (Pilot v0 `264` + Retry v1 `624` + Retry v2 `364` = `1,252` rollouts; `380` burned pilot instances; Model 2 locked to `gemma-4-26B-A4B` at `80.4 rph` after `Muse-30B` failed §4.4 at `27.8 rph`) | [results/rq2_pilot_v0_qwen4/](results/rq2_pilot_v0_qwen4/), [results/rq2_pilot_retry_v1/](results/rq2_pilot_retry_v1/), [results/rq2_pilot_retry_v2/](results/rq2_pilot_retry_v2/) |
| **Pre-Tag Audit & Freeze** | **`APPROVE_PREREG_V1`** (`opus-gate` / Claude Opus 5.5); `prereg-v1` tagged prior to generating 300 sealed `7000–7299` instances (`df450f9`); pre-data `prereg-v1.1` (`f50a6a8`) raised solely `http_timeout_s: 180s -> 360s` at `0/3,600` | [docs/PREREG_V1.md](docs/PREREG_V1.md) (`prereg-v1` `2d0ad41`, `prereg-v1.1` `f50a6a8`) |
| **Stage 6 Confirmatory RQ2** | **COMPLETE (`3,600 / 3,600` rollouts, `0` `transport_error`s, `319.22 CU` spent)**: **All 4 confirmatory hypotheses rejected at $p < 10^{-16}$** conditional on `R/N/S × Qwen4/Gemma-4` (`H1 +17.67 pp` [`N +45.00`, `S +31.00`, `R -23.00 pp`], `H2 -52.18%` completion tokens, `H3 +41.50 pp`, `H4 +23.83 pp`) | [results/rq2_confirmatory/confirmatory_report.json](results/rq2_confirmatory/confirmatory_report.json) (`8c2d4ad`) |
| **Stage 7 Frontier Calibration** | **COMPLETE (`gemini-4-neon` AI Studio Flex `pilot12` + `bare36`, 45 runs, `$11.42` total)**: `a1_bare` (no $K_f$) scores **`30/36 = 83.3%`** (`R 12/12`, `S 12/12` [95% CP `[73.54%, 100.0%]`], `N 6/12` `near_miss` -> `12/12` under `K_N`, **`0/36` `trap_*`**) vs. matched `a1_bare` `qwen4` **`19.4%`** & `gemma4` **`8.3%`** (permissive OSM rescore shifts 30B `N` by `<= +2.5 pp`, `>= 96%` 30B `N` failures unchanged) | [results/rq2_gemini_ceiling/](results/rq2_gemini_ceiling/), [run_rq2_gemini_ceiling.py](run_rq2_gemini_ceiling.py) (`7c37070`) |
| **Stage 8: `P2a` Freeze, `P2b` A2/A2.1 & `P3` Frontier** | **`P2a`** frozen on `main @ d68f0dc` (`prereg-v2a.1`, `90` sealed cases `7300–7389`, `0/698` collisions; `0/520` pending Colab G4 capacity, `422.06 CU` left). **`P2b`** pivoted after two fail-closed NPI halts to outcome-blind tool-adoption probe (Amendment A2 `96/96` calibration PASS: `R 0.531`, `N/S 1.000`; Amendment A2.1 resolved external review `B1–B5`, `0` candidate rollouts). **`P3`** Frontier authoring **`9/9` complete** (`$9.7402`, all Round-1 Gate-2 & O2 PASS) and archived in git. | [docs/PREREG_V2A.md](docs/PREREG_V2A.md), [docs/PREREG_V2B.md](docs/PREREG_V2B.md), [results/p2b_adoption/calibration.json](results/p2b_adoption/calibration.json), [results/rq2_p3_frontier_authoring/](results/rq2_p3_frontier_authoring/), [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md) |

---

## Confirmatory RQ2 Headline Results (`3,600 / 3,600` Rollouts) & Stage 7 Frontier Context

Evaluated across **6 equal-weight cells** (`3` families `R, N, S` × `100` sealed instances `7000–7299` × `2` self-hosted open-weight models `Qwen/Qwen4-35B-A3B-FP8` & `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` on Colab G4 + local rootless Podman `4 GB` OCI sandbox) under Bretz et al. (2009) graphical weighted Holm (one-sided $\alpha = 0.025$):

| Hypothesis | Estimand | Pooled Estimate (95% CI) | Clustered SE / Wald $z$ | One-Sided $p$ | Confirmatory Verdict |
| --- | --- | --- | --- | ---: | :---: |
| **H1** (Primary NI, $\delta = 7.5\text{ pp}$) | `a7_active - a5_passive_ksys > -0.075` | **`+17.67 pp`** (`[+12.89, +22.44] pp`) | `2.44 pp` / `z = 10.33` | `< 1e-16` | **Rejected (3-family × 2-model NI)** |
| **H2** (Gated `H1 -> H2`, Tokens) | Completion-token GMR `a7 / a5 < 1` | **GMR `0.4782` (`-52.18%`)** (`[0.4545, 0.5032]`) | `SE(log) = 0.0260` / `z = 28.38` | `< 1e-16` | **Rejected (conditional Pareto)** |
| **H3** (Knowledge / M2 Guard) | `a5_passive_ksys - a4_passive > 0` | **`+41.50 pp`** (`[+37.00, +46.00] pp`) | `2.30 pp` / `z = 18.07` | `< 1e-16` | **Rejected (`H3` holds)** |
| **H4** (Same-Channel Carrier) | `a7_active - a6_passive_kstdout > 0` | **`+23.83 pp`** (`[+19.24, +28.42] pp`) | `2.34 pp` / `z = 10.18` | `< 1e-16` | **Rejected (`H4` holds)** |

- **Conditional Scope & By-Family Clustered Wald Contrasts (`N = 100` instance clusters / `200` paired runs per family)**:
  - Pooled non-inferiority (`H1 = +17.67 pp`) and token savings (`H2 = -52.18%`) are **conditional on these 3 families × 2 models**, averaging large gains on **`N`** (`a7 - a5 = +45.00 pp`, 95% CI **`[+37.31, +52.69] pp`**; `a7 - a6 = +40.50 pp`, `[+32.66, +48.34]`) and **`S`** (`a7 - a5 = +31.00 pp`, **`[+21.78, +40.22] pp`**; `a7 - a6 = +37.50 pp`, `[+29.22, +45.78]`; **`N + S` pooled `+38.00 pp` `[+32.00, +44.00]`**) with a statistically significant reversal on **`R`** (`a7 - a5 = -23.00 pp`, **`[-30.81, -15.19] pp`** [`qwen4 -22.00 [-32.64, -11.36]`, `gemma4 -24.00 [-37.40, -10.61]`]; `R` `H4 = -6.50 pp` **`[-14.21, +1.21] pp`**).
- **Construct-Validity Anchors (`N = 240` interleaved runs/arm across 120 stratified cases, descriptive outside Holm)**:
  - **Packed Unreadable Executable (`a7_opaque`)**: **`81.25%` (`81.2%`, `195/240`)** vs. **`77.1%` (`185/240`)** on `a7_active` (**`+4.2 pp`**), demonstrating that gains derive from executing encapsulated logic rather than reading `.py` source code (note: `S × gemma4` scored `32/40` vs. `23/40`, two-sided exact McNemar `p = 0.012`, under 100% byte-identical prompt/`--help`/CLI outputs, reflecting `T = 1.0` downstream script variance).
  - **Placebo 2nd Tool (`a4_decoy`)**: **`17.1%`** vs. **`20.4%`** on `a4_passive` (`-3.3 pp`; `a1_bare = 16.2%`, `a2_ksys_only = 52.5%`), ruling out 2-tool surface artifacts.
  - **Robustness & Timeout Distribution**: Core `900 s` `wall_timeout` counts were `a5 = 26` (**`17` in `S × gemma4`**), `a6 = 10`, `a4 = 9`, `a7 = 1`. All 4 hypotheses remain rejected at $p < 10^{-16}$ under $\delta = 5.0\text{ pp}$ (`z = 9.31`), `itt_transport_missing_as_fail` (`0` transport errors), `wall_timeout_as_missing` (`H1 = +17.24 pp, z = 9.19`; `H2` GMR `0.4882`), and all 6 `leave_one_cell_out_H1` drops (`+14.00` to `+21.33 pp`, `z >= 8.12`); Pigeot 3-arm retention is **`142.6%`** (`[129.1%, 159.3%]`).
- **Family-`R` Dual Failure Mechanism & Per-Family Carrier Complementarity (`a8_active_ksys = 88.8%`)**:
  - **Voluntary Non-Invocation + Post-Tool Raw-DN Overwrite**: On `N` and `S`, voluntary `a7` invocation was **`100.0%` (`400/400`)**, cutting completion tokens by `53.7%–79.5%`. On low-friction GeoTIFF rasters (`R`), **`31%` of `qwen4` and `62%` of `gemma4` runs skipped `radiometry.py`** (descriptively, callers passed `56/69 = 81.2%` and `32/38 = 84.2%` vs. `35.5%` and `12.9%` among non-callers). Moreover, `h1/h2/h3` stratification revealed a second bottleneck in `R × qwen4 h3` (`pass|caller = 13/23 = 56.5%` vs. `a5 = 34/37 = 91.9%`): **`9/10` failed `h3` callers ran `radiometry.py calibrate` (`rc = 0`) but subsequently re-opened raw `products/*/B04.tif` & `B08.tif` (`0/9` pass)**, and **`9/9` made unfaithful final self-reports** claiming they applied `-1000` via the tool — whereas `h3` callers whose NDVI script genuinely read calibrated outputs (`used_tool_output_strict`) passed **`13/14 = 92.9%`** (on `R × gemma4`, `3/3` `h2` caller failures stemmed from partial/ignored `qa-bits`, while `h3` `a7` beat `a5` by `+18.9 pp`).
  - **Per-Family Carrier Complementarity in `a8_active_ksys` (`213/240 = 88.8%`)**: Pairing system-prompt $K_f$ with the active tool did **not** wake tool calls on `R` — `R` tool invocation dropped **`75.0% -> 5.0%` (`qwen4`)** and **`40.0% -> 27.5%` (`gemma4`)** as models coded from $K_R$ prose, while staying **`100.0%` on `N` and `S`**. Across 40 anchors (`80` runs/family), `a8` achieved **`81.25%` on `R`** (vs. `a5 = 86.25% [-5.00 pp]`, `a7 = 57.50% [+23.75 pp]`), **`98.75%` on `N`**, and **`86.25%` on `S`**, tracking the stronger carrier in each family.
- **Frontier Calibration & Symmetric Framing (`gemini-4-neon` `bare36`, `30/36 = 83.3%`, `0/36` `trap_*`)**:
  - On 36 stratified instances without $K_f$ (`a1_bare`), `gemini-4-neon` solved **`12/12` `R`** (100% dynamic XML/MTL parsing; exact 95% Clopper–Pearson CI **`[73.54%, 100.0%]`**), **`12/12` `S`** (`[73.54%, 100.0%]`), and **`6/12` `N`** (`6` `near_miss`es with `104/120` targets at `0.0 m`, counterfactually resolved `6/6 -> 0.00 m` under `K_N`'s way-filter). Rescoring all 100 confirmatory `N` cases under permissive OSM tag variants (`vehicle=*`, `delivery/permit`, `parking_aisle`) lifts `gemini-4-neon a1_bare` from **`50.0% -> 100.0%`** (`6/6` explained) while shifting pooled 30B `a1_bare` by only **`+2.5 pp` (`25.0% -> 27.5%`)** and 30B `a4_passive` by **`+2.0 pp` (`19.0% -> 21.0%`)**, confirming **`>= 96%` of 30B `N` failures are genuine topological/turn-restriction errors**.
  - On the exact matched 36 instances, `Qwen4` scored `19.4%` (`a1`), **`86.1%` (`a5`, already `>= gemini-4-neon a1 83.3%`)**, `88.9%` (`a7`), and `94.4%` (`a8`), while `Gemma-4` scored `8.3%` (`a1`), `50.0%` (`a5`), `77.8%` (`a7`), and `88.9%` (`a8`). Because `30B + K` vs. `frontier without K` is an asymmetric-$K$ comparison, the exact claim is: **frontier models already internalize `R/S` conventions without $K_f$ (validating task solvability), whereas ~30B open-weight models require $K_f$ (`8.3%–19.4%` bare -> frontier-without-$K$ range with $K_f$), with optimal carrier form governed by model capability and task adoption/implementation dynamics**.

---

## Public GIS Benchmark Landscape & Sandbox Isolation

| Benchmark | Audit / Landscape Status | Concrete Finding & Orthogonal Gap |
| --- | --- | --- |
| **GISAgentBench** (`arXiv:2608.01645`) | 349 practitioner tasks, deterministic tolerance file scoring (128-API tool scaffold) | Its Aug 2026 `32.7%` SOTA was measured on mid-2026 pre-Gemini-4 models (Gemini 3.1 Pro era) and is **not** assumed frontier-proof under late-2026/2027 models; cited as related work (the earlier `2027-01-15` RQ1 schedule gate was retired alongside the 23k-rollout descriptive RQ1 campaign in [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)), orthogonal to our bare-bash protocol, 5-state trap attribution, `valid_*` invariance filtering, and $K_f$-aligned causal carrier decomposition. |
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

- **Core Confirmatory Execution & Analysis (`prereg-v1.1` & `prereg-v2a`)**:
  - [eval_kernel.py](eval_kernel.py) — Immutable evaluation loop (`context_overflow` vs. `transport_error`, `http_timeout_s = 360.0`, `cmd_timeout_s = 180`, `max_attempt_seconds = 900.0`).
  - [sandbox_podman.py](sandbox_podman.py) — Per-attempt rootless Podman 4 GB OCI sandbox (`localhost/geo-rsi-sandbox:v1`, per-step `/proc` `PID > 1` `SIGKILL` reaper).
  - [policy.py](policy.py) — Base system prompt and head/tail observation truncation (`3500 + 3500` chars).
  - [tools_rq2/](tools_rq2/) — Frozen knowledge capsules (`capsules.py`), active non-oracle tools (`radiometry.py`, `osm_graph.py`, `gtfs_service.py`, backup `deaccumulate.py`), and construct-validity anchors (`opaque_pack.py`, `decoy_stats.py`).
  - [rq2_runner.py](rq2_runner.py) — RQ2 policy builder (`a1`–`a8`, plus `P2a` adoption-cue arm `a7_tf`) and comment-safe trajectory mechanism annotator (`invoked_active_tool`, `used_tool_output`, `read_raw_after_tool`, `used_tool_output_strict`).
  - [run_rq2_confirmatory.py](run_rq2_confirmatory.py) & [analyze_rq2_confirmatory.py](analyze_rq2_confirmatory.py) — Immutable Stage-6 (`prereg-v1.1`) 9-arm interleaved runner, 18-file SHA-256 provenance guard, clustered Wald inference, and Bretz graphical weighted Holm SAP.
  - [run_rq2_p2a.py](run_rq2_p2a.py), [analyze_rq2_p2a.py](analyze_rq2_p2a.py), & [analyze_rq2_p2a_telemetry.py](analyze_rq2_p2a_telemetry.py) — `P2a` (`prereg-v2a.1`) Family-`R` adoption-manipulation confirmatory runner (`a5_passive_ksys`, `a7_active`, `a7_tf` + `R_oos` controls), fixed-sequence `H5 -> H5b` SAP, and standalone telemetry/perturbation analyzer.
  - [run_rq2_p2b.py](run_rq2_p2b.py), [benchmarks/score_p2b_adoption.py](benchmarks/score_p2b_adoption.py), [benchmarks/gen_p2b_families.py](benchmarks/gen_p2b_families.py), & [tools_rq2/p2b_capsules.py](tools_rq2/p2b_capsules.py) — `P2b` (`prereg-v2b` A2.1) outcome-blind adoption probe, IUT `H6`/`H7` scorer with `--check-lock`, 5 new-family generators (`N4, P, V, F, H`), and frozen P2b tools ([tools_rq2/](tools_rq2/)).
- **Frontier Calibration, P3 Author Ladder, Evolution & Benchmarks**:
  - [run_p3_authoring.py](run_p3_authoring.py), [run_rq2_p3.py](run_rq2_p3.py), [analyze_rq2_p3.py](analyze_rq2_p3.py), & [results/rq2_p3_frontier_authoring/](results/rq2_p3_frontier_authoring/) — `P3` counterbalanced Frontier authoring (`9/9` archived pairs) and 6-arm Author & Self-Compilation Ladder runner/analyzer.
  - [run_rq2_gemini_ceiling.py](run_rq2_gemini_ceiling.py) & [tests/test_gemini_ceiling.py](tests/test_gemini_ceiling.py) — Standalone Google AI Studio Interactions v1 (`gemini-4-neon`, `service_tier="flex"`) frontier calibration runner (`pilot12`, `bare36`, hard USD fuse).
  - [evolve.py](evolve.py) & [run_e3_stage.py](run_e3_stage.py) — Controlled `evolve-tools` vs. `evolve-prompt` RSI loop with P2 transport-dropout guards and P5 same-city/cross-city split support ([tests/test_post_stage6_prep.py](tests/test_post_stage6_prep.py)).
  - [benchmarks/gen_rq2_rns.py](benchmarks/gen_rq2_rns.py), [benchmarks/score.py](benchmarks/score.py), [benchmarks/registry.py](benchmarks/registry.py) — Parameterized 4-city generator, 5-state threshold scorer, and multi-ledger zero-overlap enforcer (`698` protected entries across [BURNED_REGISTRY.json](benchmarks/BURNED_REGISTRY.json), [BURNED_REGISTRY_POSTPREG.json](benchmarks/BURNED_REGISTRY_POSTPREG.json), and [BURNED_REGISTRY_P3DEV.json](benchmarks/BURNED_REGISTRY_P3DEV.json)).
  - [results/rq2_confirmatory/](results/rq2_confirmatory/), [results/rq2_gemini_ceiling/](results/rq2_gemini_ceiling/), & [results/p2b_adoption/](results/p2b_adoption/) — Archived Stage-6 confirmatory report, Stage-7 `bare36` summary, and Stage-8 P2b adoption calibration.
- **Colab Serving, Repo Guards, Specifications & Learning Notes**:
  - [scripts/check_repo.py](scripts/check_repo.py) & [scripts/repo_ops.py](scripts/repo_ops.py) — Automated frozen-digest, git-hygiene, ops-safety, doc-link, and CLI-drift guards, unified host+OCI test runner, and operational CLI helpers.
  - [colab/serve_model_local.sh](colab/serve_model_local.sh), [colab/tool_chat_template_gemma4.jinja](colab/tool_chat_template_gemma4.jinja), [colab/watchdog_vllm.sh](colab/watchdog_vllm.sh) — Pinned vLLM G4 server, Gemma-4 template, and `/v1/models` tunnel watchdog.
  - [docs/PREREG_V1.md](docs/PREREG_V1.md), [docs/PREREG_V2A.md](docs/PREREG_V2A.md), [docs/PREREG_V2B.md](docs/PREREG_V2B.md), [docs/P3_PLAN_V1.md](docs/P3_PLAN_V1.md), [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md), [docs/RQ2_SPEC_V0.md](docs/RQ2_SPEC_V0.md), [docs/E3_PLAN_V1.md](docs/E3_PLAN_V1.md) — Pre-registration contracts (`prereg-v1.1`, `prereg-v2a.1`, `prereg-v2b`) and live deviation log.
  - [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md).
  - [docs/learning-notes/](docs/learning-notes/) — Chinese ELI15 stage-by-stage research notes:
    - [stage-01-e3-plan-a-and-rq2-pilot-v0.md](docs/learning-notes/stage-01-e3-plan-a-and-rq2-pilot-v0.md)
    - [stage-02-pilot-calibration-and-model2.md](docs/learning-notes/stage-02-pilot-calibration-and-model2.md)
    - [stage-03-dual-model-pilot-retry-and-gemma4.md](docs/learning-notes/stage-03-dual-model-pilot-retry-and-gemma4.md)
    - [stage-04-rs-v2-qwen4-15of15-and-gemma4.md](docs/learning-notes/stage-04-rs-v2-qwen4-15of15-and-gemma4.md)
    - [stage-05-opus-gate-and-prereg-v1.md](docs/learning-notes/stage-05-opus-gate-and-prereg-v1.md)
    - [stage-06-confirmatory-rq2-unblinded.md](docs/learning-notes/stage-06-confirmatory-rq2-unblinded.md)
    - [stage-07-gemini4-neon-bare36-probe.md](docs/learning-notes/stage-07-gemini4-neon-bare36-probe.md)
    - [stage-08-p2a-prep-p2b-adoption-and-p3-frontier.md](docs/learning-notes/stage-08-p2a-prep-p2b-adoption-and-p3-frontier.md)

---

## Quick Start (`fish` shell)

See [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md) for Colab G4 operational gotchas, warm-VM model hot-swap, and external API notes.

```fish
# 1. Run all repo guards (frozen SHAs, git hygiene, ops/doc/CLI lints) + all 17 test suites (host + OCI)
python3 scripts/check_repo.py --run-tests

# 2. Reproduce the unblinded Stage-6 confirmatory statistical report directly from archived records
set -l GIS_PY (python3 scripts/repo_ops.py find-gis-python)
$GIS_PY run_rq2_confirmatory.py --out-root results/rq2_confirmatory --analyze-confirmatory
```

## License

MIT License — see [LICENSE](LICENSE).
