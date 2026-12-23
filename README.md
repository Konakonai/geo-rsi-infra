# geo-rsi-infra

**Sandboxed evaluation harness and geospatial coding benchmarks for studying how open-weight GIS agents use text instructions vs. executable tools** (NeurIPS 2027 Evaluations & Datasets Track).

Continuation of [Konakonai/meta-rsi](https://github.com/Konakonai/meta-rsi). The repo keeps a **frozen evaluation kernel** (rootless Podman OCI sandbox + offline ground-truth scorer) separate from **agent prompts and domain tools** so benchmark scoring and isolation cannot be altered during experiments.

## Core Findings & Status (`2026-12-24`)

| Stage | Result / Current State | Artifact / Ref |
| --- | --- | --- |
| **E3 Fork Pilot** | Stopped early (`1,170` runs): evolving tools from scratch without domain notes gained only `+2.78 pp`; evolving prompts dropped `-16.66 pp` raw / `-12.50 pp` imputed. Locked **Plan A**. | [results/e3_stage1_plan_a/](results/e3_stage1_plan_a/), [DEVIATIONS.md](prereg/DEVIATIONS.md) §1 |
| **Stage 1–5 Pilots & Freeze** | `1,252` pilot runs (`380` burned cases). Locked Model 2 to `gemma-4-26B-A4B` (`80.4 rph`) after `Muse-30B` ran too slowly (`27.8 rph`). Froze `prereg-v1` / `prereg-v1.1` before generating `300` test cases (`7000–7299`). | [docs/PREREG_V1.md](docs/PREREG_V1.md) (`f50a6a8`) |
| **Stage 6 Main Study** | **Complete (`3,600 / 3,600` runs, `0` transport errors, `319.22 CU`)**. Across 3 families (`R, N, S`) × 2 ~30B models (primary preregistered **strict-ITT**; archived `answer_ok` in brackets), giving the exact same reference rules as an optional CLI tool (`a7`) beat prompt text (`a5`) by **`+18.00 pp`** (`[+17.67 pp]`) while cutting output tokens by **`52.18%`**, and beat tool-printed text (`a6`) by **`+24.17 pp`** (`[+23.83 pp]`). **Exception**: `R` reversed to **`-23.00 pp`** due to non-invocation and post-tool raw-raster overwrite. | [confirmatory_report_strict_itt.json](results/rq2_confirmatory/confirmatory_report_strict_itt.json), [confirmatory_report.json](results/rq2_confirmatory/confirmatory_report.json) |
| **Stage 7 Frontier Check** | **Complete (`gemini-4-neon`, 45 runs, `$11.42`)**. Without any domain notes (`a1`), `gemini-4-neon` passed **`30/36` (`83.3%`)** with `0` domain traps (`R 12/12`, `S 12/12`, `N 6/12` — all 6 `N` misses were edge OSM road-tag conventions), vs. bare 30B baselines on the same 36 tasks (`qwen4 19.4%`, `gemma4 8.3%`). | [results/rq2_gemini_ceiling/](results/rq2_gemini_ceiling/) |
| **Stage 8 (`P2a / P2b / P3`) & Remediation (`A1–A6`, `M1–M5`, `p3-plan-v1.2`)** | **`P2a` complete (`520 / 520` runs, `0` transport errors, `37.53 CU`)**: domain-agnostic tool-first cue (`a7_tf`) beat `a7` on `R` by **`+23.75 pp`** (`[+13.29, +34.21]`, $p = 4.26 \times 10^{-6}$ strict-ITT, **H5 passed**; `0.00 pp` `R_oos` harm, `0` spurious calls), without reaching `-7.5 pp` non-inferiority vs. `a5` (**H5b `-3.125 pp`**, $p = 0.1936$ strict-ITT [`-2.50 pp` archived]; OCI perturbation replay confirms **`6/57` (`10.53%`)** causal `raw_input_only` overwrite in `a7_tf h3`, concentrated in `qwen4` `21/129` vs. `gemma4` `1/85`). **`P2b` complete (`360` pilot + `1,300 / 1,300` confirmatory runs, `0` transport errors, `125.52 CU`; disclosed: Stage 4 completed `2026-12-21 05:35 UTC` before first remote push at `18:19 UTC`)**: `P, F, H` qualified (`(L=1, G=1)`); tools beat text (`a5`) on all 3 run families (**`P +13.00 pp`**, **`F +23.00 pp`** [`+24.00 pp` archived], **`H +13.00 pp`** [`+12.00 pp` archived]; **`-51.61%`** output tokens; 6-family `R/N/S/P/F/H` random-effects mean **`+17.17 pp`**, $t_5$ 95% CI **`[-7.12, +41.45] pp`**, 95% PI **`[-47.08, +81.41] pp`**, token GMR **`0.4811 [0.3125, 0.7406]`**), while confirmatory **H7** on `F` (`a7_tf - a7 = -3.00 pp`, $p = 0.7798$ strict-ITT) was **null** because `gemma4` already ran the tool voluntarily in **`100%` (`50/50`)** of `F` and `P` runs across multi-line `\\\n` commands. **`P3` complete (`v1.1` `1,440` runs + `p3-plan-v1.2` `N-v2` clean family replacement `480` runs, `0` transport errors, `134.82 + 86.69 CU`; `15.67 CU` left)**: after pushing remote tag `p3-plan-v1.2` fixing the `v1.1` `N-h2` turn-restriction omission (`a7_H` recovered `43.8% -> 97.9%` on `N-h2`, `98.75%` overall on `N-v2`; `tool_F = 72.50%` vs. `text_F = 55.00%` on `N-v2`), the clean 120-task **`P3-v1.2` composite (`R[v1.1] + N-v2 + S[v1.1]`, `1,440` runs, strict-ITT)** closely replicated Stage 6 (**`a7_H - a5_H = +17.92 pp [+8.17, +27.66]`**, `-46.45%` output tokens); same-session frontier **`tool_F - text_F = +4.58 pp [-5.79, +14.95]`** (no statistically detectable accuracy difference; `R -15.00, N-v2 +17.50, S +11.25 pp`) while cutting output tokens **`-26.68%`** (`GMR = 0.7332 [0.6028, 0.8918]`, pooled token break-even **`k = 140 [108, 200]`** tasks, `N-v2 37`, `S 35`); ~30B `tool_SelfCompile` scored **`42.92%`** (`-15.42 pp` vs. `a5_H`, `-27.50 pp` vs. `tool_F`), with paired same-task `SC - a5_H` deficit driven by `invoked_crashed` (`-46.67 pp`), `not_invoked` (`-43.75 pp`), and `empty_0byte` (`-18.52 pp`), whereas **`invoked_ok_consumed` (`n=119`) matched `a5_H` (`-0.84 pp`, and `+17.95 pp` on `N-v2`)**. **Verification & Provenance (`M4`)**: reference rules/tools (`H`) are author-directed, LLM-drafted & author-reviewed; `P2a` 40-case & `Q3-3` audits use blinded LLM agents (`is_human_annotation=false`); zero-tool-import solvers verified **`380/380`** Stage 6/`P2a` + **`338/348`** `P2b`/`P3 v1.1` + **`46/46`** `N-v2` tasks. | [p2a_confirmatory_report_strict_itt.json](results/rq2_p2a/p2a_confirmatory_report_strict_itt.json), [p2b_confirmatory_report_strict_itt.json](results/rq2_p2b_confirmatory/p2b_confirmatory_report_strict_itt.json), [p3_v1_2_composite_report.json](results/rq2_p3_n_v2/p3_v1_2_composite_report.json), [p3_report_strict_itt.json](results/rq2_p3/p3_report_strict_itt.json), [review_remediation_report.json](results/review_remediation_report.json), [independent_reference_verification_p2b_p3.json](results/independent_reference_verification_p2b_p3.json) |

---

## Stage 6 Main Results (`3,600` Runs)

Tested on **3 families (`R, N, S`) × 100 cases (`7000–7299`) × 2 local open-weight models** (`Qwen/Qwen4-35B-A3B-FP8`, `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`) on Colab G4 + rootless Podman `4 GB` sandbox (one-sided $\alpha = 0.025$ Holm-adjusted tests):

| Hypothesis | Comparison | Pooled Strict-ITT Result (95% CI) [Archived] | One-Sided $p$ | Outcome |
| --- | --- | --- | ---: | :---: |
| **H1** (Tool vs. system prompt, margin `7.5 pp`) | `a7 - a5 > -7.5 pp` | **`+18.00 pp`** (`[+13.21, +22.79]`) [`+17.67 pp`] | `< 1e-16` | **Passed** |
| **H2** (Output tokens, gated on H1) | `a7 / a5 < 1` | **`0.4782` (`-52.18%`)** (`[0.4545, 0.5032]`) | `< 1e-16` | **Passed** |
| **H3** (Does the note help at all?) | `a5 - a4 > 0` | **`+41.00 pp`** (`[+36.49, +45.51]`) [`+41.50 pp`] | `< 1e-16` | **Passed** |
| **H4** (Executable tool vs. tool printing text) | `a7 - a6 > 0` | **`+24.17 pp`** (`[+19.59, +28.75]`) [`+23.83 pp`] | `< 1e-16` | **Passed** |

Key takeaways and limits (full per-cell tables in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) §8.6 & §8.15):

- **Results depend strongly on the task family** (6-family `R/N/S/P/F/H` strict-ITT random-effects mean **`+17.17 pp`**, $t_5$ 95% CI **`[-7.12, +41.45] pp`**, 95% new-family PI **`[-47.08, +81.41] pp`**, $I^2 = 96.95\%$, vs. consistent token GMR **`0.4811 [0.3125, 0.7406]`**):
  - **`N` (OSM road routing)**: `a7 - a5 = +45.00 pp` (`N-h1` without turn restrictions: `+8.75 pp [+1.83, +15.67]`; `N-h2` with turn restrictions: `+69.17 pp [+62.14, +76.19]`), `100%` tool use.
  - **`S` (GTFS transit & DST)**: `a7 - a5 = +32.00 pp` strict-ITT (`+31.00 pp` archived), `100%` tool use.
  - **`R` (satellite radiometry)**: `a7 - a5 = -23.00 pp` (`[-30.81, -15.19]`; `qwen4 -22.00`, `gemma4 -24.00`).
- **Why `R` reversed**:
  1. **Skipping the tool**: Because GeoTIFFs look easy to read with `rasterio`, `31%` of `qwen4` and `62%` of `gemma4` runs skipped `radiometry.py`.
  2. **Running the tool, then ignoring its output**: In `R × qwen4 h3`, `9/10` failed callers ran `radiometry.py calibrate` (`rc = 0`), then reopened raw `B04.tif`/`B08.tif` anyway (`0/9` pass) — yet `9/9` claimed in their final reply that they applied `-1000` via the tool. Callers that actually read the calibrated files passed `13/14` (`92.9%`).
- **Control arms (`240` runs/arm across `40` cases/cell, strict-ITT [archived])**:
  - **Opaque binary-packed tool (`a7_opaque`)**: **`81.25%` (`195/240`)** vs. **`77.08%` (`185/240`)** on `a7_active` — gains come from running the tool, not reading `.py` source code.
  - **Useless second tool (`a4_decoy`)**: **`16.67%` (`40/240`)** [`17.08%`] vs. **`20.42%` (`49/240`)** on `a4_passive` — merely offering a second tool does not help.
  - **Prompt + tool together (`a8_active_ksys`)**: **`87.92%` (`211/240`)** [`88.75%`]. Adding text did not make models call `radiometry.py` more on `R` (calls fell `75% -> 5%` for `qwen4`, `40% -> 27.5%` for `gemma4`); instead, `a8` kept the stronger option per family.
- **Robustness**: All four tests still pass at $p < 10^{-16}$ with a tighter `5.0 pp` margin, dropping any single model×family cell, or dropping `900 s` wall-timeout pairs (`a5 = 26` timeouts, `17` in `S × gemma4`, vs. `a7 = 1`).
- **Frontier check (`bare36`)**: On the same 36 cases without domain notes, `gemini-4-neon` scored `83.3%` (`12/12` `R` & `S`, 95% exact CI `[73.5%, 100%]`; `6/12` `N` due only to edge OSM tags). Relaxing those edge OSM tags lifts `gemini-4-neon` `N` from `50% -> 100%` but moves bare 30B models by only `+2.0–2.5 pp`, confirming `>= 96%` of 30B `N` errors are real routing/topology bugs. Note that `30B + notes` vs. `frontier without notes` is not an equal-information comparison: on these 36 cases `qwen4` already reached `86.1%` with prompt text (`a5`), while `gemma4` needed tools (`50.0%` `a5` → `77.8%–88.9%` `a7/a8`).

---

## Related GIS Benchmarks & Sandbox Architecture

| Benchmark | Finding | Difference From This Repo |
| --- | --- | --- |
| **GISAgentBench** (`arXiv:2608.01645`) | 349 tasks with deterministic file checks (128-API scaffold; Aug 2026 `32.7%` SOTA from pre-Gemini-4 era). | Cited as related work. Our work uses a single-`bash` sandbox, 5-state trap labels, and information-matched text vs. tool experiments. |
| **ScienceAgentBench (GIS)** | 24/27 GIS tasks in `verified` are PNG plots graded by a VLM; only 3 numeric tasks ([BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md)). | All tasks here are scored deterministically from output files. |
| **GABench** | 53/57 tasks rely on VLM visual grading. | Same as above. |
| **GeoNatureAgent** | Audit of the authors' Claude Opus 5.5 log (`58/103`): 39/45 failures are scorer regex/round-cap/accent bugs (true accuracy `>94%`). | Non-saturated ~30B baselines with calibrated numeric tolerances. |
| **Earth-Bench** | Multiple-choice (`A–F`) over pre-cached tool outputs (`model_results.csv`). | Live multi-step Python execution in isolated containers. |

```mermaid
flowchart LR
    subgraph Frozen["Frozen Evaluation Kernel (eval_kernel.py + sandbox_podman.py)"]
        LLM["Host httpx.Client\n(360s timeout, key outside container)"]
        BUD["40-Step / 900s Wall / 180s Cmd\nBudgets & Deduplicated Logs"]
        OCI["Rootless Podman OCI (4 GB, Swap=0)\n--network=none --read-only\nper-step PID>1 SIGKILL reaper"]
        SCORE["5-State Offline Scorer\n(hidden/ never mounted)"]
    end

    subgraph Arms["Prompt & Tool Surface (rq2_runner.py + tools_rq2/)"]
        CAPS["Frozen Domain Notes\n(K_R, K_N, K_S)"]
        PASSIVE["Read-Only Inspectors\n(inspect_geo.py, domain_ref.py)"]
        ACTIVE["Non-Oracle CLI Tools\n(radiometry, osm_graph, gtfs_service)"]
    end

    CAPS --> LLM
    PASSIVE -. ":ro /work/tools" .-> OCI
    ACTIVE -. ":ro /work/tools" .-> OCI
    LLM <--> BUD --> OCI --> SCORE
```

---

## Repository Map

- **Evaluation Kernel & Runners**:
  - [eval_kernel.py](eval_kernel.py), [sandbox_podman.py](sandbox_podman.py), [policy.py](policy.py) — Frozen execution loop, rootless Podman 4 GB sandbox, base prompt & truncation.
  - [rq2_runner.py](rq2_runner.py), [run_rq2_confirmatory.py](run_rq2_confirmatory.py), [analyze_rq2_confirmatory.py](analyze_rq2_confirmatory.py) — Stage-6 runner, arm builder, mechanism tags, and confirmatory stats.
  - [run_rq2_p2a.py](run_rq2_p2a.py), [analyze_rq2_p2a.py](analyze_rq2_p2a.py), [analyze_rq2_p2a_telemetry.py](analyze_rq2_p2a_telemetry.py) — `P2a` (`prereg-v2a.1`) adoption-cue runner (`a7_tf` + `R_oos`) and telemetry/perturbation analysis.
  - [run_rq2_p2b.py](run_rq2_p2b.py), [analyze_rq2_p2b.py](analyze_rq2_p2b.py), [benchmarks/score_p2b_adoption.py](benchmarks/score_p2b_adoption.py), [benchmarks/gen_p2b_families.py](benchmarks/gen_p2b_families.py) — `P2b` (`prereg-v2b` A2.1) outcome-blind adoption probe, lock-enforcing pilot/confirmatory IUT analyzer (`--check-lock`), and 5 new-family generators.
  - [run_p3_authoring.py](run_p3_authoring.py), [run_rq2_p3.py](run_rq2_p3.py), [analyze_rq2_p3.py](analyze_rq2_p3.py) — `P3` frontier authoring and 6-arm author/self-compile ladder.
  - [run_rq2_gemini_ceiling.py](run_rq2_gemini_ceiling.py), [evolve.py](evolve.py), [run_e3_stage.py](run_e3_stage.py) — AI Studio frontier probe and E3 evolution scripts.
- **Benchmarks, Tools & Results**:
  - [tools_rq2/](tools_rq2/) — Frozen capsules (`capsules.py`, `p2b_capsules.py`), active tools (`radiometry.py`, `osm_graph.py`, `gtfs_service.py`, plus 5 `P2b` tools), and control tools (`opaque_pack.py`, `decoy_stats.py`).
  - [benchmarks/gen_rq2_rns.py](benchmarks/gen_rq2_rns.py), [benchmarks/gen_p3_n_v2.py](benchmarks/gen_p3_n_v2.py), [benchmarks/score.py](benchmarks/score.py), [benchmarks/registry.py](benchmarks/registry.py) — 4-city generator, `N-v2` amendment generator, 5-state scorer, and multi-ledger collision guard (`1,179` burned entries across 9 ledgers: [BURNED_REGISTRY.json](benchmarks/BURNED_REGISTRY.json), [BURNED_REGISTRY_POSTPREG.json](benchmarks/BURNED_REGISTRY_POSTPREG.json), [BURNED_REGISTRY_P3DEV.json](benchmarks/BURNED_REGISTRY_P3DEV.json), [BURNED_REGISTRY_P2A.json](benchmarks/BURNED_REGISTRY_P2A.json), [BURNED_REGISTRY_P2B_PILOT.json](benchmarks/BURNED_REGISTRY_P2B_PILOT.json), [BURNED_REGISTRY_P2B_CONF.json](benchmarks/BURNED_REGISTRY_P2B_CONF.json), [BURNED_REGISTRY_P3.json](benchmarks/BURNED_REGISTRY_P3.json), [BURNED_REGISTRY_P3_NV2_DEV.json](benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json), and [BURNED_REGISTRY_P3_NV2.json](benchmarks/BURNED_REGISTRY_P3_NV2.json)).
  - [results/rq2_confirmatory/](results/rq2_confirmatory/), [results/rq2_gemini_ceiling/](results/rq2_gemini_ceiling/), [results/rq2_p2a/](results/rq2_p2a/), [results/p2b_adoption/](results/p2b_adoption/), [results/p2b_pilot/](results/p2b_pilot/), [results/rq2_p2b_confirmatory/](results/rq2_p2b_confirmatory/), [results/rq2_p3_frontier_authoring/](results/rq2_p3_frontier_authoring/), [results/rq2_p3/](results/rq2_p3/), [results/rq2_p3_n_v2/](results/rq2_p3_n_v2/) — Archived Stage 6–8 confirmatory/pilot/descriptive reports, strict-ITT companion reports, sanitized `P2b`/`P3`/`P3 N-v2` public records, and `P3-v1.2` clean 120-task composite report.
- **Ops, Guards, Docs & Learning Notes**:
  - [scripts/check_repo.py](scripts/check_repo.py), [scripts/repo_ops.py](scripts/repo_ops.py), [scripts/register_burned_pool.py](scripts/register_burned_pool.py), [scripts/audit_review_remediation.py](scripts/audit_review_remediation.py), [scripts/verify_p2b_p3_references_independent.py](scripts/verify_p2b_p3_references_independent.py), [scripts/export_p2b_public_records.py](scripts/export_p2b_public_records.py), [scripts/export_p3_public_records.py](scripts/export_p3_public_records.py), [scripts/export_p3_n_v2_public_records.py](scripts/export_p3_n_v2_public_records.py), [colab/serve_model_local.sh](colab/serve_model_local.sh), [colab/watchdog_vllm.sh](colab/watchdog_vllm.sh) — Repo lints, full test runner, ops CLI, burned-pool ledger builder, post-review remediation & zero-tool-import independent reference verifiers, clean-checkout `P2b`/`P3`/`P3 N-v2` record verifiers, and Colab G4 serving scripts.
  - [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md).
  - Preregistrations & deviations: [docs/PREREG_V1.md](docs/PREREG_V1.md), [docs/PREREG_V2A.md](docs/PREREG_V2A.md), [docs/PREREG_V2B.md](docs/PREREG_V2B.md), [docs/P3_PLAN_V1.md](docs/P3_PLAN_V1.md), [docs/P3_PLAN_V1_2_N_AMENDMENT.md](docs/P3_PLAN_V1_2_N_AMENDMENT.md), [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md).
  - Chinese ELI15 stage notes: [docs/learning-notes/](docs/learning-notes/) (`stage-01` through [stage-08](docs/learning-notes/stage-08-p2a-prep-p2b-adoption-and-p3-frontier.md)).

---

## Quick Start (`fish`)

See [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md) for Colab G4 gotchas, hot-swap steps, and external API notes.

```fish
# 1. Run all repo guards (frozen SHAs, git hygiene, ops/doc/CLI lints) + all 34 test suites (host + OCI)
python3 scripts/check_repo.py --run-tests

# 2. Reproduce the Stage-6 statistical report from archived records
set -l GIS_PY (python3 scripts/repo_ops.py find-gis-python)
$GIS_PY run_rq2_confirmatory.py --out-root results/rq2_confirmatory --analyze-confirmatory
```

## License

MIT License — see [LICENSE](LICENSE).
