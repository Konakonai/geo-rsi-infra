# geo-rsi-infra

**Hardened, minimalist evaluation kernel and policy layer for first-principles Harness RSI (Recursive Self-Improvement) on executable geospatial workflows.**

> This repository is the Phase-2/3 systems & empirical continuation of [Konakonai/meta-rsi](https://github.com/Konakonai/meta-rsi). Rather than building heavy multi-agent scaffolds or trusting saturated/flawed leaderboards, `geo-rsi-infra` separates an **immutable, OS-sandboxed evaluation kernel** from a **mutable agent policy & reusable-tool layer**, and investigates whether Recursive Self-Improvement (RSI) learns transferable geospatial verification capabilities or overfits to task prompts and scorers. See the full Phase-3 research plan in [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md).

---

## Why This Repo Exists

Before running any self-improvement loop, we audited five public GIS agent benchmarks (details in [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md)):

| Benchmark | Audit Verdict | Concrete Finding |
| --- | --- | --- |
| **GISAgentBench** | Closed | Code/benchmark still unreleased; no author reply. |
| **ScienceAgentBench (GIS)** | ~89% VLM-graded | 24/27 GIS tasks in `verified` are PNG map-plotting tasks judged by GPT-4o VLM; only 3 pure numeric tasks. |
| **GABench** | ~93% VLM-graded | 53/57 tasks rely on visual VLM judging. |
| **GeoNatureAgent** | Saturated (>94%) & brittle scorer | Forensic audit of the authors' own Claude Opus 5.5 log (`58/103`): **39/45 failures are scorer bugs** (17 regex table misses with exact numbers present, 14 rigid round-cap misses, 6 non-ASCII accents like `Córdoba`/`Évora`, 2 synonym misses). |
| **Earth-Bench** | Multiple-choice + cached tools | Evaluates A–F multiple-choice (`<Answer>[A-F]</Answer>`) over pre-cached tool outputs (`model_results.csv`), not real Python code execution. |

At the same time, frontier closed models (`Gemini-4-Hydrogen` 7/7 on Sentinel-2 offset probes; `Haiku 5.5` 8/8 on 605k-node OSM walking-network probes) already saturate cleanly specified textbook GIS tasks, while wasting 8–12 turns and 4–5 minutes rediscovering rules from scratch. In contrast, an affordable open-weight model (**`Qwen4-35B-A3B`**, ~¥0.05/run on Bailian) sits at a **28.6% clean baseline** on real, code-verifiable multi-step geospatial workflows—exposing genuine domain, specification, and algorithmic failures at ~100× lower cost.

---

## Architecture: Immutable Kernel vs. Mutable Policy

```mermaid
flowchart LR
    subgraph Frozen["Immutable Evaluation Kernel (eval_kernel.py)"]
        LLM["Host httpx.Client\n(API key never enters sandbox)"]
        BUD["Hard Step / Time / Cost\nBudget & Deduplicated Logger"]
        CGRP["systemd-run User Scope\n(MemoryMax=4G, Swap=0)"]
        BWRAP["bubblewrap (bwrap)\n--unshare-pid --unshare-net\n--clearenv --ro-bind data"]
        SCORE["Official Offline Scorer\n(hidden/ unmounted during run)"]
    end

    subgraph Mutable["Mutable RSI Surface (policy.py + policies/)"]
        POL["System Prompt & Observation\nFormatting (<= 1,200 char cap)"]
        TOOLS["Read-Only Reusable Tools\n(/work/tools/inspect_geo.py)"]
        META["Zero-Leakage Meta-Reflector\n(meta_reflect.py + term linter)"]
    end

    POL --> LLM
    TOOLS -. "--ro-bind /work/tools" .-> BWRAP
    LLM <--> BUD
    BUD --> CGRP --> BWRAP
    BWRAP --> SCORE
    SCORE -. "train split ONLY" .-> META -. "lint-verified policy" .-> POL
```

### Real-World RSI Isolation Failures Caught & Fixed Live

Every boundary in [eval_kernel.py](eval_kernel.py) was stress-tested against live `Qwen4-35B-A3B` runs (details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

1. **Immutable judge vs. mutable policy**: Meta-agent reflection can only propose text/tools in the policy layer; step limits, cost accounting, sandboxing, and scoring live in frozen `eval_kernel.py`.
2. **Zero source-data corruption & zero leakage**: Input `data/` is mounted with kernel-enforced `bwrap --ro-bind` (no hardlink in-place corruption, no copy overhead), and host paths (`hidden/truth.json`) do not exist inside the mount namespace.
3. **Timeout evasion blocked (`--unshare-pid`)**: In live run `E0`, `Qwen4-35B-A3B` spontaneously wrote `setsid nohup python3 main.py ... & disown; sleep 170` to evade our 180s per-command timeout. Adding `--unshare-pid` terminates all descendants immediately when the command exits.
4. **Host OOM protection (`systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0`)**: In an earlier 4-worker run, a single generated Python script allocated 20 GB RSS + 8 GB swap, triggering the Linux OOM killer against the host IDE cgroup. Wrapping each sandboxed command in its own 4 GB cgroup scope guarantees runaway scripts fail cleanly without touching the host: the command returns `rc=-9`/`137`, or `rc=-15` when systemd then stops the whole scope (default `OOMPolicy=stop`, typical for compound or heredoc commands), and the observation is tagged `[KILLED: likely exceeded sandbox MemoryMax=4G]`. In `evo_v1`, 8 commands hit this cap.
5. **Secret hygiene & clean telemetry**: All LLM calls run via host-side `httpx.Client` (no `curl -H` API keys in `ps aux`), multi-tool turns log `usage`/`reasoning` once per LLM turn (`llm_turn` + `tool_exec`), and `run_suite.py` supports idempotent checkpoint resume via `result.json`.

---

## Phase-3 Research Roadmap (NeurIPS 2027 E&D Target)

The Phase-2 runs below (`62` ablation runs + `54` `evo_v1` pilot runs) are **small-scale feasibility pilots** on a single city (Vienna) and are statistically underpowered (`p ≥ 0.43`). Our full pre-registered evaluation & diagnostic roadmap is documented in [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md):

- **Two-Layer Executable Benchmark**: ~150 non-spoiler, multi-step coupled geospatial tasks across 4 cities (4 domain trap families + 1 non-geographic control + ~12 mechanism-isolated far-transfer tasks) preserving real sensor/product conventions, plus **16–20 read-vs-prior metamorphic probes** (strictly invariant physical truth under synchronized DN + metadata re-encoding) to separate metadata parsing from memorized Sentinel-2 priors (`trap_prior_memorization`).
- **Five-State Calibrated Scorer**: Upgrading `benchmarks/score.py` with distance caps and margin thresholds to distinguish `pass`, `near_miss`, `trap_*`, `ambiguous`, and `unmatched` (fixing nearest-variant forced assignment), plus pairwise trap separation gates.
- **Pre-Registered Statistical Design (Weighted Holm / Fallback, FWER ≤ 0.05)**:
  - **RQ1 (Single Primary Endpoint, α = 0.035)**: Controlled same-algorithm pair (`evolve-tools` vs. `evolve-prompt`, **8 seeds each**, power ≥ 0.83–0.87 on 30 frozen near-transfer held-out tasks × 3 samples), stripping all four `evolve.py` v1 confounds (no tool-type hints, no tool bias, no trap labels in feedback, no default blacklist). External FlashRSI baselines (`GEPA`, `ACE`, `SRN`, `Meta-Harness`, `OPRO`, `DarwinX`/`ADAS`) serve as ecological comparisons with 95% CIs.
  - **RQ2 (Independent Paired Mechanism Test, α = 0.015)**: 5-arm **within-instance paired design** (80 shared instances/arm, power ~0.89) on both `Qwen4-35B-A3B` and a frontier model control, directly isolating model self-truncation (`grep | head -40`) vs. coding/execution burden.
- **Reproducible Compute & Sandbox Stack**: Standard OCI image (Docker/Podman) with full scientific GIS stack (`scipy`, `xarray`, `netCDF4` included), rootless Podman per-task containers with per-step PID/cgroup cleanup, and open-weight `Qwen4-35B-A3B` self-hosted inference (vLLM + prefix caching) paired with multi-model evaluation across 10+ open and closed models.

---

## Phase-2.5 Feasibility Pilot: Multi-Round Harness RSI (`geo-bench-5`, `Gen 0 -> Gen 3`)

Building on Microsoft Research's **Freehand** (`arXiv:2612.02442v1`, full technical analysis in [docs/FREEHAND_NOTES.md](docs/FREEHAND_NOTES.md)), we adopted Freehand's core runtime primitives (`timeout_s`, full output persistence to `/work/.obs/`, live context/cost meter) inside our immutable `systemd-run 4G + bwrap` kernel, and ran a **3-round Harness RSI pilot (`evolve.py`)** starting from an empty `Gen 0` (`tools = {}`, `prompt_rules = ""`).

- **5 Single-City Real-Data Pilot Cases** (`benchmarks/build_cases.py`, objective numeric verification):
  - **Train (3 cases)**: `c01_park_ndvi` (Sentinel-2 PB 05.11 park NDVI), `c02_metro_walk15` (15-min pedestrian walking accessibility to 99 U-Bahn stations on 605k-node OSM graph), `c03_flood_dem` (Copernicus 30m DEM low-lying flat terrain screening).
  - **Held-Out (2 cases, unseen during evolution)**: `c04_change_ndvi` (2021 PB 03.00 offset=0 vs. 2025 PB 05.11 offset=-1000 vegetation change), `c05_pop_equity` (WorldPop 100m `-99999` NoData + metric 500m park equity).
- **Unified Presentation & Interactive Evolution Workbench**: open [docs/evolution_report.html](docs/evolution_report.html) for the pilot report in one standalone file: a run matrix (5 cases × 4 generations × 3 attempts, one dot per run), the Freehand/ablation rationale, the generation timeline with gates and metrics, plain-language notes on every evolved tool (usage counted from the logs), and an inspector showing each attempt's answers checked against tolerance, its execution trace, and each generation's code diff. Regenerate with `python3 report_viewer.py`.

| Generation | Gate Verdict | Evolved Tools | Train (`c01, c02, c03` × 3) | Held-Out (`c04, c05` × 3) | Held-Out Turns / Latency / Cost |
| :---: | :---: | --- | :---: | :---: | :---: |
| **`gen_00`** | Baseline | `(none)` — bare Freehand | 4/9 (44.4%) | 3/6 (50.0%) | 14.5 turns / 170.8s / ¥0.136 |
| **`gen_01`** | **ACCEPTED** | `dsinfo.py`, `netdist.py`, `checkans.py` | 5/9 (55.6%) | 5/6 (83.3%) | 7.5 turns (-48%) / 40.5s (-76%) / ¥0.075 |
| **`gen_02`** | **ACCEPTED** | `dsinfo.py`, `netdist.py` v2, `checkans.py` | 6/9 (66.7%) | 4/6 (66.7%) | 8.5 turns (-41%) / 51.6s (-70%) / ¥0.089 |
| **`gen_03`** | **REJECTED** *(no gain: 6/9 → 5/9)* | `netdist.py` v3 + stricter rule (`c02` stayed `0/3`; `c01` slipped `3/3 → 2/3`) | 5/9 (55.6%) | *(not run — rejected on train)* | — |

**Pilot Scope & Honest Caveats (54 runs, ¥1.71 RMB target-only cost)**:
- **Not statistically significant**: With only 2 single-city held-out cases (`n = 6` runs/gen, Fisher `p ≥ 0.55`, and `gen_02` held-out `4/6` below `gen_01` `5/6`), `evo_v1` is a feasibility pilot rather than statistical proof of generalization.
- **Known v1 confounds (fixed in Phase 3)**: `evolve.py` v1 hinted at tool categories and tool-over-prose preference in the meta-prompt, passed trap labels in failure summaries, used a separate **36-term** static blacklist (`FORBIDDEN_TERMS`, distinct from the 27-term linter in `meta_reflect.py`), and accepted on `+1/9` training gain. Prompts for `c02`–`c05` also included explicit trap hints (`c01` did not), and `c02` remained `0/3` largely due to missing `scipy` plus bugs in evolved `netdist.py`.
- **Cost & label caveats**: Reported held-out latency reductions exclude Meta-Agent proposal/validation overhead (RSI Tax), and `benchmarks/score.py` v1 uses nearest-variant matching without a distance cutoff (to be upgraded to the 5-state threshold scorer in Phase 3). Zero `trap_overfit_both_minus1000` labels occurred on `c04_change_ndvi`, though `c04` itself prompted per-date XML inspection.

---

## Phase-2.0 Controlled Ablation (`Qwen4-35B-A3B` on Legacy Vienna Probes)

All runs use `qwen4-35b-a3b`, native OpenAI tool calling (`bash` only), `max_steps=25`, `thinking_budget=6144`, `max_tokens=12288`, `temperature=0.2`, and train/held-out separation (`meta_reflect.py` sees only `t02_probe_offset` and `t01c_calendar` traces, blinded to `t01c_probe_oneway` and `t01c_probe_topology`, and passes its automated 27-term linter; note `evolve.py` uses a separate 36-term linter). Full forensic analysis is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md); auditable summaries and official scorer outputs are archived under [results/](results/).

| Suite | Configuration | `t02_probe_offset` (Raster XML `-1000`) | `t01c_calendar` (GTFS Exceptions) | `t01c_probe_oneway` (605k Road Graph) | `t01c_probe_topology` (Overpass Graph) | Total Probes | Total Est. Cost |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `m0_baseline_native` | Pre-bwrap native bash baseline (+ `t02_control: 2/2`) | 2/4 (50%) | 1/4 (25%) | 0/4 | 0/2 | 3/14 (21.4%) | ¥0.78 |
| `e0_bwrap_baseline` | Hardened `bwrap` + `httpx` baseline | **2/4** (50%) | **2/4** (50%) | 0/4 | 0/2 | **4/14** (28.6%) | **¥0.62** |
| `e1_meta_rsi_v1` | + Zero-leakage self-reflected text ([meta_rsi_v1.txt](policies/meta_rsi_v1.txt), 893 chars) | **2/4** (50%) | 1/4 (25%) | 0/4 | 0/2 | 3/14 (21.4%) | ¥0.64 |
| `e2_meta_rsi_toolkit` | + `e1` + generic read-only tool `inspect_geo.py` | **4/4 (100%)** | 0/4 (two `155/161`) | 0/4 | 0/2 | **4/14** (28.6%) | ¥0.86 |
| `e3_toolkit_only` | Generic `inspect_geo.py` only (2×2 factorial control) | **2/4** (50%, one `1065/1066`) | — | — | — | 2/4 | ¥0.09 |

**Total cost across all 62 runs: ¥2.99 RMB.**

### Pilot Observations (Hypothesis-Generating, Single Task `n = 4`/cell, Fisher `p ≈ 0.43`)

1. **Qualitative self-truncation mechanism (`E1`, 3/14 vs. 4/14 baseline)**: Even though `Qwen4-35B-A3B` accurately diagnosed its own logs and wrote *"Read metadata/specs (offsets, sign conventions...) before coding"*, in execution it ran `grep -iE "reflectance|offset|QUANTIFICATION|B04|B08" MTD_MSIL2A.xml | head -40` (raw output 3,913 chars, well below any harness truncation cap) — **self-truncating `<BOA_ADD_OFFSET> = -1000` behind `head -40`** and hitting exact `trap_no_offset` (`2/4`).
2. **Exploratory 2×2 counts on `t02_probe_offset`** *(not statistically significant at `n = 4`/cell; motivates our Phase-3 80-instance paired RQ2 experiment)*:
   - Baseline (`E0`): `2/4` (50%)
   - Text reflection only (`E1`): `2/4` (50%)
   - Executable generic tool only (`E3`): `2/4` (50% — surfaced `<BOA_ADD_OFFSET>` in 0.9s, fastest run `15.1s / ¥0.006`, yet 1 run still flipped the sign and 1 missed 1/1066 park)
   - Reflection + Executable Tool (`E2`): `4/4` (100%, `max_abs_dev = 0.0` on all 4 runs, down to `20.6s / 5 turns / ¥0.012`)
3. **Honest Limits & Open Research Targets**:
   - `inspect_geo.py` only addresses **data/metadata discovery**. It did not eliminate prose-specification join bugs (`t01c_calendar` repeatedly hit `155/161, max=3.91@1050/A` by assigning stop categories to inactive platforms) or 605k-node graph scale/topology bottlenecks without `scipy` (`0/18` across suites, hitting `max_steps`, `trap_endpoints_only`, `trap_noded_crossings`, `trap_no_access_legs`).

---

## Documentation (Chinese Deep-Dives & Interactive Viewer)

- [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) — **Phase-3 研究规划与预注册设计**（主攻 NeurIPS 2027 E&D：150 题 4 城市去剧透基准 + 16–20 题读取-vs-记忆蜕变探针、五态评分器、RQ1 单主终点 8 种子受控对 + FlashRSI 生态对比、RQ2 80 实例配对机制检验、零现金 Colab/GCP/Gemini/Azure 算力排布）。
- [docs/evolution_report.html](docs/evolution_report.html) — **单文件汇报与交互式进化工作台**（54 次运行矩阵、Freehand 与 2×2 消融依据、五个案例、`Gen 0 → Gen 3` 进化时间线与门禁、工具与规则的通俗说明、逐次运行的答案容差比对、执行轨迹与逐代代码 Diff、答疑与请教；由 `python3 report_viewer.py` 生成）。
- [docs/FREEHAND_NOTES.md](docs/FREEHAND_NOTES.md) — 微软 `Freehand`（`arXiv:2612.02442v1` + `v0.1.5` 源码）完整精读笔记与对照设计。
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 不可变内核 / 可变策略架构、四层 OS 沙箱隔离、`setsid` 与 20 GB OOM 实战复盘。
- [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md) — 五大现成 GIS Agent 基准逐项实证核查（含 `GeoNatureAgent` 45 错例与 `Earth-Bench` 源码核查）。
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — 受控消融（62 次）与全自动进化 `evo_v1`（54 次）完整实验数据与源码级归因。

---

## Quick Start

### Requirements
- Linux with `bwrap` (bubblewrap) and `systemd-run` (optional; disable cgroup wrapper with `GEO_RSI_NO_CGROUP=1`)
- Python 3.11+ with `httpx`, `numpy`, `pandas`, `geopandas`, `shapely`, `pyproj`, `pyogrio`, `rasterio`, `networkx`
- Local task data directory configured via `GWB_ROOT` (defaults to `../gis-workflow-bench`)
- Bailian / OpenAI-compatible API key via `DASHSCOPE_API_KEY` (or `~/.bailian/config.json`)

### Reproduce a Suite (`fish` shell)

```fish
set -x DASHSCOPE_API_KEY "sk-..."
set -x GWB_ROOT /path/to/gis-workflow-bench

# 1. Baseline (hardened bwrap + cgroup)
python3 run_suite.py \
  --suite my_e0_baseline \
  --mode baseline \
  --tasks t02_probe_offset:4,t01c_calendar:4 \
  --workers 2

# 2. Zero-leakage Meta-Agent self-reflection (train split only + term linter)
python3 meta_reflect.py --source-run runs/my_e0_baseline --out policies/meta_rsi_v1.txt

# 3. Combined Meta-RSI policy + generic read-only inspector tool
python3 run_suite.py \
  --suite my_e2_toolkit \
  --mode meta_rsi \
  --policy-file policies/meta_rsi_v1.txt \
  --with-toolkit \
  --tasks t02_probe_offset:4,t01c_calendar:4 \
  --workers 2
```

## License

MIT License — see [LICENSE](LICENSE).
