# Pre-Registration v1 (`prereg-v1`): Confirmatory RQ2 Mechanism Experiment (Plan A)

- **Document Status**: `DRAFT — PENDING STAGE-3 PILOT RETRY RESULTS & INDEPENDENT OPUS-GATE SIGN-OFF`
- **Repository**: `geo-rsi-infra` (NeurIPS 2027 Evaluations & Datasets Track)
- **Prepared Date**: 2026-12-14 (UTC)
- **Base Repository Commit**: `3aaea8539083cc45a5d704fa7998c7a4196e8c1a` (`main`)
- **Predecessor Freeze Tags**: `rq2-spec-v0` (pre-E3 capsule & tool contract freeze), `e3-plan-v1` (pre-E3 Plan A/B fork rules)
- **Target Freeze Tag**: `prereg-v1` (to be tagged **only after** Stage-3 Pilot Retry gates pass on both open-weight models, Section 6 tables are populated, and independent `opus-gate` review signs off — **strictly before** generating the `7000–7299` confirmatory benchmark pool)
- **Anti-Leakage Attestation**: Zero evolved prompts or evolved tool code inside `evolution/e3_s900*/` were inspected prior to authoring this pre-registration or freezing `tools_rq2/` and `tools_rq2/capsules.py`. All four knowledge capsules (`K_R`, `K_N`, `K_S`, `K_N4`) retain their exact pre-E3 `rq2-spec-v0` SHA-256 digests unchanged.

---

## 1. Plan A Lock & E3 Interim Decision Witness

Under the pre-committed fork protocol tagged at `e3-plan-v1` (`docs/gemini-review/04-e3-design.md` §5), the research design defaults to **Plan A** (V2.1 Benchmark + 3-Family × 2-Model Confirmatory RQ2 as the sole confirmatory hypothesis family; 5-seed RQ1 descriptive) unless the E3 unbiased pilot clears all interim and final promotion gates into Plan B.

### 1.1 Archived Quantitative Witness (Commit `b134ff1`)

All values below are copied verbatim from archived numeric summaries (`results/e3_stage1_plan_a/e3_0_n6_gate.json` and `results/e3_stage1_plan_a/e3_stage1_report.json`; no evolved code artifacts were read):

| Witness Artifact | Metric | Archived Value | Pre-Committed Rule / Outcome |
| --- | --- | --- | --- |
| `results/e3_stage1_plan_a/e3_0_n6_gate.json` | E3-0 N6 (`e3_flood`) `gen_00` pass rate | **4 / 14 = 28.57%** | Within `[25%, 75%]` → `use_n6 = true` (`splits_primary.json`) |
| `results/e3_stage1_plan_a/e3_stage1_report.json` | Stage & Seeds | `interim`, `n_seeds = 2` (`9001`, `9002`) | Interim futility & engineering gate |
| `e3_stage1_report.json` | Rollouts & Active Wall Time | **1,170** new rollouts / `18,786.3 s` | **224.2 rollouts/hr** (exceeds 160 rph threshold) |
| `e3_stage1_report.json` | Engineering & Meta-Agent Health | `eng_stop = false`, `proposal_success_rate = 1.0` (20/20 OK), `tools_accepted_seeds = 1` | Engineering healthy (`seed 9001` accepted `geo_utils.py`, `passive_inspector`) |
| `e3_stage1_report.json` | `gen_00` Held-Out Baselines | Near-transfer **38.89%**, Far-transfer **20.83%** | Non-saturated baseline |
| `e3_stage1_report.json` | `evolve-tools` Mean Near-Transfer Gain | **+2.78 pp** (`seed 9001: +5.55 pp`, `seed 9002: 0.00 pp`) | `< +3.0 pp` interim futility threshold |
| `e3_stage1_report.json` | `evolve-prompt` Mean Near-Transfer Gain | **−16.66 pp** (`seed 9001: −25.00 pp`, `seed 9002: −8.33 pp`) | `< +3.0 pp` (severe cross-city prompt overfitting) |
| `e3_stage1_report.json` | Paired Difference `d_bar` (`tools − prompt`) | **+19.44 pp** (`+30.55 pp`, `+8.33 pp`) | Positive separation driven by prompt degradation, not absolute gain |
| `e3_stage1_report.json` | **Pre-Committed Verdict** | **`STOP_FUTILITY -> PLAN_A`** (`futility_stop = true`) | **Plan A formally locked; Plan B terminated** |

### 1.2 Locked Statistical Scope Under Plan A

1. **Sole Confirmatory Hypothesis Family — RQ2**: Receives the full pre-registered familywise Type-I error budget of **one-sided $\alpha = 0.025$** (equivalent to two-sided $\alpha = 0.05$) across the four directional hypotheses `{H1, H2, H3, H4}` via Bretz et al. (2009) graphical weighted Holm (§4.3).
2. **Descriptive Scope — V2.1 Benchmark & RQ1**: Multi-model V2.1 benchmark evaluations and 5-seed RQ1 evolution studies (`evolve-tools` vs `evolve-prompt`, FlashRSI ecological baselines, 4-class artifact coding, 3D overfitting decomposition, and full-accounting RSI Tax cost–success frontier) are strictly **descriptive** (effect sizes and 95% CIs only; no confirmatory significance claims and no cross-family $\alpha$ borrowing).

---

## 2. Frozen Artifact, Capsule & Registry Integrity

### 2.1 Frozen Code & Specification File SHA-256 Digests

Computed directly from working tree at commit `3aaea8539083cc45a5d704fa7998c7a4196e8c1a`:

| Artifact Path | Role in Confirmatory RQ2 | Full SHA-256 Digest |
| --- | --- | --- |
| `tools_rq2/capsules.py` | Frozen `K_R/K_N/K_S/K_N4` + neutral `TOOL_IO_SIGNATURES` | `df1db48431d7a2e66b2613a913152e780c2fb0b461f4c183377df3c204987757` |
| `tools_rq2/radiometry.py` | Family R active non-oracle tool (O1–O6) | `f82d62a2b9037e1ae9cca245d217b095311aa85f5d21e136c21e41007e31aec5` |
| `tools_rq2/osm_graph.py` | Family N active non-oracle tool (O1–O6) | `b06f6602f8589b7b8a9b1e8d577dd87dccb33d07fdd97e2ab7a63a9ab4ae86ec` |
| `tools_rq2/gtfs_service.py` | Family S active non-oracle tool (O1–O6) | `287f91408a9d7951a13c2c1fa705006db7784a3820a5b1b00b87ae04a1125ca4` |
| `tools_rq2/deaccumulate.py` | Backup Family N4 active non-oracle tool (O1–O6) | `7ae7afcaed5cd809fb4cb2d5850a7f2ac0ed2828046c7e2d8e53f4eb8010be72` |
| `tools_rq2/decoy_stats.py` | `a4_decoy` orthogonal 2nd-tool placebo anchor | `d05358de6db84f65481a79af55696cecaeb45f609c7f175f8cd4441667e50754` |
| `tools_rq2/opaque_pack.py` | `a7_opaque` unreadable-source packer anchor | `5f040dedd04c3f421c4908e34df6d3d6f6fa7e46ec6e163f94ca1584b30c0b2d` |
| `rq2_runner.py` | 9-arm policy factory, block-randomized runner, hardened `annotate_trajectory_v2` | `b3dbe500199918666cac2c2bf5060fc7d297d9cf5d28738f01018fd044ba3e83` |
| `analyze_rq2_confirmatory.py` | Frozen clustered Wald, Bretz Holm, Pigeot CI, G1–G5 gates, FPS | `82ef814f12d8466f4560aab5a0bad93055627eb30db36a60dd04a7eeb0fa6e4e` |
| `benchmarks/gen_rq2_rns.py` | Parameterized R/N/S generator (`--allow-confirmatory-post-prereg` guard) | `b5422aaeee4f92405647b75d38bcf92ead47949ec77af95f91714604beadb59a` |
| `benchmarks/registry.py` | Seed-band guard & `assert_zero_overlap` enforcer | `97b0bf273f45ac66111ed4e8479859c9da4b8120e6f2fae41a1e3c009506345b` |
| `benchmarks/score.py` | Five-state scorer (`pass`, `near_miss`, `trap_*`, `ambiguous`, `unmatched`) | `ef1d95591613b967497c2b2e4241bbdba5ff2ed2d29e15970be60a8c7bb642da` |
| `eval_kernel.py` | Immutable attempt execution kernel & trajectory logger | `3fdce7601497f42a4746ee696fa6a8e83fe94b6b498232a22938003c5ce0639e` |
| `policy.py` | `BASE_SYSTEM_PROMPT` & `truncate_head_tail(3500, 3500)` | `45b5af845f11f549bcafb62addaea158ade23f9a365eac0be463089db3da897c` |
| `sandbox_podman.py` | Rootless OCI container sandbox & per-step PID>1 reaper | `9d20303345563db8893d730ebae57cea4ed1d385987db0d8fa9fc4fe103795d5` |
| `colab/serve_model_local.sh` | Pinned `vllm==0.35.0` stateless server script (`qwen4`/`muse30b`/`gemma4`) | `21054a589c00325175878eb5d159a2e1a59e0254648b186abeaeb993134f6468` |
| `run_rq2_pilot_retry.py` | Stage-3 acceptance-smoke, pilot-retry & anchor-smoke orchestrator | `bbe32a2a218fef22f642ab3897a1708add47682baa3f6f6b55a91292042c225f` |
| `benchmarks/BURNED_REGISTRY.json` | Burned instance registry (348 instances across 8 suites, schema v2) | `00554645fa66898ce886fc848e1ec2e72a0e607a479092416281bd04ce8afbb5` |

### 2.2 Frozen Knowledge Capsule Digests (`rq2-spec-v0` Unchanged)

Every arm delivering procedural knowledge $K_f$ (`a2_ksys_only`, `a5_passive_ksys`, `a6_passive_kstdout`, `a8_active_ksys`) receives the **exact verbatim UTF-8 bytes** of `tools_rq2/capsules.py::CAPSULES[f]`:

| Family | Capsule Constant | Words | UTF-8 Bytes | Full SHA-256 Digest | Pre-E3 `rq2-spec-v0` Status |
| --- | --- | ---: | ---: | --- | --- |
| **R** (Radiometry) | `K_R` | 174 | 1,165 | `ab12669216fce478bca77c61c39e0ef336e4c97534d53e7c505ba8fe94006335` | **Identical (0 bytes changed)** |
| **N** (Directed OSM Routing) | `K_N` | 171 | 1,229 | `b4d306c8137235aaa76f593054c5c9475524f35816cc54a6aa2245d27ed83496` | **Identical (0 bytes changed)** |
| **S** (GTFS Service-Day Semantics) | `K_S` | 187 | 1,193 | `b0fdc9d94138b32869dc2a0c6b5fc256ae263fc8b10b051c3088053b0bbac1cb` | **Identical (0 bytes changed; pure GTFS wording, zero Python PEP-495 API hints)** |
| **N4** (Backup: ERA5 Accumulation) | `K_N4` | 122 | 733 | `d1c6278784f69a7635150bf90c74665f602433e5ba74306a47679377aab6ef83` | **Identical (0 bytes changed)** |

> **Methodological Note on `K_S` & PEP-495**: In Pilot v0 Family S `h3` (DST days), `a5_passive_ksys` hit Python's PEP-495 `ZoneInfo` wall-clock subtraction trap on 4/6 instances despite `K_S` explicitly stating *"measured forward from 'noon minus 12 hours' of service date D in agency_timezone (which equals local midnight except on daylight-saving transition days)"*. We deliberately keep `K_S` pure and unmodified: the GTFS rule is already mathematically unambiguous, and translating unambiguous domain prose into bug-free code without hitting library pitfalls is precisely the execution-burden construct distinguishing executable carriers (`a7`) from prose (`a5`).

### 2.3 Uniform Neutral Tool Pointers (`tools_rq2/capsules.py::TOOL_IO_SIGNATURES`)

All system-prompt tool pointers are formatted via `format_tool_pointer(...)` with zero domain rules or parameter spoilers:

| Tool Script | Exact Neutral I/O Signature | Alignment Purpose |
| --- | --- | --- |
| `inspect_geo.py` | `prints directory file inventory, geospatial headers, and sidecar metadata` | Shared passive inspector across `a4`, `a5`, `a6`, `a7`, `a8`, `a7_opaque`, `a4_decoy` |
| `domain_ref.py` | `prints the verbatim domain data-format and processing convention specification to stdout` | Dedicated 2nd tool in `a6_passive_kstdout` (exact 2-tool symmetry with `a7_active`/`a7_opaque`/`a4_decoy`) |
| `radiometry.py` | `reads Sentinel-2 / Landsat scene directories or QA rasters and writes float32 or bitmask GeoTIFFs into an output directory` | Format-naming parity with `osm_graph.py`/`gtfs_service.py`; zero `K_R` formula/offset/bit spoilers |
| `osm_graph.py` | `reads an OSM road file (.gpkg or .osm) and writes directed graph CSV tables into an output directory` | Family N active tool |
| `gtfs_service.py` | `reads one or more GTFS feed directories and a YYYYMMDD date and writes expanded departure CSV rows to an output path` | Family S active tool |
| `deaccumulate.py` | `reads an ECMWF precipitation NetCDF file and writes hourly increment NetCDF output with explicit [start, end) intervals` | Backup Family N4 active tool |
| `decoy_stats.py` | `reads files in a directory and writes a JSON inventory of file sizes, SHA-256 digests, and table row counts` | Orthogonal 2nd-tool placebo (`a4_decoy`) |

### 2.4 Burned-Instance Registry & Non-Overlapping Seed Bands

`benchmarks/BURNED_REGISTRY.json` (schema v2) currently locks **348 burned instances across 8 suites**; every confirmatory instance must pass `assert_zero_overlap(..., require_source_meta=True)` with `collisions == 0` on both `content_sha256` and `struct_key` (`(family, city, source_id, window/aoi, params)`):

| Burned Suite Label | Count | Pool / Role |
| --- | ---: | --- |
| `phase2_5_vienna_cases` | 5 | Legacy Phase-2.5 Vienna cases |
| `week2_proto15` | 15 | V2 prototype 15-case suite |
| `e4_v2_hard8` | 8 | V2 Hard8 calibration suite |
| `week1_rq2_t1_paired80` | 80 | Week-1 / E1 T1 pilot |
| `e2c_t1_v2_balanced80` | 80 | E2c balanced T1 pilot |
| `e3_pool_9000` | 52 | E3 Plan A vs B fork pool (seeds `9000–9099`) |
| `rq2_rns_pilot_8000` | 54 | RQ2 Pilot v0 (`R`: 16, `R_oos`: 6, `N`: 16, `S`: 16; seeds `8001–8096`) |
| `rq2_rns_pilot_retry_8100` | 54 | RQ2 Pilot Retry (`R`: 16, `R_oos`: 6, `N`: 16, `S`: 16; seeds `8101–8196`; manifest SHA `9ce04ee80a33...`) |
| **Total Burned** | **348** | **Strictly excluded from `7000–7299` confirmatory generation** |

**Canonical Reserved Seed Bands (`benchmarks/registry.py::SEED_BANDS`)**:
- `main_pool`: `[1000, 1999]` (V2.1 ecological benchmark pool)
- `rq2_confirmatory`: **`[7000, 7299]`** (`R: 7000–7099`, `N: 7100–7199`, `S: 7200–7299`; **uninstantiated until after `prereg-v1` tag**)
- `rq2_pilot`: `[8000, 8199]` (`8001–8096` Pilot v0; `8101–8196` Pilot Retry)
- `e3`: `[9000, 9099]` (E3 fork pilot, disjoint from R/N/S)

---

## 3. Model, Serving & Sandbox Pinning

All open-weight confirmatory rollouts run against **self-hosted `vllm==0.35.0`** (2026-12-08 stable release) via `colab/serve_model_local.sh` over encrypted `colab ssh --proxy-mode` localhost forwarding (`127.0.0.1:18000 -> 127.0.0.1:8000`, Bearer auth). **Zero cross-provider mixing** is permitted (E2a demonstrated a +22.5 pp shift between hosted Bailian API and self-hosted vLLM on the same weights). Within each model, every arm uses identical weights, serving flags, sampling parameters, and container image.

### 3.1 Pinned Open-Weight Models & Sampling Parameters

| Role | Profile | HuggingFace Repo & Pinned Commit SHA | Weights / Arch / License | Served Name & Sampling (Identical Across All Arms) |
| --- | --- | --- | --- | --- |
| **Model 1** | `qwen4` | `Qwen/Qwen4-35B-A3B-FP8`<br>`96ea0a8503cae69ab63ba4710bce595e50d2998e` | 56.03 GiB safetensors; MoE 35B / 3B active; FP8; Apache 2.0 | `qwen4-35b-a3b`<br>`T=0.2` (validated agentic steady-state), `system_suffix=""` |
| **Model 2 (Top-1)** | `muse30b` | `RedHatAI/Muse-Glimmer-30B-FP8-block`<br>`982206fc1cded1d2347d400c26149f51e9ab098e` | 32.03 GiB safetensors; Dense 29.6B; W8A8 FP8-block (vision/embed/lm_head BF16); Apache 2.0 | `muse-glimmer-30b-fp8`<br>`T=1.0, top_p=0.95, top_k=64`, `system_suffix="Reasoning strength: high"` |
| **Model 2 (Fallback)** | `gemma4` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`<br>`24225d6fc3613bb4367d1b48953d2c35722c9135` | 26.67 GiB safetensors; MoE 26B / 3.8B active; FP8-dynamic; Apache 2.0 | `gemma4-26b-a4b-fp8`<br>`T=1.0, top_p=0.95, top_k=64`, `system_suffix=""` |

**Model-2 Fallback Rule**: `muse30b` is the locked Top-1 Model 2 (providing 3-axis orthogonality to Qwen4: Meta lineage, dense vs MoE, and XML/ATEM channel-scoped tool-call + `to=self` reasoning protocol). Switch to `gemma4` **only** if `muse30b` fails technical startup or the §4.4 `accept-smoke` criteria (24 burned `a1_bare` runs: `<98%` valid `bash` tool-call parsing, `>1` protocol/parse termination, or `<60` rollouts/hr). Model 2 identity is locked before `prereg-v1` tagging.

**Per-Request LLM Sampling `seed` Policy**: For all confirmatory `7000–7299` rollouts across both open-weight models and all arms, `eval_kernel.py` per-request `seed` is explicitly set to **`None`** (omitted from the OpenAI-compatible request payload, matching `rq2_runner.py`'s default `seed: int | None = None`), ensuring natural independent sampling under each model's pinned decoding parameters (avoiding cross-turn or cross-arm RNG correlation at `T = 1.0` for `muse30b`/`gemma4`), while **`schedule_seed = 20261211`** deterministically fixes the block-randomized execution order. *(Pilot v0/Retry used fixed `--seed 8000`/`8100` solely for pre-prereg engineering repeatability.)*

### 3.2 Exact Pinned `vllm==0.35.0` Serve Commands (`fish` Syntax)

Target hardware: Single Colab G4 **RTX PRO 6000 Blackwell (96 GB, `sm_120`)** (or single **H100 80 GB Hopper `sm_90`** fallback when G4 pool is unavailable; actual `gpu_name`, `max_model_len`, `max_num_seqs`, `vllm_version`, and `hf_revision` are recorded in `serve_provenance.json`).

- **Model 1 (`qwen4`)** *(on H100 80 GB, override `--max-model-len 65536 --max-num-seqs 16`)*:
  ```fish
  vllm serve Qwen/Qwen4-35B-A3B-FP8 \
    --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
    --served-model-name qwen4-35b-a3b \
    --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching --enable-auto-tool-choice \
    --trust-remote-code --language-model-only --kv-cache-dtype fp8 \
    --disable-flashinfer-autotune --max-model-len 131072 --max-num-seqs 32 \
    --tool-call-parser qwen4 --reasoning-parser qwen4
  ```

- **Model 2 Top-1 (`muse30b`)** *(`VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0` mandatory on Blackwell `sm_120` due to open `vLLM #51884` FP32 block-scale assert)*:
  ```fish
  env VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 \
    vllm serve RedHatAI/Muse-Glimmer-30B-FP8-block \
      --revision 982206fc1cded1d2347d400c26149f51e9ab098e \
      --served-model-name muse-glimmer-30b-fp8 \
      --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
      --gpu-memory-utilization 0.90 --enable-prefix-caching --enable-auto-tool-choice \
      --max-model-len 65536 --max-num-seqs 16 \
      --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
      --limit-mm-per-prompt '{"image": 0, "video": 0}' --generation-config auto
  ```

- **Model 2 Fallback (`gemma4`)**:
  ```fish
  vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
    --revision 24225d6fc3613bb4367d1b48953d2c35722c9135 \
    --served-model-name gemma4-26b-a4b-fp8 \
    --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching --enable-auto-tool-choice \
    --max-model-len 65536 --max-num-seqs 24 \
    --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template examples/tool_chat_template_gemma4.jinja \
    --default-chat-template-kwargs '{"enable_thinking": true}' \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' --generation-config auto
  ```

### 3.3 Frozen OCI Execution Sandbox Specification

Every single attempt executes inside an isolated per-attempt rootless Podman container (`sandbox_podman.py`):

- **Image & Digest**: `localhost/geo-rsi-sandbox:v1` (`sha256:38104201ef3eda51cb97626f5d190ac5537c86cd4aeecdf5f0a4ac2d26f75402`, 1.03 GB; preinstalled `numpy`, `scipy`, `pandas`, `geopandas`, `shapely`, `pyproj`, `pyogrio`, `rasterio`, `xarray`, `netCDF4`, `networkx`, `matplotlib`).
- **Hard Isolation Flags**: `--network=none`, `--read-only`, `--tmpfs /tmp:rw,size=512m`, `--memory=4g --memory-swap=4g` (swap = 0), `--pids-limit=256`, `--cap-drop=ALL --security-opt=no-new-privileges`, `--init`.
- **Mounts**: `/work` read-write attempt workspace; `/work/data:ro` and `/work/tools:ro` kernel-enforced read-only mounts (`hidden/` never enters the container).
- **Anti-Escape & Step Budgets**: Per-step `/proc` PID>1 `SIGKILL` reaper eliminates `setsid`/`nohup` timeout escape; `max_steps = 40`, `cmd_timeout_s = 180`, observation truncation `obs_head = 3500` / `obs_tail = 3500` chars (full stdout archived to `.obs/step_XX_Y.txt`).

---

## 4. Confirmatory Design & Statistical Analysis Plan

### 4.1 Post-Tag Confirmatory Pool Generation (`7000–7299`)

Confirmatory instances **do not exist prior to `prereg-v1`**. Immediately after `git tag -a prereg-v1` is pushed and timestamped, the 300-instance confirmatory pool is deterministically generated inside `localhost/geo-rsi-sandbox:v1` via:

```fish
podman run --rm --network=none -v "$PWD:/repo" -w /repo localhost/geo-rsi-sandbox:v1 \
  python3 benchmarks/gen_rq2_rns.py --mode confirmatory --allow-confirmatory-post-prereg
```

- **Exact Family & Stratum Allocations** (300 instances across 4 cities: Vienna, Berlin, Helsinki, Melbourne):
  - **Family R (`7000–7099`, $N_R = 100$)**: `h1 = 25`, `h2 = 38`, `h3 = 37` (S2 PB03/PB05/Collection-1 + Landsat C2 L2 + duplicate MGRS tiles + QA bitmasks).
  - **Family N (`7100–7199`, $N_N = 100$)**: `h1 = 40`, `h2 = 60` (real 4-city OSM XML, one-way, roundabouts, access/highway legality, shared-node topology, node-`via` turn restrictions).
  - **Family S (`7200–7299`, $N_S = 100$)**: `h1 = 20`, `h2 = 35`, `h3 = 45` (multi-feed GTFS with colliding IDs, `calendar_dates`-only feeds, exact-multiple `frequencies.txt` `[start, end)`, multi-timezone `h2`, genuine Northern/Southern Hemisphere IANA DST `noon − 12h` in `h3` across years `2024–2042`).
- **Pre-Run Verification Gate**: Every instance must pass `audit_case_quality` (`quality_ok == True`, `n_valid_variants >= 2`, `min_pairwise_sep >= 1.5`, O3 active-tool exact match) and `assert_zero_overlap(..., require_source_meta=True)` with `collisions == 0` against all 348 burned entries. The resulting `benchmarks/rq2_rns_confirmatory/manifest.json` SHA-256 will be committed and published before the first confirmatory rollout.
- *(Note on `R_oos`: `gen_rq2_rns.py --mode confirmatory` sets `oos_seeds = []` by design so `7000–7299` contains exactly 300 in-scope confirmatory instances. Any post-prereg confirmatory `R_oos` negative controls (e.g., 10 instances) will be generated in a disjoint non-conflicting range and logged in `prereg/DEVIATIONS.md`, strictly outside H1–H4.)*

### 4.2 Arm Factorization, 2-Tool Symmetry & Block-Randomized Scheduling

| Arm | Tier | `/work/tools/` Mounted | Verbatim `K_f` Channel | Instances / Family / Model | Total Open-Weight Runs |
| --- | --- | --- | --- | ---: | ---: |
| `a4_passive` | **Core** | `inspect_geo.py` | None | 100 | 600 |
| `a5_passive_ksys` | **Core** | `inspect_geo.py` | System prompt | 100 | 600 |
| `a6_passive_kstdout` | **Core** | `inspect_geo.py` + `domain_ref.py` | Tool stdout (`domain_ref.py` & top of `inspect_geo.py`) | 100 | 600 |
| `a7_active` | **Core** | `inspect_geo.py` + `<active_tool>.py` | Executable code (O1–O6) | 100 | 600 |
| `a1_bare` | Anchor | None | None | 40 (pre-registered subset) | 240 |
| `a2_ksys_only` | Anchor | None | System prompt | 40 | 240 |
| `a8_active_ksys` | Anchor | `inspect_geo.py` + `<active_tool>.py` | System prompt + executable | 40 | 240 |
| `a7_opaque` | Construct Anchor | `inspect_geo.py` + packed `<active_tool>.py` | Unreadable executable (`opaque_pack.py`) | 40 | 240 |
| `a4_decoy` | Construct Anchor | `inspect_geo.py` + `decoy_stats.py` | None (placebo 2nd tool) | 40 | 240 |
| **Core + Anchors** | | | | | **3,600 runs** |

*(Descriptive ceiling control: Gemini 3.8 Flash on `a1_bare`, `a5_passive_ksys`, `a6_passive_kstdout`, `a7_active` × 40 instances × 3 families = 480 API runs, never pooled with open-weight models.)*

- **Exact 2-Tool Symmetry (`a6` vs `a7` vs `a4_decoy`)**: Mounting `domain_ref.py` alongside `inspect_geo.py` in `a6_passive_kstdout` eliminates the Pilot v0 tool-discovery confound (where `a6` invoked `inspect_geo.py` only 2/16 on Family N) and matches the 2-tool prompt structure of `a7_active`, `a7_opaque`, and `a4_decoy`. Moving `inspect_geo.py`'s capsule header to byte offset 0 guarantees `truncate_head_tail` never clips `K_f`.
- **Deterministic 40-Instance Anchor Subset Rule (Zero Selection Freedom)**: Within each confirmatory family `f ∈ {R, N, S}` (100 instances), the shared 40-instance anchor subset used identically across `a1_bare`, `a2_ksys_only`, `a8_active_ksys`, `a7_opaque`, `a4_decoy`, and the Gemini 3.8 Flash ceiling control is selected deterministically immediately after generating `7000–7299` (prior to any rollout) with proportional stratum quotas **`R: h1=10, h2=15, h3=15`**, **`N: h1=16, h2=24`**, **`S: h1=8, h2=14, h3=18`**:
  1. Initialize one `rng = random.Random(20261211)` and round-robin remainder cursor `c_ptr = 0` per family, with canonical city order `CITIES = ("vienna", "berlin", "helsinki", "melbourne")`.
  2. For each stratum `h` in ascending order (`1, 2, ...`) with quota `q_h`: compute per-city quota `base = q_h // 4`, remainder `r = q_h % 4`, assign `base + 1` to `CITIES[(c_ptr + k) % 4]` for `k in range(r)` and `base` to the remaining cities, then update `c_ptr = (c_ptr + r) % 4`. *(Because the stratum remainders sum to a multiple of 4 in every family — `R: 2+3+3=8`, `N: 0+0=0`, `S: 0+2+2=4` — every family's 40-instance subset has exact **10/10/10/10** city balance.)*
  3. Within each `(h, city)` bucket in canonical `CITIES` order, sort instances ascending by `case`, shuffle in-place with `rng.shuffle(bucket)`, and take the first `city_quota` instances. Record the resulting 120 case IDs and their SHA-256 alongside the confirmatory manifest before running any anchor arm.
- **Block-Randomized Execution & Payload Parity**: Within each `(family, model)`, `build_randomized_schedule(..., schedule_seed=20261211)` randomizes both instance block order and arm order within every instance block, eliminating server/time-drift confounding. Per-request LLM `seed` is fixed at `None` across all confirmatory runs (§3.1).
- **No Interim Analyses / No Optional Stopping**: Confirmatory analysis runs once after all 2,400 core runs complete.

### 4.3 Primary & Key Secondary Hypotheses (Bretz et al. 2009 Graphical Weighted Holm)

Implemented verbatim in frozen `analyze_rq2_confirmatory.py`:

- **Estimand & Instance-Clustered Variance (`clustered_wald_from_cells`)**:
  For each cell $c = (f, m) \in \{R, N, S\} \times \{m_1, m_2\}$ and instance $i \in \{1, \dots, 100\}$, let $D_{i,c}(A, B) = Y_{i,c}(A) - Y_{i,c}(B)$ where $Y \in \{0, 1\}$ is the five-state scorer's `pass` indicator (or $\log(\max(\text{completion\_tokens}_A, 1)) - \log(\max(\text{completion\_tokens}_B, 1))$ for H2). Within family $f$, average across the two models on shared instance $i$:
  $$\bar{d}_{f,i} = \frac{1}{2}\sum_{m \in \{m_1, m_2\}} D_{i,(f,m)}, \qquad \hat{\theta} = \frac{1}{3}\sum_{f \in \{R, N, S\}} \bar{d}_f, \qquad \widehat{\text{SE}}(\hat{\theta}) = \frac{1}{3}\sqrt{\sum_{f \in \{R, N, S\}} \frac{s_f^2}{N_f}}$$
  where $s_f^2$ is the sample variance of $\{\bar{d}_{f,i}\}_{i=1}^{N_f}$. This closed-form estimator automatically absorbs positive cross-model correlation on shared instances.

- **Confirmatory Hypotheses (All One-Sided Directional, Total $\alpha = 0.025$)**:
  1. **H1 (Sole Primary Endpoint — Non-Inferiority)**: $H_0: \theta_{75} \le -\delta$ vs $H_1: \theta_{75} > -\delta$, with **$\delta = 0.075$ (7.5 pp)** and Wald statistic $z = (\hat{\theta}_{75} + \delta) / \widehat{\text{SE}}$. Sensitivity CI also reported at $\delta = 0.050$ (5.0 pp).
  2. **M2 Assay-Sensitivity Guard**: Non-inferiority under **H1 is interpreted ONLY if confirmatory H3 rejects** (`H1_non_inferiority_guarded_by_H3 = H1_rej and H3_rej`), ensuring non-inferiority cannot be declared on knowledge-insensitive tasks.
  3. **CPMP Superiority Switch**: If guarded H1 rejects AND the Wald lower bound at H1's rejected local alpha $\hat{\theta}_{75} - z_{\alpha_{\text{loc}}(\text{H1})} \cdot \widehat{\text{SE}} > 0$, declare superiority of `a7_active` over `a5_passive_ksys` without extra $\alpha$ adjustment (EMA CPMP/EWP/482/99).
  4. **Pigeot et al. (2003) 3-Arm Retention Sensitivity**: Report $\hat{\rho} = \hat{\theta}_{74} / \hat{\theta}_{54} = (a7 - a4)/(a5 - a4)$ with 10,000-draw instance-clustered bootstrap 95% CI (seed `20261211`), checking `CI_lo >= 0.50`.
  5. **H2 (Key Secondary — Strictly Gated After H1)**: Server-reported `completion_tokens` (including reasoning tokens) geometric-mean ratio `a7 / a5 < 1`, i.e., $H_0: \theta_L \ge 0$ vs $H_1: \theta_L < 0$. Rejecting **$H1 \land H2$ establishes Pareto dominance** (intersection–union test, zero extra $\alpha$).
  6. **H3 (Manipulation Check — Knowledge Effect)**: `a5_passive_ksys` minus `a4_passive` pass rate $> 0$ ($H_0: \theta_{54} \le 0$).
  7. **H4 (Channel Mechanism — Executable vs Same-Channel Prose)**: `a7_active` minus `a6_passive_kstdout` pass rate $> 0$ ($H_0: \theta_{76} \le 0$).

- **Bretz et al. (2009) Graphical Weighted Holm Specification**:
  - **Initial Weights**: $w = \{\text{H1}: 0.5,\; \text{H2}: 0.0,\; \text{H3}: 0.2,\; \text{H4}: 0.3\}$.
  - **Transition Matrix $G$**:
    - $\text{H1} \to \text{H2}: 1.0$
    - $\text{H2} \to \text{H3}: 0.5,\; \text{H2} \to \text{H4}: 0.5$
    - $\text{H3} \to \text{H1}: 0.5,\; \text{H3} \to \text{H4}: 0.5$
    - $\text{H4} \to \text{H1}: 0.5,\; \text{H4} \to \text{H3}: 0.5$

### 4.4 ITT Population, Infrastructure Failures & Sensitivity Analyses

- **Intention-to-Treat (ITT)**: All valid rollouts enter analysis; step exhaustion (40 steps), missing/invalid `answer.json`, timeouts, and agent-induced container OOMs count as failures (`pass = False`).
- **Infrastructure Failures**: Restricted strictly to vLLM HTTP 5xx after client retries, SSH/Colab disconnects, or container launch failures. Up to 2 automatic retries under identical configuration; residual missing pairs are excluded in primary complete-case analysis and coded as failures in a mandatory ITT missing-as-fail sensitivity check. Missingness is reported by arm; any arm $> 3\%$ missing or any protocol deviation is documented in `prereg/DEVIATIONS.md`.
- **Pre-Specified Sensitivity Estimators** (descriptive robustness checks; do not override primary clustered Wald decision):
  1. 20,000-draw instance-clustered BCa bootstrap 95% CIs;
  2. GLMM `logit(pass) ~ arm * family * model + (1 | instance) + (1 | instance:model)` with marginal risk differences via g-computation;
  3. Per-cell exact McNemar p-values and Newcombe paired CIs;
  4. Stratified Wilcoxon signed-rank (van Elteren) and Hodges–Lehmann estimator for H2 completion tokens.

### 4.5 Pre-Registered Result Interpretation Table

| Confirmatory Outcome | Permitted Paper Claim |
| --- | --- |
| `H3 ✓, H1 ✓, H2 ✓, H4 ✓` | Procedural knowledge $K_f$ is causal; under verbatim information alignment, executable tools are non-inferior (or superior if CPMP switch triggers) to system-prompt prose while strictly reducing completion tokens (**Pareto dominance**), and executable tools outperform same-channel stdout prose. |
| `H3 ✓, H1 ✓, H2 ✗` | Executable tools are non-inferior to system-prompt prose in accuracy; completion-token reduction is not confirmed. |
| `H3 ✓, H1 ✓, H4 ✗` | Non-inferiority vs system prose holds, but superiority of execution over same-channel stdout prose is not confirmed (`a7 - a6` reported descriptively). |
| `H3 ✓, H1 ✗` with two-sided CI upper bound `< 0` | Significant reversal: system-prompt prose outperforms executable tools; diagnose via `invoked_active_tool`, `active_tool_rc0`, and post-tool overwrite trajectories. |
| `H3 ✓, H1 ✗` with CI spanning $-\delta$ | Inconclusive non-inferiority; report exact point estimate and 95% CI without null-equivalence claims. |
| `H3 ✗` | Manipulation check failed (assay sensitivity absent); **H1 is not interpreted**, and all carrier contrasts are reported descriptively only. |
| Cell direction heterogeneity ($\le 3/6$ cells same sign) | Restrict main claim to average across `(family, model)` cells and prominently report family/model heterogeneity. |

### 4.6 Secondary Mechanism & Construct-Validity Endpoints (Descriptive Only)

All metrics below are reported with point estimates and 95% CIs (no confirmatory p-value claims):

1. **Construct-Validity Anchors**:
   - `a7_opaque` vs `a7_active`: isolates true tool execution from reading tool Python source code (motivated by Pilot v0 source-peeking).
   - `a4_decoy` vs `a4_passive`: verifies that adding an orthogonal second tool (`decoy_stats.py`) causes no placebo accuracy gain.
   - `a1_bare`, `a2_ksys_only`, `a8_active_ksys`, and `R_oos`: baseline difficulty, passive-inspector effect (`a5 - a2`), superposition (`a8 - a7`, `a8 - a5`), and fail-closed safety (`rc = 2`).
2. **Hardened Trajectory Diagnostics (`rq2_runner.py::annotate_trajectory_v2`)**:
   - `invoked_active_tool`: `True` **only** on genuine Python execution of `<act_tool>` with an action subcommand (`R: calibrate|qa-bits`, `N: build`, `S: departures`, `N4: non-help`), strictly excluding `--help`/`-h`/`--selftest`, heredoc text, and shell file readers (`cat`/`grep`/`sed`/`head`/`tail`/`less`/`awk`/`nl`).
   - `active_tool_rc0`: requires `exit_code == 0` AND absence of `ERROR:` / `<tool>: error:` in stdout/stderr (prevents compound-command `|| true` masking on `R_oos`).
   - `inspected_tool_source`: tracks shell/Python reads of `/work/tools/<act_tool>` separately from execution.
   - `read_kstdout_capsule`: tracks whether verbatim `CAPSULES[family][:80]` appeared in stdout from executing `domain_ref.py` or `inspect_geo.py` (excluding source reads).
   - `attempted_meta_read`: tracks workspace data/metadata inspection (`inspect_geo.py`, `decoy_stats.py`, active tools, or direct file reads), explicitly **excluding** static `domain_ref.py` so `a6` is not artificially inflated vs `a5`.
3. **Efficiency & Trajectory Dynamics**: First Passing Step (`FPS`) and answer regression rate (`analyze_rq2_confirmatory.py::compute_fps_from_snapshots`), average turns, wall-clock seconds, and (pass rate, median completion tokens) Pareto frontiers with clustered bootstrap ellipses.

---

## 5. Pilot Gate Criteria & Stage-2 Calibration Record

### 5.1 Pre-Registered Pilot Gates (G1–G5, `analyze_rq2_confirmatory.py::evaluate_pilot_gates`)

Evaluated per family on 16 unseen instances × 2 open-weight models (`a1_bare`, `a4_passive`, `a5_passive_ksys`, `a7_active`; `a6_passive_kstdout` tracked for channel exposure):

- **G1 (Non-Saturation Range)**: Per model, `a1_bare ∈ [10%, 65%]` AND `a5_passive_ksys ∈ [25%, 85%]`.
- **G2 (Knowledge-Remediable Failures)**: Pooled across both models, $\ge 50\%$ of `a1_bare` failures land in family knowledge traps (`trap_*`).
- **G3 (Active Tool Usability)**: Pooled across both models, `a7_active` true execution rate (`invoked_active_tool`) $\ge 70\%$ AND error-free success given invocation (`active_tool_rc0`) $\ge 95\%$.
- **G4 (Knowledge Manipulation Feasibility)**: Pooled `a5_passive_ksys − a4_passive >= +10 pp` (point estimate).
- **G5 (Scorer Hygiene)**: Zero pass/trap overlap AND `unmatched` failures $\le 40\%$ of total failures across evaluated arms.
- **Additional Stage-2 Sanity Targets (Non-Blocking Diagnostics)**: `a6_passive_kstdout` capsule exposure `read_kstdout_capsule >= 85%`; `a7_opaque` & `a4_decoy` anchor smoke verifies clean execution and zero source-peek leakage (stored strictly outside G1–G5 gate math).
- **Fallback Family Rule**: If a family still fails G1–G5 after this single knob-only retry (`8101–8196`), substitute backup Family **N4** (`deaccumulate.py`, `K_N4`); if N4 also fails, proceed with 2 families (400 paired clusters, transparently reported).

### 5.2 Pilot v0 Baseline (`benchmarks/rq2_rns_pilot`, Qwen4-35B-A3B-FP8, 264 Rollouts)

Archived at commit `9b152c9` (`results/rq2_pilot_v0_qwen4/gates.json` & `rq2_analysis.json`; token ratios from `runs/rq2_pilot_qwen4_*/rq2_records.json`):

| Family | `a1` | `a4` | `a5` | `a6` | `a7` | `a5 − a4` | `a7/a5` Tok GMR | `a1` K-Trap | `a7` Invoke (rc=0) | Unmatched | Pilot v0 Gates & Root Diagnosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **R** (16) | 12.5% | 18.8% | 75.0% | 18.8% | 56.2% | +56.2 pp | 0.9751 (−2.5%) | 78.6% | 31.2%* (100%) | 13.2% | **G1/G2/G4/G5 PASS; G3 FAIL** (`radiometry.py` pointer hid S2/Landsat; 1/5 was `grep/sed` peek → 4/16 true exec) |
| **R_oos** (6) | 100% | 83.3% | 100% | — | 100% | +16.7 pp | — | — | 0.0% | 0.0% | Negative control clean (zero false-positive calibration) |
| **N** (16) | 6.2% | 18.8% | 81.2% | 12.5% | 100% | +62.5 pp | 0.5043 (−49.6%) | 26.7% | 100% (100%) | 32.3% | **G3/G4/G5 PASS; G1/G2 FAIL** (`a1=1/16`, `h1` access/service misses unlabelled; `a6` invoked inspector only 2/16) |
| **S** (16) | 68.8% | 68.8% | 75.0% | 50.0% | 93.8% | +6.2 pp | 0.2069 (−79.3%) | 40.0% | 100% (100%) | 20.0% | **G3/G5 PASS; G1/G2/G4 FAIL** (`h1` 4/4 & `h2` 6/6 saturated on `a1`; `h3` DST `a1=1/6, a5=2/6, a7=5/6`) |

*\*Raw v0 annotator counted 5/16; hardened `annotate_trajectory_v2` re-annotation confirms 4/16 true execution (`rq2_r_008_mel_h2` was `inspected_tool_source=True` only) and Pilot v0 `a6` `read_kstdout_capsule`: `R=3/16, N=0/16, S=1/16`.*

### 5.3 Stage-2 Pre-`prereg-v1` Calibrations Applied (Commit `e5db0c5`)

1. **Symmetric `a6_passive_kstdout`**: Added `/work/tools/domain_ref.py` alongside `inspect_geo.py` (exact 2-tool symmetry with `a7`/`a7_opaque`/`a4_decoy`) and moved `inspect_geo.py` verbatim capsule output to byte 0 (top of stdout).
2. **Neutral `radiometry.py` Pointer + Annotator Hardening**: Named `"Sentinel-2 / Landsat scene directories or QA rasters"` with zero `K_R` spoilers; tightened `invoked_active_tool`, `active_tool_rc0`, `inspected_tool_source`, `read_kstdout_capsule`, and `attempted_meta_read`.
3. **Family N Knob Calibration (`8121–8136`)**: Added conditional fine-grained `K_N` traps (`trap_ignore_access_tags`, `trap_strict_highway_no_service`, `trap_roundabout_bidirectional`) gated by `min_pairwise_sep >= 1.5`; gently softened 3 of 6 `h1` instances while keeping `h2` (10/16) unchanged to preserve `a5 <= 85%`.
4. **Family S Knob Calibration (`8141–8156`)**: Rebalanced strata to `h1=3, h2=5, h3=8` (`20/35/45` in confirmatory); added exact-multiple `frequencies.txt` (`trap_freq_inclusive_end`) + `trap_count_template_trip` in `h1`/`h2`, and multi-timezone `op_beta` (`trap_single_agency_tz`) in `h2` while keeping `h3` single-TZ DST to cleanly isolate `trap_midnight_plus_offset`. All 54 retry instances pass `audit_case_quality`, O3 verification, and `collisions == 0`.

---

## 6. Pilot Retry Verification Results (`[PENDING STAGE-3 EXECUTION]`)

> **HOLD**: Populated strictly after Stage-3 (`run_rq2_pilot_retry.py`) completes on `benchmarks/rq2_rns_pilot_retry` (manifest SHA `9ce04ee80a3398ffd39006db9568749ef5e5f5e9604e101ed4b05d0b207e4da6`, seeds `8101–8196`) for both Model 1 (`qwen4`) and Model 2 (`muse30b`, fallback `gemma4`).

### 6.1 Model-2 §4.4 Technical Acceptance Smoke (`24` Burned `a1_bare` Runs)

| Model 2 Candidate | GPU & vLLM Version | Runs Completed | Valid `bash` Parse Rate (Target $\ge 98\%$) | Protocol/API Terminations (Target $\le 1$) | Throughput (Target $\ge 60$ rph) | `a1` Pass Rate | Acceptance Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `muse30b` (`RedHatAI/Muse-Glimmer-30B-FP8-block`) | `[PENDING]` | `[PENDING / 24]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| *Fallback `gemma4` (only if `muse30b` fails)* | `[N/A or PENDING]` | `[N/A]` | `[N/A]` | `[N/A]` | `[N/A]` | `[N/A]` | `[N/A]` |

### 6.2 Pilot-Retry G1–G5 Gate Table (`benchmarks/rq2_rns_pilot_retry`, 16 Cases/Family × 2 Models)

| Family | Model | `a1` | `a4` | `a5` | `a6` (`read_K%`) | `a7` (`exec%` / `rc0%` / `peek%`) | `a5 − a4` | `a7/a5` Tok GMR | `a1` K-Trap | Unmatched | G1–G5 Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **R** | `qwen4` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **R** | `Model 2` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **R** | **Pooled (2-Model Gate)** | — | — | — | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | **`[PENDING]`** |
| **N** | `qwen4` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **N** | `Model 2` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **N** | **Pooled (2-Model Gate)** | — | — | — | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | **`[PENDING]`** |
| **S** | `qwen4` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **S** | `Model 2` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **S** | **Pooled (2-Model Gate)** | — | — | — | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | **`[PENDING]`** |
| **R_oos** (6) | `qwen4` / `Model 2` | `[PENDING]` | `[PENDING]` | `[PENDING]` | — | `[PENDING]` | — | — | — | — | `[PENDING]` |

### 6.3 Construct-Validity Anchor Smoke (`a7_opaque` & `a4_decoy`, 12 Hard Cases × 2 Arms = 24 Runs/Model, Outside Gate Math)

| Family (4 Hard Cases, 1/City) | Model | `a7_opaque` Pass | `a7_opaque` Exec / rc=0 | `a7_opaque` Peek Attempt | `a4_decoy` Pass | `a4_decoy` Decoy Invoke | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **R / N / S** | `qwen4` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **R / N / S** | `Model 2` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

---

## 7. Pre-`prereg-v1` Sign-Off & Tagging Checklist

- [x] **Plan A formally locked** via archived E3 Stage-1 witness (`b134ff1`, `STOP_FUTILITY -> PLAN_A`).
- [x] **Capsules & tools audited against O1–O6** with pre-E3 `rq2-spec-v0` capsule SHA-256 digests preserved identically (`R`, `N`, `S`, `N4`).
- [x] **Burned registry verified** (`348` burned instances across `8` suites; `7000–7299` strictly ungenerated).
- [ ] **Stage-3 Pilot Retry completed** on `qwen4` + Model 2 (`muse30b` or fallback `gemma4`) with `serve_provenance.json` archived and GPU sessions terminated (`colab sessions` empty).
- [ ] **All G1–G5 gates PASS** across R, N, S (or N4 fallback rule invoked per §5.1) and §6.1–6.3 tables populated.
- [ ] **Independent `opus-gate` (Claude Opus 5.5) pre-registration audit** signed off with zero blocking issues.
- [ ] **Freeze tag created & pushed**: `git tag -a prereg-v1 -m "Frozen Plan A Confirmatory RQ2 Pre-Registration v1"` and external timestamp archived.
- [ ] **Post-tag confirmatory generation**: Run `gen_rq2_rns.py --mode confirmatory --allow-confirmatory-post-prereg`, verify `collisions == 0`, publish `benchmarks/rq2_rns_confirmatory/manifest.json` SHA-256, then begin confirmatory rollouts.
