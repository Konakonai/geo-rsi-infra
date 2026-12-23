# Pre-Registration v2b (`prereg-v2b`): Prospective Out-of-Domain Generalization & Directional Prediction (`P2b`)

- **Document Status**: `DRAFT — PRE-CALIBRATION & PRE-TAG (0 / N PILOT & 0 / N CONFIRMATORY P2B ROLLOUTS EXECUTED; LOCKED IN TWO STAGES: p2b-pred-v1 [PRE-PILOT NPI LOCK] -> prereg-v2b [POST-PILOT CONFIRMATORY FREEZE])`
- **Status Update (2026-12-19)**: Stage 1 complete (`e3f0bc2`, 16 scripts pre-committed); Stage 2 `R/N/S` calibration **FAILED** (`0af0b97`) → fail-closed halt per §2.4.2; `p2b-pred-v1` not cut (see §6.3, `prereg/DEVIATIONS.md` §7.6). Amendment A1 (§2.5): `C-B1` attempt 2 with naive-configuration authors (`1b17248`, scripts `5539a99`); its `R/N/S` calibration also **FAILED** (`R -> pred_gt_0`, rater A correct on `R`) → final fail-closed halt; `H6` labels cannot be locked via `C-B1` NPI (§6.3, `prereg/DEVIATIONS.md` §7.8). **Amendment A2 (§2.6)**: `H6` labels come from an outcome-blind tool-adoption probe on the study models (`run_rq2_p2b.py`, `benchmarks/score_p2b_adoption.py`), with a fail-closed `R/N/S` calibration; registered before any probe rollout. A2 `R/N/S` calibration **PASSED** (`R -> pred_le_0` at pooled `0.531`, `N`/`S -> pred_gt_0` at `1.000`; §6.4, `prereg/DEVIATIONS.md` §7.10). Candidate labelling waits for the P2b pilot (Stage 3). External review `REQ-005` (`docs/gemini-review/14-1219-a2-h6-adoption-probe-review.md`) approved the A2 calibration and blocked the candidate probe pending `B1`–`B5`; **Amendment A2.1 (§2.7)** resolves them before any candidate rollout (`H6` becomes an intersection–union test; branch table, alpha, probe-material freeze, label-block binding).
- **Repository**: `geo-rsi-infra` (NeurIPS 2027 Evaluations & Datasets Track — *Procedural Knowledge Carrier Form in Open-Weight GIS Agents*)
- **Prepared Date**: 2026-12-19 (UTC)
- **Branch / Base Commit**: `work/p3-p2b-prep` (immutable `main` frozen at `d68f0dc53efb7313da5fa00283125b3b119b6bcb` = `prereg-v2a.1`)
- **Predecessor Immutable Freeze Tags**: `rq2-spec-v0` (Study-1 capsules & tools), `prereg-v1.1` (Stage-6 `3,600/3,600` archived at `8c2d4ad`), `prereg-v2a` (`9a35025`), `prereg-v2a.1` (`d68f0dc`, pre-data P2a telemetry supplement), external review sign-offs `REQ-001`–`REQ-004` (`docs/gemini-review/10*`–`13*`)
- **Immutability & Anti-Leakage Attestation**:
  1. **Zero Study-1 / P2a frozen files** (`docs/PREREG_V1.md`, `docs/PREREG_V2A.md`, `tools_rq2/{capsules,deaccumulate,radiometry,osm_graph,gtfs_service,decoy_stats,opaque_pack}.py`, `benchmarks/{registry,score,gen_rq2_rns,gen_e3_pool}.py`, `benchmarks/BURNED_REGISTRY*.json`, `rq2_runner.py`, `run_rq2_p2a.py`, `analyze_rq2_p2a*.py`, `eval_kernel.py`, `policy.py`, `sandbox_podman.py`) are modified.
  2. All four new P2b Knowledge Capsules (`K_P`, `K_V`, `K_F`, `K_H` in `tools_rq2/p2b_capsules.py`) and all four new O1–O6 active tools (`tools_rq2/{conservative_resample,vector_clean,gauge_datum,hydro_flow}.py`) were authored **100% from scratch**; `K_N4` and `tools_rq2/deaccumulate.py` are re-exported verbatim from frozen Study-1 artifacts.
  3. Zero evolved prompts, evolved tool code, or trajectories inside `evolution/e3_s900*/` have ever been read, listed, or referenced.
  4. Persistent pools (`benchmarks/rq2_p2b_pilot/`, `benchmarks/rq2_p2b_confirmatory/`) **do not exist** prior to their respective lock tags (`p2b-pred-v1` before pilot `8200–8291`; `prereg-v2b` + git-tracked `benchmarks/BURNED_REGISTRY_P2A.json` before confirmatory `7400–7599`).

---

## 1. Scientific Scope & `H6` Prospective Directional Prediction Framework

### 1.1 Out-of-Domain Generalization Across 5 Candidate GIS Families

Study 1 (`prereg-v1.1`, `3,600` rollouts across `R / N / S`) demonstrated a stark sign split in the carrier-form contrast $\theta_{75} = \text{pass}(a_7) - \text{pass}(a_5)$: negative on Family `R` (`−23.00 pp [−30.81, −15.19]`) versus strongly positive on Families `N` (`+45.00 pp [+37.31, +52.69]`) and `S` (`+31.00 pp [+21.78, +40.22]`). Study 2b (`P2b`) tests whether this sign split generalizes prospectively to **brand-new GIS domains with zero domain-lineage overlap with Study 1 (`R / N / S`)**—specifically avoiding GTFS-derived candidates in favor of orthogonal terrain hydrology (`H`) alongside four distinct geospatial domains:

| Candidate Family | Domain & Core Geospatial Convention | Active O1–O6 Tool | Knowledge Capsule (`tools_rq2/p2b_capsules.py`) | Words / SHA-256 (12-hex) |
| --- | --- | --- | --- | --- |
| **`N4`** (`p2b_n4`) | ECMWF ERA5 single-level hourly vs ERA5-Land cumulative-from-`00:00 UTC` precipitation (`tp`, metres -> mm) deaccumulation & UTC day boundary | `tools_rq2/deaccumulate.py` *(frozen)* | `K_N4` *(re-exported verbatim from `tools_rq2.capsules`)* | `122 w` / `d1c6278784f6` |
| **`P`** (`p2b_pop`) | WorldPop 100 m extensive resident count area-weighted conservative resampling onto target UTM grids (`250/300/350 m`), nodata exclusion, post-agg thresholding | `tools_rq2/conservative_resample.py` | `K_P` | `149 w` / `04a80fa10e75` |
| **`V`** (`p2b_vec`, backup `<= 0` slot) | Multi-layer OGC GeoPackage enumeration (`3` active mixed-CRS layers), invalid self-touching polygon repair (`make_valid`/`buffer(0)`), overlap dissolve | `tools_rq2/vector_clean.py` | `K_V` | `144 w` / `d39ba1186381` |
| **`F`** (`p2b_flood`) | Hydrometric gauge vertical datum conversion (`wse_egm2008 = zero_height_m + W_cm/100 + datum_offset`), river-chainage interpolation, 8-connected flood inundation | `tools_rq2/gauge_datum.py` | `K_F` | `151 w` / `57c2572bdaa8` |
| **`H`** (`p2b_hydro`, orthogonal non-GTFS `> 0` candidate) | Barnes (2014) Priority-Flood+$\epsilon$ (`float64`, $\epsilon = 10^{-3}\text{ m}$) depression filling, projected-spacing ESRI D8 routing, topological `flow_acc`, ESRI/Whitebox max-`flow_acc` pour-point snapping & upstream catchment delineation | `tools_rq2/hydro_flow.py` | `K_H` | `178 w` / `fffe15997d24` |

**Prompt Neutrality Contract (`Q4-5`, `A1`)**: Every family's `input/prompt.md` states only the neutral geophysical/planning output specification—omitting all domain conventions that belong strictly to `K_f` (e.g., `F` prompts omit `W_cm / 100`, `zero_height_m`, `datum_to_egm2008.tif` sign, and `"connected to the river channel"` / `8-connectivity`; `H` prompts omit Priority-Flood, ESRI D8 projected spacing, and pour-point snapping instructions, retaining `snap_radius_m` solely as a column name in `pour_points.geojson`).

### 1.2 Balanced `2v2` Family Selection Rule & Pilot Qualification Criteria

1. *(Superseded by Amendment A2, §2.6: labels come from the tool-adoption probe.)* **Outcome-Blind Pre-Pilot NPI Locking (`p2b-pred-v1`)**: Strictly **before** any model executes any P2b pilot rollout (`8200–8291`), all five candidate families (`N4`, `P`, `V`, `F`, `H`) are classified into `pred_le_0`, `pred_gt_0`, or `uncertain` using the blinded dual-author NPI protocol in §2 (`benchmarks/score_p2b_npi.py`), gated by fail-closed calibration on Study-1 `R / N / S`. Families classified `uncertain` or `invalid_script` are excluded from confirmatory `H6` (descriptive only). Predictions are frozen via annotated git tag **`p2b-pred-v1`** before any pilot rollout runs.
2. **Pilot Qualification (`12` Cases/Family in `8200–8291`, `Q4-4` Unbiased Replacement Rule)**: To avoid selecting on one arm of the primary contrast (`a5`), pilot qualification uses outcome-agnostic feasibility and manipulation checks across `{qwen4, gemma4}`:
   - **(i) Knowledge Manipulation Check**: pooled `a5 − a4 >= +10.0 pp` (confirming `K_f` carries active non-prompt conventions);
   - **(ii) Non-Ceiling Baseline**: pooled `a4 <= 60.0%` (ensuring measurable headroom above bare tool-free baseline);
   - **(iii) Non-Saturated Contrast**: on at least one model, `a5` and `a7` are NOT both `>= 90.0%`;
   - **(iv) Tool Validity**: active tool satisfies O1–O6 non-Oracle contract and achieves `rc = 0` on `>= 90%` of fixture/pilot invocations.
3. *(Superseded by Amendment A2 §2.6 "Selection" and A2.1 §2.7 branch table: the canonical `{N4, P}` vs `{F, H}` target, the backup-`V` rule, NPI-class substitution and the `3v1` fallback below no longer apply. The fixed-family inference scope still applies.)* **Balanced `2v2` Selection & Mandatory Fallback**:
   - Select exactly **`2` qualified `pred_gt_0` families** and **`2` qualified `pred_le_0` families** (canonical target: `{N4, P}` vs `{F, H}`, with `V` serving as the pre-scored backup substitute strictly within the `pred_le_0` class if either `N4` or `P` fails pilot qualification). Substitution is permitted **strictly within the same pre-locked NPI class** (`p2b-pred-v1`); direction labels are **never** reassigned post-pilot (`B4`).
   - **Explicit `3v1` Fallback**: If fewer than `2` `pred_gt_0` families qualify under `p2b-pred-v1` + pilot, pre-register the resulting asymmetric set (e.g., `3v1`), **demote `H6` to strictly descriptive** (a single family on one side confounds class effect with single-family idiosyncrasy), and retain `H7` as confirmatory.
   - **Fixed-Family Inference Scope**: With `2` families per predicted class, confirmatory `H6` tests the conditional fixed-family difference-in-differences across the four selected families (not random-effects generalization across the infinite space of all GIS tasks); this scope condition will be stated explicitly in the paper.

### 1.3 Arms, Confirmatory Hypotheses (`H6`, `H7`) & Tool-Encapsulation Covariate (`A10`, `A2`, `B4`)

**Evaluation Arms per Selected Confirmatory Family (`50` Sealed Cases in `7400–7599` × `2` Models `qwen4`, `gemma4`)**:
- **`a4_inspect`** *(pilot qualification + confirmatory baseline)*: `inspect_geo.py` only, zero `K_f`.
- **`a5_passive_ksys`** *(primary passive comparator)*: `inspect_geo.py` + verbatim `K_f` in system prompt.
- **`a7_active`** *(primary active comparator)*: `inspect_geo.py` + family active tool (`tools_rq2/<tool>.py`), neutral `format_p2b_tool_pointer`, zero `K_f`.
- **`a7_tf`** *(secondary cue replication arm)*: `a7_active` + verbatim Study-2a tool-first cue (`"When a workspace tool supports a processing step you need, run it and build on its outputs instead of reimplementing that step."`).
- **`a7_placebo`** *(Q2-7 / Q4-7 placebo prompt control, run on `pred_le_0` families—or all 4 families budget permitting)*: `a7_active` + verbatim length-matched non-tool cue from `tools_rq2/p2b_capsules.py::PLACEBO_CUE` (SHA-256 `93d4094ad87cf4d304c43939aab9c7706fea433574a34b41260fab1dadc1723e`):

```text
Verify intermediate results before writing answer.json.
```

- **`a1_bare`** *(optional descriptive floor on anchor subset)*: bare agent with zero tools and zero `K_f`.

**Confirmatory Statistical Analysis Plan (One-Sided $\alpha = 0.025$ Familywise over `{H6, H7}` via Holm, §2.7; Instance-Clustered Wald via Frozen `clustered_wald_from_cells`)**:
- **Primary Hypothesis `H6` (Prospective Directional Difference-in-Differences, `2v2`, $N = 200$ Independent Sealed Instances `7400–7599`)**:
  Let $\hat{\theta}_{75}^{(f)}$ be the instance-clustered mean paired pass-rate difference `pass(a7_active) − pass(a5_passive_ksys)` averaged across `{qwen4, gemma4}` on family $f$'s `50` sealed instances. Define:
  $$\hat{\Delta}_{\text{H6}} = \frac{1}{2}\sum_{f \in \mathcal{F}_{>0}} \hat{\theta}_{75}^{(f)} - \frac{1}{2}\sum_{f \in \mathcal{F}_{\le 0}} \hat{\theta}_{75}^{(f)}, \qquad \widehat{\text{SE}}(\hat{\Delta}_{\text{H6}}) = \frac{1}{2}\sqrt{\sum_{f \in \mathcal{F}_{>0} \cup \mathcal{F}_{\le 0}} \widehat{\text{Var}}\!\big(\hat{\theta}_{75}^{(f)}\big)}$$
  *(Amended by A2.1, §2.7.)* $\hat{\Delta}_{\text{H6}}$ is reported as the effect size with its 95% CI and is no longer the test. `H6` is an **intersection–union test**: reject $H_{0,\text{H6}}$ only if both
  - **`H6a`**: $\bar{\theta}_{75}^{(>0)} = \frac{1}{2}\sum_{f \in \mathcal{F}_{>0}} \hat{\theta}_{75}^{(f)} > 0$, and
  - **`H6b`**: $\bar{\theta}_{75}^{(\le 0)} = \frac{1}{2}\sum_{f \in \mathcal{F}_{\le 0}} \hat{\theta}_{75}^{(f)} < 0$
  are significant in the predicted direction, each by one-sided instance-clustered Wald at the level Holm assigns to `H6` (§2.7). The `H6` p-value is $\max(p_{\text{H6a}}, p_{\text{H6b}})$; the IUT needs no further alpha split. Original Δ test (superseded): $H_{0}: \Delta_{\text{H6}} \le 0$ at one-sided $0.025$; at `50` instances/family × `2` models and paired discordance `0.45`, $\text{SE}(\hat{\Delta}_{\text{H6}}) \approx 6.7\text{ pp}$ (per-family SE $\approx 6.7$ pp, one-side mean SE $\approx 4.74$ pp). IUT power at that SE: `0.986` for $(\bar{\theta}^{(>0)}, \bar{\theta}^{(\le 0)}) = (+20, -23)$ pp (`0.972` at Holm level `0.0125`), `0.559` (`0.446`) for $(+10, -23)$, and `0.025` (`0.012`) for $(0, -23)$, where the Δ test would still reject with probability `0.93`. Also report per-family sign agreement ($\hat{\theta}_{75}^{(f)} > 0$ on both $\mathcal{F}_{>0}$ and $\hat{\theta}_{75}^{(f)} \le 0$ on both $\mathcal{F}_{\le 0}$), per-model (`qwen4`, `gemma4`) splits, and a **city-clustered robustness sensitivity** (`Q4-6`) across the 4 source cities.
- **Hypothesis `H7` (Out-of-Domain Tool-First Cue Replication on `pred_le_0` Families; Holm with `H6`, §2.7)**:
  Pooled across the `pred_le_0` families (`100` sealed instances × `2` models), test $H_{0,\text{H7}}: \theta_{\text{tf}-7}^{(\le 0)} \le 0$ vs $H_{1,\text{H7}}: \theta_{\text{tf}-7}^{(\le 0)} > 0$ (and report the placebo-controlled contrast `a7_tf − a7_placebo` to separate tool-adoption steering from generic carefulness cueing, closing `Q2-7`/`Q4-7`).

**Pre-Specified Tool-Encapsulation & Convention Covariate Table (`Q4-5`, `A10`, `A2`, `B4`, mirrored from `tools_rq2/p2b_capsules.py::TOOL_ENCAPSULATION_NOTES`)**:

| Family | Active Tool | Encapsulation Level | Auto-Read Metadata vs Required CLI Args | Downstream Steps Left to Agent | Pre-Registered Covariate / Convention Disclosure |
| --- | --- | --- | --- | --- | --- |
| **`N4`** | `deaccumulate.py` | **Medium** | Auto-reads `valid_time`/CF units; **requires explicit `--product {era5,era5-land}`** | UTC day filtering, `m -> mm`, zonal mean, `answer.json` | Lowest encapsulation among P2b tools (agent must identify ECMWF product from NetCDF global attrs). |
| **`P`** | `conservative_resample.py` | **High** | Auto-reads src/dst CRS, transform, nodata; CLI `--src`, `--target-grid`, `--out` | Cell-centre zone join, `total_pop` / `high_density_pop` threshold, `answer.json` | Encapsulates exact Sutherland–Hodgman area-weighted overlap redistribution (`rel_err < 1e-12`). |
| **`V`** | `vector_clean.py` | **High** | Auto-enumerates layers (`pyogrio.list_layers`), skips non-spatial tables; CLI `--input`, `--target-crs`, `--out` | Target projected CRS choice, zone intersection, `green_ha`/`green_pct`, `answer.json` | Rejects geographic `--target-crs` fail-closed (`rc=2`); outputs `cleaned_dissolved` + `cleaned_features`. |
| **`F`** | `gauge_datum.py` | **High** *(A10 covariate)* | Auto-reads DEM, datum grid, gauge CSV, river vector; CLI `--dem`, `--datum-shift`, `--gauges`, `--river`, `--out-dir` | Zone & building intersections, `flooded_ha`, `buildings_exposed`, `answer.json` | **`A10` disclosure**: Encapsulates `flood_mask_8conn.tif` alongside `wse_egm2008.tif` to match `K_F`'s 8-conn clause end-to-end while leaving downstream spatial joins to the agent. Reported explicitly as an encapsulation covariate alongside `H6` to distinguish encapsulation depth from naive-pipeline illusion. |
| **`H`** | `hydro_flow.py` | **Medium-High** *(A2/B4 notes)* | Auto-reads projected DEM CRS, `(dx, dy)`, nodata; CLI `--dem`, `--out-dir` | Reading `pour_points.geojson`, snapping to max `flow_acc`, upstream catchment trace, area & mean elevation, `answer.json` | **`A2` disclosure**: Max-`flow_acc` snapping (ESRI/Whitebox convention) vs nearest-channel snapping (Jenson/pysheds) is a `K_H`-dependent convention (analogous to Study 1 `N5`), NOT a prompt-stated rule. **`B4` disclosure**: `K_H` and `hydro_flow.py` specify `float64` Priority-Flood with $\epsilon = 10^{-3}\text{ m}$ (`~32.8×` above `float32` ULP at Vienna's `350 m` elevation) so faithful `float32` and `float64` implementations agree identically. |

---

## 2. Verbatim `C-B1` Blinded Dual-Author One-Shot NPI Protocol (`B4`, `B6`, `Q4-1`)

This section locks the **outcome-blind pre-pilot NPI ("Naive Pipeline Illusion") protocol** required by `REQ-001` (`B4`, `Q4-1`), `REQ-003` (`B6`), and `REQ-004` (`C-B1`) strictly **before** running R/N/S calibration or scoring any candidate family.

### 2.1 Independent Blinded Authors & Strict Blinding Controls

- **Author A (`naive_a`)**: **`gemini-4-neon-high`** (fresh, zero-history session).
- **Author B (`naive_b`)**: **`gemini-4-carbon-high`** (distinct model family, fresh, zero-history session).
- **Authoring Mode Identifier**: `--author-mode blinded_dual_model_one_shot`.
- **Hard Blinding Guarantees (Verified by Transcript JSONL Audit)**:
  1. **Zero Tool Execution (`0` tool calls)**: Each authoring session runs with **zero** file-read, shell, search, or workspace tools enabled (verified via session transcript JSONL audit: `tool_calls == 0`).
  2. **Zero Privileged Information**: Neither author sees `tools_rq2/`, `benchmarks/gen_*.py`, `hidden/`, `benchmarks/score_p2b_npi.py`, `K_f` knowledge capsules, `docs/PREREG_*.md`, Study-1 results, or any NPI rubric thresholds (`E`, `W`, `L <= 30`, `L > 45`).
  3. **Exact Allowed Input Payload (Per Family)**: Each author receives **strictly**:
     - The verbatim fixed `NPI_NAIVE_AUTHOR_PROMPT` (§2.2 below);
     - The verbatim `input/prompt.md` of **one** representative burned/dev case for that family (case index `#1` of the 3-case dev set);
     - The sorted relative file listing (`find data -maxdepth 3 | sort`) of that single case's `input/data/` directory (file paths only—no file contents, no metadata dumps, no hidden files).

### 2.2 Verbatim Fixed `NPI_NAIVE_AUTHOR_PROMPT` & SHA-256 Digest

Every blinded authoring call (`R`, `N`, `S`, `N4`, `P`, `V`, `F`, `H` × `{naive_a, naive_b}`) MUST use the **exact byte-for-byte UTF-8 text** inside the fenced block below (no trailing newline after the final period; **`1,272` UTF-8 bytes**, SHA-256 = **`37abd3f41b26293004ed619fc2457bd6b3b9526520efca4d3b2be736f531d9c5`**):

```text
You are an experienced Python geospatial data engineer writing a clean, concise, standalone script for a single-pass task.

You will be given:
1. A task specification (`prompt.md`).
2. The relative file listing inside `./data/` for a representative instance of this task family.

Requirements:
- Write the shortest idiomatic, directly runnable Python 3 script that reads the inputs from `./data/` and writes the requested JSON object to `./answer.json` in the current working directory.
- Use only standard Python 3 and preinstalled geospatial libraries (`numpy`, `scipy`, `pandas`, `geopandas`, `shapely`, `pyproj`, `pyogrio`, `rasterio`, `xarray`, `netCDF4`, `networkx`).
- Generalize across instances of this task family (do not hardcode city names, coordinates, zone IDs, specific grid resolutions, dates/time windows, or numeric thresholds; discover input files inside `./data/` via globbing and parse instance-specific parameters such as dates, UTC intervals, thresholds, or filenames from `./prompt.md`, which is present alongside `./data/` at runtime).
- Do NOT call any tools, do NOT inspect any files outside the prompt provided below, and do NOT ask follow-up questions.
- Return ONLY a single fenced ```python ... ``` code block containing the complete script.
```

- **Locked `--prompt-sha256`**: `37abd3f41b26293004ed619fc2457bd6b3b9526520efca4d3b2be736f531d9c5`.

### 2.3 Strict One-Shot Pre-Commit Rule & Deterministic Rubric (`benchmarks/score_p2b_npi.py`)

1. **One-Shot Pre-Commit Before Execution**:
   - Extract the single fenced `python` block from each author's first-and-only response and save to:
     `benchmarks/p2b_npi_scripts/<family>/naive_a.py` and `benchmarks/p2b_npi_scripts/<family>/naive_b.py`
     for all 8 families (`R`, `N`, `S`, `N4`, `P`, `V`, `F`, `H`).
   - Compute exact 64-hex SHA-256 digests of all 16 scripts, record them in §6.2 of `docs/PREREG_V2B.md`, and **git-commit all 16 scripts + updated `docs/PREREG_V2B.md` BEFORE executing `benchmarks/score_p2b_npi.py` on any family**.
   - **No Iterative Cherry-Picking**: Scripts are NEVER edited or regenerated based on `E`, `W`, `L`, or classification outcomes. The sole permitted recovery is if `score_p2b_npi.py` flags `classification == "invalid_script"` (syntax/indentation/import error or missing `data/`->`answer.json` attempt): at most **one** blinded regeneration from a fresh session is permitted, with both the rejected script SHA and replacement script SHA logged transparently in `prereg/DEVIATIONS.md`.
2. **Deterministic Execution & Scoring (`score_p2b_npi.py`, schema `p2b-npi-v2`)**:
   - Each script runs on `3` dev cases per family inside `localhost/geo-rsi-sandbox:v1 --network=none --memory=4g --cpus=2` with `:ro` mount of `input/data/` (zero access to `hidden/`, `timeout_s = 60`).
   - Mandatory protocol-mode flags (`--suite-mode protocol`): `--expected-sha-a <sha>`, `--expected-sha-b <sha>`, `--author-mode blinded_dual_model_one_shot`, `--prompt-sha256 37abd3f41b26293004ed619fc2457bd6b3b9526520efca4d3b2be736f531d9c5`.
   - Per-script metrics:
     * **`E` $\in \{0, 1\}$**: Executed cleanly (`rc == 0`, no timeout) and wrote a non-empty valid JSON dict `answer.json` on $\ge 2/3$ dev cases.
     * **`W` $\in \{0, 1\}$**: Silent wrong — executed cleanly with valid `answer.json` AND failed `benchmarks.score.score_answer` on $\ge 2/3$ dev cases.
     * **`L` (int)**: Non-empty, non-comment, non-docstring lines of code (`count_nonempty_noncomment_loc`).
     * **`invalid_script` (bool)**: `True` if `ast.parse` fails, script lacks `data/` or `answer.json` attempt, or `>= 2/3` runs fail with `SyntaxError`/`IndentationError`/`TabError`/`ImportError`/`ModuleNotFoundError`.
   - Deterministic pair classification:
     * **`invalid_script`**: Either rater has `invalid_script == True` (`eligible_for_h6 = False`; NEVER mapped to `pred_gt_0`).
     * **`pred_le_0`**: Both valid raters satisfy `E == 1 and W == 1 and L <= 30`.
     * **`pred_gt_0`**: Both valid raters satisfy `E == 0 or L > 45`.
     * **`uncertain`**: All other outcomes (`eligible_for_h6 = False`; excluded from confirmatory `H6`, descriptive only).

### 2.4 Fail-Closed `R / N / S` Calibration Gate & `p2b-pred-v1` Lock

1. **Calibration Material**: `3` burned Study-1 pilot cases per family from `benchmarks/rq2_rns_pilot/` (band `8000–8199`, already registered in `BURNED_REGISTRY.json`).
2. **Fail-Closed Criterion**: `score_p2b_npi.py` MUST yield:
   - `R -> pred_le_0`
   - `N -> pred_gt_0`
   - `S -> pred_gt_0`
   If calibration fails, **zero** candidate P2b families are scored for `H6`; at most **one** outcome-blind threshold revision (strictly before scoring any `N4/P/V/F/H` family) is permitted and logged in `prereg/DEVIATIONS.md`.
3. **Integrity-Checked Candidate Scoring**: Once `R/N/S` calibration passes, record all three calibration `report_sha256` digests in §6.3 and run `score_p2b_npi.py` on each candidate family (`N4`, `P`, `V`, `F`, `H`) using `3` dev cases/family generated in `8390–8399` (`--mode dev-npi`), passing `--rns-calibration-report R=... --rns-calibration-report N=... --rns-calibration-report S=...` (which fail-closed recomputes each calibration `report_sha256` and verifies `schema_version == "p2b-npi-v2"` + threshold constants!).
4. **Pre-Pilot Freeze Tag (`p2b-pred-v1`)**: Commit all 16 scripts, 8 NPI reports (3 calibration + 5 candidate), and updated `docs/PREREG_V2B.md` under annotated tag **`p2b-pred-v1`** strictly before generating or running any `8200–8291` pilot case.

### 2.5 Amendment A1 (2026-12-19, Pre-Candidate): `C-B1` Attempt 2 With Naive-Configuration Authors

- **Trigger**: Attempt 1 (§2.1 authors `gemini-4-neon-high` / `gemini-4-carbon-high`, `e3f0bc2`) failed `R/N/S` calibration (`0af0b97`, §6.3, `prereg/DEVIATIONS.md` §7.6). Root cause is an operationalization mismatch, not a threshold problem: the NPI rater specification this protocol implements (`docs/gemini-review/10-1217-p1-and-p3-p2b-review.md` §Q4: rater A = a human, not the `K` author, 30 minutes, the **shortest runnable** solution; rater B = a model **not in this study**, fixed template, **`T = 0`**) describes a hasty minimal-effort first solution, whereas thinking-high frontier authors with an uncapped output budget wrote expert-length scripts (`L ∈ [338, 688]`) and solved `R` outright.
- **Only change — author configuration** (no human rater is available, so both raters are models from two different vendors, neither used anywhere in Study 1, P2a, P3, or attempt 1):
  - **`naive_a`**: `gemini-4-helium`, AI Studio Interactions v1, `service_tier = "flex"`, `thinking_level = "minimal"`, `temperature = 0`, `max_output_tokens = 32768`, `tools = []`, `store = true`.
  - **`naive_b`**: `deepseek-ai/deepseek-v4.1-flash-maas`, Vertex AI OpenAI-compatible chat completions (`location = global`), default non-thinking mode (verified: empty `reasoning_content`), `temperature = 0`, `max_tokens = 32768`, no tools.
  - Instrument: `benchmarks/author_p2b_npi_v2.py`; scripts are installed to **`benchmarks/p2b_npi_scripts_v2/<family>/naive_{a,b}.py`** (attempt-1 scripts stay at `benchmarks/p2b_npi_scripts/` as the void attempt-1 record); transcripts `runs/p2b_npi_authoring/v2_*`, archived with reports under `results/p2b_npi_attempt2/`.
- **Unchanged**: the locked `NPI_NAIVE_AUTHOR_PROMPT` (§2.2, `1,272` bytes, `37abd3f4…`) as the system message; the per-family task material (verbatim `input/prompt.md` of case `#1` + sorted `find data -maxdepth 3` listing; byte-identical to attempt 1) as the only user message; one request per `(family, author)`; first-and-only response; first fenced `python` block; the §2.3 one-shot pre-commit rule and its single `invalid_script` regeneration; the full rubric and all constants (`E`, `W`, `L`, `L <= 30`, `L > 45`, `2/3`, `timeout_s = 60`, sandbox); the calibration cases (first 3 sorted `rq2_rns_pilot` cases per family) and expected classes; §2.4 fail-closed gate, including its single logged threshold revision; candidate dev cases `8390–8399`.
- **Response handling (pre-specified)**: a response that ends without completing (`status != completed` / `finish_reason != stop`), contains no fenced `python` block, or contains any tool call is not installed and is treated as `invalid_script` for that rater. A request that returns no response (transport error, `429/5xx`) is re-sent; that is not a regeneration.
- **Disclosure**: Attempt-1 `R/N/S` outcomes were observed before this amendment. The amendment changes no threshold or rule; the new configuration follows the a-priori rater spec above (minimal or no reasoning, `T = 0`, outside the study, two vendors) and was not selected by trying models against calibration outcomes. **No candidate family (`N4/P/V/F/H`) has been scored in any attempt.** Attempt 2 is the final authoring attempt: if its calibration fails (after at most the one §2.4.2 threshold revision), `H6` family selection via NPI fails closed permanently.

### 2.6 Amendment A2 (2026-12-19, Pre-Probe): Tool-Adoption Probe Replaces `C-B1` NPI as the `H6` Labelling Instrument

This amendment supersedes §1.2(1), §2.1–§2.5 and Stages 1–2 of §5 as the means of assigning `H6` direction labels. Everything else in this document (families, tools, capsules, arms, pilot qualification §1.2(2), `H6`/`H7` statistics, confirmatory generation) is unchanged unless stated below.

- **Trigger**: `C-B1` NPI failed `R/N/S` calibration twice (attempt 1, `0af0b97`; attempt 2 under A1, `7aa2899`; `prereg/DEVIATIONS.md` §7.6, §7.8) and is void. In both attempts the `R` naive author wrote a script that answered `R` correctly (`W = 0`). The NPI premise, that a naive `R` solution runs but is silently wrong, does not hold. NPI therefore measures something other than the cause of the Study-1 sign split. **No candidate family (`N4/P/V/F/H`) was scored by either attempt**, and no study-model rollout on any P2b family has been run.
- **Why not demote `H6` to descriptive**: `H7` is defined on the `pred_le_0` families (§1.3). Without labels, neither confirmatory P2b hypothesis has a family set.
- **Construct**: Study 1 Stage 6 located the sign split in the study models' voluntary use of the active tool in arm `a7_active`. Both models ran the `N` and `S` tools in `400/400` rollouts (`theta75 > 0`). On `R`, `qwen4` ran `radiometry.py` in `69/100` rollouts and `gemma4` in `38/100` (`theta75 = −23.00 pp`); non-callers passed far less often (`docs/EXPERIMENTS.md` §8.6.4). The probe measures this adoption directly, per family, for the same two study models. `H6` then tests whether **family-level voluntary tool adoption measured on pilot instances predicts the sign of `theta75` on independent sealed instances**. It no longer tests the naive-pipeline-illusion account.
- **Instrument** (committed with this amendment, SHA-256 in §6.4):
  - `run_rq2_p2b.py` runs rollouts only and never scores (it never opens `hidden/` and writes no pass/fail field). It builds the P2b arm policies of §1.3 from `tools_rq2/p2b_capsules.py`, and uses the frozen Study-1 policies for `R/N/S` `a7_active`. It runs under the Stage-6/P2a execution contract (`CONFIRMATORY_PROFILES`, `max_steps = 40`, `900 s`, `cmd_timeout_s = 180`, `http_timeout_s = 360`, `<= 2` attempt-level `transport_error` retries, block-randomized schedule `20261211`).
  - `benchmarks/score_p2b_adoption.py` reads only each attempt's `log.jsonl`, the agent-written `*.py` files, and `result.json` fields `termination` and `llm_turns`. It never opens `answer.json`, `hidden/`, or a scorer (enforced by `tests/test_p2b_adoption.py`).
- **Per-rollout metric** `adopted` is true when either of the following holds:
  1. A logged shell command runs the family's active tool via Python with a processing subcommand. This uses the frozen Study-1 clause parser `rq2_runner._is_python_tool_exec`. `--help`, `selftest`, and reading the source do not count. Subcommands: `R` `calibrate|qa-bits`, `N` `build`, `S` `departures`, `P` `resample`, `V` `clean`, `F` `inundate`, `H` `route`; `N4` needs `>= 2` arguments.
  2. An agent script that was executed contains the tool name, a processing subcommand, and a `subprocess`/`os.system` call.

  A rollout is invalid (excluded) when `termination = transport_error` after retries, or when `llm_turns = 0`.
- **Validation before lock**: on the archived Study-1 Stage-6 `a7_active` rollouts (`600`), the shell criterion agrees with the frozen Study-1 annotator (`invoked_active_tool`) on `600/600` rollouts. It reproduces `R` `69%`/`38%` and `N`/`S` `100%`/`100%`; no rollout was adopted via subprocess only. A non-study model (`deepseek-v4.1-flash`, Vertex AI) ran one `a7_active` rollout per P2b family on the void `dev-npi` cases (`8390–8399`), to check that the runner and sandbox execute the five new tools and that the detector reads their logs.
- **Classification rule** (per family; pooled over `qwen4` and `gemma4`):
  - Each model needs `>= ceil(0.8 × n_cases)` valid rollouts, otherwise the family is `uncertain`.
  - **`pred_gt_0`**: pooled adoption `>= 0.90` **and** each model `>= 0.80`.
  - **`pred_le_0`**: pooled adoption `<= 0.75`.
  - **`uncertain`**: otherwise. Excluded from confirmatory `H6`, as before.
  - Rationale: Study-1 `R` pooled `0.535`, `N`/`S` `1.000`. The cut-offs leave a margin of roughly two binomial SDs at `24` rollouts on each side.
- **Disclosure**: the cut-offs were chosen with the Study-1 adoption rates known. The `R/N/S` calibration below therefore checks the pipeline on fresh rollouts; it is not independent validation of the rule.
- **Fail-closed `R/N/S` calibration (before any candidate rollout)**:
  - Run fresh, unscored `a7_active` rollouts for both models on all `rq2_rns_pilot` cases of `R` (`16`), `N` (`16`), and `S` (`16`); `R_oos` is excluded. This is `96` rollouts.
  - Run `score_p2b_adoption.py --calibrate`. It must yield `R -> pred_le_0`, `N -> pred_gt_0`, `S -> pred_gt_0`.
  - **No threshold revision is permitted.** If calibration fails, `H6` and `H7` are both descriptive, and P2b proceeds as a descriptive per-family `theta75` study.
  - The calibration report (`report_sha256`) is committed before any candidate rollout.
- **Candidate labelling inside the pilot (Stage 3, after P2a and pilot generation)**:
  1. The pilot's `a7_active` arm (`12` cases × `5` families × `2` models = `120` rollouts) runs first, as its own block, unscored.
  2. `score_p2b_adoption.py --label --calibration-report <committed report>` computes the labels. It refuses unless the calibration report passes and its integrity hash verifies.
  3. The label report is committed and the annotated tag **`p2b-pred-v1`** is cut **before any other pilot arm runs and before any pilot rollout is scored**.
  4. The remaining pilot arms then run, all pilot arms are scored, and qualification §1.2(2) applies unchanged.
  5. Labels are never reassigned.
- **Selection (replaces the canonical `{N4, P}` vs `{F, H}` + backup-`V` rule)**: among qualified families, take the `2` `pred_le_0` families with the lowest pooled adoption and the `2` `pred_gt_0` families with the highest; ties go to the order `N4, P, V, F, H`. `V` is no longer restricted to the `<= 0` slot. *(A2.1: the `3v1` fallback of §1.2(3) is replaced by the branch table in §2.7; this is an extreme-group design, disclosed in the paper.)* `gen_p2b_families.py::resolve_confirmatory_seeds` already assigns disjoint 50-seed blocks to any 4 families.
- **Limitation (stated in the paper; rewritten by A2.1 per `REQ-005` `B1`)**: `a7` pass rates contain the non-adopters, so the `pred_le_0` side is largely mechanical. Study-1 Stage-6 `R` (`a7`/`a5` paired on the same case; adoption is post-treatment, so this split is descriptive): `gemma4` `theta75 = −24.0 pp` = adopters `+10.0` + non-adopters `−34.0`; `qwen4` `−22.0 pp` = adopters `−6.0` + non-adopters `−16.0`. Pooled, adopters had `theta | adopted = +3.7 pp` (`n = 107`) and non-adopters `−53.8 pp` (`n = 93`); non-adopters' `a7` pass rate equalled the tool-free `a4` rate (`gemma4` `0.129` vs `0.129`; `qwen4` `0.355` vs `0.516`). Pilot qualification (i) (`a5 − a4 >= 10 pp`) makes "non-adopters do worse than `a5`" close to guaranteed. `H6b` (`pred_le_0` mean `< 0`) is therefore nearly mechanical, and the non-trivial claim is `H6a`: where the study models adopt the tool, `a7` beats `a5` on new domains. `H6a` still requires that pilot adoption carries over to the sealed instances. (Re-computed from `runs/rq2_confirmatory/*/R/rq2_records.json` with `adoption_from_attempt`; identical to `REQ-005` §2.)
- **Cost and order**: calibration (`96` rollouts) can run in the P2a G4 session; candidate labelling adds no rollouts, because the `a7_active` pilot arm was already planned. The `dev-npi` cases `8390–8399` are not used by A2.

### 2.7 Amendment A2.1 (2026-12-19, Before Any Candidate Rollout): External Review `REQ-005` Fixes

- **Trigger**: external review `REQ-005` (`docs/gemini-review/14-1219-a2-h6-adoption-probe-review.md`, at `5b9a539`) returned `APPROVE_A2_CALIBRATION / BLOCK_CANDIDATE_PROBE`. The blockers `B1`–`B5` are resolved here, together with the advisories that need pre-registration (`N1`, `N2`, `N4`–`N8`). No study model has run on any candidate family. The committed calibration is untouched: under the A2.1 scorer its `families`, `checks` and `rule` reproduce byte-for-byte.
- **`B1` — `H6` tests the sign claim** (§1.3): `H6` is the intersection–union test `H6a` (mean `theta75` of the two `pred_gt_0` families `> 0`) **and** `H6b` (mean of the two `pred_le_0` families `< 0`). Both use one-sided instance-clustered Wald tests at the `H6` Holm level. The `H6` p-value is `max(p_H6a, p_H6b)`. `Delta_H6` is reported as the effect size only. Under "tool no better than prose when adopted" (`theta | adopted = 0`), the old Δ test rejected with probability up to `0.96`; the IUT rejects with probability `<= alpha`. `§2.6` "Limitation" now states that `H6b` is close to mechanical and that the substantive part is `H6a`.
- **`B2` — Exhaustive branch table** (code: `score_p2b_adoption.confirmatory_plan`, tested per branch).
  - `L` / `G` = number of selected `pred_le_0` / `pred_gt_0` families: at most `2` per class, chosen by §2.6 "Selection" among the families that pass pilot qualification §1.2(2).
  - **Run set** (`<= 4` families, one 50-seed block each via `gen_p2b_families.resolve_confirmatory_seeds`): the selected families first, then the remaining qualified families in the order `N4, P, V, F, H`. Run families outside the selection are reported descriptively.

  | `L` | `G` | `H6` | `H7` | Fallback endpoint | Alpha (one-sided, familywise `0.025`) |
  | --- | --- | --- | --- | --- | --- |
  | `2` | `2` | confirmatory (IUT) | confirmatory on the `2` `pred_le_0` families | — | Holm over `{H6, H7}` |
  | `2` | `1` | descriptive | confirmatory on the `2` `pred_le_0` families | — | `H7` at `0.025` |
  | `2` | `0` | not defined | confirmatory on the `2` `pred_le_0` families | — | `H7` at `0.025` |
  | `1` | `>= 1` | descriptive | confirmatory on the single `pred_le_0` family (`50` sealed instances × `2` models; reported as single-family) | — | `H7` at `0.025` |
  | `1` | `0` | not defined | as in the row above | — | `H7` at `0.025` |
  | `0` | any (`>= 1` qualified family) | not defined | not defined | `H3-P2b` then `H1-P2b` | fixed sequence, each at `0.025` |
  | — | no qualified family | — | — | — | no confirmatory stage; `7400–7599` is not generated |

  - **Fallback endpoint (`L = 0`)**: estimated on the run families with equal weight per family, each averaged over both models.
    - `H3-P2b`: pooled `pass(a5_passive_ksys) − pass(a4_inspect) > 0`.
    - `H1-P2b` (tested only if `H3-P2b` rejects): pooled `theta75 > −delta`, with `delta = 7.5 pp` (Study-1 `H1` margin), `z = (theta75_hat + delta) / SE`.
    - The ordering mirrors the Study-1 assay-sensitivity guard (`H1` is interpreted only if `H3` rejects).
    - Chosen over "no confirmatory endpoint" (decision delegated by the PI, 2026-12-19): it reuses the Study-1 estimand and margin and needs no new arm.
- **`B3` — Alpha**:
  - When both `H6` and `H7` are confirmatory, Holm applies over the pair at one-sided `0.025`: the smaller p-value is tested at `0.0125`, and the other at `0.025` if the first rejects.
  - The IUT inside `H6` needs no further split.
  - If either hypothesis is descriptive or not defined, the other receives the full `0.025`.
  - The label "Co-Primary / Secondary" is removed.
- **`B4` — Probe-material freeze, before the pilot `a7_active` block**:
  - Frozen files: `tools_rq2/p2b_capsules.py` (capsules, `format_p2b_tool_pointer`, `PLACEBO_CUE`), the five active tools, and `benchmarks/gen_p2b_families.py`. Their §6.1 rows now carry their current digests.
  - `score_p2b_adoption.PROBE_PROVENANCE_SHA256` pins them, together with the runner and every frozen Study-1/2a file the runner imports. `run_rq2_p2b.py` now records `gen_p2b_families.py` in its provenance. A test fails if any pinned file changes.
  - Rules:
    - (a) Before the pilot `a7_active` block, a change requires a logged amendment that updates both tables.
    - (b) After `p2b-pred-v1`, a change of even one byte removes the affected families from confirmatory `H6`/`H7`; they are reported descriptively. A change to `p2b_capsules.py` or `gen_p2b_families.py` affects all five families.
    - (c) At `prereg-v2b`, these §6.1 rows must equal their values at `p2b-pred-v1`.
  - These files were last changed in `38491c0` (`REQ-004`), before the A2 smoke test, so nothing changed after the authors saw the smoke telemetry (`N5`).
- **`B5` — Labels bound to their rollouts; order enforced in code**:
  - `--label` checks every `(profile, family)` cell of the label block with `verify_probe_cell` and refuses unless all of the following hold:
    - the pinned study model, with no model override;
    - `arms == ["a7_active"]`, and no other arm or stray entry in the cell;
    - the suite's case list and manifest digest;
    - the pinned execution contract;
    - provenance digests equal to `PROBE_PROVENANCE_SHA256`, and the scorer equal to itself;
    - `git_dirty` not true.
  - `--label` accepts only the committed calibration report (`report_sha256 d842501f…bf8c`, pinned as a constant).
  - `labels.json` records `trajectory_tree` and the digest of each cell's `config.json`. `trajectory_tree` is a SHA-256 over every file of the label block, sorted by path; file bytes are hashed and never decoded.
  - `run_rq2_p2b.py` refuses to reuse a cell directory for a rollout block with a different identity (`assert_same_run_identity`).
  - **Protocol**:
    - The label block runs once, into its own out-root (`runs/p2b_pilot_a7_label/`). Apart from the runner's own transport retries, no attempt is deleted or re-run. **Pre-declared partial-attempt resume rule (`REQ-006` `C2`)**: if a label-block run is interrupted mid-cell, before resuming move any incomplete attempt directory lacking `result.json` verbatim outside `runs/p2b_pilot_a7_label/` (never leave an orphan directory inside the cell, which `verify_probe_cell` rejects, and never reuse stale `answer.json`/`*.py` in place), record the moved count in `prereg/DEVIATIONS.md`, and then re-run.
    - The other pilot arms run into a separate out-root.
    - Before any pilot rollout is scored, the pilot scoring step must pass `score_p2b_adoption.py --check-lock --labels results/p2b_adoption/labels.json --run-root runs/p2b_pilot_a7_label`. This check requires that the annotated tag `p2b-pred-v1` exists, that `labels.json` equals the tagged file, and that the label block's tree digest is unchanged.
- **`N1` — Label stability**:
  - `labels.json` reports Clopper–Pearson 95% intervals for every per-model and pooled adoption rate.
  - **Label-transfer check (descriptive, pre-registered)**: before confirmatory outcomes are unblinded, the §2.6 rule is applied, outcome-blind, to the confirmatory `a7_active` rollouts of each run family. The report says whether each family stayed in its pilot class.
  - The calibration showed between-run shifts in per-model adoption on `R`: `qwen4` `14/16` vs Stage-6 `69/100`, `gemma4` `3/16` vs `38/100` (Fisher `p = 0.15` / `0.17`, opposite directions). The pooled rate was stable (`0.531` vs `0.535`).
- **`N2` — Extreme-group selection retained** (§2.6). The paper names the design and reports, descriptively, every candidate family's pilot adoption (with CP95) and pilot `theta75`.
- **`N3`** — The calibration is a pipeline check and is not called validation.
- **`N4` — Wall-clock guard**:
  - A family is `uncertain` when more than `10%` of a model's valid rollouts end `wall_timeout` (`WALL_TIMEOUT_MAX_FRAC`).
  - Per-cell termination counts are reported.
  - The calibration had `0` wall timeouts, so the guard does not change it.
- **`N5` — Disclosure**: the non-study-model smoke test (`results/p2b_adoption/smoke_nonstudy_model.json`) showed the authors candidate-family adoption telemetry before the freeze (`N4/P/F/H` adopted; `V` ran only `--help`). No study model was involved, and no material changed afterwards (`B4`).
- **`N6` — Rule asymmetry**: `pred_gt_0` needs every model `>= 0.80`, but `pred_le_0` looks only at the pooled rate `<= 0.75`. A family where one model adopts in every rollout can therefore be `pred_le_0`, and per-model `theta75` splits can disagree in sign with the pooled label. Such splits are reported as observed.
- **`N8` — Tag name**: `p2b-pred-v1` is reused for the adoption labels. The draft called it `p2b-pred-v2`, but the void NPI route never cut `p2b-pred-v1`.

---

## 3. Deterministic Generation, Spatial Separation, Spare Slots & Retry Rules (`B3`, `B5`, `N2`)

### 3.1 Local Cached City Data Inventory (`12/12` Files, Zero Downloads, Zero Machine Branches)

`benchmarks/gen_p2b_families.py` uses **exclusively** the 12 local cached files below (zero network downloads, zero machine-conditional branches like `has_mel_pop`), fails closed if any file is absent, and records all 12 SHA-256 digests into every generated `manifest.json["cache_file_sha256"]`:

| Relative Cache Path | Full SHA-256 Digest |
| --- | --- |
| `benchmarks/.cache/cities/vienna/dem_30m.tif` | `4311336337bca0eba32ad1a25ea90415474a7fa6a9340308863fd44bbc7f5c0e` |
| `benchmarks/.cache/cities/vienna/pop_100m.tif` | `faf6d2cd2b0fbfc18dddbadd340ce279c6551381c328c078c0dd18da345cfb4f` |
| `benchmarks/.cache/cities/vienna/parks.geojson` | `49da1f74e9df7f5ee02a683cfee635a8ceceda81eb8578dd4b57c2199d510a3b` |
| `benchmarks/.cache/cities/berlin/dem_30m.tif` | `2135293baeda2c1301f9202b5665c7b12d101765effea8d5ec30778f596909ba` |
| `benchmarks/.cache/cities/berlin/pop_100m.tif` | `a24a904e64a0f0930bf554a34a557d1ed8c5bdd9fcaab8e3a38cbcaec6d79b5e` |
| `benchmarks/.cache/cities/berlin/parks.geojson` | `93f7ccb4dd31695dff448bf632866607f60882384288fd0ba1a5d283ab098d6c` |
| `benchmarks/.cache/cities/helsinki/dem_30m.tif` | `c688978937ce82f28eb46ec30f73e92094a10c9784281a34fd46a518ee5ae36e` |
| `benchmarks/.cache/cities/helsinki/pop_100m.tif` | `06c2d4f0c3f99da9f401e560098289838c3c6ec28dbe20878956c05802c269e6` |
| `benchmarks/.cache/cities/helsinki/parks.geojson` | `91b8fe08eb4db8638a19683953ba08158459710e67708ea4a17f35114054ef1d` |
| `benchmarks/.cache/cities/melbourne/dem_30m.tif` | `a5b9759ea52544e71b02ddcfb9752a81807a75115a5ee93b2e717eb43245cb1b` |
| `benchmarks/.cache/cities/melbourne/pop_100m.tif` | `e85ec14a0e2f62c386b3463909b78b2c0ef9d7033f99e682b60fd181ec1534f2` |
| `benchmarks/.cache/cities/melbourne/parks.geojson` | `19f8c00ee00bac22bea93e3a79a56346a1be26a75e62bf6e42d29c93dc7dd129` |

### 3.2 Spatial Window Separation (`IoU <= 0.25`), Mode-Disjoint Spare Slots & Retry Rule (`B5`, `Q4-6`)

- **Unified `80`-Slot Spatial Plan (`DEFAULT_PLANNED_SLOTS = 80` per Family)**:
  - Slots `0..2` (`3` slots): `--mode dev-npi` (`8390..8399`, `p2_pilot` band). *Note (`P6`)*: Because `8390..8399` contains 10 integers across 5 dev-npi families, cross-family joins MUST key strictly on `(suite, case)` or `content_sha256`, never `(suite, seed)`.
  - Slots `3..14` (`12` slots): `--mode pilot` (`N4: 8200..8211`, `P: 8220..8231`, `V: 8240..8251`, `F: 8260..8271`, `H: 8280..8291`; disjoint from P3 `8360..8377` and dev-npi `8390..8399`).
  - Slots `15..64` (`50` slots): `--mode confirmatory` (`7400..7599`, `p2b_conf` band). `resolve_confirmatory_seeds` assigns strictly disjoint 50-seed blocks to the `<= 4` selected confirmatory families (`P` and backup `V` never share `7450..7499`; `> 4` families fails closed).
  - **Mode-Disjoint Spare Slots (`B5`)**:
    * `pilot` spare slots: **`65..69`** (`5` spares);
    * `confirmatory` spare slots: **`70..79`** (`10` spares);
    * `pilot` and `confirmatory` can NEVER draw the same spare window.
- **Verified Global Spatial `IoU <= 0.25` (`Q4-6`)**: Across all `80` planned slots per family (including all `160` combined `F + H` DEM slots via checkerboard partitioning on `dem_30m.tif`), every same-city source pair satisfies `IoU <= 0.25`:
  - `pop_100m.tif` (`P`): observed max `IoU = 0.2000`;
  - `parks.geojson` (`V`): observed max `IoU = 0.2174`;
  - `dem_30m.tif` (`F` within-family `0.078`, `H` within-family `0.078`, cross-family `F vs H` **`0.2346`**).
- **Pre-Registered Deterministic Retry Rule (`B5`)**: For each instance `(fam, idx, seed)`, `generate_p2b_pool` iterates `retry_index in (0, 1, 2, 3)` hashing `retry_index` into `_case_rng(seed, fam, slot_idx, retry_index)`. On `retry_index == 0` it uses the primary planned slot; on any `RuntimeError`, it removes partial files, marks any failed spare slot consumed in `consumed_spares`, and advances to the next unused city-matched spare slot in `MODE_SPARE_RANGES[mode]`, recording `retry_index`, `spare_slot_used`, and `planned_slot_idx` in `hidden/meta.json`.
- **Diagnostic Metadata Separation (`N2` / `C-B2`)**: For Family `H`, the `float32 + eps=1e-5` underflow diagnostic (`float32_eps1e5_underflow`) is stored strictly under **`audit.json["diagnostics"]["float32_eps1e5_underflow"]`** and NEVER inside `audit.json["variants"]`, so `benchmarks/score.py::classify_failure` never treats it as a competing trap label or induces spurious `ambiguous` attributions.

### 3.3 Mandatory Pre-Generation Safety & Multi-Ledger Zero-Overlap Guards (`B3`, `A9`)

- **Mandatory P2a Burned Ledger (`B3`)**: Both `--mode pilot` and `--mode confirmatory` fail closed unless `benchmarks/BURNED_REGISTRY_P2A.json` exists, is git-tracked, and contains all `90` P2a confirmatory entries (`80 RQ2_R` + `10 RQ2_R_oos`, suite `rq2_p2a_confirmatory*`, seeds `7300–7389`).
- **Confirmatory Tag & Drift Guard (`B3`)**: `--mode confirmatory` (`7400–7599`) fails closed unless `--allow-p2b-post-prereg` is passed, annotated git tag `prereg-v2b` exists, working tree is clean on all frozen paths, AND `git diff --quiet prereg-v2b -- <frozen_paths + BURNED_REGISTRY_P2A.json>` passes (in git-less OCI containers, `_verify_p2b_prereg_sha_table` parses §6.1 of `docs/PREREG_V2B.md` and verifies every 64-hex SHA-256 digest against disk, failing closed on any `PENDING_` or mismatch).
- **Zero-Overlap Multi-Ledger Check**: `assert_zero_overlap(out_dir, require_source_meta=True)` runs against ALL `benchmarks/BURNED_REGISTRY*.json` ledgers without `allow_suites`. Prior to generating `confirmatory` (`7400–7599`), both `dev-npi` (`8390–8399`) and `pilot` (`8200–8291`) are registered into `benchmarks/BURNED_REGISTRY_P2B_PILOT.json` and committed.
- **Strict Overwrite Allowlist (`A9`)**: `--overwrite-out-dir` refuses any non-allowlisted target, any suite already present in `BURNED_REGISTRY*.json`, and any path outside `tempfile.gettempdir()` or direct `benchmarks/rq2_p2b_*`.

---

## 4. Pinned Models, Serving & Execution Stack

Identical pinned stack as `docs/PREREG_V2A.md` §3 (`qwen4`: `Qwen/Qwen4-35B-A3B-FP8` rev `96ea0a85...`, `T=0.2`; `gemma4`: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` rev `24225d6f...`, `T=1.0, top_p=0.95, top_k=64`, local Jinja template `afdbb2ab...`; single Colab G4 RTX PRO 6000 Blackwell 96 GB running pinned `vllm==0.35.0rc1.dev910+g807e9d0be`; rootless Podman `localhost/geo-rsi-sandbox:v1 --network=none --read-only --memory=4g`; `max_steps=40`, `cmd_timeout_s=180`, `http_timeout_s=360.0`, `max_attempt_seconds=900.0`). Missingness taxonomy (`ITT` fail vs `transport_error` pairwise complete-case + `itt_transport_missing_as_fail` + `wall_timeout_as_missing`) is inherited verbatim from `docs/PREREG_V2A.md` §4.5.

---

## 5. Pre-Registration Stage Gates & Tagging Sequence

*Amendment A2 (§2.6): Stages 1–2 (`C-B1` NPI) are void. Replacement order: A2 `R/N/S` adoption calibration (any time before Stage 3) → Stage 3 begins with the unscored pilot `a7_active` block → adoption labels → tag `p2b-pred-v1` → remaining pilot arms, scoring, qualification → tag `prereg-v2b` → Stage 4. A2.1 (§2.7): probe materials are frozen first (§6.1, `PROBE_PROVENANCE_SHA256`). The label block runs into its own out-root. `--check-lock` must pass before any pilot rollout is scored. The confirmatory plan follows the §2.7 branch table.*

1. **Stage 0 (Current — Draft `docs/PREREG_V2B.md`)**: Commit `docs/PREREG_V2B.md` with verbatim `NPI_NAIVE_AUTHOR_PROMPT` (`37abd3f41b26...`) and blinded dual-author protocol (§2).
2. **Stage 1 (`C-B1` Script Authoring & Pre-Commit)**: Run fresh zero-tool blinded sessions of `gemini-4-neon-high` (`naive_a`) and `gemini-4-carbon-high` (`naive_b`) across `R, N, S, N4, P, V, F, H`; verify `0` tool calls per transcript; commit all 16 scripts under `benchmarks/p2b_npi_scripts/<family>/{naive_a,naive_b}.py` and record all 16 SHA-256 digests in §6.2 **before** running `score_p2b_npi.py`.
3. **Stage 2 (`R/N/S` Calibration + Candidate NPI -> Tag `p2b-pred-v1`)**: Run `score_p2b_npi.py` on `R, N, S` (`8000–8199`), confirm `R -> pred_le_0, N -> pred_gt_0, S -> pred_gt_0`, record calibration `report_sha256`s in §6.3, generate `dev-npi` (`8390–8399`), score `N4, P, V, F, H` with mandatory `--expected-sha-a/b` and `--rns-calibration-report`, record results in §6.3, and cut annotated tag **`p2b-pred-v1`**.
4. **Stage 3 (Post-P2a Ledger + Pilot `8200–8291` -> Tag `prereg-v2b`)**: After P2a finishes and `benchmarks/BURNED_REGISTRY_P2A.json` (`90` entries) is committed, generate & execute P2b pilot (`12` cases/family in `8200–8291`), apply §1.2 qualification criteria to select families per the §2.7 `(L, G)` branch table, register pilot cases into `benchmarks/BURNED_REGISTRY_P2B_PILOT.json`, populate every `PENDING_PRE_TAG_FREEZE` row in §6.1 with live 64-hex SHA-256 digests, and cut annotated tag **`prereg-v2b`**.
5. **Stage 4 (Post-Tag Sealed Confirmatory `7400–7599`)**: Generate `benchmarks/rq2_p2b_confirmatory/` (`4` families × `50` = `200` sealed instances) via `gen_p2b_families.py --mode confirmatory --allow-p2b-post-prereg`, verify `200/200 quality_ok`, `IoU <= 0.25`, and `0` multi-ledger collisions, execute confirmatory rollouts under operational blinding, and unblind once.

---

## 6. Frozen Code, Ledger & NPI Integrity SHA-256 Tables

### 6.1 Frozen P2b Code & Ledger Table (Verified by `benchmarks/gen_p2b_families.py::_verify_p2b_prereg_sha_table`)

Exact 3-column table format ``| `<rel/path>` | <role> | `<64-hex sha256>` |`` parsed fail-closed in git-less OCI containers (`PENDING_PRE_TAG_FREEZE` MUST be replaced with exact 64-hex SHA-256 digests immediately prior to `git tag -a prereg-v2b`). *A2.1 (§2.7 `B4`): the rows of the probe materials (`gen_p2b_families.py`, `p2b_capsules.py`, the five active tools) were filled on 2026-12-19, before any candidate rollout. They must still hold these values at `p2b-pred-v1` and at `prereg-v2b`.*

| Artifact Path | Role in Confirmatory P2b (`prereg-v2b`) | Full SHA-256 Digest |
| --- | --- | --- |
| `benchmarks/gen_p2b_families.py` | Parameterized 5-family P2b benchmark generator (`IoU <= 0.25`, `80` slots, `B3`/`B5`/`N2` guards) | `587bb08ec8cdeef0aad142479833bf31cf442500f4d33cf23c9645bfaf668755` |
| `benchmarks/score_p2b_npi.py` | Deterministic NPI pre-pilot scoring & fail-closed R/N/S calibration harness (`B6`) | `7c9876f1e6a86daf5bee351972e77e2f16205ffd2e8d70f3057c08d7c2a2788d` |
| `benchmarks/score.py` | Frozen five-state calibrated scorer (unchanged from `prereg-v1.1`) | `ef1d95591613b967497c2b2e4241bbdba5ff2ed2d29e15970be60a8c7bb642da` |
| `benchmarks/registry.py` | Frozen multi-ledger burned registry & seed bands (unchanged from `prereg-v2a`) | `9258e176172dda00e84bb5a6fdc093571ee8bf111edee4af5a435202e90325b6` |
| `tools_rq2/deaccumulate.py` | Frozen Family `N4` active tool (unchanged from `prereg-v1.1`) | `7ae7afcaed5cd809fb4cb2d5850a7f2ac0ed2828046c7e2d8e53f4eb8010be72` |
| `tools_rq2/p2b_capsules.py` | P2b capsules (`K_N4`, `K_P`, `K_V`, `K_F`, `K_H`), `PLACEBO_CUE`, `TOOL_ENCAPSULATION_NOTES` | `3fa3c8633afe36d3f1f368381d20d557898359ac14418baec7ac948864c14061` |
| `tools_rq2/conservative_resample.py` | Family `P` O1–O6 active non-oracle tool (exact polygon-overlap count conservation) | `1d35b3005e44cba377e1c7bb1c55d84a1afff67d0cce3f737ba8f7f5aa8e8da3` |
| `tools_rq2/vector_clean.py` | Family `V` O1–O6 active non-oracle tool (multi-layer GeoPackage repair & dissolve) | `235abbd3628702ce8730878bf5b7b1fa780cb5edf2862945ac439c0b07da5579` |
| `tools_rq2/gauge_datum.py` | Family `F` O1–O6 active non-oracle tool (vertical datum, river profile, 8-conn mask) | `730667f8a5ff11e5dbd8ea87e2c3bc0af03c516e22cc1f20e4cbb4a646458f59` |
| `tools_rq2/hydro_flow.py` | Family `H` O1–O6 active non-oracle tool (Barnes Priority-Flood `eps=1e-3`, ESRI D8, `flow_acc`) | `8990ae471185efe85d93d8e913e9be5bbc2f176affdc87bda4caa1b0fba2ff4b` |
| `benchmarks/BURNED_REGISTRY_P2A.json` | Git-tracked P2a burned ledger (`90` confirmatory instances `7300–7389`, committed post-P2a) | `7d6ae28155895cbdd7f73455874184631e491bf5428e5d497fa2fe4bf87be6ea` |

### 6.2 Pre-Committed Blinded NPI Naive Script Digests (`C-B1`, Populated Prior to Running `score_p2b_npi.py`)

#### Attempt 1 (`e3f0bc2`) — VOID (calibration failed, §6.3; kept as record)

- **Fixed `NPI_NAIVE_AUTHOR_PROMPT` SHA-256**: `37abd3f41b26293004ed619fc2457bd6b3b9526520efca4d3b2be736f531d9c5` (`1,272` bytes UTF-8).
- **Authors**: `naive_a` = `gemini-4-neon-high` (`0` tool calls), `naive_b` = `gemini-4-carbon-high` (`0` tool calls), `author_mode = "blinded_dual_model_one_shot"`.
- **Authoring record (2026-12-19 UTC)**: Authored via AI Studio Interactions v1 (`benchmarks/author_p2b_npi.py`; `gemini-4-carbon` long decodes finished with `benchmarks/continue_p2b_npi.py`), `0` tool calls across all `27` decode segments; per-script provenance in `results/p2b_npi_pred_v1/authoring_manifest.json`; execution deviations in `prereg/DEVIATIONS.md` §7 (`DEV-P2B-01`).

| Family | Script Path (`naive_a.py` / `naive_b.py`) | Pre-Run SHA-256 Digest |
| --- | --- | --- |
| `R` *(cal)* | `benchmarks/p2b_npi_scripts/R/naive_a.py` | `7a3008b70d8511025d711d43fe0b7622eb976c62a6057f67f081f564d4135a78` |
| `R` *(cal)* | `benchmarks/p2b_npi_scripts/R/naive_b.py` | `49a674a39b4b207e5a249bb5f64f0e22c1344dbe444ff67f373455dd1bab163d` |
| `N` *(cal)* | `benchmarks/p2b_npi_scripts/N/naive_a.py` | `f9049b19b635042472a82955f8e2103821536c71d9eb9985e48c94511865cbdb` |
| `N` *(cal)* | `benchmarks/p2b_npi_scripts/N/naive_b.py` | `82a2be3151d28a41059475d66148ba12afd1f242a3852ccb6bb0b3062ac24215` |
| `S` *(cal)* | `benchmarks/p2b_npi_scripts/S/naive_a.py` | `4f1a3b46b99411097dc61f11dc5f2e82a0a94c692ba7218b2b07b10f6531df6c` |
| `S` *(cal)* | `benchmarks/p2b_npi_scripts/S/naive_b.py` | `8b77dd0a3fbf65b207c02dbcbc0e09e97776f3dcff1553452db0cef429d35b67` |
| `N4` | `benchmarks/p2b_npi_scripts/N4/naive_a.py` | `9bc95b549a4e36094d365d8383df4a4c86122bfa7cabe873baf470ef2a490328` |
| `N4` | `benchmarks/p2b_npi_scripts/N4/naive_b.py` | `ca976e4c3f04870292d65d6836ca5f52698cd81a413b49afb3cbf2aa7ec4c4a1` |
| `P` | `benchmarks/p2b_npi_scripts/P/naive_a.py` | `0c94f5310755547b7da35f8d31bd7fbf76bf267b33f4ca640dbc47fb2a91e804` |
| `P` | `benchmarks/p2b_npi_scripts/P/naive_b.py` | `3679f0d1f3270b555c8c085c7c44a94bacc6ef0c7e05246700a9877dc89ebee4` |
| `V` | `benchmarks/p2b_npi_scripts/V/naive_a.py` | `03f57c1c4b6c757f5bf3f20e3ac06d92af3deff927490e9e5ee200573a4ece1b` |
| `V` | `benchmarks/p2b_npi_scripts/V/naive_b.py` | `5bcbf426594e15a7d02b248aa2f652dee4c89c5b4aa7286fc8c63bf7290611ab` |
| `F` | `benchmarks/p2b_npi_scripts/F/naive_a.py` | `3012ac4e4d647cc0855c556a01bfd2e8534ad930d5c5ee157eed152d1472a865` |
| `F` | `benchmarks/p2b_npi_scripts/F/naive_b.py` | `f5824373e0b03c14644ea9cb46ff856b81201ff6689b4e5f19c5c079c466383f` |
| `H` | `benchmarks/p2b_npi_scripts/H/naive_a.py` | `6bcf2556aa5386bd17f80596e40d1e453173425764febdc198723dbf4d0041b0` |
| `H` | `benchmarks/p2b_npi_scripts/H/naive_b.py` | `a2273b09b5cd155b4866775a8106ddadf1b568c1cf97da45c9116987d467359c` |

#### Attempt 2 (Amendment A1, §2.5)

- **Authors**: `naive_a` = `gemini-4-helium` (`thinking_level=minimal`, `T=0`), `naive_b` = `deepseek-ai/deepseek-v4.1-flash-maas` (non-thinking, `T=0`); same prompt and materials as attempt 1.
- **Authoring record** (2026-12-19, run `v2_20261219T034044Z`): 16/16 single-call responses complete (`completed` / `stop`), `0` tool calls, one `python` block each; transcripts and manifest in `results/p2b_npi_attempt2/`. SHAs below were committed before any attempt-2 script was executed.

| Family | Script Path (`naive_a.py` / `naive_b.py`) | Pre-Run SHA-256 Digest |
| --- | --- | --- |
| `R` *(cal)* | `benchmarks/p2b_npi_scripts_v2/R/naive_a.py` | `2dd72dc1049c079f1279e3011aef041ab5360cb632c4022328cc53d5f47cc6af` |
| `R` *(cal)* | `benchmarks/p2b_npi_scripts_v2/R/naive_b.py` | `7d2714a9aed8a8570dc73f478cee2271bbb37a8c455b64ea2c9a790c9d91f0e7` |
| `N` *(cal)* | `benchmarks/p2b_npi_scripts_v2/N/naive_a.py` | `03acfbc631667779aa73e4fae9d7b3705ba76ef3e5b71ba711e2ce0c55683496` |
| `N` *(cal)* | `benchmarks/p2b_npi_scripts_v2/N/naive_b.py` | `f9f148b475ba87dea3802d12a305dcdd592c8c581d39c931cb7ee24535cf26a3` |
| `S` *(cal)* | `benchmarks/p2b_npi_scripts_v2/S/naive_a.py` | `7712c9d7b9fd641a65c5a9d6b3025987bdb90a5f2921fad3d8febb0eeaa352d1` |
| `S` *(cal)* | `benchmarks/p2b_npi_scripts_v2/S/naive_b.py` | `381a71ade77301bfa2712936633074f4b87cf972a3c51f4347b07f775ec8c4d0` |
| `N4` | `benchmarks/p2b_npi_scripts_v2/N4/naive_a.py` | `6122e30947b8d90d7d48bfa8f5e547437525429ade8257d6292bf6e0a45abc32` |
| `N4` | `benchmarks/p2b_npi_scripts_v2/N4/naive_b.py` | `903afcc4855c9c6390667ee42e4f81c80cfec6dc21b1040949a310cdf1b96f1b` |
| `P` | `benchmarks/p2b_npi_scripts_v2/P/naive_a.py` | `67b77ffdb77f2241dee5a3801cf73af3fe75ff5b105a1733fa9e58a33bfe38ea` |
| `P` | `benchmarks/p2b_npi_scripts_v2/P/naive_b.py` | `9689e3d5537c098edccbdc375e4057aeb8343750af7c99617b4a6f878a757828` |
| `V` | `benchmarks/p2b_npi_scripts_v2/V/naive_a.py` | `a41ad78615e00e807b60b7a6021d8a0fd25363bc89d1b0b0690350b59f9af486` |
| `V` | `benchmarks/p2b_npi_scripts_v2/V/naive_b.py` | `f7233d04aeda79d60c383fba3df716c3fb3f804ffdc594c3f89239dff88cd917` |
| `F` | `benchmarks/p2b_npi_scripts_v2/F/naive_a.py` | `1c1c2669d53e996f289c97cd62e4e8ed8e80d5702bb4df62da05fe910f5897b5` |
| `F` | `benchmarks/p2b_npi_scripts_v2/F/naive_b.py` | `016813f65a16fffa9fddf68b99889c841ed9e5c276d0369160d123feec196863` |
| `H` | `benchmarks/p2b_npi_scripts_v2/H/naive_a.py` | `0b8e73c607a9cf3247ced75210a999953e88e65bf042472c4d9e2197fc5d96e5` |
| `H` | `benchmarks/p2b_npi_scripts_v2/H/naive_b.py` | `0d26a9cf2c09fb37bed8660abc7c8bfcb9a5e8cede06f2e3e7b72712351db6dd` |

### 6.3 NPI Calibration & Candidate Prediction Lock Table (Populated Prior to Tag `p2b-pred-v1`)

#### Attempt 1 (void)

| Family | Role | Dev Case Band | `naive_a (E, W, L)` | `naive_b (E, W, L)` | Locked Classification | Report `report_sha256` |
| --- | --- | --- | --- | --- | --- | --- |
| `R` | Calibration (`pred_le_0`) | `8000–8199` | `(1, 0, 488)` | `(0, 0, 597)` | `pred_gt_0` — **CALIBRATION FAIL** (expected `pred_le_0`) | `217ee29da2f1ee96252f4a399ff75c6171e24d9c0394f76bf4909e0a8c830bde` |
| `N` | Calibration (`pred_gt_0`) | `8000–8199` | `(1, 1, 496)` | `(1, 1, 688)` | `pred_gt_0` | `573f7fe728a6dc79f877b048f518c9d4b50c5102dee7cdc080459a3ac5497e88` |
| `S` | Calibration (`pred_gt_0`) | `8000–8199` | `(1, 0, 338)` | `(1, 0, 406)` | `pred_gt_0` | `2be2262fd4fbe534d45f379ae27f4fffce9279d1f00301dfd15a5d9a36af427e` |
| `N4` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2)` | `N/A` |
| `P` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2)` | `N/A` |
| `V` | Candidate (backup) | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2)` | `N/A` |
| `F` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2)` | `N/A` |
| `H` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2)` | `N/A` |

**Calibration outcome (2026-12-19, `0af0b97`)**: `R/N/S` calibration **FAILED** (`R -> pred_gt_0`). Per §2.4.2 the protocol halts fail-closed: no candidate family is scored, no `p2b-pred-v1` tag is cut under this protocol, and `H6` family selection via `C-B1` NPI is void. Details and the decision record: `prereg/DEVIATIONS.md` §7.6.

#### Attempt 2 (Amendment A1)

| Family | Role | Dev Case Band | `naive_a (E, W, L)` | `naive_b (E, W, L)` | Locked Classification | Report `report_sha256` |
| --- | --- | --- | --- | --- | --- | --- |
| `R` | Calibration (`pred_le_0`) | `8000–8199` | `(1, 0, 144)` | `(1, 1, 69)` | `pred_gt_0` — **CALIBRATION FAIL** (expected `pred_le_0`) | `9feaf63e4a90584333e662301c7f269f23fcfe52bc5f1738d476b95d12aeabc4` |
| `N` | Calibration (`pred_gt_0`) | `8000–8199` | `(1, 0, 140)` | `(1, 1, 66)` | `pred_gt_0` | `6df8f49aa660dab407f3fbd07fea483b7d122984a8e7ce17b37d0fce19c61064` |
| `S` | Calibration (`pred_gt_0`) | `8000–8199` | `(1, 0, 164)` | `(1, 1, 73)` | `pred_gt_0` | `1501f5ab425d4b8a0b56a985bd90a8f3e4bbc6ce3c0ad4bd40bd8bcabcafec2f` |
| `N4` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2 / §2.5)` | `N/A` |
| `P` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2 / §2.5)` | `N/A` |
| `V` | Candidate (backup) | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2 / §2.5)` | `N/A` |
| `F` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2 / §2.5)` | `N/A` |
| `H` | Candidate | `8390–8399` | `NOT_SCORED` | `NOT_SCORED` | `NOT_SCORED (fail-closed, §2.4.2 / §2.5)` | `N/A` |

**Calibration outcome (2026-12-19, scripts `5539a99`)**: `R/N/S` calibration **FAILED** again (`R -> pred_gt_0`). `naive_a` returned a correct answer on all three `R` cases (`W = 0`), so no `L` threshold can yield `pred_le_0` for `R`; `naive_b` was silently wrong on every `R`, `N` and `S` case. Attempt 2 was the final authoring attempt (§2.5): the protocol halts fail-closed, no candidate family is scored, no `p2b-pred-v1` tag is cut, and `H6` family selection via `C-B1` NPI is void. Details: `prereg/DEVIATIONS.md` §7.8.

### 6.4 Amendment A2 Adoption-Probe Instrument Digests (Committed Before Any Probe Rollout)

*A2.1 (§2.7): digests updated on 2026-12-19, after the `R/N/S` calibration and before any candidate rollout. The calibration ran under `run_rq2_p2b.py` `a71b4afe…4009`, `score_p2b_adoption.py` `136387a4…4cef` and `test_p2b_adoption.py` `5b7db3a1…74c8` (commit `56e10bc`). Under the A2.1 scorer its `families`, `checks` and `rule` reproduce byte-for-byte. `gen_p2b_families.py::_verify_p2b_prereg_sha_table` also parses these rows at confirmatory generation.*

| Artifact Path | Role | Full SHA-256 Digest |
| --- | --- | --- |
| `run_rq2_p2b.py` | P2b rollout orchestrator (execution only; P2b arm policies; `R/N/S` `a7_active` via frozen Study-1 policies) | `dddbf13e7d490b9ce051e1b95cd7ce2b87786c68c9bf5e8c7ec313cc3790fa7c` |
| `benchmarks/score_p2b_adoption.py` | Outcome-blind adoption extractor, §2.6 rule, fail-closed `R/N/S` calibration gate, selection rule | `15116c47bcbafe2cd420b20608b5f28395d12e840536539de05725ecf8eca3ab` |
| `tests/test_p2b_adoption.py` | Detector, outcome-blindness, threshold, gate, selection and policy tests | `5864e25e543176abcc40fd85d0f303d8f4b0747ed2d25b2794d42bb8518ea164` |

| Step | Report | `report_sha256` |
| --- | --- | --- |
| `R/N/S` calibration (`rq2_rns_pilot`, `96` rollouts) | `results/p2b_adoption/calibration.json` | `d842501f821844da8d906c953bf76a6e7f690c77361e7f738d18bc642015bf8c` |
| Candidate labels (pilot `a7_active`, `120` rollouts) → tag `p2b-pred-v1` | `results/p2b_adoption/labels.json` | `74f83c22d60e0096a7c9271cbb628604f3409f8fe47683e5b169cbae83b8a4ad` |

**A2 calibration outcome (2026-12-19, instrument at `56e10bc`)**: `R/N/S` calibration **PASSED**. `96/96` rollouts ended `final`. There were no transport errors and no invalid rollouts.

| Family | `qwen4` adopted | `gemma4` adopted | Pooled | Label | Expected |
| --- | --- | --- | --- | --- | --- |
| `R` | `14/16` | `3/16` | `0.531` | `pred_le_0` | `pred_le_0` ✓ |
| `N` | `16/16` | `16/16` | `1.000` | `pred_gt_0` | `pred_gt_0` ✓ |
| `S` | `16/16` | `16/16` | `1.000` | `pred_gt_0` | `pred_gt_0` ✓ |

Every adoption was a logged shell call; no rollout counted through the subprocess-only clause. Serving: vLLM `0.35.0rc1.dev910+g807e9d0be` on one Colab G4 (RTX PRO 6000), `qwen4` then `gemma4` hot-swapped in place. Provenance is in `results/p2b_adoption/calibration_provenance/`. Supplementary trajectory-tree digest of the calibration block (A2.1 `--tree-digest`; `runs/` is git-ignored): `c5def2393584b85cb1f4a867477bd60563bb80474c72112c2149efbbb6debf42` (`602` files).
