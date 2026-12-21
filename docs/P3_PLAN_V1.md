# Lightweight Pre-Registration (`p3-plan-v1`): P3 Author & Self-Compilation Ladder

- **Document Status**: `PRE-TAG DRAFT — FRONTIER 9/9 AUTHORING & Q3-3 AUDIT ARCHIVED (REQ-006 / REQ-007 APPROVED); ZERO 30B SELF-AUTHORING & ZERO P3 EVAL ROLLOUTS EXECUTED (PENDING BURNED_REGISTRY_P2A.json COMMIT & git tag p3-plan-v1)`
- **Repository**: `geo-rsi-infra` (NeurIPS 2027 Evaluations & Datasets Track — *Procedural Knowledge Carrier Form in Open-Weight GIS Agents*)
- **Study Scope & Statistical Status**: **Descriptive / Mechanism Generalization Study** — does **NOT** spend confirmatory Type-I error ($\alpha$) from Study 1 (`prereg-v1.1`, `7000–7299`) or Study 2 (`prereg-v2a`, `7300–7389`). All P3 contrasts are reported with two-level (`artifact × task`) descriptive confidence intervals, per-artifact dispersion, and usable-tool yield rates.
- **Predecessor Immutable Freeze Tags**: `rq2-spec-v0`, `e3-plan-v1` (`6902ea9`), `prereg-v1` (`cdeeeef2`), `prereg-v1.1` (`f50a6a8b` → Study 1 archived at `8c2d4ad`), `prereg-v2a.1` (`d68f0dc`).
- **Immutability, Anti-Leakage & Secret-Hygiene Attestation**:
  1. **Zero edits** to any Study-1 or P2a frozen file (`rq2_runner.py`, `run_rq2_p2a.py`, `analyze_rq2_p2a.py`, `run_rq2_confirmatory.py`, `analyze_rq2_confirmatory.py`, `benchmarks/gen_rq2_rns.py`, `benchmarks/registry.py`, `benchmarks/score.py`, `tools_rq2/*`, `eval_kernel.py`, `policy.py`, `sandbox_podman.py`, `docs/PREREG_V1.md`, `docs/PREREG_V2A.md`).
  2. Zero files inside `evolution/e3_s900*/` have ever been read, inspected, or referenced.
  3. The sealed P3 evaluation pool `benchmarks/rq2_p3_eval/` (`7700–7819`) **does not exist prior to `git tag -a p3-plan-v1`** and is generated deterministically strictly post-tag with `--allow-p3-post-plan`, after `BURNED_REGISTRY_P2A.json` is committed so multi-ledger `assert_zero_overlap` checks against all prior pools (`BURNED_REGISTRY.json`, `BURNED_REGISTRY_POSTPREG.json`, `BURNED_REGISTRY_P2A.json`).
  4. Google AI Studio credentials (`~/.config/geo-rsi/aistudio_api_key`) are loaded strictly in memory and never printed, logged, or persisted in any artifact or exception string.

---

## 1. Scientific Objective & Disciplined Framing (`Q3-1`, `Q3-7`, `Q3-10`)

Study 1 (`prereg-v1.1`, `3,600` rollouts) established that executable active tools (`a7_active`) outperform information-aligned prose (`a5_passive_ksys`, `a6_passive_kstdout`) overall (`+17.67 pp`, `−52.18%` completion tokens) and dramatically on Families `N` (`+45.00 pp`) and `S` (`+31.00 pp`), while reversing on Family `R` (`−23.00 pp`) due to voluntary non-invocation and post-tool raw-DN overwrite. Because Study 1 used human-researcher-authored capsules `K_f` and tools (`H`), an essential external-validity question remains:

> **Does the executable carrier advantage depend on human researcher engineering, or does it persist when both prose and tools are authored by (1) a frontier model (`F`) without access to human `K_f`, or (2) the 30B executor model itself compiling `K_f` offline (`tool_SelfCompile`) vs refining `K_f` in prose under identical feedback (`text_SelfRefine`)?**

### Disciplined Framing Contract (`Q3-7`)

- **Primary Main-Text Framing**: The contrast `tool_SelfCompile − a5_H` (and `tool_SelfCompile − text_SelfRefine`) is framed factually as **offline compilation vs test-time implementation** — compiling procedural domain conventions once offline into reusable deterministic code with 6-example pass/fail verification, versus repeatedly implementing those conventions from prose at test time.
- **Mechanistic Discussion Restriction**: Any interpretation in terms of *"cognitive load decoupling"* is reserved strictly for the **Discussion** section and **explicitly conditioned on observed completion-token GMR and turn-count reductions** (i.e., if `tool_SelfCompile` fails to reduce completion tokens or turns relative to `a5_H` / `text_SelfRefine`, no cognitive-load claim is made).
- **Exploratory Cross-Pairing (`Q3-10`)**: Cross-model tool transfer (running `qwen4`-compiled tools under `gemma4` and `gemma4`-compiled tools under `qwen4` on an anchor subset) is noted solely as a low-cost **exploratory** follow-up outside the core `1,440`-run P3 budget.

---

## 2. Experimental Design: 6-Arm Ladder & Multi-Artifact Variance Control (`B5`, `Q3-2`, `Q3-6`)

### 2.1 Arm Matrix (`1,440` Evaluation Runs ≈ `128 CU`)

All 6 arms are evaluated paired on the **exact same 40 sealed evaluation instances per family** (`7700–7819`, `120` instances total across `R / N / S`) for both pinned 30B open-weight models (`qwen4`: `Qwen/Qwen4-35B-A3B-FP8`; `gemma4`: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`), totaling `6 × 3 × 40 × 2 = 1,440` evaluation runs (`~128 CU`):

| Arm Key | Carrier Form | Author | Inputs During Authoring | Repair / Revision Budget | System Prompt Pointer (`Q3-5`) |
| --- | --- | --- | --- | --- | --- |
| `a5_H` | System prose (`K_f`) | Human researcher (`H`) | Frozen `tools_rq2/capsules.py` | N/A (frozen) | `format_tool_pointer(["inspect_geo.py"])` + verbatim `K_f` |
| `a7_H` | Active CLI tool | Human researcher (`H`) | Frozen `tools_rq2/{radiometry,osm_graph,gtfs_service}.py` | N/A (frozen) | Plain Study-1 `format_tool_pointer(["inspect_geo.py", act_name])` |
| `tool_SelfCompile` | Active CLI tool | Same 30B model (`qwen4`→`qwen4`, `gemma4`→`gemma4`) | Frozen `K_f` + 6 authoring examples (`8360–8377`) + zero-leak binary pass/fail feedback | Max `3` rounds (initial + up to `2` repair rounds) | Plain Study-1 `format_tool_pointer(["inspect_geo.py", act_name])` |
| `text_SelfRefine` | System prose (refined `K_f`) | Same 30B model (`qwen4`→`qwen4`, `gemma4`→`gemma4`) | Frozen `K_f` + **exact same** 6 authoring examples (`8360–8377`) + **exact same** zero-leak binary pass/fail feedback | Max `3` rounds (matched token/wall-clock logging; soft cap `<= 1.5 × len(K_f)` words) | `format_tool_pointer(["inspect_geo.py"])` + refined prose capsule |
| `text_F` | System prose | Frontier `gemini-4-neon` (`flex + medium`, **NO `K_f`**) | 1 round of own 6-example bare trajectories (`8360–8377`) + zero-leak binary pass/fail outcomes | Drafted in same session as `tool_F` (updated only if `tool_F` O2/Gate-2 repair alters a domain rule; soft cap `<= 1.5 × len(K_f)` words) | `format_tool_pointer(["inspect_geo.py"])` + frontier prose capsule |
| `tool_F` | Active CLI tool | Frontier `gemini-4-neon` (`flex + medium`, **NO `K_f`**) | 1 round of own 6-example bare trajectories (`8360–8377`) + zero-leak binary pass/fail outcomes | Up to `3` rounds of O2 static linter + Gate-2 Podman smoke validation (same session as `text_F`; no synthetic example passes) | Plain Study-1 `format_tool_pointer(["inspect_geo.py", act_name])` |

- **Closing Feedback & Contract Asymmetry (`Q3-2`, GPT §11, `B1`/`B2`)**:
  - `run_p3_authoring.py::FAMILY_TOOL_CONTRACTS` contains **pure I/O and non-Oracle interface contracts ONLY** (CLI shape, input/output file types, and non-Oracle prohibitions — ZERO domain rules, ZERO mention of `BOA_ADD_OFFSET`, `absent=0`, `QA_PIXEL`, `highway` allowlists, `access` values, `oneway`/`roundabout`, node-via turns, `calendar_dates`, `exact_times=1`, or `"noon minus 12h"`). Frontier `F` therefore receives zero human `K_f` leakage, and `tool_SelfCompile` receives zero extra domain hints relative to `text_SelfRefine`.
  - Including `text_SelfRefine` under the **exact same 30B model, exact same 6 authoring examples, exact same zero-leak pass/fail feedback, and exact same 3-round revision loop** separates pure feedback-driven prose refinement (`text_SelfRefine − a5_H`) from executable code compilation (`tool_SelfCompile − text_SelfRefine`).
  - **Honest format-check distinction**: `tool_SelfCompile` runs non-domain syntax/CLI runnability + Gate-2 sandbox smoke checks (necessary to test whether generated Python executes), while `text_SelfRefine` runs a symmetric non-domain prose format check (`check_capsule_format`: non-empty multi-clause structure, no fenced code blocks, no oracle file references, plus soft word-cap logging). Both arms retain the **best** round across the 3-round loop (`selected_round`, never blindly overwriting with a degraded final round) and never save raw prose as `.py`.
- **Plain `a7` Pointer Contract (`Q3-5`)**: All P3 tool arms (`a7_H`, `tool_SelfCompile`, `tool_F`) mount their tool at `/work/tools/{radiometry,osm_graph,gtfs_service}.py` with Study-1's plain `format_tool_pointer` (NO `a7_tf` cue) for direct Stage-6 comparability.
  - *Pre-Specified Post-P2a Sensitivity Rule*: If confirmatory P2a (`prereg-v2a`) rejects both `H5` (`a7_tf > a7_active`) and `H5b`, an optional secondary Family-R sensitivity (`tool_SelfCompile_tf` / `tool_F_tf`) may be appended strictly as a labeled post-P2a addendum without modifying the primary 6-arm plain-pointer P3 design.

### 2.2 Multi-Artifact Variance Control at Zero Extra Eval CU (`B5`)

Single-artifact authoring confounds carrier form with the luck of one authoring sample. To quantify artifact-level variance with **zero extra evaluation CU**:

1. Every `(author × model × family)` cell generates **`K = 3` independent authoring artifacts** (`art_0`, `art_1`, `art_2`) from 3 independent authoring sessions/seeds:
   - `F`: `3 families × 3 sessions = 9` frontier authoring sessions (each producing one paired `(text_F, tool_F)` artifact).
   - `SelfCompile`: `2 models × 3 families × 3 sessions = 18` self-compiled tools (`9` per model).
   - `text_SelfRefine`: `2 models × 3 families × 3 sessions = 18` refined capsules (`9` per model).
2. Within each family (`40` evaluation cases), `run_rq2_p3.py::partition_cases_for_artifacts` deterministically partitions the `40` cases into **`13 / 13 / 14`** disjoint blocks (`art_0: 13`, `art_1: 13`, `art_2: 14`) that are simultaneously **city-balanced** (each city's `10` cases split `3 / 3 / 4`) and **stratum-balanced** (every `h1 / h2 / h3` stratum split within `±1` across `art_0 / art_1 / art_2`).
3. **Exact Paired Blocking**: All 6 arms share the **identical** `13 / 13 / 14` case-to-artifact partition, and all 6 arms for a given case execute interleaved inside the same randomized instance block (`schedule_seed = 20261218`).

### 2.3 Counterbalanced Frontier Authoring Order (`Q3-6`)

To prevent order bias when `gemini-4-neon` authors both `text_F` and `tool_F` in the same session, generation order alternates across sessions and rotates across families (`run_p3_authoring.py::FRONTIER_ORDER_SCHEDULE`):

| Family | `art_0` | `art_1` | `art_2` | Family Balance |
| --- | --- | --- | --- | --- |
| **R** | `text_first` (`text → tool`) | `tool_first` (`tool → text`) | `text_first` (`text → tool`) | 2 `text_first` / 1 `tool_first` |
| **N** | `tool_first` (`tool → text`) | `text_first` (`text → tool`) | `tool_first` (`tool → text`) | 1 `text_first` / 2 `tool_first` |
| **S** | `text_first` (`text → tool`) | `tool_first` (`tool → text`) | `text_first` (`text → tool`) | 2 `text_first` / 1 `tool_first` |
| **Total (9 sessions)** | | | | **5 `text_first` / 4 `tool_first`** (nearest exact 50/50 split for odd $N=9$) |

`analyze_rq2_p3.py` explicitly stratifies `tool_F − text_F` by `generation_order` (`text_first` vs `tool_first`) as an order-sensitivity diagnostic.

---

## 3. Parity, Alignment, Non-Oracle & ITT Controls (`Q3-3`, `Q3-4`, `Q3-8`, `Q3-9`, `Q3-11`)

### 3.1 Clause-to-Branch Bijection Audit (`Q3-3`) & O2 Hardcoded-Constant Linter

- **Primary Parity Control (Blinded Clause-to-Branch Bijection Audit)**: Before running P3 evaluation, `run_p3_authoring.py` generates a blinded audit JSON template (`clause_branch_audit_template.json`) enumerating prose clauses alongside tool AST functions/branches for **both** `(text_F, tool_F)` **and** `(K_f, tool_SelfCompile)`. An independent clause-to-branch audit verifies information parity (`prose clause ↔ executable branch`) and flags any extra domain rule present in only one carrier. *(Status: Frontier `9/9` `(text_F, tool_F)` bijection audit completed and archived in `results/rq2_p3_frontier_authoring/{clause_branch_audit_completed.json,Q3_3_AUDIT_SUMMARY.md}`; `18/18` `(K_f, tool_SelfCompile)` pairs will be audited via the same blinded protocol after 30B self-authoring and before `run_rq2_p3.py` evaluation.)*
- **Automated O2 Non-Oracle & Hardcoded-Constant Linter (`run_p3_authoring.py::lint_tool_o2_compliance`)**:
  - Rejects/flags any tool accessing `prompt.md`, `hidden/`, `truth.json`, `audit.json`, or writing `answer.json`, or embedding task-level oracle solvers (NDVI/ΔNDVI zonal stats, Dijkstra shortest-path routing, hub departure counting).
  - **Explicit O2 Hardcoded-Constant Check**: Flags/rejects Family-R tools that hardcode Sentinel-2 `-1000` offset (either without XML parsing or as a fallback default when `BOA_ADD_OFFSET` is absent in PB03.01 XML!) or hardcode Landsat `2.75e-5` / `-0.2` without reading `*_MTL.xml`/`*_MTL.txt`.
- **Soft Prose Length Cap (`Q3-8`)**: Authoring prompts specify a soft guideline of `<= 1.5 × len(K_f)` words:
  - `K_R`: `174` words → soft cap **`261` words**
  - `K_N`: `171` words → soft cap **`256` words**
  - `K_S`: `187` words → soft cap **`280` words**
  - Valid clauses are **never** arbitrarily clipped; actual word counts and soft-cap status are logged verbatim in `metadata.json` and reported in `analyze_rq2_p3.py`.

### 3.2 Zero-Leakage Authoring Feedback & ITT Broken-Tool Policy (`Q3-9`)

- **Strict Zero-Leakage Feedback & Authoring-Loop Verification Symmetry**:
  - **Local 30B self-authoring (`tool_SelfCompile` & `text_SelfRefine`)**: Both arms run the **exact same** symmetric 3-round × 6-example 30B rollout verification loop (`8360–8377`), where feedback is filtered through `format_zero_leak_feedback` exposing **only** binary `pass` / `fail` per example, `has_answer`, `termination`, and runtime stderr (if exit code ≠ 0). Trap labels (`trap_*`), `diagnosis_state`, `audit.json`, and `hidden/truth.json` values are **never** exposed.
  - **Frontier authoring (`text_F` & `tool_F`)**: `gemini-4-neon` executes **1 round** of its own 6-example bare trajectories (`8360–8377`) receiving the same zero-leak binary pass/fail outcomes, then drafts `(text_F, tool_F)` in counterbalanced order inside the same session, followed by up to **3 rounds** of **O2 static linter + Gate-2 Podman smoke validation** on `tool_F` (with synced `text_F` update only if a domain rule changes; `round_history` logs `verification_mode: "o2_lint_and_gate2_smoke"` and `examples_passed: null`, never fabricating synthetic example pass counts).
- **ITT Broken-Tool Retention & Two-Tier Usable-Tool Definition (`Q3-9`, `A5`)**: Gate-2 Podman smoke testing (`--help` rc=0 + `py_compile` + dev-data import probe inside `localhost/geo-rsi-sandbox:v1 --network=none`) serves strictly as a repair trigger during the 3-round loop, **not** as an exclusion filter. Any tool still failing after round 3 is **retained and evaluated under Intention-to-Treat (ITT)** (`itt_retained: true`). Both `tool_SelfCompile` and `tool_F` receive ONLY pure runnability/format/non-Oracle repair feedback (`enforce_constant_check=False`); hardcoded-constant linting (`enforce_constant_check=True`) is logged strictly as post-hoc audit metadata (`R1`). `analyze_rq2_p3.py` separates **`gate2_help_passed`** from **`usable_tool = gate2_passed AND (examples_passed is None or examples_passed >= 1)`**, noting explicitly that **`gate2_help_yield_rate` is strictly apples-to-apples across `tool_F` and `tool_SelfCompile`**, whereas `usable_tool` additionally requires `examples_passed >= 1` on `tool_SelfCompile` (since `tool_F` does not run multi-round dev-example eval loops):
  1. Primary **ITT** pass rates and two-level contrasts (including broken/non-usable tools);
  2. Explicit **usable-tool yield rate** (`k / 9` per model for `tool_SelfCompile`, `k / 9` for `tool_F`, alongside apples-to-apples `gate2_help_yield_rate`);
  3. Conditional diagnostic pass rates (`pass | gate2_passed` vs `pass | gate2_failed`).
- **Cross-Run Persistent Global AI Studio Budget Fuse (`A6`)**: All 9 frontier authoring sessions share a single global `GlobalBudgetFuse` (default **`$20.00`**; realistic AI Studio Flex authoring estimate **`$15–$20`**, completed at **`$9.7402 / $20.00`** including `$0.2280` pre-reboot partial `S/art_0`, archived in `results/rq2_p3_frontier_authoring/`) initialized from prior on-disk spend across restarts, skipping completed sessions by default (`--no-resume` to force rerun) and flushing `artifacts_manifest.json` incrementally after every session and in `finally:`.

### 3.3 Train/Eval Family-N Convention Parity, Cross-Study Distinctness & `struct_key` Invariance (`Q3-4`, `Q3-11`, `N1`, `A14`)

- **Closing `Q3-4` Convention Mismatch & `A14` Study-1 Distinctness Disclosure**: In Study-1 pilot `8000–8199` and Study-1 confirmatory `7100–7199`, Family-N prompts intentionally omitted the legal `access` value set so `a1_bare` could be tested blind. Authoring `F` (which never sees `K_N`) from `8000–8199` would create an unidentifiable convention guess. Therefore, `benchmarks/gen_p3_eval.py` appends the **exact same explicit legal motor-vehicle convention block (`P3_N_ACCESS_CONVENTION_BLOCK`)** — stating drivable `highway` classes, restricted `access`/`motor_vehicle`/`motorcar` values `{no, private, military, customers}`, and `oneway` / `junction=roundabout` rules — to **both** the 6 `N` authoring examples (`8366–8371`) **and** all 40 P3 `N` evaluation prompts (`7740–7779`). **Explicit cross-study caveat (`A14`)**: Because `P3 N` prompts state these routing rules explicitly whereas Study-1 `N` prompts left them tacit, **P3 `N` is a distinct task variant from Study-1 `N`**; absolute pass rates on P3 `N` (`a5_H`, `a7_H`) must NOT be directly equated to Study-1 `N` pass rates (all P3 contrasts are strictly within-P3 paired on `7740–7779`).
- **Closing `Q3-11` `struct_key` Invariance, `B3` & `N1` Pre-Tag Guards**: Appending the convention block to `input/prompt.md` changes `content_sha256`, which must **never** mask a structural duplicate against burned suites. `benchmarks/gen_p3_eval.py` leaves `family`, `city`, `source_id`, `window`, and all `compute_struct_key` metadata fields untouched, runs explicit `verify_n_prompt_preserves_struct_key`, requires BOTH `benchmarks/BURNED_REGISTRY_P2A.json` (`90` entries covering `7300–7389`, git-tracked) AND `benchmarks/BURNED_REGISTRY_P3DEV.json` (`18` `rq2_p3_author_dev` entries covering `8360–8377`, git-tracked) plus `git diff --quiet p3-plan-v1` on frozen paths before `--mode eval`, restricts `--overwrite-out-dir` via strict allowlist (`benchmarks/rq2_p3_*` or paths outside repo root), and enforces multi-ledger `assert_zero_overlap(..., require_source_meta=True)` across all `BURNED_REGISTRY*.json` ledgers.

---

## 4. Pool Allocation, Seed Bands & Disjointness (`benchmarks/gen_p3_eval.py`)

| Pool | CLI Mode | Reserved Seed Band | Seeds | Allocation (`R / N / S`) | Family-S Disjoint Year Range | Tag Guard |
| --- | --- | --- | --- | --- | --- | --- |
| **P3 Authoring Dev** | `--mode author-dev` | `p2_pilot` (`8200–8399`) | `8360–8377` (`18`) | `6 R` (`2 h1 / 2 h2 / 2 h3`) + `6 N` (`2 h1 / 4 h2`, explicit `access`) + `6 S` (`2 h1 / 2 h2 / 2 h3`) | `2051–2054` | `assert_seed_band` + multi-ledger `assert_zero_overlap` |
| **P3 Sealed Eval** | `--mode eval` | `p3_eval` (`7700–7819`) | `7700–7819` (`120`) | `40 R` (`10 h1 / 15 h2 / 15 h3`) + `40 N` (`16 h1 / 24 h2`, explicit `access`) + `40 S` (`10 h1 / 14 h2 / 16 h3`); exact `10/10/10/10` per city in every family | `2043–2050` | **`--allow-p3-post-plan` + `refs/tags/p3-plan-v1` + clean P3 code tree** + multi-ledger `assert_zero_overlap` |

All Family-S years (`2043–2050`, `2051–2054`) are strictly disjoint from all burned `RQ2_S` pools (`2012–2022`, `2024–2042`).

---

## 5. Descriptive Statistical Analysis Plan (`analyze_rq2_p3.py`)

All P3 statistical outputs are strictly **descriptive** (no confirmatory hypothesis tests, no $\alpha$ spending).

### 5.1 Core Descriptive Contrasts (`9` Full Ladder Contrasts, `A7`)

Reported per `(family, model)`, per `family` (pooled across models), and overall equal-weight pooled across all 6 `(family, model)` cells:

1. `tool_F − text_F` (frontier-authored tool vs frontier-authored prose)
2. `tool_F − a7_H` (frontier-authored tool vs human-researcher tool)
3. `tool_F − tool_SelfCompile` (frontier-authored tool vs 30B self-compiled tool)
4. `text_F − a5_H` (frontier-authored prose vs human-researcher capsule)
5. `tool_SelfCompile − a7_H` (30B self-compiled tool vs human-researcher tool)
6. `tool_SelfCompile − a5_H` (offline compilation vs test-time prose implementation)
7. `tool_SelfCompile − text_SelfRefine` (tool compilation vs feedback-matched prose refinement)
8. `text_SelfRefine − a5_H` (pure feedback-matched prose refinement effect)
9. `a7_H − a5_H` (human baseline replication on `7700–7819`)

### 5.2 Two-Level `artifact × task` Variance Estimator & Primary Small-$K$ $t$-Intervals (`A3`)

For any paired contrast $D_{k,i} = Y_{k,i}(A) - Y_{k,i}(B)$ across $K = 3$ independent artifacts ($n_k \in \{13, 13, 14\}$, $N = \sum_k n_k = 40$, weights $w_k = n_k / N$):

- Within-artifact mean $\bar{d}_k = \frac{1}{n_k}\sum_{i=1}^{n_k} D_{k,i}$ and within-artifact mean variance $v_k = s_{w,k}^2 / n_k$.
- Task-weighted point estimate: $\hat{\theta} = \sum_{k=1}^{K} w_k \bar{d}_k$.
- Within-artifact (task-only) variance: $\widehat{\text{Var}}_{\text{within}}(\hat{\theta}) = \sum_{k=1}^{K} w_k^2 v_k$.
- Method-of-moments between-artifact variance component:
  $$\hat{\tau}^2 = \max\!\left(0,\; S_{\text{between}}^2 - \bar{v}_w\right), \quad S_{\text{between}}^2 = \frac{1}{K-1}\sum_{k=1}^{K}(\bar{d}_k - \bar{d}_{\cdot})^2, \quad \bar{v}_w = \frac{1}{K}\sum_{k=1}^{K} v_k$$
- **Two-level combined variance**:
  $$\widehat{\text{Var}}_{\text{two-level}}(\hat{\theta}) = \sum_{k=1}^{K} w_k^2 \left(v_k + \hat{\tau}^2\right) = \widehat{\text{Var}}_{\text{within}}(\hat{\theta}) + \hat{\tau}^2 \sum_{k=1}^{K} w_k^2$$
- Multi-model / multi-family pooling first averages paired differences across models on each shared instance $i$ within `(family f, artifact block k)` (absorbing shared-instance and shared-frontier-artifact correlation), applies the two-level decomposition within each family $f$, and pools equally across the $F = 3$ independent families:
  $$\hat{\theta}_{\text{pooled}} = \frac{1}{F}\sum_{f=1}^{F} \hat{\theta}_f, \qquad \widehat{\text{SE}}_{\text{two-level}}(\hat{\theta}_{\text{pooled}}) = \frac{1}{F}\sqrt{\sum_{f=1}^{F}\widehat{\text{Var}}_{\text{two-level}}(\hat{\theta}_f)}$$
- **Primary Small-$K$ Intervals (`A3`)**:
  - **Per-family primary interval (`primary_ci95`)**: Student-$t$ artifact-cluster interval **`ci95_cluster_t`** ($t_{K-1} = t_2 = 4.303$).
  - **Pooled primary interval (`primary_ci95`)**: Welch-Satterthwaite Student-$t$ interval **`ci95_satterthwaite_t`** using conservative per-family degrees of freedom $\text{df}_f = K_f - 1 = 2$ unconditionally (never jumping to $n_f - 1$ when $\hat{\tau}_f^2 = 0$), alongside fixed pooled `ci95_pooled_t` ($t_6 = 2.447$).
  - Asymptotic normal `diagnostic_ci95_z_two_level` ($z = 1.96$) and `ci95_within` are reported strictly as secondary diagnostics alongside $\hat{\tau}$, $\text{VIF}$, and per-artifact means (`art_0`, `art_1`, `art_2`).

### 5.3 Program Compute Budget Ledger & Graceful Reduction Order (`A8`)

- **Full Post-Study-1 Program Compute Ledger**:
  - Study 2 (`P2a` confirmatory, `520` runs): `~46 CU`
  - Study 3 (`P2b` remaining candidate pilot + confirmatory balanced 2v2, up to `~2,584` remaining runs after `96`-run R/N/S calibration): `~180–227 CU` remaining (`22.61 CU` calibration already spent)
  - Study 4 (`P3` authoring 30B verification + `1,440` eval runs): `~157–167 CU` (`~128 CU` eval + `~29–39 CU` 30B authoring verification) + **`$9.7402 / $20.00`** Google AI Studio Flex USD (completed, `$0` remaining)
  - **Remaining Program Demand**: **`~383–440 CU`** vs available **`422.06 CU` (Dec) + `1,000 CU` (Jan refresh) = `1,422.06 CU`** (`~3.2–3.7×` headroom once Jan refresh lands; tight against Dec-only balance).
- **Pre-Specified Graceful Reduction Order (if Jan CU refresh is delayed)**:
  1. Execute `P2a` (`~46 CU`) and `P2b` pilot (`~65 CU`) first under Dec budget;
  2. Defer optional exploratory `Q3-10` cross-pairing completely;
  3. If needed before Jan refresh, run `P3` authoring + `qwen4` eval (`~64 CU`) before `gemma4` eval (`~64 CU`), preserving full `13/13/14` 3-artifact blocking on every completed `(model × family)` cell.

### 5.4 Companion Diagnostics & Authoring Cost Ledger

- **Usable-tool yield rate** (`k / 9` per model + per-family) and ITT vs conditional `pass | gate2_passed` and `pass | usable_tool`.
- **Completion-token GMRs & avg turns** (`tool_SelfCompile / a5_H`, `tool_SelfCompile / text_SelfRefine`, `tool_F / text_F`) to govern `Q3-7` Discussion framing.
- **Frontier order-balance check (`Q3-6`)**: `tool_F − text_F` stratified by `text_first` vs `tool_first`.
- **Authoring budget ledger**: total/mean authoring prompt tokens, cached tokens, completion+reasoning tokens, Flex USD cost (for `F`), wall-clock seconds, repair rounds used, and soft word-cap compliance.

---

## 6. P3 Code Integrity Checklist (Populated Upon `git tag -a p3-plan-v1`)

| Artifact Path | Role in P3 (`p3-plan-v1`) | SHA-256 Digest |
| --- | --- | --- |
| `docs/P3_PLAN_V1.md` | Lightweight preregistration specification (this document) | `SELF_VERIFIED_BY_GIT_TAG_p3-plan-v1` |
| `benchmarks/gen_p3_eval.py` | Standalone P3 eval (`7700–7819`) & author-dev (`8360–8377`) generator | `ec7264380cba7f42b4b888039054b33416085073341194e269bbfd7314118abe` |
| `benchmarks/gen_rq2_rns.py` | Frozen Study-1 R/N/S builder module wrapped read-only by `gen_p3_eval.py` | `42a9834b02727c5fd4b79451e48fffb9708a37ad156ea6a0a5bd141e7e4c43db` |
| `benchmarks/registry.py` | Multi-ledger burned registry & seed-band enforcement | `9258e176172dda00e84bb5a6fdc093571ee8bf111edee4af5a435202e90325b6` |
| `benchmarks/score.py` | Frozen answer scorer & five-state failure classifier | `ef1d95591613b967497c2b2e4241bbdba5ff2ed2d29e15970be60a8c7bb642da` |
| `tools_rq2/capsules.py` | Frozen human domain capsules (`K_R`, `K_N`, `K_S`) & pointer formatter | `4c4e8e036c7a551011f336e1c41f363694cb79866d870d51d0a875f1176c85bb` |
| `tools_rq2/radiometry.py` | Frozen Study-1 human R active tool (`a7_H`) | `452b0ac5c57c280b35909a0298f4d87be7e7e6426cf8d696f37d61e86bdb010f` |
| `tools_rq2/osm_graph.py` | Frozen Study-1 human N active tool (`a7_H`) | `b06f6602f8589b7b8a9b1e8d577dd87dccb33d07fdd97e2ab7a63a9ab4ae86ec` |
| `tools_rq2/gtfs_service.py` | Frozen Study-1 human S active tool (`a7_H`) | `4b9c490e6838c6b3e5c9fdfbdac6a6f2e3f647cc933c3584750d31443ee2039e` |
| `run_p3_authoring.py` | Frontier `F` + local 30B `SelfCompile`/`text_SelfRefine` authoring orchestrator | `f0018bfc17ce574d29bf4b6b8a2c10b8cdcebddcfbb44fbef9c2c1f8295d84fa` |
| `run_rq2_p3.py` | Balanced `13/13/14` partitioner & 6-arm interleaved P3 eval runner | `07a7ca45882e2e5f857fb975f2d09e48a667161c2dbac64042d6e018b3b53937` |
| `analyze_rq2_p3.py` | Two-level `artifact × task` descriptive analyzer + ITT yield & budget reporter | `fe254a4814deaa88cd36cc160c7d5c944f8dd31c3fedc60d4a00f35f0b009603` |
| `benchmarks/BURNED_REGISTRY_P2A.json` | 90-entry P2a confirmatory burned ledger (`7300–7389`, committed post-P2a) | `7d6ae28155895cbdd7f73455874184631e491bf5428e5d497fa2fe4bf87be6ea` |
| `benchmarks/BURNED_REGISTRY_P3DEV.json` | 18-entry P3 author-dev burned ledger (`8360–8377`, committed pre-authoring) | `e507ba9c133ac9a3c41a6123b3be16c9422266b89eb6f684f094d44e8d98c9f8` |
