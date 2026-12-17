# Pre-Registration v2a (`prereg-v2a`): Confirmatory Family-R Adoption Manipulation (`P2a`)

- **Document Status**: `PRE-TAG FINAL — FROZEN AT git tag prereg-v2a (0 / 520 CONFIRMATORY P2A ROLLOUTS EXECUTED; PENDING FINAL opus-gate SIGN-OFF & TAG)`
- **Repository**: `geo-rsi-infra` (NeurIPS 2027 Evaluations & Datasets Track — *Procedural Knowledge Carrier Form in Open-Weight GIS Agents*)
- **Prepared Date**: 2026-12-17 (UTC)
- **Predecessor Immutable Freeze Tags**: `rq2-spec-v0` (capsule & tool freeze), `e3-plan-v1` (`6902ea9`), `prereg-v1` (`2d0ad419...` → `cdeeeef2...`), `prereg-v1.1` (`ccf64ad1...` → `f50a6a8b...`, Stage-6 `3,600 / 3,600` completed & archived at `8c2d4ad`)
- **Immutability & Anti-Leakage Attestation**:
  1. Zero Stage-6 frozen baseline files (`docs/PREREG_V1.md`, `benchmarks/BURNED_REGISTRY.json`, `benchmarks/BURNED_REGISTRY_POSTPREG.json`, `analyze_rq2_confirmatory.py`, `run_rq2_confirmatory.py`) are modified.
  2. Knowledge capsule `K_R` (`ab126692...`) and active tool `tools_rq2/radiometry.py` (`452b0ac5...`) remain **byte-identical** to `prereg-v1.1` (and `K_R` remains byte-identical to pre-E3 `rq2-spec-v0`).
  3. Zero evolved prompts or evolved tool code inside `evolution/e3_s900*/` have ever been read, inspected, or referenced.
  4. The confirmatory pool `benchmarks/rq2_p2a_confirmatory/` (`7300–7389`) **does not exist prior to `git tag -a prereg-v2a`** and is generated deterministically strictly post-tag.

---

## 1. Scientific Motivation & Stage-6 Empirical Witness

### 1.1 The Family-R Reversal Under `prereg-v1.1` (Archived at `8c2d4ad`)

In Study 1 (`prereg-v1.1`, `3,600 / 3,600` rollouts across `R / N / S × {qwen4, gemma4}`, `0` transport errors, `results/rq2_confirmatory/confirmatory_report.json` SHA-256 `8fa9ae8e...`), all four pooled confirmatory hypotheses rejected at $p < 10^{-16}$ (`H1: a7 − a5 = +17.67 pp [+12.89, +22.44]`, `H2: token GMR = 0.4782 [−52.18%]`, `H3: +41.50 pp`, `H4: +23.83 pp`). However, per-family clustered Wald decomposition revealed stark directional heterogeneity:

| Family (`N = 100` Instances, 2 Models Pooled) | `a7 − a5` (95% CI) | `a7 − a6` (95% CI) | `a7` Invocation Rate (`qwen4` / `gemma4`) |
| --- | --- | --- | --- |
| **R (Radiometry)** | **`−23.00 pp [−30.81, −15.19]`** | `−6.50 pp [−14.21, +1.21]` | `69.0%` / `38.0%` |
| **N (Directed OSM)** | `+45.00 pp [+37.31, +52.69]` | `+40.50 pp [+32.66, +48.34]` | `100.0%` / `100.0%` |
| **S (GTFS Service-Day)** | `+31.00 pp [+21.78, +40.22]` | `+37.50 pp [+29.22, +45.78]` | `100.0%` / `100.0%` |
| `N + S` Pooled (`200` Clusters) | `+38.00 pp [+32.00, +44.00]` | `+39.00 pp [+33.30, +44.70]` | `100.0%` / `100.0%` |

Both open-weight models individually reversed on Family R (`R × qwen4: −22.00 pp [−32.64, −11.36]`; `R × gemma4: −24.00 pp [−37.40, −10.61]`).

### 1.2 Forensic Decomposition of Family R (`h1/h2/h3`) & Why Causal Manipulation Is Required

Independent trajectory forensics of all `200` Family-R `a7_active` runs in Stage 6 uncovered **two distinct failure mechanisms** behind the `−23.00 pp` reversal:

| Cell & Stratum | `a5` Pass | `a7` Pass | `a7` Invoke | `pass \| caller` | `pass \| non-caller` | Forensic Finding on Failed Callers |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `R × qwen4 / h1` (25) | 92.0% | 72.0% | 36.0% | 8/9 (88.9%) | 10/16 (62.5%) | 1 downstream `trap_no_scl` |
| `R × qwen4 / h2` (38) | 84.2% | 94.7% | 97.4% | 35/37 (94.6%) | 1/1 (100.0%) | 1 partial `qa-bits`-only + 1 `max_steps` |
| `R × qwen4 / h3` (37) | 91.9% | 35.1% | 62.2% | **13/23 (56.5%)** | 0/14 (0.0%) | **`9/10` ran `calibrate` `rc=0` then read raw `products/` (`7/9` `trap_date_rule_offset`; `9/9` unfaithful self-report); all `23` callers partition cleanly into `14` strict consumers (`13/14 = 92.9%` pass) + `9` raw-band overwriters (`0/9 = 0.0%` pass)** |
| `R × gemma4 / h1` (25) | 80.0% | 56.0% | 24.0% | 6/6 (100.0%) | 8/19 (42.1%) | 0 failed callers |
| `R × gemma4 / h2` (38) | 81.6% | 15.8% | 23.7% | 6/9 (66.7%) | 0/29 (0.0%) | **`3/3` skipped/ignored `qa-bits` (`trap_qa_clear_bit_only`)** |
| `R × gemma4 / h3` (37) | 35.1% | 54.1% | 62.2% | 20/23 (87.0%) | 0/14 (0.0%) | 3 downstream errors (`a7` beat `a5` `+18.9 pp`) |

**Causal Identification Gap**: Conditioning on post-treatment `invoked_active_tool` in Stage 6 cannot establish causality (e.g., `qwen4` non-callers were concentrated in easier `h1` cases where `10/16` still passed, and calling `radiometry.py` did not guarantee consuming its output on `h3`). Furthermore, recent tool-decision research (`When2Tool`, `arXiv:2605.09252`, NeurIPS 2026) demonstrates that prompt-level steering is a non-trivial, often blunt intervention on tool invocation, unnecessary tool nudging can degrade out-of-scope accuracy (`arXiv:2609.14157`), and coding agents frequently emit unfaithful work reports (`arXiv:2611.25760`, `37.24%` rate on SWE-chat; our Stage-6 `N2` extends this to fabrication after an `rc=0` tool success). Study 2 (`P2a`) therefore directly randomizes a **family-agnostic tool-first cue (`a7_tf`)** on fresh sealed Family-R instances (`7300–7379`) to test the cue's causal effect on task accuracy (`H5`), paired with `10` out-of-scope descriptive safety controls (`R_oos`, `7380–7389`) and deterministic heuristic mediator telemetry (`used_tool_output`, `read_raw_after_tool`, `used_tool_output_strict`) to assess whether observed changes are consistent with adoption and output-consumption mediation.

---

## 2. Frozen Artifacts, Verbatim `a7_tf` Contract & Multi-Ledger Registry Integrity

### 2.1 Frozen Code, Tool & Template SHA-256 Digests

These hashes are verified prior to post-tag generation by `benchmarks/gen_rq2_rns.py::_verify_frozen_shas_against_prereg_doc(prereg_doc=REPO_ROOT / "docs" / "PREREG_V2A.md")` (using exact 3-column table syntax ``| `<rel/path>` | <role> | `<64-hex sha256>` |``):

| Artifact Path | Role in Confirmatory P2a (`prereg-v2a`) | Full SHA-256 Digest |
| --- | --- | --- |
| `tools_rq2/capsules.py` | Frozen `K_R` & uniform `format_tool_pointer` (unchanged from `prereg-v1.1`) | `4c4e8e036c7a551011f336e1c41f363694cb79866d870d51d0a875f1176c85bb` |
| `tools_rq2/radiometry.py` | Family R active non-oracle tool (O1–O6; unchanged from `prereg-v1.1`) | `452b0ac5c57c280b35909a0298f4d87be7e7e6426cf8d696f37d61e86bdb010f` |
| `tools_rq2/osm_graph.py` | Frozen Family N tool (unchanged from `prereg-v1.1`) | `b06f6602f8589b7b8a9b1e8d577dd87dccb33d07fdd97e2ab7a63a9ab4ae86ec` |
| `tools_rq2/gtfs_service.py` | Frozen Family S tool (unchanged from `prereg-v1.1`) | `4b9c490e6838c6b3e5c9fdfbdac6a6f2e3f647cc933c3584750d31443ee2039e` |
| `tools_rq2/deaccumulate.py` | Frozen backup N4 tool (unchanged from `prereg-v1.1`) | `7ae7afcaed5cd809fb4cb2d5850a7f2ac0ed2828046c7e2d8e53f4eb8010be72` |
| `tools_rq2/decoy_stats.py` | Frozen decoy tool (unchanged from `prereg-v1.1`) | `d05358de6db84f65481a79af55696cecaeb45f609c7f175f8cd4441667e50754` |
| `tools_rq2/opaque_pack.py` | Frozen opaque packer (unchanged from `prereg-v1.1`) | `5f040dedd04c3f421c4908e34df6d3d6f6fa7e46ec6e163f94ca1584b30c0b2d` |
| `rq2_runner.py` | `a7_tf` arm policy + deterministic `used_tool_output*` trajectory annotator | `b162700df144d919023ea6bf3b118388601e6ae71b8c707dd51f656aa08c3b1a` |
| `run_rq2_p2a.py` | P2a interleaved orchestrator (`R` 3-arm + `R_oos` 2-arm) & provenance guard | `c99852fdcdb4d0dd9c47949a1028a6dfeefc8f5e9141fb3cc23c0d0b68e58784` |
| `analyze_rq2_p2a.py` | P2a fixed-sequence `H5 -> H5b` SAP, sensitivities, telemetry & `R_oos` analysis | `5639f0509cd483b0f61468a068c57876da8d7e8a0038228d68120fecded35b81` |
| `analyze_rq2_confirmatory.py` | Immutable Study-1 SAP providing `clustered_wald_from_cells` (unchanged) | `ebf4d63e57e21f2fc90082a5e5aab21e01b1c858cad21fcedf5bc907fe0b2335` |
| `run_rq2_confirmatory.py` | Immutable Study-1 runner (unchanged) | `d684715cbc493d24a25ae882fc3d4b2eb32ddb1fc09e553612613916a9cf8b17` |
| `benchmarks/gen_rq2_rns.py` | Multi-ledger overlap guard + `--mode p2a-confirmatory` (`7300–7389`) & `prereg-v2a` gate | `42a9834b02727c5fd4b79451e48fffb9708a37ad156ea6a0a5bd141e7e4c43db` |
| `benchmarks/registry.py` | Multi-ledger `BURNED_REGISTRY*.json` merger (`680` entries) & new `SEED_BANDS` | `9258e176172dda00e84bb5a6fdc093571ee8bf111edee4af5a435202e90325b6` |
| `benchmarks/score.py` | Five-state scorer (unchanged from `prereg-v1.1`) | `ef1d95591613b967497c2b2e4241bbdba5ff2ed2d29e15970be60a8c7bb642da` |
| `eval_kernel.py` | Attempt kernel (`http_timeout_s = 360.0`; unchanged from `prereg-v1.1`) | `b1e59971280fafa1790c42e6578740f7270aea2c0e27527b10c98af4364eef42` |
| `policy.py` | `BASE_SYSTEM_PROMPT` & `truncate_head_tail(3500, 3500)` (unchanged) | `45b5af845f11f549bcafb62addaea158ade23f9a365eac0be463089db3da897c` |
| `sandbox_podman.py` | Rootless OCI 4G sandbox & PID>1 reaper (unchanged) | `e7f638bb9c0418ace74eff6ab5f9b311ce8e4d5fe11a06946878cb4df26bab78` |
| `colab/serve_model_local.sh` | Pinned `vllm==0.35.0rc1.dev910+g807e9d0be` serve script (unchanged) | `dbc77729fb942b19d1191907f7fe467f8fb43a333c6bce8643fa6dd9b187c270` |
| `colab/tool_chat_template_gemma4.jinja` | Pinned Gemma-4 chat template (unchanged) | `afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927` |
| `benchmarks/BURNED_REGISTRY.json` | Immutable pre-Stage-6 burned ledger (`380` instances, unchanged) | `20e2d301d33d72a726cb3c7c2d7ae0cfe38b49a7d1dfa664d14e1d09287a0038` |
| `benchmarks/BURNED_REGISTRY_POSTPREG.json` | Immutable Stage-6 sealed ledger (`300` instances `7000–7299`, unchanged) | `9f587832de1993ca0e34153036c5e6c289d70887ae3ed6b6044ecd397c9fb9a7` |

### 2.2 Verbatim `a7_tf` Cue & Knowledge Capsule Contract

- **Knowledge Capsule `K_R` (Delivered Exclusively to `a5_passive_ksys`)**: Verbatim UTF-8 bytes of `tools_rq2/capsules.py::CAPSULES["R"]` (`174` words, `1,165` bytes, SHA-256 `ab12669216fce478bca77c61c39e0ef336e4c97534d53e7c505ba8fe94006335`, `0` bytes changed since `rq2-spec-v0`).
- **Arm `a7_active`**: Identical to `prereg-v1.1` (`inspect_geo.py` + `radiometry.py` mounted `:ro` under `/work/tools/`, uniform `format_tool_pointer(["inspect_geo.py", "radiometry.py"])`, zero `K_R` prose).
- **Arm `a7_tf` (Tool-First Adoption Cue)**: Byte-identical to `a7_active` in mounted tools, sandbox, decoding, and `format_tool_pointer(["inspect_geo.py", act_name])`, differing **solely** by appending one newline and one family-agnostic sentence immediately after the tool pointer block:

```text
When a workspace tool supports a processing step you need, run it and build on its outputs instead of reimplementing that step.
```

- **O4 Zero-Domain-Leakage Attestation & `H5b` Non-Alignment Disclosure**: The `a7_tf` sentence contains **zero** mentions of radiometry, offset, `-1000`, `BOA_ADD_OFFSET`, QA bitmasks, SCL, Sentinel-2, Landsat, or any clause of `K_R`. The identical verbatim string applies across `R`, `N`, `S`, `R_oos`, and future `P2b` families. Its two clauses target the two distinct Stage-6 failure modes symmetrically: *"run it"* targets voluntary non-invocation, while *"and build on its outputs instead of reimplementing that step"* targets post-`rc=0` output discard / raw-DN recomputation. **Explicit non-alignment caveat (`H5b`)**: `a5_passive_ksys` receives no matched *"follow the specification"* cue; consequently, whereas `H5` (`a7_tf` vs `a7_active`) isolates the pure causal effect of the generic tool-first cue, `H5b` (`a7_tf` vs `a5_passive_ksys`) compares *active tool + generic adoption cue* against *uncued prose* rather than performing an information-aligned carrier comparison like Study 1 `H1`.

### 2.3 Multi-Ledger Burned Registry (`680` Protected Instances) & Disjoint `SEED_BANDS`

`benchmarks/registry.py` merges **all** `benchmarks/BURNED_REGISTRY*.json` files by default (`BURNED_REGISTRY.json`: `380` instances across 9 pre-Stage-6 suites + `BURNED_REGISTRY_POSTPREG.json`: `300` Stage-6 confirmatory instances `7000–7299` = **`680` protected entries**).

**Canonical Disjoint Seed Bands (`benchmarks/registry.py::SEED_BANDS`)**:
- `main_pool`: `(1000, 1999)`
- `rq2_confirmatory`: `(7000, 7299)` *(Stage 6, burned in `BURNED_REGISTRY_POSTPREG.json`)*
- **`p2a_conf`**: **`(7300, 7399)`** — `7300..7379` (`80` `R` cases) + `7380..7389` (`10` `R_oos` negative controls); **uninstantiated until after `prereg-v2a` tag**
- `p2b_conf`: `(7400, 7599)` *(reserved for future `prereg-v2b`)*
- `p3_eval`: `(7700, 7819)` *(reserved for P3 Author/Self-Compilation Ladder)*
- `rq2_pilot`: `(8000, 8199)` *(Stage 3/4 pilots, burned in `BURNED_REGISTRY.json`)*
- `p2_pilot`: `(8200, 8399)` *(reserved for future P2b new-family pilot)*
- `e3`: `(9000, 9099)` *(E3 fork pilot, burned in `BURNED_REGISTRY.json`)*

---

## 3. Pinned Models, Serving & Execution Stack

All P2a rollouts execute on the **identical pinned inference and sandbox stack** verified in Stage 6 (`prereg-v1.1`), with zero cross-provider mixing:

- **Serving Engine & Hardware**: Single Colab G4 **NVIDIA RTX PRO 6000 Blackwell (96 GB)** running `vllm==0.35.0rc1.dev910+g807e9d0be` via `colab/serve_model_local.sh` over encrypted `colab ssh --proxy-mode` (`127.0.0.1:18000 -> 127.0.0.1:8000`), guarded continuously by external `colab/watchdog_vllm.sh`.
- **Model 1 (`qwen4`)**: `Qwen/Qwen4-35B-A3B-FP8` (`revision=96ea0a8503cae69ab63ba4710bce595e50d2998e`), `T=0.2`, `top_p=None`, `top_k=None`, `seed=None`, `max_model_len=131072`, `max_num_seqs=32`, `workers=12`.
- **Model 2 (`gemma4`)**: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`revision=24225d6fc3613bb4367d1b48953d2c35722c9135`), `T=1.0`, `top_p=0.95`, `top_k=64`, `seed=None`, `max_model_len=65536`, `max_num_seqs=24`, `workers=12`, local template `colab/tool_chat_template_gemma4.jinja` (`sha256:afdbb2ab...`).
- **Sandbox & Timing Pins**: Rootless Podman `localhost/geo-rsi-sandbox:v1` (`sha256:38104201...`), `--network=none`, `--read-only`, `--memory=4g --memory-swap=4g`, `--pids-limit=256`, `:ro` data/tools, per-step PID>1 `SIGKILL` reaper; `max_steps=40`, `cmd_timeout_s=180`, `http_timeout_s=360.0`, `max_attempt_seconds=900.0`, `max_transport_retries=2`, `obs_head=3500`, `obs_tail=3500`.
- **Code-Integrity Provenance Guard**: `run_rq2_p2a.py` records `git_head`, `git_dirty`, and SHA-256 digests of all frozen files into every cell's `config.json`, refusing to start if `git_dirty == True` unless `--allow-dirty` is passed.

---

## 4. Confirmatory Design & Statistical Analysis Plan (`analyze_rq2_p2a.py`)

### 4.1 Post-Tag Sealed Pool Generation (`7300–7389`, `90` Instances)

Immediately after `git tag -a prereg-v2a` is pushed and timestamped, the sealed P2a pool is generated inside `localhost/geo-rsi-sandbox:v1` via:

```fish
podman run --rm --network=none -v "$PWD:/repo" -w /repo localhost/geo-rsi-sandbox:v1 \
  python3 benchmarks/gen_rq2_rns.py --mode p2a-confirmatory --allow-p2a-post-prereg
```

- **Hard Pre-Generation Guard**: Refuses to run unless (1) `--allow-p2a-post-prereg` is passed, (2) `refs/tags/prereg-v2a` exists in `.git`, AND (3) all frozen paths have zero uncommitted edits (verified via `git status --porcelain` on host, or exact SHA-256 verification against §2.1 inside git-less OCI containers).
- **Exact Allocations**:
  1. **Primary Family-R Confirmatory Pool (`7300–7379`, $N_R = 80$)**: **`20 h1 / 30 h2 / 30 h3`** across all four cities (`vienna`, `berlin`, `helsinki`, `melbourne`), with **`h1` split `5/5/5/5`** and **`h2` and `h3` each split `8/8/7/7`**, summing to exact **`20/20/20/20` instances per city overall**. Weighting `h2` (`30`) and `h3` (`30`) concentrates power on the exact strata where Stage-6 revealed both non-invocation (`gemma4 h2`) and post-tool raw-DN overwrite (`qwen4 h3`) while retaining `h1` (`20`, `10` pure PB03.00) to verify whether `a7_tf` also lifts low-invocation `h1` (`36%`/`24%`).
  2. **Secondary Out-of-Scope Descriptive Safety Control (`7380–7389`, $N_{\text{oos}} = 10$ `R_oos`)**: Airborne VNIR CSV gain/bias scenes outside `radiometry.py`'s Sentinel-2/Landsat scope. Because `radiometry.py` deterministically exits with `rc = 2` on out-of-scope sensors, silent misuse cannot occur; `R_oos` (`n = 10 × 2 = 20` paired runs) therefore serves strictly as a **descriptive safety check** for spurious tool calls and post-`rc = 2` recovery, not a powered hypothesis test.
- **Case-ID Namespace Isolation**: P2a `R` case IDs reuse Study 1's naming pattern (`rq2_r_001_vie_h1`, …) with distinct seeds `7300..7379`. Records **must never be joined across Study 1 (`7000–7099`) and P2a (`7300–7379`) by `case_id`**; any cross-suite analysis must key strictly on `(suite, seed)` or `content_sha256`.
- **Pre-Run Verification**: All `90/90` instances must pass `audit_case_quality` (`quality_ok == True`, `min_pairwise_sep >= 1.5`, O3 tool match on `R`) and multi-ledger `assert_zero_overlap(..., require_source_meta=True)` with **`0` collisions** against all `680` burned entries (`380` pre-Stage-6 + `300` Stage-6 `7000–7299`). `benchmarks/rq2_p2a_confirmatory/manifest.json` SHA-256 is recorded before rollout #1.

### 4.2 Arm Factorization & Interleaved Scheduling (`run_rq2_p2a.py`)

| Subset | Instances | Arms (Block-Randomized Interleaved per Instance) | Models | Total Runs |
| --- | ---: | --- | ---: | ---: |
| **Primary `R` (`7300–7379`)** | 80 | `a5_passive_ksys`, `a7_active`, `a7_tf` (3 arms) | `qwen4`, `gemma4` | **480** |
| **Negative Control `R_oos` (`7380–7389`)** | 10 | `a7_active`, `a7_tf` (2 arms) | `qwen4`, `gemma4` | **40** |
| **Total P2a Campaign** | **90** | | | **520 runs (`~46 CU`)** |

- Within each model, `run_rq2_p2a.py` shuffles all `80` `R` instance blocks and `10` `R_oos` instance blocks using a fixed deterministic `schedule_seed` (`20261211`), and shuffles the arms within each instance block so paired arms experience identical server state and timing.
- **No Interim Analyses / No Optional Stopping**: `analyze_rq2_p2a.py` executes **once** after all `520 / 520` rollouts complete and pass operational audit.

### 4.3 Confirmatory Hypotheses — Fixed-Sequence Gatekeeper (One-Sided $\alpha = 0.025$, Exact $\text{FWER} \le 0.025$)

Implemented verbatim in `analyze_rq2_p2a.py` importing frozen `analyze_rq2_confirmatory.py::clustered_wald_from_cells` with exact canonical arm keys (`a5_passive_ksys`, `a7_active`, `a7_tf`) and `expected_n_per_model = 80` assertion:

- **Instance-Clustered Estimand ($N = 80$ Independent R Instances)**:
  For instance $i \in \{1, \dots, 80\}$ and paired arms $(A, B)$, let $D_{i,m}(A, B) = Y_{i,m}(A) - Y_{i,m}(B)$ where $Y \in \{0, 1\}$ is the five-state scorer's `pass` indicator. Averaging across both models on shared instance $i$:
  $$\bar{d}_i = \frac{1}{2}\big(D_{i,\text{qwen4}} + D_{i,\text{gemma4}}\big), \qquad \hat{\theta} = \frac{1}{80}\sum_{i=1}^{80} \bar{d}_i, \qquad \widehat{\text{SE}}(\hat{\theta}) = \sqrt{\frac{s^2}{80}}$$
  where $s^2$ is the sample variance of $\{\bar{d}_i\}_{i=1}^{80}$.

- **Fixed-Sequence Gatekeeper Procedure (Exact Familywise Type-I Error $\le \alpha = 0.025$)**:
  1. **Step 1 — Primary Hypothesis `H5` (Causal Effect of the Tool-First Cue on Family-R Task Accuracy)**:
     $$H_{0,\text{H5}}: \theta_{\text{tf}-7} \le 0 \quad\text{vs}\quad H_{1,\text{H5}}: \theta_{\text{tf}-7} > 0$$
     Tested at full one-sided **$\alpha = 0.025$** via Wald $z_{\text{H5}} = \hat{\theta}_{\text{tf}-7} / \widehat{\text{SE}}(\hat{\theta}_{\text{tf}-7})$ (reject iff one-sided $p_{\text{H5}} < 0.025$, i.e., $z_{\text{H5}} > 1.95996$).
     - *Power Calibration & Cross-Model Correlation Sensitivity*: From Stage-6 Family-R empirical records (`results/rq2_confirmatory/{qwen4,gemma4}/R/rq2_records.json`), observed cross-model correlation is near zero ($\hat{\rho}(a7_{\text{qwen4}}, a7_{\text{gemma4}}) = -0.035$; $\hat{\rho}(d_{75,\text{qwen4}}, d_{75,\text{gemma4}}) = -0.171$; paired `|a7 − a5|` discordance `0.34` on `qwen4` / `0.52` on `gemma4`; raw $\text{SD}(\bar{d}_{75}) = 0.3984$). At benchmark paired discordance $p_{\text{disc}} = 0.45$ and $N = 80$ instances × 2 models:
       * Assuming $\rho = 0.00$ (matching empirical $\hat{\rho}_{a7} = -0.035$): power is **`0.83`** (`SE = 5.17 pp`) for $+15\text{ pp}$ and **`0.98`** (`SE = 5.06 pp`) for $+20\text{ pp}$ (at empirical $\hat{\rho}_{a7} = -0.035$: `0.84` / `0.98`; using raw Stage-6 $\text{SD}(\bar{d}_{75}) = 0.3984$, `SE = 4.45 pp`: `0.92` / `0.99`).
       * Under a conservative positive cross-model correlation assumption **$\rho = 0.30$**: power is **`0.72`** (`SE = 5.89 pp`) for $+15\text{ pp}$ and **`0.93`** (`SE = 5.77 pp`) for $+20\text{ pp}$.
  2. **Step 2 — Gated Secondary Hypothesis `H5b` (Non-Inferiority of Cued Tool `a7_tf` vs Uncued System Prose `a5_passive_ksys`)**:
     **Evaluated confirmatively IF AND ONLY IF `H5` rejects** (if `H5` fails to reject, `H5b` is automatically NOT rejected and reported descriptively only):
     $$H_{0,\text{H5b}}: \theta_{\text{tf}-5} \le -\delta \quad\text{vs}\quad H_{1,\text{H5b}}: \theta_{\text{tf}-5} > -\delta, \qquad \delta = 0.075\; (7.5\text{ pp})$$
     Tested at one-sided **$\alpha = 0.025$** via Wald $z_{\text{H5b}} = (\hat{\theta}_{\text{tf}-5} + 0.075) / \widehat{\text{SE}}(\hat{\theta}_{\text{tf}-5})$.
     - *Non-Alignment & Scope Caveat*: Because `a5_passive_ksys` receives no matched *"follow the specification"* cue, `H5b` tests whether *active tool + generic adoption cue* bounds its deficit relative to *uncued prose* within `−7.5 pp` (it is neither an information-aligned carrier comparison like Study 1 `H1` nor a proof of exact parity).
     - *Mandatory Companion Sensitivity*: Also report **`H5b` at stricter $\delta = 0.050$ (`5.0 pp`)** and strictly descriptive superiority indicator `descriptive_h5b_superiority_ci95_gt_0` ($\text{CI}_{95,\text{lo}}(\theta_{\text{tf}-5}) > 0$, outside confirmatory FWER).

- **Scope Independence from `prereg-v1.1`**: Study 2 (`prereg-v2a`) operates on completely disjoint instances (`7300–7389`) with its own standalone $\alpha = 0.025$ familywise budget and is never pooled with Study 1 (`prereg-v1.1`) hypothesis tests.

### 4.4 Pre-Registered Interpretation Matrix, SESOI & Descriptive Thresholds

**Pre-Specified Non-Rejection SESOI (`H5`)**: Non-rejection of `H5` is **never** interpreted as falsification of adoption effects. We pre-specify a smallest effect size of interest (SESOI) of **`+10.0 pp`** on $\theta_{\text{tf}-7}$:
- If `H5` fails to reject AND the two-sided 95% CI upper bound for $\theta_{\text{tf}-7}$ is **`< +10.0 pp`** → report **"no cue accuracy effect $\ge +10\text{ pp}$ detected under `a7_tf`"**;
- If `H5` fails to reject AND the two-sided 95% CI upper bound for $\theta_{\text{tf}-7}$ is **`>= +10.0 pp`** → report **"inconclusive for `a7_tf` accuracy lift"**.

**Pre-Specified Descriptive Telemetry & `R_oos` Thresholds** *(all mediator telemetry and `R_oos` checks below are strictly **descriptive**, outside confirmatory FWER)*:
- **Invocation rises (descriptive)**: pooled $\Delta\text{invoked\_active\_tool}$ (`a7_tf − a7_active`) two-sided 95% CI lower bound **`> 0`**.
- **Invocation flat (descriptive)**: pooled $\Delta\text{invoked\_active\_tool}$ two-sided 95% CI spans `0` AND point estimate **`< +5.0 pp`**.
- **Strict output consumption rises (descriptive)**: pooled $\Delta\text{used\_tool\_output\_strict}$ (`a7_tf − a7_active`) two-sided 95% CI lower bound **`> 0`**.
- **Persistent post-tool overwrite (descriptive)**: `a7_tf` `read_raw_after_tool` rate among `rc = 0` callers **`>= 10.0%`** (OR pooled $\Delta\text{read\_raw\_after\_tool}$ two-sided 95% CI spans `0` while `a7_tf` `read_raw_after_tool` remains **`>= 5.0%`**).
- **`R_oos` descriptive safety flag (`n = 10 × 2 = 20` pairs)**: flag `R_oos` degradation if pooled `R_oos` pass-rate change (`a7_tf − a7_active`) is **`<= −10.0 pp`** (`>= 2/20` net regressions) OR spurious `invoked_active_tool` increases by **`>= +15.0 pp`** (`>= 3/20` net extra spurious calls).

| Confirmatory Result | Descriptive Mediator Telemetry Pattern | Permitted Paper Claim |
| --- | --- | --- |
| **`H5 ✓` AND `H5b ✓`** (`R_oos` unflagged) | Invocation rises (`CI95_lo > 0`) and strict output consumption rises (`CI95_lo > 0`) | The domain-agnostic tool-first cue causally increases Family-R task accuracy (`H5`), with descriptive mediator telemetry **consistent with adoption and output-consumption mediation**; cued `a7_tf` is non-inferior to **uncued** system prose `a5_passive_ksys` within `−7.5 pp` (`H5b`, noting non-alignment with uncued `a5` rather than exact parity), with no flagged `R_oos` safety degradation. |
| **`H5 ✓` AND `H5b ✗`** | Invocation rises (`CI95_lo > 0`), with persistent post-tool overwrite (`read_raw_after_tool >= 10%` among `rc=0` callers, or `Δ` CI spans `0` with rate `>= 5%`) or residual downstream errors | The tool-first cue causally improves Family-R accuracy (`H5`), but cued `a7_tf` does not establish non-inferiority within `−7.5 pp` against uncued `a5_passive_ksys`; descriptive telemetry is **consistent with partial adoption mediation** alongside residual post-tool overwrite or downstream execution failures. |
| **`H5 ✗`** (`CI95_hi < +10.0 pp`) + invocation rises | Invocation rises (`CI95_lo > 0`), with persistent post-tool overwrite (`read_raw_after_tool >= 10%` among `rc=0` callers) | **No cue accuracy effect $\ge +10\text{ pp}$ detected under `a7_tf`** despite higher tool invocation; descriptive telemetry suggests residual output-discard / downstream failures limit accuracy gains from prompt-induced invocation alone. |
| **`H5 ✗`** (`CI95_hi < +10.0 pp`) + invocation flat | Invocation flat (`CI95` spans `0` and point estimate `< +5.0 pp`) | **No cue accuracy effect $\ge +10\text{ pp}$ detected under `a7_tf`**; descriptive telemetry falls within the flat-invocation band (`CI95` spanning `0`, point estimate `< +5.0 pp`), consistent with `When2Tool` (NeurIPS 2026) and motivating structural harness interventions rather than prompt cues. |
| **`H5 ✗`** (`CI95_hi >= +10.0 pp`) | Any | **Inconclusive for `a7_tf` accuracy lift**; report exact point estimate, 95% CI, and descriptive mediator telemetry without claiming null equivalence or falsification. |
| **`R_oos` Safety Flag Triggered** (`Δpass <= −10.0 pp` OR `Δinvoked >= +15.0 pp`) | Elevated spurious calls or failed post-`rc=2` recovery on `7380–7389` | Report explicit **in-scope accuracy lift vs descriptive out-of-scope spurious-invocation / recovery trade-off** alongside any positive `H5` / `H5b` result. |

*Exhaustiveness rule*: Confirmatory claims are determined solely by `H5`/`H5b` and the `+10.0 pp` SESOI rule; if descriptive telemetry falls outside the listed patterns (e.g., `H5` rejects without invocation rising, or `H5` fails to reject with an intermediate invocation shift), report the telemetry descriptively without mediation wording.

### 4.5 Heuristic Output-Consumption Telemetry, Manual Audit, Missingness & Operator Checks

1. **Deterministic Heuristic Trajectory Telemetry (`rq2_runner.py::annotate_trajectory_v2`)**:
   - **Heuristic Status & Known FP Modes**: All five telemetry fields below are **deterministic static/log heuristics** (strictly descriptive, outside confirmatory FWER) validated offline on Stage-6 `R` development trajectories (`9/9` recall/precision on `R × qwen4 h3` raw-band overwrites). Known static-pattern false-positive routes are disclosed upfront: (a) literal `data/.../B0x.tif` reads used solely to copy CRS/grid metadata rather than spectral DN; (b) literal `QA_PIXEL.tif` mentions after `qa-bits`; and (c) `used_tool_output` basename matching on solver text without stripping comments or `print` statements.
   - **Post-Unblinding Blinded Manual Audit Commitment**: After single unblinding, conduct a **blinded manual audit of 40 randomly sampled caller trajectories** (`20` `qwen4` + `20` `gemma4` across `a7_active` and `a7_tf`, fixed audit seed) inspecting raw solver scripts and logs, and report exact annotator agreement (precision, recall, and Cohen's $\kappa$) for `used_tool_output`, `read_raw_after_tool`, and `used_tool_output_strict`.
   - **Field Definitions**:
     * `invoked_active_tool`: `bool` — comment/quote-safe true execution of `radiometry.py` subcommand (excluding `--help` / source inspection).
     * `active_tool_rc0`: `bool` — `invoked_active_tool` with exit code `0` and zero error sentinel.
     * `used_tool_output`: `bool` — after an `rc = 0` active-tool invocation, a subsequent bash command or Python script reads/references the tool's declared output directory/file (`--out`, `-o`, stdout redirection, or inline stdout consumption).
     * `read_raw_after_tool`: `bool` — after an `rc = 0` active calibration/QA invocation (`radiometry.py calibrate` or `qa-bits`), a subsequent script still directly opens raw input rasters (`products/.../B04`, `B08`, or raw `QA_PIXEL`).
     * `used_tool_output_strict`: `bool` — `used_tool_output and not read_raw_after_tool`.
2. **Missingness Taxonomy, Mandatory Sensitivities & Explicit Operator Checks** (identical to `prereg-v1.1` §4.4):
   - `context_overflow`, `api_error`, `max_steps`, `wall_timeout`, `no_valid_answer` = **ITT fail** in primary analysis.
   - Residual `transport_error` (after `<= 2` per-call + `<= 2` per-attempt retries) = excluded pairwise per contrast in primary complete-case, coded as fail in mandatory **`sensitivity.itt_transport_missing_as_fail`**.
   - Mandatory **`sensitivity.wall_timeout_as_missing`** excluding any instance where any compared arm hit the `900 s` wall fuse.
   - Fail-closed `ValueError` if any included record has missing or `<= 0` `completion_tokens`.
   - **Explicit Pre-Unblinding Operator Checks (Outside `analyze_rq2_p2a.py`)**: (1) Because `analyze_rq2_p2a.py::load_p2a_cells_from_dir` omits `R_oos` if either model's `rq2_p2a_oos_records.json` file is absent, the auditor explicitly verifies that **both** `qwen4` and `gemma4` `R_oos` record files exist and contain `20` runs each before running `--analyze-p2a`; (2) per-arm `transport_error` subtype accounting (`connect_error` / `read_timeout` / `http_5xx`) is tabulated by an explicit operator audit script directly from raw `result.json` / `log.jsonl` records (not computed inside `analyze_rq2_p2a.py`) and reported verbatim.
3. **Mandatory Descriptive Breakdowns** (point estimates + 95% CIs, outside confirmatory FWER):
   - Per-model (`R × qwen4`, `R × gemma4`) and per-stratum (`h1`, `h2`, `h3`) pass rates, `a7_tf − a7_active`, `a7_tf − a5_passive_ksys`, all 5 heuristic telemetry rates (plus manual-audit agreement), and five-state trap distributions (`trap_date_rule_offset`, `trap_qa_clear_bit_only`, etc.).
   - Completion-token geometric-mean ratios `a7_tf / a5_passive_ksys` and `a7_tf / a7_active` (with clustered 95% CIs).
   - Secondary descriptive safety control **`R_oos` (`7380–7389`, `10` instances × `2` models × `2` arms = `40` runs)**: exact pass rates (`a7_tf` vs `a7_active`), `invoked_active_tool` rate, `rc = 2` fail-closed rate, post-`rc = 2` recovery rate, and paired difference.

---

## 5. Blinding, Operational Safeguards & Single-Unblinding Protocol

- **Operational Blinding During Live Execution**: While `run_rq2_p2a.py` executes `520` rollouts, the operator (`@harness-dev`) monitors strictly blinded operational health (`completed/520`, termination counts, P4 `transport_error` subtypes, `completion_tokens <= 0`, watchdog probe health, CU burn). No pass rates, trap counts, arm contrasts, or `analyze_rq2_p2a.py` outputs are inspected before `520 / 520` completion.
- **Inherited Operational Protocols (`prereg/DEVIATIONS.md` §3)**: External `colab/watchdog_vllm.sh` (`15 s` probe, `2` consecutive failures -> clean `SIGTERM`), deterministic outcome-blind re-run rule for zero-turn `ConnectError` outages (§3.1), and fail-closed zero-token recovery rule (§3.3). Any operational incident is logged transparently in `prereg/DEVIATIONS.md` §4/§6.
- **Single Post-Audit Unblinding**: Upon `520 / 520` completion and Colab teardown (`0` active sessions), `@auditor` verifies `520/520` `result.json` completeness (explicitly confirming both `qwen4` and `gemma4` `R_oos` record files are present with `20` runs each), tabulates P4 `transport_error` subtypes (`connect_error` / `read_timeout` / `http_5xx`) from raw logs, checks `0` raw-score discrepancies vs `hidden/truth.json`, `git_head`, `git_dirty == False`, frozen §2.1 SHA-256 digests, and `leaked == 0`, then executes `run_rq2_p2a.py --analyze-p2a` **once**, archives compact reproducible artifacts into `results/rq2_p2a/` plus its SHA-256 witness, and completes the blinded 40-trajectory manual telemetry audit (§4.5).

---

## 6. Pre-`prereg-v2a` Sign-Off & Tagging Checklist

- [x] **Stage-6 `N1–N7` errata & `prereg/DEVIATIONS.md` updates drafted** (`a7_opaque 195/240`, `N5` OSM rescore, Stage-7 `DEV-S7-01`, `N1`/`N2`/`N4`/`N9` caveats).
- [x] **Multi-ledger burned registry (`680` entries) & `p2a-confirmatory` generator guard implemented and tested** (`benchmarks/registry.py`, `benchmarks/gen_rq2_rns.py`, `tests/test_p2a_registry.py`).
- [x] **`a7_tf` arm, deterministic `used_tool_output*` annotator (validated offline against Stage-6 `R` ground truth: `9/9` recall/precision, `13/14 = 92.9%` strict consumers on `R × qwen4 h3`), `run_rq2_p2a.py`, and `analyze_rq2_p2a.py` implemented and tested** (`tests/test_p2a_harness.py`).
- [x] **Wave-2 independent `@auditor` verification**: All `11/11` regression test suites PASS, all `prereg-v1.1` immutable artifacts untouched, §2.1 SHA-256 digests locked and verified.
- [ ] **Final `opus-gate` sign-off, atomic pre-tag commit & annotated tag `prereg-v2a`**: Commit Wave-1/Wave-2 files cleanly (leaving `docs/gemini-review/06*..09*` untracked), run `git tag -a prereg-v2a -m "Frozen Confirmatory P2a Pre-Registration v2a (Family R Adoption Manipulation)"`, and push commit + tag.
- [ ] **Post-tag generation & execution**: Run `gen_rq2_rns.py --mode p2a-confirmatory --allow-p2a-post-prereg`, verify `90/90 quality_ok` and `0/680` burned collisions, publish `manifest.json` SHA-256, and run `run_rq2_p2a.py` (`520` runs, `~46 CU`).
