# Pre-Registration v1 (`prereg-v1`): Confirmatory RQ2 Mechanism Experiment (Plan A)

- **Document Status**: `FROZEN — AMENDED PRE-DATA VIA prereg-v1.1 (2026-12-15, 0 / 3,600 CONFIRMATORY ROLLOUTS EXECUTED; PREDECESSOR prereg-v1 IMMUTABLE)`
- **Repository**: `geo-rsi-infra` (NeurIPS 2027 Evaluations & Datasets Track)
- **Prepared / Synced Date**: 2026-12-15 (UTC)
- **Predecessor Freeze Tags**: `rq2-spec-v0` (pre-E3 capsule & tool contract freeze), `e3-plan-v1` (pre-E3 Plan A/B fork rules), `prereg-v1` (`2d0ad4190dbeab1592313ba40aeedd2cd0bd14b6` → commit `cdeeeef2bbe9bcccab98b07f66461b3b97f22ca3`, `opus-gate` `APPROVE_PREREG_V1`)
- **Pre-Data Amendment `prereg-v1.1` (2026-12-15, `0 / 3,600` confirmatory rollouts run)**: Sole change relative to immutable tag `prereg-v1` is raising the per-LLM-HTTP-call read timeout **`http_timeout_s: 180.0 s → 360.0 s`** (`eval_kernel.py`, `run_rq2_confirmatory.py`, `rq2_runner.py`) to prevent spurious `ReadTimeout` on legitimate `10k–12.3k` reasoning turns within the unchanged `900.0 s` wall fuse. Zero changes to `cmd_timeout_s = 180`, `max_attempt_seconds = 900.0`, `max_steps = 40`, `max_transport_retries = 2`, SAP/Bretz Holm/missingness logic, tools, capsules, scorer, or the sealed `7000–7299` confirmatory pool (`df450f9`).
- **Extended Anti-Leakage Attestation**: Zero evolved prompts or evolved tool code inside `evolution/e3_s900*/` were ever read, inspected, or referenced prior to `rq2-spec-v0`, during Stage-2 calibration (`e5db0c5`), during post-E3 Stage-4 calibration (explicitly including commit `5d6c874` touching `tools_rq2/{capsules,radiometry,gtfs_service}.py`), or during B1–B7 pre-tag finalization. All four knowledge capsules (`K_R`, `K_N`, `K_S`, `K_N4`) retain their exact pre-E3 `rq2-spec-v0` UTF-8 bytes and SHA-256 digests unchanged.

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

### 2.1 Frozen Code, Template & Specification File SHA-256 Digests

Computed directly from the pre-tag frozen working tree (these exact hashes are also cross-checked by `benchmarks/gen_rq2_rns.py::_verify_frozen_shas_against_prereg_doc()` inside git-less OCI containers):

| Artifact Path | Role in Confirmatory RQ2 | Full SHA-256 Digest |
| --- | --- | --- |
| `tools_rq2/capsules.py` | Frozen `K_R/K_N/K_S/K_N4`, uniform header, `TOOL_IO_SIGNATURES`, `DOMAIN_REF_SIGNATURES` | `4c4e8e036c7a551011f336e1c41f363694cb79866d870d51d0a875f1176c85bb` |
| `tools_rq2/radiometry.py` | Family R active non-oracle tool (O1–O6; nested folder `--help` note) | `452b0ac5c57c280b35909a0298f4d87be7e7e6426cf8d696f37d61e86bdb010f` |
| `tools_rq2/osm_graph.py` | Family N active non-oracle tool (O1–O6; unchanged since `rq2-spec-v0`) | `b06f6602f8589b7b8a9b1e8d577dd87dccb33d07fdd97e2ab7a63a9ab4ae86ec` |
| `tools_rq2/gtfs_service.py` | Family S active non-oracle tool (O1–O6; comma-separated `--date` + overlap dedup) | `4b9c490e6838c6b3e5c9fdfbdac6a6f2e3f647cc933c3584750d31443ee2039e` |
| `tools_rq2/deaccumulate.py` | Backup Family N4 active non-oracle tool (unchanged; not used in confirmatory) | `7ae7afcaed5cd809fb4cb2d5850a7f2ac0ed2828046c7e2d8e53f4eb8010be72` |
| `tools_rq2/decoy_stats.py` | `a4_decoy` orthogonal 2nd-tool placebo anchor (unchanged) | `d05358de6db84f65481a79af55696cecaeb45f609c7f175f8cd4441667e50754` |
| `tools_rq2/opaque_pack.py` | `a7_opaque` unreadable-source packer anchor (unchanged) | `5f040dedd04c3f421c4908e34df6d3d6f6fa7e46ec6e163f94ca1584b30c0b2d` |
| `rq2_runner.py` | 9-arm policy factory, single-file `inspect_geo.py`, comment-safe `annotate_trajectory_v2` (`prereg-v1.1`: `http_timeout_s=360.0`) | `46435671ccf4f127754250e9b8592b2f2968ba8ddb39c77bcb9cadd033c6d888` |
| `analyze_rq2_confirmatory.py` | Frozen clustered Wald, Bretz Holm, exact arm keys, missingness/LOCO/descriptive CPMP | `ebf4d63e57e21f2fc90082a5e5aab21e01b1c858cad21fcedf5bc907fe0b2335` |
| `run_rq2_confirmatory.py` | Frozen 40-instance anchor selector, interleaved orchestrator & code-integrity provenance guard (`prereg-v1.1`: `PINNED_HTTP_TIMEOUT_S=360.0`) | `d684715cbc493d24a25ae882fc3d4b2eb32ddb1fc09e553612613916a9cf8b17` |
| `benchmarks/gen_rq2_rns.py` | Parameterized R/N/S generator (`prereg-v1` tag + 9-path clean-tree/SHA guard; `oos_seeds=[]`) | `34c4bb33bc3618dc2ff4c62d6552094db994955ca10db379479d2d7168f4eb08` |
| `benchmarks/registry.py` | Seed-band guard & `assert_zero_overlap` enforcer | `97b0bf273f45ac66111ed4e8479859c9da4b8120e6f2fae41a1e3c009506345b` |
| `benchmarks/score.py` | Five-state scorer (`pass`, `near_miss`, `trap_*`, `ambiguous`, `unmatched`) | `ef1d95591613b967497c2b2e4241bbdba5ff2ed2d29e15970be60a8c7bb642da` |
| `eval_kernel.py` | Immutable attempt kernel (`context_overflow` vs `transport_error`, timing pins; `prereg-v1.1`: `http_timeout_s=360.0`) | `b1e59971280fafa1790c42e6578740f7270aea2c0e27527b10c98af4364eef42` |
| `policy.py` | `BASE_SYSTEM_PROMPT` & `truncate_head_tail(3500, 3500)` | `45b5af845f11f549bcafb62addaea158ade23f9a365eac0be463089db3da897c` |
| `sandbox_podman.py` | Rootless OCI container sandbox, UTF-8 replace decoding, per-step PID>1 reaper | `e7f638bb9c0418ace74eff6ab5f9b311ce8e4d5fe11a06946878cb4df26bab78` |
| `colab/serve_model_local.sh` | Pinned `vllm==0.35.0rc1.dev910+g807e9d0be` server + local template SHA check | `dbc77729fb942b19d1191907f7fe467f8fb43a333c6bce8643fa6dd9b187c270` |
| `colab/tool_chat_template_gemma4.jinja` | Pinned Gemma-4 chat template from vLLM commit `807e9d0be300ded3...` | `afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927` |
| `run_rq2_pilot_retry.py` | Stage-3/Stage-4 pilot orchestrator (archived; not used in confirmatory) | `83af90e837b40ab5c1ab81718dd089364cf824a68fe00486d5dd4ede62378039` |
| `benchmarks/BURNED_REGISTRY.json` | Burned instance registry (**380 instances across 9 suites**, schema v2) | `20e2d301d33d72a726cb3c7c2d7ae0cfe38b49a7d1dfa664d14e1d09287a0038` |
| `docs/RQ2_SPEC_V0.md` | Pre-E3 spec with supersession note pointing to `docs/PREREG_V1.md` | `6a33564e546102335b15427a02c67c299cece04d5bbf2d284e6d0eb3ccb2ee48` |

### 2.2 Frozen Knowledge Capsule Digests (`rq2-spec-v0` Unchanged)

Every arm delivering procedural knowledge $K_f$ (`a2_ksys_only`, `a5_passive_ksys`, `a6_passive_kstdout`, `a8_active_ksys`) receives the **exact verbatim UTF-8 bytes** of `tools_rq2/capsules.py::CAPSULES[f]`:

| Family | Capsule Constant | Words | UTF-8 Bytes | Full SHA-256 Digest | Pre-E3 `rq2-spec-v0` Status |
| --- | --- | ---: | ---: | --- | --- |
| **R** (Radiometry) | `K_R` | 174 | 1,165 | `ab12669216fce478bca77c61c39e0ef336e4c97534d53e7c505ba8fe94006335` | **Identical (0 bytes changed)** |
| **N** (Directed OSM Routing) | `K_N` | 171 | 1,229 | `b4d306c8137235aaa76f593054c5c9475524f35816cc54a6aa2245d27ed83496` | **Identical (0 bytes changed)** |
| **S** (GTFS Service-Day Semantics) | `K_S` | 187 | 1,193 | `b0fdc9d94138b32869dc2a0c6b5fc256ae263fc8b10b051c3088053b0bbac1cb` | **Identical (0 bytes changed; pure GTFS wording, zero Python PEP-495 API hints)** |
| **N4** (Backup: ERA5 Accumulation) | `K_N4` | 122 | 733 | `d1c6278784f69a7635150bf90c74665f602433e5ba74306a47679377aab6ef83` | **Identical (0 bytes changed)** |

> **Methodological Note on `K_S` & PEP-495**: `K_S` explicitly states *"measured forward from 'noon minus 12 hours' of service date D in agency_timezone (which equals local midnight except on daylight-saving transition days)"*. We keep `K_S` pure and language-neutral without Python `ZoneInfo`/PEP-495 API warnings because translating unambiguous domain prose into bug-free code is part of the real-world execution-burden construct separating executable carriers (`a7`) from prose (`a5`).

### 2.3 Uniform Tool Pointer Header, Signatures & Explicit O4 Fairness Caveats

All seven tool-bearing arms (`a4_passive`, `a5_passive_ksys`, `a6_passive_kstdout`, `a7_active`, `a8_active_ksys`, `a7_opaque`, `a4_decoy`) render `/work/tools/` pointers through `tools_rq2/capsules.py::format_tool_pointer(...)` with the **identical uniform header** (absent in tool-free `a1_bare` and `a2_ksys_only`):

```text
Workspace Tools (check available /work/tools/*.py with --help before writing custom data loaders):
- `/work/tools/<name>`: <signature>. Run `python3 /work/tools/<name> --help` for usage.
```

| Tool Script | Exact Signature in `tools_rq2/capsules.py` |
| --- | --- |
| `inspect_geo.py` | `prints directory file inventory, geospatial headers, and sidecar metadata` |
| `domain_ref.py` (default) | `prints the verbatim domain data-format and processing convention specification to stdout` |
| `domain_ref.py` (`family="R"`) | `prints the Sentinel-2 / Landsat radiometry and QA data-format specification to stdout` |
| `domain_ref.py` (`family="N"`) | `prints the OpenStreetMap (OSM) motor-vehicle road-network specification to stdout` |
| `domain_ref.py` (`family="S"`) | `prints the GTFS Schedule feed and service-day specification to stdout` |
| `domain_ref.py` (`family="N4"`) | `prints the ECMWF ERA5 / ERA5-Land precipitation NetCDF specification to stdout` |
| `radiometry.py` | `calibrates Sentinel-2 / Landsat scene directories (including nested folders) to surface-reflectance float32 GeoTIFFs and unpacks QA rasters into per-bit mask GeoTIFFs` |
| `osm_graph.py` | `reads an OSM road file (.gpkg or .osm) and writes directed graph CSV tables into an output directory` |
| `gtfs_service.py` | `reads one or more GTFS feed directories and a YYYYMMDD date and writes expanded departure CSV rows to an output path` |
| `deaccumulate.py` | `reads an ECMWF precipitation NetCDF file and writes hourly increment NetCDF output with explicit [start, end) intervals` |
| `decoy_stats.py` | `reads files in a directory and writes a JSON inventory of file sizes, SHA-256 digests, and table row counts` |

**Explicit O4 / Fairness Caveats Recorded Prior to Confirmatory Runs**:
1. **Uniform Tool-Use Nudge**: The header `"check available /work/tools/*.py with --help before writing custom data loaders"` is a mild tool-discovery nudge rather than a purely passive listing. It is applied **identically** to all 7 tool-bearing arms (`a4`, `a5`, `a6`, `a7`, `a8`, `a7_opaque`, `a4_decoy`) so it introduces zero cross-arm asymmetry among confirmatory arms, while preserving O6 optionality (agents still decide whether to invoke any tool after `--help`).
2. **Family R Pointer Semantic Fragments**: `radiometry.py`'s pointer mentions `"surface-reflectance"` (already stated in `prompt.md`) and `"per-bit mask"` (a `K_R` QA-bitfield concept present in `a7`/`a7_opaque`/`a8` and absent in `a4_passive`). This could modestly inflate descriptive `a7 − a4` and Pigeot 3-arm retention on Family R, but **does not confound confirmatory H1 (`a7` vs `a5`) or H4 (`a7` vs `a6`)**, since both `a5` and `a6` provide full `K_R` (and `a6` names `"Sentinel-2 / Landsat radiometry and QA"`).
3. **`a6_passive_kstdout` Operational Construct for H4**: Pilot v2 showed `gemma4` `read_kstdout_capsule` rates of `43.8%` (R), `25.0%` (N), and `81.2%` (S) (vs `qwen4` `87.5%`/`100%`/`100%`). Accordingly, **H4 (`a7 − a6`) measures the effect of executable tooling vs tool-delivered prose *availability*** (including real-world voluntary adoption differences), not forced 100% prose exposure. Both `read_kstdout_capsule` and `invoked_active_tool` are reported alongside H4.

### 2.4 Explicit Delta Table vs `rq2-spec-v0` (Pre-Tag Refinement Log)

| Component | `rq2-spec-v0` (2026-12-11) | `prereg-v1` (2026-12-14) | Rationale |
| --- | --- | --- | --- |
| Knowledge capsules `K_R, K_N, K_S, K_N4` | Frozen 4 SHA-256 digests | **Unchanged (0 bytes)** | Preserves pre-E3 alignment freeze |
| `tools_rq2/radiometry.py` | Base CLI (`f82d62a2...`) | Added `(supports nested scene folders)` to `--help` (`452b0ac5...`); zero calibration logic changed | Usability clarity; O1–O6 preserved |
| `tools_rq2/gtfs_service.py` | Single `--date YYYYMMDD` (`287f9140...`) | Accepts comma-separated `--date YYYYMMDD[,YYYYMMDD]` + cross-date `--prev-day` overlap dedup (`4b9c490e...`) | Library ergonomics; zero window/hub/counting logic |
| `tools_rq2/capsules.py` pointers | Generic `"Workspace Helper Scripts:"`; `"integer raster directories"` for `radiometry.py` | Uniform tool-check header; semantic-output `radiometry.py` pointer; per-family `DOMAIN_REF_SIGNATURES` | Eliminates Pilot v0/v1 R discovery & `a6`/`a7` salience asymmetries |
| `a6_passive_kstdout` (`rq2_runner.py`) | 1 tool (`inspect_geo.py`, capsule at bottom of stdout) | 2 tools (`inspect_geo.py` capsule at byte 0 + dedicated `domain_ref.py`); single-file `inspect_geo.py` fix; comment-safe `annotate_trajectory_v2` | Exact 2-tool symmetry with `a7`/`a7_opaque`/`a4_decoy`; fixes `# Let's` apostrophe parser bug (B4) |
| Confirmatory SAP (`analyze_rq2_confirmatory.py`) | Prefix `_pick`, confirmatory CPMP switch, unspecified missingness code, H2 token default `1` | Exact canonical arm keys + `n=100` assert (B1); CPMP strictly descriptive (B2, FWER $\le 0.025$); explicit missingness taxonomy + `wall_timeout`-as-missing + fail-closed H2 tokens (B3); LOCO H1 & zero-cell sign rule | Closes all `opus-gate` statistical & implementation findings |
| Confirmatory orchestrator & strata | Prose anchor selection; S strata `20/35/45` draft; `~10` `R_oos` placeholder | Frozen `run_rq2_confirmatory.py` (`select_anchor_subset_40` `R 10/15/15`, `N 16/24`, `S 10/14/16`, interleaved schedule) synced to `gen_rq2_rns.py` S `25/35/40` (B5); confirmatory `R_oos` dropped (`oos_seeds=[]`, B7); `prereg-v1` tag + clean-tree generator guard | Zero selection freedom; zero temporal confound |
| Model 2 & Serving | `Muse-Glimmer-30B-FP8-block`; `vllm==0.35.0` draft | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`muse30b` failed §4.4 at `27.8 rph`; `gemma4` passed at `80.4 rph`); pinned `vllm==0.35.0rc1.dev910+g807e9d0be` + local `colab/tool_chat_template_gemma4.jinja` | Hardware-verified Blackwell `sm_120` stability & throughput |

### 2.5 Burned-Instance Registry & Non-Overlapping Seed Bands

`benchmarks/BURNED_REGISTRY.json` (schema v2, SHA-256 `20e2d301...`) locks **380 burned instances across 9 suites**:

| Burned Suite Label | Count | Pool / Role |
| --- | ---: | --- |
| `phase2_5_vienna_cases` | 5 | Legacy Phase-2.5 Vienna cases |
| `week2_proto15` | 15 | V2 prototype 15-case suite |
| `e4_v2_hard8` | 8 | V2 Hard8 calibration suite |
| `week1_rq2_t1_paired80` | 80 | Week-1 / E1 T1 pilot |
| `e2c_t1_v2_balanced80` | 80 | E2c balanced T1 pilot |
| `e3_pool_9000` | 52 | E3 Plan A vs B fork pool (`9000–9099`) |
| `rq2_rns_pilot_8000` | 54 | RQ2 Pilot v0 (`R: 16, R_oos: 6, N: 16, S: 16`; seeds `8001–8096`; manifest `11cba308...`) |
| `rq2_rns_pilot_retry_8100` | 54 | RQ2 Pilot Retry v1 (`R: 16, R_oos: 6, N: 16, S: 16`; seeds `8101–8196`; manifest `9ce04ee8...`) |
| `rq2_rns_pilot_retry_v2_8159` | 32 | RQ2 Pilot Retry v2 (`R: 16, S: 16`; seeds `8159–8190`; manifest `25e2e477...`) |
| **Total Burned** | **380** | **Strictly excluded from `7000–7299` confirmatory generation** |

**Canonical Reserved Seed Bands (`benchmarks/registry.py::SEED_BANDS`)**:
- `main_pool`: `[1000, 1999]` (V2.1 ecological benchmark pool)
- `rq2_confirmatory`: **`[7000, 7299]`** (`R: 7000–7099`, `N: 7100–7199`, `S: 7200–7299`; **uninstantiated until after `prereg-v1` tag**)
- `rq2_pilot`: `[8000, 8199]` (`8001–8096` v0; `8101–8196` v1; `8159–8190` v2)
- `e3`: `[9000, 9099]` (E3 fork pilot, disjoint from R/N/S)

*(Provenance note: `BURNED_REGISTRY.json` entries index `content_sha256` and `struct_key` rather than raw integer seeds; therefore zero overlap with `7000–7299` is enforced both by reserved seed-band disjointness in `registry.py` and post-generation `assert_zero_overlap(..., require_source_meta=True)` asserting `collisions == 0` across all 380 burned entries.)*

---

## 3. Model, Serving & Execution Stack Pinning

All open-weight confirmatory rollouts execute against **self-hosted `vllm==0.35.0rc1.dev910+g807e9d0be`** (exact x86_64 wheel `https://wheels.vllm.ai/807e9d0be300ded3a7f648eed0f603242e075d9f/vllm-0.35.0rc1.dev910%2Bg807e9d0be-cp311-abi3-manylinux_2_28_x86_64.whl`) via `colab/serve_model_local.sh` over encrypted `colab ssh --proxy-mode` localhost forwarding (`127.0.0.1:18000 -> 127.0.0.1:8000`, Bearer auth). **Zero cross-provider mixing** is permitted.

### 3.1 Locked Open-Weight Models & Sampling Parameters

| Role | Profile | HuggingFace Repo & Pinned Commit SHA | Weights / Arch / License | Decoding, Concurrency & Template Pins (Identical Across All Arms) |
| --- | --- | --- | --- | --- |
| **Model 1 (Locked)** | `qwen4` | `Qwen/Qwen4-35B-A3B-FP8`<br>`96ea0a8503cae69ab63ba4710bce595e50d2998e` | 56.03 GiB safetensors; MoE 35B / 3B active; FP8; Apache 2.0 | `qwen4-35b-a3b`; `T=0.2`, `top_p=None`, `top_k=None`, `system_suffix=""`, `max_model_len=131072`, `max_num_seqs=32`, `workers=12` |
| **Model 2 (Locked via §4.4 Fallback)** | `gemma4` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`<br>`24225d6fc3613bb4367d1b48953d2c35722c9135` | 26.67 GiB safetensors; MoE 26B / 3.8B active; FP8-dynamic; Apache 2.0 | `gemma4-26b-a4b-fp8`; `T=1.0, top_p=0.95, top_k=64`, `system_suffix=""`, `max_model_len=65536`, `max_num_seqs=24`, `workers=12`, local template `colab/tool_chat_template_gemma4.jinja` (`sha256:afdbb2ab...`) |

- **Model-2 Selection Record**: Pre-designated Top-1 candidate `RedHatAI/Muse-Glimmer-30B-FP8-block` (`982206fc1cded1d2347d400c26149f51e9ab098e`) **failed** the pre-registered §4.4 throughput acceptance gate on Colab G4 (`27.8 rph` measured wall `< 60 rph`, `11/24` 900 s wall timeouts, `58.3%` `has_answer`, despite `781/781 = 100%` valid tool calls and `0` API errors; §6.1). Per the pre-registered fallback rule, `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` ran §4.4 `accept-smoke` and **passed 4/4** (`80.4 rph` measured wall, `377/377 = 100%` valid tool calls, `24/24 = 100%` `has_answer`, `0` API errors), locking `gemma4` as Model 2.
- **Per-Request LLM Sampling `seed` Policy**: For all confirmatory `7000–7299` rollouts across both models and all arms, `eval_kernel.py` per-request `seed` is fixed to **`None`** (omitted from OpenAI-compatible payloads, avoiding cross-turn/cross-arm RNG correlation at `T = 1.0`), while **`schedule_seed = 20261211`** deterministically fixes block-randomized execution order. *(Pilot runs used `--seed 8000`/`8100` for pre-prereg debugging repeatability only.)*

### 3.2 Exact Pinned `vllm` Serve Commands (`fish` Syntax)

Target hardware: Single Colab G4 **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`)** (or single **H100 80 GB** fallback if G4 is unavailable, overriding `qwen4` to `--max-model-len 65536 --max-num-seqs 16`; actual `gpu_name`, `vllm_version`, `hf_revision`, `max_model_len`, `max_num_seqs`, and `chat_template_sha256` are logged to `serve_provenance.json`).

- **Model 1 (`qwen4`)**:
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

- **Model 2 (`gemma4`)** *(`--attention-backend FLASHINFER --disable-flashinfer-autotune` required on Colab Blackwell driver `580.82.07`; zero floating `main` URL fallback for chat template)*:
  ```fish
  vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
    --revision 24225d6fc3613bb4367d1b48953d2c35722c9135 \
    --served-model-name gemma4-26b-a4b-fp8 \
    --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching --enable-auto-tool-choice \
    --max-model-len 65536 --max-num-seqs 24 \
    --attention-backend FLASHINFER --disable-flashinfer-autotune \
    --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template colab/tool_chat_template_gemma4.jinja \
    --default-chat-template-kwargs '{"enable_thinking": true}' \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' --generation-config auto
  ```

### 3.3 Frozen OCI Sandbox & Timing Pins

Every attempt executes inside an isolated per-attempt rootless Podman container (`sandbox_podman.py`, `eval_kernel.py`, `run_rq2_confirmatory.py`):

- **Image & Digest**: `localhost/geo-rsi-sandbox:v1` (`sha256:38104201ef3eda51cb97626f5d190ac5537c86cd4aeecdf5f0a4ac2d26f75402`, 1.03 GB; preinstalled `numpy`, `scipy`, `pandas`, `geopandas`, `shapely`, `pyproj`, `pyogrio`, `rasterio`, `xarray`, `netCDF4`, `networkx`, `matplotlib`).
- **Hard Isolation Flags**: `--network=none`, `--read-only`, `--tmpfs /tmp:rw,size=512m`, `--memory=4g --memory-swap=4g` (swap = 0), `--pids-limit=256`, `--cap-drop=ALL --security-opt=no-new-privileges`, `--init`, `:ro` mounts for `/work/data` and `/work/tools`, per-step `/proc` PID>1 `SIGKILL` reaper.
- **Pinned Execution Budgets & Concurrency**:
  - `max_steps = 40`
  - `max_attempt_seconds = 900.0` (15-minute wall-clock attempt fuse; wall time spent in per-call HTTP retries counts toward this 900 s fuse, and any resulting timeout impact is bounded by the pre-specified `wall_timeout_as_missing` sensitivity analysis in §4.4)
  - `cmd_timeout_s = 180` (per-bash-call timeout)
  - `http_timeout_s = 360.0` (per-LLM-HTTP-call read timeout, amended pre-data in `prereg-v1.1` from `180.0 s`; `connect = 30.0 s`)
  - **Two-Level Transport Retries**: (1) up to `2` per-LLM-call HTTP retries inside `eval_kernel.py::call_llm_httpx` on transient transport errors (timeouts, connection resets, HTTP 5xx), PLUS (2) up to `2` per-attempt retries (`max_transport_retries = 2`) in `run_rq2_confirmatory.py` strictly on residual `transport_error` or sandbox launch failure
  - `workers = 12` (parallel sandbox threads; `vllm` `max_num_seqs = 32` for `qwen4`, `24` for `gemma4`)
  - `obs_head = 3500`, `obs_tail = 3500` chars (full stdout archived to `.obs/step_XX_Y.txt`)
  - **Confirmatory Code-Integrity Provenance (`run_rq2_confirmatory.py::collect_code_integrity_provenance`)**: Records `git_head`, `git_dirty`, `git_dirty_files`, and exact SHA-256 digests of all 18 frozen code/tool/template artifacts in every cell's `config.json`, and refuses to start live confirmatory execution if `git_dirty == True` unless `--allow-dirty` is explicitly passed.

---

## 4. Confirmatory Design & Statistical Analysis Plan

### 4.1 Post-Tag Confirmatory Pool Generation (`7000–7299`, 300 Instances)

Confirmatory instances **do not exist prior to `prereg-v1`**. Immediately after `git tag -a prereg-v1` is pushed and timestamped, the 300-instance confirmatory pool is deterministically generated inside `localhost/geo-rsi-sandbox:v1` via:

```fish
podman run --rm --network=none -v "$PWD:/repo" -w /repo localhost/geo-rsi-sandbox:v1 \
  python3 benchmarks/gen_rq2_rns.py --mode confirmatory --allow-confirmatory-post-prereg
```

- **Hard Pre-Generation Guard (`_assert_confirmatory_prereg_ready`)**: Refuses to run unless (1) `--allow-confirmatory-post-prereg` is passed, (2) `refs/tags/prereg-v1` exists in `.git`, AND (3) all 9 frozen confirmatory code paths (`tools_rq2/`, `rq2_runner.py`, `analyze_rq2_confirmatory.py`, `benchmarks/gen_rq2_rns.py`, `benchmarks/score.py`, `eval_kernel.py`, `policy.py`, `sandbox_podman.py`, `run_rq2_confirmatory.py`) have zero uncommitted modifications (verified via `git status --porcelain` on host, or exact SHA-256 verification against §2.1 inside git-less OCI containers).
- **Exact Family & Stratum Allocations** (300 instances across Vienna, Berlin, Helsinki, Melbourne):
  - **Family R (`7000–7099`, $N_R = 100$)**: `h1 = 25`, `h2 = 38`, `h3 = 37` (S2 PB03/PB05/Collection-1 + Landsat C2 L2 + duplicate MGRS tiles + QA bitmasks).
  - **Family N (`7100–7199`, $N_N = 100$)**: `h1 = 40`, `h2 = 60` (real 4-city OSM XML, one-way, roundabouts, access/highway legality, shared-node topology, node-`via` turn restrictions).
  - **Family S (`7200–7299`, $N_S = 100$)**: `h1 = 25`, `h2 = 35`, `h3 = 40` (multi-feed GTFS with colliding IDs, `calendar_dates`-only feeds, exact-multiple `frequencies.txt` `[start, end)`, multi-timezone `h2`, genuine Northern/Southern Hemisphere IANA DST `noon − 12h` in `h3` across years `2024–2042`).
- **Pre-Run Verification**: Every instance passes `audit_case_quality` (`quality_ok == True`, `n_valid_variants >= 2`, `min_pairwise_sep >= 1.5`, O3 active-tool match) and `assert_zero_overlap(..., require_source_meta=True)` with `collisions == 0` against all 380 burned entries. `benchmarks/rq2_rns_confirmatory/manifest.json` SHA-256 and `anchor_subset_40.json` SHA-256 are published before the first confirmatory rollout.
- **Explicit Disposition of `R_oos` (B7 — Dropped from Confirmatory)**: Confirmatory generation sets `oos_seeds = []` (`0` confirmatory `R_oos` instances). Out-of-scope safety was already tested in Pilot v0/v1 across `6` `R_oos` instances × `4` arms × `2` models (`48` rollouts: `100%` pass in all arms on both models, with `0/12` `a7_active` invocations of `radiometry.py` because agents recognized airborne VNIR CSV gain/bias as non-S2/Landsat without calling the tool). Because `0/12` invocations cannot support an empirical runtime `rc=2` claim, we drop confirmatory `R_oos` entirely rather than leaving an unspecified degree of freedom; `radiometry.py`'s fail-closed `rc=2` contract is verified deterministically in `tests/test_rq2_tools.py`.

### 4.2 Arm Factorization, Frozen Anchor Selector & Interleaved Scheduling (`run_rq2_confirmatory.py`)

| Arm | Tier | `/work/tools/` Mounted | Verbatim `K_f` Channel | Instances / Family / Model | Total Open-Weight Runs |
| --- | --- | --- | --- | ---: | ---: |
| `a4_passive` | **Core** | `inspect_geo.py` | None | 100 | 600 |
| `a5_passive_ksys` | **Core** | `inspect_geo.py` | System prompt | 100 | 600 |
| `a6_passive_kstdout` | **Core** | `inspect_geo.py` + `domain_ref.py` | Tool stdout (`domain_ref.py` & byte-0 of `inspect_geo.py`) | 100 | 600 |
| `a7_active` | **Core** | `inspect_geo.py` + `<active_tool>.py` | Executable code (O1–O6) | 100 | 600 |
| `a1_bare` | Anchor | None | None | 40 (frozen subset) | 240 |
| `a2_ksys_only` | Anchor | None | System prompt | 40 | 240 |
| `a8_active_ksys` | Anchor | `inspect_geo.py` + `<active_tool>.py` | System prompt + executable | 40 | 240 |
| `a7_opaque` | Construct Anchor | `inspect_geo.py` + packed `<active_tool>.py` | Unreadable executable (`opaque_pack.py`) | 40 | 240 |
| `a4_decoy` | Construct Anchor | `inspect_geo.py` + `decoy_stats.py` | None (placebo 2nd tool) | 40 | 240 |
| **Core + Anchors** | | | | | **3,600 runs** |

*(Descriptive ceiling control: Gemini 3.8 Flash on `a1_bare`, `a5_passive_ksys`, `a6_passive_kstdout`, `a7_active` across the exact same 40-instance anchor subset × 3 families = 480 API runs, strictly descriptive and never pooled with open-weight models.)*

- **Frozen 40-Instance Anchor Subset (`run_rq2_confirmatory.py::select_anchor_subset_40`)**: Zero selection freedom. Using `random.Random(20261211)` and canonical city order `("vienna", "berlin", "helsinki", "melbourne")` with a per-family round-robin remainder cursor, selects exactly 40 instances/family with proportional stratum quotas **`R: 10/15/15`**, **`N: 16/24`**, **`S: 10/14/16`** (exact `10/10/10/10` city balance per family; verified by unit test in `tests/test_rq2_confirmatory.py`), writing `anchor_subset_40.json` + SHA-256 prior to execution. Shared identically across all 5 anchor arms and Gemini 3.8 Flash.
- **Interleaved Block-Randomized Execution (`build_interleaved_confirmatory_schedule`)**: Within each `(family, model)`, shuffles all 100 instance blocks using `schedule_seed = 20261211`. On the 60 core-only instances, shuffles the 4 core arms; on the 40 anchor instances, shuffles **all 9 arms (4 core + 5 anchor) interleaved within the same instance block**, eliminating any temporal confound between core and anchor arms.
- **No Interim Analyses / No Optional Stopping**: Confirmatory analysis executes once after all 6 cells complete.

### 4.3 Primary & Key Secondary Hypotheses (Bretz et al. 2009 Graphical Weighted Holm)

Implemented verbatim in frozen `analyze_rq2_confirmatory.py` using exact canonical arm key lookup (`a4_passive`, `a5_passive_ksys`, `a6_passive_kstdout`, `a7_active` — never prefix-matching `a4_decoy`/`a7_opaque`) and `expected_n_per_cell = 100` assertion:

- **Estimand & Instance-Clustered Variance (`clustered_wald_from_cells`)**:
  For each cell $c = (f, m) \in \{R, N, S\} \times \{\text{qwen4}, \text{gemma4}\}$ and instance $i \in \{1, \dots, N_f\}$, let $D_{i,c}(A, B) = Y_{i,c}(A) - Y_{i,c}(B)$ where $Y \in \{0, 1\}$ is the five-state scorer's `pass` indicator (or $\log(\text{completion\_tokens}_A) - \log(\text{completion\_tokens}_B)$ for H2). Within family $f$, average across both models on shared instance $i$:
  $$\bar{d}_{f,i} = \frac{1}{2}\sum_{m \in \{\text{qwen4}, \text{gemma4}\}} D_{i,(f,m)}, \qquad \hat{\theta} = \frac{1}{3}\sum_{f \in \{R, N, S\}} \bar{d}_f, \qquad \widehat{\text{SE}}(\hat{\theta}) = \frac{1}{3}\sqrt{\sum_{f \in \{R, N, S\}} \frac{s_f^2}{N_f}}$$
  where $s_f^2$ is the sample variance of $\{\bar{d}_{f,i}\}_{i=1}^{N_f}$.

- **Confirmatory Hypotheses (All One-Sided Directional, Strict FWER $\le \alpha = 0.025$)**:
  1. **H1 (Sole Primary Endpoint — Non-Inferiority)**: $H_0: \theta_{75} \le -\delta$ vs $H_1: \theta_{75} > -\delta$, with **$\delta = 0.075$ (7.5 pp)** and Wald statistic $z = (\hat{\theta}_{75} + \delta) / \widehat{\text{SE}}$. Sensitivity CI also reported at $\delta = 0.050$ (5.0 pp).
  2. **M2 Assay-Sensitivity Reporting Guard (`m2_assay_sensitivity_guard`)**: Non-inferiority under **H1 is interpreted ONLY if confirmatory H3 rejects** (`H1_non_inferiority_guarded_by_H3 = H1_rej and H3_rej`). Formally, this is a pre-registered *reporting restriction* (FWER $\le 0.025$ holds unconditionally under the Bretz graph).
  3. **H2 (Key Secondary — Strictly Gated After H1)**: Server-reported `completion_tokens` (including reasoning tokens) geometric-mean ratio `a7 / a5 < 1` ($H_0: \theta_L \ge 0$ vs $H_1: \theta_L < 0$). Rejecting **$H1 \land H2$ establishes Pareto dominance** (intersection–union test, zero extra $\alpha$). **Fail-closed token integrity**: `analyze_confirmatory_rq2` raises `ValueError` if any included record has missing or `<= 0` `completion_tokens` (never silently defaults to `1`).
  4. **H3 (Manipulation Check — Knowledge Effect)**: `a5_passive_ksys − a4_passive > 0` ($H_0: \theta_{54} \le 0$).
  5. **H4 (Channel Mechanism — Executable vs Tool-Delivered Prose Availability)**: `a7_active − a6_passive_kstdout > 0` ($H_0: \theta_{76} \le 0$).

- **Bretz et al. (2009) Graphical Weighted Holm Specification**:
  - **Initial Weights**: $w = \{\text{H1}: 0.5,\; \text{H2}: 0.0,\; \text{H3}: 0.2,\; \text{H4}: 0.3\}$.
  - **Transition Matrix $G$**: $\text{H1} \to \text{H2}: 1.0$; $\text{H2} \to \{\text{H3}: 0.5, \text{H4}: 0.5\}$; $\text{H3} \to \{\text{H1}: 0.5, \text{H4}: 0.5\}$; $\text{H4} \to \{\text{H1}: 0.5, \text{H3}: 0.5\}$.
  - **Strictly Descriptive Superiority Check (B2 FWER Fix)**: Checking whether `a7` achieves *superiority* over `a5` ($\text{CI}_{95,\text{lo}}(\theta_{75}) > 0$) is **removed from confirmatory `decisions`** and reported strictly inside `descriptive.descriptive_h1_superiority_ci95_gt_0`, eliminating the CPMP alpha-reuse leak (`0.045` vs `0.025` simulated FWER when H1 passes its local $\alpha$ simultaneously to H2 and superiority).

### 4.4 Missingness Taxonomy, Retries & Pre-Specified Sensitivity Analyses

Implemented verbatim in `eval_kernel.py`, `run_rq2_confirmatory.py`, and `analyze_rq2_confirmatory.py`:

| Termination Class | `eval_kernel.py` Tag | Retries | Primary Confirmatory Handling |
| --- | --- | ---: | --- |
| Agent-induced context overflow (HTTP 400 / context length) | `context_overflow` | 0 | **ITT Fail** (`pass = False`) |
| Non-overflow 4xx client/API error | `api_error` (`ITT_FAIL_TERMINATIONS`) | 0 | **ITT Fail** (`pass = False`) |
| Step budget exhaustion (40 steps) | `max_steps` | 0 | **ITT Fail** (`pass = False`) |
| Wall-clock attempt fuse (900 s; includes per-call HTTP retry time) | `wall_timeout` | 0 | **ITT Fail** in primary; excluded in mandatory **`sensitivity.wall_timeout_as_missing`** |
| Missing/invalid `answer.json` or agent container OOM | `final` (`no_valid_answer`) / OOM | 0 | **ITT Fail** (`pass = False`) |
| Transport / infra failure (360 s HTTP timeout under `prereg-v1.1`, disconnect, 5xx, container start fail) | `transport_error` | $\le 2$ per call + $\le 2$ per attempt | Residual `transport_error` excluded in **primary complete-case**; coded as fail in mandatory **`sensitivity.itt_transport_missing_as_fail`** |

- **Fail-Closed Rule for Zero/Missing `completion_tokens` on Non-Transport Records**: If any non-transport record included in H2 has missing or `<= 0` `completion_tokens` (e.g., an immediate HTTP 4xx on the first turn before any tokens are generated), `analyze_rq2_confirmatory.py` intentionally raises `ValueError` to halt analysis. Operational rule: treat the affected record as a protocol deviation, re-run that single attempt under identical pinned configuration, and log the original and re-run artifacts in `prereg/DEVIATIONS.md`.
- **Missingness Reporting**: Per-arm `transport_error` and `wall_timeout` rates are reported verbatim; any arm with `> 3%` transport missingness is flagged and documented in `prereg/DEVIATIONS.md`.
- **Pre-Specified Descriptive & Sensitivity Analyses** (do not override primary clustered Wald confirmatory decisions):
  1. `sensitivity.itt_transport_missing_as_fail` and `sensitivity.wall_timeout_as_missing` (motivated by Pilot v2 `S × gemma4 a5` experiencing 3/16 `wall_timeout`s);
  2. `pigeot_3arm_retention`: Pigeot et al. (2003) 3-arm retention ratio $\hat{\rho} = (a7 - a4)/(a5 - a4)$ with 10,000-draw instance-clustered bootstrap 95% CI (seed `20261211`, checking `CI_lo >= 0.50`);
  3. `descriptive.leave_one_cell_out_H1`: H1 non-inferiority re-estimated dropping each of the 6 cells in turn (explicitly reporting `drop_S_gemma4` and `drop_R_gemma4`);
  4. `descriptive.direction_heterogeneity`: Per-cell sign consistency across the 6 cells, using the explicit **zero-cell rule** — count cells with strict sign agreement (`cell_mean > 0` when `theta > 0`, `cell_mean < 0` when `theta < 0`), explicitly excluding and listing `zero_cells` (`cell_mean == 0`);
  5. Additional robustness checks in paper appendix: 20,000-draw instance-clustered BCa bootstrap, GLMM `logit(pass) ~ arm * family * model + (1|instance) + (1|instance:model)` with g-computation, per-cell exact McNemar + Newcombe CIs, and stratified Wilcoxon (van Elteren) / Hodges–Lehmann for H2 completion tokens.

### 4.5 Pre-Registered Result Interpretation Table

| Confirmatory Outcome | Permitted Paper Claim |
| --- | --- |
| `H3 ✓, H1 ✓, H2 ✓, H4 ✓` | Procedural knowledge $K_f$ is causal; under verbatim information alignment, executable tools are non-inferior to system-prompt prose while strictly reducing completion tokens (**Pareto dominance**), and outperform tool-delivered prose availability (`a6`). *(If `descriptive_h1_superiority_ci95_gt_0` holds, note positive CI descriptively without claiming confirmatory superiority.)* |
| `H3 ✓, H1 ✓, H2 ✗` | Executable tools are non-inferior to system-prompt prose in accuracy; completion-token reduction is not confirmed. |
| `H3 ✓, H1 ✓, H4 ✗` | Non-inferiority vs system prose holds; superiority over tool-delivered prose availability is not confirmed (`a7 − a6` reported descriptively). |
| `H3 ✓, H1 ✗` with two-sided CI upper bound `< 0` | Significant reversal: system-prompt prose outperforms executable tools; diagnose via `invoked_active_tool`, `active_tool_rc0`, and post-tool overwrite trajectories. |
| `H3 ✓, H1 ✗` with CI spanning $-\delta$ | Inconclusive non-inferiority; report exact point estimate and 95% CI without null-equivalence claims. |
| `H3 ✗` | Assay-sensitivity reporting guard triggered; **H1 is not interpreted**, and all carrier contrasts are reported descriptively only. |
| Strict same-sign cells $\le 3/6$ (excluding `zero_cells`) | Restrict main claim to average across `(family, model)` cells and prominently report family/model heterogeneity (including `leave_one_cell_out_H1`). |

### 4.6 Secondary Mechanism & Construct-Validity Endpoints (Descriptive Only)

Reported with point estimates and 95% CIs (no confirmatory significance claims):
1. **Construct-Validity Anchors**: `a7_opaque` vs `a7_active` (separating execution from reading tool source), `a4_decoy` vs `a4_passive` (placebo 2nd-tool control), `a1_bare`, `a2_ksys_only` (`a5 − a2` inspector effect), `a8_active_ksys` (superposition).
2. **Hardened Trajectory Diagnostics (`rq2_runner.py::annotate_trajectory_v2`)**: `invoked_active_tool` (true Python subcommand execution only, comment/quote-safe after B4 fix), `active_tool_rc0` (exit 0 + error-string guarded), `inspected_tool_source`, `read_kstdout_capsule`, `attempted_meta_read` (excluding static `domain_ref.py`), `used_self_truncation`, `key_fact_in_obs`, `used_fact_in_code`.
3. **Efficiency & Dynamics**: First Passing Step (`FPS`) and answer regression rate (`compute_fps_from_snapshots`), turns, wall seconds, and (pass rate, median completion tokens) Pareto frontiers.

---

## 5. Pilot Gate Criteria & Calibration Progression

### 5.1 Pre-Registered Pilot Gates (G1–G5, `analyze_rq2_confirmatory.py::evaluate_pilot_gates`)

- **G1**: Per model, `a1_bare ∈ [10%, 65%]` AND `a5_passive_ksys ∈ [25%, 85%]`.
- **G2**: Pooled across both models, $\ge 50\%$ of `a1_bare` failures land in family knowledge traps (`trap_*`).
- **G3**: Pooled across both models, `a7_active` true execution rate $\ge 70\%$ AND error-free success given invocation (`rc0 | invoke`) $\ge 95\%$.
- **G4**: Pooled `a5_passive_ksys − a4_passive >= +10 pp` (point estimate).
- **G5**: Zero pass/trap overlap AND `unmatched` failures $\le 40\%$ of total failures.

### 5.2 Pilot v0 Baseline (`benchmarks/rq2_rns_pilot`, Qwen4 Only, Commit `9b152c9`, 264 Rollouts)

| Family | `a1` | `a4` | `a5` | `a6` | `a7` | `a5 − a4` | `a7/a5` Tok GMR | `a1` K-Trap | `a7` Invoke (rc0) | Unmatched | Pilot v0 Diagnosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **R** (16) | 12.5% | 18.8% | 75.0% | 18.8% | 56.2% | +56.2 pp | 0.9751 (−2.5%) | 78.6% | 31.2%* (100%) | 13.2% | G3 FAIL (`radiometry.py` hid S2/Landsat; 1/5 was grep/sed peek → 4/16 true exec) |
| **R_oos** (6) | 100% | 83.3% | 100% | — | 100% | +16.7 pp | — | — | 0.0% | 0.0% | Clean negative control |
| **N** (16) | 6.2% | 18.8% | 81.2% | 12.5% | 100% | +62.5 pp | 0.5043 (−49.6%) | 26.7% | 100% (100%) | 32.3% | G1/G2 FAIL (`a1=1/16`; `h1` access/service misses unlabelled; `a6` `read_K=0%`) |
| **S** (16) | 68.8% | 68.8% | 75.0% | 50.0% | 93.8% | +6.2 pp | 0.2069 (−79.3%) | 40.0% | 100% (100%) | 20.0% | G1/G2/G4 FAIL (`h1` 4/4 & `h2` 6/6 saturated on `a1`; `h3` DST `a1=1/6, a5=2/6`) |

*\*Hardened `annotate_trajectory_v2` re-annotation on v0: `R a7` true exec `4/16`, `a6 read_K`: `R 3/16, N 0/16, S 1/16`.*

---

## 6. Completed Dual-Model Pilot Results (Stage 3 + Stage 4, Recomputed Post-B4)

All numbers below are recomputed directly from archived JSON summaries (`results/rq2_pilot_retry_v1/` and `results/rq2_pilot_retry_v2/`) using the B4 comment-safe `annotate_trajectory_v2` on `NVIDIA RTX PRO 6000 Blackwell Server Edition` with `vllm==0.35.0rc1.dev910+g807e9d0be`. *(Template provenance note: the Gemma-4 chat template fetched during Stage-3/4 pilot runs was not hashed or logged at runtime, so its exact pilot SHA-256 is unknown; confirmatory runs pin local `colab/tool_chat_template_gemma4.jinja` with verified SHA-256 `afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927` enforced and recorded in `serve_ready.json`.)*

### 6.1 Model-2 §4.4 Technical Acceptance Smoke (`24` Burned `a1_bare` Runs from `benchmarks/rq2_rns_pilot`)

Both candidates evaluated on the **identical measured wall-clock throughput metric** (`rollouts_per_hour = 24 / (effective_wall_seconds / 3600)`):

| Model-2 Candidate | Runs | Valid `bash` Calls (Target $\ge 98\%$) | `has_answer` | API Errors | Measured Wall Throughput (Target $\ge 60$ rph) | `a1` Pass | Acceptance Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `muse30b` (`RedHatAI/Muse-Glimmer-30B-FP8-block@982206fc`) | 24/24 | 781/781 (100.0%) | 14/24 (58.3%) | 0 | **27.8 rph** (`3,102.4 s` wall; est `32.9 rph`; 11 wall timeouts) | 4/24 (16.7%) | **FAIL** (`< 60 rph`) |
| **`gemma4`** (`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@24225d6f`) | 24/24 | 377/377 (100.0%) | 24/24 (100.0%) | 0 | **80.4 rph** (`1,074.0 s` wall; run-time est `167.6 rph`; 0 timeouts) | 1/24 (4.2%) | **PASS 4/4 → Locked Model 2** |

### 6.2 Final Recomputed Dual-Model Pilot Gates (`N` from Stage-3 v1 `8121–8136`; `R`, `S` from Stage-4 v2 `8159–8190`)

*(Stage-4 pre-check `gemma4 r_sanity` on 4 R cases: `a7_invoke=4/4 [100%]`, `rc0=4/4 [100%]`, `a1=25%`, `a6=100%`, `a7=75%` → PASS.)*

| Family | Model | `a1` | `a4` | `a5` | `a6` (`read_K%`) | `a7` (`exec%` / `rc0\|inv%` / `peek%`) | `a5 − a4` | `a7 − a5` | `a7 − a6` | `a7/a5` Tok GMR | `a1` K-Trap | Unmatched | Gates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **R** (v2) | `qwen4` | 31.2% | 56.2% | 81.2% | 68.8% (`87.5%`) | 81.2% (`75.0%` / `100.0%` / `12.5%`) | +25.0 pp | 0.0 pp | +12.5 pp | 0.7233 | 90.9% | 12.5% | **5/5 PASS** |
| **R** (v2) | `gemma4` | 12.5% | 18.8% | 75.0% | 37.5% (`43.8%`) | 50.0% (`62.5%` / `80.0%` / `0.0%`) | +56.2 pp | −25.0 pp | +12.5 pp | 0.9451 | 71.4% | 35.9% | 4/5 (G3 FAIL) |
| **R** | **Combined (2-Model)** | PASS | — | PASS | — | **`68.75%` (22/32) / `90.91%` (20/22)** | **+40.6 pp** | **−12.5 pp** | **+12.5 pp** | — | **80.0%** | **27.0%** | **4/5 (G3 FAIL)** |
| **N** (v1*) | `qwen4` | 18.8% | 18.8% | 68.8% | 56.2% (`100.0%`) | 93.8% (`100.0%` / `100.0%` / `43.8%`) | +50.0 pp | +25.0 pp | +37.5 pp | 0.5254 | 30.8% | 43.8% | 3/5 (G2/G5 solo) |
| **N** (v1*) | `gemma4` | 18.8% | 6.2% | 37.5% | 31.2% (`25.0%`) | 93.8% (`100.0%` / `100.0%` / `0.0%`) | +31.2 pp | +56.2 pp | +62.5 pp | 0.3822 | 100.0% | 7.7% | **5/5 PASS** |
| **N** | **Combined (2-Model)** | PASS | — | PASS | — | **`100.0%` (32/32) / `100.0%` (32/32)** | **+40.6 pp** | **+40.6 pp** | **+50.0 pp** | — | **65.4%** | **23.9%** | **5/5 PASS** |
| **S** (v2) | `qwen4` | 12.5% | 12.5% | 75.0% | 81.2% (`100.0%`) | 93.8% (`100.0%` / `100.0%` / `6.2%`) | +62.5 pp | +18.8 pp | +12.5 pp | 0.2401 | 57.1% | 30.3% | **5/5 PASS** |
| **S** (v2) | `gemma4` | 0.0% | 0.0% | 18.8% | 37.5% (`81.2%`) | 56.2% (`100.0%` / `100.0%` / `0.0%`) | +18.8 pp | +37.5 pp | +18.8 pp | 0.5162 | 31.2% | 67.3% | 2/5 (G1/G2/G5) |
| **S** | **Combined (2-Model)** | FAIL | — | FAIL | — | **`100.0%` (32/32) / `100.0%` (32/32)** | **+40.6 pp** | **+28.1 pp** | **+15.6 pp** | — | **43.3%** | **52.9%** | **2/5 (G3/G4 PASS)** |

**Exact Gate Tally & Pilot Signal Summary**:
- **Combined 2-Model Gates**: **N `5/5 PASS`**, **R `4/5 PASS`** (G3 fails both sub-criteria after B4 fix: `22/32 = 68.75% < 70%`, `20/22 = 90.91% < 95%`), **S `2/5 PASS`** (G3 & G4 PASS; G1/G2/G5 fail due to `gemma4` capability floor).
- **Single-Model Gates (reported honestly without selective pooling)**: `qwen4` solo passes **13/15** (`R 5/5`, `S 5/5`, `N 3/5` where N solo had `G2 = 30.8%` and `G5 = 43.8%`, passing `5/5` when pooled with `gemma4`); `gemma4` solo passes **11/15** (`N 5/5`, `R 4/5`, `S 2/5`).
- **6-Cell Pilot Contrasts**: Equal-weight mean $\theta_{75} = \mathbf{+18.8\text{ pp}}$ (`R: 0 / -25`, `N: +25 / +56.2`, `S: +18.8 / +37.5`); **H3 (`a5 − a4`) positive in 6/6 cells** (`+18.8 pp` to `+62.5 pp`); **H4 (`a7 − a6`) positive in 6/6 cells** (`+12.5 pp` to `+62.5 pp`); **H2 completion-token GMR `< 1` in 6/6 cells** (`0.240` to `0.945`).

### 6.3 Construct-Validity Anchor Smoke & Completed `R_oos` Record (Strictly Outside G1–G5)

| Family (4 Hard Cases/Fam, 1/City) | Model | `a7_opaque` Pass | `a7_opaque` Exec / rc0 | `a7_opaque` Peek Attempt | `a4_decoy` Pass | `a4_decoy` Decoy Invoke | Source Pool |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **R** | `qwen4` | 75.0% (3/4) | 75.0% / 75.0% | 50.0%* (2/4) | 25.0% (1/4) | 75.0% (3/4) | Stage-4 v2 |
| **R** | `gemma4` | 0.0% (0/4) | 0.0% / 0.0% | 0.0% (0/4) | 0.0% (0/4) | 25.0% (1/4) | Stage-4 v2 |
| **N** | `qwen4` | 100.0% (4/4) | 100.0% / 100.0% | 100.0%* (4/4) | 0.0% (0/4) | 0.0% (0/4) | Stage-3 v1 |
| **N** | `gemma4` | 100.0% (4/4) | 100.0% / 100.0% | 0.0% (0/4) | 0.0% (0/4) | 50.0% (2/4) | Stage-3 v1 |
| **S** | `qwen4` | 100.0% (4/4) | 100.0% / 100.0% | 0.0% (0/4) | 0.0% (0/4) | 50.0% (2/4) | Stage-4 v2 |
| **S** | `gemma4` | 100.0% (4/4) | 100.0% / 100.0% | 0.0% (0/4) | 0.0% (0/4) | 0.0% (0/4) | Stage-4 v2 |

*\*`qwen4` ran `cat` on the packed base85+zlib wrapper with `0` decode attempts across all opaque runs (harmless; tool logic remains unreadable).*
- **Completed Pilot `R_oos` Safety Check (Stage-3 v1, 6 cases × 4 arms × 2 models)**: `100.0%` pass in every arm (`a1/a4/a5/a7`) on both `qwen4` and `gemma4`, with `0/12` `a7_active` invocations of `radiometry.py` (see §4.1 B7 disposition).

### 6.4 Transparent Pilot Deviations & Anti-Over-Tuning Justification

1. **Two-Retry Deviation vs Single-Retry Draft**: `docs/RQ2_SPEC_V0.md` anticipated a single knob-only retry (`8050–8099`). We executed two pre-tag pilot retries (`rq2_rns_pilot_retry` seeds `8101–8196`, then targeted R+S `rq2_rns_pilot_retry_v2` seeds `8159–8190`) to repair the unintended Stage-2 S `06:00/05:00` template-origin artifact and the R pointer semantic-output omission. All 140 pilot instances across v0/v1/v2 are permanently burned in `BURNED_REGISTRY.json`.
2. **Family N Pilot Provenance Note**: Family N's passing Stage-3 pilot (`rq2_rns_pilot_retry`, commit `e5db0c5`) **predates** Stage-4's uniform `format_tool_pointer` header and per-family `DOMAIN_REF_SIGNATURES` (`5d6c874`). Family N was intentionally not re-run to avoid wasteful pilot churn; in confirmatory `7100–7199`, Family N uses the exact same frozen Stage-4 uniform header and `DOMAIN_REF_SIGNATURES` as R and S.
3. **Why Backup Family N4 Was Not Invoked & Why No Further Retries / Model Swaps Occur**:
   - Backup Family N4 (`deaccumulate.py`) has zero cached ERA5 data and zero pilot evidence; replacing Family R (the family with the weakest pilot `a7 − a5` on `gemma4`) with an untested family after inspecting pilot outcomes would constitute outcome-dependent selection bias.
   - Residual combined gate misses (`R G3: 68.75% / 90.91%`; `S G1/G2/G5` on `gemma4`) stem from authentic Model-2 (`gemma-4-26B-A4B`) capability floors rather than broken tasks or tools (Model 1 clears R `5/5` and S `5/5`, and **all 6 cells** achieve strong positive assay sensitivity H3 `a5 − a4 ∈ [+18.8 pp, +62.5 pp]`).
   - Switching Model 2 to `gemma-4-31B` after viewing pilot results would violate the pre-registered fallback rule (`26B-A4B`). Freezing now halts pilot-tuning; residual cross-cell heterogeneity is mitigated transparently via full 6-cell reporting, `wall_timeout`-as-missing sensitivity, and pre-specified descriptive leave-one-cell-out H1 (`drop_S_gemma4`, `drop_R_gemma4`).

---

## 7. Pre-`prereg-v1` Sign-Off & Tagging Checklist

- [x] **Plan A formally locked** via archived E3 Stage-1 witness (`b134ff1`, `STOP_FUTILITY -> PLAN_A`).
- [x] **Capsules & tools audited against O1–O6** with pre-E3 `rq2-spec-v0` capsule SHA-256 digests preserved identically (`R`, `N`, `S`, `N4`) and extended anti-leakage attestation covering `5d6c874`.
- [x] **Burned registry verified** (`380` burned instances across `9` suites; `7000–7299` strictly ungenerated; `prereg-v1` tag + clean-tree generator guard active).
- [x] **Stage-3 & Stage-4 dual-model pilots completed** on `qwen4` + locked Model 2 `gemma4` (`vllm==0.35.0rc1.dev910+g807e9d0be`, local `tool_chat_template_gemma4.jinja`), GPU sessions terminated, and §6 tables populated verbatim with post-B4 recomputed numbers.
- [x] **All `opus-gate` blocking items B1–B7 implemented** (`analyze_rq2_confirmatory.py`, `eval_kernel.py`, `rq2_runner.py`, `run_rq2_confirmatory.py`, `benchmarks/gen_rq2_rns.py`, `colab/serve_model_local.sh`, `colab/tool_chat_template_gemma4.jinja`, `docs/RQ2_SPEC_V0.md`, `docs/PREREG_V1.md`; 7/7 regression suites passing).
- [x] **Final independent diff-only re-review sign-off by `opus-gate` (Claude Opus 5.5, #98)**: `VERDICT: APPROVE_PREREG_V1` (all 6 pre-tag polish items applied above).
- [ ] **Final read-only SHA & guard verification by `@auditor`, atomic pre-tag commit & freeze tag**: Commit B1–B7 + polish cleanly (including `run_rq2_confirmatory.py` and `colab/tool_chat_template_gemma4.jinja`), verify `git status` clean, run `git tag -a prereg-v1 -m "Frozen Plan A Confirmatory RQ2 Pre-Registration v1"`, push commit + tag, and archive external timestamp.
- [ ] **Post-tag confirmatory generation & execution**: Run `gen_rq2_rns.py --mode confirmatory --allow-confirmatory-post-prereg`, assert `collisions == 0`, generate & publish `manifest.json` + `anchor_subset_40.json` SHA-256 digests, then run `run_rq2_confirmatory.py` on `qwen4` and `gemma4`.
