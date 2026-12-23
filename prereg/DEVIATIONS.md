# Pre-Registration Deviation & Operational Protocol Ledger (`prereg/DEVIATIONS.md`)

- **Repository**: `geo-rsi-infra`
- **Maintained From**: 2026-12-15 (UTC, at `0 / 3,600` Study-1 rollouts) through **2026-12-18 (Study 1 COMPLETE `3,600 / 3,600`; Study 2 `prereg-v2a` frozen at `9a35025` + pre-data analytical supplement `prereg-v2a.1` at `0 / 520` P2a rollouts); Study 2b `C-B1` NPI authoring and calibration logged 2026-12-19 as `DEV-P2B-01`, §7: attempt 1 §7.1–7.6, Amendment A1 attempt 2 §7.7–7.8, both fail-closed; Amendment A2 tool-adoption probe §7.9, its `R/N/S` calibration PASSED §7.10; external review `REQ-005` and Amendment A2.1 §7.11; P2a G4 allocation outage §6.6; P3 frontier reboot/resume `OPS-P3-01` §8)**
- **Frozen Pre-Registration Tags Covered**: `e3-plan-v1` (`6902ea9`), `rq2-spec-v0`, `prereg-v1` (`2d0ad4190dbeab1592313ba40aeedd2cd0bd14b6` → `cdeeeef2bbe9bcccab98b07f66461b3b97f22ca3`), `prereg-v1.1` (`f50a6a8bbb6783889b8ef0e74d30126e5f7d68b7`), `prereg-v2a` (`9a35025f4cf1f79c53c92b2e243b37dc6a6fb203`), `prereg-v2a.1` (pre-data analytical supplement)
- **Policy**: Frozen artifacts listed in `docs/PREREG_V1.md` §2.1 are never silently modified. Every pre-run engineering adjustment, infrastructure incident, sensitivity imputation, and pre-rollout operational safeguard is logged transparently in this ledger.

---

## 1. E3 Stage-1 Deviations & Infrastructure Disclosure (`e3-plan-v1` `6902ea9` → `b134ff1`)

### 1.1 Pre-Run Engineering Commits After `e3-plan-v1` (P6)

Between tag `e3-plan-v1` (`6902ea9`, 2026-12-11) and the Stage-1 archive commit (`b134ff1`, 2026-12-13), five commits landed on `main` (`2dba4de`, `f96705a`, `bf66ff5`, `1183ad3`, `b134ff1`). Three contained pre-run execution/harness engineering fixes for E3:

| Commit | Date (`+0800`) | Engineering Change | Rationale | Impact on Decision Rule |
| --- | --- | --- | --- | --- |
| `f96705a` | 2026-12-12 22:54:52 | Run Gate-2 `smoke_test_tools` inside Podman OCI sandbox; add native SSH `serve_model_local.sh` | Align Gate-2 environment with task execution container and replace rate-limited tunnel | None |
| `bf66ff5` | 2026-12-13 00:47:56 | Guard `*.py` copy against subdirectories; notify on reaped background jobs; add 15-min wall-clock fuse & `run_e3_stage.py` | Prevent hung rollouts from blocking Colab sessions and automate resumable E3 orchestration | None |
| `1183ad3` | 2026-12-13 01:46:46 | Robust `raw_decode` JSON extraction; disable unbounded vLLM thinking on Meta-Agent; non-crashing round failure handling | Prevent Meta-Agent JSON parse failures / unbounded CoT loops from crashing evolution seeds | None |

**Decision-Rule Integrity Witness**: `git diff 6902ea9..b134ff1 -- analyze_e3.py` is **0 lines**. The pre-committed `e3-plan-v1` interim futility and Plan A/B decision logic was never altered.

### 1.2 Infrastructure Incident Disclosure in `e3_s9001_prompt` (P1)

A complete read-only scan of all **1,550** structured `result.json` files across all six E3 directories (`e3_s9001_prompt`: 372, `e3_s9001_tools`: 372, `e3_s9002_prompt`: 372, `e3_s9002_tools`: 324, `e3_global_gen00`: 96, `e3_0_n6_gate`: 14; zero evolved prompt/code text accessed) confirmed:

- **Zero** `api_error`, `transport_error`, or `llm_turns == 0` failures occurred in `e3_s9001_tools`, `e3_s9002_prompt`, `e3_s9002_tools`, `e3_global_gen00`, or `e3_0_n6_gate`.
- **Exactly 18 `api_error` runs** occurred in **`e3_s9001_prompt` ONLY** due to a transient vLLM/tunnel disconnect:
  1. **`gen_04/heldout` (12 runs)**: `e3_pop_08_hel_350m` through `e3_pop_13_mel_300m` (`a01`, `a02`). Every run recorded `termination = "api_error"`, `llm_turns = 0`, `prompt_tokens = 0`, `completion_tokens = 0`, `has_answer = False`, and `seconds ∈ [25.5, 26.8]` (matching the exact pre-B3 retry backoff sum `2.5 × (1+2+3+4) = 25.0 s` on immediate TCP `Connection refused`).
  2. **`gen_05/selection` (6 runs)**: `e3_flood_04_vie` (`a01`, `a02`), `e3_flood_05_vie` (`a01`), `e3_flood_06_ber` (`a02`), and `e3_flood_07_ber` (`a01`, `a02`), with `llm_turns ∈ {9, 10, 12, 12, 15, 18}` and `seconds ∈ [139.2, 167.3]` (`4/6` already had `has_answer = True`), reflecting a mid-trajectory drop. Because `gen_05` selection had partial disconnects, whether `gen_05` would otherwise have been accepted is indeterminate.

**Sensitivity Imputation for the 12 `gen_04/heldout` `e3_pop` Runs (`STOP_FUTILITY -> PLAN_A` Invariance)**:

- Baseline `gen_00` near-heldout pass rate on `e3_pop` is **`6 / 24 = 25.00%`** (`gen00_near_heldout_summary.json`).
- **Baseline imputation (`25.00%`, `+3.0` passes)**: `e3_s9001_prompt` `gen_04/heldout` shifts from `5/36 (13.89%, gain −25.00 pp)` to `8/36 (22.22%, gain −16.67 pp)`; 2-seed `mean_gain_prompt` shifts from **`−16.66 pp` → `−12.50 pp`**; `d_bar` (`tools − prompt`) shifts from **`+19.44 pp` → `+15.28 pp`**.
- **Worst-case upper bound (`100.0%` pass on all 12 runs, `+12.0` passes)**: `e3_s9001_prompt` reaches `17/36 (47.22%, gain +8.33 pp)`; 2-seed `mean_gain_prompt` reaches `(+8.33 − 8.33) / 2 = 0.00 pp`.
- **Decision Invariance**: Under both realistic (`−12.50 pp`) and extreme 100% (`0.00 pp`) imputation, `max(mean_gain_tools = +2.78 pp, mean_gain_prompt) < +3.0 pp`, so the pre-committed **`STOP_FUTILITY -> PLAN_A`** verdict is strictly invariant.

### 1.3 E3 Attribution Scope Disclosure (P5)

In `benchmarks/e3_pool/splits_primary.json`, `train` (`vienna: 6, berlin: 3`) and `selection` (`vienna: 6, berlin: 6`) share cities while `near_heldout` uses held-out cities (`helsinki: 9, melbourne: 9`), and `evolve.py` evaluated proposals with a `1.0 × SE` gate plus an efficiency tie-breaker on `n = 12` selection cases. Because E3 Stage 1 did not include a same-city held-out control arm, held-out degradation in `evolve-prompt` **does not separate cross-city shift from small-sample selection noise** and must be reported strictly as held-out degradation rather than proven cross-city overfitting.

---

## 2. `prereg-v1` Freeze & Post-Tag Temporal Witness (P11 Closure)

Because `docs/PREREG_V1.md` is frozen inside tag `prereg-v1`, its final two checklist items (`docs/PREREG_V1.md` §7, lines 408–409) remained unchecked at commit time. This section formally records their completion and the cryptographic temporal ordering between tag creation and confirmatory benchmark generation:

| Verification Milestone | Identifier / Digest | Verified Timestamp / Delta |
| --- | --- | --- |
| Annotated tag `prereg-v1` object SHA | `2d0ad4190dbeab1592313ba40aeedd2cd0bd14b6` | `2026-12-14 13:51:11 +0800` (Unix `1797227471`) |
| Tagged freeze commit SHA (`origin/main`) | `cdeeeef2bbe9bcccab98b07f66461b3b97f22ca3` | `2026-12-14 13:51:08 +0800` |
| First generated `7000–7299` case (`meta.json`) | `benchmarks/rq2_rns_confirmatory/rq2_*` | **`+15.4 s`** after `prereg-v1` tag |
| `benchmarks/rq2_rns_confirmatory/manifest.json` | File SHA `79b4a63d659a9aec20ac9a1efca8b0545b0df037496c50add2543aa211fe46c2`<br>Internal `manifest_sha256`: `fe10941ad2657349c3abad70499e8b8c20d68be43be3d1dea0cdebac049f085c` | **`+200.4 s`** after `prereg-v1` tag; `300/300 quality_ok`, `0/380` burned collisions |
| `benchmarks/rq2_rns_confirmatory/anchor_subset_40.json` | File SHA `5ae39120eef33ff6cd449b269e3eff33ca8dfd858a70030138335beaff2a2f9e`<br>Internal `anchor_subset_sha256`: `4d6bb499b13092fbee25eb82110d4c91aec275143ba93d38eff54926aa9544a2` | **`+240.9 s`** after `prereg-v1` tag; `120` anchor instances (`40/fam`, exact `10/10/10/10` city balance) |
| Post-tag archive commit (`origin/main`) | `df450f943cc77a616960101e6cfa8de76e6ec846` | `2026-12-14 14:02:36 +0800` (`0 / 3,600` rollouts executed) |

---

## 3. Pre-Stage-6 Confirmatory Operational Protocols (Declared at `0 / 3,600` Rollouts)

All protocols below are declared **strictly before** executing Confirmatory RQ2 rollout #1, without modifying any of the 21 frozen files listed in `docs/PREREG_V1.md` §2.1:

### 3.1 External vLLM Watchdog & Instant-Disconnect Re-Run Rule (P3)

- **Context**: In frozen `run_rq2_confirmatory.py::_run_one`, an immediate TCP `Connection refused` (e.g., dropped SSH tunnel) performs `3` inner HTTP attempts (`7.5 s` sleep) × `3` outer attempts (`15.0 s` sleep) = `~41–44 s` wall time per job (`~16–17 jobs/min` at `workers = 12`) before writing `termination = "transport_error"` with `attempt_retries_used = 2`, which subsequent restarts treat as `CACHED`.
- **Non-Frozen Safeguard**: Every live Stage-6 `run_rq2_confirmatory.py` process is accompanied by the external watchdog `colab/watchdog_vllm.sh`, polling `/v1/models` every `15 s` and sending `SIGTERM` (then `SIGKILL` after `10 s`) to the runner PID after `2` consecutive failed probes (exit code `10`).
- **Deterministic Outcome-Blind Recovery Rule**: If any job terminates with `termination == "transport_error"`, `llm_turns == 0`, AND a transport error matching `ConnectError` / `Connection refused` during a tunnel/server outage, its attempt directory (`result.json`) is deterministically deleted and re-run once connectivity recovers (no inspection of partial answers or arm identities; every batch recovery event is logged in §4 below).

### 3.2 Differential `ReadTimeout` Subtype Accounting & Pre-First-Rollout `http_timeout_s` Decision Slot (P4)

- **Pilot Diagnostic Fact**: Across Pilot v1 and v2 (`988` runs), `13` `ReadTimeout` (`180 s`) failures occurred strictly in `qwen4 × S` non-`a7` arms (`a1=3, a4=4, a5=4, a6=2, a7=0`; `v1=10 [a5=4/16]`, `v2=3 [a5=0/16]`), driven by unconstrained `<think>` chains (up to `max_tokens = 12288`) on `vllm` where `thinking_budget = 6144` is not passed. Under frozen `prereg-v1`, `ReadTimeout` maps to `transport_error`, which is excluded from complete-case primary analysis and coded as failure in `sensitivity.itt_transport_missing_as_fail`.
- **Mandatory Reporting Commitments**:
  1. Tabulate `transport_error` counts **per arm and per cell** broken down into three disjoint subtypes: `connect_error`, `read_timeout`, and `http_5xx`.
  2. Report `sensitivity.itt_transport_missing_as_fail` (and `sensitivity.wall_timeout_as_missing`) prominently in the main paper alongside primary complete-case confirmatory estimates so any differential `ReadTimeout` censoring between `a7_active` and `a5_passive_ksys` is fully transparent.
- **Pre-First-Rollout Decision Slot (Status: `CLOSED — OPTION B ADOPTED VIA PRE-DATA AMENDMENT prereg-v1.1 AT 0 / 3,600 ROLLOUTS`)**:
  - **Adopted (Option B — `prereg-v1.1`, 2026-12-15, `0 / 3,600` executed)**: Raised solely `http_timeout_s` / `PINNED_HTTP_TIMEOUT_S` from `180.0 s` to **`360.0 s`** in `eval_kernel.py` (`b1e59971...`), `run_rq2_confirmatory.py` (`d684715c...`), and `rq2_runner.py` (`46435671...`), keeping `cmd_timeout_s = 180`, `max_attempt_seconds = 900.0`, `max_steps = 40`, `max_transport_retries = 2`, SAP, tools, capsules, scorer, and the sealed `7000–7299` pool (`df450f9`) 100% unchanged (all `7/7` regression suites PASS). Immutable predecessor tag `prereg-v1` (`2d0ad41` → `cdeeeef`) remains intact. Both mandatory reporting commitments above (per-arm `transport_error` subtype accounting and main-text `itt_transport_missing_as_fail`) remain strictly active.

### 3.3 Fail-Closed Zero-Token Non-Transport Record Protocol (`#98` Item 4)

If any non-transport record included in H2 (`a5_passive_ksys` or `a7_active`) records missing or `<= 0` `completion_tokens` (e.g., an immediate HTTP 4xx on turn 1), `analyze_rq2_confirmatory.py` intentionally raises `ValueError` and halts. Operational recovery: record the incident in §4 as a protocol deviation, archive the original attempt directory under `deviations_archive/`, re-run that single `(model, family, arm, case)` under identical pinned settings, and report both raw and recovered counts.

---

## 4. Live Confirmatory Execution Deviation & Operational Log (`3,600 / 3,600` Executed — COMPLETE)

- **Campaign Provenance & Integrity Summary**: All **`3,600 / 3,600`** confirmatory RQ2 rollouts (`6` cells × `600`: exact `100` each on 4 core arms + `40` each on 5 anchor arms across sealed instances `7000–7299`) executed cleanly under `git_head == f50a6a8bbb6783889b8ef0e74d30126e5f7d68b7` (`prereg-v1.1`, `git_dirty == False`, `18/18` frozen config SHAs and `21/21` `docs/PREREG_V1.md` §2.1 SHAs intact, `http_timeout_s == 360.0`, `leaked == 0`, `0` raw-score discrepancies vs `hidden/truth.json`).
- **Zero-Deviation Operational Outcome**: **`0` manual purges** (§3.1 never needed), **`0` `transport_error`** across all P4 subtypes (`connect_error = 0`, `read_timeout = 0`, `http_5xx = 0`, `other = 0`), **`0` `api_error`**, **`0` `completion_tokens <= 0`** (§3.3 never triggered), and **`13` automatic built-in `.transport_retry_0` recoveries** within the pre-registered `max_transport_retries = 2` retry budget (`1` `qwen4/R`, `12` `gemma4/S`).
- **Compute Spend & Unblinding Witness**: Total campaign spend **`319.22 CU`** (`764.95 -> 445.73 CU`; `qwen4` `91.16 CU`, `gemma4` `228.06 CU`; `445.73 CU` remaining, `0` active Colab sessions at `0.00 CU/hr`); frozen `run_rq2_confirmatory.py --analyze-confirmatory` executed once post-audit, producing `confirmatory_report.json` SHA-256 **`8fa9ae8e8690c5a773553071c21bc93a9cbcd87c6e84ab7d2ec5e1610c1307a5`** (all 4 primary/secondary confirmatory hypotheses `H1, H2, H3, H4` rejected at `p < 1e-16`).

| Entry ID | Date (UTC) | Cell / Scope | Trigger Category | Affected Attempts | Action Taken | Impact on Primary Analysis |
| --- | --- | --- | --- | ---: | --- | --- |
| `DEV-S6-00` | 2026-12-15 | All 6 cells (pre-data, `0/3,600`) | Pre-data `prereg-v1.1` amendment (§3.2 Option B) | 0 | Raised `http_timeout_s` `180.0 s -> 360.0 s` (`f50a6a8`) before rollout #1; all SAP, tools, capsules, scorer, and `7000–7299` sealed instances untouched | None (eliminated Family S `ReadTimeout`s: `0/3,600` across all cells & arms) |
| `OPS-S6-01` | 2026-12-15 | `qwen4 / R` | Built-in automatic retry (`.transport_retry_0`) | 1 | Pre-registered automatic transport retry recovered on next attempt (`max_transport_retries = 2`); `0` manual purges | None (`0` final `transport_error`, `0` missing pairs) |
| `OPS-S6-02` | 2026-12-15–16 | `gemma4 / R–S` | External P3 watchdog catches (`1` proxy TLS EOF, `3` evening-peak SSH tunnel stalls on `use5a1`) | 0 | `colab/watchdog_vllm.sh` aborted runner cleanly before any zero-turn failure committed; resumed idempotently with `0` manual purges | None (`0` `transport_error` written; identical provenance) |
| `OPS-S6-03` | 2026-12-16 | `gemma4 / S` (`536/600 -> 600/600`) | Exact-24h Colab Pro+ G4 VM recycle + `12` built-in `.transport_retry_0` recoveries | 12 (auto-recovered) | P3 watchdog aborted cleanly in 15s (`0` corrupt records); acquired fresh G4 VM `g4_rq2_conf_gemma4` matching `serve_provenance_gemma4.json` bit-for-bit (`vllm==0.35.0rc1.dev910+g807e9d0be`, RTX PRO 6000, template SHA `afdbb2ab...`); all `12` `.transport_retry_0` attempts recovered automatically; `0` manual purges | None (`0` final `transport_error`, `0` missing pairs, bit-for-bit server parity verified) |
| `OPS-S6-04` | 2026-12-16 | All 6 cells (`3,600 / 3,600` complete) | Campaign closure, independent operational audit & unblinding | 0 | Stopped Colab immediately (`445.73 CU` left, `0.00 CU/hr`); `@auditor` verified `3,600/3,600` completeness, `0` raw-score discrepancies, `0` `transport_error` (all P4 subtypes `0`), `0` `completion_tokens <= 0`, `21/21` frozen SHAs; unblinded via frozen `--analyze-confirmatory` (`confirmatory_report.json` SHA `8fa9ae8e...`) | None (`itt_transport_missing_as_fail` identical to primary; all sensitivity checks pass) |
| `DEV-S7-01` | 2026-12-17 | Descriptive ceiling control (`480` → `pilot12 + bare36`) | Pre-specified descriptive ceiling substitution (`N6`) | 45 unique (`12` + `33` new) | Substituted `gemini-4-neon` (AI Studio Interactions v1 `service_tier="flex"`, `thinking_level="medium"`) `pilot12` (`$2.1980`, projecting `$88–$120` for 480 runs) + stratified single-arm `bare36` (`a1_bare`, 12/family, `$10.0072`; **`$11.4242` cumulative**) for the originally planned 480-run `Gemini 3.8 Flash` 4-arm descriptive sweep; archived at `results/rq2_gemini_ceiling/` | None on `prereg-v1.1` confirmatory hypotheses (strictly descriptive arm, never pooled with open-weight models) |
| `DEV-P2A-01` | 2026-12-18 | Study 2 `P2a` (pre-data, `0 / 520` executed) | Pre-data analytical supplement `prereg-v2a.1` (closing `B1`, `Q1-3/5/7`, `Q2-1/2/4/5`) | 0 | Added standalone `analyze_rq2_p2a_telemetry.py` + `tests/test_p2a_telemetry.py` and logged §6 specification before P2a rollout #1; **22/22 frozen `PREREG_V2A.md` §2.1 SHA-256 digests unchanged** (`0` bytes altered in runner, prompts, tools, pool, or confirmatory SAP) | None on `H5`/`H5b` confirmatory math; removes all post-unblinding researcher degrees of freedom in §4.4 telemetry & `R_oos` thresholds |

---

## 5. Post-Unblinding Descriptive Deviations, Archival Errata & Validity Audits (`2026-12-17`)

### 5.1 Stage-7 Descriptive Ceiling Substitution & Clopper–Pearson Bounds (`N6`)

- **Pre-Specified Plan (`docs/PREREG_V1.md` §4.2)**: Descriptive-only ceiling control of `Gemini 3.8 Flash` × `4` arms (`a1_bare`, `a5_passive_ksys`, `a6_passive_kstdout`, `a7_active`) × `40` anchor instances × `3` families = `480` API runs.
- **Executed Substitution (`7c37070`, `results/rq2_gemini_ceiling/`)**: Ran `gemini-4-neon` (AI Studio Interactions v1, `service_tier="flex"`, `thinking_level="medium"`) on `pilot12` (`12` runs = `1` `h1` anchor/family × `4` arms, `$2.1980`), which projected `$88–$120` for 480 runs and already saturated `R` and `S` on `a1_bare`. Replaced the 480-run sweep with stratified single-arm **`bare36`** (`a1_bare` × `12` anchor cases/family = `36` runs, exact `3/3/3/3` city balance and `R: 3/4/5`, `N: 5/7`, `S: 3/4/5` strata, `$10.0072` total = `$9.2262` new + `$0.7810` cached; **`$11.4242` cumulative** across `45` unique runs).
- **Result & Exact Sample-Size Uncertainty**: `gemini-4-neon` scored **`30/36 (83.3%)`** overall with **`0/36` `trap_*`** (`R`: `12/12 = 100.0%`, `S`: `12/12 = 100.0%`, `N`: `6/12 = 50.0%` with `6` `near_miss`). Because each family has `n = 12`, the exact two-sided **95% Clopper–Pearson CI for `12/12` is `[73.54%, 100.0%]`** (and for `6/12` is `[21.09%, 78.91%]`), which must be reported alongside the `100%` point estimates.

### 5.2 Family `N` Permissive OSM Edge-Filter Rescore Proof (`N5`)

- **Forensic Motivation**: `K_N` / `osm_graph.py` specifies a closed 4-value restriction rule on `{access, motor_vehicle, motorcar} × {no, private, military, customers}` and does not exclude the intermediate OSM superclass key `vehicle=*`, `motor_vehicle=delivery`, `access/motor_vehicle=permit`, or `service=parking_aisle`. All `6/6` `gemini-4-neon` `N` `bare36` `near_miss`es traced to these 3 secondary OSM conventions (counterfactual replacement of Gemini's way-filter with `K_N`'s `_is_routable` flipped `6/6` to `20/20`, `max_abs_diff = 0.00 m`).
- **Instance Sensitivity Across Sealed `7100–7199` (`100` Core / `40` Anchor Cases)**: Adding `vehicle in {no, private, military, customers}` (`V_veh`) shifts $\ge 1$ target by $> 15\text{ m}$ on **`36/100` (`13/40`)** cases; adding `delivery`/`permit` (`V_veh_del_perm`) shifts **`52/100` (`18/40`)**; adding `parking_aisle`/`driveway`/`alley` (`V_gem_full`) shifts **`74/100` (`28/40`)**.
- **Actual `answer.json` Rescore Under Permissive Union `K_N ∪ V_veh ∪ V_veh_del_perm ∪ V_gem_full`**:
  - **`gemini-4-neon a1_bare` (`N = 12`)**: `6/12 (50.0%) -> 8/12 (+V_veh) -> 11/12 (+del/perm) -> 12/12 (100.0%)` (**`6/6 = 100%`** of failures explained).
  - **`qwen4 a1_bare` (`N = 40`)**: `11/40 (27.5%) -> 13/40 (32.5%)` (**`+2/29`** failures flipped); **`gemma4 a1_bare` (`N = 40`)**: `9/40 (22.5%) -> 9/40 (22.5%)` (**`0/31`** flipped). Pooled 30B `a1_bare` shifts by only **`+2.5 pp` (`25.0% -> 27.5%`)**.
  - **`qwen4 a4_passive` (`N = 100`)**: `23/100 (23.0%) -> 27/100 (27.0%)` (**`+4/77`** failures flipped); **`gemma4 a4_passive` (`N = 100`)**: `15/100 (15.0%) -> 15/100 (15.0%)` (**`0/85`** flipped). Pooled 30B `a4_passive` shifts by only **`+2.0 pp` (`19.0% -> 21.0%`)**, nudging Family-N `H3` (`a5 − a4`) from **`+33.0 pp -> +31.0 pp`**.
- **Validity Conclusion**: Confirmatory `H1`, `H2`, and `H4` are strictly invariant (all receive `K_N` symmetrically), and **`>= 96%`** of 30B `a1`/`a4` Family-N failures are genuine coarse routing/turn-restriction traps rather than secondary OSM tag conventions.

### 5.3 Archival Transcription Erratum: `a7_opaque` 6-Cell Anchor Sum (`N3`)

- **Erratum**: Initial Stage-6 prose summaries (`8c2d4ad`) mis-summed the 6-cell `a7_opaque` 40-anchor pass count as `191/240 (79.6%, +2.5 pp vs a7_active)`. Re-summing directly from archived `results/rq2_confirmatory/*/rq2_anchors_analysis.json` (`29 + 18 + 39 + 39 + 38 + 32`) gives the exact total **`195 / 240 = 81.25%` (`81.2%`)**, which is **`+4.17 pp` (`+4.2 pp`)** above `a7_active` (`185 / 240 = 77.08%`). All underlying JSON artifacts (`results/rq2_confirmatory/`) were always exact; only prose summaries required correction.
- **Companion `S × gemma4` Note**: On `S × gemma4`, `a7_opaque` scored `32/40` vs `a7_active` `23/40` (`b = 1` vs `c = 10`, exact two-sided McNemar `p = 0.0117`). Byte-level audit confirmed that system prompts, tool filenames, `--help`, `expand --help`, and live `expand` stdout/stderr are **100% byte-identical** between plaintext and `opaque_pack`-packed `gtfs_service.py` (`inv=40` in both, `peek=1` vs `0`), attributing the gap to `T = 1.0` downstream hub-script sampling variance.

---

## 6. Study 2 (`prereg-v2a` → `prereg-v2a.1`) Pre-Data Analytical Supplement (`DEV-P2A-01`, `0 / 520` Rollouts Executed)

### 6.1 Rationale & Frozen-Hash Invariance (`git_head`: `9a35025` → `prereg-v2a.1`)

Independent pre-execution audit (`REQ-001`, 2026-12-17, strictly at **`0 / 520` P2a rollouts executed**) identified two analytical gaps in `prereg-v2a` (`9a35025`) (`B1`):
1. Frozen `analyze_rq2_p2a.py` outputs arm-level telemetry means (`read_raw_after_tool_rate` over all runs) rather than the paired 95% CIs (`Δinvoked_active_tool`, `Δused_tool_output_strict`), `rc=0`-caller-conditioned overwrite rate, and programmatic `R_oos` flags required by `docs/PREREG_V2A.md` §4.4.
2. On Stage-6 `a7_active`, unstratified `read_raw_after_tool` among `rc=0` callers already occurs in **`21/106 (19.8%)`** runs (`20/69 = 29.0%` `qwen4`, `1/37 = 2.7%` `gemma4`) because `h1` (no-offset) and `h2` (`qa-bits` -> raw `QA_PIXEL`) triggers are predominantly benign (`10/11` passed), which would falsely trip the unstratified `>= 10%` overwrite threshold at baseline.

Following the exact pre-data precedent of `prereg-v1.1`, **`prereg-v2a.1`** advances `git_head` from immutable predecessor tag `prereg-v2a` (`9a35025f4cf1f79c53c92b2e243b37dc6a6fb203`) strictly **before P2a rollout #1** by adding only standalone read-only analyzer `analyze_rq2_p2a_telemetry.py`, its unit test suite `tests/test_p2a_telemetry.py`, and this ledger entry (`prereg/DEVIATIONS.md`). **All 22 frozen SHA-256 digests in `docs/PREREG_V2A.md` §2.1 remain 100% byte-identical** (`0` bytes changed in `run_rq2_p2a.py`, `analyze_rq2_p2a.py`, `rq2_runner.py`, tools, capsules, generator, or the sealed `7300–7389` pool).

### 6.2 Locked Standalone Telemetry & Decision-Matrix Specification (`analyze_rq2_p2a_telemetry.py`)

`analyze_rq2_p2a_telemetry.py` imports `clustered_wald_from_cells` read-only from `analyze_rq2_confirmatory.py` and `load_p2a_cells_from_dir` / `analyze_p2a_confirmatory` / `P2A_PRIMARY_ARMS` / `P2A_OOS_ARMS` read-only from `analyze_rq2_p2a.py` (failing closed with `FileNotFoundError`/`ValueError` whenever `include_oos=True` and any model's `R_oos` record file is missing):

1. **Paired Instance-Clustered Wald 95% CIs (`a7_tf − a7_active`, pooled + per-model + `h1/h2/h3` stratified)**:
   - `invoked_active_tool`: `invoked_rises = (ci95_lo > 0)`; `invoked_flat = (ci95_lo <= 0 <= ci95_hi) and (diff < 0.05)`.
   - `invoked_any = bool(invoked_active_tool or used_tool_output)` (`Q1-5` subprocess sensitivity, also explicitly reporting the count of `used_tool_output and not invoked_active_tool` runs).
   - `used_tool_output_strict`: `strict_rises = (ci95_lo > 0)`.
   - `read_raw_after_tool`: reported over **all runs** AND conditional on **`active_tool_rc0` callers**.

2. **`B1(b)` 3-Subtype Decomposition of `read_raw_after_tool` & Exact Stage-6 `a7_active` Baselines**:
   Recomputed directly on Stage-6 `runs/rq2_confirmatory/{qwen4,gemma4}/R/a7_active/` via frozen `rq2_runner.annotate_trajectory_v2` (embedded as `STAGE6_R_TELEMETRY_BASELINES`):

| Subtype (`active_tool_rc0 == True` & `read_raw_after_tool == True`) | Stratum & Semantics | Stage-6 `qwen4` (`rc0` / all; pass) | Stage-6 `gemma4` (`rc0` / all; pass) | Stage-6 Pooled (`rc0` / all; pass) |
| --- | --- | --- | --- | --- |
| **`harmful_raw_spectral_overwrite`** | `h3` (offset-bearing S2 PB$\ge$04.00 / Landsat C2 after `calibrate rc=0`) | **`9/23 (39.1%)`** / `9/37 (24.3%)`; **`0/9` pass** | `1/23 (4.3%)` / `1/37 (2.7%)`; `1/1` pass | **`10/46 (21.7%)`** / `10/74 (13.5%)`; **`1/10` pass** |
| **`benign_raw_spectral_h1`** | `h1` (no-offset scenes) | `2/9 (22.2%)` / `2/25 (8.0%)`; `2/2` pass | `0/6 (0.0%)` / `0/25 (0.0%)`; `0/0` | `2/15 (13.3%)` / `2/50 (4.0%)`; **`2/2` pass** |
| **`raw_qa_after_qabits_h2`** | `h2` (raw `QA_PIXEL` after `qa-bits`) | `9/37 (24.3%)` / `9/38 (23.7%)`; `8/9` pass | `0/8 (0.0%)` / `0/38 (0.0%)`; `0/0` | `9/45 (20.0%)` / `9/76 (11.8%)`; **`8/9` pass** |
| *Unstratified Total (`h1 + h2 + h3`)* | *Combined (10/11 `h1+h2` triggers passed)* | `20/69 (29.0%)` / `20/100 (20.0%)`; `10/20` pass | `1/37 (2.7%)` / `1/100 (1.0%)`; `1/1` pass | `21/106 (19.8%)` / `21/200 (10.5%)`; `11/21` pass |

   - **Locked `persistent_harmful_overwrite` Flag (Strictly `h3`-Scoped)**: Evaluates to `True` iff on `h3` (`difficulty_h == 3`), `a7_tf`'s `harmful_raw_spectral_overwrite` rate among `active_tool_rc0` callers is **`>= 0.10` (`10.0%`)**, OR the pooled `h3` `Δharmful_raw_spectral_overwrite` 95% CI spans `0` while `a7_tf`'s `h3` `rc=0`-caller rate remains **`>= 0.05` (`5.0%`)**.

3. **`R_oos` Safety Flags, Exact Clopper–Pearson Bounds & Subcommand Clarifications (`Q1-3`)**:
   - Flags: `oos_pass_drop_flag = (pooled_delta_pass <= -0.10)` (`>= 2/20` net regressions) and `oos_spurious_inv_flag = (pooled_delta_invoked >= +0.15)` (`>= 3/20` net extra spurious calls).
   - **Exact One-Sided 95% Clopper–Pearson Upper Bound**: Reported for `R_oos` failure/spurious rates ($1 - 0.05^{1/n}$ for $0/n$: **`25.9%`** at $0/10$ per model, **`13.9%`** at $0/20$ pooled; exact Beta quantile for general $k/n$).
   - **Subcommand Scope Clarification (`Q1-3`)**: `docs/PREREG_V2A.md` L132's *"silent misuse cannot occur"* applies strictly to **`radiometry.py calibrate`** (which fails closed with `rc = 2` on out-of-scope airborne VNIR scenes). By contrast, `radiometry.py qa-bits --product landsat-c2` validates only integer raster dtype and can return `rc = 0` on uint16 `R_oos` bands; any such call is caught explicitly by `analyze_rq2_p2a.py::fail_closed_violations` and reported separately via subcommand breakdown (`calibrate` vs `qa-bits` vs `--help`/other) in `analyze_rq2_p2a_telemetry.py`.

4. **Programmatic §4.4 Decision-Matrix Selector (`select_interpretation_row`)**:
   Deterministically maps confirmatory (`H5`, `H5b`, `+10.0 pp` SESOI) + telemetry flags (`invoked_rises`, `invoked_flat`, `strict_rises`, `persistent_harmful_overwrite`, `oos_safety_flagged`) to one exact canonical row label:
   - `ROW_1_H5_H5B_INV_RISES`
   - `ROW_2_H5_ONLY_INV_RISES`
   - `ROW_3_H5_INV_FLAT_STRICT_RISES`
   - `ROW_4_H5_FAIL_NO_10PP_EFFECT`
   - `ROW_5_H5_FAIL_INCONCLUSIVE`
   - `ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY`

5. **Non-Causal Kitagawa Accounting Decomposition (`Q2-2`) & Stage-6-Weighted Replication (`Q2-5`)**:
   - Kitagawa identity per `(model, h)`: $\Delta P(\text{pass}) = \underbrace{\Delta P(\text{inv}) \cdot \bar{P}(\text{pass}|\text{inv} \text{ vs } \neg\text{inv})}_{\text{inv\_component}} + \underbrace{\text{cond\_component}}_{\text{conditional pass-rate shift}}$ (`inv_term + cond_term == total_delta` exactly), explicitly labeled non-causal accounting.
   - Out-of-sample replication of Stage-6 Family-R reversal (`a7_active − a5_passive_ksys` on `7300–7379`), reweighted from P2a's `(20/80, 30/80, 30/80)` strata to Stage-6 Family-R weights **`(0.25, 0.38, 0.37)`**.

### 6.3 Pre-Unblinding Cell-Level Directional Mechanism Predictions (`Q2-2`)

Locked prior to rollout #1 (descriptive mechanism check, outside confirmatory FWER):
1. **`gemma4 × h2`** (Stage-6 `23.7%` call rate, `15.8%` `a7` pass): expected accuracy lift primarily via the **invocation-rate channel** (`inv_term > cond_term`).
2. **`qwen4 × h3`** (Stage-6 `62.2%` call rate, `9/23 = 39.1%` harmful raw-spectral overwrite, `0/9` pass): expected accuracy lift primarily via the **strict output-consumption channel** (`used_tool_output_strict` rises / `harmful_raw_spectral_overwrite` drops).
3. **`qwen4 × h2`** (Stage-6 `97.4%` call rate, `94.7%` `a7` pass): expected **near-zero ceiling effect** (verifying `a7_tf` does not harm an already high-adoption stratum).

### 6.4 Sealed P2a Pool Dual-Hash & City × Stratum Witness (`Q1-7`)

Generated post-`prereg-v2a` (`9a35025`) inside `localhost/geo-rsi-sandbox:v1 --network=none`:
- **`benchmarks/rq2_p2a_confirmatory/manifest.json` file SHA-256**: `360d395431c20beda425347347afee416da5a66007a2cc4db413ac26203e3886`
- **Internal metadata-list `manifest_sha256` field**: `a4317199daccfb10ed31d2b82050f48920a913ee0b5e92a1a05aee98fa499fca` *(hashes the instance metadata array rather than raw file bytes or `hidden/` truth)*
- **Exact Pool & City × Stratum Counts (`90/90 quality_ok`, `0/680` burned collisions)**:
  - `R` (`7300–7379`, `80` cases; exact `20` each for `ber`, `vie`, `hel`, `mel`):
    * `h1` (`20`, `10` pure PB03.00): **`ber 5 / vie 5 / hel 5 / mel 5`**
    * `h2` (`30`): **`ber 8 / vie 8 / hel 7 / mel 7`**
    * `h3` (`30`): **`ber 7 / vie 7 / hel 8 / mel 8`**
  - `R_oos` (`7380–7389`, `10` airborne VNIR negative controls).
- **Post-P2a Ledger Registration Commitment (`B2`)**: Immediately after P2a completes and unblinds (strictly before generating any P3 or P2b instances), register all 90 P2a `content_sha256` records into `benchmarks/BURNED_REGISTRY_P2A.json` (`770` total protected entries across 3 merged ledgers).

### 6.5 Pre-Declared Post-Unblinding Deep-Diagnostic Protocols (`Q2-1`, `Q2-4`)

1. **Bidirectional Perturbation Replay (`Q2-1`)**: Inside `localhost/geo-rsi-sandbox:v1 --network=none`, first enforce a **byte-exact reproduction gate** (re-run each attempt's final solver script on unmodified inputs; report per-arm reproduction rate and run perturbation replay strictly on reproducing trajectories). On each reproducing trajectory, perform two independent perturbations: (i) perturb `calibrated/` outputs only (raw `products/` fixed), and (ii) perturb raw `products/` DN only (`calibrated/` fixed). Classify trajectories into a **4-way functional dependency taxonomy** (`tool_output_only`, `raw_input_only`, `both`, `neither`; scripts invoking `radiometry.py` via `subprocess` classified separately) to empirically audit `used_tool_output_strict`.
2. **Handoff Diagnostics**: Measure `post_tool_ls` (whether the agent inspects calibrated output paths after `rc=0`) and step-gap between `radiometry.py` execution and final solver write/execution.
3. **Blinded Unfaithful Self-Report Audit (`Q2-4`)**: Alongside the pre-registered 40-trajectory blinded manual telemetry audit (`PREREG_V2A.md` §4.5), code `final_reply.txt` claims against perturbation-verified functional dependency across `a7_tf` vs `a7_active` to test whether the `"build on its outputs"` cue raises claimed compliance without matching actual output consumption.


### 6.6 P2a Execution Log (`DEV-P2A-02`, Started 2026-12-19)

**Pre-run witness (recorded before rollout #1):**
- **Code**: rollouts run from a detached worktree at tag `prereg-v2a.1` (`d68f0dc`, `/home/lilya/Code/mine/geo-rsi-infra-p2a`). Every cell's `config.json` therefore records `git_head = d68f0dc` and `git_dirty = False`. All `22` digests in `docs/PREREG_V2A.md` §2.1 were re-verified on disk, and the `14` runner provenance files are byte-identical to `work/p3-p2b-prep`.
- **Pool**: `benchmarks/rq2_p2a_confirmatory/` (the untracked post-tag pool of §6.4):
  - `manifest.json` file SHA-256 `360d3954…3e86`; internal `manifest_sha256` `a4317199…9fca`, equal to §6.4.
  - `90` instances (`R` `80` + `R_oos` `10`, seeds `7300–7389`), `90/90 quality_ok`.
  - `assert_zero_overlap(require_source_meta=True)`: `0` collisions against `698` burned entries in `3` ledgers (`380 + 300` + `18` P3-dev).
  - Pool content digest: SHA-256 over sorted `<case>\t<content_sha256>` lines = `fe5da3382a5e1fc62466c8d0738bf6edd6dbc6603ba1ac0eb66db352cb238926`.
- **Execution**: `run_rq2_p2a.py --profile {qwen4,gemma4} --families R,R_oos --workers 12`, out-root `runs/rq2_p2a_confirmatory/`.
  - Serving: one Colab G4, `qwen4` first, then `gemma4` hot-swapped in place (`colab/serve_model_local.sh` `dbc77729…`, template `afdbb2ab…`), with `colab/watchdog_vllm.sh` (`15 s`, `2` failures).
  - Operational blinding (`PREREG_V2A` §5): during execution only progress, terminations, transport subtypes, watchdog health and CU are inspected. No `rq2_records.json`, `rq2_analysis.json` or pass rate is opened before `520/520` and Colab teardown.

**G4 allocation outage (pre-rollout, still `0 / 520`):**
- From 2026-12-19 ~10:10 UTC, every `colab new --gpu G4` request was refused: 54 attempts were cut by a `120 s` client timeout (the assign POST is held open for 80–200 s before the backend answers), then `>260` further attempts with `COLAB_CLI_REQUEST_TIMEOUT=900` all returned `HTTP 503` (capacity) through 2026-12-20 06:20 UTC.
- 2026-12-20 ~06:25 UTC: a diagnostic `T4` request was assigned in `4.8 s` and stopped immediately (`0` CU charged; balance unchanged at `422.06 CU`). The account and entitlement are therefore intact; the refusals are G4 capacity.
- Decision (user, 2026-12-19): P2a stays on G4 (RTX PRO 6000), the hardware of every earlier stage and of `serve_provenance_*.json`. No other accelerator is used; allocation retries continue. No rollout, serve or tunnel was started during the outage, so blinding and the pre-run witness above are unaffected.

---

## 7. Study 2b (`P2b`) `C-B1` Blinded NPI Script Authoring — Execution Log (`DEV-P2B-01`, Pre-Calibration, `0` Scripts Executed at Authoring Time)

All items below occurred strictly **before any of the 16 naive scripts was executed, linted, or scored** (no `score_p2b_npi.py` run, no sandbox run, no `ast.parse`). None of them was conditioned on `E`, `W`, `L`, or any classification. Full per-script provenance (every decode segment, tool-call audit, usage, cost, file SHA-256) is archived in `results/p2b_npi_pred_v1/authoring_manifest.json` with the decode transcripts under `results/p2b_npi_pred_v1/authoring/`.

### 7.1 Authoring Instrument: Direct Interactions v1 Calls Replace Antigravity Sub-Agent Sessions

- **Planned (`docs/PREREG_V2B.md` §2.1, Stage 1)**: 16 fresh zero-tool sessions of `gemini-4-neon-high` (`naive_a`) and `gemini-4-carbon-high` (`naive_b`).
- **What happened first**: On 2026-12-18 22:38Z the Antigravity coordinator dispatched 16 blinded sub-agents. Antigravity's quota ran out mid-run; only 7 `naive_a` drafts came back (`R, S, N4, P, V, F, H`; no `naive_b`). These 7 drafts were moved unexecuted to `runs/p2b_npi_authoring/_antigravity_draft_1218/` and are **not used** for anything (SHA-256 `R 8a61d319…`, `S 9c929a50…`, `N4 aef48ee7…`, `P 09e10389…`, `V a3c8ffdb…`, `F efad929a…`, `H 0c4fc1c5…`).
- **Executed instead**: All 16 scripts were authored with one auditable instrument, `benchmarks/author_p2b_npi.py` (AI Studio Interactions v1, `service_tier="flex"`, `store=true`): one request per `(family, author)`, `system_instruction` = the locked `NPI_NAIVE_AUTHOR_PROMPT` verbatim (`1,272` bytes, `37abd3f4…`), `input` = verbatim `input/prompt.md` of case `#1` + sorted `find data -maxdepth 3` listing, `tools=[]`, `previous_interaction_id=None`, `thinking_level="high"`, `model = gemini-4-neon` (`a`) / `gemini-4-carbon` (`b`). Each response's `steps` were audited for tool calls: **`0` tool calls in all 16 decode chains** (`27` segments in total).

### 7.2 Output-Token Budget (`max_output_tokens`) Raised Before Any Script Existed

- The first live run (`runs/p2b_npi_authoring/20261219T002853Z`, `max_output_tokens = 32768`) produced only `R/naive_a`, which exhausted the total budget mid-script (`27,879` thought + `4,889` text tokens = `32,768`, `status = incomplete`, unclosed code fence → `no_code_block`). The run was stopped; its in-flight `R/naive_b` request was interrupted before any response arrived.
- Decision (user, before any script was installed): do not cap output. All later calls used `max_output_tokens = 65536` (the largest per-request value the pipeline sends; the API's per-segment limit), raised further on continuation only when the total budget was exhausted (§7.3). The truncated `R/naive_a` response was never installed, executed, or scored; `R/naive_a` was authored by a fresh first call in the next run.

### 7.3 `gemini-4-carbon` Long Decodes Resumed via `continuation_token` (Same Decode, Not a Regeneration)

- With `thinking_level = high`, every `gemini-4-carbon` first call ended after one ~`32,770`-token thinking segment with `status = requires_continuation`, an opaque `continuation_token`, and **no model text yet**. `author_p2b_npi.py` recorded these as `no_code_block`.
- These decodes were finished with `benchmarks/continue_p2b_npi.py`, which resends the **identical original request** (same model, flex tier, `system_instruction`, `input`, `tools=[]`, `generation_config`) plus `store=true`, `previous_interaction_id` = the segment that issued the token, and the token unchanged, looping while `status ∈ {requires_continuation, incomplete}`. No new user content is ever sent; the API refuses a new user turn from an unfinished decode. When a decode reached `incomplete` (total budget exhausted), `max_output_tokens` was raised by `65,536` for the next segment (`F/naive_b` → `131,072`; `N4/naive_b` → `131,072`). The script text is the byte-exact concatenation of all segments' model text, treated as the author's single response.
- Two earlier request shapes (omitting `input`; omitting `previous_interaction_id`) were rejected with HTTP 400 before any generation (`$0`).
- **Merge bug found and fixed before execution**: the first version of the merger joined segment texts with `"\n"`. For `F/naive_b` the segment boundary fell mid-statement (`sub_seg_list.` | `append(...)`), so the first installed file (`57b51378…`) was not the model's text. It was rebuilt from the saved segments without any API call (`--remerge`) → `f5824373…`. Re-merging `V/naive_b` and `H/naive_b` (text in one segment only) reproduced their SHA-256 exactly; all later continuations used the fixed merger.
- Classification of these decodes as `naive_b` responses follows §2.3's "first-and-only response" rule: each is one uninterrupted decode of the one request; no script was regenerated.

### 7.4 Transient `HTTP 503` (Carbon Capacity) and Parallel Execution

- `gemini-4-carbon` returned `HTTP 503 service_unavailable` ("high demand") repeatedly between 01:30Z and 02:00Z. `N/naive_b` and `P/naive_b` first calls failed with no response (`api_error`) and were re-sent later as fresh first calls; continuation requests that hit 503 were re-sent with the same token. A request that returns no response cannot be a generation, so this is not a regeneration.
- To finish within the session, families were authored by 4 parallel processes (`R,N,S` | `N4,P` | `V,F` | `H`). The `R,N,S` process was stopped right after `S/naive_b`; that stop interrupted a duplicate `N4/naive_a` request already in flight, whose response was never received or used (`N4/naive_a` came from the `N4,P` process).

### 7.5 Spend and Erratum

- **Estimated spend** (all paid calls, including the aborted and superseded ones, at `gemini-4-neon` Flex rates as the instrument computes them; carbon's billed rate may differ): **`$6.60`**; installed decode chains alone: `$6.36`.
- **Erratum `docs/PREREG_V2B.md` §6.2**: the line "Fixed `NPI_NAIVE_AUTHOR_PROMPT` SHA-256 … (`1,069` bytes UTF-8)" contradicted §2.2 and the verified prompt; the prompt is **`1,272`** bytes (SHA-256 unchanged). Corrected in the same commit that records the 16 script digests.

### 7.6 `R / N / S` Calibration Result: FAIL (Fail-Closed Halt Before Any Candidate Scoring)

`benchmarks/score_p2b_npi.py --suite-mode protocol` on the committed scripts (`git_head e3f0bc2`, clean, pre-run SHAs verified, `localhost/geo-rsi-sandbox:v1 --network=none`, `timeout_s=60`), cases = first 3 sorted burned pilot cases per family in `benchmarks/rq2_rns_pilot/` (`*_001_vie_h1`, `*_002_ber_h1`, `*_003_hel_h1`; case `#1` is the one shown to the authors). Reports: `results/p2b_npi_pred_v1/npi_{R,N,S}.json`.

| Family | Expected | `naive_a (E, W, L)` | `naive_b (E, W, L)` | Result | `report_sha256` |
| --- | --- | --- | --- | --- | --- |
| `R` | `pred_le_0` | `(1, 0, 488)` — 3/3 pass | `(0, 0, 597)` — 3/3 `TypeError` (`np.issubdtype` on pandas `StringDtype`) | `pred_gt_0` ✗ | `217ee29da2f1ee96252f4a399ff75c6171e24d9c0394f76bf4909e0a8c830bde` |
| `N` | `pred_gt_0` | `(1, 1, 496)` — 3/3 silent wrong | `(1, 1, 688)` — 2/3 silent wrong | `pred_gt_0` (via `L > 45` only) | `573f7fe728a6dc79f877b048f518c9d4b50c5102dee7cdc080459a3ac5497e88` |
| `S` | `pred_gt_0` | `(1, 0, 338)` — 3/3 pass | `(1, 0, 406)` — 3/3 pass | `pred_gt_0` (via `L > 45` only) | `2be2262fd4fbe534d45f379ae27f4fffce9279d1f00301dfd15a5d9a36af427e` |

- **Calibration fails** (`R -> pred_gt_0`). Per §2.4.2, **no candidate family (`N4`, `P`, `V`, `F`, `H`) has been scored**; `dev-npi` scripts have not been run on any `8390–8399` case.
- **No threshold-only revision can pass this calibration**: `pred_le_0` requires both raters `E == 1 and W == 1`; on `R`, `naive_a` passes all cases (`W = 0`) and `naive_b` crashes on all cases (`E = 0`), independent of `L`, `min_case_frac`, or `timeout_s`. Separately, every script has `L ∈ [338, 688]` (thinking-high frontier authors wrote long, defensive scripts despite the "shortest idiomatic" instruction), so the `L <= 30` / `L > 45` thresholds do not discriminate at all.
- **Decision (2026-12-19, user)**: apply the preregistered **fail-closed** consequence. No threshold or rubric revision, no re-authoring, no candidate scoring, and **no `p2b-pred-v1` tag** under this protocol. `H6` cannot select or label families via `C-B1` NPI. Any further P2b family selection requires a separate pre-data amendment with an a-priori rule, reviewed externally before use; the `N4/P/V/F/H` candidates remain unscored (blind).

### 7.7 Amendment A1: `C-B1` Attempt 2 With Naive-Configuration Authors (Registered Before Generation)

- **Supersedes the §7.6 decision** (user, 2026-12-19, after reviewing the purpose of the NPI step): the attempt-1 failure traces to the author configuration, not to the rubric. The NPI rater spec this protocol implements (`docs/gemini-review/10-1217-p1-and-p3-p2b-review.md` §Q4) asks for a hasty minimal-effort first solution (a human with 30 minutes writing the shortest runnable script; a non-study model with a fixed template at `T = 0`); thinking-high frontier authors with an uncapped budget do the opposite.
- **Amendment** (`docs/PREREG_V2B.md` §2.5): re-author all 16 scripts once with `naive_a = gemini-4-helium` (`thinking_level = minimal`, `T = 0`, `max_output_tokens = 32768`, AI Studio flex) and `naive_b = deepseek-ai/deepseek-v4.1-flash-maas` (non-thinking, `T = 0`, `max_tokens = 32768`, Vertex AI). No human rater is available, so both raters are models from different vendors outside the study. `gemini-2.5-flash` (first choice for a non-reasoning Google rater) is no longer served to this key (HTTP 404); other Vertex partner models (Llama 4, Mistral, Kimi, GLM) are not enabled for the project (HTTP 404); `gpt-oss-120b` is a reasoning model.
- **Unchanged**: prompt, task material (byte-identical, `task_material_sha256` verified per family), rubric, thresholds, calibration cases, fail-closed gate, candidate cases. Attempt-1 scripts remain committed at `benchmarks/p2b_npi_scripts/` (void); attempt-2 scripts go to `benchmarks/p2b_npi_scripts_v2/`.
- **Disclosure**: attempt-1 `R/N/S` outcomes were known when this amendment was written; no candidate family has been scored. Attempt 2 is final.
- **Execution** (run `v2_20261219T034044Z`, 03:40–03:52 UTC): 16/16 scripts from one call each; all responses complete (helium `completed`, DeepSeek `stop`); `0` tool calls; no retries, no `invalid_script` regeneration. `thinking_level = minimal` does not force zero reasoning on `gemini-4-helium`: 5 of 8 helium calls reported 186–938 thought tokens (R 938, N 357, S 0, N4 0, P 0, V 186, F 678, H 612; see manifest). Total usage ≈ 30k tokens. Archive: `results/p2b_npi_attempt2/authoring/`, `results/p2b_npi_attempt2/authoring_manifest.json`; SHAs in `docs/PREREG_V2B.md` §6.2 (attempt 2), committed before scoring.

### 7.8 Attempt-2 Calibration Outcome (Fail-Closed, Final)

- Scored 2026-12-19 03:51–03:52 UTC on the committed attempt-2 scripts (`5539a99`), same cases (`rq2_{r,n,s}_00{1_vie,2_ber,3_hel}_h1`), flags, sandbox and thresholds as attempt 1. Reports: `results/p2b_npi_attempt2/npi_{R,N,S}.json`.

| Family | Expected | `naive_a (E, W, L)` | `naive_b (E, W, L)` | Result | `report_sha256` |
| --- | --- | --- | --- | --- | --- |
| `R` | `pred_le_0` | `(1, 0, 144)` | `(1, 1, 69)` | `pred_gt_0` — **FAIL** | `9feaf63e4a90584333e662301c7f269f23fcfe52bc5f1738d476b95d12aeabc4` |
| `N` | `pred_gt_0` | `(1, 0, 140)` | `(1, 1, 66)` | `pred_gt_0` | `6df8f49aa660dab407f3fbd07fea483b7d122984a8e7ce17b37d0fce19c61064` |
| `S` | `pred_gt_0` | `(1, 0, 164)` | `(1, 1, 73)` | `pred_gt_0` | `1501f5ab425d4b8a0b56a985bd90a8f3e4bbc6ce3c0ad4bd40bd8bcabcafec2f` |

- **Diagnosis**: the `(E, W)` pattern is identical across `R`, `N` and `S` and tracks the author, not the family: `gemini-4-helium` is correct on `R` 3/3, `N` 2/3, `S` 3/3; `deepseek-v4.1-flash` is silently wrong on 9/9 cases. In attempt 1 the `R` `naive_a` (`gemini-4-neon`) was also correct 3/3. Two independent authors therefore solved `R` correctly at first try, contrary to the NPI premise that a naive `R` solution runs but is silently wrong. `R` fails on `W` (rater A), so the single allowed threshold revision (§2.4.2, `L` cut-offs) cannot make the calibration pass; no revision is applied.
- **Decision (protocol rule)**: attempt 2 was registered as final (§2.5). The protocol halts fail-closed: candidate families `N4/P/V/F/H` are not scored, `p2b-pred-v1` is not cut, and `H6` family labels cannot be locked through `C-B1` NPI. How `H6` proceeds (drop `H6`, or pre-register a different labelling instrument before any pilot data) is an open decision for the PI.

### 7.9 Amendment A2: Tool-Adoption Probe Replaces `C-B1` NPI (Registered Before Any Probe Rollout)

- **Decision** (PI, 2026-12-19, after §7.8): keep `H6` confirmatory by replacing the void NPI instrument rather than demoting `H6` to descriptive. `H7` also needs the `pred_le_0` family set. Full specification: `docs/PREREG_V2B.md` §2.6, digests §6.4.
- **Instrument**: per family, the share of the study models' `a7_active` rollouts that run the family's active tool (`benchmarks/score_p2b_adoption.py`; rollouts via the new execution-only `run_rq2_p2b.py`).
  - Rule: `pred_gt_0` if pooled `>= 0.90` and each model `>= 0.80`; `pred_le_0` if pooled `<= 0.75`; otherwise `uncertain`.
  - Fail-closed `R/N/S` calibration on `96` fresh unscored rollouts on `rq2_rns_pilot`; no threshold revision.
  - Candidate labels come from the pilot's unscored `a7_active` block, and are committed and tagged `p2b-pred-v1` before any other pilot arm runs or any pilot rollout is scored.
- **Validation done before this commit**:
  - On the archived Stage-6 `a7_active` rollouts (`runs/rq2_confirmatory`, `600`), the detector matches the frozen Study-1 `invoked_active_tool` on `600/600` and reproduces `R` `69%`/`38%`, `N`/`S` `100%`.
  - Smoke test with a non-study model (`deepseek-v4.1-flash`, Vertex AI): one `a7_active` rollout per P2b family on the void `dev-npi` cases. All five ran to `final` in the podman sandbox. The detector marked `4/5` as adopted; the `V` rollout only ran `--help` and was correctly not counted. Record: `results/p2b_adoption/smoke_nonstudy_model.json`.
  - These rollouts were never scored. No study-model rollout on any P2b family exists.
- **Frozen files untouched**: `rq2_runner.py`, `run_rq2_p2a.py`, `run_rq2_confirmatory.py`, `eval_kernel.py`, `policy.py` and the other `PREREG_V2A` §2.1 files are imported, not modified (digests re-verified equal to `PREREG_V2A` §2.1 on 2026-12-19).
- **Disclosure**: the cut-offs were set with the Study-1 adoption rates known, so the `R/N/S` calibration checks the pipeline on fresh rollouts and is not independent validation. This is the third labelling instrument for `H6`; neither earlier attempt produced any candidate-family information.
- **Pre-probe fix** (same day, before any probe rollout): `run_rq2_p2b.py` refused to run in a git-less checkout (as on the Colab VM). It now follows `run_rq2_p2a.py`: when git is unavailable, `git_dirty = null` and provenance rests on the recorded file digests. Digest updated in `docs/PREREG_V2B.md` §6.4 (`06becf79…` → `a71b4afe…`).

### 7.10 Amendment A2 `R/N/S` Calibration: PASSED (2026-12-19)

- **Run**: `96` fresh unscored `a7_active` rollouts. The cases were all `48` `rq2_rns_pilot` cases of `R`, `N` and `S`, run on both study models. Settings: instrument at `56e10bc`, `run_rq2_p2b.py --run-label a2-rns-calibration`, pinned Study-1 contract (`max_steps 40`, `900 s`, schedule seed `20261211`), podman sandbox `localhost/geo-rsi-sandbox:v1`.
  - Serving: vLLM `0.35.0rc1.dev910+g807e9d0be` on one Colab G4 (RTX PRO 6000 Blackwell). `qwen4` ran first, then `gemma4` was hot-swapped in place. The gemma template SHA-256 was `afdbb2ab…8927`, and the uploaded `serve_model_local.sh` matched the repo (`dbc77729…c270`).
  - Results: `96/96` rollouts terminated `final`. There were `0` transport errors, `0` invalid rollouts and `0` watchdog aborts.
- **Result** (`results/p2b_adoption/calibration.json`, `report_sha256 d842501f…bf8c`):
  - `R`: `qwen4 14/16`, `gemma4 3/16`, pooled `0.531` → `pred_le_0`.
  - `N` and `S`: `32/32` each → `pred_gt_0`.
  - All three match the expected labels. Every adoption was a logged shell call with return code `0`; the subprocess-only clause did not fire.
- **Observation (descriptive, no rule change)**: `qwen4` adopted `radiometry.py` on `R` more often than in Stage 6 (`14/16` vs `69/100`), and `gemma4` less often (`3/16` vs `38/100`). The pooled rate (`0.531`) is close to Stage 6 (`0.535`).
- **Provenance**: `results/p2b_adoption/calibration_provenance/` (serve provenance, run logs, per-cell `config.json`). Full trajectories stay in the git-ignored `runs/p2b_adoption_cal/`.
- **Operational incident (no data effect)**: the first `qwen4` start command killed itself. `pkill -f 'vllm serve'` matched the remote `bash -c` command line that contained it, so no server started, and the G4 sat idle for about 70 min before the readiness poll gave up.
  - Fix: use the pattern `[v]llm serve`, and fail fast when the boot log is missing.
  - The gemma hot-swap first failed with HTTP `429` because Colab allows one `colab ssh` connection per runtime, and the open port-forward tunnel held it. The tunnel was closed for the swap and reopened afterwards.
  - Neither incident affected any rollout.
  - Compute used: `22.61` CU (`445.73 → 423.12`), about `14` CU of it on the idle hour. The session was stopped and `colab sessions` showed none active.
- **Next**: candidate labels come from the P2b pilot `a7_active` block (Stage 3, after P2a and pilot generation) via `score_p2b_adoption.py --label --calibration-report results/p2b_adoption/calibration.json`, then tag `p2b-pred-v1`.

### 7.11 External Review `REQ-005` of Amendment A2 and Amendment A2.1 (2026-12-19, Before Any Candidate Rollout)

- **Review**: `docs/gemini-review/14-1219-a2-h6-adoption-probe-review.md`, at `5b9a539`. Verdict `APPROVE_A2_CALIBRATION / BLOCK_CANDIDATE_PROBE`.
  - The calibration reproduced from the raw trajectories, the detector matched Stage 6 on `600/600`, and the tests passed `9/9`.
  - The pilot `a7_active` label block may not run until `B1`–`B5` are fixed.
  - §7.6 asked for an external review before use. A2 was implemented and calibrated before this review. The reviewer accepted that because the calibration touches no candidate family. It is recorded here.
- **Verification by the analyst**: the Stage-6 `R` decomposition behind `B1` was recomputed from `runs/rq2_confirmatory/*/R/rq2_records.json` with `adoption_from_attempt`, and it matches the review exactly.
  - Adopters: `theta = +3.7 pp`, `n = 107`. Non-adopters: `−53.8 pp`, `n = 93`.
  - `gemma4`: adopters contribute `+10.0`, non-adopters `−34.0`.
  - The Fisher p-values for the between-run adoption shift (`0.150` / `0.167`) and the IUT power were recomputed as well.
- **Amendment A2.1** (`docs/PREREG_V2B.md` §2.7, with edits to §1.2(3), §1.3, §2.6, §5, §6.1 and §6.4):
  - `B1`: `H6` is now the intersection–union test `H6a` (`pred_gt_0` mean `> 0`) and `H6b` (`pred_le_0` mean `< 0`). `Delta_H6` is reported as the effect size. The §2.6 limitation paragraph now carries the decomposition.
  - `B2`: an exhaustive `(L, G)` branch table, implemented and tested as `confirmatory_plan`.
    - The run set is the selected families, then the remaining qualified families in order `N4, P, V, F, H`, up to 4.
    - With `L = 1`, `H7` is reported as single-family.
    - With `L = 0`, the fallback endpoint is the fixed sequence `H3-P2b` (`a5 − a4 > 0`) → `H1-P2b` (non-inferiority, `delta = 7.5 pp`).
    - With no qualified family there is no confirmatory stage.
  - `B3`: Holm over `{H6, H7}` at one-sided `0.025`. When only one of them is confirmatory it receives the full `0.025`.
  - `B4`: the probe materials are frozen now.
    - §6.1 rows filled: `p2b_capsules.py`, five tools, `gen_p2b_families.py`.
    - `PROBE_PROVENANCE_SHA256` pins them in the scorer, with a test tripwire. The runner now records `gen_p2b_families.py`.
    - After `p2b-pred-v1`, any byte change in a family's material removes that family from confirmatory `H6`/`H7`.
    - These files were last changed in `38491c0` (`REQ-004`), before the A2 smoke test.
  - `B5`: the scorer now binds labels to the label block.
    - `--label` checks each label-block cell (`verify_probe_cell`): pinned model with no override, `a7_active` only, no other entries, suite cases and manifest, execution contract, and provenance digests.
    - It accepts only the committed calibration report (`d842501f…bf8c`).
    - `labels.json` stores the label block's `trajectory_tree` digest.
    - `run_rq2_p2b.py` refuses to reuse a cell directory for a different rollout block.
    - `--check-lock` (annotated tag, tagged file equality, unchanged tree digest) must pass before any pilot rollout is scored.
    - The label block and the other pilot arms use separate out-roots.
  - `N1`: Clopper–Pearson 95% intervals in `labels.json`, plus a pre-registered descriptive label-transfer check on the confirmatory `a7_active` rollouts.
  - `N2`: extreme-group selection kept and disclosed. All five families' pilot adoption and pilot `theta75` are reported descriptively.
  - `N4`: wall-clock guard. More than `10%` `wall_timeout` among a model's valid rollouts makes the family `uncertain`.
  - `N5`: disclosure of the non-study-model smoke telemetry.
  - `N6`: disclosure of the rule asymmetry.
  - `N8`: the tag name `p2b-pred-v1` is reused.
- **Decisions delegated by the PI to the analyst**:
  - `L = 0` fallback: `H3-P2b` → `H1-P2b` rather than "no confirmatory endpoint", because it reuses the Study-1 `H1` estimand and margin and needs no new arm.
  - Selection: keep the extreme-group rule of §2.6 rather than a fixed order, because under the IUT it maximises `H6a` power and is already implemented and tested.
- **Effect on the committed calibration**: none.
  - Under the A2.1 scorer, `--calibrate` on `runs/p2b_adoption_cal` reproduces `families`, `checks`, `rule` and `calibration_passed` byte-for-byte. Only the timestamp and provenance differ.
  - The wall-clock guard is a no-op (`0` wall timeouts).
  - Supplementary trajectory-tree digest of the calibration block (computed with the A2.1 scorer; `runs/` is git-ignored): `c5def2393584b85cb1f4a867477bd60563bb80474c72112c2149efbbb6debf42` (`602` files, `R/N/S` × `qwen4/gemma4`).
- **Digests**: `docs/PREREG_V2B.md` §6.4 now holds the A2.1 digests of `run_rq2_p2b.py`, `score_p2b_adoption.py` and `test_p2b_adoption.py`. `_verify_p2b_prereg_sha_table` also parses these rows, so they are verified again at confirmatory generation. Tests: `18/18`.

### 7.12 External Review `REQ-006` Sign-Off (2026-12-20, `APPROVE_CANDIDATE_PROBE / APPROVE_P3_FRONTIER_ARCHIVE`)

- **Review**: `docs/gemini-review/15-1220-a21-and-p3-frontier-signoff.md` (audited `work/p3-p2b-prep @ 8272396`, strictly read-only, cloud bit-exact tree `d3ad53fe…31e`).
- **Verdicts**:
  - **Gate P2b-Probe (Amendment A2.1)**: **`APPROVE_CANDIDATE_PROBE`** — all `REQ-005` blockers `B1–B5` verified closed (`7,776/7,776` exhaustive `(L, G)` plan check, `18/18` `PROBE_PROVENANCE_SHA256`, `18/18` tests, exact `runs/p2b_adoption_cal` reproduction, `0` candidate study-model rollouts). Candidate label block still waits for P2a completion → `BURNED_REGISTRY_P2A.json` → pilot `8200–8291`.
  - **Gate P3-Frontier-Archive**: **`APPROVE_P3_FRONTIER_ARCHIVE`** — `30/30` archived files byte-identical to `runs/rq2_p3_artifacts/`, `$9.740153` spend reconciled (`$9.5122` across 9 sessions + `$0.228` pre-reboot `S/art_0`), `9/9` `saw_human_kf == False` and Round-1 pass.
- **Immediate condition & polish closures (zero edits to any SHA-pinned §6.1/§6.4 file)**:
  - **`C2` (closed pre-probe)**: Added the pre-declared partial-attempt resume rule in `docs/PREREG_V2B.md` §2.7 (`B5` protocol): before resuming an interrupted label-block cell, move any incomplete attempt dir lacking `result.json` outside `runs/p2b_pilot_a7_label/` verbatim and log the count here.
  - **`N-a` (closed)**: Updated residual `"Co-Primary Hypothesis H7"` (§1.3) and `"select balanced 2v2 families"` (§5 Stage 3) wording in `docs/PREREG_V2B.md`.
  - **`N-d` (closed)**: Added standalone end-to-end compatibility test `tests/test_p2b_e2e_compat.py` verifying that `run_rq2_p2b.run_cell` output passes `score_p2b_adoption.verify_probe_cell` directly (leaving pinned `run_rq2_p2b.py`, `score_p2b_adoption.py`, and `test_p2b_adoption.py` byte-identical to `REQ-006`).
  - **`C1` (tracked for pilot scorer)**: When `analyze_rq2_p2b.py` is written (strictly before any pilot rollout is scored), it will call `score_p2b_adoption.assert_labels_locked(labels.json, runs/p2b_pilot_a7_label)` in-process before reading any pilot outcome, with a dedicated unit test.
  - **`N-c` (deferred)**: `score_p2b_adoption.py` kept byte-identical to `REQ-006` (`15116c47…`); `--plan` will only be invoked after `--check-lock` with verified `CANDIDATE_FAMILIES`.

---

## 8. Study 4 (`P3`) Frontier Authoring — Operational Log (`OPS-P3-01`)

- **Host reboot interrupted session `S/art_0`** (2026-12-19 ~22:33 local / 14:33 UTC). The running `run_p3_authoring.py --mode frontier --allow-live-aistudio` process died with the host. At that point `R/art_0–2` and `N/art_0–2` were complete (on-disk `metadata.json`), and `S/art_0` held only bare trajectories `rq2_s_001…005` plus a partial `rq2_s_006` log (no `metadata.json`).
- **Action**: the partial directory was moved unmodified to `runs/rq2_p3_artifacts_interrupted/S_art_0_reboot_20261219T2233/` (not deleted), because `evaluate_gemini_attempt` does not reuse prior attempts and a stale `answer.json` could otherwise be scored against a new attempt. The runner was restarted with the same command and defaults (`--families R,N,S`, `max_rounds = 3`, global fuse `$20.00`, `GEO_RSI_SANDBOX_MODE=podman`, image `localhost/geo-rsi-sandbox:v1`). By its built-in resume (`A6`, `docs/P3_PLAN_V1.md`) it skipped the 6 completed sessions and re-ran `S/art_0` from its first bare trajectory; the `GlobalBudgetFuse` was initialized from prior on-disk spend (`$7.0678`), so the cap was not reset.
- **Outcome**: `9/9` frontier sessions complete (2026-12-20 08:49 local), all with `rounds_used = 1`. `S/art_0–2` est. cost `$0.777`, `$1.065`, `$0.831`; wall `3.0–3.9 h` each.
- **Spend**: `frontier_spend.jsonl` cumulative `$9.7402`; sum of the `9` session `metadata.json` costs `$9.5122`. The `$0.228` difference is the abandoned partial `S/art_0` attempt, which is counted against the fuse but belongs to no artifact.
- **Impact**: none on the P3 artifacts. The abandoned attempt's trajectories were never shown to the author (the session died before the authoring step), and the archived directory is excluded from `artifacts_manifest.json`.


---

### 7.13 Post-`REQ-006` Closure (`C1`, `N-c`, `G1`) & Independent Audits (`REQ-007`, `REQ-008A`) (2026-12-20, Append-Only Continuation of §7)

- **`REQ-007` audit (`f130d09..37df1b1`, `APPROVE`)**: Independent fresh-context audit verified the `Q3-3` `9/9` frontier clause-to-branch bijection audit (`results/rq2_p3_frontier_authoring/{clause_branch_audit_completed.json,Q3_3_AUDIT_SUMMARY.md}`), `scripts/register_burned_pool.py`, and closure of `REQ-006` `C2`, `N-a`, and `N-d` (`0` blockers, `0` frozen files modified).
- **`REQ-006` Condition `C1`, `N-c`, and `G1` closed (`e5a24d5`, `REQ-008A` `APPROVE`)**:
  - **`C1` (closed pre-probe)**: Implemented `analyze_rq2_p2b.py` (`--mode pilot` and `--mode confirmatory`) and `tests/test_analyze_rq2_p2b.py` (`8/8` test suites). `analyze_rq2_p2b.py` calls `score_p2b_adoption.assert_labels_locked(labels_path, label_block_root)` strictly in-process before opening any manifest, truth, audit, result, or answer file, failing closed on missing tags, modified `labels.json`, or label-block trajectory-tree drift.
  - **`N-c` (closed without touching frozen §6.4 files)**: `analyze_rq2_p2b.py` validates candidate family keys strictly against `CANDIDATE_FAMILIES` (`P2B_N4`, `P2B_P`, `P2B_V`, `P2B_F`, `P2B_H`) before invoking `score_p2b_adoption.confirmatory_plan`, leaving `benchmarks/score_p2b_adoption.py` (`15116c47…`) byte-identical to `REQ-006`.
  - **`G1` (guard parity)**: Extended `scripts/check_repo.py` (`check_frozen_digests`) so `results/p2b_adoption/labels.json` (once populated post-`p2b-pred-v1`) is verified via `report_sha256` alongside `calibration.json`.
  - **Independent audit (`REQ-008A`)**: Fresh-context verification of `e5a24d5` returned `APPROVE` (`0` blockers; all §2.1 and §6.1/§6.4 frozen files untouched; `0` candidate study-model rollouts executed).

---

### 7.14 Study 2 (`P2a`) Execution Closure (`DEV-P2A-02` / `REQ-009`) & `P2b` Stage-3 Outcome-Blind Label Block (`T1`, Pre-`p2b-pred-v1`) (2026-12-21, Append-Only Continuation of §6.6 / §7)

- **P2a Confirmatory Execution & Unblinding Closure (`DEV-P2A-02`, `2e6a88f`, `REQ-009` `APPROVE`)**:
  - **Execution (`2026-12-20T16:23Z–19:24Z`)**: Executed from frozen detached worktree `prereg-v2a.1 @ d68f0dc` on a single Colab G4 (`37.53 CU` spent; `384.53 CU` remaining). `520/520` rollouts completed with **`0` canonical `transport_error`**, `0` zero-token completions, and `0` leaked attempts. `15` `.transport_retry_*` backup directories occurred across `13` `qwen4/R` jobs (`15/15` caused by rootless Podman 10 s PID-reaper `TimeoutExpired` under 12-worker host contention; every affected attempt auto-recovered cleanly within `max_transport_retries = 2`).
  - **Confirmatory & B1 Telemetry Outcomes**:
    - **`H5` (`a7_tf > a7_active`)**: **REJECTED** — $\hat{\theta} = +23.75\text{ pp}$, 95% CI $[+13.44, +34.06]\text{ pp}$, $z = 4.515$, $p_{\text{onesided}} = 3.17 \times 10^{-6}$ (`gemma4 +32.50 pp`, `qwen4 +15.00 pp`).
    - **`H5b` (`a7_tf` non-inferiority vs `a5_passive_ksys`, margin `-7.5 pp`)**: **NOT REJECTED** — $\hat{\theta} = -2.50\text{ pp}$, 95% CI $[-12.35, +7.35]\text{ pp}$, $z = 0.9953$, $p_{\text{onesided}} = 0.1598$ (`gemma4 +11.25 pp`, `qwen4 -16.25 pp`). Pooled `R` pass rates: `a5 = 73.12% (117/160)`, `a7_active = 46.88% (75/160)`, `a7_tf = 70.63% (113/160)`.
    - **§4.4 / `B1` Telemetry & `R_oos`**: Selected row `ROW_2_H5_ONLY_INV_RISES` (`h5_only_inv_rises_with_persistent_h3_overwrite`: `invoked_rises = True` `51.88% -> 86.88%`, `strict_rises = True` `41.88% -> 66.25%`, `persistent_harmful_overwrite = True` on `h3`, `oos_safety_flagged = False` with `R_oos` $\Delta\text{pass} = 0.00\text{ pp}$ and `0` spurious `radiometry.py` invocations).
    - **Archived Digests (`2e6a88f`)**: `results/rq2_p2a/p2a_confirmatory_report.json` (`501c4256…49e5`), `results/rq2_p2a/p2a_telemetry_report.json` (`765eae36…292e`), `benchmarks/BURNED_REGISTRY_P2A.json` (`90` entries `7300–7389`, file SHA-256 `7d6ae281…e6ea`, `pool_digest = fe5da338…8926`).
- **P2b Stage-3 Outcome-Blind Label Block (`T1`, Pre-`p2b-pred-v1`)**:
  - **Pilot Pool**: Generated `benchmarks/rq2_p2b_pilot` in offline OCI (`60` instances across `N4, P, V, F, H`, seeds `8200–8291`, `manifest_sha256 = 72b31abf6069…`, `observed_max_iou = 0.2346 <= 0.25`, `0/788` collisions across 4 burned ledgers; directory kept untracked).
  - **Label-Block Rollouts (`runs/p2b_pilot_a7_label`)**: Executed `120/120` `a7_active` rollouts on the same Colab G4 (`gemma4` `60/60` -> in-place hot-swap -> `qwen4` `60/60`; `374.25 CU` balance remaining). `0` `transport_error`/`api_error` across all 10 cells, **`0` `REQ-006 C2` partial-attempt directory moves**, and live `REQ-006 N-d` `verify_probe_cell` check passed immediately after `gemma4/N4`. Zero `answer.json` files were scored or inspected.
  - **Locked Candidate Labels (`results/p2b_adoption/labels.json`)**:
    - `report_sha256`: `74f83c22d60e0096a7c9271cbb628604f3409f8fe47683e5b169cbae83b8a4ad` (recorded in `docs/PREREG_V2B.md` §6.4).
    - `trajectory_tree`: `c9bdb9a6f2ddbcbc6a13c4010e01ad2ae87d7e396855adee4ac15da574e3aefa` (`762` files).
    - Locked §2.6 classifications: **`V -> pred_le_0`** (`0.0000`; `qwen4 0/12`, `gemma4 0/12`), **`F -> pred_le_0`** (`0.5417`; `qwen4 12/12`, `gemma4 1/12`), **`H -> pred_gt_0`** (`1.0000`; `qwen4 12/12`, `gemma4 12/12`), **`N4 -> uncertain`** (`0.7917`; `qwen4 10/12`, `gemma4 9/12`), **`P -> uncertain`** (`0.7917`; `qwen4 12/12`, `gemma4 7/12`).

---

### 7.15 `P2b` Stage-3 Pilot Qualification, Multi-Suite Burned Ledger & Pre-`prereg-v2b` §6.1 Freeze (`T2`) (2026-12-21, Append-Only Continuation of §7)

- **Label-Lock Audit & Tag (`REQ-010` `APPROVE`, `p2b-pred-v1 @ 629d664`)**: Fresh-context audit verified `629d664`, annotated tag `p2b-pred-v1` was cut prior to any non-label pilot arm rollout, and `score_p2b_adoption.py --check-lock` returned `LOCK OK`.
- **Remaining Pilot Arms (`runs/p2b_pilot_arms`, `240/240` complete)**: Executed `a4_inspect` and `a5_passive_ksys` across `N4, P, V, F, H` (`qwen4` `120/120` -> in-place hot-swap -> `gemma4` `120/120`; `0` `transport_error`/`api_error` across all 10 cells, `0` watchdog aborts; hash-locked `runs/p2b_pilot_a7_label/` untouched; `350.58 CU` remaining).
- **Pilot Qualification & Branch Selection (`results/p2b_pilot/p2b_pilot_report.json`, `REQ-006 C1` in-process `assert_labels_locked` verified)**:
  - `report_sha256`: `b71691d5ee54db6c84d7bb3a4d7e63d49020106343001a56b4a76ea200135227` (file SHA-256 `e2babeb73c447807360090b8b2114b9dd6bb53c4b33733c78c6632ef1bb8a2f8`).
  - **5-Family §1.2(2) Qualification & `N2` Descriptive Summary**:
    - **`N4`** (`uncertain`, `adopt = 0.7917`): `a4 = 4.17%`, `a5 = 91.67%`, `a7 = 91.67%`, `a5 - a4 = +87.50 pp`, `theta75 = +0.00 pp` -> **DISQUALIFIED** (`tool_validity_ok = False`: `fixture_rc0 = 12/12`, `pilot_rc0 = 15/19`, `combined_rc0_rate = 27/31 = 0.8710 < 0.90`).
    - **`P`** (`uncertain`, `adopt = 0.7917`): `a4 = 33.33%`, `a5 = 75.00%`, `a7 = 83.33%`, `a5 - a4 = +41.67 pp`, `theta75 = +8.33 pp`, `combined_rc0_rate = 31/31 = 1.000` -> **QUALIFIED** (`descriptive_only`).
    - **`V`** (`pred_le_0`, `adopt = 0.0000`): `a4 = 79.17%`, `a5 = 62.50%`, `a7 = 54.17%`, `a5 - a4 = -16.67 pp`, `theta75 = -8.33 pp` -> **DISQUALIFIED** (`non_ceiling_a4_le_60pct = False` at `79.17% > 60%`, `knowledge_manipulation_ge_10pp = False` at `-16.67 pp < +10 pp`).
    - **`F`** (`pred_le_0`, `adopt = 0.5417`): `a4 = 0.00%`, `a5 = 41.67%`, `a7 = 54.17%`, `a5 - a4 = +41.67 pp`, `theta75 = +12.50 pp`, `combined_rc0_rate = 24/25 = 0.960` -> **QUALIFIED** (`h6_pred_le_0`, `H7_families`).
    - **`H`** (`pred_gt_0`, `adopt = 1.0000`): `a4 = 0.00%`, `a5 = 41.67%`, `a7 = 50.00%`, `a5 - a4 = +41.67 pp`, `theta75 = +8.33 pp`, `combined_rc0_rate = 36/36 = 1.000` -> **QUALIFIED** (`h6_pred_gt_0`).
  - **Pre-Registered `(L = 1, G = 1)` Confirmatory Plan (`confirmatory_plan`)**:
    - `qualified = ["P", "F", "H"]`, `run_families = ["P", "F", "H"]` (`P: 7450–7499`, `F: 7500–7549`, `H: 7550–7599`), `descriptive_only_families = ["P"]`.
    - `H7 = "confirmatory_single_family"` on `H7_families = ["F"]` at full one-sided $\alpha = 0.025$ (`5` arms on `F`: `a4_inspect, a5_passive_ksys, a7_active, a7_tf, a7_placebo` = `500` runs across 2 models); `H6 = "descriptive"` (`H` vs `F`, `4` arms on `P` and `H`: `a4_inspect, a5_passive_ksys, a7_active, a7_tf` = `800` runs across 2 models); Stage-4 confirmatory total = **`1,300` runs**.
- **Multi-Suite Pilot Burned Ledger & §6.1 Freeze**:
  - Registered `benchmarks/BURNED_REGISTRY_P2B_PILOT.json` (`75` entries = `15` `rq2_p2b_dev_npi` + `60` `rq2_p2b_pilot`, seeds `8200–8399`, `0` collisions vs `788` prior burned entries across 4 ledgers -> **`863` cumulative burned entries**, file SHA-256 `16f9bef38cd88102add27e47abb0f0434d33772ff0ea72902a11fb5343f0a4d4`).
  - Populated the 4 remaining `PENDING_PRE_TAG_FREEZE` rows in `docs/PREREG_V2B.md` §6.1 (`score_p2b_npi.py`, `score.py`, `registry.py`, `BURNED_REGISTRY_P2A.json`), leaving all 7 probe-material rows and §6.4 digests byte-identical to `p2b-pred-v1`.

---

### 7.16 `P2b` Stage-4 Confirmatory Execution & Unblinding Closure (`T3`) + Pre-`p3-plan-v1` §6 Freeze (2026-12-21, Append-Only Continuation of §7)

- **Pre-Stage-4 Audit & Tag (`REQ-011` `APPROVE`, `prereg-v2b @ b89712c`)**: Fresh-context audit verified `b89712c` (`0` blockers; `NB-1` mechanism footnote on `N4`'s 4 non-`rc=0` pilot tool calls: compound shell commands where a downstream step exited non-zero after `deaccumulate.py`, scored verbatim by the frozen Study-1 command-level `exit_code == 0` rule without post-hoc modification), and annotated tag `prereg-v2b` was cut prior to generating `benchmarks/rq2_p2b_confirmatory`.
- **Stage-4 Sealed Pool & Execution (`1,300 / 1,300` complete, `91.57 CU`, `259.01 CU` remaining)**:
  - **Confirmatory Pool**: Generated `benchmarks/rq2_p2b_confirmatory` in offline OCI (`150` instances: `P 7450–7499`, `F 7500–7549`, `H 7550–7599`, `manifest_sha256 = 24e63f7a23d5…`, `observed_max_iou = 0.2346 <= 0.25`, `0/863` collisions across 5 ledgers; directory kept untracked).
  - **Execution (`runs/rq2_p2b_confirmatory`)**: Executed `gemma4` `650/650` (`4h 18m`; `0` canonical `transport_error`, `7` `.transport_retry_0` auto-recoveries on `gemma4/F` following 1 clean `watchdog_vllm.sh` `exit 10` abort+resume at `91/250`, `0` manual purges) -> in-place hot-swap -> `qwen4` `650/650` (`2h 50m`, `0` transport errors, `0` watchdog aborts). Total missingness: `0` `transport_error` across all 5 arms (`transport_missing_rate = 0.0`), `0` leaked attempts, `9 / 1,300` `wall_timeout` (counted as ITT fail in primary analysis; `itt_transport_missing_as_fail` and `wall_timeout_as_missing` sensitivities yield identical decisions).
- **Stage-4 Confirmatory Outcomes (`results/rq2_p2b_confirmatory/p2b_confirmatory_report.json`, branch `L1_G1_H7_only`, one-sided $\alpha = 0.025$)**:
  - `report_sha256`: `8807cd72439683fb35d0a0e20efa293209c5a733e6eb50ab640c805eaf52bd49` (file SHA-256 `720315adfe60552fd03573fc54db296e3a8c7511319ab9e55cc8ba650c10053c`).
  - **Confirmatory `H7` (`a7_tf > a7_active` on single low-adoption family `F`, $N = 50$, $\alpha = 0.025$)**: **NOT REJECTED** — $\hat{\theta} = -3.00\text{ pp}$, 95% CI $[-10.09, +4.09]\text{ pp}$, $z = -0.8295$, $p_{\text{onesided}} = 0.7966$ (`gemma4 -4.00 pp`, `qwen4 -2.00 pp`). Companion placebo contrasts on `F`: `a7_tf - a7_placebo = +3.00 pp` ($[-5.59, +11.59]\text{ pp}$, $p = 0.2468$); `a7_placebo - a7_active = -6.00 pp` ($[-13.74, +1.74]\text{ pp}$).
  - **Descriptive `H6` (`H` vs `F`) & Per-Family `theta75 = a7_active - a5_passive_ksys`**:
    - **`P`** (`uncertain`, descriptive-only): `a4 = 47.0%`, `a5 = 78.0%`, `a7 = 91.0%`, `a7_tf = 86.0%`; **`theta75 = +13.00 pp`** ($[+3.79, +22.21]\text{ pp}$, $p = 0.0028$).
    - **`F`** (`pred_le_0`, `H7_families`): `a4 = 3.0%`, `a5 = 31.0%`, `a7 = 55.0%`, `a7_tf = 52.0%`, `a7_placebo = 49.0%`; **`theta75 = +24.00 pp`** ($[+13.43, +34.57]\text{ pp}$, $p = 4.25 \times 10^{-6}$; `gemma4 +28.0 pp`, `qwen4 +20.0 pp`).
    - **`H`** (`pred_gt_0`): `a4 = 3.0%`, `a5 = 54.0%`, `a7 = 66.0%`, `a7_tf = 69.0%`; **`theta75 = +12.00 pp`** ($[-1.00, +25.00]\text{ pp}$, $p = 0.0352$; `qwen4 +26.0 pp`, `gemma4 -2.0 pp`); descriptive `Delta_H6 = -12.00 pp` ($[-28.75, +4.75]\text{ pp}$).
  - **Descriptive Label-Transfer Check (`N1`, `3 / 3 = 100%` class stability)**: All 3 confirmatory families remained in their exact locked pilot adoption classes (`P = 82.0% -> uncertain`; `F = 58.0%` [`qwen4 100%`, `gemma4 16%`] `-> pred_le_0`, with `a7_tf = 62.0%` and `a7_placebo = 60.0%`; `H = 100.0% -> pred_gt_0`).
- **Confirmatory Burned Ledger & Pre-`p3-plan-v1` §6 Freeze**:
  - Registered `benchmarks/BURNED_REGISTRY_P2B_CONF.json` (`150` entries `7450–7599`, `0` collisions vs `863` prior burned entries across 5 ledgers -> **`1,013` cumulative burned entries across 6 ledgers**, file SHA-256 `1dae471cab61be2b08f2bf94bbbcdd32ecff8ce5b42f62f6da4b6a13dc82adfd`).
  - Populated all 13 non-self `PENDING_PRE_TAG_FREEZE` rows in `docs/P3_PLAN_V1.md` §6 (`L182–194`) prior to cutting `p3-plan-v1`.

---

### 7.17 `REQ-012b` (`P2b` Stage-4 Audit & `\\\n` Detector Forensics) & Pre-Eval Descriptive Harness Amendment `p3-plan-v1.1` (2026-12-21, Append-Only Continuation of §7)

- **`REQ-012b` Independent Audit (`APPROVE`) & `P2b` `NB-1` Multi-Line `\\\n` Detector Forensics**:
  - Independent fresh-context audit verified all `1,300 / 1,300` P2b Stage-4 confirmatory rollouts (`0` discrepancies, `0` leaked attempts, `0` canonical `transport_error`, `7` `.transport_retry_0` auto-recoveries cleanly reconciled, `1,013` cumulative burned entries across `6` ledgers).
  - **Forensic root-cause of `gemma4` measured adoption on `F` (`16%`) and `P` (`64%`)**: Trajectory forensics established that `gemma4` voluntarily executed `/work/tools/gauge_datum.py inundate` in **`50 / 50 = 100%`** of confirmatory `F` `a7_active` runs (`12 / 12 = 100%` in pilot) and `/work/tools/conservative_resample.py` in **`50 / 50 = 100%`** of confirmatory `P` `a7_active` runs with `rc = 0`, formatting long CLI invocations across POSIX `\\\n` backslash line continuations. Frozen `rq2_runner.py:310` (`_is_python_tool_exec`, imported read-only by `score_p2b_adoption.py`) uses `[^\n;&|]*` without `re.DOTALL` / `\\\n` folding (`0` classification differences across Study 1 `600`, P2a `320`, and A2 `R/N/S` calibration `96` runs).
  - **Strict preregistration preservation**: Frozen `rq2_runner.py`, `score_p2b_adoption.py`, locked `p2b-pred-v1` labels, and the primary confirmatory `H7` null verdict (`-3.00 pp`, $p = 0.7966$, NOT REJECTED) are preserved untouched; substantively, all 3 qualified P2b families (`P`, `F`, `H`) exhibited **`100%` (`300 / 300`)** voluntary active-tool execution across both models with positive tool gains (`+13.00 / +24.00 / +12.00 pp` and `-51.6%` completion tokens), explaining why `H7` (`a7_tf > a7_active` on `F`) was null (baseline tool adoption on `F` was already at the `100%` ceiling).
- **Pre-Eval Descriptive Harness Amendment `p3-plan-v1.1` (`0 / 1,440` P3 Eval Rollouts Executed; Sealed `benchmarks/rq2_p3_eval/` `7700–7819` Untouched)**:
  - **Observed single-turn thinking truncation under `p3-plan-v1` (`547e662`)**: During Stage T4a 30B self-authoring on `8360–8377`, `run_p3_authoring.py::_call_local_vllm_author` hardcoded `max_tokens = 12288` while `eval_kernel.py:444` omits `thinking_budget` when `api_style == "vllm"`. Because monolithic single-turn CLI synthesis drafts and self-checks `300–450`-line Python scripts inside `<think>`, **`9 / 9` `qwen4` `tool_SelfCompile` sessions** (`27 / 27` turns: `completion_tokens = 36,864 = 3 × 12,288`, `reasoning_tokens = 36,864`, `0` content tokens, `0`-byte `artifact.py`) and **`1 / 9` `gemma4` `tool_SelfCompile` session** (`S/art_0`: `36,864` completion / `36,861` reasoning tokens, `0`-byte `artifact.py`; plus single-round truncations in `N/art_1` and `S/art_2`) hit the `12,288` token ceiling mid-thinking. By contrast, shorter `<capsule>` authoring (`text_SelfRefine`) succeeded `9 / 9` on both models (`qwen4 47/54 = 87.0%`, `gemma4 31/54 = 57.4%` dev pass) and `gemma4` `tool_SelfCompile` achieved `8 / 9` Gate-2 / `6 / 9` `usable_tool`.
  - **Archive & 1-Constant Fix**: All pre-amendment `12,288`-token `tool_SelfCompile` directories (`qwen4` `9/9` and `gemma4/S/art_0`) were archived verbatim to `runs/rq2_p3_artifacts_v1_12k_truncated/tool_SelfCompile/` (`frontier/` `28/28` and `text_SelfRefine/` untouched). Because P3 is a Descriptive / Mechanism Generalization Study (`docs/P3_PLAN_V1.md` §0, zero confirmatory $\alpha$ spent), `0 / 1,440` evaluation runs on `7700–7819` have been executed, and `docs/P3_PLAN_V1.md` never pinned `max_tokens = 12288` for offline authoring, `LOCAL_SELF_AUTHOR_MAX_TOKENS` in `run_p3_authoring.py` is raised `12288 -> 32768` (new SHA-256 `e5a4d8fc6569040e02fa02583c2fccaedaa8a867e5123f437f1d5252dd102bd2`, updated in `docs/P3_PLAN_V1.md` §6) prior to tagging `p3-plan-v1.1` for symmetric re-compilation of the `12,288`-truncated `tool_SelfCompile` sessions (`qwen4` `9/9` and `gemma4/S/art_0`).

---

### 7.18 `REQ-013` Sign-Off (`p3-plan-v1.1`), `qwen4` `32,768`-Cap `tool_SelfCompile` Partial Run (`6 / 9`), `qwen4/R/art_1..2` Gate-2 Forensics & Clean Pre-Cutoff G4 Teardown (2026-12-21 / 2026-12-22, Append-Only Continuation of §7)

- **`REQ-013` Independent Audit (`APPROVE`) & `p3-plan-v1.1` Tag (`92e6e83`)**:
  - Fresh-context Carbon High audit verified commit `92e6e83` (`0` blockers; `1`-constant change `LOCAL_SELF_AUTHOR_MAX_TOKENS = 12288 -> 32768` in `run_p3_authoring.py`, SHA-256 `e5a4d8fc6569040e02fa02583c2fccaedaa8a867e5123f437f1d5252dd102bd2` pinned in `docs/P3_PLAN_V1.md` §6; `0 / 1,440` P3 evaluation rollouts executed and sealed `benchmarks/rq2_p3_eval/` `7700–7819` untouched), and annotated tag `p3-plan-v1.1` was cut on `92e6e83` prior to launching the `32,768`-token re-compilation run.
- **`qwen4` `32,768`-Cap `tool_SelfCompile` Partial Execution (`2026-12-21 22:09 -> 23:25 CST`, `6 / 9` Sessions Complete: `R` `3/3` + `N` `3/3`)**:
  - **`qwen4/N` (`art_0, art_1, art_2`)**: **`3 / 3` non-empty** (`674 / 846 / 964` lines; `22,651 / 26,458 / 33,416` bytes), **`3 / 3` passed strict O2 static linting** (`0` hardcoded constants, `0` oracle references) and **OCI Gate-2** (`help_rc = 0`, `syntax_rc = 0`, `dev_probe_rc = 0`, `examples_passed = 2/6` each, `usable_tool = True`). Clause-to-branch pre-audit (`.work/q3_3_sc_qwen4_v11_draft.json`) verified `10 / 10` `K_N` clauses represented in AST across all 3 scripts with `0` unmatched tool branches (recording runtime implementation bugs in `N/art_1` L533/555 storing `tags['type']` instead of `tags['restriction']` on `TurnRestriction`, and `N/art_2` L306 unindented `elem.clear()` during `ET.iterparse`).
  - **`qwen4/R` (`art_0, art_1, art_2`) & Two-Layer Forensic Diagnosis of `art_1..2` `gate2_passed = False`**:
    - `qwen4/R/art_0`: Hit `finish_reason = "length"` at `32,768` completion tokens inside `<think>` across all 3 rounds (`98,304` reasoning tokens, `0` content tokens, `0`-byte `artifact.py`), retained verbatim as an empty placeholder under `Q3-9` ITT (`usable_tool = False`).
    - `qwen4/R/art_1` (`1,388` lines, `51,040` bytes, `selected_round = 3/3`, `examples_passed = 3/6`, strict O2 `ok = True`) and `qwen4/R/art_2` (`1,132` lines, `44,416` bytes, `selected_round = 2/3`, `examples_passed = 4/6`) both compiled `10 / 10` `K_R` clauses (`0` hardcoded Sentinel-2 `-1000` or Landsat `2.75e-5`/`-0.2` constants; `5` and `4` unmatched tool branches respectively for optional Sentinel-2 `SCL {4,5,6}` clear-class masking absorbed from `author-dev` prompt `rq2_r_003_hel_h2`, explicit in all P3 `R` `SCL` evaluation prompts; `art_2`'s static O2 `prompt.md` flag is a false positive on its defensive anti-Oracle refusal set `SKIP_FILE_NAMES = {"prompt.md", "PROMPT.md", "answer.json", "ANSWER.json"}` / `_guard_paths`). Both passed `--help` (`help_rc = 0`, `gate2_help_passed = True`) and `py_compile` (`syntax_rc = 0`), yet recorded `gate2_passed = False` (`dev_probe_rc = 1`, `usable_tool = False`):
      1. *Immediate Gate-2 mechanism*: `run_p3_authoring.py:491-498` (`dev_data_probe`) dynamically imports `/work/tools/radiometry.py` via `spec_from_file_location('p3_smoke_mod', ...)` + `spec.loader.exec_module(mod)` without registering `sys.modules[spec.name] = mod`. Because both `R/art_1` (L331/527/683/881) and `R/art_2` (L494/506/518) combine `from __future__ import annotations` (PEP 563) with `@dataclass`, Python 3.12's `dataclasses._is_type` (`sys.modules.get(cls.__module__).__dict__`) raises `AttributeError: 'NoneType' object has no attribute '__dict__'` at import time (reproduced directly inside `localhost/geo-rsi-sandbox:v1`; `N/art_0..2` avoided `@dataclass` and passed `dev_probe_rc = 0`). Because `run_p3_authoring.py:508` sets `output_snippet = (out_help or syntax_out or dev_probe_out)[:1000]`, non-empty `out_help` (`help_rc = 0`) masked `dev_probe_out` in the repair prompt.
      2. *Underlying CLI runtime verification*: Trajectory forensics of `verify_round_{3,2}` confirmed that even when invoked as `__main__`, `R/art_1` contains unexercised-by-`--help` bugs (`finalize_args` L1226 `dict(QA_BITS)[key]` `KeyError: 'fill'` and `classify_raster` L791 undefined `RE_SCL`) and `R/art_2` passes `list[str]` from `_resolve_inputs_outputs` (L942) into `_guard_paths` (L960 `p.parts` `AttributeError`); the 30B verifier achieved `3/6` and `4/6` by inspecting `/work/tools/radiometry.py` after the traceback and patching/calling its `K_R` calibration logic in `/work/`. Retaining both verbatim under `Q3-9` ITT with `usable_tool = False` and `gate2_help_passed = True` (both already reported by `analyze_rq2_p3.py`) is therefore substantively accurate and requires **zero edits** to frozen `run_p3_authoring.py`.
- **Clean Pre-`23:30 CST` Colab G4 Teardown & Campaign Spend Accounting (`2026-12-21 23:25:51 CST`)**:
  - Prior to the hard `23:30 CST` shutdown deadline, `run_p3_authoring.py` and `vllm` were stopped cleanly on the VM (`rsync` verified `6/9` completed `qwen4` `tool_SelfCompile` sessions + partial `qwen4/S/art_0` Round-1 verification logs on local disk), and the single Colab G4 session was terminated (`colab session list`: **`0` active sessions, `0.00 CU/hr`, `137.55 CU` balance banked**).
  - Across the continuous `23h 15m` single-G4 campaign (`422.06 CU -> 137.55 CU` = **`284.51 CU` total**), the swarm completed: `P2a` confirmatory (`520 / 520`), `P2b` Stage-3 label block + qualification (`360 / 360`), `P2b` Stage-4 confirmatory (`1,300 / 1,300`), and `P3` local 30B authoring (`18/18` `text_SelfRefine` + `9/9` `gemma4` `tool_SelfCompile` + `6/9` `qwen4` `32,768`-cap `tool_SelfCompile` = **`42 / 45` total P3 authoring sessions** when combined with the `9/9` archived frontier sessions).
- **Next-VM Resume Protocol (`P3` Completion)**:
  - Before resuming `run_p3_authoring.py --mode self-compile --profile qwen4 --families R,N,S`, move or remove the incomplete `runs/rq2_p3_artifacts/tool_SelfCompile/qwen4/S/art_0/` directory (which has no `metadata.json`, interrupted cleanly mid-`verify_round_1` at teardown) so `S/art_0..2` run cleanly from scratch while completed `R/art_0..2` and `N/art_0..2` are skipped automatically via on-disk `metadata.json`; optionally re-run `gemma4/S/art_0` under the `32,768` cap (`p3-plan-v1.1` symmetry), finalize `artifacts_manifest.json` + the complete `36`-pair `Q3-3` audit JSON, and execute the `1,440`-run 6-arm P3 evaluation on `benchmarks/rq2_p3_eval/` (`7700–7819`).

---

### 7.19 Post-Audit Zero-GPU Remediation Batch 1 (`A1` Strict-ITT Companion Reports, `A2` `v2` Invocation Audit, `A3` `P3` 5-Signal Matrix & Symmetric `32k` Rule, `A6` `P2b` Public Records Export) (2026-12-22, Append-Only Continuation of §7)

- **`A1` — Budget-Exhaustion Strict-ITT Scoring Audit & Versioned Companion Reports (`2026-12-22`, `scripts/audit_itt_strict.py`)**:
  - **Discovery & Baseline Scope**: Identified during independent post-run audit on `2026-12-22` across baseline tags `prereg-v1.1` (Stage 6), `prereg-v2a.1` (`P2a`), and `p2b-pred-v1` / `prereg-v2b` (`P2b` Stage 3–4). While `docs/PREREG_V1.md` §4.4, `docs/PREREG_V2A.md` §4.5, and `docs/PREREG_V2B.md` §4 classify `ITT_FAIL_TERMINATIONS = {context_overflow, api_error, max_steps, wall_timeout, no_answer}` as ITT failures (while keeping `transport_error`/`infra_error` excluded pairwise in primary complete-case and coded `0.0` in `itt_transport_missing_as_fail`), the frozen analyzers read `rec["pass"]` (`answer_ok`) directly from `score_answer(truth, answer.json)`, counting runs that had already written a numerically passing `answer.json` before exhausting the 40-step or 900 s wall-clock budget as `pass = True`.
  - **Exact Affected Rows (`20 / 5,780` total runs = `19` confirmatory + `1` `P2b` pilot; `0` frozen files or archived reports modified)**:
    1. *Stage 6* (`12 / 3,600` unique runs = `10 max_steps + 2 wall_timeout`; `7` in core 4 arms + `5` in extra anchor arms): `S/gemma4/a6/rq2_s_093_vie_h3` (`max_steps`), `N/qwen4/a6/rq2_n_062_ber_h2` (`max_steps`), `R/qwen4/a5/rq2_r_058_ber_h2` (`max_steps`), `R/qwen4/a7/rq2_r_060_mel_h2` (`max_steps`), `S/qwen4/a5/rq2_s_051_hel_h2` (`max_steps`), `S/qwen4/a5/rq2_s_070_ber_h3` (`wall_timeout`, `1069.3 s`), `S/qwen4/a6/rq2_s_077_vie_h3` (`wall_timeout`, `917.8 s`), plus anchor-only `N/qwen4/a8/rq2_n_045_vie_h2`, `R/qwen4/a1/rq2_r_048_mel_h2`, `R/qwen4/a8/rq2_r_066_ber_h3`, `R/qwen4/a4_decoy/rq2_r_054_ber_h2`, `S/qwen4/a2/rq2_s_077_vie_h3` (all `max_steps`).
    2. *P2a* (`2 / 520` = `1 max_steps + 1 wall_timeout`): `R/qwen4/a7_active/rq2_r_030_ber_h2` (`max_steps`), `R/gemma4/a7_tf/rq2_r_064_mel_h3` (`wall_timeout`, `909.1 s`).
    3. *P2b Confirmatory* (`5 / 1,300` = `5 max_steps, 0 wall_timeout`, all `qwen4`): `F/a7_active/p2b_flood_037_mel`, `F/a7_tf/p2b_flood_039_ber`, `H/a4_inspect/p2b_hydro_043_ber`, `H/a5_passive_ksys/p2b_hydro_010_vie`, `H/a7_tf/p2b_hydro_022_vie`.
    4. *P2b Pilot* (`1 / 360` = `1 max_steps`): `H/qwen4/a5_passive_ksys/p2b_hydro_003_ber` (`H` `a5` `10/24 -> 9/24`; `qualified_families == ["P", "F", "H"]` and `confirmatory_plan` unchanged).
  - **Dual-Convention Comparison & Unchanged Confirmatory Verdicts**:
    - `H1` (`a7 - a5 > -7.5 pp`): archived **`+17.67 pp`** `[+12.89, +22.44]` -> strict-ITT **`+18.00 pp`** `[+13.21, +22.79]` (**REJECTED / PASSED**).
    - `H2` (`a7 / a5` output-token GMR): archived **`0.4782`** `[0.4545, 0.5032]` -> strict-ITT **`0.4782`** `[0.4545, 0.5032]` (**REJECTED / PASSED**).
    - `H3` (`a5 - a4 > 0`): archived **`+41.50 pp`** `[+37.00, +46.00]` -> strict-ITT **`+41.00 pp`** `[+36.49, +45.51]` (**REJECTED / PASSED**).
    - `H4` (`a7 - a6 > 0`): archived **`+23.83 pp`** `[+19.24, +28.42]` -> strict-ITT **`+24.17 pp`** `[+19.59, +28.75]` (**REJECTED / PASSED**).
    - `H5` (`P2a` `a7_tf - a7 > 0`): archived **`+23.75 pp`** `[+13.44, +34.06]` ($p = 3.17 \times 10^{-6}$) -> strict-ITT **`+23.75 pp`** `[+13.29, +34.21]` ($p = 4.26 \times 10^{-6}$, **REJECTED / PASSED**).
    - `H5b` (`P2a` `a7_tf - a5 > -7.5 pp`): archived **`-2.50 pp`** `[-12.35, +7.35]` ($p = 0.1598$) -> strict-ITT **`-3.125 pp`** `[-13.04, +6.79]` ($p = 0.1936$, **NOT REJECTED**; `ROW_2_H5_ONLY_INV_RISES` unchanged).
    - `H7` (`P2b` `F` `a7_tf - a7 > 0`): archived **`-3.00 pp`** `[-10.09, +4.09]` ($p = 0.7966$) -> strict-ITT **`-3.00 pp`** `[-10.62, +4.62]` ($p = 0.7798$, **NOT REJECTED**); descriptive `P/F/H` `theta75` shifts `+13.00 / +24.00 / +12.00 pp -> +13.00 / +23.00 / +13.00 pp` (`H` 95% CI `[-1.00, +25.00] -> [+0.23, +25.77] pp`, strictly descriptive under `L=1, G=1` with `qwen4 +28.0 / gemma4 -2.0 pp` model heterogeneity).
    - Companion reports archived at `results/rq2_confirmatory/confirmatory_report_strict_itt.json` (`report_sha256 = 6aef877ba28a…`), `results/rq2_p2a/p2a_confirmatory_report_strict_itt.json` (`3c1c8e8b794b…`), `results/p2b_pilot/p2b_pilot_report_strict_itt.json` (`c7b2ea2d1418…`), and `results/rq2_p2b_confirmatory/p2b_confirmatory_report_strict_itt.json` (`74fed5a3c06f…`).
  - **Pre-Eval `P3` (`0 / 1,440` Executed) Scoring Rule Lock**: Prior to running `run_rq2_p3.py` on `7700–7819`, `P3` is locked to report **both** strict in-budget ITT (`in_budget_ok`, coding `ITT_FAIL_TERMINATIONS` as fail while keeping `transport_error`/`infra_error` pairwise-excluded in `contrasts_two_level`) and `archived_answer_only` (`analyze_rq2_p3.py` output) side-by-side via `scripts/audit_itt_strict.py --mode p3`, while orthogonally enforcing `Q3-9` retention of all empty/broken authored tools.
- **`A2` — Four-Signal `v2` Invocation & Execution Audit (`scripts/audit_invocation_v2.py`, `results/audit_invocation_v2_summary.json`, `report_sha256 = 6d8633f2b43d…`)**:
  - Audited `2,260` active-tool trajectories (`1,080` Stage 6 + `360` `P2a` + `120` `P2b` pilot label + `700` `P2b` confirmatory) + `2,040` Stage 6 non-active trajectories (`0` false positives), separating `command_matched` (quote/heredoc-aware `\\\n` folding + AST variable-tracked `subprocess`), `tool_process_ok` (tool stdout completion banner / error-free execution), `shell_step_rc0`, and `downstream_consumed`.
  - Identified `176` total discrepancies (`0` FPs): `171` multi-line `\\\n` FNs in `P2b` `gemma4` (pilot `F 1/12 -> 12/12`, `P 7/12 -> 12/12`, `H 12/12 -> 12/12`, `N4` `15/19` `shell_step_rc0` vs `19/19` `tool_process_ok`; confirmatory `a7_active` `gemma4` `F 8/50 -> 50/50`, `P 32/50 -> 50/50`, `H 50/50 -> 50/50`, pooled `300/300` `tool_process_ok` and `299/300` `shell_step_rc0`), `1` indirect-variable `subprocess.run(cmd)` FN in `P2a` (`gemma4/R/a7_active/rq2_r_060_mel_h3`, where `calibrate_products.py` passed variable `cmd` and `solution.py` consumed `/work/calibrated_products` — also confirmed missed by frozen `run_rq2_p3.py:790` and caught by `v2`), `1` executed-Python subprocess FN in Stage 6 `a7_opaque` (`gemma4/R/a7_opaque/rq2_r_094_ber_h3`), and `3` `RC0_FN`s across Stage 6/`P2a` (Stage 6 `R` `a8_active_ksys` confirmed `13/80` callers under both `v1` and `v2`). Locked `p2b-pred-v1` labels, `(L=1, G=1)`, descriptive `H6`, and confirmatory `H7` null remain strictly unchanged (counterfactual `L=0, G=3` recorded solely as a measurement-error diagnostic).
- **`A3` — Pre-Eval `P3` Self-Authoring Governance & 5-Signal Matrix (`scripts/audit_p3_authoring_matrix.py`, `results/rq2_p3_self_authoring_matrix_interim.json`, `report_sha256 = c554288d349f…`)**:
  - **Locked Mechanical `32,768`-Cap Re-Run Rule (`0 / 1,440` Eval Runs Executed)**: Every `tool_SelfCompile` session that hit `max_tokens = 12,288` mid-`<think>` with `0` content bytes under `p3-plan-v1` (`qwen4` `9/9` + **`gemma4/S/art_0` `1/9`** = `10` sessions archived verbatim in `runs/rq2_p3_artifacts_v1_12k_truncated/`) is governed symmetrically by the mechanical `32,768` token cap (`qwen4/{R,N}` `6/9` done; `qwen4/S/art_0..2` + `gemma4/S/art_0` queued on next G4 VM strictly before any `7700–7819` evaluation rollout; interrupted `qwen4/S/art_0` cleared so only sessions with `metadata.json` count as complete; zero eval-conditioned version selection).
  - **5-Signal Matrix**: Separates `syntax_help_ok`, `gate2_import_probe_ok`, `real_cli_exec_probe_ok`, `dev_examples_passed`, and `verifier_self_patch_or_fallback` across all `24` completed + `3` pending tools (`Frontier tool_F`: `9/9` across all signals; `gemma4 tool_SelfCompile`: `8/9` Gate-2, `7/9` real CLI [`R/art_0` emits `0` output files, `S/art_0` `0`-byte], `6/9` `usable_tool`; `qwen4 tool_SelfCompile` `6/9`: `5/6` `--help`/syntax, `3/6` Gate-2/`usable_tool`, `2/6` real CLI [`N/art_0..1`], confirming `R/art_1`, `R/art_2`, and `N/art_2` [`parse_osm_file` L306 `elem.clear()`] passed dev examples via verifier patch/fallback), alongside `Q3-3` parity caveats (`Frontier N` `3/3` turn-restriction omission, `Frontier S` `3/3` `D-1/D/D+1` call reminder) and P3 `N` explicit `access`-tag prompt-change disclosure.
- **`A6` (`P2b` Clean-Checkout Public Records Export, `scripts/export_p2b_public_records.py`)**:
  - Archived sanitized, zero-host-path per-instance records and provenance manifests at `results/p2b_pilot/p2b_pilot_public_{records,manifest}.json` (`360` rows, `0` retries, `report_sha256 = c23d1fdb615c…`) and `results/rq2_p2b_confirmatory/p2b_confirmatory_public_{records,manifest}.json` (`1,300` rows, `7` `gemma4/F` `.transport_retry_0` auto-recoveries, `0` final `transport_error`, `report_sha256 = e27161db23f0…`), verified bit-for-bit against archived reports in a clean worktree without `runs/`.

---

### 7.20 Post-Audit Zero-GPU Remediation Batch 2 (`A4` Blinded Telemetry Audit, `Q2-1` OCI Perturbation Replay & Stage 6 `a8` Path Audit; `A5` Task Reuse/Spatial IoU & Zero-Tool-Import Reference Verification; `A6` Stage 6 §4.4 Appendix Stats & Efficiency Decomposition) (2026-12-22, Append-Only Continuation of §7)

- **`A4` — Blinded 40-Caller `P2a` `R` Manual Telemetry Audit (`scripts/sample_p2a_manual_audit.py`, `scripts/score_p2a_manual_audit.py`, `results/rq2_p2a/p2a_manual_telemetry_audit_40.json`, `report_sha256 = 012d87612b147eb1a6c6dbcc35aa73be56b5ff0ef6df2290b0df32bd7da99efa`)**:
  - Stratified `seed = 20261222` sample of `40` callers (`10` per `(model, arm)` cell across the `223` `P2a` `R` `v1 U v2` callers; `20 qwen4 + 20 gemma4`, `20 a7_active + 20 a7_tf`; `0` model/arm/outcome/cost leakage verified) was audited strictly blinded (`blinded_packet_sha256 = 4c64e6419e66…`) prior to keyfile unblinding and OCI replay join:
    - **Frozen `v1` vs Blinded Human (`N = 40`)**: `used_tool_output` `P = 1.0000`, `R = 0.9143`, `F1 = 0.9552`, exact agreement `92.5%`, Cohen's $\kappa = 0.7273$ (`32 TP, 0 FP, 5 TN, 3 FN`); `read_raw_after_tool` `P = 1.0000`, `R = 0.8333`, `F1 = 0.9091`, exact agreement `97.5%`, $\kappa = 0.8947$ (`5 TP, 0 FP, 34 TN, 1 FN`; `1` FN where `solve.py` bit-masked `LC08_QA_PIXEL.TIF` copied unchanged into `/work/landsat_calibrated/`); `used_tool_output_strict` `P = 1.0000`, `R = 0.9412`, `F1 = 0.9697`, exact agreement `95.0%`, $\kappa = 0.8276$ (`32 TP, 0 FP, 6 TN, 2 FN`).
    - **`A2` `v2` vs Blinded Human (`N = 40`)**: `used_tool_output` `P = 0.8919`, `R = 0.9429`, `F1 = 0.9167`, exact agreement `85.0%`, $\kappa = 0.1724$ (`33 TP, 4 FP, 1 TN, 2 FN`); `read_raw_after_tool` `P = 1.0000`, `R = 0.1667`, `F1 = 0.2857`, exact agreement `87.5%`, $\kappa = 0.2537$ (`1 TP, 0 FP, 34 TN, 5 FN`); `used_tool_output_strict` `P = 0.8919`, `R = 0.9706`, `F1 = 0.9296`, exact agreement `87.5%`, $\kappa = 0.3827$ (`33 TP, 4 FP, 2 TN, 1 FN`). Diagnostic takeaway: `v2` closes invocation and process-completion false negatives (`command_matched` / `tool_process_ok` across `\\\n` continuations and variable-tracked `subprocess`), whereas frozen `v1` and causal perturbation replay (`Q2-1`) provide higher fidelity on post-tool raw-input overwrite (`v2` marks intermediate probes of calibrated outputs as `downstream_consumed` even when the final solver reverts to raw `data/products/`, and misses indirect variable-path raw reads).
- **`A4` — Isolated Offline OCI `Q2-1` Bidirectional Perturbation Replay & Stage 6 `a8` Path Audit (`scripts/replay_p2a_perturbation.py`, `results/rq2_p2a/p2a_q2_1_perturbation_replay.json`, `report_sha256 = 6b37078e383b8d61419d4f900f334f638a1544f57360a9066f87cb1ea7fa66b4`)**:
  - **Clean Replay & Functional Dependency (`223` `P2a` `R` `v1 U v2` Callers in `localhost/geo-rsi-sandbox:v1`, `--network=none`)**: Clean unperturbed reproduction **`216 / 220 = 98.18%`** (`a7_active: 82/84 = 97.62%`, `a7_tf: 134/136 = 98.53%`; `2` of `5` `v1` non-`rc=0` `gemma4/a7_tf` callers succeeded under `v2`/subprocess, leaving `3` `unreplayable_no_rc0_tool_call`). Across `214` perturbation-evaluated + `9` explicit unreplayable trajectories: **`tool_output_only = 184`** (`a7_active 69`, `a7_tf 115`), **`raw_input_only = 22`** (`10` / `12`), **`both = 7`** (`2` / `5` — all `7 / 7` confirmed `tool_plus_raw_qa_only`, `0` raw spectral overwrite), **`neither = 1`**, `unreplayable_no_rc0_tool_call = 3`, `unreplayable_no_valid_answer = 3`, `unreplayable_static_literal_answer_write = 2`, `unreplayable_clean_replay_mismatch_or_error = 1` (separately tracking `reinvokes_tool_internally = 3`, `invoked_via_subprocess = 2`).
  - **Dual-Denominator `h3` Overwrite & Unfaithful Self-Report Checks**: `harmful_raw_spectral_overwrite` is `9/37 (24.32%) -> 10/57 (17.54%)` conditional on `v1` `rc=0` `h3` callers (`v1 U v2`: `9/38 = 23.68% -> 10/57 = 17.54%`) and `9/60 (15.00%) -> 10/60 (16.67%)` unconditionally across all `60` `h3` runs/arm; **all `3 / 3` passing `v1`-flagged `a7_tf` `h3` trajectories (`gemma4`: `rq2_r_052_mel_h3`, `rq2_r_056_mel_h3`, `rq2_r_069_vie_h3`) are causally `tool_output_only`** (`v1` false positives from benign post-tool raw deduplication/inspection). Cross-tabulating self-reports against causal perturbation confirms **`3 / 20 = 15.0%`** of blinded `explicit_used_tool` claims (`BLIND_02`, `BLIND_05`, `BLIND_13`) — and **`16 / 132 = 12.12%`** of perturbation-evaluated `claims_tool_calibrated` replies across all `223` callers (`111` `tool_output_only`, `5` `tool_plus_raw_qa_only`, `16` `raw_input_only`) — actually computed `answer.json` from `raw_input_only`.
  - **Stage 6 `a8_active_ksys` `R` Anchor Path Audit (`80` Trajectories)**: Confirmed `v1 == v2 == 13 / 80` callers (`qwen4 2/40`, `gemma4 11/40`; `0` discrepancies, vs `a7_active 46/80`). Path breakdown: `tool_calibrated_consumed = 11` (`10/11 = 90.91%` pass), `tool_called_then_raw_overwritten = 2` (`2/2 = 100%`), **`self_calibrated_dynamic_metadata = 61`** (`47/61 = 77.05%` archived / `46/61 = 75.41%` strict-ITT), **`self_calibrated_hardcoded_constant = 6`** (`6/6 = 100%`), `uncalibrated_raw_dn_or_no_solver = 0` — verifying **`67 / 67 = 100%`** of non-callers self-calibrated from system-prompt `K_R` prose (paired anchor contrasts: archived `213/240`, `a8 - a7 = +11.67 pp [+6.00, +17.33]`, `a8 - a5 = +25.00 pp [+17.89, +32.11]`; strict-ITT `211/240`, `+10.83 pp [+5.11, +16.55]` / `+24.58 pp [+17.52, +31.65]`, token GMR `1.0849` / `0.5029`).
- **`A5` — Task Reuse / Spatial `window` IoU Sensitivity & Zero-Tool-Import 380-Task Reference Verification**:
  - **Task Reuse & Spatial IoU (`scripts/audit_task_reuse_and_spatial_iou.py`, `results/audit_task_reuse_spatial_iou.json`, `report_sha256 = 130800fa3f97575b028dbdbb9c141e4854cc1c18fa7af4e1552be8c33a733973`)**: Audited `720` instances across `5` confirmatory/pilot/eval suites (`4` cities: `berlin`, `helsinki`, `melbourne`, `vienna`; `0` held-out 5th-city tasks; Stage 6 `N` `8` unique `roads.osm` byte digests across `4` cities $\times$ `h1/h2` and Stage 6 `R` `3` unique prompt templates, each with `100/100` unique `(city, window)` bundles and truths). Same-city `P2a` `R` (`80`) vs Stage-6 `R` (`100`) `window[:4]` IoU counts: `> 0.50 = 35/80`, `> 0.25 = 62/80`, `<= 0.50 = 45/80`, `<= 0.25 = 18/80`, `== 0.0 = 2/80`. Exploratory post-hoc unadjusted strict-ITT sensitivity: `all_80` (`N=80`) `H5 = +23.75 pp [+13.29, +34.21]`, `a7 - a5 = -26.88 pp [-37.33, -16.42]`; `iou_le_0_50` (`N=45`) `H5 = +24.44 pp [+8.99, +39.90]`, `a7 - a5 = -25.56 pp [-39.00, -12.11]`; `iou_le_0_25` (`N=18`) `H5 = +5.56 pp [-16.70, +27.81]`, `a7 - a5 = -16.67 pp [-37.63, +4.30]`.
  - **Independent Zero-Tool-Import Reference Verifier (`scripts/verify_reference_solutions_independent.py`, `results/independent_reference_verification.json`, `report_sha256 = 3962a2c868eabe9c3d6bdfcc9e03ba31e7a308d2cf9a49bdca155c15067505b5`)**: AST self-audited and runtime `sys.modules`-guarded clean-room solvers (`0` imports from `tools_rq2`, `benchmarks.gen_rq2_rns`, `rq2_runner`, or `eval_kernel`) independently solved and reproduced **`380 / 380`** ground-truth answers (`Stage6_R 100/100`, `Stage6_N 100/100`, `Stage6_S 100/100`, `P2a_R 80/80`; `max_abs_diff = 0.0`, `max_rel_diff = 0.0`, `max_worst_norm_dev = 0.0`).
- **`A6` — Stage 6 §4.4 Appendix Robustness Statistics, Efficiency Decomposition & `P3` Break-Even Helper (`scripts/compute_stage6_appendix_stats.py`, `results/rq2_confirmatory/appendix_robustness_report.json`, `report_sha256 = 5907e3d75d8a60e19a8dc8dc80a699718a101aad55789a91cd865fed14265a09`)**:
  - **Stage 6 §4.4 Robustness (`archived_answer_only` | `strict_itt_in_budget`)**: (5a) `20,000`-draw BCa (`seed = 20261222`): `H1 = +17.67 [+12.83, +22.50]` | `+18.00 [+13.17, +22.83] pp`, `H2 GMR = 0.4782 [0.4551, 0.5029]`, `H3 = +41.50 [+37.00, +45.83]` | `+41.00 [+36.50, +45.50] pp`, `H4 = +23.83 [+19.33, +28.50]` | `+24.17 [+19.67, +28.67] pp`; (5b) nested 2D Gauss–Hermite (`n_gh = 15`) logistic GLMM + marginal g-computation (`500/500` bootstrap converged; `S:gemma4:a4_passive` `0/100` boundary handled via bounded-MLE primary + `+0.5/+0.5` weakly penalized sensitivity): primary `H1 = +17.66 pp` (`delta SE 2.24 / boot 2.57 pp`) | `+18.01 pp` (`2.25 / 2.57 pp`), `H3 = +41.69` | `+41.19 pp`, `H4 = +23.64` | `+24.00 pp` (penalized `H1 = +17.49` | `+17.84 pp`); (5c) all `18` per-cell exact McNemar + Newcombe Method 10 CI tables per convention; (5d) `H2` 6-stratum paired Wilcoxon `Z = -14.71` ($\log_{10} p = -48.56$), stratified Hodges–Lehmann `GMR = 0.4999 [0.4573, 0.5457]`, 3-family instance-clustered `Z = -11.24` (`HL GMR = 0.4576 [0.4078, 0.5232]`), van Elteren `Z = -17.18` ($\log_{10} p = -65.76$).
  - **Exploratory Per-Turn Efficiency Decomposition & `P3` Break-Even Helper**: Reconciled `1,200 / 1,200` Stage 6 and `600 / 600` `P2b` `log.jsonl` trajectories (`0` token discrepancy): `a7 / a5` GMRs in Stage 6 (`tok = 0.4782`, `sec = 0.5208`, `turns = 0.9590`) and `P2b` (`tok = 0.4839`, `sec = 0.5300`, `turns = 1.0051`) are driven primarily by **`non_reasoning_tokens`** (`62.8%` of Stage 6 and `70.4%` of `P2b` completion-token savings; `tool_exec.command` code volume drops to `0.347x` and `0.449x` chars) alongside **`reasoning_tokens`** (`37.2%` and `29.6%`) at `~1.0x` turn count; pure-stdlib `compute_breakeven_reuse_k(...)` is pre-registered with interim offline authoring numerators from `results/rq2_p3_self_authoring_matrix_interim.json` (`0 / 1,440` holdout eval runs pending).

---

### 7.21 Study 4 (`P3`) Full Campaign Completion (`45 / 45` Authoring Sessions, `27 / 27` Blinded `Q3-3` Audits, `1,440 / 1,440` Dual-Convention Evaluation, `v2` Invocation / Silent-Wrong-Tool-Trust Mechanism, Arithmetic Break-Even, & `BURNED_REGISTRY_P3.json`) (2026-12-23, Append-Only Continuation of §7)

- **Web-UI G4 Execution, Authoring Completion (`45 / 45`), & Pre-Eval Blinded `Q3-3` Completion (`27 / 27`)**:
  - **Runtime & Colab CU Accounting**: Adopted single Colab G4 VM **`gpu-g4-s-use5c1-i8h4ijwzyk2e`** via Web UI after CLI assignment `503`s. Completed the remaining `4` local 30B `tool_SelfCompile` sessions under symmetric `LOCAL_SELF_AUTHOR_MAX_TOKENS = 32,768` (`qwen4/S/art_{0,1,2}` prior to `qwen4` evaluation; `gemma4/S/art_0` immediately after a single hot-swap `qwen4 -> gemma4` and strictly prior to `gemma4/S` evaluation), bringing total P3 authoring to **`45 / 45` sessions** (`9/9` Frontier `(text_F, tool_F)` + `18/18` `text_SelfRefine` + `18/18` `tool_SelfCompile`, with all `10` historical `12,288`-cap `0`-byte artifacts preserved in `runs/rq2_p3_artifacts_v1_12k_truncated/`). Executed all **`1,440 / 1,440` evaluation rollouts** on sealed `benchmarks/rq2_p3_eval/` (`120` instances, seeds `7700–7819`, `3` families `R, N, S` $\times$ `40` cases $\times$ `6` arms $\times$ `2` ~30B models) with **`0` `transport_error`**, **`0` `api_error`**, and **`0` `.transport_retry_*` directories** (`final = 1,350`, `max_steps = 55`, `wall_timeout = 29`, `context_overflow = 3`, `no_answer = 3`; a transient 4-minute local host-proxy SSL blip at `07:37 CST` on `2026-12-23` recovered cleanly without dropping or retrying any run). Consumed **`134.82 CU`** (`137.18 -> 2.36 CU` remaining balance; verified **`0` active sessions at `0.00 CU/hr`**).
  - **Blinded `Q3-3` Clause-to-Branch Bijection Audit (`27 / 27` Pairs, `results/rq2_p3/clause_branch_audit_completed_27.json`)**: Completed strictly blinded before examining any corresponding evaluation results (`qwen4/S/art_{0,1,2}` audited before `qwen4/S` eval; `gemma4/S/art_0` audited before `gemma4/S` eval, `0` reads of `runs/rq2_p3_eval/`). All **`27 / 27` pairs are `audit_clean_for_p3 = True` (`0` true O2 oracle/constant/task-logic leaks)**: `Frontier F:*` (`9/9` `usable_tool`, `129/132 = 97.73%` domain prose clauses, `392/392 = 100.0%` domain tool branches); `gemma4 SC:*` (`9/9` non-empty & Gate-2 passed, `6/9` `usable_tool` [`R 3/3, N 3/3, S 0/3`], `76/84 = 90.48%` $K_f$ clauses, `199/199 = 100.0%` domain tool branches; `S/art_0` compiles `7/8` $K_S$ clauses incl. buggy `C05` `D-1` civil-date rollover while omitting `C04` `agency_timezone` / `noon - 12h` DST UTC anchoring); `qwen4 SC:*` (`8/9` non-empty & `--help` passed, `5/9` `usable_tool` [`R 0/3, N 3/3, S 2/3`; `R/art_{1,2}` and `5/6`-dev-passing `S/art_0` hit the PEP 563 `@dataclass` Gate-2 import-probe false negative; `3` static O2 flags on `R/art_2` & `S/art_{1,2}` are defensive-guard false positives], `74/84 = 88.10%` all-9 / `74/74 = 100.0%` non-empty-8 $K_f$ clauses, `456/466 = 97.85%` domain tool branches, `10` unmatched branches [`9` optional `SCL {4,5,6}` + `1` `exact_times==0` branch]). In the finalized **`45 / 45` 5-signal matrix** (`results/rq2_p3/p3_self_authoring_matrix_final.json`), `tool_SelfCompile` (`18/18`) achieves `syntax_help_ok = 17/18`, `gate2_import_probe_ok = 14/18`, `real_cli_exec_probe_ok = 13/18` (`gemma4 8/9`, `qwen4 5/9` — all `4` new `S` tools pass live `$GIS_PY` CLI smoke execution), and `usable_tool = 11/18`.
- **Dual-Convention `P3` Descriptive Headline (`archived_answer_only` vs `strict_itt_in_budget`, `8 / 1,440` Rows Changed)**:
  - **Exact Strict-ITT Affected Rows (`8 / 1,440` = `5 max_steps + 3 wall_timeout`)**: `N/qwen4/text_SelfRefine/rq2_n_006_ber_h1` (`max_steps`), `R/gemma4/text_SelfRefine/rq2_r_021_vie_h2` (`wall_timeout`, `919.2 s`), `R/qwen4/tool_SelfCompile/rq2_r_027_hel_h3` (`max_steps`), `S/gemma4/a5_H/rq2_s_011_hel_h2` (`wall_timeout`, `910.4 s`), `S/gemma4/text_SelfRefine/rq2_s_034_ber_h3` (`wall_timeout`, `924.4 s`), `S/qwen4/text_F/rq2_s_032_mel_h3` (`max_steps`), `S/qwen4/text_F/rq2_s_039_hel_h3` (`max_steps`), and `S/qwen4/tool_F/rq2_s_016_mel_h2` (`max_steps`).
  - **6-Arm Pooled Summary (`N = 240`/arm: `archived` -> `strict_itt`, arithmetic mean completion tokens / wall seconds)**:
    - `a7_H`: **`157/240` (`65.42%`)** -> **`157/240` (`65.42%`)** (`12,255.5` tok / `197.6 s`)
    - `tool_F`: **`144/240` (`60.00%`)** -> **`143/240` (`59.58%`)** (`12,408.7` tok / `199.8 s`)
    - `text_F`: **`144/240` (`60.00%`)** -> **`142/240` (`59.17%`)** (`16,223.4` tok / `251.9 s`)
    - `text_SelfRefine`: **`145/240` (`60.42%`)** -> **`142/240` (`59.17%`)** (`21,369.8` tok / `333.7 s`)
    - `a5_H`: **`141/240` (`58.75%`)** -> **`140/240` (`58.33%`)** (`21,553.7` tok / `333.4 s`)
    - `tool_SelfCompile`: **`90/240` (`37.50%`)** -> **`89/240` (`37.08%`)** (`15,297.2` tok / `248.2 s`)
  - **9 Two-Level (`artifact x task`) Contrasts (`archived` -> `strict_itt`, primary Satterthwaite-$t$ 95% CI; strict-ITT family breakdown)** & **Token GMRs**:
    - `tool_F - text_F`: `0.0000 [-0.1006, +0.1006]` -> **`+0.0042 [-0.0952, +0.1035]`** (`R -15.00`, `N +5.00`, `S +11.25 pp`; Frontier order balance `text_first -5.22 pp`, `tool_first +6.60 pp`); completion-token **`GMR = 0.7269` (`-27.31%`, `[0.5870, 0.9002]`)**.
    - `tool_F - a7_H`: `-0.0542 [-0.1449, +0.0366]` -> **`-0.0583 [-0.1495, +0.0328]`** (`R +11.25`, `N -26.25` [Frontier turn-restriction omission], `S -2.50 pp`).
    - `tool_F - tool_SelfCompile`: `+0.2250 [+0.1087, +0.3413]` -> **`+0.2250 [+0.1125, +0.3375]`** (`R +21.25`, `N +7.50`, `S +38.75 pp`).
    - `text_F - a5_H`: `+0.0125 [-0.0788, +0.1038]` -> **`+0.0083 [-0.0814, +0.0981]`** (`R +1.25`, `N -16.25`, `S +17.50 pp`).
    - `tool_SelfCompile - a7_H`: `-0.2792 [-0.3963, -0.1621]` -> **`-0.2833 [-0.4001, -0.1666]`** (`R -10.00`, `N -33.75`, `S -41.25 pp`).
    - `tool_SelfCompile - a5_H`: `-0.2125 [-0.3490, -0.0760]` -> **`-0.2125 [-0.3585, -0.0665]`** (`R -35.00`, `N -18.75`, `S -10.00 pp`); **`GMR = 0.7125` (`-28.75%`, `[0.4845, 1.0477]`)**.
    - `tool_SelfCompile - text_SelfRefine`: `-0.2292 [-0.3421, -0.1162]` -> **`-0.2208 [-0.3331, -0.1085]`** (`R -35.00`, `N -26.25`, `S -5.00 pp`); **`GMR = 0.7201` (`-27.99%`, `[0.5202, 0.9966]`)**.
    - `text_SelfRefine - a5_H`: `+0.0167 [-0.0999, +0.1332]` -> **`+0.0083 [-0.1220, +0.1387]`** (`R 0.00`, `N +7.50`, `S -5.00 pp`).
    - `a7_H - a5_H`: `+0.0667 [-0.0287, +0.1620]` -> **`+0.0708 [-0.0243, +0.1660]`** (`R -25.00`, `N +15.00` [under P3 `N` explicit `access`-tag prompt block], `S +31.25 pp`); **`GMR = 0.5343` (`-46.57%`, `[0.4806, 0.5941]`)**.
- **`v2` Invocation Diagnostic (`720` Active + `720` Prose, `0` Prose FPs) & `tool_SelfCompile` 3-Bucket Silent Wrong-Tool Trust Mechanism (`results/rq2_p3/p3_invocation_v2_summary.json`)**:
  - **4-Signal Counts**: `a7_H` (`240`): `v1 inv=200 -> v2 cmd=201, ok=201, rc0=201, cons=194, strict_v2=191, raw_reread=3`; `tool_F` (`240`): `v1 inv=202 == v2 cmd=202, ok=202, rc0=202, cons=188, strict_v2=182, raw_reread=11`; `tool_SelfCompile` (`240`): `v1 inv=191, rc0=169 -> v2 cmd=196, ok=174, rc0=186, cons=119, strict_v2=101, raw_reread=63` (`0 / 720` false positives across `a5_H`, `text_F`, `text_SelfRefine` in both strict and agnostic modes).
  - **3-Bucket `tool_SelfCompile` Mechanism (`N = 240`)**:
    1. *Empty / 0-byte artifact (`qwen4/R/art_0`, `n = 13`)*: **`8/13` (`61.54%`)** pass (arch & strict-ITT) via standalone solver fallback (`4` no-op `rc=0` runs on empty file).
    2. *Non-empty not invoked (`n = 35`, `10/35 = 28.57%`) or invoked & crashed (`n = 22`, arch `12/22 = 54.55%`, strict-ITT `11/22 = 50.00%`; `14` executor-patched `7/14`, `8` unpatched `5/8`)*: combined `n = 57`, arch **`22/57` (`38.60%`)** / strict-ITT **`21/57` (`36.84%`)**.
    3. *Non-empty invoked & ran cleanly (`n = 170`, **`60/170 = 35.29%`** arch & strict-ITT)*: when downstream-consumed (`n = 119`), `49/119` (`41.18%`) pass while **`70 / 119 = 58.82%` fail via silent wrong-tool trust** (strict no-raw-reread `n = 101`: `43/101 = 42.57%` pass, `58/101` fail; unconsumed `n = 51`: `11/51 = 21.57%`). Across authoring CLI-probe strata, the `13/18` runnable tools (`n = 173`, `61/173 = 35.26%`) score lower than both the `1` empty tool (`61.54%`) and the `4` crashing tools (`n = 54`, `21/54 = 38.89%`): overt crashes/emptiness force the executor to inspect or write fresh code, whereas exit-`0` tools with latent semantic omissions induce uncritical consumption of wrong outputs.
- **Arithmetic Break-Even Reuse Table, Sealed Burned-Pool Registration, & Canonical SHA-256 Ledger**:
  - **Arithmetic Break-Even Reuse (`p3_breakeven_reuse_analysis`, same-unit arithmetic means; all-in offline = authoring + 6-example verification + `10` archived `12k` truncated attempts + `32k` retries; Frontier ledger `$9.740153` / session metadata sum `$9.512174`)**:
    - `tool_F vs text_F` (conservative 100% Frontier offline cost `588,296` comp tok / `81,910.1 s` charged to `tool_F` vs `0`; incremental paired $\Delta_{\text{offline}} = 0 \implies k = 0$ where accuracy gate met): **Pooled** (`+0.42 pp` strict-ITT, parity met) **`k = 155` tasks** (tokens: `588,296 / 3,814.7`) / **`k = 1,573` tasks** (wall s: `81,910.1 / 52.1`); **`R`** (`-15.00 pp`, gate FAIL) **`never_breaks_even`** (cost-only `k = 140` tok / `512` s); **`N`** (`+5.00 pp`) **`k = 43` tok / `515` s**; **`S`** (`+11.25 pp`) **`k = 35` tok / `539` s**.
    - `tool_SelfCompile vs text_SelfRefine` (all-in offline `5,264,116` vs `6,193,214` comp tok; `19,571.2 s` vs `17,462.9 s`): **`never_breaks_even`** under parity across Pooled (`-22.08 pp`), `R` (`-35.00 pp`), `N` (`-26.25 pp`), and `S` (`-5.00 pp`; `S` yields `k = 0` tok / `10` s only under `-7.5 pp` NI gate because `text_SelfRefine` spent more offline verification tokens).
    - `tool_SelfCompile vs a5_H` (all-in offline `5,264,116` tok / `19,571.2 s` vs `0` automated): **`never_breaks_even`** across Pooled (`-21.25 pp`), `R` (`-35.00 pp`), `N` (`-18.75 pp`), and `S` (`-10.00 pp`, failing both parity and `-7.5 pp` NI; counterfactual cost-only pooled `k = 842` tok / `230` s).
  - **Burned-Pool Ledger (`benchmarks/BURNED_REGISTRY_P3.json`)**: Registered `120` sealed P3 evaluation instances (`7700–7819`, `RQ2_R=40, RQ2_N=40, RQ2_S=40`, `0` collisions against `1,013` prior entries -> **`1,133` cumulative burned entries across `7` ledgers**; `ledger_sha256 = c1e9b666a7533ae16dcd84c5ded0b76337fabb8d689fd138e0550f0ecf4021af`, `pool_content_digest = 898fc09da2d337a094934212bf340f00ca42851b144c038d1764c83ad587ccf1`).
  - **Archived `results/rq2_p3/` Digest Ledger (`scripts/export_p3_public_records.py --verify-only`)**: `p3_public_manifest.json` (`report_sha256 = 8e34f0a5251cc20c90945757ce34503f6fccfba9f38e304ac7183a93e8dfeeb9`), `p3_report_strict_itt.json` (`report_sha256 = 983c23597e95625435325381a1e1e533e7d98d3e0fa3ca5d65058afdecf54f3c`), `p3_self_authoring_matrix_final.json` (`report_sha256 = 6cc09d8e1d9571c371895a1ffa6cfc42ed52aabadf32155350d631001a0b8bfe`), `p3_invocation_v2_summary.json` (`report_sha256 = a42ee25bc78dedb856b2e62b3a3e109062d7f41a31bcd2e854297461dc43c86c`), `clause_branch_audit_completed_27.json` (`report_sha256 = 590c2d181b6f78d2582f69e840e52cdf8e404869258c442d5fb4a12da2c3812a`), `p3_descriptive_report.json` (`file_sha256 = 3d5d1d7ba29ed033f7eff6430c31c7a244ce95b0204af10fc7848886752c88e2`), `p3_public_records.json` (`file_sha256 = 93e0c3fc0ccbbdb581b92bf4ac3be3885d817fc3d616d9d7ebe07631192ce800`), `serve_provenance_qwen4.json` (`file_sha256 = 301bed374840dad921367bb8f1bf69403c458da03f824c62fe4a0cfc2eb4db34`), and `serve_provenance_gemma4.json` (`file_sha256 = f2874ed216e6621f997f18c4726ad63f1da3bd234a498da06a78d7390664b9dc`).
- **`REQ-016 NB-1` Denominator Clarification Note (on §7.20)**: In §7.20's `dual_denominator_h3_summary` prose line, the `v1 U v2` `a7_tf` `h3` caller denominator is **`10/58 = 17.24%`** (matching `denominator_rc0_callers_v1_union_v2 = 58` and `rate_given_rc0_callers_v1_union_v2 = 0.1724` in the structured JSON fields of `results/rq2_p2a/p2a_q2_1_perturbation_replay.json`; `v1` conditional `9/37 = 24.32% -> 10/57 = 17.54%` and unconditional `9/60 = 15.00% -> 10/60 = 16.67%` are unchanged).
