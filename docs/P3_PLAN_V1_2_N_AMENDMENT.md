# Study 4 (`P3`) Amendment `v1.2`: Clean Family-N (`N-v2`) Replacement Plan (`p3-plan-v1.2`)

- **Tag**: `p3-plan-v1.2` (annotated tag pushed remotely to `origin/work/p3-p2b-prep` strictly BEFORE generating `N-v2` sealed evaluation instances `7400..7439` or running any `N-v2` authoring/evaluation).
- **Date**: 2026-12-23
- **Parent Plan**: [docs/P3_PLAN_V1.md](P3_PLAN_V1.md) (`p3-plan-v1` / `p3-plan-v1.1`, preserved 100% intact; `results/rq2_p3/*` archive remains untouched).

---

## 1. Rationale (Fixing Defect `M1` from Commit `54d1c99` Review)

In `p3-plan-v1` / `v1.1`, `benchmarks/gen_p3_eval.py` appended `P3_N_ACCESS_CONVENTION_BLOCK` (`Legal Motor-Vehicle Routing Convention (authoritative for this dataset)`) to all Family-N prompts (`6` author-dev + `40` eval) enumerating `highway`, `access`, and `oneway` rules, **omitting OSM turn restrictions (`type=restriction`)**. Independent verification (`results/independent_reference_verification_p2b_p3.json`) mechanically proved that all `28 / 28` `N-h2` ground-truth answers (`24` eval + `4` author-dev) pass with `max_abs_diff = 0.0` **with** turn restrictions and pass **`0 / 28`** **without** turn restrictions (`N-h1` control: `18/18` vs `18/18`). Consequently, even the reference tool arm `a7_H` dropped from `115/120 (95.83%)` in Stage 6 `N-h2` to `21/48 (43.75%)` in P3 `v1.1` (`qwen4 3/24 = 12.50%`), explicitly citing the prompt's stated convention to disable turn restrictions, while `tool_F`, `text_F`, and `tool_SelfCompile` scored `0/48` on `N-h2`.

Rather than splicing only `24` `N-h2` tasks onto old `N-h1` artifacts, this amendment cleanly regenerates the **entire Family `N` (`6` author-dev + `40` sealed eval, `16 h1 + 24 h2`)** with corrected convention parity, fresh unburned seeds, fresh `N-v2` authoring across all authoring arms (`F`, `text_SelfRefine`, `tool_SelfCompile`), and full `480`-run 6-arm evaluation (`40 × 6 × 2`).

---

## 2. Corrected Declarative Convention (`P3_N_V2_CONVENTION_BLOCK`)

Appended identically to all `6` `N-v2` author-dev prompts (`8378..8383`) and all `40` `N-v2` sealed eval prompts (`7400..7439`) via `benchmarks/gen_p3_n_v2.py`:

```text
Legal Motor-Vehicle Routing Convention (authoritative for this dataset):
- Keep only drivable OSM `highway` classes: `motorway`, `trunk`, `primary`, `secondary`, `tertiary`, `unclassified`, `residential`, `living_street`, `service`, and their `_link` variants; exclude non-drivable classes (`footway`, `path`, `cycleway`, `steps`, `pedestrian`, `track`, `bridleway`, `corridor`, `platform`, `construction`, `proposed`, `busway`, `elevator`, `raceway`).
- Exclude ways where `access`, `motor_vehicle`, or `motorcar` is in `{no, private, military, customers}` (i.e., require `access not in {no, private, military, customers}` and likewise for `motor_vehicle`/`motorcar`).
- Directionality: `oneway` in `{yes, true, 1}` allows travel only along the digitised vertex order; `oneway` in `{-1, reverse}` allows travel only against it; `oneway=no` allows both directions; `junction` in `{roundabout, circular}` implies forward-only one-way travel unless `oneway=no`.
- Turn restrictions: Enforce OSM motor-vehicle turn-restriction relations (`type=restriction`, `restriction` / `restriction:motorcar` / `restriction:motor_vehicle` values `no_*` and `only_*`, unless exempted for motorcars via `except`) whenever present in `roads.osm`.
```

The 4th bullet is strictly declarative (aligned with `roads.osm` XML semantics and `gen_rq2_rns.py` ground truth) and leaks no solver implementation algorithms (`K_N` / `osm_graph.py`).

---

## 3. Unburned Seed Allocation & Zero Frozen-File Edits

- **Zero edits** to any frozen file (`benchmarks/registry.py`, `benchmarks/gen_rq2_rns.py`, `benchmarks/gen_p3_eval.py`, `tools_rq2/*`, `run_p3_authoring.py`, `run_rq2_p3.py`, `analyze_rq2_p3.py`, `docs/P3_PLAN_V1.md`, `results/rq2_p3/*`).
- **`N-v2` Author-Dev (`6` tasks: `2 h1 + 4 h2`)**: seeds **`8378..8383`** in frozen band `p2_pilot` (`[8200, 8399]`) → `benchmarks/rq2_p3_n_v2_author_dev/` → git-tracked `benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json` (`6` entries; `1,139` cumulative across `8` ledgers).
- **`N-v2` Sealed Eval (`40` tasks: `16 h1 + 24 h2`, exact `10/10/10/10` per city)**: seeds **`7400..7439`** in frozen band `p2b_conf` (`[7400, 7599]`, unburned below `P2b` conf `7450..7599`) → `benchmarks/rq2_p3_n_v2_eval/` (fail-closed behind `refs/tags/p3-plan-v1.2` + `--allow-p3-n-v2-post-plan` + `assert_zero_overlap` across all `8` ledgers) → post-eval `benchmarks/BURNED_REGISTRY_P3_NV2.json` (`40` entries; `1,179` cumulative across `9` ledgers).
- **Manifest Isolation**: Pre-initialize `runs/rq2_p3_n_v2_artifacts/artifacts_manifest.json` (`schema_version = 2`, empty `frontier`/`tool_SelfCompile`/`text_SelfRefine`) via `benchmarks/gen_p3_n_v2.py --init-artifacts-manifest runs/rq2_p3_n_v2_artifacts` before running frozen `run_p3_authoring.py --families N`, preventing auto-seeding of `v1.1` Frontier USD/pairs.

---

## 4. Authoring, Pre-Eval Audit, Evaluation & Reporting Protocol

1. **Frontier Authoring (`F:N-v2`, Host, `0 CU`, `~$3.0–$3.5` Flex USD)**:
   - `run_p3_authoring.py --mode frontier --families N --author-dev-dir benchmarks/rq2_p3_n_v2_author_dev --artifacts-root runs/rq2_p3_n_v2_artifacts --max-usd 10.0` (`3` paired sessions `art_0..2`, counterbalanced `tool_first / text_first / tool_first`), followed by blinded LLM-agent `Q3-3` clause-to-branch audit (`3` pairs, `is_human_annotation = false`) strictly before evaluation.
2. **30B Self-Authoring & Evaluation (Single-Hot-Swap Colab G4, `~53–63 CU` out of `102.36 CU`)**:
   - **Stage A (`qwen4`)**: `run_p3_authoring.py --mode self-both --profile qwen4 --families N` (`3` `text_SelfRefine` + `3` `tool_SelfCompile`, symmetric `32,768`-token cap) → blinded LLM-agent `Q3-3` audit (`3` pairs) strictly prior to eval → `run_rq2_p3.py --profile qwen4 --families N --instances-dir benchmarks/rq2_p3_n_v2_eval --artifacts-manifest runs/rq2_p3_n_v2_artifacts/artifacts_manifest.json --out-root runs/rq2_p3_n_v2_eval --workers 12` (`240` runs).
   - **Stage B (`gemma4`, single hot-swap)**: Identical `self-both` (`3 + 3`, `32,768` cap) → blinded LLM-agent `Q3-3` audit (`3` pairs) prior to eval → `run_rq2_p3.py --profile gemma4 --families N` (`240` runs) → immediate G4 shutdown.
3. **Pre-Registered Dual Reporting (`results/rq2_p3_n_v2/`, keeping `results/rq2_p3/` untouched)**:
   - **Primary endpoint convention**: `strict_itt_in_budget` (companion `archived_answer_only`).
   - **Report 1 — `N-v2` Standalone (`480` runs, `16 h1 + 24 h2`)**: 6-arm pass rates, `N-h1` vs `N-h2` stratification, all 9 pairwise two-level Satterthwaite-$t$ contrasts & token GMRs, 5-bucket paired `a5_H` `tool_SelfCompile` table, and clean-room zero-tool-import ground-truth verification (`46/46` tasks).
   - **Report 2 — `P3-v1.2` Clean 120-Task Composite (`40 R [v1.1] + 40 N-v2 + 40 S [v1.1] = 1,440` runs)**: Full 6-arm pass rates, 9 two-level Satterthwaite-$t$ contrasts, completion/prompt token GMRs, M2 5-bucket paired same-task `a5_H` `tool_SelfCompile` control table, and `B = 10,000` stratified bootstrap break-even $k$ CI.
4. **Provenance Terminology (`M4` Standard)**:
   - `_H` arms (`a5_H`, `a7_H`, `tools_rq2/*`) are labeled **benchmark reference rules / reference tools** (author-directed, LLM-drafted & author-reviewed).
   - `Q3-3` audits are explicitly labeled **blinded LLM-agent audits** (`is_human_annotation = false`).
   - Non-significant `tool_F - text_F` differences are reported as **no accuracy difference detected** with 95% CI (never `"matched"` or `"equivalent"` without a pre-registered equivalence margin).

---

## 5. Pre-Tag Integrity SHA-256 Ledger (`p3-plan-v1.2`)

| File | Role | SHA-256 |
| --- | --- | --- |
| `benchmarks/gen_p3_n_v2.py` | N-v2 standalone generator | `e56ff7bd2afe3bcbbaf8b84b60d2c59db6ef32db3f0a25ab063176c1f8e579f4` |
| `benchmarks/gen_rq2_rns.py` | Frozen R/N/S builder | `42a9834b02727c5fd4b79451e48fffb9708a37ad156ea6a0a5bd141e7e4c43db` |
| `benchmarks/registry.py` | Frozen seed-band & collision guard | `9258e176172dda00e84bb5a6fdc093571ee8bf111edee4af5a435202e90325b6` |
| `benchmarks/score.py` | Frozen deterministic scorer | `ef1d95591613b967497c2b2e4241bbdba5ff2ed2d29e15970be60a8c7bb642da` |
| `tools_rq2/capsules.py` | Frozen reference rules | `4c4e8e036c7a551011f336e1c41f363694cb79866d870d51d0a875f1176c85bb` |
| `tools_rq2/osm_graph.py` | Frozen reference OSM routing tool | `b06f6602f8589b7b8a9b1e8d577dd87dccb33d07fdd97e2ab7a63a9ab4ae86ec` |
| `run_p3_authoring.py` | Frozen P3 authoring harness | `e5a4d8fc6569040e02fa02583c2fccaedaa8a867e5123f437f1d5252dd102bd2` |
| `run_rq2_p3.py` | Frozen P3 evaluation harness | `07a7ca45882e2e5f857fb975f2d09e48a667161c2dbac64042d6e018b3b53937` |
| `analyze_rq2_p3.py` | Frozen P3 two-level analyzer | `fe254a4814deaa88cd36cc160c7d5c944f8dd31c3fedc60d4a00f35f0b009603` |
| `benchmarks/BURNED_REGISTRY_P3.json` | Burned P3 v1.1 eval ledger (120) | `c1e9b666a7533ae16dcd84c5ded0b76337fabb8d689fd138e0550f0ecf4021af` |
| `benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json` | Burned P3 N-v2 author-dev ledger (6) | `92d26774a4b2fe9ba9bb951bf92acbdf4877b6fe44c2bf765ea8f338ec02fd7c` |
