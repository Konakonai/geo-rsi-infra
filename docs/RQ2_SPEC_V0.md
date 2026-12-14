# RQ2 Specification v0 (`rq2-spec-v0` — Pre-E3 Freeze)

- **Freeze Date**: 2026-12-11 (committed before E3 starts on 2026-12-14 to prevent any design leakage from E3 evolved artifacts into RQ2 tools or capsules)
- **Scope**: Frozen Knowledge Capsules (`K_R`, `K_N`, `K_S`, backup `K_N4`), uniform neutral tool pointer template, active non-oracle tool CLI & I/O contracts (`tools_rq2/`), explicit "DO NOT DO" boundaries, bidirectional `Tool ↔ K` traceability tables, and O1–O6 non-oracle audit criteria.
- **Seed Bands (Zero-Overlap Enforced via `benchmarks/BURNED_REGISTRY.json`)**:
  - Main ecological benchmark pool: `1000–1999` (calibration pilot `1000–1099`)
  - RQ2 pilot / gates (G1–G5): `8000–8099` (16 instances/family; one knob-only retry allowed in `8050–8099`)
  - RQ2 confirmatory (generated strictly AFTER `prereg-v1` on 01-20): `7000–7299` (`R`: `7000–7099`, `N`: `7100–7199`, `S`: `7200–7299`)
  - E3 Plan A vs B fork pilot: `9000–9099` (zero overlap with R/N/S/N4 families)

---

## 1. Frozen Arm Factorization & Information Alignment Protocol

| Arm | Passive Inspector (`inspect_geo.py`) | Verbatim `K_f` in System Prompt | Verbatim `K_f` in Inspector stdout | Active Tool (`tools_rq2/`) | Role | Instances / Family / Model |
|---|:-:|:-:|:-:|:-:|---|---:|
| `a4_passive` | ✓ | | | | Core: no-`K` control | 100 |
| `a5_passive_ksys` | ✓ | ✓ | | | Core: prose `K`, system channel | 100 |
| `a6_passive_kstdout` | ✓ | | ✓ | | Core: prose `K`, tool stdout channel | 100 |
| `a7_active` | ✓ | | | ✓ | Core: executable `K` | 100 |
| `a1_bare` | | | | | Anchor: bare baseline | 40 |
| `a2_ksys_only` | | ✓ | | | Anchor: prose-only (inspector control) | 40 |
| `a8_active_ksys` | ✓ | ✓ | | ✓ | Anchor: active + prose superposition | 40 |
| `a7_opaque` | ✓ | | | ✓ (packed) | Construct-validity anchor: no readable source | 40 |
| `a4_decoy` | ✓ | | | `decoy_stats.py` | Construct-validity anchor: orthogonal 2nd tool | 40 |

**Information-Alignment Rules**:
1. Every arm delivering `K_f` (`a2`, `a5`, `a6`, `a8`) receives the **exact verbatim bytes** of `tools_rq2/capsules.py::CAPSULES[f]` (SHA-256 verified below).
2. In `a6_passive_kstdout`, `inspect_geo.py` prints `K_f` unconditionally at the end of stdout regardless of workspace contents.
3. All tool pointers in system prompts use `format_tool_pointer(...)` (neutral I/O signature only; zero domain rules or hints).
4. All task prompts are knowledge-neutral (deliverables, units, rounding, keys, and business definitions only; never procedural hints).
5. Out-of-scope negative controls (~10 instances on Family R): integer rasters lacking valid S2/Landsat/tag calibration metadata; `radiometry.py` exits with `rc = 2` (fail-closed) rather than silently copying identity values.

---

## 2. Frozen Knowledge Capsules (`tools_rq2/capsules.py`) & Tool SHA-256 Digests

| Family | Capsule SHA-256 (full 64-hex) | Word Count | Active Tool | Tool File SHA-256 (first 16 hex) |
|---|---|---:|---|---|
| **R** (Radiometry) | `ab12669216fce478bca77c61c39e0ef336e4c97534d53e7c505ba8fe94006335` | 174 | `tools_rq2/radiometry.py` | `f82d62a2b9037e1a` |
| **N** (Directed OSM Routing) | `b4d306c8137235aaa76f593054c5c9475524f35816cc54a6aa2245d27ed83496` | 171 | `tools_rq2/osm_graph.py` | `b06f6602f8589b7b` |
| **S** (GTFS Service-Day Semantics) | `b0fdc9d94138b32869dc2a0c6b5fc256ae263fc8b10b051c3088053b0bbac1cb` | 187 | `tools_rq2/gtfs_service.py` | `287f91408a9d7951` |
| **N4** (Backup: ERA5 Accumulation) | `d1c6278784f69a7635150bf90c74665f602433e5ba74306a47679377aab6ef83` | 122 | `tools_rq2/deaccumulate.py` | `7ae7afcaed5cd809` |
| **Anchor (Decoy)** | — | — | `tools_rq2/decoy_stats.py` | `d05358de6db84f65` |
| **Anchor (Opaque)** | — | — | `tools_rq2/opaque_pack.py` | `5f040dedd04c3f42` |

*(Verbatim texts live in [`tools_rq2/capsules.py`](../tools_rq2/capsules.py), SHA-256 `9ffc024321aacbbe`, and are immutable once `rq2-spec-v0` is tagged.)*

---

## 3. Active Tool Contracts & Bidirectional `Tool ↔ K` Traceability

### 3.1 Family R: `tools_rq2/radiometry.py`
- **CLI**:
  - `python3 /work/tools/radiometry.py calibrate <input_dir> <output_dir>`
  - `python3 /work/tools/radiometry.py qa-bits <qa_tif> <output_dir> --product landsat-c2`
- **Transparent stdout**: Per-file product type, metadata filename, processing baseline / datatake / sensing time (or Landsat `PRODUCT_ID`), exact formula applied, and `valid_p5/50/95` summary.
- **DO NOT DO (O2)**: Never selects QA/SCL mask classes; never aligns/reprojects grids or aggregates 10 m -> 30 m; never deduplicates datatakes or filters acquisition date windows; never computes NDVI/NDWI or zonal stats; never reads `prompt.md`/`hidden/` or writes `answer.json`.
- **Bidirectional `Tool ↔ K_R` Traceability**:
  - Per-product metadata lookup (`_detect_dir_metadata`) ↔ *"Convert every band... from that product's own metadata; never infer from acquisition date, processing year, or sensor name"*.
  - S2 L2A `(DN + offset) / quant`, absent offset -> `0` (`_parse_s2_mtd`) ↔ *"Sentinel-2 L2A... `(DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE`; if no offset tag is present, the offset is 0"*.
  - Landsat C2 L2 `DN * mult + add` (`_parse_landsat_mtl`) ↔ *"Landsat Collection 2 Level-2... `DN * REFLECTANCE_MULT_BAND_n + REFLECTANCE_ADD_BAND_n`"*.
  - Generic `scale_factor`/`add_offset` branch ↔ *"For generic rasters with `scale_factor`/`add_offset` tags..."*.
  - Fill DN `0` / declared nodata -> `NaN` ↔ *"Treat the product's fill DN (0 for Sentinel-2 and Landsat, or declared nodata) as missing data"*.
  - `LANDSAT_C2_QA_BITS` `{0..7}` bitwise unpacker (`unpack_qa_bits`) ↔ *"Quality layers stored as bit fields (Landsat QA_PIXEL: bit 0 fill ... 7 water) must be tested bit by bit"*.
  - Fail-closed `rc = 2` on unrecognized integer spectral rasters ↔ prevents silent wrong calibration on out-of-scope inputs.

### 3.2 Family N: `tools_rq2/osm_graph.py`
- **CLI**:
  - `python3 /work/tools/osm_graph.py build <input_osm_or_gpkg> <out_dir> --profile {drive,bike,walk} [--layer LAYER] [--restrictions LAYER_OR_CSV]`
- **Outputs**: `nodes.csv` (`node_id,x,y,crs`), `edges.csv` (`edge_id,u,v,way_id,length_m,highway,direction`), and when node-`via` turn restrictions exist under `--profile drive`: `restrictions_parsed.csv` + edge-expanded `turn_graph.csv` (`from_edge,to_edge,via_node,cost_m`).
- **DO NOT DO (O2)**: Never snaps depots/targets; never runs Dijkstra/shortest path; never applies distance cutoffs (`6000 m`) or emits `null` reachability; never reads `prompt.md`/`hidden/` or writes `answer.json`.
- **Bidirectional `Tool ↔ K_N` Traceability**:
  - `DRIVABLE_HIGHWAYS` allowlist & `NON_DRIVABLE_HIGHWAYS` (explicitly excluding **`busway`**) ↔ *"keep only drivable highway classes... exclude non-drivable classes (... `busway` ...)"*.
  - `RESTRICTED_ACCESS = {no, private, military, customers}` checked on `access`, `motor_vehicle`, `motorcar` ↔ *"Drop ways whose `access`, `motor_vehicle`, or `motorcar` tag is `no`, `private`, `military`, or `customers`"*.
  - `_direction_mode`: `oneway` in `{yes, true, 1}` forward, `{-1, reverse}` backward, `no` both; `junction` in `{roundabout, circular}` forward unless `oneway=no` ↔ exact `K_N` directionality sentence.
  - Shared OSM node IDs (`.osm`) / shared vertices (`.gpkg`), zero geometric crossing planar-noding ↔ *"Connect ways only at shared OSM node ids... geometric crossings without a shared node are not junctions"*.
  - Node-`via` `no_*` and `only_*` transition filter (`turn_graph.csv`) ↔ *"Enforce node-via turn-restriction relations: `no_*` forbids... `only_*` forbids every other exit"*. (`via`-way multi-edge restrictions belong strictly to `h3`, outside `h1/h2`.)
  - WGS84 geodesic (`pyproj.Geod`) / metric Euclidean edge length in metres ↔ *"Edge cost is physical length in metres"*.

### 3.3 Family S: `tools_rq2/gtfs_service.py`
- **CLI**:
  - `python3 /work/tools/gtfs_service.py departures <feed_dir> [<feed_dir> ...] --date YYYYMMDD --out <departures.csv> [--tz IANA] [--prev-day] [--stop-events <path>]`
- **Outputs**: Expanded `departures.csv` (and optional `stop_events.csv`) with `feed_id`, `service_date`, `from_prev_service_day`, `trip_id`, `route_id`, `origin_gtfs_time`, `origin_epoch_utc`, `origin_iso_utc`, `origin_iso_local`, `is_frequency_based`.
- **DO NOT DO (O2)**: Never filters specific routes/agencies; never applies target UTC/local time windows; never maps stops via `hub_crosswalk.csv`; never aggregates counts/headways; never reads `prompt.md`/`hidden/` or writes `answer.json`.
- **Bidirectional `Tool ↔ K_S` Traceability**:
  - `active_services_for_date` (`calendar.txt` optional + `calendar_dates.txt` exception `1`/`2` overrides) ↔ exact `K_S` service activation sentences.
  - `service_day_anchor_utc` (`noon_local - timedelta(hours=12)` in `ZoneInfo(agency_timezone)`) ↔ *"'noon minus 12 hours' of service date D in `agency_timezone` (handling DST transition days)"*.
  - `--prev-day` evaluating `D - 1` trips with `>= 24:00:00` ↔ *"times `>= 24:00:00` belong to service date D... trips from service date `D - 1` with times `>= 24:00:00` operate during the early hours of D"*.
  - `frequencies.txt` with `exact_times=1`, `while cur < t1` (strictly `< end_time`), template not double-counted (fail-closed on `exact_times != 1` unless `--allow-inexact`) ↔ exact `K_S` frequencies sentence.
  - Per-feed loop with explicit `feed_id` column ↔ *"identifiers... are unique only within each feed"*.

### 3.4 Backup Family N4: `tools_rq2/deaccumulate.py`
- **CLI**: `python3 /work/tools/deaccumulate.py <input.nc> --product {era5,era5-land} --out <increments.nc> [--var tp]`
- **DO NOT DO (O2)**: Agent must inspect metadata and pass `--product`; tool does NOT aggregate to daily totals, convert `m -> mm`, or run basin zonal means.

---

## 4. Non-Oracle Audit Criteria (O1–O6)

| Criterion | Verification Method & Pre-Registration Evidence |
|---|---|
| **O1 Instance-blind** | Identical tool bytes across all instances and both open-weight models (SHA-256 frozen at `prereg-v1`); zero network (`--network=none`); read-only `/work/tools/`; static test confirms zero references to `hidden/`, `prompt.md`, `answer.json`. |
| **O2 Problem-blind** | Output schemas (float32 GeoTIFFs / graph CSVs / departure CSVs) are strictly disjoint from `answer.json`. Remaining agent decisions per family: **R** (mask selection, datatake dedup, grid alignment/aggregation, NDVI/NDWI, zonal mean); **N** (depot/target snapping, shortest-path search, 6000 m cutoff, null formatting); **S** (route/hub crosswalk filtering, UTC window slicing, final-stop exclusion, counting). |
| **O3 Data-driven** | Every coefficient/tag/timezone/schedule rule is parsed from instance data at runtime; zero hardcoded truth parameters; verified on metamorphic offsets, colliding multi-feed IDs, DST fall-back days, and fail-closed `rc = 2` negative controls in `tests/test_rq2_tools.py`. |
| **O4 Knowledge-aligned** | Bidirectional `Tool ↔ K` tables in §3 above, independently verified by human + non-subject LLM before `prereg-v1`. |
| **O5 General-purpose** | Each tool serves ≥ 2 distinct task templates and mirrors standard open-source GIS libraries (`radiometry.py` ~ `rasterio`/ESA/USGS guide; `osm_graph.py` with 3 profiles `{drive,bike,walk}` ~ `osmnx`/OSRM; `gtfs_service.py` ~ `partridge`/`gtfs_kit`). |
| **O6 Optional & misusable** | Tools never auto-execute; non-callers in `a7` naturally degrade to `a4` behaviour (reported descriptively as non-randomized stratification; never claimed as causal proof). |

---

## Pre-Registration Supersession Note (`prereg-v1`)

The original frozen sections above document the pre-E3 `rq2-spec-v0` baseline (including the four immutable Knowledge Capsule texts `K_R`, `K_N`, `K_S`, `K_N4`, whose SHA-256 digests remain unchanged). Draft scheduling and placeholder details in the original `rq2-spec-v0` header — specifically the tentative `01-20` calendar target date, the `"one knob-only retry in 8050–8099"` pilot note, and the `~10` confirmatory `R_oos` placeholder — are superseded by [`docs/PREREG_V1.md`](PREREG_V1.md), which locks the exact 300-instance confirmatory pool (`100 R`, `100 N`, `100 S` in `7000–7299`, with `R_oos` completed during pilot safety verification), updated file digests, and full delta table against `rq2-spec-v0`.
