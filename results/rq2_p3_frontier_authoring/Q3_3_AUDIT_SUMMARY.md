# Q3-3 Clause-to-Branch Bijection Audit Summary (P3 Frontier Pairs)

- **Audit Scope**: `docs/P3_PLAN_V1.md` §3.1 (`Q3-3`) — all `9` archived Frontier `(text_F, tool_F)` pairs under `results/rq2_p3_frontier_authoring/frontier/{R,N,S}/art_{0,1,2}/`.
- **Completed Machine-Readable Artifact**: `results/rq2_p3_frontier_authoring/clause_branch_audit_completed.json` (template `clause_branch_audit_template.json` and all `31` entries in `archive_sha256.json` preserved untouched).
- **Overall Audit Verdict**: **All `9 / 9` pairs are audit-clean for P3 evaluation.**
  - **Tool-only domain rules (`unmatched_tool_branches`)**: **`0 / 392`** domain AST branches across all `9` tools (`498` total AST branches = `392` matched domain branches + `106` documented CLI/I/O/XML/WKB/validation plumbing branches + `0` unmatched tool branches). Zero pairs give `tool_F` an unstated procedural rule advantage over `text_F`.
  - **Prose-only domain rules (`unmatched_prose_clauses`)**: **`3 / 132`** substantive domain prose clauses (`129 / 132` matched = **`97.73%`** aggregate domain parity; mean per-pair `domain_parity_rate` = **`0.9755`**). All `3` unmatched clauses are the identical caller-level multi-date UTC rollover note (`D-1, D, D+1`) in Family `S` (`S/art_0` `C14`, `S/art_1` `C04`, `S/art_2` `C15`), which favors `text_F` (conservative with respect to `tool_F - text_F`).
  - **Static & Runtime Hygiene**: **`9 / 9`** pass `lint_tool_o2_compliance(..., enforce_constant_check=True)` (`0` hard errors, `0` hardcoded-constant warnings) and **`9 / 9`** pass Gate-2 Podman OCI `--network=none` smoke validation.

---

## 1. Per-Pair Bijection Parity Summary

Every pair's `prose_clauses` and `tool_branches` from `clause_branch_audit_template.json` are partitioned into strict disjoint sets:
- `prose_clauses` = `matched_domain_clauses` $\sqcup$ `structural_prose_clauses` (titles, section headers, and regex-split list numerals `"1."`..`"6."`) $\sqcup$ `unmatched_prose_clauses`.
- `tool_branches` = `matched_domain_branches` $\sqcup$ `plumbing_tool_branches` (CLI `argparse`/`__main__`, XML namespace/streaming memory-clear helpers, binary WKB/SQLite row guards, file/directory sanity checks) $\sqcup$ `unmatched_tool_branches`.
- `domain_parity_rate` = $\dfrac{N_{\text{matched prose}}}{N_{\text{matched prose}} + N_{\text{unmatched prose}} + N_{\text{unmatched tool}}}$.

| Pair (`Fam/Art`) | `blind_pair_id` | Order (`Q3-6`) | Words / Cap (`Q3-8`) | O2 / Gate-2 | Prose Clauses (`Match / Dom` + `Struct`) | Tool Branches (`Match / Dom` + `Plumb`) | Unmatched Prose | Unmatched Tool | `domain_parity_rate` | P3 Eval Clean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R/art_0` | `audit_c6f532ea3a` | `text_first` | `236 / 261` | Pass / Pass | `14 / 14` (`+0`) | `66 / 66` (`+11`) | `0` | `0` | **`1.0000`** | Yes |
| `R/art_1` | `audit_c4a2e6b330` | `tool_first` | `227 / 261` | Pass / Pass | `12 / 12` (`+6`) | `46 / 46` (`+5`) | `0` | `0` | **`1.0000`** | Yes |
| `R/art_2` | `audit_4dc636f55a` | `text_first` | `256 / 261` | Pass / Pass | `16 / 16` (`+4`) | `51 / 51` (`+15`) | `0` | `0` | **`1.0000`** | Yes |
| `N/art_0` | `audit_e383d36d49` | `tool_first` | `244 / 256` | Pass / Pass | `14 / 14` (`+7`) | `37 / 37` (`+11`) | `0` | `0` | **`1.0000`** | Yes |
| `N/art_1` | `audit_ac37e6a38d` | `text_first` | **`259 / 256`** (`+3`) | Pass / Pass | `18 / 18` (`+6`) | `39 / 39` (`+4`) | `0` | `0` | **`1.0000`** | Yes |
| `N/art_2` | `audit_da042ec998` | `tool_first` | `238 / 256` | Pass / Pass | `16 / 16` (`+11`) | `42 / 42` (`+26`) | `0` | `0` | **`1.0000`** | Yes |
| `S/art_0` | `audit_25e3ad9a2d` | `text_first` | `260 / 280` | Pass / Pass | `14 / 15` (`+7`) | `38 / 38` (`+19`) | `1` (`C14`) | `0` | **`0.9333`** | Yes |
| `S/art_1` | `audit_a27de4e157` | `tool_first` | `270 / 280` | Pass / Pass | `10 / 11` (`+5`) | `36 / 36` (`+6`) | `1` (`C04`) | `0` | **`0.9091`** | Yes |
| `S/art_2` | `audit_3853aa9534` | `text_first` | `272 / 280` | Pass / Pass | `15 / 16` (`+13`) | `37 / 37` (`+9`) | `1` (`C15`) | `0` | **`0.9375`** | Yes |
| **Total / Mean** | **`9` pairs** | `5` text / `4` tool | `8 / 9` $\le$ cap | **`9/9` / `9/9`** | **`129 / 132`** (`+59`) | **`392 / 392`** (`+106`) | **`3`** | **`0`** | **`0.9773` agg / `0.9755` mean** | **`9 / 9` Yes** |

---

## 2. Explicit Domain Checks by Family

### 2.1 Family `R` (`R/art_0`, `R/art_1`, `R/art_2`) — Metadata & Calibration Constants
- **Zero hardcoded Sentinel-2 `-1000` or Landsat `2.75e-5` / `-0.2` constants (`0 / 3` tools)**:
  - All three `tool_F` artifacts parse `BOA_QUANTIFICATION_VALUE` and per-band `BOA_ADD_OFFSET` (`band_id` `0..12` mapped to `B01..B12`) dynamically from `MTD_MSIL2A.xml` and default `BOA_ADD_OFFSET` to **`0.0`** when absent (`R/art_0` line 204, `R/art_1` line 127, `R/art_2` line 400). Where `text_F` mentions `-1000` (`R/art_0` `C05`, `R/art_2` `C07`), it appears strictly as an illustrative example of PB `>= 04.00` XML tag contents alongside the `0` default when absent.
  - All three `tool_F` artifacts parse per-band `REFLECTANCE_MULT_BAND_<n>` and `REFLECTANCE_ADD_BAND_<n>` dynamically from `*MTL.xml` and raise a non-zero error if any band lacks scaling parameters or recognized XML metadata (failing closed on `R_oos` airborne JSON scenes).
- **Quality masking, fill handling, sensing-date filtering, and grid alignment (`3 / 3` symmetric)**:
  - All three pairs match `DN == 0` -> `NaN`, Sentinel-2 `SCL` nearest-neighbor resampling retaining `{4, 5, 6}`, Landsat `QA_PIXEL` bitmask exclusion of bits `{0, 1, 3, 4}` (`0x1B`), inclusive UTC sensing-date filtering (`DATATAKE_SENSING_START`, never generation timestamps), and bilinear SR / nearest-neighbor QA alignment onto `--target-grid`.
  - *Minor note (`R/art_0`)*: `tool_F` also parses optional Landsat `DATE_ACQUIRED` / `SCENE_CENTER_TIME` so `--start-date`/`--end-date` (`C09`) and `manifest.json` (`C01`) work uniformly across both sensors when present (`LC08_MTL.xml` in `RQ2_R` `h2` omits `DATE_ACQUIRED` and uses no date filter, guarded by `B72`).
  - *Cross-artifact variation (internally symmetric within each pair)*: `R/art_0` and `R/art_2` composite folders sharing `DATATAKE_IDENTIFIER` in `PROCESSING_BASELINE` order across complementary tiles, whereas `R/art_1` (`text_F` `C09`–`C10` and `tool_F` `B42`, `B51`) deduplicates by retaining the single highest-baseline / latest-generation folder.

### 2.2 Family `N` (`N/art_0`, `N/art_1`, `N/art_2`) — Access, Turn Restrictions, Geodesic Length & Soft Word Cap
- **Road-access, highway allowlist, directionality, and geodesic length (`3 / 3` symmetric)**:
  - Every `N` pair identically matches whitespace/lowercase tag normalization, the `18` drivable `highway` classes (`9` base classes + `9` `_link` variants), `{no, private, military, customers}` exclusion across `{access, motor_vehicle, motorcar}`, the 5-tier directionality precedence (`oneway` `{yes,true,1}` -> forward, `{-1,reverse}` -> reverse, `no` -> bidirectional overriding `junction`, `junction` `{roundabout,circular}` -> forward, else bidirectional), self-loop/missing-node skipping, routable-node pruning, and spherical Haversine distance with `EARTH_RADIUS_M = 6371008.8` m.
- **Turn-restriction relations (`<relation type="restriction">`, `no_*` / `only_*`)**:
  - **Symmetrically absent in both `text_F` and `tool_F` across all `3 / 3` `N` pairs.** Because Frontier `F` never saw human `K_N` (`saw_human_kf: false`) and `P3_N_ACCESS_CONVENTION_BLOCK` specified `highway`, `access`, and `oneway`/`roundabout` rules without mentioning `<relation>` turn restrictions, `F` omitted turn-restriction relation parsing equally in prose and code (`B43` in `N/art_0` and `B57` in `N/art_2` only call `elem.clear()` on `<relation>` elements during streaming `ET.iterparse` for memory hygiene; `N/art_1` ignores `<relation>` tags).
  - *Implication for P3*: Within-author carrier contrast `tool_F - text_F` is completely unconfounded (`100%` carrier parity), while cross-author contrasts (`tool_F - a7_H`, `text_F - a5_H`) on `h2` (`24 / 40` eval tasks) legitimately reflect `F` vs `H` procedural rule coverage.
- **Soft prose length cap (`Q3-8`)**:
  - `N/art_1` (`text_first`) has **`259 / 256` words** (`+3` words, `+1.17%` over the `1.5 × 171 = 256`-word advisory soft cap). Per `docs/P3_PLAN_V1.md` §3.1 (`Q3-8`), soft caps are advisory guidelines, valid clauses are never clipped, and `exceeds_soft_word_cap: true` is preserved verbatim in `metadata.json` and `artifacts_manifest.json`. All other `8 / 9` pairs are strictly below their family soft caps.

### 2.3 Family `S` (`S/art_0`, `S/art_1`, `S/art_2`) — DST `noon - 12h`, Agency TZ Isolation, `[start, end)` Frequencies & Multi-Day Rollover Asymmetry
- **DST `noon - 12h`, per-feed / agency timezone isolation, and `frequencies.txt` `[start, end)` (`3 / 3` symmetric)**:
  - **DST `noon - 12h` anchor**: All three pairs compute the service-day UTC origin as local `12:00:00` on `service_date` in the trip's IANA `agency_timezone` converted to UTC minus `12` hours (`43200` s), adding parsed `HH:MM:SS` elapsed seconds (supporting `HH >= 24`).
  - **Feed & agency timezone isolation**: All three pairs process each feed directory in isolated per-feed state tagged with directory basename `feed_id`, resolving per-trip IANA timezones via `trips.route_id -> routes.agency_id -> agency.agency_timezone` (with fallback to the sole/first agency when `agency_id` is omitted — `S/art_0` and `S/art_1` symmetrically require `routes.txt` in both `text_F` and `tool_F`, whereas `S/art_2` symmetrically treats `routes.txt` as optional in both carriers) and supporting `calendar_dates.txt`-only feeds (`exception_type` `1` add / `2` remove).
  - **`frequencies.txt` half-open `[start, end)`**: All three pairs expand active frequency trips with `headway_secs > 0` over strict half-open `t < end_time` in steps of `headway_secs`, shifting non-final stops by `stop_time - first_stop_time` and suppressing the unshifted template trip.
- **Concrete domain asymmetry identified (`1` prose-only clause per `S` pair: `S/art_0` `C14`, `S/art_1` `C04`, `S/art_2` `C15`)**:
  - *What differs*: Each `S` `text_F` capsule explicitly reminds downstream callers querying a UTC time window to combine/evaluate adjacent service dates (`D-1`, `D`, `D+1`) because `>= 24:00:00` overnight trips and timezone offsets cross UTC midnight. By contrast, each `S` `tool_F` script accepts **only a single `YYYYMMDD` date** per CLI invocation (`len(date_str) != 8`), exposes no `--prev-day` or comma-separated multi-date option, and includes no `D-1 / D+1` reminder in `--help`.
  - *Why it occurred*: `FAMILY_TOOL_CONTRACTS["S"]` (`run_p3_authoring.py`) specifies accepting *"one or more GTFS feed directories and a target date (`YYYYMMDD`)"* and prohibits query-window filtering inside the tool. `gemini-4-neon` therefore implemented `tool_F` as a strict single-service-date expander while stating the multi-date caller requirement in `text_F`.
  - *Why all `3` `S` pairs remain audit-clean for P3*: Under the plain Study-1 `a7` pointer (`Q3-5`), `tool_F` runs without `text_F`. Because the unmatched `D-1 / D / D+1` rule appears **only in `text_F` (prose)** and never in `tool_F`, any resulting bias favors `text_F` rather than `tool_F` (strictly conservative for testing whether executable tools outperform prose). (Note also that `S/art_2` uses named `--feeds / -f` rather than positional `feeds`, which is surfaced directly by `--help`.)
