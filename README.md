# geo-rsi-infra

**Should you hand a domain rule to an AI agent as text, or as a tool it can run?**

This repository holds the benchmark, sandbox and results for a controlled comparison on geospatial (GIS) coding tasks. Two open-weight models of about 30B parameters solve the same tasks with the same domain rules. Only the form of the rules changes: text in the system prompt, a tool that prints the text, or a command-line tool that carries the rules out. Every answer is checked by a script against a stored reference. No model grades another model.

The project continues [Konakonai/meta-rsi](https://github.com/Konakonai/meta-rsi).

All planned experiments are finished. The paper is not. The programs in [release/](release/README.md) build the public task bank with its Croissant metadata, and a code package with an anonymous version for double-blind review. Neither has been published yet.

## What we found

Pass rates count a run as failed if it is stopped by its step or time budget, even when its answer is right. The time budget is 15 minutes (30 in the frontier check) and is checked at the start of each step, so the last reply can arrive a little later. Brackets are 95% confidence intervals; "points" are percentage points.

1. **On average, tools beat text and use about half the output tokens, though the accuracy lead is concentrated in two task types.** Over 300 tasks, two models and three task families, the tool passes 76.8% of runs and the same rules as text pass 58.8%: +18.0 points [13.2, 22.8], with 52% fewer output tokens (ratio 0.48). The preregistered primary test was for non-inferiority (−7.5-point margin); superiority is descriptive. In a post-hoc split, the net accuracy lead comes from road turn-restriction tasks (+83 net passes) and transit clock-change tasks (+46); on the remaining 200 tasks at equal family weights, the difference is +0.25 points [−4.4, +4.9]. That average hides opposite signs: radiometry (−23.0) cancels road routing (+8.75) and transit (+15.0), so it does not mean that tools gain nothing elsewhere. The output-token saving survives the split (ratio 0.47, and 0.49 across the 270 pairs where both arms pass), but over all tasks it comes mostly from road routing (0.43) and transit (0.27); on radiometry there is almost none (0.93).
2. **Running the rule beats merely making the printed text available, with exposure and equivalence caveats.** Making an executable tool available beats making a rule-printing tool available by 24.2 points [19.6, 28.8] (a comparison of tool availability: the printed-rule prefix was detected in command output in 510/600 runs, so not every run exposed the rules). A version whose source code cannot be read differs by +4.2 points [−2.1, +10.4] from the readable one—no drop was detected, which does not constitute an equivalence proof—and adding an unrelated tool does not help.
3. **The average hides a reversal.** Tools win by 45 points on road routing and 32 on transit timetables, but lose by 23 on satellite radiometry. On that family the models often skip the tool, or run it and then go back to the raw data.
4. **One generic sentence fixes part of that.** Telling the model to use workspace tools where they fit raises the radiometry pass rate from 46% to 70% (+23.8 points [13.3, 34.2]). We could not show that this matches text, which passes 73%. On three new families the models already ran the tools on their own, and in the preregistered test on the flood family the sentence made no detectable difference (−3.0 points [−10.6, 4.6]).
5. **The accuracy gain should not be assumed for new kinds of task.** Tools also win on three new families (+13, +13 and +23 points). Even so, across all six families the interval for the mean gain includes zero: +17.2 points [−7.1, 41.5]. The token saving is much more consistent.
6. **Tool design and authorship change the gap, though an author effect alone is not isolated.** Tools and texts written by a frontier model show no detectable accuracy difference overall (+4.6 points [−5.8, 15.0]), and the tools use 27% fewer output tokens. Comparing that gap against the reference tools' +17.9-point lead over reference text yields a post-hoc difference-in-differences of +13.3 points [−0.5, 27.2] across only 9 frontier sessions that also differ in tool output scope and authoring order. Per-model point estimates go in opposite directions with intervals spanning zero: `gemma4` is +14.2 points [−4.3, 32.7] and breaks even on output tokens after about 92 tasks [67, 148] (520 tasks [373, 865] by wall-clock time; the break-even accuracy gate checks only the point estimate, so the interval still allows a drop), while `qwen4` is −5.0 points [−23.6, 13.6]. Compared with the reference tools, the frontier tools are −5.8 points [−15.0, 3.3] overall and **−26.3 points [−46.7, −5.8]** on road routing. One possible reason is that the reference tool applies the turn restrictions itself, while the frontier tools leave them to the model. This study did not test that; the next one does, with new tools. Tools that the 30B models write for themselves pass 42.9% of runs (103/240). That is 27.5 points [13.6, 41.4] fewer than the frontier model's tools, a comparison that also changes the author and the authoring setup. Against text that the same models refined with the same feedback (142/240), the difference is −16.3 points [−33.8, 1.3]; the interval includes zero, so no accuracy difference is shown.
7. **A tool that carries out the critical rule beats one that leaves it to the model.** Both versions come with the same prompt, which states the rule and asks the model to use the tool. On new active tasks—designed so prespecified wrong algorithms fail—the deeper tool passes 46.1 points more runs [39.1, 53.1], averaged over road routing and transit timetables. On matched twin tasks where those algorithms do not change the answer, the gain is 44.5 points smaller [36.7, 52.4] (road routing changes targets and transit shifts dates and schedules, so residual difficulty may still differ). The evidence for road routing alone is weaker: the preregistered test passes, but the stricter check that avoids the *t* approximation does not. This study has no text-only condition, so it does not say how much of the tools' lead over text comes from this step.

Tables, limitations and links to the raw reports are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (in Chinese).

## Limits to keep in mind

- Six task families, and in all studies but one the same two models of similar size (35B and 26B total parameters). The third-model extension repeats the main comparison on 120 of the old tasks with a much larger model, DeepSeek V4.1 Flash 1017 (552B backbone parameters). The tool is again no worse than text and uses fewer output tokens, but both pass nearly every task (120 and 119 of 120). One model with different serving settings cannot show what size does.
- The reference rules and tools were directed by the researchers, drafted by a language model and reviewed by the researchers. The blinded audits of run logs were done by a language model, not by people.
- In the flood family, 54 of 62 tasks have a zone boundary that runs exactly through a row of grid cells, and the task text does not say which side owns them. We report the preregistered score (+23 points) next to a later rescoring that also accepts the other reasonable ways to assign that row (+40 points). No conclusion depends on which one is used.
- In the main study, 15 of the 40 transit tasks set on a clock-change day can be solved without the rule they were meant to test: a common wrong way to convert the times gives the same answer, because no departure falls where the two methods disagree. Without them the tools' lead on transit is 35 points instead of 32, and the three-family average is 19 instead of 18.
- The new-family runs finished about 13 hours before the preregistration was first pushed to a remote server. The locks were enforced locally, but there is no outside timestamp.
- Every departure from the preregistered plans is logged in [prereg/DEVIATIONS.md](prereg/DEVIATIONS.md).

## Tasks

| Family | What the agent must do | Used in |
| --- | --- | --- |
| Satellite radiometry | Turn raw Sentinel-2 and Landsat values into reflectance, mask clouds, compute zonal vegetation indices | Main study, reminder study, authorship study |
| Road routing | Find shortest legal driving routes on OpenStreetMap, including one-way streets and turn restrictions | Main study, authorship study, tool-depth study |
| Transit timetables | Count departures from several GTFS feeds, including overnight trips and daylight-saving changes | Main study, authorship study, tool-depth study |
| Population resampling | Move a population raster to a new grid without changing the total | New-family study |
| Flood extent | Put gauges and terrain on one height reference, then map flooded area and exposed buildings | New-family study |
| Flow accumulation | Fill pits in a terrain model and route water across it | New-family study |

The tasks are set in Vienna, Berlin, Helsinki and Melbourne. Satellite images, road networks, population and elevation are based on real open data. The transit timetables, the Landsat scenes and parts of the flood and flow tasks are generated to follow the official specifications. Sources, licences and what is synthetic are listed in [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md).

## How a run works

```mermaid
flowchart LR
    LLM["Model\n(called from the host)"] <--> LOOP["Agent loop\n40 steps, 15-minute budget, one bash tool"]
    LOOP --> BOX["Sandbox container\n4 GB memory, no network,\nread-only data and tools"]
    BOX --> SCORE["Offline scorer\n(reference answers stay on the host)"]
    RULES["Rules as text"] -.-> LLM
    TOOL["Rules as a tool"] -.-> BOX
```

The evaluation code is frozen: `scripts/check_repo.py` compares it with the hashes in the preregistration files. Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Reproduce

The commands are for the `fish` shell. Statistical verification from committed public records needs no GPU, basemap cache, task bank or container. The two `audit_itt_strict.py` commands need Python with `httpx` installed, because they import the frozen kernel; they send no request. The other two checks run on the standard library alone.

### 1. Recompute main-text statistics (clean checkout, public records only)

The main text uses strict in-budget scoring (runs that exhaust the step or wall-clock budget count as failed even if their answer is right; default report: [confirmatory_report_strict_itt.json](results/rq2_confirmatory/confirmatory_report_strict_itt.json)). The frozen preregistered analyzer is kept untouched and reproduces the archived answer-only report (`confirmatory_report.json`: H1 +17.67 vs +18.00, H3 +41.50 vs +41.00, H4 +23.83 vs +24.17; 12/3,600 runs affected, all four confirmatory decisions unchanged).

```fish
# Verify strict in-budget main-study report (3,600 runs) and all strict-ITT companion reports (needs httpx)
python3 scripts/audit_itt_strict.py --mode stage6 --verify
python3 scripts/audit_itt_strict.py --mode all --verify

# Verify post-hoc task-type sensitivity, P3 author DiD, bare36 strict-ITT, and mechanism bounds
python3 scripts/audit_review3_remediation.py --verify-only

# Verify which tool-depth transit tasks can be solved without the GTFS rule
python3 scripts/audit_transit_equivalent_origins.py --verify-only

# Optional: rerun the untouched frozen analyzer to reproduce the archived answer-only report (needs GIS Python)
set -l GIS_PY (python3 scripts/repo_ops.py find-gis-python)
$GIS_PY run_rq2_confirmatory.py --out-root results/rq2_confirmatory --analyze-confirmatory
```

### 2. Repository guards and full test suites

```fish
# Check frozen hashes, git hygiene, ops rules, links, and CLI flags (clean checkout, stdlib python3)
python3 scripts/check_repo.py

# Run guards plus all 43 test suites
python3 scripts/check_repo.py --run-tests
```

Dependencies for `--run-tests`:

- **Clean checkout (guards + 39/43 suites)**: requires host GIS Python (`geopandas`, `rasterio`, `httpx`) and rootless Podman image `localhost/geo-rsi-sandbox:v1` (for `test_podman_sandbox.py` and `test_p2b_tools.py`, plus `test_p2b_generators.py` when city caches are present).
- **Remaining 4/43 suites (full local acceptance)**:
  - `tests/test_gemini_ceiling.py`: requires generated confirmatory task folders under `benchmarks/rq2_rns_confirmatory/` (only `manifest.json` and `anchor_subset_40.json` are tracked in git).
  - `tests/test_p2b_generators.py`, `tests/test_p3_pipeline.py`, `tests/test_v3_depth.py`: require untracked local city basemap caches under `benchmarks/.cache/cities/` (DEM, population, Sentinel-2 bands, OSM roads, parks).

Running new experiments needs a GPU server for the models. Setup notes and known pitfalls are in [docs/TOOLING_QUICKREF.md](docs/TOOLING_QUICKREF.md).

## Find your way around

File names and result fields use short codes such as `a7_active` or `p2b`. [docs/GLOSSARY.md](docs/GLOSSARY.md) translates every code into the plain names used here.

| Study | Runner and analysis | Results |
| --- | --- | --- |
| Self-evolution pilot | [run_e3_stage.py](run_e3_stage.py), [evolve.py](evolve.py), [analyze_e3.py](analyze_e3.py) | [results/e3_stage1_plan_a](results/e3_stage1_plan_a/) |
| Main study | [run_rq2_confirmatory.py](run_rq2_confirmatory.py), [analyze_rq2_confirmatory.py](analyze_rq2_confirmatory.py) | [results/rq2_confirmatory](results/rq2_confirmatory/) |
| Frontier check | [run_rq2_gemini_ceiling.py](run_rq2_gemini_ceiling.py) | [results/rq2_gemini_ceiling](results/rq2_gemini_ceiling/) |
| Tool-use reminder study | [run_rq2_p2a.py](run_rq2_p2a.py), [analyze_rq2_p2a.py](analyze_rq2_p2a.py) | [results/rq2_p2a](results/rq2_p2a/) |
| New-family study | [run_rq2_p2b.py](run_rq2_p2b.py), [analyze_rq2_p2b.py](analyze_rq2_p2b.py) | [results/p2b_pilot](results/p2b_pilot/), [results/rq2_p2b_confirmatory](results/rq2_p2b_confirmatory/) |
| Authorship study | [run_p3_authoring.py](run_p3_authoring.py), [run_rq2_p3.py](run_rq2_p3.py), [analyze_rq2_p3.py](analyze_rq2_p3.py) | [results/rq2_p3](results/rq2_p3/), [results/rq2_p3_n_v2](results/rq2_p3_n_v2/) |
| Third-model extension | [run_rq2_v3_scale.py](run_rq2_v3_scale.py), [analyze_rq2_v3_scale.py](analyze_rq2_v3_scale.py) | [results/rq2_v3_scale](results/rq2_v3_scale/) |
| Tool-depth study | [run_rq2_v3_depth.py](run_rq2_v3_depth.py), [analyze_rq2_v3_depth.py](analyze_rq2_v3_depth.py) | [results/rq2_v3_depth](results/rq2_v3_depth/) |

Other places to look:

- [eval_kernel.py](eval_kernel.py), [sandbox_podman.py](sandbox_podman.py), [policy.py](policy.py), [rq2_runner.py](rq2_runner.py): agent loop, sandbox, base prompt and experiment conditions.
- [benchmarks/](benchmarks/): task generators, the scorer, and the ledgers that stop a task from being used twice.
- [tools_rq2/](tools_rq2/): the rule texts and the tools given to the models.
- [results/](results/README.md): index of every result folder, including pilots and early exploration.
- [scripts/](scripts/): repository checks, audits and independent verification of the reference answers. Finished one-off scripts are in [scripts/archive/](scripts/archive/README.md).
- [docs/](docs/README.md): index of all documents, separating current ones from frozen and historical ones.

## Related benchmarks

| Benchmark | How it scores | Difference here |
| --- | --- | --- |
| GISAgentBench (`arXiv:2608.01645`) | Checks output files; 349 tasks, 128 prepared APIs | We give a single `bash` tool and vary only the form of the rules |
| ScienceAgentBench, GIS part | 24 of 27 tasks are plots graded by a vision model | All our answers are numbers checked by a script |
| GABench | 53 of 57 tasks graded by a vision model | Same |
| GeoNatureAgent | Pattern matching on text; 39 of 45 failures in the authors' log are scorer errors | Scorer with calibrated tolerances |
| Earth-Bench | Multiple choice over stored tool outputs | The agent writes and runs code |

The full audit is in [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md) (in Chinese).

## License

MIT, see [LICENSE](LICENSE).
