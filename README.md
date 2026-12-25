# geo-rsi-infra

**Should you hand a domain rule to an AI agent as text, or as a tool it can run?**

This repository holds the benchmark, sandbox and results for a controlled comparison on geospatial (GIS) coding tasks. Two open-weight models of about 30B parameters solve the same tasks with the same domain rules. Only the form of the rules changes: text in the system prompt, a tool that prints the text, or a command-line tool that carries the rules out. Every answer is checked by a script against a stored reference. No model grades another model.

The project continues [Konakonai/meta-rsi](https://github.com/Konakonai/meta-rsi).

All planned experiments are finished. The paper is not. The programs in [release/](release/README.md) build the public task bank with its Croissant metadata, and a code package with an anonymous version for double-blind review. Neither has been published yet.

## What we found

Pass rates count a run as failed if it exceeds its step or time budget, even when its answer is right. Brackets are 95% confidence intervals; "points" are percentage points.

1. **On average, tools beat text and use about half the output tokens.** Over 300 tasks, two models and three task families, the tool passes 76.8% of runs and the same rules as text pass 58.8%. The preregistered difference is +18.0 points [13.2, 22.8], with 52% fewer output tokens.
2. **The benefit comes from running the rule.** A tool that only prints the rules does 24.2 points worse than the tool that applies them. A version whose source code cannot be read does no worse than the readable one, and adding an unrelated tool does not help.
3. **The average hides a reversal.** Tools win by 45 points on road routing and 32 on transit timetables, but lose by 23 on satellite radiometry. On that family the models often skip the tool, or run it and then go back to the raw data.
4. **One generic sentence fixes part of that.** Telling the model to use workspace tools where they fit raises the radiometry pass rate from 46% to 70% (+23.8 points [13.3, 34.2]). We could not show that this matches text, which passes 73%. On three new families the models already ran the tools on their own, and in the preregistered test on the flood family the sentence made no detectable difference (−3.0 points [−10.6, 4.6]).
5. **The accuracy gain should not be assumed for new kinds of task.** Tools also win on three new families (+13, +13 and +23 points). Even so, across all six families the interval for the mean gain includes zero: +17.2 points [−7.1, 41.5]. The token saving is much more consistent.
6. **Who writes the tool matters, and perhaps also how much work the tool does.** Tools and texts written by a frontier model show no detectable accuracy difference overall (+4.6 points [−5.8, 15.0]), and the tools use 27% fewer output tokens. The point estimates for the two models go in opposite directions, though neither interval excludes zero: `gemma4` gains 14.2 points and recovers the cost of writing the tool after about 92 tasks, while `qwen4` loses 5.0 points. Compared with the reference tools, the frontier tools are −5.8 points [−15.0, 3.3] overall and **−26.3 points [−46.7, −5.8]** on road routing. One possible reason is that the reference tool applies the turn restrictions itself, while the frontier tools leave them to the model. This study did not test that; the next one does, with new tools. Tools that the 30B models write for themselves do much worse: they pass 43% of runs, 27.5 points [13.6, 41.4] below the frontier model's tools.
7. **A tool that carries out the critical rule beats one that leaves it to the model.** Both versions come with the same prompt, which states the rule and asks the model to use the tool. On new tasks where the rule changes the answer, the deeper tool passes 46.1 points more runs [39.1, 53.1], averaged over road routing and transit timetables. On matched tasks where the rule changes nothing, the gain is 44.5 points smaller [36.7, 52.4]. The evidence for road routing alone is weaker: the preregistered test passes, but the stricter check that avoids the *t* approximation does not. This study has no text-only condition, so it does not say how much of the tools' lead over text comes from this step.

Tables, limitations and links to the raw reports are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (in Chinese).

## Limits to keep in mind

- Two models of similar size and six task families. Nothing here speaks to much larger or smaller models.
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
    LLM["Model\n(called from the host)"] <--> LOOP["Agent loop\n40 steps, 15 minutes, one bash tool"]
    LOOP --> BOX["Sandbox container\n4 GB memory, no network,\nread-only data and tools"]
    BOX --> SCORE["Offline scorer\n(reference answers stay on the host)"]
    RULES["Rules as text"] -.-> LLM
    TOOL["Rules as a tool"] -.-> BOX
```

The evaluation code is frozen: `scripts/check_repo.py` compares it with the hashes in the preregistration files. Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Reproduce

The commands are for the `fish` shell. The second one rebuilds the main study's statistics from the archived records and needs no GPU or model access.

```fish
# Check frozen files, links and documentation, then run all 41 test suites
python3 scripts/check_repo.py --run-tests

# Recompute the main study's report from the archived records
set -l GIS_PY (python3 scripts/repo_ops.py find-gis-python)
$GIS_PY run_rq2_confirmatory.py --out-root results/rq2_confirmatory --analyze-confirmatory
```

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
