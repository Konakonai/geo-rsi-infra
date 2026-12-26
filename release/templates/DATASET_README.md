---
pretty_name: "{{TITLE}}"
license: other
license_name: mixed-open-licences
license_link: LICENSE.md
language:
  - en
tags:
  - geospatial
  - gis
  - agents
  - tool-use
  - benchmark
size_categories:
  - n<1K
configs:
  - config_name: tasks
    data_files: tasks.csv
  - config_name: runs
    data_files: runs.csv
  - config_name: artifacts
    data_files: artifacts.csv
---

# {{TITLE}}

**Should you hand a domain rule to an AI agent as text, or as a tool it can run?**

This package holds the 888 geospatial coding tasks and the 8,672 scored agent runs behind a set of controlled studies
of that question. Every task asks for a small JSON file of numbers. A script compares the numbers with a stored
reference within fixed tolerances. No model grades another model.

The agent loop, the sandbox, the generators and the analysis are in the companion code package.

## Files

| File | Content |
| --- | --- |
| `tasks.csv` | One row per task: prompt, reference answer, tolerance, origin, licence, known issues |
| `runs.csv` | One row per agent run: model, condition, result, tokens, time |
| `artifacts.csv` | One row per rule text or tool |
| `data/*.zip` | Input files, reference answers and generator notes of every task, one archive per family |
| `artifacts/rules_and_tools.zip` | The rule texts and tools given to the models, including the ones that models wrote |
| `sources/*.zip` | The city extracts from which the generators cut the tasks |
| `croissant.json` | Machine-readable description (Croissant 1.1 with Responsible AI fields) |
| `verify.py`, `score.py` | Checks this package and scores answers. Python 3.11 or later, no other packages needed |
| `LICENSE.md`, `licenses/` | Licences and required notices |
| `SHA256SUMS` | Hash of every other file |

## Use it

```bash
python verify.py                                  # check every file and task, recompute the headline numbers
unzip data/road_routing.zip -d tasks              # unpack one family
python verify.py --score rq2_rns_confirmatory/rq2_n_001_vie_h1 answer.json
```

Each task is a folder `<pool>/<case>` with this layout:

```text
input/prompt.md     what the agent is asked to do
input/data/         the files it may read
hidden/truth.json   reference answer and tolerances
hidden/audit.json   answers that valid variants and common mistakes would give
hidden/meta.json    seed, city, origin and other generator notes
```

Give the agent only the `input` folder. In our runs it had a shell in a container without network access, 4 GB of
memory, 40 steps and a time budget of 15 minutes (30 minutes in the frontier check).

## Tasks

| Family | What the agent must do | Tasks | Licence |
| --- | --- | ---: | --- |
| `satellite_radiometry` | Turn raw Sentinel-2 and Landsat values into reflectance, mask clouds, compute vegetation indices per zone | 220 | CC BY 4.0, Sentinel notice |
| `out_of_scope_radiometry` | The same idea for an airborne sensor that the radiometry tool does not support | 10 | CC BY 4.0 |
| `road_routing` | Find shortest legal driving distances on OpenStreetMap, with one-way streets, access rules and turn restrictions | 244 | ODbL 1.0 |
| `transit_timetables` | Count departures from several GTFS feeds, with overnight trips and clock changes | 204 | CC BY 4.0 |
| `population_resampling` | Move a population raster to a new grid without changing the total | 62 | CC BY 4.0 |
| `flood_extent` | Put gauges and terrain on one height reference, then map flooded area and exposed buildings | 62 | CC BY 4.0, WorldDEM-30 notice |
| `flow_accumulation` | Fill pits in a terrain model and route water across it | 62 | CC BY 4.0, WorldDEM-30 notice |
| `precipitation_deaccumulation` | Turn accumulated precipitation into daily totals. Screened, then dropped | 12 | CC BY 4.0 |
| `vector_cleaning` | Repair overlapping and invalid polygons, then sum areas. Screened, then dropped | 12 | ODbL 1.0 |

The tasks are set in Vienna, Berlin, Helsinki and Melbourne. They come in seven pools. Case names repeat between
pools, so join on `task_id`.

| Pool | Study | Tasks | Runs |
| --- | --- | ---: | ---: |
| `rq2_rns_confirmatory` | Main study; also third model and frontier check | 300 | 3,600 + 360 + 36 |
| `rq2_p2a_confirmatory` | Tool-use reminder study | 90 | 520 |
| `rq2_p2b_pilot` | Screening of five new families | 60 | 360 |
| `rq2_p2b_confirmatory` | New-family study | 150 | 1,300 |
| `rq2_p3_eval` | Authorship study | 120 | 1,440 |
| `rq2_p3_n_v2_eval` | Authorship study, corrected road tasks | 40 | 480 |
| `rq2_v3_depth_formal` | Tool-depth study, 64 matched pairs | 128 | 576 |

## What is real and what is generated

The column `provenance` says this for every task. In short:

- **Real:** road networks. The easier road tasks have the turn restrictions removed.
- **Real, then altered:** Sentinel-2 pixels. Acquisition dates, processing versions, duplicate scenes and cloud masks
  are rewritten to follow the official specification, so the product names do not refer to real scenes. Population
  counts are real; the zones and the no-data strips are generated.
- **Partly generated:** flood tasks use real elevation with generated height-reference grids, rivers, gauges and
  buildings. Flow tasks use a generated valley with real terrain texture. Vector-cleaning tasks use real park outlines
  for Vienna, and generated outlines for the other three cities.
- **Fully generated:** transit timetables, Landsat scenes, airborne images and precipitation.

Do not use the inputs as observations of these cities. The flood extents are not hazard maps.

## Conditions in `runs.csv`

| `condition` | What the model gets |
| --- | --- |
| `no_guidance` | Task and data only |
| `inspector_only` | A read-only inspection tool, no rules. This is the baseline |
| `text_rules` | Inspector, and the rules in the system prompt |
| `text_rules_no_inspector` | The rules in the system prompt |
| `printed_text` | Inspector, and a tool that prints the rules |
| `executable_tool` | Inspector, and a command-line tool that applies the rules to the data. It never gives the final answer |
| `opaque_tool` | The same tool, packed so that its source cannot be read |
| `decoy_tool` | Inspector, and an unrelated tool |
| `text_plus_tool` | Rules as text and the executable tool |
| `tool_plus_reminder` | Executable tool, and one general sentence that asks the model to use workspace tools |
| `tool_plus_neutral_sentence` | Executable tool, and one unrelated sentence |
| `frontier_text`, `frontier_tool` | Versions written by `gemini-4-neon` without seeing the reference rules |
| `self_compiled_tool` | A tool that the evaluated model wrote from the reference text |
| `self_refined_text` | The reference text as revised by the evaluated model |
| `deep_tool`, `shallow_tool` | The tool with and without the step that applies the critical rule |
| `shallow_tool_plus_clear_rule` | Shallow tool, and one more sentence that spells out the step |

`passed` is the primary score: the answer is right and the budget did not stop the run. `answer_correct` ignores the
budget. The time budget is checked at the start of each step, and a request sent before the limit may finish. So
`seconds` can exceed the budget in a run that counts as passed. This happened in 3 runs outside the frontier check.
Whether a model called the tool is not included, because the archived counts miss some multi-line commands;
the code package has a corrected summary.

## Known issues

The column `known_issues` marks the tasks. We left the tasks and the primary scores as they were.

| Code | Tasks | What is wrong |
| --- | ---: | --- |
| `flood_boundary_row` | 54 | A zone boundary runs exactly through a row of grid cells, and the prompt does not say which side owns the row. `passed_flood_rescored` also accepts the other reasonable choices |
| `transit_clock_change_shortcut` | 20 | On spring clock-change days, a wrong rule (local clock time converted last) gives the right counts |
| `transit_clock_change_shortcut_other_reading` | 7 | The same, but only if the skipped hour is read with the later offset |
| `turn_restrictions_not_in_prompt` | 148 | The data hold turn restrictions, but the task prompt does not say that they matter |

The last point is a design choice in the main and tool-depth studies (60 and 64 tasks): there the rule comes from the
rule text, the tool or the system prompt, and those studies ask what happens when it does. If you give a model only the
task prompt, expect it to miss the rule. In the authorship study it was a mistake, because the authors of the tools were
told nothing about it. So all 40 road tasks of `rq2_p3_eval` and their runs are marked `superseded`, and
`rq2_p3_n_v2_eval` replaces them. Leave the superseded rows out of any analysis of the authorship study.

The road prompts of the main study also do not say how to treat a few rare road tags. All six road failures of the
frontier model came from such tags.

The 32 `active` transit tasks of the tool-depth study defeat the common wrong ways to convert clock-change times. A
detour gives the right counts without the official rule, though: count the day's times from the start of the time
window, rounded down to the hour in UTC. A right answer therefore does not prove that a model knew the rule. We searched
the code of the 320 transit runs in that study and found no use of the detour.

## Limits

- Four cities, all well mapped and in high-income countries. English prompts only.
- Tasks were chosen so that common mistakes change the answer. Pass rates are therefore lower than on arbitrary tasks.
- Most runs come from two open-weight models of similar size. A much larger hosted model ran 120 of the tasks. One such
  model cannot show what size does.
- The reference rules and tools were directed by the researchers, drafted by a language model and reviewed by the
  researchers.
- A program that shares no code with the generators recomputed the reference answers of all formal tasks except the 10
  out-of-scope ones. It disagreed on 10 tasks, all with the flood boundary issue.

## Contamination

The reference answers are public. If you train on this data, do not report results on it. To test for leaks, compare
prompts or `content_sha256` values with your training data.

## Citation

{{CITATION}}
