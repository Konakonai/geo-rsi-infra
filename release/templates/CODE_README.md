# Code for "{{TITLE}}"

This package contains the agent loop, the sandbox, the task generators, the scorer, the rule texts and tools, the
analysis programs, the preregistration files and the archived run records. The tasks themselves are in the companion
dataset package.

Two open-weight models of about 30B parameters solve the same geospatial coding tasks with the same domain rules. Only
the form of the rules changes: text in the system prompt, a tool that prints the text, or a command-line tool that
carries the rules out. A script checks every answer against a stored reference.

## What you can check without a GPU or model access

Set up Python 3.12 with the exact versions used in the sandbox image:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock.txt httpx
```

**Recompute the published statistics.** The published pass rates count a run as failed if the step or time budget
stopped it, even when its answer is right. These commands recompute the archived reports from the records in `results/`
and compare the two:

```bash
python scripts/audit_itt_strict.py --mode all --verify              # main, reminder and new-family studies
python scripts/export_p3_n_v2_public_records.py --verify-only       # authorship study
python scripts/audit_review_remediation.py --verify-only            # six-family mean, invocation counts, reuse costs
python scripts/audit_review2_remediation.py --verify-only           # reuse costs by model, order of authoring sessions
python scripts/audit_review3_remediation.py --verify-only           # main result by task type, author comparison
python scripts/audit_transit_spring_shortcut.py --verify-only       # clock-change tasks that a wrong rule solves
python scripts/audit_transit_equivalent_origins.py --verify-only    # detours around the clock-change rule
```

The analysis program that was frozen before the main study looks at the answer alone. It gives slightly different
numbers (+17.67 instead of +18.00 points for tool minus text) and the same four decisions:

```bash
python run_rq2_confirmatory.py --out-root results/rq2_confirmatory --analyze-confirmatory
```

The analysis programs of the tool-depth and third-model studies need the raw run folders, which are not in this
package. Their reports are in `results/`, and `verify.py` in the dataset package recomputes the main pass rates from
`runs.csv`.

**Run the tests.** Some tests compare files with a git branch named `main`, and some need the tasks. So make a snapshot
first, then unpack the dataset package into the places where the programs look for the tasks:

```bash
git init -q -b main . && git add -A
git -c user.name=snapshot -c user.email=snapshot@example.org commit -qm snapshot
python -B tests/test_p2a_registry.py    # checks that the reminder pool is absent, so run it before unpacking

DATASET=../{{NAME}}-dataset{{SUFFIX}}      # adjust to where you put it
for z in "$DATASET"/data/*.zip; do unzip -qo "$z" -d benchmarks; done
for z in "$DATASET"/sources/*.zip; do unzip -qo "$z" -d benchmarks/.cache; done
mkdir -p runs/rq2_v3_depth && mv benchmarks/rq2_v3_depth_formal runs/rq2_v3_depth/instances_formal

for t in tests/test_*.py; do
  [ "$t" = tests/test_p2a_registry.py ] || { python -B "$t" > test.log 2>&1 && echo "pass $t" || echo "FAIL $t"; }
done
```

Only `test_podman_sandbox.py` needs more: a running Podman or Docker, and the image built below.

**Check the reference answers** with solvers that share no code with the generators. This takes a few minutes and needs
the tasks unpacked as above. The second program also expects 18 development tasks like the ones that the tool authors
saw. They are not in the dataset, so generate them first. The generator skips places that the ledgers list as used, so
12 of the 18 will differ from the original ones:

```bash
python scripts/verify_reference_solutions_independent.py --benchmarks-root benchmarks --out reference_check_1.json
python benchmarks/gen_p3_eval.py --mode author-dev
python scripts/verify_p2b_p3_references_independent.py --benchmarks-root benchmarks --out reference_check_2.json
```

The second program reports 10 mismatches. All are flood tasks with the zone boundary issue that the dataset card lists.

## Run new experiments

Build the sandbox image. The base image tag moves over time, so install the pinned versions if you need the same
environment:

```bash
podman build -t localhost/geo-rsi-sandbox:v1 -f Containerfile .
```

`colab/serve_model_local.sh` starts the model server with the settings of the studies: vLLM on one 96 GB GPU, with
`Qwen/Qwen4-35B-A3B-FP8` or `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`. The programs named `run_rq2_*.py` then run a
study. Each has `--help`.

## Where things are

| Path | Content |
| --- | --- |
| `eval_kernel.py`, `sandbox_podman.py`, `policy.py`, `rq2_runner.py` | Agent loop, sandbox, base prompt, conditions |
| `benchmarks/` | Task generators, scorer, and the ledgers that stop a task from being used twice |
| `tools_rq2/` | Rule texts (`capsules.py`, `p2b_capsules.py`) and the tools given to the models |
| `run_*.py`, `analyze_*.py` | One runner and one analysis program per study |
| `scripts/` | Audits, exports and independent checks |
| `results/` | Archived records and reports |
| `docs/PREREG_*.md`, `docs/P3_PLAN_*.md`, `docs/RQ2_SPEC_V0.md`, `prereg/` | Preregistration files, frozen before each study, and the log of every deviation |
| `docs/ARCHITECTURE.md` | Design of the evaluation loop and the sandbox |
| `docs/GLOSSARY.md` | Plain names for all short codes (Chinese, with an English column) |
| `docs/EXPERIMENTS.md` | All results in one place (Chinese) |

| Study | Runner | Analysis | Records |
| --- | --- | --- | --- |
| Self-evolution pilot | `run_e3_stage.py`, `evolve.py` | `analyze_e3.py` | `results/e3_stage1_plan_a` |
| Main study | `run_rq2_confirmatory.py` | `analyze_rq2_confirmatory.py` | `results/rq2_confirmatory` |
| Frontier check | `run_rq2_gemini_ceiling.py` | same file | `results/rq2_gemini_ceiling` |
| Tool-use reminder study | `run_rq2_p2a.py` | `analyze_rq2_p2a.py` | `results/rq2_p2a` |
| New-family study | `run_rq2_p2b.py` | `analyze_rq2_p2b.py` | `results/p2b_pilot`, `results/rq2_p2b_confirmatory` |
| Authorship study | `run_p3_authoring.py`, `run_rq2_p3.py` | `analyze_rq2_p3.py` | `results/rq2_p3`, `results/rq2_p3_n_v2` |
| Tool-depth study | `run_rq2_v3_depth.py` | `analyze_rq2_v3_depth.py` | `results/rq2_v3_depth` |
| Third model | `run_rq2_v3_scale.py` | `analyze_rq2_v3_scale.py` | `results/rq2_v3_scale` |

## What is left out

Step-by-step transcripts of the runs, early trials that no result depends on, and internal working notes. Some frozen
files point to such notes, for example under `docs/gemini-review/` or `docs/archive/`. Those paths are not in this
package.

## Licence

MIT, see `LICENSE`. The data have their own licences, listed in the dataset package.
