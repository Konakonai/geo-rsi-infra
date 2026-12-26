#!/usr/bin/env python3
"""Check this dataset package, or score an answer. Needs Python 3.11 or later and nothing else.

    python verify.py                                  check every file, task and headline number
    python verify.py --score TASK_ID answer.json      score one answer against the stored reference

The check has four steps:
  1. every file matches SHA256SUMS;
  2. every task in data/*.zip matches its row in tasks.csv (files, prompt, reference answer);
  3. every reference answer passes the scorer, and an empty answer fails it;
  4. the headline numbers in README.md follow from runs.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from score import score_answer

ROOT = Path(__file__).resolve().parent
Row = dict[str, str]

# (label, expected value, decimals). The values are the ones in the repository's docs/EXPERIMENTS.md.
MAIN = {"inspector_only": 17.8, "text_rules": 58.8, "printed_text": 52.7, "executable_tool": 76.8}
REMINDER = {"text_rules": 73.12, "executable_tool": 46.25, "tool_plus_reminder": 70.00}
NEW_FAMILY = {"population_resampling": 13.0, "flood_extent": 23.0, "flow_accumulation": 13.0}
AUTHORSHIP = {"executable_tool": 76.25, "frontier_tool": 70.42, "frontier_text": 65.83,
              "self_refined_text": 59.17, "text_rules": 58.33, "self_compiled_tool": 42.92}
THIRD_MODEL = {"inspector_only": 80, "text_rules": 119, "executable_tool": 120}


def read_csv(name: str) -> list[Row]:
    csv.field_size_limit(1 << 24)
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_sha256(files: dict[str, bytes]) -> str:
    data = {f.removeprefix("input/"): b for f, b in files.items() if f.startswith("input/data/")}
    named = [(f, files[f]) for f in ("input/prompt.md", "hidden/truth.json")]
    named += [(f, data[f]) for f in sorted(data, key=lambda f: f.split("/"))]
    return hashlib.sha256("".join(f"{f}\0{hashlib.sha256(b).hexdigest()}\n" for f, b in named).encode()).hexdigest()


def check_files() -> list[str]:
    bad, listed = [], set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        listed.add(name)
        path = ROOT / name
        if not path.is_file():
            bad.append(f"missing file: {name}")
        elif file_sha256(path) != digest:
            bad.append(f"file differs from SHA256SUMS: {name}")
    print(f"1. files: {len(listed)} listed")
    return bad


def check_tasks(tasks: list[Row]) -> list[str]:
    bad, by_archive = [], defaultdict(list)
    for t in tasks:
        by_archive[t["archive"]].append(t)
    for archive, rows in sorted(by_archive.items()):
        with zipfile.ZipFile(ROOT / archive) as z:
            members = defaultdict(dict)
            for name in z.namelist():
                pool, case, rel = name.split("/", 2)
                members[f"{pool}/{case}"][rel] = name
            if set(members) != {t["path"] for t in rows}:
                bad.append(f"{archive}: the tasks inside differ from tasks.csv")
            for t in rows:
                files = {rel: z.read(name) for rel, name in members[t["path"]].items()}
                truth = json.loads(files["hidden/truth.json"])
                empty = dict.fromkeys(truth["answer"], None)
                if content_sha256(files) != t["content_sha256"]:
                    bad.append(f"{t['task_id']}: content hash differs")
                if files["input/prompt.md"].decode("utf-8") != t["prompt"]:
                    bad.append(f"{t['task_id']}: prompt differs from tasks.csv")
                if json.loads(t["answer_json"]) != truth["answer"]:
                    bad.append(f"{t['task_id']}: answer differs from tasks.csv")
                if not score_answer(truth, truth["answer"])["pass"] or score_answer(truth, empty)["pass"]:
                    bad.append(f"{t['task_id']}: the scorer does not accept the reference or accepts an empty answer")
    print(f"2-3. tasks: {len(tasks)} checked in {len(by_archive)} archives")
    return bad


def rate(rows: list[Row], where: Callable[[Row], bool], field: str = "passed") -> float:
    hits = [r[field] == "true" for r in rows if where(r)]
    return 100 * sum(hits) / len(hits)


def check_numbers(tasks: list[Row], runs: list[Row]) -> list[str]:
    known = {t["task_id"] for t in tasks}
    bad = [f"run without a task: {r['run_id']}" for r in runs if r["task_id"] not in known]
    study: dict[str, list[Row]] = defaultdict(list)
    for r in runs:
        if r["superseded"] == "false" and r["family"] != "out_of_scope_radiometry":
            study[r["study"]].append(r)

    got: list[tuple[str, float, float, int]] = []
    for c, v in MAIN.items():
        got.append((f"main study, {c}, % passed", rate(study["main"], lambda r: r["condition"] == c), v, 1))
    tokens: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for r in study["main"]:
        if r["condition"] in ("text_rules", "executable_tool"):
            tokens[r["task_id"], r["model"]][r["condition"]] = int(r["completion_tokens"])
    logs = [math.log(v["executable_tool"] / v["text_rules"]) for v in tokens.values()]
    got.append(("main study, output tokens, tool / text", math.exp(sum(logs) / len(logs)), 0.4782, 4))
    for c, v in REMINDER.items():
        got.append((f"reminder study, {c}, % passed", rate(study["reminder"], lambda r: r["condition"] == c), v, 2))
    for f, v in NEW_FAMILY.items():
        for field, expected in (("passed", v), *([("passed_flood_rescored", 40.0)] if f == "flood_extent" else [])):
            tool, text = (rate(study["new_family"], lambda r: r["family"] == f and r["condition"] == c, field)
                          for c in ("executable_tool", "text_rules"))
            got.append((f"new families, {f}, tool minus text, {field}", tool - text, expected, 1))
    for c, v in AUTHORSHIP.items():
        got.append((f"authorship study, {c}, % passed", rate(study["authorship"], lambda r: r["condition"] == c), v, 2))
    active = {t["task_id"] for t in tasks if t["role"] == "active"}
    deep, shallow = (rate(study["tool_depth"], lambda r: r["task_id"] in active and r["condition"] == c)
                     for c in ("deep_tool", "shallow_tool"))
    got.append(("tool-depth study, active tasks, deep minus shallow", deep - shallow, 46.09, 2))
    for c, n in THIRD_MODEL.items():
        passed = sum(r["passed"] == "true" for r in study["third_model"] if r["condition"] == c)
        got.append((f"third model, {c}, runs passed of 120", passed, n, 0))
    passed = sum(r["passed"] == "true" for r in study["frontier_check"])
    got.append(("frontier check, runs passed of 36", passed, 30, 0))

    print(f"4. numbers recomputed from {len(runs)} runs:")
    for label, value, expected, digits in got:
        ok = abs(value - expected) <= 0.5 * 10**-digits + 1e-9
        print(f"   {'ok ' if ok else 'BAD'} {label}: {value:.{digits}f} (published {expected:.{digits}f})")
        if not ok:
            bad.append(f"{label}: {value} instead of {expected}")
    return bad


def score_one(task_id: str, answer: Path) -> int:
    task = next((t for t in read_csv("tasks.csv") if t["task_id"] == task_id), None)
    if task is None:
        raise SystemExit(f"unknown task: {task_id}")
    truth = {"answer": json.loads(task["answer_json"]), "tolerance": json.loads(task["tolerance_json"])}
    result = score_answer(truth, json.loads(answer.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", nargs=2, metavar=("TASK_ID", "ANSWER_JSON"))
    args = ap.parse_args()
    if args.score:
        return score_one(args.score[0], Path(args.score[1]))
    tasks = read_csv("tasks.csv")
    bad = check_files() + check_tasks(tasks) + check_numbers(tasks, read_csv("runs.csv"))
    print("\n".join(["PROBLEMS:", *bad]) if bad else "All checks passed.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
