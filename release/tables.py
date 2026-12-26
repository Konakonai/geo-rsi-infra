"""Build the plain tables of the dataset package from the repository's archived results.

`tasks.csv`, `runs.csv` and `artifacts.csv` use the plain names of docs/GLOSSARY.md. The internal codes stay
in separate columns, so every row can be traced back to the archived JSON records.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

Row = dict[str, Any]


class Family(NamedTuple):
    name: str
    title: str
    archive: str
    license: str
    tool: str | None


CC = "CC-BY-4.0"
ODBL = "ODbL-1.0"
S2 = "CC-BY-4.0 AND Copernicus-Sentinel-Legal-Notice"
DEM = "CC-BY-4.0 AND Copernicus-WorldDEM-30-Licence"

FAMILIES: dict[str, Family] = {
    "R": Family("satellite_radiometry", "Satellite radiometry", "satellite_radiometry", S2, "radiometry.py"),
    "R_oos": Family("out_of_scope_radiometry", "Out-of-scope radiometry", "satellite_radiometry", CC, None),
    "N": Family("road_routing", "Road routing", "road_routing", ODBL, "osm_graph.py"),
    "S": Family("transit_timetables", "Transit timetables", "transit_timetables", CC, "gtfs_service.py"),
    "P": Family("population_resampling", "Population resampling", "population_resampling", CC, "conservative_resample.py"),
    "F": Family("flood_extent", "Flood extent", "flood_extent", DEM, "gauge_datum.py"),
    "H": Family("flow_accumulation", "Flow accumulation", "flow_accumulation", DEM, "hydro_flow.py"),
    "N4": Family("precipitation_deaccumulation", "Precipitation de-accumulation",
                 "precipitation_deaccumulation", CC, "deaccumulate.py"),
    "V": Family("vector_cleaning", "Vector cleaning", "vector_cleaning", ODBL, "vector_clean.py"),
}

# pool -> (study, number of tasks, digest of all files as `sha256sum` prints them, see tree_digest).
# The digests were taken on the machine that ran the experiments, so a rebuilt pool can be checked against them.
# They leave out POOL_EXTRAS.
POOLS: dict[str, tuple[str, int, str]] = {
    "rq2_rns_confirmatory": ("main", 300, "0b7a26a314b1774a"),
    "rq2_p2a_confirmatory": ("reminder", 90, "088228535f198151"),
    "rq2_p2b_pilot": ("new_family_screening", 60, "f78736c1ba9d2580"),
    "rq2_p2b_confirmatory": ("new_family", 150, "5466894b22d970d3"),
    "rq2_p3_eval": ("authorship", 120, "3c78c1e3ceeca5ee"),
    "rq2_p3_n_v2_eval": ("authorship", 40, "74c4807e8f93740c"),
    "rq2_v3_depth_formal": ("tool_depth", 128, "1b6bcc5ea5e3da9b"),
}

# Files that later steps put next to the tasks. They are not part of the pool, so digests and packages skip them.
# The blind check of the tool-depth pool leaves this receipt; the repository has it in results/rq2_v3_depth/.
POOL_EXTRAS = {"blind_check_receipt.json"}

MODELS = {
    "qwen4": "Qwen/Qwen4-35B-A3B-FP8",
    "gemma4": "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic",
    "deepseek": "deepseek-ai/deepseek-v4.1-flash-1017-maas",
    "gemini": "gemini-4-neon",
}

CONDITIONS = {
    "a1_bare": "no_guidance",
    "a2_ksys_only": "text_rules_no_inspector",
    "a4_passive": "inspector_only",
    "a4_inspect": "inspector_only",
    "a4_decoy": "decoy_tool",
    "a5_passive_ksys": "text_rules",
    "a5_H": "text_rules",
    "a6_passive_kstdout": "printed_text",
    "a7_active": "executable_tool",
    "a7_H": "executable_tool",
    "a7_opaque": "opaque_tool",
    "a7_tf": "tool_plus_reminder",
    "a7_placebo": "tool_plus_neutral_sentence",
    "a8_active_ksys": "text_plus_tool",
    "text_F": "frontier_text",
    "tool_F": "frontier_tool",
    "tool_SelfCompile": "self_compiled_tool",
    "text_SelfRefine": "self_refined_text",
    "shallow": "shallow_tool",
    "deep": "deep_tool",
    "shallow_clear": "shallow_tool_plus_clear_rule",
}

# A run that ends this way fails, even when its last answer was right (analyze_rq2_confirmatory.py).
OVER_BUDGET = frozenset({"context_overflow", "max_steps", "wall_timeout", "no_answer", "api_error"})

TASK_FIELDS = [
    "task_id", "pool", "case", "study", "family", "family_code", "difficulty", "city", "seed", "provenance",
    "source_reference", "prompt", "answer_json", "tolerance_json", "n_answer_values", "pair_id", "role",
    "ablation_subset", "superseded", "known_issues", "license", "archive", "path", "content_sha256",
]
RUN_FIELDS = [
    "run_id", "study", "task_id", "family", "model", "model_version", "condition", "condition_code", "artifact_sha256",
    "passed", "answer_correct", "termination", "passed_flood_rescored", "n_values_ok", "n_values", "diagnosis",
    "diagnosis_label", "worst_key", "worst_deviation", "seconds", "turns", "prompt_tokens", "completion_tokens",
    "superseded", "source_file",
]
ARTIFACT_FIELDS = ["artifact_sha256", "path", "family", "form", "author", "author_model", "slot", "study", "bytes"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: Path) -> str:
    """First 16 hex digits of the sha256 over `find . -type f | LC_ALL=C sort | xargs sha256sum`.

    Files in POOL_EXTRAS are left out."""
    files = (p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    names = sorted(f"./{f}" for f in files if f not in POOL_EXTRAS)
    return hashlib.sha256("".join(f"{sha256_file(root / n)}  {n}\n" for n in names).encode()).hexdigest()[:16]


def content_sha256(files: dict[str, str]) -> str:
    """The task hash used by benchmarks/registry.py, from {path inside the task: file sha256}."""
    data = {f.removeprefix("input/"): h for f, h in files.items() if f.startswith("input/data/")}
    named = [(f, files[f]) for f in ("input/prompt.md", "hidden/truth.json")]
    named += [(f, data[f]) for f in sorted(data, key=lambda f: f.split("/"))]
    return hashlib.sha256("".join(f"{f}\0{h}\n" for f, h in named).encode("utf-8")).hexdigest()


def to_csv(rows: list[Row], fields: list[str]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fields, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    for r in rows:
        w.writerow({k: {True: "true", False: "false", None: ""}.get(v, v) if isinstance(v, bool | None) else v
                    for k, v in r.items()})
    return buf.getvalue().encode("utf-8")


# ---- tasks ----------------------------------------------------------------------------------------------------------


def known_issues(repo: Path) -> dict[tuple[str, str], list[str]]:
    """{(pool, case): [issue codes]}. The codes are explained in the dataset README."""
    out: dict[tuple[str, str], list[str]] = {}
    audit = repo / "results/transit_spring_shortcut_audit.json"
    if not audit.exists():
        raise SystemExit(f"{audit} is missing: use a commit that contains the transit spring audit (pull request 7)")
    table = read_json(audit)["task_table"]
    for study, pool in (("main_study", "rq2_rns_confirmatory"), ("authorship_study", "rq2_p3_eval")):
        for t in table[study]:
            if t["day"] == "no_clock_change":
                continue
            if t["wall_clock_offset_before_matches"]:
                out.setdefault((pool, t["case"]), []).append("transit_clock_change_shortcut")
            elif t["wall_clock_offset_after_matches"]:
                out.setdefault((pool, t["case"]), []).append("transit_clock_change_shortcut_other_reading")
    flood = read_json(repo / "results/rq2_p2b_confirmatory/p2b_f_boundary_rescore_report.json")["dem_boundary_geometry"]
    for part, pool in (("pilot_12", "rq2_p2b_pilot"), ("confirmatory_50", "rq2_p2b_confirmatory")):
        for t in flood[part]["per_case"]:
            if t["on_center_y"]:
                out.setdefault((pool, t["case"]), []).append("flood_boundary_row")
    return out


def build_tasks(repo: Path, pools: dict[str, dict[str, dict[str, bytes]]]) -> list[Row]:
    """One row per task. `pools` is {pool: {case: {path inside the task: file content}}}."""
    issues = known_issues(repo)
    anchor = read_json(repo / "results/rq2_confirmatory/anchor_subset_40.json")["by_family"]
    in_anchor = {c for cases in anchor.values() for c in cases}
    depth = {e["case"]: e for e in read_json(repo / "results/rq2_v3_depth/instances_manifest.json")["instances"]}
    rows = []
    for pool, (study, n_expected, _) in POOLS.items():
        cases = pools[pool]
        if len(cases) != n_expected:
            raise SystemExit(f"{pool}: expected {n_expected} tasks, found {len(cases)}")
        for case, files in sorted(cases.items()):
            meta, truth = json.loads(files["hidden/meta.json"]), json.loads(files["hidden/truth.json"])
            code = meta.get("rq2_family") or meta["p2b_family"]
            fam = FAMILIES[code]
            prompt = files["input/prompt.md"].decode("utf-8")
            notes = list(issues.get((pool, case), []))
            if code == "N" and meta["n_restrictions"] and "restriction" not in prompt:
                notes.append("turn_restrictions_not_in_prompt")
            pair = depth.get(case, {})
            rows.append({
                "task_id": f"{pool}/{case}", "pool": pool, "case": case, "study": study, "family": fam.name,
                "family_code": code, "difficulty": meta.get("stratum"), "city": meta["city"], "seed": meta["seed"],
                "provenance": meta["provenance"], "source_reference": meta["source_ref"], "prompt": prompt,
                "answer_json": json.dumps(truth["answer"], ensure_ascii=False, separators=(",", ":")),
                "tolerance_json": json.dumps(truth["tolerance"], separators=(",", ":")),
                "n_answer_values": sum(len(v) if isinstance(v, dict) else 1 for v in truth["answer"].values()),
                "pair_id": pair.get("pair_id"), "role": pair.get("role"),
                "ablation_subset": pool == "rq2_rns_confirmatory" and case in in_anchor,
                "superseded": pool == "rq2_p3_eval" and code == "N", "known_issues": ";".join(notes),
                "license": fam.license, "archive": f"data/{fam.archive}.zip", "path": f"{pool}/{case}",
                "content_sha256": content_sha256({f: hashlib.sha256(b).hexdigest() for f, b in files.items()}),
            })
    return rows


# ---- runs -----------------------------------------------------------------------------------------------------------


def _records(repo: Path) -> Iterator[tuple[str, str, str, str, str, str, Row]]:
    """Yield (study, pool, family code, model, condition code, source file, archived record)."""
    res = repo / "results"

    def nested(study: str, rel: str, pool: str) -> Iterator[tuple[str, str, str, str, str, str, Row]]:
        for fam, models in read_json(res / rel).items():
            for model, arms in models.items():
                for arm, cases in arms.items():
                    for rec in cases.values():
                        yield study, pool, fam, model, arm, rel, rec

    def flat(study: str, rel: str, pool: str, fam: str, model: str,
             skip: frozenset[str] = frozenset()) -> Iterator[tuple[str, str, str, str, str, str, Row]]:
        for arm, cases in read_json(res / rel).items():
            if arm not in skip:
                for rec in cases.values():
                    yield study, pool, fam, model, arm, rel, rec

    core = frozenset({"a4_passive", "a5_passive_ksys", "a6_passive_kstdout", "a7_active"})
    for model in ("qwen4", "gemma4"):
        for fam in "RNS":
            base = f"rq2_confirmatory/{model}/{fam}"
            yield from flat("main", f"{base}/rq2_records.json", "rq2_rns_confirmatory", fam, model)
            # The second file repeats the four core conditions and adds five more on the 120-task subset.
            yield from flat("main", f"{base}/rq2_anchors_records.json", "rq2_rns_confirmatory", fam, model, core)
        for fam in ("R", "R_oos"):
            yield from flat("reminder", f"rq2_p2a/{model}/{fam}/rq2_records.json", "rq2_p2a_confirmatory", fam, model)
    yield from nested("new_family_screening", "p2b_pilot/p2b_pilot_public_records.json", "rq2_p2b_pilot")
    yield from nested("new_family", "rq2_p2b_confirmatory/p2b_confirmatory_public_records.json", "rq2_p2b_confirmatory")
    yield from nested("authorship", "rq2_p3/p3_public_records.json", "rq2_p3_eval")
    yield from nested("authorship", "rq2_p3_n_v2/p3_n_v2_public_records.json", "rq2_p3_n_v2_eval")
    for fam in "RNS":
        yield from flat("third_model", f"rq2_v3_scale/records_{fam}.json", "rq2_rns_confirmatory", fam, "deepseek")
    for rec in read_json(res / "rq2_v3_depth/records.json"):
        yield ("tool_depth", "rq2_v3_depth_formal", rec["family"], rec["profile"], rec["arm"],
               "rq2_v3_depth/records.json", rec)
    for rec in read_json(res / "rq2_gemini_ceiling/bare36_summary.json")["per_case"]:
        yield ("frontier_check", "rq2_rns_confirmatory", rec["family"], "gemini", "a1_bare",
               "rq2_gemini_ceiling/bare36_summary.json", {"case": rec["case"], **rec["gemini4_neon"]})


def build_runs(repo: Path) -> list[Row]:
    flood = read_json(repo / "results/rq2_p2b_confirmatory/p2b_f_boundary_rescore_report.json")["sanitized_per_run_outcomes"]
    rescored = {(study, r["profile"], r["arm"], r["case"]): r["disjoint_5way"]
                for study, part in (("new_family_screening", "pilot_72"), ("new_family", "confirmatory_500"))
                for r in flood[part]}
    rows = []
    for study, pool, fam, model, arm, src, rec in _records(repo):
        in_budget = rec["termination"] not in OVER_BUDGET
        alt = rescored.get((study, model, arm, rec["case"])) if fam == "F" else None
        superseded = pool == "rq2_p3_eval" and fam == "N"
        rows.append({
            "run_id": f"{study}/{pool}/{rec['case']}/{model}/{arm}", "study": study, "task_id": f"{pool}/{rec['case']}",
            "family": FAMILIES[fam].name, "model": model, "model_version": MODELS[model],
            "condition": CONDITIONS[arm], "condition_code": arm,
            "artifact_sha256": rec.get("artifact_sha256"),
            "passed": bool(rec["pass"]) and in_budget, "answer_correct": bool(rec["pass"]),
            "termination": rec["termination"],
            "passed_flood_rescored": None if alt is None else bool(alt) and in_budget,
            "n_values_ok": rec.get("n_ok"), "n_values": rec.get("n"),
            "diagnosis": rec.get("diagnosis_state"), "diagnosis_label": rec.get("label"),
            "worst_key": rec.get("worst_key"), "worst_deviation": rec.get("worst_norm_dev"),
            "seconds": rec.get("seconds"), "turns": rec.get("llm_turns"),
            "prompt_tokens": rec.get("prompt_tokens"), "completion_tokens": rec.get("completion_tokens"),
            "superseded": superseded, "source_file": f"results/{src}",
        })
    ids = [r["run_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("run ids are not unique")
    return rows


# ---- rule texts and tools -------------------------------------------------------------------------------------------


def build_artifacts(repo: Path, authored: list[Path]) -> tuple[list[Row], dict[str, bytes]]:
    """Reference texts and tools from the repository plus the model-written ones. Returns (rows, {path: content}).

    `authored` lists the two authoring output folders (runs/rq2_p3_artifacts and runs/rq2_p3_n_v2_artifacts).
    """
    script = ("import json; from tools_rq2.capsules import CAPSULES as a; "
              "from tools_rq2.p2b_capsules import P2B_CAPSULES as b; print(json.dumps({**a, **b}))")
    texts = json.loads(subprocess.run([sys.executable, "-B", "-c", script], cwd=repo, check=True, capture_output=True).stdout)

    rows: list[Row] = []
    files: dict[str, bytes] = {}

    def add(path: str, blob: bytes, **kw: Any) -> None:
        files[path] = blob
        rows.append({"artifact_sha256": hashlib.sha256(blob).hexdigest(), "path": path, "bytes": len(blob),
                     "author_model": None, "slot": None, "study": None} | kw)

    for code, fam in FAMILIES.items():
        if code in texts:
            add(f"reference/{fam.name}/rules.txt", texts[code].encode("utf-8"), family=fam.name, form="text",
                author="reference")
        if fam.tool:
            add(f"reference/{fam.name}/{fam.tool}", (repo / "tools_rq2" / fam.tool).read_bytes(), family=fam.name,
                form="tool", author="reference")
    for depth in ("deep", "shallow"):
        for p in sorted((repo / "tools_rq2" / depth).glob("*.py")):
            code = "N" if p.name == "osm_graph.py" else "S"
            add(f"tool_depth/{FAMILIES[code].name}/{depth}_{p.name}", p.read_bytes(), family=FAMILIES[code].name,
                form="tool", author=f"reference_{depth}", study="tool_depth")

    groups = {"frontier": ("frontier", {"text_F_capsule.txt": "text", "tool_F_artifact.py": "tool"}),
              "tool_SelfCompile": ("self_compiled", {"artifact.py": "tool"}),
              "text_SelfRefine": ("self_refined", {"capsule.txt": "text"})}
    for root, study in zip(authored, ("authorship", "authorship_road_redo"), strict=True):
        for group, (author, names) in groups.items():
            for p in sorted((root / group).rglob("art_*/*")):
                if p.name not in names or not p.parent.name.startswith("art_"):
                    continue
                parts = p.relative_to(root / group).parts  # [model/]family/slot/file
                model = parts[0] if len(parts) == 4 else "gemini"
                fam = FAMILIES[parts[-3]].name
                name = f"{study}/{fam}/{author}/{model}_{parts[-2]}_{names[p.name]}{p.suffix}"
                add(name, p.read_bytes(), family=fam, form=names[p.name], author=author, author_model=MODELS[model],
                    slot=parts[-2], study=study)
    return rows, files
