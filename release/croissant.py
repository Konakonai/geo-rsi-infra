"""Croissant 1.1 metadata (with the Responsible AI and provenance fields) for the dataset package."""

from __future__ import annotations

from typing import Any

import tables as T

Json = dict[str, Any]

CONTEXT: Json = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "arrayShape": "cr:arrayShape",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "containedIn": "cr:containedIn",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "prov": "http://www.w3.org/ns/prov#",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "description": {"@container": "@language"},
    "equivalentProperty": "cr:equivalentProperty",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileProperty": "cr:fileProperty",
    "fileObject": "cr:fileObject",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isArray": "cr:isArray",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "name": {"@container": "@language"},
    "parentField": "cr:parentField",
    "path": "cr:path",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "samplingRate": "cr:samplingRate",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
}

LICENSES = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/",
    "MIT": "https://opensource.org/license/mit",
    "Sentinel": "https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice",
    "WorldDEM-30": "https://docs.sentinel-hub.com/api/latest/static/files/data/dem/resources/license/"
                   "License-COPDEM-30.pdf",
}

TYPES = {bool: "sc:Boolean", int: "sc:Integer", float: "sc:Float", str: "sc:Text"}

# {column: (type, description)}
TASK_COLUMNS: dict[str, tuple[type, str]] = {
    "task_id": (str, "Unique id: pool, slash, case."),
    "pool": (str, "Task pool. Case names repeat between pools, so always use task_id to join."),
    "case": (str, "Name of the task inside its pool."),
    "study": (str, "Study for which the pool was made."),
    "family": (str, "Task family."),
    "family_code": (str, "Short family code used in the archived records and in the code."),
    "difficulty": (str, "Difficulty stratum (h0 to h3, or empty). The meaning depends on the family."),
    "city": (str, "City the task is set in."),
    "seed": (int, "Seed of the task generator."),
    "provenance": (str, "Which parts of the input are real and which are generated."),
    "source_reference": (str, "Specification or documentation the task is based on."),
    "prompt": (str, "Task text given to the agent."),
    "answer_json": (str, "Reference answer, as JSON."),
    "tolerance_json": (str, "Tolerance used by the scorer, as JSON."),
    "n_answer_values": (int, "Number of values in the reference answer. All must be right to pass."),
    "pair_id": (str, "Tool-depth study only: id of the matched pair."),
    "role": (str, "Tool-depth study only: 'active' if the known wrong methods fail, 'twin' if they do not matter."),
    "ablation_subset": (bool, "True for the 120 main-study tasks that were run under all nine conditions."),
    "superseded": (bool, "True for the 40 road tasks of the authorship study that a corrected pool replaced."),
    "known_issues": (str, "Known issues, separated by semicolons. The README explains the codes."),
    "license": (str, "Licence of the task files, as an SPDX-style expression."),
    "archive": (str, "Archive that holds the task files."),
    "path": (str, "Folder of the task inside the archive."),
    "content_sha256": (str, "Hash over prompt, reference answer and input files, defined in verify.py."),
}
RUN_COLUMNS: dict[str, tuple[type, str]] = {
    "run_id": (str, "Unique id: study, pool, case, model, condition code."),
    "study": (str, "Study the run belongs to."),
    "task_id": (str, "Task that was solved."),
    "family": (str, "Task family."),
    "model": (str, "Short model name."),
    "model_version": (str, "Exact model name."),
    "condition": (str, "How the domain rules were given to the model."),
    "condition_code": (str, "Code of the condition in the archived records."),
    "artifact_sha256": (str, "Authorship study only: hash of the rule text or tool used, see artifacts.csv."),
    "passed": (bool, "Primary score: the answer is right and neither the step nor the time budget stopped the run."),
    "answer_correct": (bool, "The answer is right, whether or not the run stayed within its budget."),
    "termination": (str, "How the run ended."),
    "passed_flood_rescored": (bool, "Flood tasks only: post hoc score that also accepts other ways to assign a row "
                                    "of grid cells lying exactly on a zone boundary."),
    "n_values_ok": (int, "Number of answer values within tolerance."),
    "n_values": (int, "Number of answer values."),
    "diagnosis": (str, "Automatic diagnosis of the answer."),
    "diagnosis_label": (str, "Known mistake that the answer matches, if any."),
    "worst_key": (str, "Answer value with the largest error."),
    "worst_deviation": (float, "Largest error, in multiples of the tolerance."),
    "seconds": (float, "Wall-clock time of the run. The budget of 900 s (1,800 s in the frontier check) is checked at "
                "the start of each step, so a run can last longer."),
    "turns": (int, "Number of model calls."),
    "prompt_tokens": (int, "Input tokens, summed over all calls."),
    "completion_tokens": (int, "Output tokens, summed over all calls."),
    "superseded": (bool, "True for runs on the 40 superseded road tasks."),
    "source_file": (str, "Archived record file in the code repository."),
}
ARTIFACT_COLUMNS: dict[str, tuple[type, str]] = {
    "artifact_sha256": (str, "Hash of the file. Two model-written tools are empty files and share one hash."),
    "path": (str, "Path inside artifacts/rules_and_tools.zip."),
    "family": (str, "Task family."),
    "form": (str, "text or tool."),
    "author": (str, "reference, reference_deep, reference_shallow, frontier, self_compiled or self_refined."),
    "author_model": (str, "Model that wrote the file. Empty for the reference versions."),
    "slot": (str, "Authoring repetition."),
    "study": (str, "Study the file was written for. Empty for the reference versions."),
    "bytes": (int, "File size."),
}

SYNTHETIC = (
    "Fully synthetic: transit timetables, the Landsat scenes, the airborne images of the out-of-scope tasks, and "
    "precipitation. Partly synthetic: Sentinel-2 pixels are real, but acquisition dates, processing baselines, "
    "duplicate scenes and cloud masks are rewritten to follow the official specification; flood tasks use real "
    "elevation with generated height-reference grids, rivers, gauges and buildings; flow-accumulation tasks use a "
    "generated valley with real terrain texture; population tasks use real counts with generated zones and "
    "no-data strips; vector-cleaning tasks use real park outlines for Vienna only, and generated outlines for the "
    "other three cities. Road networks are real; the easier road tasks have the turn restrictions removed. "
    "Rule texts and tools were drafted by language models."
)
RAI: Json = {
    "rai:dataLimitations": (
        "The tasks cover four cities (Vienna, Berlin, Helsinki, Melbourne) and nine task families, all with numeric "
        "answers. They do not cover map design, open-ended analysis or tasks with several valid methods. Known "
        "issues are marked in the column known_issues: in 54 flood tasks a zone boundary runs exactly through a row "
        "of grid cells and the prompt does not say which side owns it; 20 transit tasks on spring clock-change days "
        "can be solved with a wrong time rule; 148 road tasks have data with turn restrictions that the task prompt "
        "does not mention, so a model without the rule texts or tools has to notice them itself. Reference answers "
        "were computed by the authors' programs and checked by separately written ones, not by "
        "field measurement. The runs come from two open-weight models of similar size, plus one much larger hosted "
        "model and one frontier model on subsets, so they do not show what model size does. Do not use the reference "
        "answers for training if you want to use the tasks for evaluation."
    ),
    "rai:dataBiases": (
        "Three of the four cities are in Europe and all are in high-income countries with well-mapped open data. "
        "Results may not carry over to places with sparse OpenStreetMap coverage or other data standards. Prompts are "
        "in English only. Tasks were selected so that common mistakes change the answer, so error rates are higher "
        "than on arbitrary tasks of the same kind."
    ),
    "rai:personalSensitiveInformation": (
        "None. The population raster holds modelled counts per 100 m cell, not records of persons. The OpenStreetMap "
        "extracts carry no user names or user ids. The buildings are generated."
    ),
    "rai:dataUseCases": (
        "Evaluating language-model agents that write and run code on geospatial data; comparing ways to give an agent "
        "domain rules (text, printed text, executable tool); studying failure modes and token cost from the run "
        "records. Not suited for training followed by evaluation on the same tasks, for ranking models on general GIS "
        "skill, or for real decisions about floods, routing or population: many inputs are altered or generated."
    ),
    "rai:dataSocialImpact": (
        "The data can help make agents that process geospatial data more reliable. The main risk is misreading altered "
        "or generated inputs as real observations, for example treating the flood extents as hazard maps. Every task "
        "therefore states in its metadata which parts are real. A public task bank can also leak into training data; "
        "task ids and hashes are given so that contamination can be checked."
    ),
    "rai:hasSyntheticData": True,
    "rai:dataCollection": (
        "Public data for four city extracts were downloaded once in December 2026. Seeded generators then cut windows "
        "from them, altered or added inputs as listed under provenance, and computed the reference answers. The run "
        "records are the archived output of the evaluation program."
    ),
    "rai:dataPreprocessingProtocol": SYNTHETIC,
}


def _source(url: str, label: str, lic: str, publisher: str) -> Json:
    return {"@id": url, "prov:label": label, "sc:license": LICENSES[lic],
            "prov:wasAttributedTo": {"@type": "prov:Organization", "prov:label": publisher}}


DERIVED_FROM = [
    _source("https://dataspace.copernicus.eu/data-collections/sentinel-data/sentinel-2",
            "Sentinel-2 Level-2A, four scenes from 2025", "Sentinel", "European Union, Copernicus programme / ESA"),
    _source("https://doi.org/10.5270/ESA-c5d3d65", "Copernicus DEM GLO-30", "WorldDEM-30",
            "European Union, Copernicus programme / ESA"),
    _source("https://doi.org/10.5258/SOTON/WP00684", "WorldPop constrained population counts 2020, 100 m",
            "CC-BY-4.0", "WorldPop, University of Southampton"),
    _source("https://www.openstreetmap.org", "OpenStreetMap road networks, and parks for Vienna (December 2026)",
            "ODbL-1.0", "OpenStreetMap contributors"),
]


def _activity(kind: str, label: str, description: str, *agents: tuple[str, str]) -> Json:
    wikidata = {"collection": "Q4929239", "preprocessing": "Q5227332", "annotation": "Q109719325", "review": "Q3306762"}
    return {"@type": "prov:Activity", "prov:type": {"@id": f"https://www.wikidata.org/wiki/{wikidata[kind]}"},
            "prov:label": label, "sc:description": description,
            "prov:wasAttributedTo": [{"@type": f"prov:{t}", "prov:label": n} for t, n in agents]}


def generated_by() -> list[Json]:
    return [
        _activity("collection", "Collection of public source data",
                  "City extracts of Sentinel-2, Copernicus DEM, WorldPop and OpenStreetMap were downloaded in "
                  "December 2026.", ("Person", "Dataset authors")),
        _activity("preprocessing", "Task generation",
                  "Seeded programs cut windows from the extracts, altered or generated inputs, and computed reference "
                  "answers and the answers that common mistakes would give. " + SYNTHETIC,
                  ("Person", "Dataset authors"), ("SoftwareAgent", "Task generators in the code package")),
        _activity("annotation", "Rule texts and tools",
                  "The researchers set the direction, a language model drafted the reference texts and tools, and the "
                  "researchers reviewed them. Other versions were written by the evaluated models and by "
                  "gemini-4-neon without human edits.",
                  ("Person", "Dataset authors"), ("SoftwareAgent", "Language models named in artifacts.csv")),
        _activity("review", "Checks of the reference answers",
                  "Separately written programs recomputed the reference answers. A script scored every run. No model "
                  "graded another model.", ("Person", "Dataset authors"), ("SoftwareAgent", "Scorer (score.py)")),
    ]


def _record_set(name: str, file_id: str, description: str, columns: dict[str, tuple[type, str]], key: str,
                references: dict[str, str] | None = None) -> Json:
    fields = []
    for col, (typ, text) in columns.items():
        field: Json = {"@type": "cr:Field", "@id": f"{name}/{col}", "name": col, "description": text,
                       "dataType": TYPES[typ], "source": {"fileObject": {"@id": file_id}, "extract": {"column": col}}}
        if references and col in references:
            field["references"] = {"field": {"@id": references[col]}}
        fields.append(field)
    return {"@type": "cr:RecordSet", "@id": name, "name": name, "description": description,
            "key": {"@id": f"{name}/{key}"}, "field": fields}


def build(*, name: str, title: str, version: str, date: str, base_url: str, creator: Json, cite_as: str,
          files: dict[str, tuple[int, str, str]]) -> Json:
    """`files` is {path: (size in bytes, sha256, description)}. An empty base_url gives relative content URLs."""
    mime = {"csv": "text/csv", "zip": "application/zip", "md": "text/markdown", "py": "text/x-python"}
    distribution: list[Json] = []
    for path, (size, digest, text) in files.items():
        distribution.append({"@type": "cr:FileObject", "@id": path, "name": path.replace("/", "_"), "description": text,
                             "contentUrl": f"{base_url.rstrip('/')}/{path}" if base_url else path,
                             "contentSize": f"{size} B", "encodingFormat": mime.get(path.rsplit(".", 1)[-1], "text/plain"),
                             "sha256": digest})
    for archive in sorted({f.archive for f in T.FAMILIES.values()}):
        zip_id = f"data/{archive}.zip"
        for part, pattern, text in (("prompts", "*/input/prompt.md", "Task texts."),
                                    ("references", "*/hidden/truth.json", "Reference answers and tolerances.")):
            distribution.append({"@type": "cr:FileSet", "@id": f"{archive}-{part}", "name": f"{archive}-{part}",
                                 "description": text, "containedIn": {"@id": zip_id}, "includes": f"*{pattern[1:]}",
                                 "encodingFormat": "text/markdown" if part == "prompts" else "application/json"})
    return {
        "@context": CONTEXT,
        "@type": "sc:Dataset",
        "conformsTo": ["http://mlcommons.org/croissant/1.1", "http://mlcommons.org/croissant/RAI/1.0"],
        "name": name,
        "alternateName": title,
        "description": (
            "888 geospatial coding tasks with exact numeric reference answers, and 8,672 scored agent runs. The studies "
            "compare giving a language-model agent the same domain rules as text or as a tool it can run. Task "
            "families: satellite radiometry, road routing, transit timetables, population resampling, flood extent, "
            "flow accumulation, and two families that were only screened."),
        "url": base_url or "https://example.org/replace-with-the-dataset-url",
        "version": version,
        "datePublished": date,
        "license": [LICENSES["CC-BY-4.0"], LICENSES["ODbL-1.0"], LICENSES["Sentinel"], LICENSES["WorldDEM-30"],
                    LICENSES["MIT"]],
        "creator": creator,
        "citeAs": cite_as,
        "keywords": ["geospatial", "GIS", "language-model agents", "tool use", "benchmark", "evaluation"],
        "isLiveDataset": False,
        **RAI,
        "prov:wasDerivedFrom": DERIVED_FROM,
        "prov:wasGeneratedBy": generated_by(),
        "distribution": distribution,
        "recordSet": [
            _record_set("tasks", "tasks.csv", "One row per task, with prompt, reference answer and provenance.",
                        TASK_COLUMNS, "task_id"),
            _record_set("runs", "runs.csv", "One row per scored agent run.", RUN_COLUMNS, "run_id",
                        {"task_id": "tasks/task_id"}),
            _record_set("artifacts", "artifacts.csv", "One row per rule text or tool.", ARTIFACT_COLUMNS, "path"),
        ],
    }


assert list(TASK_COLUMNS) == T.TASK_FIELDS and list(RUN_COLUMNS) == T.RUN_FIELDS
assert list(ARTIFACT_COLUMNS) == T.ARTIFACT_FIELDS
