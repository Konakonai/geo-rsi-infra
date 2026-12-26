#!/usr/bin/env python3
"""Build the release packages. Nothing is uploaded. See release/README.md.

    python release/build_release.py --pools DIR --sources DIR --authored DIR DIR --out DIR [--anonymous]

Writes to --out:
  <name>-dataset/    the dataset package, ready to upload as one repository
  <name>-code.zip    the code package
With --anonymous both get the suffix "-anonymous" and identifying strings are replaced.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import anonymize
import croissant
import tables as T

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TITLE = "GIS rules or tools: geospatial tasks and agent runs"
EPOCH = (2026, 12, 26, 0, 0, 0)  # fixed time stamp inside the archives, so that a rebuild gives the same bytes

# Left out of the code package: working notes, early trials and scripts that no published result depends on.
CODE_EXCLUDE = [
    "release/*", "docs/archive/*", "docs/gemini-review/*", "docs/learning-notes/*", "docs/FREEHAND_NOTES.md",
    "docs/evolution_report.html", "docs/PREREG_*_draft_*", "docs/RESEARCH_PLAN.md", "docs/TOOLING_QUICKREF.md",
    "docs/README.md", "docs/BENCHMARK_AUDIT.md", "docs/DATA_LICENSES.md",
    "scripts/archive/*", "analyze_phase3.py", "eval_models.py",
    "meta_reflect.py", "report_viewer.py", "run_suite.py", "run_helium_baseline_trial.py",
    "run_deepseek1017_*.py", "policies/*", "colab/run_g4_week1_suite.sh", "colab/serve_qwen4_tunnel.sh",
    "tests/test_release.py", "tests/test_repo_guards.py", ".gitignore",
    "results/README.md", "results/m0_*", "results/e0_*", "results/e1_*", "results/e2_*", "results/e2c_*",
    "results/e3_toolkit_only/*", "results/e4_*", "results/evo_v1/*", "results/g4_proto15_*", "results/proto15_*",
    "results/rq2_t1_*", "results/helium_*", "results/deepseek1017_*",
]


def read_tree(root: Path, keep: Callable[[str], bool] = lambda _: True) -> dict[str, bytes]:
    return {rel: p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and keep(rel := p.relative_to(root).as_posix())}


def write_zip(path: Path, files: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, EPOCH)
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, files[name], compresslevel=6)


class Builder:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.suffix = "-anonymous" if args.anonymous else ""
        self.hashes: dict[str, str] = {}  # anonymous copy only: old SHA-256 -> new one, for changed task files
        self.clean: Callable[[bytes], bytes] = anonymize.Anonymizer(REPO) if args.anonymous else lambda b: b
        self.fill = {"{{TITLE}}": TITLE, "{{CITATION}}": self.citation(), "{{NAME}}": args.name,
                     "{{SUFFIX}}": self.suffix}

    def citation(self) -> str:
        if self.args.anonymous:
            return "Anonymous submission under review."
        return "The paper is in preparation. Until then, cite this dataset by its title, version and address."

    def template(self, name: str, suffix: str | None = None) -> bytes:
        text = (HERE / "templates" / name).read_text(encoding="utf-8")
        for key, value in (self.fill | ({} if suffix is None else {"{{SUFFIX}}": suffix})).items():
            text = text.replace(key, value)
        if left := re.findall(r"\{\{\w+\}\}", text):
            raise SystemExit(f"{name}: unfilled placeholders {left}")
        return text.encode("utf-8")

    def dataset(self, tree: Path) -> Path:
        out = self.args.out / f"{self.args.name}-dataset{self.suffix}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)

        pools: dict[str, dict[str, dict[str, bytes]]] = {}
        manifests: dict[str, bytes] = {}
        for pool, (_, _, digest) in T.POOLS.items():
            root = (self.args.pools / pool).resolve()
            if (got := T.tree_digest(root)) != digest:
                raise SystemExit(f"{pool}: digest {got}, expected {digest}. These are not the files used in the studies")
            pools[pool] = {}
            before: dict[str, dict[str, bytes]] = {}
            for rel, blob in read_tree(root, lambda f: f not in T.POOL_EXTRAS).items():
                case, _, inner = rel.partition("/")
                if inner:
                    before.setdefault(case, {})[inner] = blob
                else:
                    manifests[f"{pool}/{rel}"] = blob
            for case, files in before.items():
                pools[pool][case] = {f: self.clean(b) for f, b in files.items()}
                if pools[pool][case] != files:
                    self.record_hashes(files, pools[pool][case])
        if self.args.anonymous:
            manifests = anonymize.clean_tree(manifests, self.clean, self.hashes)
        tasks, runs = T.build_tasks(tree, pools), T.build_runs(tree)
        artifacts, artifact_files = T.build_artifacts(tree, self.args.authored)
        by_archive: dict[str, dict[str, bytes]] = {}
        for t in tasks:
            by_archive.setdefault(t["archive"], {}).update(
                {f"{t['path']}/{rel}": b for rel, b in pools[t["pool"]][t["case"]].items()})
        for name, files in by_archive.items():
            write_zip(out / name, files)
        write_zip(out / "data/pool_manifests.zip", manifests)
        cleaned = {k: self.clean(v) for k, v in artifact_files.items()}
        for a in artifacts:
            if cleaned[a["path"]] != artifact_files[a["path"]]:
                raise SystemExit(f"{a['path']}: a rule text or tool contains an identifying string")
        write_zip(out / "artifacts/rules_and_tools.zip", artifact_files)
        self.sources(out)

        for name, rows, fields in (("tasks.csv", tasks, T.TASK_FIELDS), ("runs.csv", runs, T.RUN_FIELDS),
                                   ("artifacts.csv", artifacts, T.ARTIFACT_FIELDS)):
            (out / name).write_bytes(self.clean(T.to_csv(rows, fields)))
        (out / "README.md").write_bytes(self.template("DATASET_README.md"))
        (out / "LICENSE.md").write_bytes(self.template("LICENSE.md"))
        shutil.copytree(HERE / "templates/licenses", out / "licenses")
        (out / "licenses/MIT.txt").write_bytes(self.clean((tree / "LICENSE").read_bytes()))
        shutil.copy(HERE / "verify.py", out / "verify.py")
        (out / "score.py").write_bytes(self.clean((tree / "benchmarks/score.py").read_bytes()))
        self.metadata(out)
        sums = [f"{T.sha256_file(p)}  {p.relative_to(out).as_posix()}\n" for p in sorted(out.rglob("*")) if p.is_file()]
        (out / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")
        return out

    def record_hashes(self, before: dict[str, bytes], after: dict[str, bytes]) -> None:
        old, new = ({f: hashlib.sha256(b).hexdigest() for f, b in files.items()} for files in (before, after))
        self.hashes |= {old[f]: new[f] for f in old if old[f] != new[f]}
        self.hashes[T.content_sha256(old)] = T.content_sha256(new)

    def sources(self, out: Path) -> None:
        osm, other = {}, {}
        for rel, blob in read_tree(self.args.sources).items():
            city, _, name = rel.partition("/")
            if name == "districts.geojson":  # not used by any task in this package
                continue
            is_osm = name == "roads.osm" or (city, name) == ("vienna", "parks.geojson")
            (osm if is_osm else other)[f"cities/{rel}"] = blob
        write_zip(out / "sources/openstreetmap_extracts.zip", osm)
        write_zip(out / "sources/other_extracts.zip", other)

    def metadata(self, out: Path) -> None:
        text = {
            "tasks.csv": "Tasks.", "runs.csv": "Agent runs.", "artifacts.csv": "Index of rule texts and tools.",
            "README.md": "Dataset card.", "LICENSE.md": "Licences and required notices.",
            "verify.py": "Checks the package and scores answers.", "score.py": "Scorer.",
            "data/pool_manifests.zip": "Generator manifest of each pool.",
            "artifacts/rules_and_tools.zip": "Rule texts and tools given to the models.",
            "sources/openstreetmap_extracts.zip": "City extracts from OpenStreetMap (ODbL 1.0).",
            "sources/other_extracts.zip": "City extracts of Sentinel-2, Copernicus DEM and WorldPop.",
        }
        titles = {f"data/{f.archive}.zip": f"Task files: {f.title.lower()}." for f in reversed(T.FAMILIES.values())}
        files = {name: ((out / name).stat().st_size, T.sha256_file(out / name), d) for name, d in (text | titles).items()}
        creator = ({"@type": "Organization", "name": "Anonymous authors"} if self.args.anonymous
                   else {"@type": "Person", "name": self.args.creator})
        author = "Anonymous" if self.args.anonymous else self.args.creator
        cite = (f"@misc{{{self.args.name.replace('-', '_')}, title = {{{TITLE}}}, author = {{{author}}}, "
                f"year = {{{self.args.date[:4]}}}, note = {{Version {self.args.version}}}}}")
        doc = croissant.build(cite_as=cite, name=self.args.name, title=TITLE, version=self.args.version, date=self.args.date,
                              base_url=self.args.dataset_url, creator=creator, files=files)
        (out / "croissant.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def code(self, tree: Path) -> Path:
        original = read_tree(tree, lambda f: not any(fnmatch.fnmatch(f, p) for p in CODE_EXCLUDE))
        # `original` is the package without anonymization, so ANONYMIZATION.md can list both versions of every file.
        original["README.md"] = self.template("CODE_README.md", suffix="")
        # The exact package versions of the sandbox image, as read from the image when the last study was frozen.
        packages = json.loads(original["prereg/v3_scale/FREEZE_MANIFEST.json"])["sandbox"]["packages"]
        original["requirements.lock.txt"] = ("\n".join(packages) + "\n").encode()
        files = dict(original)
        if self.args.anonymous:
            files = anonymize.clean_tree(original, self.clean, self.hashes)
            files["README.md"] = self.clean(self.template("CODE_README.md"))
            changed = {n: (hashlib.sha256(original[n]).hexdigest(), hashlib.sha256(files[n]).hexdigest())
                       for n in files if files[n] != original[n]}
            rows = "".join(f"| `{self.clean(n.encode()).decode()}` | `{a[:16]}` | `{b[:16]}` |\n"
                           for n, (a, b) in sorted(changed.items()))
            files["ANONYMIZATION.md"] = self.template("ANONYMIZATION.md") + rows.encode()
        top = f"{self.args.name}-code{self.suffix}"
        path = self.args.out / f"{top}.zip"
        write_zip(path, {f"{top}/{n}": b for n, b in files.items()})
        return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", type=Path, required=True, help="folder with one sub-folder per task pool")
    ap.add_argument("--sources", type=Path, required=True, help="benchmarks/.cache/cities")
    ap.add_argument("--authored", type=Path, nargs=2, required=True,
                    help="runs/rq2_p3_artifacts and runs/rq2_p3_n_v2_artifacts")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref", default="HEAD", help="commit to package (default: HEAD)")
    ap.add_argument("--anonymous", action="store_true")
    ap.add_argument("--name", default="gis-rules-or-tools")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--date", default=dt.date(*EPOCH[:3]).isoformat())
    ap.add_argument("--creator", default="Konakonai")
    ap.add_argument("--dataset-url", default="", help="address of the hosted files; makes croissant.json self-contained")
    args = ap.parse_args()

    b = Builder(args)
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "tree"
        subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "-o", f"{tmp}/tree.tar", args.ref], check=True)
        shutil.unpack_archive(f"{tmp}/tree.tar", tree, filter="data")
        dataset, code = b.dataset(tree), b.code(tree)
    print(f"dataset: {dataset}\ncode: {code}")
    if args.anonymous:
        words = anonymize.FORBIDDEN + anonymize.people(REPO)
        found = []
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(code, tmp)
            for root in (dataset, Path(tmp)):
                found += anonymize.scan(root, words)
        if found:
            print("\n".join(["Identifying strings left:", *found[:50]]))
            return 1
        print(f"no identifying strings found ({len(words)} words searched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
