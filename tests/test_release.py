#!/usr/bin/env python3
"""Tests of the release scripts in release/. They need only the standard library and the tracked results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "release"), str(REPO / "benchmarks")]

import anonymize  # noqa: E402
import build_release  # noqa: E402
import croissant  # noqa: E402
import tables  # noqa: E402
import verify  # noqa: E402
from benchmarks.registry import compute_instance_content_sha256  # noqa: E402


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


class TestTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runs = tables.build_runs(REPO)

    def test_published_numbers_follow_from_the_runs(self) -> None:
        self.assertEqual(len(self.runs), 8672)
        depth = json.loads((REPO / "results/rq2_v3_depth/instances_manifest.json").read_text(encoding="utf-8"))
        role = {f"rq2_v3_depth_formal/{e['case']}": e["role"] for e in depth["instances"]}
        tasks = [{"task_id": t, "role": role.get(t, "")} for t in {r["task_id"] for r in self.runs}]
        text = tables.to_csv(self.runs, tables.RUN_FIELDS).decode("utf-8")
        out, sys.stdout = sys.stdout, io.StringIO()
        try:
            problems = verify.check_numbers(tasks, list(csv.DictReader(io.StringIO(text))))
        finally:
            sys.stdout = out
        self.assertEqual(problems, [])

    def test_a_run_over_budget_never_passes(self) -> None:
        over = [r for r in self.runs if r["termination"] in tables.OVER_BUDGET]
        self.assertTrue(any(r["answer_correct"] for r in over))
        self.assertFalse(any(r["passed"] or r["passed_flood_rescored"] for r in over))

    def test_task_hash_agrees_with_the_registry(self) -> None:
        files = {"input/prompt.md": b"p", "hidden/truth.json": b"{}", "hidden/meta.json": b"{}",
                 "input/data/a/b.txt": b"1", "input/data/a.txt": b"2", "input/data/a-c/z": b"3"}
        with tempfile.TemporaryDirectory() as tmp:
            for name, blob in files.items():
                path = Path(tmp) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
            expected = compute_instance_content_sha256(Path(tmp))
        self.assertEqual(tables.content_sha256({f: sha(b) for f, b in files.items()}), expected)
        self.assertEqual(verify.content_sha256(files), expected)


class TestPackages(unittest.TestCase):
    def test_receipt_of_the_blind_check_is_not_part_of_a_pool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp)
            (pool / "manifest.json").write_text("{}")
            before = tables.tree_digest(pool)
            (pool / "blind_check_receipt.json").write_text("{}")
            self.assertEqual(tables.tree_digest(pool), before)
            (pool / "other.json").write_text("{}")
            self.assertNotEqual(tables.tree_digest(pool), before)

    def test_anonymization_table_lists_every_changed_file_with_the_right_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree"
            for name, text in {
                "README.md": "the repository's own page",
                "a.py": "# by konakonai\n",
                "same.txt": "same\n",
                "prereg/v3_scale/FREEZE_MANIFEST.json": json.dumps({"sandbox": {"packages": ["numpy==2.0.0"]}}),
            }.items():
                (tree / name).parent.mkdir(parents=True, exist_ok=True)
                (tree / name).write_text(text, encoding="utf-8")
            packages = {}
            for anonymous in (False, True):
                args = argparse.Namespace(anonymous=anonymous, name="x", out=Path(tmp))
                with zipfile.ZipFile(build_release.Builder(args).code(tree)) as z:
                    packages[anonymous] = {n.partition("/")[2]: z.read(n) for n in z.namelist()}
        table = packages[True].pop("ANONYMIZATION.md").decode("utf-8")
        listed = {m[1]: (m[2], m[3]) for m in re.finditer(r"^\| `(.+)` \| `(\w{16})` \| `(\w{16})` \|$", table, re.M)}
        expected = {n: (sha(packages[False][n])[:16], sha(b)[:16]) for n, b in packages[True].items()
                    if b != packages[False][n]}
        self.assertEqual(listed, expected)
        self.assertEqual(set(listed), {"README.md", "a.py"})


class TestCroissant(unittest.TestCase):
    def test_fields_that_neurips_asks_for(self) -> None:
        doc = croissant.build(name="x", title="X", version="1", date="2026-01-01", base_url="https://h.org/x/",
                              creator={"@type": "Person", "name": "n"}, cite_as="c",
                              files={"tasks.csv": (1, "0" * 64, "Tasks.")})
        for key in ("dataLimitations", "dataBiases", "personalSensitiveInformation", "dataUseCases",
                    "dataSocialImpact", "hasSyntheticData"):
            self.assertIn(f"rai:{key}", doc)
        self.assertTrue(doc["prov:wasDerivedFrom"] and doc["prov:wasGeneratedBy"] and doc["license"])
        self.assertEqual(doc["distribution"][0]["contentUrl"], "https://h.org/x/tasks.csv")


class TestAnonymize(unittest.TestCase):
    def test_identifying_strings_are_replaced(self) -> None:
        clean = anonymize.Anonymizer(REPO)
        head = anonymize.git(REPO, "rev-parse", "HEAD").strip()
        dirty = (f"https://github.com/Konakonai/geo-rsi-infra at {head[:9]} from /home/lilya/Code/mine/geo-rsi-infra, "
                 "GEO_RSI_API_KEY, https://claude.ai/artifact/abc) projects/123456789/x node 1234567")
        text = clean(dirty.encode()).decode()
        self.assertIn("https://github.com/anonymous/anon-gis-repo at ", text)
        self.assertIn("/home/user/anon-gis-repo, ANON_GIS_API_KEY, [link removed]) projects/000000000000/x", text)
        self.assertTrue(text.endswith("node 1234567"))
        if any(c in "abcdef" for c in head[:7]):
            self.assertRegex(text, r"at commit#\d+ from")

    def test_cited_hashes_follow_the_changes(self) -> None:
        a = b"by konakonai"
        report = {"code": sha(a), "short": sha(a)[:12], "é": 1}
        report["report_sha256"] = sha(json.dumps(report, sort_keys=True, ensure_ascii=False).encode())
        files = {"a.py": a, "r.json": json.dumps(report, ensure_ascii=False).encode(), "same.txt": b"same"}
        files["top.md"] = f"{sha(files['r.json'])} {report['report_sha256']} {sha(files['same.txt'])}".encode()
        out = anonymize.clean_tree(files, anonymize.Anonymizer(REPO), {})
        new = json.loads(out["r.json"])
        self.assertEqual((new["code"], new["short"]), (sha(out["a.py"]), sha(out["a.py"])[:12]))
        digest = new.pop("report_sha256")
        self.assertEqual(digest, sha(json.dumps(new, sort_keys=True, ensure_ascii=False).encode()))
        self.assertEqual(out["top.md"].decode(), f"{sha(out['r.json'])} {digest} {sha(files['same.txt'])}")

    def test_scan_looks_inside_archives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(Path(tmp) / "x.zip", "w") as z:
                z.writestr("ok.txt", "fine")
                z.writestr("bad.txt", "made by KonaKonai")
            found = anonymize.scan(Path(tmp), anonymize.FORBIDDEN)
        self.assertEqual(found, ["x.zip!bad.txt: 'konakonai'"])

    def test_release_files_name_nobody(self) -> None:
        words = [w for w in anonymize.people(REPO) if w != "konakonai"]
        for path in (REPO / "release").rglob("*"):
            if path.is_file() and path.suffix != ".pyc":
                text = path.read_text(encoding="utf-8").lower()
                self.assertEqual([w[:2] for w in words if w in text], [], path)


if __name__ == "__main__":
    unittest.main()
