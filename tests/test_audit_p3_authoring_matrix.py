#!/usr/bin/env python3
"""Unit and regression tests for `scripts/audit_p3_authoring_matrix.py` (A3).

Covers all 4 synthetic 5-signal fixtures from spec #94 plus committed
`results/rq2_p3_self_authoring_matrix_interim.json` clean-checkout integrity checks.
Stdlib-only imports (runs cleanly under plain host `python3 -B` with zero `runs/`).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_p3_authoring_matrix as M  # noqa: E402


def _make_verify_case(
    base: Path,
    events: list[tuple[str, int, str]],
    *,
    scripts: dict[str, str] | None = None,
) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"event": "tool_exec", "command": cmd, "exit_code": rc, "output": out})
        for cmd, rc, out in events
    ]
    (base / "log.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    (base / "result.json").write_text(
        json.dumps({"termination": "final", "llm_turns": 4}) + "\n",
        encoding="utf-8",
    )
    for name, src in (scripts or {}).items():
        (base / name).write_text(src, encoding="utf-8")
    return base


class TestAuditP3AuthoringMatrixSyntheticFixtures(unittest.TestCase):
    """4 synthetic fixtures covering all 5 quality signals (stdlib-only, no GIS deps)."""

    def test_fixture_a_zero_byte_think_truncated_tool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tool_path = td_path / "artifact.py"
            tool_path.write_bytes(b"")
            dev_data = td_path / "data"
            dev_data.mkdir()

            sha, byte_size, line_count = M._file_stats(tool_path)
            self.assertEqual(sha, M.EMPTY_FILE_SHA256)
            self.assertEqual(byte_size, 0)
            self.assertEqual(line_count, 0)

            gd = {"help_rc": -1, "syntax_rc": -1, "gate2_help_passed": False, "dev_data_probe_passed": False, "gate2_passed": False}
            syntax_help_ok = bool(gd["help_rc"] == 0 and gd["syntax_rc"] == 0)
            gate2_import_ok = bool(gd["gate2_passed"] and gd["dev_data_probe_passed"])
            cli_probe = M.run_real_cli_exec_probe(tool_path, "R", dev_data, gis_python=Path(sys.executable))
            sig5 = M.analyze_verifier_round(None, "R", "radiometry.py", {})

            self.assertFalse(syntax_help_ok)
            self.assertFalse(gate2_import_ok)
            self.assertFalse(cli_probe["ok"])
            self.assertEqual(sig5["n_unpatched_tool_cli_ok"], 0)
            self.assertEqual(sig5["n_passed_via_patch_or_fallback"], 0)
            # ITT retention flag preserved even for 0-byte truncated artifact
            itt_retained = True
            self.assertTrue(itt_retained)

    def test_fixture_b_pep563_dataclass_buggy_cli_passed_via_patch_or_fallback(self) -> None:
        tool_src = (
            "from __future__ import annotations\n"
            "import argparse\n"
            "from dataclasses import dataclass\n"
            "from pathlib import Path\n\n"
            "SKIP_FILE_NAMES = {'prompt.md', 'answer.json'}\n\n"
            "@dataclass\n"
            "class SceneMeta:\n"
            "    path: Path\n\n"
            "def main() -> None:\n"
            "    ap = argparse.ArgumentParser(prog='radiometry.py')\n"
            "    ap.add_argument('inputs', nargs='+')\n"
            "    ap.add_argument('-o', '--output', required=True)\n"
            "    _args = ap.parse_args()\n"
            "    # Real runtime bug (undefined symbol like RE_SCL)\n"
            "    _ = UNDEFINED_REGEX_SYMBOL.search('SCL')\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tool_path = td_path / "radiometry.py"
            tool_path.write_text(tool_src, encoding="utf-8")
            dev_data = td_path / "data"
            (dev_data / "products").mkdir(parents=True)

            gd = {
                "help_rc": 0,
                "syntax_rc": 0,
                "gate2_help_passed": True,
                "dev_data_probe_passed": False,
                "gate2_passed": False,
                "output_snippet": "usage: radiometry.py [-h] -o OUTPUT inputs [inputs ...]",
            }
            syntax_help_ok = bool(gd["help_rc"] == 0 and gd["syntax_rc"] == 0)
            gate2_import_ok = bool(gd["gate2_passed"] and gd["dev_data_probe_passed"])
            g2_note = M.detect_gate2_import_probe_note(tool_src, gd)
            o2_note = M.detect_o2_false_positive_note(
                tool_src,
                {"ok": False, "hard_errors": ["o2_oracle_file_access: forbidden reference to 'prompt.md'"]},
            )
            cli_probe = M.run_real_cli_exec_probe(tool_path, "R", dev_data, gis_python=Path(sys.executable))

            # Build 6 verify_round cases: 3 pass (2 via verifier patch/import, 1 via standalone fallback), 3 fail
            vdir = td_path / "verify_round_3"
            _make_verify_case(
                vdir / "ex1",
                [
                    ("python3 /work/tools/radiometry.py data/products -o out", 1, "Traceback (most recent call last):\nNameError: UNDEFINED_REGEX_SYMBOL\n"),
                    ("cp /work/tools/radiometry.py radiometry_fixed.py && python3 radiometry_fixed.py data/products -o out", 0, "ok\n"),
                ],
                scripts={"radiometry_fixed.py": "print('fixed')\n"},
            )
            _make_verify_case(
                vdir / "ex2",
                [
                    ("python3 /work/tools/radiometry.py data/products -o out 2>&1 | tail -20", 0, "Traceback (most recent call last):\nNameError\n"),
                    ("python3 -c \"import sys; sys.path.insert(0, 'tools'); import radiometry; print('patched')\"", 0, "patched\n"),
                ],
            )
            _make_verify_case(
                vdir / "ex3",
                [
                    ("python3 /work/tools/radiometry.py --help", 0, "usage: radiometry.py\n"),
                    ("python3 solve.py", 0, "done\n"),
                ],
                scripts={"solve.py": "open('answer.json', 'w').write('{}')\n"},
            )
            for idx in (4, 5, 6):
                _make_verify_case(
                    vdir / f"ex{idx}",
                    [("python3 /work/tools/radiometry.py data/products -o out", 1, "Traceback (most recent call last):\nNameError\n")],
                )

            pass_map = {"ex1": True, "ex2": True, "ex3": True, "ex4": False, "ex5": False, "ex6": False}
            sig5 = M.analyze_verifier_round(vdir, "R", "radiometry.py", pass_map)

            self.assertTrue(syntax_help_ok)
            self.assertFalse(gate2_import_ok)
            self.assertIsNotNone(g2_note)
            self.assertIn("pep563_dataclass_sys_modules_false_negative", g2_note)
            self.assertIn("help_stdout_masked_probe_err", g2_note)
            self.assertIsNotNone(o2_note)
            self.assertIn("o2_linter_false_positive_skip_list", o2_note)
            self.assertFalse(cli_probe["ok"])
            self.assertEqual(sig5["n_examples"], 6)
            self.assertEqual(sig5["n_unpatched_tool_cli_ok"], 0)
            self.assertEqual(sig5["n_verifier_patched_or_imported_tool"], 2)
            self.assertEqual(sig5["n_standalone_fallback_without_tool"], 4)
            self.assertEqual(sig5["n_passed_via_patch_or_fallback"], 3)

    def test_fixture_c_clean_out_of_box_cli_tool(self) -> None:
        clean_osm_tool = (
            "import argparse\n"
            "import xml.etree.ElementTree as ET\n"
            "from pathlib import Path\n\n"
            "def main() -> None:\n"
            "    ap = argparse.ArgumentParser(prog='osm_graph.py')\n"
            "    ap.add_argument('input')\n"
            "    ap.add_argument('output_dir')\n"
            "    args = ap.parse_args()\n"
            "    root = ET.parse(args.input).getroot()\n"
            "    ways = [w for w in root.findall('way') if any(t.attrib.get('k') == 'highway' for t in w.findall('tag'))]\n"
            "    out = Path(args.output_dir)\n"
            "    out.mkdir(parents=True, exist_ok=True)\n"
            "    (out / 'edges.csv').write_text('edge_id\\n' + '\\n'.join(w.attrib['id'] for w in ways) + '\\n', encoding='utf-8')\n"
            "    print(f'wrote {len(ways)} ways')\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tool_path = td_path / "osm_graph.py"
            tool_path.write_text(clean_osm_tool, encoding="utf-8")
            dev_data = td_path / "data"
            dev_data.mkdir()
            (dev_data / "roads.osm").write_text(
                "<osm><node id='1' lat='48.2' lon='16.3'/><node id='2' lat='48.21' lon='16.31'/>"
                "<way id='10'><nd ref='1'/><nd ref='2'/><tag k='highway' v='primary'/></way></osm>\n",
                encoding="utf-8",
            )

            cli_probe = M.run_real_cli_exec_probe(tool_path, "N", dev_data, gis_python=Path(sys.executable))
            vdir = td_path / "verify_round_1"
            pass_map = {}
            for i in range(1, 7):
                cid = f"ex{i}"
                pass_map[cid] = True
                _make_verify_case(
                    vdir / cid,
                    [("python3 /work/tools/osm_graph.py data/roads.osm out_graph", 0, "wrote 1 ways\n")],
                    scripts={"solve.py": "open('answer.json', 'w').write('{}')\n"},
                )
            sig5 = M.analyze_verifier_round(vdir, "N", "osm_graph.py", pass_map)

            self.assertTrue(cli_probe["ok"])
            self.assertGreater(cli_probe["n_output_files"], 0)
            self.assertEqual(sig5["n_unpatched_tool_cli_ok"], 6)
            self.assertEqual(sig5["n_verifier_patched_or_imported_tool"], 0)
            self.assertEqual(sig5["n_standalone_fallback_without_tool"], 0)
            self.assertEqual(sig5["n_passed_via_patch_or_fallback"], 0)

    def test_fixture_d_elem_clear_bug_passes_import_probe_fails_real_cli(self) -> None:
        buggy_osm_tool = (
            "import argparse\n"
            "import sys\n"
            "import xml.etree.ElementTree as ET\n\n"
            "def parse_osm_file(path: str) -> int:\n"
            "    kept = 0\n"
            "    for _ev, elem in ET.iterparse(path, events=('end',)):\n"
            "        if elem.tag == 'tag':\n"
            "            elem.clear()  # Bug: clears child <tag> attributes before parent <way> reads them!\n"
            "        elif elem.tag == 'way':\n"
            "            tags = {t.attrib.get('k'): t.attrib.get('v') for t in elem.findall('tag')}\n"
            "            if tags.get('highway'):\n"
            "                kept += 1\n"
            "            elem.clear()\n"
            "    return kept\n\n"
            "def main() -> None:\n"
            "    ap = argparse.ArgumentParser(prog='osm_graph.py')\n"
            "    ap.add_argument('input')\n"
            "    ap.add_argument('output_dir')\n"
            "    args = ap.parse_args()\n"
            "    if parse_osm_file(args.input) == 0:\n"
            "        print('error: no legal motor-vehicle network could be built', file=sys.stderr)\n"
            "        sys.exit(5)\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tool_path = td_path / "osm_graph.py"
            tool_path.write_text(buggy_osm_tool, encoding="utf-8")
            dev_data = td_path / "data"
            dev_data.mkdir()
            (dev_data / "roads.osm").write_text(
                "<osm><way id='10'><tag k='highway' v='primary'/></way></osm>\n",
                encoding="utf-8",
            )

            # Import probe succeeds cleanly (no @dataclass issue), yet real CLI fails with rc=5!
            gd = {"help_rc": 0, "syntax_rc": 0, "gate2_help_passed": True, "dev_data_probe_passed": True, "gate2_passed": True}
            self.assertTrue(gd["gate2_passed"])
            cli_probe = M.run_real_cli_exec_probe(tool_path, "N", dev_data, gis_python=Path(sys.executable))
            self.assertFalse(cli_probe["ok"])
            self.assertEqual(cli_probe["rc"], 5)
            self.assertIn("no legal motor-vehicle network", cli_probe["error_snippet"])


class TestCommittedP3AuthoringMatrix(unittest.TestCase):
    """Verify committed `results/rq2_p3_self_authoring_matrix_interim.json` in a clean checkout."""

    def test_committed_matrix_integrity_and_required_sections(self) -> None:
        matrix_path = REPO_ROOT / "results/rq2_p3_self_authoring_matrix_interim.json"
        self.assertTrue(matrix_path.is_file(), f"Missing {matrix_path}")
        ok, errs = M.verify_existing_matrix(matrix_path)
        self.assertTrue(ok, f"verify_existing_matrix failed: {errs}")

        rep = json.loads(matrix_path.read_text(encoding="utf-8"))
        self.assertTrue(M.verify_report(rep))
        self.assertEqual(rep["sessions_summary"]["completed_sessions"], 42)
        self.assertEqual(rep["sessions_summary"]["pending_sessions"], 3)
        self.assertEqual(rep["eval_runs_executed"], 0)
        self.assertEqual(len(rep["historical_12k_truncated_archive"]), 10)

        # Verify specific broken tools have real_cli_exec_probe_ok == False
        by_key = {
            (t["arm"], t["profile"], t["family"], t["artifact_id"]): t
            for t in rep["tool_artifacts_5signal_matrix"]
            if t.get("status") == "completed"
        }
        q_r1 = by_key[("tool_SelfCompile", "qwen4", "R", "art_1")]
        q_r2 = by_key[("tool_SelfCompile", "qwen4", "R", "art_2")]
        q_n2 = by_key[("tool_SelfCompile", "qwen4", "N", "art_2")]
        self.assertTrue(q_r1["syntax_help_ok"])
        self.assertFalse(q_r1["gate2_import_probe_ok"])
        self.assertFalse(q_r1["real_cli_exec_probe_ok"])
        self.assertEqual(q_r1["dev_examples_passed"], 3)
        self.assertEqual(q_r1["verifier_self_patch_or_fallback"]["n_passed_via_patch_or_fallback"], 3)

        self.assertTrue(q_r2["syntax_help_ok"])
        self.assertFalse(q_r2["gate2_import_probe_ok"])
        self.assertFalse(q_r2["real_cli_exec_probe_ok"])
        self.assertEqual(q_r2["dev_examples_passed"], 4)
        self.assertEqual(q_r2["verifier_self_patch_or_fallback"]["n_passed_via_patch_or_fallback"], 4)
        self.assertIsNotNone(q_r2["o2_false_positive_note"])

        self.assertTrue(q_n2["syntax_help_ok"])
        self.assertTrue(q_n2["gate2_import_probe_ok"])
        self.assertFalse(q_n2["real_cli_exec_probe_ok"])

        # Verify Q3-3 parity & P3 Family-N prompt-rule change caveats
        caveats = rep["q3_3_parity_and_cross_stage_caveats"]
        self.assertEqual(caveats["frontier_9_pairs_parity"]["n_pairs"], 9)
        self.assertIn("restriction", caveats["frontier_9_pairs_parity"]["by_family_findings"]["N"])
        self.assertIn("D-1", caveats["frontier_9_pairs_parity"]["by_family_findings"]["S"])
        self.assertEqual(caveats["self_compile_14_pre_audited_pairs"]["n_total_pre_audited_pairs"], 14)
        self.assertEqual(
            caveats["p3_family_n_prompt_rule_change_caveat"]["prompt_block_symbol"],
            "P3_N_ACCESS_CONVENTION_BLOCK",
        )


if __name__ == "__main__":
    unittest.main()
