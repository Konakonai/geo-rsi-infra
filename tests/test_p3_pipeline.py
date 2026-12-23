#!/usr/bin/env python3
"""Comprehensive Unit & Integration Tests for the P3 Author & Self-Compilation Ladder Pipeline.

Covers (strictly with mocked LLM/vLLM responses and tempdirs — ZERO live AI Studio API calls,
ZERO persistent `benchmarks/rq2_p3_*` pools):
  1. Counterbalanced Frontier `F` authoring order (`Q3-6`), zero-dollar live-API guard,
     and non-exposure of human `K_f`.
  2. Identical 3-round `tool_SelfCompile` & `text_SelfRefine` loops (`Q3-2`, GPT §11),
     zero-leak pass/fail feedback sanitizer, and soft prose word cap (`Q3-8`, no clipping).
  3. ITT broken-tool retention (`Q3-9`) across authoring and policy mounting.
  4. O2 hardcoded-constant & non-Oracle static linter (including Family-R `-1000` and
     Landsat `2.75e-5`/`-0.2` checks + clean pass on all 3 frozen human tools).
  5. Blinded clause-to-branch bijection audit template (`Q3-3`) for BOTH `(text_F, tool_F)`
     and `(K_f, tool_SelfCompile)`.
  6. P3 generator (`benchmarks/gen_p3_eval.py`): fail-closed `p3-plan-v1` tag guard,
     explicit `N` access convention (`Q3-4`), `struct_key` collision invariance (`Q3-11`),
     and live tempdir `author-dev` generation inside `localhost/geo-rsi-sandbox:v1`.
  7. Deterministic `13 / 13 / 14` city- & stratum-balanced artifact partitioning (`B5`),
     Study-1 plain `a7` pointer parity (`Q3-5`), and interleaved 6-arm runner + `CACHED` skip.
  8. Two-level `artifact x task` variance math (`analyze_rq2_p3.py`), ITT usable-tool yield
     (`k / 9`), frontier order sensitivity, token GMRs, and authoring budget ledger.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analyze_rq2_p3 as ap3  # noqa: E402
import run_p3_authoring as p3a  # noqa: E402
import run_rq2_p3 as rp3  # noqa: E402
from benchmarks import gen_p3_eval as gp3  # noqa: E402
from benchmarks import registry  # noqa: E402
from tools_rq2.capsules import CAPSULES, format_tool_pointer  # noqa: E402

HAS_GEOSPATIAL = all(
    importlib.util.find_spec(m) is not None for m in ("rasterio", "geopandas", "pyproj", "shapely")
)

VALID_R_TOOL_SRC = '''"""Clean O2-compliant Sentinel-2/Landsat radiometry preprocessor."""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_s2_xml(xml_path: Path) -> tuple[float, float]:
    quant = 10000.0
    offset = 0.0
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        tag = elem.tag.split("}")[-1].lower()
        txt = (elem.text or "").strip()
        if tag == "boa_quantification_value" and txt:
            quant = float(txt)
        elif tag == "boa_add_offset" and txt:
            offset = float(txt)
        elem.clear()
    return offset, quant


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate S2/Landsat bands using XML/MTL metadata.")
    ap.add_argument("input_dir")
    ap.add_argument("output_dir")
    ap.parse_args()


if __name__ == "__main__":
    main()
'''

VALID_N_TOOL_SRC = '''"""Clean O2-compliant OSM directed road graph builder."""
import argparse


def build_graph(osm_path: str, out_dir: str) -> None:
    if not osm_path:
        raise ValueError("missing osm")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build directed OSM graph CSVs.")
    ap.add_argument("osm_path")
    ap.add_argument("out_dir")
    ap.parse_args()


if __name__ == "__main__":
    main()
'''

VALID_S_TOOL_SRC = '''"""Clean O2-compliant GTFS departure expander."""
import argparse


def expand_gtfs(feed_dir: str, service_date: str) -> None:
    if len(service_date) != 8:
        raise ValueError("bad date")


def main() -> None:
    ap = argparse.ArgumentParser(description="Expand GTFS departures to UTC CSV.")
    ap.add_argument("feed_dir")
    ap.add_argument("--date", required=True)
    ap.parse_args()


if __name__ == "__main__":
    main()
'''


def _make_fake_examples(root: Path, family: str, n: int = 6) -> list[dict[str, Any]]:
    exs: list[dict[str, Any]] = []
    for i in range(1, n + 1):
        cid = f"p3_dev_{family.lower()}_{i:02d}"
        ddir = root / cid / "input" / "data"
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "sample.txt").write_text("demo\n", encoding="utf-8")
        exs.append(
            {
                "case": cid,
                "case_dir": root / cid,
                "data_dir": ddir,
                "prompt": f"Example task {i} for family {family}.",
                "data_files": ["sample.txt"],
                "difficulty_h": (i % 2) + 1,
                "city": rp3.CITIES_ORDER[(i - 1) % 4],
            }
        )
    return exs


# ---------------------------------------------------------------------------
# 1. Frontier Counterbalanced Order, Zero-Dollar Guard & No-K_f Verification
# ---------------------------------------------------------------------------
def test_frontier_counterbalanced_order_and_zero_dollar_guard() -> None:
    # Check 3 families x 3 artifacts counterbalanced schedule (5 text_first / 4 tool_first)
    orders = [
        p3a.get_frontier_generation_order(fam, idx)
        for fam in p3a.P3_FAMILIES
        for idx in range(3)
    ]
    cnt = Counter(orders)
    assert cnt["text_first"] == 5 and cnt["tool_first"] == 4, f"Unexpected counterbalancing: {cnt}"
    for fam in p3a.P3_FAMILIES:
        fam_orders = {p3a.get_frontier_generation_order(fam, idx) for idx in range(3)}
        assert fam_orders == {"text_first", "tool_first"}, f"Family {fam} not counterbalanced"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exs_r = _make_fake_examples(root, "R")

        # Zero-dollar fail-closed guard: live AI Studio call refused without --allow-live-aistudio
        try:
            p3a.author_frontier_session(
                family="R",
                artifact_idx=0,
                examples=exs_r,
                out_dir=root / "refused_live",
                allow_live_aistudio=False,
            )
            raise AssertionError("Expected RuntimeError refusing live AI Studio call")
        except RuntimeError as exc:
            assert "REFUSED" in str(exc) and "--allow-live-aistudio" in str(exc)

        # Mocked Frontier text_first (R/art_0) and tool_first (N/art_0)
        for fam, art_idx, expected_seq, tool_src in (
            ("R", 0, ["text", "tool"], VALID_R_TOOL_SRC),
            ("N", 0, ["tool", "text"], VALID_N_TOOL_SRC),
        ):
            exs = _make_fake_examples(root / fam, fam)
            prompts_seen: list[str] = []

            def _mock_interactions(sys_inst: str, turn_inp: str, prev_id: str | None, _src=tool_src, _fam=fam):
                prompts_seen.append(sys_inst + "\n" + turn_inp)
                # Ensure human K_f NEVER leaked to Frontier F!
                assert CAPSULES[_fam] not in sys_inst and CAPSULES[_fam] not in turn_inp
                if "Prose" in turn_inp or "<capsule>" in turn_inp:
                    content = (
                        "<capsule>Read per-product metadata dynamically before scaling or filtering. "
                        "Apply bit-level QA checks and preserve exact topological conventions.</capsule>"
                    )
                else:
                    content = f"```python\n{_src}```"
                return {
                    "interaction_id": f"int_{len(prompts_seen)}",
                    "content": content,
                    "prompt_tokens": 1200,
                    "uncached_input_tokens": 800,
                    "cached_tokens": 400,
                    "completion_tokens": 450,
                    "reasoning_tokens": 150,
                    "est_cost_usd": 0.004605,
                    "seconds": 1.2,
                }

            meta = p3a.author_frontier_session(
                family=fam,
                artifact_idx=art_idx,
                examples=exs,
                out_dir=root / f"f_{fam}_{art_idx}",
                frontier_solve_fn=lambda es: [
                    {"case": e["case"], "passed": (i % 2 == 0), "has_answer": True, "termination": "final"}
                    for i, e in enumerate(es)
                ],
                interactions_call_fn=_mock_interactions,
                smoke_fn=lambda code, f, dd: {"gate2_passed": True, "help_rc": 0, "output_snippet": "usage"},
                verify_tool_fn=lambda code, es, rnd: [
                    {"case": e["case"], "passed": True, "has_answer": True, "termination": "final"}
                    for e in es
                ],
            )
            assert meta["saw_human_kf"] is False
            assert meta["generation_sequence"] == expected_seq
            assert meta["tool_F"]["gate2_passed"] is True
            assert meta["tool_F"]["linter_report"]["ok"] is True
            assert meta["est_cost_usd"] > 0.0
            assert Path(meta["text_F"]["artifact_path"]).is_file()
            assert Path(meta["tool_F"]["artifact_path"]).is_file()


# ---------------------------------------------------------------------------
# 2. Symmetric 3-Round `tool_SelfCompile` & `text_SelfRefine` + Zero-Leak Feedback
# ---------------------------------------------------------------------------
def test_self_compile_and_self_refine_symmetric_3round_loop() -> None:
    # Verify zero-leak sanitizer redacts any trap/truth token and omits forbidden keys
    fb = p3a.format_zero_leak_feedback(
        [
            {
                "case": "ex_01",
                "passed": False,
                "has_answer": True,
                "termination": "final",
                "trap_ignore_s2_offset": True,
                "diagnosis_state": "knowledge_trap",
                "truth": {"Z01": 0.42},
                "runtime_error": "ValueError reading trap_foo near hidden/truth.json",
            },
            {"case": "ex_02", "passed": True, "has_answer": True, "termination": "final"},
        ]
    )
    assert "1/2 examples passed" in fb
    assert "trap_ignore_s2_offset" not in fb
    assert "knowledge_trap" not in fb
    assert "0.42" not in fb
    assert "trap_foo" not in fb
    assert "truth.json" not in fb

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exs = _make_fake_examples(root, "R", n=6)

        # SelfCompile: Round 1 fails non-Oracle answer.json -> Round 2 fails Gate-2 -> Round 3 passes!
        bad_non_oracle = (
            "import argparse\n"
            "def f(): open('answer.json', 'w').write('{}')\n"
            "if __name__ == '__main__': argparse.ArgumentParser().parse_args()\n"
        )
        sc_calls: list[int] = []

        def _sc_llm(messages: list[dict[str, Any]], rnd: int) -> dict[str, Any]:
            sc_calls.append(rnd)
            if rnd == 1:
                content = f"```python\n{bad_non_oracle}```"
            elif rnd == 2:
                # Ensure round 1 repair message mentioned pure non-Oracle violation (zero domain hints!)
                assert "o2_oracle_file_access" in messages[-1]["content"]
                assert "BOA_ADD_OFFSET" not in messages[-1]["content"]
                content = f"```python\n{VALID_R_TOOL_SRC}```"
            else:
                assert "Gate-2" in messages[-1]["content"]
                content = f"```python\n{VALID_R_TOOL_SRC}```"
            return {"content": content, "prompt_tokens": 900, "completion_tokens": 500, "reasoning_tokens": 100}

        smoke_seq = [True, False, True]
        smoke_i = {"i": 0}

        def _sc_smoke(code: str, fam: str, dd: Path | None) -> dict[str, Any]:
            ok = smoke_seq[smoke_i["i"]]
            smoke_i["i"] += 1
            return {"gate2_passed": ok, "help_rc": 0 if ok else 1, "output_snippet": "ok" if ok else "err"}

        sc_meta = p3a.author_self_compile_session(
            profile="qwen4",
            family="R",
            artifact_idx=0,
            examples=exs,
            out_dir=root / "sc_r_0",
            max_rounds=3,
            llm_call_fn=_sc_llm,
            smoke_fn=_sc_smoke,
            verify_examples_fn=lambda code, es, rnd: [
                {"case": e["case"], "passed": (rnd == 3), "has_answer": True, "termination": "final", "prompt_tokens": 200, "completion_tokens": 150}
                for e in es
            ],
        )
        assert sc_calls == [1, 2, 3]
        assert sc_meta["rounds_used"] == 3
        assert sc_meta["gate2_passed"] is True
        assert sc_meta["linter_report"]["ok"] is True
        assert sc_meta["authoring_tokens"]["completion_tokens"] == 1500
        assert sc_meta["verification_eval_tokens"]["completion_tokens"] == 3 * 6 * 150

        # SelfRefine: exact same 6 examples x max 3 rounds; tests soft word cap without clipping valid clauses
        long_capsule = " ".join(["Convert integer DN using product metadata XML before computing indices."] * 35)
        assert p3a.word_count(long_capsule) > p3a.soft_word_cap_for_family("R")
        sr_calls: list[int] = []

        def _sr_llm(messages: list[dict[str, Any]], rnd: int) -> dict[str, Any]:
            sr_calls.append(rnd)
            if rnd < 3:
                return {"content": f"<capsule>Short draft round {rnd}.</capsule>", "prompt_tokens": 800, "completion_tokens": 300}
            return {"content": f"<capsule>{long_capsule}</capsule>", "prompt_tokens": 800, "completion_tokens": 400}

        sr_meta = p3a.author_self_refine_session(
            profile="qwen4",
            family="R",
            artifact_idx=0,
            examples=exs,
            out_dir=root / "sr_r_0",
            max_rounds=3,
            llm_call_fn=_sr_llm,
            verify_examples_fn=lambda cap, es, rnd: [
                {"case": e["case"], "passed": (rnd == 3), "has_answer": True, "termination": "final", "prompt_tokens": 200, "completion_tokens": 120}
                for e in es
            ],
        )
        assert sr_calls == [1, 2, 3]
        assert sr_meta["rounds_used"] == 3
        assert sr_meta["exceeds_soft_word_cap"] is True
        # Verify NEVER truncated/clipped!
        saved_cap = Path(sr_meta["artifact_path"]).read_text(encoding="utf-8").strip()
        assert saved_cap == long_capsule


# ---------------------------------------------------------------------------
# 3. ITT Broken-Tool Retention (`Q3-9`)
# ---------------------------------------------------------------------------
def test_itt_broken_tool_retention() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exs = _make_fake_examples(root, "S", n=6)
        broken_code = "def broken(:\n  pass\n"

        meta = p3a.author_self_compile_session(
            profile="gemma4",
            family="S",
            artifact_idx=1,
            examples=exs,
            out_dir=root / "broken_sc",
            max_rounds=3,
            llm_call_fn=lambda msgs, rnd: {"content": f"```python\n{broken_code}```", "prompt_tokens": 300, "completion_tokens": 100},
            smoke_fn=lambda code, fam, dd: {"gate2_passed": False, "help_rc": 1, "output_snippet": "SyntaxError"},
            verify_examples_fn=lambda code, es, rnd: [
                {"case": e["case"], "passed": False, "has_answer": False, "termination": "max_steps"}
                for e in es
            ],
        )
        assert meta["rounds_used"] == 3
        assert meta["gate2_passed"] is False
        assert meta["itt_retained"] is True
        assert Path(meta["artifact_path"]).is_file()

        # Verify run_rq2_p3 still mounts the broken tool cleanly under ITT!
        man = {"tool_SelfCompile": {"gemma4": {"S": {"art_1": meta}}}}
        pol, prov = rp3.make_p3_policy(
            "tool_SelfCompile", "S", profile="gemma4", artifact_id="art_1", artifacts_manifest=man
        )
        assert prov["gate2_passed"] is False
        assert pol.workspace_tools["gtfs_service.py"] == broken_code


# ---------------------------------------------------------------------------
# 4. O2 Hardcoded-Constant & Non-Oracle Linter
# ---------------------------------------------------------------------------
def test_o2_hardcoded_constant_and_oracle_linter() -> None:
    # 1. Hardcoded -1000 without XML reading
    r1 = p3a.lint_tool_o2_compliance(
        "import argparse\ndef cal(dn): return (dn - 1000) / 10000.0\nif __name__ == '__main__': argparse.ArgumentParser()\n",
        "R",
    )
    assert not r1["ok"] and r1["checks"]["hardcoded_s2_offset"] is True

    # 2. Hardcoded -1000 fallback default EVEN WITH ElementTree XML parsing!
    r2 = p3a.lint_tool_o2_compliance(
        "import argparse, xml.etree.ElementTree as ET\n"
        "def parse(p):\n"
        "    offset = -1000.0\n"
        "    for _, e in ET.iterparse(p): pass\n"
        "    return offset\n"
        "if __name__ == '__main__': argparse.ArgumentParser()\n",
        "R",
    )
    assert not r2["ok"] and r2["checks"]["hardcoded_s2_offset"] is True

    # 3. Hardcoded Landsat 2.75e-5 / -0.2
    r3 = p3a.lint_tool_o2_compliance(
        "import argparse\ndef ls(dn): return dn * 0.0000275 + (-0.2)\nif __name__ == '__main__': argparse.ArgumentParser()\n",
        "R",
    )
    assert not r3["ok"] and r3["checks"]["hardcoded_landsat_coeff"] is True

    # 4. Oracle file access & task logic leaks
    r4 = p3a.lint_tool_o2_compliance(
        "import argparse\nopen('answer.json', 'w').write('{}')\nif __name__ == '__main__': argparse.ArgumentParser()\n",
        "N",
    )
    assert not r4["ok"] and r4["checks"]["oracle_file_access"] is True

    r5 = p3a.lint_tool_o2_compliance(
        "import argparse\ndef compute_ndvi(r, n): return (n - r) / (n + r)\nif __name__ == '__main__': argparse.ArgumentParser()\n",
        "R",
    )
    assert not r5["ok"] and r5["checks"]["task_logic_leak"] is True

    # 5. Inline comments mentioning forbidden keywords MUST NOT false-positive (P1 fix!)
    r_inline = p3a.lint_tool_o2_compliance(
        VALID_R_TOOL_SRC.replace(
            "offset = 0.0",
            "offset = 0.0  # leave NDVI, zones.geojson, and answer.json to caller",
        ),
        "R",
    )
    assert r_inline["ok"], f"Inline comment falsely tripped O2 linter: {r_inline['hard_errors']}"

    # 6. All 3 real frozen Study-1 human tools MUST pass cleanly!
    for fam, fname in p3a.P3_TOOL_FILENAMES.items():
        src = (REPO_ROOT / "tools_rq2" / fname).read_text(encoding="utf-8")
        rep = p3a.lint_tool_o2_compliance(src, fam)
        assert rep["ok"], f"Frozen human tool {fname} failed O2 linter: {rep['hard_errors']}"


# ---------------------------------------------------------------------------
# 5. Blinded Clause-to-Branch Bijection Audit Template (`Q3-3`)
# ---------------------------------------------------------------------------
def test_clause_to_branch_bijection_audit_template() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tf_p = root / "text_F.txt"
        cf_p = root / "tool_F.py"
        sc_p = root / "tool_SC.py"
        tf_p.write_text("Read BOA_ADD_OFFSET from MTD_MSIL2A.xml. Treat DN 0 as nodata.\n", encoding="utf-8")
        cf_p.write_text(VALID_R_TOOL_SRC, encoding="utf-8")
        sc_p.write_text(VALID_R_TOOL_SRC, encoding="utf-8")

        manifest = p3a.build_artifacts_manifest(
            root,
            frontier_metas={
                "R": {
                    "art_0": {
                        "generation_order": "text_first",
                        "text_F": {"artifact_path": str(tf_p), "artifact_sha256": p3a.sha256_text(tf_p.read_text()), "word_count": 10, "soft_word_cap": 261},
                        "tool_F": {"artifact_path": str(cf_p), "artifact_sha256": p3a.sha256_text(VALID_R_TOOL_SRC), "linter_report": p3a.lint_tool_o2_compliance(VALID_R_TOOL_SRC, "R"), "gate2_passed": True},
                    }
                }
            },
            self_compile_metas={
                "qwen4": {
                    "R": {
                        "art_0": {
                            "artifact_path": str(sc_p),
                            "artifact_sha256": p3a.sha256_text(VALID_R_TOOL_SRC),
                            "linter_report": p3a.lint_tool_o2_compliance(VALID_R_TOOL_SRC, "R"),
                            "gate2_passed": True,
                        }
                    }
                }
            },
        )
        tpl = json.loads((root / "clause_branch_audit_template.json").read_text(encoding="utf-8"))
        assert tpl["n_pairs"] == 2
        ptypes = {p["pair_type"] for p in tpl["pairs"]}
        assert ptypes == {"frontier_text_F_vs_tool_F", "human_Kf_vs_tool_SelfCompile"}
        for p in tpl["pairs"]:
            assert len(p["prose_clauses"]) >= 2
            assert len(p["tool_branches"]) >= 2
            assert p["audit_status"] == "pending_blinded_review"
            assert p["blind_pair_id"].startswith("audit_")
        assert (root / "artifacts_manifest.json").is_file()
        assert manifest["frontier"]["R"]["art_0"]["generation_order"] == "text_first"


# ---------------------------------------------------------------------------
# 6. P3 Generator: Fail-Closed Guard, Explicit N Convention, `struct_key` Collision & Live Tempdir Gen
# ---------------------------------------------------------------------------
def test_p3_generator_guards_and_struct_key_collision() -> None:
    # 1. Fail-closed p3-plan-v1 guard (missing flag OR missing tag)
    try:
        gp3.assert_p3_plan_ready(False)
        raise AssertionError("Should refuse without --allow-p3-post-plan")
    except SystemExit as e:
        assert "REFUSED" in str(e) and "--allow-p3-post-plan" in str(e)

    # 1b. Missing BURNED_REGISTRY_P2A.json refused fail-closed (`B3`)
    try:
        gp3.assert_p3_plan_ready(True, tag_name="p3-plan-v1-nonexistent-tag")
        raise AssertionError("Should refuse missing BURNED_REGISTRY_P2A.json")
    except SystemExit as e:
        assert "REFUSED" in str(e) and "BURNED_REGISTRY_P2A.json" in str(e)

    # 1c. Missing p3-plan-v1 tag refused fail-closed when ledger checks skipped in test
    try:
        gp3.assert_p3_plan_ready(
            True,
            tag_name="p3-plan-v1-nonexistent-tag",
            skip_p2a_ledger_check=True,
            skip_p3dev_ledger_check=True,
        )
        raise AssertionError("Should refuse missing p3-plan-v1 tag")
    except SystemExit as e:
        assert "REFUSED" in str(e) and "does not exist" in str(e)

    # 2. Explicit N access convention contents (Q3-4)
    block = gp3.P3_N_ACCESS_CONVENTION_BLOCK
    for token in ("no", "private", "military", "customers", "oneway", "roundabout", "highway"):
        assert token in block, f"Missing {token!r} in P3_N_ACCESS_CONVENTION_BLOCK"

    # 3. Q3-11: Modified N prompt MUST NOT mask struct_key collision against burned RQ2_N entries!
    post_reg = registry.load_registry(registry.BENCH_ROOT / "BURNED_REGISTRY_POSTPREG.json")
    burned_n = next(e for e in post_reg["entries"] if e["family"] == "RQ2_N")
    sk_obj = json.loads(burned_n["struct_key"])
    meta_before = {
        "family": burned_n["family"],
        "city": burned_n["city"],
        "source_id": burned_n["source_id"],
        "window": burned_n["window"],
        **sk_obj.get("params", {}),
    }
    meta_after = {**meta_before, "n_access_convention_explicit": True}
    sk_verified = gp3.verify_n_prompt_preserves_struct_key(meta_before, meta_after, "rq2_n_test_dup")
    assert sk_verified == burned_n["struct_key"]

    with tempfile.TemporaryDirectory() as td:
        cand_dir = Path(td) / "cand_n_modified_prompt"
        cdir = cand_dir / "rq2_n_999_vie_h1"
        (cdir / "input" / "data").mkdir(parents=True)
        (cdir / "hidden").mkdir(parents=True)
        # Prompt is explicitly modified (so content_sha256 differs from burned entry!)
        (cdir / "input" / "prompt.md").write_text(
            gp3.append_explicit_n_access_convention("Completely rewritten prompt text."),
            encoding="utf-8",
        )
        (cdir / "input" / "data" / "roads.osm").write_text("<osm/>\n", encoding="utf-8")
        (cdir / "hidden" / "truth.json").write_text('{"answer": {"T01": 500.0}}\n', encoding="utf-8")
        (cand_dir / "manifest.json").write_text(
            json.dumps({"suite": cand_dir.name, "instances": [{"case": "rq2_n_999_vie_h1", **meta_after}]}),
            encoding="utf-8",
        )
        try:
            registry.assert_zero_overlap(cand_dir, require_source_meta=True)
            raise AssertionError("Q3-11 FAILED: modified N prompt masked STRUCT_KEY collision!")
        except AssertionError as exc:
            assert "STRUCT_KEY collision" in str(exc)

    # 4. Live tempdir author-dev generation when geospatial stack is available (inside Podman OCI container!)
    if HAS_GEOSPATIAL:
        with tempfile.TemporaryDirectory(prefix="p3_gen_smoke_") as td:
            out_dir = Path(td) / "rq2_p3_author_dev_smoke"
            man = gp3.generate_p3_pool("author-dev", out_dir=out_dir, limit_per_family=2)
            assert man["n_instances"] == 6
            assert man["families"] == {"R": 2, "N": 2, "S": 2}
            assert man["overlap_check"]["collisions"] == 0
            assert man["overlap_check"]["burned_compared"] >= 680
            for inst in man["instances"]:
                assert inst["quality_ok"] is True
                if inst["rq2_family"] == "N":
                    ptxt = (out_dir / inst["case"] / "input" / "prompt.md").read_text(encoding="utf-8")
                    assert gp3.P3_N_ACCESS_CONVENTION_BLOCK in ptxt
                    assert inst["n_access_convention_explicit"] is True
                if inst["rq2_family"] == "S":
                    yr = int(str(inst["service_date"])[:4])
                    assert 2051 <= yr <= 2054, f"Unexpected Family S year {yr}"


# ---------------------------------------------------------------------------
# 7. Balanced 13/13/14 Artifact Partition, Plain a7 Pointer & Interleaved Runner
# ---------------------------------------------------------------------------
def test_balanced_13_13_14_artifact_partition_and_policy_mounting() -> None:
    # Build synthetic 40-case manifests matching exact P3_EVAL_SPECS for R, N, S
    for fam, hs in (
        ("R", gp3.P3_EVAL_SPECS["r_hs"]),
        ("N", gp3.P3_EVAL_SPECS["n_hs"]),
        ("S", gp3.P3_EVAL_SPECS["s_hs"]),
    ):
        insts = [
            {
                "case": f"rq2_{fam.lower()}_{i:03d}_{rp3.CITIES_ORDER[(i - 1) % 4][:3]}_h{h}",
                "rq2_family": fam,
                "city": rp3.CITIES_ORDER[(i - 1) % 4],
                "difficulty_h": h,
            }
            for i, h in enumerate(hs, 1)
        ]
        for seed in (20261218, 42, 999):
            p1 = rp3.partition_cases_for_artifacts(insts, partition_seed=seed)
            p2 = rp3.partition_cases_for_artifacts(insts, partition_seed=seed)
            assert p1["partition_sha256"] == p2["partition_sha256"]
            assert [p1["counts_by_artifact"][a] for a in rp3.P3_ARTIFACT_IDS] == [13, 13, 14]
            assert len(p1["case_to_artifact"]) == 40
            # Verify exact city balance (each city has 10 cases -> 3/3/4 across art_0/1/2)
            for c in rp3.CITIES_ORDER:
                c_vals = [p1["city_balance"][a][c] for a in rp3.P3_ARTIFACT_IDS]
                assert sum(c_vals) == 10 and max(c_vals) - min(c_vals) <= 1, f"{fam} city {c}: {c_vals}"
            # Verify exact stratum balance (max-min <= 1 for every h)
            for h in sorted(set(hs)):
                h_vals = [p1["stratum_balance"][a][f"h{h}"] for a in rp3.P3_ARTIFACT_IDS]
                assert max(h_vals) - min(h_vals) <= 1, f"{fam} h{h}: {h_vals}"

    # Verify plain a7 pointer (Q3-5: NO TOOL_FIRST_CUE!) across all 3 tool arms & custom mounting
    cue_text = "When a workspace tool supports a processing step you need"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        art_dir = root / "arts"
        art_dir.mkdir()
        tool_sc = art_dir / "sc.py"
        tool_f = art_dir / "tf.py"
        cap_sr = art_dir / "sr.txt"
        cap_f = art_dir / "cf.txt"
        tool_sc.write_text(VALID_R_TOOL_SRC, encoding="utf-8")
        tool_f.write_text(VALID_R_TOOL_SRC, encoding="utf-8")
        cap_sr.write_text("Refined R prose specification.\n", encoding="utf-8")
        cap_f.write_text("Frontier R prose specification.\n", encoding="utf-8")

        art_man = {
            "tool_SelfCompile": {
                "qwen4": {"R": {aid: {"artifact_path": str(tool_sc), "artifact_sha256": p3a.sha256_text(VALID_R_TOOL_SRC), "gate2_passed": True} for aid in rp3.P3_ARTIFACT_IDS}}
            },
            "text_SelfRefine": {
                "qwen4": {"R": {aid: {"artifact_path": str(cap_sr), "artifact_sha256": p3a.sha256_text(cap_sr.read_text())} for aid in rp3.P3_ARTIFACT_IDS}}
            },
            "frontier": {
                "R": {
                    aid: {
                        "generation_order": p3a.get_frontier_generation_order("R", i),
                        "model": "gemini-4-neon",
                        "text_F": {"artifact_path": str(cap_f), "artifact_sha256": p3a.sha256_text(cap_f.read_text())},
                        "tool_F": {"artifact_path": str(tool_f), "artifact_sha256": p3a.sha256_text(VALID_R_TOOL_SRC), "gate2_passed": True},
                    }
                    for i, aid in enumerate(rp3.P3_ARTIFACT_IDS)
                }
            },
        }
        expected_ptr = format_tool_pointer(["inspect_geo.py", "radiometry.py"])
        for arm in ("a7_H", "tool_SelfCompile", "tool_F"):
            pol, prov = rp3.make_p3_policy(
                arm, "R", profile="qwen4", artifact_id="art_0", artifacts_manifest=art_man
            )
            assert expected_ptr in pol.system_prompt
            assert cue_text not in pol.system_prompt, f"Unexpected a7_tf cue leaked into {arm}"
            assert set(pol.workspace_tools.keys()) == {"inspect_geo.py", "radiometry.py"}
            assert len(prov["artifact_sha256"]) == 64

        for arm in ("a5_H", "text_SelfRefine", "text_F"):
            pol, prov = rp3.make_p3_policy(
                arm, "R", profile="qwen4", artifact_id="art_0", artifacts_manifest=art_man
            )
            assert set(pol.workspace_tools.keys()) == {"inspect_geo.py"}
            assert "Domain Specification:" in pol.system_prompt

        # End-to-end mocked run_p3_family + restart-safe CACHED skip
        inst_dir = root / "insts"
        cids = []
        inst_meta = []
        for i in range(1, 7):
            cid = f"rq2_r_{i:03d}_{rp3.CITIES_ORDER[(i - 1) % 4][:3]}_h{(i % 2) + 1}"
            cids.append(cid)
            (inst_dir / cid / "input" / "data").mkdir(parents=True)
            (inst_dir / cid / "input" / "prompt.md").write_text("Task prompt\n", encoding="utf-8")
            inst_meta.append({"case": cid, "rq2_family": "R", "city": rp3.CITIES_ORDER[(i - 1) % 4], "difficulty_h": (i % 2) + 1})
        (inst_dir / "manifest.json").write_text(json.dumps({"instances": inst_meta, "manifest_sha256": "abc"}), encoding="utf-8")
        man_p = root / "artifacts_manifest.json"
        man_p.write_text(json.dumps(art_man), encoding="utf-8")

        eval_calls = {"n": 0}

        def _fake_eval(**kwargs):
            eval_calls["n"] += 1
            adir = kwargs["attempt_dir"]
            adir.mkdir(parents=True, exist_ok=True)
            return {"termination": "final", "llm_turns": 3, "seconds": 1.0, "has_answer": True, "completion_tokens": 500}

        out_dir = root / "run_out"
        rp3.run_p3_family(
            inst_dir,
            man_p,
            out_dir,
            family="R",
            profile="qwen4",
            workers=2,
            allow_dirty=True,
            evaluate_fn=_fake_eval,
            analyze_fn=lambda *a, **kw: {"ok": True},
        )
        assert eval_calls["n"] == 6 * 6  # 6 instances x 6 arms
        assert (out_dir / "artifact_partition.json").is_file()
        # Re-run must skip ALL 36 attempts as CACHED!
        rp3.run_p3_family(
            inst_dir,
            man_p,
            out_dir,
            family="R",
            profile="qwen4",
            workers=2,
            allow_dirty=True,
            evaluate_fn=_fake_eval,
            analyze_fn=lambda *a, **kw: {"ok": True},
        )
        assert eval_calls["n"] == 36, f"Expected 0 extra calls on cached rerun, got {eval_calls['n'] - 36}"


# ---------------------------------------------------------------------------
# 8. Two-Level `artifact x task` Variance Math & Full `analyze_rq2_p3` Report
# ---------------------------------------------------------------------------
def test_two_level_analyze_rq2_p3_variance_and_itt_yield() -> None:
    # Case A: identical artifact means -> tau^2 = 0, se_two_level == se_within, VIF == 1.0
    blk_zero_between = {
        "art_0": [1.0, 0.0, 1.0, 0.0],
        "art_1": [1.0, 0.0, 1.0, 0.0],
        "art_2": [1.0, 0.0, 1.0, 0.0],
    }
    res_a = ap3.two_level_contrast_from_artifact_blocks(blk_zero_between)
    assert res_a["theta"] == 0.5
    assert res_a["tau2_between"] == 0.0
    assert res_a["se_two_level"] == res_a["se_within"]
    assert res_a["vif"] == 1.0

    # Case B: pure between-artifact variance (zero within-artifact variance: art_0=-0.5, art_1=0.0, art_2=+0.5)
    blk_pure_between = {
        "art_0": [-0.5] * 13,
        "art_1": [0.0] * 13,
        "art_2": [0.5] * 14,
    }
    res_b = ap3.two_level_contrast_from_artifact_blocks(blk_pure_between)
    # Exact analytic check: s_between^2 = ((-0.5)^2 + 0 + 0.5^2) / 2 = 0.25, v_w = 0 => tau^2 = 0.25
    assert abs(res_b["s_between_sq"] - 0.25) < 1e-6
    assert abs(res_b["tau2_between"] - 0.25) < 1e-6
    sum_w2 = (13 / 40) ** 2 + (13 / 40) ** 2 + (14 / 40) ** 2
    expected_se = math.sqrt(0.25 * sum_w2)
    assert abs(res_b["se_two_level"] - round(expected_se, 4)) <= 1e-4
    assert res_b["se_within"] == 0.0
    assert res_b["artifact_range"] == 1.0

    # Case C: mixed within + between variance => se_two_level > se_within and VIF > 1.0
    blk_mixed = {
        "art_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "art_1": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "art_2": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
    }
    res_c = ap3.two_level_contrast_from_artifact_blocks(blk_mixed)
    assert res_c["tau2_between"] > 0.0
    assert res_c["se_two_level"] > res_c["se_within"]
    assert res_c["vif"] is not None and res_c["vif"] > 1.0

    # Full 3-family x 2-model x 6-arm x 40-case synthetic dataset with ITT broken tools
    cells: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    art_manifest: dict[str, Any] = {"frontier": {}, "tool_SelfCompile": {"qwen4": {}, "gemma4": {}}, "text_SelfRefine": {"qwen4": {}, "gemma4": {}}}
    for fam in ap3.P3_FAMILIES:
        cells[fam] = {}
        art_manifest["frontier"][fam] = {}
        for i, aid in enumerate(ap3.P3_ARTIFACT_IDS):
            art_manifest["frontier"][fam][aid] = {
                "generation_order": p3a.get_frontier_generation_order(fam, i),
                "text_F": {"word_count": 180, "exceeds_soft_word_cap": False},
                "tool_F": {"gate2_passed": True},
                "rounds_used": 1,
                "authoring_tokens": {"prompt_tokens": 5000, "completion_tokens": 2000, "reasoning_tokens": 500},
                "est_cost_usd": 0.05,
                "wall_seconds": 30.0,
            }
        for prof in ("qwen4", "gemma4"):
            cells[fam][prof] = {arm: {} for arm in ap3.P3_ARMS}
            art_manifest["tool_SelfCompile"][prof][fam] = {}
            art_manifest["text_SelfRefine"][prof][fam] = {}
            for i, aid in enumerate(ap3.P3_ARTIFACT_IDS):
                # Make 2/9 broken tools on qwen4 (R:art_2, N:art_2) and 1/9 broken on gemma4 (S:art_2)
                is_broken = (prof == "qwen4" and fam in ("R", "N") and aid == "art_2") or (
                    prof == "gemma4" and fam == "S" and aid == "art_2"
                )
                art_manifest["tool_SelfCompile"][prof][fam][aid] = {
                    "gate2_passed": not is_broken,
                    "rounds_used": 3 if is_broken else 2,
                    "authoring_tokens": {"prompt_tokens": 3000, "completion_tokens": 1200, "reasoning_tokens": 300},
                    "verification_eval_tokens": {"prompt_tokens": 10000, "completion_tokens": 4000},
                    "est_cost_usd": 0.0,
                    "wall_seconds": 45.0,
                }
                art_manifest["text_SelfRefine"][prof][fam][aid] = {
                    "word_count": 210,
                    "exceeds_soft_word_cap": False,
                    "rounds_used": 2,
                    "authoring_tokens": {"prompt_tokens": 2800, "completion_tokens": 900, "reasoning_tokens": 200},
                    "verification_eval_tokens": {"prompt_tokens": 10000, "completion_tokens": 4200},
                    "est_cost_usd": 0.0,
                    "wall_seconds": 40.0,
                }

            for idx in range(40):
                cid = f"rq2_{fam.lower()}_{idx + 1:03d}"
                slot = "art_0" if idx < 13 else ("art_1" if idx < 26 else "art_2")
                sc_ok = art_manifest["tool_SelfCompile"][prof][fam][slot]["gate2_passed"]
                f_ord = art_manifest["frontier"][fam][slot]["generation_order"]
                pass_map = {
                    "a5_H": idx % 2 == 0,
                    "a7_H": (idx % 2 == 0) or (idx % 5 != 0),
                    "tool_SelfCompile": ((idx % 2 == 0) or (idx % 4 == 1)) if sc_ok else False,
                    "text_SelfRefine": (idx % 2 == 0) or (idx % 6 == 1),
                    "text_F": idx % 2 == 0,
                    "tool_F": (idx % 2 == 0) or (idx % 5 != 0),
                }
                tok_map = {
                    "a5_H": 4000,
                    "a7_H": 2000,
                    "tool_SelfCompile": 2200,
                    "text_SelfRefine": 3800,
                    "text_F": 4100,
                    "tool_F": 2100,
                }
                for arm in ap3.P3_ARMS:
                    cells[fam][prof][arm][cid] = {
                        "case": cid,
                        "pass": pass_map[arm],
                        "termination": "final",
                        "llm_turns": 4 if "tool" in arm or arm == "a7_H" else 8,
                        "completion_tokens": tok_map[arm],
                        "artifact_slot": slot,
                        "gate2_passed": (sc_ok if arm == "tool_SelfCompile" else (True if arm in ("tool_F", "a7_H") else None)),
                        "generation_order": (f_ord if arm in ("text_F", "tool_F") else None),
                        "invoked_active_tool": arm in ("a7_H", "tool_SelfCompile", "tool_F"),
                        "active_tool_rc0": arm in ("a7_H", "tool_F") or (arm == "tool_SelfCompile" and sc_ok),
                        "used_tool_output_strict": arm in ("a7_H", "tool_F") or (arm == "tool_SelfCompile" and sc_ok),
                    }

    rep = ap3.analyze_p3_ladder(cells, artifacts_manifest=art_manifest)
    assert rep["analysis_scope"] == "p3_descriptive_two_level_no_confirmatory_alpha"
    assert rep["confirmatory_alpha_spent"] == 0.0
    assert set(rep["contrasts_two_level"].keys()) == {c[0] for c in ap3.P3_CONTRASTS}

    # Check ITT usable-tool yield: qwen4 = 7/9, gemma4 = 8/9, tool_F = 9/9
    yld = rep["usable_tool_yield"]
    assert yld["tool_F"]["usable"] == 9 and yld["tool_F"]["total"] == 9
    assert yld["tool_SelfCompile"]["qwen4"]["usable"] == 7 and yld["tool_SelfCompile"]["qwen4"]["total"] == 9
    assert yld["tool_SelfCompile"]["gemma4"]["usable"] == 8 and yld["tool_SelfCompile"]["gemma4"]["total"] == 9
    # Conditional pass rate > ITT pass rate when broken tools fail
    itt_sc = yld["itt_vs_conditional"]["tool_SelfCompile"]
    assert itt_sc["conditional_gate2_failed"]["n"] == 3 * 14  # 3 broken art_2 slots x 14 tasks = 42
    assert itt_sc["conditional_gate2_failed"]["pass_rate"] == 0.0
    assert itt_sc["conditional_gate2_passed"]["pass_rate"] > itt_sc["itt_all"]["pass_rate"]

    # Check primary small-K t-intervals (`A3`), 9 full ladder contrasts (`A7`), and df invariance!
    assert len(ap3.P3_CONTRASTS) == 9
    for needed_c in ("tool_F_minus_a7_H", "tool_F_minus_tool_SelfCompile", "text_F_minus_a5_H"):
        assert needed_c in rep["contrasts_two_level"], f"Missing A7 contrast {needed_c}"
    c_sc_a5 = rep["contrasts_two_level"]["tool_SelfCompile_minus_a5_H"]
    assert c_sc_a5["se_two_level"] > c_sc_a5["se_within"]
    assert c_sc_a5["vif"] > 1.0
    assert c_sc_a5["primary_ci95_method"] == "satterthwaite_t"
    assert c_sc_a5["primary_ci95"] == c_sc_a5["ci95_satterthwaite_t"]
    assert c_sc_a5["df_pooled_artifacts"] == 6
    assert c_sc_a5["df_satterthwaite"] <= 6.01  # Never jumps to n-1 (39) when tau^2 == 0!
    assert c_sc_a5["ci95_pooled_t"][0] < c_sc_a5["ci95_two_level"][0]
    assert c_sc_a5["ci95_pooled_t"][1] > c_sc_a5["ci95_two_level"][1]
    assert c_sc_a5["per_family"]["R"]["primary_ci95"] == c_sc_a5["per_family"]["R"]["ci95_cluster_t"]
    assert ap3._t_crit_95(120.0) > 1.975  # A3: df=120 must NOT clamp to 1.96!
    assert "missingness_policy" in rep

    # Check token GMRs & authoring budget
    assert rep["token_gmrs"]["tool_SelfCompile_over_a5_H"]["gmr"] < 0.6
    assert rep["authoring_budget"]["frontier"]["total_est_cost_usd"] == 0.45
    assert rep["frontier_order_sensitivity"]["text_first"]["n_model_task_pairs"] > 0
    assert rep["frontier_order_sensitivity"]["tool_first"]["n_model_task_pairs"] > 0


# ---------------------------------------------------------------------------
# 9. Audit Regression Tests: B1 (Unmocked Subcommand-Agnostic Telemetry), B2 (Frontier Smoke), P3 (Overwrite Guard)
# ---------------------------------------------------------------------------
def test_b1_b2_p3_audit_regressions() -> None:
    # --- B2 & R1: author_frontier_session with verify_tool_fn=None MUST NOT fabricate 6/6 passes
    # AND MUST NOT send R-specific constant feedback (`R1`: constant check is strictly post-hoc audit!) ---
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exs = _make_fake_examples(root, "R", n=6)
        bad_non_oracle = (
            "import argparse\ndef cal(): open('answer.json', 'w').write('{}')\n"
            "if __name__ == '__main__': argparse.ArgumentParser().parse_args()\n"
        )
        prompts_sent: list[str] = []

        def _mock_f_calls(sys_inst: str, turn_inp: str, prev_id: str | None) -> dict[str, Any]:
            prompts_sent.append(turn_inp)
            if len(prompts_sent) == 1:
                content = "<capsule>Read per-product metadata dynamically before scaling.</capsule>"
            elif len(prompts_sent) == 2:
                content = f"```python\n{bad_non_oracle}```"  # Round 1 fails pure non-Oracle lint while Gate-2 passes!
            else:
                content = f"```python\n{VALID_R_TOOL_SRC}```"  # Round 2 fixes it cleanly!
            return {
                "interaction_id": f"i_{len(prompts_sent)}",
                "content": content,
                "prompt_tokens": 500,
                "uncached_input_tokens": 500,
                "cached_tokens": 0,
                "completion_tokens": 200,
                "reasoning_tokens": 50,
                "est_cost_usd": 0.002,
                "seconds": 0.5,
            }

        meta = p3a.author_frontier_session(
            family="R",
            artifact_idx=0,
            examples=exs,
            out_dir=root / "f_b2",
            frontier_solve_fn=lambda es: [
                {"case": e["case"], "passed": True, "has_answer": True, "termination": "final"}
                for e in es
            ],
            interactions_call_fn=_mock_f_calls,
            smoke_fn=lambda code, fam, dd: {"gate2_passed": True, "help_rc": 0, "output_snippet": "usage"},
            verify_tool_fn=None,  # Critical: CLI default path!
        )
        assert len(meta["round_history"]) == 2
        assert meta["round_history"][0]["examples_passed"] is None
        assert meta["round_history"][0]["verification_mode"] == "o2_lint_and_gate2_smoke"
        assert meta["round_history"][1]["examples_passed"] is None
        assert meta["tool_F"]["linter_report"]["ok"] is True
        # Repair prompt (3rd call) MUST contain pure non-Oracle error and NO fake 6/6 pass!
        repair_prompt = prompts_sent[2]
        assert "o2_oracle_file_access" in repair_prompt
        assert "o2_hardcoded_constant" not in repair_prompt
        assert "BOA_ADD_OFFSET" not in repair_prompt
        assert "examples passed" not in repair_prompt
        assert "has_answer=True" not in repair_prompt

        # R1 explicit verification: hardcoded -1000 tool gets ZERO repair feedback to Frontier F,
        # stops in 1 round, AND is STILL flagged in post-hoc `linter_report` audit metadata!
        bad_hardcoded = (
            "import argparse\ndef cal(dn): return (dn - 1000) / 10000.0\n"
            "if __name__ == '__main__': argparse.ArgumentParser().parse_args()\n"
        )
        r1_calls = {"n": 0}

        def _mock_r1_calls(sys_inst: str, turn_inp: str, prev_id: str | None) -> dict[str, Any]:
            r1_calls["n"] += 1
            content = "<capsule>Calibrate bands.</capsule>" if r1_calls["n"] == 1 else f"```python\n{bad_hardcoded}```"
            return {"interaction_id": f"r1_{r1_calls['n']}", "content": content, "prompt_tokens": 200, "completion_tokens": 100, "est_cost_usd": 0.001}

        meta_r1 = p3a.author_frontier_session(
            family="R",
            artifact_idx=0,
            examples=exs,
            out_dir=root / "f_r1_audit",
            frontier_solve_fn=lambda es: [{"case": e["case"], "passed": True, "has_answer": True, "termination": "final"} for e in es],
            interactions_call_fn=_mock_r1_calls,
            smoke_fn=lambda code, fam, dd: {"gate2_passed": True, "help_rc": 0, "output_snippet": "usage"},
            verify_tool_fn=None,
        )
        assert r1_calls["n"] == 2  # Text + Tool ONLY, ZERO repair calls leaked!
        assert meta_r1["rounds_used"] == 1
        assert meta_r1["round_history"][0]["runnable_lint_ok"] is True
        assert meta_r1["tool_F"]["linter_report"]["ok"] is False
        assert any("o2_hardcoded_constant" in e for e in meta_r1["tool_F"]["linter_report"]["hard_errors"])

    # --- B1: Subcommand-agnostic telemetry for tool_SelfCompile / tool_F (+ unmocked analyze_rq2 integration!) ---
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Direct unit checks across positional args, --flags, --help-only, and subprocess calls
        d_pos = root / "pos_r"
        d_pos.mkdir()
        (d_pos / "log.jsonl").write_text(
            json.dumps({"step": 1, "event": "tool_exec", "command": "python3 /work/tools/radiometry.py --help", "exit_code": 0, "output": "usage"}) + "\n"
            + json.dumps({"step": 2, "event": "tool_exec", "command": "python3 /work/tools/radiometry.py data/products cal_dir", "exit_code": 0, "output": "OK"}) + "\n"
            + json.dumps({"step": 3, "event": "tool_exec", "command": "python3 solve.py", "exit_code": 0, "output": "done"}) + "\n",
            encoding="utf-8",
        )
        (d_pos / "solve.py").write_text(
            "import json\np = 'cal_dir/B04.tif'\nopen('answer.json', 'w').write(json.dumps({'Z01': 0.5}))\n",
            encoding="utf-8",
        )
        m_pos = rp3.annotate_p3_author_tool_trajectory(d_pos, "R")
        assert m_pos["invoked_active_tool"] is True
        assert m_pos["active_tool_rc0"] is True
        assert m_pos["used_tool_output"] is True
        assert m_pos["read_raw_after_tool"] is False
        assert m_pos["used_tool_output_strict"] is True

        # --help only MUST NOT count as invocation!
        d_help = root / "help_only"
        d_help.mkdir()
        (d_help / "log.jsonl").write_text(
            json.dumps({"step": 1, "event": "tool_exec", "command": "python3 /work/tools/osm_graph.py --help", "exit_code": 0, "output": "usage"}) + "\n",
            encoding="utf-8",
        )
        m_help = rp3.annotate_p3_author_tool_trajectory(d_help, "N")
        assert m_help["invoked_active_tool"] is False and m_help["active_tool_rc0"] is False

        # Flag-based author CLI (`--in ... --out ...`)
        d_flag = root / "flag_n"
        d_flag.mkdir()
        (d_flag / "log.jsonl").write_text(
            json.dumps({"step": 1, "event": "tool_exec", "command": "python3 /work/tools/osm_graph.py --in data/roads.osm --out graph_out", "exit_code": 0, "output": "wrote graph"}) + "\n"
            + json.dumps({"step": 2, "event": "tool_exec", "command": "python3 route.py", "exit_code": 0, "output": "ok"}) + "\n",
            encoding="utf-8",
        )
        (d_flag / "route.py").write_text(
            "import json\nopen('graph_out/edges.csv')\nopen('answer.json', 'w').write('{}')\n",
            encoding="utf-8",
        )
        m_flag = rp3.annotate_p3_author_tool_trajectory(d_flag, "N")
        assert m_flag["invoked_active_tool"] is True and m_flag["active_tool_rc0"] is True and m_flag["used_tool_output_strict"] is True

        # 2. Unmocked `rq2_runner.analyze_rq2` + `rp3.enrich_p3_records` integration (when rq2_runner is importable)
        if importlib.util.find_spec("httpx") is not None:
            import rq2_runner as rr  # noqa: E402

            inst_dir = root / "unmocked_insts"
            cid = "rq2_r_001_vie_h1"
            (inst_dir / cid / "input" / "data").mkdir(parents=True)
            (inst_dir / cid / "hidden").mkdir(parents=True)
            (inst_dir / cid / "input" / "prompt.md").write_text("Task\n", encoding="utf-8")
            (inst_dir / cid / "hidden" / "truth.json").write_text(
                json.dumps({"case": cid, "tolerance": {"type": "abs", "value": 0.05}, "answer": {"Z01": 0.5}}),
                encoding="utf-8",
            )
            (inst_dir / cid / "hidden" / "audit.json").write_text(json.dumps({"variants": {}}), encoding="utf-8")
            (inst_dir / "manifest.json").write_text(
                json.dumps({"instances": [{"case": cid, "rq2_family": "R", "city": "vienna", "difficulty_h": 1, "stratum": "h1"}]}),
                encoding="utf-8",
            )
            out_dir = root / "unmocked_out"
            adir = out_dir / "tool_SelfCompile" / cid
            shutil.copytree(d_pos, adir)
            (adir / "answer.json").write_text(json.dumps({"Z01": 0.5}), encoding="utf-8")
            (adir / "result.json").write_text(
                json.dumps({"termination": "final", "llm_turns": 3, "seconds": 2.0, "has_answer": True, "completion_tokens": 400}),
                encoding="utf-8",
            )
            # First run frozen analyze_rq2 -> without subcommand 'calibrate', frozen annotator reports False
            rr.analyze_rq2(inst_dir, out_dir, ["tool_SelfCompile"], family="R")
            raw_recs = json.loads((out_dir / "rq2_records.json").read_text(encoding="utf-8"))
            assert raw_recs["tool_SelfCompile"][cid]["invoked_active_tool"] is False
            # Now run rp3.enrich_p3_records -> subcommand-agnostic telemetry restores True!
            enriched = rp3.enrich_p3_records(
                out_dir,
                family="R",
                arms=["tool_SelfCompile"],
                case_to_art={cid: "art_0"},
                policy_cache={
                    ("tool_SelfCompile", "art_0"): (
                        rp3.AgentPolicy(name="t"),
                        {"artifact_id": "art_0", "artifact_sha256": "a" * 64, "gate2_passed": True, "generation_order": None},
                    )
                },
            )
            assert enriched is not None
            er = enriched["tool_SelfCompile"][cid]
            assert er["invoked_active_tool"] is True
            assert er["invoked_active_tool_frozen"] is False
            assert er["invoked_active_tool_agnostic"] is True
            assert er["active_tool_rc0"] is True
            assert er["used_tool_output"] is True
            assert er["used_tool_output_strict"] is True
            assert er["telemetry_mode"] == "p3_symmetric_frozen_and_agnostic"

            # Also verify `a7_H` gets BOTH frozen and agnostic fields (`A4` symmetry)!
            adir_h = out_dir / "a7_H" / cid
            shutil.copytree(d_pos, adir_h)
            (adir_h / "answer.json").write_text(json.dumps({"Z01": 0.5}), encoding="utf-8")
            (adir_h / "result.json").write_text(
                json.dumps({"termination": "final", "llm_turns": 3, "seconds": 2.0, "has_answer": True, "completion_tokens": 400}),
                encoding="utf-8",
            )
            rr.analyze_rq2(inst_dir, out_dir, ["a7_H", "tool_SelfCompile"], family="R")
            en2 = rp3.enrich_p3_records(
                out_dir,
                family="R",
                arms=["a7_H", "tool_SelfCompile"],
                case_to_art={cid: "art_0"},
                policy_cache={
                    ("a7_H", "art_0"): (
                        rp3.AgentPolicy(name="h"),
                        {"artifact_id": "human", "artifact_sha256": "b" * 64, "gate2_passed": True, "generation_order": None},
                    ),
                    ("tool_SelfCompile", "art_0"): (
                        rp3.AgentPolicy(name="t"),
                        {"artifact_id": "art_0", "artifact_sha256": "a" * 64, "gate2_passed": True, "generation_order": None},
                    ),
                },
            )
            assert en2 is not None
            assert en2["a7_H"][cid]["invoked_active_tool_frozen"] is False
            assert en2["a7_H"][cid]["invoked_active_tool_agnostic"] is True
            assert en2["a7_H"][cid]["invoked_active_tool"] is True  # A4 symmetric primary union!
            assert en2["a7_H"][cid]["active_tool_rc0"] is True
            assert en2["a7_H"][cid]["used_tool_output_strict"] is True

    # --- P3: gen_p3_eval refuses non-empty out_dir without overwrite_out_dir=True ---
    if HAS_GEOSPATIAL:
        with tempfile.TemporaryDirectory() as td:
            non_empty = Path(td) / "existing_dir"
            non_empty.mkdir()
            (non_empty / "keep_me.txt").write_text("do not delete\n", encoding="utf-8")
            try:
                gp3.generate_p3_pool("author-dev", out_dir=non_empty, limit_per_family=1, overwrite_out_dir=False)
                raise AssertionError("Expected FileExistsError on non-empty out_dir without overwrite_out_dir")
            except FileExistsError as exc:
                assert "REFUSED" in str(exc) and "--overwrite-out-dir" in str(exc)
            assert (non_empty / "keep_me.txt").is_file()


# ---------------------------------------------------------------------------
# 10. REQ-002 Regression Suite: B1/B2 De-domainized Contracts, B3/A9 Guards, A4/C13 AST Subprocess, A5/A6 Best-Round & Fuse
# ---------------------------------------------------------------------------
def test_req002_de_domainized_contracts_guards_c13_and_best_round() -> None:
    # 1. B1/B2: ZERO domain-rule spoilers in FAMILY_TOOL_CONTRACTS or lint_tool_o2_compliance messages!
    spoilers = (
        "BOA_ADD_OFFSET", "absent tag means 0", "-1000", "2.75e-5", "-0.2", "QA_PIXEL",
        "motorway", "customers", "oneway", "roundabout", "node-via",
        "calendar_dates", "exact_times=1", "noon minus 12",
    )
    all_contracts = "\n".join(p3a.FAMILY_TOOL_CONTRACTS.values())
    for sp in spoilers:
        assert sp.lower() not in all_contracts.lower(), f"B1 VIOLATION: spoiler {sp!r} in FAMILY_TOOL_CONTRACTS!"

    lint_bad = p3a.lint_tool_o2_compliance(
        "import argparse\ndef f(x): return (x - 1000) * 0.0000275 - 0.2\n"
        "if __name__ == '__main__': argparse.ArgumentParser().parse_args()\n",
        "R",
    )
    assert not lint_bad["ok"]
    err_blob = "\n".join(lint_bad["hard_errors"])
    for sp in ("BOA_ADD_OFFSET", "MTL", "-1000", "2.75e-5", "absent"):
        assert sp.lower() not in err_blob.lower(), f"B1 VIOLATION: domain hint {sp!r} in linter error: {err_blob}"

    # A14: raw substring "-h" inside a string/comment MUST NOT satisfy has_help!
    no_help_src = "def f(): return 'non-human'\nif __name__ == '__main__': f()\n"
    r_nh = p3a.lint_tool_o2_compliance(no_help_src, "R")
    assert not r_nh["ok"] and r_nh["checks"]["has_cli_entrypoint"] is False

    # B2: symmetric check_capsule_format
    assert p3a.check_capsule_format("", "R")["ok"] is False
    assert p3a.check_capsule_format("```python\nx=1\n```", "R")["ok"] is False

    # 2. A4 / C13 counterexample: comment mentioning radiometry.py + subprocess.run(["gdalinfo", ...]) -> False!
    with tempfile.TemporaryDirectory() as td:
        d_c13 = Path(td)
        (d_c13 / "log.jsonl").write_text(
            json.dumps({"step": 1, "event": "tool_exec", "command": "python3 solve.py", "exit_code": 0, "output": "ok"}) + "\n",
            encoding="utf-8",
        )
        (d_c13 / "solve.py").write_text(
            "# Checked /work/tools/radiometry.py docs, decided to run gdalinfo instead\n"
            "import subprocess, json\n"
            "subprocess.run(['gdalinfo', 'data/B04.tif'], check=True)\n"
            "open('answer.json', 'w').write(json.dumps({'Z01': 0.1}))\n",
            encoding="utf-8",
        )
        m_c13 = rp3.annotate_p3_author_tool_trajectory(d_c13, "R")
        assert m_c13["invoked_active_tool"] is False, f"C13 false positive: {m_c13}"
        assert m_c13["active_tool_rc0"] is False

        # Positive AST subprocess test: radiometry.py inside the SAME subprocess.run call -> True!
        d_sub = Path(td) / "sub_ok"
        d_sub.mkdir()
        (d_sub / "log.jsonl").write_text(
            json.dumps({"step": 1, "event": "tool_exec", "command": "python3 run_cal.py", "exit_code": 0, "output": "ok"}) + "\n",
            encoding="utf-8",
        )
        (d_sub / "run_cal.py").write_text(
            "import subprocess, json\n"
            "subprocess.run(['python3', '/work/tools/radiometry.py', 'data/products', 'cal_out'], check=True)\n"
            "open('answer.json', 'w').write(json.dumps({'Z01': 0.5}))\n",
            encoding="utf-8",
        )
        m_sub = rp3.annotate_p3_author_tool_trajectory(d_sub, "R")
        assert m_sub["invoked_active_tool"] is True and m_sub["active_tool_rc0"] is True

    # 3. A6: _extract_code_block returns None on prose; best-round retention keeps round 2 over degraded round 3!
    assert p3a._extract_code_block("Sorry, I cannot write Python right now.") is None
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exs = _make_fake_examples(root, "N", n=6)
        r2_code = VALID_N_TOOL_SRC.replace("missing osm", "round2_best_marker")
        r3_code = VALID_N_TOOL_SRC.replace("missing osm", "round3_worse_marker")
        meta_best = p3a.author_self_compile_session(
            profile="qwen4",
            family="N",
            artifact_idx=0,
            examples=exs,
            out_dir=root / "best_sc",
            max_rounds=3,
            llm_call_fn=lambda msgs, rnd: {
                "content": (
                    "Plain prose with no code block" if rnd == 1
                    else (f"```python\n{r2_code}```" if rnd == 2 else f"```python\n{r3_code}```")
                ),
                "prompt_tokens": 400,
                "completion_tokens": 200,
            },
            smoke_fn=lambda code, fam, dd: {"gate2_passed": True, "gate2_help_passed": True, "help_rc": 0, "output_snippet": "ok"},
            verify_examples_fn=lambda code, es, rnd: [
                {"case": e["case"], "passed": (i < (4 if rnd == 2 else 1)), "has_answer": True, "termination": "final"}
                for i, e in enumerate(es)
            ],
        )
        assert meta_best["selected_round"] == 2
        assert meta_best["examples_passed"] == 4
        assert meta_best["usable_tool"] is True
        assert "round2_best_marker" in Path(meta_best["artifact_path"]).read_text(encoding="utf-8")

        # A5: gate2_help_passed=True with examples_passed=0 => usable_tool=False!
        meta_zero = p3a.author_self_compile_session(
            profile="qwen4",
            family="N",
            artifact_idx=1,
            examples=exs,
            out_dir=root / "zero_ex",
            max_rounds=1,
            llm_call_fn=lambda msgs, rnd: {"content": f"```python\n{VALID_N_TOOL_SRC}```", "prompt_tokens": 100, "completion_tokens": 100},
            smoke_fn=lambda code, fam, dd: {"gate2_passed": True, "gate2_help_passed": True, "help_rc": 0, "output_snippet": "ok"},
            verify_examples_fn=lambda code, es, rnd: [
                {"case": e["case"], "passed": False, "has_answer": True, "termination": "final"} for e in es
            ],
        )
        assert meta_zero["gate2_help_passed"] is True
        assert meta_zero["examples_passed"] == 0
        assert meta_zero["usable_tool"] is False

        # A6: GlobalBudgetFuse trips across frontier sessions!
        fuse = p3a.GlobalBudgetFuse(max_usd=0.01)
        fuse.add_cost(0.01)
        try:
            p3a.author_frontier_session(
                family="R",
                artifact_idx=0,
                examples=exs,
                out_dir=root / "tripped",
                budget_fuse=fuse,
                frontier_solve_fn=lambda es: [{"case": e["case"], "passed": True, "has_answer": True, "termination": "final"} for e in es],
                interactions_call_fn=lambda s, u, p: {"content": "x", "est_cost_usd": 0.005},
            )
            raise AssertionError("Expected GlobalBudgetFuse RuntimeError")
        except RuntimeError as exc:
            assert "BudgetFuse tripped" in str(exc)

    # 4. B3 & A9: BURNED_REGISTRY_P2A.json requirement + protected --overwrite-out-dir guard!
    with tempfile.TemporaryDirectory() as td:
        fake_repo = Path(td)
        (fake_repo / "benchmarks").mkdir()
        try:
            gp3.assert_p2a_burned_ledger_ready(repo_root=fake_repo)
            raise AssertionError("Should refuse missing BURNED_REGISTRY_P2A.json")
        except SystemExit as exc:
            assert "BURNED_REGISTRY_P2A.json" in str(exc)
        (fake_repo / "benchmarks" / "BURNED_REGISTRY_P2A.json").write_text(
            json.dumps({"entries": [{"case": "only_1"}]}), encoding="utf-8"
        )
        try:
            gp3.assert_p2a_burned_ledger_ready(repo_root=fake_repo)
            raise AssertionError("Should refuse BURNED_REGISTRY_P2A.json with != 90 entries")
        except SystemExit as exc:
            assert "expected 90" in str(exc)

    for bad_target in (
        REPO_ROOT,
        REPO_ROOT / "benchmarks",
        REPO_ROOT / "benchmarks" / "rq2_p2a_confirmatory",
        REPO_ROOT / "docs",
        REPO_ROOT / "tools_rq2",
        REPO_ROOT / "benchmarks" / ".cache" / "cities",
    ):
        try:
            gp3._assert_safe_overwrite_target(bad_target, repo_root=REPO_ROOT)
            raise AssertionError(f"Should refuse unsafe overwrite target {bad_target}")
        except ValueError as exc:
            assert "REFUSED" in str(exc)
    # Strict A9 allowlist MUST permit /tmp/... and unregistered benchmarks/rq2_p3_*,
    # while refusing benchmarks/rq2_p3_author_dev once registered in BURNED_REGISTRY_P3DEV.json!
    gp3._assert_safe_overwrite_target(Path("/tmp/p3_ok_test_dir"), repo_root=REPO_ROOT)
    gp3._assert_safe_overwrite_target(REPO_ROOT / "benchmarks" / "rq2_p3_unregistered_tmp", repo_root=REPO_ROOT)
    if (REPO_ROOT / "benchmarks" / "BURNED_REGISTRY_P3DEV.json").is_file():
        try:
            gp3._assert_safe_overwrite_target(REPO_ROOT / "benchmarks" / "rq2_p3_author_dev", repo_root=REPO_ROOT)
            raise AssertionError("Should refuse overwriting registered rq2_p3_author_dev")
        except ValueError as exc:
            assert "registered" in str(exc).lower()
    else:
        gp3._assert_safe_overwrite_target(REPO_ROOT / "benchmarks" / "rq2_p3_author_dev", repo_root=REPO_ROOT)

    # 5. REQ-003 residuals:
    #    - B2 empty-code tie-break (non-empty failing code outranks code-less round!)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exs = _make_fake_examples(root, "S", n=6)
        failing_code = VALID_S_TOOL_SRC.replace("bad date", "failing_round2_code")
        m_tie = p3a.author_self_compile_session(
            profile="qwen4",
            family="S",
            artifact_idx=2,
            examples=exs,
            out_dir=root / "tie_sc",
            max_rounds=2,
            llm_call_fn=lambda msgs, rnd: {
                "content": "No code fence at all" if rnd == 1 else f"```python\n{failing_code}```",
                "prompt_tokens": 100,
                "completion_tokens": 50,
            },
            smoke_fn=lambda code, fam, dd: {"gate2_passed": False, "gate2_help_passed": False, "help_rc": 1, "output_snippet": "err"},
            verify_examples_fn=lambda code, es, rnd: [{"case": e["case"], "passed": False, "has_answer": False, "termination": "max_steps"} for e in es],
        )
        assert m_tie["selected_round"] == 2
        assert "failing_round2_code" in Path(m_tie["artifact_path"]).read_text(encoding="utf-8")

        # - A4 `from subprocess import run` detected while C13 still rejected!
        d_from = root / "from_subproc"
        d_from.mkdir()
        (d_from / "log.jsonl").write_text(
            json.dumps({"step": 1, "event": "tool_exec", "command": "python3 s.py", "exit_code": 0, "output": "ok"}) + "\n",
            encoding="utf-8",
        )
        (d_from / "s.py").write_text(
            "from subprocess import run as srun\n"
            "srun(['python3', '/work/tools/radiometry.py', 'data/products', 'cal_out'], check=True)\n",
            encoding="utf-8",
        )
        assert rp3.annotate_p3_author_tool_trajectory(d_from, "R")["invoked_active_tool"] is True

        # - A6 cross-run persistent budget fuse + completed session resume
        f_root = root / "persisted_arts"
        s0 = f_root / "frontier" / "R" / "art_0"
        s0.mkdir(parents=True)
        (s0 / "t.txt").write_text("cap\n", encoding="utf-8")
        (s0 / "c.py").write_text(VALID_R_TOOL_SRC, encoding="utf-8")
        (s0 / "metadata.json").write_text(
            json.dumps({
                "family": "R",
                "artifact_id": "art_0",
                "est_cost_usd": 14.25,
                "text_F": {"artifact_path": str(s0 / "t.txt")},
                "tool_F": {"artifact_path": str(s0 / "c.py")},
            }),
            encoding="utf-8",
        )
        prior_spent = p3a.compute_existing_frontier_spent_usd(f_root)
        assert abs(prior_spent - 14.25) < 1e-6
        assert p3a._load_completed_session_meta(s0, is_frontier=True) is not None
        persisted_fuse = p3a.GlobalBudgetFuse(max_usd=15.0, initial_usd=prior_spent)
        assert persisted_fuse.can_launch() is True
        persisted_fuse.add_cost(0.80)
        assert persisted_fuse.can_launch() is False

        # - N1 & B3 content checks (exact 18 P3-dev seeds 8360..8377 & 90 P2a seeds 7300..7389)
        fake_repo2 = root / "repo_ledgers"
        (fake_repo2 / "benchmarks").mkdir(parents=True)
        # Wrong seeds on P2a ledger (90 entries but seeds 7000..7089 instead of 7300..7389) -> REFUSED!
        bad_p2a = {
            "entries": [
                {"suite": "rq2_p2a_confirmatory", "case": f"c_{i}", "family": ("RQ2_R" if i < 80 else "RQ2_R_oos"), "seed": 7000 + i}
                for i in range(90)
            ]
        }
        (fake_repo2 / "benchmarks" / "BURNED_REGISTRY_P2A.json").write_text(json.dumps(bad_p2a), encoding="utf-8")
        try:
            gp3.assert_p2a_burned_ledger_ready(repo_root=fake_repo2)
            raise AssertionError("Should refuse P2a ledger with wrong seed range")
        except SystemExit as exc:
            assert "7300..7389" in str(exc)

        # Missing BURNED_REGISTRY_P3DEV.json -> REFUSED!
        try:
            gp3.assert_p3dev_burned_ledger_ready(repo_root=fake_repo2)
            raise AssertionError("Should refuse missing BURNED_REGISTRY_P3DEV.json")
        except SystemExit as exc:
            assert "BURNED_REGISTRY_P3DEV.json" in str(exc)

    # - A3 deterministic pure-Python Student-t quantile accuracy (<1e-8 vs exact reference values)
    exact_t_refs = {
        1.0: 12.7062047362,
        2.0: 4.3026527297,
        2.5: 3.5746548420,
        6.0: 2.4469118511,
        120.0: 1.9799304051,
        10000.0: 1.9602012399,
    }
    for df_v, ref_t in exact_t_refs.items():
        got_t = ap3._t_crit_95(df_v)
        assert abs(got_t - ref_t) < 1e-8, f"A3 _t_crit_95({df_v})={got_t} != {ref_t}"

    # - A5 comparability note present in summarize_usable_tool_yield
    y_note = ap3.summarize_usable_tool_yield(None, {})
    assert "gate2_help_yield_rate" in y_note["usable_tool_comparability_note"]


# ---------------------------------------------------------------------------
# 11. Live Podman Gate-2 Smoke Test (explicit SKIP reporting when podman absent, `A13`)
# ---------------------------------------------------------------------------
def test_live_podman_gate2_smoke_test() -> str | None:
    if shutil.which("podman") is None:
        if "pytest" in sys.modules:
            sys.modules["pytest"].skip("podman binary not available inside container environment")
        return "SKIPPED (podman binary not available inside container environment)"
    ok = p3a.run_gate2_smoke_test(VALID_R_TOOL_SRC, "R")
    bad = p3a.run_gate2_smoke_test("def broken(:\n  pass\n", "R")
    assert ok["mode"] == "podman_oci" and ok["gate2_passed"] is True, f"Valid tool failed Gate-2: {ok}"
    assert bad["mode"] == "podman_oci" and bad["gate2_passed"] is False, f"Broken tool passed Gate-2: {bad}"
    return None


# ---------------------------------------------------------------------------
# 12. Zero Edits to Frozen Study-1 / P2a Files (vs `main` AND working tree)
# ---------------------------------------------------------------------------
_FROZEN_STUDY1_P2A_FILES: tuple[str, ...] = (
    "tools_rq2/capsules.py",
    "tools_rq2/radiometry.py",
    "tools_rq2/osm_graph.py",
    "tools_rq2/gtfs_service.py",
    "tools_rq2/deaccumulate.py",
    "tools_rq2/decoy_stats.py",
    "tools_rq2/opaque_pack.py",
    "rq2_runner.py",
    "run_rq2_p2a.py",
    "analyze_rq2_p2a.py",
    "analyze_rq2_confirmatory.py",
    "run_rq2_confirmatory.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "benchmarks/score.py",
    "eval_kernel.py",
    "policy.py",
    "sandbox_podman.py",
    "docs/PREREG_V1.md",
    "docs/PREREG_V2A.md",
    "benchmarks/BURNED_REGISTRY.json",
    "benchmarks/BURNED_REGISTRY_POSTPREG.json",
)


def test_zero_edits_to_frozen_study1_p2a_files() -> str | None:
    if shutil.which("git") is None:
        if "pytest" in sys.modules:
            sys.modules["pytest"].skip("git binary not available inside container environment")
        return "SKIPPED (git binary not available inside container environment)"
    proc = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(REPO_ROOT), "diff", "--name-only", "main", "--", *_FROZEN_STUDY1_P2A_FILES],
        capture_output=True,
        text=True,
        check=True,
    )
    modified = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert modified == [], f"HARD INVARIANT VIOLATED: modified frozen Study-1/P2a files vs main: {modified}"
    return None


def test_parallel_verify_workers_order_and_concurrency() -> None:
    import threading
    import time
    from unittest import mock

    import run_p3_authoring

    examples = [{"case": f"case_{i:02d}"} for i in range(6)]
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_score(*, example, attempt_dir, **kwargs):
        nonlocal active, peak
        idx = int(example["case"].split("_")[1])
        with lock:
            active += 1
            if active > peak:
                peak = active
        # Reverse delay so later cases finish first if parallel; order must stay preserved.
        time.sleep(0.05 * (6 - idx) * 0.25)
        with lock:
            active -= 1
        return {"case": example["case"], "passed": (idx % 2 == 0), "attempt_dir": str(attempt_dir)}

    with tempfile.TemporaryDirectory() as td:
        rd = Path(td)
        with mock.patch.object(run_p3_authoring, "_default_score_case_with_policy", side_effect=fake_score):
            res_serial = run_p3_authoring._score_examples_with_policy(
                policy=object(),
                examples=examples,
                model="m",
                profile_spec={},
                api_base_url="http://127.0.0.1:18000",
                api_style="vllm",
                work_root=rd,
                round_dir=rd / "serial",
                verify_workers=1,
            )
            assert [r["case"] for r in res_serial] == [e["case"] for e in examples]
            assert peak == 1, f"Expected serial peak=1, got {peak}"

            peak = 0
            res_par = run_p3_authoring._score_examples_with_policy(
                policy=object(),
                examples=examples,
                model="m",
                profile_spec={},
                api_base_url="http://127.0.0.1:18000",
                api_style="vllm",
                work_root=rd,
                round_dir=rd / "parallel",
                verify_workers=4,
            )
            assert [r["case"] for r in res_par] == [e["case"] for e in examples]
            assert peak >= 2, f"Expected concurrent execution (peak>=2), got {peak}"

        parsed = run_p3_authoring.build_arg_parser().parse_args(
            ["--mode", "self-both", "--profile", "qwen4", "--verify-workers", "6"]
        )
        assert parsed.verify_workers == 6


# ---------------------------------------------------------------------------
# 13. Pre-`p3-plan-v1` Hardening Tests (P3-1, P3-2, P3-3, P3-4 & Provenance)
# ---------------------------------------------------------------------------
def test_p3_1_authoring_transport_retry_and_fail_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="p3_1_") as td:
        root = Path(td)
        exs = _make_fake_examples(root, "R", n=1)
        ex = exs[0]
        (ex["case_dir"] / "hidden").mkdir(parents=True, exist_ok=True)
        (ex["case_dir"] / "hidden" / "truth.json").write_text(
            json.dumps({"case": ex["case"], "tolerance": {"type": "abs", "value": 0.05}, "answer": {"Z01": 0.5}}),
            encoding="utf-8",
        )
        prof_spec = p3a.LOCAL_AUTHOR_PROFILES["qwen4"]

        # A. 2 transient transport_error retries then success on 3rd attempt (with attempt_dir cleaned)
        adir_a = root / "attempt_a"
        adir_a.mkdir()
        (adir_a / "stale_marker.txt").write_text("stale", encoding="utf-8")
        calls_a = {"n": 0}
        sleeps_a: list[float] = []

        def _eval_recover(**kwargs):
            calls_a["n"] += 1
            ad = kwargs["attempt_dir"]
            assert not (ad / "stale_marker.txt").exists(), "attempt_dir not cleaned before attempt"
            ad.mkdir(parents=True, exist_ok=True)
            if calls_a["n"] <= 2:
                (ad / "stale_marker.txt").write_text("from_failed_try", encoding="utf-8")
                return {"termination": "transport_error", "llm_turns": 0, "has_answer": False, "error": "tunnel drop"}
            (ad / "answer.json").write_text(json.dumps({"Z01": 0.5}), encoding="utf-8")
            return {"termination": "final", "llm_turns": 2, "has_answer": True, "completion_tokens": 120}

        res_a = p3a._default_score_case_with_policy(
            policy=object(),
            example=ex,
            model="qwen4-35b-a3b",
            profile_spec=prof_spec,
            api_base_url="http://127.0.0.1:18000/v1/chat/completions",
            api_style="vllm",
            work_root=root / "work",
            attempt_dir=adir_a,
            evaluate_fn=_eval_recover,
            sleep_fn=sleeps_a.append,
        )
        assert calls_a["n"] == 3
        assert sleeps_a == [5.0, 10.0]
        assert res_a["passed"] is True
        assert res_a["attempt_retries_used"] == 2

        # B. Persistent transport_error raises RuntimeError after 2 retries -> prevents poisoned metadata.json!
        calls_b = {"n": 0}
        sleeps_b: list[float] = []

        def _eval_always_transport(**kwargs):
            calls_b["n"] += 1
            return {"termination": "transport_error", "llm_turns": 0, "has_answer": False, "error": "conn reset"}

        sc_out = root / "sc_poison_guard"
        try:
            p3a.author_self_compile_session(
                profile="qwen4",
                family="R",
                artifact_idx=0,
                examples=exs,
                out_dir=sc_out,
                max_rounds=1,
                llm_call_fn=lambda msgs, rnd: {"content": f"```python\n{VALID_R_TOOL_SRC}```"},
                smoke_fn=lambda code, fam, dd: {"gate2_passed": True, "help_rc": 0, "output_snippet": "ok"},
                verify_examples_fn=lambda code, es, rnd: [
                    p3a._default_score_case_with_policy(
                        policy=object(),
                        example=e,
                        model="qwen4-35b-a3b",
                        profile_spec=prof_spec,
                        api_base_url="http://127.0.0.1:18000/v1/chat/completions",
                        api_style="vllm",
                        work_root=root / "work",
                        attempt_dir=sc_out / f"verify_round_{rnd}" / e["case"],
                        evaluate_fn=_eval_always_transport,
                        sleep_fn=sleeps_b.append,
                    )
                    for e in es
                ],
            )
            raise AssertionError("Expected RuntimeError on persistent transport_error")
        except RuntimeError as exc:
            assert "transport_error" in str(exc)
        assert calls_b["n"] == 3
        assert sleeps_b == [5.0, 10.0]
        assert not (sc_out / "metadata.json").exists(), "metadata.json MUST NOT be written after transport_error"

        # C. infra_error & zero-turn api_error raise RuntimeError immediately (zero retries)
        for bad_term, turns in (("infra_error", 0), ("api_error", 0)):
            n_calls = {"n": 0}

            def _eval_bad(**kwargs):
                n_calls["n"] += 1
                return {"termination": bad_term, "llm_turns": turns, "has_answer": False, "error": "HTTP 401"}

            try:
                p3a._default_score_case_with_policy(
                    policy=object(),
                    example=ex,
                    model="qwen4-35b-a3b",
                    profile_spec=prof_spec,
                    api_base_url="http://127.0.0.1:18000/v1/chat/completions",
                    api_style="vllm",
                    work_root=root / "work",
                    attempt_dir=root / f"bad_{bad_term}",
                    evaluate_fn=_eval_bad,
                    sleep_fn=lambda _: None,
                )
                raise AssertionError(f"Expected RuntimeError for {bad_term} (llm_turns={turns})")
            except RuntimeError as exc:
                assert bad_term in str(exc)
            assert n_calls["n"] == 1

        # D. Non-zero-turn api_error (llm_turns > 0) returns scored dict without raising
        res_nz = p3a._default_score_case_with_policy(
            policy=object(),
            example=ex,
            model="qwen4-35b-a3b",
            profile_spec=prof_spec,
            api_base_url="http://127.0.0.1:18000/v1/chat/completions",
            api_style="vllm",
            work_root=root / "work",
            attempt_dir=root / "nz_api_err",
            evaluate_fn=lambda **kw: {"termination": "api_error", "llm_turns": 2, "has_answer": False},
            sleep_fn=lambda _: None,
        )
        assert res_nz["termination"] == "api_error" and res_nz["passed"] is False


def test_p3_2_stale_verify_round_and_partial_attempt_cleanup() -> None:
    with tempfile.TemporaryDirectory(prefix="p3_2_") as td:
        root = Path(td)
        exs = _make_fake_examples(root, "R", n=2)
        for ex in exs:
            (ex["case_dir"] / "hidden").mkdir(parents=True, exist_ok=True)
            (ex["case_dir"] / "hidden" / "truth.json").write_text(
                json.dumps({"case": ex["case"], "tolerance": {"type": "abs", "value": 0.05}, "answer": {"Z01": 0.5}}),
                encoding="utf-8",
            )

        # 1. Stale verify_round_{1,2,3} cleaned at start of author_self_compile_session & author_self_refine_session
        for kind in ("sc", "sr"):
            sdir = root / f"stale_{kind}"
            for r in (1, 2, 3):
                stale_ans = sdir / f"verify_round_{r}" / exs[0]["case"] / "answer.json"
                stale_ans.parent.mkdir(parents=True, exist_ok=True)
                stale_ans.write_text('{"Z01": 0.5}\n', encoding="utf-8")

            def _check_clean_then_pass(code_or_cap, es, rnd, _sdir=sdir):
                for rr in (1, 2, 3):
                    assert not (_sdir / f"verify_round_{rr}").exists(), f"Stale verify_round_{rr} survived"
                return [{"case": e["case"], "passed": True, "has_answer": True, "termination": "final"} for e in es]

            if kind == "sc":
                p3a.author_self_compile_session(
                    profile="qwen4",
                    family="R",
                    artifact_idx=0,
                    examples=exs,
                    out_dir=sdir,
                    max_rounds=1,
                    llm_call_fn=lambda msgs, rnd: {"content": f"```python\n{VALID_R_TOOL_SRC}```"},
                    smoke_fn=lambda code, fam, dd: {"gate2_passed": True, "help_rc": 0, "output_snippet": "ok"},
                    verify_examples_fn=_check_clean_then_pass,
                )
            else:
                p3a.author_self_refine_session(
                    profile="qwen4",
                    family="R",
                    artifact_idx=0,
                    examples=exs,
                    out_dir=sdir,
                    max_rounds=1,
                    llm_call_fn=lambda msgs, rnd: {"content": "<capsule>Clean rules.</capsule>"},
                    verify_examples_fn=_check_clean_then_pass,
                )

        # 2. _default_score_case_with_policy cleans stale answer.json so a failing attempt isn't falsely scored PASS
        stale_adir = root / "stale_attempt"
        stale_adir.mkdir()
        (stale_adir / "answer.json").write_text(json.dumps({"Z01": 0.5}), encoding="utf-8")
        res_clean = p3a._default_score_case_with_policy(
            policy=object(),
            example=exs[0],
            model="qwen4-35b-a3b",
            profile_spec=p3a.LOCAL_AUTHOR_PROFILES["qwen4"],
            api_base_url="http://127.0.0.1:18000/v1/chat/completions",
            api_style="vllm",
            work_root=root / "work",
            attempt_dir=stale_adir,
            evaluate_fn=lambda **kw: (kw["attempt_dir"].mkdir(parents=True, exist_ok=True) or {
                "termination": "max_steps", "llm_turns": 40, "has_answer": False
            }),
            sleep_fn=lambda _: None,
        )
        assert res_clean["passed"] is False, "Stale answer.json contaminated new failing attempt"

        # 3. run_rq2_p3 cleans partial attempt dir lacking result.json before launching attempt
        inst_dir = root / "insts"
        inst_meta = []
        for i in range(1, 4):
            cid = f"rq2_r_{i:03d}_{rp3.CITIES_ORDER[(i - 1) % 4][:3]}_h1"
            (inst_dir / cid / "input" / "data").mkdir(parents=True)
            (inst_dir / cid / "input" / "prompt.md").write_text("Task\n", encoding="utf-8")
            inst_meta.append({"case": cid, "rq2_family": "R", "city": rp3.CITIES_ORDER[(i - 1) % 4], "difficulty_h": 1})
        (inst_dir / "manifest.json").write_text(json.dumps({"instances": inst_meta}), encoding="utf-8")
        man_p = root / "empty_arts.json"
        man_p.write_text(json.dumps({}), encoding="utf-8")
        out_dir = root / "p3_out"
        partial_dir = out_dir / "a5_H" / inst_meta[0]["case"]
        partial_dir.mkdir(parents=True)
        (partial_dir / "answer.json").write_text('{"Z01": 0.5}\n', encoding="utf-8")
        # Intentionally NO result.json in partial_dir!

        saw_clean = {"checked": False}

        def _fake_eval_check_clean(**kwargs):
            ad = kwargs["attempt_dir"]
            if ad == partial_dir:
                assert not (ad / "answer.json").exists(), "Partial attempt dir with stale answer.json was NOT cleaned"
                saw_clean["checked"] = True
            ad.mkdir(parents=True, exist_ok=True)
            return {"termination": "final", "llm_turns": 2, "seconds": 0.5, "has_answer": False}

        rp3.run_p3_family(
            inst_dir,
            man_p,
            out_dir,
            family="R",
            profile="qwen4",
            arms=["a5_H"],
            workers=1,
            allow_dirty=True,
            evaluate_fn=_fake_eval_check_clean,
            analyze_fn=lambda *a, **kw: {"ok": True},
        )
        assert saw_clean["checked"] is True


def test_p3_3_usable_tool_persisted_and_classified_accurately() -> None:
    with tempfile.TemporaryDirectory(prefix="p3_3_") as td:
        root = Path(td)
        art_dir = root / "arts"
        art_dir.mkdir()
        sc_p = art_dir / "sc.py"
        tf_p = art_dir / "tf.py"
        sr_p = art_dir / "sr.txt"
        cf_p = art_dir / "cf.txt"
        sc_p.write_text(VALID_R_TOOL_SRC, encoding="utf-8")
        tf_p.write_text(VALID_R_TOOL_SRC, encoding="utf-8")
        sr_p.write_text("Refined prose.\n", encoding="utf-8")
        cf_p.write_text("Frontier prose.\n", encoding="utf-8")

        # Crucial P3-3 trap case: gate2_passed=True, examples_passed=0 -> usable_tool=False!
        art_man = {
            "tool_SelfCompile": {
                "qwen4": {
                    "R": {
                        aid: {
                            "artifact_path": str(sc_p),
                            "artifact_sha256": p3a.sha256_text(VALID_R_TOOL_SRC),
                            "gate2_passed": True,
                            "examples_passed": 0,
                            "usable_tool": False,
                        }
                        for aid in rp3.P3_ARTIFACT_IDS
                    }
                }
            },
            "text_SelfRefine": {
                "qwen4": {"R": {aid: {"artifact_path": str(sr_p), "artifact_sha256": p3a.sha256_text(sr_p.read_text())} for aid in rp3.P3_ARTIFACT_IDS}}
            },
            "frontier": {
                "R": {
                    aid: {
                        "generation_order": p3a.get_frontier_generation_order("R", i),
                        "text_F": {"artifact_path": str(cf_p), "artifact_sha256": p3a.sha256_text(cf_p.read_text())},
                        "tool_F": {
                            "artifact_path": str(tf_p),
                            "artifact_sha256": p3a.sha256_text(VALID_R_TOOL_SRC),
                            "gate2_passed": True,
                            "examples_passed": 5,
                            "usable_tool": True,
                        },
                    }
                    for i, aid in enumerate(rp3.P3_ARTIFACT_IDS)
                }
            },
        }
        expected_usable = {
            "a5_H": None,
            "a7_H": True,
            "tool_SelfCompile": False,
            "text_SelfRefine": None,
            "text_F": None,
            "tool_F": True,
        }
        policy_cache: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
        for arm, exp_u in expected_usable.items():
            for aid in rp3.P3_ARTIFACT_IDS:
                pol, prov = rp3.make_p3_policy(
                    arm, "R", profile="qwen4", artifact_id=aid, artifacts_manifest=art_man
                )
                assert prov["usable_tool"] is exp_u, f"{arm}: expected usable_tool={exp_u}, got {prov['usable_tool']}"
                policy_cache[(arm, aid)] = (pol, prov)

        inst_dir = root / "insts"
        inst_meta = []
        for i in range(1, 4):
            cid = f"rq2_r_{i:03d}_{rp3.CITIES_ORDER[(i - 1) % 4][:3]}_h1"
            (inst_dir / cid / "input" / "data").mkdir(parents=True)
            (inst_dir / cid / "input" / "prompt.md").write_text("Task\n", encoding="utf-8")
            inst_meta.append({"case": cid, "rq2_family": "R", "city": rp3.CITIES_ORDER[(i - 1) % 4], "difficulty_h": 1})
        (inst_dir / "manifest.json").write_text(json.dumps({"instances": inst_meta}), encoding="utf-8")
        man_p = root / "art_man.json"
        man_p.write_text(json.dumps(art_man), encoding="utf-8")
        out_dir = root / "out"

        def _fake_eval(**kw):
            kw["attempt_dir"].mkdir(parents=True, exist_ok=True)
            return {"termination": "final", "llm_turns": 2, "seconds": 0.5, "has_answer": True}

        rp3.run_p3_family(
            inst_dir,
            man_p,
            out_dir,
            family="R",
            profile="qwen4",
            workers=1,
            allow_dirty=True,
            evaluate_fn=_fake_eval,
            analyze_fn=lambda *a, **kw: {"ok": True},
        )
        # Verify result.json has exact usable_tool on every arm!
        for arm, exp_u in expected_usable.items():
            rf = out_dir / arm / inst_meta[0]["case"] / "result.json"
            rdata = json.loads(rf.read_text(encoding="utf-8"))
            assert "usable_tool" in rdata and rdata["usable_tool"] is exp_u

        # Verify enrich_p3_records propagates usable_tool=False (preventing analyze_rq2_p3 fallback to gate2_passed=True!)
        # Also verify NB-3: pre-existing `"usable_tool": None` in rq2_records.json is upgraded to the true boolean!
        part = json.loads((out_dir / "artifact_partition.json").read_text(encoding="utf-8"))
        base_recs = {
            arm: {
                m["case"]: {"case": m["case"], "pass": True, "termination": "final", "usable_tool": None}
                for m in inst_meta
            }
            for arm in rp3.P3_ARMS
        }
        (out_dir / "rq2_records.json").write_text(json.dumps(base_recs), encoding="utf-8")
        enriched = rp3.enrich_p3_records(
            out_dir,
            family="R",
            arms=list(rp3.P3_ARMS),
            case_to_art=part["case_to_artifact"],
            policy_cache=policy_cache,
        )
        assert enriched is not None
        for arm, exp_u in expected_usable.items():
            for m in inst_meta:
                assert enriched[arm][m["case"]]["usable_tool"] is exp_u

        # End-to-end check with analyze_rq2_p3.summarize_usable_tool_yield
        yld = ap3.summarize_usable_tool_yield(None, {"R": {"qwen4": enriched}})
        sc_itt = yld["itt_vs_conditional"]["tool_SelfCompile"]
        assert sc_itt["conditional_gate2_passed"]["n"] == 3
        assert sc_itt["conditional_usable_tool_passed"]["n"] == 0
        assert sc_itt["conditional_usable_tool_failed"]["n"] == 3


def test_p3_4_preflight_zero_turn_api_cache_frontier_fallback_and_provenance() -> None:
    # 1. Podman + /v1/models auth preflight guards in BOTH run_rq2_p3 and run_p3_authoring
    class _FakeResp:
        def __init__(self, status_code: int, text: str = ""):
            self.status_code = status_code
            self.text = text

    for fn_name, fn in (
        ("run_rq2_p3", rp3.preflight_live_p3_runtime),
        ("run_p3_authoring", p3a.preflight_live_authoring_runtime),
    ):
        # Non-podman refused without allow_non_podman
        try:
            fn(
                api_base_url="http://127.0.0.1:18000/v1/chat/completions",
                allow_non_podman=False,
                sandbox_mode="bwrap",
                api_key="tok",
                http_get_fn=lambda url, **kw: _FakeResp(200, '{"data":[]}'),
            )
            raise AssertionError(f"{fn_name} should refuse non-podman sandbox")
        except RuntimeError as exc:
            assert "GEO_RSI_SANDBOX_MODE=podman" in str(exc)

        # Missing podman binary refused fail-closed when sandbox_mode == "podman" (`NB-2`)
        try:
            fn(
                api_base_url="http://127.0.0.1:18000/v1/chat/completions",
                allow_non_podman=False,
                sandbox_mode="podman",
                api_key="tok",
                http_get_fn=lambda url, **kw: _FakeResp(200, '{"data":[]}'),
                which_fn=lambda _: None,
            )
            raise AssertionError(f"{fn_name} should refuse missing podman binary")
        except RuntimeError as exc:
            assert "podman" in str(exc) and "PATH" in str(exc)

        # HTTP 401 refused fail-closed
        try:
            fn(
                api_base_url="http://127.0.0.1:18000/v1/chat/completions",
                allow_non_podman=False,
                sandbox_mode="podman",
                api_key="bad-key",
                http_get_fn=lambda url, **kw: _FakeResp(401, "Unauthorized"),
                which_fn=lambda _: "/usr/bin/podman",
            )
            raise AssertionError(f"{fn_name} should refuse HTTP 401")
        except RuntimeError as exc:
            assert "401" in str(exc)

        # Podman + 200 succeeds and probes /v1/models with Bearer header
        seen: dict[str, Any] = {}

        def _ok_get(url: str, *, headers: dict[str, str], timeout: float):
            seen["url"] = url
            seen["headers"] = headers
            return _FakeResp(200, '{"data":[{"id":"qwen4"}]}')

        rep = fn(
            api_base_url="http://127.0.0.1:18000/v1/chat/completions",
            allow_non_podman=True,
            sandbox_mode="bwrap",
            api_key="secret-test-tok",
            http_get_fn=_ok_get,
        )
        assert rep["status_code"] == 200
        assert seen["url"] == "http://127.0.0.1:18000/v1/models"
        assert seen["headers"].get("Authorization") == "Bearer secret-test-tok"

    assert rp3.build_arg_parser().parse_args(["--profile", "qwen4", "--allow-non-podman"]).allow_non_podman is True
    assert p3a.build_arg_parser().parse_args(["--mode", "self-both", "--profile", "qwen4", "--allow-non-podman"]).allow_non_podman is True

    # 2. Zero-turn api_error AND zero-turn infra_error excluded from resume cache hit while non-zero-turn api_error stays cached (`P3-4` / `NB-2`)
    with tempfile.TemporaryDirectory(prefix="p3_4_cache_") as td:
        root = Path(td)
        inst_dir = root / "insts"
        inst_meta = []
        for i in range(1, 5):
            cid = f"rq2_r_{i:03d}_{rp3.CITIES_ORDER[(i - 1) % 4][:3]}_h1"
            (inst_dir / cid / "input" / "data").mkdir(parents=True)
            (inst_dir / cid / "input" / "prompt.md").write_text("Task\n", encoding="utf-8")
            inst_meta.append({"case": cid, "rq2_family": "R", "city": rp3.CITIES_ORDER[(i - 1) % 4], "difficulty_h": 1})
        (inst_dir / "manifest.json").write_text(json.dumps({"instances": inst_meta}), encoding="utf-8")
        man_p = root / "man.json"
        man_p.write_text(json.dumps({}), encoding="utf-8")
        out_dir = root / "out"

        c_zero_api, c_zero_infra, c_nonzero_api, c_ok = [m["case"] for m in inst_meta]
        for cid, rec in (
            (c_zero_api, {"termination": "api_error", "llm_turns": 0, "has_answer": False}),
            (c_zero_infra, {"termination": "infra_error", "llm_turns": 0, "has_answer": False}),
            (c_nonzero_api, {"termination": "api_error", "llm_turns": 2, "has_answer": False}),
            (c_ok, {"termination": "final", "llm_turns": 3, "has_answer": True}),
        ):
            d = out_dir / "a5_H" / cid
            d.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps(rec), encoding="utf-8")

        executed_cids: list[str] = []

        def _fake_eval(**kw):
            ad = kw["attempt_dir"]
            executed_cids.append(ad.name)
            ad.mkdir(parents=True, exist_ok=True)
            return {"termination": "final", "llm_turns": 2, "seconds": 0.5, "has_answer": True}

        rp3.run_p3_family(
            inst_dir,
            man_p,
            out_dir,
            family="R",
            profile="qwen4",
            arms=["a5_H"],
            workers=1,
            allow_dirty=True,
            evaluate_fn=_fake_eval,
            analyze_fn=lambda *a, **kw: {"ok": True},
        )
        assert set(executed_cids) == {c_zero_api, c_zero_infra}, (
            f"Expected ONLY zero-turn api_error & infra_error to re-run, got {executed_cids}"
        )

    # 3. Frontier artifact fail-closed & SHA-verified fallback (with CWD isolation regression test for B1!)
    with tempfile.TemporaryDirectory(prefix="p3_4_fb_") as td:
        base_tmp = Path(td)
        fake_repo = base_tmp / "fake_repo"
        decoy_cwd = base_tmp / "decoy_cwd"
        fb_dir = fake_repo / "results" / "rq2_p3_frontier_authoring" / "frontier" / "R" / "art_0"
        fb_dir.mkdir(parents=True)
        txt_body = "Read BOA_ADD_OFFSET dynamically. Mask QA bits.\n"
        (fb_dir / "text_F_capsule.txt").write_text(txt_body, encoding="utf-8")
        (fb_dir / "tool_F_artifact.py").write_text(VALID_R_TOOL_SRC, encoding="utf-8")

        # Decoy file at the SAME relative path inside os.getcwd() — MUST NEVER be consulted when repo_root=fake_repo (B1)!
        decoy_art = decoy_cwd / "runs" / "rq2_p3_artifacts" / "frontier" / "R" / "art_0" / "text_F_capsule.txt"
        decoy_art.parent.mkdir(parents=True)
        decoy_art.write_text("DECOY FROM CWD THAT MUST BE IGNORED\n", encoding="utf-8")

        # Manifest points to git-ignored runs/rq2_p3_artifacts/frontier/... which does NOT exist in fake_repo!
        f_man = {
            "frontier": {
                "R": {
                    "art_0": {
                        "generation_order": "text_first",
                        "model": "gemini-4-neon",
                        "text_F": {
                            "artifact_path": "runs/rq2_p3_artifacts/frontier/R/art_0/text_F_capsule.txt",
                            "artifact_sha256": p3a.sha256_text(txt_body),
                            "word_count": 7,
                            "soft_word_cap": 261,
                        },
                        "tool_F": {
                            "artifact_path": "runs/rq2_p3_artifacts/frontier/R/art_0/tool_F_artifact.py",
                            "artifact_sha256": p3a.sha256_text(VALID_R_TOOL_SRC),
                            "linter_report": p3a.lint_tool_o2_compliance(VALID_R_TOOL_SRC, "R"),
                            "gate2_passed": True,
                            "usable_tool": True,
                        },
                    }
                }
            }
        }
        orig_cwd = os.getcwd()
        try:
            os.chdir(decoy_cwd)
            # Fallback resolves cleanly from fake_repo with exact SHA verification, ignoring decoy_cwd!
            pol_t, prov_t = rp3.make_p3_policy("text_F", "R", profile="qwen4", artifact_id="art_0", artifacts_manifest=f_man, repo_root=fake_repo)
            assert "BOA_ADD_OFFSET" in pol_t.system_prompt and "DECOY" not in pol_t.system_prompt
            assert prov_t["artifact_sha256"] == p3a.sha256_text(txt_body)
            pol_c, prov_c = rp3.make_p3_policy("tool_F", "R", profile="qwen4", artifact_id="art_0", artifacts_manifest=f_man, repo_root=fake_repo)
            assert pol_c.workspace_tools["radiometry.py"] == VALID_R_TOOL_SRC and prov_c["usable_tool"] is True
            tpl = p3a.generate_clause_branch_audit_template(f_man, repo_root=fake_repo)
            assert tpl["n_pairs"] == 1 and len(tpl["pairs"][0]["prose_clauses"]) >= 2 and len(tpl["pairs"][0]["tool_branches"]) >= 2

            # Tampered fallback SHA -> fail closed with ValueError in BOTH modules
            (fb_dir / "text_F_capsule.txt").write_text("TAMPERED\n", encoding="utf-8")
            for label, call in (
                ("rp3", lambda: rp3.make_p3_policy("text_F", "R", profile="qwen4", artifact_id="art_0", artifacts_manifest=f_man, repo_root=fake_repo)),
                ("p3a", lambda: p3a.generate_clause_branch_audit_template(f_man, repo_root=fake_repo)),
            ):
                try:
                    call()
                    raise AssertionError(f"{label} should reject tampered frontier fallback SHA")
                except ValueError as exc:
                    assert "SHA mismatch" in str(exc)

            # Missing both primary and fallback -> fail closed with FileNotFoundError (never silent "" and never decoy_cwd!)
            (fb_dir / "text_F_capsule.txt").unlink()
            for label, call in (
                ("rp3", lambda: rp3.make_p3_policy("text_F", "R", profile="qwen4", artifact_id="art_0", artifacts_manifest=f_man, repo_root=fake_repo)),
                ("p3a", lambda: p3a.generate_clause_branch_audit_template(f_man, repo_root=fake_repo)),
            ):
                try:
                    call()
                    raise AssertionError(f"{label} should fail closed on missing frontier artifact")
                except FileNotFoundError:
                    pass

            # NB-1 checks: repo-relative path formatting, CWD-independent _load_completed_session_meta,
            # and clean-checkout frontier manifest seeding!
            rel_stored = p3a._format_stored_artifact_path(
                fake_repo / "runs" / "rq2_p3_artifacts" / "tool_SelfCompile" / "qwen4" / "R" / "art_0" / "artifact.py",
                repo_root=fake_repo,
            )
            assert rel_stored == "runs/rq2_p3_artifacts/tool_SelfCompile/qwen4/R/art_0/artifact.py"
            sess_dir = fake_repo / "runs" / "rq2_p3_artifacts" / "tool_SelfCompile" / "qwen4" / "R" / "art_0"
            sess_dir.mkdir(parents=True)
            (sess_dir / "artifact.py").write_text(VALID_R_TOOL_SRC, encoding="utf-8")
            (sess_dir / "metadata.json").write_text(json.dumps({"artifact_path": rel_stored}), encoding="utf-8")
            assert p3a._load_completed_session_meta(sess_dir, is_frontier=False, repo_root=fake_repo) is not None

            archive_man = fake_repo / "results" / "rq2_p3_frontier_authoring" / "artifacts_manifest.json"
            archive_man.write_text(json.dumps(f_man), encoding="utf-8")
            seeded = p3a._load_initial_artifacts_manifest(fake_repo / "runs" / "rq2_p3_artifacts", repo_root=fake_repo)
            assert "R" in seeded["frontier"] and "art_0" in seeded["frontier"]["R"]
        finally:
            os.chdir(orig_cwd)

    # 4. P3_PROVENANCE_FILES includes gen_rq2_rns.py and burned ledgers (handled gracefully when optional ledgers exist)
    assert "benchmarks/gen_rq2_rns.py" in rp3.P3_PROVENANCE_FILES
    assert "benchmarks/BURNED_REGISTRY_P2A.json" in rp3.P3_PROVENANCE_FILES
    assert "benchmarks/BURNED_REGISTRY_P3DEV.json" in rp3.P3_PROVENANCE_FILES
    prov = rp3.collect_p3_code_integrity_provenance(REPO_ROOT)
    assert "benchmarks/gen_rq2_rns.py" in prov["file_shas"]
    if (REPO_ROOT / "benchmarks" / "BURNED_REGISTRY_P3DEV.json").is_file():
        assert "benchmarks/BURNED_REGISTRY_P3DEV.json" in prov["file_shas"]
    # 5. Pre-eval p3-plan-v1.1 fix: local 30B self-authoring budget raised 12288 -> 32768
    assert p3a.LOCAL_SELF_AUTHOR_MAX_TOKENS == 32768


def main() -> int:
    tests = (
        test_frontier_counterbalanced_order_and_zero_dollar_guard,
        test_self_compile_and_self_refine_symmetric_3round_loop,
        test_itt_broken_tool_retention,
        test_o2_hardcoded_constant_and_oracle_linter,
        test_clause_to_branch_bijection_audit_template,
        test_p3_generator_guards_and_struct_key_collision,
        test_balanced_13_13_14_artifact_partition_and_policy_mounting,
        test_two_level_analyze_rq2_p3_variance_and_itt_yield,
        test_b1_b2_p3_audit_regressions,
        test_req002_de_domainized_contracts_guards_c13_and_best_round,
        test_live_podman_gate2_smoke_test,
        test_zero_edits_to_frozen_study1_p2a_files,
        test_parallel_verify_workers_order_and_concurrency,
        test_p3_1_authoring_transport_retry_and_fail_closed,
        test_p3_2_stale_verify_round_and_partial_attempt_cleanup,
        test_p3_3_usable_tool_persisted_and_classified_accurately,
        test_p3_4_preflight_zero_turn_api_cache_frontier_fallback_and_provenance,
    )
    n_passed = 0
    n_skipped = 0
    for fn in tests:
        res = fn()
        if isinstance(res, str) and res.startswith("SKIPPED"):
            n_skipped += 1
            print(f"SKIP {fn.__name__}: {res}", flush=True)
        else:
            n_passed += 1
            print(f"PASS {fn.__name__}", flush=True)
    print(
        f"test_p3_pipeline SUMMARY: {n_passed} PASSED, {n_skipped} SKIPPED, 0 FAILED "
        f"(total={len(tests)}, HAS_GEOSPATIAL={HAS_GEOSPATIAL})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
