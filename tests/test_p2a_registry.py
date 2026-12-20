"""Unit tests for multi-ledger burned registry (N7/P9), P2a/P2b/P3 seed bands, and p2a-confirmatory guards."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks import gen_rq2_rns, registry  # noqa: E402


def _write_minimal_case(
    suite_dir: Path,
    cid: str,
    meta: dict,
    *,
    prompt_text: str = "Test prompt\n",
    truth_obj: dict | None = None,
    data_payload: bytes = b"dummy-payload\n",
) -> None:
    cdir = suite_dir / cid
    (cdir / "input" / "data").mkdir(parents=True, exist_ok=True)
    (cdir / "hidden").mkdir(parents=True, exist_ok=True)
    (cdir / "input" / "prompt.md").write_text(prompt_text, encoding="utf-8")
    (cdir / "input" / "data" / "sample.bin").write_bytes(data_payload)
    (cdir / "hidden" / "truth.json").write_text(
        json.dumps(truth_obj or {"case": cid, "tolerance": {"type": "abs", "value": 0.1}, "answer": {"Z01": 0.5}}),
        encoding="utf-8",
    )
    manifest_p = suite_dir / "manifest.json"
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
    else:
        man = {"suite": suite_dir.name, "instances": []}
    man["instances"].append({"case": cid, **meta})
    manifest_p.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")


def test_multi_ledger_discovery_and_merge_680():
    paths = registry.discover_registry_paths()
    names = [p.name for p in paths]
    assert "BURNED_REGISTRY.json" in names
    assert "BURNED_REGISTRY_POSTPREG.json" in names

    merged = registry.load_registry()
    expected_total = sum(registry.load_registry(p)["n_burned"] for p in paths)
    assert merged["n_burned"] >= 680, f"Expected >= 680 merged burned entries, got {merged['n_burned']}"
    assert merged["n_burned"] == expected_total, (
        f"Merged count {merged['n_burned']} != sum of discovered ledgers {expected_total}"
    )
    assert "rq2_rns_confirmatory_7000" in merged["suites"]
    assert len(merged["registry_paths"]) == len(paths) and len(paths) >= 2

    # Explicit single-path overrides must load ONLY that requested ledger
    pre_only = registry.load_registry(registry.DEFAULT_REGISTRY_PATH)
    post_only = registry.load_registry(registry.BENCH_ROOT / "BURNED_REGISTRY_POSTPREG.json")
    assert pre_only["n_burned"] == 380
    assert post_only["n_burned"] == 300
    assert "rq2_rns_confirmatory_7000" not in pre_only["suites"]
    assert post_only["suites"] == ["rq2_rns_confirmatory_7000"]

    # Any future BURNED_REGISTRY_*.json ledger in bench_root is auto-merged
    with tempfile.TemporaryDirectory() as td:
        broot = Path(td)
        shutil.copy2(registry.DEFAULT_REGISTRY_PATH, broot / "BURNED_REGISTRY.json")
        shutil.copy2(registry.BENCH_ROOT / "BURNED_REGISTRY_POSTPREG.json", broot / "BURNED_REGISTRY_POSTPREG.json")
        extra_entry = {
            "suite": "p2a_future_7300",
            "case": "rq2_r_001_vie_h1",
            "family": "RQ2_R",
            "city": "vienna",
            "source_id": "s2_ts_real_vienna",
            "window": [999, 999, 300, 300, 1],
            "provenance": "real+metamorphic",
            "content_sha256": "a" * 64,
            "struct_key": json.dumps({"family": "RQ2_R", "city": "vienna", "aoi": [999, 999, 300, 300, 1], "params": {}, "source_id": "s2_ts_real_vienna"}, sort_keys=True),
        }
        (broot / "BURNED_REGISTRY_P2A.json").write_text(
            json.dumps({"schema_version": 2, "n_burned": 1, "suites": ["p2a_future_7300"], "entries": [extra_entry]}),
            encoding="utf-8",
        )
        m3 = registry.load_registry(None, bench_root=broot)
        assert m3["n_burned"] == 681
        assert len(m3["registry_paths"]) == 3
        assert "p2a_future_7300" in m3["suites"]


def test_zero_overlap_rejects_stage6_7000_7299_collisions():
    post = registry.load_registry(registry.BENCH_ROOT / "BURNED_REGISTRY_POSTPREG.json")
    stage6_r = next(e for e in post["entries"] if e["family"] == "RQ2_R")
    sk_obj = json.loads(stage6_r["struct_key"])

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Candidate colliding on STRUCT_KEY with Stage-6 7000..7099 entry
        cand_dup = root / "cand_stage6_dup"
        meta_dup = {
            "family": stage6_r["family"],
            "city": stage6_r["city"],
            "source_id": stage6_r["source_id"],
            "window": stage6_r["window"],
            "provenance": stage6_r["provenance"],
            **sk_obj.get("params", {}),
        }
        _write_minimal_case(cand_dup, "rq2_r_001_dup_test", meta_dup)

        # Default multi-ledger assert_zero_overlap MUST reject Stage-6 collision
        try:
            registry.assert_zero_overlap(cand_dup, require_source_meta=True)
            raise AssertionError("Expected STRUCT_KEY collision against Stage-6 BURNED_REGISTRY_POSTPREG.json")
        except AssertionError as e:
            assert "STRUCT_KEY collision" in str(e) and "rq2_rns_confirmatory_7000" in str(e), str(e)

        # Explicit single-ledger override pointing ONLY at pre-prereg BURNED_REGISTRY.json passes
        ok_pre = registry.assert_zero_overlap(
            cand_dup, registry_path=registry.DEFAULT_REGISTRY_PATH, require_source_meta=True
        )
        assert ok_pre["burned_compared"] == 380 and ok_pre["ledgers_checked"] == 1

        # 2. Candidate colliding on CONTENT_SHA256 with Stage-6 entry (if sealed dir is on disk)
        stage6_case_dir = registry.BENCH_ROOT / "rq2_rns_confirmatory" / stage6_r["case"]
        if stage6_case_dir.is_dir():
            cand_sha = root / "cand_stage6_sha"
            dst_case = cand_sha / "rq2_r_renamed_sha_collision"
            shutil.copytree(stage6_case_dir, dst_case)
            (cand_sha / "manifest.json").write_text(
                json.dumps(
                    {
                        "suite": "cand_stage6_sha",
                        "instances": [
                            {
                                "case": "rq2_r_renamed_sha_collision",
                                "family": "RQ2_R",
                                "city": "vienna",
                                "source_id": "distinct_source_id_only_sha_matches",
                                "window": [99999, 99999, 300, 300, 1],
                                "provenance": "synthetic",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            try:
                registry.assert_zero_overlap(cand_sha, require_source_meta=True)
                raise AssertionError("Expected CONTENT_SHA collision against Stage-6 entry")
            except AssertionError as e:
                assert "CONTENT_SHA collision" in str(e) and "rq2_rns_confirmatory_7000" in str(e), str(e)

        # 3. Clean disjoint candidate passes against ALL discovered burned ledgers
        cand_clean = root / "cand_clean"
        _write_minimal_case(
            cand_clean,
            "rq2_r_001_clean_test",
            {
                "family": "RQ2_R",
                "city": "vienna",
                "source_id": "s2_ts_real_vienna",
                "window": [99990, 99990, 300, 300, 1],
                "provenance": "real+metamorphic",
                "difficulty_h": 1,
            },
        )
        ok_all = registry.assert_zero_overlap(cand_clean, require_source_meta=True)
        expected_burned = registry.load_registry()["n_burned"]
        assert ok_all["checked"] == 1
        assert ok_all["burned_compared"] == expected_burned and expected_burned >= 680
        assert ok_all["ledgers_checked"] >= 2
        assert ok_all["collisions"] == 0


def test_seed_bands_disjoint_and_registered():
    expected_new = {
        "p2a_conf": (7300, 7399),
        "p2b_conf": (7400, 7599),
        "p3_eval": (7700, 7819),
        "p2_pilot": (8200, 8399),
    }
    for name, span in expected_new.items():
        assert registry.SEED_BANDS.get(name) == span, f"Band {name}: got {registry.SEED_BANDS.get(name)} != {span}"

    # Verify strict pairwise disjointness across ALL registered seed bands
    ordered = sorted(registry.SEED_BANDS.items(), key=lambda kv: kv[1][0])
    for i, (name, (lo, hi)) in enumerate(ordered):
        assert lo <= hi, f"Invalid band {name}: {(lo, hi)}"
        if i > 0:
            prev_name, (_, prev_hi) = ordered[i - 1]
            assert prev_hi < lo, f"Overlapping SEED_BANDS: {prev_name} (hi={prev_hi}) overlaps {name} (lo={lo})"

    # Boundary checks on assert_seed_band
    for band, (lo, hi) in expected_new.items():
        registry.assert_seed_band(lo, band)
        registry.assert_seed_band(hi, band)
        for bad in (lo - 1, hi + 1):
            try:
                registry.assert_seed_band(bad, band)
                raise AssertionError(f"Seed {bad} should be rejected for band {band}")
            except ValueError:
                pass


def test_load_burned_windows_covers_pilot_and_stage6():
    r_all, n_all = gen_rq2_rns._load_burned_windows()
    r_pre, n_pre = gen_rq2_rns._load_burned_windows(registry.DEFAULT_REGISTRY_PATH)
    r_post, n_post = gen_rq2_rns._load_burned_windows(registry.BENCH_ROOT / "BURNED_REGISTRY_POSTPREG.json")
    assert len(r_post) == 100, f"Expected 100 Stage-6 R windows, got {len(r_post)}"
    assert len(n_post) == 100, f"Expected 100 Stage-6 N windows, got {len(n_post)}"
    assert r_pre <= r_all and r_post <= r_all, "Merged R windows missing pilot or Stage-6 entries"
    assert n_pre <= n_all and n_post <= n_all, "Merged N windows missing pilot or Stage-6 entries"
    assert len(r_all) - len(r_pre) >= 100, f"Expected >= +100 R windows beyond pilot, got {len(r_all)} vs {len(r_pre)}"
    assert len(n_all) - len(n_pre) >= 100, f"Expected >= +100 N windows beyond pilot, got {len(n_all)} vs {len(n_pre)}"


def test_p2a_confirmatory_fail_closed_before_prereg_v2a_tag():
    # 1. Missing --allow-p2a-post-prereg flag -> REFUSED
    proc1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "gen_rq2_rns.py"), "--mode", "p2a-confirmatory"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc1.returncode != 0
    combined1 = proc1.stdout + proc1.stderr
    assert "REFUSED" in combined1 and "--allow-p2a-post-prereg" in combined1, combined1

    # 2. With --allow-p2a-post-prereg BEFORE prereg-v2a tag exists -> REFUSED
    has_v2a_tag = gen_rq2_rns._has_prereg_tag_pure_python("prereg-v2a")
    if not has_v2a_tag:
        proc2 = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "benchmarks" / "gen_rq2_rns.py"),
                "--mode",
                "p2a-confirmatory",
                "--allow-p2a-post-prereg",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc2.returncode != 0
        combined2 = proc2.stdout + proc2.stderr
        assert "REFUSED" in combined2 and "prereg-v2a" in combined2, combined2

    # 3. Ensure benchmarks/rq2_p2a_confirmatory was NOT created
    if not has_v2a_tag:
        assert not (REPO_ROOT / "benchmarks" / "rq2_p2a_confirmatory").exists()

    # 4. Backward compatibility: --mode confirmatory without flag still refuses mentioning prereg-v1
    proc_v1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "gen_rq2_rns.py"), "--mode", "confirmatory"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_v1.returncode != 0
    assert "prereg-v1" in (proc_v1.stdout + proc_v1.stderr)

    # 5. Git-less OCI container fallback verification (_verify_frozen_shas_against_prereg_doc with PREREG_V2A.md)
    with tempfile.TemporaryDirectory() as td:
        fake_repo = Path(td)
        (fake_repo / "foo.py").write_text("x = 1\n", encoding="utf-8")
        foo_sha = hashlib.sha256((fake_repo / "foo.py").read_bytes()).hexdigest()
        prereg_ok = fake_repo / "docs" / "PREREG_V2A.md"
        prereg_ok.parent.mkdir(parents=True, exist_ok=True)
        prereg_ok.write_text(f"| `foo.py` | Test | `{foo_sha}` |\n", encoding="utf-8")

        # Matching digest passes
        gen_rq2_rns._verify_frozen_shas_against_prereg_doc(
            prereg_doc=prereg_ok, frozen_paths=("foo.py",), repo_root=fake_repo
        )

        # Placeholder / mismatched digest MUST fail closed
        prereg_bad = fake_repo / "docs" / "PREREG_V2A_BAD.md"
        prereg_bad.write_text("| `foo.py` | Test | `TBD` |\n", encoding="utf-8")
        try:
            gen_rq2_rns._verify_frozen_shas_against_prereg_doc(
                prereg_doc=prereg_bad, frozen_paths=("foo.py",), repo_root=fake_repo
            )
            raise AssertionError("Expected SystemExit on placeholder TBD digest")
        except SystemExit as e:
            assert "REFUSED" in str(e) and "foo.py" in str(e)

        # Git-less OCI path when prereg-v2a tag is absent MUST refuse
        with (
            mock.patch.object(shutil, "which", return_value=None),
            mock.patch.object(gen_rq2_rns, "_has_prereg_tag_pure_python", return_value=False),
        ):
            try:
                gen_rq2_rns._assert_p2a_prereg_ready(True)
                raise AssertionError("Expected SystemExit when git=None and prereg-v2a tag missing")
            except SystemExit as e:
                assert "prereg-v2a" in str(e)


if __name__ == "__main__":
    test_multi_ledger_discovery_and_merge_680()
    test_zero_overlap_rejects_stage6_7000_7299_collisions()
    test_seed_bands_disjoint_and_registered()
    test_load_burned_windows_covers_pilot_and_stage6()
    test_p2a_confirmatory_fail_closed_before_prereg_v2a_tag()
    print("ALL P2A REGISTRY & GENERATOR GUARD TESTS PASSED!")
