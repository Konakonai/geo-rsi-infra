#!/usr/bin/env python3
"""Unit and integration tests for scripts/register_burned_pool.py."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import register_burned_pool as rbp  # noqa: E402
from benchmarks import registry  # noqa: E402
from benchmarks.gen_p3_eval import assert_p2a_burned_ledger_ready  # noqa: E402

EXPECTED_P2A_POOL_DIGEST = "fe5da3382a5e1fc62466c8d0738bf6edd6dbc6603ba1ac0eb66db352cb238926"


def _load_assert_p2a_ledger_registered() -> tuple[Callable[..., dict[str, Any]], str]:
    """Load real `benchmarks.gen_p2b_families.assert_p2a_ledger_registered`.

    Imports the module directly when geospatial dependencies (`netCDF4`, etc.) are available
    (e.g., inside `localhost/geo-rsi-sandbox:v1`). On lightweight host Python lacking `netCDF4`,
    compiles the exact verbatim function definition from `benchmarks/gen_p2b_families.py` so the
    live validator logic runs unchanged.
    """
    try:
        from benchmarks.gen_p2b_families import assert_p2a_ledger_registered  # noqa: E402

        return assert_p2a_ledger_registered, "direct_import"
    except ModuleNotFoundError:
        src_path = REPO_ROOT / "benchmarks" / "gen_p2b_families.py"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(src_path))
        lines = src.splitlines(keepends=True)
        fn_node = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "assert_p2a_ledger_registered"
            ),
            None,
        )
        assert fn_node is not None and fn_node.end_lineno is not None
        fn_src = "".join(lines[fn_node.lineno - 1 : fn_node.end_lineno])
        ns: dict[str, Any] = {
            "Any": Any,
            "Path": Path,
            "REPO_ROOT": REPO_ROOT,
            "json": json,
            "shutil": shutil,
            "subprocess": subprocess,
        }
        exec(compile(fn_src, str(src_path), "exec"), ns)
        return ns["assert_p2a_ledger_registered"], "ast_exact_source"


ASSERT_P2A_LEDGER_REGISTERED, P2B_LOADER_MODE = _load_assert_p2a_ledger_registered()


def _init_temp_git_repo(repo_dir: Path) -> list[str] | None:
    if shutil.which("git") is None:
        return None
    git_base = ["git", "-c", "safe.directory=*", "-C", str(repo_dir)]
    subprocess.run([*git_base, "init", "-q"], check=True)
    subprocess.run([*git_base, "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run([*git_base, "config", "user.name", "Test"], check=True)
    return git_base


def _make_synthetic_p2a_suite(suite_dir: Path) -> list[dict[str, Any]]:
    """Build a minimal 90-case synthetic P2a suite (80 RQ2_R + 10 RQ2_R_oos, seeds 7300..7389)."""
    cities = ("vienna", "berlin", "helsinki", "melbourne")
    city_tags = {"vienna": "vie", "berlin": "ber", "helsinki": "hel", "melbourne": "mel"}
    instances: list[dict[str, Any]] = []
    suite_dir.mkdir(parents=True, exist_ok=True)

    for i in range(1, 81):
        city = cities[(i - 1) % 4]
        h = 1 if i <= 20 else (2 if i <= 50 else 3)
        seed = 7300 + (i - 1)
        cid = f"rq2_r_{i:03d}_{city_tags[city]}_h{h}"
        cdir = suite_dir / cid
        (cdir / "input" / "data").mkdir(parents=True, exist_ok=True)
        (cdir / "hidden").mkdir(parents=True, exist_ok=True)
        (cdir / "input" / "prompt.md").write_text(f"# Synthetic P2a {cid} seed={seed}\n", encoding="utf-8")
        (cdir / "input" / "data" / "scene.txt").write_text(f"scene:{cid}:{seed}\n", encoding="utf-8")
        (cdir / "hidden" / "truth.json").write_text(json.dumps({"case": cid, "seed": seed}) + "\n", encoding="utf-8")
        instances.append(
            {
                "case": cid,
                "family": "RQ2_R",
                "rq2_family": "R",
                "difficulty_h": h,
                "stratum": f"h{h}",
                "seed": seed,
                "city": city,
                "source_id": f"s2_ts_synthetic_{city}",
                "window": [i * 10, i * 10, 300, 300, h],
                "provenance": "synthetic_test",
            }
        )

    for j in range(1, 11):
        city = cities[(j - 1) % 4]
        seed = 7380 + (j - 1)
        cid = f"rq2_r_oos_{j:02d}_{city_tags[city]}"
        cdir = suite_dir / cid
        (cdir / "input" / "data").mkdir(parents=True, exist_ok=True)
        (cdir / "hidden").mkdir(parents=True, exist_ok=True)
        (cdir / "input" / "prompt.md").write_text(f"# Synthetic OOS {cid} seed={seed}\n", encoding="utf-8")
        (cdir / "input" / "data" / "airborne.txt").write_text(f"oos:{cid}:{seed}\n", encoding="utf-8")
        (cdir / "hidden" / "truth.json").write_text(json.dumps({"case": cid, "seed": seed}) + "\n", encoding="utf-8")
        instances.append(
            {
                "case": cid,
                "family": "RQ2_R_oos",
                "rq2_family": "R_oos",
                "difficulty_h": 0,
                "stratum": "h0",
                "seed": seed,
                "city": city,
                "source_id": f"oos_airborne_vnir_{seed}",
                "window": [0, 0, 60, 60, j],
                "provenance": "synthetic",
            }
        )

    manifest = {
        "suite": "rq2_p2a_confirmatory",
        "mode": "p2a-confirmatory",
        "seed_band": "p2a_conf",
        "n_instances": len(instances),
        "families": {"R": 80, "R_oos": 10},
        "instances": instances,
    }
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return instances


def test_parse_helpers() -> None:
    assert rbp.parse_expected_counts("RQ2_R=80,RQ2_R_oos=10") == {"RQ2_R": 80, "RQ2_R_oos": 10}
    assert rbp.parse_expected_counts("RQ2_R:80, RQ2_R_oos:10") == {"RQ2_R": 80, "RQ2_R_oos": 10}
    assert rbp.parse_seed_range("7300..7389") == (7300, 7389)
    assert rbp.parse_seed_range("7300-7389") == (7300, 7389)

    for bad in ("", "RQ2_R", "RQ2_R=-1", "RQ2_R=1,RQ2_R=2"):
        try:
            rbp.parse_expected_counts(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    for bad in ("", "7389..7300", "7300", "abc..def"):
        try:
            rbp.parse_seed_range(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass


def test_synthetic_p2a_passes_both_p3_and_p2b_guards() -> None:
    with tempfile.TemporaryDirectory(prefix="test_reg_p2a_syn_") as td:
        tmp_repo = Path(td)
        git_base = _init_temp_git_repo(tmp_repo)
        bench_dir = tmp_repo / "benchmarks"
        suite_dir = bench_dir / "rq2_p2a_confirmatory"
        _make_synthetic_p2a_suite(suite_dir)

        out_ledger = bench_dir / "BURNED_REGISTRY_P2A.json"
        rc = rbp.main(
            [
                "--suite-dir",
                str(suite_dir),
                "--out",
                str(out_ledger),
                "--suite-name",
                "rq2_p2a_confirmatory",
                "--expected-counts",
                "RQ2_R=80,RQ2_R_oos=10",
                "--expected-seed-range",
                "7300..7389",
                "--bench-root",
                str(bench_dir),
            ]
        )
        assert rc == 0, f"Expected rc=0, got {rc}"
        assert out_ledger.is_file()

        data = json.loads(out_ledger.read_text(encoding="utf-8"))
        assert data["schema_version"] == 2
        assert data["n_burned"] == 90
        assert data["suites"] == ["rq2_p2a_confirmatory"]
        assert len(data["entries"]) == 90
        assert {int(e["seed"]) for e in data["entries"]} == set(range(7300, 7390))

        # Before git-tracking (when git is available): both validators MUST refuse fail-closed
        if git_base is not None:
            for fn_name, fn in (
                ("p3", assert_p2a_burned_ledger_ready),
                ("p2b", ASSERT_P2A_LEDGER_REGISTERED),
            ):
                try:
                    fn(repo_root=tmp_repo)
                    raise AssertionError(f"{fn_name} should refuse untracked BURNED_REGISTRY_P2A.json")
                except SystemExit as exc:
                    assert "NOT git-tracked" in str(exc), f"Unexpected {fn_name} error: {exc}"

            # Track and commit ledger in temp repo
            subprocess.run([*git_base, "add", "benchmarks/BURNED_REGISTRY_P2A.json"], check=True)
            subprocess.run([*git_base, "commit", "-q", "-m", "register synthetic p2a"], check=True)

        # Both guards pass with manifest.json present
        res_p3 = assert_p2a_burned_ledger_ready(repo_root=tmp_repo)
        res_p2b = ASSERT_P2A_LEDGER_REGISTERED(repo_root=tmp_repo)
        assert res_p3["n_entries"] == 90
        assert res_p2b["n_entries"] == 90 and res_p2b["n_r"] == 80 and res_p2b["n_r_oos"] == 10

        # registry.py loads the ledger and rejects colliding candidates
        loaded = registry.load_registry(bench_root=bench_dir)
        assert loaded["n_burned"] == 90
        assert loaded["suites"] == ["rq2_p2a_confirmatory"]
        try:
            registry.assert_zero_overlap(suite_dir, bench_root=bench_dir, require_source_meta=True)
            raise AssertionError("Expected collision against newly registered ledger")
        except AssertionError as exc:
            assert "Zero-overlap violation" in str(exc)

        # Delete suite dir (simulating clean checkout without untracked pool) -> BOTH guards still pass via explicit seeds!
        shutil.rmtree(suite_dir)
        assert assert_p2a_burned_ledger_ready(repo_root=tmp_repo)["n_entries"] == 90
        assert ASSERT_P2A_LEDGER_REGISTERED(repo_root=tmp_repo)["n_entries"] == 90


def test_real_p2a_suite_in_temp_repo_passes_both_guards() -> None:
    real_p2a = REPO_ROOT / "benchmarks" / "rq2_p2a_confirmatory"
    if not (real_p2a / "manifest.json").is_file():
        print("SKIP test_real_p2a_suite_in_temp_repo_passes_both_guards (pool not present on disk)")
        return

    with tempfile.TemporaryDirectory(prefix="test_reg_p2a_real_") as td:
        tmp_repo = Path(td)
        git_base = _init_temp_git_repo(tmp_repo)
        out_ledger = tmp_repo / "benchmarks" / "BURNED_REGISTRY_P2A.json"

        # Register into temp repo while validating zero-overlap against REAL repo benchmarks/ ledgers (698 entries)
        res = rbp.register_burned_pool(
            suite_dir=real_p2a,
            out_path=out_ledger,
            suite_name="rq2_p2a_confirmatory",
            expected_counts={"RQ2_R": 80, "RQ2_R_oos": 10},
            expected_seed_range=(7300, 7389),
            bench_root=REPO_ROOT / "benchmarks",
            dry_run=False,
            force=False,
        )
        assert res["written"] is True
        assert res["n_entries"] == 90
        assert res["family_counts"] == {"RQ2_R": 80, "RQ2_R_oos": 10}
        assert res["seed_min"] == 7300 and res["seed_max"] == 7389 and res["seeds_contiguous"] is True
        assert res["overlap_check"]["collisions"] == 0
        assert res["overlap_check"]["burned_compared"] == 698
        assert res["overlap_check"]["ledgers_checked"] == 3
        assert res["pool_content_digest"] == EXPECTED_P2A_POOL_DIGEST

        if git_base is not None:
            subprocess.run([*git_base, "add", "benchmarks/BURNED_REGISTRY_P2A.json"], check=True)
            subprocess.run([*git_base, "commit", "-q", "-m", "register real p2a in temp repo"], check=True)

        # Also copy manifest.json into tmp_repo to exercise the manifest cross-check path in both guards
        tmp_man_dir = tmp_repo / "benchmarks" / "rq2_p2a_confirmatory"
        tmp_man_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_p2a / "manifest.json", tmp_man_dir / "manifest.json")

        p3_ok = assert_p2a_burned_ledger_ready(repo_root=tmp_repo)
        p2b_ok = ASSERT_P2A_LEDGER_REGISTERED(repo_root=tmp_repo)
        assert p3_ok["n_entries"] == 90
        assert p2b_ok["n_entries"] == 90 and p2b_ok["n_r"] == 80 and p2b_ok["n_r_oos"] == 10


def test_dry_run_and_overwrite_refusal_and_force() -> None:
    with tempfile.TemporaryDirectory(prefix="test_reg_dryrun_") as td:
        root = Path(td)
        bench_dir = root / "benchmarks"
        suite_dir = bench_dir / "rq2_p2a_confirmatory"
        _make_synthetic_p2a_suite(suite_dir)

        out_dir = root / "nonexistent_parent"
        out_path = out_dir / "BURNED_REGISTRY_P2A.json"

        # 1. --dry-run writes NOTHING (not even parent dir)
        rc = rbp.main(
            [
                "--suite-dir",
                str(suite_dir),
                "--out",
                str(out_path),
                "--expected-counts",
                "RQ2_R=80,RQ2_R_oos=10",
                "--bench-root",
                str(bench_dir),
                "--dry-run",
                "--json",
            ]
        )
        assert rc == 0
        assert not out_path.exists()
        assert not out_dir.exists()

        # 2. Write real ledger into bench_dir
        target = bench_dir / "BURNED_REGISTRY_P2A.json"
        res1 = rbp.register_burned_pool(suite_dir, target, bench_root=bench_dir)
        assert res1["written"] is True
        sentinel = '{"sentinel": true}\n'
        target.write_text(sentinel, encoding="utf-8")

        # 3. Existing target without --force MUST fail and preserve bytes
        rc_refuse = rbp.main(
            [
                "--suite-dir",
                str(suite_dir),
                "--out",
                str(target),
                "--bench-root",
                str(bench_dir),
            ]
        )
        assert rc_refuse == 1
        assert target.read_text(encoding="utf-8") == sentinel

        # 4. Existing target with --force succeeds cleanly and excludes self from overlap check
        rc_force = rbp.main(
            [
                "--suite-dir",
                str(suite_dir),
                "--out",
                str(target),
                "--bench-root",
                str(bench_dir),
                "--force",
            ]
        )
        assert rc_force == 0
        reloaded = json.loads(target.read_text(encoding="utf-8"))
        assert reloaded["n_burned"] == 90


def test_fail_closed_counts_seeds_metadata_and_collisions() -> None:
    with tempfile.TemporaryDirectory(prefix="test_reg_failclosed_") as td:
        root = Path(td)
        bench_dir = root / "benchmarks"
        suite_dir = bench_dir / "rq2_p2a_confirmatory"
        _make_synthetic_p2a_suite(suite_dir)
        out_path = root / "out.json"

        # 1. Wrong expected counts -> fail closed, no output written
        try:
            rbp.register_burned_pool(
                suite_dir,
                out_path,
                expected_counts={"RQ2_R": 79, "RQ2_R_oos": 11},
                bench_root=bench_dir,
            )
            raise AssertionError("Expected ValueError on count mismatch")
        except ValueError as exc:
            assert "expected-counts" in str(exc)
        assert not out_path.exists()

        # 2. Wrong expected seed range -> fail closed
        try:
            rbp.register_burned_pool(
                suite_dir,
                out_path,
                expected_seed_range=(7300, 7390),
                bench_root=bench_dir,
            )
            raise AssertionError("Expected ValueError on seed range mismatch")
        except ValueError as exc:
            assert "7300..7390" in str(exc)
        assert not out_path.exists()

        # 3. Cross-ledger collision -> fail closed
        existing_ledger = bench_dir / "BURNED_REGISTRY_EXISTING.json"
        rbp.register_burned_pool(suite_dir, existing_ledger, bench_root=bench_dir)
        try:
            rbp.register_burned_pool(suite_dir, out_path, bench_root=bench_dir)
            raise AssertionError("Expected AssertionError on cross-ledger collision")
        except AssertionError as exc:
            assert "Zero-overlap violation" in str(exc)
        assert not out_path.exists()
        existing_ledger.unlink()

        # 4. Missing source_id in manifest -> fail closed (`require_source_meta=True`)
        man_path = suite_dir / "manifest.json"
        orig_man = json.loads(man_path.read_text(encoding="utf-8"))
        bad_man = json.loads(json.dumps(orig_man))
        del bad_man["instances"][0]["source_id"]
        man_path.write_text(json.dumps(bad_man, indent=2) + "\n", encoding="utf-8")
        try:
            rbp.register_burned_pool(suite_dir, out_path, bench_root=bench_dir)
            raise AssertionError("Expected ValueError when source_id is missing")
        except ValueError as exc:
            assert "source_id" in str(exc)
        assert not out_path.exists()

        # 5. Stray case directory not in manifest -> fail closed
        man_path.write_text(json.dumps(orig_man, indent=2) + "\n", encoding="utf-8")
        stray = suite_dir / "rq2_r_999_vie_h1"
        (stray / "input").mkdir(parents=True)
        (stray / "input" / "prompt.md").write_text("stray\n", encoding="utf-8")
        try:
            rbp.register_burned_pool(suite_dir, out_path, bench_root=bench_dir)
            raise AssertionError("Expected ValueError on stray case directory")
        except ValueError as exc:
            assert "do not match manifest.json" in str(exc) or "source_id" in str(exc)
        assert not out_path.exists()


def main() -> int:
    tests = [
        test_parse_helpers,
        test_synthetic_p2a_passes_both_p3_and_p2b_guards,
        test_real_p2a_suite_in_temp_repo_passes_both_guards,
        test_dry_run_and_overwrite_refusal_and_force,
        test_fail_closed_counts_seeds_metadata_and_collisions,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED (p2b_loader={P2B_LOADER_MODE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
