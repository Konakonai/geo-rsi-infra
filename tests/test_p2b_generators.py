"""Comprehensive tests for P2b 5-family generator (`benchmarks/gen_p2b_families.py`)
and NPI pre-pilot scoring harness (`benchmarks/score_p2b_npi.py`).

Runs cleanly BOTH via `pytest` (when installed) AND standalone via `python3 -B`
inside `localhost/geo-rsi-sandbox:v1 --network=none`:
    podman run --rm --network=none -v "$PWD:/repo:ro" -w /repo localhost/geo-rsi-sandbox:v1 \
        python3 -B tests/test_p2b_generators.py

Zero persistent pools are written to `benchmarks/`; all generation runs inside
`tempfile.TemporaryDirectory()`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.gen_p2b_families import (  # noqa: E402
    ALL_FAMILIES,
    CITIES,
    DEFAULT_PLANNED_SLOTS,
    MAX_SPATIAL_IOU,
    MODE_SPARE_RANGES,
    REQUIRED_CACHE_FILES,
    _verify_p2b_prereg_sha_table,
    assert_p2a_ledger_registered,
    assert_p2b_confirmatory_prereg_ready,
    assert_safe_overwrite_target,
    generate_p2b_pool,
    plan_all_p2b_windows,
    rect_iou,
    resolve_confirmatory_seeds,
    verify_spatial_iou_bounds,
)
from benchmarks.score import classify_failure, flatten, score_answer  # noqa: E402
from benchmarks.score_p2b_npi import (  # noqa: E402
    CURRENT_NPI_SCHEMA_VERSION,
    DEFAULT_MAX_LOC_LE_0,
    DEFAULT_MIN_CASE_FRAC,
    DEFAULT_MIN_LOC_GT_0,
    assert_rns_calibration_passed,
    check_rns_calibration,
    classify_npi_pair,
    compute_report_sha256,
    count_nonempty_noncomment_loc,
    score_family_npi,
    sha256_file,
)

try:
    import pytest  # type: ignore
except ImportError:
    pytest = None  # type: ignore

EXPECTED_TOOL_VARIANT_KEY: dict[str, str] = {
    "N4": "valid_via_deaccumulate_tool",
    "P": "valid_via_conservative_resample_tool",
    "V": "valid_via_vector_clean_tool",
    "F": "valid_via_gauge_datum_tool",
    "H": "valid_via_hydro_flow_tool",
}

FORBIDDEN_PROMPT_SPOILERS: dict[str, tuple[str, ...]] = {
    "N4": ("ERA5-Land", "deaccumulat", "00:00 UTC", "1000"),
    "P": ("conservative", "extensive", "Resampling.sum", "-99999"),
    "V": ("make_valid", "buffer(0)", "listlayers", "dissolve"),
    "F": ("W_cm / 100", "zero_height_m +", "8-connectivity", "EGM2008 minus", "connected to the river"),
    "H": ("Priority-Flood", "ESRI", "sqrt(dx", "maximum flow", "snapped"),
}


def _make_valid_cal_report(family: str, classification: str, *, max_loc_le_0: int = DEFAULT_MAX_LOC_LE_0) -> dict[str, Any]:
    body = {
        "schema_version": CURRENT_NPI_SCHEMA_VERSION,
        "family": family,
        "classification": classification,
        "thresholds": {
            "max_loc_le_0": max_loc_le_0,
            "min_loc_gt_0": DEFAULT_MIN_LOC_GT_0,
            "min_case_frac": round(DEFAULT_MIN_CASE_FRAC, 6),
            "timeout_s": 60,
        },
    }
    return {**body, "report_sha256": compute_report_sha256(body)}


def _make_valid_p2a_entries(*, include_seeds: bool = True) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for i in range(1, 81):
        rec: dict[str, Any] = {
            "suite": "rq2_p2a_confirmatory",
            "case": f"rq2_r_{i:03d}_vie_h1",
            "family": "RQ2_R",
        }
        if include_seeds:
            rec["seed"] = 7300 + (i - 1)
        entries.append(rec)
    for i in range(1, 11):
        rec = {
            "suite": "rq2_p2a_confirmatory",
            "case": f"rq2_r_oos_{i:02d}_vie",
            "family": "RQ2_R_oos",
        }
        if include_seeds:
            rec["seed"] = 7380 + (i - 1)
        entries.append(rec)
    return entries


@contextlib.contextmanager
def _allow_self_overlap(*suites: str):
    """Allow self-suite entries when regenerating burned P2b fixtures in test tempdirs,
    while still verifying zero overlap against every other burned suite."""
    import benchmarks.gen_p2b_families as gpf

    orig_assert_zero_overlap = gpf.assert_zero_overlap

    def _wrapped(candidate_dir: Path, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("allow_suites", tuple(suites))
        return orig_assert_zero_overlap(candidate_dir, **kwargs)

    gpf.assert_zero_overlap = _wrapped  # type: ignore[assignment]
    try:
        yield
    finally:
        gpf.assert_zero_overlap = orig_assert_zero_overlap  # type: ignore[assignment]


def _make_dev_npi_pool(td: str) -> tuple[Path, dict[str, Any]]:
    out_dir = Path(td) / "p2b_dev_npi"
    with _allow_self_overlap("rq2_p2b_dev_npi"):
        manifest = generate_p2b_pool(
            mode="dev-npi",
            out_dir=out_dir,
            families=ALL_FAMILIES,
            verify_tools=True,
        )
    return out_dir, manifest


if pytest is not None:

    @pytest.fixture(scope="module")
    def dev_npi_pool_dir():
        with tempfile.TemporaryDirectory(prefix="test_p2b_dev_npi_") as td:
            yield _make_dev_npi_pool(td)


def test_dev_npi_all_5_families_quality_o3_and_zero_overlap(dev_npi_pool_dir):
    out_dir, manifest = dev_npi_pool_dir

    assert manifest["mode"] == "dev-npi"
    assert manifest["seed_band"] == "p2_pilot"
    assert manifest["n_instances"] == 15
    assert manifest["families"] == {"N4": 3, "P": 3, "V": 3, "F": 3, "H": 3}
    assert manifest["planned_slots_per_family"] >= 75

    ov = manifest["zero_overlap_check"]
    assert ov["collisions"] == 0
    assert ov["checked"] == 15
    assert ov["burned_compared"] >= 680

    assert manifest["spatial_iou_check"]["observed_max_iou"] <= MAX_SPATIAL_IOU

    cache_shas = manifest["cache_file_sha256"]
    assert len(cache_shas) == len(CITIES) * len(REQUIRED_CACHE_FILES)
    for rel, digest in cache_shas.items():
        assert len(digest) == 64
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert digest == actual

    for inst in manifest["instances"]:
        fam = inst["p2b_family"]
        cid = inst["case"]
        assert inst["quality_ok"] is True
        assert inst["min_pairwise_sep"] is not None and inst["min_pairwise_sep"] >= 1.5
        assert inst["n_valid_variants"] >= 2
        assert 8390 <= int(inst["seed"]) <= 8399
        assert inst["retry_index"] == 0

        audit = json.loads((out_dir / cid / "hidden" / "audit.json").read_text(encoding="utf-8"))
        truth = json.loads((out_dir / cid / "hidden" / "truth.json").read_text(encoding="utf-8"))
        tool_key = EXPECTED_TOOL_VARIANT_KEY[fam]
        assert tool_key in audit["variants"], f"{cid} missing O3 tool variant {tool_key}"
        vdet = audit["quality_gate"]["valid_details"][tool_key]
        assert vdet["ok"] is True, f"{cid} O3 tool variant {tool_key} failed: {vdet}"

        if fam == "F":
            assert "valid_centerline_proj" in audit["variants"]
            assert audit["quality_gate"]["valid_details"]["valid_centerline_proj"]["ok"] is True

        if fam == "H":
            assert inst["provenance"] == "synthetic_valley_with_real_dem_texture+hydro_pits"
            assert inst["pf_eps_m"] == 1e-3
            assert "valid_float32_pf_eps1e3" in audit["variants"]
            assert "valid_float64_pf_eps1e5" in audit["variants"]
            assert audit["quality_gate"]["valid_details"]["valid_float32_pf_eps1e3"]["ok"] is True
            assert audit["quality_gate"]["valid_details"]["valid_float64_pf_eps1e5"]["ok"] is True
            # N2 (C-B2): float32+1e-5 diagnostic lives strictly under audit["diagnostics"],
            # NEVER inside audit["variants"], so frozen classify_failure never marks trap_unfilled_depressions ambiguous!
            assert "diag_float32_eps1e5_underflow" not in audit["variants"]
            assert "float32_eps1e5_underflow" in audit.get("diagnostics", {})
            assert audit["diagnostics"]["float32_eps1e5_underflow"]["diagnostic_only"] is True
            assert "diag_float32_eps1e5_underflow" not in audit["quality_gate"]["trap_details"]
            trap_unfilled = audit["variants"]["trap_unfilled_depressions"]["values"]
            trap_verdict = score_answer(truth, trap_unfilled)
            diag_cls = classify_failure(flatten(trap_unfilled), trap_verdict, truth, audit)
            assert diag_cls["label"] == "trap_unfilled_depressions", f"{cid} N2 regression: {diag_cls}"
            sc_f32 = score_answer(truth, audit["variants"]["valid_float32_pf_eps1e3"]["values"])
            assert sc_f32["pass"] is True and sc_f32["n_ok"] == 6, f"{cid} float32 failed: {sc_f32}"

        if fam == "P":
            assert "trap_unmasked_nodata" in inst["active_traps"]

        prompt_txt = (out_dir / cid / "input" / "prompt.md").read_text(encoding="utf-8")
        for spoiler in FORBIDDEN_PROMPT_SPOILERS[fam]:
            assert spoiler.lower() not in prompt_txt.lower(), (
                f"{cid} prompt leaked Q4-5/A1 domain convention spoiler {spoiler!r}"
            )


def test_80_window_spatial_iou_disjoint_spares_and_retry_advance():
    """Verify >=75 (80) planned slots, disjoint pilot/confirmatory spare ranges (B5),
    disjoint confirmatory seeds, and advance-to-next-spare-slot retry behavior.
    """
    assert DEFAULT_PLANNED_SLOTS >= 75
    p_lo, p_hi = MODE_SPARE_RANGES["pilot"]
    c_lo, c_hi = MODE_SPARE_RANGES["confirmatory"]
    assert p_lo == 65 and p_hi == 70 and c_lo == 70 and c_hi == 80
    assert set(range(p_lo, p_hi)).isdisjoint(set(range(c_lo, c_hi)))

    plan = plan_all_p2b_windows(n_slots_per_family=DEFAULT_PLANNED_SLOTS)
    for fam in ALL_FAMILIES:
        assert len(plan[fam]) == DEFAULT_PLANNED_SLOTS

    for label, sl in (
        ("62_pilot_plus_confirmatory", slice(3, 65)),
        ("80_all_with_spares", slice(0, DEFAULT_PLANNED_SLOTS)),
    ):
        rects_by_source: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(list)
        for fam in ("P", "V", "F", "H"):
            sub = plan[fam][sl]
            city_counts: dict[str, int] = defaultdict(int)
            for i, w in enumerate(sub):
                city_counts[w["city"]] += 1
                src_prefix = "pop_100m" if fam == "P" else ("parks" if fam == "V" else "dem_30m")
                rects_by_source[f"{src_prefix}:{w['city']}"].append((f"{fam}_{i:03d}", w["rect"]))
            assert set(city_counts.keys()) == set(CITIES), f"{label} {fam} missing cities: {city_counts}"
            assert max(city_counts.values()) - min(city_counts.values()) <= 1

        rep = verify_spatial_iou_bounds(rects_by_source, max_iou=MAX_SPATIAL_IOU)
        assert rep["observed_max_iou"] <= MAX_SPATIAL_IOU
        for city in CITIES:
            dem_items = rects_by_source[f"dem_30m:{city}"]
            f_items = [r for cid, r in dem_items if cid.startswith("F_")]
            h_items = [r for cid, r in dem_items if cid.startswith("H_")]
            assert len(f_items) >= 15 and len(h_items) >= 15
            for rf in f_items:
                for rh in h_items:
                    assert rect_iou(rf, rh) <= MAX_SPATIAL_IOU

    for combo in (("N4", "P", "F", "H"), ("P", "V", "F", "H"), ("N4", "V", "F", "H")):
        st = resolve_confirmatory_seeds(combo)
        all_s = [s for f in combo for s in st[f]]
        assert len(all_s) == 200 and len(set(all_s)) == 200
        assert min(all_s) == 7400 and max(all_s) == 7599
        if "P" in st and "V" in st:
            assert set(st["P"]).isdisjoint(set(st["V"]))

    try:
        resolve_confirmatory_seeds(ALL_FAMILIES)
        raise AssertionError("Expected ValueError for >4 families in 200-seed p2b_conf band")
    except ValueError:
        pass

    # B5 residual 2: simulate failing base slot + failing spare slot #1 -> must advance to NEXT spare slot #2!
    import benchmarks.gen_p2b_families as gp2b
    seen_slots: list[tuple[int, int]] = []
    orig_builder = gp2b.build_n4_case

    def _flaky_n4(out_root, **kwargs):
        seen_slots.append((kwargs["slot_idx"], kwargs["retry_index"]))
        if kwargs["retry_index"] < 2:
            raise RuntimeError("simulated terrain/quality failure")
        return orig_builder(out_root, **kwargs)

    gp2b.build_n4_case = _flaky_n4
    try:
        with tempfile.TemporaryDirectory(prefix="test_b5_retry_") as td:
            with _allow_self_overlap("rq2_p2b_pilot"):
                man = generate_p2b_pool(
                    mode="pilot",
                    out_dir=Path(td) / "pilot_retry",
                    families=("N4",),
                    limit_per_family=1,
                    skip_p2a_ledger_check=True,
                    verify_tools=True,
                )
            assert man["instances"][0]["retry_index"] == 2
            # Retry 0 = base slot (3), Retry 1 = first spare in [65..69] for same city (67 -> melbourne),
            # Retry 2 = next spare (or base if only 1 melbourne spare in 65..69); verify slot_idx changed on retry 1!
            assert seen_slots[0] == (3, 0)
            assert seen_slots[1][0] in range(65, 70) and seen_slots[1][1] == 1
            assert seen_slots[2][0] != seen_slots[1][0] and seen_slots[2][1] == 2
    finally:
        gp2b.build_n4_case = orig_builder


def test_b3_p2a_ledger_content_no_git_sha_and_git_diff_guards():
    with tempfile.TemporaryDirectory(prefix="test_p2b_b3_") as td:
        fake_repo = Path(td) / "repo"
        (fake_repo / "benchmarks").mkdir(parents=True)
        (fake_repo / "docs").mkdir(parents=True)
        out_dir = Path(td) / "conf_blocked"
        has_git = shutil.which("git") is not None

        # 1. Missing --allow-p2b-post-prereg -> SystemExit
        try:
            generate_p2b_pool(mode="confirmatory", out_dir=out_dir, allow_p2b_post_prereg=False)
            raise AssertionError("Expected SystemExit when --allow-p2b-post-prereg is False")
        except SystemExit as e1:
            assert "prereg-v2b" in str(e1)
        assert not out_dir.exists()

        # 2. Missing BURNED_REGISTRY_P2A.json -> SystemExit on BOTH pilot and confirmatory
        try:
            assert_p2a_ledger_registered(repo_root=fake_repo)
            raise AssertionError("Expected SystemExit when BURNED_REGISTRY_P2A.json missing")
        except SystemExit as e2:
            assert "BURNED_REGISTRY_P2A.json" in str(e2)

        try:
            generate_p2b_pool(mode="pilot", out_dir=out_dir, repo_root=fake_repo)
            raise AssertionError("Expected pilot mode to fail closed when BURNED_REGISTRY_P2A.json missing")
        except SystemExit as e3:
            assert "BURNED_REGISTRY_P2A.json" in str(e3)

        ledger = fake_repo / "benchmarks" / "BURNED_REGISTRY_P2A.json"
        frozen_f = fake_repo / "benchmarks" / "gen_p2b_families.py"
        frozen_f.write_text("v = 1\n", encoding="utf-8")

        if has_git:
            g = ["git", "-C", str(fake_repo)]
            subprocess.run([*g, "init", "-q"], check=True)
            subprocess.run([*g, "config", "user.email", "t@example.com"], check=True)
            subprocess.run([*g, "config", "user.name", "T"], check=True)
            # 2b. Explicitly verify untracked ledger rejection when git is present (B3 residual 2!)
            ledger.write_text(json.dumps({"entries": _make_valid_p2a_entries()}), encoding="utf-8")
            try:
                assert_p2a_ledger_registered(repo_root=fake_repo)
                raise AssertionError("Expected untracked BURNED_REGISTRY_P2A.json rejection")
            except SystemExit as e_untrk:
                assert "NOT git-tracked" in str(e_untrk)
            subprocess.run([*g, "add", "benchmarks/BURNED_REGISTRY_P2A.json", "benchmarks/gen_p2b_families.py"], check=True)
            subprocess.run([*g, "commit", "-q", "-m", "init"], check=True)

        # 3. Wrong entry count (89 != 90) -> SystemExit (tracked in git when git is present!)
        ledger.write_text(json.dumps({"entries": _make_valid_p2a_entries()[:89]}), encoding="utf-8")
        try:
            assert_p2a_ledger_registered(repo_root=fake_repo)
            raise AssertionError("Expected SystemExit when BURNED_REGISTRY_P2A.json has 89 != 90 entries")
        except SystemExit as e4:
            assert "89" in str(e4)

        # 4. B3 residual 3: 90 fake non-P2a entries or wrong seeds -> MUST FAIL CLOSED!
        fake_90 = [{"suite": "fake_suite", "case": f"c{i}", "seed": 9900 + i} for i in range(90)]
        ledger.write_text(json.dumps({"entries": fake_90}), encoding="utf-8")
        try:
            assert_p2a_ledger_registered(repo_root=fake_repo)
            raise AssertionError("Expected SystemExit on fake 90-entry ledger")
        except SystemExit as e_fake:
            assert "non-P2a" in str(e_fake)

        bad_seed_entries = _make_valid_p2a_entries()
        bad_seed_entries[0]["seed"] = 9999
        ledger.write_text(json.dumps({"entries": bad_seed_entries}), encoding="utf-8")
        try:
            assert_p2a_ledger_registered(repo_root=fake_repo)
            raise AssertionError("Expected SystemExit on wrong P2a seed range")
        except SystemExit as e_seed:
            assert "7300..7389" in str(e_seed)

        # Write valid 90-entry P2a ledger
        ledger.write_text(json.dumps({"entries": _make_valid_p2a_entries()}), encoding="utf-8")
        res_ok = assert_p2a_ledger_registered(repo_root=fake_repo)
        assert res_ok["n_entries"] == 90 and res_ok["n_r"] == 80 and res_ok["n_r_oos"] == 10

        # 5. B3 residual 1: No-git PREREG_V2B.md SHA-256 table verification (catches PENDING_, missing, & mismatch!)
        prereg_doc = fake_repo / "docs" / "PREREG_V2B.md"
        sha_gen = hashlib.sha256(frozen_f.read_bytes()).hexdigest()
        sha_led = hashlib.sha256(ledger.read_bytes()).hexdigest()

        # 5a. PENDING_ placeholder -> MUST FAIL CLOSED
        prereg_doc.write_text(
            f"| `benchmarks/gen_p2b_families.py` | gen | `PENDING_SHA` |\n"
            f"| `benchmarks/BURNED_REGISTRY_P2A.json` | p2a | `{sha_led}` |\n",
            encoding="utf-8",
        )
        try:
            _verify_p2b_prereg_sha_table(prereg_doc, frozen_paths=("benchmarks/gen_p2b_families.py",), repo_root=fake_repo)
            raise AssertionError("Expected SystemExit on PENDING_ SHA placeholder")
        except SystemExit as e_pend:
            assert "PENDING_" in str(e_pend)

        # 5b. Tampered file -> SHA mismatch MUST FAIL CLOSED
        prereg_doc.write_text(
            f"| `benchmarks/gen_p2b_families.py` | gen | `{'0' * 64}` |\n"
            f"| `benchmarks/BURNED_REGISTRY_P2A.json` | p2a | `{sha_led}` |\n",
            encoding="utf-8",
        )
        try:
            _verify_p2b_prereg_sha_table(prereg_doc, frozen_paths=("benchmarks/gen_p2b_families.py",), repo_root=fake_repo)
            raise AssertionError("Expected SystemExit on SHA mismatch")
        except SystemExit as e_mis:
            assert "SHA mismatch" in str(e_mis)

        # 5c. Exact matching SHAs (incl. P2a ledger) -> PASS!
        prereg_doc.write_text(
            f"| `benchmarks/gen_p2b_families.py` | gen | `{sha_gen}` |\n"
            f"| `benchmarks/BURNED_REGISTRY_P2A.json` | p2a | `{sha_led}` |\n",
            encoding="utf-8",
        )
        verified = _verify_p2b_prereg_sha_table(prereg_doc, frozen_paths=("benchmarks/gen_p2b_families.py",), repo_root=fake_repo)
        assert verified["benchmarks/BURNED_REGISTRY_P2A.json"] == sha_led

        # 6. Post-tag committed modification caught by `git diff --quiet <tag>` when git is present
        if has_git:
            subprocess.run([*g, "add", "benchmarks/BURNED_REGISTRY_P2A.json", "docs/PREREG_V2B.md"], check=True)
            subprocess.run([*g, "commit", "-q", "-m", "valid p2a ledger"], check=True)
            subprocess.run([*g, "tag", "prereg-v2b"], check=True)
            assert_p2b_confirmatory_prereg_ready(
                True, repo_root=fake_repo, tag_name="prereg-v2b", frozen_paths=("benchmarks/gen_p2b_families.py",)
            )
            frozen_f.write_text("v = 2\n", encoding="utf-8")
            subprocess.run([*g, "add", "benchmarks/gen_p2b_families.py"], check=True)
            subprocess.run([*g, "commit", "-q", "-m", "post-tag tamper"], check=True)
            try:
                assert_p2b_confirmatory_prereg_ready(
                    True, repo_root=fake_repo, tag_name="prereg-v2b", frozen_paths=("benchmarks/gen_p2b_families.py",)
                )
                raise AssertionError("Expected SystemExit on post-tag committed modification!")
            except SystemExit as e5:
                assert "differ from git tag" in str(e5)


def test_a9_strict_allowlist_overwrite_guard_and_sibling_safety():
    # Strict A9 allowlist MUST refuse repo root, tools_rq2, docs, prereg, cache subdirs, and registered suite subdirs
    for bad_target in (
        REPO_ROOT,
        REPO_ROOT / "tools_rq2",
        REPO_ROOT / "docs",
        REPO_ROOT / "prereg",
        REPO_ROOT / "benchmarks",
        REPO_ROOT / "benchmarks" / ".cache",
        REPO_ROOT / "benchmarks" / ".cache" / "cities",
        REPO_ROOT / "benchmarks" / "e3_pool",
        REPO_ROOT / "benchmarks" / "e3_pool" / "nested_sub",
        REPO_ROOT / "benchmarks" / "rq2_p2a_confirmatory",
        REPO_ROOT / "benchmarks" / "rq2_p3_eval",
        REPO_ROOT / "benchmarks" / "cases",
    ):
        try:
            assert_safe_overwrite_target(bad_target, repo_root=REPO_ROOT)
            raise AssertionError(f"Expected ValueError refusing disallowed overwrite target: {bad_target}")
        except ValueError:
            pass

    # Strict A9 allowlist PERMITS unregistered direct `benchmarks/rq2_p2b_*` and paths strictly outside REPO_ROOT;
    # once BURNED_REGISTRY_P2B_PILOT.json is committed, `rq2_p2b_pilot` itself must be REFUSED as registered.
    assert_safe_overwrite_target(REPO_ROOT / "benchmarks" / "rq2_p2b_scratch_test", repo_root=REPO_ROOT)
    assert_safe_overwrite_target(Path("/tmp/p2b_external_test_dir"), repo_root=REPO_ROOT)
    if (REPO_ROOT / "benchmarks" / "BURNED_REGISTRY_P2B_PILOT.json").is_file():
        try:
            assert_safe_overwrite_target(REPO_ROOT / "benchmarks" / "rq2_p2b_pilot", repo_root=REPO_ROOT)
            raise AssertionError("Expected ValueError refusing registered rq2_p2b_pilot overwrite")
        except ValueError as exc:
            assert "A9 registered suite" in str(exc)

    with tempfile.TemporaryDirectory(prefix="test_p2b_safe_") as td:
        root = Path(td)
        sibling = root / "e3_pool_sibling"
        sibling.mkdir()
        sentinel = sibling / "keep.txt"
        sentinel.write_text("do not delete", encoding="utf-8")

        target = root / "p2b_target"
        target.mkdir()
        (target / "existing.txt").write_text("occupied", encoding="utf-8")

        try:
            generate_p2b_pool(mode="dev-npi", out_dir=target, families=("N4",), limit_per_family=1)
            raise AssertionError("Expected FileExistsError on non-empty target without overwrite_out_dir")
        except FileExistsError:
            pass
        assert sentinel.read_text(encoding="utf-8") == "do not delete"

        with _allow_self_overlap("rq2_p2b_dev_npi"):
            manifest = generate_p2b_pool(
                mode="dev-npi",
                out_dir=target,
                families=("N4",),
                limit_per_family=1,
                overwrite_out_dir=True,
            )
        assert manifest["n_instances"] == 1
        assert sentinel.read_text(encoding="utf-8") == "do not delete"


def test_b6_npi_loc_counter_calibration_integrity_and_invalid_script_rules():
    src = '''"""Standalone module docstring
spanning two lines.
"""

# A comment line
import json

def solve():
    """Function docstring."""
    x = 1  # inline comment counts as code
    return x

print(solve())
'''
    assert count_nonempty_noncomment_loc(src) == 5

    v_le = classify_npi_pair({"E": 1, "W": 1, "L": 18}, {"E": 1, "W": 1, "L": 30})
    assert v_le["classification"] == "pred_le_0" and v_le["eligible_for_h6"] is True

    v_gt = classify_npi_pair({"E": 0, "W": 0, "L": 22}, {"E": 1, "W": 1, "L": 46})
    assert v_gt["classification"] == "pred_gt_0" and v_gt["eligible_for_h6"] is True

    v_inv = classify_npi_pair(
        {"E": 0, "W": 0, "L": 1, "invalid_script": True, "invalid_reason": "SyntaxError"},
        {"E": 0, "W": 0, "L": 50, "invalid_script": False},
    )
    assert v_inv["classification"] == "invalid_script" and v_inv["eligible_for_h6"] is False

    # Valid integrity-signed R/N/S calibration reports -> PASS
    good_cal = {
        "R": _make_valid_cal_report("R", "pred_le_0"),
        "N": _make_valid_cal_report("N", "pred_gt_0"),
        "S": _make_valid_cal_report("S", "pred_gt_0"),
    }
    assert check_rns_calibration(good_cal)["calibration_ok"] is True
    assert assert_rns_calibration_passed(good_cal)["integrity_verified"] is True

    # B6: Tampered report_sha256 -> MUST FAIL CLOSED!
    tampered_cal = {**good_cal, "R": {**good_cal["R"], "classification": "pred_le_0", "family": "TAMPERED"}}
    try:
        assert_rns_calibration_passed(tampered_cal)
        raise AssertionError("Expected SystemExit on tampered calibration report_sha256!")
    except SystemExit as e_tamp:
        assert "report_sha256 mismatch" in str(e_tamp)

    # B6: Threshold mismatch in calibration report -> MUST FAIL CLOSED!
    bad_thr_cal = {**good_cal, "R": _make_valid_cal_report("R", "pred_le_0", max_loc_le_0=99)}
    try:
        assert_rns_calibration_passed(bad_thr_cal)
        raise AssertionError("Expected SystemExit on calibration threshold mismatch!")
    except SystemExit as e_thr:
        assert "max_loc_le_0" in str(e_thr)

    # Failed R/N/S classification -> MUST FAIL CLOSED!
    bad_cal = {**good_cal, "R": _make_valid_cal_report("R", "pred_gt_0")}
    try:
        assert_rns_calibration_passed(bad_cal)
        raise AssertionError("Expected SystemExit on failed R/N/S calibration!")
    except SystemExit as exc:
        assert "calibration failed" in str(exc).lower()


def test_b6_score_p2b_npi_end_to_end_on_dev_npi_n4(dev_npi_pool_dir):
    out_dir, manifest = dev_npi_pool_dir
    n4_cases = [inst["case"] for inst in manifest["instances"] if inst["p2b_family"] == "N4"]
    assert len(n4_cases) == 3

    good_cal = {
        "R": _make_valid_cal_report("R", "pred_le_0"),
        "N": _make_valid_cal_report("N", "pred_gt_0"),
        "S": _make_valid_cal_report("S", "pred_gt_0"),
    }

    with tempfile.TemporaryDirectory(prefix="test_npi_run_") as td:
        tdir = Path(td)

        naive_a = tdir / "naive_a.py"
        naive_a.write_text(
            """import json, geopandas as gpd, netCDF4 as nc, numpy as np
zones = gpd.read_file("data/zones.geojson")
with nc.Dataset("data/precip_tp.nc") as ds:
    tp = np.ma.filled(ds.variables["tp"][:], np.nan).sum(axis=0)
    val = round(float(np.nanmean(tp)), 2)
ans = {str(z): val for z in zones["ZONE_ID"]}
open("answer.json", "w").write(json.dumps(ans))
""",
            encoding="utf-8",
        )
        naive_b = tdir / "naive_b.py"
        naive_b.write_text(
            """import json, geopandas as gpd, netCDF4 as nc, numpy as np
zones = gpd.read_file("data/zones.geojson")
with nc.Dataset("data/precip_tp.nc") as ds:
    tp = np.ma.filled(ds.variables["tp"][:], np.nan).sum(axis=0) * 1000.0
    val = round(float(np.nanmean(tp)), 2)
ans = {str(z): val for z in zones["ZONE_ID"]}
open("answer.json", "w").write(json.dumps(ans))
""",
            encoding="utf-8",
        )
        sha_a = sha256_file(naive_a)
        sha_b = sha256_file(naive_b)

        # B6: Mandatory --expected-sha-a/b when require_verified_shas=True -> MUST FAIL CLOSED!
        try:
            score_family_npi(
                family="N4", cases_dir=out_dir, case_names=n4_cases,
                naive_a=naive_a, naive_b=naive_b,
                require_verified_shas=True,
                calibration_reports=good_cal, require_calibration=True, runner="local",
            )
            raise AssertionError("Expected SystemExit when expected SHAs missing under require_verified_shas=True")
        except SystemExit as e_sha:
            assert "expected-sha" in str(e_sha)

        # C-B1: Unspecified author_mode or missing prompt_sha256 in protocol mode -> MUST FAIL CLOSED!
        try:
            score_family_npi(
                family="N4", cases_dir=out_dir, case_names=n4_cases,
                naive_a=naive_a, naive_b=naive_b,
                expected_sha_a=sha_a, expected_sha_b=sha_b,
                require_verified_shas=True,
                calibration_reports=good_cal, require_calibration=True, runner="local",
            )
            raise AssertionError("Expected SystemExit when author_mode is unspecified in protocol mode")
        except SystemExit as e_cb1:
            assert "author-mode" in str(e_cb1)

        # Pre-run SHA mismatch -> ValueError
        try:
            score_family_npi(
                family="N4", cases_dir=out_dir, case_names=n4_cases,
                naive_a=naive_a, naive_b=naive_b,
                expected_sha_a="0" * 64, expected_sha_b=sha_b,
                require_verified_shas=True,
                author_mode="unit_test_dual",
                prompt_sha256="a" * 64,
                calibration_reports=good_cal, require_calibration=True, runner="local",
            )
            raise AssertionError("Expected ValueError on pre-run SHA-256 mismatch")
        except ValueError:
            pass

        rep_path = tdir / "npi_n4_report.json"
        rep = score_family_npi(
            family="N4",
            cases_dir=out_dir,
            case_names=n4_cases,
            naive_a=naive_a,
            naive_b=naive_b,
            expected_sha_a=sha_a,
            expected_sha_b=sha_b,
            require_verified_shas=True,
            author_mode="unit_test_dual",
            prompt_sha256="a" * 64,
            calibration_reports=good_cal,
            require_calibration=True,
            runner="local",
            out_json=rep_path,
        )
        assert rep["classification"] == "pred_le_0"
        assert rep["eligible_for_h6"] is True
        assert rep["authoring_provenance"]["pre_run_shas_verified"] is True
        assert rep["calibration_gate"]["integrity_verified"] is True
        loaded = json.loads(rep_path.read_text(encoding="utf-8"))
        assert loaded["report_sha256"] == compute_report_sha256(loaded)

        # Trivial instant crash -> invalid_script, NEVER pred_gt_0
        trivial_crash = tdir / "trivial.py"
        trivial_crash.write_text("raise RuntimeError('instant crash without reading data')\n", encoding="utf-8")
        syntax_err = tdir / "syntax_bad.py"
        syntax_err.write_text("def broken(:\n    pass\n", encoding="utf-8")
        rep_inv = score_family_npi(
            family="H", cases_dir=out_dir, case_names=n4_cases,
            naive_a=trivial_crash, naive_b=syntax_err, runner="local",
        )
        assert rep_inv["classification"] == "invalid_script" and rep_inv["eligible_for_h6"] is False

        # Genuine runtime failure + >45 LOC genuine script -> pred_gt_0
        genuine_fail = tdir / "genuine_fail.py"
        genuine_fail.write_text(
            """import json, geopandas as gpd, netCDF4 as nc
zones = gpd.read_file("data/zones.geojson")
with nc.Dataset("data/precip_tp.nc") as ds:
    _ = ds.variables["nonexistent_expected_var"][:]
open("answer.json", "w").write(json.dumps({str(z): 0.0 for z in zones["ZONE_ID"]}))
""",
            encoding="utf-8",
        )
        long_script = tdir / "long_naive.py"
        filler = "\n".join(f"v_{i} = {i}" for i in range(46))
        long_script.write_text(
            filler
            + '\nimport json, geopandas as gpd\nz = gpd.read_file("data/zones.geojson")\n'
            + 'open("answer.json","w").write(json.dumps({str(k): 0.0 for k in z["ZONE_ID"]}))\n',
            encoding="utf-8",
        )
        rep_gt = score_family_npi(
            family="H", cases_dir=out_dir, case_names=n4_cases,
            naive_a=genuine_fail, naive_b=long_script, runner="local",
        )
        assert rep_gt["classification"] == "pred_gt_0"


def _run_standalone() -> None:
    with tempfile.TemporaryDirectory(prefix="test_p2b_dev_npi_") as td:
        pool_tuple = _make_dev_npi_pool(td)
        tests = [
            ("test_dev_npi_all_5_families_quality_o3_and_zero_overlap", lambda: test_dev_npi_all_5_families_quality_o3_and_zero_overlap(pool_tuple)),
            ("test_80_window_spatial_iou_disjoint_spares_and_retry_advance", test_80_window_spatial_iou_disjoint_spares_and_retry_advance),
            ("test_b3_p2a_ledger_content_no_git_sha_and_git_diff_guards", test_b3_p2a_ledger_content_no_git_sha_and_git_diff_guards),
            ("test_a9_strict_allowlist_overwrite_guard_and_sibling_safety", test_a9_strict_allowlist_overwrite_guard_and_sibling_safety),
            ("test_b6_npi_loc_counter_calibration_integrity_and_invalid_script_rules", test_b6_npi_loc_counter_calibration_integrity_and_invalid_script_rules),
            ("test_b6_score_p2b_npi_end_to_end_on_dev_npi_n4", lambda: test_b6_score_p2b_npi_end_to_end_on_dev_npi_n4(pool_tuple)),
        ]
        for name, fn in tests:
            fn()
            print(f"PASS: {name}", flush=True)
        print(f"\nALL {len(tests)}/{len(tests)} P2B GENERATOR & NPI TESTS PASSED", flush=True)


if __name__ == "__main__":
    _run_standalone()
