"""Unit and integration tests for Pre-RQ1 / Post-Stage-6 engineering fixes (P2, P5, P10).

Covers:
  - P2: Pre-round `/v1/models` health check (Bearer auth via `GEO_RSI_API_KEY`),
        `transport_error` and zero-turn `api_error` retry/abort without polluting
        selection/heldout pass rates or caching zero-turn failures as `pass=False`.
  - P5: `splits_primary.json` / `splits_fallback.json` disk-name sync with `run_e3_stage.py`,
        stricter `--se-mult` (`1.645`/`1.96`), `--disable-efficiency-tiebreak`, and
        `--same-city-heldout-cases` evaluation in `evolve.py`.
  - P10: `benchmarks/gen_v2_hard8.py` `v2_06_heterogeneous_mosaic` consistent `EPSG:32633`
         tiles/metadata/reference truth and `v2_07_gtfs_full_freq_exc` non-divisible
         unambiguous GTFS frequency window.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT))

import evolve  # noqa: E402
import run_e3_stage  # noqa: E402
from benchmarks import gen_v2_hard8  # noqa: E402
from benchmarks.score import score_answer  # noqa: E402
from tasks import TaskSpec  # noqa: E402


def _make_dummy_case(root: Path, cid: str, answer_val: float = 42.0) -> TaskSpec:
    cdir = root / cid
    (cdir / "input" / "data").mkdir(parents=True, exist_ok=True)
    (cdir / "hidden").mkdir(parents=True, exist_ok=True)
    (cdir / "input" / "prompt.md").write_text(f"Solve {cid}.\n", encoding="utf-8")
    (cdir / "hidden" / "truth.json").write_text(
        json.dumps({"case": cid, "tolerance": {"type": "abs", "value": 0.1}, "answer": {"x": answer_val}}),
        encoding="utf-8",
    )
    (cdir / "hidden" / "audit.json").write_text(json.dumps({"variants": {}}), encoding="utf-8")
    return TaskSpec(
        name=cid,
        family="test",
        split="test",
        instance_dir=cdir,
        prompt_path=cdir / "input" / "prompt.md",
        input_data_dir=cdir / "input" / "data",
    )


def _ok_result(attempt_dir: Path, *, answer_val: float = 42.0, turns: int = 3, cost: float = 0.01) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    (attempt_dir / "answer.json").write_text(json.dumps({"x": answer_val}), encoding="utf-8")
    (attempt_dir / "log.jsonl").write_text("", encoding="utf-8")
    (attempt_dir / "final_reply.txt").write_text("Done.", encoding="utf-8")
    res = {
        "model": "test-model",
        "policy": "test",
        "sandbox": "mock",
        "termination": "final",
        "llm_turns": turns,
        "tool_uses": 1,
        "seconds": 1.0,
        "prompt_tokens": 100,
        "cached_tokens": 0,
        "completion_tokens": 50,
        "est_cost_rmb": cost,
        "has_answer": True,
        "leaked": False,
    }
    (attempt_dir / "result.json").write_text(json.dumps(res), encoding="utf-8")
    return res


def _dropout_result(attempt_dir: Path, *, termination: str = "transport_error", turns: int = 0) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    (attempt_dir / "log.jsonl").write_text(
        json.dumps({"step": 1, "event": termination, "error": "ConnectError: Connection refused"}) + "\n",
        encoding="utf-8",
    )
    res = {
        "model": "test-model",
        "policy": "test",
        "sandbox": "mock",
        "termination": termination,
        "llm_turns": turns,
        "tool_uses": 0,
        "seconds": 0.1,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "est_cost_rmb": 0.0,
        "has_answer": False,
        "leaked": False,
    }
    (attempt_dir / "result.json").write_text(json.dumps(res), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# P2 Tests
# ---------------------------------------------------------------------------
def test_p2_health_check_bearer_auth_and_failure():
    assert evolve.derive_models_url("http://127.0.0.1:18000/v1/chat/completions") == "http://127.0.0.1:18000/v1/models"
    assert evolve.derive_models_url("http://127.0.0.1:18000/v1") == "http://127.0.0.1:18000/v1/models"
    assert evolve.derive_models_url("http://127.0.0.1:18000/v1/models") == "http://127.0.0.1:18000/v1/models"
    assert evolve.derive_models_url("http://127.0.0.1:18000") == "http://127.0.0.1:18000/v1/models"

    expected_token = "unit-test-bearer-secret"
    seen_headers: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            auth = self.headers.get("Authorization", "")
            seen_headers.append(auth)
            if self.path != "/v1/models":
                self.send_response(404)
                self.end_headers()
                return
            if auth != f"Bearer {expected_token}":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "qwen4-35b-a3b"}]}).encode("utf-8"))

        def log_message(self, format, *args):  # noqa: A002
            return

    with socketserver.TCPServer(("127.0.0.1", 0), _Handler) as srv:
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
            with mock.patch.dict(os.environ, {"GEO_RSI_API_KEY": expected_token}, clear=False):
                h = evolve.check_llm_endpoint_health(chat_url, model="qwen4-35b-a3b", timeout_s=5.0)
                assert h["ok"] is True
                assert h["status_code"] == 200
                assert h["model_present"] is True
                assert seen_headers[-1] == f"Bearer {expected_token}"

            # Wrong key must raise EndpointHealthError (HTTP 401)
            with mock.patch.dict(os.environ, {"GEO_RSI_API_KEY": "wrong-key"}, clear=False):
                try:
                    evolve.check_llm_endpoint_health(chat_url, model="qwen4-35b-a3b", timeout_s=5.0)
                    raise AssertionError("Expected EndpointHealthError on 401")
                except evolve.EndpointHealthError as e:
                    assert "401" in str(e)
        finally:
            srv.shutdown()

    # Closed port must raise EndpointHealthError
    try:
        evolve.check_llm_endpoint_health(f"http://127.0.0.1:{port}/v1/chat/completions", api_key="k", timeout_s=2.0)
        raise AssertionError("Expected EndpointHealthError on closed port")
    except evolve.EndpointHealthError:
        pass


def test_p2_evaluate_retries_and_aborts_without_poisoning_cache():
    assert evolve.is_infra_dropout_result({"termination": "transport_error", "llm_turns": 2}) is True
    assert evolve.is_infra_dropout_result({"termination": "api_error", "llm_turns": 0}) is True
    assert evolve.is_infra_dropout_result({"termination": "api_error", "llm_turns": 3}) is False
    assert evolve.is_infra_dropout_result({"termination": "final", "llm_turns": 1}) is False

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        spec = _make_dummy_case(root / "bench", "c_test", answer_val=42.0)
        reg = {"c_test": spec}
        g = evolve.HarnessGenome(gen_id="gen_00", parent_id=None)

        # Case A: Transient transport_error recovers on retry 2
        calls = {"n": 0}

        def _transient_eval(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return _dropout_result(kwargs["attempt_dir"], termination="transport_error", turns=0)
            return _ok_result(kwargs["attempt_dir"], answer_val=42.0)

        eval_a = root / "eval_a"
        with mock.patch.object(evolve, "evaluate_attempt", side_effect=_transient_eval):
            sm = evolve.evaluate_genome_on_cases(
                g, ["c_test"], eval_a,
                attempts_per_case=1, workers=1, task_registry=reg,
                max_infra_retries=2, infra_retry_backoff_s=0.0,
            )
        assert calls["n"] == 2
        assert sm["total_passed"] == 1 and sm["total_attempts"] == 1 and sm["infra_dropouts"] == 0
        assert (eval_a / "summary.json").exists()

        # Case B: Persistent zero-turn api_error aborts WITHOUT writing summary/score/result.json
        eval_b = root / "eval_b"

        def _always_dropout(**kwargs):
            return _dropout_result(kwargs["attempt_dir"], termination="api_error", turns=0)

        with mock.patch.object(evolve, "evaluate_attempt", side_effect=_always_dropout):
            try:
                evolve.evaluate_genome_on_cases(
                    g, ["c_test"], eval_b,
                    attempts_per_case=1, workers=1, task_registry=reg,
                    max_infra_retries=1, infra_retry_backoff_s=0.0,
                )
                raise AssertionError("Expected TransportDropoutError on persistent zero-turn api_error")
            except evolve.TransportDropoutError as e:
                assert len(e.dropouts) == 1

        assert not (eval_b / "c_test" / "a01" / "result.json").exists(), "Dropout result.json must NOT remain cached"
        assert not (eval_b / "summary.json").exists(), "summary.json must NOT be written on dropout abort"
        assert not (eval_b / "c_test" / "score.json").exists(), "score.json must NOT be written on dropout abort"

        # Case C: Pre-existing stale dropout result.json on disk is purged & re-run on resume
        eval_c = root / "eval_c"
        _dropout_result(eval_c / "c_test" / "a01", termination="transport_error", turns=0)
        assert (eval_c / "c_test" / "a01" / "result.json").exists()
        rerun_calls = {"n": 0}

        def _recover_on_resume(**kwargs):
            rerun_calls["n"] += 1
            return _ok_result(kwargs["attempt_dir"], answer_val=42.0)

        with mock.patch.object(evolve, "evaluate_attempt", side_effect=_recover_on_resume):
            sm_c = evolve.evaluate_genome_on_cases(
                g, ["c_test"], eval_c,
                attempts_per_case=1, workers=1, task_registry=reg,
                max_infra_retries=1, infra_retry_backoff_s=0.0,
            )
        assert rerun_calls["n"] == 1
        assert sm_c["total_passed"] == 1 and sm_c["pass_rate"] == 1.0


def test_p2_run_e3_stage_cli_wiring():
    proc = subprocess.run(
        [sys.executable, str(WT_ROOT / "run_e3_stage.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    for flag in ("--se-mult", "--disable-efficiency-tiebreak", "--same-city-heldout-cases", "--no-health-check", "--max-infra-retries"):
        assert flag in proc.stdout, f"Missing CLI flag {flag} in run_e3_stage.py --help"


def test_p2_run_evolution_aborts_on_unhealthy_endpoint():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bench_dir = root / "bench"
        _make_dummy_case(bench_dir, "tr1", answer_val=10.0)
        with (
            mock.patch.object(evolve, "EVOLVE_ROOT", root / "evolution"),
            mock.patch.object(
                evolve,
                "check_llm_endpoint_health",
                side_effect=evolve.EndpointHealthError("HTTP 503 down"),
            ),
        ):
            try:
                evolve.run_evolution(
                    "exp_unhealthy",
                    mode="prompt",
                    rounds=1,
                    cases_dir=bench_dir,
                    train_cases=["tr1"],
                    selection_cases=["tr1"],
                    heldout_cases=[],
                    workers=1,
                    health_check=True,
                )
                raise AssertionError("Expected EndpointHealthError to abort run_evolution")
            except evolve.EndpointHealthError as e:
                assert "503" in str(e)
        assert not (root / "evolution" / "exp_unhealthy" / "lineage.json").exists()


# ---------------------------------------------------------------------------
# P5 Tests
# ---------------------------------------------------------------------------
def test_p5_splits_disk_names_match_run_e3_stage():
    expected = [(s, c) for s, c in run_e3_stage.FAR_HELDOUT_SPECS]
    legacy = {"p05_berlin_t1t3", "p08_t4_vienna_walk", "p09_t4_vienna_walk2"}

    for sfn in ("splits_primary.json", "splits_fallback.json"):
        sp = json.loads((WT_ROOT / "benchmarks" / "e3_pool" / sfn).read_text(encoding="utf-8"))
        refs = [(r["suite"], r["case"]) for r in sp["far_heldout_burned_refs"]]
        assert refs == expected, f"{sfn} far_heldout_burned_refs mismatch: {refs} != {expected}"
        raw_txt = json.dumps(sp)
        for bad in legacy:
            assert bad not in raw_txt, f"Legacy name {bad} still present in {sfn}"

    gen_e3_txt = (WT_ROOT / "benchmarks" / "gen_e3_pool.py").read_text(encoding="utf-8")
    for bad in legacy:
        assert bad not in gen_e3_txt, f"Legacy name {bad} still present in benchmarks/gen_e3_pool.py"


def test_p5_se_mult_and_disable_efficiency_tiebreak():
    def _mk(per_case_passes: list[int], att: int = 2, turns: float = 10.0, cost: float = 0.04) -> dict[str, Any]:
        pc = {f"c{i:02d}": {"passed": p, "attempts": att} for i, p in enumerate(per_case_passes)}
        tot_p = sum(per_case_passes)
        tot_a = att * len(per_case_passes)
        return {
            "total_passed": tot_p,
            "total_attempts": tot_a,
            "pass_rate": tot_p / tot_a,
            "avg_turns": turns,
            "avg_cost_rmb": cost,
            "per_case": pc,
        }

    # Borderline +4/24 gain: z ~ 1.15 -> accepted at se_mult=1.0, REJECTED at 1.645 and 1.96
    best = _mk([1] * 12, att=2, turns=10.0, cost=0.04)
    cand = _mk([2] * 4 + [1] * 8, att=2, turns=10.0, cost=0.04)
    acc_10, reason_10, stats_10 = evolve.check_acceptance_se(best, cand, se_mult=1.0)
    acc_1645, reason_1645, stats_1645 = evolve.check_acceptance_se(best, cand, se_mult=1.645)
    acc_196, reason_196, stats_196 = evolve.check_acceptance_se(best, cand, se_mult=1.96)
    assert acc_10 is True and stats_10["se_mult"] == 1.0
    assert acc_1645 is False and "1.645*SE" in reason_1645 and stats_1645["se_mult"] == 1.645
    assert acc_196 is False and "1.96*SE" in reason_196 and stats_196["se_mult"] == 1.96

    # Efficiency tie-breaker: delta == 0, 25% fewer turns, lower cost
    eff_cand = _mk([1] * 12, att=2, turns=7.5, cost=0.03)
    acc_eff_on, reason_eff_on, _ = evolve.check_acceptance_se(best, eff_cand, se_mult=1.645, allow_efficiency_tiebreak=True)
    acc_eff_off, reason_eff_off, _ = evolve.check_acceptance_se(best, eff_cand, se_mult=1.645, allow_efficiency_tiebreak=False)
    assert acc_eff_on is True and "efficiency win" in reason_eff_on.lower()
    assert acc_eff_off is False and "REJECTED" in reason_eff_off


def test_p5_same_city_heldout_cases_in_run_evolution():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bench_dir = root / "bench"
        sel_cases = ["sel1", "sel2", "sel3", "sel4"]
        for cid in ("tr1", *sel_cases, "ho_cross1", "ho_same1"):
            _make_dummy_case(bench_dir, cid, answer_val=10.0)

        def _fake_eval(**kwargs):
            # gen_00 fails, gen_01 passes everything -> accepted cleanly at se_mult=1.645
            pol_name = kwargs["policy"].name
            ans = 10.0 if pol_name != "gen_00" else 999.0
            return _ok_result(kwargs["attempt_dir"], answer_val=ans, cost=0.02)

        def _fake_propose(best, train_cases, train_dir, train_summary, history_notes, next_gen_id, **kwargs):
            cand = evolve.HarnessGenome(gen_id=next_gen_id, parent_id=best.gen_id, prompt_rules="Verify units.")
            return cand, {"calls": 1, "retries": 0, "est_cost_rmb": 0.05}

        with (
            mock.patch.object(evolve, "EVOLVE_ROOT", root / "evolution"),
            mock.patch.object(evolve, "evaluate_attempt", side_effect=_fake_eval),
            mock.patch.object(evolve, "propose_mutation", side_effect=_fake_propose),
        ):
            evolve.run_evolution(
                "exp_p5_test",
                mode="prompt",
                rounds=1,
                cases_dir=bench_dir,
                train_cases=["tr1"],
                selection_cases=sel_cases,
                heldout_cases=["ho_cross1"],
                same_city_heldout_cases=["ho_same1"],
                train_attempts=1,
                selection_attempts=1,
                heldout_attempts=1,
                se_mult=1.645,
                disable_efficiency_tiebreak=True,
                workers=1,
                health_check=False,
            )

        exp_dir = root / "evolution" / "exp_p5_test"
        cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg["se_mult"] == 1.645
        assert cfg["disable_efficiency_tiebreak"] is True
        assert cfg["same_city_heldout_cases"] == ["ho_same1"]

        lineage = json.loads((exp_dir / "lineage.json").read_text(encoding="utf-8"))
        assert len(lineage) == 2
        assert lineage[0]["heldout_summary"]["pass_rate"] == 0.0
        assert lineage[0]["same_city_heldout_summary"]["pass_rate"] == 0.0
        assert lineage[1]["accepted"] is True
        assert lineage[1]["heldout_summary"]["pass_rate"] == 1.0
        assert lineage[1]["same_city_heldout_summary"]["pass_rate"] == 1.0
        assert (exp_dir / "gen_01" / "same_city_heldout" / "summary.json").exists()

        tax = json.loads((exp_dir / "rsi_tax.json").read_text(encoding="utf-8"))
        # 14 target rollouts (gen_00: 1 tr + 4 sel + 1 ho + 1 sc_ho = 7; gen_01: 7) * 0.02 = 0.28
        assert abs(tax["total_target_cost_rmb"] - 0.28) < 1e-6
        assert abs(tax["total_meta_cost_rmb"] - 0.05) < 1e-6


# ---------------------------------------------------------------------------
# P10 Tests
# ---------------------------------------------------------------------------
def _locate_berlin_cache() -> Path | None:
    candidates = [
        WT_ROOT / "benchmarks" / ".cache" / "cities",
        Path("/home/lilya/Code/mine/geo-rsi-infra/benchmarks/.cache/cities"),
    ]
    env_p = os.environ.get("GEO_RSI_CACHE_CITIES")
    if env_p:
        candidates.insert(0, Path(env_p))
    for p in candidates:
        if (p / "berlin" / "S2" / "B04.tif").exists():
            return p
    return None


def _locate_gwb_root() -> Path | None:
    candidates = [
        WT_ROOT.parent / "gis-workflow-bench",
        Path("/home/lilya/Code/mine/gis-workflow-bench"),
    ]
    env_p = os.environ.get("GWB_ROOT")
    if env_p:
        candidates.insert(0, Path(env_p))
    for p in candidates:
        if (p / "tasks/t01c_transit_quality/network/vienna/input/data/gtfs/routes.txt").exists():
            return p
    return None


def test_p10_v2_06_heterogeneous_mosaic_epsg32633_consistency():
    import geopandas as gpd
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds

    cache_cities = _locate_berlin_cache()
    if cache_cities is None:
        print("  [SKIP] Berlin S2 cache unavailable; skipping real-data v2_06 build check")
        return

    with tempfile.TemporaryDirectory() as td:
        out_v2 = Path(td)
        with (
            mock.patch.object(gen_v2_hard8, "OUT_V2", out_v2),
            mock.patch.object(gen_v2_hard8, "CACHE_CITIES", cache_cities),
        ):
            meta = gen_v2_hard8.build_v2_06_heterogeneous_mosaic()

        assert meta["quality_ok"] is True, f"v2_06 failed audit_case_quality: {meta}"
        assert len(meta["active_traps"]) == 3 and not meta["colliding_pairs"]
        assert float(meta["min_pairwise_sep"]) >= 1.5

        cdir = out_v2 / "v2_06_heterogeneous_mosaic"
        tiles_dir = cdir / "input" / "data" / "tiles"
        epsg33 = CRS.from_epsg(32633)
        epsg32 = CRS.from_epsg(32632)

        for tname, exp_crs, exp_mgrs in (
            ("tile_nw", epsg33, "T33UUU"),
            ("tile_ne", epsg33, "T33UUU"),
            ("tile_se", epsg33, "T33UUU"),
            ("tile_sw", epsg32, "T32UQD"),
        ):
            tdir = tiles_dir / tname
            for fn in ("B04.tif", "B08.tif", "SCL.tif"):
                with rasterio.open(tdir / fn) as ds:
                    assert ds.crs == exp_crs, f"{tname}/{fn} expected {exp_crs}, got {ds.crs}"
            xml_txt = (tdir / "metadata.xml").read_text(encoding="utf-8")
            assert exp_mgrs in xml_txt, f"{tname}/metadata.xml missing {exp_mgrs}"
            if exp_crs == epsg33:
                assert "T32UQD" not in xml_txt, f"{tname}/metadata.xml still leaks T32UQD"

        # Independent agent-style solver following prompt.md onto an independent EPSG:32633 10m grid
        # (using only input/data/* files — no access to generator internals!)
        bounds_33 = []
        for tdir in sorted(tiles_dir.iterdir()):
            with rasterio.open(tdir / "B04.tif") as ds:
                bounds_33.append(transform_bounds(ds.crs, epsg33, *ds.bounds, densify_pts=21))
        minx = np.floor(min(b[0] for b in bounds_33) / 10.0) * 10.0
        miny = np.floor(min(b[1] for b in bounds_33) / 10.0) * 10.0
        maxx = np.ceil(max(b[2] for b in bounds_33) / 10.0) * 10.0
        maxy = np.ceil(max(b[3] for b in bounds_33) / 10.0) * 10.0
        W = int(round((maxx - minx) / 10.0))
        H = int(round((maxy - miny) / 10.0))
        grid_tr = from_origin(minx, maxy, 10.0, 10.0)

        sum_r4 = np.zeros((H, W), dtype=np.float64)
        sum_r8 = np.zeros((H, W), dtype=np.float64)
        cnt = np.zeros((H, W), dtype=np.int32)
        for tdir in sorted(tiles_dir.iterdir()):
            xml_txt = (tdir / "metadata.xml").read_text(encoding="utf-8")
            q = float(re.search(r"<BOA_QUANTIFICATION_VALUE[^>]*>\s*([+-]?\d+(?:\.\d+)?)\s*</BOA_QUANTIFICATION_VALUE>", xml_txt).group(1))
            off = float(re.search(r"<BOA_ADD_OFFSET[^>]*>\s*([+-]?\d+(?:\.\d+)?)\s*</BOA_ADD_OFFSET>", xml_txt).group(1))
            with rasterio.open(tdir / "B04.tif") as s4, rasterio.open(tdir / "B08.tif") as s8, rasterio.open(tdir / "SCL.tif") as ss:
                raw4 = s4.read(1)
                raw8 = s8.read(1)
                a4 = np.where(raw4 == s4.nodata, np.nan, raw4.astype(np.float32))
                a8 = np.where(raw8 == s8.nodata, np.nan, raw8.astype(np.float32))
                c4 = (a4 + np.float32(off)) / np.float32(q)
                c8 = (a8 + np.float32(off)) / np.float32(q)
                b4_d = np.full((H, W), np.nan, dtype=np.float32)
                b8_d = np.full((H, W), np.nan, dtype=np.float32)
                scl_d = np.zeros((H, W), dtype=np.uint8)
                reproject(c4, b4_d, src_transform=s4.transform, src_crs=s4.crs, src_nodata=np.nan, dst_transform=grid_tr, dst_crs=epsg33, dst_nodata=np.nan, resampling=Resampling.nearest)
                reproject(c8, b8_d, src_transform=s8.transform, src_crs=s8.crs, src_nodata=np.nan, dst_transform=grid_tr, dst_crs=epsg33, dst_nodata=np.nan, resampling=Resampling.nearest)
                reproject(ss.read(1), scl_d, src_transform=ss.transform, src_crs=ss.crs, src_nodata=0, dst_transform=grid_tr, dst_crs=epsg33, dst_nodata=0, resampling=Resampling.nearest)
                ok = np.isfinite(b4_d) & np.isfinite(b8_d) & np.isin(scl_d, [4, 5, 6])
                sum_r4[ok] += b4_d[ok]
                sum_r8[ok] += b8_d[ok]
                cnt[ok] += 1

        r4_m = np.where(cnt > 0, sum_r4 / np.where(cnt == 0, 1, cnt), np.nan)
        r8_m = np.where(cnt > 0, sum_r8 / np.where(cnt == 0, 1, cnt), np.nan)
        den = r8_m + r4_m
        ndvi = np.where(np.isfinite(den) & (den != 0), (r8_m - r4_m) / np.where(den == 0, 1.0, den), np.nan)

        zones = gpd.read_file(cdir / "input" / "data" / "zones.geojson").to_crs(epsg33)
        z_ras = rasterize([(g, i + 1) for i, g in enumerate(zones.geometry)], out_shape=(H, W), transform=grid_tr, fill=0, dtype=np.int32)
        agent_ans = {}
        for idx, zid in enumerate([str(x) for x in zones["zone_id"]], 1):
            v = ndvi[(z_ras == idx) & np.isfinite(ndvi)]
            agent_ans[zid] = round(float(np.mean(v)), 3) if v.size else None

        truth = json.loads((cdir / "hidden" / "truth.json").read_text(encoding="utf-8"))
        sc = score_answer(truth, agent_ans)
        assert sc["pass"] is True, f"Independent EPSG:32633 agent solver failed v2_06 truth: {sc}"


def test_p10_v2_07_gtfs_unambiguous_frequency_window():
    gwb_root = _locate_gwb_root()
    if gwb_root is None:
        print("  [SKIP] gis-workflow-bench Vienna GTFS unavailable; skipping real-data v2_07 build check")
        return

    with tempfile.TemporaryDirectory() as td:
        out_v2 = Path(td)
        with (
            mock.patch.object(gen_v2_hard8, "OUT_V2", out_v2),
            mock.patch.object(gen_v2_hard8, "GWB_ROOT", gwb_root),
        ):
            meta = gen_v2_hard8.build_v2_07_gtfs_full()

        assert meta["quality_ok"] is True, f"v2_07 failed audit_case_quality: {meta}"
        assert len(meta["active_traps"]) == 3 and not meta["colliding_pairs"]

        cdir = out_v2 / "v2_07_gtfs_full_freq_exc"
        gtfs_dir = cdir / "input" / "data" / "gtfs"
        freq_df = pd.read_csv(gtfs_dir / "frequencies.txt")
        assert len(freq_df) > 0

        def _hms(s: str) -> int:
            hh, mm, ss = (int(x) for x in str(s).split(":"))
            return hh * 3600 + mm * 60 + ss

        for row in freq_df.itertuples(index=False):
            span = _hms(row.end_time) - _hms(row.start_time)
            hw = int(row.headway_secs)
            assert span > 0 and span % hw != 0, f"Exact-multiple endpoint ambiguity in frequencies.txt: {row}"
            assert int(row.exact_times) == 1

        # Independently verify `<` and `<=` produce IDENTICAL counts matching truth.json
        routes = pd.read_csv(gtfs_dir / "routes.txt")
        trips = pd.read_csv(gtfs_dir / "trips.txt")
        st = pd.read_csv(gtfs_dir / "stop_times.txt")
        cal = pd.read_csv(gtfs_dir / "calendar.txt")
        cd = pd.read_csv(gtfs_dir / "calendar_dates.txt")
        truth = json.loads((cdir / "hidden" / "truth.json").read_text(encoding="utf-8"))
        target_routes = sorted(truth["answer"].keys())

        active = (
            set(cal[cal["friday"] == 1]["service_id"])
            | set(cd[cd["exception_type"] == 1]["service_id"])
        ) - set(cd[cd["exception_type"] == 2]["service_id"])
        first_dep = st.sort_values("stop_sequence").groupby("trip_id", as_index=False).first()
        first_dep["dep_sec"] = first_dep["departure_time"].map(_hms)
        tm = trips.merge(first_dep[["trip_id", "dep_sec"]], on="trip_id").merge(
            routes[["route_id", "route_short_name"]], on="route_id"
        )
        sub = tm[tm["service_id"].isin(active) & tm["route_short_name"].astype(str).isin(target_routes)]
        fmap = freq_df.groupby("trip_id").apply(lambda g: g.to_dict("records"), include_groups=False).to_dict()

        def _count(inclusive: bool) -> dict[str, int]:
            out = {r: 0 for r in target_routes}
            for row in sub.itertuples(index=False):
                tid, rname = str(row.trip_id), str(row.route_short_name)
                if tid in fmap:
                    for fr in fmap[tid]:
                        t = _hms(fr["start_time"])
                        t1 = _hms(fr["end_time"])
                        hw = int(fr["headway_secs"])
                        while (t <= t1) if inclusive else (t < t1):
                            if t >= 22 * 3600:
                                out[rname] += 1
                            t += hw
                elif int(row.dep_sec) >= 22 * 3600:
                    out[rname] += 1
            return out

        c_lt = _count(inclusive=False)
        c_le = _count(inclusive=True)
        assert c_lt == c_le == truth["answer"], "v2_07 counts must match truth identically under `<` and `<=`"


if __name__ == "__main__":
    test_p2_health_check_bearer_auth_and_failure()
    test_p2_evaluate_retries_and_aborts_without_poisoning_cache()
    test_p2_run_e3_stage_cli_wiring()
    test_p2_run_evolution_aborts_on_unhealthy_endpoint()
    test_p5_splits_disk_names_match_run_e3_stage()
    test_p5_se_mult_and_disable_efficiency_tiebreak()
    test_p5_same_city_heldout_cases_in_run_evolution()
    test_p10_v2_06_heterogeneous_mosaic_epsg32633_consistency()
    test_p10_v2_07_gtfs_unambiguous_frequency_window()
    print("ALL POST-STAGE-6 PREP (P2/P5/P10) TESTS PASSED!")
