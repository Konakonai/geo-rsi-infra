"""Clean, Unconfounded Multi-Round Harness RSI Engine (`evolve.py` v2).

Supports the Phase-3 pre-registered controlled same-algorithm pair (`RESEARCH_PLAN.md`):
- `--mode tools`  (`evolve-tools`) : mutates `prompt_rules` and/or reusable tools in `/work/tools/`
- `--mode prompt` (`evolve-prompt`): identical search loop, feedback, budget, and selection gate,
  restricted to `prompt_rules` only (isolating artifact form as the sole independent variable).

All four Phase-2.5 confounds are REMOVED by default (available only via explicit ablation flags):
1. No tool-category hints and no tool-over-prose bias in the meta-prompt (`--legacy-mode` restores v1).
2. No trap labels in the training failure digest (`--leak-labels` enables L-code / L-prompt ablation).
3. Separate selection-split acceptance gate requiring paired improvement >= `se_mult * SE`
   (replaces the noisy +1/9 training-set gate).
4. No hardcoded `FORBIDDEN_TERMS` blacklist by default (`--with-linter` enables G-lint ablation).

Additional Phase-3 upgrades:
- Hardened Gate 2 (`smoke_test_tools`) executes tools against a real mini spatial fixture
  (GeoTIFF + GeoJSON + GPKG network + XML + CSV) and rejects tracebacks / silent failures.
- Full RSI Tax telemetry: logs every Meta-Agent call, retry, token count, and cost into `lineage.json`.
- Supports both local OpenAI-compatible vLLM (Colab RTX PRO 6000) and DashScope/OpenAI endpoints.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from benchmarks.score import score_run_dir
from eval_kernel import (
    API_BASE_URL,
    API_STYLE,
    TransportAPIError,
    _resolve_api_style,
    call_llm_httpx,
    estimate_cost_rmb,
    evaluate_attempt,
    load_api_key,
    run_sandboxed_bash,
)
from policy import BASE_SYSTEM_PROMPT, AgentPolicy
from tasks import HELDOUT_CASES, REPO_ROOT, TASKS, TRAIN_CASES, TaskSpec

EVOLVE_ROOT = REPO_ROOT / "evolution"
WORK_ROOT = REPO_ROOT / ".work"

MAX_PROMPT_CHARS = 1600
MAX_TOOLS = 3
MAX_TOOL_CHARS = 12000

# Optional static blacklist (OFF by default; enabled ONLY with `--with-linter` for G-lint ablation)
FORBIDDEN_TERMS = [
    "vienna", "wien", "schönbrunn", "karlsplatz", "donau", "hietzing",
    "berlin", "helsinki", "melbourne",
    "sentinel-2", "sentinel2", "boa_add_offset", "boa_quantification",
    "mtd_msil2a", "parks.geojson", "ways.gpkg", "metro_stations", "dem_30m",
    "pop_100m", "water.gpkg", "districts.geojson", "district_code",
    "u-bahn", "ubahn", "-1000", "1200", "170.0", "31256", "32633",
    "worldpop", "copernicus", "örok", "güteklassen", "c01_", "c02_", "c03_",
    "c04_", "c05_", "99999",
]


@dataclass
class HarnessGenome:
    gen_id: str
    parent_id: str | None
    prompt_rules: str = ""
    tools: dict[str, str] = field(default_factory=dict)
    rationale: str = "Initial bare Freehand baseline (no custom rules or tools)."

    def to_policy(self, *, system_suffix: str = "") -> AgentPolicy:
        sys_p = BASE_SYSTEM_PROMPT
        if self.tools:
            tool_list = ", ".join(f"`/work/tools/{k}`" for k in sorted(self.tools))
            sys_p += (
                f"\nWorkspace helper scripts in `/work/tools/`: {tool_list} (read-only script files).\n"
                "Run `python3 /work/tools/<name> --help` for CLI arguments and usage.\n"
            )
        if self.prompt_rules.strip():
            sys_p += "\n" + self.prompt_rules.strip() + "\n"
        if system_suffix.strip():
            sys_p += "\n" + system_suffix.strip() + "\n"
        return AgentPolicy(
            name=self.gen_id,
            system_prompt=sys_p,
            workspace_tools=dict(self.tools),
        )

    def save(self, gen_dir: Path) -> None:
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "genome.json").write_text(
            json.dumps(
                {
                    "gen_id": self.gen_id,
                    "parent_id": self.parent_id,
                    "rationale": self.rationale,
                    "prompt_rules": self.prompt_rules,
                    "prompt_chars": len(self.prompt_rules),
                    "tools": sorted(self.tools.keys()),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (gen_dir / "prompt_rules.txt").write_text(self.prompt_rules, encoding="utf-8")
        tdir = gen_dir / "tools"
        if tdir.exists():
            shutil.rmtree(tdir)
        if self.tools:
            tdir.mkdir(parents=True, exist_ok=True)
            for name, code in self.tools.items():
                (tdir / name).write_text(code, encoding="utf-8")


def lint_genome(
    genome: HarnessGenome,
    *,
    mode: str = "tools",
    with_linter: bool = False,
) -> list[str]:
    """Gate 1: structural, syntax, and mode constraints (+ optional G-lint blacklist)."""
    issues: list[str] = []
    if len(genome.prompt_rules) > MAX_PROMPT_CHARS:
        issues.append(f"prompt_rules too long: {len(genome.prompt_rules)} > {MAX_PROMPT_CHARS}")
    if mode == "prompt" and genome.tools:
        issues.append(f"mode=prompt forbids workspace tools, got: {sorted(genome.tools.keys())}")
    if len(genome.tools) > MAX_TOOLS:
        issues.append(f"too many tools: {len(genome.tools)} > {MAX_TOOLS}")

    blobs = [("prompt_rules", genome.prompt_rules)]
    for tname, tcode in genome.tools.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,30}\.py", tname):
            issues.append(f"invalid tool filename: {tname}")
        if len(tcode) > MAX_TOOL_CHARS:
            issues.append(f"tool {tname} too long: {len(tcode)} > {MAX_TOOL_CHARS}")
        try:
            ast.parse(tcode)
        except SyntaxError as e:
            issues.append(f"tool {tname} syntax error: {e}")
        blobs.append((f"tool:{tname}", tcode))

    if with_linter:
        for label, text in blobs:
            low = text.lower()
            hits = []
            for term in FORBIDDEN_TERMS:
                if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", low):
                    hits.append(term)
            if hits:
                issues.append(f"{label} contains forbidden task-specific/spoiler terms: {hits}")
    return issues


def _build_mini_spatial_fixture(data_dir: Path) -> None:
    """Create a real, lightweight multi-format geospatial fixture for Gate 2."""
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds
    from shapely.geometry import LineString, Polygon

    data_dir.mkdir(parents=True, exist_ok=True)
    # 1. Real GeoTIFF (16x16, EPSG:4326, nodata=-9999)
    arr = np.full((16, 16), 2500, dtype=np.int16)
    arr[0:2, 0:2] = -9999
    tr = from_bounds(10.0, 50.0, 10.16, 50.16, 16, 16)
    with rasterio.open(
        data_dir / "tiny_raster.tif",
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=tr,
        nodata=-9999,
    ) as ds:
        ds.write(arr, 1)

    # 2. Real polygon GeoJSON
    polys = gpd.GeoDataFrame(
        {"unit_id": ["u1", "u2"], "name": ["north", "south"]},
        geometry=[
            Polygon([(10.01, 50.01), (10.07, 50.01), (10.07, 50.07), (10.01, 50.07)]),
            Polygon([(10.09, 50.09), (10.15, 50.09), (10.15, 50.15), (10.09, 50.15)]),
        ],
        crs="EPSG:4326",
    )
    polys.to_file(data_dir / "tiny_polygons.geojson", driver="GeoJSON")

    # 3. Real LineString network GeoPackage
    net = gpd.GeoDataFrame(
        {"edge_id": [1, 2, 3], "oneway": ["yes", "no", ""]},
        geometry=[
            LineString([(10.02, 50.02), (10.06, 50.02), (10.06, 50.06)]),
            LineString([(10.06, 50.06), (10.10, 50.10)]),
            LineString([(10.10, 50.10), (10.14, 50.14)]),
        ],
        crs="EPSG:4326",
    )
    net.to_file(data_dir / "tiny_network.gpkg", driver="GPKG")

    # 4. XML sidecar + CSV table
    (data_dir / "tiny_meta.xml").write_text(
        "<product><calibration><SCALE>10000</SCALE><OFFSET>-250</OFFSET></calibration></product>\n",
        encoding="utf-8",
    )
    (data_dir / "tiny_table.csv").write_text("unit_id,val\nu1,12.5\nu2,\n", encoding="utf-8")

    # 5. Mini 4-file GTFS feed directory (covers tabular/schedule tools)
    gtfs_dir = data_dir / "tiny_gtfs"
    gtfs_dir.mkdir(exist_ok=True)
    (gtfs_dir / "routes.txt").write_text("route_id,route_short_name\nR1,10\n", encoding="utf-8")
    (gtfs_dir / "trips.txt").write_text("route_id,service_id,trip_id\nR1,S1,T1\n", encoding="utf-8")
    (gtfs_dir / "stop_times.txt").write_text(
        "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "T1,22:00:00,22:00:00,ST1,1\nT1,22:10:00,22:10:00,ST2,2\n",
        encoding="utf-8",
    )
    (gtfs_dir / "calendar.txt").write_text(
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
        "S1,1,1,1,1,1,0,0,20260101,20261231\n",
        encoding="utf-8",
    )
    (gtfs_dir / "calendar_dates.txt").write_text("service_id,date,exception_type\n", encoding="utf-8")
    (gtfs_dir / "frequencies.txt").write_text(
        "trip_id,start_time,end_time,headway_secs,exact_times\nT1,22:00:00,23:00:00,600,1\n",
        encoding="utf-8",
    )

    # 6. Mini CF-1.8 NetCDF grid (when netCDF4 is available)
    try:
        import netCDF4 as nc  # type: ignore

        with nc.Dataset(data_dir / "tiny_grid.nc", "w") as ds:
            ds.Conventions = "CF-1.8"
            ds.createDimension("time", 2)
            ds.createDimension("lat", 2)
            ds.createDimension("lon", 2)
            vt = ds.createVariable("time", "i4", ("time",))
            vt.units = "days since 2025-01-01 00:00:00"
            vt.calendar = "noleap"
            vt[:] = [0, 31]
            vlat = ds.createVariable("lat", "f8", ("lat",))
            vlat[:] = [48.0, 48.5]
            vlon = ds.createVariable("lon", "f8", ("lon",))
            vlon[:] = [16.0, 359.5]
            v = ds.createVariable("tas", "f4", ("time", "lat", "lon"))
            v.units = "K"
            v[:] = 285.0
    except Exception as e:
        if os.environ.get("GEO_RSI_SANDBOX_MODE") == "podman":
            img = os.environ.get("GEO_RSI_OCI_IMAGE", "geo-rsi-sandbox:v1")
            nc_code = (
                "import netCDF4 as nc\n"
                "with nc.Dataset('/d/tiny_grid.nc', 'w') as ds:\n"
                "  ds.Conventions='CF-1.8'\n"
                "  ds.createDimension('time',2); ds.createDimension('lat',2); ds.createDimension('lon',2)\n"
                "  vt=ds.createVariable('time','i4',('time',)); vt.units='days since 2025-01-01 00:00:00'; vt.calendar='noleap'; vt[:]=[0,31]\n"
                "  ds.createVariable('lat','f8',('lat',))[:]=[48.0,48.5]\n"
                "  ds.createVariable('lon','f8',('lon',))[:]=[16.0,359.5]\n"
                "  v=ds.createVariable('tas','f4',('time','lat','lon')); v.units='K'; v[:]=285.0\n"
            )
            subprocess.run(
                ["podman", "run", "--rm", "--network=none", "-v", f"{data_dir.resolve()}:/d", img, "python3", "-c", nc_code],
                capture_output=True,
                timeout=20,
                check=False,
            )
        else:
            print(f"[WARN] netCDF4 unavailable ({e}); skipping tiny_grid.nc in Gate 2 fixture", file=sys.stderr)


def smoke_test_tools(tools: dict[str, str]) -> list[str]:
    """Gate 2: execute EVERY tool inside sandbox on a real mini spatial fixture.
    1. Run `--help` first to check CLI usage and catch import/top-level crashes.
    2. If `--help` exits 0 with non-empty usage AND advertises `--selftest`, execute
       `python3 /work/tools/<name> --selftest /work/data` and require rc=0, no traceback,
       and non-empty stdout.
    3. Otherwise (including argparse tools that omit `--selftest`, or positional tools),
       execute `python3 /work/tools/<name> /work/data` and require rc=0, no traceback,
       and non-empty stdout. Every tool MUST execute real code against the fixture.
    """
    if not tools:
        return []
    issues: list[str] = []
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_work = Path(tempfile.mkdtemp(prefix="smoke_w_", dir=str(WORK_ROOT)))
    tmp_data = Path(tempfile.mkdtemp(prefix="smoke_d_", dir=str(WORK_ROOT)))
    tmp_tools = Path(tempfile.mkdtemp(prefix="smoke_t_", dir=str(WORK_ROOT)))
    try:
        _build_mini_spatial_fixture(tmp_data)
        for tname, tcode in tools.items():
            (tmp_tools / tname).write_text(tcode, encoding="utf-8")

        for idx, tname in enumerate(sorted(tools)):
            w_dir = tmp_work / f"t_{idx}"
            (w_dir / "data").mkdir(parents=True)
            (w_dir / "tools").mkdir(parents=True)
            rc_h, out_h, el_h = run_sandboxed_bash(
                f"python3 -B /work/tools/{tname} --help",
                w_dir,
                tmp_data,
                ro_tools_dir=tmp_tools,
                timeout_s=15,
                memory_max="1G",
            )
            if "Traceback (most recent call last)" in out_h:
                # Only treat traceback on --help as immediate error if it wasn't just trying to open '--help' as a path
                if "No such file or directory" not in out_h and "--help" not in out_h.splitlines()[-1]:
                    issues.append(f"tool {tname} raised traceback on --help: {out_h[-400:]}")
                    continue

            help_ok = rc_h == 0 and bool(out_h.strip()) and "Traceback (most recent call last)" not in out_h
            if help_ok and "--selftest" in out_h:
                rc_s, out_s, el_s = run_sandboxed_bash(
                    f"python3 -B /work/tools/{tname} --selftest /work/data",
                    w_dir,
                    tmp_data,
                    ro_tools_dir=tmp_tools,
                    timeout_s=20,
                    memory_max="1G",
                )
                if "Traceback (most recent call last)" in out_s:
                    issues.append(f"tool {tname} raised Python traceback on --selftest: {out_s[-400:]}")
                elif rc_s != 0:
                    issues.append(f"tool {tname} failed --selftest (rc={rc_s}, {el_s:.1f}s): {out_s[-400:]}")
                elif not out_s.strip():
                    issues.append(f"tool {tname} exited 0 on --selftest but produced empty output")
                continue

            # Execute against `/work/data` fixture (required for positional tools AND argparse tools lacking --selftest)
            rc, out, elapsed = run_sandboxed_bash(
                f"python3 -B /work/tools/{tname} /work/data",
                w_dir,
                tmp_data,
                ro_tools_dir=tmp_tools,
                timeout_s=20,
                memory_max="1G",
            )
            if "Traceback (most recent call last)" in out:
                issues.append(f"tool {tname} raised Python traceback on fixture: {out[-400:]}")
            elif rc != 0:
                if help_ok:
                    issues.append(
                        f"tool {tname} passed --help but failed fixture execution `/work/data` "
                        f"(rc={rc}, {elapsed:.1f}s) and does not advertise `--selftest <data_dir>`; "
                        f"implement `--selftest <data_dir>` (or accept `<data_dir>`) so Gate 2 can test its main path: "
                        f"{out[-300:]}"
                    )
                else:
                    issues.append(
                        f"tool {tname} failed both --help (rc={rc_h}) and fixture smoke test "
                        f"(rc={rc}, {elapsed:.1f}s): {out[-400:]}"
                    )
            elif not out.strip():
                issues.append(f"tool {tname} exited 0 on fixture but produced empty output")
    finally:
        for d in (tmp_work, tmp_data, tmp_tools):
            shutil.rmtree(d, ignore_errors=True)
    return issues


class EndpointHealthError(RuntimeError):
    """Raised when the pre-round `/v1/models` health check fails."""


class TransportDropoutError(RuntimeError):
    """Raised when one or more evaluation attempts suffer an unrecovered infra dropout."""

    def __init__(self, message: str, *, dropouts: list[tuple[str, str, dict[str, Any]]] | None = None) -> None:
        super().__init__(message)
        self.dropouts = dropouts or []


def derive_models_url(api_base_url: str) -> str:
    """Derive the OpenAI-compatible `/v1/models` endpoint from a chat-completions URL."""
    url = api_base_url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    if url.endswith("/models"):
        return url
    if url.endswith("/v1") or "/v1/" in url:
        return f"{url}/models"
    return f"{url}/v1/models"


def check_llm_endpoint_health(
    api_base_url: str = API_BASE_URL,
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Verify the LLM inference endpoint responds HTTP 200 on `/v1/models` with Bearer auth."""
    models_url = derive_models_url(api_base_url)
    key = api_key if api_key is not None else load_api_key(api_base_url)
    headers: dict[str, str] = {}
    if key and key != "__GCLOUD_ADC__":
        headers["Authorization"] = f"Bearer {key}"
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 10.0))) as client:
            resp = client.get(models_url, headers=headers)
    except httpx.HTTPError as e:
        raise EndpointHealthError(f"Health check failed for {models_url}: {type(e).__name__}: {e}") from e
    if resp.status_code != 200:
        raise EndpointHealthError(
            f"Health check failed for {models_url}: HTTP {resp.status_code} ({resp.text[:200]})"
        )
    try:
        payload = resp.json()
    except ValueError as e:
        raise EndpointHealthError(f"Health check failed for {models_url}: non-JSON response ({e})") from e
    available: list[str] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        available = [str(item.get("id")) for item in payload["data"] if isinstance(item, dict) and item.get("id")]
    return {
        "ok": True,
        "models_url": models_url,
        "status_code": resp.status_code,
        "available_models": available,
        "model_present": (model in available) if (model and available) else None,
    }


def is_infra_dropout_result(res: dict[str, Any]) -> bool:
    """Return True if an attempt result represents an infrastructure/transport dropout."""
    term = str(res.get("termination") or "")
    turns = int(res.get("llm_turns") or 0)
    if term == "transport_error":
        return True
    if term == "api_error" and turns == 0:
        return True
    return False


def evaluate_genome_on_cases(
    genome: HarnessGenome,
    cases: list[str],
    eval_dir: Path,
    *,
    attempts_per_case: int = 2,
    model: str = "qwen4-35b-a3b",
    max_steps: int = 25,
    thinking_budget: int = 6144,
    max_tokens: int = 12288,
    temperature: float = 0.2,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    system_suffix: str = "",
    workers: int = 2,
    memory_max: str = "4G",
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
    task_registry: dict[str, Any] | None = None,
    pre_check_health: bool = False,
    max_infra_retries: int = 2,
    infra_retry_backoff_s: float = 5.0,
    abort_on_infra_dropout: bool = True,
) -> dict[str, Any]:
    if pre_check_health:
        check_llm_endpoint_health(api_base_url, model=model)
    reg = task_registry if task_registry is not None else TASKS
    eval_dir.mkdir(parents=True, exist_ok=True)
    pol = genome.to_policy(system_suffix=system_suffix)
    jobs = []
    for cname in cases:
        cdir = eval_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(1, attempts_per_case + 1):
            jobs.append((cname, f"a{i:02d}", cdir / f"a{i:02d}"))

    t0 = time.time()
    usage_by_case: dict[str, dict[str, Any]] = {c: {} for c in cases}
    total_cost = 0.0
    total_turns = 0
    total_sec = 0.0
    total_prompt_tok = 0
    total_cached_tok = 0
    total_comp_tok = 0
    dropouts: list[tuple[str, str, dict[str, Any]]] = []

    def _worker(job: tuple[str, str, Path]):
        cname, att, adir = job
        rf = adir / "result.json"
        if rf.exists():
            cached = json.loads(rf.read_text(encoding="utf-8"))
            if not is_infra_dropout_result(cached):
                return cname, att, cached, False
            print(
                f"  [{genome.gen_id}] {cname}/{att}: purging stale infra-dropout cache "
                f"(term={cached.get('termination')}, turns={cached.get('llm_turns')})",
                flush=True,
            )
            rf.unlink(missing_ok=True)
            (adir / "answer.json").unlink(missing_ok=True)

        spec = reg[cname]
        prompt = spec.prompt_path.read_text(encoding="utf-8")
        att_seed = (seed * 100 + int(att[1:])) if seed is not None else None
        max_tries = max(0, int(max_infra_retries)) + 1
        last_res: dict[str, Any] = {}
        for infra_try in range(max_tries):
            res = evaluate_attempt(
                policy=pol,
                task_prompt=prompt,
                input_data_dir=spec.input_data_dir,
                attempt_dir=adir,
                work_root=WORK_ROOT,
                model=model,
                max_steps=max_steps,
                thinking_budget=thinking_budget,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=att_seed,
                memory_max=memory_max,
                api_base_url=api_base_url,
                api_style=api_style,
            )
            last_res = res
            if not is_infra_dropout_result(res):
                return cname, att, res, False
            # Never leave an infra-dropout result cached on disk as a completed pass=False attempt
            rf.unlink(missing_ok=True)
            (adir / "answer.json").unlink(missing_ok=True)
            if infra_try < max_tries - 1:
                print(
                    f"  [{genome.gen_id}] {cname}/{att}: infra dropout "
                    f"(term={res.get('termination')}, turns={res.get('llm_turns')}); "
                    f"retrying ({infra_try + 1}/{max_tries - 1})...",
                    flush=True,
                )
                if infra_retry_backoff_s > 0:
                    time.sleep(infra_retry_backoff_s * (infra_try + 1))
        return cname, att, last_res, True

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            cname, att, res, is_dropout = fut.result()
            if is_dropout:
                dropouts.append((cname, att, res))
            usage_by_case[cname][att] = {
                "llm_turns": res["llm_turns"],
                "tool_uses": res["tool_uses"],
                "seconds": res["seconds"],
                "tokens": res["completion_tokens"],
                "est_cost_rmb": res["est_cost_rmb"],
                "termination": res["termination"],
                "has_answer": res["has_answer"],
                "infra_dropout": is_dropout,
            }
            total_cost += res["est_cost_rmb"]
            total_turns += res["llm_turns"]
            total_sec += res["seconds"]
            total_prompt_tok += res.get("prompt_tokens", 0)
            total_cached_tok += res.get("cached_tokens", 0)
            total_comp_tok += res.get("completion_tokens", 0)
            print(
                f"  [{genome.gen_id}] {cname}/{att}: term={res['termination']} "
                f"turns={res['llm_turns']} sec={res['seconds']} ¥{res['est_cost_rmb']:.4f} "
                f"ans={res['has_answer']}" + (" [INFRA_DROPOUT]" if is_dropout else ""),
                flush=True,
            )

    if dropouts and abort_on_infra_dropout:
        sample = ", ".join(
            f"{c}/{a}:{r.get('termination')}(turns={r.get('llm_turns')})" for c, a, r in dropouts[:6]
        )
        raise TransportDropoutError(
            f"Aborted {genome.gen_id} evaluation without scoring: {len(dropouts)}/{len(jobs)} "
            f"attempts hit unrecovered infrastructure dropout ({sample})",
            dropouts=dropouts,
        )

    case_summaries = {}
    total_passed = 0
    total_attempts = 0
    for cname in cases:
        cdir = eval_dir / cname
        (cdir / "usage.json").write_text(
            json.dumps(usage_by_case[cname], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        sc = score_run_dir(cdir, reg[cname].instance_dir)
        case_summaries[cname] = sc["summary"]
        total_passed += sc["summary"]["passed"]
        total_attempts += sc["summary"]["attempts"]

    summary = {
        "gen_id": genome.gen_id,
        "cases": cases,
        "total_passed": total_passed,
        "total_attempts": total_attempts,
        "pass_rate": round(total_passed / max(total_attempts, 1), 4),
        "avg_turns": round(total_turns / max(total_attempts, 1), 2),
        "avg_seconds": round(total_sec / max(total_attempts, 1), 1),
        "prompt_tokens": total_prompt_tok,
        "cached_tokens": total_cached_tok,
        "completion_tokens": total_comp_tok,
        "total_cost_rmb": round(total_cost, 4),
        "avg_cost_rmb": round(total_cost / max(total_attempts, 1), 4),
        "wall_seconds": round(time.time() - t0, 1),
        "infra_dropouts": len(dropouts),
        "per_case": case_summaries,
    }
    (eval_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def build_train_failure_digest(
    genome: HarnessGenome,
    train_cases: list[str],
    train_dir: Path,
    train_summary: dict[str, Any],
    *,
    leak_labels: bool = False,
) -> str:
    """Summarize ONLY training-split traces.
    By default (`leak_labels=False`), reports ONLY pass/fail + numeric error counts (NO trap labels).
    """
    lines = [
        f"CURRENT BEST HARNESS: {genome.gen_id}",
        f"TRAIN SUMMARY: {train_summary['total_passed']}/{train_summary['total_attempts']} "
        f"(pass_rate={train_summary['pass_rate']:.1%}, avg_turns={train_summary['avg_turns']})",
        f"CURRENT PROMPT RULES ({len(genome.prompt_rules)} chars):\n{genome.prompt_rules or '(empty)'}",
        f"CURRENT TOOLS: {list(genome.tools.keys()) or '(none)'}",
    ]
    for cname in train_cases:
        cdir = train_dir / cname
        sc = json.loads((cdir / "score.json").read_text(encoding="utf-8"))
        c_sum = sc["summary"]
        header_info = (
            f"passed={c_sum['passed']}/{c_sum['attempts']}, labels={c_sum.get('labels')}"
            if leak_labels
            else f"passed={c_sum['passed']}/{c_sum['attempts']}"
        )
        lines.append(f"\n=== TRAIN CASE: {cname} ({header_info}) ===")
        for row in sc["attempts"]:
            att = row["attempt"]
            if row["pass"]:
                status = "PASS"
            elif leak_labels:
                status = (
                    f"FAIL(label={row.get('label')}, ok={row.get('n_ok')}/{row.get('n')}, "
                    f"worst_norm_dev={row.get('worst_norm_dev')})"
                )
            else:
                status = (
                    f"FAIL(ok={row.get('n_ok')}/{row.get('n')}, "
                    f"over_tol={row.get('values_over_tol')}, null_mm={row.get('null_mismatch')}, "
                    f"worst_norm_dev={row.get('worst_norm_dev')})"
                )
            cmds = []
            errs = []
            lp = cdir / att / "log.jsonl"
            if lp.exists():
                for raw in lp.read_text(encoding="utf-8").splitlines():
                    rec = json.loads(raw)
                    if rec.get("event") == "tool_exec":
                        c_short = (rec.get("command") or "").replace("\n", " ")[:110]
                        cmds.append(f"s{rec['step']}(rc={rec['exit_code']}): {c_short}")
                        if rec.get("exit_code") != 0:
                            errs.append(f"s{rec['step']}: {(rec.get('output') or '')[-160:].replace(chr(10), ' ')}")
            rp = cdir / att / "final_reply.txt"
            rep = rp.read_text(encoding="utf-8")[-320:].replace("\n", " ") if rp.exists() else ""
            lines.append(
                f"  - {att}: {status} | turns={row.get('llm_turns')} sec={row.get('seconds')} term={row.get('termination')}\n"
                f"    first_cmds: {cmds[:4]}\n"
                f"    last_cmds: {cmds[-3:]}\n"
                f"    errors({len(errs)}): {errs[:3]}\n"
                f"    final_reply_tail: {rep}"
            )
    return "\n".join(lines)


def build_meta_prompt(
    digest: str,
    hist_txt: str,
    existing_tools_txt: str,
    *,
    mode: str = "tools",
    legacy_mode: bool = False,
) -> str:
    """Construct an unconfounded meta-prompt (neutral across tool categories & prose vs tools)."""
    if mode == "prompt":
        return f"""You are a Meta-Agent improving the system-prompt rules of a minimalist Bash/Python geospatial & scientific data-analysis agent.

Your goal is to make ONE focused improvement to `prompt_rules` (<= {MAX_PROMPT_CHARS} chars) based on the training traces below so the agent achieves higher accuracy and reliability on unseen geospatial and scientific datasets.

PREVIOUS EVOLUTION HISTORY:
{hist_txt}

CURRENT BEST HARNESS & TRAINING TRACES:
{digest}

CONSTRAINTS:
1. Only modify `prompt_rules` (<= {MAX_PROMPT_CHARS} chars). Do NOT propose code files or workspace tools.
2. Aim for generalizable workflow and verification guidance that transfers to unseen cities, datasets, and schemas.
3. Preserve capabilities that already pass.

Respond with a SINGLE valid JSON object (no markdown fences, no commentary outside JSON):
{{
  "rationale": "2-3 sentences diagnosing the failure pattern and why this update should help on unseen tasks.",
  "prompt_rules": "Full updated concise prompt rules (<= {MAX_PROMPT_CHARS} chars)."
}}
"""

    if legacy_mode:
        # Preserved strictly for the Phase-3 "原配置" ablation arm
        return f"""You are a Meta-Agent performing Harness RSI on a minimalist Bash/Python scientific & spatial data analysis agent.

Your goal is to make ONE high-leverage, strictly DOMAIN-GENERAL improvement to the agent's harness — either by creating/improving a reusable Python CLI helper tool in `/work/tools/` (for example: a generic multi-format raster/vector/table/XML metadata inspector, a generic CRS/unit/geometry/graph-connectivity checker, or a generic output JSON sanity checker) AND/OR refining the concise workflow/verification rules (`prompt_rules`).

PREVIOUS EVOLUTION HISTORY:
{hist_txt}

CURRENT BEST HARNESS & TRAINING TRACES:
{digest}
{existing_tools_txt}

STRICT DESIGN RULES:
1. ZERO TASK SPOILERS / ZERO OVERFITTING: Never mention specific cities, datasets, filenames, sensor names, EPSG codes, or task constants.
2. Prefer executable reusable tools over long prose: empirical ablations show prose alone is often ignored or defeated by shell truncation (`grep | head`).
3. Every tool `.py` file must run via `python3 /work/tools/<name>.py /work/data` (or `--help`), stay <= {MAX_TOOL_CHARS} chars, max {MAX_TOOLS} tools total.
4. `prompt_rules` must stay <= {MAX_PROMPT_CHARS} chars.

Respond with a SINGLE valid JSON object (no markdown fences):
{{
  "rationale": "2-3 sentences diagnosing the root general failure mode.",
  "prompt_rules": "Full updated concise bulleted prompt rules (<= {MAX_PROMPT_CHARS} chars).",
  "tools_patch": {{
    "only_new_or_modified_tool.py": "Full Python source code (or null to remove)."
  }}
}}
"""

    # Clean, unconfounded `evolve-tools` prompt (neutral on tool categories & prose vs tools)
    return f"""You are a Meta-Agent improving the harness of a minimalist Bash/Python geospatial & scientific data-analysis agent.

Your goal is to make ONE focused improvement based on the training traces below so the agent achieves higher accuracy and reliability on unseen geospatial and scientific datasets. You may refine `prompt_rules` (<= {MAX_PROMPT_CHARS} chars) and/or create, edit, or remove reusable Python CLI scripts in `/work/tools/` (`tools_patch`, max {MAX_TOOLS} files, each <= {MAX_TOOL_CHARS} chars).

PREVIOUS EVOLUTION HISTORY:
{hist_txt}

CURRENT BEST HARNESS & TRAINING TRACES:
{digest}
{existing_tools_txt}

CONSTRAINTS:
1. Aim for generalizable improvements that transfer to unseen cities, datasets, and schemas.
2. Any `.py` script in `tools_patch` must:
   - Have a clean CLI (`if __name__ == "__main__":`) callable from bash with arguments, and document usage cleanly via `--help` (exit code 0).
   - Implement `--selftest <data_dir>` (exercising its main code path on a sample data directory, printing a short non-empty summary, and exiting 0) OR accept a single `<data_dir>` positional argument. Automated Gate 2 runs `--help` plus `--selftest /work/data` (or `/work/data`) in a sandbox before evaluation.
   - Use only stdlib and preinstalled packages (`numpy`, `scipy`, `pandas`, `geopandas`, `shapely`, `pyproj`, `pyogrio`, `rasterio`, `xarray`, `netCDF4`, `networkx`).
   - Stay <= {MAX_TOOL_CHARS} chars; at most {MAX_TOOLS} tools total.
3. `prompt_rules` must stay <= {MAX_PROMPT_CHARS} chars.
4. Preserve capabilities that already pass.

Respond with a SINGLE valid JSON object (no markdown fences, no commentary outside JSON):
{{
  "rationale": "2-3 sentences diagnosing the failure pattern and why this update should help on unseen tasks.",
  "prompt_rules": "Full updated concise prompt rules (<= {MAX_PROMPT_CHARS} chars).",
  "tools_patch": {{
    "only_new_or_modified_tool.py": "Full Python source code of ONLY added/modified tools (unchanged tools are inherited; set value to null to remove; use {{}} if not changing tools)."
  }}
}}
"""


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract the Meta-Agent JSON object even with prose preambles, fences, or trailing tokens."""
    s = raw.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    dec = json.JSONDecoder()
    best_obj: dict[str, Any] | None = None
    idx = 0
    while True:
        pos = s.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = dec.raw_decode(s, pos)
            if isinstance(obj, dict):
                if any(k in obj for k in ("prompt_rules", "tools_patch", "tools", "rationale")):
                    return obj
                if best_obj is None or len(obj) > len(best_obj):
                    best_obj = obj
                idx = end
                continue
        except Exception:
            pass
        idx = pos + 1
    if best_obj is not None:
        return best_obj
    raise ValueError(f"No valid JSON object found in {len(s)}-char output")


def propose_mutation(
    best: HarnessGenome,
    train_cases: list[str],
    train_dir: Path,
    train_summary: dict[str, Any],
    history_notes: list[str],
    next_gen_id: str,
    *,
    model: str = "qwen4-35b-a3b",
    mode: str = "tools",
    leak_labels: bool = False,
    with_linter: bool = False,
    legacy_mode: bool = False,
    temperature: float = 0.2,
    top_p: float | None = None,
    top_k: int | None = None,
    system_suffix: str = "",
    seed: int | None = None,
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
) -> tuple[HarnessGenome, dict[str, Any]]:
    """Meta-Agent proposes ONE mutation; returns `(candidate_genome, rsi_tax_usage)`."""
    api_key = load_api_key(api_base_url)
    digest = build_train_failure_digest(best, train_cases, train_dir, train_summary, leak_labels=leak_labels)
    hist_txt = "\n".join(history_notes[-6:]) if history_notes else "(none yet)"

    existing_tools_txt = ""
    if mode == "tools":
        for tn, tc in sorted(best.tools.items()):
            existing_tools_txt += f"\n--- EXISTING TOOL: {tn} ---\n{tc[:3000]}\n"

    prompt = build_meta_prompt(
        digest,
        hist_txt,
        existing_tools_txt,
        mode=mode,
        legacy_mode=legacy_mode,
    )
    messages: list[dict[str, Any]] = []
    if system_suffix.strip():
        messages.append({"role": "system", "content": system_suffix.strip()})
    messages.append({"role": "user", "content": prompt})

    meta_usage = {
        "calls": 0,
        "retries": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "seconds": 0.0,
        "est_cost_rmb": 0.0,
    }

    meta_temp = max(float(temperature), 0.3)
    resolved_style = _resolve_api_style(api_base_url, api_style)
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
        # On vLLM, `thinking_budget` is ignored so unconstrained thinking overflows max_tokens -> len=0.
        use_thinking = resolved_style != "vllm"
        for attempt in range(5):
            resp, lm_s = call_llm_httpx(
                client,
                api_key,
                model,
                messages,
                thinking_budget=4096,
                max_tokens=24576 if use_thinking else 16384,
                temperature=meta_temp,
                top_p=top_p,
                top_k=top_k,
                api_base_url=api_base_url,
                api_style=api_style,
                tools=None,
                enable_thinking=use_thinking,
                seed=(seed + attempt if seed is not None else None),
            )
            usage = resp.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            cdt = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            meta_usage["calls"] += 1
            meta_usage["retries"] = attempt
            meta_usage["prompt_tokens"] += pt
            meta_usage["cached_tokens"] += cdt
            meta_usage["completion_tokens"] += ct
            meta_usage["reasoning_tokens"] += rt
            meta_usage["seconds"] = round(meta_usage["seconds"] + lm_s, 2)
            meta_usage["est_cost_rmb"] = round(
                estimate_cost_rmb(
                    meta_usage["prompt_tokens"],
                    meta_usage["cached_tokens"],
                    meta_usage["completion_tokens"],
                ),
                4,
            )

            raw = (resp["choices"][0]["message"].get("content") or "").strip()
            try:
                obj = _extract_json_object(raw)
                merged_tools = {} if mode == "prompt" else dict(best.tools)
                if mode == "tools":
                    patch = obj.get("tools_patch")
                    if patch is None:
                        patch = obj.get("tools") or {}
                    for k, v in patch.items():
                        if v is None:
                            merged_tools.pop(str(k), None)
                        else:
                            merged_tools[str(k)] = str(v)
                cand = HarnessGenome(
                    gen_id=next_gen_id,
                    parent_id=best.gen_id,
                    prompt_rules=str(obj.get("prompt_rules") or "").strip(),
                    tools=merged_tools,
                    rationale=str(obj.get("rationale") or "").strip(),
                )
            except Exception as e:
                fr = resp["choices"][0].get("finish_reason")
                print(
                    f"  [Meta-Agent attempt {attempt+1} JSON err]: {e} "
                    f"(len={len(raw)}, finish={fr}, think={use_thinking})",
                    flush=True,
                )
                if fr == "length" and len(raw) == 0:
                    use_thinking = False
                    continue
                messages.append({"role": "assistant", "content": raw[:2000]})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Invalid or truncated JSON ({e}). Return ONLY a single valid JSON object.",
                    }
                )
                continue

            issues = lint_genome(cand, mode=mode, with_linter=with_linter)
            if not issues and mode == "tools":
                issues = smoke_test_tools(cand.tools)
            if not issues:
                return cand, meta_usage

            print(f"  [Meta-Agent attempt {attempt+1} failed gates]: {issues}", flush=True)
            messages.append({"role": "assistant", "content": raw[:4000]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your proposed mutation failed automated gates:\n{json.dumps(issues, ensure_ascii=False)}\n"
                        "Fix ALL issues strictly and return ONLY the corrected JSON object."
                    ),
                }
            )
    raise RuntimeError(f"Meta-Agent failed to produce a gate-passing mutation for {next_gen_id}")


def compute_genome_diff(parent: HarnessGenome, child: HarnessGenome) -> str:
    diffs = []
    p_lines = parent.prompt_rules.splitlines(keepends=True)
    c_lines = child.prompt_rules.splitlines(keepends=True)
    pd = "".join(
        difflib.unified_diff(
            p_lines,
            c_lines,
            fromfile=f"{parent.gen_id}/prompt_rules.txt",
            tofile=f"{child.gen_id}/prompt_rules.txt",
        )
    )
    if pd:
        diffs.append(pd)
    all_tools = sorted(set(parent.tools) | set(child.tools))
    for tn in all_tools:
        old = (parent.tools.get(tn) or "").splitlines(keepends=True)
        new = (child.tools.get(tn) or "").splitlines(keepends=True)
        td = "".join(
            difflib.unified_diff(
                old,
                new,
                fromfile=f"{parent.gen_id}/tools/{tn}",
                tofile=f"{child.gen_id}/tools/{tn}",
            )
        )
        if td:
            diffs.append(td)
    return "\n".join(diffs)


def check_acceptance_se(
    best_sel_sum: dict[str, Any],
    cand_sel_sum: dict[str, Any],
    *,
    se_mult: float = 1.0,
    allow_efficiency_tiebreak: bool = True,
) -> tuple[bool, str, dict[str, float]]:
    """Gate 3 (Phase-3): Paired selection-split acceptance gate requiring delta >= se_mult * SE.

    Computes per-case paired pass-rate differences across the selection split.
    Uses empirical SE across cases floored by the paired binomial SE when case variance is 0.
    """
    if se_mult < 0.0:
        raise ValueError(f"se_mult must be >= 0.0, got {se_mult}")
    common_cases = sorted(set(best_sel_sum["per_case"]) & set(cand_sel_sum["per_case"]))
    m = len(common_cases)
    if m == 0:
        return False, "REJECTED (empty selection split)", {"delta": 0.0, "se": 1.0, "se_mult": float(se_mult)}

    diffs: list[float] = []
    collapses: list[str] = []
    for cname in common_cases:
        b_cs = best_sel_sum["per_case"][cname]
        c_cs = cand_sel_sum["per_case"][cname]
        b_r = b_cs["passed"] / max(b_cs["attempts"], 1)
        c_r = c_cs["passed"] / max(c_cs["attempts"], 1)
        diffs.append(c_r - b_r)
        if b_cs["passed"] >= 2 and c_cs["passed"] == 0:
            collapses.append(f"{cname}: {b_cs['passed']}->0")

    delta = sum(diffs) / m
    if m > 1:
        var = sum((d - delta) ** 2 for d in diffs) / (m - 1)
        emp_se = math.sqrt(var / m)
    else:
        emp_se = 0.5

    # Floor SE using pooled Bernoulli variance over total attempts so small-N ties cannot zero out SE
    n_att = max(cand_sel_sum["total_attempts"], 1)
    p_pool = 0.5 * (best_sel_sum["pass_rate"] + cand_sel_sum["pass_rate"])
    binom_se = math.sqrt(max(2.0 * p_pool * (1.0 - p_pool), 0.04) / n_att)
    se = max(emp_se, binom_se)

    stats = {
        "delta": round(delta, 4),
        "se": round(se, 4),
        "z": round(delta / max(se, 1e-6), 3),
        "se_mult": round(float(se_mult), 4),
    }

    if collapses and delta < se_mult * se:
        return False, f"REJECTED (collapse on {', '.join(collapses)}; delta={delta:+.3f}, SE={se:.3f})", stats

    b_cost = max(best_sel_sum["avg_cost_rmb"], 1e-4)
    c_cost = cand_sel_sum["avg_cost_rmb"]
    b_turns = max(best_sel_sum["avg_turns"], 1.0)
    c_turns = cand_sel_sum["avg_turns"]

    if c_cost > 2.2 * b_cost and delta < se_mult * se:
        return False, f"REJECTED (cost bloat ¥{b_cost:.4f}->¥{c_cost:.4f} without >= {se_mult:g} SE gain)", stats

    if delta >= se_mult * se:
        return (
            True,
            f"ACCEPTED (selection delta={delta:+.1%} >= {se_mult:g}*SE={se_mult * se:.1%}, "
            f"{best_sel_sum['pass_rate']:.1%}->{cand_sel_sum['pass_rate']:.1%})",
            stats,
        )

    # Optional efficiency tie-breaker: non-negative pass delta AND >= 15% fewer turns AND lower/equal cost
    if allow_efficiency_tiebreak and delta >= -1e-9 and c_turns <= 0.85 * b_turns and c_cost <= b_cost and not collapses:
        return (
            True,
            f"ACCEPTED (efficiency win: delta={delta:+.1%}, turns {b_turns:.1f}->{c_turns:.1f})",
            stats,
        )

    return (
        False,
        f"REJECTED (below {se_mult:g}*SE gate: delta={delta:+.1%}, SE={se:.1%}, "
        f"{best_sel_sum['pass_rate']:.1%}->{cand_sel_sum['pass_rate']:.1%})",
        stats,
    )


def load_registry_from_dir(cases_dir: Path) -> dict[str, TaskSpec]:
    """Load a manifest-backed or directory-backed benchmark suite as a TaskSpec dict."""
    reg: dict[str, TaskSpec] = {}
    manifest_p = cases_dir / "manifest.json"
    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        for m in manifest.get("instances", []):
            cid = str(m["case"])
            cdir = cases_dir / cid
            reg[cid] = TaskSpec(
                name=cid,
                family=str(m.get("family", m.get("stratum", "unknown"))),
                split=str(m.get("split", "custom")),
                instance_dir=cdir,
                prompt_path=cdir / "input" / "prompt.md",
                input_data_dir=cdir / "input" / "data",
                use_unified_scorer=True,
            )
        return reg
    for cdir in sorted(cases_dir.iterdir()):
        if cdir.is_dir() and (cdir / "input" / "prompt.md").exists():
            cid = cdir.name
            reg[cid] = TaskSpec(
                name=cid,
                family="custom",
                split="custom",
                instance_dir=cdir,
                prompt_path=cdir / "input" / "prompt.md",
                input_data_dir=cdir / "input" / "data",
                use_unified_scorer=True,
            )
    return reg


def run_evolution(
    exp_name: str,
    *,
    mode: str = "tools",
    rounds: int = 3,
    cases_dir: Path | None = None,
    train_cases: list[str] | None = None,
    selection_cases: list[str] | None = None,
    heldout_cases: list[str] | None = None,
    same_city_heldout_cases: list[str] | None = None,
    train_attempts: int = 2,
    selection_attempts: int = 2,
    heldout_attempts: int = 3,
    se_mult: float = 1.0,
    disable_efficiency_tiebreak: bool = False,
    workers: int = 2,
    model: str = "qwen4-35b-a3b",
    max_steps: int = 40,
    thinking_budget: int = 6144,
    max_tokens: int = 12288,
    temperature: float = 0.2,
    top_p: float | None = None,
    top_k: int | None = None,
    system_suffix: str = "",
    seed: int | None = None,
    gen00_from: Path | None = None,
    leak_labels: bool = False,
    with_linter: bool = False,
    legacy_mode: bool = False,
    api_base_url: str = API_BASE_URL,
    api_style: str = API_STYLE,
    health_check: bool = True,
    max_infra_retries: int = 2,
) -> None:
    reg = load_registry_from_dir(cases_dir) if cases_dir is not None else TASKS
    tr_cases = train_cases or list(TRAIN_CASES)
    sel_cases = selection_cases or list(tr_cases)
    ho_cases = heldout_cases if heldout_cases is not None else list(HELDOUT_CASES)
    sc_ho_cases = list(same_city_heldout_cases) if same_city_heldout_cases else []
    separate_selection = set(sel_cases) != set(tr_cases)

    exp_dir = EVOLVE_ROOT / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    lineage_path = exp_dir / "lineage.json"

    run_config = {
        "exp_name": exp_name,
        "mode": mode,
        "model": model,
        "rounds": rounds,
        "max_steps": max_steps,
        "thinking_budget": thinking_budget,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "system_suffix": system_suffix,
        "seed": seed,
        "gen00_from": str(gen00_from) if gen00_from is not None else None,
        "cases_dir": str(cases_dir) if cases_dir is not None else None,
        "train_cases": tr_cases,
        "selection_cases": sel_cases,
        "heldout_cases": ho_cases,
        "same_city_heldout_cases": sc_ho_cases,
        "train_attempts": train_attempts,
        "selection_attempts": selection_attempts,
        "heldout_attempts": heldout_attempts,
        "se_mult": se_mult,
        "disable_efficiency_tiebreak": disable_efficiency_tiebreak,
        "health_check": health_check,
        "max_infra_retries": max_infra_retries,
        "leak_labels": leak_labels,
        "with_linter": with_linter,
        "legacy_mode": legacy_mode,
        "api_base_url": api_base_url,
    }
    (exp_dir / "config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    gen0 = HarnessGenome(gen_id="gen_00", parent_id=None)
    gen0_dir = exp_dir / "gen_00"
    gen0.save(gen0_dir)
    if gen00_from is not None and gen00_from.exists():
        for sub in ("train", "selection", "heldout", "same_city_heldout"):
            src_sub = gen00_from / sub
            dst_sub = gen0_dir / sub
            if src_sub.exists() and not dst_sub.exists():
                shutil.copytree(src_sub, dst_sub)
                print(f"  Copied shared gen_00/{sub} from {src_sub}", flush=True)
    if health_check:
        h = check_llm_endpoint_health(api_base_url, model=model)
        print(f"  [health] {h['models_url']} HTTP {h['status_code']} (model_present={h['model_present']})", flush=True)
    print(f"\n==================== EVALUATING gen_00 (mode={mode}, max_steps={max_steps}, seed={seed}) ====================", flush=True)
    best = gen0
    best_train_dir = gen0_dir / "train"
    best_train_sum = evaluate_genome_on_cases(
        gen0, tr_cases, best_train_dir, attempts_per_case=train_attempts, workers=workers,
        model=model, max_steps=max_steps, thinking_budget=thinking_budget, max_tokens=max_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, system_suffix=system_suffix,
        api_base_url=api_base_url, api_style=api_style, task_registry=reg,
        max_infra_retries=max_infra_retries,
    )
    if separate_selection:
        best_sel_sum = evaluate_genome_on_cases(
            gen0, sel_cases, gen0_dir / "selection", attempts_per_case=selection_attempts, workers=workers,
            model=model, max_steps=max_steps, thinking_budget=thinking_budget, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, system_suffix=system_suffix,
            api_base_url=api_base_url, api_style=api_style, task_registry=reg,
            max_infra_retries=max_infra_retries,
        )
    else:
        best_sel_sum = best_train_sum

    lineage: list[dict[str, Any]] = [
        {
            "gen_id": "gen_00",
            "parent_id": None,
            "mode": mode,
            "accepted": True,
            "decision_reason": "INITIAL_BASELINE",
            "gate_stats": {},
            "rationale": gen0.rationale,
            "tools": [],
            "prompt_chars": 0,
            "diff": "",
            "meta_agent_usage": None,
            "train_summary": best_train_sum,
            "selection_summary": best_sel_sum if separate_selection else None,
            "heldout_summary": None,
            "same_city_heldout_summary": None,
        }
    ]
    history_notes = [
        f"gen_00 (baseline): train={best_train_sum['total_passed']}/{best_train_sum['total_attempts']} "
        f"sel={best_sel_sum['total_passed']}/{best_sel_sum['total_attempts']}"
    ]
    accepted_genomes: list[tuple[HarnessGenome, Path]] = [(gen0, gen0_dir)]

    for r in range(1, rounds + 1):
        gid = f"gen_{r:02d}"
        gdir = exp_dir / gid
        if health_check:
            h = check_llm_endpoint_health(api_base_url, model=model)
            print(f"  [health pre-round {r}] {h['models_url']} HTTP {h['status_code']}", flush=True)
        print(f"\n==================== ROUND {r}/{rounds}: PROPOSING {gid} ({mode}) ====================", flush=True)
        meta_usage: dict[str, Any] | None = None
        if (gdir / "genome.json").exists():
            gj = json.loads((gdir / "genome.json").read_text(encoding="utf-8"))
            tools = {}
            if (gdir / "tools").exists():
                for tf in sorted((gdir / "tools").glob("*.py")):
                    tools[tf.name] = tf.read_text(encoding="utf-8")
            cand = HarnessGenome(
                gen_id=gid,
                parent_id=gj["parent_id"],
                prompt_rules=gj["prompt_rules"],
                tools=tools,
                rationale=gj["rationale"],
            )
            mu_path = gdir / "meta_usage.json"
            if mu_path.exists():
                meta_usage = json.loads(mu_path.read_text(encoding="utf-8"))
            print(f"  Resumed saved genome {gid}: tools={list(tools.keys())}", flush=True)
        else:
            try:
                cand, meta_usage = propose_mutation(
                    best,
                    tr_cases,
                    best_train_dir,
                    best_train_sum,
                    history_notes,
                    gid,
                    model=model,
                    mode=mode,
                    leak_labels=leak_labels,
                    with_linter=with_linter,
                    legacy_mode=legacy_mode,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    system_suffix=system_suffix,
                    seed=(seed * 100 + r if seed is not None else None),
                    api_base_url=api_base_url,
                    api_style=api_style,
                )
            except (EndpointHealthError, TransportDropoutError, TransportAPIError):
                raise
            except RuntimeError as e:
                print(f"  >>> META-AGENT FAILED for {gid}: {e}", flush=True)
                lineage.append(
                    {
                        "gen_id": gid,
                        "parent_id": best.gen_id,
                        "mode": mode,
                        "accepted": False,
                        "accept_kind": "meta_failed",
                        "decision_reason": f"META_AGENT_FAILED: {e}",
                        "gate_stats": {},
                        "rationale": "",
                        "tools": sorted(best.tools.keys()),
                        "prompt_chars": len(best.prompt_rules),
                        "prompt_hit_cap": False,
                        "diff": "",
                        "meta_agent_usage": None,
                        "train_summary": None,
                        "selection_summary": None,
                        "heldout_summary": None,
                        "same_city_heldout_summary": None,
                    }
                )
                history_notes.append(f"{gid} (META_FAILED): {e}")
                lineage_path.write_text(json.dumps(lineage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                continue
            cand.save(gdir)
            (gdir / "meta_usage.json").write_text(json.dumps(meta_usage, indent=2) + "\n", encoding="utf-8")
            print(
                f"  Proposed {gid}: tools={list(cand.tools.keys())}, prompt={len(cand.prompt_rules)} chars, "
                f"meta_calls={meta_usage['calls']} (¥{meta_usage['est_cost_rmb']:.4f})",
                flush=True,
            )
            print(f"  Rationale: {cand.rationale}", flush=True)

        diff_txt = compute_genome_diff(best, cand)
        (gdir / "diff_from_parent.patch").write_text(diff_txt, encoding="utf-8")

        print(f"==================== EVALUATING {gid} (TRAIN) ====================", flush=True)
        cand_train_dir = gdir / "train"
        cand_train_sum = evaluate_genome_on_cases(
            cand, tr_cases, cand_train_dir, attempts_per_case=train_attempts, workers=workers,
            model=model, max_steps=max_steps, thinking_budget=thinking_budget, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p, top_k=top_k, seed=(seed * 10 + r if seed is not None else None),
            system_suffix=system_suffix,
            api_base_url=api_base_url, api_style=api_style, task_registry=reg,
            max_infra_retries=max_infra_retries,
        )
        if separate_selection:
            print(f"==================== EVALUATING {gid} (SELECTION) ====================", flush=True)
            cand_sel_sum = evaluate_genome_on_cases(
                cand, sel_cases, gdir / "selection", attempts_per_case=selection_attempts, workers=workers,
                model=model, max_steps=max_steps, thinking_budget=thinking_budget, max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k, seed=(seed * 10 + r if seed is not None else None),
                system_suffix=system_suffix,
                api_base_url=api_base_url, api_style=api_style, task_registry=reg,
                max_infra_retries=max_infra_retries,
            )
        else:
            cand_sel_sum = cand_train_sum

        accepted, reason, gate_stats = check_acceptance_se(
            best_sel_sum,
            cand_sel_sum,
            se_mult=se_mult,
            allow_efficiency_tiebreak=(not disable_efficiency_tiebreak),
        )
        accept_kind = (
            "efficiency" if (accepted and "efficiency win" in reason.lower()) else ("precision" if accepted else "rejected")
        )
        print(f"  >>> GATE VERDICT for {gid}: {reason}", flush=True)

        entry = {
            "gen_id": gid,
            "parent_id": cand.parent_id,
            "mode": mode,
            "accepted": accepted,
            "accept_kind": accept_kind,
            "decision_reason": reason,
            "gate_stats": gate_stats,
            "rationale": cand.rationale,
            "tools": sorted(cand.tools.keys()),
            "prompt_chars": len(cand.prompt_rules),
            "prompt_hit_cap": len(cand.prompt_rules) >= MAX_PROMPT_CHARS - 20,
            "diff": diff_txt,
            "meta_agent_usage": meta_usage,
            "train_summary": cand_train_sum,
            "selection_summary": cand_sel_sum if separate_selection else None,
            "heldout_summary": None,
            "same_city_heldout_summary": None,
        }
        lineage.append(entry)
        history_notes.append(
            f"{gid} ({'ACCEPTED' if accepted else 'REJECTED'}): {cand.rationale[:120]} | "
            f"train={cand_train_sum['total_passed']}/{cand_train_sum['total_attempts']} "
            f"sel={cand_sel_sum['total_passed']}/{cand_sel_sum['total_attempts']} | {reason}"
        )
        if accepted:
            best = cand
            best_train_dir = cand_train_dir
            best_train_sum = cand_train_sum
            best_sel_sum = cand_sel_sum
            accepted_genomes.append((cand, gdir))

        lineage_path.write_text(json.dumps(lineage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if ho_cases or sc_ho_cases:
        if health_check:
            h = check_llm_endpoint_health(api_base_url, model=model)
            print(f"  [health pre-heldout] {h['models_url']} HTTP {h['status_code']}", flush=True)
        print("\n==================== POST-HOC BLIND HELD-OUT EVALUATION ====================", flush=True)
        entry_by_id = {e["gen_id"]: e for e in lineage}
        # Evaluate Gen 0 and the FINAL selected snapshot (frozen held-out evaluated ONCE per final snapshot)
        to_eval = [accepted_genomes[0]]
        if len(accepted_genomes) > 1:
            to_eval.append(accepted_genomes[-1])
        for genome, gdir in to_eval:
            if ho_cases:
                print(f"--- Evaluating {genome.gen_id} on HELD-OUT {ho_cases} ---", flush=True)
                ho_sum = evaluate_genome_on_cases(
                    genome, ho_cases, gdir / "heldout", attempts_per_case=heldout_attempts, workers=workers,
                    model=model, max_steps=max_steps, thinking_budget=thinking_budget, max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, system_suffix=system_suffix,
                    api_base_url=api_base_url, api_style=api_style, task_registry=reg,
                    max_infra_retries=max_infra_retries,
                )
                entry_by_id[genome.gen_id]["heldout_summary"] = ho_sum
            if sc_ho_cases:
                print(f"--- Evaluating {genome.gen_id} on SAME-CITY HELD-OUT {sc_ho_cases} ---", flush=True)
                sc_ho_sum = evaluate_genome_on_cases(
                    genome, sc_ho_cases, gdir / "same_city_heldout", attempts_per_case=heldout_attempts, workers=workers,
                    model=model, max_steps=max_steps, thinking_budget=thinking_budget, max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, system_suffix=system_suffix,
                    api_base_url=api_base_url, api_style=api_style, task_registry=reg,
                    max_infra_retries=max_infra_retries,
                )
                entry_by_id[genome.gen_id]["same_city_heldout_summary"] = sc_ho_sum
            lineage_path.write_text(json.dumps(lineage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compute total RSI Tax summary (target + meta-agent + rejected candidates)
    total_target_rmb = sum(
        (e["train_summary"]["total_cost_rmb"] if e["train_summary"] else 0.0)
        + (e["selection_summary"]["total_cost_rmb"] if e["selection_summary"] else 0.0)
        + (e["heldout_summary"]["total_cost_rmb"] if e["heldout_summary"] else 0.0)
        + (e["same_city_heldout_summary"]["total_cost_rmb"] if e.get("same_city_heldout_summary") else 0.0)
        for e in lineage
    )
    total_meta_rmb = sum((e["meta_agent_usage"] or {}).get("est_cost_rmb", 0.0) for e in lineage)
    (exp_dir / "rsi_tax.json").write_text(
        json.dumps(
            {
                "total_target_cost_rmb": round(total_target_rmb, 4),
                "total_meta_cost_rmb": round(total_meta_rmb, 4),
                "total_all_in_cost_rmb": round(total_target_rmb + total_meta_rmb, 4),
                "final_best": best.gen_id,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n=== EVOLUTION COMPLETE (final_best={best.gen_id}, all-in=¥{total_target_rmb + total_meta_rmb:.4f}) ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="run_v2")
    ap.add_argument("--mode", choices=["tools", "prompt"], default="tools")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cases-dir", default=None, help="Optional benchmark directory containing manifest.json or case subdirs")
    ap.add_argument("--train-cases", default=None, help="Comma-separated train case IDs")
    ap.add_argument("--selection-cases", default=None, help="Comma-separated selection case IDs")
    ap.add_argument("--heldout-cases", default=None, help="Comma-separated held-out case IDs")
    ap.add_argument(
        "--same-city-heldout-cases",
        default=None,
        help="Optional comma-separated same-city blind held-out case IDs (separates city shift from selection noise)",
    )
    ap.add_argument("--train-attempts", type=int, default=2)
    ap.add_argument("--selection-attempts", type=int, default=2)
    ap.add_argument("--heldout-attempts", type=int, default=3)
    ap.add_argument("--se-mult", type=float, default=1.0, help="Selection acceptance gate multiplier (e.g., 1.0, 1.645, 1.96)")
    ap.add_argument(
        "--disable-efficiency-tiebreak",
        action="store_true",
        help="Disable the >=15% turn-reduction efficiency tie-breaker in Gate 3 acceptance",
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--thinking-budget", type=int, default=6144)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--system-suffix", default="", help="Optional suffix appended to BASE_SYSTEM_PROMPT (e.g. 'Reasoning strength: high')")
    ap.add_argument("--seed", type=int, default=None, help="Evolution seed (recorded in config & passed to vLLM Meta-Agent)")
    ap.add_argument("--gen00-from", default=None, help="Optional existing gen_00 directory to copy for paired arms")
    ap.add_argument("--api-base-url", default=API_BASE_URL)
    ap.add_argument("--api-style", default=API_STYLE)
    ap.add_argument("--no-health-check", action="store_true", help="Skip pre-round /v1/models health checks")
    ap.add_argument("--max-infra-retries", type=int, default=2, help="Per-attempt retries on transport_error / zero-turn api_error")
    ap.add_argument("--leak-labels", action="store_true", help="Include trap labels in failure digest (L-code/L-prompt)")
    ap.add_argument("--with-linter", action="store_true", help="Enable static FORBIDDEN_TERMS blacklist (G-lint)")
    ap.add_argument("--legacy-mode", action="store_true", help="Restore v1 meta-prompt with tool hints & prose bias")
    args = ap.parse_args()
    run_evolution(
        args.exp,
        mode=args.mode,
        rounds=args.rounds,
        cases_dir=Path(args.cases_dir) if args.cases_dir else None,
        train_cases=args.train_cases.split(",") if args.train_cases else None,
        selection_cases=args.selection_cases.split(",") if args.selection_cases else None,
        heldout_cases=args.heldout_cases.split(",") if args.heldout_cases else None,
        same_city_heldout_cases=(
            [c.strip() for c in args.same_city_heldout_cases.split(",") if c.strip()]
            if args.same_city_heldout_cases
            else None
        ),
        train_attempts=args.train_attempts,
        selection_attempts=args.selection_attempts,
        heldout_attempts=args.heldout_attempts,
        se_mult=args.se_mult,
        disable_efficiency_tiebreak=args.disable_efficiency_tiebreak,
        workers=args.workers,
        model=args.model,
        max_steps=args.max_steps,
        thinking_budget=args.thinking_budget,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        system_suffix=args.system_suffix,
        seed=args.seed,
        gen00_from=Path(args.gen00_from) if args.gen00_from else None,
        leak_labels=args.leak_labels,
        with_linter=args.with_linter,
        legacy_mode=args.legacy_mode,
        api_base_url=args.api_base_url,
        api_style=args.api_style,
        health_check=(not args.no_health_check),
        max_infra_retries=args.max_infra_retries,
    )
