"""MUTABLE Agent Policy layer for geo-rsi-infra.

Only this layer (and pluggable policy configs / reusable read-only tools) is
eligible for modification during RSI experiments. The evaluation kernel
(`eval_kernel.py`) remains strictly immutable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def truncate_head_tail(text: str, head: int = 3500, tail: int = 3500) -> str:
    if len(text) <= head + tail + 100:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n... [truncated {omitted} chars] ...\n\n{text[-tail:]}"


BASE_SYSTEM_PROMPT = """You are an autonomous data and geospatial computation agent working in an isolated workspace (/work).

Rules:
- You have one tool: `bash`. Read-only input data is in `/work/data`.
- Use Python (`python3`) to inspect data, run computations, verify results, and write `answer.json` in `/work`.
- Write non-trivial logic into `.py` files before executing so scripts are clean and easy to debug.
- Only finish (reply without calling `bash`) after `answer.json` has been written and verified on disk.
"""

# ---------------------------------------------------------------------------
# Generic, zero-leakage geospatial workspace inspection utility (for E2)
# Contains ZERO task-specific answers, filenames, city names, or formulas.
# Works on any GeoTIFF / GeoJSON / GPKG / CSV / TXT / XML dataset.
# ---------------------------------------------------------------------------
INSPECT_GEO_PY = r'''"""Generic workspace inspector for tabular, vector, raster, and XML metadata files."""
import json, os, sys
from pathlib import Path
import xml.etree.ElementTree as ET

def inspect_dir(root: str = "data"):
    p = Path(root)
    files = sorted(f for f in p.rglob("*") if f.is_file())
    print(f"=== WORKSPACE FILES ({len(files)}) ===")
    for f in files:
        sz = f.stat().st_size
        print(f"  {f.relative_to(p)}  ({sz/1024:.1f} KB)")

    # 1. Rasters
    tifs = [f for f in files if f.suffix.lower() in (".tif", ".tiff", ".jp2")]
    if tifs:
        import rasterio, numpy as np
        print("\n=== RASTERS ===")
        for f in tifs:
            with rasterio.open(f) as ds:
                arr = ds.read(1)
                nz = arr[arr != 0] if arr.size else arr
                p5, p50, p95 = (np.percentile(nz, [5, 50, 95]).tolist() if nz.size else [None]*3)
                print(f"  {f.relative_to(p)}: shape={ds.shape} count={ds.count} dtype={ds.dtypes[0]} "
                      f"crs={ds.crs} res={ds.res} nodata={ds.nodata} bounds={tuple(round(x,2) for x in ds.bounds)}")
                print(f"    min={arr.min()} max={arr.max()} nonzero_p5/50/95={[round(x,1) if x is not None else None for x in (p5,p50,p95)]}")

    # 2. Vectors
    vecs = [f for f in files if f.suffix.lower() in (".geojson", ".gpkg", ".shp", ".fgb")]
    if vecs:
        import geopandas as gpd, pyogrio
        print("\n=== VECTORS ===")
        for f in vecs:
            layers = pyogrio.list_layers(f)
            for lname, gtype in layers:
                info = pyogrio.read_info(f, layer=lname)
                gdf = gpd.read_file(f, layer=lname, rows=5)
                print(f"  {f.relative_to(p)} [layer={lname}]: features={info.get('features')} "
                      f"geom={gtype} crs={info.get('crs')} cols={list(gdf.columns)}")
                print(f"    sample[0]: { {k: str(v)[:60] for k,v in gdf.iloc[0].drop('geometry', errors='ignore').items()} }")

    # 3. Delimited tables
    tabs = [f for f in files if f.suffix.lower() in (".csv", ".txt", ".tsv")]
    if tabs:
        import pandas as pd
        print("\n=== TABLES ===")
        for f in tabs:
            try:
                df = pd.read_csv(f, nrows=3)
                with open(f, "rb") as fh:
                    nlines = sum(1 for _ in fh) - 1
                print(f"  {f.relative_to(p)}: rows≈{nlines} cols={list(df.columns)}")
                if len(df):
                    print(f"    row0: { {k: str(v)[:50] for k,v in df.iloc[0].items()} }")
            except Exception as e:
                print(f"  {f.relative_to(p)}: (non-csv or parse err: {e})")

    # 4. XML metadata highlights (scaling/offset/classification/crs/date tags)
    xmls = [f for f in files if f.suffix.lower() == ".xml"]
    if xmls:
        print("\n=== XML METADATA HIGHLIGHTS ===")
        kws = ("offset", "quantif", "scale", "nodata", "crs", "epsg", "class", "processing_baseline", "baseline")
        for f in xmls:
            print(f"  {f.relative_to(p)}:")
            shown = 0
            try:
                for _, elem in ET.iterparse(f, events=("end",)):
                    tag = elem.tag.split("}")[-1]
                    if any(k in tag.lower() for k in kws):
                        txt = (elem.text or "").strip()
                        if txt and len(txt) < 120:
                            attrs = f" {elem.attrib}" if elem.attrib else ""
                            print(f"    <{tag}{attrs}> = {txt}")
                            shown += 1
                            if shown >= 40:
                                print("    ... (truncated)")
                                break
                    elem.clear()
            except Exception as e:
                print(f"    XML parse error: {e}")

if __name__ == "__main__":
    inspect_dir(sys.argv[1] if len(sys.argv) > 1 else "data")
'''


@dataclass
class AgentPolicy:
    name: str
    system_prompt: str = BASE_SYSTEM_PROMPT
    obs_head: int = 3500
    obs_tail: int = 3500
    workspace_tools: dict[str, str] = field(default_factory=dict)

    def init_messages(self, task_prompt: str) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task_prompt},
        ]

    def format_observation(
        self,
        raw_output: str,
        *,
        step: int,
        max_steps: int,
        exit_code: int,
        cmd_seconds: float,
        total_seconds: float,
        context_tokens: int = 0,
        cost_rmb: float = 0.0,
        full_output_path: str | None = None,
    ) -> str:
        out = truncate_head_tail(raw_output, head=self.obs_head, tail=self.obs_tail)
        if full_output_path and len(raw_output) > self.obs_head + self.obs_tail + 100:
            out += f"\n[Full output saved to {full_output_path}]"
        meter = (
            f"\n[Step {step}/{max_steps} | remaining={max_steps - step} "
            f"| ctx={context_tokens} tok | cost=¥{cost_rmb:.4f} "
            f"| exit={exit_code} | cmd={cmd_seconds:.1f}s | total={total_seconds:.0f}s]"
        )
        return (out + meter).strip()

    def length_recovery_nudge(self, step: int, max_steps: int) -> str:
        return (
            "Your previous turn hit the token limit before calling `bash`. "
            "Keep reasoning concise and execute the next concrete step via `bash` now. "
            f"[Step {step}/{max_steps} | remaining={max_steps - step}]"
        )

    def missing_answer_nudge(self, step: int, max_steps: int) -> str:
        return (
            "`answer.json` does not exist in `/work` yet. "
            "Use `bash` to compute, write, and verify `answer.json`. "
            f"[Step {step}/{max_steps} | remaining={max_steps - step}]"
        )


def make_policy(mode: str, custom_prompt_suffix: str = "") -> AgentPolicy:
    if mode == "baseline":
        return AgentPolicy(name="baseline", system_prompt=BASE_SYSTEM_PROMPT)

    if mode == "toolkit":
        prompt = (
            BASE_SYSTEM_PROMPT
            + """
Workspace Tooling & Workflow Discipline:
- A reusable read-only inspection script is available at `/work/tools/inspect_geo.py`.
- Step 1: Run `python3 /work/tools/inspect_geo.py data` FIRST to inspect all raster/vector/table/XML metadata in one call instead of spending multiple turns running `ls`/`head`/`grep`.
- Follow authoritative metadata and file specifications literally (including scaling factors, offsets, calendar/exception tables, and vertex-level geometry topology); do NOT override or invent extra filters beyond what the specification states.
- When building multi-stage pipelines, batch logic into clean numbered scripts (`step1_*.py`, `step2_*.py`), validate each stage's intermediate invariants (counts, ranges, non-emptiness, plausibility on known high/low examples), and budget steps so `answer.json` is written and verified well before the step limit.
"""
        )
        return AgentPolicy(
            name="toolkit",
            system_prompt=prompt,
            workspace_tools={"inspect_geo.py": INSPECT_GEO_PY},
        )

    if mode == "meta_rsi":
        assert custom_prompt_suffix.strip(), "meta_rsi requires custom_prompt_suffix"
        return AgentPolicy(
            name="meta_rsi",
            system_prompt=BASE_SYSTEM_PROMPT + "\n" + custom_prompt_suffix.strip() + "\n",
        )

    raise ValueError(f"Unknown policy mode: {mode}")
