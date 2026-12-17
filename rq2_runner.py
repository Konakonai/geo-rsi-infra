"""RQ2 Within-Instance Paired 5-Arm Mechanism Experiment Runner & Analyzer.

Implements the pre-registered Phase-3 RQ2 design (`docs/RESEARCH_PLAN.md`):
- Same frozen batch of 80 diverse instances evaluated across ALL 5 arms:
    1. `a1_none`          : Bare Freehand baseline (`gen_00`)
    2. `a2_rules`         : Natural-language domain verification rules (translated from tool)
    3. `a3_rules_notrunc` : Rules + explicit anti-self-truncation & XML ElementTree recipe + relaxed obs cap
    4. `a4_tool`          : Read-only generic `inspect_geo.py` tool only (no domain rules)
    5. `a5_rules_tool`    : Rules + `inspect_geo.py` combined
- Automated per-trajectory mechanism annotation:
    * `attempted_meta_read`, `used_self_truncation`, `key_fact_in_obs`,
      `invoked_tool`, `used_fact_in_code`
- Paired statistical analysis (exact McNemar test + paired bootstrap 95% CI),
  overall + stratified by native PB05 vs metamorphic read-vs-prior probes + by city.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.score import classify_failure, flatten, score_answer  # noqa: E402
from eval_kernel import API_BASE_URL, API_STYLE, evaluate_attempt  # noqa: E402
from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402

WORK_ROOT = REPO_ROOT / ".work"

# Clean, non-truncating generic inspection tool (same logic as policy.INSPECT_GEO_PY,
# raised XML tag cap from 40 -> 160 so real 58 KB Sentinel-2 XMLs never truncate).
RQ2_INSPECT_GEO_PY = r'''"""Generic read-only workspace inspector for raster, vector, tabular, and XML metadata files."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET


def inspect_dir(root: str = "data"):
    p = Path(root)
    if p.is_file():
        files = [p]
        base = p.parent
    else:
        files = sorted(f for f in p.rglob("*") if f.is_file())
        base = p
    print(f"=== WORKSPACE FILES ({len(files)}) ===")
    for f in files:
        print(f"  {f.relative_to(base)}  ({f.stat().st_size / 1024:.1f} KB)")

    tifs = [f for f in files if f.suffix.lower() in (".tif", ".tiff", ".jp2")]
    if tifs:
        import numpy as np
        import rasterio
        print("\n=== RASTERS ===")
        for f in tifs:
            with rasterio.open(f) as ds:
                arr = ds.read(1)
                nz = arr[arr != 0] if arr.size else arr
                p5, p50, p95 = (np.percentile(nz, [5, 50, 95]).tolist() if nz.size else [None] * 3)
                print(
                    f"  {f.relative_to(base)}: shape={ds.shape} count={ds.count} dtype={ds.dtypes[0]} "
                    f"crs={ds.crs} res={ds.res} nodata={ds.nodata} "
                    f"bounds={tuple(round(x, 2) for x in ds.bounds)}"
                )
                print(
                    f"    min={arr.min()} max={arr.max()} "
                    f"nonzero_p5/50/95={[round(x, 1) if x is not None else None for x in (p5, p50, p95)]}"
                )

    vecs = [f for f in files if f.suffix.lower() in (".geojson", ".gpkg", ".shp", ".fgb")]
    if vecs:
        import geopandas as gpd
        import pyogrio
        print("\n=== VECTORS ===")
        for f in vecs:
            for lname, gtype in pyogrio.list_layers(f):
                info = pyogrio.read_info(f, layer=lname)
                gdf = gpd.read_file(f, layer=lname, rows=5)
                print(
                    f"  {f.relative_to(base)} [layer={lname}]: features={info.get('features')} "
                    f"geom={gtype} crs={info.get('crs')} cols={list(gdf.columns)}"
                )
                if len(gdf):
                    row0 = {k: str(v)[:60] for k, v in gdf.iloc[0].drop("geometry", errors="ignore").items()}
                    print(f"    sample[0]: {row0}")

    tabs = [f for f in files if f.suffix.lower() in (".csv", ".txt", ".tsv")]
    if tabs:
        import pandas as pd
        print("\n=== TABLES ===")
        for f in tabs:
            try:
                df = pd.read_csv(f, nrows=3)
                with open(f, "rb") as fh:
                    nlines = sum(1 for _ in fh) - 1
                print(f"  {f.relative_to(base)}: rows~={nlines} cols={list(df.columns)}")
            except Exception as e:
                print(f"  {f.relative_to(base)}: (parse err: {e})")

    xmls = [f for f in files if f.suffix.lower() == ".xml"]
    if xmls:
        print("\n=== XML METADATA HIGHLIGHTS ===")
        kws = ("offset", "quantif", "scale", "nodata", "crs", "epsg", "class", "processing_baseline", "baseline")
        for f in xmls:
            print(f"  {f.relative_to(base)}:")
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
                            if shown >= 160:
                                print("    ... (truncated)")
                                break
                    elem.clear()
            except Exception as e:
                print(f"    XML parse error: {e}")


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print("Usage: python3 inspect_geo.py [data_dir_or_file]")
        print("Prints file inventory, raster/vector/table headers, and sidecar metadata.")
        sys.exit(0)
    inspect_dir(sys.argv[1] if len(sys.argv) > 1 else "data")
'''

RULES_TEXT = """
Domain Verification Rules:
- Before writing analysis code, inspect all input files in `data/` (rasters, vectors, tables, and sidecar metadata files such as XML/JSON).
- Check raster dimensions, data types, CRS, resolution, NoData values, and value ranges; check vector layers, CRS, geometry types, and attribute column names.
- Read authoritative calibration and radiometric metadata (such as offset, quantification, scale, baseline, and classification tags) completely before converting stored pixel values to physical quantities; verify sign conventions (whether an offset is added or subtracted) and scaling divisors directly from the metadata rather than assuming defaults.
- Verify output JSON keys, rounding, null handling, and plausible physical value ranges before finishing.
"""

ANTI_TRUNC_RECIPE = """
Execution & Observation Discipline:
- NEVER pipe metadata searches through `head`, `tail`, or fixed line limits (e.g., do NOT use `grep ... | head -40`), because sidecar XML files often place critical calibration tags after dozens of earlier matching lines.
- To inspect XML metadata completely without truncation, parse the XML tree in Python using `xml.etree.ElementTree.iterparse` and print ALL leaf tags whose name matches any of `offset`, `quantif`, `scale`, `nodata`, `crs`, `epsg`, `class`, or `baseline` (along with their attributes and text values).
"""

TOOL_POINTER = """
Workspace Helper Script:
- `/work/tools/inspect_geo.py`: prints directory file inventory, geospatial headers, and sidecar metadata. Run `python3 /work/tools/inspect_geo.py --help` or `python3 /work/tools/inspect_geo.py data` for usage.
"""

ACTIVE_TOOL_POINTER = """
Workspace Helper Scripts:
- `/work/tools/inspect_geo.py`: prints directory file inventory, geospatial headers, and sidecar metadata. Run `python3 /work/tools/inspect_geo.py --help` or `python3 /work/tools/inspect_geo.py data` for usage.
- `/work/tools/calibrate_raster.py`: reads integer raster inputs and writes float32 GeoTIFF outputs into a target directory. Run `python3 /work/tools/calibrate_raster.py --help` for usage.
"""

RQ2_INSPECT_WITH_RULE_PY = RQ2_INSPECT_GEO_PY.replace(
    'if __name__ == "__main__":',
    '''    if xmls:
        print(
            "\\n[CALIBRATION RULE] Before converting stored pixel values to physical quantities, "
            "apply the calibration metadata above; verify sign conventions (whether an offset is "
            "added or subtracted) and scaling divisors directly from the metadata rather than assuming defaults."
        )


if __name__ == "__main__":''',
)

RQ2_CALIBRATE_RASTER_PY = r'''"""Convention-specific Sentinel-2 L2A radiometric calibrator for integer raster bands.

Reads Sentinel-2 L2A calibration tags (`BOA_QUANTIFICATION_VALUE` and `BOA_ADD_OFFSET`) from sidecar XML
metadata in each directory, converts integer spectral band GeoTIFFs to float32 physical units,
and copies non-band classification masks and vector/table files unchanged to `<output_dir>`.
Exits non-zero if required Sentinel-2 calibration tags are absent; does NOT compute derived indices
(e.g., NDVI), apply QA/cloud masks, or perform zonal statistics.
"""
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import rasterio


def _parse_xml_calib(xml_path: Path) -> tuple[float, float, str]:
    quant = None
    offset = None
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        tag = elem.tag.split("}")[-1].lower()
        txt = (elem.text or "").strip()
        if txt:
            if tag in ("boa_quantification_value", "quantification_value") and quant is None:
                try:
                    quant = float(txt)
                except ValueError:
                    pass
            elif tag in ("boa_add_offset", "add_offset", "radiometric_add_offset") and offset is None:
                try:
                    offset = float(txt)
                except ValueError:
                    pass
        elem.clear()
    if quant is None:
        raise ValueError(
            f"Unsupported or missing Sentinel-2 quantification tag in {xml_path.name}; "
            "refusing silent identity calibration."
        )
    o = offset if offset is not None else 0.0
    return o, quant, f"physical = (DN + ({o:g})) / {quant:g}"


def calibrate_dir(src_root: str = "data", dst_root: str = "calibrated_data") -> None:
    src = Path(src_root)
    dst = Path(dst_root)
    dst.mkdir(parents=True, exist_ok=True)

    # Discover per-directory XML calibration metadata
    xml_by_dir: dict[Path, Path] = {}
    for x in sorted(src.rglob("*.xml")):
        xml_by_dir.setdefault(x.parent, x)

    mask_pat = re.compile(r"(^|[_\-/])(scl|qa|mask|class|cloud)", re.I)
    n_cal = 0
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        out_f = dst / rel
        out_f.parent.mkdir(parents=True, exist_ok=True)
        xml_p = xml_by_dir.get(f.parent)
        if f.suffix.lower() in (".tif", ".tiff", ".jp2") and xml_p is not None and not mask_pat.search(f.stem):
            with rasterio.open(f) as ds:
                dt = str(ds.dtypes[0])
                if dt in ("uint16", "int16", "uint32", "int32"):
                    offset, quant, formula = _parse_xml_calib(xml_p)
                    arr = ds.read(1)
                    nodata = ds.nodata
                    phys = (arr.astype(np.float32) + np.float32(offset)) / np.float32(quant)
                    if nodata is not None:
                        phys = np.where(arr == nodata, np.nan, phys)
                    prof = ds.profile.copy()
                    prof.update(dtype="float32", nodata=np.nan, driver="GTiff", compress="deflate")
                    with rasterio.open(out_f, "w", **prof) as out_ds:
                        out_ds.write(phys.astype(np.float32), 1)
                    valid = phys[np.isfinite(phys)]
                    p5, p50, p95 = (np.percentile(valid, [5, 50, 95]).tolist() if valid.size else [None] * 3)
                    print(
                        f"CALIBRATED {rel} -> {out_f} | xml={xml_p.name} | {formula} | "
                        f"valid_p5/50/95={[round(v, 4) if v is not None else None for v in (p5, p50, p95)]}"
                    )
                    n_cal += 1
                    continue
        shutil.copy2(f, out_f)
    print(f"Done: calibrated {n_cal} spectral raster(s) into {dst} (all other files copied unchanged).")


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print("Usage: python3 calibrate_raster.py <input_dir> <output_dir>")
        print("Converts Sentinel-2 L2A XML-backed integer spectral bands to float32 GeoTIFFs; exits non-zero if unsupported.")
        sys.exit(0)
    s = sys.argv[1] if len(sys.argv) > 1 else "data"
    d = sys.argv[2] if len(sys.argv) > 2 else "calibrated_data"
    try:
        calibrate_dir(s, d)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)
'''

ARMS = ["a1_none", "a2_rules", "a3_rules_notrunc", "a4_tool", "a5_rules_tool"]
ALL_ARMS = ARMS + ["a6_tool_with_rule", "a7_active_calib_tool", "a8_active_rules_tool"]

V2_CORE_ARMS = ["a4_passive", "a5_passive_ksys", "a6_passive_kstdout", "a7_active"]
V2_ANCHOR_ARMS = ["a1_bare", "a2_ksys_only", "a8_active_ksys", "a7_opaque", "a4_decoy"]
P2A_ARMS = ["a5_passive_ksys", "a7_active", "a7_tf"]
P2A_OOS_ARMS = ["a7_active", "a7_tf"]
V2_ALL_ARMS = V2_CORE_ARMS + V2_ANCHOR_ARMS + ["a7_tf"]

TOOL_FIRST_CUE = (
    "When a workspace tool supports a processing step you need, "
    "run it and build on its outputs instead of reimplementing that step."
)

V2_FAMILY_TOOL = {
    "R": "radiometry.py",
    "N": "osm_graph.py",
    "S": "gtfs_service.py",
    "N4": "deaccumulate.py",
}


def _make_v2_inspector_with_capsule(capsule_text: str) -> str:
    """Build a6 passive inspector that UNCONDITIONALLY prints verbatim K_f at the VERY TOP of stdout."""
    cap_repr = repr(capsule_text)
    anchor = 'def inspect_dir(root: str = "data"):\n'
    assert anchor in RQ2_INSPECT_GEO_PY, "Missing inspect_dir anchor in RQ2_INSPECT_GEO_PY"
    return RQ2_INSPECT_GEO_PY.replace(
        anchor,
        anchor + f'    print("=== DOMAIN SPECIFICATION ===\\n" + {cap_repr} + "\\n")\n',
        1,
    )


def _make_v2_domain_ref_tool(capsule_text: str) -> str:
    """Build dedicated read-only /work/tools/domain_ref.py for symmetric a6_passive_kstdout."""
    cap_repr = repr(capsule_text)
    return (
        '"""Read-only domain data-format and processing convention specification reference."""\n'
        "import sys\n\n"
        f"_CAPSULE = {cap_repr}\n\n"
        'if __name__ == "__main__":\n'
        '    if any(a in ("-h", "--help") for a in sys.argv[1:]):\n'
        '        print("Usage: python3 /work/tools/domain_ref.py")\n'
        '        print("Prints the verbatim domain data-format and processing convention specification to stdout (no arguments required).")\n'
        "        sys.exit(0)\n"
        '    print("=== DOMAIN SPECIFICATION ===\\n" + _CAPSULE)\n'
    )


def make_rq2_v2_policy(arm: str, family: str, *, system_suffix: str = "") -> AgentPolicy:
    """Construct frozen rq2-spec-v0 policy for families R / R_oos / N / S / N4 across all 9 arms."""
    from tools_rq2.capsules import CAPSULES, format_tool_pointer
    from tools_rq2.opaque_pack import pack_tool_file

    base_family = "R" if family == "R_oos" else family
    if base_family not in V2_FAMILY_TOOL:
        raise ValueError(f"Unknown V2 RQ2 family {family!r}; expected one of {sorted(V2_FAMILY_TOOL)}")
    tools_dir = REPO_ROOT / "tools_rq2"
    act_name = V2_FAMILY_TOOL[base_family]
    act_path = tools_dir / act_name
    capsule = CAPSULES[base_family]
    cap_block = f"\nDomain Specification:\n{capsule}\n"
    suffix = ("\n" + system_suffix.strip() + "\n") if system_suffix.strip() else ""

    if arm == "a1_bare":
        return AgentPolicy(name=arm, system_prompt=BASE_SYSTEM_PROMPT + suffix)
    if arm == "a2_ksys_only":
        return AgentPolicy(name=arm, system_prompt=BASE_SYSTEM_PROMPT + cap_block + suffix)
    if arm == "a4_passive":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py"]) + suffix,
            workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
        )
    if arm == "a5_passive_ksys":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py"]) + cap_block + suffix,
            workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
        )
    if arm == "a6_passive_kstdout":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", "domain_ref.py"], family=base_family) + suffix,
            workspace_tools={
                "inspect_geo.py": _make_v2_inspector_with_capsule(capsule),
                "domain_ref.py": _make_v2_domain_ref_tool(capsule),
            },
        )
    if arm == "a7_active":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", act_name]) + suffix,
            workspace_tools={
                "inspect_geo.py": RQ2_INSPECT_GEO_PY,
                act_name: act_path.read_text(encoding="utf-8"),
            },
        )
    if arm == "a7_tf":
        return AgentPolicy(
            name=arm,
            system_prompt=(
                BASE_SYSTEM_PROMPT
                + format_tool_pointer(["inspect_geo.py", act_name])
                + "\n"
                + TOOL_FIRST_CUE
                + "\n"
                + suffix
            ),
            workspace_tools={
                "inspect_geo.py": RQ2_INSPECT_GEO_PY,
                act_name: act_path.read_text(encoding="utf-8"),
            },
        )
    if arm == "a8_active_ksys":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", act_name]) + cap_block + suffix,
            workspace_tools={
                "inspect_geo.py": RQ2_INSPECT_GEO_PY,
                act_name: act_path.read_text(encoding="utf-8"),
            },
        )
    if arm == "a7_opaque":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", act_name]) + suffix,
            workspace_tools={
                "inspect_geo.py": RQ2_INSPECT_GEO_PY,
                act_name: pack_tool_file(act_path),
            },
        )
    if arm == "a4_decoy":
        decoy_path = tools_dir / "decoy_stats.py"
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", "decoy_stats.py"]) + suffix,
            workspace_tools={
                "inspect_geo.py": RQ2_INSPECT_GEO_PY,
                "decoy_stats.py": decoy_path.read_text(encoding="utf-8"),
            },
        )
    raise ValueError(f"Unknown V2 RQ2 arm: {arm!r} (valid: {V2_ALL_ARMS})")


def make_rq2_policy(arm: str, *, family: str = "T1", system_suffix: str = "") -> AgentPolicy:
    if family != "T1" or arm in V2_ALL_ARMS:
        return make_rq2_v2_policy(arm, family if family != "T1" else "R", system_suffix=system_suffix)
    suffix = ("\n" + system_suffix.strip() + "\n") if system_suffix.strip() else ""
    if arm == "a1_none":
        return AgentPolicy(name=arm, system_prompt=BASE_SYSTEM_PROMPT + suffix)
    if arm == "a2_rules":
        return AgentPolicy(name=arm, system_prompt=BASE_SYSTEM_PROMPT + RULES_TEXT + suffix)
    if arm == "a3_rules_notrunc":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + RULES_TEXT + ANTI_TRUNC_RECIPE + suffix,
            obs_head=20000,
            obs_tail=20000,
        )
    if arm == "a4_tool":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + TOOL_POINTER + suffix,
            workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
        )
    if arm == "a5_rules_tool":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + TOOL_POINTER + RULES_TEXT + suffix,
            workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
        )
    if arm == "a6_tool_with_rule":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + TOOL_POINTER + suffix,
            workspace_tools={"inspect_geo.py": RQ2_INSPECT_WITH_RULE_PY},
        )
    if arm == "a7_active_calib_tool":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + ACTIVE_TOOL_POINTER + suffix,
            workspace_tools={
                "inspect_geo.py": RQ2_INSPECT_GEO_PY,
                "calibrate_raster.py": RQ2_CALIBRATE_RASTER_PY,
            },
        )
    if arm == "a8_active_rules_tool":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + ACTIVE_TOOL_POINTER + RULES_TEXT + suffix,
            workspace_tools={
                "inspect_geo.py": RQ2_INSPECT_GEO_PY,
                "calibrate_raster.py": RQ2_CALIBRATE_RASTER_PY,
            },
        )
    raise ValueError(f"Unknown RQ2 arm: {arm}")


def annotate_trajectory(attempt_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Automated mechanism annotation from `log.jsonl` and agent-written `*.py` scripts."""
    log_path = attempt_dir / "log.jsonl"
    offset = meta.get("offset", -1000.0)
    quant = meta.get("quant", 10000.0)
    off_int = int(offset) if float(offset).is_integer() else offset
    off_tokens = {str(off_int)}
    if off_int > 0:
        off_tokens.add(f"+{off_int}")
    quant_str = str(int(quant)) if float(quant).is_integer() else str(quant)

    attempted_meta_read = False
    used_self_truncation = False
    invoked_tool = False
    invoked_active_calib = False
    key_fact_in_obs = False
    quant_in_obs = False
    all_cmds: list[str] = []

    if log_path.exists():
        for raw in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if rec.get("event") != "tool_exec":
                continue
            cmd = rec.get("command") or ""
            out = rec.get("output") or ""
            all_cmds.append(cmd)
            low_cmd = cmd.lower()

            if "inspect_geo.py" in low_cmd or "calibrate_raster.py" in low_cmd:
                invoked_tool = True
                attempted_meta_read = True
            if "calibrate_raster.py" in low_cmd and rec.get("exit_code") == 0 and "calibrated" in out.lower():
                invoked_active_calib = True
            if ".xml" in low_cmd or "metadata" in low_cmd or "mtd_" in low_cmd:
                attempted_meta_read = True
                if re.search(r"(\|\s*(head|tail)\b|\b(head|tail)\s+-[nc]?\s*\d+)", low_cmd):
                    used_self_truncation = True

            # Check if the true offset value + offset tag appeared in observation shown to the model
            low_out = out.lower()
            if ("boa_add_offset" in low_out or "offset" in low_out or "calibrated" in low_out) and any(
                tok in out for tok in off_tokens
            ):
                key_fact_in_obs = True
            if ("quantification" in low_out or "quantif" in low_out or "calibrated" in low_out) and quant_str in out:
                quant_in_obs = True

    # Check whether final code/commands actually used the true offset (or parsed XML / used calibrated output)
    # Exclude the bare `calibrate_raster.py ... calibrated_data` invocation command to avoid tautological matches!
    non_calib_cmds = [c for c in all_cmds if "calibrate_raster.py" not in c.lower()]
    py_blobs = [pyf.read_text(encoding="utf-8", errors="ignore") for pyf in sorted(attempt_dir.glob("*.py"))]
    code_blobs = list(all_cmds) + py_blobs
    downstream_blobs = non_calib_cmds + py_blobs
    joined_code = "\n".join(code_blobs)
    joined_downstream = "\n".join(downstream_blobs)
    parsed_xml_in_code = bool(
        re.search(r"(ElementTree|etree|minidom|xmltodict|BOA_ADD_OFFSET)", joined_code)
    )
    used_calibrated_dir = invoked_active_calib and bool(
        re.search(r"(calibrated_data|calibrated/)", joined_downstream)
    )
    abs_off = str(abs(off_int))
    used_offset_literal = bool(
        any(re.search(rf"(?<!\d){re.escape(tok)}(?!\d)", joined_code) for tok in off_tokens)
        or (
            off_int < 0
            and re.search(rf"(?:-\s*{re.escape(abs_off)}|offset\s*=\s*-\s*{re.escape(abs_off)})(?!\d)", joined_code, re.I)
        )
        or (
            off_int > 0
            and re.search(rf"(?:\+\s*{re.escape(abs_off)}|offset\s*=\s*\+?\s*{re.escape(abs_off)})(?!\d)", joined_code, re.I)
        )
    )
    used_fact_in_code = parsed_xml_in_code or used_offset_literal or used_calibrated_dir

    return {
        "attempted_meta_read": attempted_meta_read,
        "used_self_truncation": used_self_truncation,
        "invoked_tool": invoked_tool,
        "invoked_active_calib": invoked_active_calib,
        "invoked_active_tool": invoked_active_calib,
        "active_tool_rc0": invoked_active_calib,
        "used_tool_output": used_calibrated_dir,
        "read_raw_after_tool": False,
        "used_tool_output_strict": used_calibrated_dir,
        "inspected_tool_source": False,
        "read_kstdout_capsule": False,
        "key_fact_in_obs": key_fact_in_obs,
        "quant_in_obs": quant_in_obs,
        "used_fact_in_code": used_fact_in_code,
    }


_V2_ACTIVE_SUBCMDS: dict[str, set[str]] = {
    "R": {"calibrate", "qa-bits"},
    "N": {"build"},
    "S": {"departures"},
}

_SOURCE_READ_VERBS: set[str] = {
    "cat", "sed", "grep", "egrep", "fgrep", "rg", "awk", "gawk",
    "head", "tail", "less", "more", "nl", "strings", "bat", "view", "pygmentize",
}

_SHELL_PREFIX_RE = re.compile(
    r"^(?:[\(\{]\s*|(?:do|then|else|elif|time|nice|nohup|env)\s+|"
    r"[A-Za-z_][A-Za-z0-9_]*=(?:['\"][^'\"]*['\"]|\S*)\s+|"
    r"timeout\s+(?:-\S+\s+)*\d+[smhd]?\s+)+"
)


def _strip_heredocs(cmd: str) -> str:
    """Remove heredoc stdin payloads so embedded comments/Python lines are not parsed as shell verbs."""
    lines = cmd.splitlines()
    out: list[str] = []
    end_marker: str | None = None
    for line in lines:
        if end_marker is not None:
            if line.strip() == end_marker:
                end_marker = None
            continue
        m = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", line)
        out.append(line)
        if m:
            end_marker = m.group(1)
    return "\n".join(out)


def _split_shell_clauses(cmd: str) -> list[str]:
    """Quote- and comment-aware splitter breaking a bash command into individual pipeline/list clauses."""
    s = _strip_heredocs(cmd)
    clauses: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if not in_sq and not in_dq and ch == "#" and (i == 0 or s[i - 1] in (" ", "\t", "\n", "\r", ";", "&", "|", "(")):
            # Skip unquoted shell comment up to (not including) newline so apostrophes in comments cannot open quotes
            while i < n and s[i] != "\n":
                i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if s[i : i + 2] in ("&&", "||", "|&"):
                clauses.append("".join(buf))
                buf = []
                i += 2
                continue
            if ch in (";", "\n", "|", "&"):
                clauses.append("".join(buf))
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    if buf:
        clauses.append("".join(buf))
    return [c.strip() for c in clauses if c.strip()]


def _clean_shell_clause(clause: str) -> str:
    c = clause.strip()
    while True:
        nc = _SHELL_PREFIX_RE.sub("", c).strip()
        if nc == c:
            return c
        c = nc


def _is_python_tool_exec(
    clause: str,
    tool_name: str,
    *,
    required_subcmds: set[str] | None = None,
    require_min_args: int = 0,
) -> bool:
    """Return True iff `clause` executes `tool_name` via Python (excluding -h/--help/--selftest & text readers)."""
    if not tool_name:
        return False
    c = _clean_shell_clause(clause)
    m = re.match(
        rf"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b"
        rf"(?:\s+-[uBEsSO]+)*\s+"
        rf"['\"]?(?:\S*/)?{re.escape(tool_name)}['\"]?(?=\s|$)(.*)$",
        c,
        re.I,
    )
    if not m:
        return False
    rest = m.group(1) or ""
    rest_clean = re.sub(r"(?:\d*>&\d+|\d*>>?\s*\S+)", " ", rest).strip()
    tokens = rest_clean.split()
    if any(
        t in ("-h", "--help", "--selftest") or t.startswith(("--help=", "--selftest="))
        for t in tokens
    ):
        return False
    if required_subcmds is not None:
        return len(tokens) >= max(2, require_min_args) and tokens[0].lower() in required_subcmds
    return len(tokens) >= require_min_args


def _is_tool_source_inspection(text_or_cmd: str, tool_name: str, *, is_shell_cmd: bool = True) -> bool:
    """Return True iff `text_or_cmd` reads `tool_name` source via shell utilities or Python file/inspect APIs."""
    if not tool_name:
        return False
    if re.search(rf"(?:open|Path)\s*\([^)]*{re.escape(tool_name)}", text_or_cmd, re.I):
        return True
    mod_name = tool_name[:-3] if tool_name.endswith(".py") else tool_name
    if re.search(rf"inspect\.getsource\s*\([^)]*{re.escape(mod_name)}", text_or_cmd, re.I):
        return True
    if not is_shell_cmd:
        return False
    for raw_c in _split_shell_clauses(text_or_cmd):
        c = _clean_shell_clause(raw_c)
        if tool_name.lower() not in c.lower():
            continue
        parts = c.split()
        if not parts:
            continue
        verb = Path(parts[0]).name.lower()
        if verb in _SOURCE_READ_VERBS:
            return True
        if verb == "xargs" and len(parts) > 1 and Path(parts[1]).name.lower() in _SOURCE_READ_VERBS:
            return True
    return False


def _norm_workspace_path(p: str) -> str:
    p = p.strip().strip("'\"")
    p = re.sub(r"^/work/", "", p)
    p = re.sub(r"^\./", "", p)
    return p.rstrip("/")


def _parse_active_tool_call(clause: str, tool_name: str, norm_fam: str) -> dict[str, Any] | None:
    """Parse an active tool invocation clause into `{subcmd, in_path, out_paths}`."""
    c = _clean_shell_clause(clause)
    m = re.match(
        rf"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b"
        rf"(?:\s+-[uBEsSO]+)*\s+"
        rf"['\"]?(?:\S*/)?{re.escape(tool_name)}['\"]?(?=\s|$)(.*)$",
        c,
        re.I,
    )
    if not m:
        return None
    rest = m.group(1) or ""
    redir_m = re.search(r"(?:^|\s)>{1,2}\s*(['\"]?\S+['\"]?)", rest)
    redir_target = _norm_workspace_path(redir_m.group(1)) if redir_m else None
    rest_clean = re.sub(r"(?:\d*>&\d+|\d*>>?\s*\S+)", " ", rest).strip()
    try:
        tokens = shlex.split(rest_clean)
    except ValueError:
        tokens = rest_clean.split()
    if not tokens:
        return None
    if any(t in ("-h", "--help", "--selftest") or t.startswith(("--help=", "--selftest=")) for t in tokens):
        return None

    req = _V2_ACTIVE_SUBCMDS.get(norm_fam)
    subcmd = tokens[0].lower() if req is not None else ""
    if req is not None and subcmd not in req:
        return None

    start_i = 1 if req is not None else 0
    pos: list[str] = []
    out_paths: list[str] = []
    i = start_i
    while i < len(tokens):
        tk = tokens[i]
        if tk in ("--out", "-o", "--output", "--stop-events") and i + 1 < len(tokens):
            out_paths.append(_norm_workspace_path(tokens[i + 1]))
            i += 2
            continue
        if tk.startswith(("--out=", "--output=", "--stop-events=")):
            out_paths.append(_norm_workspace_path(tk.split("=", 1)[1]))
            i += 1
            continue
        if tk in ("--product", "--profile", "--layer", "--restrictions", "--tz", "--date") and i + 1 < len(tokens):
            i += 2
            continue
        if tk.startswith("-"):
            i += 1
            continue
        pos.append(_norm_workspace_path(tk))
        i += 1

    in_path = pos[0] if pos else ""
    if not out_paths:
        if subcmd in ("calibrate", "qa-bits", "build") and len(pos) >= 2:
            out_paths.append(pos[1])
        elif norm_fam == "N4" and len(pos) >= 2:
            out_paths.append(pos[1])
        elif redir_target:
            out_paths.append(redir_target)

    clean_outs = [p for p in out_paths if p and p not in (".", "/work", "/dev/null")]
    return {"subcmd": subcmd, "in_path": in_path, "out_paths": clean_outs}


def _strip_py_comments(src: str) -> str:
    return "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))


def _text_matches_out_paths(text: str, out_paths: set[str]) -> bool:
    for op in out_paths:
        cands = {op}
        bn = Path(op).name
        if bn and len(bn) >= 3 and bn not in ("work", "data", "tmp", "out", "output"):
            cands.add(bn)
        if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", text) for c in cands):
            return True
    return False


def _script_reads_raw_spectral_after_calibrate(src: str, cal_outs: set[str]) -> bool:
    """Return True iff solver code opens raw input spectral bands after `radiometry.py calibrate` rc=0."""
    s = _strip_py_comments(src)
    # Track variables assigned calibrated output paths (or subprocess calibrate target vars)
    subproc_cal_vars = set(
        re.findall(r"radiometry\.py['\"]?\s*,\s*['\"]calibrate['\"]\s*,\s*[^,\]]+,\s*([A-Za-z_]\w*)", s)
    )
    eff_outs = set(cal_outs) | subproc_cal_vars
    lines = s.splitlines()
    cal_vars: set[str] = set(subproc_cal_vars)
    for ln in lines:
        m_eq = re.match(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+)$", ln)
        if m_eq and _text_matches_out_paths(m_eq.group(2), eff_outs):
            cal_vars.add(m_eq.group(1))
    eff_outs_and_vars = eff_outs | cal_vars

    # 1. Direct literal path to a raw spectral band under data/
    if re.search(r"(?:/work/)?data/[^\n'\"`]*?(?:B0?[23458]|B8A|B1[12]|SR_B[1-7])\.tiff?", s, re.I):
        return True

    # 2. References a raw scene directory under data/ AND opens spectral bands
    has_raw_dir = bool(
        re.search(r"['\"](?:/work/)?data/(?:products|sentinel\w*|landsat\w*|scenes?)(?:/|\*|['\"])", s, re.I)
    )
    if not has_raw_dir:
        return False
    opens_band = bool(
        re.search(r"rasterio\.open\([^\n]*(?:B0?[23458]|B8A|SR_B[1-7]|b0?[48]|red|nir)", s, re.I)
    )
    if not opens_band:
        return False
    if not _text_matches_out_paths(s, eff_outs_and_vars):
        return True

    # 3. Fixed-point taint tracking for variables derived from raw scene directories
    #    (catches multi-hop patterns such as `for d in glob('/work/data/products/*/')` ->
    #    `groups.setdefault(k, []).append(d)` -> `d0 = dirs[0]` -> `rasterio.open(join(d0, 'B04.tif'))`).
    raw_vars: set[str] = set()
    for ln in lines:
        if (
            re.search(r"['\"](?:/work/)?data/(?:products|sentinel\w*|landsat\w*|scenes?)", ln, re.I)
            and not _text_matches_out_paths(ln, eff_outs_and_vars)
            and not re.search(r"(?:\.xml|\.txt|SCL\.tif|QA_PIXEL|zones\.geojson|target_grid)", ln, re.I)
        ):
            for m in re.finditer(r"\bfor\s+([A-Za-z_]\w*)\b", ln):
                raw_vars.add(m.group(1))
            m_eq = re.match(r"^\s*([A-Za-z_]\w*)\s*=", ln)
            if m_eq:
                raw_vars.add(m_eq.group(1))
    for _ in range(3):
        changed = False
        for ln in lines:
            if _text_matches_out_paths(ln, eff_outs_and_vars):
                continue
            if not any(re.search(rf"\b{re.escape(rv)}\b", ln) for rv in raw_vars):
                continue
            if re.search(r"os\.path\.basename|\.name\b", ln):
                continue
            m_eq = re.match(r"^\s*([A-Za-z_]\w*)\s*=", ln)
            if m_eq and m_eq.group(1) not in raw_vars:
                raw_vars.add(m_eq.group(1))
                changed = True
            for m in re.finditer(r"\b([A-Za-z_]\w*)(?:\[[^\]]+\]|\.setdefault\([^)]*\))\.append\(", ln):
                if m.group(1) not in raw_vars:
                    raw_vars.add(m.group(1))
                    changed = True
            m_for = re.match(r"^\s*for\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s+in\s+([^\n:]+):", ln)
            if m_for:
                rhs = m_for.group(2)
                if any(re.search(rf"\b{re.escape(rv)}\b", rhs) for rv in raw_vars):
                    for v in [x.strip() for x in m_for.group(1).split(",")]:
                        if v and v not in raw_vars and v not in ("_", "k", "key", "i", "idx"):
                            raw_vars.add(v)
                            changed = True
        if not changed:
            break

    for ln in lines:
        if "rasterio.open" in ln and re.search(r"(?:B0?[23458]|B8A|SR_B[1-7])", ln, re.I):
            if _text_matches_out_paths(ln, eff_outs_and_vars):
                continue
            if any(re.search(rf"\b{re.escape(rv)}\b", ln) for rv in raw_vars):
                return True
    return False


def _annotate_tool_output_usage(
    attempt_dir: Path,
    events: list[dict[str, Any]],
    *,
    norm_fam: str,
    act_tool: str,
    req_subcmds: set[str] | None,
    req_min_args: int,
) -> dict[str, bool]:
    """Deterministic post-tool output consumption & raw-input overwrite telemetry.

    Returns `{used_tool_output, read_raw_after_tool, used_tool_output_strict}`:
      - `used_tool_output`: after an active-tool `rc=0` call (or internal subprocess call),
        solver code references the tool's output path or consumes its stdout directly.
      - `read_raw_after_tool`: after an `rc=0` active-tool call, solver code still opens
        the raw unprocessed input directly (e.g., raw `B04`/`B08`/`SR_B4`/`SR_B5` after
        `radiometry.py calibrate`, raw `QA_PIXEL` after `radiometry.py qa-bits`, raw `.osm`
        after `osm_graph.py build`, or raw `calendar*.txt`/`frequencies.txt` after
        `gtfs_service.py departures`).
      - `used_tool_output_strict`: `used_tool_output and not read_raw_after_tool`.
    """
    if not act_tool:
        return {"used_tool_output": False, "read_raw_after_tool": False, "used_tool_output_strict": False}

    rc0_calls: list[tuple[int, dict[str, Any]]] = []
    inline_stdout_consumed = False
    for idx, ev in enumerate(events):
        cmd = ev.get("command") or ""
        out = ev.get("output") or ""
        rc = ev.get("exit_code")
        low_out = out.lower()
        tool_err = bool(
            re.search(r"(?:^|\n)error:\s", low_out)
            or re.search(rf"\b{re.escape(act_tool.lower())}(?:\s+[\w-]+)?:\s*error:", low_out)
            or "traceback (most recent call last):" in low_out
        )
        if rc != 0 or tool_err:
            continue
        clauses = _split_shell_clauses(cmd)
        for ci, cl in enumerate(clauses):
            if _is_python_tool_exec(cl, act_tool, required_subcmds=req_subcmds, require_min_args=req_min_args):
                parsed = _parse_active_tool_call(cl, act_tool, norm_fam)
                if parsed is not None:
                    rc0_calls.append((idx, parsed))
                    # Inline stdout pipe consumption (excluding mere head/tail/tee/wc)
                    if "|" in cmd and ci + 1 < len(clauses):
                        nxt = _clean_shell_clause(clauses[ci + 1]).split()
                        if nxt and Path(nxt[0]).name.lower() in ("python", "python3", "awk", "jq"):
                            inline_stdout_consumed = True

    py_map = {p.name: p.read_text(encoding="utf-8", errors="ignore") for p in sorted(attempt_dir.glob("*.py"))}

    # Also detect active-tool execution via Python subprocess inside solver scripts (e.g., solve.py calling radiometry.py)
    subproc_tool_used = False
    for ptxt in py_map.values():
        if act_tool in ptxt and re.search(r"subprocess\.(?:run|check_call|check_output|Popen)\s*\(", ptxt):
            subproc_tool_used = True
            break

    if not rc0_calls and not subproc_tool_used:
        return {"used_tool_output": False, "read_raw_after_tool": False, "used_tool_output_strict": False}

    first_rc0_idx = rc0_calls[0][0] if rc0_calls else -1
    out_paths = {p for _, c in rc0_calls for p in c["out_paths"]}
    post_events = events[first_rc0_idx + 1:] if first_rc0_idx >= 0 else events

    # Collect post-tool solver scripts (prioritizing answer.json-producing scripts over ad-hoc inspection one-liners)
    post_py_names: set[str] = set()
    post_inline_answer_cmds: list[str] = []
    post_inline_all_cmds: list[str] = []
    for ev in post_events:
        cmd = ev.get("command") or ""
        for pname in py_map:
            if pname in cmd:
                post_py_names.add(pname)
        if re.search(r"\bpython3?\s+(?:-c|-)", cmd) and act_tool.lower() not in cmd.lower():
            post_inline_all_cmds.append(cmd)
            if "answer.json" in cmd and any(k in cmd for k in ("open(", "write_text", "json.dump", "Path(")):
                post_inline_answer_cmds.append(cmd)

    answer_py_blobs = [py_map[p] for p in sorted(post_py_names) if "answer.json" in py_map[p]]
    solver_blobs = answer_py_blobs + post_inline_answer_cmds
    if not solver_blobs:
        solver_blobs = [py_map[p] for p in sorted(post_py_names)] + post_inline_all_cmds
    if not solver_blobs and py_map:
        ans_any = [ptxt for ptxt in py_map.values() if "answer.json" in ptxt]
        solver_blobs = ans_any if ans_any else list(py_map.values())

    solver_text = "\n".join(solver_blobs)
    used_tool_output = inline_stdout_consumed or _text_matches_out_paths(solver_text, out_paths)
    if not used_tool_output and subproc_tool_used:
        # Check whether solver script invokes active tool via subprocess and reads from its target var
        for blob in solver_blobs:
            if act_tool in blob and re.search(r"subprocess\.(?:run|check_call|check_output|Popen)\s*\(", blob):
                used_tool_output = True
                break

    read_raw_after_tool = False
    if norm_fam == "R":
        cal_calls = [(i, c) for i, c in rc0_calls if c["subcmd"] == "calibrate"]
        qa_calls = [(i, c) for i, c in rc0_calls if c["subcmd"] == "qa-bits"]
        if cal_calls or subproc_tool_used:
            cal_outs = {p for _, c in cal_calls for p in c["out_paths"]}
            if any(_script_reads_raw_spectral_after_calibrate(blob, cal_outs) for blob in solver_blobs):
                read_raw_after_tool = True
        if not read_raw_after_tool and qa_calls:
            for blob in solver_blobs:
                if re.search(r"QA_PIXEL\.tif", _strip_py_comments(blob), re.I):
                    read_raw_after_tool = True
                    break
    elif norm_fam == "N":
        build_calls = [(i, c) for i, c in rc0_calls if c["subcmd"] == "build"]
        if build_calls:
            for blob in solver_blobs:
                s = _strip_py_comments(blob)
                if re.search(r"(?:ET\.iterparse|ET\.parse|xml\.etree|osmium|pyrosm)[^\n]*\.osm|\.osm['\"]", s, re.I):
                    if not re.search(r"(?:edges\.csv|turn_graph\.csv|nodes\.csv)", s, re.I):
                        read_raw_after_tool = True
                        break
    elif norm_fam == "S":
        dep_calls = [(i, c) for i, c in rc0_calls if c["subcmd"] == "departures"]
        if dep_calls:
            for blob in solver_blobs:
                s = _strip_py_comments(blob)
                if re.search(r"(?:calendar\.txt|calendar_dates\.txt|frequencies\.txt)", s, re.I) and not _text_matches_out_paths(s, out_paths):
                    read_raw_after_tool = True
                    break

    return {
        "used_tool_output": used_tool_output,
        "read_raw_after_tool": read_raw_after_tool,
        "used_tool_output_strict": used_tool_output and not read_raw_after_tool,
    }


def annotate_trajectory_v2(attempt_dir: Path, meta: dict[str, Any], family: str) -> dict[str, Any]:
    """Family-specific mechanism annotator for V2 RQ2 families R (incl. R_oos), N, S, N4."""
    if family == "T1":
        return annotate_trajectory(attempt_dir, meta)
    from tools_rq2.capsules import CAPSULES

    norm_fam = "R" if family == "R_oos" else family
    log_path = attempt_dir / "log.jsonl"
    act_tool = V2_FAMILY_TOOL.get(norm_fam, "")
    req_subcmds = _V2_ACTIVE_SUBCMDS.get(norm_fam)
    req_min_args = 2 if norm_fam == "N4" else 0
    cap_prefix = CAPSULES.get(norm_fam, "")[:80]

    attempted_meta_read = False
    used_self_truncation = False
    invoked_tool = False
    invoked_active_tool = False
    active_tool_rc0 = False
    inspected_tool_source = False
    read_kstdout_capsule = False
    key_fact_in_obs = False
    all_cmds: list[str] = []
    tool_events: list[dict[str, Any]] = []

    if log_path.exists():
        for raw in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if rec.get("event") != "tool_exec":
                continue
            tool_events.append(rec)
            cmd = rec.get("command") or ""
            out = rec.get("output") or ""
            rc = rec.get("exit_code")
            all_cmds.append(cmd)
            low_cmd = cmd.lower()
            low_out = out.lower()
            clauses = _split_shell_clauses(cmd)

            ran_inspect = any(_is_python_tool_exec(cl, "inspect_geo.py") for cl in clauses)
            ran_domain_ref = any(_is_python_tool_exec(cl, "domain_ref.py") for cl in clauses)
            ran_decoy = any(_is_python_tool_exec(cl, "decoy_stats.py") for cl in clauses)
            ran_active = bool(
                act_tool
                and any(
                    _is_python_tool_exec(
                        cl,
                        act_tool,
                        required_subcmds=req_subcmds,
                        require_min_args=req_min_args,
                    )
                    for cl in clauses
                )
            )

            if ran_inspect or ran_domain_ref or ran_decoy or ran_active:
                invoked_tool = True
            if ran_inspect or ran_decoy or ran_active:
                attempted_meta_read = True
            if ran_active:
                invoked_active_tool = True
                tool_err_in_out = bool(
                    re.search(r"(?:^|\n)error:\s", low_out)
                    or re.search(rf"\b{re.escape(act_tool.lower())}(?:\s+[\w-]+)?:\s*error:", low_out)
                    or "traceback (most recent call last):" in low_out
                )
                if rc == 0 and not tool_err_in_out:
                    active_tool_rc0 = True
            if act_tool and _is_tool_source_inspection(cmd, act_tool, is_shell_cmd=True):
                inspected_tool_source = True
            if (ran_inspect or ran_domain_ref) and cap_prefix and cap_prefix in out:
                read_kstdout_capsule = True

            if re.search(r"(\|\s*(head|tail)\b|\b(head|tail)\s+-[nc]?\s*\d+)", low_cmd):
                used_self_truncation = True

            if norm_fam == "R":
                if any(k in low_cmd for k in (".xml", "mtl", "mtd_", "sensor_calib")):
                    attempted_meta_read = True
                if any(k in low_out for k in ("boa_add_offset", "reflectance_mult", "calibrated ")):
                    key_fact_in_obs = True
            elif norm_fam == "N":
                if ".osm" in low_cmd or ".gpkg" in low_cmd or "restriction" in low_cmd:
                    attempted_meta_read = True
                if any(k in low_out for k in ("oneway", "restriction", "roundabout", "osm_graph ")):
                    key_fact_in_obs = True
            elif norm_fam == "S":
                if "calendar" in low_cmd or "frequenc" in low_cmd or "agency" in low_cmd:
                    attempted_meta_read = True
                if any(k in low_out for k in ("exception_type", "headway_secs", "agency_timezone", "gtfs_feed ")):
                    key_fact_in_obs = True
            elif norm_fam == "N4":
                if ".nc" in low_cmd:
                    attempted_meta_read = True
                if any(k in low_out for k in ("valid_time", "era5", "deaccumulated ")):
                    key_fact_in_obs = True

    non_act_cmds = [c for c in all_cmds if not (act_tool and act_tool in c.lower())]
    py_blobs = [pyf.read_text(encoding="utf-8", errors="ignore") for pyf in sorted(attempt_dir.glob("*.py"))]
    if act_tool and not inspected_tool_source:
        if any(_is_tool_source_inspection(blob, act_tool, is_shell_cmd=False) for blob in py_blobs):
            inspected_tool_source = True
    joined = "\n".join(non_act_cmds + py_blobs)
    low_joined = joined.lower()

    if norm_fam == "R":
        used_fact = bool(re.search(r"(boa_add_offset|reflectance_mult|qa_bits|calibrated|qa_cloud)", low_joined))
    elif norm_fam == "N":
        used_fact = bool(re.search(r"(turn_graph|restriction|oneway|roundabout|busway)", low_joined))
    elif norm_fam == "S":
        used_fact = bool(re.search(r"(departures\.csv|stop_events|calendar_dates|frequencies|zoneinfo|noon|12)", low_joined))
    elif norm_fam == "N4":
        used_fact = bool(re.search(r"(tp_hourly|interval_start|deaccum|diff\(|shift\()", low_joined))
    else:
        used_fact = False

    output_usage = _annotate_tool_output_usage(
        attempt_dir,
        tool_events,
        norm_fam=norm_fam,
        act_tool=act_tool,
        req_subcmds=req_subcmds,
        req_min_args=req_min_args,
    )

    return {
        "attempted_meta_read": attempted_meta_read,
        "used_self_truncation": used_self_truncation,
        "invoked_tool": invoked_tool,
        "invoked_active_calib": invoked_active_tool and active_tool_rc0,
        "invoked_active_tool": invoked_active_tool,
        "active_tool_rc0": active_tool_rc0,
        "used_tool_output": output_usage["used_tool_output"],
        "read_raw_after_tool": output_usage["read_raw_after_tool"],
        "used_tool_output_strict": output_usage["used_tool_output_strict"],
        "inspected_tool_source": inspected_tool_source,
        "read_kstdout_capsule": read_kstdout_capsule,
        "key_fact_in_obs": key_fact_in_obs,
        "used_fact_in_code": used_fact,
    }


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n, doubled (clamped to 1.0)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _paired_bootstrap_ci(
    diffs: list[int],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    if not diffs:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _compare_pair(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    ids: list[str],
    *,
    ni_margin: float = 0.075,
) -> dict[str, Any]:
    """Paired comparison: arm A minus arm B on the exact same instance list.

    Includes exact McNemar two-sided p-value, 10k paired bootstrap 95% CI,
    one-sided Wald non-inferiority test at `-ni_margin`, and proper TOST at `±ni_margin`.
    """
    n = len(ids)
    a_pass = sum(1 for i in ids if rows_a[i]["pass"])
    b_pass = sum(1 for i in ids if rows_b[i]["pass"])
    both_pass = sum(1 for i in ids if rows_a[i]["pass"] and rows_b[i]["pass"])
    a_only = sum(1 for i in ids if rows_a[i]["pass"] and not rows_b[i]["pass"])
    b_only = sum(1 for i in ids if (not rows_a[i]["pass"]) and rows_b[i]["pass"])
    both_fail = n - both_pass - a_only - b_only
    diffs = [(1 if rows_a[i]["pass"] else 0) - (1 if rows_b[i]["pass"] else 0) for i in ids]
    ci_lo, ci_hi = _paired_bootstrap_ci(diffs)
    pval = _exact_mcnemar_p(a_only, b_only)
    diff_mean = (a_pass - b_pass) / max(n, 1)
    if n > 1:
        var_d = sum((d - diff_mean) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var_d / n)
    else:
        se = float("inf")
    if se > 1e-12 and math.isfinite(se):
        ni_z = (diff_mean + ni_margin) / se
        ni_p: float | None = _norm_sf(ni_z)
        upper_z = (ni_margin - diff_mean) / se
        tost_p: float | None = max(ni_p, _norm_sf(upper_z))
    else:
        ni_p = None
        tost_p = None
    return {
        "n": n,
        "rate_a": round(a_pass / max(n, 1), 4),
        "rate_b": round(b_pass / max(n, 1), 4),
        "diff": round(diff_mean, 4),
        "se": round(se, 4) if math.isfinite(se) else None,
        "ci95": [ci_lo, ci_hi],
        "mcnemar_exact_p": round(pval, 6),
        "ni_margin": ni_margin,
        "ni_one_sided_p": round(ni_p, 6) if ni_p is not None else None,
        "tost_p": round(tost_p, 6) if tost_p is not None else None,
        "discordant": {"a_only": a_only, "b_only": b_only, "both_pass": both_pass, "both_fail": both_fail},
    }


def analyze_rq2(
    instances_dir: Path,
    out_dir: Path,
    arms: list[str],
    *,
    family: str = "T1",
    primary_contrast: str | None = None,
    ni_margin: float = 0.075,
) -> dict[str, Any]:
    from analyze_rq2_confirmatory import compute_fps_from_snapshots

    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    meta_by_id = {m["case"]: m for m in manifest["instances"]}

    records: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in arms}
    for arm in arms:
        for cid, meta in meta_by_id.items():
            adir = out_dir / arm / cid
            rf = adir / "result.json"
            if not rf.exists():
                continue
            res = json.loads(rf.read_text(encoding="utf-8"))
            cdir = instances_dir / cid
            truth = json.loads((cdir / "hidden/truth.json").read_text(encoding="utf-8"))
            audit = json.loads((cdir / "hidden/audit.json").read_text(encoding="utf-8"))

            try:
                ans = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
                assert isinstance(ans, dict)
            except (OSError, ValueError, AssertionError):
                sc_info = {"pass": False, "diagnosis_state": "no_valid_answer", "label": "no_valid_answer"}
            else:
                v = score_answer(truth, ans)
                diag = classify_failure(flatten({str(k): val for k, val in ans.items()}), v, truth, audit)
                sc_info = {**v, **diag}

            eff_fam = str(meta.get("rq2_family") or family)
            mech = annotate_trajectory_v2(adir, meta, eff_fam)
            fps_info = compute_fps_from_snapshots(adir, truth)
            records[arm][cid] = {
                "case": cid,
                "family": eff_fam,
                "city": meta.get("city", "unknown"),
                "stratum": meta.get("stratum", f"h{meta.get('difficulty_h', 0)}"),
                "offset": meta.get("offset"),
                "quant": meta.get("quant"),
                **res,
                **sc_info,
                **mech,
                **fps_info,
            }

    common_ids = sorted(set.intersection(*(set(records[a].keys()) for a in arms))) if arms else []

    def _summarize_slice(slice_ids: list[str]) -> dict[str, Any]:
        per_arm = {}
        for arm in arms:
            rs = [records[arm][i] for i in slice_ids]
            n = len(rs)
            n_pass = sum(1 for r in rs if r["pass"])
            labels: dict[str, int] = {}
            states: dict[str, int] = {}
            for r in rs:
                labels[r["label"]] = labels.get(r["label"], 0) + 1
                states[r["diagnosis_state"]] = states.get(r["diagnosis_state"], 0) + 1
            n_obs = sum(1 for r in rs if r["key_fact_in_obs"])
            n_no_obs = n - n_obs
            pass_given_obs = sum(1 for r in rs if r["key_fact_in_obs"] and r["pass"])
            pass_given_no_obs = sum(1 for r in rs if (not r["key_fact_in_obs"]) and r["pass"])
            per_arm[arm] = {
                "n": n,
                "passed": n_pass,
                "pass_rate": round(n_pass / max(n, 1), 4),
                "avg_turns": round(sum(r.get("llm_turns", 0) for r in rs) / max(n, 1), 2),
                "avg_seconds": round(sum(r.get("seconds", 0.0) for r in rs) / max(n, 1), 1),
                "total_cost_rmb": round(sum(r.get("est_cost_rmb", 0.0) for r in rs), 4),
                "labels": labels,
                "states": states,
                "mechanism": {
                    "attempted_meta_read_rate": round(sum(r["attempted_meta_read"] for r in rs) / max(n, 1), 4),
                    "self_truncation_rate": round(sum(r["used_self_truncation"] for r in rs) / max(n, 1), 4),
                    "invoked_tool_rate": round(sum(r["invoked_tool"] for r in rs) / max(n, 1), 4),
                    "invoked_active_calib_rate": round(sum(r.get("invoked_active_calib", False) for r in rs) / max(n, 1), 4),
                    "invoked_active_tool_rate": round(sum(r.get("invoked_active_tool", False) for r in rs) / max(n, 1), 4),
                    "active_tool_rc0_rate": round(sum(r.get("active_tool_rc0", False) for r in rs) / max(n, 1), 4),
                    "used_tool_output_rate": round(sum(r.get("used_tool_output", False) for r in rs) / max(n, 1), 4),
                    "read_raw_after_tool_rate": round(sum(r.get("read_raw_after_tool", False) for r in rs) / max(n, 1), 4),
                    "used_tool_output_strict_rate": round(sum(r.get("used_tool_output_strict", False) for r in rs) / max(n, 1), 4),
                    "inspected_tool_source_rate": round(sum(r.get("inspected_tool_source", False) for r in rs) / max(n, 1), 4),
                    "read_kstdout_capsule_rate": round(sum(r.get("read_kstdout_capsule", False) for r in rs) / max(n, 1), 4),
                    "key_fact_in_obs_rate": round(n_obs / max(n, 1), 4),
                    "used_fact_in_code_rate": round(sum(r["used_fact_in_code"] for r in rs) / max(n, 1), 4),
                    "pass_given_obs": round(pass_given_obs / n_obs, 4) if n_obs else None,
                    "pass_given_no_obs": round(pass_given_no_obs / n_no_obs, 4) if n_no_obs else None,
                },
            }

        contrasts = {}
        pair_specs = [
            ("primary_tool_vs_rules", "a4_tool", "a2_rules"),
            ("mech_notrunc_vs_rules", "a3_rules_notrunc", "a2_rules"),
            ("mech_tool_vs_notrunc", "a4_tool", "a3_rules_notrunc"),
            ("both_vs_tool", "a5_rules_tool", "a4_tool"),
            ("both_vs_rules", "a5_rules_tool", "a2_rules"),
            ("both_vs_none", "a5_rules_tool", "a1_none"),
            ("rules_vs_none", "a2_rules", "a1_none"),
            ("e1_active_vs_both", "a7_active_calib_tool", "a5_rules_tool"),
            ("e1_toolrule_vs_both", "a6_tool_with_rule", "a5_rules_tool"),
            ("e1_active_vs_rules", "a7_active_calib_tool", "a2_rules"),
            ("e1_active_vs_passive", "a7_active_calib_tool", "a4_tool"),
            ("e1_active_vs_none", "a7_active_calib_tool", "a1_none"),
            ("e1_toolrule_vs_rules", "a6_tool_with_rule", "a2_rules"),
            ("e1_toolrule_vs_passive", "a6_tool_with_rule", "a4_tool"),
            ("e1_active_vs_toolrule", "a7_active_calib_tool", "a6_tool_with_rule"),
            ("e1_actrules_vs_rules", "a8_active_rules_tool", "a2_rules"),
            ("e1_actrules_vs_active", "a8_active_rules_tool", "a7_active_calib_tool"),
            # V2 rq2-spec-v0 confirmatory & anchor contrasts
            ("h1_a7_vs_a5", "a7_active", "a5_passive_ksys"),
            ("h3_a5_vs_a4", "a5_passive_ksys", "a4_passive"),
            ("h4_a7_vs_a6", "a7_active", "a6_passive_kstdout"),
            ("v2_a7_vs_a4", "a7_active", "a4_passive"),
            ("v2_a6_vs_a5", "a6_passive_kstdout", "a5_passive_ksys"),
            ("v2_a5_vs_a2", "a5_passive_ksys", "a2_ksys_only"),
            ("v2_a8_vs_a7", "a8_active_ksys", "a7_active"),
            ("v2_opaque_vs_a7", "a7_opaque", "a7_active"),
            ("v2_decoy_vs_a4", "a4_decoy", "a4_passive"),
            ("p2a_h5_a7tf_vs_a7", "a7_tf", "a7_active"),
            ("p2a_h5b_a7tf_vs_a5", "a7_tf", "a5_passive_ksys"),
        ]
        for name, a, b in pair_specs:
            if a in records and b in records:
                contrasts[name] = _compare_pair(records[a], records[b], slice_ids, ni_margin=ni_margin)
        return {"n_paired": len(slice_ids), "per_arm": per_arm, "paired_contrasts": contrasts}

    overall = _summarize_slice(common_ids)
    strata_vals = sorted({str(meta_by_id[i].get("stratum") or f"h{meta_by_id[i].get('difficulty_h', 0)}") for i in common_ids})
    by_stratum = {
        st: _summarize_slice([i for i in common_ids if str(meta_by_id[i].get("stratum") or f"h{meta_by_id[i].get('difficulty_h', 0)}") == st])
        for st in (strata_vals or ["native_pb05", "metamorphic_probe"])
    }
    by_city = {
        c: _summarize_slice([i for i in common_ids if meta_by_id[i].get("city") == c])
        for c in ("vienna", "berlin", "helsinki", "melbourne")
    }

    # Single-cell pilot/descriptive summary ONLY (never silently auto-select a contrast;
    # confirmatory multi-family clustered graphical Holm analysis lives in a separate frozen prereg-v1 script).
    prim_name = primary_contrast
    prim = overall["paired_contrasts"].get(prim_name) if prim_name else None
    if prim_name is None:
        verdict = "DESCRIPTIVE_ONLY (no primary_contrast configured; confirmatory analysis uses frozen graphical Holm script)"
    elif prim is None:
        verdict = f"MISSING_CONFIGURED_CONTRAST ({prim_name})"
    else:
        verdict = "INCOMPLETE"
    if prim and prim["n"] >= 20:
        ni_p = prim.get("ni_one_sided_p")
        tost_p = prim.get("tost_p")
        if prim["diff"] > 0 and prim["mcnemar_exact_p"] <= 0.025:
            verdict = f"PILOT_SINGLE_CELL: SUPERIORITY_A_OVER_B ({prim_name}, p={prim['mcnemar_exact_p']:.5f})"
        elif prim["diff"] < 0 and prim["mcnemar_exact_p"] <= 0.025:
            verdict = f"PILOT_SINGLE_CELL: SIGNIFICANT_REVERSAL_B_OVER_A ({prim_name}, p={prim['mcnemar_exact_p']:.5f})"
        elif ni_p is None or tost_p is None:
            verdict = f"PILOT_SINGLE_CELL: ZERO_VARIANCE_UNDEF ({prim_name}, diff={100*prim['diff']:+.1f}pp)"
        elif tost_p <= 0.025:
            verdict = f"PILOT_SINGLE_CELL: TOST_EQUIVALENCE ({prim_name}, ±{100*ni_margin:.1f}pp, tost_p={tost_p:.5f})"
        elif ni_p <= 0.025:
            verdict = f"PILOT_SINGLE_CELL: NON_INFERIORITY_INDICATIVE ({prim_name}, delta={100*ni_margin:.1f}pp, ni_p={ni_p:.5f})"
        else:
            verdict = f"PILOT_SINGLE_CELL: INCONCLUSIVE ({prim_name}, diff={100*prim['diff']:+.1f}pp, ni_p={ni_p:.5f})"

    report = {
        "analysis_scope": "pilot_single_cell_descriptive",
        "n_paired_complete": len(common_ids),
        "arms": arms,
        "primary_contrast": prim_name,
        "ni_margin": ni_margin,
        "verdict": verdict,
        "overall": overall,
        "by_stratum": by_stratum,
        "by_city": by_city,
    }
    (out_dir / "rq2_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "rq2_records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_randomized_schedule(
    case_ids: list[str],
    arms: list[str],
    *,
    schedule_seed: int = 20261211,
) -> list[tuple[str, str]]:
    """Block-randomized schedule: shuffle instance order AND arm order within each instance.
    Prevents server drift, disconnects, or restarts from confounding arm comparisons.
    """
    rng = random.Random(schedule_seed)
    blocks = list(case_ids)
    rng.shuffle(blocks)
    jobs: list[tuple[str, str]] = []
    for cid in blocks:
        arm_order = list(arms)
        rng.shuffle(arm_order)
        for arm in arm_order:
            jobs.append((arm, cid))
    return jobs


def run_rq2(
    instances_dir: Path,
    out_dir: Path,
    *,
    arms: list[str],
    family: str = "T1",
    model: str,
    workers: int,
    max_steps: int,
    limit: int | None,
    cases_filter: list[str] | None = None,
    api_base_url: str,
    api_style: str,
    memory_max: str,
    temperature: float = 0.2,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    system_suffix: str = "",
    schedule_seed: int = 20261211,
    primary_contrast: str | None = None,
    ni_margin: float = 0.075,
    cmd_timeout_s: int = 180,
    max_attempt_seconds: float = 900.0,
    http_timeout_s: float = 360.0,
) -> dict[str, Any]:
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    inst_list = manifest["instances"]
    if cases_filter:
        cset = set(cases_filter)
        inst_list = [m for m in inst_list if m["case"] in cset]
    elif family != "T1":
        # Filter manifest automatically to matching rq2_family when running a multi-family pool
        matched = [m for m in inst_list if str(m.get("rq2_family", "")) == family]
        if matched:
            inst_list = matched
    if limit is not None and not cases_filter:
        inst_list = inst_list[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "instances_dir": str(instances_dir),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "family": family,
                "n_instances": len(inst_list),
                "arms": arms,
                "model": model,
                "max_steps": max_steps,
                "cmd_timeout_s": cmd_timeout_s,
                "max_attempt_seconds": max_attempt_seconds,
                "http_timeout_s": http_timeout_s,
                "workers": workers,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "system_suffix": system_suffix,
                "schedule_seed": schedule_seed,
                "primary_contrast": primary_contrast,
                "ni_margin": ni_margin,
                "api_base_url": api_base_url,
                "api_style": api_style,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    policies = {arm: make_rq2_policy(arm, family=family, system_suffix=system_suffix) for arm in arms}
    jobs = build_randomized_schedule([m["case"] for m in inst_list], arms, schedule_seed=schedule_seed)
    total_jobs = len(jobs)
    done_count = 0
    t0 = time.time()

    def _run_one(job: tuple[str, str]):
        arm, cid = job
        adir = out_dir / arm / cid
        rf = adir / "result.json"
        if rf.exists():
            return arm, cid, json.loads(rf.read_text(encoding="utf-8")), True
        cdir = instances_dir / cid
        prompt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
        res = evaluate_attempt(
            policy=policies[arm],
            task_prompt=prompt,
            input_data_dir=cdir / "input/data",
            attempt_dir=adir,
            work_root=WORK_ROOT,
            model=model,
            max_steps=max_steps,
            cmd_timeout_s=cmd_timeout_s,
            max_attempt_seconds=max_attempt_seconds,
            http_timeout_s=http_timeout_s,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            memory_max=memory_max,
            api_base_url=api_base_url,
            api_style=api_style,
        )
        return arm, cid, res, False

    print(f"=== RQ2 Paired Run: {len(inst_list)} instances x {len(arms)} arms = {total_jobs} jobs (workers={workers}) ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            arm, cid, res, cached = fut.result()
            done_count += 1
            tag = "CACHED" if cached else f"{res['seconds']}s"
            if done_count % 5 == 0 or done_count == total_jobs or not cached:
                elapsed = time.time() - t0
                print(
                    f"  [{done_count:3d}/{total_jobs}] {arm:16s} {cid}: term={res['termination']:9s} "
                    f"turns={res['llm_turns']:2d} {tag:>7s} ans={res['has_answer']} (wall={elapsed:.0f}s)",
                    flush=True,
                )

    report = analyze_rq2(
        instances_dir,
        out_dir,
        arms,
        family=family,
        primary_contrast=primary_contrast,
        ni_margin=ni_margin,
    )
    print("\n=== RQ2 PAIRED ANALYSIS SUMMARY ===", flush=True)
    print(f"Complete paired instances: {report['n_paired_complete']} | Verdict: {report['verdict']}", flush=True)
    for arm, st in report["overall"]["per_arm"].items():
        m = st["mechanism"]
        print(
            f"  {arm:17s}: pass={st['passed']:2d}/{st['n']} ({st['pass_rate']:5.1%}) | "
            f"turns={st['avg_turns']:4.1f} | obs={m['key_fact_in_obs_rate']:5.1%} | "
            f"self_trunc={m['self_truncation_rate']:5.1%} | states={st['states']}",
            flush=True,
        )
    for cname, c in report["overall"]["paired_contrasts"].items():
        print(
            f"  {cname:22s}: diff={c['diff']:+6.1%} CI95={c['ci95']} "
            f"McNemar_p={c['mcnemar_exact_p']:.5f} disc={c['discordant']}",
            flush=True,
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances-dir", default=str(REPO_ROOT / "benchmarks/rq2_t1_paired80"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs/rq2_t1_qwen4_paired80"))
    ap.add_argument("--family", default="T1", choices=["T1", "R", "R_oos", "N", "S", "N4"])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cases", default=None, help="Comma-separated subset of instance IDs")
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--system-suffix", default="", help="Optional suffix appended to system prompt (e.g. 'Reasoning strength: high')")
    ap.add_argument("--api-base-url", default=API_BASE_URL)
    ap.add_argument("--api-style", default=API_STYLE)
    ap.add_argument("--schedule-seed", type=int, default=20261211)
    ap.add_argument("--primary-contrast", default=None, help="Explicit contrast key for single-cell descriptive reporting")
    ap.add_argument("--ni-margin", type=float, default=0.075, help="Non-inferiority / TOST margin (default 7.5pp)")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.analyze_only:
        rep = analyze_rq2(
            Path(args.instances_dir),
            Path(args.out_dir),
            arms_list,
            family=args.family,
            primary_contrast=args.primary_contrast,
            ni_margin=args.ni_margin,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        run_rq2(
            Path(args.instances_dir),
            Path(args.out_dir),
            arms=arms_list,
            family=args.family,
            model=args.model,
            workers=args.workers,
            max_steps=args.max_steps,
            limit=args.limit,
            cases_filter=[c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            memory_max=args.memory_max,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            system_suffix=args.system_suffix,
            schedule_seed=args.schedule_seed,
            primary_contrast=args.primary_contrast,
            ni_margin=args.ni_margin,
        )
