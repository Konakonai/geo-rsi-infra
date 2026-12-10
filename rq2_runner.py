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
    files = sorted(f for f in p.rglob("*") if f.is_file())
    print(f"=== WORKSPACE FILES ({len(files)}) ===")
    for f in files:
        print(f"  {f.relative_to(p)}  ({f.stat().st_size / 1024:.1f} KB)")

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
                    f"  {f.relative_to(p)}: shape={ds.shape} count={ds.count} dtype={ds.dtypes[0]} "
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
                    f"  {f.relative_to(p)} [layer={lname}]: features={info.get('features')} "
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
                print(f"  {f.relative_to(p)}: rows~={nlines} cols={list(df.columns)}")
            except Exception as e:
                print(f"  {f.relative_to(p)}: (parse err: {e})")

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
                            if shown >= 160:
                                print("    ... (truncated)")
                                break
                    elem.clear()
            except Exception as e:
                print(f"    XML parse error: {e}")


if __name__ == "__main__":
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
- A generic read-only inspection script is available at `/work/tools/inspect_geo.py`.
- Run `python3 /work/tools/inspect_geo.py data` to inspect raster, vector, tabular, and XML metadata files in one call.
"""

ARMS = ["a1_none", "a2_rules", "a3_rules_notrunc", "a4_tool", "a5_rules_tool"]


def make_rq2_policy(arm: str) -> AgentPolicy:
    if arm == "a1_none":
        return AgentPolicy(name=arm, system_prompt=BASE_SYSTEM_PROMPT)
    if arm == "a2_rules":
        return AgentPolicy(name=arm, system_prompt=BASE_SYSTEM_PROMPT + RULES_TEXT)
    if arm == "a3_rules_notrunc":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + RULES_TEXT + ANTI_TRUNC_RECIPE,
            obs_head=20000,
            obs_tail=20000,
        )
    if arm == "a4_tool":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + TOOL_POINTER,
            workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
        )
    if arm == "a5_rules_tool":
        return AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + TOOL_POINTER + RULES_TEXT,
            workspace_tools={"inspect_geo.py": RQ2_INSPECT_GEO_PY},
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

            if "inspect_geo.py" in low_cmd:
                invoked_tool = True
                attempted_meta_read = True
            if ".xml" in low_cmd or "metadata" in low_cmd or "mtd_" in low_cmd:
                attempted_meta_read = True
                if re.search(r"(\|\s*(head|tail)\b|\b(head|tail)\s+-[nc]?\s*\d+)", low_cmd):
                    used_self_truncation = True

            # Check if the true offset value + offset tag appeared in observation shown to the model
            low_out = out.lower()
            if ("boa_add_offset" in low_out or "offset" in low_out) and any(tok in out for tok in off_tokens):
                key_fact_in_obs = True
            if ("quantification" in low_out or "quantif" in low_out) and quant_str in out:
                quant_in_obs = True

    # Check whether final code/commands actually used the true offset (or parsed XML dynamically)
    code_blobs = list(all_cmds)
    for pyf in sorted(attempt_dir.glob("*.py")):
        code_blobs.append(pyf.read_text(encoding="utf-8", errors="ignore"))
    joined_code = "\n".join(code_blobs)
    parsed_xml_in_code = bool(
        re.search(r"(ElementTree|etree|minidom|xmltodict|BOA_ADD_OFFSET)", joined_code)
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
    used_fact_in_code = parsed_xml_in_code or used_offset_literal

    return {
        "attempted_meta_read": attempted_meta_read,
        "used_self_truncation": used_self_truncation,
        "invoked_tool": invoked_tool,
        "key_fact_in_obs": key_fact_in_obs,
        "quant_in_obs": quant_in_obs,
        "used_fact_in_code": used_fact_in_code,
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


def _compare_pair(rows_a: dict[str, dict[str, Any]], rows_b: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    """Paired comparison: arm A minus arm B on the exact same instance list."""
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
    return {
        "n": n,
        "rate_a": round(a_pass / max(n, 1), 4),
        "rate_b": round(b_pass / max(n, 1), 4),
        "diff": round((a_pass - b_pass) / max(n, 1), 4),
        "ci95": [ci_lo, ci_hi],
        "mcnemar_exact_p": round(pval, 6),
        "discordant": {"a_only": a_only, "b_only": b_only, "both_pass": both_pass, "both_fail": both_fail},
    }


def analyze_rq2(instances_dir: Path, out_dir: Path, arms: list[str]) -> dict[str, Any]:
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

            mech = annotate_trajectory(adir, meta)
            records[arm][cid] = {
                "case": cid,
                "city": meta["city"],
                "stratum": meta["stratum"],
                "offset": meta["offset"],
                "quant": meta["quant"],
                **res,
                **sc_info,
                **mech,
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
            ("both_vs_none", "a5_rules_tool", "a1_none"),
            ("rules_vs_none", "a2_rules", "a1_none"),
        ]
        for name, a, b in pair_specs:
            if a in records and b in records:
                contrasts[name] = _compare_pair(records[a], records[b], slice_ids)
        return {"n_paired": len(slice_ids), "per_arm": per_arm, "paired_contrasts": contrasts}

    overall = _summarize_slice(common_ids)
    by_stratum = {
        st: _summarize_slice([i for i in common_ids if meta_by_id[i]["stratum"] == st])
        for st in ("native_pb05", "metamorphic_probe")
    }
    by_city = {
        c: _summarize_slice([i for i in common_ids if meta_by_id[i]["city"] == c])
        for c in ("vienna", "berlin", "helsinki", "melbourne")
    }

    # Stopping rule evaluation (alpha = 0.015, primary = a4_tool - a2_rules)
    prim = overall["paired_contrasts"].get("primary_tool_vs_rules")
    verdict = "INCOMPLETE"
    if prim and prim["n"] >= 20:
        if prim["diff"] >= 0.05 and prim["mcnemar_exact_p"] <= 0.015:
            verdict = "SIGNIFICANT_TOOL_ADVANTAGE (p <= 0.015)"
        elif prim["diff"] < 0.05 and prim["ci95"][1] < 0.15:
            verdict = "STOPPING_RULE_TRIGGERED (form effect < 5pp, 95% CI excludes +15pp)"
        else:
            verdict = "INCONCLUSIVE_OR_MODEST_EFFECT"

    report = {
        "n_paired_complete": len(common_ids),
        "arms": arms,
        "verdict": verdict,
        "overall": overall,
        "by_stratum": by_stratum,
        "by_city": by_city,
    }
    (out_dir / "rq2_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "rq2_records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def run_rq2(
    instances_dir: Path,
    out_dir: Path,
    *,
    arms: list[str],
    model: str,
    workers: int,
    max_steps: int,
    limit: int | None,
    cases_filter: list[str] | None = None,
    api_base_url: str,
    api_style: str,
    memory_max: str,
) -> dict[str, Any]:
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    inst_list = manifest["instances"]
    if cases_filter:
        cset = set(cases_filter)
        inst_list = [m for m in inst_list if m["case"] in cset]
    elif limit is not None:
        inst_list = inst_list[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "instances_dir": str(instances_dir),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "n_instances": len(inst_list),
                "arms": arms,
                "model": model,
                "max_steps": max_steps,
                "workers": workers,
                "api_base_url": api_base_url,
                "api_style": api_style,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    policies = {arm: make_rq2_policy(arm) for arm in arms}
    # Interleave arms per instance so partial runs remain balanced and prefix cache stays hot per arm!
    # Group by arm first for maximum vLLM system-prompt prefix cache reuse across concurrent batches.
    jobs = [(arm, m["case"]) for arm in arms for m in inst_list]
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

    report = analyze_rq2(instances_dir, out_dir, arms)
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
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cases", default=None, help="Comma-separated subset of instance IDs")
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--api-base-url", default=API_BASE_URL)
    ap.add_argument("--api-style", default=API_STYLE)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.analyze_only:
        rep = analyze_rq2(Path(args.instances_dir), Path(args.out_dir), arms_list)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        run_rq2(
            Path(args.instances_dir),
            Path(args.out_dir),
            arms=arms_list,
            model=args.model,
            workers=args.workers,
            max_steps=args.max_steps,
            limit=args.limit,
            cases_filter=[c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            memory_max=args.memory_max,
        )
