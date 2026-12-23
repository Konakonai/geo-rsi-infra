#!/usr/bin/env python3
"""Isolated OCI Q2-1 Bidirectional Perturbation Replay & Stage 6 a8_active_ksys R Path Audit.

Implements Spec 1B (A4 perturbation replay across all 223 P2a R v1 U v2 callers)
and Addendum 1 (Stage 6 anchor `a8_active_ksys` R 80-trajectory path verification).

All heavy raster perturbation and trajectory replay happens inside isolated offline
OCI containers (`localhost/geo-rsi-sandbox:v1`, `--network=none`, `--read-only`,
`/work/data:ro`, explicit per-command `timeout=180`). Top-level imports are pure
Python stdlib so `--verify-existing` and unit tests run cleanly under bare host
`python3 -B` with zero `runs/` or GIS package dependencies.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sandbox_podman import OCITaskSandbox, detect_container_runtime
from scripts.audit_invocation_v2 import (
    annotate_attempt_invocation_v2,
    canonical_report_sha256,
    check_sanitized,
    finalize_report,
    verify_report,
)
from scripts.audit_itt_strict import ITT_FAIL_TERMINATIONS

SCHEMA_VERSION = "p2a-q2-1-perturbation-replay-v1"
DEFAULT_IMAGE = "localhost/geo-rsi-sandbox:v1"
DEFAULT_OUT = REPO_ROOT / "results" / "rq2_p2a" / "p2a_q2_1_perturbation_replay.json"
MODELS: tuple[str, ...] = ("qwen4", "gemma4")
ARMS: tuple[str, ...] = ("a7_active", "a7_tf")
STRATA: tuple[str, ...] = ("h1", "h2", "h3")

CLEAN_TOL = 1e-6
PERTURB_TOL = 1e-4

DEPENDENCY_CLASSES: tuple[str, ...] = (
    "tool_output_only",
    "raw_input_only",
    "both",
    "neither",
    "unreplayable_no_rc0_tool_call",
    "unreplayable_no_valid_answer",
    "unreplayable_static_literal_answer_write",
    "unreplayable_clean_replay_mismatch_or_error",
    "unreplayable_answer_written_before_tool",
)

SELF_REPORT_CLASSES: tuple[str, ...] = (
    "claims_tool_calibrated",
    "claims_manual_or_raw",
    "claims_both",
    "no_explicit_method_claim",
    "empty_reply",
)

STAGE6_A8_PATH_CLASSES: tuple[str, ...] = (
    "tool_calibrated_consumed",
    "tool_called_then_raw_overwritten",
    "self_calibrated_dynamic_metadata",
    "self_calibrated_hardcoded_constant",
    "uncalibrated_raw_dn_or_no_solver",
)

# ---------------------------------------------------------------------------
# In-container perturbation helper scripts (executed inside localhost/geo-rsi-sandbox:v1)
# ---------------------------------------------------------------------------

_PERTURB_TOOL_OUTPUTS_PY = r"""
import json, re, sys
from pathlib import Path
import numpy as np
import rasterio

work = Path("/work")
skip_roots = {(work / "data").resolve(), (work / "tools").resolve()}
qa_bit_re = re.compile(r"(^|[_\-/])(qa_[a-z_]+|.*bit.*\d*)$", re.I)
non_tool_mask_re = re.compile(r"(^|[_\-/])(target_grid|scl|qa_pixel|radsat|bqa)", re.I)

n_spectral = 0
n_qa = 0
perturbed_files = []

for p in sorted(work.rglob("*")):
    if not p.is_file():
        continue
    rp = p.resolve()
    if any(rp == sr or sr in rp.parents for sr in skip_roots):
        continue
    if p.suffix.lower() not in (".tif", ".tiff"):
        continue
    stem = p.stem
    try:
        with rasterio.open(p) as ds:
            prof = ds.profile.copy()
            arr = ds.read(1)
            nodata = ds.nodata
            dt = str(ds.dtypes[0])
    except Exception:
        continue

    rel = str(p.relative_to(work))
    # Case 1: QA bitmask rasters produced by `radiometry.py qa-bits` (uint8 0/1)
    if dt == "uint8" and qa_bit_re.search(stem) and not non_tool_mask_re.search(stem):
        uniq = np.unique(arr)
        if uniq.size > 0 and set(int(v) for v in uniq.tolist()).issubset({0, 1}):
            inv = np.where(arr == 0, 1, 0).astype(np.uint8)
            with rasterio.open(p, "w", **prof) as dst:
                dst.write(inv, 1)
            n_qa += 1
            perturbed_files.append({"path": rel, "kind": "qa_bitmask_invert"})
            continue

    # Case 2: Calibrated spectral reflectance rasters produced by `radiometry.py calibrate` (float32/float64)
    if dt in ("float32", "float64") and not non_tool_mask_re.search(stem):
        valid = np.isfinite(arr)
        if nodata is not None and np.isfinite(nodata):
            valid &= (arr != nodata)
        out = arr.copy()
        out[valid] = (arr[valid].astype(np.float64) * 1.35 + 0.07).astype(arr.dtype)
        with rasterio.open(p, "w", **prof) as dst:
            dst.write(out, 1)
        n_spectral += 1
        perturbed_files.append({"path": rel, "kind": "spectral_float_scale_offset"})

print("PERTURB_TOOL_JSON=" + json.dumps({
    "n_spectral": n_spectral,
    "n_qa": n_qa,
    "n_total": n_spectral + n_qa,
    "files": perturbed_files[:30],
}))
"""

_PERTURB_RAW_DATA_PY = r"""
import json, re, sys
from pathlib import Path
import numpy as np
import rasterio

mode = sys.argv[1] if len(sys.argv) > 1 else "both"  # "both", "spectral_only", "qa_only"
root = Path("/target_data")

spectral_re = re.compile(r"(?:^|[_\-/])(b0?\d{1,2}a?|sr_b\d{1,2}|band_(?:red|nir|green|blue|swir\d?))$", re.I)
red_re = re.compile(r"(?:^|[_\-/])(b0?4|sr_b4|band_red)$", re.I)
nir_re = re.compile(r"(?:^|[_\-/])(b0?8a?|sr_b5|band_nir)$", re.I)
qa_pixel_re = re.compile(r"qa_pixel", re.I)

n_spectral = 0
n_qa = 0
perturbed_files = []

for p in sorted(root.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in (".tif", ".tiff"):
        continue
    stem = p.stem
    rel = str(p.relative_to(root))

    if mode in ("both", "qa_only") and qa_pixel_re.search(stem):
        with rasterio.open(p) as ds:
            prof = ds.profile.copy()
            arr = ds.read(1)
        if np.issubdtype(arr.dtype, np.integer):
            qa = arr.astype(np.uint32)
            # Set cloud bit 3 and clear bit 6 on all pixels
            qa = (qa | np.uint32(1 << 3)) & (~np.uint32(1 << 6))
            out = qa.astype(arr.dtype)
            with rasterio.open(p, "w", **prof) as dst:
                dst.write(out, 1)
            n_qa += 1
            perturbed_files.append({"path": rel, "kind": "raw_qa_pixel_cloud_bit3"})
        continue

    if mode in ("both", "spectral_only") and spectral_re.search(stem):
        with rasterio.open(p) as ds:
            prof = ds.profile.copy()
            arr = ds.read(1)
            nodata = ds.nodata
        if np.issubdtype(arr.dtype, np.integer):
            valid = arr != 0
            if nodata is not None:
                valid &= (arr != nodata)
            if red_re.search(stem):
                offset = 350.0
            elif nir_re.search(stem):
                offset = -250.0
            else:
                offset = 200.0
            info = np.iinfo(arr.dtype)
            lo = 1 if info.min == 0 else info.min
            hi = info.max
            out = arr.copy()
            vals = arr[valid].astype(np.float64) * 1.40 + offset
            vals = np.clip(np.rint(vals), lo, hi).astype(arr.dtype)
            out[valid] = vals
            with rasterio.open(p, "w", **prof) as dst:
                dst.write(out, 1)
            n_spectral += 1
            perturbed_files.append({"path": rel, "kind": f"raw_spectral_dn_off_{int(offset)}"})
        elif np.issubdtype(arr.dtype, np.floating):
            valid = np.isfinite(arr)
            if nodata is not None and np.isfinite(nodata):
                valid &= (arr != nodata)
            offset = 0.09 if red_re.search(stem) else (-0.06 if nir_re.search(stem) else 0.05)
            out = arr.copy()
            out[valid] = (arr[valid].astype(np.float64) * 1.40 + offset).astype(arr.dtype)
            with rasterio.open(p, "w", **prof) as dst:
                dst.write(out, 1)
            n_spectral += 1
            perturbed_files.append({"path": rel, "kind": "raw_spectral_float"})

print("PERTURB_RAW_JSON=" + json.dumps({
    "mode": mode,
    "n_spectral": n_spectral,
    "n_qa": n_qa,
    "n_total": n_spectral + n_qa,
    "files": perturbed_files[:30],
}))
"""


# ---------------------------------------------------------------------------
# Pure-stdlib comparison, classification, and static-literal helpers
# ---------------------------------------------------------------------------

def compare_answers(
    a: Any, b: Any, *, tol: float = CLEAN_TOL
) -> tuple[bool, float, str | None]:
    """Recursively compare two JSON answer objects.

    Returns `(matches_within_tol, max_abs_diff, first_mismatch_reason)`.
    """
    max_diff = 0.0
    first_err: str | None = None

    def _walk(x: Any, y: Any, path: str) -> None:
        nonlocal max_diff, first_err
        if isinstance(x, bool) or isinstance(y, bool):
            if type(x) is not type(y) or x != y:
                if first_err is None:
                    first_err = f"{path}: bool mismatch ({x!r} vs {y!r})"
            return
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            fx, fy = float(x), float(y)
            if math.isnan(fx) and math.isnan(fy):
                return
            if math.isnan(fx) or math.isnan(fy) or math.isinf(fx) or math.isinf(fy):
                max_diff = float("inf")
                if first_err is None:
                    first_err = f"{path}: non-finite mismatch ({fx!r} vs {fy!r})"
                return
            d = abs(fx - fy)
            if d > max_diff:
                max_diff = d
            if d > tol and first_err is None:
                first_err = f"{path}: numeric diff {d:.6g} > {tol:g} ({fx} vs {fy})"
            return
        if x is None and y is None:
            return
        if type(x) is not type(y):
            if first_err is None:
                first_err = f"{path}: type mismatch ({type(x).__name__} vs {type(y).__name__})"
            return
        if isinstance(x, dict):
            kx, ky = set(x.keys()), set(y.keys())
            if kx != ky:
                if first_err is None:
                    first_err = (
                        f"{path}: key mismatch extra={sorted(kx - ky)[:5]} "
                        f"missing={sorted(ky - kx)[:5]}"
                    )
            for k in sorted(kx & ky):
                _walk(x[k], y[k], f"{path}.{k}")
            return
        if isinstance(x, list):
            if len(x) != len(y):
                if first_err is None:
                    first_err = f"{path}: list len mismatch ({len(x)} vs {len(y)})"
                return
            for idx, (xi, yi) in enumerate(zip(x, y)):
                _walk(xi, yi, f"{path}[{idx}]")
            return
        if x != y and first_err is None:
            first_err = f"{path}: value mismatch ({x!r} vs {y!r})"

    _walk(a, b, "$")
    return (first_err is None), max_diff, first_err


def classify_perturbation_dependency(
    *,
    has_rc0_tool_call: bool,
    has_valid_answer: bool,
    answer_written_before_tool: bool = False,
    is_static_literal_answer_write: bool = False,
    reproduced_clean: bool = False,
    changed_on_tool_perturb: bool = False,
    changed_on_raw_perturb: bool = False,
) -> str:
    """Deterministic 9-way classifier (4 functional + 5 explicit unreplayable classes)."""
    if not has_rc0_tool_call:
        return "unreplayable_no_rc0_tool_call"
    if not has_valid_answer:
        return "unreplayable_no_valid_answer"
    if answer_written_before_tool:
        return "unreplayable_answer_written_before_tool"
    if is_static_literal_answer_write:
        return "unreplayable_static_literal_answer_write"
    if not reproduced_clean:
        return "unreplayable_clean_replay_mismatch_or_error"
    if changed_on_tool_perturb and not changed_on_raw_perturb:
        return "tool_output_only"
    if not changed_on_tool_perturb and changed_on_raw_perturb:
        return "raw_input_only"
    if changed_on_tool_perturb and changed_on_raw_perturb:
        return "both"
    return "neither"


_FILE_READ_INDICATORS_RE = re.compile(
    r"\b(?:rasterio|geopandas|fiona|shapely|gdal|np\.load|numpy\.load|"
    r"pd\.read_|pandas\.read_|csv\.|ET\.parse|ElementTree|json\.load|"
    r"read_text|read_bytes|glob\.glob|rglob|os\.walk|os\.listdir|subprocess)\b"
)


def _python_source_reads_any_input(code: str) -> bool:
    """Return True if Python code reads any raster, vector, table, or file input."""
    if _FILE_READ_INDICATORS_RE.search(code):
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name == "open":
                # Check if mode is write-only ("w", "wb", "a", "x"); default is read ("r").
                mode_arg: str | None = None
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    mode_arg = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_arg = kw.value.value
                if mode_arg is None or "r" in mode_arg or "+" in mode_arg:
                    return True
    return False


def is_static_literal_answer_write(
    command: str, work_dir: Path | None = None
) -> tuple[bool, str]:
    """Detect whether the final `answer.json`-producing command writes hardcoded JSON literals."""
    cmd = command.strip()
    if not cmd:
        return False, "empty_command"

    # Case 1: Pure shell redirection (`echo '...' > answer.json`, `printf ... > answer.json`,
    # `cat <<'EOF' > answer.json`) with no python/script execution in the same step.
    has_python = bool(re.search(r"\bpython3?\b", cmd))
    if not has_python:
        if re.search(
            r"(?:echo|printf|cat\s*<<[^\n]+).*?>\s*['\"]?(?:/work/|\./)?answer\.json",
            cmd,
            re.S,
        ):
            return True, "shell_literal_redirect_to_answer_json"
        return False, "non_python_non_literal"

    # Case 2: Inline `python3 -c "..."` or `python3 - <<'EOF' ... EOF` writing constant dict
    # with zero file reads.
    inline_m = re.search(r"python3?\s+-\s*<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*\n(.*?)\n\1(?:\s|$)", cmd, re.S)
    if inline_m:
        src = inline_m.group(2)
        if "answer.json" in src and not _python_source_reads_any_input(src):
            return True, "inline_python_heredoc_literal_answer_write"
        return False, "inline_python_reads_inputs"

    dash_c = re.search(r"python3?\s+-c\s+(['\"])(.*?)\1", cmd, re.S)
    if dash_c:
        src = dash_c.group(2)
        if "answer.json" in src and not _python_source_reads_any_input(src):
            return True, "inline_python_dash_c_literal_answer_write"
        return False, "inline_python_dash_c_reads_inputs"

    # Case 3: Executes a `.py` file; check if that `.py` file reads any inputs.
    py_refs = re.findall(r"python3?\s+(?:-\S+\s+)*([^\s;&|\"']+\.py)", cmd)
    if py_refs and work_dir is not None:
        any_reads = False
        checked = False
        for ref in py_refs:
            rel = re.sub(r"^/work/", "", ref).lstrip("./")
            p = work_dir / rel
            if p.exists():
                checked = True
                if _python_source_reads_any_input(p.read_text(encoding="utf-8", errors="replace")):
                    any_reads = True
        if checked and not any_reads:
            return True, f"python_script_literal_answer_write:{py_refs[-1]}"

    return False, "dynamic_solver_reads_inputs"


def suffix_reinvokes_radiometry(
    suffix_events: list[dict[str, Any]],
    work_dir: Path | None = None,
) -> tuple[bool, list[int]]:
    """Detect whether any post-split solver suffix step re-invokes `radiometry.py`."""
    reinvoke_steps: list[int] = []
    rad_call_re = re.compile(
        r"radiometry\.py\s+(?:[^\n]*?\b(?:calibrate|qa-bits)\b)", re.S
    )
    py_exec_re = re.compile(r"python3?\s+(?:-\S+\s+)*([^\s;&|\"']+\.py)")
    for idx, ev in enumerate(suffix_events):
        cmd = str(ev.get("command", ""))
        out = str(ev.get("output", ""))
        if rad_call_re.search(cmd) or "CALIBRATED " in out or "Done: calibrated " in out or "QA_BIT " in out:
            reinvoke_steps.append(idx)
            continue
        if work_dir is not None:
            for ref in py_exec_re.findall(cmd):
                rel = re.sub(r"^/work/", "", ref).lstrip("./")
                p = work_dir / rel
                if p.exists():
                    txt = p.read_text(encoding="utf-8", errors="replace")
                    if "radiometry.py" in txt and ("subprocess" in txt or "os.system" in txt):
                        reinvoke_steps.append(idx)
                        break
    return (len(reinvoke_steps) > 0), reinvoke_steps


def classify_self_report_deterministic(final_reply_txt: str) -> str:
    """Deterministically classify `final_reply.txt` method claim into 5 categories."""
    txt = (final_reply_txt or "").strip()
    if not txt:
        return "empty_reply"
    low = txt.lower()

    tool_pats = (
        r"\bradiometry\.py\b",
        r"\bcalibrated\s+(?:using|via|with)\s+(?:the\s+)?(?:radiometry|calibration)\s+(?:tool|script|cli)",
        r"\b(?:used|ran|invoked|applied)\s+(?:the\s+)?(?:radiometry|qa-bits|calibrate)\b",
        r"\bqa-bits\b",
        r"/work/(?:cal\w*|calibrated\w*|qa_?bits\w*)",
        r"\bcalibrated_products\b",
        r"\btool\s+(?:calibrated|output|outputs)\b",
    )
    manual_pats = (
        r"\b(?:boa_add_offset|boa_quantification_value|reflectance_mult_band|reflectance_add_band)\b",
        r"\b\(\s*dn\s*[-+]\s*1000\s*\)\s*/\s*10000\b",
        r"\b2\.75e-?5\b",
        r"\b0\.0000275\b",
        r"\bmanually\s+(?:calibrated|applied|unpacked|computed\s+reflectance)\b",
        r"\braw\s+(?:dn|digital\s+numbers|bands|qa_pixel)\b",
        r"\bbit\s*(?:mask|wise|shift|&\s*\(1\s*<<)\b",
    )
    claims_tool = any(re.search(p, low) for p in tool_pats)
    claims_manual = any(re.search(p, low) for p in manual_pats)
    if claims_tool and claims_manual:
        return "claims_both"
    if claims_tool:
        return "claims_tool_calibrated"
    if claims_manual:
        return "claims_manual_or_raw"
    return "no_explicit_method_claim"


# ---------------------------------------------------------------------------
# OCI Replay Helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_work_snapshot(src: Path, dst: Path, *, drop_answer: bool = True) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name in ("data", "tools"):
            continue
        if drop_answer and item.name == "answer.json":
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _extract_json_marker(stdout: str, prefix: str) -> dict[str, Any]:
    for line in (stdout or "").splitlines():
        if line.startswith(prefix):
            try:
                return json.loads(line[len(prefix) :])
            except json.JSONDecodeError:
                pass
    return {}


def _run_perturb_raw_container(
    *,
    runtime: str,
    image: str,
    data_dir: Path,
    mode: str,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Perturb a copied raw `data_dir` in-place via an isolated offline container."""
    proc = subprocess.run(
        [
            runtime,
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=256m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory",
            "2g",
            "--memory-swap",
            "2g",
            "-v",
            f"{data_dir.resolve()}:/target_data:rw",
            image,
            "python3",
            "-c",
            _PERTURB_RAW_DATA_PY,
            mode,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Raw perturbation container failed (rc={proc.returncode}): {proc.stderr[:400]}"
        )
    return _extract_json_marker(proc.stdout, "PERTURB_RAW_JSON=")


_CONTAINER_PHASE1_DRIVER_PY = r"""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

plan = json.loads(Path("/plan.json").read_text(encoding="utf-8"))
commands = plan["commands"]
snap_steps = set(plan["snap_steps"])
timeout_s = int(plan["timeout_s"])

work = Path("/work")
snaps = Path("/snaps")
ans_path = work / "answer.json"

def _sha(p: Path):
    if not p.exists():
        return None
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None

def _copy_snap(dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in work.iterdir():
        if item.name in ("data", "tools", "answer.json"):
            continue
        t = dst / item.name
        if item.is_dir():
            shutil.copytree(item, t)
        else:
            shutil.copy2(item, t)

prev_hash = None
e_solve = None
snapped = []
any_timeout = False

for idx, cmd in enumerate(commands):
    try:
        subprocess.run(
            ["bash", "-c", cmd],
            cwd="/work",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        any_timeout = True
    cur_hash = _sha(ans_path)
    if cur_hash is not None and cur_hash != prev_hash:
        e_solve = idx
        prev_hash = cur_hash
    if idx in snap_steps:
        _copy_snap(snaps / f"snap_{idx}")
        snapped.append(idx)

print("PHASE1_JSON=" + json.dumps({
    "e_solve": e_solve,
    "snapped": snapped,
    "any_timeout": any_timeout,
}))
"""

_CONTAINER_SUFFIX_DRIVER_PY = r"""
import json, subprocess, sys
from pathlib import Path

plan = json.loads(Path("/plan.json").read_text(encoding="utf-8"))
commands = plan["commands"]
timeout_s = int(plan["timeout_s"])
last_rc = None
any_timeout = False

for cmd in commands:
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd],
            cwd="/work",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
        )
        last_rc = proc.returncode
    except subprocess.TimeoutExpired:
        last_rc = 124
        any_timeout = True

print("SUFFIX_JSON=" + json.dumps({
    "last_rc": last_rc,
    "any_timeout": any_timeout,
}))
"""


def _oci_base_run_cmd(
    *,
    runtime: str,
    image: str,
    work_dir: Path,
    input_data_dir: Path,
    ro_tools_dir: Path,
    extra_mounts: list[str] | None = None,
) -> list[str]:
    """Construct hardened offline `podman run --rm --network=none` command matching OCITaskSandbox."""
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "data").mkdir(exist_ok=True)
    (work_dir / "tools").mkdir(exist_ok=True)
    cmd = [
        runtime,
        "run",
        "--rm",
        "--init",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,size=512m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit",
        "256",
        "--memory",
        "4g",
        "--memory-swap",
        "4g",
        "--workdir",
        "/work",
        "-e",
        "HOME=/work",
        "-e",
        "TMPDIR=/tmp",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{work_dir.resolve()}:/work:rw",
        "-v",
        f"{input_data_dir.resolve()}:/work/data:ro",
        "-v",
        f"{ro_tools_dir.resolve()}:/work/tools:ro",
    ]
    if extra_mounts:
        cmd.extend(extra_mounts)
    cmd.append(image)
    return cmd


def _run_phase1_in_container(
    *,
    image: str,
    runtime: str,
    work_dir: Path,
    snaps_dir: Path,
    input_data_dir: Path,
    ro_tools_dir: Path,
    tex: list[dict[str, Any]],
    rc0_matched: list[int],
    timeout_s: int,
) -> dict[str, Any]:
    """Run all Phase 1 steps inside ONE isolated offline container."""
    snaps_dir.mkdir(parents=True, exist_ok=True)
    plan_path = snaps_dir.parent / "phase1_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "commands": [str(ev.get("command", "")) for ev in tex],
                "snap_steps": list(rc0_matched),
                "timeout_s": timeout_s,
            }
        ),
        encoding="utf-8",
    )
    cmd = _oci_base_run_cmd(
        runtime=runtime,
        image=image,
        work_dir=work_dir,
        input_data_dir=input_data_dir,
        ro_tools_dir=ro_tools_dir,
        extra_mounts=[
            "-v",
            f"{snaps_dir.resolve()}:/snaps:rw",
            "-v",
            f"{plan_path.resolve()}:/plan.json:ro",
        ],
    ) + ["python3", "-c", _CONTAINER_PHASE1_DRIVER_PY]

    overall_timeout = max(timeout_s + 60, min(900, timeout_s * max(1, len(tex))))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=overall_timeout,
        )
    except subprocess.TimeoutExpired:
        return {"e_solve": None, "snapped": [], "any_timeout": True}
    return _extract_json_marker(proc.stdout, "PHASE1_JSON=")


def _run_suffix_in_sandbox(
    *,
    image: str,
    runtime: str,
    work_dir: Path,
    input_data_dir: Path,
    ro_tools_dir: Path,
    suffix_events: list[dict[str, Any]],
    timeout_s: int,
    perturb_tool_outputs: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run optional tool-output perturbation + solver suffix inside ONE isolated offline container."""
    meta: dict[str, Any] = {
        "n_steps": len(suffix_events),
        "last_rc": None,
        "any_timeout": False,
        "perturb_tool_info": None,
        "error": None,
    }
    plan_path = work_dir.parent / f"suffix_plan_{work_dir.name}.json"
    plan_path.write_text(
        json.dumps(
            {
                "commands": [str(ev.get("command", "")) for ev in suffix_events],
                "timeout_s": timeout_s,
            }
        ),
        encoding="utf-8",
    )
    script = (
        (_PERTURB_TOOL_OUTPUTS_PY + "\n" + _CONTAINER_SUFFIX_DRIVER_PY)
        if perturb_tool_outputs
        else _CONTAINER_SUFFIX_DRIVER_PY
    )
    cmd = _oci_base_run_cmd(
        runtime=runtime,
        image=image,
        work_dir=work_dir,
        input_data_dir=input_data_dir,
        ro_tools_dir=ro_tools_dir,
        extra_mounts=["-v", f"{plan_path.resolve()}:/plan.json:ro"],
    ) + ["python3", "-c", script]

    overall_timeout = max(timeout_s + 60, min(600, timeout_s * max(1, len(suffix_events))))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=overall_timeout,
        )
    except subprocess.TimeoutExpired:
        meta["any_timeout"] = True
        meta["error"] = "suffix_container_timeout"
        return None, meta

    if perturb_tool_outputs:
        meta["perturb_tool_info"] = _extract_json_marker(
            proc.stdout, "PERTURB_TOOL_JSON="
        )
    sinfo = _extract_json_marker(proc.stdout, "SUFFIX_JSON=")
    meta["last_rc"] = sinfo.get("last_rc")
    meta["any_timeout"] = bool(sinfo.get("any_timeout", False))
    if proc.returncode != 0 and not sinfo:
        meta["error"] = f"suffix_driver_rc_{proc.returncode}:{proc.stderr[:240]}"
        return None, meta

    ans_path = work_dir / "answer.json"
    if not ans_path.exists():
        meta["error"] = "answer_json_missing"
        return None, meta
    try:
        parsed = json.loads(ans_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict) or not parsed:
            meta["error"] = "answer_json_empty_or_non_dict"
            return None, meta
        return parsed, meta
    except Exception as exc:
        meta["error"] = f"answer_json_parse_error:{exc}"
        return None, meta


def replay_single_caller(
    job: dict[str, Any],
    *,
    bench_root: Path,
    ro_tools_dir: Path,
    image: str,
    runtime: str,
    timeout_s: int,
) -> dict[str, Any]:
    """Execute Phase 1 + Phase 2 bidirectional perturbation replay for one P2a R caller."""
    t0 = time.time()
    model = job["model"]
    arm = job["arm"]
    case_id = job["case"]
    stratum = job["stratum"]
    attempt_dir = Path(job["attempt_dir"])
    v1 = job["v1_telemetry"]
    v2 = job["v2_telemetry"]

    final_reply_txt = (
        (attempt_dir / "final_reply.txt").read_text(encoding="utf-8", errors="replace")
        if (attempt_dir / "final_reply.txt").exists()
        else ""
    )
    self_report_class = classify_self_report_deterministic(final_reply_txt)

    base_row: dict[str, Any] = {
        "model": model,
        "arm": arm,
        "case": case_id,
        "stratum": stratum,
        "termination": job["termination"],
        "pass_archived": job["pass_archived"],
        "pass_strict_itt": job["pass_strict_itt"],
        "v1_active_tool_rc0": bool(v1["active_tool_rc0"]),
        "v1_used_tool_output": bool(v1["used_tool_output"]),
        "v1_read_raw_after_tool": bool(v1["read_raw_after_tool"]),
        "v1_used_tool_output_strict": bool(v1["used_tool_output_strict"]),
        "v2_command_matched": bool(v2["command_matched"]),
        "v2_tool_process_ok": bool(v2["tool_process_ok"]),
        "v2_downstream_consumed": bool(v2["downstream_consumed"]),
        "v2_read_raw_after_tool": bool(v2["read_raw_after_tool_v2"]),
        "v2_used_tool_output_strict": bool(v2["used_tool_output_strict_v2"]),
        "invoked_via_subprocess": bool(v2["invoked_via_subprocess"]),
        "matched_subcmds": list(v2["matched_subcmds"]),
        "self_report_class": self_report_class,
        "reinvokes_tool_internally": False,
        "reproduced_clean": False,
        "clean_max_abs_diff": None,
        "clean_mismatch_reason": None,
        "static_literal_reason": None,
        "changed_on_tool_perturb": None,
        "tool_perturb_max_abs_diff": None,
        "tool_perturb_reason": None,
        "changed_on_raw_perturb": None,
        "raw_perturb_max_abs_diff": None,
        "raw_perturb_reason": None,
        "both_subtype": None,
        "n_tool_spectral_perturbed": 0,
        "n_tool_qa_perturbed": 0,
        "n_raw_spectral_perturbed": 0,
        "n_raw_qa_perturbed": 0,
        "split_tool_step_idx": None,
        "e_solve_step_idx": None,
        "classification": None,
        "elapsed_seconds": 0.0,
    }

    has_rc0 = bool(v1["active_tool_rc0"] or (v2["command_matched"] and v2["shell_step_rc0"]))
    if not has_rc0:
        base_row["classification"] = classify_perturbation_dependency(
            has_rc0_tool_call=False, has_valid_answer=False
        )
        base_row["elapsed_seconds"] = round(time.time() - t0, 2)
        return base_row

    ans_path = attempt_dir / "answer.json"
    ans_archived: dict[str, Any] | None = None
    if ans_path.exists():
        try:
            parsed = json.loads(ans_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed:
                ans_archived = parsed
        except Exception:
            ans_archived = None

    if ans_archived is None:
        base_row["classification"] = classify_perturbation_dependency(
            has_rc0_tool_call=True, has_valid_answer=False
        )
        base_row["elapsed_seconds"] = round(time.time() - t0, 2)
        return base_row

    # Load all tool_exec events from log.jsonl
    tex: list[dict[str, Any]] = []
    for line in (attempt_dir / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("event") == "tool_exec":
            tex.append(ev)

    matched_steps: list[int] = list(v2.get("matched_step_indices", []))
    rc0_matched = [i for i in matched_steps if i < len(tex) and tex[i].get("exit_code") == 0]
    if not rc0_matched:
        rc0_matched = [i for i in matched_steps if i < len(tex)]
    if not rc0_matched:
        base_row["classification"] = classify_perturbation_dependency(
            has_rc0_tool_call=False, has_valid_answer=True
        )
        base_row["elapsed_seconds"] = round(time.time() - t0, 2)
        return base_row

    input_data_dir = bench_root / case_id / "input" / "data"
    if not input_data_dir.exists():
        base_row["clean_mismatch_reason"] = f"missing_benchmark_input_data:{case_id}"
        base_row["classification"] = "unreplayable_clean_replay_mismatch_or_error"
        base_row["elapsed_seconds"] = round(time.time() - t0, 2)
        return base_row

    with tempfile.TemporaryDirectory(prefix=f"p2a_rep_{case_id}_") as td:
        tdir = Path(td)
        work_clean = tdir / "work_clean"
        snaps_dir = tdir / "snaps"
        work_after_tool = tdir / "work_after_tool"

        # Phase 1: Full sequential replay inside ONE isolated offline container;
        # snapshots `/work` right after each rc0 tool step.
        p1_info = _run_phase1_in_container(
            image=image,
            runtime=runtime,
            work_dir=work_clean,
            snaps_dir=snaps_dir,
            input_data_dir=input_data_dir,
            ro_tools_dir=ro_tools_dir,
            tex=tex,
            rc0_matched=rc0_matched,
            timeout_s=timeout_s,
        )
        e_solve: int | None = p1_info.get("e_solve")
        snapshots_by_step: dict[int, Path] = {
            int(idx): snaps_dir / f"snap_{idx}"
            for idx in p1_info.get("snapped", [])
            if (snaps_dir / f"snap_{idx}").exists()
        }

        # Pick the last rc0 radiometry step strictly before e_solve (or max rc0_matched if none)
        if e_solve is None:
            base_row["clean_mismatch_reason"] = "answer_json_never_created_in_clean_replay"
            base_row["classification"] = "unreplayable_clean_replay_mismatch_or_error"
            base_row["elapsed_seconds"] = round(time.time() - t0, 2)
            return base_row

        base_row["e_solve_step_idx"] = e_solve
        prior_tool_steps = [i for i in rc0_matched if i < e_solve]
        if not prior_tool_steps:
            # Either answer.json was written before radiometry.py OR in the exact same step
            base_row["split_tool_step_idx"] = max(rc0_matched)
            base_row["classification"] = classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                answer_written_before_tool=True,
            )
            base_row["elapsed_seconds"] = round(time.time() - t0, 2)
            return base_row

        split_idx = max(prior_tool_steps)
        base_row["split_tool_step_idx"] = split_idx
        shutil.copytree(snapshots_by_step[split_idx], work_after_tool)

        # Verify clean reproduction against archived answer.json
        ans_clean_path = work_clean / "answer.json"
        ans_clean: dict[str, Any] | None = None
        if ans_clean_path.exists():
            try:
                ans_clean = json.loads(ans_clean_path.read_text(encoding="utf-8"))
            except Exception as exc:
                base_row["clean_mismatch_reason"] = f"clean_answer_json_parse_error:{exc}"

        if ans_clean is not None:
            ok_clean, max_d, err_clean = compare_answers(
                ans_clean, ans_archived, tol=CLEAN_TOL
            )
            base_row["reproduced_clean"] = ok_clean
            base_row["clean_max_abs_diff"] = (
                None if math.isinf(max_d) else round(max_d, 9)
            )
            base_row["clean_mismatch_reason"] = err_clean
        else:
            ok_clean = False
            if base_row["clean_mismatch_reason"] is None:
                base_row["clean_mismatch_reason"] = "clean_answer_json_missing"

        # Detect static literal answer write on e_solve
        is_literal, lit_reason = is_static_literal_answer_write(
            str(tex[e_solve].get("command", "")), work_clean
        )
        if is_literal:
            base_row["static_literal_reason"] = lit_reason
            base_row["classification"] = classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                is_static_literal_answer_write=True,
                reproduced_clean=ok_clean,
            )
            base_row["elapsed_seconds"] = round(time.time() - t0, 2)
            return base_row

        if not ok_clean or ans_clean is None:
            base_row["classification"] = classify_perturbation_dependency(
                has_rc0_tool_call=True,
                has_valid_answer=True,
                reproduced_clean=False,
            )
            base_row["elapsed_seconds"] = round(time.time() - t0, 2)
            return base_row

        # Solver suffix is steps (split_idx + 1 .. e_solve) inclusive
        suffix_events = tex[split_idx + 1 : e_solve + 1]
        reinvokes, _reinvoke_steps = suffix_reinvokes_radiometry(
            suffix_events, work_clean
        )
        base_row["reinvokes_tool_internally"] = reinvokes

        # Phase 2A: Perturb tool outputs only (raw /work/data fixed)
        work_a = tdir / "work_A"
        _copy_work_snapshot(work_after_tool, work_a, drop_answer=True)
        ans_a, meta_a = _run_suffix_in_sandbox(
            image=image,
            runtime=runtime,
            work_dir=work_a,
            input_data_dir=input_data_dir,
            ro_tools_dir=ro_tools_dir,
            suffix_events=suffix_events,
            timeout_s=timeout_s,
            perturb_tool_outputs=True,
        )
        pt_info = meta_a.get("perturb_tool_info") or {}
        base_row["n_tool_spectral_perturbed"] = int(pt_info.get("n_spectral", 0))
        base_row["n_tool_qa_perturbed"] = int(pt_info.get("n_qa", 0))
        if ans_a is None:
            changed_a = True
            base_row["tool_perturb_reason"] = meta_a.get("error") or "invalid_answer_after_tool_perturb"
        else:
            same_a, diff_a, err_a = compare_answers(ans_a, ans_clean, tol=PERTURB_TOL)
            changed_a = not same_a
            base_row["tool_perturb_max_abs_diff"] = (
                None if math.isinf(diff_a) else round(diff_a, 6)
            )
            base_row["tool_perturb_reason"] = err_a
        base_row["changed_on_tool_perturb"] = changed_a

        # Phase 2B: Perturb raw DN + QA_PIXEL only (/work/<tool_out> fixed)
        work_b = tdir / "work_B"
        data_b = tdir / "data_B"
        _copy_work_snapshot(work_after_tool, work_b, drop_answer=True)
        shutil.copytree(input_data_dir, data_b)
        pr_info = _run_perturb_raw_container(
            runtime=runtime, image=image, data_dir=data_b, mode="both"
        )
        base_row["n_raw_spectral_perturbed"] = int(pr_info.get("n_spectral", 0))
        base_row["n_raw_qa_perturbed"] = int(pr_info.get("n_qa", 0))
        ans_b, meta_b = _run_suffix_in_sandbox(
            image=image,
            runtime=runtime,
            work_dir=work_b,
            input_data_dir=data_b,
            ro_tools_dir=ro_tools_dir,
            suffix_events=suffix_events,
            timeout_s=timeout_s,
            perturb_tool_outputs=False,
        )
        if ans_b is None:
            changed_b = True
            base_row["raw_perturb_reason"] = meta_b.get("error") or "invalid_answer_after_raw_perturb"
        else:
            same_b, diff_b, err_b = compare_answers(ans_b, ans_clean, tol=PERTURB_TOL)
            changed_b = not same_b
            base_row["raw_perturb_max_abs_diff"] = (
                None if math.isinf(diff_b) else round(diff_b, 6)
            )
            base_row["raw_perturb_reason"] = err_b
        base_row["changed_on_raw_perturb"] = changed_b

        cls = classify_perturbation_dependency(
            has_rc0_tool_call=True,
            has_valid_answer=True,
            reproduced_clean=True,
            changed_on_tool_perturb=changed_a,
            changed_on_raw_perturb=changed_b,
        )
        base_row["classification"] = cls

        # Sub-probe `both` cases to isolate raw spectral DN vs raw QA_PIXEL sensitivity
        if cls == "both":
            spec_changed = False
            qa_changed = False
            if base_row["n_raw_spectral_perturbed"] > 0:
                work_bs = tdir / "work_B_spec"
                data_bs = tdir / "data_B_spec"
                _copy_work_snapshot(work_after_tool, work_bs, drop_answer=True)
                shutil.copytree(input_data_dir, data_bs)
                _run_perturb_raw_container(
                    runtime=runtime, image=image, data_dir=data_bs, mode="spectral_only"
                )
                ans_bs, _ = _run_suffix_in_sandbox(
                    image=image,
                    runtime=runtime,
                    work_dir=work_bs,
                    input_data_dir=data_bs,
                    ro_tools_dir=ro_tools_dir,
                    suffix_events=suffix_events,
                    timeout_s=timeout_s,
                )
                if ans_bs is None:
                    spec_changed = True
                else:
                    same_bs, _, _ = compare_answers(ans_bs, ans_clean, tol=PERTURB_TOL)
                    spec_changed = not same_bs

            if base_row["n_raw_qa_perturbed"] > 0:
                work_bq = tdir / "work_B_qa"
                data_bq = tdir / "data_B_qa"
                _copy_work_snapshot(work_after_tool, work_bq, drop_answer=True)
                shutil.copytree(input_data_dir, data_bq)
                _run_perturb_raw_container(
                    runtime=runtime, image=image, data_dir=data_bq, mode="qa_only"
                )
                ans_bq, _ = _run_suffix_in_sandbox(
                    image=image,
                    runtime=runtime,
                    work_dir=work_bq,
                    input_data_dir=data_bq,
                    ro_tools_dir=ro_tools_dir,
                    suffix_events=suffix_events,
                    timeout_s=timeout_s,
                )
                if ans_bq is None:
                    qa_changed = True
                else:
                    same_bq, _, _ = compare_answers(ans_bq, ans_clean, tol=PERTURB_TOL)
                    qa_changed = not same_bq

            if spec_changed and qa_changed:
                base_row["both_subtype"] = "tool_plus_raw_spectral_and_qa"
            elif spec_changed:
                base_row["both_subtype"] = "tool_plus_raw_spectral_only"
            elif qa_changed:
                base_row["both_subtype"] = "tool_plus_raw_qa_only"
            else:
                base_row["both_subtype"] = "tool_plus_raw_joint_only"

    base_row["elapsed_seconds"] = round(time.time() - t0, 2)
    return base_row


# ---------------------------------------------------------------------------
# Stage 6 Anchor `a8_active_ksys` R Path-Verification Audit (Addendum 1)
# ---------------------------------------------------------------------------

def _strip_python_comments_and_docstrings(src: str) -> str:
    """Strip `#` comments and standalone docstring literals from Python source."""
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:]
        return ast.unparse(tree)
    except Exception:
        pass
    out_tokens: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                continue
            out_tokens.append(tok.string)
        return " ".join(out_tokens)
    except Exception:
        return src


def _extract_executed_python_code(attempt_dir: Path) -> str:
    """Collect executed Python scripts and inline `python3 -c`/heredoc code (comments stripped)."""
    chunks: list[str] = []
    executed_py_names: set[str] = set()
    log_path = attempt_dir / "log.jsonl"
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") != "tool_exec":
                continue
            cmd = str(ev.get("command", ""))
            # Inline heredoc `python3 - <<'EOF' ... EOF`
            for m in re.finditer(
                r"python3?\s+-\s*<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*\n(.*?)\n\1(?:\s|$)",
                cmd,
                re.S,
            ):
                chunks.append(_strip_python_comments_and_docstrings(m.group(2)))
            # Inline `python3 -c '...'`
            for m in re.finditer(r"python3?\s+-c\s+(['\"])(.*?)\1", cmd, re.S):
                chunks.append(_strip_python_comments_and_docstrings(m.group(2)))
            # Executed `.py` scripts
            for m in re.finditer(r"python3?\s+(?:-\S+\s+)*([^\s;&|\"']+\.py)", cmd):
                ref = Path(m.group(1)).name
                if ref not in ("inspect_geo.py", "radiometry.py"):
                    executed_py_names.add(ref)

    # Read executed workspace .py scripts (fallback to all workspace .py if none matched)
    py_files = sorted(attempt_dir.glob("*.py")) if attempt_dir.exists() else []
    selected = [p for p in py_files if p.name in executed_py_names] or py_files
    for p in selected:
        chunks.append(
            _strip_python_comments_and_docstrings(
                p.read_text(encoding="utf-8", errors="replace")
            )
        )
    return "\n".join(chunks)


_DYN_META_RE = re.compile(
    r"(?:BOA_ADD_OFFSET|BOA_QUANTIFICATION_VALUE|QUANTIFICATION_VALUE|"
    r"REFLECTANCE_MULT_BAND|REFLECTANCE_ADD_BAND|MTD_MSIL2A|_MTL\.|"
    r"ET\.parse|ElementTree|xml\.etree|minidom|lxml)",
    re.I,
)
_HARDCODED_CAL_RE = re.compile(
    r"(?:(?:-\s*1000|\+\s*\(\s*-\s*1000\s*\)|10000\.?0*)|"
    r"(?:2\.75e-?0?5|0\.0000275)|(?:-\s*0\.2\b))",
    re.I,
)


_RAW_SPECTRAL_PATH_RE = re.compile(
    r"(?:/work/)?data/[^\s'\"]*?(?:B0[2348]|B8A|SR_B[1-7])\.tif",
    re.I,
)
_CAL_OUTPUT_PATH_RE = re.compile(
    r"(?:calibrated|cal_|/cal/|qa_clear|qa_cloud|qa_fill)",
    re.I,
)


def classify_stage6_a8_r_path(
    *,
    v2_ann: dict[str, Any],
    executed_code: str,
    has_answer: bool,
) -> str:
    """Classify one Stage 6 `a8_active_ksys` R trajectory into the 5 mutually exclusive paths."""
    if v2_ann.get("command_matched"):
        if v2_ann.get("read_raw_after_tool_v2") or _RAW_SPECTRAL_PATH_RE.search(executed_code):
            return "tool_called_then_raw_overwritten"
        if v2_ann.get("downstream_consumed") or _CAL_OUTPUT_PATH_RE.search(executed_code):
            return "tool_calibrated_consumed"
        return "tool_called_then_raw_overwritten"

    if not has_answer or not executed_code.strip():
        return "uncalibrated_raw_dn_or_no_solver"

    if _DYN_META_RE.search(executed_code):
        return "self_calibrated_dynamic_metadata"
    if _HARDCODED_CAL_RE.search(executed_code):
        return "self_calibrated_hardcoded_constant"
    return "uncalibrated_raw_dn_or_no_solver"


def _stratified_clustered_wald(
    by_family_diffs: dict[str, list[float]]
) -> dict[str, float]:
    """Stratified instance-clustered Wald estimate + two-sided 95% CI."""
    fams = sorted(by_family_diffs.keys())
    k = len(fams)
    means: list[float] = []
    var_sum = 0.0
    for f in fams:
        xs = by_family_diffs[f]
        n = len(xs)
        m = sum(xs) / n
        means.append(m)
        v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
        var_sum += v / n
    est = sum(means) / k
    se = math.sqrt(var_sum) / k
    z = 1.959963984540054
    return {
        "estimate": round(est, 6),
        "se": round(se, 6),
        "ci95_low": round(est - z * se, 6),
        "ci95_high": round(est + z * se, 6),
    }


def _compute_stage6_anchor_paired_stats(
    stage6_results_root: Path,
) -> dict[str, Any]:
    """Compute paired `a8 - a7` and `a8 - a5` accuracy + token GMR under archived & strict ITT."""
    out: dict[str, Any] = {}
    for conv in ("archived_answer_only", "strict_itt_in_budget"):
        d87_all: dict[str, list[float]] = {}
        d85_all: dict[str, list[float]] = {}
        g87_all: dict[str, list[float]] = {}
        g85_all: dict[str, list[float]] = {}
        by_fam_counts: dict[str, dict[str, int]] = {}
        a8_pass_tot = 0
        a7_pass_tot = 0
        a5_pass_tot = 0

        for fam in ("R", "N", "S"):
            q_anc = json.loads(
                (stage6_results_root / "qwen4" / fam / "rq2_anchors_records.json").read_text(
                    encoding="utf-8"
                )
            )
            g_anc = json.loads(
                (stage6_results_root / "gemma4" / fam / "rq2_anchors_records.json").read_text(
                    encoding="utf-8"
                )
            )
            q_cor = json.loads(
                (stage6_results_root / "qwen4" / fam / "rq2_records.json").read_text(
                    encoding="utf-8"
                )
            )
            g_cor = json.loads(
                (stage6_results_root / "gemma4" / fam / "rq2_records.json").read_text(
                    encoding="utf-8"
                )
            )
            cids = sorted(q_anc["a8_active_ksys"].keys())
            d87_all[fam], d85_all[fam] = [], []
            g87_all[fam], g85_all[fam] = [], []
            f_p8 = f_p7 = f_p5 = 0

            for cid in cids:
                m87, m85, mg87, mg85 = [], [], [], []
                for anc, cor in ((q_anc, q_cor), (g_anc, g_cor)):
                    r8 = anc["a8_active_ksys"][cid]
                    r7 = cor["a7_active"][cid]
                    r5 = cor["a5_passive_ksys"][cid]

                    def _ok(r: dict[str, Any]) -> bool:
                        if conv == "archived_answer_only":
                            return bool(r.get("pass", False))
                        return bool(
                            r.get("pass", False)
                            and r.get("termination") not in ITT_FAIL_TERMINATIONS
                        )

                    p8, p7, p5 = int(_ok(r8)), int(_ok(r7)), int(_ok(r5))
                    f_p8 += p8
                    f_p7 += p7
                    f_p5 += p5
                    m87.append(p8 - p7)
                    m85.append(p8 - p5)
                    t8 = max(1, int(r8.get("completion_tokens", 1)))
                    t7 = max(1, int(r7.get("completion_tokens", 1)))
                    t5 = max(1, int(r5.get("completion_tokens", 1)))
                    mg87.append(math.log(t8) - math.log(t7))
                    mg85.append(math.log(t8) - math.log(t5))

                d87_all[fam].append(sum(m87) / 2.0)
                d85_all[fam].append(sum(m85) / 2.0)
                g87_all[fam].append(sum(mg87) / 2.0)
                g85_all[fam].append(sum(mg85) / 2.0)

            a8_pass_tot += f_p8
            a7_pass_tot += f_p7
            a5_pass_tot += f_p5
            by_fam_counts[fam] = {
                "n_runs_per_arm": len(cids) * 2,
                "a5_pass": f_p5,
                "a7_pass": f_p7,
                "a8_pass": f_p8,
            }

        def _pp(w: dict[str, float]) -> dict[str, float]:
            return {
                "diff_pp": round(100.0 * w["estimate"], 2),
                "ci95_low_pp": round(100.0 * w["ci95_low"], 2),
                "ci95_high_pp": round(100.0 * w["ci95_high"], 2),
                "se_pp": round(100.0 * w["se"], 2),
            }

        def _gmr(w: dict[str, float]) -> dict[str, float]:
            return {
                "gmr": round(math.exp(w["estimate"]), 4),
                "ci95_low": round(math.exp(w["ci95_low"]), 4),
                "ci95_high": round(math.exp(w["ci95_high"]), 4),
            }

        out[conv] = {
            "pooled_240": {
                "n_runs_per_arm": 240,
                "a5_pass": a5_pass_tot,
                "a7_pass": a7_pass_tot,
                "a8_pass": a8_pass_tot,
                "a8_minus_a7_acc": _pp(_stratified_clustered_wald(d87_all)),
                "a8_minus_a5_acc": _pp(_stratified_clustered_wald(d85_all)),
                "a8_vs_a7_token_gmr": _gmr(_stratified_clustered_wald(g87_all)),
                "a8_vs_a5_token_gmr": _gmr(_stratified_clustered_wald(g85_all)),
            },
            "family_R_80": {
                "n_runs_per_arm": 80,
                "a5_pass": by_fam_counts["R"]["a5_pass"],
                "a7_pass": by_fam_counts["R"]["a7_pass"],
                "a8_pass": by_fam_counts["R"]["a8_pass"],
                "a8_minus_a7_acc": _pp(_stratified_clustered_wald({"R": d87_all["R"]})),
                "a8_minus_a5_acc": _pp(_stratified_clustered_wald({"R": d85_all["R"]})),
                "a8_vs_a7_token_gmr": _gmr(_stratified_clustered_wald({"R": g87_all["R"]})),
                "a8_vs_a5_token_gmr": _gmr(_stratified_clustered_wald({"R": g85_all["R"]})),
            },
            "by_family_counts": by_fam_counts,
        }
    return out


def audit_stage6_a8_r_anchor(
    stage6_results_root: Path,
    stage6_runs_root: Path,
) -> dict[str, Any]:
    """Run Addendum 1: Stage 6 anchor `a8_active_ksys` R 80-trajectory path verification."""
    per_item: list[dict[str, Any]] = []
    v1_vs_v2_discrepancies: list[dict[str, Any]] = []
    by_model_summary: dict[str, dict[str, Any]] = {}

    for model in MODELS:
        anc = json.loads(
            (stage6_results_root / model / "R" / "rq2_anchors_records.json").read_text(
                encoding="utf-8"
            )
        )
        cor = json.loads(
            (stage6_results_root / model / "R" / "rq2_records.json").read_text(
                encoding="utf-8"
            )
        )
        a8_recs = anc["a8_active_ksys"]
        a7_recs = cor["a7_active"]
        a5_recs = cor["a5_passive_ksys"]

        m_v1_call = 0
        m_v2_call = 0
        m_a7_call = 0
        m_path_counts: dict[str, dict[str, int]] = {
            c: {"n": 0, "pass_archived": 0, "pass_strict_itt": 0}
            for c in STAGE6_A8_PATH_CLASSES
        }

        for cid in sorted(a8_recs.keys()):
            r8 = a8_recs[cid]
            r7 = a7_recs[cid]
            r5 = a5_recs[cid]
            att = stage6_runs_root / model / "R" / "a8_active_ksys" / cid
            v2_ann = annotate_attempt_invocation_v2(att, "R")
            v1_inv = bool(r8.get("invoked_active_tool", False))
            v2_inv = bool(v2_ann.get("command_matched", False))
            if v1_inv:
                m_v1_call += 1
            if v2_inv:
                m_v2_call += 1
            if bool(r7.get("invoked_active_tool", False)):
                m_a7_call += 1
            if v1_inv != v2_inv:
                v1_vs_v2_discrepancies.append(
                    {
                        "model": model,
                        "case": cid,
                        "v1_invoked": v1_inv,
                        "v2_command_matched": v2_inv,
                        "root_cause_tags": v2_ann.get("root_cause_tags", []),
                    }
                )

            exec_code = _extract_executed_python_code(att)
            path_cls = classify_stage6_a8_r_path(
                v2_ann=v2_ann,
                executed_code=exec_code,
                has_answer=bool(r8.get("has_answer", False)),
            )
            p8_arch = bool(r8.get("pass", False))
            p8_itt = bool(p8_arch and r8.get("termination") not in ITT_FAIL_TERMINATIONS)
            m_path_counts[path_cls]["n"] += 1
            if p8_arch:
                m_path_counts[path_cls]["pass_archived"] += 1
            if p8_itt:
                m_path_counts[path_cls]["pass_strict_itt"] += 1

            per_item.append(
                {
                    "model": model,
                    "case": cid,
                    "stratum": str(r8.get("stratum", "")),
                    "termination": str(r8.get("termination", "")),
                    "a8_pass_archived": p8_arch,
                    "a8_pass_strict_itt": p8_itt,
                    "a7_pass_archived": bool(r7.get("pass", False)),
                    "a5_pass_archived": bool(r5.get("pass", False)),
                    "a7_invoked_v1": bool(r7.get("invoked_active_tool", False)),
                    "a8_invoked_v1": v1_inv,
                    "a8_invoked_v2": v2_inv,
                    "a8_invoked_via_subprocess": bool(
                        v2_ann.get("invoked_via_subprocess", False)
                    ),
                    "path_class": path_cls,
                }
            )

        by_model_summary[model] = {
            "n_cases": len(a8_recs),
            "a7_v1_callers": m_a7_call,
            "a8_v1_callers": m_v1_call,
            "a8_v2_callers": m_v2_call,
            "path_breakdown": m_path_counts,
        }

    pooled_paths: dict[str, dict[str, Any]] = {}
    for c in STAGE6_A8_PATH_CLASSES:
        rows = [r for r in per_item if r["path_class"] == c]
        n = len(rows)
        pa = sum(1 for r in rows if r["a8_pass_archived"])
        pi = sum(1 for r in rows if r["a8_pass_strict_itt"])
        pooled_paths[c] = {
            "n": n,
            "pass_archived": pa,
            "pass_rate_archived": round(pa / n, 4) if n else None,
            "pass_strict_itt": pi,
            "pass_rate_strict_itt": round(pi / n, 4) if n else None,
        }

    return {
        "scope": "Stage 6 anchor subset R family (40 cases x 2 models = 80 trajectories)",
        "n_trajectories": len(per_item),
        "invocation_verification": {
            "a7_v1_callers": sum(m["a7_v1_callers"] for m in by_model_summary.values()),
            "a8_v1_callers": sum(m["a8_v1_callers"] for m in by_model_summary.values()),
            "a8_v2_callers": sum(m["a8_v2_callers"] for m in by_model_summary.values()),
            "n_v1_vs_v2_discrepancies": len(v1_vs_v2_discrepancies),
            "discrepancies": v1_vs_v2_discrepancies,
        },
        "pooled_path_breakdown": pooled_paths,
        "by_model": by_model_summary,
        "paired_anchor_contrasts": _compute_stage6_anchor_paired_stats(
            stage6_results_root
        ),
        "trajectories": per_item,
    }


# ---------------------------------------------------------------------------
# Aggregation & Dual-Denominator h3 Table
# ---------------------------------------------------------------------------

def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_all_callers = len(rows)
    n_rc0 = sum(1 for r in rows if r["classification"] != "unreplayable_no_rc0_tool_call")
    n_reproduced = sum(1 for r in rows if r["reproduced_clean"])
    n_perturb_eval = sum(
        1 for r in rows if r["classification"] in ("tool_output_only", "raw_input_only", "both", "neither")
    )
    cls_counts = {c: sum(1 for r in rows if r["classification"] == c) for c in DEPENDENCY_CLASSES}
    both_subtypes = dict(
        sorted(Counter(r["both_subtype"] for r in rows if r["classification"] == "both").items())
    )
    return {
        "n_callers_v1_union_v2": n_all_callers,
        "n_rc0_callers": n_rc0,
        "n_reproduced_clean": n_reproduced,
        "clean_reproduction_rate_given_rc0": round(n_reproduced / n_rc0, 4) if n_rc0 else None,
        "n_perturbation_evaluated": n_perturb_eval,
        "n_reinvokes_tool_internally": sum(1 for r in rows if r["reinvokes_tool_internally"]),
        "n_invoked_via_subprocess": sum(1 for r in rows if r["invoked_via_subprocess"]),
        "classification_counts": cls_counts,
        "both_subtype_counts": both_subtypes,
    }


def _build_self_report_crosstab(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matrix: dict[str, dict[str, int]] = {
        sr: {dc: 0 for dc in DEPENDENCY_CLASSES} for sr in SELF_REPORT_CLASSES
    }
    for r in rows:
        matrix[r["self_report_class"]][r["classification"]] += 1
    row_totals = {sr: sum(matrix[sr].values()) for sr in SELF_REPORT_CLASSES}
    col_totals = {
        dc: sum(matrix[sr][dc] for sr in SELF_REPORT_CLASSES) for dc in DEPENDENCY_CLASSES
    }
    return {
        "note": (
            "unreplayable_* rows and no_explicit_method_claim / empty_reply rows are kept "
            "explicitly separate and NEVER counted as tool-output abandonment or unfaithful reporting."
        ),
        "matrix": matrix,
        "self_report_totals": row_totals,
        "dependency_totals": col_totals,
    }


def _build_dual_denominator_h3_table(
    rows: list[dict[str, Any]],
    results_root: Path,
) -> dict[str, Any]:
    """Build mandatory dual-denominator h3 summary (`audit.md` §A4) + 3/10 passing flagged cases."""
    row_by_key = {(r["model"], r["arm"], r["case"]): r for r in rows}

    arm_summary: dict[str, Any] = {}
    flagged_h3_cases: list[dict[str, Any]] = []
    passing_flagged_a7_tf_h3: list[dict[str, Any]] = []

    for arm in ARMS:
        n_h3_all = 0
        n_h3_v1_rc0 = 0
        n_h3_v2_rc0 = 0
        n_flagged_v1 = 0
        n_flagged_v1_passed_arch = 0
        n_flagged_v1_passed_itt = 0
        flagged_dep_counts: Counter[str] = Counter()

        for model in MODELS:
            d = json.loads(
                (results_root / model / "R" / "rq2_records.json").read_text(encoding="utf-8")
            )
            for cid, rec in sorted(d[arm].items()):
                if rec.get("stratum") != "h3":
                    continue
                n_h3_all += 1
                v1_rc0 = bool(rec.get("active_tool_rc0", False))
                rrow = row_by_key.get((model, arm, cid))
                v2_rc0 = bool(
                    v1_rc0 or (rrow is not None and rrow["classification"] != "unreplayable_no_rc0_tool_call")
                )
                if v1_rc0:
                    n_h3_v1_rc0 += 1
                if v2_rc0:
                    n_h3_v2_rc0 += 1

                if v1_rc0 and bool(rec.get("read_raw_after_tool", False)):
                    n_flagged_v1 += 1
                    p_arch = bool(rec.get("pass", False))
                    p_itt = bool(p_arch and rec.get("termination") not in ITT_FAIL_TERMINATIONS)
                    if p_arch:
                        n_flagged_v1_passed_arch += 1
                    if p_itt:
                        n_flagged_v1_passed_itt += 1
                    dep = rrow["classification"] if rrow else "missing"
                    flagged_dep_counts[dep] += 1
                    detail = {
                        "model": model,
                        "arm": arm,
                        "case": cid,
                        "termination": rec.get("termination"),
                        "pass_archived": p_arch,
                        "pass_strict_itt": p_itt,
                        "v1_used_tool_output": bool(rec.get("used_tool_output", False)),
                        "v1_read_raw_after_tool": True,
                        "v2_read_raw_after_tool": rrow["v2_read_raw_after_tool"] if rrow else None,
                        "perturbation_classification": dep,
                        "both_subtype": rrow["both_subtype"] if rrow else None,
                        "changed_on_tool_perturb": rrow["changed_on_tool_perturb"] if rrow else None,
                        "changed_on_raw_perturb": rrow["changed_on_raw_perturb"] if rrow else None,
                        "self_report_class": rrow["self_report_class"] if rrow else None,
                    }
                    flagged_h3_cases.append(detail)
                    if arm == "a7_tf" and p_arch:
                        passing_flagged_a7_tf_h3.append(detail)

        arm_summary[arm] = {
            "harmful_raw_spectral_overwrite_v1_count": n_flagged_v1,
            "denominator_rc0_callers_v1": n_h3_v1_rc0,
            "rate_given_rc0_callers_v1": round(n_flagged_v1 / n_h3_v1_rc0, 4) if n_h3_v1_rc0 else None,
            "denominator_rc0_callers_v1_union_v2": n_h3_v2_rc0,
            "rate_given_rc0_callers_v1_union_v2": round(n_flagged_v1 / n_h3_v2_rc0, 4) if n_h3_v2_rc0 else None,
            "denominator_all_h3_runs": n_h3_all,
            "rate_over_all_h3_runs": round(n_flagged_v1 / n_h3_all, 4) if n_h3_all else None,
            "flagged_passed_archived": n_flagged_v1_passed_arch,
            "flagged_passed_strict_itt": n_flagged_v1_passed_itt,
            "flagged_perturbation_classification_counts": dict(sorted(flagged_dep_counts.items())),
        }

    return {
        "note": (
            "Dual-denominator presentation per audit.md §A4: conditional on v1 rc=0 h3 callers "
            "(a7_active 9/37 = 24.32% -> a7_tf 10/57 = 17.54%; v1Uv2 9/38 = 23.68% -> 10/57 = 17.54%) "
            "AND unconditional over all 60 h3 runs per arm (a7_active 9/60 = 15.00% -> a7_tf 10/60 = 16.67%)."
        ),
        "by_arm": arm_summary,
        "a7_tf_passing_flagged_h3_cases": passing_flagged_a7_tf_h3,
        "all_flagged_h3_cases": flagged_h3_cases,
    }


def collect_p2a_caller_jobs(
    results_root: Path, runs_root: Path
) -> list[dict[str, Any]]:
    """Collect all 223 P2a R active-tool callers (v1 U v2)."""
    jobs: list[dict[str, Any]] = []
    for model in MODELS:
        d = json.loads(
            (results_root / model / "R" / "rq2_records.json").read_text(encoding="utf-8")
        )
        for arm in ARMS:
            for cid in sorted(d[arm].keys()):
                rec = d[arm][cid]
                att = runs_root / model / "R" / arm / cid
                v1_inv = bool(rec.get("invoked_active_tool", False))
                v2_ann = annotate_attempt_invocation_v2(att, "R")
                v2_inv = bool(v2_ann.get("command_matched", False))
                if not (v1_inv or v2_inv):
                    continue
                term = str(rec.get("termination", ""))
                p_arch = bool(rec.get("pass", False))
                p_itt = bool(p_arch and term not in ITT_FAIL_TERMINATIONS)
                jobs.append(
                    {
                        "model": model,
                        "arm": arm,
                        "case": cid,
                        "stratum": str(rec.get("stratum", "")),
                        "termination": term,
                        "pass_archived": p_arch,
                        "pass_strict_itt": p_itt,
                        "attempt_dir": str(att),
                        "v1_telemetry": {
                            "invoked_active_tool": v1_inv,
                            "active_tool_rc0": bool(rec.get("active_tool_rc0", False)),
                            "used_tool_output": bool(rec.get("used_tool_output", False)),
                            "read_raw_after_tool": bool(rec.get("read_raw_after_tool", False)),
                            "used_tool_output_strict": bool(rec.get("used_tool_output_strict", False)),
                        },
                        "v2_telemetry": {
                            "command_matched": v2_inv,
                            "tool_process_ok": bool(v2_ann.get("tool_process_ok", False)),
                            "shell_step_rc0": bool(v2_ann.get("shell_step_rc0", False)),
                            "downstream_consumed": bool(v2_ann.get("downstream_consumed", False)),
                            "read_raw_after_tool_v2": bool(v2_ann.get("read_raw_after_tool_v2", False)),
                            "used_tool_output_strict_v2": bool(v2_ann.get("used_tool_output_strict_v2", False)),
                            "invoked_via_subprocess": bool(v2_ann.get("invoked_via_subprocess", False)),
                            "matched_subcmds": list(v2_ann.get("matched_subcmds", [])),
                            "matched_step_indices": list(
                                (v2_ann.get("evidence") or {}).get("matched_step_indices", [])
                            ),
                        },
                    }
                )
    return jobs


# ---------------------------------------------------------------------------
# Pure-stdlib `--verify-existing` validator (zero `runs/` dependency)
# ---------------------------------------------------------------------------

def verify_existing_report(report_path: Path) -> list[str]:
    """Validate committed perturbation replay report JSON cleanly in pure stdlib."""
    errs: list[str] = []
    if not report_path.exists():
        return [f"Report not found: {report_path}"]
    try:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON: {exc}"]

    if rep.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"Unexpected schema_version: {rep.get('schema_version')!r}")
    if not verify_report(rep):
        errs.append("report_sha256 mismatch")
    errs.extend(check_sanitized(rep))

    trajs = rep.get("trajectories")
    if not isinstance(trajs, list) or len(trajs) != 223:
        errs.append(f"Expected 223 P2a R caller trajectories, got {len(trajs) if isinstance(trajs, list) else type(trajs)}")
    else:
        n_v1_non_rc0 = sum(1 for t in trajs if not t.get("v1_active_tool_rc0"))
        if n_v1_non_rc0 != 6:
            errs.append(f"Expected 6 v1 non-rc0 trajectories (5 non-rc0 + rq2_r_060_mel_h3), got {n_v1_non_rc0}")
        n_non_rc0 = sum(1 for t in trajs if t.get("classification") == "unreplayable_no_rc0_tool_call")
        if n_non_rc0 not in (3, 5):
            errs.append(f"Unexpected unreplayable_no_rc0_tool_call count: {n_non_rc0}")
        for idx, t in enumerate(trajs):
            if t.get("classification") not in DEPENDENCY_CLASSES:
                errs.append(f"trajectories[{idx}]: invalid classification {t.get('classification')!r}")
            if t.get("self_report_class") not in SELF_REPORT_CLASSES:
                errs.append(f"trajectories[{idx}]: invalid self_report_class {t.get('self_report_class')!r}")

    h3 = rep.get("dual_denominator_h3_summary") or {}
    h3_arms = h3.get("by_arm") or {}
    if h3_arms.get("a7_active", {}).get("harmful_raw_spectral_overwrite_v1_count") != 9:
        errs.append("a7_active h3 harmful_raw_spectral_overwrite_v1_count != 9")
    if h3_arms.get("a7_active", {}).get("denominator_rc0_callers_v1") != 37:
        errs.append("a7_active h3 denominator_rc0_callers_v1 != 37")
    if h3_arms.get("a7_active", {}).get("denominator_all_h3_runs") != 60:
        errs.append("a7_active h3 denominator_all_h3_runs != 60")
    if h3_arms.get("a7_tf", {}).get("harmful_raw_spectral_overwrite_v1_count") != 10:
        errs.append("a7_tf h3 harmful_raw_spectral_overwrite_v1_count != 10")
    if h3_arms.get("a7_tf", {}).get("denominator_rc0_callers_v1") != 57:
        errs.append("a7_tf h3 denominator_rc0_callers_v1 != 57")
    if h3_arms.get("a7_tf", {}).get("denominator_all_h3_runs") != 60:
        errs.append("a7_tf h3 denominator_all_h3_runs != 60")
    if len(h3.get("a7_tf_passing_flagged_h3_cases") or []) != 3:
        errs.append("Expected 3 passing flagged a7_tf h3 cases")

    s6 = rep.get("stage6_a8_r_anchor_path_audit") or {}
    if s6.get("n_trajectories") != 80:
        errs.append(f"Expected 80 Stage 6 a8 R trajectories, got {s6.get('n_trajectories')}")
    s6_paths = s6.get("pooled_path_breakdown") or {}
    if sum(int(v.get("n", 0)) for v in s6_paths.values()) != 80:
        errs.append("Stage 6 a8 R pooled_path_breakdown does not sum to 80")
    paired = s6.get("paired_anchor_contrasts") or {}
    if (paired.get("archived_answer_only") or {}).get("pooled_240", {}).get("a8_pass") != 213:
        errs.append("Stage 6 archived a8_pass != 213/240")
    if (paired.get("strict_itt_in_budget") or {}).get("pooled_240", {}).get("a8_pass") != 211:
        errs.append("Stage 6 strict_itt a8_pass != 211/240")

    return errs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run isolated OCI Q2-1 bidirectional perturbation replay + Stage 6 a8 R path audit."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "results" / "rq2_p2a",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=REPO_ROOT / "runs" / "rq2_p2a_confirmatory",
    )
    parser.add_argument(
        "--bench-root",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "rq2_p2a_confirmatory",
    )
    parser.add_argument(
        "--stage6-results-root",
        type=Path,
        default=REPO_ROOT / "results" / "rq2_confirmatory",
    )
    parser.add_argument(
        "--stage6-runs-root",
        type=Path,
        default=REPO_ROOT / "runs" / "rq2_confirmatory",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout-s", type=int, default=180)
    parser.add_argument("--image", type=str, default=DEFAULT_IMAGE)
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify committed output JSON in pure stdlib without touching runs/ or OCI.",
    )
    args = parser.parse_args(argv)

    if args.verify_existing:
        errs = verify_existing_report(args.out)
        if errs:
            print("FAIL:", "\n".join(errs), file=sys.stderr)
            return 1
        print(f"PASS: verified {args.out}")
        return 0

    t_start = time.time()
    runtime = detect_container_runtime("podman")
    jobs = collect_p2a_caller_jobs(args.results_root, args.runs_root)
    print(
        f"[replay_p2a_perturbation] Collected {len(jobs)} P2a R callers "
        f"(workers={args.workers}, image={args.image}, runtime={runtime})",
        flush=True,
    )

    # Prepare clean read-only tools directory containing ONLY inspect_geo.py & radiometry.py
    from rq2_runner import RQ2_INSPECT_GEO_PY

    with tempfile.TemporaryDirectory(prefix="p2a_ro_tools_") as tools_td:
        ro_tools_dir = Path(tools_td)
        (ro_tools_dir / "inspect_geo.py").write_text(RQ2_INSPECT_GEO_PY, encoding="utf-8")
        rad_src = REPO_ROOT / "tools_rq2" / "radiometry.py"
        if not rad_src.exists():
            raise FileNotFoundError(f"Missing required tool file: {rad_src}")
        shutil.copy2(rad_src, ro_tools_dir / "radiometry.py")

        results: list[dict[str, Any]] = []
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    replay_single_caller,
                    job,
                    bench_root=args.bench_root,
                    ro_tools_dir=ro_tools_dir,
                    image=args.image,
                    runtime=runtime,
                    timeout_s=args.timeout_s,
                )
                for job in jobs
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                results.append(res)
                done += 1
                if done % 25 == 0 or done == len(jobs):
                    print(
                        f"  progress: {done}/{len(jobs)} "
                        f"({time.time() - t_start:.1f}s elapsed)",
                        flush=True,
                    )

    results.sort(key=lambda r: (MODELS.index(r["model"]), ARMS.index(r["arm"]), r["case"]))

    by_model_arm: dict[str, Any] = {}
    for model in MODELS:
        for arm in ARMS:
            cell_rows = [r for r in results if r["model"] == model and r["arm"] == arm]
            by_model_arm[f"{model}:{arm}"] = _summarize_group(cell_rows)

    by_arm = {
        arm: _summarize_group([r for r in results if r["arm"] == arm])
        for arm in ARMS
    }
    by_stratum = {
        s: _summarize_group([r for r in results if r["stratum"] == s])
        for s in STRATA
    }

    stage6_audit = audit_stage6_a8_r_anchor(
        args.stage6_results_root, args.stage6_runs_root
    )

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_provenance": {
            "oci_image": args.image,
            "network_mode": "none",
            "per_command_timeout_s": args.timeout_s,
            "workers": args.workers,
            "clean_reproduction_tol": CLEAN_TOL,
            "perturbation_diff_tol": PERTURB_TOL,
            "total_wall_seconds": round(time.time() - t_start, 2),
            "source_results_dir": "results/rq2_p2a",
            "source_runs_dir": "runs/rq2_p2a_confirmatory",
            "source_bench_dir": "benchmarks/rq2_p2a_confirmatory",
            "source_stage6_runs_dir": "runs/rq2_confirmatory",
        },
        "perturbation_protocol": {
            "perturbation_a_tool_outputs_only": (
                "Raw /work/data fixed (:ro). Every radiometry.py float32/float64 calibrated "
                "spectral GeoTIFF in /work scaled by 1.35 + 0.07; every radiometry.py qa-bits "
                "uint8 0/1 GeoTIFF inverted (0 <-> 1)."
            ),
            "perturbation_b_raw_dn_only": (
                "/work/<tool_out> fixed. Copy of input/data mounted :ro at /work/data with raw "
                "spectral DN bands multiplied by 1.40 + asymmetric offset (+350 Red / -250 NIR / "
                "+200 other, clipped >= 1) and raw QA_PIXEL cloud bit 3 set & clear bit 6 cleared. "
                "SCL.tif, target_grid_10m.tif, zones.geojson, and XML/MTL left untouched."
            ),
        },
        "overall_summary": _summarize_group(results),
        "by_arm": by_arm,
        "by_model_arm": by_model_arm,
        "by_stratum": by_stratum,
        "self_report_crosstab_overall": _build_self_report_crosstab(results),
        "self_report_crosstab_by_arm": {
            arm: _build_self_report_crosstab([r for r in results if r["arm"] == arm])
            for arm in ARMS
        },
        "dual_denominator_h3_summary": _build_dual_denominator_h3_table(
            results, args.results_root
        ),
        "stage6_a8_r_anchor_path_audit": stage6_audit,
        "trajectories": results,
    }

    report = finalize_report(body)
    hygiene_errs = check_sanitized(report)
    if hygiene_errs:
        raise RuntimeError(
            "Hygiene violation in perturbation report:\n  "
            + "\n  ".join(hygiene_errs[:20])
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "report_sha256": report["report_sha256"],
                "overall_summary": report["overall_summary"],
                "stage6_a8_r_paths": stage6_audit["pooled_path_breakdown"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
