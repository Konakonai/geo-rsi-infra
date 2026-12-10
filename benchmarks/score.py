"""Unified five-state calibrated objective scorer for geo-rsi-infra.

Supports:
- Flat (`{id: val}`) and nested (`{id: {field: val}}`) answers.
- `abs`, `rel`, and `per_field` tolerances (accepting either `"type"` or `"kind"`).
- Exact `null` matching and strict key accounting (`extra_keys` tracked).
- Five-state calibrated failure diagnosis with distance caps & separation margins:
    * `pass`            : all reference keys within tolerance, exact null match
    * `trap` (`trap_*`) : matches a single audited trap within `max_trap_dist`,
                          closer than reference, and separated from second-nearest
                          trap by >= `min_trap_margin`
    * `ambiguous`       : matches >= 2 traps within `max_trap_dist` whose distances
                          differ by < `min_trap_margin`
    * `near_miss`       : does not match a trap, but close to reference
                          (`ref_norm_dist <= near_miss_dist` or `n_ok/n >= near_miss_ok_frac`)
    * `unmatched`       : valid JSON dict that matches neither reference nor any trap
    * `no_valid_answer` : missing or unparseable `answer.json`
- Pairwise trap separation & benchmark instance quality gate (`audit_case_quality`).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

# Default pre-registration calibration thresholds (in units of per-field tolerance)
DEFAULT_MAX_TRAP_DIST = 2.0
DEFAULT_MIN_TRAP_MARGIN = 0.5
DEFAULT_NEAR_MISS_DIST = 2.0
DEFAULT_NEAR_MISS_OK_FRAC = 0.85
DEFAULT_MIN_TRAP_DIST_FROM_REF = 1.0
DEFAULT_MIN_PAIRWISE_TRAP_SEP = 1.5
DEFAULT_MIN_TRAP_OVER_TOL_FRAC = 0.10
DEFAULT_MIN_TRAP_PEAK_NORM_DEV = 3.0
DEFAULT_MAX_VALID_NORM_DEV = 0.5


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def _isnum(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _field_tol(tol_spec: dict[str, Any], flat_key: str) -> tuple[str, float, float]:
    ttype = tol_spec.get("type") or tol_spec.get("kind") or "abs"
    if ttype == "per_field":
        leaf = flat_key.split("/")[-1]
        sub = tol_spec["fields"].get(leaf, {"type": "abs", "value": 1.0})
        return sub.get("type") or sub.get("kind") or "abs", float(sub["value"]), float(sub.get("min_abs", 0.0))
    return ttype, float(tol_spec["value"]), float(tol_spec.get("min_abs", 0.0))


def score_answer(truth: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    ref = flatten(truth["answer"])
    got = flatten({str(k): v for k, v in answer.items()})
    tol_spec = truth["tolerance"]

    n = len(ref)
    n_ok = 0
    over_tol = 0
    null_mismatch = 0
    missing_keys = 0
    extra_keys = len(set(got) - set(ref))
    worst_key = None
    worst_dev = -1.0

    for k, rv in ref.items():
        if k not in got:
            missing_keys += 1
            if rv is None:
                null_mismatch += 1
            else:
                over_tol += 1
            continue
        gv = got[k]
        if rv is None:
            if gv is None:
                n_ok += 1
            else:
                null_mismatch += 1
            continue
        if gv is None or not _isnum(gv):
            null_mismatch += 1
            continue
        diff = abs(float(gv) - float(rv))
        ttype, tval, min_abs = _field_tol(tol_spec, k)
        limit = max(abs(float(rv)) * tval, min_abs) if ttype == "rel" else tval
        if diff <= limit + 1e-9:
            n_ok += 1
        else:
            over_tol += 1
        norm = diff / max(limit, 1e-9)
        if norm > worst_dev:
            worst_dev = norm
            worst_key = k

    return {
        "pass": n_ok == n and extra_keys == 0,
        "n_ok": n_ok,
        "n": n,
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "values_over_tol": over_tol,
        "null_mismatch": null_mismatch,
        "worst_key": worst_key,
        "worst_norm_dev": round(worst_dev, 3) if worst_key else 0.0,
    }


def normalized_variant_dist(
    got_flat: dict[str, Any],
    var_flat: dict[str, Any],
    tol_spec: dict[str, Any],
) -> float:
    """Mean per-field deviation in multiples of tolerance (capped at 50 per field)."""
    tot = 0.0
    for k, vv in var_flat.items():
        gv = got_flat.get(k)
        if vv is None:
            tot += 0.0 if (k in got_flat and gv is None) else 10.0
        elif not _isnum(vv):
            # Non-finite string marker like "nan"/"inf" in legacy audits
            tot += 0.0 if str(gv) == str(vv) else 10.0
        elif not _isnum(gv):
            tot += 10.0
        else:
            ttype, tval, min_abs = _field_tol(tol_spec, k)
            scale = max(abs(float(vv)) * tval, min_abs, 1.0) if ttype == "rel" else max(tval, 1e-6)
            tot += min(abs(float(gv) - float(vv)) / scale, 50.0)
    return tot / max(len(var_flat), 1)


def symmetric_variant_dist(
    a_flat: dict[str, Any],
    b_flat: dict[str, Any],
    tol_spec: dict[str, Any],
) -> float:
    return 0.5 * (
        normalized_variant_dist(a_flat, b_flat, tol_spec)
        + normalized_variant_dist(b_flat, a_flat, tol_spec)
    )


def _is_reference_variant(name: str) -> bool:
    return name == "reference" or name.startswith(("valid_", "check_"))


def classify_failure(
    got_flat: dict[str, Any],
    verdict: dict[str, Any],
    truth: dict[str, Any],
    audit: dict[str, Any],
    *,
    max_trap_dist: float = DEFAULT_MAX_TRAP_DIST,
    min_trap_margin: float = DEFAULT_MIN_TRAP_MARGIN,
    near_miss_dist: float = DEFAULT_NEAR_MISS_DIST,
    near_miss_ok_frac: float = DEFAULT_NEAR_MISS_OK_FRAC,
) -> dict[str, Any]:
    """Five-state calibrated diagnosis for a parsed answer dict."""
    tol_spec = truth["tolerance"]
    ref_variants: dict[str, dict[str, Any]] = {"reference": flatten(truth["answer"])}
    trap_variants: dict[str, dict[str, Any]] = {}

    for vname, vobj in (audit.get("variants") or {}).items():
        vals = vobj.get("values") if isinstance(vobj, dict) and "values" in vobj else vobj
        if not isinstance(vals, dict):
            continue
        flat = flatten(vals)
        if _is_reference_variant(vname):
            ref_variants[vname] = flat
        else:
            trap_variants[vname] = flat

    ref_dists = {rn: normalized_variant_dist(got_flat, rf, tol_spec) for rn, rf in ref_variants.items()}
    best_ref_name = min(ref_dists, key=ref_dists.get)
    best_ref_dist = ref_dists[best_ref_name]
    exact_ref_dist = ref_dists["reference"]

    trap_dists = {tn: normalized_variant_dist(got_flat, tf, tol_spec) for tn, tf in trap_variants.items()}
    sorted_traps = sorted(trap_dists.items(), key=lambda kv: kv[1])

    t1_name, t1_dist = sorted_traps[0] if sorted_traps else (None, float("inf"))
    t2_name, t2_dist = sorted_traps[1] if len(sorted_traps) > 1 else (None, float("inf"))
    trap_margin = (t2_dist - t1_dist) if (t1_name is not None and t2_name is not None) else float("inf")

    all_dists = {**ref_dists, **trap_dists}
    nearest_any = min(all_dists, key=all_dists.get)

    if verdict["pass"]:
        return {
            "diagnosis_state": "pass",
            "label": "pass",
            "nearest_variant": nearest_any,
            "nearest_norm_dist": round(all_dists[nearest_any], 3),
            "ref_norm_dist": round(exact_ref_dist, 3),
            "nearest_trap": t1_name,
            "nearest_trap_dist": round(t1_dist, 3) if t1_name else None,
            "second_trap": t2_name,
            "second_trap_dist": round(t2_dist, 3) if t2_name else None,
            "trap_margin": round(trap_margin, 3) if math.isfinite(trap_margin) else None,
            "ambiguous_candidates": [],
        }

    ok_frac = verdict["n_ok"] / max(verdict["n"], 1)
    ambiguous_candidates: list[str] = []

    if t1_name is not None and t1_dist <= max_trap_dist and (best_ref_dist - t1_dist) >= min_trap_margin:
        if t2_name is not None and t2_dist <= max_trap_dist and trap_margin < min_trap_margin:
            state = "ambiguous"
            label = "ambiguous"
            ambiguous_candidates = [
                tn for tn, td in sorted_traps if td <= max_trap_dist and (td - t1_dist) < min_trap_margin
            ]
        else:
            state = "trap"
            label = t1_name
    elif best_ref_dist <= near_miss_dist or ok_frac >= near_miss_ok_frac:
        state = "near_miss"
        label = "near_miss"
    else:
        state = "unmatched"
        label = "unmatched"

    return {
        "diagnosis_state": state,
        "label": label,
        "nearest_variant": nearest_any,
        "nearest_norm_dist": round(all_dists[nearest_any], 3),
        "ref_norm_dist": round(exact_ref_dist, 3),
        "nearest_trap": t1_name,
        "nearest_trap_dist": round(t1_dist, 3) if t1_name else None,
        "second_trap": t2_name,
        "second_trap_dist": round(t2_dist, 3) if t2_name else None,
        "trap_margin": round(trap_margin, 3) if math.isfinite(trap_margin) else None,
        "ambiguous_candidates": ambiguous_candidates,
    }


def audit_case_quality(
    truth: dict[str, Any],
    audit: dict[str, Any],
    *,
    min_active_traps: int = 2,
    min_trap_over_tol_frac: float = DEFAULT_MIN_TRAP_OVER_TOL_FRAC,
    min_trap_peak_norm_dev: float = DEFAULT_MIN_TRAP_PEAK_NORM_DEV,
    min_trap_dist_from_ref: float = DEFAULT_MIN_TRAP_DIST_FROM_REF,
    min_pairwise_trap_sep: float = DEFAULT_MIN_PAIRWISE_TRAP_SEP,
    max_valid_norm_dev: float = DEFAULT_MAX_VALID_NORM_DEV,
) -> dict[str, Any]:
    """Quality gate for metamorphic benchmark instances:
    1. Valid variants must agree closely with reference.
    2. Each active trap must fail > 10% of fields, peak >= 3x tolerance (or null mismatch),
       and stay separated from reference by > `min_trap_dist_from_ref`.
    3. Active traps must be pairwise separated by >= `min_pairwise_trap_sep` so
       five-state trap attribution stays unambiguous.
    """
    tol_spec = truth["tolerance"]
    ref_flat = flatten(truth["answer"])
    variants = audit.get("variants") or {}

    valid_details: dict[str, Any] = {}
    trap_details: dict[str, Any] = {}
    trap_flats: dict[str, dict[str, Any]] = {}

    for vname, vobj in variants.items():
        vals = vobj.get("values") if isinstance(vobj, dict) and "values" in vobj else vobj
        if not isinstance(vals, dict):
            continue
        sc = score_answer(truth, vals)
        flat = flatten(vals)
        dist_ref = normalized_variant_dist(flat, ref_flat, tol_spec)
        fail_frac = (sc["values_over_tol"] + sc["null_mismatch"]) / max(sc["n"], 1)

        if vname.startswith("valid_"):
            ok = sc["null_mismatch"] == 0 and sc["worst_norm_dev"] <= max_valid_norm_dev + 1e-9
            valid_details[vname] = {
                "ok": ok,
                "worst_norm_dev": sc["worst_norm_dev"],
                "null_mismatch": sc["null_mismatch"],
                "dist_from_ref": round(dist_ref, 3),
            }
        elif not _is_reference_variant(vname):
            bites = (
                (not sc["pass"])
                and fail_frac > min_trap_over_tol_frac
                and (sc["worst_norm_dev"] >= min_trap_peak_norm_dev or sc["null_mismatch"] > 0)
                and dist_ref > min_trap_dist_from_ref
            )
            trap_details[vname] = {
                "bites": bites,
                "fail_frac": round(fail_frac, 4),
                "worst_norm_dev": sc["worst_norm_dev"],
                "null_mismatch": sc["null_mismatch"],
                "dist_from_ref": round(dist_ref, 3),
            }
            if bites:
                trap_flats[vname] = flat

    active_traps = sorted(trap_flats.keys())
    weak_traps = sorted(tn for tn, td in trap_details.items() if not td["bites"])

    colliding_pairs: list[dict[str, Any]] = []
    pairwise_seps: dict[str, float] = {}
    for i, t1 in enumerate(active_traps):
        for t2 in active_traps[i + 1 :]:
            sep = symmetric_variant_dist(trap_flats[t1], trap_flats[t2], tol_spec)
            key = f"{t1}__vs__{t2}"
            pairwise_seps[key] = round(sep, 3)
            if sep < min_pairwise_trap_sep:
                colliding_pairs.append({"pair": [t1, t2], "sym_norm_dist": round(sep, 3)})

    valid_ok = all(d["ok"] for d in valid_details.values())
    ok = valid_ok and len(active_traps) >= min_active_traps and len(colliding_pairs) == 0

    return {
        "ok": ok,
        "valid_ok": valid_ok,
        "n_active_traps": len(active_traps),
        "active_traps": active_traps,
        "weak_traps": weak_traps,
        "colliding_pairs": colliding_pairs,
        "min_pairwise_sep": min(pairwise_seps.values()) if pairwise_seps else None,
        "valid_details": valid_details,
        "trap_details": trap_details,
    }


def score_run_dir(
    run_dir: Path,
    case_dir: Path,
    *,
    max_trap_dist: float = DEFAULT_MAX_TRAP_DIST,
    min_trap_margin: float = DEFAULT_MIN_TRAP_MARGIN,
    near_miss_dist: float = DEFAULT_NEAR_MISS_DIST,
    near_miss_ok_frac: float = DEFAULT_NEAR_MISS_OK_FRAC,
    write_score: bool = True,
) -> dict[str, Any]:
    truth = json.loads((case_dir / "hidden/truth.json").read_text(encoding="utf-8"))
    audit_path = case_dir / "hidden/audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {"variants": {}}
    usage_path = run_dir / "usage.json"
    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}

    rows = []
    for adir in sorted(run_dir.glob("a[0-9][0-9]")):
        row: dict[str, Any] = {"attempt": adir.name, **usage.get(adir.name, {})}
        try:
            ans = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
            assert isinstance(ans, dict)
        except (OSError, ValueError, AssertionError):
            rows.append({**row, "pass": False, "diagnosis_state": "no_valid_answer", "label": "no_valid_answer"})
            continue

        v = score_answer(truth, ans)
        got_flat = flatten({str(k): val for k, val in ans.items()})
        diag = classify_failure(
            got_flat,
            v,
            truth,
            audit,
            max_trap_dist=max_trap_dist,
            min_trap_margin=min_trap_margin,
            near_miss_dist=near_miss_dist,
            near_miss_ok_frac=near_miss_ok_frac,
        )
        row.update({**v, **diag})
        rows.append(row)

    n_total = len(rows)
    n_pass = sum(1 for r in rows if r["pass"])
    n_fail = n_total - n_pass
    labels: dict[str, int] = {}
    states: dict[str, int] = {}
    for r in rows:
        lbl = r["label"]
        st = r["diagnosis_state"]
        labels[lbl] = labels.get(lbl, 0) + 1
        states[st] = states.get(st, 0) + 1

    summary = {
        "attempts": n_total,
        "passed": n_pass,
        "pass_rate": round(n_pass / n_total, 3) if n_total else 0.0,
        "labels": labels,
        "states": states,
        "unmatched_fail_frac": round(states.get("unmatched", 0) / n_fail, 3) if n_fail else 0.0,
        "ambiguous_fail_frac": round(states.get("ambiguous", 0) / n_fail, 3) if n_fail else 0.0,
        "thresholds": {
            "max_trap_dist": max_trap_dist,
            "min_trap_margin": min_trap_margin,
            "near_miss_dist": near_miss_dist,
            "near_miss_ok_frac": near_miss_ok_frac,
        },
    }

    out = {"summary": summary, "attempts": rows}
    if write_score:
        (run_dir / "score.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--audit-case":
        cdir = Path(sys.argv[2])
        tr = json.loads((cdir / "hidden/truth.json").read_text(encoding="utf-8"))
        au = json.loads((cdir / "hidden/audit.json").read_text(encoding="utf-8"))
        rep = audit_case_quality(tr, au)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        sys.exit(0 if rep["ok"] else 1)

    rdir, cdir = Path(sys.argv[1]), Path(sys.argv[2])
    res = score_run_dir(rdir, cdir)
    for r in res["attempts"]:
        print(
            f"{r['attempt']} pass={str(r['pass']):5s} ok={r.get('n_ok')}/{r.get('n')} "
            f"over={r.get('values_over_tol')} worst={r.get('worst_key')} "
            f"state={r['diagnosis_state']:15s} label={r['label']} "
            f"(ref_d={r.get('ref_norm_dist')}, trap_d={r.get('nearest_trap_dist')})"
        )
    print(json.dumps(res["summary"], ensure_ascii=False))
