"""Unified objective scorer for geo-bench-5 (and gis-workflow-bench tasks).

Supports:
- Flat (`{id: val}`) and nested (`{id: {field: val}}`) answers.
- `abs`, `rel`, and `per_field` tolerances.
- Exact `null` matching and nearest audited variant (trap) labeling.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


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
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _field_tol(tol_spec: dict[str, Any], flat_key: str) -> tuple[str, float]:
    ttype = tol_spec.get("type", "abs")
    if ttype == "per_field":
        leaf = flat_key.split("/")[-1]
        sub = tol_spec["fields"].get(leaf, {"type": "abs", "value": 1.0})
        return sub.get("type", "abs"), float(sub["value"])
    return ttype, float(tol_spec["value"])


def score_answer(truth: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    ref = flatten(truth["answer"])
    got = flatten({str(k): v for k, v in answer.items()})
    tol_spec = truth["tolerance"]

    n = len(ref)
    n_ok = 0
    over_tol = 0
    null_mismatch = 0
    worst_key = None
    worst_dev = -1.0

    for k, rv in ref.items():
        if k not in got:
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
        ttype, tval = _field_tol(tol_spec, k)
        limit = abs(float(rv)) * tval if ttype == "rel" else tval
        if diff <= limit + 1e-9:
            n_ok += 1
        else:
            over_tol += 1
        # Track normalized worst deviation
        norm = diff / max(limit, 1e-9)
        if norm > worst_dev:
            worst_dev = norm
            worst_key = k

    return {
        "pass": n_ok == n and len(got) >= n,
        "n_ok": n_ok,
        "n": n,
        "values_over_tol": over_tol,
        "null_mismatch": null_mismatch,
        "worst_key": worst_key,
        "worst_norm_dev": round(worst_dev, 3) if worst_key else 0.0,
    }


def normalized_variant_dist(got_flat: dict[str, Any], var_flat: dict[str, Any], tol_spec: dict[str, Any]) -> float:
    tot = 0.0
    for k, vv in var_flat.items():
        gv = got_flat.get(k)
        if vv is None:
            tot += 0.0 if (k in got_flat and gv is None) else 10.0
        elif not _isnum(gv):
            tot += 10.0
        else:
            ttype, tval = _field_tol(tol_spec, k)
            scale = max(abs(float(vv)) * tval, 1.0) if ttype == "rel" else max(tval, 1e-6)
            tot += min(abs(float(gv) - float(vv)) / scale, 50.0)
    return tot / max(len(var_flat), 1)


def score_run_dir(run_dir: Path, case_dir: Path) -> dict[str, Any]:
    truth = json.loads((case_dir / "hidden/truth.json").read_text(encoding="utf-8"))
    audit_path = case_dir / "hidden/audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {"variants": {}}
    usage_path = run_dir / "usage.json"
    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}

    variants = {"reference": flatten(truth["answer"])}
    for vname, vobj in (audit.get("variants") or {}).items():
        variants[vname] = flatten(vobj["values"])

    rows = []
    for adir in sorted(run_dir.glob("a[0-9][0-9]")):
        row: dict[str, Any] = {"attempt": adir.name, **usage.get(adir.name, {})}
        try:
            ans = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
            assert isinstance(ans, dict)
        except (OSError, ValueError, AssertionError):
            rows.append({**row, "pass": False, "label": "no_valid_answer"})
            continue

        v = score_answer(truth, ans)
        got_flat = flatten({str(k): val for k, val in ans.items()})
        dists = {vn: normalized_variant_dist(got_flat, vf, truth["tolerance"]) for vn, vf in variants.items()}
        nearest = min(dists, key=dists.get)
        row.update(
            {
                **v,
                "nearest_variant": nearest,
                "nearest_norm_dist": round(dists[nearest], 3),
                "label": "pass" if v["pass"] else nearest,
            }
        )
        rows.append(row)

    n_pass = sum(1 for r in rows if r["pass"])
    summary = {
        "attempts": len(rows),
        "passed": n_pass,
        "pass_rate": round(n_pass / len(rows), 3) if rows else 0.0,
        "labels": {},
    }
    for r in rows:
        lbl = r["label"]
        summary["labels"][lbl] = summary["labels"].get(lbl, 0) + 1

    out = {"summary": summary, "attempts": rows}
    (run_dir / "score.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    rdir, cdir = Path(sys.argv[1]), Path(sys.argv[2])
    res = score_run_dir(rdir, cdir)
    for r in res["attempts"]:
        print(
            f"{r['attempt']} pass={str(r['pass']):5s} ok={r.get('n_ok')}/{r.get('n')} "
            f"over={r.get('values_over_tol')} worst={r.get('worst_key')} "
            f"label={r['label']} (dist={r.get('nearest_norm_dist')})"
        )
    print(json.dumps(res["summary"], ensure_ascii=False))
