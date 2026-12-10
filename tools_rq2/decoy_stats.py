"""RQ2 Construct-Validity Anchor Tool: Decoy Active Tool (Orthogonal to K_R / K_N / K_S).

Controls for the mere presence of a second executable tool in `/work/tools/` without
encoding ANY domain knowledge K (radiometry, OSM routing, or GTFS semantics).
Computes deterministic file sizes, SHA-256 digests, and plain-text line counts under
`<input_dir>` and writes a JSON manifest to `<output_json>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path


def summarize_workspace(src_root: str, out_json: str) -> int:
    src = Path(src_root)
    if not src.exists():
        raise ValueError(f"Input directory not found: {src}")
    entries = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        n_lines = None
        if f.suffix.lower() in (".csv", ".txt", ".tsv", ".json", ".geojson", ".xml"):
            with f.open("rb") as fh:
                n_lines = sum(1 for _ in fh)
        entries.append({
            "path": f.relative_to(src).as_posix(),
            "bytes": f.stat().st_size,
            "sha256": h.hexdigest()[:16],
            "lines": n_lines,
        })
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"root": str(src), "n_files": len(entries), "files": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"DECOY_STATS wrote {len(entries)} file digest record(s) to {out_p}")
    return len(entries)


def main() -> None:
    ap = argparse.ArgumentParser(description="Write JSON digest inventory (sizes, SHA-256, line counts) of a directory.")
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    ap.add_argument("input_dir", nargs="?", default=None)
    ap.add_argument("output_json", nargs="?", default=None)
    args = ap.parse_args()
    try:
        if args.selftest is not None:
            with tempfile.TemporaryDirectory() as td:
                n = summarize_workspace(args.selftest, str(Path(td) / "inv.json"))
                print(f"SELFTEST OK: n_files={n}")
            return
        if not (args.input_dir and args.output_json):
            ap.print_help()
            sys.exit(2)
        summarize_workspace(args.input_dir, args.output_json)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
