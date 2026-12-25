#!/usr/bin/env python3
"""Write `FREEZE_MANIFEST.json` of the tool-depth study. It only writes the file; nothing is uploaded.

Run it on the frozen commit, before the GitHub Release is published, and attach the file to that Release.
Generator and runner compare it with the files on disk in formal mode (`benchmarks/v3_depth_gate.py`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_rq2_v3_depth as rn  # noqa: E402
from benchmarks import gen_v3_depth as gen  # noqa: E402
from benchmarks import v3_depth_gate as gate  # noqa: E402
from benchmarks.gen_rq2_rns import CITY_TZ  # noqa: E402
from eval_kernel import OCI_IMAGE  # noqa: E402

PACKAGES_CODE = """
import importlib.metadata as md, json, sys
print(json.dumps({"python": sys.version.split()[0], "packages": {d.metadata["Name"]: d.version for d in md.distributions()}}))
"""


def _run(*cmd: str) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise SystemExit(f"REFUSED: `{cmd[0]}` failed: {p.stderr.strip()[-300:]}")
    return p.stdout.strip()


def _dependencies(*cmd: str) -> dict[str, Any]:
    found = json.loads(_run(*cmd, "-c", PACKAGES_CODE))
    return {**found, "packages": dict(sorted(found["packages"].items(), key=lambda x: x[0].lower()))}


def frozen_files(repo_root: Path) -> dict[str, str]:
    missing = [rel for rel in (gate.PREREG_DOC, *gate.FROZEN_PATHS) if not (repo_root / rel).is_file()]
    if missing:
        raise SystemExit("REFUSED: files to freeze are missing:\n" + "\n".join(missing))
    return {rel: gate.sha256_of(repo_root / rel) for rel in (gate.PREREG_DOC, *gate.FROZEN_PATHS)}


def build_manifest(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    files = frozen_files(repo_root)
    if _run("git", "-C", str(repo_root), "status", "--porcelain"):
        raise SystemExit("REFUSED: working tree is not clean")
    image_id, digest = _run("podman", "image", "inspect", "--format", "{{.Id}} {{.Digest}}", OCI_IMAGE).split()
    return {
        "study": "tool_depth_v3",
        "tag": gate.TAG_NAME,
        "git_commit": _run("git", "-C", str(repo_root), "rev-parse", "HEAD"),
        "files": files,
        "sandbox_image": {"name": OCI_IMAGE, "id": image_id, "digest": digest},
        "dependencies": {
            "host": _dependencies(sys.executable, "-B"),
            "container": _dependencies("podman", "run", "--rm", "--network=none", OCI_IMAGE, "python3"),
        },
        "timezones": gate.check_timezones({c: CITY_TZ[c] for c in gen.CITIES}),
        "city_osm_sha256": gen.city_osm_sha256(),
        "schedule_seed": rn.DEFAULT_SCHEDULE_SEED,
        "models": rn.CONFIRMATORY_PROFILES,
        "limits": {
            "max_steps": rn.PINNED_MAX_STEPS, "max_attempt_seconds": rn.PINNED_MAX_ATTEMPT_SECONDS,
            "cmd_timeout_s": rn.PINNED_CMD_TIMEOUT_S, "http_timeout_s": rn.PINNED_HTTP_TIMEOUT_S,
            "max_transport_retries": rn.PINNED_MAX_TRANSPORT_RETRIES, "max_total_attempts": rn.MAX_TOTAL_ATTEMPTS,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write FREEZE_MANIFEST.json of the tool-depth study (no upload)")
    ap.add_argument("--out", type=Path, required=True, help="File to write; must not exist and must lie outside the repository")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if out.is_relative_to(REPO_ROOT) or out.exists():
        raise SystemExit("REFUSED: --out must be a new file outside the repository, whose tree has to stay clean")
    manifest = build_manifest()
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{out}: {len(manifest['files'])} files, SHA-256 {gate.sha256_of(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
