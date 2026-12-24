#!/usr/bin/env python3
"""Write `prereg/v3_scale/FREEZE_MANIFEST.json`, the freeze list of the third-model extension.

Run it once, after `docs/PREREG_V3_SCALE.md` is final and before the commit that gets tag `prereg-v3-scale`.
The same file is attached to the GitHub Release. The pre-registration does not contain its own digest.
Publishes nothing: commit, tag, push and Release are separate steps.

  python -B scripts/make_v3_scale_manifest.py --instances-dir <pool>            # write
  python -B scripts/make_v3_scale_manifest.py --instances-dir <pool> --print    # only show; works on a draft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import eval_kernel  # noqa: E402
import run_rq2_v3_scale as R  # noqa: E402

PROBE = """import importlib.metadata as m, json, sys
print(json.dumps({'python': sys.version.split()[0], 'tzdata': open('/usr/share/zoneinfo/tzdata.zi').readline().strip('# \\n'),
                  'packages': sorted(f'{d.name}=={d.version}' for d in m.distributions())}))"""


def podman(*a: str) -> str:
    return subprocess.run(["podman", *a], capture_output=True, text=True, check=True).stdout.strip()


def make_manifest(pool: Path) -> dict[str, Any]:
    anchor = R.load_anchor(pool)
    files = [p for p in (R.PREREG_DOC, *R.FROZEN_PATHS) if (REPO_ROOT / p).is_file()]
    return {
        "study": "v3_scale", "tag": R.TAG_NAME,
        "model": {"name": R.MODEL, **R.THINKING, "max_output_tokens": R.MAX_OUTPUT_TOKENS, "not_sent": ["temperature", "top_p", "top_k", "seed"]},
        "limits": {"steps": R.MAX_STEPS, "seconds": R.MAX_ATTEMPT_SECONDS, "command_seconds": R.CMD_TIMEOUT_S, "request_seconds": R.HTTP_TIMEOUT_S,
                   "waits_for_429": R.MAX_429_WAITS, "workers": R.WORKERS, "attempts_per_run": R.MAX_ATTEMPTS_PER_RUN, "total_usd": R.MAX_TOTAL_USD},
        "schedule_seed": R.SCHEDULE_SEED, "price_usd_per_m": R.PRICE,
        "host": {"python": platform.python_version(), "httpx": httpx.__version__},
        "sandbox": json.loads(podman("run", "--rm", "--network", "none", eval_kernel.OCI_IMAGE, "python3", "-c", PROBE)),
        "policy_sha256": R.prompt_digests(),
        "sha256": {
            **{p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest() for p in files},
            "schedule": R.schedule_digest(anchor),
            "sandbox:image": podman("image", "inspect", "--format", "{{.Id}}", eval_kernel.OCI_IMAGE),
            "pool:input": R.pool_digest(pool, anchor, "input"), "pool:hidden": R.pool_digest(pool, anchor, "hidden"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances-dir", type=Path, default=R.DEFAULT_POOL)
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()
    m = make_manifest(args.instances_dir)
    text = json.dumps(m, indent=2, ensure_ascii=False) + "\n"
    if args.print:
        print(text)
        return
    if R.PREREG_DOC not in m["sha256"]:
        raise SystemExit(f"REFUSED: {R.PREREG_DOC} does not exist yet")
    out = REPO_ROOT / R.MANIFEST
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{R.MANIFEST}: {len(m['sha256'])} digests")


if __name__ == "__main__":
    main()
