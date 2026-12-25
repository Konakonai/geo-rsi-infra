#!/usr/bin/env python3
"""What has to hold before formal instances of the tool-depth study are generated or run.

  1. `check_release`: the study is frozen and published. Generator and runner both call it in formal mode.
  2. The generator leaves a receipt next to the pool, the blind check of the finished pool a second one.
     `require_receipts` accepts them only for exactly this pool and this Release.
  3. `require_item_files`: every file of every item is the one that the generator recorded in `manifest.json`.
     The receipts name the digest of the manifest, so they cover the items as well (pilot and formal mode).
  4. `check_timezones`: this machine and the sandbox container agree on the time origins of all transition
     days, although their time zone databases may have different versions (pilot and formal mode).

Nothing here uses the network. The Release is known from a file that holds the unchanged reply of
`gh api repos/<owner>/<repo>/releases/tags/prereg-v3-depth`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

TAG_NAME = "prereg-v3-depth"
PREREG_DOC = "docs/PREREG_V3_DEPTH.md"
FROZEN_PATHS: tuple[str, ...] = (
    "tools_rq2/shallow/osm_graph.py",
    "tools_rq2/shallow/gtfs_service.py",
    "tools_rq2/osm_graph.py",
    "tools_rq2/deep/gtfs_service.py",
    "tools_rq2/gtfs_service.py",
    "tools_rq2/capsules.py",
    "benchmarks/gen_v3_depth.py",
    "benchmarks/gen_v3_depth_transit.py",
    "benchmarks/v3_depth_gate.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "benchmarks/score.py",
    "run_rq2_v3_depth.py",
    "run_rq2_confirmatory.py",
    "analyze_rq2_confirmatory.py",
    "rq2_runner.py",
    "eval_kernel.py",
    "policy.py",
    "sandbox_podman.py",
    "colab/serve_model_local.sh",
    "colab/tool_chat_template_gemma4.jinja",
    "analyze_rq2_v3_depth.py",
    "analyze_rq2_v3_depth_traces.py",
    "analyze_rq2_v3_depth_text.py",
    "scripts/audit_review_remediation.py",
    "scripts/audit_invocation_v2.py",
    "scripts/verify_v3_depth_offline.py",
    "scripts/make_v3_depth_manifest.py",
    "scripts/depth_power_v02.py",
)

FREEZE_MANIFEST = "FREEZE_MANIFEST.json"
GENERATION_RECEIPT = "generation_receipt.json"
BLIND_CHECK_RECEIPT = "blind_check_receipt.json"

FORMAL_YEARS = (2029, 2032)
PILOT_YEARS = (2033, 2034)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Frozen files, tag and Release
# ---------------------------------------------------------------------------
def read_prereg_digests(doc: Path) -> dict[str, str]:
    """Read `| `path` | ... | `sha256` |` rows of the pre-registration document."""
    out: dict[str, str] = {}
    for line in doc.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([A-Za-z0-9_./-]+)`\s*\|(?:.*\|)?\s*`([0-9a-f]{64})`\s*\|$", line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo_root), *args],
                          capture_output=True, text=True, check=False)


def tag_commit(repo_root: Path = REPO_ROOT) -> str:
    """Commit that the study's tag points to; empty without the tag."""
    return _git(repo_root, "rev-parse", "-q", "--verify", f"refs/tags/{TAG_NAME}^{{commit}}").stdout.strip()


def assert_v3_depth_prereg_ready(allow_flag: bool, *, repo_root: Path = REPO_ROOT) -> None:
    """Fail closed unless flag, tag, frozen digests and a clean, undrifted tree are all in place."""
    if not allow_flag:
        raise SystemExit(f"REFUSED: formal mode may only run after tag `{TAG_NAME}` with --allow-formal")
    if shutil.which("git") is None:
        raise SystemExit("REFUSED: `git` is unavailable, so the tag and the clean tree cannot be verified")
    tag = _git(repo_root, "rev-parse", "-q", "--verify", f"refs/tags/{TAG_NAME}")
    if tag.returncode != 0 or not tag.stdout.strip():
        raise SystemExit(f"REFUSED: git tag `{TAG_NAME}` does not exist")
    doc = repo_root / PREREG_DOC
    if not doc.is_file():
        raise SystemExit(f"REFUSED: {PREREG_DOC} is missing")
    expected = read_prereg_digests(doc)
    problems: list[str] = []
    for rel in FROZEN_PATHS:
        fp = repo_root / rel
        if rel not in expected:
            problems.append(f"no SHA-256 row in {PREREG_DOC}: {rel}")
        elif not fp.is_file():
            problems.append(f"missing file: {rel}")
        elif sha256_of(fp) != expected[rel]:
            problems.append(f"SHA-256 mismatch: {rel}")
    if problems:
        raise SystemExit("REFUSED: frozen files do not match the pre-registration:\n" + "\n".join(problems))
    status = _git(repo_root, "status", "--porcelain")
    if status.returncode != 0:
        raise SystemExit(f"REFUSED: cannot verify a clean tree: {status.stderr.strip()}")
    if status.stdout.strip():
        raise SystemExit("REFUSED: working tree is not clean:\n" + status.stdout.strip())
    if _git(repo_root, "diff", "--quiet", f"refs/tags/{TAG_NAME}", "--", PREREG_DOC, *FROZEN_PATHS).returncode != 0:
        raise SystemExit(f"REFUSED: frozen files changed after tag `{TAG_NAME}`")


def _read_json(path: Path | None, what: str) -> tuple[Any, str]:
    """Content and SHA-256 of a JSON file that formal mode cannot do without."""
    if path is None:
        raise SystemExit(f"REFUSED: formal mode needs the {what}")
    try:
        raw = path.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"REFUSED: the {what} could not be read ({type(exc).__name__})") from exc


def check_release(
    allow_formal: bool, freeze_manifest: Path | None, release_record: Path | None, *,
    repo_root: Path = REPO_ROOT, now: datetime | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Refuse unless this checkout is the published, frozen study; return the freeze manifest and the Release."""
    assert_v3_depth_prereg_ready(allow_formal, repo_root=repo_root)
    frozen, manifest_sha = _read_json(freeze_manifest, "freeze manifest (--freeze-manifest)")
    record, _ = _read_json(release_record, "record of the GitHub Release (--release-record)")
    problems: list[str] = []
    try:
        published = datetime.fromisoformat(record["published_at"])
        if record["tag_name"] != TAG_NAME or record["draft"] is not False:
            problems.append(f"the record is not the published Release of tag {TAG_NAME}")
        if published.tzinfo is None or (now or datetime.now(timezone.utc)) <= published:
            problems.append("the publication time is not in the past")
        assets = [a for a in record["assets"] if a["name"] == FREEZE_MANIFEST]
        if len(assets) != 1 or assets[0].get("digest") != f"sha256:{manifest_sha}":
            problems.append(f"the Release does not carry this {FREEZE_MANIFEST}")
        release = {"id": int(record["id"]), "url": str(record["html_url"]), "published_at": record["published_at"],
                   "freeze_manifest_sha256": manifest_sha}
        files, commit = dict(frozen["files"]), str(frozen["git_commit"])
        problems += [f"the freeze manifest does not list {rel}" for rel in (PREREG_DOC, *FROZEN_PATHS) if rel not in files]
        for rel, sha in sorted(files.items()):
            path = (repo_root / rel).resolve()
            if not path.is_relative_to(repo_root.resolve()) or not path.is_file():
                problems.append(f"missing file: {rel}")
            elif sha256_of(path) != sha:
                problems.append(f"SHA-256 mismatch: {rel}")
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"REFUSED: freeze manifest or Release record is incomplete ({type(exc).__name__}: {exc})") from exc
    tag, head = tag_commit(repo_root), _git(repo_root, "rev-parse", "-q", "--verify", "HEAD^{commit}").stdout.strip()
    if not head or tag != head:
        problems.append(f"tag {TAG_NAME} points to {tag[:12]}, but HEAD is {head[:12]}")
    if commit != head:
        problems.append(f"the freeze manifest was written for commit {commit[:12]}, but HEAD is {head[:12]}")
    if problems:
        raise SystemExit("REFUSED: this is not the published study:\n" + "\n".join(problems))
    return frozen, {**release, "commit": head}


# ---------------------------------------------------------------------------
# Files of the items
# ---------------------------------------------------------------------------
def item_files(case_dir: Path, part: str = "") -> dict[str, str]:
    """SHA-256 of every file of one item, by its path inside the item; `part` limits it to `input` or `hidden`."""
    return {
        p.relative_to(case_dir).as_posix(): sha256_of(p) if p.is_file() and not p.is_symlink() else "not a regular file"
        for p in sorted((case_dir / part).rglob("*")) if p.is_symlink() or not p.is_dir()
    }


def changed_item_files(pool: Path, instances: list[dict[str, Any]], part: str = "") -> dict[str, list[str]]:
    """Item -> its files that are changed, missing or new against the manifest. Nothing outside `part` is opened."""
    out: dict[str, list[str]] = {}
    for m in instances:
        want = {rel: sha for rel, sha in m.get("files", {}).items() if not part or rel.startswith(f"{part}/")}
        have = item_files(pool / m["case"], part)
        bad = [f"{rel} is {'new' if rel not in want else 'missing' if rel not in have else 'changed'}"
               for rel in sorted(want.keys() | have.keys()) if want.get(rel) != have.get(rel)]
        if bad or not want:
            out[m["case"]] = bad or ["the manifest records no files"]
    return out


def require_item_files(pool: Path, instances: list[dict[str, Any]], part: str = "") -> None:
    changed = changed_item_files(pool, instances, part)
    if changed:
        rows = [f"{case}: {x}" for case, bad in changed.items() for x in bad]
        raise SystemExit(f"REFUSED: {len(changed)} items are not those of manifest.json:\n" + "\n".join(rows[:10]))


# ---------------------------------------------------------------------------
# Receipts next to the pool
# ---------------------------------------------------------------------------
def _write_receipt(pool: Path, name: str, content: dict[str, Any]) -> dict[str, Any]:
    receipt = {"pool_manifest_sha256": sha256_of(pool / "manifest.json"), **content}
    (pool / name).write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return receipt


def write_generation_receipt(pool: Path, release: dict[str, Any]) -> dict[str, Any]:
    """Written once the pool is complete, so the time in it is after the publication that was checked before."""
    return _write_receipt(pool, GENERATION_RECEIPT, {
        "release_id": release["id"], "release_url": release["url"], "release_published_at": release["published_at"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })


def write_blind_check_receipt(pool: Path, counts: dict[str, int]) -> dict[str, Any]:
    return _write_receipt(pool, BLIND_CHECK_RECEIPT, {
        "passed": True, "counts": counts,
        "verifier_sha256": sha256_of(REPO_ROOT / "scripts/verify_v3_depth_offline.py"),
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })


def require_receipts(pool: Path, release: dict[str, Any]) -> dict[str, Any]:
    """Both receipts of this pool, for `config.json`; refuse if one is missing or belongs to something else."""
    want = sha256_of(pool / "manifest.json")
    generated, _ = _read_json(pool / GENERATION_RECEIPT, f"receipt of the generator ({GENERATION_RECEIPT})")
    checked, _ = _read_json(pool / BLIND_CHECK_RECEIPT, f"receipt of the blind check ({BLIND_CHECK_RECEIPT})")
    problems = [f"{name} belongs to another pool" for name, r in ((GENERATION_RECEIPT, generated), (BLIND_CHECK_RECEIPT, checked))
                if r.get("pool_manifest_sha256") != want]
    if (generated.get("release_id"), generated.get("release_published_at")) != (release["id"], release["published_at"]):
        problems.append(f"{GENERATION_RECEIPT} names another Release")
    if checked.get("passed") is not True or checked.get("verifier_sha256") != sha256_of(REPO_ROOT / "scripts/verify_v3_depth_offline.py"):
        problems.append(f"{BLIND_CHECK_RECEIPT} does not record a pass of the present verifier")
    if problems:
        raise SystemExit("REFUSED: the receipts do not fit the pool:\n" + "\n".join(problems))
    return {"generation_receipt": generated, "blind_check_receipt": checked}


# ---------------------------------------------------------------------------
# Time zone databases
# ---------------------------------------------------------------------------
# Runs unchanged on both sides: finds the transition days and their time origins with the local database.
ORIGINS_CODE = """
import json, os, sys, zoneinfo
from datetime import date, datetime, timedelta, timezone
zones, (first, last) = json.loads(sys.argv[1])
version = "unknown"
for folder in reversed(zoneinfo.TZPATH):
    try:
        version = open(os.path.join(folder, "tzdata.zi")).readline().split()[-1]
    except OSError:
        pass
origins = {}
for city, name in zones.items():
    tz, day = zoneinfo.ZoneInfo(name), date(first, 1, 1)
    while day.year <= last:
        a, b = (datetime(day.year, day.month, day.day, h, tzinfo=tz) for h in (0, 12))
        if a.utcoffset() != b.utcoffset():
            origins[city + " " + day.isoformat()] = (b.astimezone(timezone.utc) - timedelta(hours=12)).isoformat()
        day += timedelta(days=1)
print(json.dumps({"version": version, "python": sys.version.split()[0], "origins": origins}))
"""


def _origins(cmd: list[str], zones: dict[str, str]) -> dict[str, Any]:
    arg = json.dumps([zones, [FORMAL_YEARS[0], PILOT_YEARS[1]]])
    p = subprocess.run([*cmd, "-c", ORIGINS_CODE, arg], capture_output=True, text=True, timeout=120, check=False)
    if p.returncode != 0:
        raise SystemExit(f"REFUSED: the time origins could not be computed with {cmd[0]}: {p.stderr.strip()[-300:]}")
    return json.loads(p.stdout)


def check_timezones(zones: dict[str, str]) -> dict[str, Any]:
    """Versions of both databases; refuse unless host and container give the same origin on every transition day."""
    from eval_kernel import OCI_IMAGE

    if shutil.which("podman") is None:
        raise SystemExit("REFUSED: `podman` is not on PATH, so the time zones of the container cannot be compared")
    host = _origins([sys.executable, "-B"], zones)
    box = _origins(["podman", "run", "--rm", "--network=none", OCI_IMAGE, "python3"], zones)
    differ = sorted(k for k in host["origins"].keys() | box["origins"].keys() if host["origins"].get(k) != box["origins"].get(k))
    if differ:
        raise SystemExit(f"REFUSED: host ({host['version']}) and container ({box['version']}) disagree on {differ[:5]}")
    formal = {k: v for k, v in host["origins"].items() if int(k.split()[1][:4]) <= FORMAL_YEARS[1]}
    if len(formal) != 8 * len(zones):
        raise SystemExit(f"REFUSED: {len(formal)} formal transition days, expected {8 * len(zones)}")
    return {
        "host_tzdata": host["version"], "container_tzdata": box["version"],
        "host_python": host["python"], "container_python": box["python"],
        "n_formal_days_equal": len(formal), "n_days_equal": len(host["origins"]),
        "origins_sha256": hashlib.sha256(json.dumps(host["origins"], sort_keys=True).encode()).hexdigest(),
    }
