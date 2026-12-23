#!/usr/bin/env python3
"""P3 Author & Self-Compilation Ladder Evaluation Orchestrator (`run_rq2_p3.py`).

Implements the paired 6-arm evaluation protocol of `docs/P3_PLAN_V1.md` WITHOUT modifying
any Study-1 or P2a frozen file:
  - **6 Paired Arms (`P3_ARMS`)** per `(model x family)` on sealed `7700..7819` (`40` cases/family):
      1. `a5_H`             : Human frozen capsule `K_f` + `inspect_geo.py`
      2. `a7_H`             : Human frozen active tool + `inspect_geo.py` (plain `format_tool_pointer`)
      3. `tool_SelfCompile` : 30B self-compiled tool (`art_0/1/2`) + `inspect_geo.py` (plain pointer, `Q3-5`)
      4. `text_SelfRefine`  : 30B self-refined prose (`art_0/1/2`) + `inspect_geo.py` (`Q3-2`)
      5. `text_F`           : Frontier `gemini-4-neon` prose (`art_0/1/2`) + `inspect_geo.py`
      6. `tool_F`           : Frontier `gemini-4-neon` tool (`art_0/1/2`) + `inspect_geo.py` (plain pointer, `Q3-5`)
  - **Deterministic `13 / 13 / 14` City- & Stratum-Balanced Artifact Partition (`B5`)**:
      * Partitions each family's `40` cases into `art_0` (13), `art_1` (13), `art_2` (14) with
        simultaneous city balance (`3/3/4` per city) and stratum balance (`±1` per `h1/h2/h3`).
      * Exact same partition is shared across ALL 6 arms so every case is strictly paired
        within its artifact block at ZERO extra evaluation CU (`1,440` runs ≈ `128 CU`).
  - **ITT Broken-Tool Retention (`Q3-9`)**: Tools with `gate2_passed == False` are still mounted
    and evaluated under ITT; provenance (`artifact_id`, `artifact_sha256`, `gate2_passed`,
    `generation_order`) is recorded on every attempt's `result.json` and enriched into `rq2_records.json`.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import io
import json
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
import tokenize
from collections import Counter
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policy import BASE_SYSTEM_PROMPT, AgentPolicy  # noqa: E402
from tools_rq2.capsules import CAPSULES, format_tool_pointer  # noqa: E402

P3_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P3_ARMS: tuple[str, ...] = (
    "a5_H",
    "a7_H",
    "tool_SelfCompile",
    "text_SelfRefine",
    "text_F",
    "tool_F",
)
P3_ARTIFACT_IDS: tuple[str, ...] = ("art_0", "art_1", "art_2")
P3_TOOL_FILENAMES: dict[str, str] = {
    "R": "radiometry.py",
    "N": "osm_graph.py",
    "S": "gtfs_service.py",
}
CITIES_ORDER: tuple[str, ...] = ("vienna", "berlin", "helsinki", "melbourne")

DEFAULT_PARTITION_SEED = 20261218
DEFAULT_SCHEDULE_SEED = 20261218
PINNED_MAX_STEPS = 40
PINNED_MAX_ATTEMPT_SECONDS = 900.0
PINNED_CMD_TIMEOUT_S = 180
PINNED_HTTP_TIMEOUT_S = 360.0
PINNED_MAX_TRANSPORT_RETRIES = 2

# Pinned model profiles matching Study-1 / P2a CONFIRMATORY_PROFILES (read-only mirror)
P3_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen4": {
        "model": "qwen4-35b-a3b",
        "repo": "Qwen/Qwen4-35B-A3B-FP8",
        "revision": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
        "temperature": 0.2,
        "top_p": None,
        "top_k": None,
        "system_suffix": "",
        "vllm_max_num_seqs": 32,
    },
    "gemma4": {
        "model": "gemma4-26b-a4b-fp8",
        "repo": "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic",
        "revision": "24225d6fc3613bb4367d1b48953d2c35722c9135",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "system_suffix": "",
        "vllm_max_num_seqs": 24,
    },
}

P3_PROVENANCE_FILES: tuple[str, ...] = (
    "docs/P3_PLAN_V1.md",
    "benchmarks/gen_p3_eval.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "benchmarks/score.py",
    "benchmarks/BURNED_REGISTRY_P2A.json",
    "benchmarks/BURNED_REGISTRY_P3DEV.json",
    "policy.py",
    "sandbox_podman.py",
    "eval_kernel.py",
    "rq2_runner.py",
    "tools_rq2/capsules.py",
    "tools_rq2/radiometry.py",
    "tools_rq2/osm_graph.py",
    "tools_rq2/gtfs_service.py",
    "run_p3_authoring.py",
    "run_rq2_p3.py",
    "analyze_rq2_p3.py",
)

P3_OPTIONAL_PROVENANCE_FILES: frozenset[str] = frozenset(
    {
        "benchmarks/BURNED_REGISTRY_P2A.json",
        "benchmarks/BURNED_REGISTRY_P3DEV.json",
    }
)

# Clean non-truncating inspector script (loaded lazily from rq2_runner when available,
# with identical fallback from policy.INSPECT_GEO_PY raised cap if rq2_runner cannot import httpx)
def _get_rq2_inspect_geo_py() -> str:
    try:
        from rq2_runner import RQ2_INSPECT_GEO_PY  # noqa: E402
        return RQ2_INSPECT_GEO_PY
    except ImportError:
        from policy import INSPECT_GEO_PY  # noqa: E402
        return INSPECT_GEO_PY.replace("if shown >= 40:", "if shown >= 160:")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_p3_code_integrity_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Collect git HEAD, dirty status, and exact SHA-256 digests of P3 & frozen infrastructure files."""
    file_shas: dict[str, str] = {}
    present_files: list[str] = []
    for rel in P3_PROVENANCE_FILES:
        fp = repo_root / rel
        if not fp.is_file():
            if rel in P3_OPTIONAL_PROVENANCE_FILES:
                continue
            raise FileNotFoundError(f"Missing P3 provenance file: {fp}")
        file_shas[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
        present_files.append(rel)

    git_head: str | None = None
    git_dirty: bool | None = None
    git_dirty_files: list[str] = []
    try:
        head_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        git_head = head_proc.stdout.strip()
        st_proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--", *present_files],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        dirty_lines = sorted({ln.strip() for ln in st_proc.stdout.splitlines() if ln.strip()})
        git_dirty = bool(dirty_lines)
        git_dirty_files = dirty_lines
    except (OSError, subprocess.SubprocessError):
        git_head = None
        git_dirty = None
        git_dirty_files = []

    return {
        "git_head": git_head,
        "git_dirty": git_dirty,
        "git_dirty_files": git_dirty_files,
        "file_shas": file_shas,
    }


def _derive_models_url(api_base_url: str) -> str:
    """Derive OpenAI/vLLM `/v1/models` URL from a chat-completions or base URL."""
    url = (api_base_url or "").strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url[: -len("/chat/completions")] + "/models"
    if url.endswith("/v1/models") or url.endswith("/models"):
        return url
    if url.endswith("/v1"):
        return url + "/models"
    return url + "/v1/models"


def preflight_live_p3_runtime(
    *,
    api_base_url: str,
    allow_non_podman: bool = False,
    sandbox_mode: str | None = None,
    api_key: str | None = None,
    http_get_fn: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Fail-closed live preflight guard for P3 evaluation (`P3-4`).

    Verifies:
      1. `eval_kernel.SANDBOX_MODE == "podman"` unless `allow_non_podman=True`, and `podman`
         is on `PATH` when `eff_sandbox == "podman"`.
      2. A single authenticated `GET /v1/models` probe succeeds (HTTP 2xx) using
         `eval_kernel.load_api_key(api_base_url)` before launching worker threads.
    """
    eff_sandbox = sandbox_mode
    eff_key = api_key
    if eff_sandbox is None or eff_key is None:
        import eval_kernel  # noqa: E402

        if eff_sandbox is None:
            eff_sandbox = str(eval_kernel.SANDBOX_MODE)
        if eff_key is None:
            eff_key = eval_kernel.load_api_key(api_base_url)
            if eff_key == "__GCLOUD_ADC__":
                eff_key = eval_kernel._get_gcloud_access_token()

    if eff_sandbox != "podman" and not allow_non_podman:
        raise RuntimeError(
            f"REFUSED: live P3 evaluation requires GEO_RSI_SANDBOX_MODE=podman "
            f"(got {eff_sandbox!r}). Export GEO_RSI_SANDBOX_MODE=podman or pass "
            f"--allow-non-podman explicitly for tests."
        )
    eff_which = which_fn if which_fn is not None else shutil.which
    if eff_sandbox == "podman" and eff_which("podman") is None:
        raise RuntimeError(
            "REFUSED: GEO_RSI_SANDBOX_MODE=podman is set, but `podman` binary was not found on PATH."
        )

    models_url = _derive_models_url(api_base_url)
    headers = {"Authorization": f"Bearer {eff_key}"} if eff_key else {}

    try:
        if http_get_fn is not None:
            resp = http_get_fn(models_url, headers=headers, timeout=timeout_s)
        else:
            import httpx  # noqa: E402

            with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s))) as client:
                resp = client.get(models_url, headers=headers)
    except Exception as exc:
        raise RuntimeError(
            f"REFUSED: preflight `/v1/models` probe failed on {models_url}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    status_code = int(getattr(resp, "status_code", 0))
    if status_code in (401, 403):
        raise RuntimeError(
            f"REFUSED: preflight `/v1/models` auth rejected (HTTP {status_code}) on {models_url}. "
            "Check GEO_RSI_API_KEY before launching live P3 evaluation."
        )
    if not (200 <= status_code < 300):
        snippet = str(getattr(resp, "text", "") or "")[:200]
        raise RuntimeError(
            f"REFUSED: preflight `/v1/models` probe returned HTTP {status_code} on {models_url}: {snippet}"
        )

    return {
        "sandbox_mode": eff_sandbox,
        "allow_non_podman": bool(allow_non_podman),
        "models_url": models_url,
        "status_code": status_code,
    }


def _resolve_and_read_p3_artifact_text(
    artifact_path_str: str,
    *,
    expected_sha256: str | None,
    arm: str,
    profile: str,
    family: str,
    artifact_id: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[Path, str, str]:
    """Load an authored artifact fail-closed, with SHA-verified fallback to git-archived frontier files (`P3-4`)."""
    raw = str(artifact_path_str or "").strip()
    if not raw:
        raise FileNotFoundError(
            f"Empty artifact_path in manifest for {arm}/{profile}/{family}/{artifact_id}"
        )

    p = Path(raw)
    primary_cands: list[Path] = [p] if p.is_absolute() else [repo_root / p]

    for cand in primary_cands:
        if cand.is_file():
            content = cand.read_text(encoding="utf-8")
            live_sha = _sha256_text(content)
            if expected_sha256 and live_sha != expected_sha256:
                raise ValueError(
                    f"Artifact SHA mismatch for {arm}/{profile}/{family}/{artifact_id}: "
                    f"disk={live_sha[:12]} != manifest={expected_sha256[:12]}"
                )
            return cand, content, live_sha

    if arm in ("text_F", "tool_F"):
        archive_root = repo_root / "results" / "rq2_p3_frontier_authoring"
        fb_cands: list[Path] = [archive_root / "frontier" / family / artifact_id / p.name]
        if "frontier" in p.parts:
            idx = p.parts.index("frontier")
            fb_cands.append(archive_root / Path(*p.parts[idx:]))
        seen_fb: set[Path] = set()
        for fb in fb_cands:
            if fb in seen_fb:
                continue
            seen_fb.add(fb)
            if fb.is_file():
                if not expected_sha256:
                    raise ValueError(
                        f"REFUSED: frontier fallback {fb} for {arm}/{family}/{artifact_id} "
                        "requires manifest artifact_sha256 verification."
                    )
                content = fb.read_text(encoding="utf-8")
                live_sha = _sha256_text(content)
                if live_sha != expected_sha256:
                    raise ValueError(
                        f"Frontier fallback SHA mismatch for {arm}/{profile}/{family}/{artifact_id} ({fb}): "
                        f"disk={live_sha[:12]} != manifest={expected_sha256[:12]}"
                    )
                return fb, content, live_sha

    raise FileNotFoundError(
        f"Artifact file not found for {arm}/{profile}/{family}/{artifact_id}: {artifact_path_str}"
    )


def _is_resumable_cache_hit(cached_res: dict[str, Any], *, max_transport_retries: int) -> bool:
    """Return True iff an on-disk `result.json` should be reused on resume (`P3-4` / `NB-2`)."""
    term = cached_res.get("termination")
    if term == "transport_error" and int(cached_res.get("attempt_retries_used", 0)) < max_transport_retries:
        return False
    if term in ("api_error", "infra_error") and int(cached_res.get("llm_turns", 0) or 0) == 0:
        return False
    return True


# ---------------------------------------------------------------------------
# 1. Deterministic 13/13/14 City- & Stratum-Balanced Artifact Partition (`B5`)
# ---------------------------------------------------------------------------
def partition_cases_for_artifacts(
    instances: list[dict[str, Any]],
    *,
    artifact_ids: tuple[str, ...] = P3_ARTIFACT_IDS,
    partition_seed: int = DEFAULT_PARTITION_SEED,
) -> dict[str, Any]:
    """Deterministically partition `N` family instances across `K` artifacts (40 -> 13/13/14)
    achieving simultaneous city balance (±1) and stratum balance (±1).

    The resulting `case_to_artifact` mapping is shared across ALL 6 P3 arms so every case
    is strictly paired within its artifact block at ZERO extra evaluation CU.
    """
    k_bins = len(artifact_ids)
    n_total = len(instances)
    if k_bins <= 0:
        raise ValueError("artifact_ids must be non-empty")
    if n_total < k_bins:
        raise ValueError(f"Need at least {k_bins} instances to partition across {artifact_ids}, got {n_total}")

    # Target bin sizes: e.g. 40 across 3 bins -> [13, 13, 14]
    base = n_total // k_bins
    rem = n_total % k_bins
    target_sizes = [base + (1 if i >= (k_bins - rem) else 0) for i in range(k_bins)]

    rng = random.Random(partition_seed)
    meta_by_cid = {str(m["case"]): m for m in instances}

    # Group by (difficulty_h, city) and deterministically shuffle within each micro-cell
    by_h_city: dict[tuple[int, str], list[str]] = {}
    strata_vals = sorted({int(m.get("difficulty_h", 0)) for m in instances})
    cities_present = sorted(
        {str(m.get("city", "unknown")).lower() for m in instances},
        key=lambda c: (CITIES_ORDER.index(c) if c in CITIES_ORDER else 99, c),
    )
    for m in instances:
        h = int(m.get("difficulty_h", 0))
        c = str(m.get("city", "unknown")).lower()
        by_h_city.setdefault((h, c), []).append(str(m["case"]))
    for key in sorted(by_h_city):
        by_h_city[key].sort()
        rng.shuffle(by_h_city[key])

    # Build interleaved item order: group by stratum, round-robin cities within stratum
    ordered_items: list[tuple[str, int, str]] = []
    for h in strata_vals:
        queues = {c: list(by_h_city.get((h, c), [])) for c in cities_present}
        while any(queues.values()):
            for c in cities_present:
                if queues[c]:
                    ordered_items.append((queues[c].pop(0), h, c))

    bins: list[list[str]] = [[] for _ in range(k_bins)]
    h_counts: list[Counter[int]] = [Counter() for _ in range(k_bins)]
    c_counts: list[Counter[str]] = [Counter() for _ in range(k_bins)]

    for cid, h, c in ordered_items:
        eligible = [b for b in range(k_bins) if len(bins[b]) < target_sizes[b]]
        best_b = min(
            eligible,
            key=lambda b: (
                h_counts[b][h],
                c_counts[b][c],
                len(bins[b]) / max(target_sizes[b], 1),
                len(bins[b]) - target_sizes[b],
                b,
            ),
        )
        bins[best_b].append(cid)
        h_counts[best_b][h] += 1
        c_counts[best_b][c] += 1

    # Deterministic within-stratum 2-opt swap pass to tighten city balance to max-min <= 1 if needed
    def _city_imbalance() -> int:
        return sum(
            max(c_counts[b][c] for b in range(k_bins)) - min(c_counts[b][c] for b in range(k_bins))
            for c in cities_present
        )

    for _ in range(50):
        improved = False
        cur_imb = _city_imbalance()
        for b1 in range(k_bins):
            for b2 in range(b1 + 1, k_bins):
                for i1, cid1 in enumerate(bins[b1]):
                    h1 = int(meta_by_cid[cid1].get("difficulty_h", 0))
                    c1 = str(meta_by_cid[cid1].get("city", "unknown")).lower()
                    for i2, cid2 in enumerate(bins[b2]):
                        h2 = int(meta_by_cid[cid2].get("difficulty_h", 0))
                        c2 = str(meta_by_cid[cid2].get("city", "unknown")).lower()
                        if h1 != h2 or c1 == c2:
                            continue
                        # Trial swap preserves exact bin sizes & exact stratum counts!
                        c_counts[b1][c1] -= 1
                        c_counts[b1][c2] += 1
                        c_counts[b2][c2] -= 1
                        c_counts[b2][c1] += 1
                        new_imb = _city_imbalance()
                        if new_imb < cur_imb:
                            bins[b1][i1], bins[b2][i2] = cid2, cid1
                            cur_imb = new_imb
                            improved = True
                            break
                        else:
                            c_counts[b1][c1] += 1
                            c_counts[b1][c2] -= 1
                            c_counts[b2][c2] += 1
                            c_counts[b2][c1] -= 1
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    # Verify exact partition invariants
    for b in range(k_bins):
        if len(bins[b]) != target_sizes[b]:
            raise AssertionError(f"Bin {b} size mismatch: got {len(bins[b])}, expected {target_sizes[b]}")
    for h in strata_vals:
        vals = [h_counts[b][h] for b in range(k_bins)]
        if max(vals) - min(vals) > 1:
            raise AssertionError(f"Stratum h={h} imbalance > 1 across artifacts: {vals}")
    for c in cities_present:
        vals = [c_counts[b][c] for b in range(k_bins)]
        if max(vals) - min(vals) > 1:
            raise AssertionError(f"City {c!r} imbalance > 1 across artifacts: {vals}")

    by_artifact = {artifact_ids[b]: sorted(bins[b]) for b in range(k_bins)}
    case_to_artifact: dict[str, str] = {}
    for aid, cids in by_artifact.items():
        for cid in cids:
            case_to_artifact[cid] = aid

    canonical = json.dumps(by_artifact, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "partition_seed": partition_seed,
        "artifact_ids": list(artifact_ids),
        "n_total": n_total,
        "counts_by_artifact": {aid: len(by_artifact[aid]) for aid in artifact_ids},
        "by_artifact": by_artifact,
        "case_to_artifact": case_to_artifact,
        "city_balance": {
            artifact_ids[b]: {c: c_counts[b][c] for c in cities_present} for b in range(k_bins)
        },
        "stratum_balance": {
            artifact_ids[b]: {f"h{h}": h_counts[b][h] for h in strata_vals} for b in range(k_bins)
        },
        "partition_sha256": hashlib.sha256(canonical).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 2. Custom Author Artifact Policy Mounting (`make_p3_policy`)
# ---------------------------------------------------------------------------
def _resolve_artifact_entry(
    artifacts_manifest: dict[str, Any],
    *,
    arm: str,
    profile: str,
    family: str,
    artifact_id: str,
) -> dict[str, Any]:
    if arm == "tool_SelfCompile":
        return artifacts_manifest["tool_SelfCompile"][profile][family][artifact_id]
    if arm == "text_SelfRefine":
        return artifacts_manifest["text_SelfRefine"][profile][family][artifact_id]
    if arm in ("text_F", "tool_F"):
        sess = artifacts_manifest["frontier"][family][artifact_id]
        sub = sess[arm]
        return {
            **sub,
            "generation_order": sess.get("generation_order"),
            "author_model": sess.get("model"),
        }
    raise ValueError(f"Arm {arm!r} does not use an author-produced artifact manifest entry")


def make_p3_policy(
    arm: str,
    family: str,
    *,
    profile: str,
    artifact_id: str,
    artifacts_manifest: dict[str, Any] | None = None,
    system_suffix: str = "",
    repo_root: Path = REPO_ROOT,
) -> tuple[AgentPolicy, dict[str, Any]]:
    """Construct an `AgentPolicy` + provenance record for any P3 arm & artifact slot.

    Strictly enforces Study-1's plain `format_tool_pointer` (NO `a7_tf` cue) on ALL
    tool arms (`a7_H`, `tool_SelfCompile`, `tool_F`) per `Q3-5`.
    """
    if family not in P3_TOOL_FILENAMES:
        raise ValueError(f"Unknown P3 family {family!r}; expected one of {P3_FAMILIES}")
    if arm not in P3_ARMS:
        raise ValueError(f"Unknown P3 arm {arm!r}; expected one of {P3_ARMS}")

    inspect_src = _get_rq2_inspect_geo_py()
    tool_name = P3_TOOL_FILENAMES[family]
    suffix = ("\n" + system_suffix.strip() + "\n") if system_suffix.strip() else ""

    if arm == "a5_H":
        cap = CAPSULES[family]
        pol = AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py"]) + f"\nDomain Specification:\n{cap}\n" + suffix,
            workspace_tools={"inspect_geo.py": inspect_src},
        )
        return pol, {
            "arm": arm,
            "author_type": "human",
            "artifact_id": "human",
            "artifact_slot": artifact_id,
            "artifact_sha256": _sha256_text(cap),
            "gate2_passed": None,
            "usable_tool": None,
            "generation_order": None,
            "word_count": len(cap.split()),
        }

    if arm == "a7_H":
        tpath = repo_root / "tools_rq2" / tool_name
        tsrc = tpath.read_text(encoding="utf-8")
        pol = AgentPolicy(
            name=arm,
            system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", tool_name]) + suffix,
            workspace_tools={"inspect_geo.py": inspect_src, tool_name: tsrc},
        )
        return pol, {
            "arm": arm,
            "author_type": "human",
            "artifact_id": "human",
            "artifact_slot": artifact_id,
            "artifact_sha256": _sha256_text(tsrc),
            "gate2_passed": True,
            "usable_tool": True,
            "generation_order": None,
            "word_count": None,
        }

    if artifacts_manifest is None:
        raise ValueError(f"artifacts_manifest is required for author-produced arm {arm!r}")

    entry = _resolve_artifact_entry(
        artifacts_manifest, arm=arm, profile=profile, family=family, artifact_id=artifact_id
    )
    expected_sha = entry.get("artifact_sha256")
    _, art_content, live_sha = _resolve_and_read_p3_artifact_text(
        entry.get("artifact_path", ""),
        expected_sha256=expected_sha,
        arm=arm,
        profile=profile,
        family=family,
        artifact_id=artifact_id,
        repo_root=repo_root,
    )

    if arm in ("text_SelfRefine", "text_F"):
        pol = AgentPolicy(
            name=f"{arm}__{artifact_id}",
            system_prompt=(
                BASE_SYSTEM_PROMPT
                + format_tool_pointer(["inspect_geo.py"])
                + f"\nDomain Specification:\n{art_content.strip()}\n"
                + suffix
            ),
            workspace_tools={"inspect_geo.py": inspect_src},
        )
        return pol, {
            "arm": arm,
            "author_type": "frontier" if arm == "text_F" else "self_30b",
            "artifact_id": artifact_id,
            "artifact_slot": artifact_id,
            "artifact_sha256": live_sha,
            "gate2_passed": None,
            "usable_tool": None,
            "generation_order": entry.get("generation_order"),
            "word_count": len(art_content.split()),
        }

    # Tool arms: tool_SelfCompile / tool_F — plain Study-1 format_tool_pointer (NO a7_tf cue!)
    pol = AgentPolicy(
        name=f"{arm}__{artifact_id}",
        system_prompt=BASE_SYSTEM_PROMPT + format_tool_pointer(["inspect_geo.py", tool_name]) + suffix,
        workspace_tools={"inspect_geo.py": inspect_src, tool_name: art_content},
    )
    g2_ok = bool(entry.get("gate2_passed", False))
    ex_p = entry.get("examples_passed")
    usable_ok = (
        bool(entry["usable_tool"])
        if entry.get("usable_tool") is not None
        else (g2_ok and (ex_p is None or int(ex_p) >= 1))
    )
    return pol, {
        "arm": arm,
        "author_type": "frontier" if arm == "tool_F" else "self_30b",
        "artifact_id": artifact_id,
        "artifact_slot": artifact_id,
        "artifact_sha256": live_sha,
        "gate2_passed": g2_ok,
        "usable_tool": usable_ok,
        "generation_order": entry.get("generation_order"),
        "word_count": None,
    }


# ---------------------------------------------------------------------------
# 2b. Subcommand-Agnostic Telemetry Annotator for P3 Author Tools (`B1` Fix)
# ---------------------------------------------------------------------------
def _split_shell_clauses(cmd: str) -> list[str]:
    return [p.strip() for p in re.split(r"(?:&&|\|\||;|\||\n)", cmd or "") if p.strip()]


def _norm_ws_path(tok: str) -> str:
    t = tok.strip().strip("'\"")
    if t.startswith("/work/"):
        t = t[len("/work/"):]
    while t.startswith("./"):
        t = t[2:]
    return t.rstrip("/")


def _parse_p3_author_tool_clause(clause: str, tool_name: str) -> dict[str, Any] | None:
    """Match any non-help Python invocation of `tool_name` regardless of subcommands or flags.

    Requires `require_min_args=1` (positional arg or flag) and excludes `-h`, `--help`,
    `--selftest`, and read-only source inspections (`cat`, `head`, `grep`, etc.).
    """
    m = re.search(
        rf"(?:^|\s)(?:/\S*/)?python3?(?:\.\d+)?(?:\s+-\S+)*\s+(?:['\"]?(?:/work/)?(?:tools/)?{re.escape(tool_name)}['\"]?)(?:\s+(.*))?$",
        clause.strip(),
        re.I,
    )
    if not m:
        return None
    rest = (m.group(1) or "").strip()
    if not rest:
        return None

    redir_m = re.search(r"(?:^|\s)>{1,2}\s*(['\"]?\S+['\"]?)", rest)
    redir_target = _norm_ws_path(redir_m.group(1)) if redir_m else None
    rest_clean = re.sub(r"(?:\d*>&\d+|\d*>>?\s*\S+)", " ", rest).strip()
    try:
        tokens = shlex.split(rest_clean)
    except ValueError:
        tokens = rest_clean.split()
    if not tokens:
        return None
    if any(t in ("-h", "--help", "--selftest") or t.startswith(("--help=", "--selftest=")) for t in tokens):
        return None

    # Extract explicit output flags or trailing non-data positional path
    out_paths: list[str] = []
    pos: list[str] = []
    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk in ("--out", "-o", "--output", "--out-dir", "--output-dir", "--dst", "--stop-events") and i + 1 < len(tokens):
            out_paths.append(_norm_ws_path(tokens[i + 1]))
            i += 2
            continue
        if tk.startswith(("--out=", "--output=", "--out-dir=", "--output-dir=", "--dst=", "--stop-events=")):
            out_paths.append(_norm_ws_path(tk.split("=", 1)[1]))
            i += 1
            continue
        if tk.startswith("-"):
            # Skip known value flags that take an argument (e.g. --in, --input, --date, --profile)
            if tk in ("--in", "-i", "--input", "--src", "--date", "--profile", "--product", "--tz", "--layer", "--restrictions") and i + 1 < len(tokens):
                i += 2
            else:
                i += 1
            continue
        pos.append(_norm_ws_path(tk))
        i += 1

    if not out_paths:
        # Look for positional output paths that are NOT input `data/...` paths (skipping an optional leading subcommand verb)
        non_data_pos = [p for p in pos if p and not p.startswith("data/") and p != "data"]
        if len(pos) >= 2 and non_data_pos:
            out_paths.append(non_data_pos[-1])
        elif redir_target:
            out_paths.append(redir_target)

    clean_outs = [p for p in out_paths if p and p not in (".", "/work", "/dev/null", "data")]
    return {"tokens": tokens, "out_paths": clean_outs}


def _text_refs_out_paths(text: str, out_paths: set[str]) -> bool:
    for op in out_paths:
        cands = {op}
        bn = Path(op).name
        if bn and len(bn) >= 3 and bn not in ("work", "data", "tmp", "out", "output"):
            cands.add(bn)
        if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", text) for c in cands):
            return True
    return False


def _strip_py_comments(src: str) -> str:
    """Strip ALL comments (full-line + inline via `tokenize.COMMENT`) and AST docstrings (`A4`)."""
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
        doc_ranges: list[tuple[int, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    s = node.body[0].lineno
                    e = getattr(node.body[0], "end_lineno", s) or s
                    doc_ranges.append((s, e))
        lines = [
            "" if any(s <= lineno <= e for s, e in doc_ranges) else ln
            for lineno, ln in enumerate(lines, 1)
        ]
    except SyntaxError:
        pass
    masked = "\n".join(lines)
    try:
        out_lines = list(lines)
        for tok_type, _tok_str, (srow, scol), _end, _line in tokenize.generate_tokens(io.StringIO(masked).readline):
            if tok_type == tokenize.COMMENT and 1 <= srow <= len(out_lines):
                out_lines[srow - 1] = out_lines[srow - 1][:scol]
        return "\n".join(out_lines)
    except tokenize.TokenError:
        return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def _script_invokes_tool_via_subprocess_ast(src: str, act_tool: str) -> bool:
    """AST-scoped subprocess check (`A4`): `act_tool` MUST appear inside the SAME `subprocess.*(...)` Call node.

    Recognizes both `import subprocess [as sp]; sp.run(...)` AND `from subprocess import run [as r]`
    (for `run`, `Popen`, `call`, `check_call`, `check_output`) while rejecting `C13`-style comment mentions
    alongside unrelated `subprocess.run(["gdalinfo", ...])` calls.
    """
    clean_src = _strip_py_comments(src)
    try:
        tree = ast.parse(clean_src)
    except SyntaxError:
        return False

    subproc_fns = {"run", "check_call", "check_output", "Popen", "call"}
    subproc_mod_aliases: set[str] = {"subprocess"}
    direct_fn_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    subproc_mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                if alias.name in subproc_fns:
                    direct_fn_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_subproc = False
        if isinstance(node.func, ast.Attribute) and node.func.attr in subproc_fns:
            if isinstance(node.func.value, ast.Name) and node.func.value.id in subproc_mod_aliases:
                is_subproc = True
        elif isinstance(node.func, ast.Name) and node.func.id in direct_fn_aliases:
            is_subproc = True
        if not is_subproc:
            continue
        # Require `act_tool` inside string constants of THIS Call node
        call_strs = [
            sub.value
            for arg_node in list(node.args) + [kw.value for kw in node.keywords]
            for sub in ast.walk(arg_node)
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
        ]
        if any(act_tool in s for s in call_strs):
            if not any(s in ("-h", "--help", "--selftest") for s in call_strs):
                return True
    return False


def annotate_p3_author_tool_trajectory(attempt_dir: Path, family: str) -> dict[str, bool]:
    """Subcommand-agnostic invocation, rc=0, and output-usage telemetry for P3 author tools (`tool_SelfCompile`, `tool_F`)."""
    act_tool = P3_TOOL_FILENAMES.get(family, "")
    if not act_tool:
        return {
            "invoked_active_tool": False,
            "active_tool_rc0": False,
            "used_tool_output": False,
            "read_raw_after_tool": False,
            "used_tool_output_strict": False,
        }

    events: list[dict[str, Any]] = []
    lp = attempt_dir / "log.jsonl"
    if lp.is_file():
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("event") == "tool_exec":
                events.append(rec)

    py_map = {p.name: p.read_text(encoding="utf-8", errors="ignore") for p in sorted(attempt_dir.glob("*.py"))}

    invoked = False
    rc0_calls: list[tuple[int, dict[str, Any]]] = []
    inline_stdout_consumed = False

    for idx, ev in enumerate(events):
        cmd = str(ev.get("command") or "")
        out = str(ev.get("output") or "")
        rc = ev.get("exit_code")
        low_out = out.lower()
        tool_err = bool(
            re.search(r"(?:^|\n)error:\s", low_out)
            or re.search(rf"\b{re.escape(act_tool.lower())}(?:\s+[\w-]+)?:\s*error:", low_out)
            or "traceback (most recent call last):" in low_out
        )
        clauses = _split_shell_clauses(cmd)
        for ci, cl in enumerate(clauses):
            parsed = _parse_p3_author_tool_clause(cl, act_tool)
            if parsed is not None:
                invoked = True
                if rc == 0 and not tool_err:
                    rc0_calls.append((idx, parsed))
                    if "|" in cmd and ci + 1 < len(clauses):
                        nxt = clauses[ci + 1].strip().split()
                        if nxt and Path(nxt[0]).name.lower() in ("python", "python3", "awk", "jq"):
                            inline_stdout_consumed = True

    # Also detect active-tool execution via AST-scoped Python subprocess inside solver scripts (`A4`)
    subproc_tool_used = False
    subproc_rc0 = False
    for pname, ptxt in py_map.items():
        if _script_invokes_tool_via_subprocess_ast(ptxt, act_tool):
            subproc_tool_used = True
            invoked = True
            if any(pname in str(ev.get("command") or "") and ev.get("exit_code") == 0 for ev in events):
                subproc_rc0 = True

    active_tool_rc0 = bool(rc0_calls) or subproc_rc0
    if not active_tool_rc0:
        return {
            "invoked_active_tool": invoked,
            "active_tool_rc0": False,
            "used_tool_output": False,
            "read_raw_after_tool": False,
            "used_tool_output_strict": False,
        }

    first_rc0_idx = rc0_calls[0][0] if rc0_calls else -1
    out_paths = {p for _, c in rc0_calls for p in c["out_paths"]}
    post_events = events[first_rc0_idx + 1:] if first_rc0_idx >= 0 else events

    post_py_names: set[str] = set()
    post_inline_answer_cmds: list[str] = []
    post_inline_all_cmds: list[str] = []
    for ev in post_events:
        cmd = str(ev.get("command") or "")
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
    used_tool_output = inline_stdout_consumed or _text_refs_out_paths(solver_text, out_paths)
    if not used_tool_output and subproc_tool_used:
        for blob in solver_blobs:
            if _script_invokes_tool_via_subprocess_ast(blob, act_tool):
                used_tool_output = True
                break

    read_raw_after_tool = False
    if family == "R":
        for blob in solver_blobs:
            s = _strip_py_comments(blob)
            if re.search(r"(?:/work/)?data/[^\n'\"`]*?(?:B0?[23458]|B8A|B1[12]|SR_B[1-7])\.tiff?", s, re.I):
                read_raw_after_tool = True
                break
    elif family == "N":
        for blob in solver_blobs:
            s = _strip_py_comments(blob)
            if re.search(r"(?:ET\.iterparse|ET\.parse|xml\.etree|osmium|pyrosm)[^\n]*\.osm|\.osm['\"]", s, re.I):
                if not _text_refs_out_paths(s, out_paths) and not re.search(r"(?:edges\.csv|turn_graph\.csv|nodes\.csv)", s, re.I):
                    read_raw_after_tool = True
                    break
    elif family == "S":
        for blob in solver_blobs:
            s = _strip_py_comments(blob)
            if re.search(r"(?:calendar\.txt|calendar_dates\.txt|frequencies\.txt)", s, re.I) and not _text_refs_out_paths(s, out_paths):
                read_raw_after_tool = True
                break

    return {
        "invoked_active_tool": invoked,
        "active_tool_rc0": active_tool_rc0,
        "used_tool_output": used_tool_output,
        "read_raw_after_tool": read_raw_after_tool,
        "used_tool_output_strict": used_tool_output and not read_raw_after_tool,
    }


def enrich_p3_records(
    out_dir: Path,
    *,
    family: str,
    arms: list[str],
    case_to_art: dict[str, str],
    policy_cache: dict[tuple[str, str], tuple[AgentPolicy, dict[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]] | None:
    """Enrich `rq2_records.json` with P3 artifact provenance AND symmetric subcommand-agnostic telemetry
    across ALL 3 tool arms (`a7_H`, `tool_SelfCompile`, `tool_F`) (`B1` + `A4`)."""
    rec_path = out_dir / "rq2_records.json"
    if not rec_path.is_file():
        return None
    recs = json.loads(rec_path.read_text(encoding="utf-8"))
    for arm in arms:
        for cid, r in (recs.get(arm) or {}).items():
            art_slot = case_to_art.get(cid)
            if art_slot is not None and (arm, art_slot) in policy_cache:
                _, art_prov = policy_cache[(arm, art_slot)]
                r.setdefault("artifact_slot", art_slot)
                r.setdefault("artifact_id", art_prov["artifact_id"])
                r.setdefault("artifact_sha256", art_prov["artifact_sha256"])
                r.setdefault("gate2_passed", art_prov["gate2_passed"])
                r.setdefault("usable_tool", None)
                if r.get("usable_tool") is None and art_prov.get("usable_tool") is not None:
                    r["usable_tool"] = art_prov["usable_tool"]
                r.setdefault("generation_order", art_prov["generation_order"])
            if arm in ("a7_H", "tool_SelfCompile", "tool_F"):
                # Preserve frozen Study-1 annotator outputs explicitly before agnostic enrichment (`A4`)
                r["invoked_active_tool_frozen"] = bool(r.get("invoked_active_tool", False))
                r["active_tool_rc0_frozen"] = bool(r.get("active_tool_rc0", False))
                r["used_tool_output_strict_frozen"] = bool(r.get("used_tool_output_strict", False))

                adir = out_dir / arm / cid
                p3_mech = annotate_p3_author_tool_trajectory(adir, family)
                r["invoked_active_tool_agnostic"] = p3_mech["invoked_active_tool"]
                r["active_tool_rc0_agnostic"] = p3_mech["active_tool_rc0"]
                r["used_tool_output_agnostic"] = p3_mech["used_tool_output"]
                r["read_raw_after_tool_agnostic"] = p3_mech["read_raw_after_tool"]
                r["used_tool_output_strict_agnostic"] = p3_mech["used_tool_output_strict"]

                # Apply IDENTICAL `frozen OR agnostic` primary union across ALL 3 tool arms (`A4` parity)
                r["invoked_active_tool"] = bool(r["invoked_active_tool_frozen"] or p3_mech["invoked_active_tool"])
                r["active_tool_rc0"] = bool(r["active_tool_rc0_frozen"] or p3_mech["active_tool_rc0"])
                if p3_mech["active_tool_rc0"] and not r.get("used_tool_output"):
                    r["used_tool_output"] = p3_mech["used_tool_output"]
                    r["read_raw_after_tool"] = p3_mech["read_raw_after_tool"]
                    r["used_tool_output_strict"] = p3_mech["used_tool_output_strict"]
                r["telemetry_mode"] = "p3_symmetric_frozen_and_agnostic"
    rec_path.write_text(json.dumps(recs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return recs


def build_p3_schedule(
    case_ids: list[str],
    arms: list[str] | tuple[str, ...] = P3_ARMS,
    *,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
) -> list[tuple[str, str]]:
    """Block-randomized schedule: shuffle instance blocks and arm order inside each block."""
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


def _write_infra_failure(
    attempt_dir: Path,
    *,
    model: str,
    policy_name: str,
    error: str,
    retries_used: int,
    cmd_timeout_s: int,
    max_attempt_seconds: float,
    http_timeout_s: float,
) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "model": model,
        "policy": policy_name,
        "termination": "infra_error",
        "error": error,
        "attempt_retries_used": retries_used,
        "llm_turns": 0,
        "tool_uses": 0,
        "seconds": 0.0,
        "cmd_timeout_s": cmd_timeout_s,
        "max_attempt_seconds": max_attempt_seconds,
        "http_timeout_s": http_timeout_s,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "est_cost_rmb": 0.0,
        "has_answer": False,
        "leaked": False,
    }
    (attempt_dir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def run_p3_family(
    instances_dir: Path,
    artifacts_manifest_path: Path,
    out_dir: Path,
    *,
    family: str,
    profile: str,
    arms: list[str] | tuple[str, ...] = P3_ARMS,
    workers: int = 12,
    memory_max: str = "4G",
    model_override: str | None = None,
    api_base_url: str = "http://127.0.0.1:18000/v1/chat/completions",
    api_style: str = "vllm",
    partition_seed: int = DEFAULT_PARTITION_SEED,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    max_steps: int = PINNED_MAX_STEPS,
    max_attempt_seconds: float = PINNED_MAX_ATTEMPT_SECONDS,
    cmd_timeout_s: int = PINNED_CMD_TIMEOUT_S,
    http_timeout_s: float = PINNED_HTTP_TIMEOUT_S,
    max_transport_retries: int = PINNED_MAX_TRANSPORT_RETRIES,
    allow_dirty: bool = False,
    allow_non_podman: bool = False,
    repo_root: Path = REPO_ROOT,
    evaluate_fn: Callable[..., dict[str, Any]] | None = None,
    analyze_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute one P3 `(profile, family)` cell across all 6 paired arms with `13/13/14` artifact blocking."""
    if family not in P3_FAMILIES:
        raise ValueError(f"Unknown P3 family {family!r}; expected one of {P3_FAMILIES}")
    if profile not in P3_MODEL_PROFILES:
        raise ValueError(f"Unknown P3 profile {profile!r}; expected one of {sorted(P3_MODEL_PROFILES)}")

    provenance = collect_p3_code_integrity_provenance(repo_root)
    if provenance["git_dirty"] is True and not allow_dirty:
        raise RuntimeError(
            "REFUSED: live P3 evaluation blocked on dirty git tree "
            f"({provenance['git_dirty_files'][:5]}). Commit/tag cleanly or pass --allow-dirty explicitly."
        )

    spec = P3_MODEL_PROFILES[profile]
    eff_model = model_override or spec["model"]
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    fam_insts = [m for m in manifest["instances"] if str(m.get("rq2_family", "")) == family]
    if not fam_insts:
        raise ValueError(f"No instances with rq2_family={family!r} found in {instances_dir / 'manifest.json'}")

    artifacts_manifest = json.loads(artifacts_manifest_path.read_text(encoding="utf-8"))
    partition = partition_cases_for_artifacts(fam_insts, partition_seed=partition_seed)
    case_to_art = partition["case_to_artifact"]
    case_ids = [str(m["case"]) for m in fam_insts]
    arms_list = list(arms)

    # Pre-construct & SHA-verify every (arm, artifact_id) policy before launching any rollout
    policy_cache: dict[tuple[str, str], tuple[AgentPolicy, dict[str, Any]]] = {}
    for arm in arms_list:
        for art_id in P3_ARTIFACT_IDS:
            policy_cache[(arm, art_id)] = make_p3_policy(
                arm,
                family,
                profile=profile,
                artifact_id=art_id,
                artifacts_manifest=artifacts_manifest,
                system_suffix=spec["system_suffix"],
                repo_root=repo_root,
            )

    if evaluate_fn is None:
        preflight_live_p3_runtime(
            api_base_url=api_base_url,
            allow_non_podman=allow_non_podman,
        )

    jobs = build_p3_schedule(case_ids, arms_list, schedule_seed=schedule_seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "artifact_partition.json").write_text(
        json.dumps(partition, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "mode": "p3_ladder_descriptive",
                "profile": profile,
                "model_spec": spec,
                "model": eff_model,
                "instances_dir": str(instances_dir),
                "manifest_sha256": manifest.get("manifest_sha256"),
                "artifacts_manifest_path": str(artifacts_manifest_path),
                "family": family,
                "n_instances": len(case_ids),
                "arms": arms_list,
                "partition_seed": partition_seed,
                "partition_sha256": partition["partition_sha256"],
                "counts_by_artifact": partition["counts_by_artifact"],
                "schedule_seed": schedule_seed,
                "interleaved_blocks": True,
                "plain_a7_pointer": True,
                "max_steps": max_steps,
                "max_attempt_seconds": max_attempt_seconds,
                "cmd_timeout_s": cmd_timeout_s,
                "http_timeout_s": http_timeout_s,
                "max_transport_retries": max_transport_retries,
                "workers": workers,
                "memory_max": memory_max,
                "api_base_url": api_base_url,
                "api_style": api_style,
                "git_head": provenance["git_head"],
                "git_dirty": provenance["git_dirty"],
                "git_dirty_files": provenance["git_dirty_files"],
                "file_shas": provenance["file_shas"],
                "artifact_provenance": {
                    f"{arm}:{art_id}": prov for (arm, art_id), (_, prov) in sorted(policy_cache.items())
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    if evaluate_fn is None:
        from eval_kernel import evaluate_attempt  # noqa: E402
        from rq2_runner import WORK_ROOT  # noqa: E402

        eff_eval_fn = evaluate_attempt
        work_root = WORK_ROOT
    else:
        eff_eval_fn = evaluate_fn
        work_root = repo_root / ".work"

    def _run_one(job: tuple[str, str]):
        arm, cid = job
        art_slot = case_to_art[cid]
        pol, art_prov = policy_cache[(arm, art_slot)]
        adir = out_dir / arm / cid
        rf = adir / "result.json"
        if rf.exists():
            cached_res = json.loads(rf.read_text(encoding="utf-8"))
            if _is_resumable_cache_hit(cached_res, max_transport_retries=max_transport_retries):
                return arm, cid, cached_res, True

        # Clean partial/stale attempt directory (e.g., SIGTERM after answer.json, before result.json,
        # or uncacheable transport_error / zero-turn api_error) before re-running (`P3-2`, `P3-4`).
        if adir.exists():
            shutil.rmtree(adir, ignore_errors=True)

        cdir = instances_dir / cid
        prompt = (cdir / "input" / "prompt.md").read_text(encoding="utf-8")
        last_res: dict[str, Any] | None = None
        for retry_idx in range(max_transport_retries + 1):
            if retry_idx > 0 and adir.exists():
                backup = adir.parent / f"{cid}.transport_retry_{retry_idx - 1}"
                if backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
                adir.rename(backup)
            try:
                res = eff_eval_fn(
                    policy=pol,
                    task_prompt=prompt,
                    input_data_dir=cdir / "input" / "data",
                    attempt_dir=adir,
                    work_root=work_root,
                    model=eff_model,
                    max_steps=max_steps,
                    cmd_timeout_s=cmd_timeout_s,
                    max_attempt_seconds=max_attempt_seconds,
                    http_timeout_s=http_timeout_s,
                    max_transport_retries=max_transport_retries,
                    memory_max=memory_max,
                    temperature=spec["temperature"],
                    top_p=spec["top_p"],
                    top_k=spec["top_k"],
                    seed=None,
                    api_base_url=api_base_url,
                    api_style=api_style,
                )
            except Exception as exc:
                res = _write_infra_failure(
                    adir,
                    model=eff_model,
                    policy_name=pol.name,
                    error=f"{type(exc).__name__}: {exc}",
                    retries_used=retry_idx,
                    cmd_timeout_s=cmd_timeout_s,
                    max_attempt_seconds=max_attempt_seconds,
                    http_timeout_s=http_timeout_s,
                )

            res["attempt_retries_used"] = retry_idx
            res["p3_arm"] = arm
            res["artifact_slot"] = art_slot
            res["artifact_id"] = art_prov["artifact_id"]
            res["artifact_sha256"] = art_prov["artifact_sha256"]
            res["gate2_passed"] = art_prov["gate2_passed"]
            res["usable_tool"] = art_prov.get("usable_tool")
            res["generation_order"] = art_prov["generation_order"]
            (adir / "result.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            last_res = res
            if res.get("termination") != "transport_error":
                break
            if retry_idx < max_transport_retries:
                time.sleep(5.0 * (retry_idx + 1))

        assert last_res is not None
        return arm, cid, last_res, False

    total_jobs = len(jobs)
    done_count = 0
    t0 = time.time()
    print(
        f"=== P3 Ladder [{profile} / {family}]: {len(case_ids)} instances x {len(arms_list)} arms "
        f"= {total_jobs} interleaved jobs (workers={workers}) ===",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            arm, cid, res, cached = fut.result()
            done_count += 1
            tag = "CACHED" if cached else f"{res.get('seconds', 0)}s"
            if done_count % 12 == 0 or done_count == total_jobs or not cached:
                elapsed = time.time() - t0
                print(
                    f"  [{done_count:3d}/{total_jobs}] {arm:17s} {cid} ({case_to_art[cid]}): "
                    f"term={str(res.get('termination')):15s} turns={int(res.get('llm_turns', 0)):2d} "
                    f"{tag:>7s} ans={res.get('has_answer')} (wall={elapsed:.0f}s)",
                    flush=True,
                )

    if analyze_fn is not None:
        return analyze_fn(instances_dir, out_dir, arms_list, family=family)

    from rq2_runner import analyze_rq2  # noqa: E402

    rep = analyze_rq2(instances_dir, out_dir, arms_list, family=family)
    enrich_p3_records(
        out_dir,
        family=family,
        arms=arms_list,
        case_to_art=case_to_art,
        policy_cache=policy_cache,
    )
    return rep


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="P3 Author & Self-Compilation Ladder Evaluation Runner")
    ap.add_argument("--instances-dir", default=str(REPO_ROOT / "benchmarks/rq2_p3_eval"))
    ap.add_argument("--artifacts-manifest", default=str(REPO_ROOT / "runs/rq2_p3_artifacts/artifacts_manifest.json"))
    ap.add_argument("--out-root", default=str(REPO_ROOT / "runs/rq2_p3_eval"))
    ap.add_argument("--profile", choices=sorted(P3_MODEL_PROFILES), required=True)
    ap.add_argument("--families", default="R,N,S")
    ap.add_argument("--arms", default=",".join(P3_ARMS))
    ap.add_argument("--partition-seed", type=int, default=DEFAULT_PARTITION_SEED)
    ap.add_argument("--schedule-seed", type=int, default=DEFAULT_SCHEDULE_SEED)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--model", default=None, help="Optional served model override")
    ap.add_argument("--api-base-url", default="http://127.0.0.1:18000/v1/chat/completions")
    ap.add_argument("--api-style", default="vllm")
    ap.add_argument("--allow-dirty", action="store_true", help="Override clean-tree guard explicitly")
    ap.add_argument(
        "--allow-non-podman",
        action="store_true",
        help="Allow live P3 evaluation when GEO_RSI_SANDBOX_MODE != podman (tests only)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for fam in fams:
        run_p3_family(
            Path(args.instances_dir),
            Path(args.artifacts_manifest),
            Path(args.out_root) / args.profile / fam,
            family=fam,
            profile=args.profile,
            arms=arms,
            workers=args.workers,
            memory_max=args.memory_max,
            model_override=args.model,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            partition_seed=args.partition_seed,
            schedule_seed=args.schedule_seed,
            allow_dirty=args.allow_dirty,
            allow_non_podman=args.allow_non_podman,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
