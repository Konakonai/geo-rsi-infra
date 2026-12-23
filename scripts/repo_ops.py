#!/usr/bin/env python3
"""Executable operational helpers replacing copy-pasted Markdown snippets.

Subcommands:
- transport-audit: Outcome-blind per-arm transport/API error subtype summary.
- extract-serve-provenance: Split serve_ready.json into a chmod-0600 API key
  file and a secret-free provenance JSON (verifying pinned Gemma-4 template SHA).
- find-gis-python: Resolve host GIS Python dynamically via env var or .nix-env.
- mihomo-proxy: Read-only delay probe / safe node switch via local mihomo API
  without writing or printing the secret.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

EXPECTED_GEMMA4_TEMPLATE_SHA256 = (
    "afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927"
)
KNOWN_BROKEN_MIHOMO_NODES = frozenset({"TR-URnetwork"})


def classify_transport_error(err: str) -> str:
    """Classify an error string into a stable P4 transport error subtype."""
    low = err.lower()
    if any(
        k in low
        for k in (
            "connecterror",
            "connection refused",
            "connection reset",
            "remoteprotocolerror",
        )
    ):
        return "connect_error"
    if any(k in low for k in ("readtimeout", "timed out", "timeout")):
        return "read_timeout"
    if any(
        k in low
        for k in ("http 5", "500", "502", "503", "504", "overloaded", "rate", "429")
    ):
        return "http_5xx"
    return "other"


def audit_transport_errors(target_dir: Path) -> dict[str, dict[str, int]]:
    """Count transport/API error subtypes per arm strictly outcome-blind.

    Scans `<target_dir>/*/*/result.json` (falling back to sibling `log.jsonl`
    when `error` is empty). Never reads or emits pass/fail scores.
    """
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")
    table: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    for rf in sorted(target_dir.glob("*/*/result.json")):
        arm = rf.parent.parent.name
        data = json.loads(rf.read_text(encoding="utf-8"))
        term = data.get("termination", "")
        if term not in ("transport_error", "api_error"):
            continue
        err = str(data.get("error") or "")
        lf = rf.parent / "log.jsonl"
        if not err and lf.is_file():
            for line in lf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("event") in ("transport_error", "api_error") and rec.get("error"):
                    err = str(rec["error"])
        subtype = classify_transport_error(err)
        table[arm][subtype] += 1
        if int(data.get("llm_turns") or 0) == 0:
            table[arm]["llm_turns_0"] += 1
    return {arm: dict(sorted(counts.items())) for arm, counts in sorted(table.items())}


def extract_serve_provenance(
    serve_ready_path: Path,
    key_out: Path,
    prov_out: Path,
    *,
    profile: str | None = None,
    delete_input: bool = False,
) -> dict[str, Any]:
    """Split serve_ready.json into a chmod-0600 key file and sanitized provenance JSON."""
    payload = json.loads(serve_ready_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload.get("api_key"):
        raise ValueError(f"Missing non-empty 'api_key' in {serve_ready_path}")
    api_key = str(payload.pop("api_key"))

    inferred_profile = profile or str(payload.get("profile") or payload.get("model_profile") or "")
    if inferred_profile == "gemma4":
        got_sha = str(payload.get("chat_template_sha256") or "")
        if got_sha != EXPECTED_GEMMA4_TEMPLATE_SHA256:
            raise ValueError(
                f"Gemma-4 chat_template_sha256 mismatch: got {got_sha!r}, "
                f"expected {EXPECTED_GEMMA4_TEMPLATE_SHA256!r}"
            )

    key_out.parent.mkdir(parents=True, exist_ok=True)
    # Create/write with 0600 from the start to avoid brief world-readable windows.
    fd = os.open(key_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (api_key + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(key_out, 0o600)

    prov_out.parent.mkdir(parents=True, exist_ok=True)
    prov_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if delete_input:
        serve_ready_path.unlink()
    return payload


def resolve_gis_python(
    repo_root: Path,
    *,
    required_modules: tuple[str, ...] = ("geopandas", "rasterio", "httpx"),
) -> Path | None:
    """Resolve a host Python interpreter capable of importing required GIS+HTTP packages."""
    candidates: list[Path] = []
    env_py = os.environ.get("GEO_RSI_GIS_PYTHON")
    if env_py:
        candidates.append(Path(env_py))

    nix_env_file = repo_root / ".nix-env"
    if nix_env_file.is_file():
        try:
            data = json.loads(nix_env_file.read_text(encoding="utf-8"))
            path_val = str(data.get("variables", {}).get("PATH", {}).get("value", ""))
            for entry in path_val.split(":"):
                if not entry:
                    continue
                cand = Path(entry) / "python3"
                if cand.is_file():
                    candidates.append(cand)
        except (OSError, json.JSONDecodeError):
            pass

    candidates.append(Path(sys.executable))
    which_py = shutil.which("python3")
    if which_py:
        candidates.append(Path(which_py))

    seen: set[str] = set()
    check_expr = "; ".join(f"import {m}" for m in required_modules)
    for cand in candidates:
        key = str(cand)
        if key in seen or not cand.is_file():
            continue
        seen.add(key)
        try:
            res = subprocess.run(
                [str(cand), "-c", check_expr],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            if res.returncode == 0:
                return cand
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _read_mihomo_secret() -> str:
    cfg = subprocess.check_output(
        ["sudo", "-n", "cat", "/run/mihomo/config.yaml"], text=True, timeout=10
    )
    match = re.search(r"^\s*secret\s*:\s*['\"]?([^'\"\n#]+)['\"]?", cfg, re.M)
    if not match:
        raise RuntimeError("Could not parse mihomo secret from /run/mihomo/config.yaml")
    return match.group(1).strip()


def _mihomo_request(
    method: str,
    path: str,
    secret: str,
    *,
    body: dict[str, Any] | None = None,
    base_url: str = "http://127.0.0.1:9090",
) -> tuple[int, dict[str, Any]]:
    headers = {"Authorization": f"Bearer {secret}"}
    data: bytes | None = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw else {})


def cmd_transport_audit(args: argparse.Namespace) -> int:
    summary = audit_transport_errors(Path(args.target_dir))
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    elif not summary:
        print("0 transport_error / api_error rollouts found.")
    else:
        for arm, counts in summary.items():
            print(f"{arm}: {counts}")
    return 0


def cmd_extract_serve_provenance(args: argparse.Namespace) -> int:
    prov = extract_serve_provenance(
        Path(args.serve_ready),
        Path(args.key_out),
        Path(args.prov_out),
        profile=args.profile,
        delete_input=args.delete_input,
    )
    print(
        f"Saved key (0600) -> {args.key_out}; provenance -> {args.prov_out} "
        f"(model={prov.get('served_model_name') or prov.get('model')}, "
        f"chat_template_sha256={prov.get('chat_template_sha256')})"
    )
    return 0


def cmd_find_gis_python(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    py = resolve_gis_python(repo_root)
    if py is None:
        print("No host Python with geopandas+rasterio+httpx found.", file=sys.stderr)
        return 1
    print(str(py))
    return 0


def cmd_mihomo_proxy(args: argparse.Namespace) -> int:
    if args.switch and args.switch in KNOWN_BROKEN_MIHOMO_NODES and not args.allow_broken:
        print(
            f"Refusing known-broken node {args.switch!r} (pass --allow-broken to override).",
            file=sys.stderr,
        )
        return 2
    secret = _read_mihomo_secret()
    group_q = urllib.parse.quote(args.group, safe="")
    _, group_info = _mihomo_request("GET", f"/proxies/{group_q}", secret)
    print(f"{args.group}.now = {group_info.get('now')}")
    nodes = [n.strip() for n in args.nodes.split(",") if n.strip()]
    if args.switch and args.switch not in nodes:
        nodes.append(args.switch)
    delays: dict[str, Any] = {}
    for node in nodes:
        nq = urllib.parse.quote(node, safe="")
        try:
            _, d = _mihomo_request(
                "GET",
                f"/proxies/{nq}/delay?timeout=5000&url=https://www.gstatic.com/generate_204",
                secret,
            )
            delays[node] = d
        except Exception as exc:
            delays[node] = {"error": str(exc)}
        print(f"  {node}: {delays[node]}")
    if args.switch:
        if "delay" not in delays.get(args.switch, {}) and not args.allow_broken:
            print(f"Aborting switch: {args.switch!r} failed delay probe.", file=sys.stderr)
            return 1
        _mihomo_request("PUT", f"/proxies/{group_q}", secret, body={"name": args.switch})
        print(f"Switched {args.group} -> {args.switch}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Operational CLI helpers for geo-rsi-infra."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ta = sub.add_parser(
        "transport-audit",
        help="Outcome-blind per-arm transport_error/api_error subtype counter.",
    )
    p_ta.add_argument("target_dir", help="Run directory containing <arm>/<case>/result.json")
    p_ta.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ta.set_defaults(func=cmd_transport_audit)

    p_sp = sub.add_parser(
        "extract-serve-provenance",
        help="Split serve_ready.json into a chmod-0600 key file and sanitized provenance JSON.",
    )
    p_sp.add_argument("serve_ready", help="Path to downloaded serve_ready.json")
    p_sp.add_argument("--key-out", required=True, help="Output path for API key (chmod 0600)")
    p_sp.add_argument("--prov-out", required=True, help="Output path for secret-free provenance JSON")
    p_sp.add_argument("--profile", choices=["qwen4", "gemma4", "muse30b"], default=None)
    p_sp.add_argument("--delete-input", action="store_true", help="Remove input serve_ready.json after writing")
    p_sp.set_defaults(func=cmd_extract_serve_provenance)

    p_py = sub.add_parser(
        "find-gis-python",
        help="Print resolved host GIS Python interpreter path (env / .nix-env / PATH).",
    )
    p_py.add_argument("--repo-root", default=".", help="Repository root containing .nix-env")
    p_py.set_defaults(func=cmd_find_gis_python)

    p_mh = sub.add_parser(
        "mihomo-proxy",
        help="Read-only mihomo proxy check or validated node switch (secret stays in memory).",
    )
    p_mh.add_argument("--group", default="Google", help="mihomo proxy group name")
    p_mh.add_argument("--nodes", default="US Fixed IP,JP-Azure", help="Comma-separated nodes to probe")
    p_mh.add_argument("--switch", default=None, help="Optional target node to switch to after delay check")
    p_mh.add_argument("--allow-broken", action="store_true", help="Override known-broken/delay guard")
    p_mh.set_defaults(func=cmd_mihomo_proxy)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
