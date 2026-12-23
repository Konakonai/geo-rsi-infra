#!/usr/bin/env python3
"""Mechanically enforceable repository integrity, ops-safety, and doc-drift guards.

Checks:
1. frozen:   Verifies all frozen SHA-256 entries in docs/PREREG_V2A.md §2.1 and
             docs/PREREG_V2B.md §6.1 & §6.4.
2. hygiene:  Verifies untracked-only directories (claude-inbox, gemini-review 06+,
             untracked benchmark pools, runs, .work, api_key files) are not tracked in git.
3. ops:      Bans self-killing `pkill -f` patterns in inline remote/subshell commands
             and doc fences, hardcoded `/nix/store/<hash>-` paths in engineering docs,
             and bash `export`/`unset` inside ```fish``` blocks.
4. links:    Verifies local relative Markdown links in engineering docs resolve on disk.
5. cli:      Verifies `--flag` invocations of repo Python scripts inside engineering doc
             fences exist in the target script's AST `add_argument(...)` calls.

Optional:
- --run-tests runs all `tests/test_*.py` suites, routing netCDF4/scipy-only suites to the
  offline OCI container (`localhost/geo-rsi-sandbox:v1`) when host Python lacks them.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Iterable

REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
IN_SCOPE_ENGINEERING_DOCS = (
    "README.md",
    "docs/ARCHITECTURE.md",
    "docs/TOOLING_QUICKREF.md",
)
# Suites requiring netCDF4 + scipy (available inside OCI image even when absent from host GIS env).
OCI_REQUIRED_TEST_MODULES: dict[str, tuple[str, ...]] = {
    "test_p2b_generators.py": ("geopandas", "rasterio", "netCDF4"),
    "test_p2b_tools.py": ("geopandas", "rasterio", "scipy"),
}
HOST_GIS_TEST_MODULES: dict[str, tuple[str, ...]] = {
    "test_evolve_clean.py": ("geopandas", "httpx"),
    "test_p2a_registry.py": ("geopandas", "rasterio"),
    "test_post_stage6_prep.py": ("geopandas", "httpx"),
    "test_rq2_confirmatory.py": ("geopandas", "httpx"),
    "test_rq2_runner.py": ("geopandas", "httpx"),
    "test_rq2_tools.py": ("rasterio", "geopandas"),
}

_FORBIDDEN_TRACKED_PREFIXES = (
    "docs/claude-inbox/",
    "benchmarks/rq2_p2a_confirmatory/",
    "benchmarks/rq2_p2b_dev_npi/",
    "benchmarks/rq2_p3_author_dev/",
    "runs/",
    ".work/",
)
_FORBIDDEN_TRACKED_REGEXES = (
    re.compile(r"^docs/gemini-review/(?:0[6-9]|[1-9]\d)-"),
    re.compile(r"(?:^|/)[^/]*api_key[^/]*$"),
    re.compile(r"(?:^|/)serve_ready_tmp\.json$"),
)

_NIX_STORE_HASH_RE = re.compile(r"/nix/store/[a-z0-9]{32}-[A-Za-z0-9._+-]+")
_FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})\s*([A-Za-z0-9_-]*)\s*$")
_PKILL_F_RE = re.compile(r"""\bpkill\b[^;\n|&]*\s-f\s+(?:'([^']+)'|"([^"]+)"|([^\s;|&]+))""")
_INLINE_REMOTE_CTX_RE = re.compile(r"""\b(?:ssh|bash\s+-c|sh\s+-c)\b""")
_MD_LINK_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(([^)]+)\)")
_PY_SCRIPT_RE = re.compile(r"(?:^|[\s;|&])([A-Za-z0-9_./-]+\.py)(?=\s|$)")


@dataclasses.dataclass(frozen=True)
class Violation:
    check: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line > 0 else self.path
        return f"[{self.check}] {loc}: {self.message}"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_frozen_manifest_paths(repo_root: Path) -> set[str]:
    """Return relative paths pinned in PREREG_V2A §2.1 and PREREG_V2B §6.1/§6.4."""
    frozen: set[str] = set()
    v2a = repo_root / "docs/PREREG_V2A.md"
    if v2a.is_file():
        m = re.search(r"##+ 2\.1.*?(?=\n##+ 2\.2|\n## 3)", v2a.read_text(encoding="utf-8"), re.S)
        if m:
            for line in m.group(0).splitlines():
                hashes = re.findall(r"`([0-9a-f]{64})`", line)
                paths = re.findall(r"`([^`\s]+/[^`\s]+|[^`\s]+\.(?:py|sh|jinja|md|json|txt))`", line)
                if hashes and paths:
                    frozen.add(paths[0])
    v2b = repo_root / "docs/PREREG_V2B.md"
    if v2b.is_file():
        text = v2b.read_text(encoding="utf-8")
        for pat in (r"### 6\.1.*?(?=\n### 6\.2)", r"### 6\.4.*?(?=\n### |\n## |\Z)"):
            m = re.search(pat, text, re.S)
            if m:
                for line in m.group(0).splitlines():
                    hashes = re.findall(r"`([0-9a-f]{64})`", line)
                    paths = re.findall(r"`([^`\s]+\.(?:py|json))`", line)
                    if hashes and paths:
                        frozen.add(paths[0])
    return frozen


def check_frozen_digests(repo_root: Path) -> list[Violation]:
    """Verify every SHA-256 entry in PREREG_V2A §2.1 and PREREG_V2B §6.1 / §6.4."""
    violations: list[Violation] = []

    v2a = repo_root / "docs/PREREG_V2A.md"
    if not v2a.is_file():
        violations.append(Violation("frozen", "docs/PREREG_V2A.md", 0, "Missing PREREG_V2A.md"))
    else:
        text = v2a.read_text(encoding="utf-8")
        m = re.search(r"##+ 2\.1.*?(?=\n##+ 2\.2|\n## 3)", text, re.S)
        if not m:
            violations.append(Violation("frozen", "docs/PREREG_V2A.md", 0, "Section 2.1 not found"))
        else:
            count = 0
            for line in m.group(0).splitlines():
                hashes = re.findall(r"`([0-9a-f]{64})`", line)
                paths = re.findall(r"`([^`\s]+/[^`\s]+|[^`\s]+\.(?:py|sh|jinja|md|json|txt))`", line)
                if not (hashes and paths):
                    continue
                count += 1
                rel, expected = paths[0], hashes[0]
                fp = repo_root / rel
                if not fp.is_file():
                    violations.append(Violation("frozen", rel, 0, "Pinned PREREG_V2A §2.1 file missing"))
                else:
                    actual = _sha256_file(fp)
                    if actual != expected:
                        violations.append(
                            Violation(
                                "frozen",
                                rel,
                                0,
                                f"PREREG_V2A §2.1 SHA mismatch: got {actual[:12]} expected {expected[:12]}",
                            )
                        )
            if count == 0:
                violations.append(Violation("frozen", "docs/PREREG_V2A.md", 0, "Parsed 0 §2.1 entries"))

    v2b = repo_root / "docs/PREREG_V2B.md"
    if not v2b.is_file():
        violations.append(Violation("frozen", "docs/PREREG_V2B.md", 0, "Missing PREREG_V2B.md"))
    else:
        text = v2b.read_text(encoding="utf-8")
        for label, pat in (
            ("§6.1", r"### 6\.1.*?(?=\n### 6\.2)"),
            ("§6.4", r"### 6\.4.*?(?=\n### |\n## |\Z)"),
        ):
            m = re.search(pat, text, re.S)
            if not m:
                violations.append(Violation("frozen", "docs/PREREG_V2B.md", 0, f"Section {label} not found"))
                continue
            count = 0
            for line in m.group(0).splitlines():
                hashes = re.findall(r"`([0-9a-f]{64})`", line)
                paths = re.findall(r"`([^`\s]+\.(?:py|json))`", line)
                if not (hashes and paths):
                    continue
                count += 1
                rel, expected = paths[0], hashes[0]
                fp = repo_root / rel
                if not fp.is_file():
                    violations.append(Violation("frozen", rel, 0, f"Pinned PREREG_V2B {label} file missing"))
                    continue
                if rel.endswith(("calibration.json", "labels.json")):
                    rep = json.loads(fp.read_text(encoding="utf-8"))
                    actual = str(rep.get("report_sha256") or "")
                else:
                    actual = _sha256_file(fp)
                if actual != expected:
                    violations.append(
                        Violation(
                            "frozen",
                            rel,
                            0,
                            f"PREREG_V2B {label} SHA mismatch: got {actual[:12]} expected {expected[:12]}",
                        )
                    )
            if count == 0:
                violations.append(Violation("frozen", "docs/PREREG_V2B.md", 0, f"Parsed 0 {label} entries"))

    return violations


def check_git_hygiene(
    repo_root: Path, *, tracked_files: Iterable[str] | None = None
) -> list[Violation]:
    """Ensure untracked-only directories and secret files are not tracked in git."""
    if tracked_files is None:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "ls-files"], text=True, timeout=15
        )
        files = [line.strip() for line in out.splitlines() if line.strip()]
    else:
        files = list(tracked_files)

    violations: list[Violation] = []
    for rel in files:
        norm = rel.replace("\\", "/")
        if any(norm.startswith(prefix) for prefix in _FORBIDDEN_TRACKED_PREFIXES):
            violations.append(
                Violation("hygiene", norm, 0, "Untracked-only path must not be tracked in git")
            )
            continue
        for rx in _FORBIDDEN_TRACKED_REGEXES:
            if rx.search(norm):
                violations.append(
                    Violation(
                        "hygiene",
                        norm,
                        0,
                        f"Forbidden tracked path matching {rx.pattern}",
                    )
                )
                break
    return violations


def _iter_fenced_blocks(lines: list[str]) -> list[tuple[int, str, list[tuple[int, str]]]]:
    """Return list of (start_line, lang, [(line_no, line_text), ...]) for fenced code blocks."""
    blocks: list[tuple[int, str, list[tuple[int, str]]]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    fence_start = 0
    buf: list[tuple[int, str]] = []

    for idx, line in enumerate(lines, start=1):
        m = _FENCE_OPEN_RE.match(line)
        if not in_fence:
            if m:
                in_fence = True
                fence_char = m.group(2)[0]
                fence_len = len(m.group(2))
                fence_lang = m.group(3).lower()
                fence_start = idx
                buf = []
        else:
            stripped = line.lstrip()
            if (
                stripped.startswith(fence_char * fence_len)
                and stripped.strip() == fence_char * len(stripped.strip())
            ):
                blocks.append((fence_start, fence_lang, buf))
                in_fence = False
                buf = []
            else:
                buf.append((idx, line))
    return blocks


def _is_self_killing_pkill_pattern(pattern: str) -> bool:
    """Return True if `pkill -f <pattern>` lacks regex bracket-anchoring and can self-kill.

    In `ssh host -- 'pkill -f "vllm serve"'` or `bash -c 'pkill -f "vllm serve"'`,
    a literal substring without a regex class like `[v]llm serve` matches the shell
    command line itself and terminates the command before anything else runs.
    """
    pat = pattern.strip()
    if not pat:
        return False
    # Bracket trick like [v]llm serve or ^... anchor prevents self-matching `pkill -f`.
    if re.search(r"\[[^\]]+\]", pat) or pat.startswith("^"):
        return False
    return True


def _iter_python_non_docstring_strings(script_path: Path) -> list[tuple[int, str]]:
    """Yield (lineno, str_value) for Python string literals excluding docstrings."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes.add(id(node.body[0].value))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstring_nodes:
                out.append((getattr(node, "lineno", 0), node.value))
    return out


def _check_inline_pkill_in_text(
    rel: str, line_no: int, text: str, violations: list[Violation]
) -> None:
    if not _INLINE_REMOTE_CTX_RE.search(text):
        return
    for m in _PKILL_F_RE.finditer(text):
        pat = m.group(1) or m.group(2) or m.group(3) or ""
        if _is_self_killing_pkill_pattern(pat):
            violations.append(
                Violation(
                    "ops",
                    rel,
                    line_no,
                    f"Inline remote/subshell `pkill -f` pattern {pat!r} can self-kill; use bracket trick",
                )
            )


def check_ops_safety(
    repo_root: Path,
    *,
    doc_paths: Iterable[str] | None = None,
    script_paths: Iterable[str] | None = None,
    frozen_paths: set[str] | None = None,
) -> list[Violation]:
    """Check ops-safety rules across engineering docs and non-frozen scripts."""
    violations: list[Violation] = []
    docs = list(doc_paths) if doc_paths is not None else list(IN_SCOPE_ENGINEERING_DOCS)
    frozen = frozen_paths if frozen_paths is not None else parse_frozen_manifest_paths(repo_root)

    for rel in docs:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        lines = fp.read_text(encoding="utf-8").splitlines()
        blocks = _iter_fenced_blocks(lines)

        # 1. Hardcoded /nix/store/<32-char-hash>-... anywhere in engineering docs
        for idx, line in enumerate(lines, start=1):
            if _NIX_STORE_HASH_RE.search(line):
                violations.append(
                    Violation(
                        "ops",
                        rel,
                        idx,
                        "Hardcoded /nix/store/<hash> path; resolve dynamically via scripts/repo_ops.py find-gis-python",
                    )
                )

        # 2. Checks inside fenced blocks
        for _, lang, block_lines in blocks:
            for idx, line in block_lines:
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                # 2a. Bash export/unset inside ```fish``` fences
                if lang == "fish":
                    if re.match(r"^(?:export|unset)\s+[A-Za-z_]", stripped):
                        violations.append(
                            Violation(
                                "ops",
                                rel,
                                idx,
                                "Bash export/unset used inside ```fish``` block; use `set -gx` / `set -e`",
                            )
                        )
                # 2b. Self-killing `pkill -f` in doc command fences
                if lang in ("", "fish", "bash", "sh", "zsh", "shell"):
                    for m in _PKILL_F_RE.finditer(line):
                        pat = m.group(1) or m.group(2) or m.group(3) or ""
                        if _is_self_killing_pkill_pattern(pat):
                            violations.append(
                                Violation(
                                    "ops",
                                    rel,
                                    idx,
                                    f"Self-killing `pkill -f` pattern {pat!r}; use bracket trick e.g. `pkill -f '[{pat[0]}]{pat[1:]}'`",
                                )
                            )

    # 3. Non-frozen scripts: check inline ssh / bash -c / sh -c self-killing `pkill -f`
    if script_paths is None:
        cand_scripts: list[str] = []
        for pattern in ("scripts/*.py", "scripts/*.sh", "colab/*.sh"):
            for p in sorted(repo_root.glob(pattern)):
                rel = p.relative_to(repo_root).as_posix()
                if rel not in frozen:
                    cand_scripts.append(rel)
    else:
        cand_scripts = [s for s in script_paths if s not in frozen]

    for rel in cand_scripts:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        if fp.suffix == ".py":
            for ln, text in _iter_python_non_docstring_strings(fp):
                _check_inline_pkill_in_text(rel, ln, text, violations)
        else:
            for idx, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                _check_inline_pkill_in_text(rel, idx, line, violations)

    return violations


def check_doc_links(
    repo_root: Path, *, doc_paths: Iterable[str] | None = None
) -> list[Violation]:
    """Verify every local relative Markdown link in engineering docs resolves on disk."""
    violations: list[Violation] = []
    docs = list(doc_paths) if doc_paths is not None else list(IN_SCOPE_ENGINEERING_DOCS)

    for rel in docs:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        lines = fp.read_text(encoding="utf-8").splitlines()
        fenced_lines = {
            ln for _, _, blines in _iter_fenced_blocks(lines) for ln, _ in blines
        }
        for idx, line in enumerate(lines, start=1):
            if idx in fenced_lines:
                continue
            # Strip inline code spans before scanning Markdown links.
            cleaned = re.sub(r"`[^`]*`", "", line)
            for m in _MD_LINK_RE.finditer(cleaned):
                raw_target = m.group(1).strip()
                if not raw_target:
                    continue
                # Strip optional link title `path "title"`.
                target = raw_target.split()[0].strip("<>")
                if target.startswith(("#", "http://", "https://", "mailto:", "file://", "sidecar://")):
                    continue
                target_no_frag = target.split("#", 1)[0]
                if not target_no_frag:
                    continue
                decoded = urllib.parse.unquote(target_no_frag)
                resolved = (fp.parent / decoded).resolve()
                if not resolved.exists():
                    violations.append(
                        Violation(
                            "links",
                            rel,
                            idx,
                            f"Broken local link {target!r} (resolved {resolved})",
                        )
                    )
    return violations


def extract_cli_flags_from_ast(script_path: Path) -> set[str]:
    """Extract all `--flag` option strings from argparse `add_argument(...)` calls in a script."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    flags: set[str] = {"--help"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        attr = func.attr if isinstance(func, ast.Attribute) else None
        if attr != "add_argument":
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def _join_shell_continuations(block_lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Join lines ending with `\\` into logical command lines with their starting line number."""
    joined: list[tuple[int, str]] = []
    cur_start: int | None = None
    cur_parts: list[str] = []
    for ln, raw in block_lines:
        stripped = raw.strip()
        if not cur_parts:
            if not stripped or stripped.startswith("#"):
                continue
            cur_start = ln
        if stripped.endswith("\\"):
            cur_parts.append(stripped[:-1].rstrip())
        else:
            cur_parts.append(stripped)
            assert cur_start is not None
            joined.append((cur_start, " ".join(cur_parts)))
            cur_start = None
            cur_parts = []
    if cur_parts and cur_start is not None:
        joined.append((cur_start, " ".join(cur_parts)))
    return joined


def check_cli_flag_drift(
    repo_root: Path, *, doc_paths: Iterable[str] | None = None
) -> list[Violation]:
    """Verify `--flag` arguments passed to repo `.py` scripts in doc fences actually exist."""
    violations: list[Violation] = []
    docs = list(doc_paths) if doc_paths is not None else list(IN_SCOPE_ENGINEERING_DOCS)
    flag_cache: dict[Path, set[str]] = {}

    for rel in docs:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        lines = fp.read_text(encoding="utf-8").splitlines()
        for _, lang, block_lines in _iter_fenced_blocks(lines):
            if lang not in ("", "fish", "bash", "sh", "zsh", "shell"):
                continue
            for start_ln, cmd in _join_shell_continuations(block_lines):
                # Split compound statements (`;`, `&&`, `||`, `|`) conservatively
                for segment in re.split(r"(?:&&|\|\||;|\|)", cmd):
                    m = _PY_SCRIPT_RE.search(segment)
                    if not m:
                        continue
                    script_rel = m.group(1)
                    script_path = (repo_root / script_rel).resolve()
                    if not script_path.is_file():
                        continue
                    # Only inspect scripts inside this repo
                    try:
                        script_path.relative_to(repo_root.resolve())
                    except ValueError:
                        continue
                    if script_path not in flag_cache:
                        flag_cache[script_path] = extract_cli_flags_from_ast(script_path)
                    valid_flags = flag_cache[script_path]
                    tail = segment[m.end() :]
                    try:
                        tokens = shlex.split(tail, comments=True)
                    except ValueError:
                        tokens = tail.split()
                    for tok in tokens:
                        if tok == "--":
                            break
                        if not tok.startswith("--"):
                            continue
                        flag = tok.split("=", 1)[0]
                        if flag not in valid_flags:
                            violations.append(
                                Violation(
                                    "cli",
                                    rel,
                                    start_ln,
                                    f"Unknown CLI flag {flag!r} for {script_rel} (not in add_argument)",
                                )
                            )
    return violations


def _python_has_modules(py: Path, modules: tuple[str, ...]) -> bool:
    expr = "; ".join(f"import {m}" for m in modules)
    res = subprocess.run(
        [str(py), "-c", expr],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=10,
        check=False,
    )
    return res.returncode == 0


def run_all_tests(
    repo_root: Path, *, oci_image: str = "localhost/geo-rsi-sandbox:v1"
) -> tuple[int, int, list[str]]:
    """Run all `tests/test_*.py`, routing netCDF4/scipy suites to OCI when host lacks them."""
    sys.path.insert(0, str(repo_root / "scripts"))
    from repo_ops import resolve_gis_python

    host_gis_py = resolve_gis_python(repo_root) or Path(sys.executable)
    has_podman = shutil.which("podman") is not None
    passed = 0
    failed = 0
    failures: list[str] = []

    for test_path in sorted((repo_root / "tests").glob("test_*.py")):
        name = test_path.name
        oci_mods = OCI_REQUIRED_TEST_MODULES.get(name)
        use_oci = False
        if oci_mods and not _python_has_modules(host_gis_py, oci_mods):
            if has_podman:
                use_oci = True

        if use_oci:
            cmd = [
                "podman",
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{repo_root.resolve()}:/repo:ro",
                "-w",
                "/repo",
                oci_image,
                "python3",
                "-B",
                f"tests/{name}",
            ]
            env_tag = "OCI"
        else:
            cmd = [str(host_gis_py), "-B", str(test_path)]
            env_tag = "HOST"

        res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=180)
        if res.returncode == 0:
            passed += 1
            print(f"PASS [{env_tag:4s}] tests/{name}")
        else:
            failed += 1
            tail = (res.stderr or res.stdout).strip().splitlines()[-3:]
            msg = f"FAIL [{env_tag:4s}] tests/{name} (rc={res.returncode}): {' | '.join(tail)}"
            failures.append(msg)
            print(msg)

    return passed, failed, failures


def run_checks(repo_root: Path, selected: set[str]) -> list[Violation]:
    violations: list[Violation] = []
    if "frozen" in selected:
        violations.extend(check_frozen_digests(repo_root))
    if "hygiene" in selected:
        violations.extend(check_git_hygiene(repo_root))
    if "ops" in selected:
        violations.extend(check_ops_safety(repo_root))
    if "links" in selected:
        violations.extend(check_doc_links(repo_root))
    if "cli" in selected:
        violations.extend(check_cli_flag_drift(repo_root))
    return violations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run repo integrity, ops-safety, doc-link, CLI-drift checks, and optional test suite."
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO_ROOT_DEFAULT),
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--checks",
        default="all",
        help="Comma-separated checks: all or subset of frozen,hygiene,ops,links,cli.",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Also execute all tests/test_*.py suites (auto-routing OCI suites).",
    )
    parser.add_argument(
        "--oci-image",
        default="localhost/geo-rsi-sandbox:v1",
        help="OCI image used for netCDF4/scipy suites when host Python lacks them.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()

    all_checks = {"frozen", "hygiene", "ops", "links", "cli"}
    if args.checks.strip().lower() == "all":
        selected = all_checks
    else:
        selected = {c.strip().lower() for c in args.checks.split(",") if c.strip()}
        unknown = selected - all_checks
        if unknown:
            print(f"Unknown check(s): {sorted(unknown)}", file=sys.stderr)
            return 2

    violations = run_checks(repo_root, selected)
    test_failures: list[str] = []
    test_passed = 0
    test_failed = 0
    if args.run_tests:
        test_passed, test_failed, test_failures = run_all_tests(
            repo_root, oci_image=args.oci_image
        )

    if args.json:
        print(
            json.dumps(
                {
                    "ok": (not violations and test_failed == 0),
                    "checks": sorted(selected),
                    "violations": [dataclasses.asdict(v) for v in violations],
                    "tests": {
                        "ran": bool(args.run_tests),
                        "passed": test_passed,
                        "failed": test_failed,
                        "failures": test_failures,
                    },
                },
                indent=2,
            )
        )
    else:
        if violations:
            print(f"FAILED: {len(violations)} guard violation(s):")
            for v in violations:
                print("  " + v.format())
        else:
            print(f"PASS: 0 guard violations across {sorted(selected)}")
        if args.run_tests:
            print(f"TESTS: {test_passed} passed, {test_failed} failed")

    return 0 if (not violations and test_failed == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
