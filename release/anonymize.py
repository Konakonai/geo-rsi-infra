"""Replace identifying strings for double-blind review, and scan a package for any that remain.

The public package is never changed: only the copies made with `--anonymous` go through this module.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

# Order matters: longer names first.
RULES: list[tuple[re.Pattern[str], str]] = [(re.compile(p), r) for p, r in (
    (r"https://claude\.ai/[^\s)\"'>]+", "[link removed]"),
    (r"(?i)konakonai", "anonymous"),
    (r"anonymous/meta-rsi", "anonymous/earlier-repo"),
    (r"geo-rsi-infra", "anon-gis-repo"),
    (r"geo-rsi", "anon-gis"),
    (r"geo_rsi", "anon_gis"),
    (r"GEO_RSI", "ANON_GIS"),
    (r"Geo-RSI", "Anon-GIS"),
    (r"gis-workflow-bench", "earlier-gis-bench"),
    (r"/home/lilya/Code/mine", "/home/user"),
    (r"(?i)lilya", "user"),
    (r"(?i)konata", "user"),
    (r"gen-lang-client-\d+", "anonymous-project"),
    (r"projects/\d{6,}", "projects/000000000000"),
    (r"(\"release_id\": )\d+", r"\g<1>0"),
    (r"US Fixed IP,JP-Azure", "node-a,node-b"),  # names of private network nodes
    (r"TR-URnetwork", "node-c"),
)]

FORBIDDEN = [
    "konakonai", "lilya", "konata", "geo-rsi", "geo_rsi", "georsi", "gis-workflow-bench", "gen-lang-client",
    "68174598814", "trycloudflare", "claude.ai/", "us fixed ip", "jp-azure", "tr-urnetwork", "tailscale",
]
# A commit id: 7 to 40 hex digits with at least one letter, so that plain numbers are left alone.
_HEX = re.compile(r"(?<![0-9A-Za-z])(?=[0-9]*[a-f])[0-9a-f]{7,40}(?![0-9A-Za-z])")
_SHA = re.compile(r"(?<![0-9A-Za-z])[0-9a-f]{8,64}(?![0-9A-Za-z])")
_NOT_PEOPLE = {"claude", "github", "noreply", "users", "anthropic", "anonymous", "user"}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def people(repo: Path) -> list[str]:
    """Names and mail boxes of everybody in the git history. Read at build time, so that none is written down here."""
    found = set()
    for line in git(repo, "log", "--all", "--format=%an%n%ae%n%cn%n%ce").splitlines():
        for word in re.split(r"[\s+]+", line.lower().partition("@")[0]):
            if len(word) >= 5 and word not in _NOT_PEOPLE:
                found.add(word)
    return sorted(found)


class Anonymizer:
    def __init__(self, repo: Path) -> None:
        commits = git(repo, "rev-list", "--all", "--topo-order", "--reverse").split()
        self._number = {c: i for i, c in enumerate(commits, 1)}
        self._prefix = {c[:7]: c for c in commits}
        self._done: dict[bytes, bytes] = {}  # the same few road networks occur in hundreds of tasks

    def _commit(self, m: re.Match[str]) -> str:
        full = self._prefix.get(m[0][:7])
        return f"commit#{self._number[full]}" if full and full.startswith(m[0]) else m[0]

    def text(self, s: str) -> str:
        for pattern, repl in RULES:
            s = pattern.sub(repl, s)
        return _HEX.sub(self._commit, s)

    def __call__(self, blob: bytes) -> bytes:
        key = hashlib.sha256(blob).digest()
        if key not in self._done:
            try:
                self._done[key] = blob if b"\0" in blob[:4096] else self.text(blob.decode("utf-8")).encode("utf-8")
            except UnicodeDecodeError:
                self._done[key] = blob
        return self._done[key]


def _report_digest(blob: bytes, separators: tuple[str, str]) -> tuple[str, str]:
    """(cited, computed) hash of a report that carries a hash of its other fields under `report_sha256`."""
    doc = json.loads(blob)
    cited = doc.pop("report_sha256", "") if isinstance(doc, dict) else ""
    text = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=separators)
    return cited, hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_tree(original: dict[str, bytes], clean: Anonymizer, hashes: dict[str, str]) -> dict[str, bytes]:
    """Anonymize a set of files, and update every SHA-256 value (or its start) that they cite for a changed file.

    `hashes` maps old to new values for files outside this set. Citing files change too, so repeat until stable.
    """
    digest = {n: hashlib.sha256(b).hexdigest() for n, b in original.items()}
    base = {n: clean(b) for n, b in original.items()}
    reports = {}  # reports with a hash of themselves; the programs that write them use two JSON spellings
    for n, b in original.items():
        if n.endswith(".json") and b'"report_sha256"' in b:
            for separators in ((",", ":"), (", ", ": ")):
                cited, computed = _report_digest(b, separators)
                if cited == computed:
                    reports[n] = separators, cited

    out = dict(base)
    for _ in range(20):
        new = dict(hashes)
        for n, b in out.items():
            if b != original[n]:
                new[digest[n]] = hashlib.sha256(b).hexdigest()
                if n in reports:
                    separators, cited = reports[n]
                    new[cited] = _report_digest(b, separators)[1]
        by_start = {old[:8]: (old, value) for old, value in new.items()}

        def update(m: re.Match[str], by_start: dict[str, tuple[str, str]] = by_start) -> str:
            old, value = by_start.get(m[0][:8], ("", ""))
            return value[: len(m[0])] if old.startswith(m[0]) else m[0]

        step = {n: b if b"\0" in b[:4096] else _SHA.sub(update, b.decode("utf-8", "surrogateescape")).encode(
            "utf-8", "surrogateescape") for n, b in base.items()}
        if step == out:
            return out
        out = step
    raise SystemExit("the cited hashes do not settle")


def scan(root: Path, words: list[str]) -> list[str]:
    """Look for forbidden words in names and contents below `root`, also inside zip archives."""
    pattern = re.compile("|".join(re.escape(w) for w in words).encode(), re.IGNORECASE)
    seen: dict[tuple[int, int], set[bytes]] = {}
    found = []

    def report(name: str, hits: set[bytes]) -> None:
        found.extend(f"{name}: {m.decode()!r}" for m in sorted(hits))

    def search(blob: bytes) -> set[bytes]:
        return {m.lower() for m in pattern.findall(blob)}

    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel = p.relative_to(root).as_posix()
        report(f"{rel} (name)", search(rel.encode()))
        if p.suffix != ".zip":
            report(rel, search(p.read_bytes()))
            continue
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                key = (info.CRC, info.file_size)
                if key not in seen:
                    seen[key] = search(z.read(info))
                report(f"{rel}!{info.filename}", seen[key] | search(info.filename.encode()))
    return found
