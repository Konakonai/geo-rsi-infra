#!/usr/bin/env python3
"""Tool-depth study: what the saved commands and scripts of a run show. Static reading, nothing is executed.

Everything here is descriptive and enters no test. The records say what an answer and the code look like,
not why a model did it. Code that a rule cannot read is reported as undetermined, never as a mistake.
The same holds if reading it raises an error: `Steps` notes the step and the kind of error, and the report goes on.
"""

from __future__ import annotations

import ast
import copy
import math
import re
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_invocation_v2 as inv  # noqa: E402
from benchmarks.score import classify_failure, flatten, score_answer  # noqa: E402

INVARIANCE_M = 0.43 * 15.0
MIN_UNRESTRICTED_TARGETS = 3
S_KEY_TRAP = "trap_midnight_plus_offset"
S_CLOCK = "local_clock"
N_KEY_TRAP = "trap_ignore_turn_restrictions"
N_IGNORE_VARIANTS = (N_KEY_TRAP, "valid_ignore_turn_restrictions")

ENDS = {"final": "submitted", "wall_timeout": "timed_out", "max_steps": "step_limit",
        "context_overflow": "context_overflow", "no_answer": "no_answer_file"}
# Summary categories in the order in which they are given; the first one with positive evidence wins.
N_CATEGORIES = ("budget_exhausted", "rejected_requests", "no_answer_file", "answer_format", "ignored_restrictions",
                "global_or_overblock_bug", "attempted_turn_logic_error", "undetermined")
S_CATEGORIES = ("budget_exhausted", "rejected_requests", "no_answer_file", "answer_format", "local_clock",
                "pep495_local_sub12", "naive_midnight", "wrong_service_date", "hms_or_tz_error", "window_filter",
                "undetermined")
WINDOW_STATES = ("none", "one_end", "both_ends", "undetermined")
# Names of the steps that look for evidence in the code of a failed run.
CODE_STEPS = {
    "N": frozenset({"executed_code", "opened_restrictions_table", "parsed_osm_restrictions", "deep_output"}),
    "S": frozenset({"executed_code", "window_filter", "requested_service_dates", "local_noon_minus_12h", "clock_time_parsing"}),
}
WINDOW_UNKNOWN = {"target_day": "undetermined", "previous_day": "undetermined"}


class Steps:
    """Runs the descriptive steps of one run, each on its own. A step that raises an error gives `default` instead.

    A model can write anything, for example an expression with thousands of terms that `ast` cannot walk. No such
    content may stop the unblinding, so every kind of error is caught; `failed` keeps step -> kind of error.
    """

    def __init__(self) -> None:
        self.failed: dict[str, str] = {}

    def __call__(self, name: str, default: Any, step: Callable[..., Any], *args: Any) -> Any:
        try:
            return step(*args)
        except Exception as exc:  # noqa: BLE001
            self.failed[name] = type(exc).__name__
            return default


# ---------------------------------------------------------------------------
# Trajectory reading
# ---------------------------------------------------------------------------
def executed_code(attempt_dir: Path) -> list[str]:
    """Python source that actually ran: inline snippets, executed scripts and modules they import."""
    scripts = {p.name: p.read_text(encoding="utf-8", errors="ignore") for p in sorted(attempt_dir.glob("*.py"))}
    written: dict[str, str] = {}
    blobs: list[str] = []
    ran: set[str] = set()
    for ev in inv._read_tool_exec_events(attempt_dir):
        clauses, heredocs, _ = inv.split_shell_clauses_v2(str(ev.get("command") or ""))
        for hd in heredocs:
            m = re.search(r">\s*['\"]?([^\s'\"<>]+\.py)\b", hd["header"])
            if m:
                written[Path(m.group(1)).name] = hd["body"]
        blobs.extend(inv._extract_inline_python_snippets(clauses, heredocs))
        for name in {*scripts, *written}:
            if any(inv._clause_executes_py_script(cl, name) for cl in clauses):
                ran.add(name)
                if name in written:
                    blobs.append(written[name])
    todo, seen = list(ran), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        src = scripts.get(name, written.get(name, ""))
        blobs.append(src)
        for mod in re.findall(r"^\s*(?:from|import)\s+(\w+)", src, re.M):
            todo.extend(n for n in {*scripts, *written} if Path(n.split("__")[-1]).stem == mod)
    return list(dict.fromkeys(b for b in blobs if b.strip()))


def _strip(src: str) -> str:
    """Code without comments and docstrings; a script that is not valid Python stays as it is."""
    try:
        return inv._strip_py_comments_and_docstrings(src)
    except SyntaxError:
        return src


def _code_names(src: str) -> list[str]:
    """String constants and attribute names of a snippet (comments and docstrings removed)."""
    clean = _strip(src)
    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return re.findall(r"['\"]([^'\"\n]*)['\"]", clean) + re.findall(r"\.([A-Za-z_]\w*)", clean)
    names = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return names + [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]


def code_mentions(attempt_dir: Path, pattern: str) -> bool:
    """True if executed Python (or an awk clause) uses a name that matches `pattern`."""
    rx = re.compile(pattern)
    if any(rx.search(name) for blob in executed_code(attempt_dir) for name in _code_names(blob)):
        return True
    for ev in inv._read_tool_exec_events(attempt_dir):
        clauses, _, _ = inv.split_shell_clauses_v2(str(ev.get("command") or ""))
        if any(re.match(r"^(?:g?awk|mawk)\b", cl) and rx.search(cl) for cl in clauses):
            return True
    return False


DEEP_OUTPUT_PATTERN = {"N": r"turn_graph\.csv", "S": r"\b(?:origin_)?(?:iso|epoch)_utc\b|\borigin_iso_local\b"}
SHALLOW_OUTPUT_PATTERN = {
    "N": r"nodes\.csv|edges\.csv|restrictions_parsed|from_way|via_node|to_way|length_m|way_id",
    "S": r"stop_events|departures|gtfs_time|agency_timezone|service_date|(?:iso|epoch)_utc",
}


def deep_output_use(attempt_dir: Path, family: str) -> str:
    """`read`, `dynamic_column` (file or column chosen by a variable or a position, so no name to find) or `not_found`."""
    if code_mentions(attempt_dir, DEEP_OUTPUT_PATTERN[family]):
        return "read"
    for blob in executed_code(attempt_dir):
        names = _code_names(blob)
        if family == "N":
            if any(n in ("glob", "iterdir", "listdir", "rglob", "scandir") for n in names) and any(".csv" in n for n in names):
                return "dynamic_column"
        elif any(re.search(r"stop_events|departures", n) for n in names) and _picks_columns_dynamically(blob):
            return "dynamic_column"
    return "not_found"


def _picks_columns_dynamically(src: str) -> bool:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    if any(isinstance(n, ast.Attribute) and n.attr in ("iloc", "columns", "itertuples", "fieldnames", "reader") for n in ast.walk(tree)):
        return True
    strings = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
               and isinstance(n.value.value, str) for t in n.targets if isinstance(t, ast.Name)}
    loops = {t.id for n in ast.walk(tree) if isinstance(n, (ast.For, ast.comprehension)) for t in ast.walk(n.target) if isinstance(t, ast.Name)}
    return any(isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Name) and n.slice.id in loops - strings
               and re.search(r"col|field|key|name", n.slice.id) for n in ast.walk(tree))


def anchor_taken_from_print(attempt_dir: Path) -> bool:
    """True if executed code holds a time origin that the deep transit tool printed as `anchor_utc=...`."""
    printed = {datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
               for ev in inv._read_tool_exec_events(attempt_dir)
               for x in re.findall(r"anchor_utc=(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", str(ev.get("output") or ""))}
    code = "\n".join(_plain(blob) for blob in executed_code(attempt_dir))
    return any(re.search(instant_pattern(t), code) for t in printed)


def read_tool_source_or_help(attempt_dir: Path, tool_name: str, invocation: dict[str, Any]) -> bool:
    """The model looked at the source of its tool or asked for its help text."""
    if invocation.get("inspected_tool_source"):
        return True
    return any(
        tool_name in cl and re.search(r"(?:^|\s)(?:--help|-h)(?:\s|$)", cl)
        for ev in inv._read_tool_exec_events(attempt_dir)
        for cl in inv.split_shell_clauses_v2(str(ev.get("command") or ""))[0]
    )


# Python errors in reading the tool's own output. This rule was written down on 2026-12-25, before any result of the
# third pilot was read; section 2.3 of the pre-registration gives it in words.
# - `format`: the script cannot read what the table holds. Of the type errors only those of a script that expects text and
#   finds a number, such as a date `20330327` that pandas reads as an integer; other type errors are plain mistakes.
# - `late_hour`: a time of 24:00 or later given to a function that knows the hours 0 to 23. GTFS allows such times, and
#   turning them into instants is the step that the deep tool does for the model, so the table is not at fault.
# - `lookup`: a column, position or key that is not there. It counts only if no later Python command of the run worked.
SHALLOW_ERRORS = ("tool_never_completed", "output_parse_error", "late_hour_error", "mended_lookup_error")
_NUMBER = r"(?:numpy\.)?(?:int|float)\d*"
_ERROR_LINE = re.compile(r"^(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*Error)\b:?(.*)$", re.M)
_TEXT_EXPECTED = re.compile(
    rf"must be str, not {_NUMBER}\b|argument must be str$|'{_NUMBER}' object is not (?:subscriptable|iterable)|expected string"
    rf"|Can only use \.str accessor|'{_NUMBER}' object has no attribute|invalid index to scalar variable")
_LATE_HOUR = re.compile(r"(?:time data|isoformat string)\b.*?(?<![\d:])(?:2[4-9]|[3-9]\d):[0-5]\d|hour must be in 0\.\.23")
_VALUE_ERRORS = ("ValueError", "ParserError", "DateParseError", "UnicodeDecodeError")  # the last three are value errors too
_PYTHON_COMMAND = re.compile(r"(?:^|[\s;&|(/])python3?(?:\s|$)")


def _read_error_kind(name: str, message: str) -> str | None:
    if name in ("TypeError", "AttributeError", "IndexError") and _TEXT_EXPECTED.search(message):
        return "format"
    if name in _VALUE_ERRORS and _LATE_HOUR.search(message):
        return "late_hour"
    if name in ("KeyError", "IndexError"):
        return "lookup"
    return "format" if name in _VALUE_ERRORS else None


def _failing_inline_lines(command: str, tail: str) -> str:
    """Source of the lines that a traceback names in code from `python3 -` or `python3 -c`, for which it prints no source."""
    numbers = {int(n) for n in re.findall(r'File "<(?:stdin|string)>", line (\d+)', tail)}
    clauses, heredocs, _ = inv.split_shell_clauses_v2(command) if numbers else ([], [], False)
    lines = [src.split("\n") for src in inv._extract_inline_python_snippets(clauses, heredocs)]
    return "\n".join(src[n - 1] for src in lines for n in sorted(numbers) if 0 < n <= len(src))


def shallow_format_errors(attempt_dir: Path, family: str, invocation: dict[str, Any]) -> dict[str, bool]:
    """Tool call that never completed, and Python errors in reading the tool's own output (kinds: see above)."""
    start = "Traceback (most recent call last)"
    events = [(str(ev.get("command") or ""), ev.get("exit_code"), str(ev.get("output") or ""))
              for ev in inv._read_tool_exec_events(attempt_dir)]
    works = [rc == 0 and start not in out and bool(_PYTHON_COMMAND.search(cmd)) for cmd, rc, out in events]
    found = set()
    for i, (cmd, _, out) in enumerate(events):
        tail = out[out.index(start):] if start in out else ""
        if re.search(SHALLOW_OUTPUT_PATTERN[family], tail + "\n" + _failing_inline_lines(cmd, tail)):
            kinds = {_read_error_kind(*m) for m in _ERROR_LINE.findall(tail)}
            found |= {"mended" if k == "lookup" and any(works[i + 1:]) else k for k in kinds}
    never = bool(invocation["command_matched"] and not invocation["tool_process_ok"])
    return dict(zip(SHALLOW_ERRORS, (never, bool(found & {"format", "lookup"}), "late_hour" in found, "mended" in found)))


# ---------------------------------------------------------------------------
# Names and instants in code
# ---------------------------------------------------------------------------
def _plain(src: str) -> str:
    """Code in the spelling of `ast.unparse`, so that spaces and quotes do not matter."""
    try:
        return ast.unparse(ast.parse(src))
    except SyntaxError:
        return src


def instant_pattern(t: datetime) -> str:
    """Regular expression for the usual ways to write a UTC instant as a literal."""
    return (rf"{t:%Y-%m-%d}[T ]{t:%H:%M}|{t:%Y%m%d}T{t:%H%M}|\({t.year}, {t.month}, {t.day}, {t.hour}, {t.minute}\b"
            rf"|\b{int(t.timestamp())}\b")


def day_pattern(d: date) -> str:
    """The same for a calendar date without a time."""
    return rf"'{d:%Y%m%d}'|\b{d:%Y%m%d}\b|'{d:%Y-%m-%d}'|\({d.year}, {d.month}, {d.day}(?:, 0)*(?=\)|, \w+=)"


class _Names:
    """Looks up names in a script by their assignments, including `a, b = x, y` and arguments of its own functions."""

    def __init__(self, tree: ast.Module, *, anywhere: bool = False) -> None:
        self.tree, self.anywhere = tree, anywhere
        self.assigns: dict[str, list[tuple[int, ast.expr]]] = defaultdict(list)
        self.one_line: dict[str, tuple[ast.arguments, ast.expr]] = {}  # functions that only return an expression
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        self.assigns[t.id].append((node.lineno, node.value))
                    elif isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple) and len(t.elts) == len(node.value.elts):
                        for x, v in zip(t.elts, node.value.elts):
                            if isinstance(x, ast.Name):
                                self.assigns[x.id].append((node.lineno, v))
                if isinstance(node.value, ast.Lambda) and isinstance(node.targets[0], ast.Name):
                    self.one_line[node.targets[0].id] = (node.value.args, node.value.body)
            elif isinstance(node, ast.FunctionDef) and len(node.body) == 1 and isinstance(node.body[0], ast.Return) and node.body[0].value:
                self.one_line[node.name] = (node.args, node.body[0].value)
        if anywhere:
            self._add_arguments()

    def _add_arguments(self) -> None:
        calls: dict[str, list[ast.Call]] = defaultdict(list)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                calls[node.func.id].append(node)
        for f in ast.walk(self.tree):
            if isinstance(f, ast.FunctionDef):
                names = [a.arg for a in f.args.args]
                given: dict[str, set[str]] = defaultdict(set)
                value: dict[str, ast.expr] = {}
                for c in calls[f.name]:
                    for name, v in [*zip(names, c.args), *((k.arg, k.value) for k in c.keywords if k.arg)]:
                        given[name].add(ast.unparse(v))
                        value[name] = v
                for name, seen in given.items():
                    if len(seen) == 1 and seen != {name}:
                        self.assigns[name].append((f.lineno, value[name]))

    def _latest(self, name: str, line: int) -> tuple[int, ast.expr] | None:
        found = self.assigns.get(name, [])
        prior = [(ln, v) for ln, v in found if ln < line]
        if prior:
            return max(prior, key=lambda x: x[0])
        return min(found, key=lambda x: x[0]) if self.anywhere and found else None

    def expand(self, expr: ast.expr, line: int, depth: int = 0) -> str:
        """Text of `expr` with every name replaced by its latest assignment before `line`, up to four levels deep."""
        text = ast.unparse(expr)
        if depth >= 4:
            return text
        for name in {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}:
            if got := self._latest(name, line):
                ln, value = got
                text = re.sub(rf"\b{re.escape(name)}\b", lambda _m, s=self.expand(value, ln, depth + 1): f"({s})", text)
        return text

    def fill(self, expr: ast.expr, line: int, depth: int = 0, given: dict[str, ast.expr] | None = None) -> ast.expr:
        """The same as a syntax tree. A call of a one-line function of the script becomes what the function returns."""
        names, given = self, given or {}

        class Fill(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.expr:
                if node.id in given:
                    return given[node.id]
                got = names._latest(node.id, line) if depth < 4 else None
                return names.fill(got[1], got[0], depth + 1) if got else node

            def visit_Call(self, node: ast.Call) -> ast.expr:
                known = names.one_line.get(node.func.id) if isinstance(node.func, ast.Name) and depth < 4 else None
                if known:
                    parameters = [a.arg for a in known[0].args]
                    values = dict(zip(parameters, node.args)) | {k.arg: k.value for k in node.keywords}
                    if values.keys() == set(parameters):
                        return names.fill(known[1], known[1].lineno, depth + 1, {k: self.visit(v) for k, v in values.items()})
                return self.generic_visit(node)

        return Fill().visit(copy.deepcopy(expr))


# ---------------------------------------------------------------------------
# Transit code: time origin, dates, clock times
# ---------------------------------------------------------------------------
_SAFE_INSTANT = re.compile(
    r"astimezone\([^\n]*?utc|\.timestamp\(|localize\(|\bTimestamp\(|tz_convert\(|"
    r"tzinfo=\(*(?:\w+\.)*(?:utc\b|ZoneInfo\(['\"]UTC['\"]\)(?! if\b))",
    re.I,
)
_TWELVE_HOURS = re.compile(
    r"^(?:(?:\w+\.)*(?:timedelta|td|_td|TD)\((?:hours=12(?:\.0)?|minutes=720|seconds=(?:43200|12 \* 3600|12 \* 60 \* 60))\)"
    r"|43200(?:\.0)?|12 \* 3600|12 \* 60 \* 60)$"
)
_MINUS_TWELVE_HOURS = re.compile(
    r"\b(?:timedelta|td|_td|TD)\((?:hours=-12(?:\.0)?|minutes=-720|seconds=-(?:43200|12 \* 3600|12 \* 60 \* 60))\)"
)


def has_local_noon_minus_12h(src: str) -> bool:
    """True if code subtracts 12 h from a local-time noon that was not first converted to UTC.

    Python keeps the wall clock in same-zone datetime arithmetic, so this yields local midnight.
    Expressions are normalised with `ast.unparse`, names are replaced by their latest assignment,
    then matched with regular expressions. Epoch seconds, `pytz.localize` and pandas timestamps are
    not affected by the pitfall and are excluded.
    """
    try:
        code = _Names(ast.parse(_strip(src)))
    except SyntaxError:
        return any(
            re.search(r"(?:noon\w*|\b12\b[^\n]*)\)?\s*(?:-\s*(?:\w+\.)*timedelta\(\s*hours\s*=\s*"
                      r"|\+\s*(?:\w+\.)*timedelta\(\s*hours\s*=\s*-\s*)12", ln)
            and not _SAFE_INSTANT.search(ln) and not re.search(r"utc", ln, re.I)
            for ln in src.splitlines()
        )
    expand = code.expand

    def is_12h(expr: ast.expr, line: int) -> bool:
        return bool(_TWELVE_HOURS.match(expand(expr, line).strip("()") if isinstance(expr, ast.Name) else ast.unparse(expr))
                    or _TWELVE_HOURS.match(re.sub(r"^\((.*)\)$", r"\1", expand(expr, line))))

    def local_noon(expr: ast.expr, line: int) -> bool:
        raw, full = ast.unparse(expr), expand(expr, line)
        if _SAFE_INSTANT.search(full):
            return False
        if raw == full and re.search(r"utc|epoch|\bts\b", raw, re.I):
            return False  # unresolved name that already claims to be UTC
        return bool(re.search(r"noon", raw, re.I) or re.search(r"noon|(?<![\w.])12(?![\w.])", full, re.I))

    for node in ast.walk(code.tree):
        if not isinstance(node, ast.BinOp):
            continue
        if isinstance(node.op, ast.Sub) and is_12h(node.right, node.lineno) and local_noon(node.left, node.lineno):
            if not re.fullmatch(r"[\d\s*.()+-]+", expand(node.left, node.lineno)):
                return True
        if isinstance(node.op, ast.Add) and local_noon(node.left, node.lineno):
            shift = expand(node.right, node.lineno)
            if _MINUS_TWELVE_HOURS.search(shift):
                return True
            if re.search(r"timedelta\(", shift) and re.search(r"- \(?(?:43200|12 \* 3600|(?:\w+\.)*timedelta\(hours=12\))", shift):
                return True
    return False


def requested_service_dates(attempt_dir: Path) -> set[str]:
    """Service dates expanded as full days: tool banner first, `--date` arguments as fallback."""
    from_banner: set[str] = set()
    from_args: set[str] = set()
    for ev in inv._read_tool_exec_events(attempt_dir):
        from_banner |= set(re.findall(r"GTFS_FEED feed=\S+ date=(\d{8}) \(prev=0\)", str(ev.get("output") or "")))
        for m in re.findall(r"--date[\s=,'\"]+((?:\d{8},?)+)", str(ev.get("command") or "")):
            from_args |= set(re.findall(r"\d{8}", m))
    for blob in executed_code(attempt_dir):
        for m in re.findall(r"--date[\s=,'\"]+((?:\d{8},?)+)", blob):
            from_args |= set(re.findall(r"\d{8}", m))
    return from_banner or from_args


def has_hms_or_tz_problem(src: str) -> bool:
    """`HH:MM:SS` parsed as a clock time (fails or wraps at 24:00:00)."""
    s = _strip(src)
    return bool(
        re.search(r"strptime\([^\n]*['\"]%H:%M:%S['\"]", s)
        or re.search(r"to_datetime\([^\n]*(?:gtfs_time|departure_time|%H:%M:%S['\"])", s)
        or re.search(r"\btime\.fromisoformat\(", s)
        or re.search(r"%\s*(?:24\b|86400\b)", s)
    )


_TZ_USE = re.compile(r"ZoneInfo|zoneinfo|pytz|astimezone|tz_localize|tz_convert|dateutil|utcoffset")
_ONE_DAY = r"(?:\w+\.)*(?:timedelta|Timedelta|td)\((?:days=1|1|hours=24)\)"
_DAY_LENGTH = re.compile(rf"^(?:{_ONE_DAY}|86400(?:\.0)?|24 \* 3600|24 \* 60 \* 60)$")
_HOUR_LENGTH = ("3600", "3600.0", "60 * 60")
_UTC = re.compile(r"^(?:(?:\w+\.)*utc|(?:\w+\.)*(?:ZoneInfo|timezone|gettz)\('UTC'\)|'UTC')$", re.I)
_UNIT_CHANGE = re.compile(r" (?://?|\*) (?:1000000000(?:\.0)?|10 \*\* 9|1000(?:\.0)?)(?![\w.])")  # ns, ms and s
_CONVERTED = re.compile(r"astimezone\([^\n]*?utc|\.timestamp\(|localize\(|\bTimestamp\(|tz_convert\(", re.I)
_MONTH_AND_DAY = re.compile(r"\b\d{4}, \d{1,2}, \d{1,2}\b|\b(?:month|day)=\d{1,2}\b")  # a 12 in a date is no hour
_CLOCK_TIME = re.compile(r"\d:\d|%H|%T")
_NEUTRAL_CALLS = frozenset({"int", "float", "round", "str", "datetime", "Timestamp"})


def _called(x: ast.AST) -> str:
    """Name of the function or method that `x` calls, without what stands before it."""
    f = x.func if isinstance(x, ast.Call) else None
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _is_zero(x: ast.expr) -> bool:
    return isinstance(x, ast.Constant) and x.value == 0


def _zones(x: ast.expr) -> list[str]:
    """Zones that the steps of an expression name, the outermost step first. `?` stands for the zone of the machine."""
    out: list[str] = []
    for n in ast.walk(x):
        if not isinstance(n, ast.Call):
            continue
        named = [k.value for k in n.keywords if k.arg in ("tzinfo", "tz")]
        name, place = _called(n), {"astimezone": 0, "tz_convert": 0, "tz_localize": 0, "fromtimestamp": 1}.get(_called(n))
        if named:
            out.append(ast.unparse(named[0]))
        elif place is not None:
            out.append(ast.unparse(n.args[place]) if len(n.args) > place else "?")
        elif name == "localize" and isinstance(n.func, ast.Attribute):
            out.append(ast.unparse(n.func.value))
    return out


def _is_window_start(x: ast.expr, start: re.Pattern[str]) -> bool:
    """`x` is the start of the window itself, perhaps in another unit or type, and nothing computed from it."""
    if not start.search(ast.unparse(x)):
        return False
    for n in ast.walk(x):
        if isinstance(n, ast.Call):
            if any(k.arg in ("year", "month", "day", "hour") for k in n.keywords):
                return False
            # A longer function of the script may do anything with the start. One that gets only the text reads it.
            if isinstance(n.func, ast.Name) and n.func.id not in _NEUTRAL_CALLS and not all(isinstance(a, ast.Constant) for a in n.args):
                return False
    plain = ast.parse(_UNIT_CHANGE.sub("", ast.unparse(x)), mode="eval")
    return all(isinstance(n.op, ast.Sub) and "1970, 1, 1" in ast.unparse(n.right) for n in ast.walk(plain) if isinstance(n, ast.BinOp))


def _floors_window_start(x: ast.expr, start: re.Pattern[str]) -> bool:
    """Three spellings only: `t - t % 3600`, `t // 3600 * 3600`, and minute 0 (or `floor('h')`) of an instant in UTC."""
    def by_an_hour(n: ast.expr, op: type[ast.operator]) -> bool:
        return isinstance(n, ast.BinOp) and isinstance(n.op, op) and ast.unparse(n.right) in _HOUR_LENGTH

    if isinstance(x, ast.BinOp):
        if isinstance(x.op, ast.Sub) and by_an_hour(x.right, ast.Mod):
            return ast.unparse(x.left) == ast.unparse(x.right.left) and _is_window_start(x.left, start)
        for whole, hour in ((x.left, x.right), (x.right, x.left)):
            if isinstance(x.op, ast.Mult) and by_an_hour(whole, ast.FloorDiv) and ast.unparse(hour) in _HOUR_LENGTH:
                return _is_window_start(whole.left, start)
        return False
    if not (isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)):
        return False
    given = {k.arg: k.value for k in x.keywords}
    if x.func.attr == "replace":
        if x.args or not given.keys() <= {"minute", "second", "microsecond", "nanosecond", "tzinfo"} or not _is_zero(given.get("minute")):
            return False
    elif not (x.func.attr == "floor" and len(x.args) == 1 and isinstance(x.args[0], ast.Constant) and x.args[0].value in ("h", "H", "1h", "1H")):
        return False
    return all(_UTC.match(z) for z in _zones(x)[:1]) and _is_window_start(x.func.value, start)


def _is_midnight_of_a_date(n: ast.AST) -> bool:
    """`n` builds a time from a calendar date alone: `datetime(y, m, d)`, `combine(d, time(0))` or a text without a clock time."""
    name = _called(n)
    if name == "datetime":
        return len(n.args) >= 3 and all(map(_is_zero, n.args[3:7])) and all(_is_zero(k.value) for k in n.keywords if k.arg not in ("tzinfo", "fold"))
    if name == "combine":
        clock = ast.unparse(n.args[1]) if len(n.args) > 1 else ""
        return bool(re.fullmatch(r"(?:\w+\.)*(?:time\((?:0(?:, 0)*)?(?:(?:, )?tzinfo=.*)?\)|min\.time\(\)|min)", clock))
    if name == "fromisoformat" and not ast.unparse(n).startswith(("datetime.fromiso", "datetime.datetime.fromiso", "dt.datetime.fromiso")):
        return False  # a date, not yet a time
    return name in ("strptime", "fromisoformat", "Timestamp", "to_datetime") and not _CLOCK_TIME.search(ast.unparse(n))


class _HideDates(ast.NodeTransformer):
    """Puts a plain name in the place of every `x.date()`: from there on it is a calendar date, whatever `x` was."""

    def visit_Call(self, node: ast.Call) -> ast.expr:
        return ast.Name("calendar_date", ast.Load()) if _called(node) == "date" and not node.args else self.generic_visit(node)


def _is_next_midnight_less_a_day(x: ast.expr, window: re.Pattern[str], next_day: re.Pattern[str]) -> bool:
    """Local midnight of the next day, built from a calendar date and converted to UTC, less 24 hours."""
    if not (isinstance(x, ast.BinOp) and isinstance(x.op, ast.Sub) and _DAY_LENGTH.match(ast.unparse(x.right))):
        return False
    midnight = _HideDates().visit(copy.deepcopy(x.left))
    text = ast.unparse(midnight)
    return bool(
        any(_is_midnight_of_a_date(n) for n in ast.walk(midnight)) and next_day.search(text) and not window.search(text)
        and _CONVERTED.search(text) and any(z != "?" and not _UTC.match(z) for z in _zones(midnight))
        and not re.search(r"noon|(?<![\w.])12(?![\w.])", _MONTH_AND_DAY.sub("", text), re.I)
    )


def equivalent_origins(code: list[str], t0: datetime, day: date) -> list[str]:
    """Ways to the right time origin without building local noon. No mistake, and no sign that the rule was understood.

    `window_start_floored`: start of the UTC window rounded down to the hour.
    `next_midnight_minus_24h`: local midnight of the next day converted to UTC, less 24 hours.
    In doubt a script is not counted: `s // 3600` alone prints a clock time, and the window start plus one day
    minus one day is the window start.
    """
    found: set[str] = set()
    start = re.compile(instant_pattern(t0))
    next_day = re.compile(day_pattern(day + timedelta(days=1)) + rf"|\+ {_ONE_DAY}|{_ONE_DAY} \+")
    for blob in code:
        try:
            names = _Names(ast.parse(_strip(blob)), anywhere=True)
        except SyntaxError:
            continue
        for node in ast.walk(names.tree):
            if (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Mult))) or _called(node) in ("replace", "floor", *names.one_line):
                x = names.fill(node, node.lineno)
                if _floors_window_start(x, start):
                    found.add("window_start_floored")
                elif _is_next_midnight_less_a_day(x, start, next_day):
                    found.add("next_midnight_minus_24h")
    return sorted(found)


# ---------------------------------------------------------------------------
# Transit code: is the time window applied to both service days?
# ---------------------------------------------------------------------------
_ORDER = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_INTERVAL_NAMES = frozenset({
    "query", "eval", "searchsorted", "bisect", "bisect_left", "bisect_right", "cut", "clip", "interval_range", "Interval",
    "IntervalIndex", "truncate", "between_time", "filter", "where", "mask", "digitize", "histogram", "sqlite3", "duckdb",
    "merge_asof", "slice_indexer", "min", "max", "minimum", "maximum",
})
_HARMLESS_LIMITS = frozenset({0, 1, 12, 24, 43200, 86400})  # tests for empty lists and for times after midnight


class _WindowReader:
    """Collects comparisons with the two window edges, and the service day to which each of them is limited."""

    def __init__(self, tree: ast.Module, t0: datetime, t1: datetime, day: date) -> None:
        self.names = _Names(tree, anywhere=True)
        self.edges = {"start": re.compile(instant_pattern(t0)), "end": re.compile(instant_pattern(t1))}
        self.days = {"target_day": day_pattern(day), "previous_day": day_pattern(day - timedelta(days=1))}
        self.parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        self.found: list[tuple[str, str | None]] = []  # (edge, day or None for both; "?" if unclear)
        self.unexplained = False
        self.mentioned = {e for e, rx in self.edges.items() if rx.search(ast.unparse(tree))}
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                self._compare(node)
            elif isinstance(node, ast.Call):
                self._call(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.unexplained |= any(a.name.split(".")[0] in _INTERVAL_NAMES for a in node.names)
            elif isinstance(node, ast.Slice) and any(self._edge(x) for x in (node.lower, node.upper) if x is not None):
                self.unexplained = True

    def _edge(self, expr: ast.expr) -> str | None:
        """`start` or `end` for a plain window edge, `derived` if anything was computed from one."""
        text = self.names.expand(expr, getattr(expr, "lineno", 0))
        hits = [e for e, rx in self.edges.items() if rx.search(text)]
        if not hits:
            return None
        text = _UNIT_CHANGE.sub("", text)
        try:
            plain = not any(isinstance(n, ast.BinOp) for n in ast.walk(ast.parse(text, mode="eval")))
        except SyntaxError:
            plain = False
        return hits[0] if len(hits) == 1 and plain else "derived"

    def _compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        for left, op, right in zip(operands, node.ops, operands[1:]):
            if not isinstance(op, _ORDER):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, ast.Call) and getattr(right.func, "id", "") == "range":
                    self.unexplained = True
                continue
            edges = [self._edge(x) for x in (left, right)]
            plain = [e for e in edges if e in ("start", "end")]
            if len(plain) == 1:
                other = right if edges[0] in ("start", "end") else left
                self.found.append((plain[0], self._day_of(node, other)))
            elif not plain and not any(isinstance(x, ast.Constant) and x.value in _HARMLESS_LIMITS for x in (left, right)):
                self.unexplained = True

    def _call(self, node: ast.Call) -> None:
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if name == "between" and isinstance(node.func, ast.Attribute):
            args = [*node.args, *(k.value for k in node.keywords if k.arg in ("left", "right"))][:2]
            if [self._edge(a) for a in args] == ["start", "end"]:
                day = self._day_of(node, node.func.value)
                self.found += [("start", day), ("end", day)]
            else:
                self.unexplained = True
        elif name in _INTERVAL_NAMES:
            self.unexplained = True

    def _equal_day(self, test: ast.AST) -> str | None:
        """Service day to which a condition limits the rows; `?` if it is not a plain equality with one day."""
        hits = set()
        for node in ast.walk(test):
            if not isinstance(node, ast.Compare):
                continue
            text = self.names.expand(node, node.lineno)
            days = [d for d, rx in self.days.items() if re.search(rx, text)]
            if days:
                simple = len(days) == 1 and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
                flip = {"target_day": "previous_day", "previous_day": "target_day"}
                hits.add((days[0] if isinstance(node.ops[0], ast.Eq) else flip[days[0]]) if simple else "?")
        if any(isinstance(n, (ast.Or, ast.Not, ast.BitOr, ast.Invert)) for n in ast.walk(test)) and hits:
            return "?"
        return hits.pop() if len(hits) == 1 else ("?" if hits else None)

    def _day_of(self, node: ast.AST, value: ast.expr) -> str | None:
        limits: set[str] = set()
        child, up = node, self.parent.get(node)
        while up is not None:
            if (isinstance(up, ast.BoolOp) and isinstance(up.op, ast.And)) or (isinstance(up, ast.BinOp) and isinstance(up.op, ast.BitAnd)):
                parts = up.values if isinstance(up, ast.BoolOp) else [up.left, up.right]
                limits |= {self._equal_day(p) for p in parts if p is not child} - {None}
            elif isinstance(up, ast.comprehension):
                limits |= {self._equal_day(p) for p in up.ifs if p is not child} - {None}
            elif isinstance(up, (ast.If, ast.IfExp)) and child is not up.test:
                got = self._equal_day(up.test)
                body = up.body if isinstance(up.body, list) else [up.body]
                if got:
                    flip = {"target_day": "previous_day", "previous_day": "target_day", "?": "?"}
                    limits.add(got if child in body else flip[got])
            child, up = up, self.parent.get(up)
        if not limits:  # rows may have been selected earlier: `d = df[df.service_date == '...']`
            text = self.names.expand(value, getattr(value, "lineno", 0))
            limits = {d for d, rx in self.days.items() if re.search(rf"== (?:{rx})|(?:{rx}) ==", text)}
            if len(limits) == 2:
                return "?"
        return limits.pop() if len(limits) == 1 else ("?" if limits else None)

    def state(self, day: str) -> str:
        edges = {e for e, d in self.found if d in (None, day)}
        if len(edges) == 2:
            return "both_ends"
        if self.unexplained or any(d == "?" for _, d in self.found):
            return "undetermined"
        # Every edge in the script is accounted for, and at most one of them is applied to this day.
        return ("none", "one_end")[len(edges)] if self.mentioned <= {e for e, _ in self.found} else "undetermined"


def window_filter(code: list[str], t0: datetime, t1: datetime, day: date) -> dict[str, str]:
    """How the script that writes the answer filters each service day by the UTC window.

    `none` and `one_end` are given only if the whole script is understood: it reads the timetable itself, and
    no other comparison, interval function or derived limit could hide a filter. In doubt `undetermined`.
    """
    states: dict[str, set[str]] = {"target_day": set(), "previous_day": set()}
    for blob in code:
        if "answer.json" not in blob or not re.search(r"\.dump\(|\.write\(|write_text\(|to_json\(", blob):
            continue  # exploration, or a look at the finished answer
        try:
            reader = _WindowReader(ast.parse(_strip(blob)), t0, t1, day)
        except SyntaxError:
            continue  # it never ran
        for d in states:
            got = reader.state(d)
            if got in ("none", "one_end") and not re.search(r"stop_events|departures|stop_times|gtfs_time|iso_utc|epoch_utc", blob):
                got = "undetermined"
            states[d].add(got)
    return {d: s.pop() if len(s) == 1 else "undetermined" for d, s in states.items()}


# ---------------------------------------------------------------------------
# Record of one failed run: end, answer file, matching wrong methods, code evidence, summary category
# ---------------------------------------------------------------------------
def _num(x: Any) -> float | None:
    try:
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None
    except OverflowError:  # a whole number beyond the range of `float`
        return None


def answer_file_state(answer: Any, truth: dict[str, Any]) -> str:
    """`answer` is the parsed file, None if there is none, or a string if it could not be parsed."""
    if answer is None:
        return "absent"
    if not isinstance(answer, dict):
        return "malformed"
    if {str(k) for k in answer} != set(truth["answer"]):
        return "key_mismatch"
    return "valid" if all(v is None or _num(v) is not None for v in answer.values()) else "malformed"


def matching_methods(answer: dict[str, Any], truth: dict[str, Any], variants: dict[str, dict[str, Any]]) -> list[str]:
    """All wrong methods whose stored answer agrees with this one: every value within the tolerance of the task,
    or named by the diagnosis that the earlier studies used."""
    wrong = {n: v for n, v in variants.items() if not n.startswith(("valid_", "check_"))}
    exact = {n for n, v in wrong.items() if score_answer({"answer": v["values"], "tolerance": truth["tolerance"]}, answer)["pass"]}
    got = classify_failure(flatten({str(k): v for k, v in answer.items()}), score_answer(truth, answer), truth, {"variants": wrong})
    return sorted(exact | ({got["label"], *got["ambiguous_candidates"]} & wrong.keys()))


def run_end(res: dict[str, Any]) -> str:
    """How a settled run ended. An interface error counts only after the time limit or as three rejected requests."""
    return ENDS.get(str(res.get("termination")), "timed_out" if res.get("interface_error_after_limit") else "rejected_requests")


def _record(res: dict[str, Any], state: str, methods: list[str], evidence: list[str], found: list[str | None],
            order: tuple[str, ...]) -> dict[str, Any]:
    end = run_end(res)
    first = [
        "budget_exhausted" if end in ("timed_out", "step_limit", "context_overflow") else None,
        "rejected_requests" if end == "rejected_requests" else None,
        "no_answer_file" if state == "absent" else None,
        "answer_format" if state in ("malformed", "key_mismatch") else None,
    ]
    named = {c for c in (*first, *found) if c}
    category = next(c for c in order if c in named or c == "undetermined")
    return {"end": end, "answer_file": state, "matching_methods": methods, "code_evidence": evidence, "category": category}


def _wrong_targets(answer: dict[str, Any], truth: dict[str, Any], variants: dict[str, Any]) -> str:
    """Whether targets that no restriction touches are wrong too."""
    ref = truth["answer"]
    norel = next((variants[v]["values"] for v in N_IGNORE_VARIANTS if v in variants), {})
    free = {t for t, r in ref.items() if _num(r) is not None and _num(norel.get(t)) is not None and abs(r - norel[t]) <= INVARIANCE_M}
    limit = truth["tolerance"]["value"] + 1e-9
    wrong = {t for t, r in ref.items() if (_num(answer[t]) is None) != (_num(r) is None)
             or (_num(r) is not None and abs(answer[t] - r) > limit)}
    if len(free) < MIN_UNRESTRICTED_TARGETS or not wrong:
        return "undetermined"
    return "also_unrestricted_targets" if wrong & free else "only_restricted_targets"


def _state_and_methods(steps: Steps, answer: Any, truth: dict[str, Any], variants: dict[str, Any]) -> tuple[str, list[str]]:
    state = steps("answer_file", "undetermined", answer_file_state, answer, truth)
    return state, steps("matching_methods", [], matching_methods, answer, truth, variants) if isinstance(answer, dict) else []


def n_failure_record(
    *, res: dict[str, Any], role: str, arm: str, answer: Any, truth: dict[str, Any], variants: dict[str, Any],
    opened_restrictions: bool | None, parsed_osm_relations: bool | None, read_turn_graph: bool | None, has_code: bool,
    steps: Steps | None = None,
) -> dict[str, Any]:
    """The three notes on the code are None if the code could not be read; then nothing is said about it."""
    steps = steps or Steps()
    state, methods = _state_and_methods(steps, answer, truth, variants)
    evidence = [name for name, hit in (("opened_restrictions_table", opened_restrictions), ("parsed_osm_restrictions", parsed_osm_relations),
                                       ("read_turn_graph", arm == "deep" and read_turn_graph)) if hit]
    if has_code and not evidence and None not in (opened_restrictions, parsed_osm_relations, read_turn_graph):
        evidence = ["restrictions_untouched"]
    # Which targets are wrong; on a twin no target depends on the restrictions, so this says nothing there.
    where = steps("wrong_targets", "undetermined", _wrong_targets, answer, truth, variants) if role == "active" and state == "valid" else None
    found = [
        "ignored_restrictions" if N_KEY_TRAP in methods or (role == "active" and evidence == ["restrictions_untouched"]) else None,
        {"also_unrestricted_targets": "global_or_overblock_bug", "only_restricted_targets": "attempted_turn_logic_error"}.get(where or ""),
    ]
    return {**_record(res, state, methods, evidence, found, N_CATEGORIES), "wrong_targets": where}


def s_failure_record(
    *, res: dict[str, Any], role: str, arm: str, answer: Any, truth: dict[str, Any], variants: dict[str, Any],
    local_clock: dict[str, Any], code: list[str], service_date: str, dates_requested: set[str], window: dict[str, str],
    steps: Steps | None = None,
) -> dict[str, Any]:
    steps = steps or Steps()
    state, methods = _state_and_methods(steps, answer, truth, {**variants, S_CLOCK: {"values": local_clock}})
    deep = arm == "deep"  # the deep tool has converted the times, so missing conversions are no evidence there

    def any_script(name: str, test: Callable[[str], bool]) -> bool:
        return steps(name, False, lambda: any(test(c) for c in code))

    evidence = [name for name, hit in (
        # On a twin, noon minus 12 hours in local time is the correct instant.
        ("local_noon_minus_12h", role == "active" and any_script("local_noon_minus_12h", has_local_noon_minus_12h)),
        ("wrong_service_date", bool(dates_requested) and service_date not in dates_requested),
        ("clock_time_parsing", not deep and any_script("clock_time_parsing", has_hms_or_tz_problem)),
        ("no_timezone_conversion", not deep and bool(code) and not any(_TZ_USE.search(c) for c in code)),
        *((f"window_{d}_{s}", s in ("none", "one_end")) for d, s in window.items()),
    ) if hit]
    found = [
        "local_clock" if S_CLOCK in methods else None,
        "pep495_local_sub12" if "local_noon_minus_12h" in evidence else None,
        "naive_midnight" if S_KEY_TRAP in methods else None,
        "wrong_service_date" if "wrong_service_date" in evidence else None,
        "hms_or_tz_error" if {"clock_time_parsing", "no_timezone_conversion"} & set(evidence) else None,
        "window_filter" if any(e.startswith("window_") for e in evidence) else None,
    ]
    return _record(res, state, methods, evidence, found, S_CATEGORIES)


def hits(record: dict[str, Any]) -> list[str]:
    """Everything that points to a mistake; reading the restrictions or the turn table does not."""
    return [*record["matching_methods"], *(e for e in record["code_evidence"]
                                           if e not in ("opened_restrictions_table", "parsed_osm_restrictions", "read_turn_graph"))]
