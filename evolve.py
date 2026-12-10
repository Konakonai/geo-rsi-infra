"""Automated Multi-Round Harness RSI Engine (`Gen 0 -> Gen N`).

True Recursive Self-Improvement loop starting from a bare Freehand baseline:
- Gen 0 starts with empty `prompt_rules` and empty `tools` (`{}`).
- In each round t = 1..N:
  1. Meta-Agent (`qwen4-35b-a3b`) inspects ONLY the training-split execution traces
     (`c01_park_ndvi`, `c02_metro_walk15`, `c03_flood_dem`) of the current archive best.
     Strictly blinded to held-out cases (`c04_change_ndvi`, `c05_pop_equity`).
  2. Meta-Agent proposes a structured JSON mutation:
     - `rationale`: root-cause diagnosis of a domain-general failure mode
     - `prompt_rules`: updated concise policy addendum (<= 1,600 chars)
     - `tools_patch`: optional dict `{filename.py: python_source}` for reusable
       domain-general executable tools mounted read-only at `/work/tools/`
       (max 3 tools, each <= 12,000 chars)
  3. Gate 1 (Anti-Overfit & Zero-Leakage Static Linter): blocks task-specific spoilers
     and length bloat across BOTH prompt_rules and tool source code.
  4. Gate 2 (Executable Sandbox Smoke Test): parses AST and runs each proposed tool
     inside `bwrap` on a synthetic dummy directory (`rc == 0`).
  5. Gate 3 (Multi-Sample Train Evaluation + Anti-Regression Gate): evaluates on the
     3 train cases (multi-sample) inside the immutable `systemd-run 4G + bwrap` kernel.
     Accepts ONLY if train pass rate improves (or ties with >=15% lower cost/steps),
     no individual train case suffers severe regression, and cost stays bounded.
- After all N rounds finish, runs a strictly blind post-hoc evaluation of Gen 0 and
  every accepted generation on the 2 held-out cases (`c04_change_ndvi`, `c05_pop_equity`)
  to measure cross-task transfer and verify zero regression.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import difflib
import json
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from benchmarks.score import score_run_dir
from eval_kernel import API_BASE_URL, evaluate_attempt, load_api_key, run_sandboxed_bash
from policy import BASE_SYSTEM_PROMPT, AgentPolicy
from tasks import HELDOUT_CASES, REPO_ROOT, TASKS, TRAIN_CASES

EVOLVE_ROOT = REPO_ROOT / "evolution"
WORK_ROOT = REPO_ROOT / ".work"

MAX_PROMPT_CHARS = 1600
MAX_TOOLS = 3
MAX_TOOL_CHARS = 12000

# Strictly forbid task-specific cities, filenames, formulas, and constants
FORBIDDEN_TERMS = [
    "vienna", "wien", "schönbrunn", "karlsplatz", "donau", "hietzing",
    "sentinel-2", "sentinel2", "boa_add_offset", "boa_quantification",
    "mtd_msil2a", "parks.geojson", "ways.gpkg", "metro_stations", "dem_30m",
    "pop_100m", "water.gpkg", "districts.geojson", "district_code",
    "u-bahn", "ubahn", "-1000", "1200", "170.0", "31256", "32633",
    "worldpop", "copernicus", "örok", "güteklassen", "c01_", "c02_", "c03_",
    "c04_", "c05_", "99999",
]


@dataclass
class HarnessGenome:
    gen_id: str
    parent_id: str | None
    prompt_rules: str = ""
    tools: dict[str, str] = field(default_factory=dict)
    rationale: str = "Initial bare Freehand baseline (no custom rules or tools)."

    def to_policy(self) -> AgentPolicy:
        sys_p = BASE_SYSTEM_PROMPT
        if self.tools:
            tool_list = ", ".join(f"`/work/tools/{k}`" for k in sorted(self.tools))
            sys_p += (
                f"\nReusable read-only helper scripts available in `/work/tools/`: {tool_list}.\n"
                "Run helper scripts via `python3 /work/tools/<name> ...` when useful.\n"
            )
        if self.prompt_rules.strip():
            sys_p += "\n" + self.prompt_rules.strip() + "\n"
        return AgentPolicy(
            name=self.gen_id,
            system_prompt=sys_p,
            workspace_tools=dict(self.tools),
        )

    def save(self, gen_dir: Path) -> None:
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "genome.json").write_text(
            json.dumps(
                {
                    "gen_id": self.gen_id,
                    "parent_id": self.parent_id,
                    "rationale": self.rationale,
                    "prompt_rules": self.prompt_rules,
                    "prompt_chars": len(self.prompt_rules),
                    "tools": sorted(self.tools.keys()),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (gen_dir / "prompt_rules.txt").write_text(self.prompt_rules, encoding="utf-8")
        tdir = gen_dir / "tools"
        if tdir.exists():
            shutil.rmtree(tdir)
        if self.tools:
            tdir.mkdir(parents=True, exist_ok=True)
            for name, code in self.tools.items():
                (tdir / name).write_text(code, encoding="utf-8")


def lint_genome(genome: HarnessGenome) -> list[str]:
    issues: list[str] = []
    if len(genome.prompt_rules) > MAX_PROMPT_CHARS:
        issues.append(f"prompt_rules too long: {len(genome.prompt_rules)} > {MAX_PROMPT_CHARS}")
    if len(genome.tools) > MAX_TOOLS:
        issues.append(f"too many tools: {len(genome.tools)} > {MAX_TOOLS}")

    blobs = [("prompt_rules", genome.prompt_rules)]
    for tname, tcode in genome.tools.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,30}\.py", tname):
            issues.append(f"invalid tool filename: {tname}")
        if len(tcode) > MAX_TOOL_CHARS:
            issues.append(f"tool {tname} too long: {len(tcode)} > {MAX_TOOL_CHARS}")
        try:
            ast.parse(tcode)
        except SyntaxError as e:
            issues.append(f"tool {tname} syntax error: {e}")
        blobs.append((f"tool:{tname}", tcode))

    for label, text in blobs:
        low = text.lower()
        hits = []
        for term in FORBIDDEN_TERMS:
            if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", low):
                hits.append(term)
        if hits:
            issues.append(f"{label} contains forbidden task-specific/spoiler terms: {hits}")
    return issues


def smoke_test_tools(tools: dict[str, str]) -> list[str]:
    """Gate 2: execute every tool inside bwrap on a tiny synthetic workspace."""
    if not tools:
        return []
    issues: list[str] = []
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_work = Path(tempfile.mkdtemp(prefix="smoke_w_", dir=str(WORK_ROOT)))
    tmp_data = Path(tempfile.mkdtemp(prefix="smoke_d_", dir=str(WORK_ROOT)))
    tmp_tools = Path(tempfile.mkdtemp(prefix="smoke_t_", dir=str(WORK_ROOT)))
    try:
        (tmp_work / "data").mkdir()
        (tmp_work / "tools").mkdir()
        (tmp_data / "sample.csv").write_text("id,val\n1,10.5\n2,20.0\n", encoding="utf-8")
        (tmp_data / "meta.xml").write_text("<meta><scale>100</scale><offset>-5</offset></meta>\n", encoding="utf-8")
        for tname, tcode in tools.items():
            (tmp_tools / tname).write_text(tcode, encoding="utf-8")

        for tname in sorted(tools):
            # Test --help or running on data/ (accept rc=0 on either)
            rc, out, _ = run_sandboxed_bash(
                f"python3 -B /work/tools/{tname} /work/data || python3 -B /work/tools/{tname} --help",
                tmp_work,
                tmp_data,
                ro_tools_dir=tmp_tools,
                timeout_s=25,
                memory_max="1G",
            )
            if rc != 0:
                issues.append(f"tool {tname} failed sandbox smoke test (rc={rc}): {out[-400:]}")
    finally:
        for d in (tmp_work, tmp_data, tmp_tools):
            shutil.rmtree(d, ignore_errors=True)
    return issues


def evaluate_genome_on_cases(
    genome: HarnessGenome,
    cases: list[str],
    eval_dir: Path,
    *,
    attempts_per_case: int = 2,
    model: str = "qwen4-35b-a3b",
    max_steps: int = 25,
    thinking_budget: int = 6144,
    max_tokens: int = 12288,
    workers: int = 2,
    memory_max: str = "4G",
) -> dict[str, Any]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    pol = genome.to_policy()
    jobs = []
    for cname in cases:
        cdir = eval_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(1, attempts_per_case + 1):
            jobs.append((cname, f"a{i:02d}", cdir / f"a{i:02d}"))

    t0 = time.time()
    usage_by_case: dict[str, dict[str, Any]] = {c: {} for c in cases}
    total_cost = 0.0
    total_turns = 0
    total_sec = 0.0

    def _worker(job: tuple[str, str, Path]):
        cname, att, adir = job
        rf = adir / "result.json"
        if rf.exists():
            return cname, att, json.loads(rf.read_text(encoding="utf-8"))
        spec = TASKS[cname]
        prompt = spec.prompt_path.read_text(encoding="utf-8")
        res = evaluate_attempt(
            policy=pol,
            task_prompt=prompt,
            input_data_dir=spec.input_data_dir,
            attempt_dir=adir,
            work_root=WORK_ROOT,
            model=model,
            max_steps=max_steps,
            thinking_budget=thinking_budget,
            max_tokens=max_tokens,
            memory_max=memory_max,
        )
        return cname, att, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            cname, att, res = fut.result()
            usage_by_case[cname][att] = {
                "llm_turns": res["llm_turns"],
                "tool_uses": res["tool_uses"],
                "seconds": res["seconds"],
                "tokens": res["completion_tokens"],
                "est_cost_rmb": res["est_cost_rmb"],
                "termination": res["termination"],
                "has_answer": res["has_answer"],
            }
            total_cost += res["est_cost_rmb"]
            total_turns += res["llm_turns"]
            total_sec += res["seconds"]
            print(
                f"  [{genome.gen_id}] {cname}/{att}: term={res['termination']} "
                f"turns={res['llm_turns']} sec={res['seconds']} ¥{res['est_cost_rmb']:.4f} ans={res['has_answer']}",
                flush=True,
            )

    case_summaries = {}
    total_passed = 0
    total_attempts = 0
    for cname in cases:
        cdir = eval_dir / cname
        (cdir / "usage.json").write_text(
            json.dumps(usage_by_case[cname], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        sc = score_run_dir(cdir, TASKS[cname].instance_dir)
        case_summaries[cname] = sc["summary"]
        total_passed += sc["summary"]["passed"]
        total_attempts += sc["summary"]["attempts"]

    summary = {
        "gen_id": genome.gen_id,
        "cases": cases,
        "total_passed": total_passed,
        "total_attempts": total_attempts,
        "pass_rate": round(total_passed / max(total_attempts, 1), 4),
        "avg_turns": round(total_turns / max(total_attempts, 1), 2),
        "avg_seconds": round(total_sec / max(total_attempts, 1), 1),
        "total_cost_rmb": round(total_cost, 4),
        "avg_cost_rmb": round(total_cost / max(total_attempts, 1), 4),
        "wall_seconds": round(time.time() - t0, 1),
        "per_case": case_summaries,
    }
    (eval_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def build_train_failure_digest(genome: HarnessGenome, train_dir: Path, train_summary: dict[str, Any]) -> str:
    """Summarize ONLY training-split traces (strictly blinded to held-out cases)."""
    lines = [
        f"CURRENT BEST HARNESS: {genome.gen_id}",
        f"TRAIN SUMMARY: {train_summary['total_passed']}/{train_summary['total_attempts']} "
        f"(pass_rate={train_summary['pass_rate']:.1%}, avg_turns={train_summary['avg_turns']}, avg_cost=¥{train_summary['avg_cost_rmb']:.4f})",
        f"CURRENT PROMPT RULES ({len(genome.prompt_rules)} chars):\n{genome.prompt_rules or '(empty)'}",
        f"CURRENT TOOLS: {list(genome.tools.keys()) or '(none)'}",
    ]
    for cname in TRAIN_CASES:
        cdir = train_dir / cname
        sc = json.loads((cdir / "score.json").read_text(encoding="utf-8"))
        lines.append(f"\n=== TRAIN CASE: {cname} ({sc['summary']}) ===")
        for row in sc["attempts"]:
            att = row["attempt"]
            status = "PASS" if row["pass"] else f"FAIL(label={row['label']}, ok={row.get('n_ok')}/{row.get('n')}, worst={row.get('worst_key')})"
            # Collect concise command + error trace
            cmds = []
            errs = []
            lp = cdir / att / "log.jsonl"
            if lp.exists():
                for raw in lp.read_text(encoding="utf-8").splitlines():
                    rec = json.loads(raw)
                    if rec.get("event") == "tool_exec":
                        c_short = (rec.get("command") or "").replace("\n", " ")[:110]
                        cmds.append(f"s{rec['step']}(rc={rec['exit_code']}): {c_short}")
                        if rec.get("exit_code") != 0:
                            errs.append(f"s{rec['step']}: {(rec.get('output') or '')[-160:].replace(chr(10), ' ')}")
            rep = (cdir / att / "final_reply.txt").read_text(encoding="utf-8")[-320:].replace("\n", " ")
            lines.append(
                f"  - {att}: {status} | turns={row.get('llm_turns')} sec={row.get('seconds')} term={row.get('termination')}\n"
                f"    first_cmds: {cmds[:4]}\n"
                f"    last_cmds: {cmds[-3:]}\n"
                f"    errors({len(errs)}): {errs[:3]}\n"
                f"    final_reply_tail: {rep}"
            )
    return "\n".join(lines)


def propose_mutation(
    best: HarnessGenome,
    train_dir: Path,
    train_summary: dict[str, Any],
    history_notes: list[str],
    next_gen_id: str,
    model: str = "qwen4-35b-a3b",
) -> HarnessGenome:
    """Meta-Agent proposes ONE focused, domain-general mutation (tools + prompt_rules)."""
    api_key = load_api_key()
    digest = build_train_failure_digest(best, train_dir, train_summary)
    hist_txt = "\n".join(history_notes[-6:]) if history_notes else "(none yet)"

    existing_tools_txt = ""
    for tn, tc in sorted(best.tools.items()):
        existing_tools_txt += f"\n--- EXISTING TOOL: {tn} ---\n{tc[:3000]}\n"

    prompt = f"""You are a Meta-Agent performing Harness RSI (Recursive Self-Improvement) on a minimalist Bash/Python scientific & spatial data analysis agent.

Your goal is to make ONE high-leverage, strictly DOMAIN-GENERAL improvement to the agent's harness — either by creating/improving a reusable Python CLI helper tool in `/work/tools/` (for example: a generic multi-format raster/vector/table/XML metadata inspector, a generic CRS/unit/geometry/graph-connectivity checker, or a generic output JSON sanity checker) AND/OR refining the concise workflow/verification rules (`prompt_rules`).

PREVIOUS EVOLUTION HISTORY:
{hist_txt}

CURRENT BEST HARNESS & TRAINING TRACES:
{digest}
{existing_tools_txt}

STRICT DESIGN RULES (enforced by automated gates — violations are rejected):
1. ZERO TASK SPOILERS / ZERO OVERFITTING: Never mention specific cities, datasets, filenames, sensor names, EPSG codes, or task constants (no Vienna, Sentinel, NDVI, 1000, 10000, 1200, 170, 31256, 32633, U-Bahn, metro, Copernicus, WorldPop, parks.geojson, ways.gpkg, dem_30m, MTD_MSIL2A, etc.). Everything MUST generalize to ANY unseen spatial/scientific dataset!
2. Prefer **executable reusable tools** over long prose: empirical ablations show prose alone is often ignored or defeated by shell truncation (`grep | head`), whereas a clean, deterministic Python inspection/audit tool eliminates whole classes of silent mistakes!
3. Every tool `.py` file must:
   - Have a clean CLI (`if __name__ == "__main__":`) that works when invoked as `python3 /work/tools/<name>.py /work/data` (or `--help`) and exits with code 0 even if some file types are absent.
   - Use ONLY stdlib + preinstalled packages (`numpy`, `pandas`, `geopandas`, `shapely`, `pyproj`, `pyogrio`, `rasterio`, `networkx`). Do NOT import `scipy`.
   - Stay <= {MAX_TOOL_CHARS} chars; max {MAX_TOOLS} tools total.
4. `prompt_rules` must stay <= {MAX_PROMPT_CHARS} chars (concise, bulleted, domain-general).
5. Preserve what already works (anti-regression): do NOT break passing capabilities!

Respond with a SINGLE valid JSON object (no markdown fences, no commentary outside JSON):
{{
  "rationale": "2-3 sentences diagnosing the root general failure mode and why this mutation fixes it without overfitting.",
  "prompt_rules": "Full updated concise bulleted prompt rules (<= {MAX_PROMPT_CHARS} chars).",
  "tools_patch": {{
    "only_new_or_modified_tool.py": "Full Python source code of ONLY the tool(s) you are adding or modifying (unchanged existing tools are inherited automatically; set value to null to remove a tool)."
  }}
}}
"""

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages = [{"role": "user", "content": prompt}]

    with httpx.Client(timeout=180.0) as client:
        for attempt in range(5):
            resp = client.post(
                API_BASE_URL,
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "enable_thinking": True,
                    "thinking_budget": 4096,
                    "max_tokens": 12288,
                    "temperature": 0.3,
                },
            ).json()
            raw = (resp["choices"][0]["message"].get("content") or "").strip()
            # Strip accidental markdown json fence
            m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.S)
            if m:
                raw = m.group(1)
            try:
                obj = json.loads(raw)
                merged_tools = dict(best.tools)
                patch = obj.get("tools_patch")
                if patch is None:
                    patch = obj.get("tools") or {}
                for k, v in patch.items():
                    if v is None:
                        merged_tools.pop(str(k), None)
                    else:
                        merged_tools[str(k)] = str(v)
                cand = HarnessGenome(
                    gen_id=next_gen_id,
                    parent_id=best.gen_id,
                    prompt_rules=str(obj.get("prompt_rules") or "").strip(),
                    tools=merged_tools,
                    rationale=str(obj.get("rationale") or "").strip(),
                )
            except Exception as e:
                print(f"  [Meta-Agent attempt {attempt+1} JSON err]: {e} (len={len(raw)}, finish={resp['choices'][0].get('finish_reason')})", flush=True)
                messages.append({"role": "assistant", "content": raw[:2000]})
                messages.append({"role": "user", "content": f"Invalid or truncated JSON ({e}). Keep your patch concise (ONLY put modified tools in tools_patch) and return ONLY a valid JSON object."})
                continue

            issues = lint_genome(cand)
            if not issues:
                issues = smoke_test_tools(cand.tools)
            if not issues:
                return cand

            print(f"  [Meta-Agent attempt {attempt+1} failed gates]: {issues}", flush=True)
            messages.append({"role": "assistant", "content": raw[:4000]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your proposed mutation failed automated gates:\n{json.dumps(issues, ensure_ascii=False)}\n"
                        "Fix ALL issues strictly and return ONLY the corrected JSON object."
                    ),
                }
            )
    raise RuntimeError(f"Meta-Agent failed to produce a gate-passing mutation for {next_gen_id}")


def compute_genome_diff(parent: HarnessGenome, child: HarnessGenome) -> str:
    diffs = []
    p_lines = parent.prompt_rules.splitlines(keepends=True)
    c_lines = child.prompt_rules.splitlines(keepends=True)
    pd = "".join(difflib.unified_diff(p_lines, c_lines, fromfile=f"{parent.gen_id}/prompt_rules.txt", tofile=f"{child.gen_id}/prompt_rules.txt"))
    if pd:
        diffs.append(pd)
    all_tools = sorted(set(parent.tools) | set(child.tools))
    for tn in all_tools:
        old = (parent.tools.get(tn) or "").splitlines(keepends=True)
        new = (child.tools.get(tn) or "").splitlines(keepends=True)
        td = "".join(difflib.unified_diff(old, new, fromfile=f"{parent.gen_id}/tools/{tn}", tofile=f"{child.gen_id}/tools/{tn}"))
        if td:
            diffs.append(td)
    return "\n".join(diffs)


def check_acceptance(best_sum: dict[str, Any], cand_sum: dict[str, Any]) -> tuple[bool, str]:
    """Gate 3: Anti-regression + improvement + cost-bound acceptance gate."""
    b_pass = best_sum["total_passed"]
    c_pass = cand_sum["total_passed"]
    b_rate = best_sum["pass_rate"]
    c_rate = cand_sum["pass_rate"]
    b_cost = max(best_sum["avg_cost_rmb"], 1e-4)
    c_cost = cand_sum["avg_cost_rmb"]
    b_turns = max(best_sum["avg_turns"], 1.0)
    c_turns = cand_sum["avg_turns"]

    # Check per-case regression: reject if any train case drops by >= 2 passes (or >= 50pp)
    regressions = []
    for cname, b_cs in best_sum["per_case"].items():
        c_cs = cand_sum["per_case"][cname]
        if c_cs["passed"] < b_cs["passed"] - 1:
            regressions.append(f"{cname}: {b_cs['passed']}->{c_cs['passed']}")
        elif b_cs["passed"] >= 2 and c_cs["passed"] == 0:
            regressions.append(f"{cname}: {b_cs['passed']}->0 (collapse)")
    if regressions:
        return False, f"REJECTED (regression on {', '.join(regressions)})"

    if c_cost > 2.2 * b_cost and c_pass <= b_pass:
        return False, f"REJECTED (cost bloat ¥{b_cost:.4f}->¥{c_cost:.4f} without gain)"

    if c_pass > b_pass:
        return True, f"ACCEPTED (train passes {b_pass}->{c_pass}, {b_rate:.1%}->{c_rate:.1%})"

    # Tie-breaker: same pass count, strictly >=15% faster in turns AND lower/equal cost
    if c_pass == b_pass and c_turns <= 0.85 * b_turns and c_cost <= b_cost:
        return True, f"ACCEPTED (efficiency win: turns {b_turns:.1f}->{c_turns:.1f}, cost ¥{b_cost:.4f}->¥{c_cost:.4f})"

    return False, f"REJECTED (no gain: train passes {b_pass}->{c_pass}, turns {b_turns:.1f}->{c_turns:.1f})"


def run_evolution(
    exp_name: str,
    *,
    rounds: int = 3,
    train_attempts: int = 2,
    heldout_attempts: int = 2,
    workers: int = 2,
    model: str = "qwen4-35b-a3b",
) -> None:
    exp_dir = EVOLVE_ROOT / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    lineage_path = exp_dir / "lineage.json"

    # Gen 0: bare Freehand baseline
    gen0 = HarnessGenome(gen_id="gen_00", parent_id=None)
    gen0_dir = exp_dir / "gen_00"
    gen0.save(gen0_dir)
    print("\n==================== EVALUATING gen_00 (TRAIN) ====================", flush=True)
    best = gen0
    best_train_dir = gen0_dir / "train"
    best_train_sum = evaluate_genome_on_cases(
        gen0, TRAIN_CASES, best_train_dir, attempts_per_case=train_attempts, workers=workers, model=model
    )

    lineage: list[dict[str, Any]] = [
        {
            "gen_id": "gen_00",
            "parent_id": None,
            "accepted": True,
            "decision_reason": "INITIAL_BASELINE",
            "rationale": gen0.rationale,
            "tools": [],
            "prompt_chars": 0,
            "diff": "",
            "train_summary": best_train_sum,
            "heldout_summary": None,
        }
    ]
    history_notes = [
        f"gen_00 (baseline): train={best_train_sum['total_passed']}/{best_train_sum['total_attempts']} "
        f"per_case={ {k: v['passed'] for k, v in best_train_sum['per_case'].items()} }"
    ]
    accepted_genomes: list[tuple[HarnessGenome, Path]] = [(gen0, gen0_dir)]

    for r in range(1, rounds + 1):
        gid = f"gen_{r:02d}"
        gdir = exp_dir / gid
        print(f"\n==================== ROUND {r}/{rounds}: PROPOSING {gid} ====================", flush=True)
        # Resumable: if genome.json already saved, reload it
        if (gdir / "genome.json").exists():
            gj = json.loads((gdir / "genome.json").read_text(encoding="utf-8"))
            tools = {}
            if (gdir / "tools").exists():
                for tf in sorted((gdir / "tools").glob("*.py")):
                    tools[tf.name] = tf.read_text(encoding="utf-8")
            cand = HarnessGenome(
                gen_id=gid,
                parent_id=gj["parent_id"],
                prompt_rules=gj["prompt_rules"],
                tools=tools,
                rationale=gj["rationale"],
            )
            print(f"  Resumed saved genome {gid}: tools={list(tools.keys())}", flush=True)
        else:
            cand = propose_mutation(best, best_train_dir, best_train_sum, history_notes, gid, model=model)
            cand.save(gdir)
            print(f"  Proposed {gid}: tools={list(cand.tools.keys())}, prompt={len(cand.prompt_rules)} chars", flush=True)
            print(f"  Rationale: {cand.rationale}", flush=True)

        diff_txt = compute_genome_diff(best, cand)
        (gdir / "diff_from_parent.patch").write_text(diff_txt, encoding="utf-8")

        print(f"==================== EVALUATING {gid} (TRAIN) ====================", flush=True)
        cand_train_dir = gdir / "train"
        cand_train_sum = evaluate_genome_on_cases(
            cand, TRAIN_CASES, cand_train_dir, attempts_per_case=train_attempts, workers=workers, model=model
        )
        accepted, reason = check_acceptance(best_train_sum, cand_train_sum)
        print(f"  >>> GATE VERDICT for {gid}: {reason}", flush=True)

        entry = {
            "gen_id": gid,
            "parent_id": cand.parent_id,
            "accepted": accepted,
            "decision_reason": reason,
            "rationale": cand.rationale,
            "tools": sorted(cand.tools.keys()),
            "prompt_chars": len(cand.prompt_rules),
            "diff": diff_txt,
            "train_summary": cand_train_sum,
            "heldout_summary": None,
        }
        lineage.append(entry)
        history_notes.append(
            f"{gid} ({'ACCEPTED' if accepted else 'REJECTED'}): {cand.rationale[:120]} | "
            f"train={cand_train_sum['total_passed']}/{cand_train_sum['total_attempts']} "
            f"per_case={ {k: v['passed'] for k, v in cand_train_sum['per_case'].items()} } | {reason}"
        )
        if accepted:
            best = cand
            best_train_dir = cand_train_dir
            best_train_sum = cand_train_sum
            accepted_genomes.append((cand, gdir))

        lineage_path.write_text(json.dumps(lineage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Post-hoc strictly blind held-out evaluation on Gen 0 + all accepted generations!
    print("\n==================== POST-HOC BLIND HELD-OUT EVALUATION ====================", flush=True)
    entry_by_id = {e["gen_id"]: e for e in lineage}
    for genome, gdir in accepted_genomes:
        print(f"--- Evaluating {genome.gen_id} on HELD-OUT {HELDOUT_CASES} ---", flush=True)
        ho_sum = evaluate_genome_on_cases(
            genome, HELDOUT_CASES, gdir / "heldout", attempts_per_case=heldout_attempts, workers=workers, model=model
        )
        entry_by_id[genome.gen_id]["heldout_summary"] = ho_sum
        lineage_path.write_text(json.dumps(lineage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n==================== EVOLUTION COMPLETE ====================", flush=True)
    for e in lineage:
        ts = e["train_summary"]
        hs = e["heldout_summary"]
        hstr = f"{hs['total_passed']}/{hs['total_attempts']} ({hs['pass_rate']:.0%})" if hs else "—"
        print(
            f"{e['gen_id']} | {'ACC' if e['accepted'] else 'REJ'} | tools={e['tools']} | "
            f"train={ts['total_passed']}/{ts['total_attempts']} ({ts['pass_rate']:.0%}) | "
            f"heldout={hstr} | avg_turns={ts['avg_turns']} | {e['decision_reason']}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="run_v1")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--train-attempts", type=int, default=2)
    ap.add_argument("--heldout-attempts", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    args = ap.parse_args()
    run_evolution(
        args.exp,
        rounds=args.rounds,
        train_attempts=args.train_attempts,
        heldout_attempts=args.heldout_attempts,
        workers=args.workers,
        model=args.model,
    )
