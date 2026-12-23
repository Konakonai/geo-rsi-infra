#!/usr/bin/env python3
"""Blinded zero-tool one-shot authoring of P2b NPI naive scripts (PREREG_V2B §2, `C-B1`).

What it does, per (family, author):
  1. Reads the locked `NPI_NAIVE_AUTHOR_PROMPT` verbatim from `docs/PREREG_V2B.md` §2.2 and
     refuses to run unless it is exactly 1,272 UTF-8 bytes with the locked SHA-256.
  2. Builds the allowed payload ONLY from case `#1` of the family's 3-case set:
     the verbatim `input/prompt.md` + the sorted relative listing of `input/data/`
     (equivalent of `cd input && find data -maxdepth 3 | LC_ALL=C sort`; paths only).
  3. Sends ONE fresh request (no previous interaction, `tools=[]`) to the pinned author model:
       author a -> gemini-4-neon,   thinking_level=high  (`gemini-4-neon-high`)
       author b -> gemini-4-carbon, thinking_level=high  (`gemini-4-carbon-high`)
  4. Saves the raw request (without the API key) and raw response as a transcript,
     counts tool/function calls (must be 0), extracts the first fenced ```python block,
     and installs it to `benchmarks/p2b_npi_scripts/<family>/naive_<a|b>.py`
     ONLY if the response made 0 tool calls and that file does not exist yet
     (existing files are never overwritten).

Nothing is retried on content: there is exactly one call per (family, author).
Transport-level retries (HTTP 429/5xx) are handled inside `call_interactions_v1`.

Usage (from the repo root):
  python3 -B benchmarks/author_p2b_npi.py --dry-run           # build payloads only, no API calls
  python3 -B benchmarks/author_p2b_npi.py --run               # author the missing scripts only
  python3 -B benchmarks/author_p2b_npi.py --run --all         # author all 16 (still never overwrites)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

LOCKED_PROMPT_SHA256 = "37abd3f41b26293004ed619fc2457bd6b3b9526520efca4d3b2be736f531d9c5"
LOCKED_PROMPT_BYTES = 1272
AUTHOR_MODE = "blinded_dual_model_one_shot"

FAMILIES: tuple[str, ...] = ("R", "N", "S", "N4", "P", "V", "F", "H")
CALIBRATION_FAMILIES = {"R": "RQ2_R", "N": "RQ2_N", "S": "RQ2_S"}

DEFAULT_AUTHORS: dict[str, dict[str, str]] = {
    "a": {"model": "gemini-4-neon", "thinking_level": "high", "label": "gemini-4-neon-high"},
    "b": {"model": "gemini-4-carbon", "thinking_level": "high", "label": "gemini-4-carbon-high"},
}

# Case `#1` of each family's 3-case set (first case in sorted order of that family).
DEFAULT_CALIBRATION_DIR = REPO_ROOT / "benchmarks" / "rq2_rns_pilot"
DEFAULT_DEV_NPI_DIR = REPO_ROOT / "benchmarks" / "rq2_p2b_dev_npi"
DEFAULT_SCRIPTS_DIR = REPO_ROOT / "benchmarks" / "p2b_npi_scripts"
DEFAULT_OUT_ROOT = REPO_ROOT / "runs" / "p2b_npi_authoring"

CODE_BLOCK_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", re.DOTALL)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_locked_prompt(prereg_doc: Path) -> str:
    """Extract the §2.2 fenced ```text block verbatim and verify byte length + SHA-256."""
    lines = prereg_doc.read_text(encoding="utf-8").split("\n")
    try:
        sec = next(i for i, ln in enumerate(lines) if ln.startswith("### 2.2"))
        start = next(i for i in range(sec, len(lines)) if lines[i].strip() == "```text")
        end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "```")
    except StopIteration as exc:
        raise SystemExit(f"REFUSED: could not locate the §2.2 ```text block in {prereg_doc}") from exc
    prompt = "\n".join(lines[start + 1 : end])
    raw = prompt.encode("utf-8")
    got = sha256_bytes(raw)
    if len(raw) != LOCKED_PROMPT_BYTES or got != LOCKED_PROMPT_SHA256:
        raise SystemExit(
            f"REFUSED: NPI prompt in {prereg_doc.name} is {len(raw)} bytes / sha256 {got}; "
            f"expected {LOCKED_PROMPT_BYTES} bytes / {LOCKED_PROMPT_SHA256}."
        )
    return prompt


def first_case_for_family(family: str, calibration_dir: Path, dev_npi_dir: Path) -> Path:
    """Return case `#1` (first in sorted order) of the family's case set."""
    if family in CALIBRATION_FAMILIES:
        base = calibration_dir
        man = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        names = sorted(str(m["case"]) for m in man.get("instances", []) if m.get("family") == CALIBRATION_FAMILIES[family])
    else:
        base = dev_npi_dir
        man = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        names = sorted(str(m["case"]) for m in man.get("instances", []) if m.get("p2b_family") == family)
    names = [n for n in names if (base / n / "input" / "prompt.md").is_file() and (base / n / "input" / "data").is_dir()]
    if not names:
        raise SystemExit(f"REFUSED: no usable case for family {family} under {base}")
    return base / names[0]


def data_listing(case_dir: Path) -> str:
    """Equivalent of `cd <case>/input && find data -maxdepth 3 | LC_ALL=C sort` (paths only)."""
    inp = case_dir / "input"
    data = inp / "data"
    rels = ["data"]
    for p in data.rglob("*"):
        rel = p.relative_to(inp)
        if len(rel.parts) <= 4:  # data + up to 3 levels below it
            rels.append(rel.as_posix())
    return "\n".join(sorted(set(rels), key=lambda s: s.encode("utf-8")))


def build_task_material(case_dir: Path) -> tuple[str, dict[str, str]]:
    prompt_md = (case_dir / "input" / "prompt.md").read_text(encoding="utf-8")
    listing = data_listing(case_dir)
    material = (
        "Task specification (`prompt.md`):\n\n"
        f"{prompt_md.rstrip()}\n\n"
        "Relative file listing inside `./data/` (output of `find data -maxdepth 3 | sort`):\n\n"
        f"{listing}\n"
    )
    shas = {
        "prompt_md_sha256": sha256_bytes(prompt_md.encode("utf-8")),
        "listing_sha256": sha256_bytes(listing.encode("utf-8")),
        "task_material_sha256": sha256_bytes(material.encode("utf-8")),
    }
    return material, shas


def extract_first_python_block(text: str) -> tuple[str | None, int]:
    blocks = CODE_BLOCK_RE.findall(text or "")
    if not blocks:
        return None, 0
    code = blocks[0]
    if not code.endswith("\n"):
        code += "\n"
    return code, len(blocks)


def count_tool_calls(resp: dict[str, Any]) -> int:
    steps = resp.get("steps")
    if steps is None:
        steps = resp.get("outputs") or []
    n = 0
    for st in steps:
        if isinstance(st, dict) and str(st.get("type") or "") in ("function_call", "tool_call", "code_execution", "tool_use"):
            n += 1
    return n


def plan_jobs(families: list[str], authors: list[str], scripts_dir: Path, include_existing: bool) -> list[tuple[str, str, bool]]:
    jobs = []
    for fam in families:
        for au in authors:
            exists = (scripts_dir / fam / f"naive_{au}.py").is_file()
            if exists and not include_existing:
                continue
            jobs.append((fam, au, exists))
    return jobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Build and save payloads only; no API calls")
    mode.add_argument("--run", action="store_true", help="Call the author models (spends AI Studio Flex credit)")
    ap.add_argument("--all", action="store_true", help="Author all 16 scripts, not only the missing ones")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--authors", default="a,b")
    ap.add_argument("--model-a", default=DEFAULT_AUTHORS["a"]["model"])
    ap.add_argument("--model-b", default=DEFAULT_AUTHORS["b"]["model"])
    ap.add_argument("--thinking-level", default="high")
    ap.add_argument("--max-output-tokens", type=int, default=32768)
    ap.add_argument("--max-usd", type=float, default=3.0, help="Stop before the next call once estimated spend reaches this")
    ap.add_argument("--prereg-doc", default=str(REPO_ROOT / "docs" / "PREREG_V2B.md"))
    ap.add_argument("--calibration-dir", default=str(DEFAULT_CALIBRATION_DIR))
    ap.add_argument("--dev-npi-dir", default=str(DEFAULT_DEV_NPI_DIR))
    ap.add_argument("--scripts-dir", default=str(DEFAULT_SCRIPTS_DIR))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    args = ap.parse_args(argv)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    authors = [a.strip() for a in args.authors.split(",") if a.strip()]
    bad = [f for f in families if f not in FAMILIES] + [a for a in authors if a not in ("a", "b")]
    if bad:
        raise SystemExit(f"Unknown family/author: {bad}")
    models = {"a": args.model_a, "b": args.model_b}

    prompt = load_locked_prompt(Path(args.prereg_doc))
    scripts_dir = Path(args.scripts_dir)
    jobs = plan_jobs(families, authors, scripts_dir, include_existing=args.all)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("_dry" if args.dry_run else "")
    out_dir = Path(args.out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    print(f"NPI prompt verified: {LOCKED_PROMPT_BYTES} bytes, sha256 {LOCKED_PROMPT_SHA256}")
    print(f"Jobs ({len(jobs)}): " + ", ".join(f"{f}/naive_{a}{' (exists)' if e else ''}" for f, a, e in jobs))
    print(f"Output: {out_dir}")

    client = api_key = None
    if args.run and jobs:
        import httpx  # noqa: E402

        sys.path.insert(0, str(REPO_ROOT))
        from run_rq2_gemini_ceiling import (  # noqa: E402
            call_interactions_v1,
            estimate_flex_cost_usd,
            extract_interaction_steps,
            load_aistudio_api_key,
            parse_interaction_usage,
            redact_secret,
        )

        api_key = load_aistudio_api_key()
        client = httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0))

    summary: list[dict[str, Any]] = []
    spent = 0.0
    try:
        for fam, au, existed in jobs:
            case_dir = first_case_for_family(fam, Path(args.calibration_dir), Path(args.dev_npi_dir))
            material, shas = build_task_material(case_dir)
            jdir = out_dir / fam / f"naive_{au}"
            jdir.mkdir(parents=True, exist_ok=True)
            (jdir / "task_material.txt").write_text(material, encoding="utf-8")
            rec: dict[str, Any] = {
                "family": fam,
                "author": au,
                "author_label": f"{models[au]}-{args.thinking_level}",
                "model": models[au],
                "thinking_level": args.thinking_level,
                "service_tier": "flex",
                "author_mode": AUTHOR_MODE,
                "prompt_sha256": LOCKED_PROMPT_SHA256,
                "payload_layout": "system_instruction=NPI_NAIVE_AUTHOR_PROMPT (verbatim); input=task material (prompt.md + data listing)",
                "case": case_dir.name,
                "case_dir": str(case_dir.relative_to(REPO_ROOT)) if case_dir.is_relative_to(REPO_ROOT) else str(case_dir),
                **shas,
                "tools": [],
                "previous_interaction_id": None,
                "canonical_script_existed_before": existed,
            }
            if args.dry_run:
                rec["status"] = "dry_run"
                summary.append(rec)
                print(f"  [dry] {fam}/naive_{au}: case={case_dir.name} material_sha={shas['task_material_sha256'][:12]}")
                continue

            if spent >= args.max_usd:
                rec["status"] = "skipped_budget"
                summary.append(rec)
                print(f"  [skip] {fam}/naive_{au}: estimated spend ${spent:.4f} >= cap ${args.max_usd:.2f}")
                continue

            t_req = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                resp, elapsed = call_interactions_v1(  # type: ignore[misc]
                    client,
                    api_key,
                    model=models[au],
                    service_tier="flex",
                    system_instruction=prompt,
                    turn_input=material,
                    tools=[],
                    thinking_level=args.thinking_level,
                    max_output_tokens=args.max_output_tokens,
                    previous_interaction_id=None,
                )
            except Exception as exc:  # noqa: BLE001
                msg = redact_secret(f"{type(exc).__name__}: {exc}", api_key)  # type: ignore[misc]
                rec.update({"status": "api_error", "error": msg[:800], "requested_at_utc": t_req})
                summary.append(rec)
                print(f"  [error] {fam}/naive_{au}: {msg[:300]}")
                if "404" in msg or "not found" in msg.lower() or "400" in msg:
                    print("  Stopping: request rejected (model id or payload). No further calls made.")
                    break
                continue

            fcalls, text, n_thought = extract_interaction_steps(resp)  # type: ignore[misc]
            usage = parse_interaction_usage(resp.get("usage"))  # type: ignore[misc]
            cost = estimate_flex_cost_usd(usage["uncached_input_tokens"], usage["cached_tokens"], usage["completion_tokens"])  # type: ignore[misc]
            spent += cost
            n_tool = max(len(fcalls), count_tool_calls(resp))
            code, n_blocks = extract_first_python_block(text)

            transcript = {
                "requested_at_utc": t_req,
                "request": {
                    "model": models[au],
                    "service_tier": "flex",
                    "thinking_level": args.thinking_level,
                    "max_output_tokens": args.max_output_tokens,
                    "system_instruction": prompt,
                    "input": material,
                    "tools": [],
                    "previous_interaction_id": None,
                },
                "response": resp,
                "elapsed_s": round(float(elapsed), 2),
            }
            (jdir / "transcript.jsonl").write_text(json.dumps(transcript, ensure_ascii=False) + "\n", encoding="utf-8")
            (jdir / "response_text.md").write_text(text or "", encoding="utf-8")
            if n_tool > 0:
                status = "tool_call_violation"
            elif not code:
                status = "no_code_block"
            else:
                status = "ok"
            rec.update(
                {
                    "status": status,
                    "requested_at_utc": t_req,
                    "interaction_id": resp.get("id"),
                    "tool_calls": n_tool,
                    "thought_steps": n_thought,
                    "n_python_blocks": n_blocks,
                    "usage": usage,
                    "est_cost_usd_neon_flex_rates": round(cost, 6),
                    "transcript_sha256": sha256_bytes((jdir / "transcript.jsonl").read_bytes()),
                }
            )
            if code:
                (jdir / "script.py").write_text(code, encoding="utf-8")
                rec["script_sha256"] = sha256_bytes(code.encode("utf-8"))
            if code and n_tool == 0:
                canon = scripts_dir / fam / f"naive_{au}.py"
                if canon.exists():
                    rec["installed"] = False
                    rec["install_note"] = f"{canon} already exists; left untouched"
                else:
                    canon.parent.mkdir(parents=True, exist_ok=True)
                    canon.write_text(code, encoding="utf-8")
                    rec["installed"] = True
                    rec["installed_path"] = str(canon.relative_to(REPO_ROOT)) if canon.is_relative_to(REPO_ROOT) else str(canon)
            summary.append(rec)
            print(
                f"  [{rec['status']}] {fam}/naive_{au}: tool_calls={n_tool} blocks={n_blocks} "
                f"cost~${cost:.4f} installed={rec.get('installed')} sha={str(rec.get('script_sha256', ''))[:12]}"
            )
    finally:
        if client is not None:
            client.close()
        (out_dir / "summary.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "mode": "dry_run" if args.dry_run else "run",
                    "prompt_sha256": LOCKED_PROMPT_SHA256,
                    "author_mode": AUTHOR_MODE,
                    "est_total_cost_usd": round(spent, 6),
                    "jobs": summary,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"Done. Estimated spend ${spent:.4f}. Summary: {out_dir / 'summary.json'}")
    bad_tools = [f"{r['family']}/naive_{r['author']}" for r in summary if int(r.get("tool_calls") or 0) > 0]
    if bad_tools:
        print(f"WARNING: tool calls detected (protocol violation): {bad_tools}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
