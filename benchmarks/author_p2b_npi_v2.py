#!/usr/bin/env python3
"""C-B1 NPI naive-script authoring, attempt 2 (`docs/PREREG_V2B.md` §2.5, Amendment A1).

Attempt 1 (`benchmarks/author_p2b_npi.py`, gemini-4-neon / gemini-4-carbon at
thinking_level=high) produced expert-length scripts and failed R/N/S calibration.
Amendment A1 restores the intent of the NPI rater spec in
`docs/gemini-review/10-1217-p1-and-p3-p2b-review.md` §Q4 (a hasty, minimal-effort
first solution from a rater outside the study, fixed template, T=0):

  naive_a: gemini-4-helium, AI Studio Interactions v1, service_tier=flex,
           thinking_level=minimal, temperature=0, max_output_tokens=32768, tools=[]
  naive_b: deepseek-ai/deepseek-v4.1-flash-maas, Vertex AI OpenAI-compatible
           chat completions (location=global), non-thinking (default), temperature=0,
           max_tokens=32768, no tools

Everything else is identical to attempt 1: the locked NPI prompt (§2.2, 1,272 bytes,
37abd3f4...) as the system message, the same task material (verbatim `prompt.md` of
case #1 + sorted `find data -maxdepth 3` listing) as the only user message, one request
per (family, author), first-and-only response, first fenced python block extracted.

Writes transcripts to runs/p2b_npi_authoring/v2_<UTC>/ and installs scripts to
benchmarks/p2b_npi_scripts_v2/<family>/naive_<a|b>.py (never overwrites). Attempt-1
scripts stay at benchmarks/p2b_npi_scripts/ as the void attempt-1 record.

  python -B benchmarks/author_p2b_npi_v2.py --dry-run
  python -B benchmarks/author_p2b_npi_v2.py --run
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.author_p2b_npi import (  # noqa: E402
    AUTHOR_MODE,
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_DEV_NPI_DIR,
    DEFAULT_OUT_ROOT,
    FAMILIES,
    LOCKED_PROMPT_BYTES,
    LOCKED_PROMPT_SHA256,
    build_task_material,
    count_tool_calls,
    extract_first_python_block,
    first_case_for_family,
    load_locked_prompt,
    plan_jobs,
    sha256_bytes,
)

ATTEMPT = "c-b1-attempt-2"
DEFAULT_SCRIPTS_DIR = REPO_ROOT / "benchmarks" / "p2b_npi_scripts_v2"
MAX_OUTPUT_TOKENS = 32768
VERTEX_PROJECT = "gen-lang-client-0280760265"
VERTEX_LOCATION = "global"
VERTEX_URL = (
    f"https://aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}"
    "/endpoints/openapi/chat/completions"
)
AUTHORS: dict[str, dict[str, Any]] = {
    "a": {
        "backend": "aistudio_interactions_v1",
        "model": "gemini-4-helium",
        "label": "gemini-4-helium-minimal-t0",
        "generation_config": {"thinking_level": "minimal", "temperature": 0, "max_output_tokens": MAX_OUTPUT_TOKENS},
    },
    "b": {
        "backend": "vertex_openai_chat",
        "model": "deepseek-ai/deepseek-v4.1-flash-maas",
        "label": "deepseek-v4.1-flash-nonthinking-t0",
        "generation_config": {"temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS},
    },
}
RETRY_HTTP = (429, 500, 502, 503, 504)


def _post_with_retries(client: Any, url: str, headers: dict[str, str], payload: dict[str, Any], redact: Any, secret: str,
                       max_retries: int = 6) -> tuple[dict[str, Any], float]:
    t0 = time.time()
    last = ""
    for attempt in range(max_retries + 1):
        try:
            r = client.post(url, headers=headers, json=payload)
        except Exception as exc:  # noqa: BLE001 - transport errors are retried
            last = redact(f"{type(exc).__name__}: {exc}", secret)
        else:
            if r.status_code in RETRY_HTTP:
                last = redact(f"HTTP {r.status_code}: {r.text[:350]}", secret)
            elif r.status_code >= 400:
                raise RuntimeError(redact(f"HTTP {r.status_code}: {r.text[:600]}", secret))
            else:
                data = r.json()
                if isinstance(data, dict) and str(data.get("status") or "") == "failed":
                    last = redact(f"status=failed: {str(data.get('error') or '')[:400]}", secret)
                else:
                    return data, time.time() - t0
        if attempt < max_retries:
            time.sleep(min(60.0, 2.0 * (2 ** attempt)) * random.uniform(0.75, 1.25))
    raise RuntimeError(f"transport failed after {max_retries} retries: {last}")


def _vertex_token() -> str:
    tok = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True, check=False).stdout.strip()
    if not tok:
        raise SystemExit("REFUSED: `gcloud auth print-access-token` returned nothing")
    return tok


def _parse_interactions(resp: dict[str, Any]) -> tuple[str, int, str, dict[str, Any]]:
    from run_rq2_gemini_ceiling import extract_interaction_steps

    fcalls, text, _ = extract_interaction_steps(resp)
    n_tool = max(len(fcalls), count_tool_calls(resp))
    return text, n_tool, str(resp.get("status") or ""), dict(resp.get("usage") or {})


def _parse_openai(resp: dict[str, Any]) -> tuple[str, int, str, dict[str, Any]]:
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    n_tool = len(msg.get("tool_calls") or [])
    usage = dict(resp.get("usage") or {})
    usage["reasoning_content_chars"] = len(msg.get("reasoning_content") or "")
    return str(msg.get("content") or ""), n_tool, str(ch.get("finish_reason") or ""), usage


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Build and save payloads only; no API calls")
    mode.add_argument("--run", action="store_true", help="Call the author models (spends credit)")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--authors", default="a,b")
    ap.add_argument("--prereg-doc", default=str(REPO_ROOT / "docs" / "PREREG_V2B.md"))
    ap.add_argument("--scripts-dir", default=str(DEFAULT_SCRIPTS_DIR))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    args = ap.parse_args(argv)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    authors = [a.strip() for a in args.authors.split(",") if a.strip()]
    bad = [f for f in families if f not in FAMILIES] + [a for a in authors if a not in AUTHORS]
    if bad:
        raise SystemExit(f"Unknown family/author: {bad}")

    prompt = load_locked_prompt(Path(args.prereg_doc))
    scripts_dir = Path(args.scripts_dir)
    jobs = plan_jobs(families, authors, scripts_dir, include_existing=False)
    run_id = "v2_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("_dry" if args.dry_run else "")
    out_dir = Path(args.out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"NPI prompt verified: {LOCKED_PROMPT_BYTES} bytes, sha256 {LOCKED_PROMPT_SHA256}")
    print(f"Jobs ({len(jobs)}): " + ", ".join(f"{f}/naive_{a}" for f, a, _ in jobs))
    print(f"Output: {out_dir}")

    client = None
    aistudio_key = vertex_tok = None
    redact = lambda s, _k: s  # noqa: E731
    if args.run:
        import httpx

        from run_rq2_gemini_ceiling import INTERACTIONS_URL, load_aistudio_api_key, redact_secret

        redact = redact_secret
        client = httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0))
        if any(AUTHORS[a]["backend"] == "aistudio_interactions_v1" for _, a, _ in jobs):
            aistudio_key = load_aistudio_api_key()

    summary: list[dict[str, Any]] = []
    try:
        for fam, au, _existed in jobs:
            cfg = AUTHORS[au]
            case_dir = first_case_for_family(fam, DEFAULT_CALIBRATION_DIR, DEFAULT_DEV_NPI_DIR)
            material, shas = build_task_material(case_dir)
            jdir = out_dir / fam / f"naive_{au}"
            jdir.mkdir(parents=True, exist_ok=True)
            (jdir / "task_material.txt").write_text(material, encoding="utf-8")
            if cfg["backend"] == "aistudio_interactions_v1":
                url = "INTERACTIONS_URL"
                payload: dict[str, Any] = {
                    "model": cfg["model"], "service_tier": "flex", "system_instruction": prompt, "input": material,
                    "tools": [], "generation_config": dict(cfg["generation_config"]), "store": True,
                }
            else:
                url = VERTEX_URL
                payload = {
                    "model": cfg["model"],
                    "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": material}],
                    **cfg["generation_config"],
                }
            rec: dict[str, Any] = {
                "attempt": ATTEMPT, "family": fam, "author": au, "author_label": cfg["label"], "model": cfg["model"],
                "backend": cfg["backend"], "generation_config": cfg["generation_config"], "author_mode": AUTHOR_MODE,
                "prompt_sha256": LOCKED_PROMPT_SHA256, "case": case_dir.name,
                "case_dir": str(case_dir.relative_to(REPO_ROOT)), **shas, "tools": [],
            }
            logged = {k: v for k, v in payload.items() if k not in ("system_instruction", "input", "messages")}
            (jdir / "request.json").write_text(json.dumps({"url": url if url != "INTERACTIONS_URL" else "aistudio:/v1/interactions",
                                                           "payload_without_texts": logged}, indent=2) + "\n", encoding="utf-8")
            if args.dry_run:
                rec["status"] = "dry_run"
                summary.append(rec)
                print(f"  [dry] {fam}/naive_{au}: {cfg['label']} case={case_dir.name} material_sha={shas['task_material_sha256'][:12]}")
                continue

            t_req = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                if cfg["backend"] == "aistudio_interactions_v1":
                    from run_rq2_gemini_ceiling import INTERACTIONS_URL

                    resp, elapsed = _post_with_retries(
                        client, INTERACTIONS_URL, {"x-goog-api-key": aistudio_key, "Content-Type": "application/json"},
                        payload, redact, aistudio_key)
                    text, n_tool, finish, usage = _parse_interactions(resp)
                    complete = finish == "completed"
                else:
                    vertex_tok = vertex_tok or _vertex_token()
                    resp, elapsed = _post_with_retries(
                        client, VERTEX_URL, {"Authorization": f"Bearer {vertex_tok}", "x-goog-user-project": VERTEX_PROJECT,
                                             "Content-Type": "application/json"}, payload, redact, vertex_tok)
                    text, n_tool, finish, usage = _parse_openai(resp)
                    complete = finish == "stop"
            except Exception as exc:  # noqa: BLE001
                rec.update({"status": "api_error", "error": str(exc)[:800], "requested_at_utc": t_req})
                summary.append(rec)
                print(f"  [error] {fam}/naive_{au}: {str(exc)[:300]}")
                continue

            (jdir / "transcript.json").write_text(json.dumps(
                {"requested_at_utc": t_req, "request": payload, "response": resp, "elapsed_s": round(float(elapsed), 2)},
                ensure_ascii=False) + "\n", encoding="utf-8")
            (jdir / "response_text.md").write_text(text or "", encoding="utf-8")
            code, n_blocks = extract_first_python_block(text)
            if n_tool > 0:
                status = "tool_call_violation"
            elif not code or not complete:
                status = "no_code_block" if complete else f"truncated_{finish or 'unknown'}"
            else:
                status = "ok"
            rec.update({
                "status": status, "requested_at_utc": t_req, "finish": finish, "response_id": resp.get("id"),
                "tool_calls": n_tool, "n_python_blocks": n_blocks, "usage": usage, "elapsed_s": round(float(elapsed), 2),
                "transcript_sha256": sha256_bytes((jdir / "transcript.json").read_bytes()),
            })
            if code and status == "ok":
                (jdir / "script.py").write_text(code, encoding="utf-8")
                rec["script_sha256"] = sha256_bytes(code.encode("utf-8"))
                canon = scripts_dir / fam / f"naive_{au}.py"
                if canon.exists():
                    rec["installed"] = False
                    rec["install_note"] = f"{canon} already exists; left untouched"
                else:
                    canon.parent.mkdir(parents=True, exist_ok=True)
                    canon.write_text(code, encoding="utf-8")
                    rec["installed"] = True
                    rec["installed_path"] = str(canon.relative_to(REPO_ROOT))
            summary.append(rec)
            print(f"  [{status}] {fam}/naive_{au}: tool_calls={n_tool} blocks={n_blocks} finish={finish} "
                  f"elapsed={elapsed:.0f}s installed={rec.get('installed')} sha={str(rec.get('script_sha256', ''))[:12]}")
    finally:
        if client is not None:
            client.close()
        (out_dir / "summary.json").write_text(json.dumps(
            {"run_id": run_id, "attempt": ATTEMPT, "mode": "dry_run" if args.dry_run else "run",
             "prompt_sha256": LOCKED_PROMPT_SHA256, "author_mode": AUTHOR_MODE, "authors": AUTHORS, "jobs": summary},
            indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done. Summary: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
