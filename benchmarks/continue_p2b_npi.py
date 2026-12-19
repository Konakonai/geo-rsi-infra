#!/usr/bin/env python3
"""Resume a C-B1 NPI authoring decode that stopped with `requires_continuation`.

`benchmarks/author_p2b_npi.py` makes one Interactions v1 call per (family, author)
with `store=True`. `gemini-4-carbon` at `thinking_level=high` can stop after a
~32k-token thinking segment with `status == "requires_continuation"`, an opaque
`continuation_token`, and no model text yet. The author script then records
`no_code_block` because the decode has not finished.

This tool finishes that same decode. It is not a regeneration: it resends the
original request unchanged (same `model`, `service_tier="flex"`,
`system_instruction`, `input`, `tools=[]`, `generation_config`) plus the latest
opaque `continuation_token`, as the API requires ("pass the exact same input and
conversation history as the initial request"). In the default `--resume-mode
stored` it also sends `store=true` with `previous_interaction_id` = the segment
that issued the token (required for stored interactions); `stateless` sends
`store=false` instead.
It loops while the status is `requires_continuation`; if the total output budget
is exhausted (`incomplete` with a token) it raises `max_output_tokens` by one
step up to `--max-total-output-tokens`. The merged text of all segments is
treated as the author's first-and-only response and goes through the same
extraction and install rules as `author_p2b_npi.py`.

Usage:
  python -B benchmarks/continue_p2b_npi.py --job-dir runs/p2b_npi_authoring/<run>/<fam>/naive_<a|b> [--run]
Without `--run` it only prints what it would continue.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.author_p2b_npi import (  # noqa: E402
    DEFAULT_SCRIPTS_DIR,
    count_tool_calls,
    extract_first_python_block,
    sha256_bytes,
)

CONTINUE_STATUSES = ("requires_continuation", "incomplete")
RETRY_HTTP = (429, 500, 502, 503, 504)


def raw_segment_text(resp: dict[str, Any]) -> str:
    """Model text of one segment, verbatim (no separators added, no stripping).

    A continued decode can split anywhere, even mid-token (`sub_seg_list.` | `append(...)`),
    so segments must be concatenated byte-for-byte.
    """
    steps = resp.get("steps")
    if steps is None:
        steps = resp.get("outputs") or []
    parts: list[str] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        stype = st.get("type")
        if stype == "model_output":
            content = st.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                        parts.append(str(part["text"]))
                    elif isinstance(part, str):
                        parts.append(part)
        elif stype == "text" and st.get("text"):
            parts.append(str(st["text"]))
    return "".join(parts)


def merge_segments(segments: list[dict[str, Any]]) -> str:
    return "".join(raw_segment_text(s) for s in segments)


def _post(client: Any, url: str, api_key: str, payload: dict[str, Any], redact: Any, max_retries: int = 6) -> tuple[dict[str, Any], float]:
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    t0 = time.time()
    last = ""
    for attempt in range(max_retries + 1):
        try:
            r = client.post(url, headers=headers, json=payload)
        except Exception as exc:  # noqa: BLE001 - transport errors are retried
            last = redact(f"{type(exc).__name__}: {exc}", api_key)
        else:
            if r.status_code in RETRY_HTTP:
                last = redact(f"HTTP {r.status_code}: {r.text[:350]}", api_key)
            elif r.status_code >= 400:
                raise RuntimeError(redact(f"HTTP {r.status_code}: {r.text[:600]}", api_key))
            else:
                data = r.json()
                if str(data.get("status") or "") == "failed":
                    last = redact(f"status=failed: {str(data.get('error') or '')[:400]}", api_key)
                else:
                    return data, time.time() - t0
        if attempt < max_retries:
            time.sleep(min(60.0, 2.0 * (2 ** attempt)) * random.uniform(0.75, 1.25))
    raise RuntimeError(f"continuation transport failed after {max_retries} retries: {last}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job-dir", required=True, help="Job dir written by author_p2b_npi.py (has transcript.jsonl)")
    ap.add_argument("--run", action="store_true", help="Make the continuation calls (spends AI Studio Flex credit)")
    ap.add_argument("--max-total-output-tokens", type=int, default=262144)
    ap.add_argument("--budget-step", type=int, default=65536, help="Raise max_output_tokens by this on `incomplete`")
    ap.add_argument("--max-segments", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=3.0, help="Stop before the next segment once this job's continuation spend reaches this")
    ap.add_argument("--scripts-dir", default=str(DEFAULT_SCRIPTS_DIR))
    ap.add_argument("--resume-mode", choices=["stored", "stateless"], default="stored",
                    help="stored: store=true + previous_interaction_id of the issuing segment; stateless: store=false")
    ap.add_argument("--remerge", default=None,
                    help="Rebuild the script from an existing continuation_* dir's saved segments (no API calls). "
                         "Replaces the canonical script only if it still equals that dir's recorded script_sha256.")
    args = ap.parse_args(argv)

    jdir = Path(args.job_dir).resolve()
    fam = jdir.parent.name
    au = jdir.name.removeprefix("naive_")
    t0 = json.loads((jdir / "transcript.jsonl").read_text(encoding="utf-8"))
    first = t0["response"]
    req0 = t0["request"]

    if args.remerge:
        src = Path(args.remerge).resolve()
        old = json.loads((src / "record.json").read_text(encoding="utf-8"))
        segs = [first] + [json.loads(p.read_text(encoding="utf-8")) for p in sorted(src.glob("segment_*.json"))]
        last_req = segs[-1]["request"] if len(segs) > 1 else {}
        gen_cfg = dict(last_req.get("generation_config") or {})
        segments = [segs[0]] + [s["response"] for s in segs[1:]]
        from run_rq2_gemini_ceiling import estimate_flex_cost_usd, parse_interaction_usage  # noqa: E402

        spent = 0.0
        for s in segments[1:]:
            u = parse_interaction_usage(s.get("usage"))
            spent += estimate_flex_cost_usd(u["uncached_input_tokens"], u["cached_tokens"], u["completion_tokens"])
        cdir = jdir / ("remerge_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        cdir.mkdir(parents=False, exist_ok=False)
        (cdir / "SOURCE.txt").write_text(f"remerged from {src.name}; previous script_sha256={old.get('script_sha256')}\n", encoding="utf-8")
        print(f"[remerge] {fam}/naive_{au} from {src.name} ({len(segments)} segments)")
        return finalize(jdir, cdir, first, req0, segments, gen_cfg, spent, old.get("continuation_error"),
                        Path(args.scripts_dir), replace_sha=old.get("script_sha256"))
    status0 = str(first.get("status") or "")
    if status0 not in CONTINUE_STATUSES or not first.get("continuation_token"):
        print(f"[skip] {fam}/naive_{au}: status={status0!r}, continuation_token={'yes' if first.get('continuation_token') else 'no'}")
        return 0
    print(f"[plan] {fam}/naive_{au}: model={req0['model']} first_id={first.get('id')} status={status0}")
    if not args.run:
        return 0

    from run_rq2_gemini_ceiling import (  # noqa: E402
        INTERACTIONS_URL,
        estimate_flex_cost_usd,
        extract_interaction_steps,
        load_aistudio_api_key,
        parse_interaction_usage,
        redact_secret,
    )
    import httpx

    cdir = jdir / ("continuation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    cdir.mkdir(parents=False, exist_ok=False)
    api_key = load_aistudio_api_key()
    client = httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0))

    segments: list[dict[str, Any]] = [first]
    gen_cfg = dict(req0.get("generation_config") or {"thinking_level": req0["thinking_level"], "max_output_tokens": req0["max_output_tokens"]})
    spent = 0.0
    error = None
    try:
        seg = first
        while str(seg.get("status") or "") in CONTINUE_STATUSES and seg.get("continuation_token"):
            if len(segments) > args.max_segments:
                error = f"max_segments {args.max_segments} reached"
                break
            if spent >= args.max_usd:
                error = f"max_usd {args.max_usd} reached"
                break
            if str(seg.get("status")) == "incomplete":
                new_cap = int(gen_cfg["max_output_tokens"]) + args.budget_step
                if new_cap > args.max_total_output_tokens:
                    error = f"incomplete at max_output_tokens={gen_cfg['max_output_tokens']} (cap {args.max_total_output_tokens})"
                    break
                gen_cfg["max_output_tokens"] = new_cap
            # The API rejects stored-mode resumption here ("pass the exact same input and
            # conversation history as the initial request"), so resend the original request
            # byte-for-byte (same system_instruction, input, tools, no previous_interaction_id)
            # plus the latest continuation token.
            payload = {
                "model": req0["model"],
                "service_tier": "flex",
                "system_instruction": req0["system_instruction"],
                "input": req0["input"],
                "tools": req0["tools"],
                "generation_config": dict(gen_cfg),
                "continuation_token": seg["continuation_token"],
            }
            if args.resume_mode == "stored":
                # store=true resumption also requires the id of the segment that issued the token.
                payload["store"] = True
                payload["previous_interaction_id"] = seg.get("id")
            else:
                payload["store"] = False
            t_req = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                seg, elapsed = _post(client, INTERACTIONS_URL, api_key, payload, redact_secret)
            except Exception as exc:  # noqa: BLE001
                error = redact_secret(f"{type(exc).__name__}: {exc}", api_key)[:800]
                break
            n = len(segments)
            logged_payload = {k: v for k, v in payload.items() if k not in ("continuation_token", "system_instruction", "input")}
            logged_payload["system_instruction_sha256"] = sha256_bytes(str(payload["system_instruction"]).encode("utf-8"))
            logged_payload["input_sha256"] = sha256_bytes(str(payload["input"]).encode("utf-8"))
            logged_payload["continuation_token_sha256"] = sha256_bytes(str(payload["continuation_token"]).encode("utf-8"))
            (cdir / f"segment_{n:02d}.json").write_text(
                json.dumps({"requested_at_utc": t_req, "request": logged_payload, "response": seg, "elapsed_s": round(elapsed, 2)}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            u = parse_interaction_usage(seg.get("usage"))
            c = estimate_flex_cost_usd(u["uncached_input_tokens"], u["cached_tokens"], u["completion_tokens"])
            spent += c
            segments.append(seg)
            print(f"  segment {n}: status={seg.get('status')} usage={seg.get('usage', {}).get('total_thought_tokens')}t/{seg.get('usage', {}).get('total_output_tokens')}o cost~${c:.4f} elapsed={elapsed:.0f}s")
    finally:
        client.close()

    return finalize(jdir, cdir, first, req0, segments, gen_cfg, spent, error, Path(args.scripts_dir), replace_sha=None)


def finalize(
    jdir: Path,
    cdir: Path,
    first: dict[str, Any],
    req0: dict[str, Any],
    segments: list[dict[str, Any]],
    gen_cfg: dict[str, Any],
    spent: float,
    error: str | None,
    scripts_dir: Path,
    replace_sha: str | None,
) -> int:
    from run_rq2_gemini_ceiling import extract_interaction_steps  # noqa: E402

    fam = jdir.parent.name
    au = jdir.name.removeprefix("naive_")
    n_tool, n_thought = 0, 0
    for s in segments:
        fcalls, _text, nt = extract_interaction_steps(s)
        n_tool += max(len(fcalls), count_tool_calls(s))
        n_thought += nt
    merged = merge_segments(segments)
    (cdir / "response_text_merged.md").write_text(merged, encoding="utf-8")
    code, n_blocks = extract_first_python_block(merged)
    final_status = str(segments[-1].get("status") or "")
    if n_tool > 0:
        status = "tool_call_violation"
    elif not code:
        status = "no_code_block"
    else:
        status = "ok"
    rec: dict[str, Any] = {
        "family": fam,
        "author": au,
        "model": req0["model"],
        "first_interaction_id": first.get("id"),
        "segment_ids": [s.get("id") for s in segments],
        "segment_statuses": [s.get("status") for s in segments],
        "final_decode_status": final_status,
        "final_max_output_tokens": gen_cfg.get("max_output_tokens"),
        "continuation_error": error,
        "status": status,
        "tool_calls": n_tool,
        "thought_steps": n_thought,
        "n_python_blocks": n_blocks,
        "continuation_est_cost_usd_neon_flex_rates": round(spent, 6),
        "segment_usage": [s.get("usage") for s in segments],
    }
    if code:
        (cdir / "script.py").write_text(code, encoding="utf-8")
        rec["script_sha256"] = sha256_bytes(code.encode("utf-8"))
    if code and n_tool == 0 and final_status == "completed":
        canon = scripts_dir / fam / f"naive_{au}.py"
        if canon.exists() and replace_sha and sha256_bytes(canon.read_bytes()) == replace_sha:
            rec["replaced_corrupt_sha256"] = replace_sha
            canon.write_text(code, encoding="utf-8")
            rec["installed"] = True
            rec["installed_path"] = str(canon.relative_to(REPO_ROOT)) if canon.is_relative_to(REPO_ROOT) else str(canon)
        elif canon.exists():
            rec["installed"] = False
            rec["install_note"] = f"{canon} already exists; left untouched"
        else:
            canon.parent.mkdir(parents=True, exist_ok=True)
            canon.write_text(code, encoding="utf-8")
            rec["installed"] = True
            rec["installed_path"] = str(canon.relative_to(REPO_ROOT)) if canon.is_relative_to(REPO_ROOT) else str(canon)
    (cdir / "record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{status}] {fam}/naive_{au}: segments={len(segments)} final={final_status} tool_calls={n_tool} blocks={n_blocks} "
        f"cont_cost~${spent:.4f} installed={rec.get('installed')} sha={str(rec.get('script_sha256', ''))[:12]} err={error}"
    )
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
