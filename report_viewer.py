"""Generate a self-contained interactive HTML Evolution Dashboard from an evolution run.

Shows:
- Train vs. Strictly Held-Out Blind Pass Rate chart across Gen 0 -> Gen N
- Every generation's rationale, acceptance/rejection verdict, and syntax-colored code/prompt diff
- Per-case scorecards & failure-label migrations (Train + Held-Out anti-regression audit)
- Side-by-side Gen 0 vs. Best Gen trajectory & answer comparison for any case
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def _esc(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


def _format_diff_html(diff_txt: str) -> str:
    if not diff_txt.strip():
        return '<div class="diff-empty">(No diff — initial bare Freehand baseline)</div>'
    out = []
    for line in diff_txt.splitlines():
        e = _esc(line)
        if line.startswith("+++") or line.startswith("---"):
            out.append(f'<div class="diff-hdr">{e}</div>')
        elif line.startswith("@@"):
            out.append(f'<div class="diff-hunk">{e}</div>')
        elif line.startswith("+"):
            out.append(f'<div class="diff-add">{e}</div>')
        elif line.startswith("-"):
            out.append(f'<div class="diff-del">{e}</div>')
        else:
            out.append(f'<div class="diff-ctx">{e}</div>')
    return '<div class="diff-box">' + "".join(out) + "</div>"


def _load_attempt_preview(case_dir: Path) -> dict[str, Any]:
    sc_path = case_dir / "score.json"
    if not sc_path.exists():
        return {}
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    attempts = []
    for row in sc.get("attempts", []):
        att = row["attempt"]
        adir = case_dir / att
        cmds = []
        lp = adir / "log.jsonl"
        if lp.exists():
            for raw in lp.read_text(encoding="utf-8").splitlines():
                rec = json.loads(raw)
                if rec.get("event") == "tool_exec":
                    cmds.append(
                        {
                            "step": rec.get("step"),
                            "rc": rec.get("exit_code"),
                            "sec": rec.get("exec_seconds"),
                            "cmd": (rec.get("command") or "")[:220],
                        }
                    )
        rep_p = adir / "final_reply.txt"
        rep = rep_p.read_text(encoding="utf-8")[:1000] if rep_p.exists() else ""
        attempts.append({**row, "commands": cmds, "final_reply": rep})
    return {"summary": sc.get("summary", {}), "attempts": attempts}


def _build_svg_chart(lineage: list[dict[str, Any]]) -> str:
    W, H = 760, 250
    pad_l, pad_r, pad_t, pad_b = 56, 28, 28, 42
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    n = max(len(lineage), 1)

    def x_at(i: int) -> float:
        return pad_l + (pw * i / max(n - 1, 1)) if n > 1 else pad_l + pw / 2

    def y_at(rate: float) -> float:
        return pad_t + ph * (1.0 - max(0.0, min(1.0, rate)))

    grid = []
    for pct in (0, 25, 50, 75, 100):
        y = y_at(pct / 100.0)
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W-pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        grid.append(f'<text x="{pad_l-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{pct}%</text>')

    train_pts = []
    ho_pts = []
    dots = []
    labels = []
    for i, e in enumerate(lineage):
        x = x_at(i)
        tr = e["train_summary"]["pass_rate"]
        yt = y_at(tr)
        train_pts.append((x, yt))
        fill_t = "#2563eb" if e["accepted"] else "#94a3b8"
        dots.append(f'<circle cx="{x:.1f}" cy="{yt:.1f}" r="6" fill="{fill_t}" stroke="#fff" stroke-width="2"/>')
        dots.append(f'<text x="{x:.1f}" y="{yt-11:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="{fill_t}">{tr:.0%}</text>')
        status_tag = "ACC" if e["accepted"] else "REJ"
        labels.append(f'<text x="{x:.1f}" y="{H-18}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">{_esc(e["gen_id"])}</text>')
        labels.append(f'<text x="{x:.1f}" y="{H-4}" text-anchor="middle" font-size="10" fill="{fill_t}">{status_tag}</text>')

        hs = e.get("heldout_summary")
        if hs is not None:
            hr = hs["pass_rate"]
            yh = y_at(hr)
            ho_pts.append((x, yh))
            dots.append(f'<rect x="{x-5:.1f}" y="{yh-5:.1f}" width="10" height="10" rx="2" fill="#059669" stroke="#fff" stroke-width="2"/>')
            dots.append(f'<text x="{x:.1f}" y="{yh+19:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#059669">{hr:.0%}</text>')

    t_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in train_pts)
    h_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in ho_pts)
    lines = [f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{t_poly}"/>']
    if len(ho_pts) >= 2:
        lines.append(f'<polyline fill="none" stroke="#059669" stroke-width="2.5" stroke-dasharray="6,4" points="{h_poly}"/>')

    legend = (
        '<circle cx="520" cy="14" r="5" fill="#2563eb"/>'
        '<text x="530" y="18" font-size="11" fill="#334155">Train (3 cases)</text>'
        '<rect x="625" y="9" width="10" height="10" rx="2" fill="#059669"/>'
        '<text x="640" y="18" font-size="11" fill="#334155">Held-Out Blind (2 cases)</text>'
    )
    return f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:auto;">' + "".join(grid + lines + dots + labels) + legend + "</svg>"


def generate_html(exp_dir: Path, out_html: Path) -> None:
    lineage = json.loads((exp_dir / "lineage.json").read_text(encoding="utf-8"))
    gen0 = lineage[0]
    accepted_list = [e for e in lineage if e["accepted"]]
    best = accepted_list[-1]

    # Load detailed attempt trajectories for every generation
    details: dict[str, dict[str, Any]] = {}
    for e in lineage:
        gid = e["gen_id"]
        gdir = exp_dir / gid
        d: dict[str, Any] = {"train": {}, "heldout": {}, "tools": {}}
        for split in ("train", "heldout"):
            sdir = gdir / split
            if sdir.exists():
                for cdir in sorted(sdir.iterdir()):
                    if cdir.is_dir():
                        d[split][cdir.name] = _load_attempt_preview(cdir)
        tdir = gdir / "tools"
        if tdir.exists():
            for tf in sorted(tdir.glob("*.py")):
                d["tools"][tf.name] = tf.read_text(encoding="utf-8")
        details[gid] = d

    # KPI metrics
    g0_tr = gen0["train_summary"]["pass_rate"]
    b_tr = best["train_summary"]["pass_rate"]
    g0_ho = (gen0.get("heldout_summary") or {}).get("pass_rate")
    b_ho = (best.get("heldout_summary") or {}).get("pass_rate")
    g0_ho_s = f"{g0_ho:.0%}" if g0_ho is not None else "—"
    b_ho_s = f"{b_ho:.0%}" if b_ho is not None else "—"
    ho_delta_s = (
        f"{(b_ho - g0_ho)*100:+.1f} pp"
        if (g0_ho is not None and b_ho is not None)
        else "—"
    )

    total_cost = sum(
        e["train_summary"]["total_cost_rmb"] + ((e.get("heldout_summary") or {}).get("total_cost_rmb") or 0.0)
        for e in lineage
    )

    svg_chart = _build_svg_chart(lineage)

    # Build generation cards
    gen_tabs = []
    gen_panels = []
    for idx, e in enumerate(lineage):
        gid = e["gen_id"]
        acc_cls = "badge-acc" if e["accepted"] else "badge-rej"
        acc_txt = "ACCEPTED" if e["accepted"] else "REJECTED"
        active_tab = " active" if idx == len(lineage) - 1 else ""
        gen_tabs.append(
            f'<button class="tab-btn{active_tab}" onclick="showGen(\'{gid}\')" id="btn-{gid}">'
            f'{_esc(gid)} <span class="badge {acc_cls}">{acc_txt}</span></button>'
        )

        # Case table rows
        case_rows = []
        for split_label, split_key, sum_obj in (
            ("TRAIN", "train", e["train_summary"]),
            ("HELD-OUT (BLIND)", "heldout", e.get("heldout_summary")),
        ):
            if not sum_obj:
                continue
            for cname, cs in sum_obj["per_case"].items():
                lbls = ", ".join(f"{k}×{v}" for k, v in cs.get("labels", {}).items())
                p_cls = "pass-hi" if cs["pass_rate"] >= 0.99 else ("pass-mid" if cs["pass_rate"] > 0 else "pass-lo")
                case_rows.append(
                    f"<tr><td><span class='split-tag split-{split_key}'>{split_label}</span></td>"
                    f"<td><code>{_esc(cname)}</code></td>"
                    f"<td class='{p_cls}'>{cs['passed']}/{cs['attempts']} ({cs['pass_rate']:.0%})</td>"
                    f"<td><code>{_esc(lbls)}</code></td></tr>"
                )

        # Tool code blocks
        tool_blocks = []
        for tname, tcode in details[gid]["tools"].items():
            tool_blocks.append(
                f"<details><summary><code>/work/tools/{_esc(tname)}</code> ({len(tcode)} chars)</summary>"
                f"<pre class='code-box'>{_esc(tcode)}</pre></details>"
            )
        tools_html = "".join(tool_blocks) or "<p class='muted'>(No executable tools in this generation)</p>"

        # Attempt trace details
        trace_blocks = []
        for split_key in ("train", "heldout"):
            for cname, cdata in details[gid][split_key].items():
                for att in cdata.get("attempts", []):
                    st_badge = "<span class='badge badge-acc'>PASS</span>" if att.get("pass") else f"<span class='badge badge-rej'>FAIL: {_esc(att.get('label'))}</span>"
                    cmd_lines = "\n".join(
                        f"Step {c['step']:02d} (rc={c['rc']}, {c['sec']}s): {c['cmd']}"
                        for c in att.get("commands", [])[:15]
                    )
                    trace_blocks.append(
                        f"<details class='trace-item'><summary>"
                        f"<code>{_esc(cname)}/{_esc(att['attempt'])}</code> {st_badge} "
                        f"— ok={_esc(att.get('n_ok'))}/{_esc(att.get('n'))}, turns={_esc(att.get('llm_turns'))}, "
                        f"{_esc(att.get('seconds'))}s, ¥{_esc(att.get('est_cost_rmb'))}</summary>"
                        f"<div class='trace-body'>"
                        f"<div><strong>Command Trace:</strong><pre class='code-box'>{_esc(cmd_lines)}</pre></div>"
                        f"<div><strong>Final Reply Excerpt:</strong><pre class='reply-box'>{_esc(att.get('final_reply'))}</pre></div>"
                        f"</div></details>"
                    )

        gen_panels.append(
            f"""<div class="gen-panel{active_tab}" id="panel-{gid}">
  <div class="gen-head">
    <h3>{_esc(gid)} <span class="badge {acc_cls}">{acc_txt}</span>
      <span class="muted" style="font-size:13px;font-weight:400;">Parent: {_esc(e.get('parent_id') or 'None')} · {_esc(e.get('decision_reason'))}</span>
    </h3>
    <p class="rationale"><strong>Meta-Agent Diagnosis & Rationale:</strong> {_esc(e.get('rationale'))}</p>
  </div>
  <div class="grid2">
    <div class="card">
      <h4>Scorecard & Failure Labels</h4>
      <table><thead><tr><th>Split</th><th>Case</th><th>Pass</th><th>Labels</th></tr></thead>
      <tbody>{''.join(case_rows)}</tbody></table>
      <p class="muted" style="margin-top:8px;">Train avg turns: {e['train_summary']['avg_turns']} · avg time: {e['train_summary']['avg_seconds']}s · avg cost: ¥{e['train_summary']['avg_cost_rmb']:.4f}</p>
    </div>
    <div class="card">
      <h4>Harness Diff vs. Parent</h4>
      {_format_diff_html(e.get('diff', ''))}
    </div>
  </div>
  <div class="card" style="margin-top:14px;">
    <h4>Executable Tools Mounted at <code>/work/tools/</code></h4>
    {tools_html}
  </div>
  <div class="card" style="margin-top:14px;">
    <h4>Execution Trajectories & Model Answers</h4>
    {''.join(trace_blocks)}
  </div>
</div>"""
        )

    # Side-by-side Gen 0 vs Best Gen comparison per case
    cmp_rows = []
    all_cases = list(gen0["train_summary"]["per_case"].keys()) + list((gen0.get("heldout_summary") or {}).get("per_case", {}).keys())
    for cname in all_cases:
        split = "train" if cname in gen0["train_summary"]["per_case"] else "heldout"
        g0_c = (gen0[f"{split}_summary"] or {}).get("per_case", {}).get(cname, {})
        b_c = (best[f"{split}_summary"] or {}).get("per_case", {}).get(cname, {})
        g0_lbls = ", ".join(f"{k}×{v}" for k, v in g0_c.get("labels", {}).items())
        b_lbls = ", ".join(f"{k}×{v}" for k, v in b_c.get("labels", {}).items())
        g0_a1 = (details[gen0["gen_id"]][split].get(cname, {}).get("attempts") or [{}])[0]
        b_a1 = (details[best["gen_id"]][split].get(cname, {}).get("attempts") or [{}])[0]
        cmp_rows.append(
            f"""<div class="card" style="margin-bottom:12px;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
    <div><span class="split-tag split-{split}">{split.upper()}</span> <strong><code>{_esc(cname)}</code></strong></div>
    <div><strong>Gen 0:</strong> {g0_c.get('passed',0)}/{g0_c.get('attempts',0)} (<code>{_esc(g0_lbls)}</code>)
      &nbsp;→&nbsp;
      <strong>{_esc(best['gen_id'])}:</strong> {b_c.get('passed',0)}/{b_c.get('attempts',0)} (<code>{_esc(b_lbls)}</code>)</div>
  </div>
  <div class="grid2" style="margin-top:10px;">
    <div>
      <div class="muted" style="margin-bottom:4px;"><strong>Gen 0 (a01)</strong> — {_esc(g0_a1.get('label'))} · {g0_a1.get('llm_turns','-')} turns · {g0_a1.get('seconds','-')}s</div>
      <pre class="reply-box">{_esc((g0_a1.get('final_reply') or '(no final reply / hit max_steps)')[:550])}</pre>
    </div>
    <div>
      <div class="muted" style="margin-bottom:4px;"><strong>{_esc(best['gen_id'])} (a01)</strong> — {_esc(b_a1.get('label'))} · {b_a1.get('llm_turns','-')} turns · {b_a1.get('seconds','-')}s</div>
      <pre class="reply-box">{_esc((b_a1.get('final_reply') or '(no final reply / hit max_steps)')[:550])}</pre>
    </div>
  </div>
</div>"""
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>geo-rsi-infra — Harness RSI 进化过程可视化看板</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#64748b; --blue:#2563eb; --green:#059669; --red:#dc2626; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC",sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; line-height:1.55; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h2 {{ margin:28px 0 12px; font-size:18px; border-bottom:2px solid var(--border); padding-bottom:6px; }}
  h3 {{ margin:0 0 8px; font-size:17px; }}
  h4 {{ margin:0 0 10px; font-size:14px; color:#334155; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media (max-width:900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .tab-btn {{ border:1px solid var(--border); background:#fff; padding:8px 14px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; }}
  .tab-btn.active {{ border-color:var(--blue); background:#eff6ff; color:var(--blue); }}
  .gen-panel {{ display:none; }}
  .gen-panel.active {{ display:block; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:700; vertical-align:middle; }}
  .badge-acc {{ background:#dcfce7; color:#166534; }}
  .badge-rej {{ background:#fee2e2; color:#991b1b; }}
  .split-tag {{ display:inline-block; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:700; }}
  .split-train {{ background:#dbeafe; color:#1e40af; }}
  .split-heldout {{ background:#d1fae5; color:#065f46; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; }}
  .pass-hi {{ color:var(--green); font-weight:700; }}
  .pass-mid {{ color:#d97706; font-weight:700; }}
  .pass-lo {{ color:var(--red); font-weight:700; }}
  .rationale {{ background:#f1f5f9; padding:10px 12px; border-radius:8px; font-size:13px; margin:8px 0 14px; }}
  .diff-box, .code-box, .reply-box {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; background:#0f172a; color:#e2e8f0; padding:10px 12px; border-radius:8px; overflow-x:auto; max-height:320px; overflow-y:auto; white-space:pre-wrap; word-break:break-word; margin:6px 0; }}
  .reply-box {{ background:#f8fafc; color:#1e293b; border:1px solid var(--border); max-height:180px; }}
  .diff-hdr {{ color:#93c5fd; font-weight:700; }}
  .diff-hunk {{ color:#c084fc; }}
  .diff-add {{ background:#064e3b; color:#a7f3d0; }}
  .diff-del {{ background:#7f1d1d; color:#fecaca; }}
  .diff-ctx {{ color:#94a3b8; }}
  .diff-empty {{ color:var(--muted); font-style:italic; font-size:13px; }}
  details {{ margin:6px 0; }}
  summary {{ cursor:pointer; font-size:13px; padding:4px 0; }}
  .trace-item {{ border-bottom:1px solid var(--border); padding:4px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>geo-rsi-infra — Harness RSI 自主进化可视化看板</h1>
  <div class="muted">实验目录：<code>{_esc(exp_dir.name)}</code> ｜ 底座：不可变 OS 沙箱内核（4 GB cgroup + bwrap 无网/PID/只读挂载）＋ 极简 Freehand 命令行架构 ｜ 模型：<code>qwen4-35b-a3b</code></div>

  <div class="kpi-row">
    <div class="kpi"><div class="lbl">训练集通过率（Gen 0 → 最优 {_esc(best['gen_id'])}）</div><div class="val" style="color:var(--blue);">{g0_tr:.0%} → {b_tr:.0%}</div></div>
    <div class="kpi"><div class="lbl">留出盲测集通过率（防退化检验）</div><div class="val" style="color:var(--green);">{g0_ho_s} → {b_ho_s} ({ho_delta_s})</div></div>
    <div class="kpi"><div class="lbl">进化轮次（采纳 / 总候选）</div><div class="val">{len(accepted_list)-1} / {len(lineage)-1} 轮采纳</div></div>
    <div class="kpi"><div class="lbl">全流程总花费（含全部盲测）</div><div class="val">¥{total_cost:.2f} RMB</div></div>
  </div>

  <h2>一、进化曲线：训练集提分 vs. 留出盲测防退化</h2>
  <div class="card">{svg_chart}</div>

  <h2>二、逐代拆解：Harness 改了什么（Diff）与每题得分变化</h2>
  <div class="tabs">{''.join(gen_tabs)}</div>
  {''.join(gen_panels)}

  <h2>三、同题前后回答对比（Gen 0 vs. 最优 {_esc(best['gen_id'])}）</h2>
  {''.join(cmp_rows)}
</div>
<script>
function showGen(gid) {{
  document.querySelectorAll('.gen-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('panel-' + gid).classList.add('active');
  document.getElementById('btn-' + gid).classList.add('active');
}}
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    print(f"Generated interactive HTML evolution dashboard -> {out_html} ({len(doc)/1024:.1f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "docs/evolution_report.html"))
    args = ap.parse_args()
    generate_html(Path(args.exp_dir), Path(args.out))
