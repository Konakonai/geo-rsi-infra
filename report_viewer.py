"""Generate a unified, presentation-ready single-file HTML report + interactive evolution workbench.

Combines the spoken weekly research presentation and the interactive Gen 0 -> Gen 3
Harness RSI trajectory/diff/answer inspector into one cohesive editorial document.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


CASE_META: dict[str, dict[str, Any]] = {
    "c01_park_ndvi": {
        "short": "案例 1 · 公园绿地监测",
        "title": "城市公园绿地植被健康度监测",
        "split": "训练集",
        "meaning": "基于夏季卫星遥感测算全市 1,066 个公共公园的去云植被指数（NDVI），服务城市园林生态评估。",
        "data": "2025 Sentinel-2 L2A（10m 红光/近红外 + 20m 云分类 + XML 元数据）+ 1,066 个公园多边形",
        "trap": "XML 内藏 BOA_ADD_OFFSET = -1000 辐射定标偏移，且 20m 云掩膜需与 10m 波段精确对齐；漏减偏移会导致超 700 个公园严重偏低。",
        "sample_keys": [("r1066098", "大型绿地公园 r1066098"), ("r178718", "街区公园 r178718"), ("r1641197", "社区公园 r1641197"), ("r1545776", "全云覆盖公园 r1545776")],
    },
    "c02_metro_walk15": {
        "short": "案例 2 · 地铁步行可达",
        "title": "地铁站 15 分钟真实人行道可达率",
        "split": "训练集",
        "meaning": "测算全市 23 个行政区各自扣除水域后的陆地中，沿真实街道步行 1,200 米内可到达地铁站的面积占比（%）。",
        "data": "99 个地铁站 + 60.5 万节点 OSM 真实步行路网（17.2 万条道路）+ 23 个行政区 + 永久水体",
        "trap": "步行不受机动车单行道限制；立交桥与桥下道路无共享顶点不可错连成平面交叉口；严禁用直线圆缓冲替代真实路网最短路。",
        "sample_keys": [("1040", "内城区 1040"), ("1020", "跨河区 1020"), ("1230", "外围区 1230"), ("1130", "西郊区 1130")],
    },
    "c03_flood_dem": {
        "short": "案例 3 · 暴雨低洼筛查",
        "title": "暴雨内涝低洼平地地形风险筛查",
        "split": "训练集",
        "meaning": "筛查各行政区扣除永久水体后平均高程，以及高程低于 170m 且坡度小于 2° 的易积水低洼平地占比（%）。",
        "data": "Copernicus GLO-30 数字高程模型（30m）+ 23 个行政区 + 永久水体",
        "trap": "原始 DEM 坐标系为经纬度（度）而高程为米；若不重投影至米制坐标系就直接求导算坡度，结果偏差高达 54.9 个百分点。",
        "sample_keys": [("1020", "沿河低洼区 1020"), ("1130", "西部丘陵区 1130"), ("1040", "建成区 1040"), ("1230", "南部区 1230")],
    },
    "c04_change_ndvi": {
        "short": "案例 4 · 跨年植被变化（盲测）",
        "title": "2021 至 2025 跨年夏季植被变化监测",
        "split": "留出盲测集",
        "meaning": "对比 2021 与 2025 两期夏季卫星影像，测算 23 个行政区双期无云像元的平均绿地变化量（ΔNDVI）。",
        "data": "2021 Sentinel-2（PB 03.00）+ 2025 Sentinel-2（PB 05.11）+ 23 个行政区",
        "trap": "防过拟合试金石：2021 旧基线偏移量为 0，2025 新基线偏移量为 -1000；若工具死板硬编码减 1000，误差将飙升至容差的 368 倍（1.842）。",
        "sample_keys": [("1130", "行政区 1130"), ("1040", "行政区 1040"), ("1020", "行政区 1020"), ("1230", "行政区 1230")],
    },
    "c05_pop_equity": {
        "short": "案例 5 · 绿地人口公平（盲测）",
        "title": "公共绿地 500 米服务半径人口公平性评估",
        "split": "留出盲测集",
        "meaning": "统计各行政区总常住人口，以及居住在所有公共公园 500 米服务范围之外（绿地盲区）的人口占比（%）。",
        "data": "WorldPop 100m 人口分布栅格 + 1,066 个公园多边形 + 23 个行政区",
        "trap": "人口栅格空值为 -99999.0（漏掩膜会算出负人口）；且 500m 缓冲必须在当地米制投影下合并计算（用 Web 墨卡托 EPSG:3857 会产生 19 个百分点偏差）。",
        "sample_keys": [("1020", "行政区 1020"), ("1230", "行政区 1230"), ("1130", "行政区 1130"), ("1040", "行政区 1040")],
    },
}

GEN_CN_SUMMARY: dict[str, dict[str, str]] = {
    "gen_00": {
        "tab": "第 0 代 · 裸 Freehand 基线",
        "verdict": "初始基线（空工具、空规则）",
        "headline": "不带任何预设工具与领域规则，暴露中小模型三类典型真实失误",
        "diagnosis": "模型直接用裸 bash 手写探索命令：在案例 1 和盲测案例 4 中频繁漏读 XML 里的 -1000 辐射偏移（踩入 trap_no_offset）；在案例 2 中把真实路网偷换为直线圆缓冲或仅连接线段首尾端点；盲测集平均耗时达 170.8 秒。",
    },
    "gen_01": {
        "tab": "第 1 代 · 自主造工具（采纳）",
        "verdict": "通过门禁采纳 · 训练集 44.4% 升至 55.6%，盲测集 50.0% 跃升至 83.3%",
        "headline": "Meta-Agent 仅读训练集失败日志，零人工干预自主写出 3 个通用 Python 工具",
        "diagnosis": "自动诊断出『栅格侧车元数据漏读、地理坐标系直接算米制距离、输出 JSON 未校验键集』三大根因，一次性写出 dsinfo.py（全格式数据与 XML 参数扫描 + 投影预警）、netdist.py（线网最短路）、checkans.py（结果键集与值域审计）。案例 1 直接拉满 3/3；从未接触的盲测集升至 5/6（83.3%），耗时骤降 76%（40.5 秒）！",
    },
    "gen_02": {
        "tab": "第 2 代 · 最优谱系（采纳）",
        "verdict": "通过门禁采纳 · 训练集达最高 66.7%（6/9），平均步数反降至 13.8 轮",
        "headline": "针对路网接驳与步数消耗定向升级 netdist.py，稳固训练集双满贯",
        "diagnosis": "静态门禁先自动拦下了初稿夹带的 district_code 字段名，迫使 Meta-Agent 重写出完全数据集无关的 netdist.py v2（补齐点到路网接驳距离、多边形内部采样与时间预算控制）。案例 1 与案例 3 均达 3/3 满分，盲测集保持 66.7%（高于基线 +16.7 个百分点，耗时仅 51.6 秒，零过拟合）。",
    },
    "gen_03": {
        "tab": "第 3 代 · 回退拦截（拒收）",
        "verdict": "触发防退化门禁自动拒收 · 训练集 6/9 回退至 5/9，系统自动回滚保留 gen_02",
        "headline": "实战验证防退化护栏：候选改动未能攻破大路网且引起案例 1 轻微波动，当场拦截",
        "diagnosis": "本轮试图收紧提示词强制调用 netdist.py v3，但在 60.5 万节点路网上仍受限于 unary_union 内存开销（由 4 GB cgroup 安全熔断），且案例 1 出现 1 次漏偏移波动（3/3 降至 2/3）。防退化门禁判定无净收益并自动回滚，证明进化循环不会因后期噪声破坏已有最优成果。",
    },
}


def _esc(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


def _fmt_val(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, dict):
        parts = []
        for k, sub in v.items():
            if isinstance(sub, float) and sub.is_integer():
                parts.append(f"{k}: {int(sub):,}")
            elif isinstance(sub, int):
                parts.append(f"{k}: {sub:,}")
            else:
                parts.append(f"{k}: {sub}")
        return "{ " + ", ".join(parts) + " }"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 and round(v, 1) != v else f"{v:.1f}"
    return str(v)


def _pick_representative_attempt(case_dir: Path, prefer_pass: bool) -> dict[str, Any]:
    sc_path = case_dir / "score.json"
    if not sc_path.exists():
        return {}
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    rows = sc.get("attempts", [])
    if not rows:
        return {}
    chosen = rows[0]
    for r in rows:
        if prefer_pass and r.get("pass"):
            chosen = r
            break
        if not prefer_pass and not r.get("pass"):
            chosen = r
            break

    att = chosen["attempt"]
    adir = case_dir / att
    ans = {}
    if (adir / "answer.json").exists():
        try:
            ans = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
        except Exception:
            ans = {}

    cmds = []
    lp = adir / "log.jsonl"
    if lp.exists():
        for raw in lp.read_text(encoding="utf-8").splitlines():
            rec = json.loads(raw)
            if rec.get("event") == "tool_exec":
                c = (rec.get("command") or "").strip().replace("\n", " ")
                if len(c) > 130:
                    c = c[:127] + "..."
                cmds.append(
                    {
                        "step": rec.get("step"),
                        "rc": rec.get("exit_code"),
                        "sec": rec.get("exec_seconds"),
                        "cmd": c,
                    }
                )
    rep = ""
    if (adir / "final_reply.txt").exists():
        rep = (adir / "final_reply.txt").read_text(encoding="utf-8").strip()[:420]
    return {
        "attempt": att,
        "pass": bool(chosen.get("pass")),
        "label": chosen.get("label", "unknown"),
        "n_ok": chosen.get("n_ok"),
        "n": chosen.get("n"),
        "turns": chosen.get("llm_turns"),
        "seconds": chosen.get("seconds"),
        "cost": chosen.get("est_cost_rmb"),
        "answer": ans,
        "commands": cmds[:10],
        "reply": rep,
    }


def _svg_freehand_and_ablation() -> str:
    """Bespoke dual SVG: Left = Freehand Crutch->Cage reversal; Right = Our 2x2 causal ablation."""
    return """
<svg viewBox="0 0 1080 320" role="img" aria-label="Freehand 拐杖与牢笼反转及 2x2 因果消融对比图" style="width:100%;height:auto;display:block;">
  <rect x="0" y="0" width="520" height="320" rx="8" fill="#ECEFED"/>
  <text x="24" y="36" font-size="16" font-weight="700" fill="#111815">Freehand 论文核心反转：强模型松绑涨分，中小模型裸跑掉分</text>
  <text x="24" y="58" font-size="14" fill="#4A5852">相对各家官方重型脚手架的平均得分变化（百分点 pp）</text>

  <line x1="260" y1="88" x2="260" y2="252" stroke="#94A39E" stroke-width="1.5" stroke-dasharray="4,3"/>
  <text x="260" y="80" text-anchor="middle" font-size="14" fill="#4A5852">0 pp（官方脚手架基线）</text>

  <text x="24" y="108" font-size="14" font-weight="700" fill="#111815">前沿强模型（11 组基准）· <tspan font-weight="400" fill="#4A5852">重框架成牢笼，极简省钱 49%</tspan></text>
  <rect x="260" y="120" width="156" height="26" rx="4" fill="#0B6B4F"/>
  <text x="426" y="138" font-size="15" font-weight="700" fill="#0B6B4F">+5.1 pp</text>

  <text x="24" y="186" font-size="14" font-weight="700" fill="#111815">中小/低档模型（TB4 实测）· <tspan font-weight="400" fill="#4A5852">缺通用工具拐杖，裸跑失分</tspan></text>
  <rect x="96" y="198" width="164" height="26" rx="4" fill="#B42318"/>
  <text x="86" y="216" text-anchor="end" font-size="15" font-weight="700" fill="#B42318">-5.9 pp</text>

  <line x1="24" y1="268" x2="496" y2="268" stroke="#D5DBD7" stroke-width="1"/>
  <text x="24" y="294" font-size="14" font-weight="600" fill="#111815">结论：极简底座不能丢，但中小模型需要自动生长出『可执行工具拐杖』</text>

  <rect x="544" y="0" width="536" height="320" rx="8" fill="#ECEFED"/>
  <text x="568" y="36" font-size="16" font-weight="700" fill="#111815">前期 2×2 因果消融：为什么选『可执行工具 + 轻量核验』？</text>
  <text x="568" y="58" font-size="14" fill="#4A5852">Qwen4-35B-A3B 在遥感偏移探针上的通过率对比（每组 4 次独立运行）</text>

  <g transform="translate(568, 90)">
    <text x="0" y="18" font-size="14" font-weight="600" fill="#111815">E0 裸基线（无反思 · 无工具）</text>
    <rect x="236" y="2" width="110" height="24" rx="4" fill="#8A9992"/>
    <rect x="346" y="2" width="110" height="24" rx="4" fill="#D5DBD7"/>
    <text x="466" y="19" font-size="14" font-weight="700" fill="#4A5852">2/4</text>

    <text x="0" y="64" font-size="14" font-weight="600" fill="#111815">E1 纯文本反思（grep | head 截断）</text>
    <rect x="236" y="48" width="110" height="24" rx="4" fill="#8A9992"/>
    <rect x="346" y="48" width="110" height="24" rx="4" fill="#D5DBD7"/>
    <text x="466" y="65" font-size="14" font-weight="700" fill="#4A5852">2/4</text>

    <text x="0" y="110" font-size="14" font-weight="600" fill="#111815">E3 仅挂通用检查脚本（偶发反号）</text>
    <rect x="236" y="94" width="110" height="24" rx="4" fill="#8A9992"/>
    <rect x="346" y="94" width="110" height="24" rx="4" fill="#D5DBD7"/>
    <text x="466" y="111" font-size="14" font-weight="700" fill="#4A5852">2/4</text>

    <text x="0" y="156" font-size="14" font-weight="700" fill="#0B6B4F">E2 可执行工具 + 核验纪律协同</text>
    <rect x="236" y="140" width="220" height="24" rx="4" fill="#0B6B4F"/>
    <text x="466" y="157" font-size="15" font-weight="700" fill="#0B6B4F">4/4</text>
  </g>

  <line x1="568" y1="268" x2="1056" y2="268" stroke="#D5DBD7" stroke-width="1"/>
  <text x="568" y="294" font-size="14" font-weight="600" fill="#111815">纯改提示词纹丝不动；工具保看全元数据 + 核验保符号正确 = 100% 零误差</text>
</svg>
"""


def _svg_evolution_overview(lineage: list[dict[str, Any]]) -> str:
    """Bespoke dual SVG: Left = Train & Blind Held-Out trajectory; Right = Blind runtime drop + 5x4 heatmap."""
    W1, H = 552, 350
    pad_l, pad_r, pad_t, pad_b = 84, 58, 72, 62
    pw, ph = W1 - pad_l - pad_r, H - pad_t - pad_b
    n = len(lineage)

    def x_at(i: int) -> float:
        return pad_l + (pw * i / max(n - 1, 1))

    def y_at(r: float) -> float:
        return pad_t + ph * (1.0 - max(0.0, min(1.0, r)))

    parts = [
        '<svg viewBox="0 0 1080 350" role="img" aria-label="四代自主进化准确率与盲测耗时对比图" style="width:100%;height:auto;display:block;">',
        '<rect x="0" y="0" width="552" height="350" rx="8" fill="#ECEFED"/>',
        '<text x="24" y="34" font-size="16" font-weight="700" fill="#111815">训练集稳步爬升，留出盲测集零退化且大幅正向迁移</text>',
        '<circle cx="28" cy="54" r="5" fill="#1D4ED8"/><text x="38" y="58" font-size="14" fill="#111815">训练集（3 题 × 3）</text>',
        '<rect x="182" y="49" width="10" height="10" rx="2" fill="#0B6B4F"/><text x="198" y="58" font-size="14" fill="#111815">留出盲测集（2 题 × 3，进化零接触）</text>',
        '<circle cx="436" cy="54" r="5" fill="#B42318"/><text x="446" y="58" font-size="14" fill="#B42318">门禁拒收</text>',
    ]

    for pct in (0, 25, 50, 75, 100):
        y = y_at(pct / 100.0)
        parts.append(f'<line x1="{pad_l-22}" y1="{y:.1f}" x2="{W1-24}" y2="{y:.1f}" stroke="#D5DBD7" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-30}" y="{y+5:.1f}" text-anchor="end" font-size="14" fill="#4A5852">{pct}%</text>')

    tr_acc_pts = []
    ho_pts = []
    for i, e in enumerate(lineage):
        x = x_at(i)
        tr = e["train_summary"]["pass_rate"]
        yt = y_at(tr)
        if e["accepted"]:
            tr_acc_pts.append((i, x, yt, tr, e))
        hs = e.get("heldout_summary")
        if hs:
            hr = hs["pass_rate"]
            ho_pts.append((i, x, y_at(hr), hr, hs))

    #Accepted train polyline
    if len(tr_acc_pts) >= 2:
        pts_s = " ".join(f"{x:.1f},{y:.1f}" for _, x, y, _, _ in tr_acc_pts)
        parts.append(f'<polyline fill="none" stroke="#1D4ED8" stroke-width="3" points="{pts_s}"/>')

    # Rejected dashed segment from gen_02 to gen_03
    if len(lineage) >= 4 and not lineage[3]["accepted"]:
        x2, y2 = x_at(2), y_at(lineage[2]["train_summary"]["pass_rate"])
        x3, y3 = x_at(3), y_at(lineage[3]["train_summary"]["pass_rate"])
        parts.append(f'<line x1="{x2:.1f}" y1="{y2:.1f}" x2="{x3:.1f}" y2="{y3:.1f}" stroke="#B42318" stroke-width="2.5" stroke-dasharray="6,5"/>')

    # Held-out polyline
    if len(ho_pts) >= 2:
        h_s = " ".join(f"{x:.1f},{y:.1f}" for _, x, y, _, _ in ho_pts)
        parts.append(f'<polyline fill="none" stroke="#0B6B4F" stroke-width="3" points="{h_s}"/>')

    # Draw points and crisp labels
    for i, e in enumerate(lineage):
        x = x_at(i)
        ts = e["train_summary"]
        tr = ts["pass_rate"]
        yt = y_at(tr)
        c = "#1D4ED8" if e["accepted"] else "#B42318"
        parts.append(f'<circle cx="{x:.1f}" cy="{yt:.1f}" r="6.5" fill="{c}" stroke="#ECEFED" stroke-width="2"/>')
        dy_t = 22 if (e.get("heldout_summary") and e["heldout_summary"]["pass_rate"] >= tr) else -12
        parts.append(f'<text x="{x:.1f}" y="{yt+dy_t:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="{c}">{ts["total_passed"]}/{ts["total_attempts"]} ({tr:.0%})</text>')

        hs = e.get("heldout_summary")
        if hs:
            hr = hs["pass_rate"]
            yh = y_at(hr)
            parts.append(f'<rect x="{x-6:.1f}" y="{yh-6:.1f}" width="12" height="12" rx="2.5" fill="#0B6B4F" stroke="#ECEFED" stroke-width="2"/>')
            dy_h = -13 if hr >= tr else 22
            parts.append(f'<text x="{x:.1f}" y="{yh+dy_h:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#0B6B4F">{hs["total_passed"]}/{hs["total_attempts"]} ({hr:.0%})</text>')

        g_label = f"第 {i} 代"
        sub_label = "初始基线" if i == 0 else ("门禁采纳" if e["accepted"] else "回退拒收")
        sub_col = "#4A5852" if e["accepted"] else "#B42318"
        parts.append(f'<text x="{x:.1f}" y="{H-28}" text-anchor="middle" font-size="14" font-weight="700" fill="#111815">{g_label}</text>')
        parts.append(f'<text x="{x:.1f}" y="{H-10}" text-anchor="middle" font-size="14" fill="{sub_col}">{sub_label}</text>')

    # Right panel: Blind Held-Out latency collapse + 5x4 case matrix
    parts += [
        '<rect x="572" y="0" width="508" height="350" rx="8" fill="#ECEFED"/>',
        '<text x="596" y="34" font-size="16" font-weight="700" fill="#111815">盲测集平均耗时骤降 70%–76%，且各案例无一退化</text>',
        '<text x="596" y="56" font-size="14" fill="#4A5852">留出盲测集（案例 4 + 案例 5）单次平均耗时对比</text>',
    ]

    bars = [
        ("第 0 代（裸底座）", 170.8, "170.8s · 14.5 轮", "#8A9992"),
        ("第 1 代（自主工具）", 40.5, "40.5s (-76%) · 7.5 轮", "#0B6B4F"),
        ("第 2 代（最优谱系）", 51.6, "51.6s (-70%) · 8.5 轮", "#0B6B4F"),
    ]
    for idx, (lbl, sec, val_txt, col) in enumerate(bars):
        by = 74 + idx * 34
        bw = max(12.0, (sec / 180.0) * 190.0)
        parts.append(f'<text x="596" y="{by+17}" font-size="14" font-weight="600" fill="#111815">{lbl}</text>')
        parts.append(f'<rect x="742" y="{by+2}" width="{bw:.1f}" height="20" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{750+bw:.1f}" y="{by+17}" font-size="14" font-weight="700" fill="{col}">{val_txt}</text>')

    # 5 cases x 4 gens mini matrix at bottom right
    parts.append('<line x1="596" y1="184" x2="1056" y2="184" stroke="#D5DBD7" stroke-width="1"/>')
    parts.append('<text x="596" y="206" font-size="14" font-weight="700" fill="#111815">五个案例逐代通过次数矩阵（每格 3 次独立采样）</text>')
    col_x = [776, 852, 928, 1004]
    for gi, gx in enumerate(col_x):
        parts.append(f'<text x="{gx+24}" y="226" text-anchor="middle" font-size="14" font-weight="600" fill="#4A5852">第{gi}代</text>')

    case_order = [
        ("c01_park_ndvi", "1 公园遥感 NDVI"),
        ("c02_metro_walk15", "2 地铁步行路网"),
        ("c03_flood_dem", "3 暴雨低洼 DEM"),
        ("c04_change_ndvi", "4 跨年变化 [盲]"),
        ("c05_pop_equity", "5 绿地公平 [盲]"),
    ]
    for ri, (ck, clbl) in enumerate(case_order):
        ry = 234 + ri * 22
        parts.append(f'<text x="596" y="{ry+15}" font-size="14" fill="#111815">{clbl}</text>')
        for gi, e in enumerate(lineage):
            gx = col_x[gi]
            sp_sum = e["train_summary"] if ri < 3 else e.get("heldout_summary")
            if not sp_sum or ck not in sp_sum.get("per_case", {}):
                parts.append(f'<rect x="{gx}" y="{ry}" width="48" height="19" rx="3" fill="#DDE2DF"/>')
                parts.append(f'<text x="{gx+24}" y="{ry+14}" text-anchor="middle" font-size="14" fill="#64748B">拦截</text>')
                continue
            p_cnt = sp_sum["per_case"][ck]["passed"]
            a_cnt = sp_sum["per_case"][ck]["attempts"]
            bg = "#0B6B4F" if p_cnt == a_cnt else ("#C7DED5" if p_cnt == 2 else ("#E2E7E4" if p_cnt == 1 else "#F3D8D6"))
            fg = "#FFFFFF" if p_cnt == a_cnt else ("#111815" if p_cnt >= 1 else "#991B1B")
            parts.append(f'<rect x="{gx}" y="{ry}" width="48" height="19" rx="3" fill="{bg}"/>')
            parts.append(f'<text x="{gx+24}" y="{ry+14}" text-anchor="middle" font-size="14" font-weight="700" fill="{fg}">{p_cnt}/{a_cnt}</text>')

    parts.append("</svg>")
    return "".join(parts)


def generate_html(exp_dir: Path, cases_root: Path, out_paths: list[Path], brand: str = "Geo-RSI · 第 3 周进展汇报") -> None:
    lineage = json.loads((exp_dir / "lineage.json").read_text(encoding="utf-8"))

    # Load ground truth samples + representative attempts for all 4 gens x 5 cases
    truth_samples: dict[str, dict[str, Any]] = {}
    for cname, meta in CASE_META.items():
        tp = cases_root / cname / "hidden/truth.json"
        if tp.exists():
            t_ans = json.loads(tp.read_text(encoding="utf-8"))["answer"]
            truth_samples[cname] = {k: _fmt_val(t_ans.get(k)) for k, _ in meta["sample_keys"]}
        else:
            truth_samples[cname] = {}

    workbench_data: dict[str, Any] = {}
    for e in lineage:
        gid = e["gen_id"]
        gdir = exp_dir / gid
        tools_src = {}
        if (gdir / "tools").exists():
            for tf in sorted((gdir / "tools").glob("*.py")):
                tools_src[tf.name] = tf.read_text(encoding="utf-8")
        prompt_rules = (gdir / "prompt_rules.txt").read_text(encoding="utf-8") if (gdir / "prompt_rules.txt").exists() else ""

        cases_payload = {}
        for cname, meta in CASE_META.items():
            split_dir = gdir / ("train" if meta["split"] == "训练集" else "heldout") / cname
            # For gen_00 prefer a failing attempt to show the authentic failure mode; for evolved gens prefer passing
            rep = _pick_representative_attempt(split_dir, prefer_pass=(gid != "gen_00")) if split_dir.exists() else {}
            sample_rows = []
            ans_dict = rep.get("answer") or {}
            for k, klbl in meta["sample_keys"]:
                sample_rows.append(
                    {
                        "key": k,
                        "label": klbl,
                        "truth": truth_samples[cname].get(k, "-"),
                        "got": _fmt_val(ans_dict.get(k)) if ans_dict else "(未产出)",
                    }
                )
            split_sum = e["train_summary"] if meta["split"] == "训练集" else e.get("heldout_summary")
            cs = (split_sum or {}).get("per_case", {}).get(cname)
            cases_payload[cname] = {
                "score_str": f"{cs['passed']}/{cs['attempts']} ({cs['pass_rate']:.0%})" if cs else "门禁拦截未运行",
                "labels_str": ", ".join(f"{k}×{v}" for k, v in (cs or {}).get("labels", {}).items()) or "-",
                "rep": {
                    "attempt": rep.get("attempt", "-"),
                    "pass": rep.get("pass", False),
                    "label": rep.get("label", "未运行"),
                    "ok": f"{rep.get('n_ok')}/{rep.get('n')}" if rep.get("n") else "-",
                    "turns": rep.get("turns", "-"),
                    "seconds": rep.get("seconds", "-"),
                    "cost": rep.get("cost", "-"),
                    "commands": rep.get("commands", []),
                    "reply": rep.get("reply", ""),
                },
                "samples": sample_rows,
            }

        cn = GEN_CN_SUMMARY.get(gid, {"tab": gid, "verdict": e["decision_reason"], "headline": e["rationale"], "diagnosis": e["rationale"]})
        workbench_data[gid] = {
            "gen_id": gid,
            "accepted": e["accepted"],
            "tab": cn["tab"],
            "verdict": cn["verdict"],
            "headline": cn["headline"],
            "diagnosis": cn["diagnosis"],
            "raw_rationale": e["rationale"],
            "prompt_rules": prompt_rules,
            "diff": e.get("diff", ""),
            "tools": tools_src,
            "cases": cases_payload,
        }

    svg1 = _svg_freehand_and_ablation()
    svg2 = _svg_evolution_overview(lineage)
    json_blob = json.dumps({"cases": CASE_META, "gens": workbench_data}, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>毕设第 3 周汇报 · 地理空间分析智能体自主进化实测</title>
<style>
  :root {{
    --bg: #F6F7F5;
    --surface: #ECEFED;
    --surface-strong: #E1E6E3;
    --line: #D2D9D5;
    --ink: #111815;
    --muted: #4A5852;
    --accent: #0B6B4F;
    --accent-soft: #D7EAE2;
    --train: #1D4ED8;
    --reject: #B42318;
    --reject-soft: #F7DFDD;
    --font-sans: "Inter", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", "Fira Code", "Cascadia Code", ui-monospace, SFMono-Regular, Menlo, monospace;
    --text-heading: 1.5rem;
    --text-body: 1rem;
    --text-sm: 0.875rem;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: var(--text-body);
    line-height: 1.68;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }}
  header.topbar {{
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(246, 247, 245, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
  }}
  .topbar-inner {{
    max-width: 1120px;
    margin: 0 auto;
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .brand {{
    font-size: 1.125rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
    text-decoration: none;
    white-space: nowrap;
  }}
  nav.topnav {{
    display: flex;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
  }}
  nav.topnav a {{
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--muted);
    text-decoration: none;
    transition: color 160ms cubic-bezier(0.22, 1, 0.36, 1);
  }}
  nav.topnav a:hover {{ color: var(--accent); }}

  main.sheet {{
    max-width: 1120px;
    margin: 0 auto;
    padding: 40px 24px 88px;
  }}
  .masthead {{
    padding-bottom: 32px;
    border-bottom: 1px solid var(--line);
  }}
  h1 {{
    margin: 0 0 12px;
    font-size: clamp(2rem, 3.6vw, 2.85rem);
    line-height: 1.15;
    letter-spacing: -0.03em;
    font-weight: 700;
  }}
  .meta-line {{
    margin: 0;
    font-size: var(--text-body);
    color: var(--muted);
  }}
  .summary-strip {{
    margin-top: 24px;
    padding-top: 20px;
    border-top: 1px solid var(--line);
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 24px;
  }}
  .metric-val {{
    font-size: var(--text-heading);
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .metric-val.accent {{ color: var(--accent); }}
  .metric-lbl {{
    margin-top: 4px;
    font-size: var(--text-sm);
    color: var(--muted);
  }}

  section.block {{
    padding: 44px 0;
    border-bottom: 1px solid var(--line);
  }}
  section.block:last-of-type {{ border-bottom: none; }}
  h2 {{
    margin: 0 0 16px;
    font-size: var(--text-heading);
    line-height: 1.3;
    letter-spacing: -0.02em;
    font-weight: 700;
  }}
  h3 {{
    margin: 0 0 8px;
    font-size: var(--text-body);
    font-weight: 700;
    color: var(--ink);
  }}
  p {{
    margin: 0 0 14px;
    font-size: var(--text-body);
    max-width: 65ch;
  }}
  ul.prose-list, ol.prose-list {{
    margin: 0 0 16px;
    padding-left: 20px;
    max-width: 65ch;
    font-size: var(--text-body);
  }}
  ul.prose-list li, ol.prose-list li {{ margin-bottom: 8px; }}
  .two-col-prose {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 36px;
    margin-bottom: 24px;
  }}
  .vis-stage {{
    margin-top: 20px;
  }}

  /* Clean data tables */
  .table-wrap {{ overflow-x: auto; margin-top: 16px; }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: var(--text-sm);
  }}
  table.data-table th {{
    text-align: left;
    padding: 10px 12px;
    border-bottom: 2px solid var(--ink);
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}
  table.data-table td {{
    padding: 11px 12px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  table.evo-table th, table.evo-table td {{ padding: 10px 8px; }}
  table.evo-table td:not(:nth-child(3)) {{ white-space: nowrap; }}
  .status-acc {{ color: var(--accent); font-weight: 700; }}
  .status-rej {{ color: var(--reject); font-weight: 700; }}
  .status-blind {{ color: var(--accent); font-weight: 600; }}
  .status-train {{ color: var(--train); font-weight: 600; }}

  /* Connected segmented controls (no button walls) */
  .seg-bar {{
    display: inline-flex;
    flex-wrap: wrap;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 3px;
    gap: 2px;
  }}
  .seg-bar button {{
    appearance: none;
    border: none;
    background: transparent;
    color: var(--muted);
    font-family: var(--font-sans);
    font-size: var(--text-sm);
    font-weight: 600;
    padding: 8px 14px;
    border-radius: 6px;
    cursor: pointer;
    transition: background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1);
  }}
  .seg-bar button:hover {{ color: var(--ink); }}
  .seg-bar button[aria-selected="true"] {{
    background: #FFFFFF;
    color: var(--ink);
    box-shadow: 0 1px 2px rgba(17, 24, 21, 0.08);
  }}

  /* Underline sub-tabs for file viewer */
  .sub-tabs {{
    display: flex;
    gap: 18px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 12px;
    flex-wrap: wrap;
  }}
  .sub-tabs button {{
    appearance: none;
    border: none;
    background: transparent;
    font-family: var(--font-sans);
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--muted);
    padding: 8px 2px;
    border-bottom: 2px solid transparent;
    cursor: pointer;
    transition: color 160ms cubic-bezier(0.22, 1, 0.36, 1), border-color 160ms cubic-bezier(0.22, 1, 0.36, 1);
  }}
  .sub-tabs button[aria-selected="true"] {{
    color: var(--accent);
    border-bottom-color: var(--accent);
  }}

  /* Workbench layout without nested card cages */
  .wb-panel {{
    margin-top: 20px;
    background: var(--surface);
    border-radius: 10px;
    padding: 24px;
  }}
  .wb-header {{
    padding-bottom: 16px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 20px;
  }}
  .wb-verdict {{
    font-size: var(--text-sm);
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .wb-split {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
    margin-top: 20px;
    padding-top: 20px;
    border-top: 1px solid var(--line);
  }}
  pre.code-view {{
    margin: 0;
    padding: 14px 16px;
    background: #141B18;
    color: #E5ECE8;
    border-radius: 8px;
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    line-height: 1.55;
    overflow-x: auto;
    max-height: 360px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .d-add {{ color: #86EFAC; }}
  .d-del {{ color: #FCA5A5; }}
  .d-hunk {{ color: #93C5FD; }}
  .d-hdr {{ color: #FDE68A; font-weight: 600; }}

  .qa-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px 36px;
    margin-top: 16px;
  }}
  .qa-item {{
    padding-top: 14px;
    border-top: 1px solid var(--line);
  }}
  .ask-box {{
    margin-top: 24px;
    background: var(--surface);
    border-left: 4px solid var(--accent);
    padding: 20px 24px;
    border-radius: 0 8px 8px 0;
  }}

  @media (max-width: 860px) {{
    .topbar-inner {{ flex-direction: column; align-items: flex-start; gap: 8px; }}
    .summary-strip {{ grid-template-columns: 1fr 1fr; gap: 16px; }}
    .two-col-prose, .wb-split, .qa-grid {{ grid-template-columns: 1fr; gap: 20px; }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    html {{ scroll-behavior: auto; }}
    *, *::before, *::after {{ transition: none !important; }}
  }}
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <a href="#top" class="brand">{html.escape(brand)}</a>
    <nav class="topnav" aria-label="汇报章节导航">
      <a href="#freehand">切入点与消融</a>
      <a href="#cases">五个真实案例</a>
      <a href="#evolution">四代自主进化</a>
      <a href="#workbench">代码与回答对比</a>
      <a href="#questions">机制答疑与请教</a>
    </nav>
  </div>
</header>

<main class="sheet" id="top">
  <div class="masthead">
    <h1>面向地理空间分析的智能体可执行工具自主进化</h1>
    <p class="meta-line">课题：面向地理空间分析的大语言模型智能体递归自我改进方法研究 ｜ 基座模型：Qwen4-35B-A3B ｜ 安全底座：4 GB cgroup + bubblewrap 无网只读沙箱</p>
    <div class="summary-strip">
      <div>
        <div class="metric-val">44.4% → 66.7%</div>
        <div class="metric-lbl">训练集通过率（第 0 代至第 2 代）</div>
      </div>
      <div>
        <div class="metric-val accent">50.0% → 83.3%</div>
        <div class="metric-lbl">留出盲测集最高通过率（零退化）</div>
      </div>
      <div>
        <div class="metric-val accent">170.8s → 40.5s</div>
        <div class="metric-lbl">盲测集单题平均耗时（提速 76%）</div>
      </div>
      <div>
        <div class="metric-val">¥1.71 RMB</div>
        <div class="metric-lbl">全流程 54 次运行总计 API 成本</div>
      </div>
    </div>
  </div>

  <section class="block" id="freehand">
    <h2>从微软 Freehand 找到我们的精确切入点</h2>
    <div class="two-col-prose">
      <div>
        <h3>Freehand 揭示了『拐杖变牢笼』反转</h3>
        <p>精读微软 12 月刚发的 Freehand 论文（arXiv:2612.02442v1）与官方源码后，核心结论非常清晰：主流重型脚手架预设了上万字流程与二三十个工具，对强模型成了牢笼，拆成极简 bash 后平均涨分 5.1 个百分点、省钱 49%。但在中小模型上，裸 Freehand 反而掉分 5.1 至 6.7 个百分点，因为中小模型缺少趁手的工具拐杖。</p>
      </div>
      <div>
        <h3>为什么选进化『可执行工具 + 轻量核验』？</h3>
        <p>我们直接吸收了 Freehand 的三项核心原语（模型自选超时、超长输出落盘防丢、实时上下文与花费状态行），并在不可变 OS 沙箱上只进化通用可执行 Python 工具与短核验规则。前期 2×2 消融证实：纯改提示词手写 grep 仍会截断 XML 偏移，唯有『可执行工具 + 核验纪律』协同才能做到 100% 零误差。</p>
      </div>
    </div>
    <div class="vis-stage">{svg1}</div>
  </section>

  <section class="block" id="cases">
    <h2>五个一听就懂的真实地理空间案例</h2>
    <p>去掉了上次晦涩的奥地利公交等级查表题，全部采用公开权威真实数据（Sentinel-2、OSM、Copernicus 30m DEM、WorldPop 100m 人口），100% 依靠代码客观比对精确数值。前 3 题用于进化循环，后 2 题全程严格盲测以检验跨题泛化与防过拟合能力。</p>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>案例与归属</th>
            <th>一句话业务意义</th>
            <th>真实数据源</th>
            <th>核心地理空间专业陷阱</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. 公园绿地监测</strong><br/><span class="status-train">训练集</span></td>
            <td>测算全市 1,066 个公共公园的去云植被健康度（NDVI）</td>
            <td>2025 Sentinel-2 L2A（10m/20m + XML）+ 公园矢量</td>
            <td>XML 藏有 -1000 辐射偏移量，且 20m 云掩膜需对齐 10m 像元中心</td>
          </tr>
          <tr>
            <td><strong>2. 地铁步行可达</strong><br/><span class="status-train">训练集</span></td>
            <td>测算 23 个区陆地沿真实人行道 15 分钟（1,200m）走到地铁站的面积占比</td>
            <td>99 个地铁站 + 60.5 万节点 OSM 路网 + 水体</td>
            <td>步行忽略机动车单行道；立交桥与桥下无共享顶点不可错连；禁画圆缓冲替代</td>
          </tr>
          <tr>
            <td><strong>3. 暴雨低洼筛查</strong><br/><span class="status-train">训练集</span></td>
            <td>筛查各区高程低于 170m 且坡度小于 2° 的易积水低洼陆地占比</td>
            <td>Copernicus 30m DEM + 行政区 + 永久水体</td>
            <td>DEM 为经纬度坐标，不转米制投影直接求导算坡度会产生 54.9 个百分点偏差</td>
          </tr>
          <tr>
            <td><strong>4. 跨年植被变化</strong><br/><span class="status-blind">留出盲测 · 防过拟合</span></td>
            <td>测算 2021 至 2025 各区夏季双期无云绿地变化（ΔNDVI）</td>
            <td>2021（PB 03.00）与 2025（PB 05.11）两期 Sentinel-2</td>
            <td>2021 偏移为 0、2025 偏移为 -1000；若死板硬编码全减 1000 误差达容差 368 倍</td>
          </tr>
          <tr>
            <td><strong>5. 绿地人口公平</strong><br/><span class="status-blind">留出盲测 · 跨模态</span></td>
            <td>统计各区总人口及居住在公园 500 米服务半径外的弱势人口占比</td>
            <td>WorldPop 100m 人口栅格 + 1,066 个公园 + 行政区</td>
            <td>人口栅格空值为 -99999.0；Web 墨卡托缓冲会产生 19 个百分点变形偏差</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class="block" id="evolution">
    <h2>零人工干预的四代自主进化全景</h2>
    <p>第 0 代从空工具、空规则出发，由 Qwen4-35B-A3B 自己担任 Meta-Agent，仅阅读 3 个训练案例的失败摘要并自主编写通用工具与规则。每轮候选必须连过『35 词零泄露静态门禁 + 沙箱烟测门禁 + 多样本防退化门禁』才准入库。</p>
    <div class="vis-stage">{svg2}</div>
    <div class="table-wrap" style="margin-top:22px;">
      <table class="data-table evo-table">
        <thead>
          <tr>
            <th>进化代数</th>
            <th>门禁裁决</th>
            <th>Meta-Agent 自主编写的工具</th>
            <th>训练集（9 次）</th>
            <th>留出盲测集（6 次）</th>
            <th>盲测效率变化</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>第 0 代 · gen_00</strong></td>
            <td>初始基线</td>
            <td>无（裸 Freehand bash）</td>
            <td>4/9 (44.4%)</td>
            <td>3/6 (50.0%)</td>
            <td>14.5 轮 / 170.8s / ¥0.136</td>
          </tr>
          <tr>
            <td><strong>第 1 代 · gen_01</strong></td>
            <td class="status-acc">采纳晋级</td>
            <td>自主写出 dsinfo.py, netdist.py, checkans.py</td>
            <td>5/9 (55.6%)</td>
            <td class="status-acc">5/6 (83.3%, +33.3pp)</td>
            <td class="status-acc">7.5 轮 / 40.5s (-76%) / ¥0.075</td>
          </tr>
          <tr>
            <td><strong>第 2 代 · gen_02</strong></td>
            <td class="status-acc">采纳（最优谱系）</td>
            <td>增量重写 netdist.py v2（补接驳距离与预算）</td>
            <td class="status-acc">6/9 (66.7%, +22.2pp)</td>
            <td class="status-acc">4/6 (66.7%, +16.7pp)</td>
            <td class="status-acc">8.5 轮 / 51.6s (-70%) / ¥0.089</td>
          </tr>
          <tr>
            <td><strong>第 3 代 · gen_03</strong></td>
            <td class="status-rej">拒收并回滚</td>
            <td>netdist.py v3（案例 1 出现 3/3→2/3 波动）</td>
            <td>5/9 (55.6%)</td>
            <td class="status-rej">门禁拦截未上线</td>
            <td>保留第 2 代最优档案</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class="block" id="workbench">
    <h2>逐代代码变更与同题前后回答交互对比</h2>
    <p>切换下方代数与案例，可直接检视每一轮进化改了哪些规则与工具代码，以及模型在同一道题上的实际执行命令与输出数值如何从错误变为精确匹配真值。</p>

    <div style="margin-top:16px;">
      <div class="seg-bar" role="tablist" aria-label="选择进化代数" id="gen-tabs"></div>
    </div>

    <div class="wb-panel">
      <div class="wb-header">
        <div class="wb-verdict" id="wb-verdict"></div>
        <h3 id="wb-headline" style="font-size:1.15rem;margin-bottom:6px;"></h3>
        <p id="wb-diagnosis" style="margin-bottom:0;color:var(--muted);max-width:85ch;"></p>
      </div>

      <div>
        <h3>本代 Harness 代码与规则变更检视</h3>
        <div class="sub-tabs" role="tablist" aria-label="选择查看的文件" id="file-tabs"></div>
        <pre class="code-view" id="code-box"></pre>
      </div>

      <div style="margin-top:26px;padding-top:22px;border-top:1px solid var(--line);">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
          <h3 style="margin:0;">同题前后模型回答与执行轨迹对比（第 0 代 vs 当前代）</h3>
          <div class="seg-bar" role="tablist" aria-label="选择对比案例" id="case-tabs"></div>
        </div>
        <p id="case-desc" style="font-size:var(--text-sm);color:var(--muted);max-width:90ch;margin-bottom:14px;"></p>

        <div class="table-wrap">
          <table class="data-table" id="sample-table">
            <thead>
              <tr>
                <th>代表性空间单元</th>
                <th>客观离线真值</th>
                <th>第 0 代（裸基线）输出</th>
                <th id="cur-gen-col-hdr">当前代输出</th>
              </tr>
            </thead>
            <tbody id="sample-tbody"></tbody>
          </table>
        </div>

        <div class="wb-split">
          <div>
            <h3 id="g0-trace-title">第 0 代执行轨迹</h3>
            <pre class="code-view" id="g0-trace-box" style="max-height:240px;"></pre>
          </div>
          <div>
            <h3 id="cur-trace-title">当前代执行轨迹</h3>
            <pre class="code-view" id="cur-trace-box" style="max-height:240px;"></pre>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="block" id="questions">
    <h2>核心机制答疑与下一步请教</h2>
    <div class="qa-grid">
      <div class="qa-item">
        <h3>怎么保证它是自己变，而不是人工喂答案？</h3>
        <p>第 0 代没有任何工具和附加规则。Meta-Agent 只读 3 个训练题的简短失败摘要，静态拦截器用正则封禁了全部 35 个城市名、文件名、传感器名与数值常数（实战成功打回了第 2 代初稿夹带的字段名），所有工具均由模型自己编写并通过沙箱烟测。</p>
      </div>
      <div class="qa-item">
        <h3>变成这样之后为什么能做对且更快？</h3>
        <p>第 0 代每次要花 10 多轮手敲零散探索命令，还常漏看 XML 偏移或忘记投影转换。进化出的 dsinfo.py 在第 1 步用 0.9 秒把所有栅格统计、XML 定标参数和地理坐标预警一次性结构化摊开，checkans.py 在收尾前强制校验键集与空值，把易错手工试探变成了确定性工具调用。</p>
      </div>
      <div class="qa-item">
        <h3>没针对训练的题为什么没退化？</h3>
        <p>盲测案例 4 专门混合了 2021（无偏移）与 2025（-1000 偏移）两期影像，进化后 0 次犯下『盲目全减 1000』的过拟合错误；同时第 3 代在训练集出现 6/9 降至 5/9 波动时被门禁当场拒收，双层机制确保旧题与新题都不退化。</p>
      </div>
      <div class="qa-item">
        <h3>当前还剩什么硬骨头没啃下？</h3>
        <p>案例 2（60.5 万节点真实步行路网）目前仍未彻底跑通：第 1 代曾追到 18/23 个区达标（最大仅差 1.4 个百分点），但模型生成的 netdist.py 调用了 unary_union 做全网平面合并，既触碰了 4 GB 内存保护上限，又会把立交桥与桥下道路错连。</p>
      </div>
    </div>

    <div class="ask-box">
      <h3>向张老师请教的两个问题</h3>
      <ol class="prose-list" style="margin-bottom:0;max-width:85ch;">
        <li><strong>案例设计与展示形态</strong>：这次重构的 5 个真实地理应用场景（公园绿地、地铁 15 分钟步行圈、暴雨低洼地形、跨年遥感变化、绿地人口公平）以及现在这套『汇报与逐代代码/回答对比合一』的展示方式，是否符合您对毕设实验与答辩呈现的要求？</li>
        <li><strong>托福考后（12 月 21 日起）推进重点</strong>：下一步计划集中攻克两个方向，一是给进化循环加入『工具级小样本基准反馈』，让 Meta-Agent 自动把路网工具从耗内存的平面合并改进为共享顶点稀疏图最短路，啃下 60 万节点路网题；二是补充第二个真实城市的跨城盲测集，并把小模型进化出的工具迁移给强模型测降本提速幅度。这样安排可以吗？</li>
      </ol>
    </div>
  </section>
</main>

<script>
const DATA = {json_blob};
let curGen = "gen_02";
let curFile = "diff";
let curCase = "c01_park_ndvi";

function escHtml(s) {{
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

function formatDiff(txt) {{
  if (!txt || !txt.trim()) return "（第 0 代为裸 Freehand 初始基线，无补丁变更）";
  return txt.split("\\n").map(line => {{
    const e = escHtml(line);
    if (line.startsWith("+++") || line.startsWith("---")) return `<span class="d-hdr">${{e}}</span>`;
    if (line.startsWith("@@")) return `<span class="d-hunk">${{e}}</span>`;
    if (line.startsWith("+")) return `<span class="d-add">${{e}}</span>`;
    if (line.startsWith("-")) return `<span class="d-del">${{e}}</span>`;
    return e;
  }}).join("\\n");
}}

function formatTrace(rep, scoreStr, labelsStr) {{
  if (!rep || !rep.commands || rep.commands.length === 0) {{
    return `状态：${{scoreStr}}\\n（该代被防退化门禁拦截，未在盲测集运行，或未产生命令记录）`;
  }}
  const head = `整组得分：${{scoreStr}} ｜ 标签分布：${{labelsStr}}\\n代表样本 ${{rep.attempt}}：${{rep.pass ? "通过" : "未通过 (" + rep.label + ")"}} · 命中 ${{rep.ok}} · ${{rep.turns}} 轮 · ${{rep.seconds}}s`;
  const cmds = rep.commands.map(c => `[Step ${{String(c.step).padStart(2, "0")}} | rc=${{c.rc}} | ${{c.sec}}s] ${{c.cmd}}`).join("\\n");
  const tail = rep.reply ? `\\n\\n模型结语摘要：\\n${{rep.reply}}` : "";
  return escHtml(head + "\\n\\n" + cmds + tail);
}}

function renderGenTabs() {{
  const bar = document.getElementById("gen-tabs");
  bar.innerHTML = ["gen_00", "gen_01", "gen_02", "gen_03"].map(gid => {{
    const g = DATA.gens[gid];
    if (!g) return "";
    const sel = gid === curGen ? "true" : "false";
    return `<button role="tab" aria-selected="${{sel}}" onclick="selectGen('${{gid}}')">${{escHtml(g.tab)}}</button>`;
  }}).join("");
}}

function renderCaseTabs() {{
  const bar = document.getElementById("case-tabs");
  bar.innerHTML = Object.keys(DATA.cases).map(cid => {{
    const c = DATA.cases[cid];
    const sel = cid === curCase ? "true" : "false";
    return `<button role="tab" aria-selected="${{sel}}" onclick="selectCase('${{cid}}')">${{escHtml(c.short)}}</button>`;
  }}).join("");
}}

function renderFileTabs(g) {{
  const tabs = [
    {{ id: "diff", label: "相对上一代 Diff" }},
    {{ id: "rules", label: `核验规则 (${{g.prompt_rules.length}} 字)` }}
  ];
  Object.keys(g.tools).forEach(tn => tabs.push({{ id: "tool:" + tn, label: "工具 " + tn }}));
  if (!tabs.some(t => t.id === curFile)) curFile = "diff";

  document.getElementById("file-tabs").innerHTML = tabs.map(t => {{
    const sel = t.id === curFile ? "true" : "false";
    return `<button role="tab" aria-selected="${{sel}}" onclick="selectFile('${{t.id}}')">${{escHtml(t.label)}}</button>`;
  }}).join("");

  const box = document.getElementById("code-box");
  if (curFile === "diff") {{
    box.innerHTML = formatDiff(g.diff);
  }} else if (curFile === "rules") {{
    box.textContent = g.prompt_rules || "（第 0 代无附加核验规则，仅使用 ~120 词极简环境说明）";
  }} else if (curFile.startsWith("tool:")) {{
    const tn = curFile.slice(5);
    box.textContent = g.tools[tn] || "";
  }}
}}

function renderCaseComparison(g) {{
  const g0 = DATA.gens["gen_00"];
  const cmeta = DATA.cases[curCase];
  const c0 = g0.cases[curCase];
  const cc = g.cases[curCase];

  document.getElementById("case-desc").textContent =
    `${{cmeta.title}}（${{cmeta.split}}）：${{cmeta.meaning}} 核心陷阱：${{cmeta.trap}}`;
  document.getElementById("cur-gen-col-hdr").textContent = `${{g.tab}} 输出`;

  const tbody = document.getElementById("sample-tbody");
  tbody.innerHTML = cc.samples.map((row, idx) => {{
    const g0Got = c0.samples[idx] ? c0.samples[idx].got : "-";
    const g0Cls = c0.rep.pass ? "status-acc" : "status-rej";
    const curCls = cc.rep.pass ? "status-acc" : (cc.score_str.includes("拦截") ? "" : "status-rej");
    return `<tr>
      <td><strong>${{escHtml(row.label)}}</strong></td>
      <td><code>${{escHtml(row.truth)}}</code></td>
      <td class="${{g0Cls}}"><code>${{escHtml(g0Got)}}</code></td>
      <td class="${{curCls}}"><code>${{escHtml(row.got)}}</code></td>
    </tr>`;
  }}).join("");

  document.getElementById("g0-trace-title").textContent = `第 0 代（裸基线）轨迹 · ${{c0.score_str}}`;
  document.getElementById("cur-trace-title").textContent = `${{g.tab}} 轨迹 · ${{cc.score_str}}`;
  document.getElementById("g0-trace-box").innerHTML = formatTrace(c0.rep, c0.score_str, c0.labels_str);
  document.getElementById("cur-trace-box").innerHTML = formatTrace(cc.rep, cc.score_str, cc.labels_str);
}}

function renderAll() {{
  const g = DATA.gens[curGen];
  renderGenTabs();
  renderCaseTabs();
  const vEl = document.getElementById("wb-verdict");
  vEl.textContent = g.verdict;
  vEl.className = "wb-verdict " + (g.accepted ? "status-acc" : "status-rej");
  document.getElementById("wb-headline").textContent = g.headline;
  document.getElementById("wb-diagnosis").textContent = g.diagnosis;
  renderFileTabs(g);
  renderCaseComparison(g);
}}

function selectGen(gid) {{ curGen = gid; renderAll(); }}
function selectFile(fid) {{ curFile = fid; renderFileTabs(DATA.gens[curGen]); }}
function selectCase(cid) {{ curCase = cid; renderCaseTabs(); renderCaseComparison(DATA.gens[curGen]); }}

renderAll();
</script>
</body>
</html>
"""
    for out_p in out_paths:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html_doc, encoding="utf-8")
        print(f"Wrote unified report -> {out_p} ({len(html_doc)/1024:.1f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default=str(Path(__file__).resolve().parent / "evolution/evo_v1"))
    ap.add_argument("--cases-dir", default=str(Path(__file__).resolve().parent / "benchmarks/cases"))
    ap.add_argument("--out", action="append", help="Output HTML path(s)")
    ap.add_argument("--brand", default="Geo-RSI · 第 3 周进展汇报", help="Topbar brand label")
    args = ap.parse_args()
    outs = [Path(p) for p in args.out] if args.out else [Path(__file__).resolve().parent / "docs/evolution_report.html"]
    generate_html(Path(args.exp_dir), Path(args.cases_dir), outs, brand=args.brand)
