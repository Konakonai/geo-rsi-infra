"""Generate the Week 3 evolution report (docs/archive/evolution_report.html) for local presentation.

Reads the evolution run archive (``evolution/evo_v1``: lineage + every attempt's
score, answer, log and final reply) and the benchmark truth files
(``benchmarks/cases/*/hidden/truth.json``) and writes one HTML page:

* a run matrix (5 cases x 4 generations x 3 attempts, one dot per real run),
* the method rationale (Freehand finding + 2x2 ablation),
* the five cases, the four-generation timeline with gates and full metrics,
* plain-language notes on each generation's change and on every evolved tool
  (with usage counted from the run logs),
* an interactive inspector: per-attempt answers checked against tolerance,
  execution traces, final replies, and each generation's code/rule diff.

The page is meant to be opened on the presenting machine and uses its locally
installed fonts (Noto Serif/Sans CJK SC, Inter, JetBrains Mono).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GEN_ORDER = ["gen_00", "gen_01", "gen_02", "gen_03"]

# ---------------------------------------------------------------------------
# Content (report copy, formal written Chinese)
# ---------------------------------------------------------------------------

CASE_META: dict[str, dict[str, Any]] = {
    "c01_park_ndvi": {
        "no": 1,
        "name": "公园绿地",
        "title": "城市公园绿地植被健康度监测",
        "split": "train",
        "meaning": "基于 2025 年夏季 Sentinel-2 影像，计算全市 1,066 个公共公园去云后的平均归一化植被指数（NDVI），用于评估城市园林生态状况。",
        "data": "Sentinel-2 L2A 产品（10 m 红光与近红外波段、20 m 场景分类图层、XML 元数据）；1,066 个公园多边形。",
        "trap": "XML 元数据给出 BOA_ADD_OFFSET = −1000 的辐射定标偏移，且 20 m 云掩膜须与 10 m 波段精确对齐。若未扣除该偏移，700 余个公园的结果将显著偏低。",
        "unit": "",
        "fields": None,
        "sample_keys": [
            ("r1066098", "大型绿地 r1066098"),
            ("r178718", "街区公园 r178718"),
            ("r1641197", "社区公园 r1641197"),
            ("r1545776", "全云覆盖公园 r1545776"),
        ],
    },
    "c02_metro_walk15": {
        "no": 2,
        "name": "地铁步行",
        "title": "地铁站 15 分钟步行可达率",
        "split": "train",
        "meaning": "计算 23 个行政区扣除水域后的陆地面积中，沿真实步行路网 1,200 米以内可到达地铁站的面积占比。",
        "data": "99 个地铁站；OSM 步行路网（60.5 万个节点、17.2 万条道路）；23 个行政区边界；永久水体。",
        "trap": "步行不受机动车单行限制；立交桥与其下方道路没有共享顶点，不得视为平面交叉；不得以圆形缓冲区代替路网最短路径。",
        "unit": "%",
        "fields": None,
        "sample_keys": [("1040", "内城区 1040"), ("1020", "跨河区 1020"), ("1230", "外围区 1230"), ("1130", "西郊区 1130")],
    },
    "c03_flood_dem": {
        "no": 3,
        "name": "暴雨低洼",
        "title": "暴雨内涝低洼平地筛查",
        "split": "train",
        "meaning": "计算各行政区扣除永久水体后的平均高程，以及高程低于 170 m 且坡度小于 2° 的低洼平地面积占比。",
        "data": "Copernicus GLO-30 数字高程模型（30 m）；23 个行政区边界；永久水体。",
        "trap": "DEM 的平面坐标以度为单位，而高程以米为单位。若未先投影至米制坐标系即计算坡度，结果偏差可达 54.9 个百分点。",
        "unit": "",
        "fields": {"mean_elev_m": ("平均高程", "m"), "low_flat_pct": ("低洼占比", "%")},
        "sample_keys": [("1020", "沿河低洼区 1020"), ("1130", "西部丘陵区 1130"), ("1040", "建成区 1040"), ("1230", "南部区 1230")],
    },
    "c04_change_ndvi": {
        "no": 4,
        "name": "跨年变化",
        "title": "2021—2025 年夏季植被变化监测",
        "split": "heldout",
        "meaning": "对比 2021 年与 2025 年两期夏季影像，在两期均无云的像元上计算 23 个行政区的平均 NDVI 变化量（ΔNDVI）。",
        "data": "2021 年 Sentinel-2（处理基线 03.00）与 2025 年 Sentinel-2（处理基线 05.11）；23 个行政区边界。",
        "trap": "用于检验过拟合：2021 年数据的偏移量为 0，2025 年为 −1000。若工具将“减去 1000”固定写入，误差将达到容差的 368 倍（1.842）。",
        "unit": "",
        "fields": None,
        "sample_keys": [("1130", "行政区 1130"), ("1040", "行政区 1040"), ("1020", "行政区 1020"), ("1230", "行政区 1230")],
    },
    "c05_pop_equity": {
        "no": 5,
        "name": "绿地公平",
        "title": "公园 500 米服务范围的人口公平性评估",
        "split": "heldout",
        "meaning": "统计各行政区的常住人口，以及居住在所有公园 500 米服务范围以外（绿地服务盲区）的人口占比。",
        "data": "WorldPop 100 m 人口栅格；1,066 个公园多边形；23 个行政区边界。",
        "trap": "人口栅格的无效值为 −99999.0，未掩膜将得到负人口；500 m 缓冲区须在当地米制投影下合并计算，若使用 Web 墨卡托（EPSG:3857），偏差可达 19 个百分点。",
        "unit": "",
        "fields": {"total_pop": ("总人口", ""), "underserved_pct": ("盲区人口", "%")},
        "sample_keys": [("1020", "行政区 1020"), ("1230", "行政区 1230"), ("1130", "行政区 1130"), ("1040", "行政区 1040")],
    },
}

GEN_TEXT: dict[str, dict[str, str]] = {
    "gen_00": {
        "headline": "极简基线：不提供工具与附加规则",
        "body": "模型仅通过 bash 自行编写探索命令。在案例 1 与盲测案例 4 中多次遗漏 XML 中的 −1000 辐射偏移；在案例 2 中以圆形缓冲区代替真实路网，或仅连接线段首尾端点。盲测集平均单题耗时 170.8 秒。",
    },
    "gen_01": {
        "headline": "依据失败日志归纳根因，自主编写三个通用工具",
        "body": "Meta-Agent 从训练集失败日志中归纳出三类根因：忽略栅格附属元数据、在地理坐标系下直接计算米制距离、未校验输出 JSON。据此编写了 dsinfo.py（扫描全部数据与 XML 参数并提示投影风险）、netdist.py（基于线网计算最短路径）与 checkans.py（校验结果的键集与取值范围）。案例 1 提升至 3/3；盲测集提升至 5/6，平均单题耗时降至 40.5 秒。但训练集平均单题耗时升至 384 秒，主要消耗在案例 2 的路网计算上。",
    },
    "gen_02": {
        "headline": "重写 netdist.py，训练集通过数达到最高的 6/9",
        "body": "静态门禁首先拦截了初稿中出现的 district_code 字段名。Meta-Agent 随后重写出与数据集无关的 netdist.py v2，补充了站点至路网的接入距离、多边形内部采样与时间预算控制。案例 1 与案例 3 均为 3/3，平均交互轮数降至 13.8；盲测集为 4/6，较基线高 16.7 个百分点，平均单题耗时 51.6 秒。",
    },
    "gen_03": {
        "headline": "重写 netdist.py v3 并收紧规则，训练集无净收益（6/9→5/9），被门禁拒收",
        "body": "本代收紧了规则：netdist.py 报错时须先修正调用，不得以手写图代码替代。v3 将空间索引改为只构建一次，但改为逐站计算全网最短路径，唯一一次实际调用在 70 秒后超出 4 GB 内存上限而被终止；此外障碍物分支为空操作，且 coverage 模式误输出可达站点数而非面积占比；执行模型检查源码后仍退回手写脚本（案例 2 维持 0/3），同时案例 1 出现一次未扣偏移波动（3/3→2/3）。训练集总通过数由 6/9 降至 5/9，门禁判定无净收益（no gain），系统自动回滚至第 2 代。",
    },
}

LABEL_CN: dict[str, str] = {
    "pass": "通过",
    "trap_no_offset": "未扣除 −1000 辐射偏移",
    "trap_both_no_offset": "两期均按零偏移处理",
    "trap_euclidean_buffer": "以圆形缓冲区代替路网",
    "trap_endpoints_only": "仅连接线段首尾端点",
    "trap_no_access_legs": "未计站点至路网的接入距离",
    "reference": "超出容差（非已知陷阱）",
    "no_valid_answer": "未生成有效答案",
}

TERMINATION_CN = {"final": "正常结束", "max_steps": "达到步数上限"}

# ---------------------------------------------------------------------------
# Plain-language notes (for a non-specialist reader; still formal wording).
# One source feeds the timeline, the tool notes and the code viewer.
# Every statement here was checked against the tool sources and run logs.
# ---------------------------------------------------------------------------

NETWORK_CASE = "c02_metro_walk15"

GEN_PLAIN: dict[str, str] = {
    "gen_00": "相当于让执行模型在既无说明书、也无工具的情况下独自处理陌生数据：每项检查都要临时编写命令，藏在附属文件中的关键参数很容易被忽略。",
    "gen_01": "Meta-Agent 阅读失败记录后，为执行模型配备了三件工具和 8 条核验规则：先对数据做一次“体检”，需要路网距离时沿道路计算，提交前核对答卷格式。",
    "gen_02": "本代主要改写了“沿路量距离”的工具，使其算法与题目所问一致：从地铁站出发，在行政区内撒点，逐点判断能否在 1,200 米内走到；核验规则另增加了运行效率方面的要求。",
    "gen_03": "本代再次改写路网工具，并要求工具出错时修正调用，而不是自行编写。但新版工具存在缺陷，执行模型阅读源码后大多仍自行编写；训练集少通过 1 次，因此被门禁拒收，系统退回第 2 代。",
}

TOOL_PLAIN: dict[str, dict[str, Any]] = {
    "dsinfo.py": {
        "title": "数据体检",
        "short": "接手数据后先为每个文件做一次“体检”，并从附属说明文件中摘出定标参数。",
        "what": "接手陌生数据目录时，先为每个文件做一次“体检”并打印清单：栅格的尺寸、波段、坐标系、取值范围与空值，矢量的图层、行数与字段；对 XML、JSON 等附属说明文件，仅摘出含 offset、scale、nodata 等关键词的行。若坐标单位为“度”，还会提示先转换为以米为单位的投影。",
        "why": "案例 1 与盲测案例 4 的 −1000 辐射偏移写在 XML 元数据深处，基线模型常未查看；dsinfo.py 在第一步即把这一行列出。",
    },
    "checkans.py": {
        "title": "交卷前核对",
        "short": "提交前核对答卷的键集、取值范围与空值，但不判断数值本身是否正确。",
        "what": "提交前检查答卷格式，类似考试交卷前检查有无漏题、是否写错位置：将答案 JSON 的键与题目给定的行政区或公园编号逐一比对，报告缺失、多余或重复的键，以及非数值、超出范围、空值过多和小数位数等问题。",
        "why": "防止因格式问题失分，例如漏掉部分编号或多出无关的键。它只检查格式与范围，不判断数值是否正确。",
    },
    "netdist.py": {
        "title": "沿路量距离",
        "short": "沿道路而非直线计算步行距离。",
        "what": "计算“沿道路走过去有多远”，而非在地图上量直线距离。做法是把路网视为由路口（节点）与路段（边）组成的图，从全部地铁站同时出发逐步向外扩展，记录到达每个路口的最短路程，即多源最短路径。",
        "why": "案例 2 要求沿真实步行路网计算 1,200 米可达范围。直线距离（圆形缓冲区）会把河对岸、铁路另一侧等需要绕行的地点误判为可达。",
        "versions": {
            "gen_01": ("v1", "先合并全部线段，并在每个交叉处切断，导致立交桥与桥下道路被错连为路口；且工具不接受地铁站作为输入，计算的是“区内路网长度有多少可达”，与题目所问的面积占比并非同一指标。"),
            "gen_02": ("v2", "改为仅在道路实际共享的顶点处相连，立交桥不再错连；以全部地铁站为起点做一次多源最短路径；在每个行政区内随机撒 400 个点，计入每点走到最近路口的接入距离，以可达点的比例近似面积占比。思路与题目一致，但每个采样点都要重新构建一次全网 60.5 万个节点的空间索引，运行过慢。"),
            "gen_03": ("v3", "空间索引改为只构建一次，但改为从 99 个站点分别计算一次不设 1,200 米截止的全网最短路径，计算量与内存成倍增加，唯一一次实际调用即超出 4 GB 内存上限；同时去掉了接入距离，障碍物分支为空操作，coverage 模式输出的是可达站点数而非百分比。"),
        },
    },
}

RULES_PLAIN: dict[str, str] = {
    "gen_01": "共 8 条：先运行 dsinfo.py 并读完输出；元数据中有定标参数时先换算再统计；经纬度数据先重投影；路网距离用 netdist.py，不得以直线缓冲区或仅连端点代替；不使用 scipy；代码写入 .py 文件运行，出错时打印真实类型；最后运行 checkans.py；重读题目对格式、小数位、单位与空值的要求。",
    "gen_02": "增至 9 条：写明 netdist.py 的完整调用方式，并禁止自行编写图或将路网栅格化；新增“使用字段前先查看其真实类型、单位与空值”；新增效率要求，即重循环向量化、缓存中间结果、打印进度，避免一次运行耗尽全部步数。",
    "gen_03": "仍为 9 条，仅修改路网一条：netdist.py 报错时，须借助 --help 修正调用参数，不得自行编写图或将路网栅格化。",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _esc(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


def _isnum(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _fmt_num(v: Any, unit: str = "") -> str:
    if v is None:
        return "null"
    if not _isnum(v):
        return str(v)
    f = float(v)
    if f.is_integer() and abs(f) >= 1000:
        s = f"{int(f):,}"
    elif abs(f) < 1:
        s = f"{f:.3f}"
    else:
        s = f"{f:.1f}"
    s = s.replace("-", "−")
    return f"{s}{' ' + unit if unit == 'm' else unit}"


def _leaf_tol(spec: dict[str, Any], field: str | None) -> tuple[str, float]:
    """Mirror benchmarks/score.py::_field_tol (missing 'type' means 'abs')."""
    ttype = spec.get("type", "abs")
    if ttype == "per_field":
        sub = spec["fields"].get(field or "", {"type": "abs", "value": 1.0})
        return sub.get("type", "abs"), float(sub["value"])
    return ttype, float(spec["value"])


def _within(truth: Any, got: Any, spec: dict[str, Any], field: str | None) -> bool:
    """Mirror benchmarks/score.py::score_answer for a single value."""
    if truth is None:
        return got is None
    if not _isnum(got):
        return False
    ttype, tval = _leaf_tol(spec, field)
    limit = abs(float(truth)) * tval if ttype == "rel" else tval
    return abs(float(got) - float(truth)) <= limit + 1e-9


def _value_lines(meta: dict[str, Any], truth: Any, got: Any, spec: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Render one answer value as display lines; with spec, mark each line in/out of tolerance."""
    lines: list[dict[str, Any]] = []
    if meta["fields"]:
        for fk, (flabel, funit) in meta["fields"].items():
            tv = truth.get(fk) if isinstance(truth, dict) else None
            if spec is None:
                lines.append({"f": flabel, "t": _fmt_num(tv, funit)})
                continue
            present = isinstance(got, dict) and fk in got
            gv = got.get(fk) if present else None
            lines.append({"f": flabel, "t": _fmt_num(gv, funit) if present else "缺失", "ok": present and _within(tv, gv, spec, fk)})
    elif spec is None:
        lines.append({"f": "", "t": _fmt_num(truth, meta["unit"])})
    else:
        lines.append({"f": "", "t": _fmt_num(got, meta["unit"]), "ok": _within(truth, got, spec, None)})
    return lines


def _tol_text(meta: dict[str, Any], spec: dict[str, Any]) -> str:
    def one(ttype: str, tval: float, unit: str) -> str:
        if ttype == "rel":
            return f"相对误差不超过 {tval * 100:g}%"
        if unit == "%":
            return f"误差不超过 {tval:g} 个百分点"
        return f"误差不超过 {tval:g}{' ' + unit if unit else ''}"

    if meta["fields"]:
        parts = []
        for fk, (flabel, funit) in meta["fields"].items():
            ttype, tval = _leaf_tol(spec, fk)
            parts.append(f"{flabel}{one(ttype, tval, funit)}")
        return "，".join(parts)
    ttype, tval = _leaf_tol(spec, None)
    return one(ttype, tval, meta["unit"])


def _load_steps(log_path: Path, cap: int = 24) -> tuple[list[dict[str, Any]], int]:
    steps: list[dict[str, Any]] = []
    if not log_path.exists():
        return steps, 0
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if rec.get("event") != "tool_exec":
            continue
        cmd = (rec.get("command") or "").strip()
        first = cmd.splitlines()[0] if cmd else ""
        head = first if len(first) <= 150 else first[:147] + "…"
        full = cmd if len(cmd) <= 2000 else cmd[:1997] + "…"
        step = {"s": rec.get("step"), "rc": rec.get("exit_code"), "sec": rec.get("exec_seconds"), "head": head}
        if full != head:
            step["full"] = full
        steps.append(step)
    more = max(0, len(steps) - cap)
    return steps[:cap], more


def _load_case_runs(case_dir: Path, meta: dict[str, Any], truth: dict[str, Any] | None, prefer_pass: bool) -> dict[str, Any]:
    sc_path = case_dir / "score.json"
    if not sc_path.exists():
        return {"ran": False}
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    spec = (truth or {}).get("tolerance", {"type": "abs", "value": 0})
    t_ans = (truth or {}).get("answer", {})

    runs = []
    for row in sc.get("attempts", []):
        adir = case_dir / row["attempt"]
        ans: Any = None
        if (adir / "answer.json").exists():
            try:
                ans = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
            except ValueError:
                ans = None
        samples = None
        if isinstance(ans, dict):
            samples = []
            for k, _lbl in meta["sample_keys"]:
                if k not in ans:
                    samples.append([{"f": "", "t": "缺失", "ok": False}])
                else:
                    samples.append(_value_lines(meta, t_ans.get(k), ans.get(k), spec))
        steps, more = _load_steps(adir / "log.jsonl")
        reply = ""
        if (adir / "final_reply.txt").exists():
            reply = (adir / "final_reply.txt").read_text(encoding="utf-8").strip()
        label = row.get("label", "unknown")
        runs.append(
            {
                "id": row["attempt"],
                "pass": bool(row.get("pass")),
                "label": label,
                "label_cn": LABEL_CN.get(label, label),
                "n_ok": row.get("n_ok"),
                "n": row.get("n"),
                "turns": row.get("llm_turns"),
                "seconds": row.get("seconds"),
                "cost": row.get("est_cost_rmb"),
                "term": TERMINATION_CN.get(row.get("termination", ""), row.get("termination", "")),
                "samples": samples,
                "steps": steps,
                "more": more,
                "reply": reply,
            }
        )

    # Baseline opens on a failing attempt (the real failure mode); evolved gens on a passing one,
    # or, when none passed, on the attempt with the most values within tolerance.
    matches = [i for i, r in enumerate(runs) if r["pass"] == prefer_pass]
    if matches:
        default = matches[0]
    elif runs:
        default = max(range(len(runs)), key=lambda i: runs[i]["n_ok"] or 0)
    else:
        default = 0
    summ = sc.get("summary", {})
    return {
        "ran": True,
        "passed": summ.get("passed", sum(r["pass"] for r in runs)),
        "attempts": summ.get("attempts", len(runs)),
        "def": default,
        "runs": runs,
    }


def _tool_changes(tools: dict[str, str], parent_tools: dict[str, str], rules: str, parent_rules: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name in sorted(tools):
        if name not in parent_tools:
            out.append(("新增", name))
        elif tools[name] != parent_tools[name]:
            out.append(("重写", name))
    for name in sorted(parent_tools):
        if name not in tools:
            out.append(("删除", name))
    if rules.strip() != parent_rules.strip():
        n_rules = sum(1 for ln in rules.splitlines() if ln.strip().startswith("- "))
        out.append(("新增" if not parent_rules.strip() else "修订", f"核验规则 {n_rules} 条"))
    return out


# A real invocation runs the tool with arguments (``--help`` and ``cat`` do not count).
_INVOKE_RE = re.compile(r"python3?\s+(?:\S*/)?tools/(\w+)\.py\s+(?!--help\b)\S")
_PURE_DSINFO_RE = re.compile(r"^\s*python3?\s+\S*tools/dsinfo\.py\s+\S+\s*$")
_READ_NETDIST_RE = re.compile(r"\b(?:cat|head|tail|sed|less|grep)\b[^\n|;&]*tools/netdist\.py")
_COPY_NETDIST_RE = re.compile(r"\bcp\s+\S*tools/netdist\.py")
# Each sandboxed command runs in its own `systemd-run --scope -p MemoryMax=4G`.
# When the kernel OOM-kills a process there, systemd stops the scope (default
# OOMPolicy=stop), so the command surfaces as SIGTERM (-15); timeouts return 124.
# All eight -15 records in evo_v1 match a scope oom-kill in the user journal.
_MEM_KILL_CODES = (-15, -9, 137, 143)


def _tool_usage(exp_dir: Path, gen_order: list[str]) -> dict[str, Any]:
    """Count, from the run logs, how the evolved tools were actually used."""
    evolved = [g for g in gen_order if any((exp_dir / g / "tools").glob("*.py"))]
    n_runs = 0
    ds_runs = ds_first = 0
    ds_secs: list[float] = []
    ck_runs = 0
    ck_case: dict[str, list[int]] = {}
    nd = {"runs": 0, "read": 0, "calls": [], "copied": 0, "copied_invalid": 0}
    mem_kills: dict[str, int] = {}
    for gid in evolved:
        for cid, meta in CASE_META.items():
            cdir = exp_dir / gid / ("train" if meta["split"] == "train" else "heldout") / cid
            sc_path = cdir / "score.json"
            if not sc_path.exists():
                continue
            for row in json.loads(sc_path.read_text(encoding="utf-8")).get("attempts", []):
                log = cdir / row["attempt"] / "log.jsonl"
                if not log.exists():
                    continue
                n_runs += 1
                used: dict[str, int] = {}
                read = copied = False
                calls: list[tuple[int, float]] = []
                for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("event") != "tool_exec":
                        continue
                    cmd = ev.get("command") or ""
                    if ev.get("exit_code") in _MEM_KILL_CODES:
                        mem_kills[cid] = mem_kills.get(cid, 0) + 1
                    for m in _INVOKE_RE.finditer(cmd):
                        used.setdefault(m.group(1), ev.get("step") or 0)
                        if m.group(1) == "netdist":
                            calls.append((ev.get("exit_code") or 0, float(ev.get("exec_seconds") or 0)))
                    if _PURE_DSINFO_RE.match(cmd):
                        ds_secs.append(float(ev.get("exec_seconds") or 0))
                    read = read or bool(_READ_NETDIST_RE.search(cmd))
                    copied = copied or bool(_COPY_NETDIST_RE.search(cmd))
                if "dsinfo" in used:
                    ds_runs += 1
                    ds_first += used["dsinfo"] == 1
                tally = ck_case.setdefault(cid, [0, 0])
                tally[1] += 1
                if "checkans" in used:
                    ck_runs += 1
                    tally[0] += 1
                if cid == NETWORK_CASE:
                    nd["runs"] += 1
                    nd["read"] += read
                    nd["calls"] += calls
                    if copied:
                        nd["copied"] += 1
                        nd["copied_invalid"] += row.get("label") == "no_valid_answer"
    return {
        "gens": [gen_order.index(g) for g in evolved],
        "n_runs": n_runs,
        "dsinfo": {"runs": ds_runs, "first": ds_first, "sec": statistics.median(ds_secs) if ds_secs else None},
        "checkans": {"runs": ck_runs, "case": ck_case},
        "netdist": nd,
        "mem_kills": mem_kills,
    }


def _usage_text(u: dict[str, Any]) -> dict[str, str]:
    """Turn the usage counts into one formal sentence per tool."""
    if not u["n_runs"]:
        return {}
    g0, g1 = u["gens"][0], u["gens"][-1]
    span = f"第 {g0}–{g1} 代" if g1 != g0 else f"第 {g0} 代"
    N = u["n_runs"]
    out: dict[str, str] = {}

    ds = u["dsinfo"]
    head = f"{span}全部 {N} 次运行均调用了它" if ds["runs"] == N else f"{span}共 {N} 次运行中有 {ds['runs']} 次调用"
    tail = "，且都在第一步" if ds["first"] == ds["runs"] else ""
    sec = f"；单次耗时约 {ds['sec']:.1f} 秒" if ds["sec"] is not None else ""
    out["dsinfo.py"] = f"{head}{tail}{sec}。"

    ck = u["checkans"]
    full = [CASE_META[c]["no"] for c, (k, n) in ck["case"].items() if k == n]
    part = [(CASE_META[c]["no"], k, n) for c, (k, n) in ck["case"].items() if k != n]
    bits = []
    if full:
        bits.append(f"案例 {'、'.join(str(x) for x in sorted(full))} 每次运行均调用")
    bits += [f"案例 {no} 的 {n} 次运行中仅 {k} 次" for no, k, n in part]
    out["checkans.py"] = f"{span}共 {N} 次运行中有 {ck['runs']} 次调用" + ("：" + "，".join(bits) if bits else "") + "。"

    nd = u["netdist"]
    if nd["runs"]:
        no = CASE_META[NETWORK_CASE]["no"]
        s = f"{span}案例 {no} 的 {nd['runs']} 次运行中，{nd['read']} 次阅读了源码，但直接调用仅 {len(nd['calls'])} 次"
        if nd["calls"] and all(rc != 0 for rc, _ in nd["calls"]):
            errs = sum(1 for rc, _ in nd["calls"] if rc != 0 and rc not in _MEM_KILL_CODES)
            kills = [sec for rc, sec in nd["calls"] if rc in _MEM_KILL_CODES]
            how = []
            if errs:
                how.append(f"{errs} 次报错退出")
            if kills:
                how.append(f"{len(kills)} 次运行 {max(kills):.0f} 秒后因超出 4 GB 内存上限被终止")
            s += f"，且均未成功（{'，'.join(how)}）"
        if nd["copied"]:
            s += f"；另有 {nd['copied']} 次复制后自行修补"
            if nd["copied_invalid"] == nd["copied"]:
                s += "，最终仍未生成有效答案"
        out["netdist.py"] = s + f"。案例 {no} 的有效答案均来自执行模型自行编写的代码。"

    mk = u["mem_kills"]
    if mk:
        total = sum(mk.values())
        top = max(mk, key=mk.get)
        out["_mem"] = f"{span}共有 {total} 条命令因超出 4 GB 内存上限被终止，其中 {mk[top]} 条出现在案例 {CASE_META[top]['no']}"
    return out


def _change_history(data_gens: dict[str, Any], gen_order: list[str], name: str) -> str:
    """'第 1 代新增，第 2、3 代重写' for a tool name or '核验规则'."""
    added, revised = [], []
    for gid in gen_order:
        g = data_gens[gid]
        for kind, what in g["changes"]:
            if what == name or (name == "核验规则" and what.startswith("核验规则")):
                (added if kind == "新增" else revised).append(str(g["n"]))
    parts = []
    if added:
        parts.append(f"第 {'、'.join(added)} 代新增")
    parts.append(f"第 {'、'.join(revised)} 代{'修订' if name == '核验规则' else '重写'}" if revised else "此后未修改")
    return "，".join(parts)


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------


def build_data(exp_dir: Path, cases_root: Path) -> dict[str, Any]:
    lineage = json.loads((exp_dir / "lineage.json").read_text(encoding="utf-8"))
    by_id = {e["gen_id"]: e for e in lineage}
    gen_order = [g for g in GEN_ORDER if g in by_id] + [e["gen_id"] for e in lineage if e["gen_id"] not in GEN_ORDER]

    truths: dict[str, dict[str, Any] | None] = {}
    cases_out: dict[str, Any] = {}
    for cid, meta in CASE_META.items():
        tp = cases_root / cid / "hidden/truth.json"
        truth = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        truths[cid] = truth
        t_ans = (truth or {}).get("answer", {})
        cases_out[cid] = {
            "no": meta["no"],
            "name": meta["name"],
            "title": meta["title"],
            "split": meta["split"],
            "meaning": meta["meaning"],
            "trap": meta["trap"],
            "tol": _tol_text(meta, truth["tolerance"]) if truth else "",
            "n_units": len(t_ans),
            "samples": [{"key": k, "label": lbl, "truth": _value_lines(meta, t_ans.get(k), None, None)} for k, lbl in meta["sample_keys"]],
        }

    accepted = [e for e in lineage if e["accepted"]]
    best = max(accepted, key=lambda e: (e["train_summary"]["total_passed"], gen_order.index(e["gen_id"])))["gen_id"]

    gens_out: dict[str, Any] = {}
    for idx, gid in enumerate(gen_order):
        e = by_id[gid]
        gdir = exp_dir / gid
        tools = {tf.name: tf.read_text(encoding="utf-8") for tf in sorted((gdir / "tools").glob("*.py"))} if (gdir / "tools").exists() else {}
        rules = (gdir / "prompt_rules.txt").read_text(encoding="utf-8") if (gdir / "prompt_rules.txt").exists() else ""
        parent = e.get("parent_id")
        if parent and (exp_dir / parent).exists():
            pdir = exp_dir / parent
            p_tools = {tf.name: tf.read_text(encoding="utf-8") for tf in sorted((pdir / "tools").glob("*.py"))} if (pdir / "tools").exists() else {}
            p_rules = (pdir / "prompt_rules.txt").read_text(encoding="utf-8") if (pdir / "prompt_rules.txt").exists() else ""
        else:
            p_tools, p_rules = {}, ""

        cases_payload = {}
        for cid, meta in CASE_META.items():
            split_dir = gdir / ("train" if meta["split"] == "train" else "heldout") / cid
            cases_payload[cid] = _load_case_runs(split_dir, meta, truths[cid], prefer_pass=(idx != 0))

        txt = GEN_TEXT.get(gid, {"headline": e["decision_reason"], "body": e["rationale"]})
        hs = e.get("heldout_summary")
        ts = e["train_summary"]
        gens_out[gid] = {
            "n": idx,
            "accepted": e["accepted"],
            "parent_n": gen_order.index(parent) if parent in gen_order else None,
            "headline": txt["headline"],
            "body": txt["body"],
            "summary": GEN_PLAIN.get(gid, ""),
            "decision": e["decision_reason"],
            "rules": rules,
            "diff": e.get("diff", ""),
            "tools": tools,
            "changes": _tool_changes(tools, p_tools, rules, p_rules),
            "train": ts,
            "held": hs,
            "cost": round(ts.get("total_cost_rmb", 0) + (hs or {}).get("total_cost_rmb", 0), 4),
            "cases": cases_payload,
        }

    # Plain-language note shown above the code viewer, one per tab.
    for gid in gen_order:
        g = gens_out[gid]
        kinds = {what: kind for kind, what in g["changes"]}
        plain: dict[str, list[str]] = {}
        if g["summary"]:
            plain["diff"] = ["通俗地说", g["summary"]]
        if gid in RULES_PLAIN:
            plain["rules"] = ["核验规则", RULES_PLAIN[gid]]
        for name in g["tools"]:
            tp = TOOL_PLAIN.get(name)
            if not tp:
                continue
            ver = tp.get("versions", {}).get(gid)
            status = {"新增": "本代新增", "重写": "本代重写"}.get(kinds.get(name, ""), "本代未修改，沿用上一代版本")
            text = tp["short"] + (f"本版本（{ver[0]}）：{ver[1]}" if ver else "") + f"（{status}）"
            plain["tool:" + name] = [f"{name}：{tp['title']}", text]
        g["plain"] = plain

    usage = _usage_text(_tool_usage(exp_dir, gen_order))
    return {"genOrder": gen_order, "caseOrder": list(CASE_META), "best": best, "cases": cases_out, "gens": gens_out, "usage": usage}


# ---------------------------------------------------------------------------
# Static HTML sections
# ---------------------------------------------------------------------------


def _gen_tag(data: dict[str, Any], gid: str) -> str:
    g = data["gens"][gid]
    if g["n"] == 0:
        return '<span class="tag">基线</span>'
    if not g["accepted"]:
        return '<span class="tag tag-rej">拒收</span>'
    if gid == data["best"]:
        return '<span class="tag tag-best">采纳（最优）</span>'
    return '<span class="tag tag-acc">采纳</span>'


def _pips(runs: list[dict[str, Any]], split: str, col: int) -> str:
    out = []
    # Passes first so the count reads at a glance; the tooltip keeps attempt order.
    for j, r in enumerate(sorted(runs, key=lambda r: not r["pass"])):
        cls = "ok " + split if r["pass"] else "no"
        out.append(f'<span class="pip {cls}" style="--d:{180 + col * 160 + j * 55}ms"></span>')
    return "".join(out)


def render_matrix(data: dict[str, Any]) -> str:
    gens, best = data["genOrder"], data["best"]
    head = ['<th scope="col" class="rh"><span class="sr">案例</span></th>']
    for gid in gens:
        g = data["gens"][gid]
        cls = "gh best" if gid == best else "gh"
        head.append(f'<th scope="col" class="{cls}"><span class="gh-n">第 {g["n"]} 代</span>{_gen_tag(data, gid)}</th>')

    def case_rows(split: str) -> str:
        rows = []
        for cid in data["caseOrder"]:
            c = data["cases"][cid]
            if c["split"] != split:
                continue
            cells = []
            for col, gid in enumerate(gens):
                g = data["gens"][gid]
                cp = g["cases"][cid]
                td_cls = ' class="best"' if gid == best else ""
                if not cp["ran"]:
                    cells.append(f'<td{td_cls}><span class="na">未运行</span></td>')
                    continue
                full = cp["passed"] == cp["attempts"]
                aria = f'第 {g["n"]} 代，案例 {c["no"]}（{c["name"]}）：3 次运行中通过 {cp["passed"]} 次。打开逐次运行检视'
                cells.append(
                    f'<td{td_cls}><button type="button" class="cell" data-gen="{gid}" data-case="{cid}" aria-label="{_esc(aria)}">'
                    f'<span class="pips">{_pips(cp["runs"], split, col)}</span>'
                    f'<span class="cnt{" full" if full else ""}{" zero" if cp["passed"] == 0 else ""}">{cp["passed"]}/{cp["attempts"]}</span>'
                    f"</button></td>"
                )
            rows.append(
                f'<tr><th scope="row" class="rh"><div class="rh-in"><span class="c-no">{c["no"]}</span>'
                f'<span class="c-name">{_esc(c["name"])}</span></div></th>{"".join(cells)}</tr>'
            )
        return "".join(rows)

    def foot_row(label: str, fn) -> str:
        tds = []
        for gid in gens:
            cls = ' class="best"' if gid == best else ""
            tds.append(f"<td{cls}>{fn(data['gens'][gid])}</td>")
        return f'<tr><th scope="row" class="rh">{label}</th>{"".join(tds)}</tr>'

    def frac(s: dict[str, Any] | None) -> str:
        return f'<span class="fig">{s["total_passed"]}/{s["total_attempts"]}</span>' if s else '<span class="na">—</span>'

    n_cols = len(gens) + 1
    return (
        '<div class="runs-scroll"><table class="runs">'
        f'<thead><tr>{"".join(head)}</tr></thead>'
        f'<tbody><tr class="grp grp-train"><th colspan="{n_cols}" scope="rowgroup"><b>训练集</b>Meta-Agent 可读取其失败日志</th></tr>{case_rows("train")}</tbody>'
        f'<tbody><tr class="grp grp-held"><th colspan="{n_cols}" scope="rowgroup"><b>盲测集</b>进化过程中不可见，仅用于检验迁移效果</th></tr>{case_rows("heldout")}</tbody>'
        "<tfoot>"
        + foot_row("训练集通过数", lambda g: frac(g["train"]))
        + foot_row("盲测集通过数", lambda g: frac(g["held"]))
        + foot_row("盲测平均单题耗时", lambda g: f'<span class="fig">{g["held"]["avg_seconds"]:.1f} 秒</span>' if g["held"] else '<span class="na">—</span>')
        + "</tfoot></table></div>"
    )


def render_hero(data: dict[str, Any]) -> str:
    G = data["gens"]
    g0, gb = G["gen_00"], G[data["best"]]
    peak_h = max((g for g in G.values() if g["held"]), key=lambda g: g["held"]["total_passed"])
    n_runs = sum(g["train"]["total_attempts"] + (g["held"]["total_attempts"] if g["held"] else 0) for g in G.values())
    total_cost = sum(g["cost"] for g in G.values())
    rej = [g for g in G.values() if not g["accepted"]]
    drop = 1 - gb["held"]["avg_seconds"] / g0["held"]["avg_seconds"]

    lede = (
        "实验以不含任何工具与附加规则的极简智能体为第 0 代。Meta-Agent 仅依据训练集的失败日志，"
        "自主编写了 dsinfo.py、netdist.py 与 checkans.py 三个通用工具。"
        f"最终保留的第 {gb['n']} 代将训练集通过数由 {g0['train']['total_passed']}/9 提升至 {gb['train']['total_passed']}/9；"
        f"在进化过程中完全不可见的留出盲测集（以下简称盲测集）上，通过数由 {g0['held']['total_passed']}/6 提升至 {gb['held']['total_passed']}/6"
        f"（第 {peak_h['n']} 代最高达到 {peak_h['held']['total_passed']}/6），"
        f"平均单题耗时由 {g0['held']['avg_seconds']:.1f} 秒降至 {gb['held']['avg_seconds']:.1f} 秒，下降 {drop:.0%}。"
    )

    notes = [
        ("训练集通过数逐代上升", f"第 {gb['n']} 代达到 {gb['train']['total_passed']}/9，为最终保留版本（图中蓝色底纹列）。"),
        ("预实验定位与样本量边界", "本轮仅含 5 个维也纳案例（盲测每代 6 次，p ≥ 0.55），不作统计显著性宣称，且耗时下降未计入 Meta-Agent 开销；正式检验见 Phase-3 规划。"),
    ]
    if rej:
        r = rej[0]
        notes.append(("回退候选被门禁拒收", f"第 {r['n']} 代训练集降至 {r['train']['total_passed']}/9，系统自动回滚至第 {gb['n']} 代，因此未进行盲测评估。"))
    notes.append(("案例 2 尚未解决", "60.5 万节点步行路网案例在四代中均为 0/3（受无 scipy 限制及 netdist.py 缺陷共同影响），将在 Phase-3 容器中装全 scipy 后重测。"))
    notes_html = "".join(f"<p><b>{_esc(a)}</b>{_esc(b)}</p>" for a, b in notes)

    return f"""
<section class="hero wrap" id="result" aria-labelledby="hero-title">
  <h1 id="hero-title">可执行工具自主进化：四代实验后，训练集与盲测集通过数均高于基线</h1>
  <p class="hero-lede">{_esc(lede)}</p>
  <dl class="meta">
    <div><dt>课题</dt><dd>面向地理空间分析的大语言模型智能体递归自我改进方法研究</dd></div>
    <div><dt>基座模型</dt><dd>Qwen4-35B-A3B，同时用作执行模型与 Meta-Agent</dd></div>
    <div><dt>运行环境</dt><dd>bubblewrap 无网络只读沙箱，内存上限 4 GB</dd></div>
    <div><dt>运行规模</dt><dd>共 <span class="fig">{n_runs}</span> 次运行，API 成本合计 <span class="fig">¥{total_cost:.2f}</span></dd></div>
  </dl>

  <div class="board">
    <figure class="board-fig">
      <figcaption class="board-cap">
        <span class="cap-t">图 1　各案例逐代运行结果。每个圆点代表一次独立运行，每个案例在每一代运行 3 次。</span>
        <span class="legend">
          <span><i class="pip ok train"></i>训练集通过</span>
          <span><i class="pip ok heldout"></i>盲测集通过</span>
          <span><i class="pip no"></i>未通过</span>
        </span>
      </figcaption>
      <div class="graticule">{render_matrix(data)}</div>
      <p class="board-hint">鼠标悬停于单元格可查看每次运行的失败原因；点击单元格可在“逐次运行检视”中查看答案、执行轨迹与代码修改。</p>
    </figure>
    <aside class="board-notes" aria-labelledby="notes-title">
      <h3 id="notes-title">主要发现</h3>
      {notes_html}
    </aside>
  </div>
</section>
"""


def render_why() -> str:
    return """
<section class="sec wrap" id="why" aria-labelledby="why-title">
  <h2 id="why-title">方法依据：为何进化可执行工具</h2>
  <p class="lede">以下两项证据表明，中小模型的主要瓶颈不在于提示词的长度，而在于缺少能够稳定获取关键信息的工具。</p>
  <div class="why-grid">
    <div>
      <h3>Freehand：重型脚手架限制强模型，中小模型则依赖工具</h3>
      <p>微软 Freehand 论文（arXiv:2612.02442v1）及其官方源码表明：主流重型脚手架预设了上万字的流程与二三十个工具；前沿模型改用极简 bash 环境后，平均得分提高 5.1 个百分点，成本降低 49%。然而，中小模型在同样的极简环境中得分下降 5.1–6.7 个百分点，原因是缺少合适的工具支撑。</p>
      <figure class="dv" aria-label="相对官方重型脚手架的平均得分变化">
        <figcaption>图 2　相对官方重型脚手架的平均得分变化（中线为官方脚手架基线）</figcaption>
        <div class="dv-row">
          <span class="dv-l">前沿模型（11 组基准）</span>
          <span class="dv-track"><span class="dv-neg"></span><span class="dv-pos"><i style="width:42.5%"></i><b>+5.1 pp</b></span></span>
        </div>
        <div class="dv-row">
          <span class="dv-l">中小模型（TB4 实测）</span>
          <span class="dv-track"><span class="dv-neg"><i style="width:49.2%"></i><b>−5.9 pp</b></span><span class="dv-pos"></span></span>
        </div>
      </figure>
    </div>
    <div>
      <h3>2×2 探索性消融：文本反思易受主动自截断影响</h3>
      <p>在遥感辐射偏移探针任务上，以 Qwen4-35B-A3B 进行单题 2×2 探索性消融（每组 4 次，Fisher p ≈ 0.43，尚不具统计显著性）。仅加文本反思时，模型主动写出的 grep | head -40（仅输出 3,913 字符，未触发沙箱截断）将 XML 中的偏移参数截掉，停留在 2/4；仅挂检查脚本同样为 2/4；两者结合在 4 次试跑中达到 4/4。该现象将由下一阶段 80 实例五臂配对实验正式检验。</p>
      <figure class="abl" aria-label="四组消融的通过次数">
        <figcaption>图 3　遥感偏移探针通过次数（每组 4 次）</figcaption>
        <div class="abl-row"><span class="abl-l">E0　基线（无反思、无工具）</span><span class="pips"><i class="pip ok train"></i><i class="pip ok train"></i><i class="pip no"></i><i class="pip no"></i></span><span class="fig">2/4</span></div>
        <div class="abl-row"><span class="abl-l">E1　仅文本反思</span><span class="pips"><i class="pip ok train"></i><i class="pip ok train"></i><i class="pip no"></i><i class="pip no"></i></span><span class="fig">2/4</span></div>
        <div class="abl-row"><span class="abl-l">E3　仅通用检查脚本</span><span class="pips"><i class="pip ok train"></i><i class="pip ok train"></i><i class="pip no"></i><i class="pip no"></i></span><span class="fig">2/4</span></div>
        <div class="abl-row win"><span class="abl-l">E2　可执行工具 + 核验规则</span><span class="pips"><i class="pip ok train"></i><i class="pip ok train"></i><i class="pip ok train"></i><i class="pip ok train"></i></span><span class="fig">4/4</span></div>
      </figure>
    </div>
  </div>
  <div class="approach">
    <h3>本课题的设计</h3>
    <p>保留 Freehand 的极简底座，并沿用其三项机制：由模型自行设定命令超时、超长输出自动落盘、实时显示上下文用量与费用的状态行。在不可变的操作系统级沙箱之上，仅允许模型进化两类内容：通用的可执行 Python 工具，以及简短的核验规则。</p>
  </div>
</section>
"""


def render_cases(data: dict[str, Any]) -> str:
    def entry(cid: str) -> str:
        m = CASE_META[cid]
        return f"""
      <article class="case">
        <h3><span class="c-no">{m["no"]}</span>{_esc(m["title"])}</h3>
        <p>{_esc(m["meaning"])}</p>
        <dl>
          <div><dt>数据</dt><dd>{_esc(m["data"])}</dd></div>
          <div class="trap"><dt>陷阱</dt><dd>{_esc(m["trap"])}</dd></div>
        </dl>
      </article>"""

    train = "".join(entry(c) for c in data["caseOrder"] if CASE_META[c]["split"] == "train")
    held = "".join(entry(c) for c in data["caseOrder"] if CASE_META[c]["split"] == "heldout")
    return f"""
<section class="sec wrap" id="cases" aria-labelledby="cases-title">
  <h2 id="cases-title">实验案例</h2>
  <p class="lede">本周以五个基于公开数据的真实地理空间任务，替换了上一版的奥地利公交等级查表题。数据包括 Sentinel-2、OSM、Copernicus 30 m DEM 与 WorldPop 100 m 人口栅格；评分由程序将输出与离线真值逐值比对。每个案例均包含一个典型的地理空间专业陷阱。</p>
  <h3 class="group group-train">训练集：案例 1–3，用于进化循环</h3>
  <div class="case-grid">{train}</div>
  <h3 class="group group-held">盲测集：案例 4–5，进化过程中不可见</h3>
  <div class="case-grid">{held}</div>
</section>
"""


def render_evolution(data: dict[str, Any]) -> str:
    G = data["gens"]
    items = []
    for gid in data["genOrder"]:
        g = G[gid]
        state = "base" if g["n"] == 0 else ("acc" if g["accepted"] else "rej")
        if g["changes"]:
            chips = "".join(
                f'<li><span>{_esc(k)}</span>' + (f"<code>{_esc(v)}</code>" if v.endswith(".py") else f"<b>{_esc(v)}</b>") + "</li>"
                for k, v in g["changes"]
            )
        else:
            chips = '<li class="none">仅 bash，无工具与附加规则</li>'
        ts, hs = g["train"], g["held"]
        held_txt = f'<span class="fig">{hs["total_passed"]}/{hs["total_attempts"]}</span>' if hs else '<span class="na">未运行</span>'
        held_sec = f'<span class="fig">{hs["avg_seconds"]:.1f} 秒</span>' if hs else '<span class="na">—</span>'
        best_note = '<p class="kept">最终保留版本</p>' if gid == data["best"] else ""
        items.append(
            f"""
    <li class="gen gen-{state}">
      <div class="gen-rail">
        <span class="gen-n">第 {g["n"]} 代</span>
        {_gen_tag(data, gid)}
        {best_note}
      </div>
      <div class="gen-body">
        <h3>{_esc(g["headline"])}</h3>
        <p class="plain"><b>通俗地说：</b>{_esc(g["summary"])}</p>
        <p>{_esc(g["body"])}</p>
        <ul class="chips" aria-label="本代修改">{chips}</ul>
      </div>
      <dl class="gen-stats">
        <div><dt>训练集</dt><dd><span class="fig">{ts["total_passed"]}/{ts["total_attempts"]}</span></dd></div>
        <div><dt>盲测集</dt><dd>{held_txt}</dd></div>
        <div><dt>盲测耗时</dt><dd>{held_sec}</dd></div>
      </dl>
    </li>"""
        )

    # Full metrics table with in-cell bars (one time scale shared by both splits).
    max_sec = max(max(g["train"]["avg_seconds"], (g["held"] or {}).get("avg_seconds", 0)) for g in G.values())

    def sec_cell(v: float | None) -> str:
        if v is None:
            return '<td><span class="na">—</span></td>'
        return f'<td class="barcell"><span class="fig">{v:.1f} 秒</span><span class="bar" style="width:{v / max_sec * 100:.1f}%"></span></td>'

    rows = []
    for gid in data["genOrder"]:
        g = G[gid]
        ts, hs = g["train"], g["held"]
        tr_cls = ' class="best"' if gid == data["best"] else ""
        rows.append(
            f"<tr{tr_cls}>"
            f'<th scope="row">第 {g["n"]} 代</th><td>{_gen_tag(data, gid)}</td>'
            f'<td><span class="fig">{ts["total_passed"]}/{ts["total_attempts"]}</span><span class="pct">{ts["pass_rate"]:.0%}</span></td>'
            + (f'<td><span class="fig">{hs["total_passed"]}/{hs["total_attempts"]}</span><span class="pct">{hs["pass_rate"]:.0%}</span></td>' if hs else '<td><span class="na">未运行</span></td>')
            + f'<td><span class="fig">{ts["avg_turns"]:.1f}</span></td>'
            + sec_cell(ts["avg_seconds"])
            + (f'<td><span class="fig">{hs["avg_turns"]:.1f}</span></td>' if hs else '<td><span class="na">—</span></td>')
            + sec_cell(hs["avg_seconds"] if hs else None)
            + f'<td><span class="fig">¥{g["cost"]:.3f}</span></td></tr>'
        )

    return f"""
<section class="sec wrap" id="evolution" aria-labelledby="evo-title">
  <h2 id="evo-title">四代进化过程</h2>
  <p class="lede">Meta-Agent 与执行模型均为 Qwen4-35B-A3B。每一代中，Meta-Agent 仅读取 3 个训练案例的失败摘要，并据此提出工具与规则的修改；候选版本须依次通过三道门禁方可入库，循环内不人工改写工具代码（注：本轮初版提示含工具类别举例与陷阱标签摘要，下一阶段干净对照版将全部剥离）。</p>

  <ol class="gates" aria-label="候选版本入库前的三道门禁">
    <li class="gate-end"><b>候选版本</b><span>Meta-Agent 提出工具与规则补丁</span></li>
    <li><b><span class="gate-n">1</span>静态防泄露检查</b><span>以词边界正则屏蔽 36 个城市名、文件名、传感器名与数值常数，防止将特定题目信息写入工具</span></li>
    <li><b><span class="gate-n">2</span>沙箱冒烟测试</b><span>在无网络、只读、内存上限 1 GB 的沙箱中试运行每个工具，退出码非零即退回重写</span></li>
    <li><b><span class="gate-n">3</span>多样本晋级与防退化</b><span>训练案例各重复运行 3 次：总通过数须增加（或持平且平均轮数降低 15% 以上、成本不增），且任一案例减少 2 次即拒收</span></li>
    <li class="gate-end"><b>入库或回滚</b><span>通过者成为新的父代，否则保留上一代</span></li>
  </ol>

  <ol class="gens">{"".join(items)}</ol>
{render_tools(data)}
  <h3 class="sub">表 1　各代完整指标</h3>
  <p class="cap">训练集每代 9 次运行（3 个案例 × 3 次），盲测集每代 6 次运行（2 个案例 × 3 次）。两列耗时条采用同一刻度。</p>
  <div class="table-scroll">
    <table class="metrics">
      <thead>
        <tr><th scope="col">代</th><th scope="col">门禁结论</th><th scope="col">训练集通过</th><th scope="col">盲测集通过</th><th scope="col">训练集<br/>平均轮数</th><th scope="col">训练集<br/>平均单题耗时</th><th scope="col">盲测集<br/>平均轮数</th><th scope="col">盲测集<br/>平均单题耗时</th><th scope="col">本代<br/>API 成本</th></tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
</section>
"""


def _hist_html(text: str) -> str:
    return "".join(f"<span>{_esc(part)}</span>" for part in text.split("，"))


def render_tools(data: dict[str, Any]) -> str:
    G, order, usage = data["gens"], data["genOrder"], data.get("usage", {})
    present = [n for n in TOOL_PLAIN if any(n in G[g]["tools"] for g in order)]
    blocks = []
    for name in present:
        tp = TOOL_PLAIN[name]
        vers = ""
        if tp.get("versions"):
            lis = []
            for gid in order:
                if gid not in tp["versions"] or name not in G[gid]["tools"]:
                    continue
                tag, text = tp["versions"][gid]
                rej = "" if G[gid]["accepted"] else '<small class="rej">被拒收</small>'
                lis.append(f'<li><span class="ver"><span class="fig">{_esc(tag)}</span><small>第 {G[gid]["n"]} 代</small>{rej}</span><p>{_esc(text)}</p></li>')
            vers = f'<ol class="vers" aria-label="{_esc(name)} 各版本">{"".join(lis)}</ol>'
        use = usage.get(name)
        use_row = f"<div><dt>实际使用</dt><dd>{_esc(use)}</dd></div>" if use else ""
        blocks.append(f"""
    <article class="tool">
      <header class="tool-h"><h4><span class="tool-t">{_esc(tp["title"])}</span><code>{_esc(name)}</code></h4><p>{_hist_html(_change_history(G, order, name))}</p></header>
      <div class="tool-b">
        <p>{_esc(tp["what"])}</p>
        <dl class="tool-facts"><div><dt>针对的问题</dt><dd>{_esc(tp["why"])}</dd></div>{use_row}</dl>
        {vers}
      </div>
    </article>""")

    rule_lis = []
    for gid in order:
        if gid in RULES_PLAIN and G[gid]["rules"].strip():
            rej = "" if G[gid]["accepted"] else '<small class="rej">被拒收</small>'
            rule_lis.append(f'<li><span class="ver"><span>第 {G[gid]["n"]} 代</span>{rej}</span><p>{_esc(RULES_PLAIN[gid])}</p></li>')
    if rule_lis:
        blocks.append(f"""
    <article class="tool">
      <header class="tool-h"><h4><span class="tool-t">核验规则</span><code>prompt_rules.txt</code></h4><p>{_hist_html(_change_history(G, order, "核验规则"))}</p></header>
      <div class="tool-b">
        <p>写入执行模型系统提示的一份简短守则，规定“先做什么、哪些捷径不能走”。工具提供现成的做法，核验规则则提醒执行模型何时使用工具、哪些错误必须避免。</p>
        <ol class="vers" aria-label="核验规则各代修改">{"".join(rule_lis)}</ol>
      </div>
    </article>""")

    return f"""
  <h3 class="sub">工具与规则的通俗说明</h3>
  <p class="cap">以下工具与核验规则均由 Meta-Agent 自主编写；“实际使用”一栏统计自各代运行日志。</p>
  <div class="tools">{"".join(blocks)}
  </div>
"""


def render_inspector() -> str:
    return """
<section class="sec wrap" id="inspect" aria-labelledby="insp-title">
  <h2 id="insp-title" tabindex="-1">逐次运行检视</h2>
  <p class="lede">选择进化代数与案例后，可与第 0 代基线对照查看：每次运行输出的数值是否落在容差范围内、模型实际执行的命令、模型的最终说明，以及该代对工具与规则所做的修改。</p>

  <div class="controls">
    <div class="ctl"><span class="ctl-l" id="ctl-gen-l">进化代数</span><div class="seg" id="ctl-gen" role="group" aria-labelledby="ctl-gen-l"></div></div>
    <div class="ctl"><span class="ctl-l" id="ctl-case-l">案例</span><div class="seg" id="ctl-case" role="group" aria-labelledby="ctl-case-l"></div></div>
  </div>

  <div class="insp" id="insp" aria-live="polite">
    <header class="insp-head" id="insp-head"></header>
    <div class="cols" id="insp-runs"></div>
    <h3 class="sub">输出数值与离线真值对比</h3>
    <p class="cap" id="insp-tol"></p>
    <div class="table-scroll"><table class="answers" id="insp-answers"></table></div>
    <h3 class="sub">执行轨迹</h3>
    <div class="cols" id="insp-traces"></div>
    <h3 class="sub">模型最终说明</h3>
    <div class="cols" id="insp-replies"></div>
  </div>

  <div class="code-block">
    <h3 class="sub" id="code-title"></h3>
    <div class="tabs" id="code-tabs" role="tablist" aria-label="选择查看的文件"></div>
    <p class="code-note" id="code-note" hidden></p>
    <pre class="code" id="code-box" role="tabpanel" tabindex="0"></pre>
  </div>
</section>
"""


def render_ask(data: dict[str, Any]) -> str:
    mem = data.get("usage", {}).get("_mem")
    mem_txt = f"{mem}，说明大规模最短路径的内存与效率仍是主要障碍。" if mem else ""
    qa = [
        (
            "如何确认改进由模型自主完成，而非人工提供答案？",
            "第 0 代不含任何工具与附加规则，工具源码全部由模型自行生成，静态门禁以 36 项词边界正则拦截了第 2 代初稿夹带的字段名。但复核也发现本轮初版存在四处混杂（提示举例工具类别并偏置工具、失败摘要含陷阱标签、接受门仅 +1/9、内置人工禁词表），将在下一阶段干净版受控实验（evolve-tools vs evolve-prompt）中全部剥离。",
        ),
        (
            "进化后的智能体为何更准确且更快？",
            "第 0 代每题需要十余轮零散的探索命令，且常遗漏 XML 偏移或忽略投影转换。进化得到的 dsinfo.py 在第一步即以约 1.4 秒列出栅格统计、XML 定标参数与坐标系警告；checkans.py 在提交前强制校验键集与空值。易错的手工试探由此被确定性的工具调用所取代。",
        ),
        (
            "未参与训练的案例为何没有退化？",
            "盲测案例 4 刻意混合了零偏移的 2021 年影像与 −1000 偏移的 2025 年影像，进化后的工具从未出现“统一减去 1000”的过拟合错误。此外，防退化门禁提供了第二层保护：第 3 代训练集由 6/9 降至 5/9，随即被拒收。",
        ),
        (
            "目前尚未解决的问题是什么？",
            "案例 2（60.5 万节点的真实步行路网）在四代中均未通过。最佳结果为第 1 代的 18/23 个行政区达标（最大偏差 1.4 个百分点），但该结果来自执行模型手写的图代码，而非 netdist.py。三个版本的 netdist.py 各有缺陷：v1 错连立交桥且不接受站点输入，v2 逐点重建空间索引而过慢，v3 唯一一次调用即超出 4 GB 内存上限。"
            + mem_txt,
        ),
    ]
    qa_html = "".join(f'<div class="qa"><h3>{_esc(q)}</h3><p>{_esc(a)}</p></div>' for q, a in qa)
    return f"""
<section class="sec wrap" id="ask" aria-labelledby="ask-title">
  <h2 id="ask-title">答疑与请教</h2>
  <div class="qa-grid">{qa_html}</div>
  <div class="ask">
    <h3>请张老师指导的两个问题</h3>
    <ol>
      <li><b>案例设计与展示形式。</b>本周采用的五个真实场景（公园绿地、地铁 15 分钟步行圈、暴雨低洼、跨年遥感变化、绿地人口公平），以及将汇报内容与逐代代码、输出对比整合在同一页面的展示方式，是否符合毕业设计实验与答辩的要求？</li>
      <li><b>12 月 21 日托福考试结束后的工作重点。</b>已形成完整 Phase-3 研究规划（目标投稿 NeurIPS 2027 E&amp;D）：一是构建 4 城市约 150 题去剧透蜕变基准与 16–20 题“读取 vs 记忆先验”蜕变探针，升级五态阈值评分器并在 OCI 容器内装全 scipy 解决路网瓶颈；二是以 8 种子同算法受控对（evolve-tools vs evolve-prompt）及 FlashRSI 外部基线检验迁移 vs 过拟合（RQ1），并以 80 实例五臂配对实验检验知行差距（RQ2）。上述安排是否合适？</li>
    </ol>
  </div>
</section>
"""


# ---------------------------------------------------------------------------
# Stylesheet and script (plain strings: no f-string brace escaping)
# ---------------------------------------------------------------------------

CSS = r"""
:root {
  --paper: #FFFFFF;
  --ink: #15202B;
  --muted: #4E5B66;
  --faint: #76838E;
  --rule: #DCE3E8;
  --grid: #EBF0F3;
  --tint: #F4F7F9;
  --lake: #1D5C8F;
  --lake-wash: #EAF2F9;
  --moss: #3B7737;
  --moss-wash: #EDF5EB;
  --signal: #B3322A;
  --signal-wash: #FBEDEB;
  --serif: "Noto Serif CJK SC", "Source Han Serif SC", "Noto Serif SC", "Songti SC", "STSong", serif;
  --sans: "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif;
  --fig: "Inter", "Segoe UI", var(--sans);
  --mono: "JetBrains Mono", "JetBrains Maple Mono", "Noto Sans Mono CJK SC", ui-monospace, monospace;
  --fs-body: 17px;
  --fs-small: 15px;
  --fs-code: 14px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 76px; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: var(--sans);
  font-size: var(--fs-body);
  line-height: 1.8;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
.wrap { max-width: 1260px; margin: 0 auto; padding: 0 40px; }
.fig { font-family: var(--fig); font-variant-numeric: tabular-nums; font-feature-settings: "tnum"; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.na { color: var(--faint); font-size: var(--fs-small); }
a { color: var(--lake); }
:focus-visible { outline: 2px solid var(--lake); outline-offset: 2px; border-radius: 4px; }
h1, h2, h3 { color: var(--ink); }
h1, h2 { font-family: var(--serif); font-weight: 700; }
h3 { font-weight: 700; }
p { margin: 0 0 1em; }

/* ---------- top bar ---------- */
.topbar { position: sticky; top: 0; z-index: 30; background: rgba(255, 255, 255, 0.95); backdrop-filter: blur(8px); border-bottom: 1px solid var(--rule); }
.topbar .wrap { display: flex; align-items: center; justify-content: space-between; gap: 24px; height: 60px; }
.brand { font-weight: 700; font-size: 17px; color: var(--ink); text-decoration: none; white-space: nowrap; }
.brand .fig { font-weight: 600; margin-right: 8px; }
.topnav { display: flex; gap: 4px; max-width: 100%; overflow-x: auto; scrollbar-width: none; }
.topnav a { padding: 6px 12px; font-size: 16px; color: var(--muted); text-decoration: none; border-radius: 6px; white-space: nowrap; }
.topnav a:hover { color: var(--ink); background: var(--tint); }
.topnav a[aria-current="true"] { color: var(--ink); background: var(--lake-wash); }

/* ---------- hero ---------- */
.hero { padding-top: 64px; }
.hero h1 { margin: 0; max-width: 20em; font-size: clamp(2rem, 3.2vw, 2.75rem); line-height: 1.4; letter-spacing: 0.01em; }
.hero-lede { margin: 24px 0 0; max-width: 44em; font-size: 18px; line-height: 1.85; color: var(--muted); }
.meta { display: grid; grid-template-columns: 1.6fr 1.3fr 1.3fr 1.1fr; gap: 0 36px; margin: 36px 0 0; padding: 18px 0; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); }
.meta dt { font-size: var(--fs-small); color: var(--faint); }
.meta dd { margin: 2px 0 0; font-size: 16px; line-height: 1.65; }

.board { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 48px; margin-top: 44px; align-items: start; }
.board-fig { margin: 0; min-width: 0; }
.board-notes { min-width: 0; }
.board-cap { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px 28px; margin-bottom: 14px; }
.cap-t { font-size: 16px; color: var(--ink); }
.legend { display: inline-flex; flex-wrap: wrap; gap: 4px 18px; font-size: var(--fs-small); color: var(--muted); }
.legend > span { display: inline-flex; align-items: center; gap: 7px; }
.graticule {
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 14px 20px 10px;
  background-color: var(--paper);
  background-image: linear-gradient(var(--grid) 1px, transparent 1px), linear-gradient(90deg, var(--grid) 1px, transparent 1px);
  background-size: 24px 24px;
  background-position: -1px -1px;
}
.board-hint { margin: 12px 0 0; font-size: var(--fs-small); color: var(--muted); }
.board-notes h3 { margin: 0 0 8px; font-size: 18px; }
.board-notes p { margin: 0 0 16px; padding-top: 12px; border-top: 1px solid var(--rule); font-size: 16px; line-height: 1.75; color: var(--muted); }
.board-notes b { display: block; color: var(--ink); font-size: 17px; }

/* run matrix */
.runs-scroll { overflow-x: auto; }
.runs { width: 100%; min-width: 680px; border-collapse: separate; border-spacing: 0; }
.runs th, .runs td { padding: 5px 6px; text-align: center; vertical-align: middle; }
.runs .rh { text-align: left; font-weight: 400; padding-left: 0; }
.runs thead th { padding-bottom: 12px; }
.gh-n { display: block; font-family: var(--serif); font-size: 19px; font-weight: 700; margin-bottom: 4px; }
.runs .best { background: rgba(29, 92, 143, 0.07); }
.runs thead .best { border-radius: 6px 6px 0 0; }
.runs tfoot tr:last-child .best { border-radius: 0 0 6px 6px; }
.grp th { text-align: left; padding: 16px 0 6px; font-size: var(--fs-small); font-weight: 400; color: var(--muted); }
.grp b { margin-right: 12px; font-size: 16px; }
.grp-train b { color: var(--lake); }
.grp-held b { color: var(--moss); }
.c-no { display: inline-grid; place-items: center; width: 26px; height: 26px; margin-right: 12px; border-radius: 50%; border: 1px solid var(--rule); background: var(--paper); font-family: var(--fig); font-size: var(--fs-small); color: var(--muted); flex: none; }
.rh-in { display: flex; align-items: center; }
.c-name { font-weight: 700; font-size: 17px; white-space: nowrap; }
.cell {
  display: inline-flex; align-items: center; gap: 12px;
  padding: 10px 14px; border: 1px solid transparent; border-radius: 8px;
  background: var(--paper); cursor: pointer; font: inherit; color: inherit;
  transition: border-color 140ms ease, background-color 140ms ease;
}
.cell:hover { border-color: var(--lake); }
.linked .cell[aria-current="true"] { border-color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink); }
.pips { display: inline-flex; gap: 6px; }
.pip { display: inline-block; width: 15px; height: 15px; border-radius: 50%; flex: none; }
.pip.ok.train { background: var(--lake); }
.pip.ok.heldout { background: var(--moss); }
.pip.no { box-shadow: inset 0 0 0 2px var(--signal); background: var(--paper); }
.cell .pip { animation: pip-in 420ms cubic-bezier(0.2, 0.8, 0.2, 1) both; animation-delay: var(--d, 0ms); }
@keyframes pip-in { from { transform: scale(0.2); opacity: 0; } }
.cnt { font-family: var(--fig); font-size: 16px; color: var(--muted); min-width: 2.2em; text-align: left; }
.cnt.full { color: var(--ink); font-weight: 600; }
.cnt.zero { color: var(--signal); }
.runs tfoot th, .runs tfoot td { padding-top: 7px; padding-bottom: 7px; font-size: 16px; }
.runs tfoot tr:first-child th, .runs tfoot tr:first-child td { border-top: 1px solid var(--rule); padding-top: 14px; }
.runs tfoot th { color: var(--muted); }
.runs tfoot .fig { font-size: 18px; }

.tag { display: inline-block; padding: 0 10px; border-radius: 999px; font-size: var(--fs-small); line-height: 26px; white-space: nowrap; background: var(--tint); color: var(--muted); font-weight: 400; font-family: var(--sans); }
.tag-acc { background: var(--moss-wash); color: var(--moss); }
.tag-best { background: var(--lake); color: #FFFFFF; }
.tag-rej { background: var(--signal-wash); color: var(--signal); }

/* tooltip */
.tip { position: fixed; z-index: 50; width: 360px; padding: 14px 16px; border-radius: 8px; background: var(--ink); color: #F1F5F8; font-size: var(--fs-small); line-height: 1.65; pointer-events: none; opacity: 0; transition: opacity 120ms ease; box-shadow: 0 8px 24px rgba(21, 32, 43, 0.18); }
.tip.on { opacity: 1; }
.tip h4 { margin: 0 0 8px; font-size: 16px; font-weight: 700; color: #FFFFFF; }
.tip ul { margin: 0; padding: 0; list-style: none; }
.tip li { display: grid; grid-template-columns: 16px 36px 1fr; gap: 8px; align-items: center; }
.tip .pip { width: 12px; height: 12px; }
.tip .pip.no { box-shadow: inset 0 0 0 2px #F08A82; background: transparent; }
.tip .pip.ok.train { background: #7FB3DF; }
.tip .pip.ok.heldout { background: #8BC584; }
.tip .fig { color: #C3CFD8; }

/* ---------- sections ---------- */
.sec { padding-top: 104px; }
.sec h2 { margin: 0 0 12px; font-size: 30px; line-height: 1.4; }
.lede { max-width: 44em; color: var(--muted); font-size: 17.5px; margin-bottom: 36px; }
.sec h3 { font-size: 19px; line-height: 1.5; margin: 0 0 10px; }
.sub { margin: 44px 0 12px !important; }
.cap { font-size: var(--fs-small); color: var(--muted); margin: -4px 0 14px; max-width: 60em; }
.table-scroll { overflow-x: auto; }

/* why */
.why-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 64px; }
.why-grid p { max-width: 36em; }
.dv, .abl { margin: 22px 0 0; padding: 20px 22px; background: var(--tint); border-radius: 8px; }
.dv figcaption, .abl figcaption { font-size: var(--fs-small); color: var(--muted); margin-bottom: 16px; }
.dv-row { display: grid; grid-template-columns: 190px 1fr; gap: 14px; align-items: center; margin-bottom: 14px; }
.dv-row:last-child { margin-bottom: 0; }
.dv-l { font-size: 16px; font-weight: 700; line-height: 1.4; }
.dv-track { display: grid; grid-template-columns: 1fr 1fr; height: 34px; }
.dv-neg, .dv-pos { position: relative; display: flex; align-items: center; }
.dv-neg { justify-content: flex-end; border-right: 2px solid var(--ink); }
.dv-neg i, .dv-pos i { display: block; height: 24px; }
.dv-neg i { background: var(--signal); border-radius: 3px 0 0 3px; }
.dv-pos i { background: var(--lake); border-radius: 0 3px 3px 0; }
.dv-neg b, .dv-pos b { position: absolute; font-family: var(--fig); font-size: 17px; white-space: nowrap; }
.dv-pos b { left: calc(42.5% + 10px); color: var(--lake); }
.dv-neg b { right: calc(49.2% + 10px); color: var(--signal); }
.abl-row { display: grid; grid-template-columns: 1fr auto 44px; gap: 16px; align-items: center; padding: 8px 0; border-top: 1px solid var(--rule); font-size: 16px; }
.abl-row:first-of-type { border-top: 0; }
.abl-row .fig { text-align: right; color: var(--muted); font-size: 17px; }
.abl-row .pip { width: 15px; height: 15px; }
.abl-row.win .abl-l, .abl-row.win .fig { font-weight: 700; color: var(--lake); }
.approach { margin-top: 44px; padding-top: 22px; border-top: 1px solid var(--rule); }
.approach p { max-width: 46em; }

/* cases */
.group { margin: 32px 0 6px !important; font-size: 17px !important; }
.group-train { color: var(--lake); }
.group-held { color: var(--moss); }
.case-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0 44px; }
.case { padding: 20px 0 8px; border-top: 2px solid var(--ink); }
.case h3 { display: flex; align-items: flex-start; }
.case h3 .c-no { margin-top: 1px; }
.case p { font-size: 16.5px; }
.case dl { margin: 0; font-size: 16px; line-height: 1.75; }
.case dl div { display: grid; grid-template-columns: 40px 1fr; gap: 8px; margin-bottom: 12px; }
.case dt { color: var(--faint); }
.case dd { margin: 0; color: var(--muted); }
.case .trap dt { color: var(--signal); font-weight: 700; }
.case .trap dd { color: var(--ink); }

/* gates */
.gates { list-style: none; margin: 0 0 52px; padding: 0; display: grid; grid-template-columns: 0.85fr 1fr 1fr 1.25fr 0.95fr; }
.gates li { position: relative; padding: 16px 24px 16px 18px; border-top: 2px solid var(--ink); font-size: var(--fs-small); line-height: 1.7; color: var(--muted); }
.gates li + li::before { content: ""; position: absolute; top: -7px; left: -6px; width: 10px; height: 10px; border-top: 2px solid var(--ink); border-right: 2px solid var(--ink); transform: rotate(45deg); background: var(--paper); }
.gates b { display: block; margin-bottom: 6px; font-size: 17px; color: var(--ink); }
.gates .gate-end { border-top-style: dashed; border-top-color: var(--faint); }
.gate-n { display: inline-grid; place-items: center; width: 24px; height: 24px; margin-right: 8px; border-radius: 50%; background: var(--ink); color: #FFFFFF; font-family: var(--fig); font-size: var(--fs-small); vertical-align: 1px; }

/* generation timeline */
.gens { list-style: none; margin: 0; padding: 0; }
.gen { position: relative; display: grid; grid-template-columns: 160px minmax(0, 1fr) 210px; gap: 36px; padding: 28px 16px 28px 0; border-top: 1px solid var(--rule); }
.gen:last-child { border-bottom: 1px solid var(--rule); }
.gen-rail { display: flex; flex-direction: column; align-items: flex-start; gap: 10px; }
.gen-n { font-family: var(--serif); font-size: 28px; line-height: 1.1; font-weight: 700; }
.kept { margin: 0; font-size: var(--fs-small); color: var(--lake); }
.gen-rej .gen-n { color: var(--signal); }
.gen-body h3 { font-size: 20px !important; }
.gen-body p { max-width: 42em; color: var(--muted); font-size: 16.5px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 0; padding: 0; list-style: none; }
.chips li { display: inline-flex; align-items: center; gap: 8px; padding: 3px 12px 3px 10px; border: 1px solid var(--rule); border-radius: 6px; font-size: var(--fs-small); color: var(--muted); }
.chips code { font-family: var(--mono); font-size: var(--fs-small); color: var(--ink); }
.chips b { font-weight: 400; color: var(--ink); }
.chips .none { border-style: dashed; }
.gen-body p.plain { margin-bottom: 10px; color: var(--ink); font-size: var(--fs-body); }
.gen-body p.plain b { color: var(--lake); }

/* plain-language tool notes */
.tools { border-bottom: 1px solid var(--rule); }
.tool { display: grid; grid-template-columns: 160px minmax(0, 1fr); gap: 36px; padding: 26px 0; border-top: 1px solid var(--rule); }
.tool-h h4 { display: flex; flex-direction: column; gap: 2px; margin: 0; font-size: 16px; }
.tool-h .tool-t { font-family: var(--serif); font-size: 20px; line-height: 1.45; }
.tool-h code { font-family: var(--mono); font-size: var(--fs-small); font-weight: 400; color: var(--muted); }
.tool-h p { margin: 10px 0 0; font-size: var(--fs-small); line-height: 1.6; color: var(--muted); }
.tool-h p span { display: block; }
.tool-b { min-width: 0; max-width: 48em; }
.tool-b > p { margin: 0 0 12px; }
.tool-facts { margin: 0; }
.tool-facts div, .vers li { display: grid; grid-template-columns: 6.5em minmax(0, 1fr); gap: 16px; }
.tool-facts div { padding: 6px 0; }
.tool-facts dt { font-size: 16px; font-weight: 700; }
.tool-facts dd, .vers p { margin: 0; font-size: 16.5px; color: var(--muted); }
.vers { margin: 10px 0 0; padding: 0; list-style: none; }
.vers li { padding: 12px 0; border-top: 1px dashed var(--rule); }
.vers .ver { display: flex; flex-direction: column; font-weight: 700; line-height: 1.5; }
.vers .ver small { font-size: var(--fs-small); font-weight: 400; color: var(--muted); }
.vers .ver small.rej { color: var(--signal); }
.gen-stats { margin: 0; display: grid; gap: 10px; align-content: start; }
.gen-stats div { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px dotted var(--rule); padding-bottom: 6px; }
.gen-stats dt { font-size: var(--fs-small); color: var(--muted); }
.gen-stats dd { margin: 0; }
.gen-stats .fig { font-size: 20px; }
.gen:has(.tag-best) { background: linear-gradient(90deg, var(--lake-wash), rgba(234, 242, 249, 0) 70%); }

/* metrics */
.metrics { width: 100%; border-collapse: collapse; font-size: 16px; min-width: 960px; }
.metrics th, .metrics td { padding: 12px 14px; text-align: left; border-bottom: 1px solid var(--rule); white-space: nowrap; vertical-align: middle; }
.metrics thead th { font-weight: 400; color: var(--muted); font-size: var(--fs-small); line-height: 1.45; border-bottom: 2px solid var(--ink); vertical-align: bottom; }
.metrics tbody th { font-family: var(--serif); font-weight: 700; font-size: 17px; }
.metrics .pct { margin-left: 8px; color: var(--muted); font-size: var(--fs-small); font-family: var(--fig); }
.metrics tr.best { background: var(--lake-wash); }
.metrics .fig { font-size: 17px; }
.barcell { min-width: 170px; }
.barcell .bar { display: block; height: 6px; margin-top: 4px; background: var(--faint); border-radius: 3px; opacity: 0.5; }

/* inspector */
.controls { display: flex; flex-wrap: wrap; gap: 16px 40px; margin-bottom: 32px; }
.ctl { display: flex; align-items: center; gap: 14px; }
.ctl-l { font-size: 16px; color: var(--muted); white-space: nowrap; }
.seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--rule); border-radius: 8px; padding: 3px; gap: 2px; background: var(--paper); }
.seg button { appearance: none; border: 0; background: transparent; padding: 7px 14px; border-radius: 6px; font: inherit; font-size: 16px; color: var(--muted); cursor: pointer; display: inline-flex; align-items: baseline; gap: 8px; }
.seg button small { font-size: var(--fs-small); color: var(--faint); }
.seg button small.rej { color: var(--signal); }
.seg button:hover { color: var(--ink); background: var(--tint); }
.seg button[aria-pressed="true"] { background: var(--ink); color: #FFFFFF; }
.seg button[aria-pressed="true"] small { color: #C9D3DB; }

.insp-head { padding: 22px 0 6px; border-top: 2px solid var(--ink); }
.insp-head h3 { font-size: 23px !important; font-family: var(--serif); display: flex; align-items: center; flex-wrap: wrap; gap: 6px 14px; }
.insp-head p { max-width: 52em; font-size: 17px; color: var(--muted); margin-bottom: 8px; }
.insp-head .trap-line b { color: var(--signal); margin-right: 8px; }
.split-tag { font-family: var(--sans); font-size: var(--fs-small); font-weight: 400; padding: 0 10px; border-radius: 999px; line-height: 26px; }
.split-tag.train { background: var(--lake-wash); color: var(--lake); }
.split-tag.heldout { background: var(--moss-wash); color: var(--moss); }

.cols { display: grid; grid-template-columns: repeat(var(--n, 2), minmax(0, 1fr)); gap: 36px; }
.run-col { padding-top: 20px; }
.run-col h4 { margin: 0 0 12px; font-size: 18px; display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; }
.run-col h4 .role { font-weight: 400; font-size: 16px; color: var(--muted); }
.picker { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.picker button { appearance: none; display: inline-flex; align-items: center; gap: 10px; padding: 7px 14px 7px 12px; border: 1px solid var(--rule); border-radius: 8px; background: var(--paper); font: inherit; font-size: var(--fs-small); color: var(--muted); cursor: pointer; text-align: left; }
.picker button .fig { color: var(--ink); font-size: 16px; }
.picker button:hover { border-color: var(--lake); }
.picker button[aria-pressed="true"] { border-color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink); color: var(--ink); }
.run-stats { display: flex; flex-wrap: wrap; gap: 6px 24px; margin: 0; font-size: var(--fs-small); color: var(--muted); }
.run-stats div { display: flex; gap: 8px; align-items: baseline; }
.run-stats dd { margin: 0; color: var(--ink); font-size: 16px; }
.run-stats .fig { font-size: 17px; }
.empty { padding: 18px; border: 1px dashed var(--rule); border-radius: 8px; color: var(--muted); font-size: 16px; margin: 0; }

.answers { width: 100%; border-collapse: collapse; font-size: 16px; min-width: 600px; }
.answers th, .answers td { padding: 12px 14px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--rule); }
.answers thead th { font-weight: 400; font-size: var(--fs-small); color: var(--muted); border-bottom: 2px solid var(--ink); }
.answers tbody th { font-weight: 400; }
.answers .truth { background: var(--tint); }
.v { display: flex; gap: 10px; align-items: baseline; white-space: nowrap; }
.v .fl { color: var(--muted); font-size: var(--fs-small); min-width: 4.5em; }
.v .num { font-family: var(--fig); font-size: 17px; font-variant-numeric: tabular-nums; }
.v .mk { font-size: 16px; font-weight: 700; }
.v.ok .mk { color: var(--moss); }
.v.no .num, .v.no .mk { color: var(--signal); }

.trace-cap { font-size: var(--fs-small); color: var(--muted); margin: 0 0 10px; }
.steps { list-style: none; margin: 0; padding: 0; max-height: 480px; overflow: auto; border: 1px solid var(--rule); border-radius: 8px; }
.steps li { display: grid; grid-template-columns: 34px 1fr; gap: 12px; padding: 10px 14px; border-bottom: 1px solid var(--rule); }
.steps li:last-child { border-bottom: 0; }
.steps .st-n { font-family: var(--fig); color: var(--muted); font-size: var(--fs-small); padding-top: 1px; }
.steps .st-meta { display: block; font-size: var(--fs-small); color: var(--muted); }
.steps .st-meta .rc { color: var(--signal); font-weight: 700; margin-left: 10px; }
.steps code, .steps summary { font-family: var(--mono); font-size: var(--fs-code); line-height: 1.65; color: var(--ink); word-break: break-all; }
.steps details summary { cursor: pointer; }
.steps details pre { margin: 8px 0 0; padding: 10px 12px; background: var(--tint); border-radius: 6px; font-family: var(--mono); font-size: var(--fs-code); line-height: 1.6; white-space: pre-wrap; word-break: break-all; max-height: 320px; overflow: auto; }
.steps .more { display: block; color: var(--muted); font-size: var(--fs-small); grid-column: 1 / -1; }
.reply { margin: 0; padding: 16px 18px; border-left: 3px solid var(--rule); background: var(--tint); border-radius: 0 8px 8px 0; font-size: 16px; line-height: 1.75; white-space: pre-wrap; word-break: break-word; max-height: 380px; overflow: auto; color: var(--ink); }

.code-block { margin-top: 60px; padding-top: 4px; border-top: 2px solid var(--ink); }
.tabs { display: flex; flex-wrap: wrap; gap: 4px 24px; border-bottom: 1px solid var(--rule); }
.tabs button { appearance: none; border: 0; background: transparent; padding: 10px 0; margin-bottom: -1px; border-bottom: 2px solid transparent; font: inherit; font-size: 16px; color: var(--muted); cursor: pointer; }
.tabs button code { font-family: var(--mono); font-size: var(--fs-small); }
.tabs button:hover { color: var(--ink); }
.tabs button[aria-selected="true"] { color: var(--ink); border-bottom-color: var(--ink); font-weight: 700; }
.code-note { margin: 0; padding: 12px max(18px, calc(100% - 62em)) 12px 18px; border: 1px solid var(--rule); border-top: 0; background: var(--lake-wash); font-size: 16px; line-height: 1.75; }
.code-note b { margin-right: 10px; }
.code { margin: 0; padding: 16px 0; max-height: 600px; overflow: auto; font-family: var(--mono); font-size: var(--fs-code); line-height: 1.65; background: #FAFBFC; border: 1px solid var(--rule); border-top: 0; border-radius: 0 0 8px 8px; }
.code .ln { display: block; padding: 0 18px; white-space: pre-wrap; word-break: break-word; min-height: 1.65em; }
.code .add { background: #E9F4E6; color: #24561F; }
.code .del { background: #FBEAE8; color: #8E241E; }
.code .hunk { color: var(--lake); background: var(--lake-wash); margin-top: 6px; }
.code .file { color: var(--ink); font-weight: 700; background: var(--tint); margin-top: 12px; }
.code .msg { color: var(--muted); font-family: var(--sans); font-size: 16px; }

/* ask */
.qa-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 64px; }
.qa { padding-top: 18px; border-top: 1px solid var(--rule); }
.qa p { font-size: 16.5px; color: var(--muted); max-width: 36em; }
.ask { margin-top: 44px; padding: 30px 36px; border-radius: 10px; background: var(--lake-wash); }
.ask h3 { font-family: var(--serif); font-size: 22px !important; margin-bottom: 14px !important; }
.ask ol { margin: 0; padding-left: 1.4em; max-width: 52em; }
.ask li { margin-bottom: 14px; padding-left: 4px; }
.ask li:last-child { margin-bottom: 0; }

.foot { margin-top: 104px; padding: 26px 0 52px; border-top: 1px solid var(--rule); font-size: var(--fs-small); color: var(--muted); }

/* ---------- responsive ---------- */
@media (max-width: 1100px) {
  .board { grid-template-columns: 1fr; gap: 20px; }
  .board-notes { display: grid; grid-template-columns: 1fr 1fr; gap: 0 36px; }
  .board-notes h3 { grid-column: 1 / -1; }
  .case-grid { grid-template-columns: 1fr 1fr; }
  .gates { grid-template-columns: 1fr 1fr 1fr; row-gap: 18px; }
  .gates .gate-end { display: none; }
  .gen { grid-template-columns: 130px minmax(0, 1fr); }
  .tool { grid-template-columns: 130px minmax(0, 1fr); gap: 28px; }
  .gen-stats { grid-column: 2; grid-template-columns: repeat(3, auto); justify-content: start; gap: 28px; }
  .gen-stats div { border: 0; gap: 10px; }
  .meta { grid-template-columns: 1fr 1fr; gap: 14px 28px; }
}
@media (max-width: 760px) {
  .wrap { padding: 0 20px; }
  .topbar .wrap { height: auto; padding-top: 8px; padding-bottom: 8px; flex-direction: column; align-items: flex-start; gap: 4px; }
  .hero { padding-top: 40px; }
  .board-notes, .why-grid, .qa-grid, .case-grid { grid-template-columns: 1fr; }
  .why-grid { gap: 44px; }
  .dv { padding: 16px 14px; }
  .dv-row { grid-template-columns: 104px 1fr; gap: 8px; }
  .gates { grid-template-columns: 1fr; }
  .gates li + li::before { display: none; }
  .gen { grid-template-columns: 1fr; gap: 12px; padding-right: 0; }
  .tool { grid-template-columns: 1fr; gap: 10px; }
  .tool-facts div, .vers li { grid-template-columns: 1fr; gap: 2px; }
  .gen-rail { flex-direction: row; align-items: center; }
  .gen-stats { grid-column: 1; grid-template-columns: repeat(3, auto); }
  .cols { grid-template-columns: 1fr !important; }
  .ctl { flex-direction: column; align-items: flex-start; gap: 6px; }
  .answers { min-width: 0; }
  .answers th, .answers td { padding: 10px 6px; }
  .sec { padding-top: 76px; }
  .ask { padding: 24px 20px; }
  .graticule { padding: 8px 8px 4px; }
  .runs { min-width: 0; }
  .runs th, .runs td { padding: 3px 2px; }
  .runs .rh { width: 1%; white-space: nowrap; padding-right: 6px; }
  .rh-in .c-no { width: 22px; height: 22px; margin-right: 6px; }
  .c-name { font-size: 15px; }
  .gh-n { font-size: 15px; }
  .runs .tag { padding: 0 6px; line-height: 22px; white-space: normal; }
  .cell { padding: 6px 5px; gap: 0; }
  .cell .cnt { display: none; }
  .pips { gap: 3px; }
  .cell .pip { width: 11px; height: 11px; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
@media print {
  .topbar, .controls, .board-hint { display: none; }
  .sec { padding-top: 48px; }
  .steps, .reply, .code { max-height: none; }
}
"""

JS = r"""
const D = __DATA__;
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const S = { gen: D.best, cas: D.caseOrder[0], att: {}, file: "diff" };
const genName = (g) => `第 ${D.gens[g].n} 代`;
const split = (c) => D.cases[c].split;
const pip = (r, sp) => `<i class="pip ${r.pass ? "ok " + sp : "no"}"></i>`;

function attIndex(g, c) {
  const k = g + "|" + c;
  if (k in S.att) return S.att[k];
  const cp = D.gens[g].cases[c];
  return cp && cp.ran ? cp.def : -1;
}

function genTag(g) {
  const G = D.gens[g];
  if (G.n === 0) return "基线";
  if (!G.accepted) return "拒收";
  return g === D.best ? "最优" : "采纳";
}

function genRole(g) {
  const G = D.gens[g];
  if (G.n === 0) return "基线";
  if (!G.accepted) return "被拒收的候选版本";
  return g === D.best ? "最终保留版本" : "已采纳";
}

/* ---------- controls ---------- */
function renderControls() {
  $("#ctl-gen").innerHTML = D.genOrder.map((g) =>
    `<button type="button" data-gen="${g}" aria-pressed="${g === S.gen}">${genName(g)}<small class="${D.gens[g].accepted ? "" : "rej"}">${genTag(g)}</small></button>`
  ).join("");
  $("#ctl-case").innerHTML = D.caseOrder.map((c) => {
    const C = D.cases[c];
    return `<button type="button" data-case="${c}" aria-pressed="${c === S.cas}">${C.no}　${esc(C.name)}<small>${C.split === "train" ? "训练集" : "盲测集"}</small></button>`;
  }).join("");
}

/* ---------- inspector ---------- */
function shownGens() {
  return S.gen === D.genOrder[0] ? [S.gen] : [D.genOrder[0], S.gen];
}

function renderHead() {
  const C = D.cases[S.cas];
  $("#insp-head").innerHTML =
    `<h3>案例 ${C.no}　${esc(C.title)}<span class="split-tag ${C.split}">${C.split === "train" ? "训练集" : "盲测集"}</span></h3>` +
    `<p>${esc(C.meaning)}</p><p class="trap-line"><b>陷阱</b>${esc(C.trap)}</p>`;
}

function renderRuns() {
  const gens = shownGens();
  const box = $("#insp-runs");
  box.style.setProperty("--n", gens.length);
  box.innerHTML = gens.map((g) => {
    const cp = D.gens[g].cases[S.cas];
    if (!cp.ran) {
      return `<div class="run-col"><h4>${genName(g)}<span class="role">${genRole(g)}</span></h4>` +
        `<p class="empty">该代被防退化门禁拒收，未在盲测集上运行。</p></div>`;
    }
    const ai = attIndex(g, S.cas);
    const r = cp.runs[ai];
    const picker = cp.runs.map((x, i) =>
      `<button type="button" data-pick="${g}|${i}" aria-pressed="${i === ai}">${pip(x, split(S.cas))}<span><span class="fig">${x.id}</span>　${esc(x.label_cn)}</span></button>`
    ).join("");
    const stats = [
      ["命中", r.n != null ? `<span class="fig">${r.n_ok}/${r.n}</span> 个值` : "未生成答案"],
      ["交互轮数", `<span class="fig">${r.turns ?? "—"}</span>`],
      ["耗时", `<span class="fig">${r.seconds ?? "—"}</span> 秒`],
      ["成本", `<span class="fig">¥${r.cost != null ? r.cost.toFixed(4) : "—"}</span>`],
      ["结束方式", esc(r.term || "—")],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
    return `<div class="run-col"><h4>${genName(g)}<span class="role">${genRole(g)}，3 次中通过 ${cp.passed} 次</span></h4>` +
      `<div class="picker" role="group" aria-label="${genName(g)}的 3 次运行">${picker}</div><dl class="run-stats">${stats}</dl></div>`;
  }).join("");
}

function valueCell(lines, withMark) {
  return lines.map((l) => {
    const cls = withMark ? (l.ok ? "ok" : "no") : "";
    const mk = withMark ? `<span class="mk" aria-label="${l.ok ? "在容差内" : "超出容差"}">${l.ok ? "✓" : "✗"}</span>` : "";
    return `<div class="v ${cls}">${l.f ? `<span class="fl">${esc(l.f)}</span>` : ""}<span class="num">${esc(l.t)}</span>${mk}</div>`;
  }).join("");
}

function renderAnswers() {
  const C = D.cases[S.cas];
  const gens = shownGens().filter((g) => D.gens[g].cases[S.cas].ran);
  const head = `<thead><tr><th scope="col">空间单元</th><th scope="col" class="truth">离线真值</th>` +
    gens.map((g) => {
      const r = D.gens[g].cases[S.cas].runs[attIndex(g, S.cas)];
      return `<th scope="col">${genName(g)}　<span class="fig">${r.id}</span></th>`;
    }).join("") + `</tr></thead>`;
  const body = C.samples.map((s, i) => {
    const cells = gens.map((g) => {
      const r = D.gens[g].cases[S.cas].runs[attIndex(g, S.cas)];
      if (!r.samples) return `<td><span class="na">未生成答案</span></td>`;
      return `<td>${valueCell(r.samples[i], true)}</td>`;
    }).join("");
    return `<tr><th scope="row">${esc(s.label)}</th><td class="truth">${valueCell(s.truth, false)}</td>${cells}</tr>`;
  }).join("");
  $("#insp-answers").innerHTML = head + `<tbody>${body}</tbody>`;
  $("#insp-tol").textContent = `判定标准：${C.tol}。表中列出 4 个代表性单元；全部 ${C.n_units.toLocaleString("en-US")} 个单元的命中数见上方“命中”一项。`;
}

function renderTraces() {
  const gens = shownGens();
  const tb = $("#insp-traces");
  const rb = $("#insp-replies");
  tb.style.setProperty("--n", gens.length);
  rb.style.setProperty("--n", gens.length);
  tb.innerHTML = gens.map((g) => {
    const cp = D.gens[g].cases[S.cas];
    if (!cp.ran) return `<div><p class="empty">无运行记录。</p></div>`;
    const r = cp.runs[attIndex(g, S.cas)];
    const items = r.steps.map((s) => {
      const memKill = [-15, -9, 137, 143].includes(s.rc);
      const rc = s.rc && s.rc !== 0 ? `<span class="rc">${memKill ? "超出 4 GB 内存上限被终止" : "退出码 " + s.rc}</span>` : "";
      const meta = `<span class="st-meta">${s.sec != null ? s.sec + " 秒" : ""}${rc}</span>`;
      const cmd = s.full
        ? `<details><summary>${esc(s.head)}</summary><pre>${esc(s.full)}</pre></details>`
        : `<code>${esc(s.head)}</code>`;
      return `<li><span class="st-n">${String(s.s).padStart(2, "0")}</span><div>${meta}${cmd}</div></li>`;
    }).join("");
    const more = r.more ? `<li><span class="more">其后另有 ${r.more} 步，未列出。</span></li>` : "";
    const empty = r.steps.length ? "" : `<li><span class="more">无命令记录。</span></li>`;
    return `<div><p class="trace-cap">${genName(g)}　${r.id}，共 ${r.steps.length + r.more} 步。点击多行命令可展开全文。</p><ol class="steps">${items}${more}${empty}</ol></div>`;
  }).join("");
  rb.innerHTML = gens.map((g) => {
    const cp = D.gens[g].cases[S.cas];
    if (!cp.ran) return `<div></div>`;
    const r = cp.runs[attIndex(g, S.cas)];
    return `<div><p class="trace-cap">${genName(g)}　${r.id}</p><blockquote class="reply">${esc(r.reply || "（未留下说明）")}</blockquote></div>`;
  }).join("");
}

/* ---------- code viewer ---------- */
function formatDiff(txt) {
  return txt.split("\n").map((line) => {
    let cls = "";
    if (/^(\+\+\+|---) \S+\/\S+$/.test(line)) cls = "file";
    else if (line.startsWith("@@")) cls = "hunk";
    else if (line.startsWith("+")) cls = "add";
    else if (line.startsWith("-")) cls = "del";
    return `<span class="ln ${cls}">${esc(line)}</span>`;
  }).join("");
}

function renderCode() {
  const G = D.gens[S.gen];
  const parent = G.parent_n != null ? `第 ${G.parent_n} 代` : "";
  $("#code-title").textContent = `${genName(S.gen)}的工具与规则` + (G.accepted ? "" : "（被拒收的候选版本）");
  const tabs = [{ id: "diff", label: parent ? `相对${parent}的修改` : "修改" }, { id: "rules", label: "核验规则" }];
  Object.keys(G.tools).forEach((t) => tabs.push({ id: "tool:" + t, label: `<code>${esc(t)}</code>` }));
  if (!tabs.some((t) => t.id === S.file)) S.file = "diff";
  $("#code-tabs").innerHTML = tabs.map((t) =>
    `<button type="button" role="tab" data-file="${t.id}" aria-selected="${t.id === S.file}">${t.label}</button>`
  ).join("");
  const note = $("#code-note");
  const pn = (G.plain || {})[S.file];
  note.hidden = !pn;
  note.innerHTML = pn ? `<b>${esc(pn[0])}</b>${esc(pn[1])}` : "";
  const box = $("#code-box");
  if (S.file === "diff") {
    box.innerHTML = G.diff && G.diff.trim()
      ? formatDiff(G.diff)
      : `<span class="ln msg">第 0 代为初始基线，无修改。</span>`;
  } else if (S.file === "rules") {
    box.innerHTML = G.rules.trim()
      ? G.rules.split("\n").map((l) => `<span class="ln">${esc(l)}</span>`).join("")
      : `<span class="ln msg">第 0 代无附加规则，仅有约 120 词的极简环境说明。</span>`;
  } else {
    const src = G.tools[S.file.slice(5)] || "";
    box.innerHTML = src.split("\n").map((l) => `<span class="ln">${esc(l)}</span>`).join("");
  }
  box.scrollTop = 0;
}

/* ---------- link with the run matrix ---------- */
function syncMatrix() {
  document.querySelectorAll(".cell").forEach((b) => {
    const on = b.dataset.case === S.cas && (b.dataset.gen === S.gen || b.dataset.gen === D.genOrder[0]);
    if (on) b.setAttribute("aria-current", "true");
    else b.removeAttribute("aria-current");
  });
}

function renderInspector() {
  renderControls();
  renderHead();
  renderRuns();
  renderAnswers();
  renderTraces();
  renderCode();
  syncMatrix();
}

document.addEventListener("click", (ev) => {
  const t = ev.target.closest("button");
  if (!t) return;
  if (t.closest("#inspect") || t.classList.contains("cell")) document.body.classList.add("linked");
  if (t.dataset.gen && t.closest("#ctl-gen")) { S.gen = t.dataset.gen; renderInspector(); return; }
  if (t.dataset.case && t.closest("#ctl-case")) { S.cas = t.dataset.case; renderInspector(); return; }
  if (t.dataset.pick) {
    const [g, i] = t.dataset.pick.split("|");
    S.att[g + "|" + S.cas] = Number(i);
    renderRuns(); renderAnswers(); renderTraces();
    const again = document.querySelector(`[data-pick="${t.dataset.pick}"]`);
    if (again) again.focus();
    return;
  }
  if (t.dataset.file) { S.file = t.dataset.file; renderCode(); const b = document.querySelector(`[data-file="${S.file}"]`); if (b) b.focus(); return; }
  if (t.classList.contains("cell")) {
    // The baseline column is always shown next to the selected generation, so a click on a
    // baseline cell keeps the current comparison and only switches the case.
    if (t.dataset.gen !== D.genOrder[0]) S.gen = t.dataset.gen;
    S.cas = t.dataset.case;
    hideTip();
    renderInspector();
    const h = $("#insp-title");
    h.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    h.focus({ preventScroll: true });
  }
});

/* code tabs: arrow-key navigation */
$("#code-tabs").addEventListener("keydown", (ev) => {
  if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
  const btns = [...document.querySelectorAll("#code-tabs button")];
  const i = btns.findIndex((b) => b.dataset.file === S.file);
  const n = btns[(i + (ev.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
  S.file = n.dataset.file; renderCode();
  const b = document.querySelector(`[data-file="${S.file}"]`); if (b) b.focus();
});

/* ---------- tooltip on matrix cells ---------- */
const tip = document.createElement("div");
tip.className = "tip";
tip.setAttribute("role", "tooltip");
tip.id = "cell-tip";
document.body.appendChild(tip);

function showTip(btn) {
  const g = btn.dataset.gen, c = btn.dataset.case;
  const cp = D.gens[g].cases[c];
  const C = D.cases[c];
  const rows = cp.runs.map((r) =>
    `<li>${pip(r, C.split)}<span class="fig">${r.id}</span><span>${esc(r.label_cn)}</span></li>`
  ).join("");
  tip.innerHTML = `<h4>${genName(g)}，案例 ${C.no}（${esc(C.name)}）：通过 ${cp.passed}/${cp.attempts}</h4><ul>${rows}</ul>`;
  const rect = btn.getBoundingClientRect();
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let left = rect.left + rect.width / 2 - w / 2;
  left = Math.max(8, Math.min(left, window.innerWidth - w - 8));
  let top = rect.bottom + 8;
  if (top + h > window.innerHeight - 8) top = rect.top - h - 8;
  tip.style.left = left + "px";
  tip.style.top = top + "px";
  tip.classList.add("on");
  btn.setAttribute("aria-describedby", "cell-tip");
}
function hideTip() { tip.classList.remove("on"); }

document.querySelectorAll(".cell").forEach((b) => {
  b.addEventListener("mouseenter", () => showTip(b));
  b.addEventListener("mouseleave", hideTip);
  b.addEventListener("focus", () => showTip(b));
  b.addEventListener("blur", hideTip);
});
window.addEventListener("scroll", hideTip, { passive: true });

/* ---------- nav: current section ---------- */
const links = [...document.querySelectorAll(".topnav a")];
const targets = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
if ("IntersectionObserver" in window) {
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      links.forEach((a) => a.setAttribute("aria-current", a.getAttribute("href") === "#" + e.target.id ? "true" : "false"));
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  targets.forEach((t) => io.observe(t));
}

renderInspector();
"""


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------


def generate_html(exp_dir: Path, cases_root: Path, out_paths: list[Path], brand: str = "第 3 周进展汇报") -> None:
    data = build_data(exp_dir, cases_root)
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    body = (
        render_hero(data)
        + render_why()
        + render_cases(data)
        + render_evolution(data)
        + render_inspector()
        + render_ask(data)
    )
    n_runs = sum(g["train"]["total_attempts"] + (g["held"]["total_attempts"] if g["held"] else 0) for g in data["gens"].values())

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>毕业设计第 3 周进展汇报：地理空间分析智能体的可执行工具自主进化</title>
<style>{CSS}</style>
</head>
<body>
<header class="topbar">
  <div class="wrap">
    <a class="brand" href="#result"><span class="fig">Geo-RSI</span>{_esc(brand)}</a>
    <nav class="topnav" aria-label="章节">
      <a href="#result">实验结果</a>
      <a href="#why">方法依据</a>
      <a href="#cases">实验案例</a>
      <a href="#evolution">进化过程</a>
      <a href="#inspect">逐次检视</a>
      <a href="#ask">答疑与请教</a>
    </nav>
  </div>
</header>
<main>
{body}
</main>
<footer class="foot wrap">本页由 report_viewer.py 依据 {_esc(exp_dir.name)} 的 {n_runs} 次运行记录与离线真值生成。</footer>
<script>{JS.replace("__DATA__", blob)}</script>
</body>
</html>
"""
    for out_p in out_paths:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(page, encoding="utf-8")
        print(f"Wrote report -> {out_p} ({len(page) / 1024:.1f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp-dir", default=str(ROOT / "evolution/evo_v1"))
    ap.add_argument("--cases-dir", default=str(ROOT / "benchmarks/cases"))
    ap.add_argument("--out", action="append", help="Output HTML path(s)")
    ap.add_argument("--brand", default="第 3 周进展汇报", help="Top bar label")
    args = ap.parse_args()
    outs = [Path(p) for p in args.out] if args.out else [ROOT / "docs/archive/evolution_report.html"]
    generate_html(Path(args.exp_dir), Path(args.cases_dir), outs, brand=args.brand)
