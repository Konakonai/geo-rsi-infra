"""Tool-depth study: the formal report as Markdown text. It only words the numbers of `analyze_records`."""

from __future__ import annotations

from typing import Any, Iterable

FAMILY = {"N": "路网（N）", "S": "公交时刻（S）"}
ROLE = {"active": "起作用题", "twin": "孪生题"}
ARM = {"shallow": "浅版", "deep": "深版", "shallow_clear": "附加组"}
TEST = {"H1": "H1 合并，起作用题的深减浅", "H2": "H2 合并，双重差分", "H3_N": "H3 路网，双重差分", "H3_S": "H3 公交时刻，双重差分"}
STATUS = {"passed": "通过", "not_passed": "未通过", "gated_not_tested": "未检验"}
END = {
    "submitted": "交卷但答错", "timed_out": "超时", "step_limit": "用满步数", "context_overflow": "上下文溢出",
    "no_answer_file": "没有答案文件", "rejected_requests": "请求连续三次被拒",
}
NAMES = {
    # answer file
    "valid": "合法", "key_mismatch": "缺键或多键", "malformed": "格式错误", "absent": "没有文件",
    # wrong methods whose answer agrees
    "local_clock": "钟面相加", "trap_midnight_plus_offset": "零点转 UTC", "trap_ignore_frequencies": "忽略班次频率表",
    "trap_ignore_calendar_dates": "忽略日历例外", "trap_drop_prev_service_day": "漏掉前一服务日",
    "trap_freq_inclusive_end": "频率表多算终点", "trap_concat_ids_collide": "两家编号混用",
    "trap_ignore_turn_restrictions": "忽略转向限制", "trap_ignore_access_tags": "忽略通行权限",
    "trap_ignore_restrictions_and_access": "忽略限制和通行权限", "trap_strict_highway_no_service": "不走服务道路",
    "trap_strict_highway_and_no_restrictions": "不走服务道路且忽略限制", "trap_undirected_ignore_oneway": "忽略单行",
    "trap_roundabout_bidirectional": "环岛当双向", "trap_include_nondrivable": "走了不能行车的路",
    "trap_euclidean_distance": "直线距离",
    # evidence in the code
    "opened_restrictions_table": "读了限制表", "parsed_osm_restrictions": "自己解析了限制", "read_turn_graph": "读了转向表",
    "restrictions_untouched": "没有碰限制", "local_noon_minus_12h": "当地正午减 12 小时而未先转 UTC",
    "wrong_service_date": "没有展开正确的服务日", "clock_time_parsing": "把 HH:MM:SS 当普通时刻", "no_timezone_conversion": "没有时区换算",
    "window_target_day_none": "当日没有筛时间窗", "window_target_day_one_end": "当日只查时间窗一端",
    "window_previous_day_none": "前一日没有筛时间窗", "window_previous_day_one_end": "前一日只查时间窗一端",
    # summary category
    "budget_exhausted": "预算用尽", "rejected_requests": "请求连续三次被拒", "no_answer_file": "没有答案文件", "answer_format": "答案格式", "ignored_restrictions": "忽略限制",
    "global_or_overblock_bug": "不受限的目标点也错", "attempted_turn_logic_error": "只有受限的目标点错",
    "pep495_local_sub12": "当地正午减 12 小时", "naive_midnight": "零点转 UTC", "hms_or_tz_error": "时刻或时区处理",
    "window_filter": "时间窗", "undetermined": "无法判定",
    # wrong targets
    "only_restricted_targets": "只有受限的目标点错", "also_unrestricted_targets": "不受限的目标点也错",
    # equivalent ways to the right origin
    "window_start_floored": "时间窗开头向下取整到小时", "next_midnight_minus_24h": "次日当地零点减 24 小时",
}
STEP = {
    "tool_call": "工具调用", "executed_code": "运行过的代码", "read_tool_source_or_help": "是否读过工具源码或帮助",
    "deep_output": "是否读了深版输出", "anchor_from_print": "起点是否取自打印", "shallow_format_errors": "浅版输出的解析错误",
    "window_filter": "时间窗", "equivalent_origins": "等价写法", "requested_service_dates": "展开了哪些服务日",
    "answer_file": "答案文件的格式", "matching_methods": "与哪些错误算法一致", "wrong_targets": "哪些目标点错",
    "local_noon_minus_12h": "当地正午减 12 小时", "clock_time_parsing": "HH:MM:SS 的解析",
    "opened_restrictions_table": "是否读了限制表", "parsed_osm_restrictions": "是否自己解析了限制",
}
UNUSABLE = {"not_parsed": "无法解析", "number_not_finite": "含有无法转成有限数的数字", "not_scored": "评分时出错"}
WINDOW = {"none": "没有筛", "one_end": "只查一端", "both_ends": "两端都查", "undetermined": "无法判定"}


CITY = {"vienna": "维也纳", "berlin": "柏林", "helsinki": "赫尔辛基", "melbourne": "墨尔本"}
REASON = {"cut off": "启动中断", "transport_error": "网络错误", "api_error": "接口报错", "infra_error": "沙箱错误",
          "context_overflow": "上下文溢出", " before the first reply": "（模型还没回复过）"}


def _pp(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:+.2f}"


def _signed(x: float) -> str:
    return f"{x:+g}" if x else "0"


def _ci(ci: list[float] | None) -> str:
    return "不可得" if ci is None else f"[{_pp(ci[0])}, {_pp(ci[1])}]"


def _est(r: dict[str, Any]) -> str:
    return f"{_pp(r['estimate'])} {_ci(r['ci95'])}"


def _p(p: float | None) -> str:
    return "没有 p 值" if p is None else "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def _rate(r: dict[str, Any] | None) -> str:
    shown = "—" if not r or not r["n"] else f"{r['k']}/{r['n']}（{100 * r['rate']:.1f}%）"
    return shown + (f"，另有 {r['undetermined']} 次无法判定" if r and r.get("undetermined") else "")


def _counts(d: dict[str, int], names: dict[str, str] = NAMES) -> str:
    rows = sorted(d.items(), key=lambda x: -x[1])
    return "；".join(f"{' ＋ '.join(names.get(x, x) for x in k.split(' + '))} {n}" for k, n in rows) or "无"


def _with_kind(d: dict[str, int], names: dict[str, str]) -> str:
    """Counts of `name: kind of error`."""
    def word(k: str) -> str:
        name, _, kind = k.partition(": ")
        return names.get(name, name) + (f"（{kind}）" if kind else "")

    return _counts({word(k): n for k, n in d.items()})


def _reasons(d: dict[str, int]) -> str:
    def word(k: str) -> str:
        for a, b in REASON.items():
            k = k.replace(a, b)
        return k

    return _counts({word(k): n for k, n in d.items()})


def _table(head: Iterable[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    head = list(head)
    return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def _key(key: str) -> str:
    return "，".join({**FAMILY, **ROLE, **ARM, "spring": "春季", "fallback": "秋季"}.get(x, x) for x in key.split("/"))


def _main_part(rep: dict[str, Any]) -> list[str]:
    tests, c = rep["tests"], rep["conclusion"]
    out = ["## 1. 三项检验", "", "估计和区间的单位是百分点，区间是双侧 95%。p 是单侧的，按固定顺序检验。", ""]
    out += _table(("检验", "估计与区间", "p", "水准", "判定"), (
        (TEST[k], _est(r), _p(r["p_one_sided"]), r["holm_level"] or "—" if k.startswith("H3") else 0.025, STATUS[r["status"]])
        for k, r in tests.items()))
    for k, r in tests.items():
        if r["flag"]:
            out += [f"{TEST[k]}：标准误为零，没有 p 值和区间，按不通过处理。", ""]
    if c["pooled_did_size"]:
        out += [f"合并双重差分的大小：{c['pooled_did_size_wording']}（H2 的 95% 区间与 15 点相比）。", ""]
    out += ["## 2. 结论", "", f"- 落在这一行：{c['result']}。", f"- 可以写：{c['may_write']}。", f"- 不可以写：{c['must_not_write']}。"]
    if len(c["families_passed"]) == 1:
        out.append(f"- 单独得到支持的一族：{FAMILY[c['families_passed'][0]]}。")
    for f, r in rep["families"].items():
        a, t, i = (r[k]["estimate"] for k in "ATI")
        if a < 0:
            out.append(f"- 注意：{FAMILY[f]}的起作用题上，深版的通过率比浅版低 {-100 * a:.2f} 点"
                       + (f"。它的双重差分是正的（{_pp(i)} 点），只是因为孪生题上低得更多（{-100 * t:.2f} 点）。" if i > 0 else "。"))
    out += ["", "保守复核用有界均值检验，按同样的顺序和水准走一遍，不改变上面的判定：", ""]
    out += _table(("检验", "p", "判定", "写法"), (
        (TEST[k], _p(r["p_one_sided"]), STATUS[r["status"]], r["wording"] or "—") for k, r in rep["conservative_check"].items()))
    return out


def _family_part(rep: dict[str, Any]) -> list[str]:
    fams = rep["families"]
    out = ["## 3. 各族的结果", "", "A 是起作用题的深减浅，T 是孪生题的深减浅，I = A − T。分族的 A 和 T 没有检验。", ""]
    out += _table(("题目", "A", "T", "I"), ((FAMILY[f], *(_est(r[k]) for k in "ATI")) for f, r in fams.items()))
    cells = [(f, role, arm) for f in fams for role in ROLE for arm in ("shallow", "deep")]
    out += _table(("条件", "通过率", "没通过的运行怎样结束"), (
        (f"{FAMILY[f]}，{ROLE[role]}，{ARM[arm]}", _rate(fams[f]["pass_rate"].get(f"{role}/{arm}")),
         _counts(fams[f]["failed_runs_by_end"].get(f"{role}/{arm}", {}), END)) for f, role, arm in cells))
    out += ["同一道题、同一个模型的两次运行谁答对：", ""]
    out += _table(("题目", "只有深版", "只有浅版", "都对", "都错"), (
        (f"{FAMILY[f]}，{ROLE[role]}", *(fams[f]["runs_by_winner"][role][k] for k in ("only_deep", "only_shallow", "both", "neither")))
        for f in fams for role in ROLE))
    for f, r in fams.items():
        v = r["a_by_t"]["values"]
        out += [f"{FAMILY[f]}：每对题的 A（行）和 T（列），格子里是题对数：", ""]
        out += _table(("A \\ T", *map(_signed, v)), ((_signed(a), *row) for a, row in zip(v, r["a_by_t"]["rows_a_columns_t"])))
        out += ["A − T 的取值：" + "；".join(f"{_signed(float(x))} 有 {n} 对" for x, n in r["i_values"].items()) + "。", ""]
    return out


def _sensitivity_part(rep: dict[str, Any]) -> list[str]:
    s = rep["sensitivity"]

    def row(name: str, t: dict[str, Any]) -> tuple[str, ...]:
        return (name, *(f"{_est(t[k])}，{STATUS[t[k]['status']]}" for k in TEST))

    late, again, only = s["late_reply_counts_as_failed"], s["repeated_run_counts_as_failed"], s["answer_only"]
    out = ["## 4. 敏感性分析", "", "都不改变判定。每一行把整套检验按改动后的数据重算一遍。", ""]
    out += _table(("改动", *TEST.values()), [
        row(f"最后一次回复晚于 900 秒算没通过（改动 {late['n_runs_changed']} 次）", late["tests"]),
        row(f"重跑过的算没通过（改动 {again['n_runs_changed']} 次）", again["tests"]),
        row(f"只看答案对错（改动 {only['n_runs_changed']} 次）", only["tests"]),
        *(row(f"去掉{CITY.get(c, c)}", t) for c, t in s["leave_one_city_out"].items()),
    ])
    if late["n_runs_without_time"]:
        out += [f"有 {late['n_runs_without_time']} 次运行没有记到最后一次回复的时刻，第一行里按没有超时算。", ""]
    out += ["翻转符号的精确置换检验，单侧 p：" + "；".join(f"{TEST[k]} {_p(p)}" for k, p in s["exact_sign_flip_p_one_sided"].items()) + "。", ""]
    out += _table(("分列", "A", "T", "I"), [
        *((f"{FAMILY[f]}，{m}", *(_est(v[k]) for k in "ATI")) for m, fs in s["by_model"].items() for f, v in fs.items()),
        *((f"公交时刻，{_key(k)}", *(_est(v[q]) for q in "ATI")) for k, v in s["s_by_transition"].items()),
    ])
    out += ["重跑的次数和原因：", ""]
    out += _table(("条件", "运行", "重跑过", "原因"), (
        (_key(k), r["n_runs"], r["n_repeated"], _reasons(r["reasons"])) for k, r in rep["repeated_runs"].items()))
    if rep["time_blocks"]:
        out += ["按时间分块（题对按第一次运行的开始时间排序，四等份，只作描述）：", ""]
        out += _table(("块", "题对（N ＋ S）", "A", "T", "I"), (
            (b["block"], f"{b['N']['n_pairs']} ＋ {b['S']['n_pairs']}", *(_pp(b["all"][k]) for k in "ATI")) for b in rep["time_blocks"]))
    return out


def _extra_part(rep: dict[str, Any]) -> list[str]:
    x = rep["extra_arm"]
    names = {"clear_minus_shallow": "附加组减浅版", "deep_minus_clear": "深版减附加组", "deep_minus_shallow": "深版减浅版"}
    return ["## 5. 附加组（浅版加一句清楚的规则）", "", f"只有公交时刻的起作用题，{x['n_pairs']} 对。{x['reading']}。", "",
            "通过率：" + "；".join(f"{ARM[a]} {_rate(r['both_models'])}" for a, r in x["pass_rate"].items()) + "。", "",
            *_table(("配对差", "估计与区间"), ((names[k], _est(r)) for k, r in x["contrasts"].items()))]


def _use_part(rep: dict[str, Any]) -> list[str]:
    m = rep["mechanism"]
    out = ["## 6. 工具使用", ""]
    out += _table(("条件", "调用了工具", "工具跑完", "读过工具源码或帮助", "工具文件被改过"), (
        (_key(k), *(_rate(r[q]) for q in ("called", "completed", "read_tool_source_or_help", "tool_files_changed")))
        for k, r in m["tool_use"].items()))
    out += _table(("深版的关键输出", "读了", "列名由变量取得", "没有找到", "无法判定", "起点取自打印的 anchor_utc"), (
        (_key(k), *(_rate(r[q]) for q in ("read", "dynamic_column", "not_found", "undetermined")), _rate(r.get("anchor_from_print")))
        for k, r in m["deep_output"].items()))
    out += _table(("输出 token，深版 ÷ 浅版", "几何平均", "配对数", "没有计入", "用量缺失的运行", "用量为零的运行"), (
        (_key(k), "—" if r["gmr"] is None else f"{r['gmr']:.2f}", r["n"], r["n_left_out"], r["runs_missing"], r["runs_zero"])
        for k, r in m["completion_token_ratio_deep_over_shallow"].items()))
    return out


def _failure_part(rep: dict[str, Any]) -> list[str]:
    m = rep["mechanism"]
    rows = {k: r for k, r in m["failures"].items() if r["n_failed"]}
    out = ["## 7. 失败记录", "",
           "这些记录说明答案和代码长什么样，不说明模型为什么这样做。孪生题上只做同样的记录，不下机制结论。", ""]
    out += _table(("条件", "没通过", "怎样结束", "答案文件", "汇总类别"), (
        (_key(k), f"{r['n_failed']}/{r['n_runs']}", _counts(r["end"], END), _counts(r["answer_file"]), _counts(r["category"]))
        for k, r in rows.items()))
    out += _table(("条件", "与答案一致的错误算法", "代码证据", "命中多项", "命中的组合"), (
        (_key(k), _counts(r["matching_methods"]), _counts(r["code_evidence"]), r["n_with_several_hits"], _counts(r["combinations"]))
        for k, r in rows.items()))
    out += [m["s_method_note"] + "。", "", "公交题的代码怎样筛时间窗（全部运行，按当日和前一日分开）：", ""]
    out += _table(("条件", "服务日", *WINDOW.values()), (
        (_key(k), name, *(r[d][s] for s in WINDOW)) for k, r in m["s_window_filter"].items()
        for d, name in (("target_day", "当日"), ("previous_day", "前一日"))))
    out += ["起点算对但没有构造当地正午的等价写法。它们不算错误，也不说明模型掌握了规则：", ""]
    out += _table(("条件", "运行", "等价写法", "其中通过"), (
        (_key(k), r["n_runs"], _counts(r["found"]), _rate(r["passed_among_found"])) for k, r in m["s_equivalent_origins"].items()))
    odd = rep["unusable"]
    out += ["无法解析或无法转成有限数的答案按没通过处理，另外计数如下：" + ("" if odd["answers"] else "没有。"), ""]
    if odd["answers"]:
        out += _table(("条件", "原因和次数"), ((_key(k), _with_kind(d, UNUSABLE)) for k, d in odd["answers"].items()))
    out += ["读代码或比对答案时程序报错的步骤，只影响描述性记录，记为无法判定，不影响检验："
            + ("" if odd["steps"] else "没有。"), ""]
    if odd["steps"]:
        out += _table(("条件", "步骤（错误类型）和次数"), ((_key(k), _with_kind(d, STEP)) for k, d in odd["steps"].items()))
    return out


def _reference_part(rep: dict[str, Any]) -> list[str]:
    ref, boot = rep["text_reference"], rep["sensitivity"]["appendix_pair_bootstrap_ci95"]
    out = ["## 附表", "", "按整对题重抽的 95% 区间（只作附表）：" + "；".join(f"{TEST[k]} {_ci(ci)}" for k, ci in boot.items()) + "。", "",
           f"旧实验里同类题的文字规则通过率。{ref['caveat']}。", ""]
    out += _table(("题目", "来源", "通过率", "去掉有漏洞的春季题"), (
        (FAMILY[f], k, _rate(r), _rate(ref[f].get("text_rules_earlier_without_spring_loophole", {}).get(k)))
        for f in FAMILY for k, r in ref[f]["text_rules_earlier"].items()))
    return out


def render_text(rep: dict[str, Any]) -> str:
    """The whole formal report. Whatever row the tests select, the results of each family are listed."""
    prov = rep.get("provenance")
    out = ["# 工具深浅对照：正式结果", "",
           f"运行 {rep['n_records']} 次，完整题对：路网 {rep['n_pairs']['N']}，公交时刻 {rep['n_pairs']['S']}。", ""]
    if prov:
        out += [f"预注册标签 `{prov['tag']}`，提交 `{prov['release']['commit']}`，发布于 {prov['release']['published_at']}"
                f"（{prov['release']['url']}）。题目清单的 SHA-256 是 `{prov['instances_manifest_file_sha256']}`，"
                "出题回执和盲检回执都对应这份清单。", ""]
    for part in (_main_part, _family_part, _sensitivity_part, _extra_part, _use_part, _failure_part, _reference_part):
        out += part(rep)
    return "\n".join(out).rstrip() + "\n"
