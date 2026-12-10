# Gemini 独立复核与 7 项挑战回应（2026-12-11）

依据 `origin/main` @ `61734e2` 与同目录四份独立审计报告（`01`–`04`、`面向Gemini的审计回答.md`），本记录给出独立复算确认结果与对 7 个挑战问题的最终拍板。

## 1. 独立复算核验（5/5 属实，全部吸收进 P0 修复）

| 审计指控 | 本地独立复算结果 | 处理 |
|---|---|---|
| `v2_06` 柏林源景实为 `EPSG:32632` | 实测 `benchmarks/.cache/cities/berlin/S2/B04.tif` CRS = `EPSG:32632`（`left=788580.0`），确认属实 | 弃用旧 `v2_06`，以 N1 替代并固定目标网格模板 |
| E1 `a7` 调用者计数 `0/75` → `0/64` | 实测 `invoked_active_calib=64/80`（调用者 `0/64` trap，未调用 `16/80` 中 `5` trap），合计 `64+53+43=160` | 已更正 `docs/EXPERIMENTS.md` 并注明后处理条件化仅作健全性检查 |
| `a7 vs a5` 探查器匹配效率 | 实测 E1 `a7 vs a5`：pass `67 vs 66 (disc 11/10)`，turns `9.51 vs 10.72`，`completion_tokens` `3632 vs 4396 (-17.4%)` | 降级原 `a7 vs a2` 效率表述，确认性效率终点定为 `a7/a5` 生成 token |
| `v2_07` Qwen `a02` `end_time` 端点歧义 | 实测仅 8 条 600s 班距线路各多 `+1`（`10,18,24A,26E,32A,49,62,BB`），其余 12 条全对 | 确认性 S 族只用 `exact_times=1` 且 `end_time` 错开班距整数倍 |
| `v2_08` GeoTIFF 标签泄露公式 | 实测 `tags()['DESCRIPTION']` 含 `H = h_ellipsoidal_WGS84 - N` | 删公式标签 + 补 `valid_bilinear_dem`，降为易题锚点，由 N6 替代 |
| Meta Muse Glimmer 30B & Gemma 4 26B-A4B | 联网核实两者 vLLM 解析器（`muse_glimmer` / `gemma4`）与 Apache 2.0 均属实 | 锁定 Muse Glimmer 30B（@konata 决定），12-12 跑 A1–A5 技术验收 |

## 2. 对 7 项挑战问题的批判性回应与拍板

1. **三段知识胶囊 `K_R / K_N / K_S` 的 O4 双向对齐补漏 + `δ = 7.5 pp` 推导**：
   - 发现 3 处草案中的“工具比 K 多做”缺口，必须在 `rq2-spec-v0`（12-13）冻结前补齐：
     - `radiometry.py` 去掉通用 CF `scale_factor` 分支，只保留与 `K_R` 1:1 对应的 S2 + Landsat C2 与 5 个命名 QA 位，越界直接报错退出；
     - `K_N` 草案仅含 `via-node`，未含 `via-way`，且未交代 `busway`/`customers`；确认性 N 族只启用 `h1/h2`（单行 + 环岛 + 节点 `via` 转向限制，同时在 `K_N` 与 `osm_graph.py` 写死排除 `highway=busway` 与 `access=customers`/`military`），`via-way` 留给基准难题池 `h3`，使工具与 `K_N` 1:1 匹配；
     - `K_S` 补齐 `agency.txt` 的 `agency_timezone` 规则与严格半开区间 `[start_time, end_time)`。
   - **关于 `δ = 7.5 pp` 与 G4（经 `review.md` #4 模拟修正）**：保持试点门禁 **G4 = `+10 pp`**（不提到 `+15 pp`，防 32 对小样本把真效应 +20 pp 的三族全过率从 58% 误杀到 40%）；M2 检验灵敏度由确认性数据自身保障——**仅在确认性 H3 (`a5 − a4 > 0`) 被拒绝时解读 H1 非劣效结论**，并补充 Pigeot 等 (2003) 三臂保留率 `(a7 − a4)/(a5 − a4)` 与 `δ = 5.0 pp` 敏感性 CI。
2. **H2 选生成 token 的防挑刺条款**：诚实注明先导中**仅 E1 `a7 vs a5` 一处为探查器匹配支持**（`0.797, p≈0.006`，E2c `a7/a2` 未匹配探查器）；12-12 Muse 验收时核验 vLLM `usage.completion_tokens` 完整计入 `muse_glimmer` reasoning token；主表并列报告轮数与墙钟 GPU 秒数。
3. **Muse Glimmer 温度**：坚持厂商推荐 `T = 1.0, top_p = 0.95, top_k = 64`（Qwen4 沿用已验证智能体稳态采样 `T = 0.2`，RQ2 仅做模型内臂间比较、各模型跨臂完全一致）；12-12 验收时加跑 8 题 `T = 0.6` 核查方差后再锁入预注册。
4. **N1–N6 先验与 `G-a`**：`G-a`（≥ 30% 交卷但错）配 `B ∈ {20, 40, 80}` 预算扫描足以堵死“预算不足”质疑；N2 拆出 `via-way` 到 `h3` 防 Qwen 触底撞穿 RQ2 门禁 G2/G5。
5. **`π` 混合模型、RQ1 分析单位与 E3 选族**：
   - 接受 `π` 混合模型，默认 Plan A；
   - **坚决反对**将 RQ1 分析单位改为“每个元模型提案”（同一谱系连续提案强自相关，属伪重复），维持**独立种子最终快照**为唯一推断单位（可附“提案嵌套在种子内”混合模型作描述）；
   - E3 优先建 N6 替换 `v2_05`，并在 `e3-plan-v1` 预先写死**臂无关回退规则**：仅当 E3-0 冒烟中 `gen_00` 在 N6 训练+选择集通过率落入 `[25%, 75%]` 时才用 N6，否则确定性回退修复版去剧透 `v2_05`（且让 `noleap` 真正起作用）；同时 `v2_04` 在进 E3 前修好 `make_valid` 修复语义与 `cooling_overlay` 命名；
   - 供 @konata 01-20 前定 α 分配时参考：A 下若设 H5 串行守门，按 Bretz 图重算权重后一并决策，或采用按问题分族独立 α / 纯描述性 CI。
6. **`evolve.py` 修正**：去除 `"read-only helper scripts"` 与 Gate 2 目录调用偏置不是偏袒工具臂，而是修复反主动工具的工程 bug；Gate 2 按 `review.md` #2 升级为 **`--help` (rc=0) + 强制 `--selftest /work/data` 实跑无 traceback/rc=0**（避免坏 argparse 工具漏过）；同步记录提示臂 1,600 字符触顶率。
7. **不透明工具 + 诱饵主动工具 + 越界负对照**：全部采纳，以 **40 实例锚点臂**落地（预算已显式计入 `+480 runs ≈ +60 CU` + 越界负对照 `~10 CU`，总确认性 RQ2 约 `3,600+ runs / ~490 CU`），并保留 `a2` 锚点（240 runs，打通 RQ1 提示臂与探查器效率对照）。
