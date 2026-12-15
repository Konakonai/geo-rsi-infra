# 受控实验与日志归因台账（Controlled Experiments & Pre-Registration Ledger）

本文档按时间线汇总 `geo-rsi-infra` 自 2026-12-05 至 **2026-12-15（commit `df450f9`）** 的全部实证运行、预注册试点校准、外部审计披露与冻结状态：包含早期维也纳 62 次受控消融与 `evo_v1` 54 次可行性预实验（§1–§6）、Week-1 先导与开源桥接实验（§7），以及 **E3 Stage-1 Plan A 定盘、RQ2 四轮试点校准（Pilot v0 / Retry v1 / Retry v2）、`opus-gate` 终审、`prereg-v1` 冻结与 Stage 6 待命状态（§8）**。所有成绩均由宿主机离线真值评分器客观判定，无 VLM 主观打分。

---

## 1. 任务集概览（维也纳真实多源数据）

| 任务代号 | 所属任务族 | 核心数据与计算 | 考察陷阱 / 难点 | 在 Meta-RSI 中的角色 |
| --- | --- | --- | --- | :---: |
| `t02_control` | 遥感栅格（Sentinel-2） | 1,066 公园矢量 + 10m B04/B08 + 20m SCL + XML | 题面给出公式，作为底座健康度校验 | 健全性对照 |
| `t02_probe_offset` | 遥感栅格（Sentinel-2） | 同上，**删掉公式说明** | 需主动从 `MTD_MSIL2A.xml` 找到 `BOA_ADD_OFFSET = -1000` 并正确应用（漏减或反号会导致 713+ 公园 NDVI 严重偏移） | 训练集（提供日志摘要） |
| `t01c_calendar` | 表格 + 矢量（GTFS） | 220 万行时刻表 + `calendar.txt` + `calendar_dates.txt` + 23 区与水体 | 需正确合并日历例外、排除终点站、且**仅给当天有发车的站台**赋等级 | 训练集（提供日志摘要） |
| `t01c_probe_oneway` | 大规模路网图论（OSM） | 17.2 万条道路 / 60.5 万节点 `ways.gpkg` + GTFS | 步行最短路需忽略机动车单行道限制、按共享顶点建图，并在无 `scipy` 环境下完成全城计算 | **严格留出测试集（盲测）** |
| `t01c_probe_topology` | 大规模路网图论（OSM） | 同上 | 需按共享顶点建图，禁止做平面打断（防止把立交桥与桥下道路错连） | **严格留出测试集（盲测）** |

---

## 2. 闭源强模型参考（对比背景）

- **`Haiku 5.5`**（`gis-workflow-bench` 已有记录）：`t01c_probe_oneway` 与 `t01c_probe_topology` 均 **8/8 全对**；仅在 `t01b` 题面故意省略“终点站不算发车”时为 `0/8`，补齐该口径后恢复 `8/8`。
- **`Gemini-4-Hydrogen`（High Thinking）**：`t02_control` **2/2 全对**；`t02_probe_offset` 有效 **7/7 全对**（误差 `0.0`，每次都主动读 XML 找到 `-1000`；另 1 次因 API Step 1 `malformed_tool_call` 中断）。但每次需 **8–12 轮、110k–183k tokens、4–5.5 分钟**从头摸索。

---

## 3. `Qwen4-35B-A3B` 62 次受控实验总表

统一参数：`model = qwen4-35b-a3b`、原生 OpenAI `tools`（仅 `bash`）、`max_steps = 25`、`thinking_budget = 6144`、`max_tokens = 12288`、`temperature = 0.2`。

| 实验组 | 配置说明 | `t02_probe_offset` | `t01c_calendar` | `t01c_probe_oneway` | `t01c_probe_topology` | 探针总分 | 估算总花费 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0`** (`m0_baseline_native`) | 初版原生工具基线（未加 `bwrap`，另含 `t02_control: 2/2`） | 2/4 (50%) | 1/4 (25%) | 0/4 | 0/2 | 3/14 (21.4%) | ¥0.78 |
| **`E0`** (`e0_bwrap_baseline`) | 加固内核干净基线（`bwrap` + `httpx` + 去重日志） | **2/4 (50%)** | **2/4 (50%)** | 0/4 | 0/2 | **4/14 (28.6%)** | **¥0.62** |
| **`E1`** (`e1_meta_rsi_v1`) | 仅加零泄露自反思文本（[`meta_rsi_v1.txt`](../policies/meta_rsi_v1.txt)，893 字） | **2/4 (50%)** | 1/4 (25%) | 0/4 | 0/2 | 3/14 (21.4%) | ¥0.64 |
| **`E2`** (`e2_meta_rsi_toolkit`) | `E1` 自反思文本 + 通用只读检查工具 `inspect_geo.py` | **4/4 (100%)** | 0/4 | 0/4 | 0/2 | **4/14 (28.6%)** | ¥0.86 |
| **`E3`** (`e3_toolkit_only`) | 仅加通用只读检查工具 `inspect_geo.py`（2×2 消融对照） | **2/4 (50%)** | — | — | — | 2/4 | ¥0.09 |

- **62 次完整运行总计估算花费：¥2.99 RMB**（单次探针平均约 **¥0.048**）。
- 可审计的结果清单与评分文件已全部归档至 [`results/`](../results/)。

---

## 4. 2×2 探索性消融拆解（`t02_probe_offset`，单题每格 4 次，Fisher `p ≈ 0.43`）

> **统计口径说明**：本节为单题、每格 4 次的探索性预实验（Fisher 精确检验 `p ≈ 0.43`，尚不具统计显著性），不作为“协同已证明”的定量依据；其核心价值在于提供日志级的定性机制证据（模型主动自截断），用以设计下一阶段的 80 实例配对实验（见 [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md)）。

加上此前 25 步 Markdown 原型（`2/4`），在没有通用工具的 **4 组独立实验（共 16 次运行）** 中，`Qwen4-35B-A3B` 在 `t02_probe_offset` 上均停留在 **50%（每组都是 2/4，合计 8/16）**。而在安全沙箱内核上的 2×2 探索性对照拆出了具体的失败日志机制：

| 实验组 | 自反思文本 (`meta_rsi_v1`) | 通用可执行工具 (`inspect_geo.py`) | 通过率 | 平均耗时 / 估算费用 | 失败模式日志归因 |
| --- | :---: | :---: | :---: | :---: | --- |
| **`E0`** | ✗ | ✗ | **2/4 (50%)** | 41.6s / ¥0.024 | 1× `trap_offset_wrong_sign`（把 `-1000` 翻成 `+1000`）；1× `trap_no_cloud_mask` |
| **`E1`** | ✓ | ✗ | **2/4 (50%)** | 60.7s / ¥0.033 | **2× `trap_no_offset`**（见下节：`grep \| head -40` 静默截断） |
| **`E3`** | ✗ | ✓ | **2/4 (50%)** | 39.1s / ¥0.022（最快 **15.1s / ¥0.006**） | 1× `trap_offset_wrong_sign`（工具报出 `-1000` 但模型仍反号）；1× `1065/1066`（仅漏 1 个公园空值，最大数值误差 `0.0`） |
| **`E2`** | ✓ | ✓ | **4/4 (100%)** | 47.9s / ¥0.026（最快 **20.6s / ¥0.012**） | **全部 4 次 `1066/1066`、`max_abs_dev = 0.0`** |

### 为什么纯文本反思（`E1`）失效？—— `grep | head -40` 截断实录
`meta_reflect.py` 生成的 `meta_rsi_v1.txt` 第一条规则写得非常到位：
> *"Read metadata/specs (offsets, sign conventions, units, class codes, column names, drivers) before coding; verify against a known value, never assume."*

`E1` 中的 `a02` 和 `a03` 都“听话”地在第 2 步去查了 XML，但它们手写的 bash 命令是：
```bash
grep -i -E "reflectance|offset|QUANTIFICATION|B04|B08" /work/data/S2/MTD_MSIL2A.xml | head -40
```
由于 `MTD_MSIL2A.xml` 前面匹配 `reflectance`/`B04`/`B08` 的标签超过 40 行，**`| head -40` 直接把后面的 `<BOA_ADD_OFFSET> = -1000` 截断丢弃**（核查 `E1/a02` 第 2 步原始日志仅输出 3,913 字符，并未触发 harness 截断，证实根因是**模型主动自截断**）。模型误以为“已查完元数据且无偏移量”，导致 713/1,066 个公园精准踩坑（`trap_no_offset`）。

而 `inspect_geo.py` 使用标准 XML 解析器在 **0.94 秒**内结构化输出所有 `offset/quantif/baseline` 标签，配合 `meta_rsi_v1` 的“核验符号与数值”纪律，在本轮 4 次试跑中达到 **4/4**、单次平均耗时 47.9 秒（注：与 `Gemini-4-Hydrogen` 4–5 分钟仅为描述性耗时观察，不构成受控方法对照，且未计入反思开销）。

---

## 5. 尚未攻克的真实瓶颈（下一阶段研究目标）

本着绝不注水的原则，我们明确记录 `E2` **没有解决**的两类瓶颈：

1. **`t01c_calendar` 规格细节遗漏（4 次撞上完全相同的 `155/161`）**
   - 在 `E0/a02`、`E1/a01`、`E2/a01`、`E2/a04` 中，模型反复出现完全一致的偏差（`155/161, max=3.91@1050/A`）。
   - 审计生成代码（`scripts__geo.py`）确认根因：模型将大站（前 3 段 `stop_id`）的等级直接映射给了该站下的**全部站台**，遗漏了题面第 6 步“仅限当天有计入发车的站台”的过滤条件；此外 `M0/a03` 还出现了典型 `VerifierBench` 式自我合理化——市中心 A 级占比算出 0% 却在结语中解释为“合理分布”。
   - 说明：`inspect_geo.py` 只能保证“看清数据”，不能替代**面向需求条款的结构化核对机制**。

2. **`t01c_probe_oneway` / `t01c_probe_topology` 大规模路网瓶颈（全组 `0/18`）**
   - 失败标签分布：14 次在 25 步内未能完成全城 60.5 万节点计算（无 `scipy.sparse.csgraph` / `cKDTree`），2 次命中 `trap_endpoints_only`（只连线段端点、忽略 OSM 共享中间顶点），1 次命中 `trap_noded_crossings`（误用平面打断导致立交桥错连），1 次命中 `trap_no_access_legs`（漏算步行接驳段）。
   - 下一阶段方向：探索由 Agent 在训练集上自主沉淀、经过单元测试与不变量门禁验证的**可复用空间计算技能模块（Executable Skill Library）**，并构建**严格跨城市（如非维也纳城市）**的留出测试集以检验真正的泛化能力。


---

## 6. Phase-2.5 可行性预实验：多轮 Harness RSI（`evo_v1`：`geo-bench-5`，`Gen 0 → Gen 3`，54 次运行）

为检验多轮工具与规则演化循环的工程可行性，我们在重构后的 **5 个维也纳真实数据案例**（`benchmarks/build_cases.py`）上运行了 `evolve.py` 预实验：
- **3 个训练案例**：`c01_park_ndvi`（公园遥感 NDVI）、`c02_metro_walk15`（99 个地铁站 15 分钟真实步行可达率，60.5 万节点 OSM 路网）、`c03_flood_dem`（Copernicus 30m DEM 暴雨低洼平地筛查）。
- **2 个留出案例（进化过程未接触）**：`c04_change_ndvi`（2021 PB 03.00 偏移 0 vs 2025 PB 05.11 偏移 -1000 跨年植被变化）、`c05_pop_equity`（WorldPop 100m `-99999` NoData + 米制 500m 绿地公平性）。

### 全流程总表（`qwen4-35b-a3b`，每题 3 次采样，目标模型总花费 ¥1.71 RMB）

| 代数 | 门禁判定 | Meta-Agent 自主编写的工具 | 训练集（3 题 × 3） | 留出集（2 题 × 3） | 留出平均步数 / 耗时 / 花费 |
| :---: | :---: | --- | :---: | :---: | :---: |
| **`gen_00`** | 初始基线 | 无（裸 Freehand） | 4/9 (44.4%) (`c01:1/3, c02:0/3, c03:3/3`) | 3/6 (50.0%) (`c04:1/3, c05:2/3`) | 14.5 轮 / 170.8s / ¥0.136 |
| **`gen_01`** | **ACCEPTED** | `dsinfo.py`, `netdist.py`, `checkans.py` | 5/9 (55.6%) (`c01:3/3, c02:0/3, c03:2/3`) | 5/6 (83.3%) (`c04:2/3, c05:3/3`) | 7.5 轮 (-48%) / 40.5s (-76%) / ¥0.075 |
| **`gen_02`** | **ACCEPTED** | `dsinfo.py`, `netdist.py` v2, `checkans.py` | 6/9 (66.7%) (`c01:3/3, c02:0/3, c03:3/3`) | 4/6 (66.7%) (`c04:2/3, c05:2/3`) | 8.5 轮 (-41%) / 51.6s (-70%) / ¥0.089 |
| **`gen_03`** | **REJECTED**（无净收益 `6/9 → 5/9`） | `netdist.py` v3 + 收紧工具规则 | 5/9 (55.6%) (`c01:2/3, c02:0/3, c03:3/3`) | *（训练集未晋级，跳过留出）* | — |

### 预实验观察与已知局限（Phase-3 修复方案见 [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md)）
1. **工程链路跑通与效率信号**：从空工具出发，`Qwen4-35B-A3B` 写出的 `dsinfo.py` 与 `checkans.py` 在 1–2 秒内提供元数据与格式核验，留出轮数与耗时分别下降 41%–48% 与 70%–76%（注：未计入 Meta-Agent 提议与验证的 RSI Tax 开销）；同时验证了 4 GB cgroup OOM 隔离（8 次触发）与回退拒收机制（拒收 `gen_03`）。
2. **统计功效不足（不可作显著性宣称）**：仅 5 道单城维也纳题、留出仅 6 次运行（`p ≥ 0.55`），且最终保留的 `gen_02` 留出（`4/6`）低于 `gen_01`（`5/6`）。
3. **代码复核发现的四处 `evolve.py` v1 混杂与工程缺陷**（已在 Phase-3 计划中逐项剥离）：
   - **元提示与反馈混杂**：`evolve.py` v1 提示点名了工具类别且明示“优先写工具”，失败摘要包含评分器陷阱标签，接受门仅为训练集 `+1/9`，并内置独立于 `meta_reflect.py`（27 项）的 **36 项**静态禁词表；
   - **题面剧透与评分器归类缺陷**：除 `c01` 外，`c02`–`c05` 题面均含显式避坑提示（导致 `c03` 基线即 3/3 满分）；`benchmarks/score.py` v1 采用无阈值最近邻强制归类（导致部分失败样本被标为 `reference` 且无法产出 `unmatched`）；
   - **`c02` 路网持续 `0/3`**：既受限于环境人为禁用 `scipy`，也因 Gate 2 冒烟测试偏弱放过了有缺陷的 `netdist.py`（v1 平面打断立交、v2 逐点重建空间索引、v3 触发 4 GB OOM）。
4. **完整可视化**：参见交互式看板 [`docs/evolution_report.html`](./evolution_report.html) 与归档清单 [`results/evo_v1/`](../results/evo_v1/)。

---

## 7. Phase-3 Week 1 先导实证结果（2026-12-10，预注册前先导，不进确认性检验）

> **口径说明**：本节实验分别运行于不同推理端、温度与沙箱环境（百炼 `bwrap` `T=0.2` / Vertex `Podman` `T=1.0` / Colab vLLM 子进程 `T=0.2`），**不可跨组直接横向比较**；所有论文正式确认性主检验已于 2026-12-14 `prereg-v1`（`cdeeeef` / `2d0ad41`）锁定在统一 Colab G4 vLLM + 本机 rootless Podman 4 GB 环境与全新密封题池（`7000–7299`）上执行（详见 §8 与 [`docs/PREREG_V1.md`](./PREREG_V1.md)）。早期复盘见 [`WEEK1_POSTMORTEM_PLAN.md`](./WEEK1_POSTMORTEM_PLAN.md)。

### 7.1 RQ2 五臂同实例配对先导（`qwen4-35b-a3b`，百炼 + `systemd/bwrap`，80 实例 × 5 臂 = 400 次）

在 4 座授权城市（Vienna / Berlin / Helsinki / Melbourne 各 20 题；40 题真实 Sentinel-2 PB 05.11 + 40 题蜕变探针，manifest SHA-256 `1979c7873fb3`，80/80 通过五态分离审计）上完成 400 次运行（总花费 **¥6.77 RMB**，归档于 [`results/rq2_t1_qwen4_paired80/`](../results/rq2_t1_qwen4_paired80/SUMMARY.md)；时间线证人：原预测提交 `7a3c4d5` 早于结果提交 `6b81e09`）：

| 臂 | 总体通过 (n/80) | 原生 PB05 (n/40) | 蜕变探针 (n/40) | 看到偏移 (`obs`) | 看到且代码用上 | `self_trunc` | 平均轮数 | 总花费 | `trap_no_offset` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `a1_none` | **37/80 (46.2%)** | 19/40 (47.5%) | 18/40 (45.0%) | 60 (75.0%) | 41 | 100.0% | 11.54 | ¥1.31 | 30 |
| `a2_rules` | **64/80 (80.0%)** | 33/40 (82.5%) | 31/40 (77.5%) | 79 (98.8%) | 78 | 100.0% | 12.50 | ¥1.65 | 1 |
| `a3_rules_notrunc` | **63/80 (78.8%)** | 36/40 (90.0%) | 27/40 (67.5%) | 79 (98.8%) | 79 | 10.0% | 11.64 | ¥1.35 | 0 |
| `a4_tool` | **43/80 (53.8%)** | 23/40 (57.5%) | 20/40 (50.0%) | **80 (100.0%)** | **51** | 50.0% | **9.76** | **¥1.20** | **26** |
| `a5_rules_tool` | **66/80 (82.5%)** | 34/40 (85.0%) | 32/40 (80.0%) | **80 (100.0%)** | **79** | 80.0% | 10.72 | ¥1.26 | 0 |

**审慎统计解读与已知缺陷（已在 E1 与新生成器中修复）**：
- **程序性规则显著有效**：`a2_rules - a1_none = +33.8 pp`（`32/5`, `p = 0.00001`）；在只读工具之上叠加规则 `a5_rules_tool - a4_tool = +28.7 pp`（`28/5`, `p = 0.00007`）。代码用上偏移后各臂通过率均约 `76%–82%`（剩余 ~20% 为写死 EPSG、行列写反、SCL 漏类等下游错误）。
- **信息不对等混杂（不可归结为“工具形式不如规则”）**：`a4_tool - a2_rules = -26.2 pp`（95% CI `[-40.0, -12.5] pp`, `7/28`, `p = 0.00051`），但复核 [rq2_runner.py](../rq2_runner.py) 发现 `a2_rules` 明确写入“换算物理量前应用偏移并核对符号”，而 `a4_tool` 仅打印原始 XML 标签，两臂信息内容不对等。因此需经 **E1（补“主动定标工具”与“被动工具输出附同一句规则”两臂）** 才能拆分信息内容与载体形式。
- **截断中介与效率表述**：`a3 - a2 = -1.2 pp (p = 1.000)` 仅说明截断在这批实例上不是主要瓶颈（因 `a2` 观测率已在 `98.8%` 天花板）；`a5 - a2` 准确率持平（`14 vs 12`, `p = 0.845`，且维也纳 `-25 pp` 而其余三城均值 `+11.7 pp`），事后单次费用下降 `-¥0.0049 (-24%, 53 降 / 27 升, p = 0.005)` 较稳，轮数符号检验仅边缘显著（`44 降 / 27 升 / 9 平`, `p = 0.057`）。
- **先导数据缺陷记录**：本批 40 道蜕变探针中 `gen_t1_offset.py` 遇负 DN > 2% 过滤掉了全部正偏移（实际分布 `-2000: 19, -500: 16, -1500: 5`，`quant=5000` 仅 2 例，且 `-2000` 有 `18/19` 与匿名化重合）；400 次中 `trap_prior_memorization = 0`。

### 7.2 Week-2 原型集饱和度与区分度预检（15 题，非统一环境，仅作难度诊断）

- **`google/gemini-3.8-flash`（Vertex AI, `T=1.0`, Podman 4 GB, 15×1）**：[`results/proto15_gemini38_flash/SUMMARY.md`](../results/proto15_gemini38_flash/SUMMARY.md) — **13/15（86.7%，Wilson 95% CI `[62%, 96%]`）**；凡 25 步内交卷的 **13/13 全对**（含 4/4 Far-Transfer），唯一 2 错为 25 步耗尽（7/15 触及 `max_steps=25`，步数上限混入难度）。
- **`Qwen4-35B-A3B-FP8`（Colab G4 vLLM, `T=0.2`, 子进程沙箱, 15×3 = 45 次）**：[`results/g4_proto15_qwen4_r3/SUMMARY.md`](../results/g4_proto15_qwen4_r3/SUMMARY.md) — **30/45（66.7%）**；但 **4 道远迁移题 `12/12（100%）`**、非地理对照 `6/6（100%）`、单阶段 T3 `9/9（100%）`，12 次陷阱失败中 **11 次集中在 T1 偏移、1 次在 T4 路网**（仅 6/15 题对 Qwen 有区分度）。
- **结论**：按当前难度扩至 150 题会被判饱和或偏科；后续正式基准放宽至 `max_steps = 40` 并按 V2 生产级高阶陷阱重设计。

---

### 7.3 E1 信息对齐 7 臂诊断（百炼 `qwen4-35b-a3b` + `bwrap`，补跑 `a6` + `a7` 160 runs，累计 560 runs）

> **复现版本注**：§7.3–7.4 归档轨迹均对应 commit `61734e2`（P0 提示词与工具改造前）的 `TOOL_POINTER` / `ACTIVE_TOOL_POINTER` 与 `calibrate_raster.py` 实现。

归档于 [`results/e1_t1_qwen4_7arm/SUMMARY.md`](../results/e1_t1_qwen4_7arm/SUMMARY.md)（同批 80 实例 `1979c7873fb3`，预注册前诊断）：

| 臂 | 形态 | Pass (n/80) | 平均轮数 | 80 题费用 | `obs` | `used` | `trap` 总数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `a1_none` | 裸基线 | **37/80 (46.2%)** | 11.54 | ¥1.31 | 75.0% | 56.2% | 33 |
| `a4_tool` | 被动只读探查工具 | **43/80 (53.8%)** | 9.76 | ¥1.20 | 100.0% | 63.7% | 26 |
| `a6_tool_with_rule` | 被动工具 + stdout 附 1 条规则（通道对照） | **56/80 (70.0%)** | **9.46** | ¥1.28 | 98.8% | 85.0% | 15 |
| `a2_rules` | 系统提示词程序性规则 | **64/80 (80.0%)** | 12.50 | ¥1.65 | 98.8% | 98.8% | 1 |
| `a5_rules_tool` | 系统规则 + 被动工具 | **66/80 (82.5%)** | 10.72 | ¥1.26 | 100.0% | 98.8% | 2 |
| **`a7_active_calib_tool`** | **主动约定专用定标工具（含探查器与工具指针，非零提示）** | **67/80 (83.8%)** | **9.51** | **¥1.09** | **100.0%** | **95.0%** | **5** |

- **机制拆解**：第一周 `a4_tool < a2_rules (-26.2 pp)` 同时混杂了缺失规则内容与载体/通道差异（`a6 - a4 = +16.2 pp, p = 0.024`；`a6 - a5 = -12.5 pp, p = 0.087`，但需注意先导中 `a6` 规则仅 1 条改写且仅在有 XML 时打印，与 `a2/a5` 四条规则尚未完全信息对齐）。
- **主动约定专用工具（`a7_active_calib_tool`）的审慎解读（经四线程公平性审计修正）**：
  - `a7`（封装 Sentinel-2 换算的 `calibrate_raster.py`，非 oracle 但属**约定专用工具**，并非对 Landsat/CF 通用）相对无 K 被动工具 `a4` 为 **`+30.0 pp`（`p = 0.00001`）**，这包含“知识 + 形式”的总效应；相对同通道 `a6` 为 **`+13.8 pp`（`p = 0.0266`）**（主要来自原生 PB05 层 `+27.5 pp`，探针层为 `0.0 pp`，未经多重比较校正）。
  - **效率对照必须匹配探查器**：`a7` 工作区同时配有 `inspect_geo.py`，因此原 `a7 vs a2` 的轮数 `-23.9%` / 费用 `-34.1%` 大部分来自被动探查器本身（`a5 vs a2` 已降轮数 `-14.2%`、费用 `-23.7%`）与百炼缓存计价。**探查器匹配的 `a7 vs a5`** 上：准确率持平（`67 vs 66, p = 1.0`），轮数 `-11.3% (p = 0.24)`、总 token `-10.7% (p = 0.36)` 均不显著，唯一探查器匹配的先导效率信号为 **E1 `a7/a5` 生成 token 约 `-17.4%` 算术 / 几何均值比 `0.797`（`p ≈ 0.006`）**。
  - **调用者计数更正与口径说明**：按 `invoked_active_calib` 复算，E1 `a7` 实际调用 `calibrate_raster.py` 为 **`64/80`（采用率 80%，调用者 `0/64` 辐射陷阱，未调用 `16/80` 中 `5` 例陷阱）**（此前误记为 `75/80`）。调用与否属处理后自选变量且工具在约定内按构造正确，**“调用者零陷阱”仅作工具实现健全性检查，不作因果证据**。

### 7.4 E2a / E2c 开源权重桥接与正偏移均衡集验证（Colab G4 `Qwen/Qwen4-35B-A3B-FP8` vLLM + 本机统一 Podman 4 GB）

通过 Google 官方 `colab ssh --proxy-mode` 本地加密端口转发驱动无状态 G4 推理、本机 8 并发 Podman 4 GB 跑完 504 条轨迹（零断连、零丢档）：

1. **E2a 桥接校准（160 runs，`rq2_t1_paired80`，[`results/e2_colab_fp8_bridge/SUMMARY.md`](../results/e2_colab_fp8_bridge/SUMMARY.md)）**：
   - 吞吐实测 **327 T1 Podman 4 GB rollouts/hr**（29m19s 完赛）；
   - **发现重大服务端偏移**：开源 `Qwen/Qwen4-35B-A3B-FP8`（vLLM + Podman）在 `a1_none` 达 **55/80 (68.8%)**，比百炼 API（46.2%）高 **`+22.5 pp`（McNemar `p = 0.00393`）**，平均推理字符多 `+33.6%`（4,581 vs 3,428）；`a2_rules` 达 **70/80 (87.5%)** vs 百炼 80.0%（`+7.5 pp`, `p = 0.238`）。**红线决策**：后续正式确认性实验严禁跨商用 API 与开源 vLLM 混跑，全部锁死在固定 HF commit + vLLM + 同一 Podman 4 GB 镜像。
2. **E2c 正/负偏移均衡集 4 臂验证（320 runs，`benchmarks/t1_v2_balanced80` SHA-256 `d715201b3865`，[`results/e2c_t1_v2_balanced80_qwen4_fp8/SUMMARY.md`](../results/e2c_t1_v2_balanced80_qwen4_fp8/SUMMARY.md)）**：
   - 4 臂结果：`a1_none = 64/80 (80.0%, 12.2t, trap=10)` → `a2_rules = 67/80 (83.8%, 11.4t, trap=1)` → `a7_active_calib_tool = 68/80 (85.0%, 10.3t, trap=3)` → **`a8_active_rules_tool = 72/80 (90.0%, 10.3t, trap=0)`**（其中蜕变探针层 `a8 = 36/40 (90.0%)` vs `a1 = 28/40 (70.0%)`）；`a7` 采用率 `53/80 (66%)`、`a8` 采用率 `43/80 (54%)`，跨 E1+E2c 实际调用者合计 **`0/160`** 辐射陷阱（仅作健全性检查，不作因果证据）。生成 token `a7 vs a2` 约 `-23%`（几何比 `0.81`，**注：未匹配探查器，不可独立作为 H2 支持**），总 token 中位比 `1.003`。
   - **符号反转 `int16` 正偏移（`+500/+400`, n=12，标注为蜕变合成）**：`a1=9/12 (75%)`, `a2=10/12 (83%)`, `a7=11/12 (92%)`, `a8=10/12 (83%)`，全 320 次 **`trap_prior_memorization = 0`**。**审计记录的三项已知缺陷（在基准探针层修复）**：（a）12 例正偏移全部为 `int16` 而负偏移 27/28 为 `uint16`，dtype 与偏移符号共线；（b）匿名 XML 仍保留 `S2A`/`ESA`/`SEN2COR`/`BOA_*` 标签，匿名化尚不彻底，暂不作“无传感器先验依赖”定论；（c）`quant=5000` 在 NDVI 比值中被分子分母约掉，该探针未实际测到量化系数。
   - **防饱和警示**：开源 Qwen4-FP8 在单景 T1 上 `a1_none` 已达 80%（`native_pb05` 90%），确认性 RQ2 必须退出单景 T1，改为 V2 难度三族（R / N / S）。

### 7.5 E2b / E4 V2 Hard8 生产级 8 家族原形标定（统一 Podman 4 GB，`max_steps = 40`）

基于 [`benchmarks/gen_v2_hard8.py`](../benchmarks/gen_v2_hard8.py)（预注册前原型，`sha256=2d168932cf1e`）：

- **`Qwen/Qwen4-35B-A3B-FP8`（Colab G4 vLLM, `8 × 3 = 24 runs`, 10m01s = 144 V2 rollouts/hr）**：[`results/e4_v2_hard8_qwen4_fp8/SUMMARY.md`](../results/e4_v2_hard8_qwen4_fp8/SUMMARY.md) — 原始评分 **11/24（45.8%，Wilson 95% CI `[28%, 65%]`）**（修完下述 `v2_07` 端点等瑕疵后可辩护区间约 11–13/24）。
- **`google/gemini-3.8-flash`（Vertex AI, `T=1.0`, `8 × 1`）**：[`results/e4_v2_hard8_gemini38_flash/SUMMARY.md`](../results/e4_v2_hard8_gemini38_flash/SUMMARY.md) — 修复 `v2_04` 标签歧义后为 **7/8（87.5%，平均 36.0 轮 = 预算 0.90×）**，凡交卷的 7/7 全对（连同 `proto15` 共 20/20 全对），唯一失败的 `v2_06` 实为 40 步耗尽而非命中设计陷阱。
- **独立对抗审计发现的 Hard8 缺陷（见 [`docs/gemini-review/01-fairness-audit.md`](./gemini-review/01-fairness-audit.md) 与 [`02-v2-expansion.md`](./gemini-review/02-v2-expansion.md)）**：
  1. `v2_06` 柏林源景 `B04.tif` 实为 `EPSG:32632`（代码误称 `crs33`），参考在 32632 计算而题面要 32633 且未给目标网格原点（扫 25 种原点 4 种误判），**作废并以 N1 替代**；
  2. `v2_07` 采用 `exact_times=0` 且 `end_time=25:00:00` 恰为 600s 整数倍，导致 Qwen `a02` 在 8 条 600s 线路各 `+1` 判错（须改 `exact_times=1` 并错开端点）；
  3. `v2_08` GeoTIFF `DESCRIPTION` 标签直接泄露公式 `H = h_ellipsoidal_WGS84 - N`，且双线性采样 DEM 会判错 10/46 字段（降格为易题锚点，由水尺连通淹没族 N6 替代）；
  4. `v2_03` 存在 `highway=busway`（排除后 5/40 目标判错，最大差 575 m）与 `access=customers` 口径未写死；`v2_04` 用 `buffer(0)` 修复蝴蝶结自交多边形会判错 14/23 区且 `cooling_overlay` 语义有歧义（须在 E3 前明确 OGC/GEOS `make_valid` 修复语义、重命名 designation 并补 `valid_*`）；
  5. 除 `v2_01` 外其余 7 题均未登记 `valid_*` 合法替代变体（`valid_ok` 为空真），且 8 个题面均残留规程剧透。后续 V2.1 扩库（N1–N6）强制执行 P1–P8（证据在数据不在题面、静默型陷阱为主、每族 ≥ 2 个 `valid_*` 变体、不变性过滤）。

---

## 8. Phase-3 E3 定盘、RQ2 试点校准与 `prereg-v1` 预注册台账（2026-12-12 至 2026-12-15）

> **反泄露与冻结边界说明**：`rq2-spec-v0`（四大知识胶囊 `K_R/K_N/K_S/K_N4` 与主动工具契约）在 E3 启动前冻结；截至 2026-12-15，团队未读取 `evolution/e3_s900*/` 内任何进化提示词或工具源码（仅核查 `result.json` 结构化运行字段），四大胶囊 UTF-8 字节与 SHA-256 自 `rq2-spec-v0` 至 `prereg-v1` 保持 0 字节变更。

### 8.1 E3-0 N6 门控与 E3 Stage-1 期中止损（`b134ff1`，定盘 Plan A）

按 [`docs/E3_PLAN_V1.md`](./E3_PLAN_V1.md)（`e3-plan-v1` tag `6902ea9`）在保留种子段 `9000–9099`（非 RQ2 题族 `e3_pop`、`e3_vec`、`e3_flood`）执行配对进化测试（`Qwen/Qwen4-35B-A3B-FP8`，Colab G4 vLLM + Podman 4 GB；结果归档于 [`results/e3_stage1_plan_a/`](../results/e3_stage1_plan_a/)）：

- **E3-0 N6 标定门（`e3_0_n6_gate.json`）**：裸 `gen_00` 在 7 道 `e3_flood` 训练+选择实例上运行 `7 × 2 = 14` 次，通过 **`4/14 = 28.57%`**（落入预承诺 `[25%, 75%]` 区间，`use_n6 = true`，启用 `splits_primary.json`）。
- **Stage-1 期中结果（`e3_stage1_report.json`，种子 `9001, 9002`，共 1,170 次新 rollout，活跃挂钟 `18,786.3 s` = `224.2 rollouts/hr`，元模型提案格式成功率 `20/20 = 100%`）**：
  - 全局 `gen_00` 留出基线：近迁移 `28/72 = 38.89%`（Helsinki + Melbourne，18 题 × 4），远迁移 `20.83%`。
  - **`evolve-tools`**：`9001` `38.89% → 44.44%`（`+5.55 pp`，接受 1 个被动探查工具 `geo_utils.py`）；`9002` `38.89% → 38.89%`（`0.00 pp`，0 接受）；原始双种子均值 **`+2.78 pp`**。
  - **`evolve-prompt`**：`9001` `38.89% → 13.89%`（原始 `-25.00 pp`，接受 2 代）；`9002` `38.89% → 30.56%`（`-8.33 pp`，接受 1 代）；原始双种子均值 **`-16.66 pp`**，原始配对差 `d_bar = +19.44 pp`。
  - **期中裁决**：`max(mean_gain_tools, mean_gain_prompt) = +2.78 pp < +3.00 pp`，触发预承诺无效性止损（**`STOP_FUTILITY -> PLAN_A`**），终止 Plan B 升格，确认性 $\alpha = 0.025$（单侧）全额分配给 RQ2，RQ1 定为 5 种子描述性分析。
- **外部复核基础设施披露与插补敏感性（P1 / P5 / P6，详见 [`prereg/DEVIATIONS.md`](../prereg/DEVIATIONS.md) §1）**：
  1. **P1（`e3_s9001_prompt` 18 次连接中断披露）**：扫描全部 1,550 份 E3 `result.json` 确认，`e3_s9001_tools`、`e3_s9002_prompt`、`e3_s9002_tools`、`e3_global_gen00` 与 `e3_0_n6_gate` 均为 **0 次** `api_error`/`transport_error`/`llm_turns==0`；仅 `e3_s9001_prompt` 存在 **18 次** `termination="api_error"`：
     - `gen_04/heldout`：**12 次**（`e3_pop_08_hel_350m`..`e3_pop_13_mel_300m` × `a01, a02`），`llm_turns = 0`、`seconds ∈ [25.5, 26.8]`（隧道瞬断导致 TCP `Connection refused` 耗尽 4 次重试后记败）；
     - `gen_05/selection`：**6 次**（`e3_flood_04..07`），`llm_turns ∈ [9, 18]`、`seconds ∈ [139.2, 167.3]`（4/6 已产出 `answer.json`），中途断连导致 `gen_05` 选择门拒收结果不确定。
     - **插补复算**：用全局 `gen_00` 在同批近迁移 `e3_pop` 上的基线通过率（`6/24 = 25.00%`，即 `+3.0` 次通过）插补上述 12 次零轮运行后，`e3_s9001_prompt` `gen_04/heldout` 修正为 `8/36 (22.22%, -16.67 pp)`，双种子 `mean_gain_prompt` 由 **`-16.66 pp` 修正为 `-12.50 pp`**，`d_bar` 由 **`+19.44 pp` 修正为 `+15.28 pp`**（即便对 12 次做极端 100% 通过插补，`mean_gain_prompt` 仍 `<= 0.00 pp < +3.00 pp`，**`STOP_FUTILITY -> PLAN_A` 裁决严格不变**）。
  2. **P5（城市迁移与小样本选择噪声未分离说明）**：`splits_primary.json` 训练（`n=9`：Vienna 6, Berlin 3）与选择集（`n=12`：Vienna 6, Berlin 6）均在训练城市，而近迁移留出集（`n=18`：Helsinki 9, Melbourne 9）同时更换了城市且未设同城留出对照，加之 `evolve.py` 接受门允许 `1.0 * SE` 或效率平局晋级（`delta >= 0` 且轮数 `<= 0.85×`），因此 E3 提示臂留出回退**尚未在统计上分离跨城分布偏移与小样本选择均值回归**，不做单独因果归因。
  3. **P6（运行前工程提交见证）**：`6902ea9..b134ff1` 之间合入 3 项运行前沙箱/超时/JSON 解析加固提交，裁决脚本 `analyze_e3.py` **0 行变更**（逐项说明见 [`prereg/DEVIATIONS.md`](../prereg/DEVIATIONS.md) §1）。

### 8.2 RQ2 Pilot v0 单模型基线试跑（`9b152c9`，`Qwen4`，264 次，种子 `8001..8096`）

归档于 [`results/rq2_pilot_v0_qwen4/`](../results/rq2_pilot_v0_qwen4/)（54 实例：`R/N/S` 各 `16 × 5` 臂 + `R_oos` `6 × 4` 臂）：

| 题族 | `a1_bare` | `a4_passive` | `a5_passive_ksys` | `a6_passive_kstdout` | `a7_active` | G1–G5 诊断与校准触发点 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **R** (n=16) | 12.5% | 18.8% | 75.0% | 18.8% | 56.2% | G1/G2/G4/G5 过；**G3 未过**（`radiometry.py` 原始记 5/16，剔除 1 例 `grep/sed` 读源码后真实执行 **4/16 = 25.0%**） |
| **R_oos** (n=6) | 100.0% | 83.3% | 100.0% | — | 100.0% | 越界负对照全通（`0` 次误伤） |
| **N** (n=16) | 6.2% | 18.8% | 81.2% | 12.5% | 100.0% | G3/G4/G5 过；**G1/G2 略低**（`a1` 差 1 题满 10%；细粒度禁行/支路错落入 `near_miss`；`a6` 仅 2/16 调 `inspect_geo.py`） |
| **S** (n=16) | 68.8% | 68.8% | 75.0% | 50.0% | 93.8% | G3/G5 过；**G1/G2/G4 未过**（`h1/h2` 裸模 10/10 饱和；`h3` 夏令时 `a1=1/6, a5=2/6` 命中 PEP-495 挂钟减法陷阱，`a7=5/6`） |

### 8.3 Stage 2 无混杂校准（`e5db0c5`）与 Stage 3 双模型 Pilot Retry v1（`f6a01b4`，624 次，`81.77 CU`）

Stage 2 在保持 4 个知识胶囊 0 字节改动的前提下，为 `a6` 增配对称只读工具 `domain_ref.py` + `inspect_geo.py` 首字节置顶胶囊，补齐 `radiometry.py` 传感器格式名，加固 `annotate_trajectory_v2` 真实子命令判定，并在互不重叠种子段 `8101..8196` 生成 54 道 `rq2_rns_pilot_retry`（登记后销毁账本达 348 题）。Stage 3 在单张 Colab G4（固定 `vllm==0.35.0rc1.dev910+g807e9d0be`）完成 624 次运行，归档于 [`results/rq2_pilot_retry_v1/`](../results/rq2_pilot_retry_v1/)：

1. **Model-2 §4.4 准入冒烟（24 道已销毁 `a1_bare` 旧题）**：
   - 首选 `RedHatAI/Muse-Glimmer-30B-FP8-block@982206fc`：**未通过吞吐门控**（工具调用合规 `781/781 = 100%`，`0` API 错，但 `11/24` 触及 900s `wall_timeout`、交卷率仅 `14/24 = 58.3%`，实测挂钟吞吐 **`27.8 rph < 60 rph`**）。
   - 预注册替补 `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@24225d6f`：**4/4 全项通过**（工具调用合规 `377/377 = 100%`，交卷率 `24/24 = 100%`，`0` 超时，`0` API 错，实测挂钟吞吐 **`80.4 rph`**），按规则锁定为正式 Model 2。
2. **Retry v1 双模型结果**：
   - **Family N（`osm_graph.py`）—— 双模合并 5/5 门控全过（就此锁定，不再重调）**：`qwen4` `18.8 / 18.8 / 68.8 / 56.2 (100% 读胶囊) / 93.8%`（`a7/a5` 生成 token GMR `0.5254` [`-47.5%`]）；`gemma4` `18.8 / 6.2 / 37.5 / 31.2 (25% 读) / 93.8%`（token GMR `0.3822` [`-61.8%`]）；合并 `G2=65.4%, G3=100%/100%, G4=+40.6 pp, G5=23.9%`；构念效度冒烟（4 道 `h2` 硬题）双模型均跑出 **`a7_opaque = 4/4 (100%)` vs `a4_decoy = 0/4 (0%)`**。
   - **Family R v1**：`qwen4` `a7` 调用率仍为 `25.0%`（4/16），`gemma4` 调用率 `0.0%`（0/16）且 `a1=0.0%`（合并 `3/5`，`G1/G3` 未过）；`R_oos` 双模型全臂 `100.0%`（但 `0/12` 次调用 `radiometry.py`）。
   - **Family S v1**：生成器将发车模板 `stop_times[0]` 改为非零时刻（`06:00:00` / `05:00:00`），引发相对偏移歧义，导致 `a5` 跌至 `12.5%`（`qwen4`）/ `6.2%`（`gemma4`）且 `unmatched = 69.2%`（合并 `1/5`）。

### 8.4 Stage 4 R+S 靶向校准复测 v2（`5d6c874` / `22c592c`，364 次，`43.01 CU`）与 B4 复算终表

Stage 4 保持 `N` 族与 4 个胶囊原文不变：将 S 族发车模板起点恢复为 `00:00:00` 并退栈 3 道 `h1` 基线题，为 R 族设置 3 道纯 `PB 03.01`（无偏移）`h1` 题，统一 7 个带工具臂的系统提示工具发现抬头与分族格式名 `DOMAIN_REF_SIGNATURES`，修复 `inspect_geo.py` 单文件参数处理，为 `gtfs_service.py` 增加逗号多日期去重，并在互不重叠种子段 `8159..8190` 生成 32 道 `rq2_rns_pilot_retry_v2`（销毁账本达 **380 题**）。先经 `gemma4 r-sanity`（12 次，`4/4 = 100%` 调用，`75%` 通过）验证后跑完双模复测，归档于 [`results/rq2_pilot_retry_v2/`](../results/rq2_pilot_retry_v2/)。

经 Stage 5 `opus-gate` 修复 `_split_shell_clauses` 未加引号 `#` 注释撇号解析 bug（**B4**，找回 `gemma4` 在 `rq2_r_008` 与 `rq2_r_012` 的 2 次真实调用）并重算磁盘 JSON 后的最终试点门控记录如下：

| 题族（来源池） | 模型 | `a1` / `a4` / `a5` / `a6` / `a7` 通过率 | `a6` 读胶囊率 | `a7` 调用率（`rc0\|inv`） | `a7/a5` 生成 Token GMR | 锚点冒烟 `a7_opaque` / `a4_decoy` | 单模门控 | **双模合并门控（标准口径）** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **R** (`retry_v2`) | `qwen4`<br>`gemma4` | `31.2 / 56.2 / 81.2 / 68.8 / 81.2%`<br>`12.5 / 18.8 / 75.0 / 37.5 / 50.0%` | 87.5%<br>43.8% | 75.0% (100.0%)<br>**62.5% (80.0%)** | 0.7233 (-27.7%)<br>0.9451 (-5.5%) | 75.0% / 25.0%<br>0.0% / 0.0% | **5/5**<br>4/5 | **4/5**（G1/G2 `80.0%`/G4 `+40.6pp`/G5 `27.0%` 过；**G3 `68.75%` [22/32] / `90.91%` [20/22]** 双子项略低） |
| **N** (`retry_v1`) | `qwen4`<br>`gemma4` | `18.8 / 18.8 / 68.8 / 56.2 / 93.8%`<br>`18.8 / 6.2 / 37.5 / 31.2 / 93.8%` | 100.0%<br>25.0% | 100.0% (100.0%)<br>100.0% (100.0%) | 0.5254 (-47.5%)<br>0.3822 (-61.8%) | 100.0% / 0.0%<br>100.0% / 0.0% | 3/5<br>**5/5** | **5/5 全过**（G2 `65.4%`, G3 `100%/100%`, G4 `+40.6pp`, G5 `23.9%`） |
| **S** (`retry_v2`) | `qwen4`<br>`gemma4` | `12.5 / 12.5 / 75.0 / 81.2 / 93.8%`<br>`0.0 / 0.0 / 18.8 / 37.5 / 56.2%` | 100.0%<br>81.2% | 100.0% (100.0%)<br>100.0% (100.0%) | **0.2401 (-76.0%)**<br>0.5162 (-48.4%) | 100.0% / 0.0%<br>100.0% / 0.0% | **5/5**<br>2/5 | **2/5**（G3 `100%/100%`, G4 `+40.6pp` 过；`gemma4` 裸考 `0%` 致合并 G1/G2 `43.3%`/G5 `52.9%` 未过） |

*(注：单模合计 `qwen4` 为 **`13/15`**，`gemma4` 为 **`11/15`**；全表 6 个单元中，`a5 - a4` 6/6 为正、`a7 - a6` 6/6 为正、`a7/a5` Token GMR 6/6 小于 1，`a7 - a5` 6 单元等权均值为 **`+18.8 pp`**。)*

- **试点超时与上下文溢出精细取证（P4 & P8，跨 `v1` 624 次 + `v2` 364 次 = 988 次，无任何 `Connection refused`）**：
  - **上下文超限（`maximum context length`）**：共 `4/988` 次，全部发生在 `v1` `gemma4 × N`（`a5 = 3/16, a6 = 1/16`，`65,537 > 65,536` tokens；`v2` 为 `0` 次）。
  - **`qwen4 × S` 单步 180s HTTP `ReadTimeout`（P4）**：跨 `v1 + v2` 共 **`13` 次**（`v1 = 10`：`a1=2, a4=3, a5=4/16, a6=1, a7=0`；`v2 = 3`：`a1=1, a4=1, a5=0/16, a6=1, a7=0`；**`a7` 为 `0` 次**，`R/N` 及 `gemma4` 均为 `0` 次，其中 `11/13` 发生在 `h3` 夏令时题）。根因：`vllm` 端点不消费 `thinking_budget=6144`，非 `a7` 臂调试夏令时脚本时偶发生成 `10k–12.3k` 思维链 token，在 12 并发（`~50–65 tok/s/seq`）下超过单次请求 `http_timeout_s = 180s`。
  - **`gemma4 × S a5` 900s 整题挂钟熔断（P8）**：`v1` 为 **`4/16`**，`v2` 为 **`3/16`**（为此在 `PREREG_V1.md` §4.4 预注册了 `wall_timeout_as_missing` 与留一单元 `leave_one_cell_out_H1` [`drop_S_gemma4`, `drop_R_gemma4`] 敏感性分析）。

### 8.5 Stage 5 `opus-gate` 独立终审、`prereg-v1` 冻结与 300 题确认性题池生成（`cdeeeef` / `2d0ad41` / `df450f9`）

1. **`opus-gate`（Claude Opus 5.5）两轮只读终审**：首轮提出 B1–B7 七项阻断修复（精确臂键名匹配防 `a4_decoy` 串台、CPMP 优效性移入描述性以保单侧 FWER $\le 0.025$、`context_overflow` 与 `transport_error` 拆分及 H2 零 token 熔断、`# Let's` 注释解析修复与重算、冻结编排器 `run_rq2_confirmatory.py` 与本地 `tool_chat_template_gemma4.jinja`、刷新 21 项 SHA-256 与诚实试点披露、正式阶段取消 `R_oos`），二轮纯 Diff 复核确认 B1–B7 闭合及 6 项打磨细节合入后给出 **`VERDICT: APPROVE_PREREG_V1`**。
2. **`prereg-v1` 附注标签冻结**：原子提交 `cdeeeef2bbe9bcccab98b07f66461b3b97f22ca3`，附注标签 `prereg-v1` 对象 `2d0ad4190dbeab1592313ba40aeedd2cd0bd14b6`（`docs/PREREG_V1.md` §7 末尾两项打标后核对清单已在 [`prereg/DEVIATIONS.md`](../prereg/DEVIATIONS.md) §2 完成时间线见证，P11 闭合）。
3. **打标后密封题池生成（`benchmarks/rq2_rns_confirmatory/`，归档于 `df450f9`）**：
   - 在无网 `localhost/geo-rsi-sandbox:v1` 内经 `_assert_confirmatory_prereg_ready` 校验 `prereg-v1` 标签与 9 路径代码哈希通过后生成（晚于 `prereg-v1` 标签时间戳 `+15.4s..+200.4s`）：共 **300 题**（`R`: `7000..7099` [`25/38/37`]；`N`: `7100..7199` [`40/60`]；`S`: `7200..7299` [`25/35/40`]；`R_oos = 0`；每族四城 `25/25/25/25`）。
   - 质检与零重叠：**`300/300 quality_ok == True`**，`weak_traps == []`，`n_valid_variants >= 2`，`min_pairwise_sep = 1.6200 >= 1.5`，对比 `BURNED_REGISTRY.json` 全部 **380 道试点旧题 `collisions == 0`**。
   - 密码学指纹：`manifest.json` 内部 SHA `fe10941ad2657349c3abad70499e8b8c20d68be43be3d1dea0cdebac049f085c`（文件 SHA `79b4a63d659a9aec20ac9a1efca8b0545b0df037496c50add2543aa211fe46c2`）；确定性锚点子集 `anchor_subset_40.json`（120 题：`R 10/15/15, N 16/24, S 10/14/16`，四城 `10/10/10/10`）内部 SHA `4d6bb499b13092fbee25eb82110d4c91aec275143ba93d38eff54926aa9544a2`（文件 SHA `5ae39120eef33ff6cd449b269e3eff33ca8dfd858a70030138335beaff2a2f9e`）。

### 8.6 Stage 6 确认性实验当前状态与待办行动清单（截至 2026-12-15）

- **Stage 6 执行状态**：**`0 / 3,600` 次确认性 rollout 已执行**。2026-12-14 晚因 Colab G4/H100 共享高阶 GPU 池高峰期返回 HTTP `503`，已按用户指令安全停止后台退避计时器并干净驻车（当前活跃 Colab 会话 `0` 个，消耗速率 `0.00 CU/hr`，账户余额 **`764.95 CU`**；按实测 `~12.35 CU/hr` 折算，跑满 3,600 次确认性实验预计需 **`~300–390 CU`**，额度充裕）。
- **Stage 6 开跑前及后续 RQ1 / V2.1 工程待办核对表**：
  1. **P3（Stage 6 隧道看门狗与零轮断连恢复）**：启动 `run_rq2_confirmatory.py` 时并行挂载非冻结外部守护脚本 [`colab/watchdog_vllm.sh`](../colab/watchdog_vllm.sh)，连续 2 次 `/v1/models` 探测失败即终止主控进程（防止 SSH 断连期间耗尽 `attempt_retries_used == 2` 将批量 `Connection refused` 固化进缓存）；按 [`prereg/DEVIATIONS.md`](../prereg/DEVIATIONS.md) §3 预声明规则清理并重跑任何 `llm_turns == 0` 的 `ConnectError` 记录。
  2. **P4（Stage 6 `transport_error` 子类分账与 `prereg-v1.1` 闭环）**：确认性结果须按臂分列 `transport_error` 三种子类（`connect_error` / `read_timeout` / `http_5xx`），并在正文中与主分析并列报告 `itt_transport_missing_as_fail`（防范 `qwen4 × S` 非 `a7` 臂长思维链超时造成的不对称缺失）；数据前决策槽已于 `0 / 3,600` 通过 **`prereg-v1.1`** 闭环，仅将 `http_timeout_s` 从 `180.0 s` 提升至 **`360.0 s`**（`cmd_timeout_s = 180` 与其余全部冻结项不变，见 `prereg/DEVIATIONS.md` §3.2）。
  3. **P2（RQ1 5 种子描述性实验前加固 `evolve.py`）**：在 Stage 6 完成后，为 `evolve.py` 与 `run_e3_stage.py` 补齐 `transport_error` / `llm_turns == 0` 重试与熔断守卫。
  4. **P9（Stage 6 后双账本零重叠校验）**：Stage 6 期间保持冻结 `BURNED_REGISTRY.json`（380 题）不变；之后建立 `BURNED_REGISTRY_POSTPREG.json`（纳入 `7000–7299` 共 300 道确认性实例，合计 680 题），强制后续 V2.1 与 5 种子 RQ1 题池同时对两本账本断言 `collisions == 0`。
  5. **P10（V2.1 扩库前修复 `gen_v2_hard8.py` 遗留项）**：修复 `v2_06` 柏林源景 `EPSG:32632`（`T32UQD`）与题面 `EPSG:32633` 的投影不一致及 `v2_07` `end_time="25:00:00"` 边界设置，并对齐 `splits_primary.json` 中远迁移引用的旧目录名。




