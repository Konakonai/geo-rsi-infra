# 受控实验与日志归因报告（Controlled Experiments & Forensic Analysis）

本文档汇总 2026-12-05 至 2026-12-07 期间在维也纳真实多步地理空间任务上完成的全部对照实验（含闭源强模型参考、`Qwen4-35B-A3B` 62 次完整运行及 2×2 因果消融），所有成绩均由离线真值评分器（`score_subagent_runs.py`）客观判定，无 VLM 主观打分、无测试集泄露。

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
| **`E2`** (`e2_meta_rsi_toolkit`) | `E1` 自反思文本 + 通用只读检查工具 `inspect_geo.py` | **4/4 (100%!)** | 0/4 | 0/4 | 0/2 | **4/14 (28.6%)** | ¥0.86 |
| **`E3`** (`e3_toolkit_only`) | 仅加通用只读检查工具 `inspect_geo.py`（2×2 消融对照） | **2/4 (50%)** | — | — | — | 2/4 | ¥0.09 |

- **62 次完整运行总计估算花费：¥2.99 RMB**（单次探针平均约 **¥0.048**）。
- 可审计的结果清单与评分文件已全部归档至 [`results/`](../results/)。

---

## 4. 2×2 因果消融拆解（`t02_probe_offset`）

加上此前 25 步 Markdown 原型（`2/4`），在没有通用工具的 **4 组独立实验（共 16 次运行）** 中，`Qwen4-35B-A3B` 在 `t02_probe_offset` 上惊人稳定地锁死在 **50%（每组都是 2/4，合计 8/16）**。而在安全沙箱内核上的 2×2 消融精准拆出了因果机制：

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
由于 `MTD_MSIL2A.xml` 前面匹配 `reflectance`/`B04`/`B08` 的标签超过 40 行，**`| head -40` 直接把后面的 `<BOA_ADD_OFFSET> = -1000` 截断丢弃**。模型误以为“已查完元数据且无偏移量”，导致 713/1,066 个公园精准踩坑（`trap_no_offset`）。

而 `inspect_geo.py` 使用标准 XML 解析器在 **0.94 秒**内结构化输出所有 `offset/quantif/baseline` 标签，与 `meta_rsi_v1` 的“核验符号与数值”纪律形成互补，才将通过率从 50% 拉到 **100%（4/4）**，并把耗时压至 `Gemini-4-Hydrogen`（4–5 分钟）的约 **1/10**。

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
