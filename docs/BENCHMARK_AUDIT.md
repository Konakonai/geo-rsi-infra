# 现成开源 GIS Agent 基准逐项实证核查（Benchmark Audit）

在正式设计自我改进（RSI）实验前，我们对五个主流地理空间 / 地球观测 Agent 基准做了逐一源码与日志级核查，核心结论是：**现有现成基准或闭源、或严重依赖视觉大模型看图打分、或已在新模型上饱和且评分器存在明显缺陷，均不适合直接作为可执行代码型 RSI 的主评测榜单。**

---

## 1. 核查总表

| 基准 | 开源状态 | 任务与评分形态 | 核查结论 | 是否适用代码型 RSI |
| --- | :---: | --- | --- | :---: |
| **GISAgentBench** | 未开源 | 多步 GIS 流程 | 论文声称开源但仓库未发布，发邮件联系作者无回复 | 不可用 |
| **ScienceAgentBench（GIS 子集）** | 开源 | Python 脚本生成 + 执行 | `verified`（102 题）含 27 道 GIS 题，其中 **24/27（88.9%）为画图题（GPT-4o VLM 评 PNG）**，纯数值题仅 3 题（`#21`、`#53`、`#87`） | 不适用（VLM 噪声大、纯数值样本太少） |
| **GABench** | 开源 | 地理分析任务 | **53/57（93.0%）** 依赖 VLM 视觉打分 | 不适用 |
| **GeoNatureAgent Benchmark** | 开源 | 固定工具调用 + 正则抽取数值/地名 | 核查作者仓库自带的 Claude Opus 5.5 103 题日志：表面 `58/103`，但 **39/45 错例是评分器正则/重音/轮数上限 bug**，真实正确率 **>94%** | 不适用（已饱和且评分器脆弱） |
| **Earth-Bench（Earth-Agent, ICLR 2026）** | 开源 | 固定 MCP 工具链 + 选择题 | 核查仓库源码：`evaluate/end_to_end.py` 仅匹配 `<Answer>[A-F]</Answer>` 单选字母，`benchmark/model_results.csv` 预缓存工具输出 | 不适用（非真实多步代码执行） |

---

## 2. 重点核查实录：`GeoNatureAgent_Benchmark` 45 个错例逐条拆解

为避免盲目下载 540 MB Zenodo 影像并浪费 API 费用，我们克隆 `gabrielireland/GeoNatureAgent_Benchmark` 后直接审计了其仓库内置的最新 post-publication 评测日志（`benchmark/ablations/v7_tool_missing/before_after/results_v7/results.jsonl`，模型：Claude Opus 5.5，103 题，官方记分 `58/103`，失败 45 题）。

逐条比对模型原始回答与评分器抽取结果后，45 个“失败”的真实构成如下：

| 错例归因 | 数量 | 占比（占 45 错例） | 典型证据 |
| --- | :---: | :---: | --- |
| **评分器正则漏抓表格/加粗数字** | **17** | 37.8% | 模型答案明确给出精确数字（如 `\| Eligible \| 67.5% \| 69.1% \|` 或 `**70.0 %**`），但正则返回 `found_pct: None` |
| **仅因多用 1–2 轮工具被判错** | **14** | 31.1% | 最终答案完全正确，但触发了写死的 `max_rounds` 阈值 |
| **地名标准重音字母被判错** | **6** | 13.3% | 模型输出标准西语/葡语拼写（`Córdoba`、`Cáceres`、`Évora`、`Setúbal`、`Santarém`），评分器仅认去重音 ASCII |
| **同义词未命中固定子串** | **2** | 4.4% | 例如回答 `"no municipality"` 而未包含子串 `"not"` |
| **其余潜在数值偏差** | **6** | 13.3% | 6 例中仍有 3 例同时存在 `Cordoba`/`Caceres` 重音漏抓（`found=None`） |

**结论**：39/45 错例（86.7%）属于评测脚本自身缺陷；扣除后，2026 年模型在 `GeoNatureAgent` 上的真实通过率超过 **94%**，已完全饱和。

---

## 3. 重点核查实录：`Earth-Bench` 源码核查

直接检索 `opendatalab/Earth-Agent`（ICLR 2026）仓库结构与评估脚本，确认以下事实：
1. **选择题评测**：`evaluate/end_to_end.py` 中的 `extract_answer_from_text()` 仅使用正则提取 `<Answer>([A-F])</Answer>` 或最后一个独立字母 `[A-F]`；
2. **预缓存工具与固定轨迹匹配**：仓库根目录包含 `extracted_tool_calls_GT.json` 与 `benchmark/model_results.csv`（预存了分类/检测模型的固定输出字典），评测偏向固定 MCP 工具序列与选择题，无法考察 Agent 编写、调试、验证真实地理空间 Python 计算流水线的能力。

---

## 4. 对本课题实验设计的直接推论

结合上述核查与我们对强闭源模型（`Haiku 5.5`、`Gemini-4-Hydrogen`）在维也纳多步真实数据上的摸底：
- **强闭源模型**在“口径清晰、藏有 1–2 个常规 GIS 陷阱”的题上已接近满分（`Haiku 5.5` 路网单行道与立交拓扑探针 `8/8`；`Gemini-4-Hydrogen` Sentinel-2 偏移探针有效 `7/7`），其痛点主要是**每次从头试错 8–12 轮、耗时 4–5 分钟的效率成本**；
- **开源中小模型（`Qwen4-35B-A3B`，单次约 ¥0.05）**在完全客观、精确数值核对的真实地理计算任务上，干净基线仅 **28.6%（4/14）**，暴露了遥感偏移符号误判、GTFS 站台细则遗漏、60 万节点路网拓扑错误（`trap_endpoints_only`、`trap_noded_crossings`）等真实专业瓶颈。

因此，本课题放弃追逐有缺陷的现成榜单，转而围绕 **OS 沙箱评测内核 + 去剧透客观可验证的多步真实地理代码任务 + 开源中小模型非饱和基线** 开展评测与诊断研究。

> **Phase-3 审计加深与基准扩展计划**（详见 [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md)）：面向 NeurIPS 2027 E&D，我们将在第 3–5 周并行做厚上述审计（使用修正评分器全量重算 `GeoNatureAgent`、测算 `ScienceAgentBench` GIS 子集的 VLM vs 人工判分一致性并联系原作者），同时将自有基准扩充至 4 城市约 150 题去剧透主生态池 + 16–20 题“读取 vs 记忆先验”专项蜕变探针，配套五态阈值评分器公开发布。
