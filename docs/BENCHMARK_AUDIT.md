# 现成开源 GIS Agent 基准核查记录

设计实验前，我们对五个主流地理空间 / 地球观测 Agent 基准做了源码与日志级核查。结论是：**这些基准都不适合直接用来比较“文字规则”和“可执行工具”：有的只能调用固定接口，有的主要靠视觉模型看图打分，有的已被新模型做满，而且评分器有漏洞。**

## 1. 核查总表

| 基准 | 状态 | 任务与评分方式 | 核查结论 | 能不能用 |
| --- | :---: | --- | --- | --- |
| **GISAgentBench** (`arXiv:2608.01645`) | 349 题，提供 128 个现成接口 | 按容差检查输出文件 | 核查时代码尚未公开；论文里最好的成绩是 `32.7%`（2026-08，早于 Gemini 4） | 作为相关工作引用，判分方式可靠 |
| **ScienceAgentBench（GIS 子集）** | 开源 | Python 脚本生成 + 执行 | `verified`（102 题）含 27 道 GIS 题，其中 **24/27（88.9%）为画图题（GPT-4o 看图打分）**，纯数值题仅 3 题（`#21`、`#53`、`#87`） | 不适用（视觉模型打分噪声大，纯数值题太少） |
| **GABench** | 开源 | 地理分析任务 | **53/57（93.0%）** 靠视觉模型看图打分 | 不适用 |
| **GeoNatureAgent Benchmark** | 开源 | 固定工具调用 + 正则抽取 | 核查作者仓库自带的 Claude Opus 5.5 103 题日志：表面 `58/103`，但 **39/45 错例是评分器 bug**，真实正确率 **>94%** | 不适用（题目已被做满，评分器不可靠） |
| **Earth-Bench（Earth-Agent, ICLR 2026）** | 开源 | 固定 MCP 工具链 + 选择题 | `evaluate/end_to_end.py` 仅匹配 `<Answer>[A-F]</Answer>`，`benchmark/model_results.csv` 预缓存工具输出 | 不适用（非真实多步代码执行） |

## 2. `GeoNatureAgent_Benchmark` 45 个错例拆解

直接审计 `gabrielireland/GeoNatureAgent_Benchmark` 仓库内置日志（`benchmark/ablations/v7_tool_missing/before_after/results_v7/results.jsonl`，Claude Opus 5.5，103 题，记分 `58/103`，失败 45 题）：

| 错例原因 | 数量 | 占 45 错例比例 | 典型例子 |
| --- | :---: | :---: | --- |
| 正则漏抓表格 / 加粗数字 | **17** | 37.8% | 模型给出 `\| Eligible \| 67.5% \| 69.1% \|` 或 `**70.0 %**`，正则返回 `None` |
| 多用 1–2 轮工具触发上限 | **14** | 31.1% | 答案完全正确，但撞到写死的 `max_rounds` |
| 西语 / 葡语重音字母被判错 | **6** | 13.3% | 模型写标准拼写 `Córdoba`、`Cáceres`、`Évora` 等，评分器只认 ASCII |
| 同义词未命中固定子串 | **2** | 4.4% | 答 `"no municipality"` 未包含子串 `"not"` |
| 其余数值偏差 | **6** | 13.3% | 其中 3 例同时存在重音漏抓 |

39/45（86.7%）错例源于评分脚本漏洞；扣除后真实通过率超过 **94%**。

## 3. `Earth-Bench` 源码核查

核查 `opendatalab/Earth-Agent`（ICLR 2026）确认：
1. `evaluate/end_to_end.py` 的 `extract_answer_from_text()` 只用正则抓 `<Answer>([A-F])</Answer>` 或末尾单字母 `[A-F]`；
2. 仓库自带 `extracted_tool_calls_GT.json` 与 `benchmark/model_results.csv`（预存固定输出字典），无法检验 Agent 编写、调试真实地理空间 Python 计算流水线的能力。

## 4. 结论

我们没有套用现成榜单，而是自建了一套基准：模型在断网容器里写代码，答案由脚本按容差判分，文字规则和可执行工具的内容保持一致。研究问题见 [RESEARCH_PLAN.md](RESEARCH_PLAN.md)，结果见 [EXPERIMENTS.md](EXPERIMENTS.md)。
