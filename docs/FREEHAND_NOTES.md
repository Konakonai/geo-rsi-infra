# Freehand 精读笔记：当“苦涩的教训”降临 Agent 脚手架

> **论文**：*Freehand: The Bitter Lesson Comes to Agent Harnesses*（Microsoft Research、西安交通大学、浙江大学、复旦大学，2026 年 12 月 1 日提交）
> - arXiv 摘要页：<https://arxiv.org/abs/2612.02442>
> - arXiv 全文 HTML：<https://arxiv.org/html/2612.02442v1>
> - arXiv PDF：<https://arxiv.org/pdf/2612.02442>
> - 官方开源仓库（MIT 协议，实测版本 `v0.1.5`）：<https://github.com/microsoft/FreeHand>
> - 项目主页：<https://microsoft.github.io/FreeHand/>
> - 作者：Zezi Zeng, Yuke Zhao, Muzhao Tian, Yifan Yang, Qi Dai, Bei Liu, Kai Qiu, Bohan Zhuang, Jihua Zhu, Chong Luo（注：仓库 BibTeX 还包含工程共同贡献者 Zhaoxin Luo, Ji Li, Rao Fu, Carlos Castro, Shengyu Fu）
> - 所属系列：微软研究院 **AgentOpt** 系列（`SkillLens` / `SkillOpt` / `Resource2Skill` / `EnvOpt` / `EvalOpt` / **`Freehand`**）

---

## 一句话读懂 Freehand

过去大家做 AI Agent 脚手架（Harness，也就是包在大模型外面的“提示词 + 工具箱 + 上下文压缩 + 循环控制代码”），习惯像带小孩一样把一切都替模型定好：先做什么、后做什么、只能用哪 20 个工具、每条命令最多跑 30 秒、上下文满了就由系统强制做摘要。

**Freehand 的核心结论非常锋利**：这些“提前定死的规矩”对**弱模型是拐杖（crutch）**，但对**前沿强模型却变成了牢笼（cage）**。只要把决定权还给强模型——**只给它一个能自己定超时的 `bash`、一份它自己能编辑的记忆文件 `transcript.json`、一块只报数不指挥的“仪表盘”**——它在 5 大基准、3 大前沿模型家族的 **11 组测试里全部击败了各家官方第一方脚手架（Codex、Claude Code、Gemini CLI）**：**平均涨分 +5.1 个百分点、单任务花费暴降 49%、平均运行速度也最快**。

---

## 1. 核心论点：为什么“重脚手架”会从拐杖变成牢笼？

### 1.1 把 Richard Sutton 的“苦涩的教训”搬到 Agent 脚手架
强化学习大师 Rich Sutton 提出过著名的 **The Bitter Lesson（苦涩的教训）**：人类往 AI 系统里硬编码的先验知识与启发式规则，早期确实能提分，但随着底层算力与通用模型变强，这些人类规则迟早会被通用方法反超，甚至反过来拖后腿。

Freehand 把这条规律精准落在了 **Agent Harness（脚手架）** 上。每一轮 Agent 循环本质上都在回答三个问题：
1. **怎么干（策略，A1）**：先查什么、分几步做、什么时候验证？
2. **用什么干、等多久（执行，A2）**：调什么工具、单条命令允许跑多久？
3. **留什么、忘什么（记忆，A3）**：哪些历史日志保留，哪些太长该删掉？

**问题的根源在于“决策时机错位”**：
- 脚手架里的规矩，是工程师在**还没看到具体任务之前**就写死的（静态预设）；
- 而模型在运行时手里握着**任务现场的实时证据**（报错信息、数据规模、预估耗时、阶段性结果）。

一个预设值不值得加，取决于：**它替模型拦住的蠢错误，是否多于它拦住的正确临场应变**。当模型还弱的时候，规矩救命（是**拐杖**）；当模型进入前沿推理时代，规矩拦不住几个错，却天天否决模型更好的判断，还每轮白白烧掉上万个固定提示词 token（变成了**牢笼**）。

### 1.2 论文对 9 个主流脚手架的源码级体检（Table 1 & Appendix A）
作者团队直接拆了 Codex、Gemini CLI、Claude Code、DeepSeek Harness、OpenCode、Pi、Copilot CLI、Aider 和 `mini-swe-agent` 共 9 个脚手架的源码与真实 API 抓包，归纳出主流脚手架在 A1/A2/A3 三个维度上到底“管得有多宽”：

| 脚手架 | 静态前缀（Prompt + 工具定义） | A1：行为规范与流程干预（示例） | A2：默认内置工具数 | A3：默认上下文管理 |
| --- | :---: | --- | :---: | --- |
| **Codex CLI** (`0.167.0`) | ~15.1K tokens | 3.3K 词提示词；规定 `rg` 优先、并行批读、测试规则 | 23 个入口（含 `apply_patch`、`exec_command`/`write_stdin`、`view_image`、目标追踪等） | 上下文达 **90%** 时自动总结 |
| **Gemini CLI** | ~9.5K tokens | 3.9K 词提示词；强制 Research → Strategy → Execution 流程 + 第 30 轮起 LLM 死循环检测 | 16 个 | 50% 默认压缩 + 超过 256 KiB 历史输出掩码 |
| **Claude Code** (`2.1.314/319`) | ~8.5K tokens | 强制先读后改、优先专用工具而非 Bash、执行中反复注入 `<system-reminder>` | 22 个（无头打印模式；交互模式 30+） | 临近窗口（`window - 33K`）自动总结 + 历史输出清空 |
| **DeepSeek Harness** (`0.2.3`) | ~6.5K tokens | 鼓励派生子 Agent、先读后改、连续重复 3/5/8 次注入提醒 | 34 个（含 7 个子 Agent/工作流工具） | 单次输出超 8,192 字符截断中间 + **80%** 触发自动摘要 |
| **OpenCode** (`v1.19.5`) | ~5.2K tokens | 1.5K 词提示词；要求优先专用工具、`apply_patch` 修改 | 10 个 | 溢出时总结，保留 2K–15K 尾部 |
| **Pi** | ~1.2K tokens | 明确要求用 `read` 替代 `cat`/`sed`、用 `edit` 局部改 | 4 个（`read/write/edit/bash`） | `window - 16,384` 自动总结 |
| **mini-swe-agent** (`v2.4.6`) | 极短 | 固定 6 步 SWE 清单 + 特定 stdout 结束标记 | 1 个（`bash`，但固定 **30 秒**超时） | 超 10K 字符掐中间，无历史压缩 |
| **Freehand（本文）** | **~0.35K tokens** | **零流程规定、零运行时唠叨提醒** | **1 个（`bash`，模型自定超时）** | **模型直接读写 `transcript.json` 自主管理** |

> 顺便注意论文区分了“应该放权的事”和“宿主必须守住的边界”：**怎么解题（A1–A3）交给模型；能不能越界（权限、OS 沙箱、总预算上限）归宿主环境管**。

---

## 2. Freehand 的精确工程实现（论文 Appendix B + `microsoft/FreeHand` 源码核查）

Freehand 的设计哲学浓缩成一句话：**“给模型一个 Shell、一块它自己的记忆、一个仪表盘，其余全交由它决定。”**  
我们在核查了官方仓库 [`src/freehand/prompt.md`](https://github.com/microsoft/FreeHand/blob/main/src/freehand/prompt.md) 和核心运行时 [`src/freehand/runtime/agent.py`](https://github.com/microsoft/FreeHand/blob/main/src/freehand/runtime/agent.py)（纯 Python 标准库实现，零第三方依赖，方便直接拷进裸容器）后，整理出它的全部精确原语：

### 2.1 仅 ~200 词的纯描述性 System Prompt（对应 A1）
以下是 `src/freehand/prompt.md` 的**一字不差原文**（全文仅 1,152 字节，加上单个工具 schema 后总静态前缀仅 **~0.35K tokens**，比主流脚手架减少 93%–98%）：

```text
You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, executes the tools you call, and appends their results. Nothing else is decided for you. How you approach the task, how you use your context, and so on are all yours to manage. We do not restrict how you complete the task; your goal is to complete it as efficiently and accurately as possible, giving it your best effort.

Tool: bash.

Your editable context is stored in {transcript_path}. The framework writes it after every turn. You can edit it to remove, shorten or reorganize anything; if the file changes, your version is what gets sent next. Good context management should reduce overhead and remove irrelevant information from the context so you can stay more focused and do better work. To view an image, add it as {image_part} to {transcript_path}; you will see it on the next turn.

After each turn the framework appends one line with the turn number, the current context size, tokens and cost so far, and elapsed time. When the task is done, reply without calling a tool: that reply ends the task, so say what was produced and where.
```

**关键点**：它只告诉模型“这个运行环境怎么运转”，没有任何“先调研再写计划”、“优先用某某工具”、“不要这样做”的指令，运行中途也不会往上下文里插 `<system-reminder>`。

### 2.2 唯一的 `bash` 工具与模型自控超时（对应 A2）
在 `src/freehand/runtime/agent.py` 中，无头评测模式下暴露给模型的 JSON 工具定义只有这一个（交互模式下额外带一个给人类 UI 看的 `description` 字段）：
- 函数签名：`bash(command: string, timeout_s?: integer)`
- 执行语义：
  - 通过 `bash -lc <command>` 在工作目录执行，使用 `start_new_session=True` 启动独立进程组，超时或中断时调用 `os.killpg(p.pid, signal.SIGKILL)` 杀死整个进程组；
  - **超时由模型自己定**：不传 `timeout_s` 时默认 `120` 秒，但模型可以根据任务耗时在 **`1` 到 `86,400` 秒（24 小时）** 之间自由指定（例如长科学计算设 `timeout_s=1800`），也可以显式 `nohup CMD > LOG 2>&1 &` 后台运行；
  - **输出截断与落盘保护**：每条命令的**完整原始输出**都会先落盘到 `$FREEHAND_SESSION/log/outputs/t{turn:03d}_c{k}.txt`；回传给模型的 stdout+stderr 仅在超过 `tool_output_max_chars = 40,000` 字符时做头尾保留、中间省略，并在省略提示里附上完整输出文件路径（`…[N chars truncated; full output: /freehand/log/outputs/...]…`），最后附一行 `[exit <rc>, <dur>s]` 或 `[killed after <timeout>s timeout]`；
  - **自然终止**：只要模型回复文本且不调用 `bash`（且非 `incomplete` 截断），主循环即刻结束。

### 2.3 记忆即文件：`transcript.json` 自主编辑 + 零工具看图 + 自动回滚（对应 A3）
这是 Freehand 最巧妙的设计——**不造“记忆工具”，也不造“看图工具”，直接把对话数组暴露成磁盘文件**：
1. **文件化与原生格式**：每轮结束后，运行时将当前发送给模型的消息列表以**服务商原生 API 格式**（`openai-responses`、`anthropic` 或 `openai-chat`）原子写入 `$FREEHAND_SESSION/transcript.json`（默认 `/freehand/transcript.json`）。
2. **中轮感知与无缝拼接**（`load_transcript_if_edited(when="mid-turn")`）：
   - 模型在执行 `bash` 时，可以用 Python/jq 直接删改 `transcript.json`（例如把刚跑完的 2 万行编译日志替换成 3 行结论，或把中间产物存盘后清掉旧轮次）；
   - `bash` 执行完毕后，Freehand 对比文件 SHA-256 哈希；若发现变动，就采纳模型改后的前缀，并**自动把当前这一轮的工具输出拼在后面**，发给下一轮请求；
   - 还会记录一条简短回执：`[harness] loaded your edited transcript.json (N -> M items; the K items of the current turn were appended after them).`
3. **不装视觉工具也能看图（Multimodal without a Vision Tool）**：
   - 因为 `transcript.json` 本身就是原生消息格式，当模型需要看 GUI 截图或科学绘图时，它直接用 `bash` 裁剪图片、做 base64 编码，塞进 `transcript.json` 的原生图像块（OpenAI Responses 的 `input_image`、Anthropic 的 `image`、Chat Completions 的 `image_url`），下一轮自己就“看见”了；看完后再删掉图片块，避免后面几十轮反复为这张图付视觉 token 费！
4. **改坏了怎么办？安全回滚机制（`.state/transcript.last_good.json`）**：
   - 源码 `agent.py` 维护了一个 `edited_pending` 标志：只有当某份 `transcript.json` 被大模型 API **真正成功接收**后，才会被复制保存为 `.state/transcript.last_good.json`；
   - 如果模型改坏了 JSON 语法，本地直接忽略并附错误提示；如果 JSON 合法但破坏了 API 约束（比如删掉了 `tool_call` 却留着孤立 `tool_result`，触发 HTTP 400/422 或流式校验错误），运行时自动把 `.state/transcript.last_good.json` 恢复回来，并把报错原样告诉模型重试；
   - 同时还把真实的调用审计日志（`calltrace.py`）放在会话目录之外，防止模型“作弊”去偷翻自己已经删掉的历史上下文。
5. **可选的兜底压缩（默认关闭）**：
   - 源码里 `src/freehand/runtime/compaction.py`（改编自 `pi-mono`）默认 `enabled: False`；仅在上下文真的物理撑爆模型窗口（HTTP 413 / `context_length_exceeded`）时作为最后一道防线触发一次应急摘要，平时完全不插手。

### 2.4 只报数、不指挥的“仪表盘”（Meter）
每轮末尾，运行时固定追加一行状态栏（源码 `Agent.status_line()`）：
```text
[harness] turn 12 | context 38,420 tokens | total in 245,100 (cached 198,400) out 14,200 | $1.84 | 4.3 min elapsed
```
（如果配置了 `context_window`，还会显示 `context 38,420 / 200,000 tokens`。）  
它只提供客观事实（轮次、当前上下文大小、累计输入/缓存/输出 token、花费美元、已用分钟），**绝不说“你已经用了一半上下文，请尽快总结”**——如何权衡“省上下文”与“保 KV 缓存命中”，留给模型自己算账。

### 2.5 会话目录结构一览（`$FREEHAND_SESSION`，默认 `/freehand`）
```text
/freehand/
├── prompt.md          # ~200 词系统提示词（启动时读取一次）
├── config.json        # 运行参数（model/provider/timeout/max_turns/max_cost_usd 等）
├── task.md            # 原始任务说明（首条 user 消息）
├── transcript.json    # 模型可自由读写的实时对话上下文（原生 API 格式）
├── log/
│   ├── journal.jsonl  # 结构化事件日志
│   ├── harness.log    # 运行日志
│   ├── outputs/       # 每条 bash 命令未截断的完整输出（t001_c1.txt ...）
│   └── result.md      # 最终状态与摘要
└── .state/
    ├── meta.json                # 轮次、token、花费、哈希等元数据
    ├── transcript.last_good.json # 上一次被 API 接受的上下文快照（用于回滚）
    └── last_error.txt
```

---

## 3. 核心实验数据、消融与案例拆解（全部取自论文原表）

### 3.1 实验盘子有多扎实？
- **5 大跨领域基准**（全部使用真实容器/VM 与官方客观验证器，无主观打分）：
  1. **Terminal-Bench 4 (TB4)**：63 个系统/安全/CLI 任务，跑 5 轮；
  2. **Terminal-Bench Science (TB-Science)**：70 个长周期科学计算任务，跑 3 轮；
  3. **Agents' Last Exam (ALE)**：105 个科研/金融/工程综合任务，跑 3 轮；
  4. **OSWorld 2.1**：108 个 Ubuntu 桌面 GUI 任务（LibreOffice、Chrome、GIMP、VS Code 等），跑 3 轮。**注意：其他脚手架都挂载了官方 GUI MCP 工具箱，只有 Freehand 坚持只给一个 `bash`！**
  5. **AutomationBench**：600 个企业级短程工作流任务，跑 2 轮。
- **3 大前沿模型家族**（均开 `reasoning_effort = high`）：`GPT-6-astra`、`Claude Opus 5.5`、`Gemini 4 Carbon`（共 11 组前沿设置、175 轮主表评测 + 16 轮控制变量消融 = 191 轮），另加 **3 个弱/低档模型**（`GPT-6 Sol`、`Claude Sonnet 5.5`、`DeepSeek V4.1 Flash`，共 30 轮）验证“拐杖→牢笼”翻转，以及 **440 次同机同 API 五路同步复跑（5-way lockstep）** 验证真实速度。

### 3.2 主实验结果（论文 Table 2 & Table 9，统一官方挂牌价核算）

| 基准 | 模型 | 脚手架 | 官方得分 (%) ↑ | 单任务花费 (USD) ↓ | 归一化净耗时 (min) ↓ | 累计输入 Token (M) |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| **Terminal-Bench 4** (63 题, 5 轮) | GPT-6-astra | Codex（官方） | 54.6 | \$5.88 | 19.0 | 3.32 |
| | | OpenCode | 54.3 | \$5.33 | 21.2 | 2.87 |
| | | mini-swe-agent（仅 bash） | 53.7 | \$4.21 | 19.2 | 1.79 |
| | | Pi | 51.1 | \$3.89 | 19.6 | 1.90 |
| | | DeepSeek Harness | 51.1 | \$16.24 | 33.2 | 10.25 |
| | | **Freehand** | **57.1** (+2.5) | **\$3.12** (-47%) | **18.7** | **0.99** (-70%) |
| | Claude Opus 5.5 | Claude Code（官方） | 54.9 | \$4.91 | 43.6 | 8.89 |
| | | **Freehand** | **61.9** (+7.0) | **\$3.38** (-31%) | **39.3** | **4.59** (-48%) |
| | Gemini 4 Carbon | Gemini CLI（官方） | 49.5 | \$13.72 | 108.1 | 6.94 |
| | | **Freehand** | **57.1** (+7.6) | **\$8.76** (-36%) | **107.9** | **3.89** (-44%) |
| **TB-Science** (70 题, 3 轮) | GPT-6-astra | Codex（官方） | 58.1 | \$12.99 | 35.3 | 5.50 |
| | | DeepSeek Harness | 52.9 | \$56.56 | 68.2 | 33.19 |
| | | **Freehand** | **63.8** (+5.7) | **\$7.71** (-41%) | 58.9 | **2.22** (-60%) |
| | Claude Opus 5.5 | Claude Code（官方） | 54.3 | \$12.86 | 132.9 | 24.54 |
| | | **Freehand** | **55.2** (+0.9) | **\$8.16** (-37%) | **129.7** | **8.92** (-64%) |
| **Agents' Last Exam** (105 题, 3 轮) | GPT-6-astra | Codex（官方） | 63.6 | \$4.45 | 13.4 | 2.70 |
| | | **Freehand** | **67.5** (+3.9) | **\$1.92** (-57%) | 14.3 | **0.59** (-78%) |
| | Claude Opus 5.5 | Claude Code（官方） | 62.2 | \$2.29 | 31.2 | 2.40 |
| | | **Freehand** | **66.5** (+4.3) | **\$1.16** (-49%) | **25.6** | **0.94** (-61%) |
| **OSWorld 2.1 (GUI)** (108 题, 3 轮) | GPT-6-astra | Codex + GUI MCP | 68.3 | \$14.94 | 23.2 | 12.66 |
| | | **Freehand（仅 bash）** | **76.2** (+7.9) | **\$3.96** (-74%) | **12.0** (-48%) | **1.11** (-91%) |
| | Claude Opus 5.5 | Claude Code + GUI MCP | 74.9 | \$7.49 | 28.2 | 8.44 |
| | | **Freehand（仅 bash）** | **80.1** (+5.2) | **\$2.09** (-72%) | **15.5** (-45%) | **2.15** (-75%) |
| **AutomationBench** (600 题, 2 轮) | GPT-6-astra | Codex（官方） | 44.8 | \$0.89 | 2.2 | 0.37 |
| | | **Freehand** | **49.5** (+4.7) | **\$0.56** (-37%) | **2.0** | **0.18** (-51%) |
| | Claude Opus 5.5 | Claude Code（官方） | 47.9 | \$0.27 | 1.0 | 0.36 |
| | | **Freehand** | **54.4** (+6.5) | **\$0.19** (-30%) | **0.9** | **0.12** (-67%) |

**总账汇总（Table 9 & Table 14，全部经任务级配对置换检验 $p < 0.001$）**：
- **对标第一方官方脚手架（11/11 全胜）**：平均得分 **+5.1 pp**（95% CI `[+3.3, +7.0]`），平均单任务费用降低 **49.2%**（`$3.73` vs `$7.34`，单组降幅 30%–74%）；即使把每个基准里“得分最强的那一个基线”挑出来拼成“复仇者联盟”，Freehand 仍领先 **+2.7 pp**、便宜 **38.6%**。
- **跨 10 组（Astra & Opus）宏观均值**：Freehand **63.2% / \$3.23 / 31.7 min**，全面压过第一方（58.4% / \$6.70 / 33.0 min）、Pi（59.3% / \$4.49 / 36.5 min）、DeepSeek Harness（57.4% / \$12.76 / 35.1 min）、OpenCode（56.8% / \$5.16 / 32.0 min）。
- **同机同 API 五路同步锁步验证（Table 14，44 题 × 440 次试验）**：不做任何事后归一化，Freehand 平均 **6.25 min（1.00×）**、得分最高（69.1%），其他脚手架慢了 **17%–62%**（Pi 1.17×、Codex/Claude Code 1.22×、DeepSeek Harness 1.28×、OpenCode 1.62×）。
- *(注：GitHub README 表格因后续按新价格表重算，汇报的 11 组降本幅度为 45%，10 组均价 `$3.41`，但得分与结论完全一致。)*

### 3.3 控制变量消融实验：到底是谁立的功？（论文 Table 6 & Table 12，GPT-6-astra）

为了排除不同脚手架底层代码差异的干扰，作者在**同一个 Freehand 循环**内部逐项“加回”主流脚手架的组件：

| 基准 | 变体 | 得分 (%) | 花费 (USD) | 输入 Token (M) | 归因解读 |
| --- | --- | :---: | :---: | :---: | --- |
| **TB4** (5 轮) | **Freehand（完整）** | **57.1 ± 3.0** | **\$3.12** | **0.99** | 基准最优 |
| | `w/o Self-Management`（关自主编辑，改 90% 自动总结） | 56.8 ± 2.1 | \$3.35 (+7%) | 1.40 (+41%) | 得分几乎不变，但成本和输入 token 上涨 |
| | `+Codex Prompt+Tools`（保留自主编辑，加回 Codex 提示词与 22 工具） | 54.6 ± 2.9 (-2.5) | \$4.78 (+53%) | 2.11 (+113%) | **一加回重提示词和专用工具，分立刻跌回 Codex 水平，费用飙涨 53%** |
| | `mini-swe-agent`（仅 bash，但 30s 死超时 + 6 步清单） | 53.7 ± 5.5 (-3.4) | \$4.21 (+35%) | 1.79 (+81%) | 光“工具少”没用，把超时和流程锁死一样挨打，且方差翻倍 |
| | 原生 Codex | 54.6 ± 1.8 | \$5.88 (+88%) | 3.32 | — |
| **ALE** (3 轮) | **Freehand（完整）** | **67.5 ± 0.4** | **\$1.92** | **0.59** | 基准最优 |
| | `w/o Self-Management`（改 90% 自动总结） | 67.7 ± 1.0 (+0.3) | \$2.28 (+19%) | 0.92 (+56%) | 统计等价（90% TOST CI `[-2.0, +2.6]`），自主记忆主要贡献**省钱** |
| | `+Codex Prompt+Tools`（加回 Codex 提示词与工具） | **63.7 ± 1.0 (-3.8, p=0.016)** | **\$3.23 (+68%)** | 1.33 (+125%) | **掉分与烧钱的罪魁祸首就是“流程提示词 + 专用工具束缚”** |
| | 原生 Codex | 63.6 ± 1.9 | \$4.45 (+132%) | 2.70 | — |

**消融一句话总结**：
- **提分 + 大头省钱**，来自解放 A1（删流程规矩）和 A2（删专用工具箱、还超时控制权）；
- **长程任务进一步省钱**（ALE 再省 19%，TB-Science 输入 token 压低 64%），来自 A3（自主管理 `transcript.json`）。而且模型非常聪明（Table 8）：在平均 14 轮的短任务 `AutomationBench` 上，99.8% 的任务它根本不动 `transcript.json`（零额外开销）；到了 63–110 轮的 `TB-Science`，它才主动在 59%–64% 的任务里于子任务边界清理日志（如 `microarch-modeling` 中 6 次锯齿状重置，峰值上下文压到 Codex 的 **1/5**：48.7K vs 241.6K，费用直降 66%）。

### 3.4 “拐杖 → 牢笼”反转铁证（论文 Table 7 & Table 13，Terminal-Bench 4，5 轮）

在同一套 63 道 TB4 任务上，把模型换成同家族的**低一档模型**，胜负**彻底颠倒**：

| 模型档位 | 模型 | 第一方脚手架得分 | Freehand 得分 | Freehand 相对差值 | 双重差分（DiD）反转幅度 |
| --- | --- | :---: | :---: | :---: | :---: |
| **低档模型** | GPT-6 Sol | Codex **34.9%** | 29.2% | **-5.7 pp**（但便宜 60%） | — |
| **前沿模型** | GPT-6-astra | Codex 54.6% | **57.1%** | **+2.5 pp** | **+8.3 pp** ($p_t = 0.044$) |
| **低档模型** | Claude Sonnet 5.5 | Claude Code **41.6%** | 34.9% | **-6.7 pp** ($p = 0.024$) | — |
| **前沿模型** | Claude Opus 5.5 | Claude Code 54.9% | **61.9%** | **+7.0 pp** | **+13.7 pp** ($p < 0.001$) |
| **低档模型** | DeepSeek V4.1 Flash | DeepSeek Harness **28.9%** | 23.8% | **-5.1 pp** | 同一个 DeepSeek Harness 在 Astra/Opus 上反输 4.4–6.0 pp |
| **两家族合并 DiD** | 63 题 × 5 轮 | — | — | -6.2 pp → +4.8 pp | **+11.0 pp**（95% CI `[+3.7, +18.6]`, $p < 0.001$） |

> **这条数据非常关键**：同一个 `DeepSeek Harness (0.2.2rc2)`，配 `DeepSeek V4.1 Flash` 时能帮它多拿 +5.1 分，换到 `GPT-6-astra` 上反而拖累 6.0 分——这排除了“某些脚手架写得烂”的借口，证明**反转纯粹是由模型能力跃迁引起的**。

### 3.5 三个令人拍案叫绝的失败案例（Section 5.4）
1. **专用工具把模型“锚定”在低效操作空间**：
   - *OSWorld 2.1（GUI 任务）*：挂载 20 多个鼠标/截图 MCP 工具后，Codex 被诱导进入“截一张全屏图 → 点一下像素”的死循环（Task 029 跑了 202 轮花 `$19.53` 得 0 分；Task 038 跑了 545 轮花 `$72.68`）。而只有 `bash` 的 Freehand 直接写脚本批量操作，只裁剪局部 ROI 截图塞进 `transcript.json` 检查，分别用 25 轮 `$2.00`（0.96 分）和 36 轮 `$1.52`（1.00 分）通关——费用降到 **1/48**！
   - *ALE 金融财报解析（`sec_10k_financial_parsing`）*：OpenCode 要求优先用内置 `read` 工具，结果第 3 轮直接把整份 **78 页 PDF** 全量塞进对话历史，导致后面 44 轮反复为这份 PDF 买单（累计 9.09M 输入 token，花 `$13.09`）。Freehand 则用 `pdftotext` 在磁盘批量转纯文本，再用 `grep/sed` 只抽目标报表片段进上下文，27 轮仅用 1.16M token、花 `$2.66` 拿下同等精度。
2. **光简陋不放权照样崩（固定超时的灾难）**：
   - `mini-swe-agent` 虽然也只有 `bash`，但把超时写死在 **30 秒**，直接打断了 TB4 中 **60%（38/63）** 的任务。在 `ctr-optimization` 中，Freehand 给长计算设了 24 分钟超时、同步等完，42 轮花 `$2.28`；`mini-swe-agent` 被迫后台挂起加疯狂轮询 **334 次**，总共跑了 403 轮花掉 `$70.77`（5 轮均值贵了 **12 倍**；Codex 因为提前返回的交互式终端也花到 `$58.68`，贵 15 倍）。
   - 在 `TB-Science` 的 `ambient-rna-correction` 中，Claude Code 因为 120 秒硬超时 + 127 次预算提醒，烧掉 298 轮、`$8.83` 仍得 0 分，Freehand 同步拟合 3/3 全过。
3. **冗长商业提示词引发“误拒答”与“伸手党”行为**：
   - 在完全无害的蛋白质对接打分题 `zdock` 上，Codex 在 3/3 轮中全部第 1 轮直接拒绝执行。单变量替换实验证实：**只把 Freehand 的提示词换成 Codex 的提示词（里面甚至没有生物安全条款），第 1 轮误拒率立刻从 0/10 飙到 10/10**！
   - 在 `ff5_public_reconstruction` 中遇到论文链接 HTTP 403，Codex 的“面向用户协作”提示词让它 3/3 轮直接停下来问用户要 PDF（得 0 分）；Freehand 则自己转向 SEC 财报和 Kenneth French 公开数据站重构出全部五因子序列（3/3 通关，均分 0.96）。

---

## 4. Freehand 的核心局限（它没解决什么？）

站在做 **Harness RSI（脚手架递归自我改进）** 和真实工程落地的视角，Freehand 并不是终点，它有五个非常清晰的边界：

1. **它是完全“静态”的，不会跨任务沉淀可复用的可执行工具**：
   - Freehand 每次面对新任务，都是一张白纸，只能临场从零写一次性脚本。任务一结束，探索出来的解析器、空间索引、数据体检脚本全丢了。
   - 我们在 `geo-rsi-infra` 上已经亲眼见过这个代价：即使是前沿强模型 `Gemini-4-Hydrogen`，每次跑 Sentinel-2 遥感偏移任务虽然能 7/7 全对，但每次都要白花 **8–12 轮、110k–183k tokens、4–5.5 分钟** 从头翻 XML、手写检视命令；而配上一个通用只读体检工具 `inspect_geo.py` 后，0.94 秒就能把关键元数据一次查清，总耗时压到 **20 秒左右（快 10 倍）**。
2. **只适用于前沿高价大模型，对中低档/开源性价比模型反而掉分**：
   - 论文 Table 7 已经坦白：在 `GPT-6 Sol`、`Claude Sonnet 5.5`、`DeepSeek V4.1 Flash` 上，裸 Freehand 全部输给第一方脚手架 **5.1–6.7 个百分点**。
   - 原因很简单：中低档模型在开放式 `bash` 里容易犯“局部视角盲区”和“自我合理化”错误（例如我们实测 `Qwen4-35B-A3B` 自己手写 `grep ... | head -40` 把关键 XML 标签截断丢弃，或者算出市中心 A 级交通占比 0% 还硬夸“分布合理”）。
3. **没有结构化的反回归校验纪律（Anti-Regression Verification）**：
   - Freehand 靠模型“自觉”验证结果。但在需求条款极其严密的多步科学/GIS 流程中（例如 `t01c_calendar` 要求“仅给当天有发车的站台赋等级”），模型会反复写出看似能跑通、却漏掉某一条业务约束的代码，不会自动建立阶段不变量断言或反例核验闭环。
4. **明确不包含安全沙箱与资源熔断机制**：
   - 官方 README 直接警告：“**Freehand has no sandbox**”，所有命令以当前用户权限直接跑。而且它的 `tool_bash` 只用 `os.killpg` 杀进程组——我们在 `geo-rsi-infra` 实战中已抓到模型自己写出 `setsid nohup ... & disown` 来脱离进程组逃避超时，以及单脚本吃光 **20 GB 物理内存 + 8 GB Swap** 触发宿主机 OOM 连坐的真实事故。
5. **编辑 `transcript.json` 的工程门槛与 KV 缓存损耗**：
   - 修改历史前缀必然使该点之后的 Prompt Cache 失效，需要模型有极强的“成本-收益算账能力”和 JSON 结构严谨度（中低档模型自己编辑原生 API 格式的 `transcript.json` 极易改坏 tool_call 配对）。
   - 值得注意的是，论文 Related Work（Section 6）引用了 Zhao et al. [25]，指出**盲目的自动化脚手架演化容易把基准特化的繁琐规则硬编码进去，导致跨任务退化**——这恰恰指明了我们做 Harness RSI 必须走“**极简底座 + 严格防泄露/防过拟合的领域通用工具与校验演化**”路线，而绝不是演化出一堆厚重规则！

---

## 5. `geo-rsi-infra` 与 Freehand 的逐项对照及可落地改进清单

### 5.1 架构与机制逐项对比表

| 维度 | 微软 Freehand (`v0.1.5`) | `geo-rsi-infra` 现状（已采纳 / 已超越） | 差距与下一步可直接吸收的改进 |
| --- | --- | --- | --- |
| **System Prompt（A1）** | ~200 词纯描述性，零流程规矩，零中轮唠叨 | **已采纳极简底座**：[`policy.py`](../policy.py) 的 `BASE_SYSTEM_PROMPT` 仅 ~70 词；Meta-RSI 增补严格限长 `<= 1,200` 字符 + 27 词防泄露 Linter | 保持极简，严防把“拐杖”写成“牢笼”；针对 `Qwen4-35B-A3B` 这类高性价比模型，重点补**可执行工具**而非堆砌长文本规则 |
| **动作接口（A2）** | 仅 1 个原生工具 `bash(command, timeout_s?)` | **已采纳单工具原则**：[`eval_kernel.py`](../eval_kernel.py) 仅暴露原生 Function Calling `bash(command)`，消除正则解析噪声 | **立即可借鉴 #1**：给 `bash` 增加可选参数 `timeout_s`（带合理硬上限如 `1..300s`），避免模型为长计算去写 `sleep` 轮询或撞死固定 180s 超时 |
| **观测输出与完整落盘** | 完整输出先落盘 `log/outputs/tXXX_cK.txt`，回传上下文按 40K 字符掐中间并告知文件路径 | 当前 `policy.py` 按 `head=3500 / tail=3500` 截断，**未把完整输出落盘给沙箱内模型按需再查** | **立即可借鉴 #2**：将超长 stdout 同步写入 `/work/.obs/step_N.txt`，截断提示里告诉模型完整文件路径，彻底杜绝“被截断后只能重跑一遍重计算” |
| **仪表盘 Meter** | `[harness] turn t \| context c tokens \| total in/cached/out \| $cost \| m min` | **已采纳轻量状态行**：`[Step s/max \| remaining=r \| exit=rc \| cmd=Xs \| total=Ys]` | **立即可借鉴 #3**：把当前 `context_tokens`（上一轮真实 `prompt_tokens`）和累计 `est_cost_rmb` 补进状态行，让模型感知上下文膨胀与成本 |
| **上下文记忆管理（A3）** | 暴露 `transcript.json` 供模型编辑 + `.state/transcript.last_good.json` 自动回滚 | 暂未暴露可编辑 `transcript.json`（当前 25 步短程任务上下文尚未成为主要瓶颈） | **按需预研（Phase-3）**：若后续扩展到 60–100 步长程空间建模任务，可引入同款只读/可编辑 `transcript.json` + 自动回滚；但在 35B 弱模型上需先做消融，防止改坏配对 |
| **安全沙箱与资源隔离** | **无内置沙箱**（依赖外部 Docker/VM，仅 `os.killpg` 杀进程组） | **已显著超越 Freehand**：四层 OS 内核级防护（`bwrap --ro-bind data` 防改数防泄露 + `--unshare-net/--clearenv` + **`--unshare-pid` 封堵 `setsid` 逃逸** + **`systemd-run` 4G 内存 cgroup 防宿主机 OOM**） | 继续冻结在不可变内核 [`eval_kernel.py`](../eval_kernel.py) 中，作为 Harness RSI 的铁壁裁判底座 |
| **跨任务演进能力（RSI）** | **静态脚手架**：不积累工具、不从失败中演化 | **核心研究差异化所在**：不可变内核 vs 可变策略层 + 零泄露训练/留出分离 + 2×2 消融已证明 **自反思 + 通用可执行工具（`inspect_geo.py`）** 让 `Qwen4-35B-A3B` 在 `t02_probe_offset` 上从 50% → **100%（4/4，误差 0.0）** | **核心研究主线**：把“极简 Freehand 底座”升级为“**可执行技能库（Executable Skill Library）+ 规格不变量核验闭环**”的受控 RSI，重点攻克 `t01c_calendar` 规格漏项与 605k 节点大图路网，并在**跨城市留出集**上验证零过拟合泛化 |

### 5.2 我们如何清晰定位自己的研究贡献？（相对于 Freehand）

可以用一句话向导师和审稿人精准交代我们与微软 Freehand 的关系：

> **Freehand 证明了“不要用静态人类规矩把强模型关进牢笼”，但它的“拐杖→牢笼”实验也同时证明了：裸极简底座在中低档模型上会明显掉分（-5.1 至 -6.7 pp），且在强模型上每次都要从零重复造轮子。我们的 Harness RSI 站在 Freehand 的肩膀上，提出“极简不可变底座 + 受控演化通用可执行工具与验证纪律”：不增加臃肿的流程提示词或专用工具调用协议，而是通过严格防泄露的离线反思与单测门禁，把跨任务高频失误沉淀为 `/work/tools/` 下的只读、通用 Python 工具与结构化校验习惯——既保留了 Freehand 的单 `bash` 自由度与低开销，又把低成本小模型（`Qwen4-35B-A3B`，单次仅 ¥0.05）推向甚至超越前沿模型的精度与速度。**

我们在 [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) 里的 2×2 因子消融，正好为这一主张提供了极佳的第一步实证：
- 裸 Freehand 风格底座（`E0`）：**2/4（50%）**
- 只加纯文本自反思规则（`E1`，类似加文字拐杖）：**2/4（50%）**——模型听话去查 XML，却因手写 `grep | head -40` 静默截断关键偏移量；
- 只加通用可执行工具 `inspect_geo.py`（`E3`）：**2/4（50%）**——0.94 秒查出 `-1000`，但仍有 1 次翻错正负号；
- **极简反思纪律 + 通用可执行工具（`E2`）**：**4/4（100%，`max_abs_dev = 0.0`）**，最快仅 **20.6 秒 / 5 轮 / ¥0.012**，速度是前沿强模型 `Gemini-4-Hydrogen`（4–5.5 分钟）的 **10 倍**！

---

## 6. 周会答辩 Q&A 速查（导师可能会怎么追问？）

1. **导师问：既然微软 Freehand 已经证明“极简最好”，那你们做 Harness RSI（改进脚手架）是不是和 Bitter Lesson 唱反调？**
   - **答**：恰恰相反，我们和 Freehand 的核心判断高度一致——**反对盲目往脚手架里堆叠流程规则和 20+ 个封闭工具封装**。Freehand 论文自己就证明了两件事：(1) 在中低档性价比模型上，裸极简底座反而跌 5–7 分；(2) 论文 Related Work 也警示“演化出基准特化的繁琐规则会导致跨任务退化”。所以我们的 Harness RSI **不是**去演化更复杂的规则流，而是以 Freehand 式的单 `bash` 极简内核为底座，**只演化两样东西**：① 挂载在文件系统里、不占 tool-schema token、可由 `bash` 自由调用的**领域通用可执行工具**（类似给程序员提供好用的 CLI 小工具，而不是禁用 bash）；② 经严格防泄露门禁检验的**验证纪律**。而且我们已经在 2×2 消融里证实，纯堆提示词（`E1`）确实 0 收益，只有“可执行工具 + 校验纪律”（`E2`）才产生质变。

2. **导师问：Freehand 靠什么在 OSWorld 这种纯图形界面（GUI）任务上，连 GUI 工具都不要还能赢 Codex 7.9 分、便宜 74%？**
   - **答**：因为两点。第一，传统 GUI MCP 工具把模型诱导进了“看全屏截图 → 猜坐标点一下”的低效循环（动辄两三百轮）；而只给 `bash` 后，强模型会优先用命令行/脚本直接读配置文件、改应用状态，或者写 `pyautogui` 批处理脚本。第二，真正需要看屏幕时，Freehand 允许模型用 `bash` 截取局部关键区域、转成 base64 塞进 `transcript.json` 的原生图像字段里看一眼，看完立刻删掉——既不需要专用看图工具，也不会让旧截图留在上下文里滚雪球烧钱。

3. **导师问：Freehand 的 `transcript.json` 自主记忆管理真的提分了吗？**
   - **答**：论文 Table 6 / Table 12 的控制消融非常诚实：**它几乎不提分（ALE 上 +0.3 pp、TB4 上 -0.3 pp，统计上等价），但能显著省钱**（ALE 降本 19%、输入 token 降 56%；超长科学计算任务 TB-Science 输入 token 降 64%）。真正贡献**提分和大头省钱**的，是拿掉冗长流程提示词（A1）和专用工具/死超时束缚（A2）。

4. **导师问：为什么 `mini-swe-agent` 也只有一个 `bash` 工具，却在 TB4 上输给 Freehand 3.4 分、贵 35%？**
   - **答**：因为“工具少”不等于“放权”。`mini-swe-agent` 把单条 bash 超时写死在 30 秒，打断了 60% 的任务，逼着模型在一道优化题里疯狂轮询 334 次、单题花掉 `$70.77`（贵了 12 倍）；同时它还硬编码了 6 步工作流模板导致过早结束。Freehand 强调的是**把决策权和对应的控制杠杆（如 `timeout_s`、可编辑记忆、资源仪表盘）一并交还模型**。

5. **导师问：下一步 `geo-rsi-infra` 打算直接借鉴 Freehand 的哪几个具体工程点？**
   - **答**：马上可以落地的有三件低成本、零副作用的改进：(1) 给 `eval_kernel.py` 的 `bash` 加上模型可控的 `timeout_s`（受硬上限保护）；(2) 把超长 stdout 完整落盘到沙箱内 `/work/.obs/` 并在截断提示中给出路径，避免丢信息重跑；(3) 在状态栏 Meter 里补上实时的 `context_tokens` 和累计花费。而安全隔离方面，我们现有的 `bwrap (--unshare-pid/--ro-bind/--unshare-net) + systemd-run 4G cgroup` 已经比 Freehand 完整得多，会继续作为冻结内核保留。

---

## 参考链接与源码溯源

- 论文摘要页：<https://arxiv.org/abs/2612.02442>
- 论文全文 HTML（本文所有数据表 Table 1–15 均直接核自此文）：<https://arxiv.org/html/2612.02442v1>
- 官方仓库：<https://github.com/microsoft/FreeHand>
  - 系统提示词原文：[`src/freehand/prompt.md`](https://github.com/microsoft/FreeHand/blob/main/src/freehand/prompt.md)
  - 核心循环、`bash` 工具、`transcript.json` 回滚与状态栏：[`src/freehand/runtime/agent.py`](https://github.com/microsoft/FreeHand/blob/main/src/freehand/runtime/agent.py)
  - 可选兜底压缩（默认关闭）：[`src/freehand/runtime/compaction.py`](https://github.com/microsoft/FreeHand/blob/main/src/freehand/runtime/compaction.py)
  - 环境变量过滤策略：[`src/freehand/runtime/shellenv.py`](https://github.com/microsoft/FreeHand/blob/main/src/freehand/runtime/shellenv.py)
- 本仓库对照文档：
  - [ARCHITECTURE.md](ARCHITECTURE.md) — 不可变内核与四层 OS 沙箱实战
  - [EXPERIMENTS.md](EXPERIMENTS.md) — `Qwen4-35B-A3B` 62 次受控实验与 2×2 消融
  - [../eval_kernel.py](../eval_kernel.py) / [../policy.py](../policy.py) / [../meta_reflect.py](../meta_reflect.py)
