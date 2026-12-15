# GIS 自我改进研究规划（合并版，2026-12-16 Plan A / `prereg-v1.1` 与 `GISAgentBench` 决策门同步版）

Dec 16, 2026 · @konata（经代码复核、统计功效复审、零现金算力对齐、E3 Stage-1 定盘、双模型 RQ2 试点、`opus-gate` 预注册终审、12-14 外部复核与 12-16 `GISAgentBench` 外部基线评估同步修订）

> **2026-12-16 核心定盘（Plan A 正式锁定、`prereg-v1.1` 于主仓 `f50a6a8` 执行中、盲审未揭盲、通用 V2.1 150 题扩库暂停至 `2027-01-15` 硬决策门）**：
> 1. **Plan A 已按 `e3-plan-v1` 预承诺规则正式锁定（Plan B 终止）**：E3-0 冒烟 `N6 (e3_flood)` `gen_00` 通过 `4/14 = 28.57%`（落入 `[25%, 75%]` 选用 `splits_primary.json`）；E3 Stage-1（2 种子 `9001/9002`，1,170 次 rollout，`224.2 rph`，20/20 Meta-Agent 提案有效，`analyze_e3.py` 0 行改动）触发预承诺中期止损 **`STOP_FUTILITY -> PLAN_A`**（归档 `b134ff1`）：`evolve-tools` 均值 `+2.78 pp`，`evolve-prompt` 原始 `-16.66 pp`（12-14 审计 P1 披露 `e3_s9001_prompt` 存在 18 次 `Connection refused` `api_error`，其中 12 次在 `gen_04/heldout` `e3_pop`、`6` 次在 `gen_05/selection`；按 `gen_00` `e3_pop` 基线 `25.0%` 插补后 `mean_gain_prompt = -12.50 pp`、`d_bar = +15.28 pp`，即使 100% 极端插补仍为 `0.00 pp < +3.0 pp`，`PLAN_A` 判定严格不变；详见 [`prereg/DEVIATIONS.md`](../prereg/DEVIATIONS.md) §1）。同时按 P5 口径修正叙事：E3 Stage-1 未设同城留出对照且选择集仅 12 题（`1.0×SE` + 效率平局门），**不能区分跨城分布漂移与小样本选择噪声**，不再宣称已证明“跨城过拟合”，统一表述为留出集退化。
> 2. **确认性 RQ2 已完成 `prereg-v1` 冻结与封库（3 族 × [4 核心臂 × 100 + 5 锚点臂 × 40] × 2 开源模型 = `3,600` runs，Gemini 天花板对照 480 runs 另计；`R_oos` 已于试点阶段完成验证并从确认性剔除）**：
>    - **三族锁定 R / N / S**（`K_R`/`K_N`/`K_S` 与 `rq2-spec-v0` 逐字节一致，0 字节改动；`R` 25/38/37，`N` 40/60，`S` 25/35/40；冻结确定性 40 题锚点抽样器 `run_rq2_confirmatory.py::select_anchor_subset_40` 保证每族精确 `10/10/10/10` 城市平衡且与核心 4 臂同块交错排程）。
>    - **第二开源模型已按 §4.4 技术验收规则自动切为 `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`**（Apache 2.0，26B/3.8B MoE，`vllm==0.35.0rc1.dev910+g807e9d0be`，本地锁定 `colab/tool_chat_template_gemma4.jinja`）：原首选 `RedHatAI/Muse-Glimmer-30B-FP8-block` 在 24 题 §4.4 验收冒烟上实测墙钟吞吐仅 **`27.8 rph`**（`< 60 rph`，11/24 触及 900 s 墙钟熔断，尽管工具调用 781/781 = 100% 合法）触发自动回退；`gemma4` 以实测墙钟 **`80.4 rph`**（377/377 = 100% 合法调用、24/24 交卷、0 API 错误）4/4 通过验收。严禁跨服务端混跑。
>    - **主次终点（Plan A 独占单侧 `α = 0.025`，Bretz 2009 图式加权 Holm）**：**H1** `a7` 相对 `a5` 通过率非劣效（`δ = 7.5 pp`，并报 `δ = 5.0 pp` 敏感性与 Pigeot 2003 三臂保留率；M2 检验灵敏度作为报告限制由确认性 **H3** 拒绝保障）；**H2** `a7/a5` 生成 token 几何均值比 `< 1`（H1 成立后检验，缺失/`<=0` token 严格 `ValueError` fail-closed）；**H3** `a5 − a4 > 0`；**H4** `a7 − a6 > 0`（操作化为“可执行工具 vs 工具通道文字规则可用性”）。按 `opus-gate` B2 修复，**CPMP 优效切换已移出确认性决策、仅作描述性指标 `descriptive_h1_superiority_ci95_gt_0`**（杜绝 FWER 膨胀至 `0.045`），并新增缺失值分类（`context_overflow`/`api_error`/`max_steps`/`wall_timeout` 为 ITT fail；`transport_error` 主分析完全配对 + 必报 `itt_transport_missing_as_fail` 与 `wall_timeout_as_missing`）及逐单元留一敏感性 `leave_one_cell_out_H1`。
> 3. **冻结 tag 与后置封库完成（零重叠 verified）**：`prereg-v1` 附注标签（`2d0ad419...` → `cdeeeef2...`，2026-12-14 13:51:11 +0800）经独立 Claude Opus 5.5（`opus-gate`）`VERDICT: APPROVE_PREREG_V1` 签收后推送，随后在 `+15.4 s..+240.9 s` 后于无网 Podman 容器内确定性生成 `benchmarks/rq2_rns_confirmatory/`（`7000–7299`，300 题全过 `quality_ok`，对 `BURNED_REGISTRY.json` **380 条**已烧毁实例 `0` 碰撞，归档于 `df450f9`），并经数据前修订 `prereg-v1.1`（`f50a6a8`，仅 `http_timeout_s: 180 s -> 360 s`）启动 Stage-6 确认性执行（主仓只读冻结、结果保持盲态直至全量完成）。
> 4. **V2.1 基准扩库暂停至 `2027-01-15` 硬决策门与 RQ1 计划**：鉴于 `GISAgentBench`（`arXiv:2608.01645`，Pothuri et al. 2026；349 道 GIS Stack Exchange 实战题、6 个 AOI、平均 12 / 最高 43 步、128-API 脚手架、确定性容差文件评分、SOTA 32.7%）预计于 **2026 年 12 月底 / 2027 年 1 月初**公开 HF/GitHub 数据集与修订稿，**即日起暂停冗余的 150 题通用 V2.1 生态扩库，设为 `2027-01-15` 硬决策门**（分支 A：按期发布且通过沙箱/许可审计 → 采纳 `GISAgentBench` AOI 分层子集作 5 种子描述性 RQ1 独立外部生态验证，配本仓库紧凑高密度静默陷阱集 + 物理不变蜕变探针 + 300 题 RQ2 套件；分支 B：逾期未发或与 rootless Podman/许可不兼容 → 立即回退自建 V2.1 生态扩充，保护 2027 年 6 月毕设与 5 月初 NeurIPS E&D 节点）。Plan A 下 RQ1（干净版 `evolve-tools` vs `evolve-prompt` 及 FlashRSI 外部基线，各 5 种子）保持严格描述性；Pre-RQ1 非冻结阻断项 P2/P5/P10 已在隔离分支 `prep/post-stage6-gisagentbench` 闭环，P9 待 Stage-6 后收口。
> 5. **论文方法与局限性必报承诺（P7 / P8）**：正文与附录明确披露（a）Stage-2/4 仅调整工具指针/CLI 易用性与 `a6` 2 工具对称，4 段知识胶囊 `K_f` 与 `rq2-spec-v0` 逐字节一致（P7），并如实报告统一 tool-check 提示头与 `radiometry.py` 指针语义片段对 `a7 − a4`/Pigeot 的潜在影响；（b）完整报告 6 单元明细、`leave_one_cell_out_H1`（含去 `S×gemma4`、去 `R×gemma4`）、`wall_timeout_as_missing`、`itt_transport_missing_as_fail` 与 `transport_error` 按子类型（`connect_error`/`read_timeout`/`http_5xx`）分臂统计（P4/P8）；（c）试点 2 次重试偏离与 N 族试点早于 Stage-4 统一提示头（见 `docs/PREREG_V1.md` §6.4 与 `prereg/DEVIATIONS.md`）。

## 结论摘要

论文主攻 **NeurIPS 2027 Evaluations & Datasets track**（预计 2027 年 5 月初截稿，距今约 21 周），SIGSPATIAL 2027 保底。定位是评测论文，不是方法论文：在承认最新实战基准 `GISAgentBench` 已实现确定性容差文件评分的前提下，我们的正交贡献主体是三根支柱——**（a）带可校准五态静默陷阱诊断标签与 `valid_*` 合法替代不变性过滤的可执行地理数值评测**、**（b）物理真值严格不变的“元数据读取 vs 记忆先验”专项蜕变探针（`trap_prior_memorization`）**，以及 **（c）在 harness 产物层面做信息对齐（知识胶囊 `K_f`）因果操纵的 RQ2 拆解协议 + RSI 迁移/三维过拟合诊断**（并视 `2027-01-15` 决策门结合 `GISAgentBench` AOI 分层子集或自建 V2.1 池完成生态验证）。无论哪种产物形式胜出，结论都能发表。

- **主问题（Week-1 + 审计修订）**：在可执行地理与科学数值任务上，harness 自我改进的收益来自程序性知识、信息揭示还是可执行载体形态？在信息量严格对齐（同一知识胶囊 K_f）且探查器匹配的前提下，约定专用可执行工具相对文字规则能否在准确率不劣的同时降低生成开销（Pareto 占优），且 RSI 进化出的产物能否跨城市、跨参数、跨机制迁移？（区分于已发表“探索但忽略”现象的 [Agents Explore but Agents Ignore](https://arxiv.org/abs/2604.17609) 与 [ContextBench](https://arxiv.org/html/2602.05892)，并按 [Zhang (2026)](https://arxiv.org/pdf/2609.33153) 对齐工具/规则的信息估计量。）
- **预注册确认性检验（Plan A 已锁定，`prereg-v1` 已封库，Bretz 图式加权 Holm，独占单侧 `α = 0.025`）**：
  - **RQ2 确认性主检验（R/N/S 3 族 × [4 核心臂 `a4/a5/a6/a7` × 100 + 5 锚点臂 `a1/a2/a8/a7_opaque/a4_decoy` × 40 同块交错] × 2 开源模型 `Qwen4-35B-A3B-FP8` & `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` = `3,600` runs，实测口径预计 `~300–390 CU`；`R_oos` 已在试点阶段收口、确认性剔除；另加 Gemini 3.8 Flash 480 runs API 天花板描述对照）**：唯一主终点 **H1** `a7` 相对 `a5` 非劣效（`δ = 7.5 pp`，按实例聚类 Wald 检验，M2 报告限制由 H3 拒绝保障，并报 `δ = 5.0 pp`、Pigeot 三臂保留率与 `leave_one_cell_out_H1`；CPMP 优效仅作描述性指标）；关键次终点 **H2** 生成 token 几何均值比 `< 1`（H1→H2 串行守门，`H1 ∧ H2` 即 Pareto 占优）、**H3** `a5 − a4 > 0`（知识效应）、**H4** `a7 − a6 > 0`（工具通道执行 vs 文字可用性）。
  - **RQ1 生态诊断与产物类型编码（Plan A 下严格描述性：5 种子效应量、95% CI、全口径成本–成功率前沿与四类产物编码）**：干净版同算法受控对 `evolve-tools` vs `evolve-prompt` 与 FlashRSI 外部算法（GEPA、ACE、SRN、Meta-Harness、OPRO、DarwinX/ADAS）各 5 种子，**彻底禁绝复用 RQ2 实例**（Stage-6 后采用独立增量账本 `BURNED_REGISTRY_POSTPREG.json` 双账本校验，见 §Pre-RQ1 清单），坚持**独立种子最终快照**为唯一推断单位，并在启动前先补齐 P2/P5 工程与同城对照修复。
- **双层非饱和基准架构（`2027-01-15` `GISAgentBench` 决策门 + 紧凑高密度静默陷阱与专项蜕变探针）**：暂停冗余的 150 题通用 V2.1 生态扩充直至 **2027-01-15 硬决策门**——若 `GISAgentBench`（`arXiv:2608.01645`）按期公开发布并通过 rootless Podman/许可审计，则采纳其 **AOI 分层子集**作为 5 种子描述性 RQ1 的独立外部生态验证（显式记录 128-API vs bare-bash 沙箱适配与步数预算采样），配合本仓库紧凑高密度静默陷阱套件（P1–P8、`valid_*` 合法替代过滤、`provenance ∈ {real, real+metamorphic, synthetic}`）+ 16–20 题物理不变蜕变探针 + 300 题 RQ2 确认性套件；若逾期或不可兼容，则立即回退至原 150 题自建 V2.1 生态池以守住毕设与 NeurIPS 截稿线。主指标统一采用 **`pass@1 (B = 40)`**，配合首次正确步（FPS）、`B ∈ {20, 40, 80}` 预算扫描与 token–精度 Pareto 曲线。
- **严格零现金算力与统一执行栈（现金支出 ¥0；2026-12-15 实测校准）**：主力推理在 **Colab RTX PRO 6000 Blackwell（96 GB VRAM，每月 1,000 CU，实测费率 `~12.35 CU/hr`，Stage 3/4 实测 `~0.10–0.13 CU/rollout`；截至 12-15 Stage-6 启动前剩余 `764.95 CU`，足以零现金覆盖 Stage-6 确认性 `3,600` runs 预计 `~300–390 CU` 并留存余量）**，经 **Google 官方 `colab ssh --proxy-mode` 加密端口转发** + `colab/watchdog_vllm.sh` 外部探活熔断直连本机统一 **rootless Podman 4 GB 沙箱（12 并发，锁定 `vllm==0.35.0rc1.dev910+g807e9d0be` + `localhost/geo-rsi-sandbox:v1`）**；Gemini 每月 \$40 可累积额度 + Azure ¥400 覆盖闭源天花板对照；百炼仅余约 ¥28 不续费、严禁与开源 vLLM 混跑；Claude \$100 默认不开。
- **当前进度与近期里程碑（2026-12-16 更新）**：（1）**12-11–12-15 已完成**：`rq2-spec-v0` & `e3-plan-v1` 双标冻结 → E3-0 & E3 Stage-1 锁定 **Plan A**（`b134ff1`）→ Stage-3/4 双模型试点锁定 `Qwen4` + `Gemma-4-26B-A4B`（`muse30b` `27.8 rph` 淘汰、`gemma4` `80.4 rph` 验收通过）→ `opus-gate` `APPROVE_PREREG_V1` → **`prereg-v1` 打标（`2d0ad419...` → `cdeeeef2...`）与 `7000–7299` 300 题封库（`df450f9`）** → 数据前修订 **`prereg-v1.1`**（`f50a6a8`，`0 / 3,600` 运行前仅将 `http_timeout_s` 从 `180 s` 升至 `360 s`，`cmd_timeout_s = 180` 与全部 SAP/工具/胶囊/封库不变）；（2）**Stage-6 执行中（主仓 `f50a6a8`，盲审未揭盲）**：配合 `colab/watchdog_vllm.sh` 跑完 `3,600` 次开源确认性 + Gemini 480 次对照；同期在隔离 worktree 分支 `prep/post-stage6-gisagentbench` 零 CU 闭环 P2/P5/P10 与规划更新；（3）**`2027-01-15` 硬决策门与 01–02 月**：Stage-6 后合并 P2/P5/P10 并补齐 P9 双账本；按 **2027-01-15** 门控择一执行 `GISAgentBench` AOI 分层子集接入（分支 A）或自建 V2.1 扩库回退（分支 B），并完成 5 种子描述性 RQ1 与多模型主榜；（4）**03–05 月初**：人工一致率（Cohen's κ）、Croissant/OCI/HF 归档、双盲匿名化与写作投稿 NeurIPS 2027 E&D。

本文合并自五份文档：[统一研究问题](https://claude.ai/artifact/PUzaJY2SHQAN351SMBoK4Q)（为纲）、[投稿方向评估](https://claude.ai/artifact/6jusHXaZ7sHBju7bsEx2J9)、[实验设计方案](https://claude.ai/artifact/4P72dX7GHoQCWQhK2F6Neb)、[创新点梳理](https://claude.ai/artifact/2a4VY27LfL6oJzqvMkowdc)、[RSI 对比基线调研](https://claude.ai/artifact/29daWZdA7yrW8BKndSsexj)，并经仓库代码复核、统计功效二审与零现金算力对齐修订。原文档间有冲突时以本版为准，未解决的分歧集中列在最后一节。

## 研究问题

主问题由研究问题、实验设计、审稿人三个线程在 2026-12-10 收敛定稿，并经代码与统计功效复审收紧为单主终点 + 配对机制检验。它把第二阶段原先同时在回答的四个问题（基准可信吗、冻结内核安全吗、工具优于规则吗、小模型能自我改进吗）收成一个可检验的命题，并且不依赖“我们的方法赢”。

### 术语

| 术语 | 含义 |
| --- | --- |
| 产物形式 | RSI 把改进保存成什么：只改提示（GEPA、OPRO、`evolve-prompt`）、文字剧本（ACE、SRN）、代码或工具（Meta-Harness、ADAS、DarwinX、`evolve-tools`）。外部算法同时混杂搜索策略与轨迹可见性，唯有 `evolve-prompt` vs `evolve-tools` 严格隔离产物形式 |
| 陷阱标签 | 评分器基于归一化距离上限与次近邻分离度阈值给出的五态诊断：`pass`、`near_miss`（贴近真值但小幅超容差）、`trap_*`（命中特定失效机制，如 `trap_no_offset`、`trap_prior_memorization`、`trap_euclidean_buffer`、`trap_overfit_both_minus1000`）、`ambiguous`（双陷阱距离重叠）与 `unmatched`（超出阈值，未命中任何预设陷阱） |
| 近迁移 | 同一陷阱机制家族内换真实数据源/参数、换留出城市，或同一家族内的多时相组合反过拟合检验（如 2021 偏移 0 vs 2025 偏移 −1000） |
| 远迁移 | 训练陷阱族（T1–T4）中完全未见的全新领域机制，约 12 题：分类栅格误用双线性重采样破坏类别编码、分区统计 `all_touched` vs 像素中心口径、面积加权 vs 像元等权（Simpson 悖论）、GTFS 跨午夜时刻（`25:30:00`）与日历例外、矢量无效几何/自相交或垂直单位混用 |
| 专项蜕变探针 | 约 16–20 题分层诊断集：同步重编码真实影像像素 DN 与元数据校准参数（如 offset 取 −500 / −1500 / +200 或隐去传感器/年份命名），保证物理反射率/NDVI 真值严格不变，用于区分“真读元数据”与“背诵哨兵 2 号两档约定”（`trap_prior_memorization`） |
| 可控泄露 | 同一算法分别用“带陷阱标签”和“只给成败 + 数值误差”两种反馈运行，用来量化过拟合评分器的上界 |
| 干净版 `evolve.py` | 去掉四处混杂后的自有方法：（1）提示不点名工具类型且删除“优先写工具/防 `grep \| head`”偏置引导；（2）反馈不含陷阱标签；（3）接受门在扩大的选择集（12–16 题）上做统计门控而非 +1/9；（4）主实验去除人工 `FORBIDDEN_TERMS` 禁词黑名单（单列为消融臂 `G-lint`）。同时拆出同算法受控双臂：`evolve-tools` 与 `evolve-prompt` |
| `gen_00` | 所有算法共同的起点 harness（Freehand 式，仅 `bash` 工具、`max_steps` 25、`temperature` 0.2，容器内装全 `scipy`/`xarray`/`netCDF4`） |

### 三层结构（2026-12-16 Plan A 锁定、`prereg-v1.1` 与 `GISAgentBench` 决策门口径）

| 层级 | 内容 | 统计地位 | 正文篇幅 |
| --- | --- | --- | --- |
| 基准（诊断套件 + 外部/回退生态池） | 紧凑高密度静默陷阱集（P1–P8、五态标签、`valid_*` 不变性）+ 16–20 题物理不变读取-vs-记忆蜕变探针 + 300 题 RQ2 套件；**生态验证层设 `2027-01-15` 硬决策门**：若 `GISAgentBench` 按期公开且过审则采纳其 AOI 分层子集（显式处理 128-API vs bare-bash 与步数预算采样），否则回退自建 V2.1 约 150 题主池（种子段 `1000–1999`，与 RQ2/E3 零重叠）；主指标 `pass@1 (B=40)` + FPS + `B∈{20,40,80}` 扫描 | 基础设施 | 主体 |
| 多模型测评 | 开源主力（`Qwen4-35B-A3B-FP8`、`Gemma-4-26B-A4B-it-FP8-dynamic` 等多开源模型）+ Gemini 3.8 Flash / 4-Carbon + GPT 旗舰分层抽样；报 `pass@1(B=40)`、四态分解与 token–精度 Pareto | 描述性 | 主体 |
| **RQ2 为什么（唯一确认性主检验）** | R / N / S 三族 × [核心 4 臂 `a4/a5/a6/a7` × 100 + 锚点 5 臂 `a1/a2/a8/a7_opaque/a4_decoy` × 40 同块交错] × 2 开源模型（`3,600` runs，`R_oos` 已在试点收口）+ Gemini 480 runs 天花板对照；知识胶囊 `K_f` 逐字对齐 | **预注册确认性主检验**（`prereg-v1`，Bretz 图式 Holm，独占单侧 `α = 0.025`） | 主体 |
| RQ1 学到了什么 | 干净版同算法受控对 `evolve-tools` vs `evolve-prompt`（Plan A 已锁定：5 种子描述性 + 95% CI）+ FlashRSI 外部生态算法（各 5 种子）+ 四类产物编码与三维过拟合分解 | 严格描述性（不借用 RQ2 `α`） | 主体 |

### RQ1：迁移还是过拟合（方案 A 描述性 / 方案 B 升格条件见 E3）

- **指标与推断单位**：冻结近迁移留出集（30 题 × 3 次采样）上 `pass@1 (B=40)` 相对 `gen_00` 的配对增益；**唯一合法推断单位为独立进化种子最终快照**（拒绝按“单次提案”伪重复分析）。
- **为什么锁定方案 A**：原规划“8 种子功效 0.83–0.87”隐含了每个进化种子均成功（`π = 1.0`）。计入种子成功率 `π` 后（`α = 0.025` 双侧，真实差 `+20 pp`）：`π = 0.9` 时 8 种子功效降至 `0.64–0.67`，`π = 0.7` 降至 `0.36`；真实差 `+12 pp` 时最高仅 `0.35`（模拟脚本见 [`docs/gemini-review/04-e3-design.md`](./gemini-review/04-e3-design.md)）。原设计拟仅当 E3 无偏试跑（种子 `9000–9099`）通过全部升格门槛才切方案 B；E3 Stage-1 已触发预承诺中期止损 `STOP_FUTILITY -> PLAN_A`（`b134ff1`），故方案 A 正式锁定（RQ1 以 5 种子报效应量、95% CI、全口径成本–成功率前沿与产物四类编码）。
- **次要生态分析（Secondary / Ecological）**：
  - FlashRSI 外部算法按产物形式分组对比（代码/工具组 Meta-Harness、DarwinX/ADAS vs 文字剧本 ACE、SRN vs 仅提示 GEPA、OPRO，各 5 种子），报告配对效应量与 95% CI；明确说明跨算法混杂搜索策略与轨迹可见性。
- **过拟合的三维操作化**：
  1. **泛化差距**：训练集、选择集与冻结留出集三段增益之差；
  2. **常数/机制过拟合**：留出集上的 `trap_overfit_*` 与专项蜕变探针上的 `trap_prior_memorization` 发生率；
  3. **脆性过拟合**：留出集上相比 `gen_00` 新增的 `no_valid_answer`、`unmatched` 失败或单题回退率。
- **可证伪预测**：带陷阱标签反馈（可控泄露臂）时训练分数上升更快，但泛化差距更大。

### RQ2：信息对齐载体机制检验（确认性主检验，Bretz 图式加权 Holm）

动机来自 Phase-2.5 自截断案例及 Week-1 / E1 / E2c 880 次先导拆解：被动只读工具 `a4` 保证 100% 观测但 `used` 仅 63.7%（53.8%），规则在工具 stdout 通道 `a6` 仍有衰减（70.0%），而封装同一程序性知识的主动约定专用工具 `a7` 在探查器匹配的 `a7 vs a5` 对比中准确率持平（67 vs 66, `p = 1.0`）且生成 token 降约 17–20%（几何比 `0.797`；E1 为当前唯一探查器匹配的先导支持）。

- **确认性三族与知识胶囊 `K_f`（种子 `7000–7299`，打 `prereg-v1` 后确定性生成）**：
  - **R（多产品辐射定标 `v2_02 + N1`）** → `radiometry.py`（仅封装 `K_R` 对应的 S2 + Landsat C2 与 5 个命名 QA 位，越界报错退出）；
  - **N（有向合法路网 `v2_03 + N2` `h1/h2`）** → `osm_graph.py`（仅单行 + 环岛 + 节点 `via` 转向限制，明确 `busway/customers` 规则；`via-way` 留基准 `h3` 防 Qwen 触底）；
  - **S（GTFS 服务日 `v2_07 + N3`）** → `gtfs_service.py`（`exact_times=1`、严格 `[start_time, end_time)`、`agency_timezone`、多 feed 隔离与 DST `noon − 12h`）；
  - 备选 **N4（ERA5/ERA5-Land 累积约定）** → `deaccumulate.py`（未启用）。三族工具均已通过 O1–O6 六条非 oracle 可审计判据，先后于 2026-12-11 打 **`rq2-spec-v0`** tag 冻结规格与胶囊、2026-12-14 经 `opus-gate` 签收打 **`prereg-v1`** tag 冻结全部 21 份实现与配置 SHA。
- **臂与样本（按实例分块、块内 9 臂同块交错随机排程，`run_rq2_confirmatory.py`）**：
  - **核心 4 臂 × 100 实例/族/模型（2,400 runs）**：`a4_passive`（仅探查器）、`a5_passive_ksys`（探查器 + 系统提示 `K_f`）、`a6_passive_kstdout`（2 工具对称：`inspect_geo.py` byte-0 置顶 `K_f` + `domain_ref.py`）、`a7_active`（探查器 + 主动工具，统一中性 I/O 指针）；
  - **冻结 5 锚点臂 × 40 实例/族/模型（同块交错，`1,200` runs；核心 + 锚点共 `3,600` runs）**：`a1_bare`（裸基线）、`a2_ksys_only`（仅系统 `K_f`）、`a8_active_ksys`（叠加）、`a7_opaque`（不可读打包源码，剥离读源码混杂）、`a4_decoy`（安慰剂第 2 工具）；`R_oos` 已在试点阶段完成双模型 6 题 × 4 臂安全验证（全臂 100%、`a7` 0/12 调用），按 B7 从确认性剔除（`oos_seeds = []`）；
  - **天花板对照**：Gemini 3.8 Flash 在 `a1_bare/a5_passive_ksys/a6_passive_kstdout/a7_active` × 同批 40 锚点实例 × 3 族（480 runs，API，只作描述，不与开源合并）。
- **终点与图式加权 Holm**（Bretz 等 2009，Plan A 独占单侧 `α = 0.025`，初始权重 H1 0.5 / H3 0.2 / H4 0.3 / H2 0；转移 H1→H2 1，H2→H3/H4 各 0.5，H3→H1/H4 各 0.5，H4→H1/H3 各 0.5；详见 [`docs/PREREG_V1.md`](./PREREG_V1.md) §4.3）：
  - **H1（唯一主终点）**：`a7` 相对 `a5` 通过率非劣效（`δ = 7.5 pp`，6 单元等权、按实例聚类 Wald 检验；M2 报告限制要求仅在 H3 拒绝时解读，并报 `δ = 5.0 pp`、Pigeot 三臂保留率与 `leave_one_cell_out_H1` 敏感性；按 `opus-gate` B2，**CPMP 优效切换已移出确认性决策、仅作描述性指标 `descriptive_h1_superiority_ci95_gt_0`** 以严守 FWER ≤ 0.025）；
  - **H2（H1 成立后检验）**：`a7/a5` 生成 token（含 reasoning）几何均值比 `< 1`（H1 ∧ H2 即 Pareto 占优；缺失/`<= 0` token 严格 `ValueError` fail-closed）；
  - **H3（操纵检验）**：`a5 − a4 > 0`；**H4（同通道机制）**：`a7 − a6 > 0`（可执行工具 vs 工具通道文字可用性）。
  - **试点门禁实绩（已完成 v0/v1/v2，种子 `8001–8196`，共 `1,252` runs）**：合并双模型（`qwen4` + `gemma4`）最终复算门禁为 **N 5/5 PASS、R 4/5 PASS**（G3 复算 `68.75% / 90.91%`）、**S 2/5 PASS**（G3 `100%/100%`、G4 `+40.6 pp` PASS；详见 `docs/PREREG_V1.md` §6）。

### 描述性结果（不做显著性声明）

- 每个模型按陷阱族、城市、近/远迁移及专项蜕变探针的通过率，以及轮数、时间、费用。
- 五态诊断分布（`pass` / `near_miss` / `trap_*` / `ambiguous` / `unmatched`），明确报告 `unmatched` 与 `ambiguous` 占比，以及第二人独立标注与自动判定规则的一致性（Cohen's κ）。

## 创新点与相关工作

只看第二阶段（`geo-rsi-infra`），能写进论文的创新集中在评测设计与诊断协议上；方法层面的每一条都有近邻工作，且目前没有任何一项比较达到统计显著。论文贡献依次是：带可校准陷阱标签与读取-vs-记忆探针的去剧透蜕变基准、迁移与过拟合三维分解协议、关于 RSI 产物形式与知行差距的实证发现。

### 创新点分级

| 创新点 | 新颖性 | 证据强度 | 论文中的定位 |
| --- | --- | --- | --- |
| 带五态静默陷阱标签与“读取 vs 记忆”蜕变探针的可执行地理数值评测，及对 6 个公开 GIS 智能体基准（含 `GISAgentBench`）的审计 | 中高：FlashRSI 的 33 个基准中没有地理空间数值任务；在已有确定性文件评分基准（`GISAgentBench`）之外提供正交诊断层 | 审计强（ScienceAgentBench GIS 24/27 为 VLM 评图，GABench 53/57 依赖 VLM，GeoNatureAgent 45 个错例中 39 个为评分器缺陷，Earth-Bench 为选择题；同时如实记录 **`GISAgentBench`**（`arXiv:2608.01645`）已对 349 道 GIS Stack Exchange 实战题实现确定性容差文件评分，不宣称“全部既有 GIS 基准皆缺确定性文件评分”） | 核心贡献锚定三根正交支柱：（a）五态静默陷阱诊断标签 + `valid_*` 合法替代不变性；（b）物理不变的读取-vs-记忆蜕变探针；（c）信息对齐（`K_f`）确认性 RQ2 + RSI 迁移诊断；通用生态扩库暂停至 `2027-01-15` 决策门 |
| 改进产物形式对迁移的受控因果检验，含 `grep \| head -40` 主动自截断机制案例与配对 RQ2 拆解 | 中：现有工作把形式当设计选择而非受控变量；“同搜索器产物形式受控对照 + 信息对齐配对机制检验”需预注册前逐篇核实 | 定性案例强，定量弱（2×2 每格 4 次，p = 0.43，仅 1 题） | Plan A 下 RQ2 为唯一确认性主检验 + RQ1 5 种子受控对作描述性诊断，不写“协同已证明” |
| 冻结评测内核与四层 OS 沙箱，及 `setsid` 超时逃逸、20 GB OOM、`OOMPolicy=stop` 三起真实事件 | 低：FlashRSI 已有不可变快照、每题容器、宿主机评分 | 强（确定性事件），但频率数据不足 | 实现细节；逃逸与 OOM 行为若在大规模运行中统计频率，可作经验观察 |
| 同一 `Qwen4-35B-A3B` 兼任任务与元智能体，从空工具自动进化出 3 个工具（`evo_v1`，54 次运行 ¥1.71） | 中低：框架与 DarwinX 同构 | 弱：留出 3/6 → 5/6 → 4/6，p ≥ 0.55；`c02` 全代 0/3（受无 `scipy` 与损坏工具 `netdist.py` 拖累）；轮数 −48%、耗时 −76% 是最一致的信号 | 可行性演示与预实验，效率改善按全口径（含 RSI Tax）作描述性结果 |

### 论文中应避免的说法

- “留出盲测零退化、大幅提分 +16.7 至 +33.3 pp”：每题仅 3 次，且最终谱系 `gen_02` 留出低于 `gen_01`。
- “2×2 消融证明了反思与工具的协同”：每格 4 次，p = 0.43。
- “仅凭跨算法分组比较就证明代码产物因果优于提示产物”：外部算法混杂搜索策略与轨迹可见性，产物形式因果结论只依托同算法受控对（`evolve-prompt` vs `evolve-tools`）与 RQ2。
- “全自主、零人工干预”：旧版 `evolve.py` 提示点名了工具类型、明示优先写工具、反馈带陷阱标签且内置 36 项人工禁词表。
- “跨任务泛化”：旧版只有 2 个维也纳留出题，且 `c04` 题面提示“逐景独立读 XML”并与 `c01` 共享同一 Sentinel-2 偏移机制。
- “`trap_overfit = 0` 即代表零过拟合”：脆性过拟合、选择性过拟合与记忆先验不会触发预设的单一常数陷阱。
- “比前沿模型快 10 倍”“首个自进化 GIS 智能体”：前者不是方法对照，后者 GeoForge 已在前。
- “耗时 −76%”若不计入元智能体的提议、重试与被拒候选开销（RSI Tax），会被指口径不全。

### 相关工作与差异

| 路线 | 代表工作 | 已回答 | 我们的空白 |
| --- | --- | --- | --- |
| 可执行 GIS 智能体基准 | [**GISAgentBench**](https://arxiv.org/abs/2608.01645)（Pothuri et al. 2026；349 道 GIS Stack Exchange 实战题、6 个 AOI、平均 12 / 最高 43 步、128-API 脚手架、确定性容差文件评分、SOTA 32.7%；HF/GitHub 数据集与修订稿预计 2026 年 12 月底–2027 年 1 月初发布） | 已有大规模真实从业者多步 GIS 任务与**确定性容差文件评分**（驳斥“全部既有 GIS 基准都缺确定性文件评分”的过度断言） | **正交差异化三支柱**：（a）无五态静默陷阱机制标签与 `valid_*` 合法替代不变性过滤；（b）无物理真值严格不变的“元数据读取 vs 记忆先验”蜕变探针；（c）无信息对齐（`K_f`）的载体因果拆解（RQ2）及 RSI 迁移/三维过拟合诊断；且 128-API 专用脚手架与 bare-bash 沙箱语义不同 |
| 统一 RSI 框架 | [FlashRSI](https://github.com/RUC-NLPIR/FlashRSI)（14 个算法、33 个基准） | 如何公平、安全地比较 RSI 算法 | 无地理数值基准，无带阈值失效机制标签评分器，不研究受控产物形式 |
| 冻结模型、进化 harness | [DarwinX](https://huggingface.co/papers/2608.07545)、[Meta-Harness](https://arxiv.org/abs/2603.28052)、[RRSI](https://arxiv.org/abs/2609.24972)、[HarnessPro](https://arxiv.org/html/2610.26770) | harness 进化能提升表现；RRSI 已有 leakage critic 与噪声下限 | 提升中多少是可迁移能力、多少是评分器/任务过拟合 |
| 文字经验 / 上下文进化 | [GEPA](https://arxiv.org/abs/2507.19457)、[ACE](https://arxiv.org/abs/2510.04618)、ExpeL、Dynamic Cheatsheet | 文字经验能提升表现 | 文字被“理解”后是否因主动自截断或执行负担而落空 |
| 工具制造 / 技能库 | Voyager、LATM、CRAFT、CREATOR、Alita | 智能体能造可复用代码 | 同搜索器/同实例配对下，可执行工具相比文字规则强在哪 |
| 地理方向自进化 | [GeoForge](https://arxiv.org/html/2608.10494v1)（非参数记忆）、[GeoEvolve](https://arxiv.org/html/2509.21593v1) | 地球观测智能体可自进化 | 在选择题或弱验证基准上评测、不报方差与过拟合拆解 |
| 门控与统计接受 | [Anytime-Valid Certificates](https://arxiv.org/html/2607.00871)、[When Self-Evolution Backfires](https://arxiv.org/pdf/2608.05810) | 提交前门控防回退 | 反衬 `evo_v1` 的 +1/9 接受门与过弱工具冒烟门 |
| 极简脚手架 | [Freehand](https://microsoft.github.io/FreeHand/)、[GISclaw](https://arxiv.org/html/2603.26845v1) | 极简 bash 脚手架可胜过重脚手架 | 不跨任务进化；我们的 `gen_00` 借鉴它 |

Voyager、LATM、CRAFT、ExpeL 等 2023 年前后的工作没有在本轮重新打开原文核对，引用前需确认。

## 对比基线

所有外部基线都通过 [FlashRSI](https://github.com/RUC-NLPIR/FlashRSI) 跑，不再逐个在自有内核里重写。FlashRSI（人大高瓴，Apache-2.0）在同一接口下实现了 OPRO、GEPA、ACE、Meta-Harness、RRSI、ADAS、DarwinX、Evo-Harness 等 13–14 个算法；Target 与 Worker 模型分开配置，均支持自定义 OpenAI 兼容 `base_url`，可直接指向 **Colab RTX PRO 6000 自托管的 vLLM/SGLang 端点**或 **GCP Vertex AI 端点**（免百炼 API 限流，零现金支出）。

### 算法臂

| 产物形式 | 算法 | 种子 | 统计定位 | 优先级 | 回答的问题 |
| --- | --- | :---: | --- | :---: | --- |
| 仅提示 | 干净版 `evolve-prompt` | **5** | **Plan A 受控对（描述性，报效应量与 95% CI）** | 必做 | 与 `evolve-tools` 共享同一搜索器/反馈/门控，严格隔离产物形式 |
| 代码/工具 | 干净版 `evolve-tools` | **5** | **Plan A 受控对（描述性，报效应量与 95% CI）** | 必做 | 同算法下允许生成可执行工具相比仅改提示的净增益 |
| 仅提示 | [GEPA](https://arxiv.org/abs/2507.19457) | 5 | 生态对比（报 CI） | 必做 | 外部帕累托提示进化能学到多少 |
| 文字剧本 | [ACE](https://arxiv.org/abs/2510.04618) | 5 | 生态对比（报 CI） | 必做 | 只增不删、无接受门的剧本是否污染 |
| 文字剧本 | 简单笔记基线 SRN（[The RSI Tax](https://arxiv.org/pdf/2611.13524)：≤ 2048 token） | 5 | 生态对比（报 CI） | 必做 | 复杂 RSI 是否真的胜过一条简单笔记 |
| 代码/工具 | [Meta-Harness](https://arxiv.org/abs/2603.28052) | 5 | 生态对比（报 CI） | 必做 | 全历史轨迹访问 + 脚手架代码进化是否优于失败摘要 |
| 仅提示 | OPRO | 5 | 生态对比（报 CI） | 应做 | 扩充仅提示组的外部算法覆盖 |
| 代码/工具 | [DarwinX](https://huggingface.co/papers/2608.07545) 或 [ADAS](https://arxiv.org/abs/2408.08435) | 5 | 生态对比（报 CI） | 应做 | 档案 + 重组是否更不易过拟合 |
| 代码/工具 | [RRSI](https://arxiv.org/abs/2609.24972)、Evo-Harness | — | 探索性 | 可选 | RRSI 的 LLM critic 与静态防泄露词表的对比 |

### 对照臂

| 臂 | 内容 | 排除的解释 | 优先级 |
| --- | --- | --- | :---: |
| L-code / L-prompt | `evolve-tools`、GEPA 各加“反馈带陷阱标签”（各 5 种子） | 可控泄露，量化评分器过拟合上界 | 必做 |
| C1 | `gen_00` + 更多步数和 token | 提升只是推理预算更多 | 必做 |
| C2 | `gen_00` 的 best-of-N（同训练预算挑随机措辞扰动） | 多试几次加选择偏差 | 必做 |
| 原配置 | `evolve.py` 原样（点名工具类型 + 工具偏置 + 陷阱标签 + 禁词表 + 旧接受门），3 种子 | 人写先验与混杂项的总贡献 | 应做 |
| `G-lint` | 干净版 `evolve-tools` + 静态禁词黑名单（`FORBIDDEN_TERMS`），3 种子 | 人工禁词防泄露门禁本身的抑过拟合效应 | 应做 |
| C5 | 人工通用工具包 `inspect_geo.py` | 进化出的工具是否不如人写的 | 应做 |

### 公平性规则

- **预算单位与充分性校准**：以训练+选择阶段的 Target rollout 次数对齐，基准设为每种子 450 次（**必须配合 minibatch 筛选机制**，每轮先在训练子批筛选候选、仅对胜出候选做选择集门控；若全量评估 20 题训练 + 12–16 题选择，450 次仅够约 10–12 个候选，不足以让 GEPA/DarwinX 收敛）。FlashRSI 各算法原生预算单位与 minibatch 换算规则在第 3–5 周 smoke 实测后写入预注册；若预实验显示多轮算法未收敛，在 `prereg-v1` 前将单种子预算上调至 600–750 次（利用 Colab GPU 冗余可零现金吸收）。同时完整记录全部 Target 与 Worker（元模型提议、重试、被拒候选）token 与等值算力开销（对标 The RSI Tax 口径）。
- **模型与起点**：主实验 Target 与 Worker 均为开源 **`Qwen4-35B-A3B`**（vLLM/SGLang 固定权重、FP8/BF16 与量化配置写进预注册，复现性高于闭源云 API）；所有算法从同一 `gen_00` Snapshot 出发（容器装全 `scipy`、`xarray`、`netCDF4`）。
- **无额外防过拟合偏袒**：除独立消融臂 `G-lint` 与原配置外，所有主实验算法**统一不加人工禁词黑名单**，保证对比口径一致且不人为压制待测过拟合现象。
- **反馈与选择**：除可控泄露臂外，反馈只给成败 + 数值误差；只用训练 + 选择集选最终 Snapshot，冻结留出集只评一次。

### 接入与工具门禁加固

- **FlashRSI 适配器**：`geo-bench` 注册为 FlashRSI 的一个 benchmark：适配器加载训练 / 选择 / 留出划分，评分调用升级后的 `benchmarks/score.py`（带距离上限与分离度检查），标签与真值留在宿主机；执行器跑在 GCP 64–128 GB 大内存并发 VM 上的 rootless Podman OCI 容器（每题一容器、单步执行内加 PID/进程组清理与 4 GB 内存上限，详见末节），所有算法共用同一执行器。先用 GEPA 做 smoke，接通后可反向贡献上游作为第 34 个 benchmark。
- **Gate 2 冒烟测试加固**：修复现有 `evolve.py` 仅在含 `sample.csv`/`meta.xml` 的空壳目录上试跑或 `--help` 返回 0 即放行的漏洞（曾放过含致命构造 bug 与低效内循环的 `netdist.py`）。新 Gate 2 必须在迷你真实数据 fixture（小栅格 + 小矢量 + 小路网）上实跑每个提案工具，验证退出码、输出非空、无静默异常与耗时上限。

STOP、Promptbreeder、Voyager、AlphaEvolve、HarnessPro、Self-Improvement Memory、DGM、DGM-H、HELIX 放在相关工作里引用，不作为基线。

## 实验设计、时间线与零现金预算

实验部分约 13 周（2026-12-10 至 2027 年 3 月中），贴合 Colab 与 Gemini 的 **12 月 / 1 月 / 2 月**月度额度周期分批推进；之后约 8 周留给审计收尾、合规发布与写作，对齐 NeurIPS 2027 E&D 预计 5 月初的截稿。必做 **3.56 万次**，必做 + 应做 **5.23 万次**，**全部靠现有代币与算力额度覆盖（¥0 现金支出）**。

### 基准：双层蜕变生成器与 `2027-01-15` `GISAgentBench` 硬决策门

> **2026-12-16 扩库暂停与 `2027-01-15` 硬决策门**：鉴于 **`GISAgentBench`**（`arXiv:2608.01645`，Pothuri et al. 2026：349 道 GIS Stack Exchange 实战题、6 个 AOI、平均 12 / 最高 43 步、128-API 脚手架、确定性容差文件评分、32.7% SOTA）计划于 **2026 年 12 月底 / 2027 年 1 月初**公开 HF/GitHub 数据与修订稿，**即日起暂停冗余的 150 题通用 V2.1 生态扩充，至 `2027-01-15` 执行二选一硬门控**：
> - **分支 A（采用 `GISAgentBench` 外部生态验证，前提：`≤ 2027-01-15` 干净公开发布且通过 rootless Podman 沙箱与许可审计）**：选取 `GISAgentBench` **按 AOI 分层抽样的独立外部子集**作为 5 种子描述性 RQ1 的外部生态验证集（显式处理并记录 **128-API 脚手架 vs bare-bash 沙箱适配**差异，以及与最高 43 步匹配的步数预算采样，例如 `pass@1 (B = 40)` 及 `B ∈ {20, 40, 80}` 扫描），与本仓库**紧凑高密度静默陷阱套件 + 16–20 题物理不变蜕变探针 + 300 题 RQ2 确认性套件**形成互补组合，避免重复造通用生态大池。
> - **分支 B（立即回退自建 V2.1 生态扩充，触发条件：逾期至 `2027-01-15` 仍未发布，或因许可/128-API 强耦合/数据托管限制与 rootless Podman 不兼容）**：不再等待，立即启用下方自建 V2.1 约 150 题生态池规范，确保 **2027 年 6 月本科毕设**与 **2027 年 5 月初 NeurIPS E&D** 关键路径不受外部发布拖累。

1. **生态验证层（按 `2027-01-15` 门控择一：分支 A `GISAgentBench` AOI 分层子集 / 分支 B 回退自建约 150 题 V2.1 主生态池，4 城市）**：
   - **题面彻底去剧透**：统一采用 `c01_park_ndvi` 的真实业务需求风格，删去 `c02`–`c05` 现有的显式避坑提示（如“不要用 Web Mercator”“逐景独立读 XML”“使用 `np.gradient`”）。
   - **真实原生约定 + 多步骤耦合**：主生态池全部采用真实传感器/产品的未篡改元数据约定（Sentinel-2 PB 03.00 vs 04.00/05.11、Landsat Collection 2 `ST_B10`/`SR_B*`、MODIS/ERA5 NetCDF CF 属性、不同国家投影带与南半球 UTM），通过把 2–3 类异源数据串入同一工作流拉开模型梯度，保障地学与科学计算生态效度。
   - **装全标准科学计算栈**：OCI 镜像预装 `scipy`、`xarray`、`netCDF4`、`geopandas`、`shapely`、`pyproj`、`pyogrio`、`rasterio`、`networkx`，消除 `c02` 缺 `scipy` 导致的伪难点。
2. **专项诊断层：元数据读取 vs 记忆先验蜕变探针（约 16–20 题，单独分层报告）**：
   - 解决“哨兵 2 号真实偏移量只有 0 与 −1000 两档，无法区分模型是真的读了 XML 还是按年份/基线背了约定”的辨识盲区。
   - 构造方法（严格数学蜕变不变量）：取真实影像，**同步重编码像素 DN 与元数据校准参数**（如将 offset 设为非常规但物理自洽的 −500 / −1500 / +200，或隐去文件/目录中的传感器品牌与年份标识），使按元数据正确计算得到的地表反射率与 NDVI **与原真实影像严格相等**。靠背诵“哨兵 2 号 2025 减 1000”的模型会立刻触发 `trap_prior_memorization`。该探针**独立分层报告，不污染主生态池分数**。

| 陷阱族 | 自然变异与参数化维度 | 任务载体 | 层级 |
| --- | --- | --- | --- |
| T1 辐射偏移 / 缩放 | 真实产品/基线原生约定（S2 PB 03.00 偏移 0 vs 05.11 偏移 −1000、Landsat C2 scale/offset、云掩膜类别）及多时相组合反过拟合检验 | 公园/城区 NDVI 与跨年植被变化 | 近迁移（主池） |
| T2 NoData 哨兵值 | 真实栅格哨兵值（WorldPop `−99999`、DEM `−32768`/`NaN`、0 值有效与无效区分）及元数据声明方式 | 人口公平性、地形统计 | 近迁移（主池） |
| T3 坐标系与单位 | 地理 vs 投影、不同 UTM 带/地方投影、南半球坐标、Web Mercator 面积/缓冲畸变 | DEM 坡度、米制缓冲区、面积筛选 | 近迁移（主池） |
| T4 网络拓扑 | 单行道、共享顶点、立交不打断、步行接驳段、不同城市路网规模（提供 `scipy`） | 步行可达性 | 近迁移（主池） |
| 非地理对照 | NetCDF CF `scale_factor` / `add_offset`、带哨兵值的气候或科学表格统计 | 气候/环境时序统计 | 近迁移（主池） |
| 远迁移集（约 12 题） | 训练中完全未见的机制：分类栅格双线性重采样破坏类别码、分区统计 `all_touched` vs 像素中心、面积加权 vs 像元等权（Simpson 悖论）、GTFS 跨午夜时刻（`25:30:00`）与日历例外、无效几何/自相交或垂直单位混用 | 各类跨模态任务 | 远迁移（主池） |
| 读取 vs 记忆蜕变探针（16–20 题） | 同步重编码 DN 与元数据 offset/scale（如 −500 / −1500 / +200，或匿名化传感器名），物理真值严格不变 | 遥感反射率 / NetCDF 校准 | 专项诊断层（分层报告） |

- **城市与许可先行**：拟选维也纳、柏林训练，赫尔辛基、墨尔本（或圣地亚哥）留出。**第 1 周动工前必须完成全部 4 城市数据的再分发许可审查（尤其 OSM ODbL 与市政开放条款）**，不合规的城市立即替换。
- **数据划分与决策门分支对齐**：
  - **分支 A（采纳 `GISAgentBench` AOI 分层子集）**：本仓库聚焦紧凑高密度静默陷阱诊断集 + 16–20 题专项蜕变探针 + 已封库的 300 题 RQ2 套件（`7000–7299`，`df450f9`），并从 `GISAgentBench` 6 个 AOI 中按 AOI 划分训练/选择/跨-AOI 留出（另加同-AOI 留出对照满足 P5）执行 5 种子描述性 RQ1 与生态评测，显式报告 128-API vs bare-bash 适配及步数预算对齐。
  - **分支 B（回退自建 V2.1 150 题池）**：**RQ1 划分（74–78 题）**含训练 20 题、选择 12–16 题、同城留出对照（P5）、近迁移留出 30 题、远迁移留出 12 题与 16–20 题专项蜕变探针；其余 ~72–76 题作多模型扩展池。无论分支 A 或 B，均通过 P9 双账本校验保证与 **RQ2 确认性封库（`7000–7299`，300 题）**及 E3 零重叠。
  - **关于“58 道人工题精校子集”**：原源文档提及此子集，但当前仓库未落地且许可未核实；第 1 周核实后决定纳入或剔除，不提前写为硬性承诺。
- **质量门与评分器升级**：
  1. **五态评分器（`benchmarks/score.py`）**：去除无阈值最近邻强行归类；增设归一化距离上限与最近/次近陷阱分离度阈值，将非通过样本细分为 `near_miss`、`trap_*`、`ambiguous` 与 `unmatched`。
  2. **陷阱分离度门控**：每个实例配 1 个参考解 + ≥ 2 个陷阱解；除要求每个陷阱解有 > 10% 字段超出容差外，**新增陷阱两两最小分离度检查**，确保不同陷阱在数值空间可被稳定区分。
  3. **难度与复算校验**：每族抽样用强模型复核可解性；用 `gen_00` 跑 5 次去掉全对的题（校准采样不复用为正式评测）；真值由第二人独立复算，评分器做格式、单位、四舍五入鲁棒性测试。
- **防泄露**：留出城市数据在进化期间不放在机器上；题面按族共享模板但随机改写措辞；对进化产物做事后答案数值指纹扫描与泄露审计（不干预主实验进化，全部检查结果作附录公开）。

### 统计功效与检验校正（2026-12-11 四线程审计更新）

1. **确认性 RQ2 功效（100 实例/族 × 3 族 × 2 开源模型 = 600 配对聚类，Bretz 图式 Holm，4,000 次模拟见 [`03-rq2-prereg.md`](./gemini-review/03-rq2-prereg.md) §5.6）**：
   - 方案 A（RQ2 独占单侧 α = 0.025）：真实 `a7 − a5 = 0` 时 **H1 功效 ≈ 0.83**，`+2 pp` 时 ≈ **0.96**；H4（`+8 pp`）≈ **0.92**；H1 ∧ H2（token 比 0.80–0.90）≈ **0.77–0.96**。
   - 方案 B（历史备选，原拟 RQ2 0.025 / RQ1 0.025 双侧）：已于 2026-12-13 E3 Stage-1 触发 `STOP_FUTILITY -> PLAN_A`（`b134ff1`）正式终止，当前仅保留 Plan A 独占单侧 `α = 0.025`。
2. **RQ1 受控对功效（含种子成功率 `π` 与异质性 `τ`，`α = 0.025` 双侧，30 题 × 3 采样，模拟见 [`04-e3-design.md`](./gemini-review/04-e3-design.md) §6）**：

| 种子成功率 `π` | 异质性 `τ` (logit) | 真实差 | 5 种子（方案 A 描述） | 8 种子（方案 B） | 12 种子（超 1 月额度） |
| --- | --- | --- | ---: | ---: | ---: |
| 1.0 | 0.4 | +20 pp | 0.49 | 0.84 | 0.95 |
| 0.9 | 0.4 | +20 pp | 0.39 | **0.64** | 0.85 |
| 0.7 | 0.4 | +20 pp | 0.18 | **0.36** | 0.59 |
| 1.0 | 0.4 | +12 pp | 0.18 | **0.35** | 0.54 |
| 1.0 | 0.8 | +20 pp | 0.17 | **0.36** | 0.53 |

> 注：原规划所称“8 种子功效 0.83–0.87”仅在 `π = 1.0, τ = 0.4, +20 pp` 下成立；这正是默认 **Plan A** 并以 **E3** 作为保守升格门的直接统计依据。

### RQ2 与 Plan A/B 分叉（2026-12-11 定盘）

- **12-10 先导定盘**：E1（560 runs）与 E2a/E2c（480 runs）已全部跑完并归档于 [`docs/EXPERIMENTS.md`](./EXPERIMENTS.md) §7.3–7.4。主动约定专用工具 `a7` 相对探查器匹配的 `a5` 通过率持平（67 vs 66）且生成 token 降约 17–20%，单景 T1 在开源 Qwen4 上 `a1_none` 达 80% 已饱和，确认性 RQ2 切入 V2 三族 **R / N / S**。
- **Plan A vs B 分叉（已于 12-13 尘埃落定，详见 `b134ff1` 与 [`prereg/DEVIATIONS.md`](../prereg/DEVIATIONS.md) §1）**：E3 Stage-1（2 种子 `9001/9002`，1,170 runs）两臂近迁移平均增益均 `< +3 pp`（`evolve-tools +2.78 pp`，`evolve-prompt −16.66 pp` / P1 插补后 `−12.50 pp`），触发预承诺中期止损 **`STOP_FUTILITY -> PLAN_A`**，正式锁定 Plan A、终止 Plan B。
- **V2.1 基准门禁（P1–P8）**：`max_steps = 40`、`pass@1 (B=40)` 强模型每题 ≥ 3 次下 `google/gemini-3.8-flash ≤ 70%`（`gemini-4-carbon < 80%`）且 **G-a：Gemini 失败中 ≥ 30% 为“交卷但错”**、`Qwen4-FP8` 裸基线 `25–55%` 且 **G-b：未交卷率 ≤ 25%**、单陷阱失败占比 ≤ 40%、每族 ≥ 2 个 `valid_*` 变体过不变性过滤、全员标注 `provenance ∈ {real, real+metamorphic, synthetic}`。

### 零现金算力盘子与月度排布（实测口径，2026-12-11 更新）

实测核心拓扑：**Google 官方 `colab ssh --proxy-mode` 本地加密端口转发 + 本机统一 rootless Podman 4 GB 沙箱（8 并发）** 已在 12-10 无损跑完 504 条轨迹（**327 T1 rollouts/hr**、**144 V2-hard rollouts/hr**，Colab RTX PRO 6000 12.35 CU/hr，零断连、零丢档）。仅在需要 > 8 路大并发重负载（如 1 月长跑）时，按需用 **GCP \$300 赠金** 拉起 64 GB VM 作同样 Podman 沙箱主控，避免 `trycloudflare` 429 限流。

| 渠道 | 已有免费/代币额度 | 分配任务 | 预计消耗 | 剩余冗余 |
| --- | --- | --- | --- | --- |
| **Colab（1,000 CU/月，实测 `~12.35 CU/hr`）** | **~81h/月 × RTX PRO 6000 (96 GB)**；12 月 Stage-6 启动前余额 **`764.95 CU`**，1–2 月各 1,000 CU | **核心主力**：12 月已完成 E3 Stage-1 + 3 轮双模型 RQ2 试点，余量全额覆盖 **Stage-6 确认性 `3,600` runs（`Qwen4` + `Gemma-4-26B-A4B`，实测 `~0.10–0.13 CU/rollout` ≈ `~300–390 CU`）**；1–2 月按 **`2027-01-15` 决策门**承接 Plan A 5 种子描述性 RQ1、生态验证池（分支 A `GISAgentBench` AOI 子集 / 分支 B 自建 V2.1）与多模型主榜 | Stage-6 `~300–390 CU`（12 月余量直出）；1–2 月按月度额度收口 | 跨 12/1/2/3 月充裕 |
| **GCP 赠金** | **\$300 USD** | 按需 64 GB Podman 并发主控 VM + Vertex AI `google/gemini-3.8-flash` 评测备援 | ~\$80–160 | \$140–220 |
| **Gemini API** | **\$40/月可累积**（4 个月 **\$160+**） | N1–N6 标定与预算扫描（~¥26）+ RQ2 天花板对照（480 runs，~\$40–60）+ 生态验证池与探针（Flash & Carbon） | ~\$90–140 | \$20–70+ |
| **Azure 额度** | **¥400 RMB**（~\$55） | GPT 旗舰分层抽样（60–75 题 + 探针） | ~¥200–350 | ¥50–200 |
| **阿里云百炼** | 余 ~¥28（已用 ¥9.8 跑完 Week-1/E1） | **不续费，严禁与开源 vLLM 混跑** | ¥0 新增 | 冻结 |
| **Claude \$100 订阅** | 可选自费 | **默认不开（省 \$100）** | **\$0** | 省 \$100 现金 |

### 分项目运行次数与算力排期（Plan A 已锁定，2026-12-16 决策门同步）

| 阶段 | 项目 | 运行次数 | 承接渠道 | 实测 / 估算消耗 |
| --- | --- | ---: | --- | --- |
| 12-12–12-14（已完成） | E3-0 + E3 Stage-1（`STOP_FUTILITY -> PLAN_A`，`b134ff1`） | 1,170 | Colab G4 | 已完成（含入 12 月已耗） |
| 12-13–12-14（已完成） | RQ2 试点 v0（264）+ Stage-3 双模型 v1（624，`81.77 CU`）+ Stage-4 R+S v2（364，`43.01 CU`） | 1,252 | Colab G4 | 12 月 Stage-6 前余量 **`764.95 CU`** |
| **Stage-6（主仓 `f50a6a8` 执行中，盲审）** | **RQ2 确认性全量（[4 核心 × 100 + 5 锚点 × 40 同块交错] × 3 族 × 2 模型 `Qwen4` + `Gemma-4-26B-A4B`；`R_oos` 已剔除）** | **3,600** | Colab G4 (`~12.35 CU/hr`) | **`~300–390 CU`**（按实测 `~0.10–0.13 CU/rollout`；12 月余量全覆盖） |
| Stage-6 同期 | RQ2 Gemini 3.8 Flash 天花板对照（4 臂 × 40 冻结锚点 × 3 族） | 480 | Gemini API | ~\$40–60 |
| 12 月底–**01-15（硬决策门）** | Stage-6 解盲分析 + P9 双账本收口 + 紧凑静默陷阱/蜕变探针校准 + **`GISAgentBench` 发布与沙箱/许可审计（分支 A 接入 vs 分支 B 回退自建 V2.1）** + FlashRSI/GEPA 冒烟 | ~1,500–2,000 | Colab G4 + Gemini API | ~150–250 CU + ¥26 |
| 01-15–02 月 | RQ1 描述性受控对（Plan A：5 种子 ≈ 5,800 次，采用分支 A `GISAgentBench` AOI 子集或分支 B 自建 V2.1）+ FlashRSI 外部生态臂（各 5 种子）+ 可控泄露 | ~23,000 | Colab G4（1–2 月额度） | 跨 1–3 月零现金覆盖 |
| 2 月 | 多模型主榜（开源多模型 + Gemini 全量 + GPT 抽样 70 题） | ~3,500 | Colab G4 + Gemini/Azure | 2 月余量 + API 额度 |

### 时间线（2026-12-16 实况更新）

1. **12-11–12-15（已完成）**：打 `rq2-spec-v0` 与 `e3-plan-v1` → 跑完 E3-0（`4/14=28.57%`）与 E3 Stage-1（`STOP_FUTILITY -> PLAN_A`，`b134ff1`）→ 跑完双模型 RQ2 试点与 §4.4 验收（`muse30b 27.8 rph` FAIL → `gemma4 80.4 rph` PASS）→ 通过 `opus-gate` `APPROVE_PREREG_V1` → 打 **`prereg-v1` tag**（`2d0ad419...` → `cdeeeef2...`）并在无网容器内封库生成 `7000–7299`（`df450f9`）→ 签署数据前修订 **`prereg-v1.1`**（`f50a6a8`，`http_timeout_s: 180 s -> 360 s`）。
2. **Stage-6（主仓 `f50a6a8` 执行中，盲审）**：配合 `colab/watchdog_vllm.sh` 在 Colab G4 完成 `Qwen4` + `Gemma-4-26B-A4B` 3,600 次确认性运行及 Gemini 480 次天花板对照，按冻结 `analyze_rq2_confirmatory.py` 产出主检验与全部敏感性报告；同期在隔离分支 `prep/post-stage6-gisagentbench` 零 CU 完成 P2、P5、P10 工程闭环与规划更新。
3. **Pre-RQ1 收口与 `2027-01-15` `GISAgentBench` 硬决策门**：Stage-6 结束后立即合并 `prep/post-stage6-gisagentbench` 并落盘 P9 双账本（`BURNED_REGISTRY_POSTPREG.json`）；暂停冗余 150 题通用 V2.1 生态扩库，于 **`2027-01-15`** 依据 `GISAgentBench` 公开情况与沙箱/许可审计二选一——通过则采纳其 AOI 分层子集作 5 种子描述性 RQ1 独立外部生态验证（分支 A，记录 128-API vs bare-bash 适配与步数预算采样），否则立即启动自建 V2.1 生态扩库回退（分支 B），随后推进 5 种子描述性 RQ1、FlashRSI 生态基线与多模型主榜。
4. **02-25–05 月初（对齐 2027-05 初 NeurIPS E&D 与 2027-06 毕设）**：完成人工一致率（Cohen's κ）、Croissant/OCI/HF 归档、双盲匿名化与写作投稿 NeurIPS 2027 E&D。

## 投稿策略

已定：主攻 NeurIPS 2027 Evaluations & Datasets track，SIGSPATIAL 2027 保底；方法论文只在出现稳健方法结论后再投，目标 ICLR 2028。E&D track（2026 年由 Datasets & Benchmarks 改名）明确接收“基准审计、复现、评测工具、负面结果”，不要求提出新模型或超过已有工作；2026 年录用 970/3757（25.8%），审稿标准与主会同等严格（[CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)、[回顾](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)）。

### 会议与截稿

时间为 AoE（UTC-12），北京时间约晚 20 小时；未公布的日期按上一届推算。

| 会议 | 截稿 | 状态 | 定位 |
| --- | --- | --- | --- |
| NeurIPS 2027 E&D | 约 2027 年 5 月初（2026 届为 5 月 4 日 / 6 日） | 按往届推算 | 主目标 |
| SIGSPATIAL 2027 | 约 2027 年 5 月底–6 月初（2026 届为 5 月 29 日 / 6 月 5 日） | 按往届推算 | 保底 |
| ICLR 2028 | 约 2027 年 9–10 月 | 按往届推算 | 方法论文目标 |
| COLM 2027 | 约 2027 年 3 月底 | 按往届推算 | 可选，较勉强 |
| KDD 2027 第二轮 | 约 2027 年 2 月 | 第三方估计 | 很紧 |
| ICML 2027 | 2027-01-14 / 01-22 | 已公布 | 来不及 |
| ACL 2027（ARR） | 2027-01-04 | 已公布 | 来不及 |

NeurIPS E&D 与 SIGSPATIAL 审稿期重叠，同一篇不能一稿两投。若 NeurIPS 被拒，改投 ICLR 2028 或下一届 SIGSPATIAL。

### 论文叙事

早期主流 GIS 智能体基准大多依赖 VLM 评图或选择题（ScienceAgentBench GIS、GABench、GeoNatureAgent、Earth-Bench），而最新实战基准 **`GISAgentBench`**（`arXiv:2608.01645`）虽已对 349 道从业者任务建立确定性容差文件评分，但仅靠二元 pass/fail 文件打分仍无法归因失效机制、区分“读元数据 vs 背先验”，也无法因果拆解 harness 载体形态的作用（审计）→ 因此我们在确定性文件评分之上构建正交的诊断评测体系：**（a）五态静默陷阱诊断标签 + `valid_*` 合法替代不变性过滤、（b）物理真值严格不变的读取-vs-记忆蜕变探针、（c）信息对齐（`K_f`）的确认性 RQ2 载体因果拆解 + RSI 迁移/三维过拟合诊断**（并在 `2027-01-15` 决策门下结合 `GISAgentBench` AOI 分层子集或回退自建 V2.1 完成外部生态验证）。主会审稿人会拿方法和 RRSI、FlashRSI 正面比，我们没有代差；E&D 审稿人看的是“是否改变或加强了对 AI 系统的评测”，上述审计、正交诊断层与因果分解协议正好回答这一点。

### 模拟审稿：最可能的拒稿理由与对应措施

| 审稿人会写的话 | 现状严重度 | 本规划的应对 |
| --- | --- | --- |
| “5 个任务、留出只有 6 次运行，不具统计意义；RQ1/RQ2 功效不足” | 致命 | 确认性 **RQ2** 锁定 V2 三族（R/N/S）× 双开源模型（核心 4 臂 × 100 + 锚点 5 臂 × 40 同块交错 = `3,600` runs，`prereg-v1.1` 已封库，功效 ≥ 0.83）；生态与诊断层按 **`2027-01-15` 硬决策门**组合紧凑高密度静默陷阱集 + 16–20 题蜕变探针与 `GISAgentBench` AOI 分层子集（或回退自建 150 题 V2.1）；RQ1 按已锁定的 Plan A 报 5 种子全口径效应量/CI/前沿与产物四类编码 |
| “`GISAgentBench` 已经实现确定性容差文件评分，你们的新意何在？” | 致命（若叙事失当） | 正文明确引用并肯定 `GISAgentBench`（`arXiv:2608.01645`，349 题、6 AOI、128-API、确定性容差文件评分），彻底删去“全部既有 GIS 基准皆缺确定性评分”的说法；将自身贡献锚定在三条正交支柱：（a）五态静默陷阱诊断标签 + `valid_*` 合法替代不变性、（b）物理不变的读取-vs-记忆蜕变探针、（c）信息对齐（`K_f`）确认性 RQ2 + RSI 迁移/过拟合诊断；若其按期发布更直接将其 AOI 子集作为独立外部生态验证 |
| “跨算法对比把产物形式和搜索算法混杂了” | 致命 | RQ1 主终点锁定同算法受控对（`evolve-prompt` vs `evolve-tools`）+ RQ2 配对机制操纵；FlashRSI 跨算法明确定位为次要生态比较 |
| “没有和已有自我改进方法对比，或预算不够多轮算法收敛” | 致命 | FlashRSI 跑 GEPA、ACE、Meta-Harness 等外加 SRN；smoke 校准 minibatch 筛选与预算，主实验统一不加不对等禁词门 |
| “陷阱标签强行归类；哨兵 2 号只有两档偏移，分不清真读元数据还是背约定” | 严重 | `score.py` 五态阈值 + 分离度检查；新增 16–20 题物理真值不变的读取-vs-记忆蜕变探针（`trap_prior_memorization`）；三维操作化过拟合 + 人工一致率 |
| “题面剧透或人为篡改参数/禁用 `scipy` 导致伪难度” | 严重 | 主池题面去剧透且严守真实原生约定（蜕变探针单独分层报告）；OCI 镜像装全 `scipy`/`xarray`；第 2 周即测前沿饱和度 |
| “方法新意被 RRSI、FlashRSI、GeoForge 覆盖” | 主会致命，E&D 不致命 | 不主张方法新颖，贡献落在基准与分解协议 |
| “存在泄露与人为引导” | 严重 | 干净版 `evolve.py` 去四处混杂为主；原配置、`G-lint` 与可控泄露作对照臂 |
| “单模型、单城市、单次进化” | 严重 | 10+ 模型测评（8 开源 + Gemini 全量 + GPT 抽样）、留出城市 + 真远迁移、RQ2 强模型必做对照、第二开源基座复现 |
| “成本口径不完整或云 API 版本漂移” | 中等 | 计入 Target 与 Worker 全部 token（RSI Tax）；开源主基座自托管并锁定权重与量化版本，零 API 漂移 |
| “基准审计太薄” | 中等 | 第 3–5 周即并行启动定量审计（重算、一致性实验、联系作者） |
| “不可复现或数据许可不合规” | E&D 致命，可修 | 第 1 周先审数据许可；HF 托管 + Croissant（含 RAI）、OCI 镜像（docker/podman 通用）、公开构建脚本与预注册 tag |
| “措辞过强” | 轻微 | 删去“zero leakage”“confirming”及过度因果宣称，见创新点一节 |

## 风险、已定决策与 Pre-RQ1 / Pre-V2.1 工程清单

2026-12-16 已定与待定：
- **已定（不可更改，受 `prereg-v1` / `prereg-v1.1` 锁定）**：**Plan A** 正式锁定（E3 `STOP_FUTILITY -> PLAN_A`，RQ2 独占单侧 `α = 0.025`，RQ1 5 种子严格描述性）；确认性 **RQ2** 为 V2 三族 **R / N / S**（`3,600` 次同块交错运行，确认性剔除 `R_oos`），主终点 **H1** `a7` vs `a5` 非劣效（`δ = 7.5 pp`，M2 报告限制由 H3 拒绝保障，CPMP 仅作描述性）+ **H2** 生成 token（H1→H2 守门）；第二开源模型经 §4.4 验收锁定为 **`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`**（`muse30b` `27.8 rph` 淘汰）；执行栈锁定 **`vllm==0.35.0rc1.dev910+g807e9d0be`** + 本地 `colab/tool_chat_template_gemma4.jinja` + `colab ssh --proxy-mode` + `colab/watchdog_vllm.sh` + rootless Podman 4 GB（12 并发）；`7000–7299` 已于 `prereg-v1` 之后封库（`df450f9`）。
- **Stage-6 数据前决策槽已关闭（`prereg-v1.1`，主仓 `f50a6a8`）**：已于首条确认性 rollout 前采纳 Option B（`prereg-v1.1`），仅将 `http_timeout_s` 从 `180.0 s` 调整为 **`360.0 s`**（`cmd_timeout_s = 180`、900 s 墙钟熔断、SAP、工具、胶囊与 `7000–7299` 封库零变动），同时保留按子类分臂统计与主文报告 `itt_transport_missing_as_fail`（见 [`prereg/DEVIATIONS.md`](../prereg/DEVIATIONS.md) §3.2）。
- **活跃决策门（`2027-01-15` 硬门控：`GISAgentBench` vs 自建 V2.1 150 题扩库）**：即日起**暂停冗余的 150 题通用 V2.1 生态扩库**，等待 `GISAgentBench`（`arXiv:2608.01645`）于 2026 年 12 月底 / 2027 年 1 月初的公开 HF/GitHub 发布。若于 **`2027-01-15` 前**干净发布并通过 rootless Podman 沙箱与许可审计 → 执行**分支 A**（采纳 AOI 分层子集作 5 种子描述性 RQ1 外部生态验证，显式记录 128-API vs bare-bash 适配与步数预算采样，配本仓库紧凑高密度静默陷阱 + 蜕变探针 + 300 题 RQ2 套件）；若逾期或不兼容 → 立即执行**分支 B**（回退自建 V2.1 生态扩充，守住 2027 年 6 月毕设与 5 月初 NeurIPS E&D 截稿节点）。
- **双盲审稿合规说明（Double-Blind Compliance Note）**：就 `GISAgentBench` 公开时间与 Prof. Zhe Jiang 的外部通信严格限定在**公开本科毕业设计 / 既有公开基准复现**范畴内，未披露任何 NeurIPS 2027 投稿计划、论文定位、未公开实验设计或内部结果，完全符合 NeurIPS 双盲评审匿名规范。

### Pre-RQ1 / Pre-V2.1 工程清单（Stage-6 后、V2.1 / RQ1 启动前逐项闭环）

- [x] **P2（`evolve.py` / `run_e3_stage.py` 传输容错护栏 — 已在隔离分支 `prep/post-stage6-gisagentbench` 实现，待 Stage-6 后合并）**：补齐轮前 `/v1/models` 探活与 `transport_error` / `api_error`（`llm_turns == 0`）自动检测、受限重试与断连中止护栏，禁止将基础设施断连缓存为 `pass = False`（避免复现 `e3_s9001_prompt` 18 次断连污染）。
- [x] **P5（RQ1 归因设计与选择门加固 — 已在隔离分支 `prep/post-stage6-gisagentbench` 实现，待 Stage-6 后合并）**：为 RQ1 增加可选**同城留出对照集**以严格分离“跨城分布漂移”与“小样本选择噪声”；在 `evolve.py` 中增加可配置的 `--se-mult` 与 `--disable-efficiency-tiebreak` 门控开关；对齐 `benchmarks/e3_pool/splits_primary.json` 中的旧文件名（`p05_berlin_t1t3` / `p08_t4_vienna_walk` / `p09_t4_vienna_walk2`）与实际磁盘目录名。
- [ ] **P9（双账本零重叠校验 — 待 Stage-6 完成后立即落盘）**：保持 `prereg-v1` 冻结的 `benchmarks/BURNED_REGISTRY.json`（380 条）只读不动；Stage-6 完成后新增增量账本 `benchmarks/BURNED_REGISTRY_POSTPREG.json` 登记 `7000–7299`（300 条），并让后续生态/RQ1 生成器强制执行双账本零重叠断言。
- [x] **P10（`benchmarks/gen_v2_hard8.py` 两处历史缺陷修复 — 已在隔离分支 `prep/post-stage6-gisagentbench` 实现，待 Stage-6 后合并）**：修复 `v2_06_heterogeneous_mosaic`（L909–1055）缓存柏林 S2 瓦片 `T32UQD` 实际为 `EPSG:32632` 却按 `EPSG:32633` 写入题面的 CRS 错配；消除 `v2_07_gtfs_full_freq_exc`（L1133–1177）`22:00:00`–`25:00:00` 与 `headway_secs = 600` 的精确整除端点歧义。

### 论文报告与局限性硬性承诺（P4 / P7 / P8）

1. **工具演进透明度（P7）**：明确说明 Stage-2/4 仅调整工具指针、CLI 易用性（`radiometry.py --help`、`gtfs_service.py` 逗号多日去重）与 `a6` 2 工具对称，4 段知识胶囊 `K_f` 保持 `rq2-spec-v0` 0 字节变动；同时诚实披露统一 tool-check 提示头与 `radiometry.py` 指针语义片段对描述性 `a7 − a4` / Pigeot 的潜在影响。
2. **异质性与敏感性完整呈现（P4 / P8）**：主文/附录完整列出 6 单元 `(family × model)` 分解、预注册 `leave_one_cell_out_H1`（含去 `S×gemma4` 与去 `R×gemma4`）、`wall_timeout_as_missing`、`itt_transport_missing_as_fail` 及按子类型（`connect_error` / `read_timeout` / `http_5xx`）分臂统计的 `transport_error` 表。
3. **试点偏离诚实披露**：完整披露 2 次试点重试偏离、N 族试点早于 Stage-4 统一提示头、`gemma4` 试点模板 SHA 未记录，以及不切换 N4 / 不换 31B 的防过拟合理由（均已锁定于 `docs/PREREG_V1.md` §6.4 与 `prereg/DEVIATIONS.md`）。

### 源文档间及待核实的分歧

| 分歧 / 待定项 | 各方立场 / 现状 | 本文采用 | 仍需决定 |
| --- | --- | --- | --- |
| RRSI 的地位 | 基线调研：必做（critic 与防泄露门相近）；实验设计：可选 | 可选。统一问题不再主张防泄露门是创新 | 相关工作仍需与 RRSI 正面区分 |
| 外部生态臂种子数 | Plan A 已锁定：RQ1 全部臂均为 5 种子描述性诊断 | Plan A：受控对与外部生态臂均 5 种子 | 已锁定（Plan B 已于 E3 Stage-1 终止） |
| 单种子进化预算 | 450 次 vs 600–750 次（防多轮算法未收敛） | 暂按 450 次 + minibatch 筛选估算 | 第 3–5 周 FlashRSI smoke 实测收敛速度后定稿 |
| “58 道人工题精校子集” | 原源文档提及，当前仓库未落地且许可未核实 | 暂不写入硬性交付承诺 | 第 1 周核实来源、城市分布与许可后再决定纳入或剔除 |
| 任务族覆盖 | 投稿评估建议 ≥ 5 个任务族（含 GTFS）；实验设计为 4 + 1 | 4 类地理陷阱 + 1 类非地理对照 + 远迁移集（含 GTFS 跨午夜与例外） | GTFS 是否从远迁移升格为常规第 5 族待定 |

已经裁定、不再采用的旧说法：创新点文档的“进化可执行工具”方法贡献、基线调研的“静态零泄露门禁”“小模型低成本”独有优势、在自有内核重写基线、以百炼按量付费为主力、单向固定顺序检验、RQ1 双主终点（5 种子低功效）、RQ2 非配对 60 次与仅放宽 harness 截断的第 5 臂、以及将多时相基线不同与 EPSG:4326 算面积划入远迁移，均已按本版修正。

### 执行环境：Podman + Colab / GCP 算力拓扑

Podman 可以替代 Docker。镜像同为 OCI 标准，审稿人用哪个都能跑；Podman 无守护进程、默认 rootless，和我们的安全叙事一致。发布方式：只发布一个装全标准科学/GIS 栈（含 `scipy`、`xarray`、`netCDF4`）的 OCI 镜像，README 同时给出 `docker` 和 `podman` 的运行命令。

| 方面 | Docker | Podman | 对本项目的影响 |
| --- | --- | --- | --- |
| 架构 | 常驻守护进程，通常以 root 运行 | 无守护进程，默认 rootless | 逃逸后果更小；不需要 docker 组权限 |
| 镜像 | OCI | OCI，可直接拉取 Docker Hub / GHCR | 一个镜像两边通用 |
| 命令 | `docker` | 大部分参数与 docker 相同；安装 `podman-docker` 后提供同名命令 | 运行脚本基本不用改 |
| 内存限制 | 直接生效 | rootless 下需 cgroup v2，并把 memory 控制器委派给用户（systemd user slice），否则 `--memory=4g` 无效 | 已在本机 rootless Podman 跑通 128 MB cgroup v2 OOM（`rc=137`）回归测试；重负载切 GCP 64 GB VM 时复跑同一测试 |
| 单步 PID 逃逸 | 每题一容器时 `exec` 共享容器 PID 命名空间 | 同左；若每步新建容器则数十万次冷启动开销过高 | **已解决并入回归测试**：采用“每题一容器 + 单步进程组隔离并在步尾回收孤儿进程”，`tests/test_podman_sandbox.py` 4/4（含 `setsid`/`nohup` 0 幸存）全绿 |
| 网络 | 网桥，性能好 | rootless 用 pasta / slirp4netns，吞吐略低 | 容器内完全断网（`--network=none`，LLM 调用全在宿主机发出），无影响 |
| 算力拓扑 | — | 本机 31 GiB 实测 8 并发 Podman 4 GB + 原生 `colab ssh --proxy-mode` 达 **327 T1 / 144 V2 rollouts/hr** 且零丢档；大批量重负载（如 1 月长跑）可按需切 **GCP 64 GB VM（16 路并发）** | 无损断点续跑、避免 `trycloudflare` 429 限流与 Colab 断连丢档 |

**FlashRSI 兼容性（已查源码）**：FlashRSI 不用 Docker SDK，而是通过子进程调用 `docker` 命令行（`flashrsi/integrations/_docker.py`），并且只在自带的部分基准（SWE-bench、AppWorld、Harbor 类等）上检查 Docker。`geo-bench` 用自己的执行器，可以直接调 `podman`，不经过这些检查。若以后要用 FlashRSI 自带的 Docker 路径，注意它的启动检查运行 `docker info --format {{.OSType}}`，`podman-docker` 的同名命令对这个模板字段可能不兼容，需实测；Harbor 路径依赖 compose，需启用 `podman.socket` 兼容接口。

### 风险

| 风险 | 后果 | 应对 |
| --- | --- | --- |
| 陷阱标签的构念效度与“背约定”混淆 | 审稿人质疑过拟合与读取能力测量本身 | 升级 `score.py` 五态阈值与分离度检查；新增 16–20 题物理真值不变的读取-vs-记忆蜕变探针；第二人独立标注报 Cohen's κ（第 10–11 周） |
| 前沿模型在新题上超过约 85% 或生态效度遭质疑 | 基准被判“已饱和”或“人造反事实”；旧记录中 Haiku 5.5 路网 8/8、Gemini-4-Hydrogen 偏移 7/7 | 主生态池彻底去剧透、严守真实原生约定并靠多步骤耦合提难（反事实蜕变只放专项探针分层报告）；**第 2 周**先测 15 题雏形饱和度，不达标立即调整或把效率/成本纳入正式指标 |
| Colab 会话中断 / 连通性 / 平台条款限制 | 进化长跑中断或 GPU 利用率不足 | `run_suite.py`/`evolve.py` 全量幂等断点续跑且状态落盘本机（或 GCP VM）；原生 `colab ssh --proxy-mode` + 本地 Podman 4 GB 已实测 504 条零丢档；GCP \$300 赠金作 64 GB VM / Vertex AI 备援 |
| 跨城市数据源许可与清洗延期 | 某城市数据禁再分发导致全套重跑；4 城市清洗拖垮关键路径 | 4 城市数据许可（ODbL/市政 OGD/GTFS）及 Earth Search STAC 无账号可用性已确认；N1–N6 生成器与 12-12 起的标定并行推进，优先闭环 E3 与 RQ2 R/N/S 三族 |
| `GISAgentBench` 延期发布或与 rootless Podman / 128-API 沙箱不兼容 | 无限等待外部基准将挤压 2027-05 初 NeurIPS E&D 与 2027-06 毕设工期 | 设立 **`2027-01-15` 硬决策门**：逾期或未通过沙箱/许可审计则立即切入分支 B（回退自建 V2.1 生态扩充），绝不顺延；若通过则显式文档化 128-API vs bare-bash 适配与步数预算采样 |
| 容器单步 PID 逃逸与内存限制失效 | `setsid` 跨步续命或宿主机 OOM 复发 | 本机 rootless Podman 4 GB 已通过 `tests/test_podman_sandbox.py` 4/4（含 128 MB cgroup v2 OOM 与 `setsid` 0 幸存）；切至 GCP VM 时先复跑同一测试套件 |
| FlashRSI 预算单位不统一或 450 次不够收敛 | “预算匹配”与“对手未充分训练”被质疑 | smoke 时实测 minibatch 筛选与收敛曲线，必要时借 Colab 冗余免费上调单种子预算并将换算规则写入 Stage-6 后的 RQ1 描述性实验方案文档（`prereg-v1` 已冻结专用于 RQ2） |
| “同搜索器产物形式受控对照 + 信息对齐配对机制检验”未逐篇核实 | RQ2 或受控对的新颖性可能落空 | 预注册前做一轮文献检索，重点查 2026 年下半年 |
| RQ1 进化增益偏小或受限于种子成功率 `π` | 若强行高押注 RQ1 主终点可能功效不足 | **已锁定 Plan A**（基准 V2.1 + 确认性 RQ2 三族 × 双模型 `3,600` runs 为唯一确认性主贡献，RQ1 严格报 5 种子效应量/CI/前沿与产物编码，不作显著性宣称） |
| 可复现与合规 | E&D 可能 desk reject | 数据放 HF + Croissant（含 RAI）；理清全部许可；把 `GWB_ROOT` 里的私有中间数据整理进公开构建流程 |
| NeurIPS 2027 截稿日未公布 | 若提前，第 14–21 周的写作缓冲被压缩 | 审计已提前并行；截稿日公布后立即重排倒推计划 |
| 只有一个 RSI / RQ2 主基座 | “换个模型还成立吗” | 确认性 RQ2 原生覆盖双开源模型（**Qwen4-35B-A3B-FP8** + 经 §4.4 验收锁定的 **Gemma-4-26B-A4B-it-FP8-dynamic**，各按模型内配对与厂商采样参数；原候选 Muse Glimmer 30B 因 `27.8 rph` 淘汰）+ **Gemini 3.8 Flash** 强模型上限对照 |

文档细节待核对：README 写防泄露词表 27 项（`meta_reflect.py`），`evo_v1` 部分写 36 项（`evolve.py`），是两个不同的 linter，论文里如提及原配置或 `G-lint` 消融需分开说明。
