# 名称对照表

代码、结果文件和预注册文件里用的是代号，例如 `a7_active`、`P2b`、`H5`。这些代号被冻结文件和校验脚本引用，不能改。其余文档一律用下面的名称，需要查数据时再用这张表换成代号。

新写文档时请遵守两条：正文不用代号；需要新名称时先加到这张表里。

## 研究

| 名称 | English | 代号 | 预注册文件与标签 | 结果目录 |
| --- | --- | --- | --- | --- |
| 自我进化先导 | self-evolution pilot | E3 | [E3_PLAN_V1.md](E3_PLAN_V1.md)，`e3-plan-v1` | [e3_stage1_plan_a](../results/e3_stage1_plan_a/) |
| 主实验 | main study | Study 1，Stage 6，confirmatory RQ2；之前的先导是 Stage 1–5 | [PREREG_V1.md](PREREG_V1.md)，`prereg-v1`、`prereg-v1.1` | [rq2_confirmatory](../results/rq2_confirmatory/) |
| 前沿模型对照 | frontier check | Stage 7，bare36 | 无（描述性） | [rq2_gemini_ceiling](../results/rq2_gemini_ceiling/) |
| 使用提示实验 | tool-use reminder study | Study 2，P2a，Stage 8a | [PREREG_V2A.md](PREREG_V2A.md)，`prereg-v2a`、`prereg-v2a.1` | [rq2_p2a](../results/rq2_p2a/) |
| 新任务族实验 | new-family study | Study 3，P2b，Stage 8b | [PREREG_V2B.md](PREREG_V2B.md)，`p2b-pred-v1`、`prereg-v2b` | [p2b_pilot](../results/p2b_pilot/)、[rq2_p2b_confirmatory](../results/rq2_p2b_confirmatory/) |
| 作者来源实验 | authorship study | Study 4，P3，Stage 8c；重做的路网题叫 N-v2 | [P3_PLAN_V1.md](P3_PLAN_V1.md)、[P3_PLAN_V1_2_N_AMENDMENT.md](P3_PLAN_V1_2_N_AMENDMENT.md)，`p3-plan-v1`、`v1.1`、`v1.2` | [rq2_p3](../results/rq2_p3/)、[rq2_p3_n_v2](../results/rq2_p3_n_v2/) |
| 工具深浅对照 | tool-depth study | `v3_depth` | [PREREG_V3_DEPTH.md](PREREG_V3_DEPTH.md)，`prereg-v3-depth` | [rq2_v3_depth](../results/rq2_v3_depth/) |
| 大模型扩展 | third-model extension | `v3_scale` | [PREREG_V3_SCALE.md](PREREG_V3_SCALE.md)，`prereg-v3-scale`。可以写成“参数量大得多的模型”，不能把结果归因于规模 | [rq2_v3_scale](../results/rq2_v3_scale/) |

所有偏离预注册的地方都记在 [prereg/DEVIATIONS.md](../prereg/DEVIATIONS.md)（大模型扩展另记在 [prereg/v3_scale/DEVIATIONS.md](../prereg/v3_scale/DEVIATIONS.md)）。

## 任务族

| 名称 | English | 代号 | 模型要做的事 | 可执行工具 |
| --- | --- | --- | --- | --- |
| 遥感定标 | satellite radiometry | R | 把 Sentinel-2 / Landsat 原始像元值换算成反射率，去云、去重后算分区 NDVI | `radiometry.py` |
| 路网 | road routing | N | 在 OpenStreetMap 路网上算车行最短路，遵守单行、通行权限和转向限制 | `osm_graph.py` |
| 公交时刻 | transit timetables | S | 由多个 GTFS 数据源算某个时间窗的发车数，处理跨日班次和夏令时 | `gtfs_service.py` |
| 人口重采样 | population resampling | P | 把人口栅格换到新网格，保持总人口不变，再按分区统计 | `conservative_resample.py` |
| 洪水淹没 | flood extent | F | 统一水尺和高程的基准面，算淹没面积和受影响建筑数 | `gauge_datum.py` |
| 水文汇流 | flow accumulation | H | 在高程模型上填洼、算流向和汇流 | `hydro_flow.py` |
| 降水去累积 | precipitation de-accumulation | N4 | 先导后未入选 | `deaccumulate.py` |
| 矢量清理 | vector cleaning | V | 先导后未入选 | `vector_clean.py` |
| 工具不适用的遥感题 | out-of-scope radiometry | R_oos | 机载传感器数据，`radiometry.py` 不适用，用来检查模型会不会乱调工具 | 无 |

难度分层在数据里写作 `h1`、`h2`、`h3`，含义因任务族而异：

- 路网：`h1` 没有转向限制，`h2` 有转向限制。
- 遥感定标：`h3` 是需要合并多景影像的题。
- 公交时刻：`h3` 是遇到夏令时切换的题。

## 给模型的条件

“规则”指同一份领域规则，例如“Sentinel-2 像元值要按该景元数据里的偏移量和系数换算成反射率，元数据没写偏移就当 0”。下面各条件只在给规则的方式上不同。

| 名称 | English | 代号 | 模型拿到什么 |
| --- | --- | --- | --- |
| 无说明 | no guidance | `a1_bare` | 只有题目和数据 |
| 仅查看工具（基线） | inspector only | `a4_passive`、`a4_inspect` | 只读查看工具 `inspect_geo.py`，没有规则 |
| 文字规则 | text rules | `a5_passive_ksys`、`a5_H` | 查看工具，规则写在系统提示里 |
| 文字规则，无查看工具 | text rules, no inspector | `a2_ksys_only` | 规则写在系统提示里 |
| 打印规则的工具 | printed text | `a6_passive_kstdout` | 查看工具，另有一个运行后把规则原文打印出来的工具 |
| 可执行工具 | executable tool | `a7_active`、`a7_H` | 查看工具，另有一个按规则处理数据的命令行工具；工具不给最终答案 |
| 源码不可读的工具 | opaque tool | `a7_opaque` | 同上，但打包成读不出源码的形式 |
| 无关工具 | decoy tool | `a4_decoy` | 查看工具，另有一个与题目无关的工具 |
| 文字加工具 | text + tool | `a8_active_ksys` | 文字规则和可执行工具都给 |
| 工具加使用提示 | tool + reminder | `a7_tf` | 可执行工具，提示里多一句通用的话，要求能用工具的步骤就用工具，并基于工具输出继续做 |
| 工具加无关提示 | tool + neutral sentence | `a7_placebo` | 可执行工具，提示里多一句无关的话 |

作者来源实验另有四种条件，与文字规则、可执行工具的参考版本比较：

| 名称 | English | 代号 | 谁写的 |
| --- | --- | --- | --- |
| 参考文字、参考工具 | reference text / tool | `a5_H`、`a7_H` | 研究者定方向，大语言模型起草，研究者审定 |
| 前沿模型写的文字、工具 | frontier text / tool | `text_F`、`tool_F` | `gemini-4-neon`，没看过参考规则 |
| 自编工具 | self-compiled tool | `tool_SelfCompile` | 被测的 30B 模型自己把参考文字写成工具 |
| 自改文字 | self-refined text | `text_SelfRefine` | 被测的 30B 模型自己修改参考文字 |

工具深浅对照只用路网和公交时刻两族，系统提示里都写明关键规则，比较的是工具有没有替模型执行这条规则：

| 名称 | English | 代号 | 模型拿到什么 |
| --- | --- | --- | --- |
| 深工具 | deep tool | `deep` | 路网复用冻结参考工具，公交时刻在此基础上将 `service_date` 列改写为 `YYYY-MM-DD`（`tools_rq2/deep/gtfs_service.py`）；均已执行关键规则（路网是转向限制，公交时刻是换算成 UTC） |
| 浅工具 | shallow tool | `shallow` | 删掉关键规则那一步的同一个工具，放在同一路径下；其余输出不变 |
| 浅工具加清楚规则 | shallow tool + clear rule | `shallow_clear` | 浅工具，提示里多一句换算步骤；只用于公交时刻的起作用题，只作描述 |

同一个实验里每道题有两个版本，合称一个题对：

| 名称 | English | 代号 | 含义 |
| --- | --- | --- | --- |
| 起作用题 | active instance | `active` | 会让预设错误算法算错的题 |
| 孪生题 | twin instance | `twin` | 预设错误算法不改变答案的题（路网更换目标点、公交调整日期与班次，难度可能仍有差别） |

## 预注册假设

| 代号 | 检验的问题 | 所属研究 | 结果 |
| --- | --- | --- | --- |
| H1 | 工具的通过率不比文字低超过 7.5 个百分点 | 主实验 | 通过 |
| H2 | 工具的输出 token 比文字少 | 主实验 | 通过 |
| H3 | 文字规则比没有规则好 | 主实验 | 通过 |
| H4 | 执行工具比工具打印规则好 | 主实验 | 通过 |
| H5 | 使用提示能提高遥感定标题的通过率 | 使用提示实验 | 通过 |
| H5b | 加了提示的工具不比文字低超过 7.5 个百分点 | 使用提示实验 | 未通过 |
| H6 | 能否事前预测工具在哪些族上赢。先试过让其他模型盲写脚本，两轮校准都失败，后来改用先导题上的工具调用率 | 新任务族实验 | 入选的族太少，改为描述性报告 |
| H7 | 使用提示在低调用率的新族上也有效 | 新任务族实验 | 未通过 |

工具深浅对照重新从 H1 编号，与主实验的 H1 到 H3 不是同一组假设，引用时要写明是哪个实验：

| 代号 | 检验的问题 | 结果 |
| --- | --- | --- |
| H1 | 起作用题上，深工具的通过率高于浅工具 | 通过 |
| H2 | 深工具的优势在起作用题上大于在孪生题上 | 通过 |
| H3 | H2 在路网、公交时刻两族分别成立 | 两族均通过；路网没有得到保守复核确认 |

大模型扩展使用 S1 到 S3 编号（加权图 Holm 检验）：

| 代号 | 检验的问题 | 结果 |
| --- | --- | --- |
| S1 | 工具的通过率不比文字低超过 7.5 个百分点 | 通过（保守复核确认） |
| S2 | 工具的输出 token 比文字少 | 通过 |
| S3 | 文字规则比仅查看工具（基线）好 | 通过（保守复核确认） |

## 指标与判分

| 名称 | 含义 |
| --- | --- |
| 通过率 | 答案与离线真值在容差内一致的运行所占比例。超出步数或时间预算、上下文溢出的运行一律算失败，即使已经写出正确答案。时间预算在每一步开始时检查，细节见 [EXPERIMENTS.md](EXPERIMENTS.md) 开头。代码里叫 `strict_itt_in_budget`。 |
| 原归档计分 | 只看答案对不对，不管有没有超预算。代码里叫 `answer_ok`、`archived_answer_only`。主要结果上与通过率最多差 1 个百分点，结论相同。 |
| 百分点 | 两个通过率之差。英文文档写作 pp。 |
| 输出 token 比 | 两种条件输出 token 的几何平均比，小于 1 表示前者更省。代码里叫 GMR。 |
| 调用率 | 至少运行过一次可执行工具的运行所占比例。预注册报告里的统计程序会漏记用反斜杠续行的多行命令，新任务族实验里 `gemma4` 的数字因此偏低；修正后的统计见 [audit_invocation_v2_summary.json](../results/audit_invocation_v2_summary.json)。 |
| 回本题数 | 工具要复用多少道题，省下的 token 才抵得过事先写工具的开销。 |
| 95% 预测区间 | 换一个全新任务族时，效果可能落入的范围。 |
| 判分状态 | `pass` 通过；`trap_*` 错得和某个已知误区一致；`near_miss` 接近正确；`ambiguous` 同时像两种误区；`unmatched` 其他错误。 |
| 已用题登记 | 用过的题不再进入新实验。登记文件是 `benchmarks/BURNED_REGISTRY*.json`，共 10 份 1,339 题。 |
| CU | Colab 计算单元，算力消耗的单位。 |

## 模型

| 名称 | 具体版本 |
| --- | --- |
| `qwen4` | `Qwen/Qwen4-35B-A3B-FP8` |
| `gemma4` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` |
| `gemini-4-neon` | 前沿模型对照，也是作者来源实验里的前沿作者 |
| `DeepSeek 1017` | `deepseek-ai/deepseek-v4.1-flash-1017-maas`（Google Cloud 托管预览接口），用于大模型扩展。主体 552B 参数，解码时激活 16B |
| `Gemini Helium` | 大模型扩展选型试跑的候选模型，因基线通过 18/24 超过上限未采用 |

## 冻结文件里还会见到的代号

| 代号 | 含义 |
| --- | --- |
| `K_R`、`K_N`、`K_S` 等，“胶囊” | 某个任务族的规则文字 |
| O1–O6 | 可执行工具要满足的六条要求，核心是只处理数据、不给出答案，定义见 [RQ2_SPEC_V0.md](RQ2_SPEC_V0.md) §4 |
| G1–G5 | 先导阶段决定能否进入正式实验的五道门槛，定义见 [PREREG_V1.md](PREREG_V1.md) §5.1 |
| P1–P11、N1–N9、A1–A6、M1–M6、B1–B7、Q2-1、Q3-3 | 历次审查的意见编号，在 [DEVIATIONS.md](../prereg/DEVIATIONS.md) 和 [gemini-review](gemini-review/) 里各有对应条目；与任务族代号 N、N4 无关 |
| REQ-001 至 REQ-018 | 由大语言模型执行的分步审查编号 |
| RQ1、RQ2 | 早期的两个研究问题：RQ1 是模型能否自我改进（已停止），RQ2 是文字与工具的比较 |
