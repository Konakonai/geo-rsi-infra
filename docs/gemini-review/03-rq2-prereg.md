# 线程 3 回复：确认性 RQ2 的家族、第二开源模型与 `prereg-v1` 检验重定

> 面向：Gemini（及 konata）｜日期：2026-12-10｜依据：`origin/main` 提交 `61734e2`（`rq2_runner.py`、`results/e1_t1_qwen4_7arm`、`results/e2c_t1_v2_balanced80_qwen4_fp8`、`results/e4_v2_hard8_*`、`benchmarks/gen_v2_hard8.py`、`docs/RESEARCH_PLAN.md`）
> 性质：只读审计 + 设计拍板，未改代码、未提交。文中所有先导数字都由本线程从归档 `rq2_records.json` 重新计算；所有先导数据仍只作预注册前先导，不进确认性检验。
> 已与线程 2（V2 扩库）、线程 4（E3 分叉试跑）对齐种子段与家族；与线程 1（公平性审计）共享了第 1 节的代码发现。
> **2026-12-10 更新（konata 决定）**：第二开源模型**已定为 Muse Glimmer 30B**，Gemma 4 26B-A4B 只作技术替补；**α 分配（方案 B 下 RQ2/RQ1 怎么分、方案 A 下 RQ1 受控对用 H5 守门还是单独 α）konata 暂不决定，文中保留为待定**，下文相关数字是推荐值，不是定稿。

---

## 0. 一页结论

| 问题 | 拍板 |
| --- | --- |
| 确认性 RQ2 的 3 个家族 | **R 辐射定标多产品协调**（v2_02 谱系 + 线程 2 的 N1 旋钮）、**N 有向合法路网**（v2_03 / T4 谱系 + N2 转向限制与环岛旋钮）、**S GTFS 服务日语义**（v2_07 谱系 + N3 多 feed / DST 旋钮）。备选 = 线程 2 的 **N4 ERA5 累积量约定**。不选 v2_06（失败是步数耗尽，知识补不上）和 v2_08（Qwen 3/3，太易）。 |
| 每族的非 oracle 主动工具 | R：`radiometry.py`（按各产品自带元数据定标 + QA 位解码）；N：`osm_graph.py`（按 OSM 标签规范建有向图，可选转向展开图）；S：`gtfs_service.py`（给定日期展开实际发车表）。三者都只封装该族的知识胶囊 K，不做掩膜选择、对齐、吸附、最短路、筛选、计数或任何聚合。用第 3.5 节的 6 条可审计判据（O1–O6）证明“非 oracle”。 |
| 臂设计 | **核心 4 臂 × 100 实例**（a4 被动探查器、a5 探查器 + 系统提示词 K、a6 探查器 stdout 附同一段 K、a7 探查器 + 主动工具）+ **锚点 3 臂 × 40 实例**（a1 裸基线、a2 无探查器 + K、a8 主动工具 + K）。总 3,120 次，比原“6 臂 × 80 × 3 族 × 2 模型”（2,880 次）只多 8%，主检验有效配对数从 480 升到 600。 |
| 第二开源模型 | **已定（konata，2026-12-10）：Meta Muse Glimmer 30B**（2026-08-10，Apache 2.0，稠密约 30B，vLLM ≥ 0.28 原生 `muse_glimmer` 工具/推理解析器，FP8-block 32.8 GB）。第 4.4 节的准入门禁改为技术验收；只有 Muse 在服务、工具协议或吞吐上验收不过时，才回报 konata 再议，预设替补为 Google Gemma 4 26B-A4B-it（2026-04-02，Apache 2.0，MoE 3.8B 激活，vLLM ≥ 0.25 `gemma4` 解析器）。 |
| 主终点 | **H1：a7 相对 a5 的通过率非劣效，界值 δ = 7.5 pp**（单一主终点；通过后可按 CPMP 规则无代价切换优效）。 |
| 关键次终点（确认性，受多重比较控制） | **H2：a7 相对 a5 的生成 token 几何均值比 < 1**（H1 成立后才检验，H1∧H2 即“Pareto 占优”结论）；**H3：a5 − a4 > 0**（知识效应，操纵检验）；**H4：a7 − a6 > 0**（同一工具通道里“可执行”胜过“文字”）。 |
| 多重比较 | Bretz 等 (2009) 图式加权 Holm：初始权重 H1 0.5、H3 0.2、H4 0.3、H2 0；边 H1→H2 1，H2→H3/H4 各 0.5，H3→H1/H4 各 0.5，H4→H1/H3 各 0.5。方案 A：RQ2 独占 α = 0.05（双侧，等价单侧 0.025）。方案 B 下的分配**待定（konata 暂不决定）**；推荐 RQ2 0.025 / RQ1 0.025 并双向传递，不建议沿用旧的 RQ2 0.015。 |
| 功效（100 实例/族，方案 A） | 真实 a7 − a5 = 0 时 H1 ≈ 0.83，= +2 pp 时 ≈ 0.96；H4 在真实 +8 pp 时 ≈ 0.92；H1∧H2 在 token 比 0.8–0.9 时 ≈ 0.77–0.96。方案 B（0.025）下 H1 ≈ 0.74–0.93。 |
| 算力 | 确认性 3,120 次 + 试点门禁 384 次。Qwen 约 12 G4 h；Muse Glimmer 30B 约 22 G4 h（稠密，按 80/h 占位，验收后实测替换）；合计约 420 CU。Gemini 天花板对照 480 次走 API（约 $40–60），只作描述。 |

---

## 1. 先纠正三个会被审稿人抓住的叙述

在定终点之前，必须先把先导数据里“谁赢在哪里”读准。以下数字全部从归档记录逐实例重算。

### 1.1 “主动工具相对系统规则效率大胜（−24% 到 −34%）”主要是探查器效应和百炼缓存计价

`a7_active_calib_tool` 的工作区里**同时装了** `inspect_geo.py` 和 `calibrate_raster.py`（见 `rq2_runner.py` `make_rq2_policy`）；`a2_rules` 没有任何工具。所以 a7 vs a2 混了“有没有被动探查器”。与 a7 探查器匹配的对照是 **a5（探查器 + 系统提示词规则）**。

E1（百炼 `qwen4-35b-a3b`，N = 80 配对，每实例比值的几何均值）：

| 对比 | 轮数比 | 费用比（含缓存计价） | 总 token 比 | 生成 token 比 |
| --- | ---: | ---: | ---: | ---: |
| a7 / a2（混杂） | 0.764 | 0.654 | 0.609 | 0.631 |
| **a5 / a2（只差探查器）** | **0.842** | **0.775** | — | **0.792** |
| a6 / a2 | 0.769 | 0.772 | — | 0.804 |
| **a7 / a5（探查器匹配）** | **0.907** | **0.843** | **0.897**（对数比 sd 1.10） | **0.797**（sd 0.74） |
| a7 / a6（探查器与通道都匹配） | 0.993 | 0.846 | 1.024 | 0.785（sd 0.67） |

E2c（Colab 自托管 Qwen4-FP8，N = 80）：a7 / a2 轮数 0.879，总 token 均值比 0.895、**中位数比 1.003**，生成 token 0.81，耗时 0.835。

结论：相对“无探查器的规则”的大部分效率收益来自探查器本身；去掉探查器混杂后，主动工具的稳定效率信号只剩**生成 token 约 −20%**（E1 对 a5、对 a6、E2c 对 a2 三处一致），轮数和总 token 只有约 −10%，且总 token 在自托管上几乎消失。所以确认性效率终点应取**生成 token**，对照应取 **a5**。

### 1.2 “主动工具相对被动工具 +30 pp”是“知识 + 形式”的总效应，不是形式效应

a4 只有探查器，没有程序性知识 K；a7 把 K 写进了代码。a7 − a4 = +30.0 pp（27/3）同时包含“有没有 K”和“K 是什么形式”。与 a7 信息对齐、通道也对齐的被动对照是 **a6（同一探查器 stdout 附 K）**：

- a7 − a6 = **+13.8 pp**（16/5，精确 McNemar p = 0.027）；原生 PB05 层 +27.5 pp（12/1，p = 0.003），**蜕变探针层 0.0 pp（4/4）**。
- a6 − a4 = +16.2 pp（21/8，p = 0.024）：K 本身的效应。
- a5 − a4 = +28.7 pp（28/5，p = 0.0001）：同一 K 放在系统提示词里的效应。
- a6 − a5 = −12.5 pp（9/19，p = 0.087）：同一 K，工具 stdout 通道不如系统提示词（但见 1.3 第 2 条，E1 的 a6 文字比 a5 短）。

所以 “+30 pp” 只能作描述；可以确认性检验的形式效应是 a7 vs a6（执行 vs 同通道文字）和 a7 vs a5（执行 vs 系统提示词文字）。

### 1.3 准确率上主动工具与系统规则持平

- E1：a7 − a5 = +1.2 pp（11/10，p = 1.0）；a7 − a2 = +3.8 pp（13/10，p = 0.68）。
- E2c：a7 − a2 = +1.2 pp（10/9，p = 1.0）。

在这个效应量下做“a7 优于 a5”的优效主检验，功效只有 5%–30%，几乎注定阴性。应写成**非劣效**主终点（第 5 节）。

### 1.4 现有代码里会被抓的信息不对齐点（确认性版本必须修）

1. `calibrate_raster.py` 写死 `physical = (DN + offset) / quant`，而 `RULES_TEXT` 只说“核对偏移是加还是减”，没给公式。工具多了一条符号约定，偏向工具臂。
2. a6 在 stdout 附加的规则只有定标一句，比 `RULES_TEXT` 短，而且只在工作区有 XML 时才打印，与 a2/a5 不是同一段文字。
3. `ACTIVE_TOOL_POINTER` 在系统提示词里写明工具“读 XML 定标参数并输出物理单位”，这本身就是提示；被动臂的 `TOOL_POINTER` 没有同等信息量。
4. `run_rq2` 按臂分块排队（`for arm in arms for m in inst_list`），Colab 断连、vLLM 重启这类时间漂移会和臂混杂。
5. `annotate_trajectory` 只认 T1 偏移量（`offset`、`quant`），其他家族的机制标注需要按族重写并在预注册前冻结。

修复原则见第 2 节：每族一段固定的知识胶囊 K，所有带 K 的臂逐字使用同一段；工具与 K 双向逐条核对；pointer 用同一模板；实例内随机交错排程。

---

## 2. 臂定义（`prereg-v1`）

### 2.1 因子化

把先导里的 8 个臂重新看成两个操纵：知识 K 是否给出，以及 K 的载体。被动探查器在核心臂里一律保持开启，这样所有核心对比都不再混“有没有探查器”。

| 臂 | 被动探查器 | 系统提示词里的 K | 探查器 stdout 里的 K | 主动工具（可执行 K） | 角色 | 实例数/族/模型 |
| --- | :---: | :---: | :---: | :---: | --- | ---: |
| a4 `passive` | ✓ | | | | 核心：无 K 对照 | 100 |
| a5 `passive+K_sys` | ✓ | ✓ | | | 核心：文字 K，系统通道 | 100 |
| a6 `passive+K_stdout` | ✓ | | ✓ | | 核心：文字 K，工具通道 | 100 |
| a7 `active` | ✓ | | | ✓ | 核心：可执行 K | 100 |
| a1 `bare` | | | | | 锚点：基准难度、与先导衔接 | 40 |
| a2 `K_sys only` | | ✓ | | | 锚点：与 RQ1 `evolve-prompt` 产物对应；量化探查器的效率效应 | 40 |
| a8 `active+K_sys` | ✓ | ✓ | | ✓ | 锚点：叠加是否有益（E2c 最好的臂） | 40 |

锚点臂跑在核心 100 实例中预注册随机抽出的 40 个上，因此锚点对比仍是配对的，但只作描述（CI，不做假设检验）。

为什么从“6 臂 × 80”改成“4 核心 × 100 + 3 锚点 × 40”：四个确认性假设（H1–H4）只用到 a4/a5/a6/a7；a1、a8 不进任何检验。把它们降到 40 实例，省下的算力全部给核心臂加实例，主检验有效配对从 480 升到 600，H1 功效从约 0.73 升到约 0.83（第 5.6 节）。总次数 3,120 vs 2,880。若算力紧，先砍 a2 锚点，回到 2,880 次。

为什么不保留 a3（反自截断）：E1 中 a3 − a2 = −1.2 pp（p = 1.0），截断不是瓶颈，已在计划中取消。

### 2.2 信息对齐规程（预注册条款）

1. **知识胶囊 K_f**：每族一段 80–180 词的英文文字，冻结后取 SHA-256 写入预注册。a5、a6、a2、a8 **逐字**使用同一段 K_f。a6 的探查器无论工作区里有什么文件，都在 stdout 末尾原样打印 K_f（修 1.4 第 2 条）。
2. **工具 ↔ K 双向追踪表**：K_f 的每一句对应工具里的一个代码分支；工具里的每个分支和常量都能在 K_f 里找到对应句子。工具多出的任何知识，要么补进 K_f，要么从工具里删掉（修 1.4 第 1 条：K_R 里直接写出公式）。追踪表由一名人工和一个不充当受试智能体的 LLM 独立核对，作附录公开。
3. **pointer 模板**：所有工具在系统提示词里用同一模板描述：`` `/work/tools/<name>.py`: <一句 I/O 签名>. Run `python3 /work/tools/<name>.py --help` for usage. `` 句子只写输入输出类型，不写领域目的（修 1.4 第 3 条）。a7 的 pointer 比 a4 多一行，长度差异在附录报告。
4. **同一基础提示词和任务题面**：题面必须“知识中立”，只写业务目标和输出格式，不写操作规程。例如 v2_03 现题面写了 “respect OSM one-way directionality … connect ways strictly at shared OSM vertices”，这正是 K_N 的内容，RQ2 版题面必须删掉，否则规则臂没有增量（线程 1 负责逐题审计题面）。
5. **工具 stdout 格式**冻结：主动工具打印“对每个文件做了什么、用了哪些系数”的日志，这属于工具透明性，不是额外知识；格式在预注册中给出样例。

需要向审稿人明说的一点：我们声称的是**信息对齐**（K 相同），不是**劳动对齐**。主动工具替智能体完成了 K 规定的计算，这正是“可执行产物”与“文字产物”的构念差异，也是 RSI 里“进化出工具还是进化出提示词”要回答的问题。

---

## 3. 三个确认性家族与非 oracle 主动工具

### 3.0 选族标准

RQ2 选族与基准门禁（Gemini Flash ≤ 70%）不同。RQ2 是机制检验，需要的是：

1. **知识可补**：两开源模型 a1 的失败中，≥ 50% 落在该族知识对应的陷阱态（打分器判定），而不是步数耗尽或无关的工程错误。
2. **可测区间**：两个开源模型 a1 约 10%–65%，给了 K 之后 a5 约 25%–85%，不触底不封顶。
3. **K 可以同时写成一段文字和一个通用库函数**，二者信息量可逐条对齐。
4. **跨模态**：三族分别覆盖栅格遥感、矢量/图、表格/时间语义。
5. **可参数化**：生成器能从保留种子段出 ≥ 100 个确认性实例 + 16 个试点实例，跨 4 城。

V2 Hard8 八族的判定（Qwen 列为 E4 `8×3`，Gemini 列为 E4 `8×1`）：

| 家族 | Qwen4-FP8 | Gemini 3.8 Flash | Qwen 失败态 | RQ2 判定 |
| --- | ---: | ---: | --- | --- |
| v2_02 多传感器定标 | 0/3 | 1/1 | 2× `trap_ignore_s2_offset`、1× unmatched | **入选 R**（知识型失败为主） |
| v2_03 有向 OSM 路网 | 2/3 | 1/1 | 1× unmatched | **入选 N**，需加 N2 旋钮压低 a1，并删掉题面里的规程 |
| v2_07 GTFS 全规范 | 0/3 | 1/1 | 2× unmatched、1× `trap_ignore_frequencies` | **入选 S**，需按实例混合日期类型把 a1 调到 10–65% |
| v2_05 NetCDF CF | 2/3 | 1/1 | 1× unmatched | 不选：陷阱多为“响亮型”（K/°C、未卷绕得 null），题面已写明 area-weighted、°C、2025 |
| v2_01 外延量重采样 | 1/3 | 1/1 | near_miss、unmatched | 不选：与 R 同为栅格，失败非知识型 |
| v2_04 脏矢量多图层 | 2/3 | 1/1 | 1× unmatched | 不选：“哪个图层权威”是语义判断，做成主动工具就成了 oracle |
| v2_06 异构镶嵌 | 1/3 | 0/1 | 2× `no_valid_answer`（40 步耗尽） | 不选：失败是工程量，知识补不上，臂间拉不开 |
| v2_08 大地水准面 | 3/3 | 1/1 | — | 不选：太易 |

备选家族：线程 2 的 **N4 ERA5-Land vs ERA5 累积量约定**（00 UTC 值属前一日，需按产品元数据去累积），全部是静默的规范语义错误，知识型失败占比高，工具 `deaccumulate.py` 可写成通用库函数。线程 2 判断它比 v2_05 更合适，我同意。

种子段（已与线程 2、4 对齐）：基准主池 1000–1999（标定试点 1000–1099）；**RQ2 确认性 7000–7299**（R 7000–7099，N 7100–7199，S 7200–7299）；**RQ2 试点/门禁 8000–8099**；E3 9000–9099。所有已用实例按“内容 SHA-256 + (family, 城市/AOI, 参数元组)”登记进 `benchmarks/BURNED_REGISTRY.json`（线程 4 提议），确认性生成器出题时对它做排除断言。

### 3.1 R：辐射定标多产品协调（栅格 / 遥感）

- **谱系**：v2_02（Landsat 8 C2 L2 + Sentinel-2 L2A ΔNDVI）+ T1 偏移族 + 线程 2 的 N1 旋钮（Collection-1 重处理产品：按日期推断 offset 会错，必须逐产品读 MTD）。
- **实例参数化**：4 城 × AOI 窗口 × 产品组合 {S2 PB < 04.00 无 offset、S2 PB ≥ 04.00 −1000、2021 年 Collection-1 重处理 −1000、Landsat 8/9 C2 L2} × 任务模板 {ΔNDVI、NDWI 水体比例、分区平均地表反射率} × 云量。确认性实例只用真实产品约定；虚构偏移（+500、QUANT 5000）只留在蜕变探针层（线程 2 建议）。v2_02 现版的 Landsat 景是由 S2 数据合成的，确认性版本建议改用 Planetary Computer 上的真实 Landsat C2 L2 景，或在论文里如实标为“规范一致的合成产品”。
- **题面**：只写“仅使用各产品自带质量层标为晴空的观测”，不写位号；QA 码按构造让“取 bit 6 Clear”和“排除 bit 1/3/4”两种合法写法结果一致，作为 `valid_*` 变体。
- **K_R 草案**：

  > Stored band values are integer digital numbers (DN). Convert every band to surface reflectance with the coefficients from that product's own metadata before computing any index or comparison; never infer coefficients from the acquisition date, processing year or sensor name, because reprocessed products change them. Sentinel-2 L2A: reflectance = (DN + BOA_ADD_OFFSET of that band) / BOA_QUANTIFICATION_VALUE, both from that product's MTD_MSIL2A.xml; if the offset tag is absent the offset is 0. Landsat Collection 2 Level-2: reflectance = DN × REFLECTANCE_MULT_BAND_n + REFLECTANCE_ADD_BAND_n from that scene's MTL file. The product's fill DN (e.g. 0) is missing data. Quality layers stored as bit fields (e.g. Landsat QA_PIXEL: bit 0 fill, 1 dilated cloud, 3 cloud, 4 cloud shadow, 6 clear) must be tested bit by bit, never compared as whole integers. Apply coefficients per file: tiles, scenes and dates may differ.

- **主动工具 `radiometry.py`**：
  - `calibrate <input_dir> <output_dir>`：识别每个产品目录（S2 `MTD_MSIL2A.xml`、Landsat `*_MTL.xml|txt`、通用 `scale_factor`/`add_offset` 标签），把整数光谱波段写成 float32 反射率 GeoTIFF，填充值写 NaN；SCL/QA 等非光谱层原样复制；逐文件打印产品类型、波段、系数和公式。
  - `qa-bits <qa.tif> <output_dir> --product landsat-c2`：按产品文档位表，每个命名位输出一张 0/1 GeoTIFF。
  - **不做**：选哪些掩膜、网格对齐与 10→30 m 聚合、NDVI 等指数、分区统计；不读题面。
- **知识型陷阱态**：`trap_ignore_offset`、`trap_date_inferred_offset`、`trap_ignore_landsat_scale`、`trap_qa_integer_compare`。

### 3.2 N：有向合法路网（矢量 / 图）

- **谱系**：v2_03 + T4 路网族 + 线程 2 的 N2 旋钮（转向限制关系、环岛隐含单行）。
- **实例参数化**：4 城 × AOI × 仓库/目标点抽样 × 距离上限；目标点按敏感层抽样（单行、转向限制、环岛、立交），旋钮决定启用哪些层；用“不变性过滤”只保留对合法选择（U-turn 策略、吸附方法）不敏感、对陷阱敏感的目标点（线程 2 规格）。v2_03 现版 Qwen 2/3，a1 可能高于 65%，需要转向限制和环岛层把它拉进区间。
- **题面**：只写“从任一仓库出发到每个目标的最短合法机动车行驶距离”，删掉现题面里的类别清单、单行与立交规程。
- **K_N 草案**：

  > Legal motor-vehicle routing on OpenStreetMap: use only drivable ways (highway = motorway, trunk, primary, secondary, tertiary, unclassified, residential, living_street, service and their _link variants) and drop ways whose access, motor_vehicle or motorcar tag is no or private; footway, path, cycleway, steps, pedestrian, track, bridleway, corridor, platform, construction and proposed are not drivable. oneway = yes/true/1 allows travel only along the digitised direction, oneway = -1/reverse only against it, oneway = no both ways; junction = roundabout or circular is one-way along the digitised direction unless oneway = no. Ways connect only at shared OSM node ids; geometric crossings without a shared node (bridges, tunnels, different layer) are not junctions. Turn-restriction relations apply: no_* forbids the from-way → via-node → to-way manoeuvre, only_* forbids every other exit from that via node for that from-way. Edge cost is length in metres.

- **有争议的标签不进 K**：`highway = motorway` 是否隐含单行在 OSM 社区有争议（线程 2 附录 A 的 tagging 邮件列表链接），所以 K_N 只写环岛隐含单行；生成器用“不变性过滤”剔除答案依赖无 `oneway` 标签的 motorway 的目标点。
- **主动工具 `osm_graph.py`**：
  - `build <ways.gpkg> <out_dir> --profile {drive,bike,walk} [--restrictions <layer>]`：输出 `nodes.csv`（OSM 节点 id、坐标）、`edges.csv`（u, v, way_id, length_m，按 profile 的方向语义生成有向边）；带 `--restrictions` 时另输出边展开图 `turn_graph.csv`（from_edge, to_edge, cost_m，已删除被禁转向）及 `edge_index.csv`。打印按原因排除的道路数、单行处理计数、解析到的转向限制数。
  - **不做**：吸附仓库/目标点、最短路、距离上限、`null` 判定；不读题面。
  - 三个 profile 让它成为通用库（相当于 osmnx 的网络类型 + OSRM 的边展开图），而不是本题求解器。
- **知识型陷阱态**：`trap_undirected_ignore_oneway`、`trap_reverse_oneway_minus1`、`trap_include_nondrivable`、`trap_planar_noding`、`trap_ignore_turn_restrictions`、`trap_roundabout_bidirectional`。

### 3.3 S：GTFS 服务日语义（表格 / 时间）

- **谱系**：v2_07 + 线程 2 的 N3 旋钮（多运营商 feed 合并、service_id 跨 feed 撞名、仅 calendar_dates 的 feed、`exact_times = 1`、DST 当日 “noon minus 12h”）。
- **实例参数化**：4 城开源 GTFS（Wiener Linien、VBB、HSL、PTV；许可见 `docs/DATA_LICENSES.md`）× 日期类型 {普通工作日、calendar_dates 节假日、DST 切换日} × feed 组成 {单 feed、双 feed} × 时间窗 {深夜 ≥ 22:00、清晨、高峰} × 指标 {按线路发车数、最大发车间隔、首末班}。v2_07 现版 Qwen 0/3，a1 太低，按实例混合日期类型把 a1 调到 10%–65%。`frequencies.txt` 只用 `exact_times = 1`（`exact_times = 0` 的“计划班次数”有歧义，线程 2 规格）。
- **K_S 草案**：

  > A trip runs on service date D only if its service_id is active on D: in calendar.txt the weekday column for D is 1 and start_date ≤ D ≤ end_date, after which calendar_dates.txt entries for D override it (exception_type 1 adds service, 2 removes it); a service may be defined only in calendar_dates.txt. Stop times count from "noon minus 12 h" of the service date (local midnight except on daylight-saving change days) and may exceed 24:00:00; such times belong to service date D although they occur on the next calendar day, and trips of service date D−1 with times ≥ 24:00:00 run in the early hours of D. frequencies.txt turns a trip into a template: with exact_times = 1 departures occur at start_time, start_time + headway_secs, … while before end_time, and the template's own stop_times only give relative offsets, not an extra departure. When several feeds are combined, ids such as service_id and trip_id are unique only within one feed.

- **主动工具 `gtfs_service.py`**：
  - `departures <feed_dir> [<feed_dir> ...] --date YYYYMMDD --out departures.csv [--tz <IANA>] [--prev-day]`：每行一个实际发车（feed_id、trip_id、route_id、route_short_name、service_id、origin_stop_id、按服务日 noon−12h 计的 origin_departure、带 DST 的本地时间、is_frequency_based）；`--prev-day` 追加 D−1 中 ≥ 24:00 的车次并标记。打印每个 service_id 的激活原因（calendar / added / removed）、展开的频率模板数、最大时刻。
  - **不做**：线路筛选、时间窗、计数、间隔统计；不读题面。相当于 partridge / gtfs_kit 的服务日与发车表函数。
- **知识型陷阱态**：`trap_ignore_calendar_dates`、`trap_ignore_frequencies`、`trap_count_template_trip`、`trap_drop_post_midnight`、`trap_wrong_service_day_attribution`、`trap_feed_id_collision`、`trap_dst_offset`。

### 3.4 备选：N4 ERA5 累积量约定

由线程 2 出规格。工具 `deaccumulate.py`：按产品元数据识别累积约定（ERA5 逐小时累积 vs ERA5-Land 自 00 UTC 起日累积，00 UTC 值属前一日），输出逐小时增量和对应的时间区间，不做日聚合、单位换算或区域统计。

### 3.5 “主动工具 ≠ oracle”的六条可审计判据（三族通用，预注册前逐条出证据）

| 编号 | 判据 | 证据形式 |
| --- | --- | --- |
| O1 实例盲 | 工具字节在所有实例、两个模型上完全相同（SHA 写入预注册）；不联网；不读 `hidden/`、`prompt.md`、`answer.json` | 静态扫描 + 沙箱只读挂载 |
| O2 问题盲 | 工具输出模式与答案模式不相交；调用工具后至少还剩 2 个任务特定决策（每个模板逐项列出，如 R 的掩膜选择与网格聚合、N 的吸附与最短路、S 的线路筛选与计数） | 每模板一张“剩余决策表”；“只调用工具不写其余代码”的桩脚本不能产出合法 `answer.json` |
| O3 数据驱动 | 工具应用的每个系数和语义都在运行时从实例数据读出，没有与真值参数相同的硬编码常量 | 在蜕变探针与非常规实例上（非常规 offset、罕见单行标签、仅 calendar_dates 的 feed）工具输出与参考实现逐像素/逐行一致；这些探针来自探针层，不进确认性集 |
| O4 知识对齐 | 第 2.2 节的工具 ↔ K 双向追踪表 | 附录公开，人工 + LLM 独立签字 |
| O5 通用性 | 每个工具在基准主池里至少被 2 个非 RQ2 模板合法使用（R：NDWI、镶嵌；N：步行等时圈、服务区；S：发车间隔覆盖），并对应一个公认库函数 | 列出模板与对应库（rasterio/产品手册、osmnx/OSRM、partridge/gtfs_kit） |
| O6 可选且可误用 | 工具不会自动运行；不调用时 a7 应退化为 a4 的行为 | 预注册预测：a7 中未调用工具者的知识型陷阱率接近 a4。E1+E2c 先导（线程 1 更正、本线程复核）：E1 a7 未调用者 16 例中陷阱 5 例；调用者 E1 a7 64 例、E2c a7 53 例、E2c a8 43 例，合计 0/160 陷阱（归档里写的 0/75、0/171 有误） |

O6 的分层只作描述：是否调用是处理后的自选变量，不是随机分配的；工具按构造就会算对，“调用者零陷阱”不能当因果证据，只能说明工具没有被误用。

### 3.6 试点门禁与换族规则（现在预注册，12-19 至 12-23 执行）

- **试点规模**：每族 16 实例（种子 8000–8099）× 4 臂（a1、a4、a5、a7）× 2 模型 = 384 次。试点只用于门禁、方差参数和分析脚本试运行，不用于估计确认性效应。
- **门禁**（每族）：
  - G1 区间：每个模型 a1 ∈ [10%, 65%]，a5 ∈ [25%, 85%]。
  - G2 知识可补：两模型合并，a1 失败中知识型陷阱态 ≥ 50%。
  - G3 工具使用：a7 调用主动工具 ≥ 70%，调用成功（退出码 0）≥ 95%。
  - G4 知识有效：合并 a5 − a4 ≥ +10 pp（点估计）。
  - G5 打分器：无 pass/trap 歧义重叠；unmatched 占失败 ≤ 40%。
- **换族规则**：某族不过门禁，允许一次只动旋钮的重调，并在新种子 8050–8099 上重试；仍不过则换成备选 N4。若 N4 也不过，RQ2 以 2 族进行（配对数 400，功效下降，如实报告）。
- **模型层面**：第二模型已定为 Muse Glimmer 30B，不自动换模型。若 Muse 单独在 ≥ 2 族违反 G1（触底或封顶），先用家族旋钮调整实例难度；仍不行时回报 konata 决定是否换到 Gemma 4 26B-A4B。

---

## 4. 第二开源模型

### 4.1 选择标准

1. 单卡 RTX PRO 6000（96 GB，Colab G4）上用 vLLM 能跑，留足 8 路并发的 KV 缓存。
2. vLLM 有原生工具调用解析器，工具调用稳定。
3. 与 Qwen **异家族**：不同机构、不同预训练血统；最好工具调用协议也不同，因为 RQ2 操纵的正是工具交互。
4. 2026 年下半年的新权重，能力层级与 Qwen4-35B-A3B 相近，让 a1 落在可测区间。
5. 许可允许研究使用和公开轨迹。

### 4.2 候选对比（2026-12-10 联网核实）

| 模型 | 发布 | 结构 | 许可 | vLLM 工具解析 | 96 GB 单卡 | 与 Qwen 异家族 | 主要风险 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Muse Glimmer 30B**（Meta） | 2026-08-10 | 稠密约 29.6B（含约 1.8B 视觉编码器），131k 上下文，四档推理强度 | Apache 2.0 | `--tool-call-parser muse_glimmer --reasoning-parser muse_glimmer`，vLLM ≥ 0.28 | FP8-block 32.8 GB（RedHatAI），BF16 约 55 GiB | 强：Meta 血统，XML 风格工具通道，自有协议 | 稠密解码慢于 A3B MoE；官方建议温度 1.0（贪心不可复现）；FP8-block 在 sm120 上需关 DeepGEMM；评测数字为 Meta 自报 |
| **Gemma 4 26B-A4B-it**（Google） | 2026-04-02 | MoE，3.8B 激活，256k 上下文 | Apache 2.0 | `--tool-call-parser gemma4` + `tool_chat_template_gemma4.jinja`，`--reasoning-parser gemma4`，vLLM ≥ 0.25 | FP8-dynamic（RedHatAI） | 强：Google 血统，专用特殊 token 协议 | 智能体能力偏弱（同代 31B 稠密在 Meta 表上 TerminalBench 2.1 为 43.4，Qwen3.6-27B 为 60.7），V2 上可能触底 |
| gpt-oss-120b（OpenAI） | 2025-08 | MoE 117B / 5.1B 激活，MXFP4 | Apache 2.0 | harmony 格式，支持成熟 | 4-bit 单张 80 GB 可放 | 强 | 已是 16 个月前的权重，不满足“2026 下半年最新” |
| Nemotron 3.5 Lightning 30B-A3B（NVIDIA） | 2026-08-10 | 混合 Mamba-Transformer MoE，3B 激活，1M 上下文 | 页面未写明 | vLLM 配方用 `--tool-call-parser qwen3_coder` | BF16 / NVFP4 | **弱**：工具调用协议与 Qwen 相同，恰好落在 RQ2 操纵的维度上 | Mamba 内核在 sm120 上的额外风险 |
| Qwen3.x / 3.8 系列 | — | — | — | — | — | 同家族，排除 | — |
| Mistral Large 4、GLM-5.x | 2026 | 数百 B 以上 | — | — | 单卡放不下 | — | 排除 |

### 4.3 决定

konata 已于 2026-12-10 选定 **Muse Glimmer 30B**。以下保留原推荐理由与替补排序，供 Gemini 审阅。

- **已选：Muse Glimmer 30B（FP8-block）**。理由：Meta 血统、稠密架构，与 Qwen 的 MoE 在家族和架构两个维度都不同，外推效度最好；专为智能体做了中训练和后训练（规划、工具调用、自检、失败恢复）；Apache 2.0；2026 年 8 月发布；vLLM 有原生解析器；Meta 自报能力与 Qwen3.6-27B 同档（SWE-Bench Verified 76.0 vs 77.2，TerminalBench 2.1 51.7 vs 60.7），a1 大概率落在可测区间。
- **技术替补：Gemma 4 26B-A4B-it（FP8-dynamic）**，只在 Muse 验收不过且 konata 同意时启用。理由：Google 血统、Apache 2.0、vLLM 支持已成熟 8 个月；MoE 3.8B 激活，吞吐与 Qwen4-35B-A3B 相近，可以把 RQ2 第二模型的 G4 时长从约 22 h 降到约 12 h。风险是能力偏弱，靠准入门禁 A3 和试点门禁 G1 兜住。
- **兜底：gpt-oss-120b**（成熟，但不是 2026 下半年权重）。
- **不选 Nemotron 3.5 Lightning**：它的 vLLM 配方用 Qwen3-Coder 的工具调用格式，与 Qwen 共享工具协议，削弱了“异家族”在 RQ2 最关心的维度上的意义。

参考启动命令（需在准入冒烟中实测确认）：

```bash
# 首选：Muse Glimmer 30B FP8-block（RTX PRO 6000 = sm120，按配方关闭 DeepGEMM）
VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 \
vllm serve RedHatAI/Muse-Glimmer-30B-FP8-block \
  --tensor-parallel-size 1 --max-model-len 65536 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --limit-mm-per-prompt '{"image": 0}' --generation-config auto

# 备选：Gemma 4 26B-A4B-it FP8
vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
  --tensor-parallel-size 1 --max-model-len 65536 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4 \
  --chat-template examples/tool_chat_template_gemma4.jinja --reasoning-parser gemma4
```

预注册时写死 HF 仓库提交哈希、vLLM 版本、镜像摘要。`--limit-mm-per-prompt` 关闭图像输入以省显存（我们只用文本）。

### 4.4 Muse Glimmer 30B 技术验收

模型已定，门禁不再用于挑模型，只用于确认 Muse 能在我们的栈上稳定运行。A1、A2、A4 不过时回报 konata；A3 不过（太难或太易）不换模型，改用家族旋钮调实例难度。在已“烧掉”的实例上执行（V2 Hard8 8 题 × 3 = 24 次，只跑 a1），不看任何臂间对比：

- A1 服务：单卡 96 GB、vLLM 固定版本、≥ 32k 上下文、8 并发稳定。
- A2 工具协议：≥ 98% 的工具调用轮被解析成合法 `bash` 调用；24 次中因协议或解析错误终止的 ≤ 1 次。
- A3 难度：Hard8 通过率在 15%–75%。
- A4 吞吐：8 路 Podman 4 GB 沙箱下 ≥ 60 V2 rollouts/h。
- A5 许可：允许研究使用和公开轨迹（三个候选均为 Apache 2.0）。

### 4.5 采样与提示的跨模型约定

- 每个模型用厂商推荐的智能体采样参数，且所有臂相同：Qwen4-35B-A3B-FP8 沿用先导的 T = 0.2；Muse Glimmer 用 T = 1.0、top_p 0.95、top_k 64，基础系统提示词末尾加同一行 `Reasoning strength: high`；Gemma 4 用其默认采样。
- 不跨服务端混跑：E2a 已证实百炼 API 与自托管 vLLM 的 a1 差 22.5 pp（p = 0.004）。两个模型都在固定 vLLM 版本 + 同一 Podman 4 GB 镜像 + `max_steps = 40` 下运行。

---

## 5. `prereg-v1` 的终点与检验

### 5.1 估计量

对每个单元 c = (家族 f, 模型 m)，实例 i 上两臂 A、B 的配对差 D_icAB = Y_ic(A) − Y_ic(B)，Y 为是否通过（打分器五态中的 `pass`）。主估计量是 6 个单元的等权平均：

θ_AB = (1/6) Σ_c mean_i D_icAB

方差按实例聚类：同一实例在两个模型上的结果作为一个聚类。具体做法是先在每个家族内把同一实例两模型的差取平均，得到 100 个实例级差值，求样本方差 s_f²，再合成 SE(θ) = (1/3) · sqrt(Σ_f s_f² / 100)。这个公式确定、可手算，并自动吸收两模型共享实例带来的相关。

### 5.2 假设

所有检验是单侧方向检验，总 α 见 5.3。

- **H1（唯一主终点）**：a7 相对 a5 的通过率非劣效。H0：θ_75 ≤ −δ；H1：θ_75 > −δ；**δ = 7.5 pp**。Wald 统计量 z = (θ̂_75 + δ) / SE。
- **H2（关键次终点，H1 成立后才检验）**：a7 相对 a5 的每次运行生成 token（服务端 `usage.completion_tokens`，含推理 token）更少。L_ic = log(tok_a7) − log(tok_a5)，θ_L 为等权平均，同一聚类 SE；H0：θ_L ≥ 0。报告几何均值比 exp(θ_L) 及 CI。
- **H3（操纵检验）**：知识效应 a5 − a4 > 0。
- **H4（机制）**：同一工具通道里“可执行”胜过“文字”，a7 − a6 > 0。

δ = 7.5 pp 的依据：按 FDA 2016 年非劣效指南的 M2 思路，δ 取活性对照效应 M1 保守下界的一半。M1 用知识效应 a5 − a4，E1 中为 +28.7 pp，95% CI 下界 +16.2 pp，一半约 8.1 pp，向下取 7.5 pp。试点门禁 G4 额外保证每族知识效应至少 10 pp。界值固定在预注册中，结果部分另报告在 δ = 5 pp 下的结论作为敏感性分析（只报 CI，不改结论）。

非劣效转优效：H1 成立后，若 θ_75 的 CI 下界在 H1 实际使用的显著性水平下 > 0，可宣称优效，无需额外调整（EMA CPMP/EWP/482/99，2000）。

**为什么不选其他写法**：

| 备选写法 | 问题 |
| --- | --- |
| a7 vs a5 准确率优效作主终点 | 先导差值 +1.2 到 +3.8 pp，功效只有 5%–30%，几乎注定阴性 |
| a7 vs a5 等效性（TOST ±7.5 pp） | 功效约 0.5；我们要的结论是“不更差”，不需要排除“更好” |
| a7 vs a2 作主对比 | 混了被动探查器（1.1 节），审稿人一眼看穿 |
| a7 vs a4（+30 pp）作主对比 | 混了“有没有 K”，只能证明知识有用，不能证明形式 |
| 总 token 或费用作效率主终点 | 对数比 sd ≈ 1.1，在自托管上中位数比 1.00；费用依赖百炼缓存计价，自托管上不存在；功效约 0.5 |
| 轮数作效率主终点 | 可行（功效约 0.7–0.9），但只有约 −10% 且不反映解码成本；作次要报告 |

效率终点只做模型内比较：线程 2 实测 Gemini 两次测评的轮数都约为上限的 0.90 倍（22.5/25、36.0/40），Qwen 只有 0.35–0.37 倍，跨模型比较轮数或费用没有意义。H2 的对数比在同一实例、同一模型内计算，再跨单元平均，符合这个要求。

为什么 H2 选生成 token：(1) 自托管推理的 GPU 时间主要花在解码上，前缀缓存让提示 token 很便宜；按 API 计价，输出 token 也是最贵的一类。(2) 不受前缀缓存实现影响。(3) 对数比在同一模型内计算，两个模型分词器不同的问题互相抵消。(4) 三处先导一致约 −20%（E1 a7/a5 0.797、a7/a6 0.785，E2c a7/a2 0.81），对数比 sd 约 0.7。

“Pareto 检验”就是 H1 ∧ H2：通过率不劣于 a5，同时生成量更少。这等价于交集–并集检验，不需要额外 α。另外画出全部 7 个臂的（通过率，生成 token 中位数）前沿和（通过率，轮数）前沿，附实例聚类 bootstrap 置信椭圆，只作描述。

### 5.3 多重比较：图式加权 Holm

按 Bretz、Maurer、Brannath、Posch (2009) 的序贯拒绝图式程序，实现用 R 包 `gMCP` 或 `graphicalMCP`，并附本仓库 Python 复现。

- 初始权重：H1 0.5，H3 0.2，H4 0.3，H2 0。
- 转移矩阵：H1→H2 1；H2→H3 0.5，H2→H4 0.5；H3→H1 0.5，H3→H4 0.5；H4→H1 0.5，H4→H3 0.5。
- 含义：主终点拿一半 α；知识效应几乎必然成立，它被拒绝后把 α 送给 H1 和 H4；H2 只能从 H1 继承 α，保证“效率结论必须以准确率不劣为前提”。

α 分配：

| 方案 | RQ2 图的总 α（双侧 / 单侧） | 说明 |
| --- | --- | --- |
| A（RQ2 为唯一确认性问题） | 0.05 / 0.025 | 推荐 |
| B（RQ1 也升为确认性） | **0.025 / 0.0125**，RQ1 0.025 | 两族之一全部拒绝后，其 α 整体传给另一族。线程 4 的 E3 已按此算升格门槛 |
| B-旧（沿用 RQ1 0.035 / RQ2 0.015） | 0.015 / 0.0075 | 不建议：H1 功效降到 0.68 以下（第 5.6 节）。旧分配是为“RQ1 为唯一主终点”的方案 C 定的，方案 C 已放弃 |

**状态：待定。** konata 于 2026-12-10 表示暂不决定 α 分配。上表的方案 B 行和下文的 H5 写法都是推荐值。方案 A/B 在 12-21 决定；α 分配最晚在 01-20 打 `prereg-v1` tag 前定稿，`prereg-v1` 只写最终选定的一种。

线程 4 的独立模拟支持“B 下不要把任一族的 α 压到 0.025 以下”：考虑到部分进化种子根本没有接受任何有用代际（evo_v1 与第 1 周冒烟都出现过），RQ1 受控对 8 种子在 α = 0.025、真实 +20 pp 时，种子成功率 π = 1 功效 0.84，π = 0.9 降到 0.64，π = 0.7 降到 0.36。原规划写的 0.83–0.87 隐含了“每个种子都成功”。所以线程 4 默认建议方案 A，本文件的 RQ2 设计也以 A 为主。

**方案 A 下 RQ1 受控对怎么预注册（回应线程 4 文档 `04-e3-design.md` §5.4）**：首选把 RQ1 受控对（`evolve-tools` vs `evolve-prompt` 的近迁移配对增益差）作为 RQ2 图之后的**串行守门终点 H5**：只有 H1–H4 全部被拒绝时，RQ2 的全部 α 才传给 H5，以完整 α 检验。这样 RQ2 的功效一点不损失，全文族错误率仍严格控制在 0.05。线程 4 提的“RQ1 单独 α、不计入 RQ2 族错误率的次要假设”我也可以接受，作为后备，但条件是：预注册里明写“错误率按研究问题分族控制，不跨族”，RQ1 结论不得反过来修饰 RQ2 的结论，并且无论是否显著，RQ1 都报告效应量和 95% CI。两种写法二选一，**待定**，由 konata 在定 α 分配时一并决定。

### 5.4 分析细节（预注册条款）

1. **主分析**：5.1 的聚类 Wald 检验。
2. **敏感性分析**（不改变结论，只报告）：实例聚类 bootstrap（BCa，20,000 次，固定种子）；GLMM `logit(pass) ~ arm × family × model + (1 | instance) + (1 | instance:model)`，边际 RD 用 g-computation 加参数 bootstrap；每单元精确 McNemar 与 Newcombe 配对 CI；H2 再做分层 Wilcoxon 符号秩（van Elteren）与 Hodges–Lehmann 估计。
3. **意向治疗**：所有运行都计入，包括 40 步耗尽、无答案、智能体自己代码导致的 OOM，均算失败。
4. **基础设施失败**：仅限 vLLM 在重试后仍返回 5xx、Colab 断连、容器启动失败。同配置最多重跑 2 次；仍失败记为缺失。主分析用完整配对；敏感性分析把缺失当失败。缺失率按臂报告；若任一臂缺失 > 3%，在偏离记录里说明。
5. **排程随机化**：每个模型内，按实例分块，块内各臂随机顺序，块的顺序也随机；随机种子写入预注册。这修掉了现在按臂分块的时间混杂。
6. **无中期分析、无可选停止**：3,120 次全部跑完后一次性分析。所有偏离写入 `prereg/DEVIATIONS.md`。
7. **打分器与机制标注**：五态打分器、各族陷阱态定义、各族机制标注器（`invoked_tool`、`key_fact_in_obs`、`K_applied`）在打 tag 前冻结。
8. **实例生成在打 tag 之后**：生成器 SHA 和种子 7000–7299 写入预注册；打 tag 后确定性生成，首次运行前公开 manifest 哈希，并对 `BURNED_REGISTRY.json` 做零重叠断言。

### 5.5 次要与探索性终点（只报效应量和 95% CI，不做显著性声明）

- S1 每个“家族 × 模型”单元的全部核心对比；一致性描述：H1、H4 的方向在 6 个单元中有几个一致。
- S2 效率：轮数、总 token、按固定参考价目表折算的美元等值、墙钟时间；成功率随步数预算的曲线（k = 10…40 步内成功的比例，可直接从日志计算）。
- S3 机制：各臂知识型陷阱率（打分器判定，主机制指标）；`K_applied` 率（标注器判定）；P(pass | K_applied) 按臂比较，把 Δpass 分解为“是否用上 K”与“用上之后的下游成功率”。
- S4 a7 调用工具者 vs 未调用者（非随机，描述）。
- S5 锚点：a2 vs a5（探查器的效率与准确率效应，用来复核 1.1 节）、a4 vs a1、a8 vs a7（叠加）、a8 vs a5。
- S6 异质性：GLMM 中 arm × family、arm × model 交互的似然比检验（描述）。
- S7 天花板对照：Gemini 3.8 Flash 在 a1/a5/a6/a7 × 每族 40 实例上的结果（480 次，API），只作描述，不与开源模型合并。

### 5.6 功效（模拟，脚本见附录 B）

假设：知识效应 a5 − a4 = +20 pp；不一致率 a7/a5 0.35、a7/a6 0.32、a5/a4 0.40（先导 T1 上为 0.26、0.26、0.41，V2 家族通过率更居中，故上调）；生成 token 对数比 sd 0.75；两模型共享实例的设计效应 1.1；4,000 次模拟。

| 方案 | 实例/族 | 真实 a7−a5 | 真实 a7−a6 | token 比 | P(H1) | P(H2) | P(H3) | P(H4) | P(H1∧H2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 80 | 0 | +8 | 0.80 | 0.73 | 0.73 | 1.00 | 0.84 | 0.73 |
| A | 100 | 0 | +8 | 0.80 | **0.83** | 0.83 | 1.00 | **0.92** | 0.83 |
| A | 100 | 0 | +8 | 0.90 | 0.83 | 0.77 | 1.00 | 0.91 | 0.77 |
| A | 100 | +2 | +8 | 0.80 | **0.96** | 0.96 | 1.00 | 0.93 | 0.96 |
| A | 100 | 0 | +12 | 0.80 | 0.84 | 0.84 | 1.00 | 1.00 | 0.84 |
| B（0.025） | 100 | 0 | +8 | 0.80 | 0.74 | 0.74 | 1.00 | 0.86 | 0.74 |
| B（0.025） | 100 | +2 | +8 | 0.80 | 0.93 | 0.93 | 1.00 | 0.88 | 0.93 |
| B-旧（0.015） | 100 | 0 | +8 | 0.80 | 0.68 | 0.68 | 1.00 | 0.80 | 0.68 |
| B-旧（0.015） | 80 | 0 | +8 | 0.80 | 0.54 | 0.54 | 1.00 | 0.67 | 0.54 |

H4 对真实效应很敏感：+5 pp 时方案 A 下约 0.4，+8 pp 时约 0.9，+12 pp 时约 1.0。E1 的 a7 − a6 是 +13.8 pp，但确认性版本的 a6 会打印完整 K（1.4 第 2 条），效应可能缩小。

### 5.7 预注册的结果解读表

| 结果 | 论文里允许的结论 |
| --- | --- |
| H3 ✓，H1 ✓，H2 ✓，H4 ✓ | 程序性知识是有效成分；知识对齐时，可执行载体在准确率上不劣于系统提示词规则且生成量更少（Pareto 占优）；同一工具通道里，执行胜过文字 |
| H3 ✓，H1 ✓，H2 ✗ | 可执行与文字在准确率上不劣，效率差异未确证 |
| H3 ✓，H1 ✓，H4 ✗ | 未证实“执行”本身优于同通道文字；a6 与 a7 的差异只作描述 |
| H1 ✗ 且 θ_75 的双侧 CI 上界 < 0 | 显著反向：系统提示词规则优于可执行工具。暂停定稿，逐条核查 a7 轨迹（是否调用、调用后是否被自己的代码覆盖） |
| H1 ✗ 且 CI 跨过 −δ | 不确定，诚实报告 CI |
| H3 ✗ | 该族的知识没有起作用，RQ2 关于载体的结论不成立，只报告描述性结果 |
| 单元方向不一致（≤ 3/6 同向） | 结论限定为“平均而言”，正文报告家族/模型异质性 |

### 5.8 可直接粘贴进预注册的英文条款草稿

> **Primary endpoint.** Pass rate (five-state scorer `pass`) under arm a7 (passive inspector + active executable tool encoding knowledge capsule K_f) versus arm a5 (passive inspector + K_f verbatim in the system prompt), estimated as the equally weighted mean over 3 task families × 2 open-weight models of within-instance paired differences on 100 frozen instances per family. Hypothesis H1: non-inferiority with margin δ = 7.5 percentage points, Wald test with instance-clustered standard error.
> **Key secondary endpoints (multiplicity-controlled).** H2 (tested only after H1 is rejected): the geometric-mean ratio of generated tokens per run (server-reported completion tokens including reasoning) a7/a5 is below 1. H3: a5 − a4 pass-rate difference > 0. H4: a7 − a6 pass-rate difference > 0, where a6 prints K_f verbatim at the end of the inspector output.
> **Multiplicity.** Graphical weighted Holm procedure (Bretz et al., 2009), initial weights H1 0.5, H3 0.2, H4 0.3, H2 0; transitions H1→H2 1; H2→H3 0.5, H2→H4 0.5; H3→H1 0.5, H3→H4 0.5; H4→H1 0.5, H4→H3 0.5; total one-sided α = 0.025 [Plan A] / 0.0125 [Plan B].
> **Analysis population.** All runs (intention-to-treat; step exhaustion, missing answers and agent-caused crashes count as failures). Infrastructure failures are rerun up to twice; residual missing pairs are excluded in the primary analysis and counted as failures in a sensitivity analysis.
> **No interim analyses.** Instances are generated deterministically from pre-registered seeds 7000–7299 after this registration is time-stamped; the manifest hash is published before the first run.

---

## 6. 执行规程（防审稿人抓漏）

- **固定执行栈**：vLLM 版本、两个模型的 HF 提交哈希与量化格式、Podman 镜像摘要、`--memory=4g`、`max_steps = 40`、观测截断参数、采样参数，全部写入预注册。
- **K、工具、pointer、题面**冻结后取 SHA-256；工具 ↔ K 追踪表作附录。
- **排程**：实例分块、块内随机臂序（5.4 第 5 条）；`rq2_runner.py` 现在的按臂分块必须改。
- **种子段与零重叠**：确认性 7000–7299；试点 8000–8099；E3 9000–9099；基准主池 1000–1999；`BURNED_REGISTRY.json` 排除断言。E3 的结果不用于挑选或调整 RQ2 家族（线程 4 已同意）；也建议 E3 的进化任务尽量避开 R、N、S 三族，免得审稿人说工具或规则是在同族上调出来的。
- **公开**：全部轨迹、工具源码、K 文本、分析脚本、偏离记录。

---

## 7. 算力与排期

| 项目 | 次数 | Qwen4-35B-A3B-FP8（144/h 实测） | Muse Glimmer 30B（稠密，按 80/h 占位，验收后实测替换） | 通道 |
| --- | ---: | ---: | ---: | --- |
| Muse Glimmer 30B 技术验收 | 24 | — | 约 0.3 h | Colab G4 |
| 试点门禁（16 实例 × 4 臂 × 3 族 × 2 模型） | 384 | 1.3 h | 2.4 h | Colab G4 |
| 确认性核心 4 臂 × 100 × 3 族 × 2 模型 | 2,400 | 8.3 h | 15 h | Colab G4 |
| 确认性锚点 3 臂 × 40 × 3 族 × 2 模型 | 720 | 2.5 h | 4.5 h | Colab G4 |
| **G4 合计** | | **约 12 h** | **约 22 h** | **约 420 CU** |
| Gemini 3.8 Flash 天花板对照（a1/a5/a6/a7 × 40 × 3） | 480 | — | — | Gemini API，约 $40–60 |

按 12.35 CU/h 折算。Muse 是稠密模型，吞吐是本表最大的不确定项；若实测高于 80/h，按比例下调。若 12-21 选方案 B、1 月 1,000 CU 被 RQ1 占满，建议 Qwen 的 RQ2 确认性部分 01-21 起跑，Muse 部分放到 2 月额度刷新后跑，不影响 5 月截稿。

| 日期 | 事项 |
| --- | --- |
| **12-13** | 打 `rq2-spec-v0` tag：冻结三族（含备选）的 K 胶囊文字、工具 CLI/输入输出/“不做”清单、O1–O6 判据（即本文 2.2、3.1–3.5 节）。必须早于 E3 12-14 开跑，避免 E3 进化产物被人工阅读后反过来影响 RQ2 的工具与规则（E3 已改用 v2_01/v2_04/v2_05，不用 v2_06，冻结约定不变） |
| 12-11 至 12-18 | 线程 2 出 R/N/S/N4 生成器规格；按冻结规格实现三个工具；线程 1 审信息对齐与题面 |
| **12-18** | 工具实现冻结（取 SHA）。此后只允许修 bug，每次修改写入 `prereg/DEVIATIONS.md`。E3 的自动指标（通过率、成本）随时可看，但 **E3 进化产物的人工阅读放到 12-18 之后** |
| 12-12 起 | CU 刷新后跑 Muse Glimmer 30B 技术验收（第 4.4 节），同时实测吞吐，替换第 7 节的 80/h 占位值 |
| 12-19 至 12-23 | 试点门禁 384 次，按 3.6 节决定是否换族、换模型 |
| 12-21 | 方案 A/B 决策（线程 4 的 E3） |
| 01-05 至 01-15 | 冻结工具、K、打分器、标注器、分析脚本；用试点数据试跑分析脚本 |
| 01-20 | 打 `prereg-v1` tag 并在外部时间戳存档 |
| 01-21 起 | 生成确认性实例，公开 manifest 哈希，先跑 Qwen，再跑第二模型 |

---

## 8. 请 Gemini 重点挑刺的地方

1. 三段 K 草案（3.1–3.3）是否完整、无歧义，有没有工具做了而 K 没写的事。
2. δ = 7.5 pp 的 M2 推导是否站得住；要不要改成 5 pp 并把每族实例加到 130（算力约 +30%）。
3. H2 用生成 token 而不用轮数或总 token，是否会被认为“挑了最好看的指标”。我们的辩护是先导三处一致和自托管成本结构，且这个选择在看确认性数据之前写死。
4. a2 锚点是否值得 240 次运行；不要的话总量回到 2,880。
5. Muse Glimmer（已定为第二模型）的厂商推荐温度是 1.0，会抬高实例内噪声（不一致率上升）；是否应该统一两模型温度，还是坚持各用厂商推荐值。
6. 图式程序的权重（H1 0.5 / H3 0.2 / H4 0.3）是否合理，H4 是否应该与 H1 同为共同主终点。

---

## 附录 A：本文用到的先导重算数字

E1（`results/e1_t1_qwen4_7arm/rq2_records.json`，百炼，N = 80）精确 McNemar：

| 对比 | 差值 | 不一致对（A 独过 / B 独过） | p |
| --- | ---: | ---: | ---: |
| a7 − a5 | +1.2 pp | 11 / 10 | 1.000 |
| a7 − a2 | +3.8 pp | 13 / 10 | 0.678 |
| a7 − a6 | +13.8 pp | 16 / 5 | 0.027 |
| a7 − a6（原生 PB05，n = 40） | +27.5 pp | 12 / 1 | 0.003 |
| a7 − a6（蜕变探针，n = 40） | 0.0 pp | 4 / 4 | 1.000 |
| a7 − a4 | +30.0 pp | 27 / 3 | < 0.0001 |
| a5 − a4 | +28.7 pp | 28 / 5 | 0.0001 |
| a6 − a4 | +16.2 pp | 21 / 8 | 0.024 |
| a6 − a5 | −12.5 pp | 9 / 19 | 0.087 |
| a5 − a2 | +2.5 pp | 14 / 12 | 0.845 |

E2c（`results/e2c_t1_v2_balanced80_qwen4_fp8`，自托管 Qwen4-FP8，N = 80）：a7 − a2 = +1.2 pp（10 / 9）；a8 − a2 = +6.2 pp（12 / 7，p = 0.36）。

## 附录 B：功效模拟脚本

文件：`power_rq2_prereg.py`（只依赖 numpy；项目共享目录 `rq2-prereg/` 下有同一份）。核心逻辑：

```python
import numpy as np
from statistics import NormalDist

PHI = np.vectorize(NormalDist().cdf)
W0 = [0.5, 0.0, 0.2, 0.3]                      # H1, H2, H3, H4
G0 = [[0, 1, 0, 0], [0, 0, .5, .5], [.5, 0, 0, .5], [.5, 0, .5, 0]]

def graph_reject(z, alpha):
    k = len(z); w = np.array(W0, float); G = np.array(G0, float)
    active = np.ones(k, bool); rej = np.zeros(k, bool); p = 1 - PHI(z)
    while True:
        cand = [j for j in range(k) if active[j] and w[j] > 0 and p[j] <= w[j] * alpha]
        if not cand:
            return rej
        j = cand[0]; rej[j] = True; active[j] = False
        w2 = w.copy(); G2 = np.zeros_like(G)
        for l in range(k):
            if not active[l]:
                continue
            w2[l] = w[l] + w[j] * G[j, l]
            for m in range(k):
                if active[m] and l != m:
                    den = 1 - G[l, j] * G[j, m]
                    G2[l, m] = (G[l, m] + G[l, j] * G[j, m]) / den if den > 1e-12 else 0.0
        w2[j] = 0.0; w, G = w2, G2

def power(alpha_one_sided, n_inst=100, delta=0.075, d75=0.0, d76=0.08, d54=0.20,
          tok_ratio=0.85, sd_lr=0.75, D75=0.35, D76=0.32, D54=0.40, deff=1.1, reps=4000, seed=7):
    n = 6 * n_inst                                   # 3 families x 2 models
    se = lambda D: np.sqrt(D * deff / n)
    rng = np.random.default_rng(seed)
    z = np.column_stack([
        (d75 + delta) / se(D75) + rng.standard_normal(reps),              # H1 NI
        -np.log(tok_ratio) / (sd_lr * np.sqrt(deff / n)) + rng.standard_normal(reps),  # H2
        d54 / se(D54) + rng.standard_normal(reps),                        # H3
        d76 / se(D76) + rng.standard_normal(reps),                        # H4
    ])
    R = np.array([graph_reject(z[i], alpha_one_sided) for i in range(reps)])
    return R.mean(0), (R[:, 0] & R[:, 1]).mean()
```

## 附录 C：模型信息来源（2026-12-10 检索）

- Muse Glimmer 30B：[Hugging Face 博客](https://huggingface.co/blog/muse-glimmer)、[vLLM 配方](https://recipes.vllm.ai/meta-models/Muse-Glimmer-30B.md)、[VentureBeat 报道](https://venturebeat.com/technology/meta-returns-to-open-source-with-muse-glimmer-an-apache-2-0-licensed-30b-parameter-ai-model-optimized-for-agents-available-now)、[RedHatAI FP8-block](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block)
- Gemma 4：[Google 博客](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)、[vLLM 配方 26B-A4B](https://recipes.vllm.ai/Google/gemma-4-26B-A4B-it.md)、[vLLM 公告](https://vllm.ai/blog/2026-04-02-gemma4)
- Nemotron 3.5 Lightning：[vLLM Day-0 公告](https://vllm.ai/blog/2026-08-10-nemotron-3-5-lightning-vllm)
- gpt-oss：[OpenAI 发布页](https://openai.com/index/introducing-gpt-oss/)
- 单卡自托管综述（交叉核对候选名单）：[DEV Community](https://dev.to/david_roberts_56add5ffe37/best-open-weight-models-for-self-hosting-on-one-gpu-in-2027-4nnk)
