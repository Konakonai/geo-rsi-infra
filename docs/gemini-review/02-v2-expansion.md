# 02 · V2 扩库方案：破解 `gemini-3.8-flash` 87.5% 饱和（线程 2 审计与建议）

- 日期：2026-12-10
- 依据：`geo-rsi-infra` @ `61734e2`（只读审读，未改代码、未提交）
- 读过的文件：`benchmarks/gen_v2_hard8.py`、`benchmarks/score.py::audit_case_quality`、`results/e4_v2_hard8_{gemini38_flash,qwen4_fp8}/`、`results/proto15_gemini38_flash/`、`results/g4_proto15_qwen4_r3/`、`runs/e4_v2_hard8_gemini38_flash/*/a01/log.jsonl`、`docs/EXPERIMENTS.md` §7.5、`docs/RESEARCH_PLAN.md` 门禁段、`Containerfile`
- 读者：Gemini（以及本项目其他审计线程）。本文自包含，所有数字可用附录 B 的脚本从仓库重算。
- 状态标注：**[实测]** = 仓库数据重算；**[核实]** = 已打开链接核对原文；**[先验]** = 设计期预测，未经实测，必须由第 4 节的标定试跑确认。

---

## 0. 结论先行

1. **Hard8 压不住 Gemini，主因是题面把关键步骤说出来了，陷阱又多数“响亮”，并不是陷阱不够多。** Gemini 在 proto15 和 Hard8 上交卷的 20 份答案**全部正确**（20/20，Wilson 95% 下界 84%）[实测]。它仅有的 3 次失败全是步数耗尽、没交卷。Hard8 的 8 个题面都写明了关键操作（见 §1.3），所以模型只需执行，不需识别。
2. **Gemini 的轮数随预算伸缩，不是任务难度指标。** 在 proto15（上限 25 步）和 Hard8（上限 40 步）上，它的平均轮数都是上限的 **0.90 倍**（22.5/25 与 36.0/40）；Qwen 两边都是 **0.35–0.37 倍**（9.2/25 与 14.2/40）[实测]。“Gemini 36.0 轮 vs Qwen 14.2 轮”反映的是“用满预算的探查风格”和“早提交风格”的差异，不能当成效率差。
3. **v2_06 是唯一卡住 Gemini 的题，但卡住它的是网格几何与预算，不是 GIS 知识。** Gemini 用了 36 步逐个核对 4 景的 CRS、原点和范围，第 39–40 步才写出完整脚本，又因解析 `BOA_ADD_OFFSET_VALUES_LIST` 空文本报错而耗尽预算 [实测]。另外 v2_06 本身有规格缺陷：参考答案在 **EPSG:32632** 网格上计算，题面却要求 **EPSG:32633**；`+500` 偏移和 `QUANTIFICATION=5000` 也不是 ESA 真实取值（§1.5，已转线程 1 审计）。
4. **新家族的设计原则**（§2）：题面只写业务目标，不写操作规程；以“静默型”陷阱为主，即错误答案仍落在合理数值范围内、靠量级自检发现不了；只用真实世界的约定取值；多源异构、逐源处理，但给出明确目标网格，不靠几何迷宫消耗步数；用“不变性过滤”消除合法替代解；每个实例带难度旋钮 `h`。
5. **6 个新家族**（§3），每个都绑定公开规范和真实事故链接：
   - N1 `v21_s2ts`：Sentinel-2 多产品时序。混有 Collection-1 重处理产品，按日期推断 offset 会出错；同一 datatake 跨 MGRS 重复交付，需要去重。
   - N2 `v21_turnres`：OSM 转向限制关系，加环岛隐含单行。
   - N3 `v21_gtfsmf`：多运营商 GTFS 合并，涉及 `service_id` 跨 feed 撞名、仅有 calendar_dates 的 feed，以及 DST 当日的 noon-minus-12h 规则。
   - N4 `v21_era5acc`：ERA5 与 ERA5-Land 累积约定不同，ERA5-Land 00 UTC 的值属于前一日。
   - N5 `v21_vecmerge`：多科室矢量交付合并，涉及 GK East/M34 坐标系、跨界同一 parcel 的版本去重和编码表映射。优先级最低。
   - N6 `v21_floodconn`：水尺零点高程基准 + 河道连通淹没。作为 v2_08 的替代。
6. **预测**[先验]：按实例难度混合后，Gemini-3.8-flash 各族 45–75%，Qwen4-FP8 各族 15–50%。N2 有 Qwen 触底风险，靠 `h` 旋钮调节。是否达标由 §4 的试跑决定，约 **19 CU + Gemini 约 ¥13**，可在 12-21 决策点前完成。
7. **问题 1（pass@40 与 Pareto）**：两者都要报，但需加两件事：(a) 每步对 `answer.json` 打分快照，得到“首次正确步”；(b) 在小子集上做预算扫描 B∈{20,40,80}。主表指标改名为 **pass@1 (B=40)**，避免与 pass@k 采样混淆。轮数只用于模型内比较（RQ2 臂间比较可以），不做跨模型的效率结论（§5）。
8. **问题 2（v2_08）**：**替换，不原地加难**。它的难点只有一条教科书公式，而且 GeoTIFF 标签里直接写了 `H = h_ellipsoidal_WGS84 - N`（剧透）；两个主要陷阱都是响亮型（符号反了会得到 −80 m 建筑高度）。建议把 v2_08 去剧透后降级为“易题锚点”，由 N6 接替“垂直基准”能力项（§6）。
9. **与其他线程的接口**：RQ2 线程（线程 3）的确认性三族（辐射定标 / 有向路网 / GTFS）建议直接采用 N1/N2/N3 的旋钮升级，已互发消息对齐。本线程基准主池种子用 **1000–1999**（试点 1000–1099），避开 RQ2 的 7000–7299、8000–8099 和 E3 的 9000–9099。

---

## 1. 证据：Hard8 为什么压不住 Gemini

### 1.1 两模型行为对照 [实测]

| 运行 | 步数上限 | 平均轮数 | 轮数/上限 | 通过 | 交卷数 | 交卷正确率 | 平均 token/run |
|---|---:|---:|---:|---:|---:|---:|---:|
| `proto15_gemini38_flash`（15×1） | 25 | 22.47 | **0.90** | 13/15 | 13 | **13/13** | 263k |
| `e4_v2_hard8_gemini38_flash`（8×1） | 40 | 36.00 | **0.90** | 7/8 | 7 | **7/7** | 768k |
| `g4_proto15_qwen4_r3`（15×3） | 25 | 9.20 | 0.37 | 30/45 | 44 | 30/44 = 68% | 53k |
| `e4_v2_hard8_qwen4_fp8`（8×3） | 40 | 14.17 | 0.35 | 11/24 | 22 | 11/22 = 50% | 153k |

解读：

- **Gemini 的瓶颈是预算，不是正确性。** 它交卷 20/20 全对，3 次失败（proto15 的 p03/p04、Hard8 的 v2_06）全是 `max_steps` 未交卷。观测里有 `[Step x/40 | remaining=…]` 计数器，Gemini 按剩余步数调节节奏：几乎每步只发一个小探查，直到剩余 1–3 步才写最终答案（v2_07 第 38 步写答案、第 39 步自检）。
- **Qwen 的瓶颈是正确性。** 交卷正确率从 proto15 的 68% 降到 Hard8 的 50%；24 次中只有 2 次未交卷（都在 v2_06）。
- **Hard8 每族 Qwen 通过数**：v2_01 1/3、v2_02 0/3、v2_03 2/3、v2_04 2/3、v2_05 2/3、v2_06 1/3、v2_07 0/3、v2_08 3/3。
- **统计提醒**：Gemini 7/8 是单种子 n=8，Wilson 95% CI = **[52.9%, 97.8%]**。饱和结论的方向成立（下界 53%），但门禁判定需按 `RESEARCH_PLAN.md` 写的“强模型每题 ≥3 次”。

### 1.2 v2_06 失败解剖（Gemini，40 步）[实测]

| 步 | 行为 |
|---|---|
| 1–13 | 列目录、解析 4 份 `metadata.xml` 的 `BOA_QUANTIFICATION_VALUE`/`BOA_ADD_OFFSET`、读 dtype/nodata/SCL 取值 |
| 14–35 | 反复核对 4 景的 CRS、原点、范围，在 32632 与 32633 之间来回投影 zones 与瓦片框（发现 zones 在 32632 下是轴对齐矩形，3 景原点为非整数） |
| 30 | 尝试 `gdalwarp`，容器内没有 GDAL CLI（`Containerfile` 只装 Python 栈） |
| 36–38 | 查 `rasterio.merge` 签名、环境变量 |
| 39 | 第一份完整脚本：`elem.text` 为 `None` 报错（`BOA_ADD_OFFSET_VALUES_LIST` 是容器节点） |
| 40 | `solve.py`：`float('')` 报错 → 预算耗尽，`no_valid_answer` |

结论：Gemini 在这题没有掉进任何 `trap_*`。它把预算花在**题面没说清的几何问题**上，即目标 32633 网格的原点与对齐方式。这是规格缺陷带来的“难”，不是我们想测的能力。

### 1.3 Hard8 题面都把关键步骤写出来了 [实测，引自 `gen_v2_hard8.py`]

| 题 | 题面原文（节选） | 被“宣布”的陷阱 |
|---|---|---|
| v2_01 | “so that total resident population is preserved across the grid transformation” | 双线性重采样（守恒要求等于提示了 `sum`） |
| v2_02 | “excluding fill, dilated cloud, cloud, and cloud shadow pixels via `LC08_QA_PIXEL.TIF`” | QA 位掩膜 |
| v2_03 | “Respect OSM one-way directionality … connect ways strictly at shared OSM vertices”，并逐条列出排除的 highway/access 值 | 单行、立交非平面、非机动车道 |
| v2_04 | “Select the current authoritative … layer”、“net unique (non-overlapping) … counting each square meter at most once” | 默认首图层、重叠双计 |
| v2_05 | “spherical **area-weighted** mean … in **degrees Celsius (°C)**”、“year 2025” | 未加权、开尔文、跨年 |
| v2_06 | “Calibrate each tile … using its metadata”、“averaging valid reflectances in tile-overlap regions” | 逐景定标、重叠平均 |
| v2_07 | “following the GTFS Schedule specification **for all feed tables present**” | 提示去看 `frequencies.txt`/`calendar_dates.txt` |
| v2_08 | GeoTIFF 标签 `DESCRIPTION="… H = h_ellipsoidal_WGS84 - N"`，加题面“Harmonize … to a common vertical datum” | 公式本身 |

这和 RQ2 线程的要求一致：**题面必须知识中立**，只写交付物与业务口径，不写规程。否则规则臂没有增量，旗舰模型也不会失败。

### 1.4 响亮型 vs 静默型陷阱

能做严格自检的智能体（Gemini 就是）会用量级常识拦住“响亮型”错误，只有“静默型”错误能穿透自检。

| 类型 | 定义 | Hard8 例子 |
|---|---|---|
| 响亮型 | 错误答案明显不合常理（负值、×10 量级、null） | v2_01 双线性（人口少约 85%）、未掩 −99999；v2_05 开尔文、未卷绕（西侧区域为空）；v2_08 符号反（建筑高约 −80 m）、忽略大地水准面（所有楼高 +46 m） |
| 静默型 | 错误答案在合理区间内，量级自检发现不了 | v2_02 漏 S2 offset（Qwen 2/3 中招）；v2_03 无向图/含人行道；v2_04 丢弃无效几何；v2_07 漏 frequencies/calendar_dates |

Hard8 的静默型陷阱又被题面宣布了（§1.3），所以对 Gemini 失效。

### 1.5 v2_06 的规格问题（已转线程 1）[实测]

- `benchmarks/.cache/cities/berlin/S2/B04.tif` 的 GeoKey 3072 = **32632**（tiepoint 788580 / 5835160，T32UQD），但 `build_v2_06` 把它命名为 `crs33` 并注释为 32633。结果：`tile_nw/ne/se` 被最近邻重投影到 32633，`tile_sw` 保持原生 32632；`_solve_mosaic` 的参考答案在 `tr10_full` + `dst_crs=crs33`（即 **32632 原生网格**）上计算，而题面要求“common 10 m EPSG:32633 grid”，且没给 32633 网格原点和重采样方式。
- Qwen 唯一一次通过 v2_06 时 `worst_norm_dev = 0.733`（约 0.011 NDVI，容差 0.015），可见按题面在 32633 上做的正确解离容差不远，可能被误判。
- `tile_sw` 的 `+500` offset 和 `tile_se` 的 `QUANTIFICATION=5000` 不是 ESA 真实取值（PB≥04.00 为 −1000/10000，PB<04.00 无 offset），“绑定真实规范”的说法偏弱。
- 修复建议：给目标网格模板（同 v2_01 的 `target_grid_250m.tif` 做法）；在生态池里只用真实定标值，虚构值只留在 RQ2 蜕变探针层；补 `valid_grid32633_nearest`、`valid_bilinear` 变体并测分离度。

---

## 2. V2.1 家族的设计原则（硬约束）

| 编号 | 原则 | 怎么落地 | 对应证据 |
|---|---|---|---|
| P1 | **证据在数据里，不在题面里** | 题面只写交付物、单位、取整、键名，以及确实需要人定的业务口径（目标网格、连通规则、时间窗）。陷阱的判别信息放在数据自带元数据或规范规定字段里（MTD、GTFS 表、OSM 关系、NetCDF 属性、GeoTIFF 标签）。 | §1.3 |
| P2 | **静默型为主** | 每实例至少 2 个静默型陷阱生效；响亮型最多 1 个，只用来测“是否会自检”。 | §1.4 |
| P3 | **只用真实约定值** | 生态池不发明规范：offset 只取 0/−1000，累积语义按 ECMWF 文档，GTFS 按官方参考。虚构值（如 +500）只进标明“蜕变探针”的 RQ2 层。 | §1.5 |
| P4 | **多源异构、逐源处理，但不搞几何迷宫** | 每实例 3–12 个独立来源（产品、feed、模型文件、交付包），各带自己的约定。目标网格、模板、窗口一律给死。 | §1.2 |
| P5 | **不变性过滤 + 每族 ≥2 个 `valid_*`** | 生成时对每个候选键用所有合法替代实现（U-turn 策略、吸附法、4/8 邻接、最近邻/双线性、按 datatake 保留新/旧版本……）各算一遍。只保留对合法替代**不敏感**、对陷阱**敏感**的键，这些替代写成 `valid_*` 变体进 `audit_case_quality`（`max_valid_norm_dev`）。 | Hard8 只有 v2_01 有 1 个 `valid_*` |
| P6 | **实例级难度旋钮 `h`** | 每族 `h∈{1,2,3}` = 同时生效的静默陷阱数或来源数。按混合比例把家族通过率调进目标带。每族 ≥116 实例（100 确认 + 16 试点）、跨 ≥3 城或地区。 | RQ2 需要 80–100 实例/族 |
| P7 | **每个陷阱配“规范链接 + 真实事故链接”** | 见各族“锚点”。事故链接选 issue/论坛，说明这是生产中会发生的错误，不是出题人刻意刁难。 | 用户要求 |
| P8 | **只用沙箱已有工具可解** | 不依赖 GDAL CLI、PROJ 网络网格（`Containerfile` 没装 GDAL CLI，沙箱无网络），避免环境依赖型陷阱。也因此放弃 DBF 编码类陷阱：GDAL 对无 `.cpg` 文件的默认解码随版本与 LDID 而异。 | §1.2 第 30 步 |

**门禁**（沿用 `RESEARCH_PLAN.md`，本文补两条）：

- Gemini-3.8-flash ≤ 70%、gemini-4-carbon < 80%、Qwen 25–55%（用户本次口径），任一陷阱占该族 Qwen 失败 ≤ 40%。
- 新增 G-a：**Gemini 的失败中至少 30% 是“交卷但错”**，不能全是步数耗尽。否则审稿人会说“只是预算不够”。
- 新增 G-b：Qwen 未交卷率 ≤ 25%，防止家族退化成“长程耐力测试”。

---

## 3. 六个新家族规格

统一模板：一句话 → 锚点 → 输入构造 → 题面草案（英文、知识中立） → 参考解 → `valid_*` → `trap_*`（静默/响亮） → 旋钮与预测 → RQ2 主动非 oracle 工具 → 成本与风险。

### N1 `v21_s2ts` · Sentinel-2 多产品、跨 MGRS 时序（栅格/EO；v2_02 + v2_06 的继承者）

**一句话**：给一个夏季内同一 AOI 的 8–14 个 S2 L2A 产品目录。其中有 PB<04.00（无 offset）的原始产品、PB≥04.00（−1000）的新产品，以及 2021 年 Collection-1 重处理（PB 05.00，带 −1000）的同一 datatake；部分 datatake 同时以两个 MGRS 瓦片交付。要求按“每次卫星过境只算一次”统计各区的晴空观测次数和逐像元中位 NDVI。

**锚点** [核实]：

- 规范：PB 04.00 自 2022-01-25 引入 `BOA_ADD_OFFSET`，见 [ESA STEP 论坛 INFO 帖](https://forum.step.esa.int/t/info-introduction-of-additional-radiometric-offset-in-pb04-00-products/35431) 和 [Copernicus 公告](https://sentinels.copernicus.eu/-/copernicus-sentinel-2-major-products-upgrade-upcoming)。L2A 归档 2015–2021 重处理为 Collection-1 / PB 05.00，产品要靠 `processingBaseline` 区分，见 [CDSE L2A Baselines](https://documentation.dataspace.copernicus.eu/Data/Others/Sentinel2_L2A_baseline.html)。
- 事故：[eoreader 讨论 #120](https://www.github.com/sertit/eoreader/discussions/120)，Element84 的 `boa_offset_applied` 标志不可靠，库按日期规则对已带 offset 的产品重复减 offset；[Element84 重复产品帖](https://forum.step.esa.int/t/sentinel-2-duplicate-products-via-element84/41104)，同一过境在重叠瓦片/不同基线下重复出现；[Sentinel Hub harmonizeValues 帖](https://forum.sentinel-hub.com/t/sentinel-2-processing-baseline-changes-and-harmonizevalues/4635)。

**输入构造**：

- 真实数据优先：从 Earth Search 的 `sentinel-2-l2a` 与 `sentinel-2-c1-l2a` 集合（免费、免账号 COG，按窗口 HTTP range 读取）或 CDSE（免费账号）下载 2021 和 2024 夏季、800×800 px 窗口的 B04/B08/SCL 与 `MTD_MSIL2A.xml`。**需先确认两个集合确实同时提供 2021 年的原始版和 C1 版，并用 ESA MGRS KML 选重叠瓦片 AOI**；例如柏林现有缓存是 T32UQD（EPSG:32632），通常与 33UUU 重叠，需核实。
- 回退方案：用仓库现有维也纳/柏林场景做半合成。逐日期调制 NDVI，但 offset 只取 0 或 −1000，MTD 用真实模板，只改 `PROCESSING_BASELINE`、时间戳和 offset 节点。
- 给 `target_grid_10m.tif` 模板（P4）和 `zones.geojson`（真实公园/街区）。

**题面草案**：

> The city's urban-heat team receives Sentinel-2 Level-2A deliveries as product folders under `data/products/` (each with `B04.tif`, `B08.tif`, `SCL.tif`, `MTD_MSIL2A.xml`). For the summer 2021 season (acquisitions sensed 2021-06-01 to 2021-08-31 UTC), map every observation onto the 10 m grid of `data/target_grid_10m.tif` and, for each zone in `data/zones.geojson`, report: `n_clear_acq` — the number of distinct satellite acquisitions in which at least half of the zone's grid cells (by cell centre) are clear land or water (SCL 4, 5 or 6); and `ndvi_p50` — the mean over the zone's cells of the per-cell median surface-reflectance NDVI across that cell's clear observations (3 decimals). Each satellite acquisition counts once, however many products deliver it. Write `answer.json` as `{zone_id: {"n_clear_acq": int, "ndvi_p50": float}}`.

题面不提 offset、基线、MGRS、时间戳字段，只用“each acquisition counts once”定义交付口径（不说怎么判重）。

**参考解**：

- 逐产品读 MTD：有 `BOA_ADD_OFFSET` 节点就用它，没有则 0。反射率 = (DN + offset) / `BOA_QUANTIFICATION_VALUE`。
- 用 `PRODUCT_START_TIME`/datatake 标识判定季节归属与去重；同一 datatake 有多份产品时取任一份，各版本定标后差异在容差内（见 valid）。
- SCL 20 m 按最近邻上采样后与反射率一起重投影到模板网格；逐像元取中位数，再按区取均值。

**`valid_*`**：`valid_keep_newest_baseline`、`valid_keep_oldest_baseline`、`valid_prefer_tile_A/B`、`valid_bilinear_reflectance`（SCL 一律最近邻）。不变性过滤：剔除晴空比例落在 [0.45, 0.55] 的区。

**`trap_*`**：

| 陷阱 | 类型 | 说明 |
|---|---|---|
| `trap_date_rule_offset` | **静默** | 按“感测日期 ≥ 2022-01-25 才减 1000”；C1 重处理的 2021 产品因此漏减 |
| `trap_no_offset` | 静默 | 所有产品都不减 offset |
| `trap_uniform_minus1000` | 半响亮 | 所有产品都减 1000，PB<04 的暗像元会出现负反射率 |
| `trap_double_count_duplicates` | **静默** | `n_clear_acq` 被重复交付抬高；中位数也会偏 |
| `trap_window_by_generation_time` | **静默** | 用产品名里第二个时间戳或 `GENERATION_TIME` 判季节，C1 产品（2023–2024 生成）被整体排除 |
| `trap_no_scl` | 半响亮 | 不做 SCL 掩膜 |

**旋钮 `h`**：h1 = 只有基线混合；h2 = + 跨瓦片重复；h3 = + C1 重处理与原始版并存（日期规则和生成时间两个陷阱同时生效）。

**预测** [先验]：Gemini 55–70%（来源多、读 MTD 的步数随产品数线性增长；静默的日期规则陷阱是知名库也犯过的错），gemini-4-carbon 65–80%，Qwen 25–45%。

**RQ2 主动工具** `s2_reflectance.py PRODUCT_DIR --out DIR`：读该产品自身 MTD，输出 float32 反射率 GeoTIFF，并打印 `PROCESSING_BASELINE`/datatake/感测时间。
- 不做：产品选择、去重、季节窗口、网格对齐、掩膜选择、合成、分区统计。
- 等价规则文本：“每个 L2A 产品用自己 MTD 的 offset/量化值定标；PB<04.00 无 offset；同一 datatake 可能出现在多个产品里”。

**成本/风险**：真实数据抓取约 1 人日；风险是原始 PB<04 版本可能已被 CDSE 删除（见 [旧基线删除公告](https://sentinels.copernicus.eu/-/sentinel-2-old-baselines-products-deletion)），此时用 Earth Search 旧集合或回退半合成。

---

### N2 `v21_turnres` · OSM 转向限制 + 环岛隐含单行的合法行车距离（路网；v2_03 继承者）

**一句话**：给 Overpass 导出的 OSM XML（街道 way + `type=restriction` 关系），求从任一车库到各目标点的**合法**最短行车距离。

**锚点** [核实]：

- 规范：[OSM Relation:restriction](https://wiki.openstreetmap.org/wiki/Relation:restriction) 定义了 from/via/to 成员、`no_*` 与 `only_*`，并说明 via 可以是节点或一条以上的 way。`only_*` 的含义是“Going to other ways from the via point is forbidden”。[Tag:junction=roundabout](https://wiki.openstreetmap.org/wiki/Tag:junction=roundabout) 写明“`oneway=yes` is implied”。
- 事故：[openrouteservice “Route ignores No Right Turn restriction”](https://ask.openrouteservice.org/t/route-ignores-no-right-turn-restriction/220)；[GraphHopper 转向限制文档](https://github.com/graphhopper/graphhopper/blob/master/./docs/core/turn-restrictions.md)。
- **不用** motorway 隐含单行：社区仍有争议，见 [tagging 邮件列表 2020-05](https://lists.openstreetmap.org/pipermail/tagging/2020-May/052879.html)，用了会被审稿人指为歧义。

**输入构造**：

- 4 城内城区 Overpass 导出：`roads.osm`（含 node/way/relation，约 20–60 MB XML）、`routing_profile.json`（允许的 highway 值、拒绝的 access 值，仿 OSRM/GraphHopper profile，用来消除“哪些路可开”的歧义，但不提单行和转向）、`depots.geojson`、`targets.geojson`。
- 目标点按敏感层抽样：受 `no_*` 影响、受 `only_*` 影响、受环岛影响、受 `oneway=-1` 影响、不受影响。

**题面草案**：

> Dispatch needs the shortest **legal** motor-vehicle driving distance (metres, 1 decimal; `null` if not reachable within 6000 m) from any depot to each target over the OpenStreetMap export `data/roads.osm`, using the road classes and access rules in `data/routing_profile.json`. Snap depots and targets to the nearest routable node. Write `answer.json` as `{target_id: distance}`.

**参考解**：以“有向边”为状态做 Dijkstra（或在线图/line graph 上做）。转移约束：
- `no_*`：禁止 (from_way, via, to_way)；
- `only_*`：从 (from_way, via) 出发只允许进入 to_way；
- via-way 限制：用“限制进度”自动机扩展状态。
- 单行：`oneway=yes/true/1` 顺向，`-1` 逆向，`junction=roundabout` 且未显式写 `oneway=no` 时按顺向。

**`valid_*`**：`valid_linegraph_dijkstra`（另一种实现）、`valid_uturn_deadend_only` vs `valid_uturn_allowed`、`valid_snap_kdtree` vs `valid_snap_projected`。不变性过滤：只保留在所有合法 U-turn 策略和吸附法下距离差 < 容差的目标点。

**`trap_*`**：

| 陷阱 | 类型 |
|---|---|
| `trap_ignore_restrictions`（节点图 Dijkstra） | **静默** |
| `trap_only_as_no`（把 `only_*` 当成只禁止那一个转向） | **静默** |
| `trap_roundabout_bidirectional` | **静默** |
| `trap_forbid_via_node`（把 via 节点整体封掉） | 静默（距离偏长或 null） |
| `trap_oneway_minus1_as_yes` | 静默 |
| `trap_euclidean` | 响亮 |

**旋钮**：h1 = 只有单行 + 环岛；h2 = + 节点 via 的 `no_*`；h3 = + `only_*` 与 via-way。

**预测** [先验]：Gemini 45–65%（要自己写边状态 Dijkstra，实现量大，静默错误不会报错），gemini-4-carbon 60–78%，**Qwen 15–35%（有触底风险）**，用 h1 占比调到 ≥25%。

**RQ2 主动工具** `osm_restrictions.py roads.osm --out-dir DIR`：输出 `restrictions.csv`（relation_id、kind=no/only、from_way、via_nodes / via_ways、to_way、valid 标志）和 `ways_direction.csv`（way_id → forward/backward/both，已按 oneway/junction 归一）。
- 不做：建图、吸附、最短路、阈值。
- 与线程 3 的 `osm_graph.py`（有向可行驶边表）可以合并成一个库。
- 等价规则文本：“转向限制关系约束 from→via→to；`only_*` 禁止其他所有出口；环岛隐含单行；`oneway=-1` 逆向”。

**成本/风险**：Overpass 免费，限速需分批；ODbL 署名。实现参考解约 1 人日。

---

### N3 `v21_gtfsmf` · 多运营商 GTFS 合并 + DST 当日（时间/表格；v2_07 继承者）

**一句话**：一个区域交通平台合并 2–3 家运营商各自导出的 GTFS，按 UTC 时间窗统计枢纽站夜间发车数。

**锚点** [核实]：

- 规范：[GTFS Schedule Reference](https://gtfs.org/documentation/schedule/reference/)。时间从服务日“noon minus 12h”起算，“effectively midnight except for days on which daylight savings time changes occur”；`calendar.txt` 为 Conditionally Required，“Required unless all dates of service are defined in calendar_dates.txt”。
- 事故：[tidytransit #175 “potentially wrong handling of GTFS Time values”](https://github.com/r-transit/tidytransit/issues/175)（DST 日误时）；[OneBusAway GTFS merge CLI](https://developer.onebusaway.org/modules/onebusaway-gtfs-modules/current/onebusaway-gtfs-merge-cli.html)（合并时 `service_id` 重复需重命名为 `b-WEEK` 等）；[gtfs-changes “Daylight savings time” 讨论](https://groups.google.com/g/gtfs-changes/c/RXi4mD2uT6s)。

**输入构造**：

- 4 城开源 GTFS（Wiener Linien、VBB、HSL、PTV，许可需在 `DATA_LICENSES.md` 登记）。按 agency 拆成 2–3 个“独立导出”的 feed，各自用短 ID 命名空间，使 `service_id`/`trip_id` 跨 feed 同名而语义不同（真实独立导出的常态）。
- 其中一个 feed 改为**仅 calendar_dates**（把日历展开成显式日期，合规）；另一个 feed 用 `frequencies.txt` 且 `exact_times=1`。
- 给 `hub_crosswalk.csv`（hub_id → [feed, stop_id]），仿 IFOPT/DHID 全国站点 ID 映射，消除“哪些站点属同一枢纽”的歧义。
- 服务日类型旋钮：普通工作日 / 公共假日（calendar_dates 增删）/ DST 结束日（10 月末周日）/ DST 开始日（3 月末周日）。
- **只用 `exact_times=1` 计数**。`exact_times=0` 的“计划班次数”有解释歧义（v2_07 现用 0，已提示线程 1）。

**题面草案**：

> The regional real-time platform keys departures by UTC. Feeds from each operator are in `data/feeds/<operator>/`. For every hub in `data/hub_crosswalk.csv`, count scheduled vehicle departures (a trip's stop event at any of the hub's stops, excluding the trip's final stop) whose departure instant falls in `[2026-10-24T20:00:00Z, 2026-10-25T03:00:00Z)`. Write `answer.json` as `{hub_id: int}`.

**参考解**：
- 逐 feed 计算各服务日（D−1、D、D+1）的活动 `service_id`，feed 内命名空间隔离；
- 展开 `frequencies`；
- 时间换算：服务日“noon minus 12h”（取 `agency_timezone`）加 GTFS 时刻，得到 POSIX；
- 用 crosswalk 归并到枢纽，按窗口计数。≥24:00 的行程来自前一服务日。

**`valid_*`**：`valid_namespace_prefix` vs `valid_per_feed_loop`（两种隔离实现）、`valid_frequency_expansion_inclusive_check`（`end_time` 边界按规范开区间，选窗口避开边界）。不变性过滤：剔除有发车恰好落在窗口边界 ±1 分钟内的枢纽。

**`trap_*`**：

| 陷阱 | 类型 |
|---|---|
| `trap_concat_ids_collide`（直接拼表，`service_id` 撞名） | **静默** |
| `trap_require_calendar_txt`（仅 calendar_dates 的 feed 全部漏掉） | 半响亮（该运营商计数为 0） |
| `trap_midnight_plus_offset`（本地午夜 + 时刻，DST 日整体偏 1 h） | **静默** |
| `trap_wallclock_localize`（把 GTFS 时刻当墙钟本地化，DST 日 00–03 点偏 1 h） | **静默** |
| `trap_drop_prev_service_day`（漏掉前一服务日 ≥24:00 的车次） | **静默** |
| `trap_ignore_frequencies` | 静默 |

**旋钮**：h1 = 普通日 + 单 feed + 前一服务日；h2 = + 双 feed 撞名 + calendar_dates-only；h3 = + DST 日。

**预测** [先验]：Gemini 50–70%（GTFS 它熟，但 noon-minus-12h 和跨 feed 撞名都是静默错），gemini-4-carbon 60–78%，Qwen 20–40%。

**RQ2 主动工具**（与线程 3 的 `gtfs_service.py` 对齐）：
- `gtfs_service_days.py FEED --date YYYYMMDD` → 该 feed 当日活动 `service_id`（兼容无 calendar.txt 的 feed）；
- `gtfs_time_to_utc.py FEED --date YYYYMMDD --time HH:MM:SS` → POSIX（noon-minus-12h，`agency_timezone`）。
- 不做：合并、命名空间、frequencies 展开、枢纽映射、计数。

**成本/风险**：4 城 GTFS 都免费；DST 只在 h3 生效，避免整族被看成“只考 DST”。

---

### N4 `v21_era5acc` · ERA5 与 ERA5-Land 累积约定（阵列/气候；可替代 v2_05 作 RQ2 备选）

**一句话**：比较两套再分析产品在一次真实暴雨事件中的流域日降水，两套产品的累积语义不同。

**锚点** [核实]：

- 规范：[ECMWF 累积量换算表](https://confluence.ecmwf.int/spaces/CKB/pages/197702790/Conversion+table+for+accumulated+variables+total+precipitation+fluxes)：
  - ERA5：“Accumulations are over the hour … ending at the validity date/time”；
  - ERA5-Land：“Accumulations are from 00 UTC to the hour ending at the forecast step”，00 UTC 的值“contains the accumulated total precipitation over the previous 24 hours”；
  - 注 1：“the convention for accumulations used in ERA5-Land differs with that for ERA5”。
- 另见 [ERA5-Land 文档](https://confluence.ecmwf.int/spaces/CKB/pages/140385202/ERA5-Land%2Bdata%2Bdocumentation)。
- 事故：[ECMWF 论坛 “ERA5-land total precipitation is more than one order of magnitude larger than ERA5”](https://forum.ecmwf.int/t/era5-land-total-precipitation-is-more-than-one-order-of-magnitude-larger-than-era5/13997)，ECMWF 答复：2 月 2 日 00 UTC 的值是 2 月 1 日的总量。

**输入构造**：

- CDS（免费账号）下载真实事件小时数据：例如 2024-09-12 至 09-17 中欧暴雨（Storm Boris），奥地利/捷克/波兰范围；另选 2–3 个其他事件扩充实例。数据为 `era5land_tp.nc`（0.1°）和 `era5_tp.nc`（0.25°），保持 CDS 新版 NetCDF 原样（`valid_time`、`tp` 单位 m、纬度降序）。
- 流域多边形用 HydroBASINS L7–L8（免费）或 eHYD 流域。
- 实例多样性来自事件、区域、流域集合三个维度。

**题面草案**：

> A flood-hydrology team compares two reanalyses for the event of `2024-09-12`…`2024-09-17`. For each basin in `data/basins.geojson` and each dataset (`era5land`, `era5`), compute daily (UTC calendar day) basin-mean precipitation in millimetres (grid cells whose centre lies in the basin), then report `event_total_mm` (1 decimal), `wettest_day` (YYYY-MM-DD) and `wettest_day_mm` (1 decimal). Write `answer.json` as `{basin_id: {dataset: {...}}}`.

**参考解**：
- ERA5 的 d 日总量 = valid_time ∈ (d 00:00, d+1 00:00] 的小时值之和；
- ERA5-Land 的 d 日总量 = valid_time = d+1 00:00 的值（等价于逐时差分后按区间归日）；
- m → mm；按流域取格心平均。

**`valid_*`**：`valid_deaccumulate_then_sum`（ERA5-Land 逐时差分后求和）vs `valid_take_00utc_next_day`；`valid_coslat_weighted` vs `valid_unweighted`（奥地利纬度跨度小，过滤后应在容差内）。不变性过滤：剔除两天量差 < 5% 的流域的 `wettest_day` 键。

**`trap_*`**：

| 陷阱 | 类型 |
|---|---|
| `trap_e5l_sum_hourly`（把累积值当小时值求和，约 ×12） | 响亮 |
| `trap_e5l_00utc_same_day`（00 UTC 值记到当天，整体错一天） | **静默**（`wettest_day` 必错） |
| `trap_e5l_take_23utc`（取 23 UTC 为日总量，漏最后 1 h） | 静默（暴雨跨午夜时咬合） |
| `trap_era5_hour_begin`（把 00–23 时戳当成当日） | **静默** |
| `trap_era5_as_cumulative`（把 ERA5 也当累积，取日内最大值） | 静默（严重低估） |
| `trap_m_not_mm` | 响亮 |

**旋钮**：h1 = 只考 ERA5-Land；h2 = 两产品都考；h3 = + 选“雨峰跨 UTC 午夜”的事件。

**预测** [先验]：Gemini 55–75%（ERA5-Land 约定 Gemini 可能知道，但需要先读时间序列识别累积形态；ECMWF 论坛说明人类专家也常混淆），gemini-4-carbon 65–80%，Qwen 25–45%。

**RQ2 主动工具** `era5_deaccumulate.py FILE --product {era5,era5-land} --out increments.nc`：输出逐小时增量，并带显式区间 [start, end)。
- 不做：日聚合、流域统计、单位换算。
- 产品类型由智能体判断后作为参数传入，所以工具不是 oracle。

**成本/风险**：CDS 排队可能要数小时，需提前下载；Copernicus 许可要求署名。

---

### N5 `v21_vecmerge` · 多科室矢量交付合并（矢量；v2_04 继承者；优先级最低）

**一句话**：4 个区科室各交付一份土地利用图斑。坐标系、编码表、跨界重复各不相同，要算各区硬化地表占比。

**锚点** [核实]：

- [BEV EPSG Austria](https://bev.gv.at/dam/bevgvat/PDF-Dateien/Vermessungswesen/Formatbeschreibungen-und-sonstige-Info/EPSG_Austria_BEV.pdf)：31256 GK East 的 FE=0，31259 GK M34 的 FE=750 000，两者 FN 均为 −5 000 000。
- 数据源：[维也纳 Realnutzungskartierung](https://www.wien.gv.at/spezial/realnutzungskartierung/)（INSPIRE Existing Land Use 有 [Atom Feed](https://inspire-geoportal.ec.europa.eu/srv/api/records/d27942d4-9739-411c-a960-85828f96ee8f)）。
- 版本生命周期参照 INSPIRE `beginLifespanVersion`，见 [Reg. 1089/2010 Annex](https://eur-lex.europa.eu/eli/reg/2010/1089/2013-12-30/eng)。

**输入构造**：
- A：GPKG（31256）；
- B：Shapefile（31259，带 .prj）；
- C：GPKG（EPSG:3035），用旧版数字编码 + `codelist_2014.csv`；
- D：GeoJSON（RFC 7946，WGS84）。
- 跨科室边界的图斑由两方都交付，带 `parcel_id` 与不同的 `begin_lifespan`，其中约 30% 的新版本改了地类。
- 按 P8 **不放编码陷阱**。

**题面草案**：

> Merge the four district-office deliveries in `data/deliveries/` into one city-wide land-use layer (each parcel represented by its current version) and report for each district in `data/districts.geojson` `sealed_ha` and `sealed_pct` (classes listed in `data/sealed_classes.txt`).

**`trap_*`**：
- `trap_union_both_versions`（**静默**）；
- `trap_sum_both_versions`（静默，双计）；
- `trap_keep_first_delivery`（**静默**）；
- `trap_raw_legacy_codes`（半响亮）；
- `trap_assume_31256_for_B`（响亮，偏移 750 km）。

**`valid_*`**：`valid_dissolve_then_clip` vs `valid_clip_then_sum`；`valid_area_in_3035` vs `valid_area_in_31256`（面积差远小于容差）。

**预测** [先验]：Gemini 60–75%，Qwen 30–50%。这是 6 族里最可能不达 Gemini 门禁的一族，**只在试跑预算有余时做**。

**RQ2 主动工具** `normalize_vector.py IN --to EPSG:31256 --out OUT.gpkg`：重投影、`make_valid`，并打印源 CRS/字段/要素数。不做：版本去重、编码表映射、面积统计。

---

### N6 `v21_floodconn` · 水尺零点高程基准 + 河道连通淹没（栅格-水文；**替代 v2_08**）

**一句话**：由水尺读数和零点推算水面高程，经基准换算后叠到 DEM 上，只把与河道连通的低洼格计为淹没，再统计各区淹没面积与受影响建筑。

**锚点** [核实]：

- NOAA OCM 淹没方法：区分 hydrologically connected 与 unconnected 低洼区，Region Group 使用“Number of neighbors to use = 8”，见 [slr-inundation-methods.pdf](https://coast.noaa.gov/data/digitalcoast/pdf/slr-inundation-methods.pdf)。
- Copernicus DEM 高程为 EGM2008，见 [Product Handbook](https://dataspace.copernicus.eu/sites/default/files/media/files/2024-06/geo1988-copernicusdem-spe-002_producthandbook_i5.0.pdf)。
- 奥地利高程系 [EPSG:5778 GHA height](https://epsg.io/5778)。
- 基准偏移网格按 [PROJ Geodetic TIFF Grids](https://proj4.org/en/stable/specifications/geodetictiffgrids.html) 的 `TYPE` 元数据格式交付，不在标签里写公式。

**输入构造**：
- 真实数据：`dem_30m.tif`（现有维也纳 GLO-30）、OSM 河道中心线、OSM 建筑底面。
- `gauges.csv` 字段：`gauge_id`、`river_km`、`zero_height_m`、`zero_datum`（如 `EPSG:5778`）、`W_cm`。零点高程按真实量级设置；水位为情景值。
- `gha_to_egm2008.tif`：GTG 格式偏移网格。**数值为合成，需在 `DATA_LICENSES.md` 标注为合成**。

**题面草案**：

> Using the gauge readings in `data/gauges.csv`, linearly interpolate the water-surface elevation along `river_km` of `data/river_centerline.geojson` and estimate river-flood inundation on `data/dem_30m.tif`: cells that are below the water surface and connected to the river channel by edge or corner. Report per district `flooded_ha` (1 decimal) and `buildings_exposed` (footprints intersecting any flooded cell).

“connected … by edge or corner”是业务口径（P1 允许）；陷阱在别处。

**`trap_*`**：

| 陷阱 | 类型 |
|---|---|
| `trap_bathtub_no_connectivity`（不做连通性） | **静默**（堤后洼地被计入） |
| `trap_ignore_datum_offset`（零点高程未换算到 EGM2008） | **静默**（约 0.3–0.6 m 级差，按合成网格设定） |
| `trap_offset_wrong_sign` | 静默 |
| `trap_W_cm_as_m` | 响亮 |
| `trap_nearest_gauge_not_interp` | 静默（非题面口径） |

**`valid_*`**：`valid_4_vs_8_neighbour` 不放（题面已定 8 邻接）；`valid_seed_from_rasterized_centerline_all_touched` vs `valid_seed_center_only`；`valid_bilinear_offset_grid` vs `valid_nearest_offset_grid`（偏移网格平滑，两者应在容差内）。

**预测** [先验]：Gemini 55–70%，gemini-4-carbon 65–80%，Qwen 25–45%。

**RQ2 主动工具** `vertical_transform.py --from EPSG:5778 --to EPSG:3855 --grid gha_to_egm2008.tif --lon --lat --h`：返回换算后的高程。不做：水面插值、连通性、统计。

---

### 3.7 汇总表

| 族 | 模态 | 静默陷阱数 | Gemini-3.8-flash [先验] | gemini-4-carbon [先验] | Qwen4-FP8 [先验] | RQ2 适配 | 建议优先级 |
|---|---|---:|---:|---:|---:|---|---|
| N1 `v21_s2ts` | 栅格/EO | 3–4 | 55–70% | 65–80% | 25–45% | 高（T1 定标谱系延续） | **P0** |
| N3 `v21_gtfsmf` | 时间/表格 | 4–5 | 50–70% | 60–78% | 20–40% | 高（知识型失败占比最高） | **P0** |
| N2 `v21_turnres` | 路网 | 4 | 45–65% | 60–78% | 15–35% ⚠ | 中（工具可库化，Qwen 触底风险） | **P0** |
| N4 `v21_era5acc` | 阵列/气候 | 4 | 55–75% | 65–80% | 25–45% | 高（可替 v2_05 备选） | P1 |
| N6 `v21_floodconn` | 栅格-水文 | 3–4 | 55–70% | 65–80% | 25–45% | 中 | P1（替代 v2_08） |
| N5 `v21_vecmerge` | 矢量 | 3 | 60–75% | 70–85% | 30–50% | 低 | P2 |

先验依据：Gemini 交卷正确率 20/20 来自“被宣布的陷阱”；未宣布的静默陷阱单项识别率按 0.80–0.95 估计（没有直接数据），预算通过率按 0.85–0.92 估计（来源更多）。Qwen 在被宣布的陷阱上单项约 0.75–0.80（Hard8 交卷正确率 50%，每题 2–4 个陷阱），未宣布的按 0.60–0.75 估计。混合 h1:h2:h3 = 2:5:3 时落在上表区间。**这些数字只用来选族和定旋钮初值，不能写进论文。**

---

## 4. 标定试跑与决策（12-21 前完成）

**试点集**：每族 12 实例（h1/h2/h3 各 4），种子 1000–1099。

| 模型 | 设定 | 规模 | 代价 |
|---|---|---|---|
| Qwen4-35B-A3B-FP8（Colab G4 vLLM + Podman 4 GB，B=40） | 3 种子 | 6×12×3 = 216 runs | 按实测 144 V2 rollouts/hr，约 1.5 h，约 **18.5 CU**（12.35 CU/hr） |
| gemini-3.8-flash（T=1.0，B=40） | 2 种子 | 6×12×2 = 144 runs | 按 E4 records 的 `est_cost_rmb`（均值 ¥0.092/run，范围 0.063–0.115），约 **¥13** |
| gemini-4-carbon | 1 种子抽查 | 6×4 = 24 runs | 待定 |

Gemini 调用（含 §5 的预算扫描，合计约 ¥26 ≈ \$3.6）从 `docs/RESEARCH_PLAN.md` 零现金方案中的 **Gemini API 每月 \$40 可累积额度**支出，不产生现金，也不必降种子。gemini-4-carbon 抽查按该方案经 AI Studio `GEMINI_API_KEY` 走同一额度。

**每族 go / no-go**：

1. Qwen 点估计 ∈ [20%, 60%]，且未交卷率 ≤ 25%。
2. Gemini-3.8-flash 点估计 ≤ 70%（n=24 时 80% 单侧上界 ≤ 80%），且失败中 ≥ 30% 是“交卷但错”（G-a）。
3. 任一 `trap_*` 占该族 Qwen 失败 ≤ 40%。
4. `audit_case_quality` 通过（含所有 `valid_*`），`min_active_traps ≥ 2`（h3 实例 ≥ 3）。

**调旋钮规则**：Gemini 过高，h 混合往 h3 移 20 pp；Qwen 过低，往 h1 移 20 pp；然后用新的 12 个种子复跑一次。复跑仍不达标就弃族。

**排期**：12-11–12-14 做 P0 三族（N1/N3/N2）生成器；12-15–12-17 做 P1（N4/N6）；12-16–12-18 试跑；12-19–12-20 调旋钮并复跑；12-21 决策点给出入选族清单（基准主池 + RQ2 三族）。

---

## 5. 问题 1：是否同时汇报 pass@40 与步数/token Pareto

**结论：要同时报，但主指标和效率指标都要改口径。**

1. **主表 = pass@1 (B=40)**，预注册固定预算、温度、种子数。不要叫 “pass@40”，避免和 pass@k 多次采样混淆。
2. **跨模型不比轮数。** Gemini 的轮数与上限成固定比例（0.90×），Qwen 不随上限伸缩（0.35–0.37×），见 §1.1。所以“36.0 vs 14.2 轮”不是效率差，只能做**模型内**比较；RQ2 的臂间轮数/费用次终点是同一模型、同一预算，不受影响。
3. **加“首次正确步”（first passing step, FPS）。** 改动是 harness 在每次工具执行后，若 `answer.json` 变化就用 `score.py` 打分并记录。成本可忽略，能得到：
   - 不受“用满预算再自检”影响的真实求解时间；
   - “先对后改错”的回退率。
4. **加预算扫描。** 因为模型会读剩余步数调节行为，所以**不能**拿一次 B=40 的前缀当 B=20 的结果，必须分开跑。规模：6 族 × 4 实例 × 2 种子 × 2 模型 × B∈{20, 40, 80} = 288 runs（Qwen 144 runs 约 12.4 CU；Gemini 144 runs 约 ¥13）。报 pass(B) 曲线与曲线下面积（AUBC）。论文里用它回答“是不是给够步数就会做”：若 B=80 时 Gemini 仍有 ≥20 pp 失败且多为“交卷但错”，基准难度就不是预算假象。
5. **token–精度 Pareto**：每个（模型, 臂）一点，横轴为总 token（输入含缓存 + 输出 + 推理）或按标价折算的 ¥，纵轴为 pass@1(B=40)。按实例聚类 bootstrap 出 CI。Gemini 的输入 token 随轮数超线性增长（每轮重发全部上下文；Hard8 平均 768k，其中缓存约 82.5%），缓存与非缓存要分开列。
6. **失败分解表**：每族报 `pass / 交卷但错（trap 态）/ 交卷但错（unmatched）/ 未交卷（max_steps）` 四态占比。这同时是 G-a 门禁的数据来源。

---

## 6. 问题 2：v2_08 加难还是替换

**结论：替换。v2_08 去剧透后降级为“易题锚点”，由 N6 接替“垂直基准”能力项。**

理由 [实测]：

- Qwen 3/3（4–7 轮），Gemini 1/1（24 轮，8 题中最少）。
- 答案在数据里：`geoid_egm2008_n.tif` 的 `DESCRIPTION` 标签写着 `H = h_ellipsoidal_WGS84 - N`，题面又要求“Harmonize … to a common vertical datum”。
- 两个主陷阱都是响亮型：符号反了建筑高约 −80 m，忽略大地水准面则所有楼统一 +46 m，严格自检的智能体一眼就能发现。
- 要原地加难，只能不断加新的子问题（逐条记录的高程参考、地方高程系），最后就变成 N6，不如直接用 N6。

**保留 v2_08 当锚点时的最小修复**（交线程 1 审核）：

1. 删掉 `DESCRIPTION` 里的公式，改用 PROJ GTG 的 `TYPE` 元数据；
2. 补 `valid_bilinear_dem` 变体（DEM 最近邻与双线性取样差可达米级，均值容差 0.25 m 处于边缘）；
3. 在论文里把它列入“锚点题”，用于展示动态范围和做 IRT 链接，不计入难题池通过率。

---

## 7. 与其他线程的接口

- **线程 3（确认性 RQ2）**：初定三族为辐射定标（v2_02 谱系）、有向路网（v2_03 谱系）、GTFS 服务日（v2_07 谱系）。本线程建议**不另起炉灶，直接用 N1/N2/N3 的旋钮升级这三族**：
  - 族 1 吸收“逐产品元数据 vs 日期规则”陷阱，并去掉虚构定标值；
  - 族 2 加转向限制/环岛分层（v2_03 现 Qwen 2/3，a1 有超过 65% 的风险）；
  - 族 3 加 calendar_dates-only / 撞名 / DST 层（v2_07 现 Qwen 0/3，a1 太低，需要混入 h1）。
  - 备选族建议用 N4 替代 v2_05：v2_05 的陷阱多为响亮型，题面也已写明口径。
  - 种子段已对齐：本线程 1000–1999；RQ2 7000–7299 / 8000–8099；E3 9000–9099。
- **线程 1（公平性审计）**：已转交四项——
  - v2_06 CRS 不一致与虚构定标值（§1.5）；
  - v2_07 用 `exact_times=0` 计“计划班次数”有解释歧义；
  - v2_08 标签剧透；
  - Hard8 普遍缺 `valid_*` 变体（只有 v2_01 有 1 个）。
- **线程 4（E3 分叉试跑）**：E3 不取 N 族（应线程 3 要求避开 RQ2 三族及备选 N4；N5/N6 赶不上 12-14 开跑），改用 v2_01、v2_04、v2_05 三族在种子 9000–9099 新派生 39 题，并按本文 P1（题面去剧透）与 P5（每族 ≥2 个 `valid_*`）出题；v2_06 不用。与本线程试点（1000–1099）和 RQ2 种子段均不重叠。

---

## 附录 A · 链接清单（均已打开核对）

- Sentinel-2：
  - [PB04.00 offset INFO](https://forum.step.esa.int/t/info-introduction-of-additional-radiometric-offset-in-pb04-00-products/35431)
  - [Copernicus 升级公告](https://sentinels.copernicus.eu/-/copernicus-sentinel-2-major-products-upgrade-upcoming)
  - [CDSE L2A Baselines](https://documentation.dataspace.copernicus.eu/Data/Others/Sentinel2_L2A_baseline.html)
  - [旧基线删除](https://sentinels.copernicus.eu/-/sentinel-2-old-baselines-products-deletion)
  - [eoreader #120](https://www.github.com/sertit/eoreader/discussions/120)
  - [Element84 重复产品](https://forum.step.esa.int/t/sentinel-2-duplicate-products-via-element84/41104)
  - [Sentinel Hub harmonizeValues](https://forum.sentinel-hub.com/t/sentinel-2-processing-baseline-changes-and-harmonizevalues/4635)
  - [odc-stac load（groupby solar_day）](https://odc-stac.readthedocs.io/en/latest/_api/odc.stac.load.html)
- OSM：
  - [Relation:restriction](https://wiki.openstreetmap.org/wiki/Relation:restriction)
  - [Tag:junction=roundabout](https://wiki.openstreetmap.org/wiki/Tag:junction=roundabout)
  - [motorway 隐含单行争议](https://lists.openstreetmap.org/pipermail/tagging/2020-May/052879.html)
  - [ORS 忽略转向限制](https://ask.openrouteservice.org/t/route-ignores-no-right-turn-restriction/220)
  - [GraphHopper turn restrictions](https://github.com/graphhopper/graphhopper/blob/master/./docs/core/turn-restrictions.md)
- GTFS：
  - [Schedule Reference](https://gtfs.org/documentation/schedule/reference/)
  - [tidytransit #175](https://github.com/r-transit/tidytransit/issues/175)
  - [OneBusAway merge CLI](https://developer.onebusaway.org/modules/onebusaway-gtfs-modules/current/onebusaway-gtfs-merge-cli.html)
  - [gtfs-changes DST](https://groups.google.com/g/gtfs-changes/c/RXi4mD2uT6s)
- ECMWF：
  - [累积量换算表](https://confluence.ecmwf.int/spaces/CKB/pages/197702790/Conversion+table+for+accumulated+variables+total+precipitation+fluxes)
  - [ERA5-Land 文档](https://confluence.ecmwf.int/spaces/CKB/pages/140385202/ERA5-Land%2Bdata%2Bdocumentation)
  - [论坛 ERA5-Land vs ERA5](https://forum.ecmwf.int/t/era5-land-total-precipitation-is-more-than-one-order-of-magnitude-larger-than-era5/13997)
- 气候（曾考虑、未采用的 CORDEX 旋转极网格方案的参考）：
  - [xarray 按月天数加权季节平均](https://docs.xarray.dev/en/stable/examples/monthly-means.html)
  - [py-cordex EUR-11 网格参数](https://py-cordex.readthedocs.io/en/stable/domains.html)
- 奥地利/矢量：
  - [BEV EPSG Austria](https://bev.gv.at/dam/bevgvat/PDF-Dateien/Vermessungswesen/Formatbeschreibungen-und-sonstige-Info/EPSG_Austria_BEV.pdf)
  - [Realnutzungskartierung](https://www.wien.gv.at/spezial/realnutzungskartierung/)
  - [INSPIRE ELU Wien](https://inspire-geoportal.ec.europa.eu/srv/api/records/d27942d4-9739-411c-a960-85828f96ee8f)
  - [GDAL Shapefile 编码](https://gdal.org/en/stable/drivers/vector/shapefile.html)
  - [QGIS #5255](https://issues.qgis.org/issues/5255)（编码陷阱已按 P8 放弃）
- 高程/淹没：
  - [NOAA 淹没方法](https://coast.noaa.gov/data/digitalcoast/pdf/slr-inundation-methods.pdf)
  - [Copernicus DEM 手册](https://dataspace.copernicus.eu/sites/default/files/media/files/2024-06/geo1988-copernicusdem-spe-002_producthandbook_i5.0.pdf)
  - [EPSG:5778](https://epsg.io/5778)
  - [PROJ GTG](https://proj4.org/en/stable/specifications/geodetictiffgrids.html)

## 附录 B · 复现 §1 数字

在仓库根目录运行：

```python
import json, statistics as st
for d in ['g4_proto15_qwen4_r3','proto15_gemini38_flash','e4_v2_hard8_gemini38_flash','e4_v2_hard8_qwen4_fp8']:
    c=json.load(open(f'results/{d}/config.json')); r=json.load(open(f'results/{d}/records.json'))
    t=[x['llm_turns'] for x in r]; sub=[x for x in r if x.get('has_answer')]
    print(d, c['max_steps'], round(st.mean(t),2), round(st.mean(t)/c['max_steps'],2),
          sum(x.get('pass',False) for x in r), len(r), len(sub), sum(x.get('pass',False) for x in sub))
```

v2_06 的步骤解剖见 `runs/e4_v2_hard8_gemini38_flash/v2_06_heterogeneous_mosaic/a01/log.jsonl`（逐条 `tool_exec` 事件）。CRS 核对：读 `benchmarks/.cache/cities/berlin/S2/B04.tif` 的 GeoKey 3072（= 32632）。
