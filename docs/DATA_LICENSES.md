# Phase-3 数据源再分发许可审查与口径核实（Data Licensing Audit）

核查日期：2026-12-10（对应 [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) 第 1 周任务）

## 1. 锁定 4 个目标城市与数据许可结论

放弃条款相对模糊的 San Diego，正式锁定 **维也纳（训练）、柏林（训练）、赫尔辛基（留出）、墨尔本（留出，南半球 UTM 55S `EPSG:32755`）** 作为 4 个基准城市。全部数据源均允许学术与开源基准再分发（保留署名/来源说明）：

| 城市 / 全球图层 | 数据来源 | 许可协议 | 允许打包再分发 | 发布注意事项 |
| --- | --- | --- | :---: | --- |
| **维也纳（Train）** | Vienna Open Government Data (`data.gv.at`) | CC-BY 4.0 | 是 | 注明 `Stadt Wien – data.wien.gv.at` |
| **柏林（Train）** | Berlin Open Data (`daten.berlin.de`) & VBB GTFS | CC-BY 3.0 / DL-DE->BY-2.0 | 是 | 注明数据源及 VBB 署名 |
| **赫尔辛基（Held-out）** | Helsinki Region Infoshare (HRI) & HSL GTFS | CC-BY 4.0 | 是 | 注明 City of Helsinki / HSL |
| **墨尔本（Held-out）** | City of Melbourne Open Data & DataVic / Transport Victoria GTFS | CC-BY 4.0 | 是 | 注明 State of Victoria / City of Melbourne；提供南半球投影带检验 |
| **Sentinel-2 L2A** | ESA Copernicus（经 Microsoft Planetary Computer STAC，保留原始 DN 与 `MTD_MSIL2A.xml`） | Copernicus Open Access（免费开放） | 是 | 注明 `Contains modified Copernicus Sentinel data [Year]`；禁用已去除偏移的 Earth Search COG |
| **Landsat Collection 2** | USGS（经 Planetary Computer） | Public Domain | 是 | 注明 USGS 来源 |
| **Copernicus GLO-30 DEM** | ESA Copernicus DEM AWS COG | Copernicus DEM License | 是 | 注明 Copernicus DEM 版权声明 |
| **WorldPop Constrained 100m** | WorldPop Global Project | CC-BY 4.0 | 是 | 注明 WorldPop 论文与版本号 |
| **OpenStreetMap 路网** | OpenStreetMap Contributors | **ODbL 1.0** | 是（含 Share-Alike） | **隔离打包**：将 OSM 派生路网文件单独放在 `osm/` 子目录并附 ODbL 1.0 声明，防止 Share-Alike 传染非 OSM 资产 |
| **非地理对照（NetCDF）** | ERA5 / NOAA 开放气候样本或公开 CF-1.8 网格数据 | Copernicus / Public Domain | 是 | 保留原生 `scale_factor` / `add_offset` / `_FillValue` 属性 |

## 2. “58 道人工题精校子集”口径核实结果

经核查本地仓库与同级上游目录（`../gis-workflow-bench`、`../geonature-screen`、`../rsi-screen`）：
- `../gis-workflow-bench` 目前仅包含 4 个维也纳模板（`t01`、`t01b`、`t01c`、`t02`），**不存在“58 道人工题”实体集合**；
- 该数字属于早期文档合并时的历史残留口径。正式 Phase-3 基准与论文承诺**正式剔除“58 道人工题”提法**，统一以 4 城市约 150 题去剧透蜕变主池 + 16–20 题读取-vs-记忆专项蜕变探针为准。

## 3. 实例来源分层透明披露（`provenance` 字段规范）

依据审计意见（`01-fairness-audit.md` §5.9 与 `02-v2-expansion.md` §3.6），所有后审计基准清单（`manifest.json`）均强制标注 `provenance` 字段并在论文中按来源分层汇报，避免将合成/半合成要素混称“纯真实生产数据”：

| `provenance` 取值 | 含义与适用实例 |
| --- | --- |
| `real` | 全量真实开放观测/统计数据（如 `e3_pop` 4 城真实 WorldPop 2020 Constrained 100 m、真实 Copernicus GLO-30 DEM、`rq2_n` 4 城真实 OSM 路网与转向限制子图）。 |
| `real+metamorphic` | 真实底图上施加符合公开规范的受控变换（如 `e3_vec` 在 4 城真实 OSM 公园多边形上注入零面积自接触尖刺与重叠次级绿地宗地；`rq2_r` 在 4 城真实 Sentinel-2 L2A PB05 景上施加 PB03/PB05/重处理重复景/Landsat C2 受控辐射与 SCL 掩膜变换；T1 蜕变探针层）。 |
| `real_dem+synthetic_datum_buildings` | N6 `v21_floodconn` / `e3_flood`：真实 4 城 Copernicus GLO-30 30 m DEM 上配合**合成** PROJ-GTG 格式垂直基准偏移网格（`datum_to_egm2008.tif`，数值为合成平滑场，非官方 BEV/BKG/NLS/ICSM 格网）、沿真实低谷生成的河道中心线与合成情景水尺/建筑底面。 |
| `synthetic` | 纯合成规范测试网格（如 `e3_nc` / `v2_05` CF-1.8 `noleap` 日历与 0..360 经度合成气候格网；`rq2_s` 按官方 GTFS Schedule 规范与真实 IANA 四城 DST 跳变日期构造的多源/跨日/夏令时时刻表；历史归档 `v2_hard8/v2_02` 中的 S2 派生合成 Landsat 景与 `v2_08` 合成大地水准面平面）。 |
