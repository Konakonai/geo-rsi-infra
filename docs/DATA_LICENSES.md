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
