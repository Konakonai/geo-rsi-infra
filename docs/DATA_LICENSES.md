# 数据来源与许可

许可核查日期：2026-12-10。下列数据都允许在学术和开源基准里再分发，条件是保留署名和来源说明。

## 1. 来源与许可

题目取自四个城市：维也纳、柏林、赫尔辛基、墨尔本。墨尔本在南半球，用来覆盖不同的投影带。

| 城市 / 全球图层 | 数据来源 | 许可协议 | 允许打包再分发 | 发布注意事项 |
| --- | --- | --- | :---: | --- |
| **维也纳** | Vienna Open Government Data (`data.gv.at`) | CC-BY 4.0 | 是 | 注明 `Stadt Wien – data.wien.gv.at` |
| **柏林** | Berlin Open Data (`daten.berlin.de`) & VBB GTFS | CC-BY 3.0 / DL-DE->BY-2.0 | 是 | 注明数据源及 VBB 署名 |
| **赫尔辛基** | Helsinki Region Infoshare (HRI) & HSL GTFS | CC-BY 4.0 | 是 | 注明 City of Helsinki / HSL |
| **墨尔本** | City of Melbourne Open Data & DataVic / Transport Victoria GTFS | CC-BY 4.0 | 是 | 注明 State of Victoria / City of Melbourne |
| **Sentinel-2 L2A** | ESA Copernicus（经 Microsoft Planetary Computer STAC，保留原始 DN 与 `MTD_MSIL2A.xml`） | Copernicus Open Access（免费开放） | 是 | 注明 `Contains modified Copernicus Sentinel data [Year]`；禁用已去除偏移的 Earth Search COG |
| **Landsat Collection 2** | USGS（经 Planetary Computer） | Public Domain | 是 | 注明 USGS 来源 |
| **Copernicus GLO-30 DEM** | ESA Copernicus DEM AWS COG | Copernicus DEM License | 是 | 注明 Copernicus DEM 版权声明 |
| **WorldPop Constrained 100m** | WorldPop Global Project | CC-BY 4.0 | 是 | 注明 WorldPop 论文与版本号 |
| **OpenStreetMap 路网** | OpenStreetMap Contributors | **ODbL 1.0** | 是（含 Share-Alike） | **隔离打包**：将 OSM 派生路网文件单独放在 `osm/` 子目录并附 ODbL 1.0 声明，防止 Share-Alike 传染非 OSM 资产 |
| **非地理对照（NetCDF）** | ERA5 / NOAA 开放气候样本或公开 CF-1.8 网格数据 | Copernicus / Public Domain | 是 | 保留原生 `scale_factor` / `add_offset` / `_FillValue` 属性 |

## 2. 哪些数据是真实的，哪些是合成的

每道题的元数据里有一个 `provenance` 字段，写明数据怎么来的。论文要按这个字段分开说明，不能笼统地称为“真实数据”。

| 任务族 | `provenance` | 真实部分 | 合成或改动部分 |
| --- | --- | --- | --- |
| 遥感定标 | `real+metamorphic`、`real_s2+spec_consistent_landsat` | Sentinel-2 L2A 影像 | 按官方规范改写不同处理版本的定标参数、重复景和云掩膜；Landsat 景由规范推导生成 |
| 路网 | `real` | OpenStreetMap 路网与转向限制 | 无 |
| 公交时刻 | `synthetic` | 四个城市的时区与夏令时切换日期 | 时刻表按 GTFS 规范生成 |
| 人口重采样 | `real` | WorldPop 2020 人口栅格 | 分区由程序划定，并加入无数据边带 |
| 洪水淹没 | `real_dem+synthetic_datum_buildings` | Copernicus GLO-30 高程 | 基准面偏移网格（不是官方格网）、河道中心线、水尺读数和建筑底面 |
| 水文汇流 | `synthetic_valley_with_real_dem_texture+hydro_pits` | 高程纹理来自 Copernicus GLO-30 | 谷地形状和洼地 |
| 工具不适用的遥感题 | `synthetic` | 无 | 机载传感器影像 |
| 降水去累积（先导后未入选） | `real_city_bbox+ecmwf_spec_precip` | 城市范围 | 按 ERA5 / ERA5-Land 规范生成的降水 |
| 矢量清理（先导后未入选） | `real+metamorphic` | OpenStreetMap 公园多边形 | 注入的几何错误和重叠地块 |

早期先导用的题也按同样方式标注，记录在各题的元数据里，生成代码在 [benchmarks/](../benchmarks/)。
