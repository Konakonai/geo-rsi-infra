# 数据来源与许可

许可核查日期：2026-12-26。本文只覆盖正式题目和新任务族筛选题，也就是[公开题库包](../release/README.md)里的 888 道题。这些来源都允许再分发，条件是带上各自的声明。发布时使用的完整声明在 [release/templates/LICENSE.md](../release/templates/LICENSE.md)。

## 1. 来源与许可

题目取自四个城市：维也纳、柏林、赫尔辛基、墨尔本。墨尔本在南半球，用来覆盖不同的投影带。

| 数据来源 | 用在 | 许可协议 | 发布时必须做的 |
| --- | --- | --- | --- |
| **Sentinel-2 L2A**（经 Microsoft Planetary Computer，2025 年四景） | 遥感定标 | [Sentinel 数据法律声明](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) | 注明 `Contains modified Copernicus Sentinel data 2025`，并让使用者看到该声明 |
| **Copernicus DEM GLO-30** | 洪水淹没、水文汇流 | [Copernicus WorldDEM-30 许可](https://docs.sentinel-hub.com/api/latest/static/files/data/dem/resources/license/License-COPDEM-30.pdf) | 原样附上 DLR 和 Airbus 的版权声明与免责声明，并要求再使用者遵守同样条款 |
| **WorldPop 2020 constrained 100 m** | 人口重采样 | CC BY 4.0 | 引用 `10.5258/SOTON/WP00684`，说明做过裁剪和改动 |
| **OpenStreetMap**（Overpass，2026-12-11） | 路网；矢量清理的维也纳部分 | **ODbL 1.0**（相同方式共享） | 注明 `© OpenStreetMap contributors`，附 ODbL 全文，与其他数据分开打包 |

公交时刻、Landsat 景、机载影像和降水都是按官方规范生成的，没有使用公交公司、USGS 或 ECMWF 的数据。这些题和我们自己写的题面、参考答案、运行记录用 CC BY 4.0 发布，代码、规则文字和工具用 MIT。

早期探索用过的其他数据（例如维也纳开放数据）不在题库包里，这里不列。

## 2. 哪些数据是真实的，哪些是合成的

每道题的元数据里有一个 `provenance` 字段，写明数据怎么来的。论文要按这个字段分开说明，不能笼统地称为“真实数据”。

| 任务族 | `provenance` | 真实部分 | 合成或改动部分 |
| --- | --- | --- | --- |
| 遥感定标 | `real+metamorphic`、`real_s2+spec_consistent_landsat` | Sentinel-2 L2A 影像 | 按官方规范改写不同处理版本的定标参数、重复景和云掩膜；Landsat 景由规范推导生成 |
| 路网 | `real` | OpenStreetMap 路网与转向限制 | 没有合成数据；`h1` 题删去了转向限制 |
| 公交时刻 | `synthetic` | 四个城市的时区与夏令时切换日期 | 时刻表按 GTFS 规范生成 |
| 人口重采样 | `real` | WorldPop 2020 人口栅格 | 分区由程序划定，并加入无数据边带 |
| 洪水淹没 | `real_dem+synthetic_datum_buildings` | Copernicus GLO-30 高程 | 基准面偏移网格（不是官方格网）、河道中心线、水尺读数和建筑底面 |
| 水文汇流 | `synthetic_valley_with_real_dem_texture+hydro_pits` | 高程纹理来自 Copernicus GLO-30 | 谷地形状和洼地 |
| 工具不适用的遥感题 | `synthetic` | 无 | 机载传感器影像 |
| 降水去累积（先导后未入选） | `real_city_bbox+ecmwf_spec_precip` | 城市范围 | 按 ERA5 / ERA5-Land 规范生成的降水 |
| 矢量清理（先导后未入选） | `real+metamorphic` | 只有维也纳用 OpenStreetMap 公园多边形 | 柏林、赫尔辛基和墨尔本的地块是程序生成的网格；四个城市都注入了几何错误和重叠地块 |

早期先导用的题也按同样方式标注，记录在各题的元数据里，生成代码在 [benchmarks/](../benchmarks/)。
