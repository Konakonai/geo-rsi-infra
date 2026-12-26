# Licences and notices

This package combines data from several sources, so no single licence covers all of it. The column `license` in
`tasks.csv` gives the licence of each task. If you pass on any part, pass on the notices for that part too.

| Part | Licence |
| --- | --- |
| `data/road_routing.zip`, `data/vector_cleaning.zip`, `sources/openstreetmap_extracts.zip` | [ODbL 1.0](licenses/ODbL-1.0.txt) |
| `data/satellite_radiometry.zip` | [CC BY 4.0](licenses/CC-BY-4.0.txt) for our work, plus the Sentinel terms below |
| `data/flood_extent.zip`, `data/flow_accumulation.zip` | CC BY 4.0 for our work, plus the Copernicus DEM terms below |
| `data/population_resampling.zip` | CC BY 4.0, with credit to WorldPop |
| `data/transit_timetables.zip`, `data/precipitation_deaccumulation.zip`, `data/pool_manifests.zip` | CC BY 4.0 |
| `sources/other_extracts.zip` | The terms of each source below |
| `tasks.csv`, `runs.csv`, `artifacts.csv`, `croissant.json`, `README.md` | CC BY 4.0 |
| `verify.py`, `score.py`, and the code and rule texts in `artifacts/rules_and_tools.zip` | [MIT](licenses/MIT.txt) |

## OpenStreetMap

© OpenStreetMap contributors. The road networks, and the park outlines of Vienna, come from OpenStreetMap and are
available under the Open Database License. See <https://www.openstreetmap.org/copyright>. If you publish a database
adapted from them, it must use the same licence. The extracts were taken through the Overpass API on 2026-12-11.

## Sentinel-2

Contains modified Copernicus Sentinel data 2025. Use is subject to the
[Sentinel legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice), which
allows copying, changing and passing on the data, and gives no warranty. Source scenes:

- Vienna: `S2C_MSIL2A_20250628T100051_N0511_R122_T33UWP_20250628T152517`
- Berlin: `S2C_MSIL2A_20250701T101051_N0511_R022_T32UQD_20250701T152503`
- Helsinki: `S2C_MSIL2A_20250804T095051_N0511_R079_T35VLG_20250804T130806`
- Melbourne: `S2B_MSIL2A_20250305T002059_N0511_R116_T55HCU_20250305T015703`

## Copernicus DEM GLO-30

Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under
COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use
of the Copernicus WorldDEM-30.

The unchanged extracts in `sources/other_extracts.zip` are © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. By using or passing on these
parts you accept the
[licence for Copernicus DEM GLO-30](https://docs.sentinel-hub.com/api/latest/static/files/data/dem/resources/license/License-COPDEM-30.pdf)
and must bind later users to the same terms.

## WorldPop

Population counts: WorldPop, University of Southampton, constrained individual countries 2020 (100 m), CC BY 4.0,
<https://doi.org/10.5258/SOTON/WP00684>. We cut, reprojected and altered the rasters. Please cite:

> Bondarenko M., Kerr D., Sorichetta A., Tatem A. J. (2020). Census/projection-disaggregated gridded population datasets
> for 189 countries in 2020 using Built-Settlement Growth Model (BSGM) outputs. WorldPop, University of Southampton.

## Generated inputs

Transit timetables follow the GTFS Schedule reference. Landsat scenes follow the USGS Collection 2 documentation, and
precipitation follows the ECMWF documentation. They contain no data from transit agencies, USGS or ECMWF.
