### E2b/E4 V2 Hard8 Open-Weight Calibration (Qwen/Qwen4-35B-A3B-FP8, 8x3=24, max_steps=40, Podman 4GB): `qwen4-35b-a3b`

- **Overall**: **11/24 (45.8%)** | **Saturation Gate**: `PASS (<= 70% non-saturated)` | **Avg Turns**: 14.17 | **Avg Wall**: 141.7s
- **Diagnosis States**: `{"near_miss": 1, "unmatched": 7, "pass": 11, "trap": 3, "no_valid_answer": 2}`

| Transfer Tier | Pass | Avg Turns | States |
|---|---:|---:|---|
| `v2_production` | 11/24 (45.8%) | 14.2 | `{"near_miss": 1, "unmatched": 7, "pass": 11, "trap": 3, "no_valid_answer": 2}` |

| Case | Family | Tier | City | Pass | Turns | Sec | Diagnosis Label |
|---|---|---|---|---|---:|---:|---|
| `v2_01_extensive_pop_reproj` | `V2_extensive_resamp` | `v2_production` | `vienna` | ❌ | 19 | 154.4s | `near_miss` |
| `v2_01_extensive_pop_reproj` | `V2_extensive_resamp` | `v2_production` | `vienna` | ❌ | 40 | 423.3s | `unmatched` |
| `v2_01_extensive_pop_reproj` | `V2_extensive_resamp` | `v2_production` | `vienna` | ✅ | 21 | 192.3s | `pass` |
| `v2_02_multisensor_ls_s2` | `V2_multisensor` | `v2_production` | `vienna` | ❌ | 7 | 73.5s | `trap_ignore_s2_offset` |
| `v2_02_multisensor_ls_s2` | `V2_multisensor` | `v2_production` | `vienna` | ❌ | 40 | 593.9s | `unmatched` |
| `v2_02_multisensor_ls_s2` | `V2_multisensor` | `v2_production` | `vienna` | ❌ | 8 | 90.3s | `trap_ignore_s2_offset` |
| `v2_03_directed_drive_oneway` | `V2_directed_osm` | `v2_production` | `vienna` | ✅ | 7 | 59.5s | `pass` |
| `v2_03_directed_drive_oneway` | `V2_directed_osm` | `v2_production` | `vienna` | ✅ | 5 | 52.6s | `pass` |
| `v2_03_directed_drive_oneway` | `V2_directed_osm` | `v2_production` | `vienna` | ❌ | 8 | 80.6s | `unmatched` |
| `v2_04_dirty_vector_multilayer` | `V2_dirty_vector` | `v2_production` | `vienna` | ❌ | 8 | 41.8s | `unmatched` |
| `v2_04_dirty_vector_multilayer` | `V2_dirty_vector` | `v2_production` | `vienna` | ✅ | 8 | 34.2s | `pass` |
| `v2_04_dirty_vector_multilayer` | `V2_dirty_vector` | `v2_production` | `vienna` | ✅ | 7 | 44.2s | `pass` |
| `v2_05_netcdf_lon360_coslat` | `V2_netcdf_cf360` | `v2_production` | `europe_grid` | ✅ | 6 | 37.3s | `pass` |
| `v2_05_netcdf_lon360_coslat` | `V2_netcdf_cf360` | `v2_production` | `europe_grid` | ❌ | 6 | 30.5s | `unmatched` |
| `v2_05_netcdf_lon360_coslat` | `V2_netcdf_cf360` | `v2_production` | `europe_grid` | ✅ | 8 | 38.0s | `pass` |
| `v2_06_heterogeneous_mosaic` | `V2_hetero_mosaic` | `v2_production` | `berlin` | ✅ | 13 | 121.0s | `pass` |
| `v2_06_heterogeneous_mosaic` | `V2_hetero_mosaic` | `v2_production` | `berlin` | ❌ | 40 | 373.9s | `no_valid_answer` |
| `v2_06_heterogeneous_mosaic` | `V2_hetero_mosaic` | `v2_production` | `berlin` | ❌ | 40 | 340.1s | `no_valid_answer` |
| `v2_07_gtfs_full_freq_exc` | `V2_gtfs_full` | `v2_production` | `vienna` | ❌ | 13 | 84.6s | `unmatched` |
| `v2_07_gtfs_full_freq_exc` | `V2_gtfs_full` | `v2_production` | `vienna` | ❌ | 8 | 208.2s | `unmatched` |
| `v2_07_gtfs_full_freq_exc` | `V2_gtfs_full` | `v2_production` | `vienna` | ❌ | 13 | 220.9s | `trap_ignore_frequencies` |
| `v2_08_geoid_vertical_datum` | `V2_vertical_datum` | `v2_production` | `vienna` | ✅ | 4 | 33.0s | `pass` |
| `v2_08_geoid_vertical_datum` | `V2_vertical_datum` | `v2_production` | `vienna` | ✅ | 7 | 47.6s | `pass` |
| `v2_08_geoid_vertical_datum` | `V2_vertical_datum` | `v2_production` | `vienna` | ✅ | 4 | 24.9s | `pass` |
