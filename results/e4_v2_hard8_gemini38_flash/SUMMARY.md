### E4 V2 Hard8 Saturation Pre-Check (google/gemini-3.8-flash, max_steps=40, Podman 4GB): `google/gemini-3.8-flash`

- **Overall**: **6/8 (75.0%)** | **Saturation Gate**: `WARNING (> 70% — harden/expand V2 tasks!)` | **Avg Turns**: 36.38 | **Avg Wall**: 416.6s
- **Diagnosis States**: `{"pass": 6, "trap": 1, "no_valid_answer": 1}`

| Transfer Tier | Pass | Avg Turns | States |
|---|---:|---:|---|
| `v2_production` | 6/8 (75.0%) | 36.4 | `{"pass": 6, "trap": 1, "no_valid_answer": 1}` |

| Case | Family | Tier | City | Pass | Turns | Sec | Diagnosis Label |
|---|---|---|---|---|---:|---:|---|
| `v2_01_extensive_pop_reproj` | `V2_extensive_resamp` | `v2_production` | `vienna` | ✅ | 40 | 475.2s | `pass` |
| `v2_02_multisensor_ls_s2` | `V2_multisensor` | `v2_production` | `vienna` | ✅ | 37 | 352.5s | `pass` |
| `v2_03_directed_drive_oneway` | `V2_directed_osm` | `v2_production` | `vienna` | ✅ | 38 | 293.4s | `pass` |
| `v2_04_dirty_vector_multilayer` | `V2_dirty_vector` | `v2_production` | `vienna` | ❌ | 39 | 488.2s | `trap_drop_invalid_geoms` |
| `v2_05_netcdf_lon360_coslat` | `V2_netcdf_cf360` | `v2_production` | `europe_grid` | ✅ | 33 | 415.4s | `pass` |
| `v2_06_heterogeneous_mosaic` | `V2_hetero_mosaic` | `v2_production` | `berlin` | ❌ | 40 | 355.8s | `no_valid_answer` |
| `v2_07_gtfs_full_freq_exc` | `V2_gtfs_full` | `v2_production` | `vienna` | ✅ | 40 | 661.6s | `pass` |
| `v2_08_geoid_vertical_datum` | `V2_vertical_datum` | `v2_production` | `vienna` | ✅ | 24 | 290.4s | `pass` |
