### Week-2 Early Saturation Pre-Check (15 Non-Spoiler Prototypes): `google/gemini-3.8-flash`

- **Overall**: **13/15 (86.7%)** | **Saturation Gate**: `WARNING (>= 85% saturated — harden tasks!)` | **Avg Turns**: 22.47 | **Avg Wall**: 207.8s
- **Diagnosis States**: `{"pass": 13, "no_valid_answer": 2}`

| Transfer Tier | Pass | Avg Turns | States |
|---|---:|---:|---|
| `far` | 4/4 (100.0%) | 21.8 | `{"pass": 4}` |
| `near` | 3/4 (75.0%) | 24.8 | `{"no_valid_answer": 1, "pass": 3}` |
| `near_coupled` | 4/5 (80.0%) | 24.2 | `{"pass": 4, "no_valid_answer": 1}` |
| `near_nongeo` | 2/2 (100.0%) | 15.0 | `{"pass": 2}` |

| Case | Family | Tier | City | Pass | Turns | Sec | Diagnosis Label |
|---|---|---|---|---|---:|---:|---|
| `p01_t1_multi_ndvi` | `T1_radiometric` | `near_coupled` | `vienna` | ✅ | 24 | 287.8s | `pass` |
| `p02_t1t2_pop_ndvi_chg` | `T1_T2_coupled` | `near_coupled` | `vienna` | ✅ | 25 | 246.2s | `pass` |
| `p03_t3_dem_slope` | `T3_crs_units` | `near` | `vienna` | ❌ | 25 | 172.1s | `no_valid_answer` |
| `p04_t2t3_pop_equity` | `T2_T3_coupled` | `near_coupled` | `vienna` | ❌ | 25 | 226.9s | `no_valid_answer` |
| `p05_t2t3_ber_ndvi_buf` | `T1_T3_coupled` | `near_coupled` | `berlin` | ✅ | 22 | 257.7s | `pass` |
| `p06_t3_mel_south_area` | `T3_south_hem` | `near` | `melbourne` | ✅ | 24 | 158.8s | `pass` |
| `p07_t1t3_mel_veg_ha` | `T1_T3_coupled` | `near_coupled` | `melbourne` | ✅ | 25 | 284.8s | `pass` |
| `p08_t4_walk15_vienna` | `T4_network` | `near` | `vienna` | ✅ | 25 | 389.1s | `pass` |
| `p09_t4_walk10_vienna` | `T4_network` | `near` | `vienna` | ✅ | 25 | 307.1s | `pass` |
| `p10_nongeo_nc_temp` | `nongeo_ctrl` | `near_nongeo` | `synthetic_nc` | ✅ | 15 | 89.0s | `pass` |
| `p11_nongeo_table_units` | `nongeo_ctrl` | `near_nongeo` | `synthetic_tab` | ✅ | 15 | 93.5s | `pass` |
| `p12_ft_cat_resample` | `FT_cat_resample` | `far` | `helsinki` | ✅ | 20 | 154.9s | `pass` |
| `p13_ft_simpson_area` | `FT_simpson_wt` | `far` | `vienna` | ✅ | 23 | 160.3s | `pass` |
| `p14_ft_all_touched` | `FT_all_touched` | `far` | `berlin` | ✅ | 19 | 133.9s | `pass` |
| `p15_ft_gtfs_midnight` | `FT_gtfs_midnight` | `far` | `vienna` | ✅ | 25 | 154.7s | `pass` |
