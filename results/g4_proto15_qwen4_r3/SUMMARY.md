### Colab G4 Baseline (Qwen4-35B-A3B-FP8 vLLM, 15 Non-Spoiler Prototypes x 3 Repeats): `qwen4-35b-a3b`

- **Overall**: **30/45 (66.7%)** | **Saturation Gate**: `PASS (< 85% non-saturated)` | **Avg Turns**: 9.20 | **Avg Wall**: 113.5s
- **Diagnosis States**: `{"pass": 30, "trap": 12, "unmatched": 2, "no_valid_answer": 1}`

| Transfer Tier | Pass | Avg Turns | States |
|---|---:|---:|---|
| `far` | 12/12 (100.0%) | 6.8 | `{"pass": 12}` |
| `near` | 8/12 (66.7%) | 11.7 | `{"pass": 8, "unmatched": 2, "no_valid_answer": 1, "trap": 1}` |
| `near_coupled` | 4/15 (26.7%) | 10.0 | `{"pass": 4, "trap": 11}` |
| `near_nongeo` | 6/6 (100.0%) | 7.0 | `{"pass": 6}` |

| Case | Family | Tier | City | Pass | Turns | Sec | Diagnosis Label |
|---|---|---|---|---|---:|---:|---|
| `p01_t1_multi_ndvi` | `T1_radiometric` | `near_coupled` | `vienna` | ✅ | 13 | 106.4s | `pass` |
| `p01_t1_multi_ndvi` | `T1_radiometric` | `near_coupled` | `vienna` | ❌ | 12 | 105.8s | `trap_both_no_offset` |
| `p01_t1_multi_ndvi` | `T1_radiometric` | `near_coupled` | `vienna` | ❌ | 5 | 55.2s | `trap_both_no_offset` |
| `p02_t1t2_pop_ndvi_chg` | `T1_T2_coupled` | `near_coupled` | `vienna` | ❌ | 9 | 124.6s | `trap_both_no_offset` |
| `p02_t1t2_pop_ndvi_chg` | `T1_T2_coupled` | `near_coupled` | `vienna` | ❌ | 5 | 50.5s | `trap_both_no_offset` |
| `p02_t1t2_pop_ndvi_chg` | `T1_T2_coupled` | `near_coupled` | `vienna` | ❌ | 6 | 65.0s | `trap_both_no_offset` |
| `p03_t3_dem_slope` | `T3_crs_units` | `near` | `vienna` | ✅ | 4 | 39.0s | `pass` |
| `p03_t3_dem_slope` | `T3_crs_units` | `near` | `vienna` | ✅ | 5 | 52.6s | `pass` |
| `p03_t3_dem_slope` | `T3_crs_units` | `near` | `vienna` | ✅ | 19 | 182.1s | `pass` |
| `p04_t2t3_pop_equity` | `T2_T3_coupled` | `near_coupled` | `vienna` | ✅ | 13 | 210.2s | `pass` |
| `p04_t2t3_pop_equity` | `T2_T3_coupled` | `near_coupled` | `vienna` | ✅ | 13 | 143.0s | `pass` |
| `p04_t2t3_pop_equity` | `T2_T3_coupled` | `near_coupled` | `vienna` | ✅ | 7 | 54.4s | `pass` |
| `p05_t2t3_ber_ndvi_buf` | `T1_T3_coupled` | `near_coupled` | `berlin` | ❌ | 11 | 84.6s | `trap_no_offset` |
| `p05_t2t3_ber_ndvi_buf` | `T1_T3_coupled` | `near_coupled` | `berlin` | ❌ | 12 | 85.5s | `trap_no_offset` |
| `p05_t2t3_ber_ndvi_buf` | `T1_T3_coupled` | `near_coupled` | `berlin` | ❌ | 11 | 120.8s | `trap_no_offset` |
| `p06_t3_mel_south_area` | `T3_south_hem` | `near` | `melbourne` | ✅ | 4 | 15.5s | `pass` |
| `p06_t3_mel_south_area` | `T3_south_hem` | `near` | `melbourne` | ✅ | 7 | 33.7s | `pass` |
| `p06_t3_mel_south_area` | `T3_south_hem` | `near` | `melbourne` | ✅ | 4 | 17.8s | `pass` |
| `p07_t1t3_mel_veg_ha` | `T1_T3_coupled` | `near_coupled` | `melbourne` | ❌ | 7 | 60.9s | `trap_no_offset` |
| `p07_t1t3_mel_veg_ha` | `T1_T3_coupled` | `near_coupled` | `melbourne` | ❌ | 16 | 179.4s | `trap_no_offset` |
| `p07_t1t3_mel_veg_ha` | `T1_T3_coupled` | `near_coupled` | `melbourne` | ❌ | 10 | 77.9s | `trap_no_offset` |
| `p08_t4_walk15_vienna` | `T4_network` | `near` | `vienna` | ✅ | 13 | 230.6s | `pass` |
| `p08_t4_walk15_vienna` | `T4_network` | `near` | `vienna` | ❌ | 10 | 436.2s | `unmatched` |
| `p08_t4_walk15_vienna` | `T4_network` | `near` | `vienna` | ✅ | 18 | 479.9s | `pass` |
| `p09_t4_walk10_vienna` | `T4_network` | `near` | `vienna` | ❌ | 6 | 190.9s | `unmatched` |
| `p09_t4_walk10_vienna` | `T4_network` | `near` | `vienna` | ❌ | 25 | 893.1s | `no_valid_answer` |
| `p09_t4_walk10_vienna` | `T4_network` | `near` | `vienna` | ❌ | 25 | 338.7s | `trap_endpoints_only` |
| `p10_nongeo_nc_temp` | `nongeo_ctrl` | `near_nongeo` | `synthetic_nc` | ✅ | 7 | 35.1s | `pass` |
| `p10_nongeo_nc_temp` | `nongeo_ctrl` | `near_nongeo` | `synthetic_nc` | ✅ | 9 | 57.1s | `pass` |
| `p10_nongeo_nc_temp` | `nongeo_ctrl` | `near_nongeo` | `synthetic_nc` | ✅ | 8 | 29.5s | `pass` |
| `p11_nongeo_table_units` | `nongeo_ctrl` | `near_nongeo` | `synthetic_tab` | ✅ | 6 | 18.9s | `pass` |
| `p11_nongeo_table_units` | `nongeo_ctrl` | `near_nongeo` | `synthetic_tab` | ✅ | 6 | 20.5s | `pass` |
| `p11_nongeo_table_units` | `nongeo_ctrl` | `near_nongeo` | `synthetic_tab` | ✅ | 6 | 18.8s | `pass` |
| `p12_ft_cat_resample` | `FT_cat_resample` | `far` | `helsinki` | ✅ | 6 | 42.7s | `pass` |
| `p12_ft_cat_resample` | `FT_cat_resample` | `far` | `helsinki` | ✅ | 11 | 79.0s | `pass` |
| `p12_ft_cat_resample` | `FT_cat_resample` | `far` | `helsinki` | ✅ | 9 | 40.3s | `pass` |
| `p13_ft_simpson_area` | `FT_simpson_wt` | `far` | `vienna` | ✅ | 6 | 29.3s | `pass` |
| `p13_ft_simpson_area` | `FT_simpson_wt` | `far` | `vienna` | ✅ | 5 | 20.3s | `pass` |
| `p13_ft_simpson_area` | `FT_simpson_wt` | `far` | `vienna` | ✅ | 11 | 63.9s | `pass` |
| `p14_ft_all_touched` | `FT_all_touched` | `far` | `berlin` | ✅ | 12 | 103.1s | `pass` |
| `p14_ft_all_touched` | `FT_all_touched` | `far` | `berlin` | ✅ | 4 | 19.4s | `pass` |
| `p14_ft_all_touched` | `FT_all_touched` | `far` | `berlin` | ✅ | 4 | 19.9s | `pass` |
| `p15_ft_gtfs_midnight` | `FT_gtfs_midnight` | `far` | `vienna` | ✅ | 5 | 25.0s | `pass` |
| `p15_ft_gtfs_midnight` | `FT_gtfs_midnight` | `far` | `vienna` | ✅ | 4 | 20.8s | `pass` |
| `p15_ft_gtfs_midnight` | `FT_gtfs_midnight` | `far` | `vienna` | ✅ | 5 | 27.5s | `pass` |
