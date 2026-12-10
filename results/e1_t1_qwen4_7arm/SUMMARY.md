### RQ2 7-Arm Within-Instance Paired Mechanism Test (`qwen4-35b-a3b`, N=80 × 7 = 560 runs)

- **Manifest SHA-256**: `1979c7873fb3` | **Cities**: Vienna, Berlin, Helsinki, Melbourne (20 each)
- **Note**: Week-1 / E1 / E2 runs are pre-registration pilot/diagnostic data (not confirmatory).

#### 1. Overall 7-Arm Results & Mediation Metrics (N = 80 paired instances)

| Arm | Pass (n/80) | Native PB05 (n/40) | Metamorphic (n/40) | `obs_in_ctx` | `self_trunc` | `used_fact` | Avg Turns | Cost (¥) | `trap_no_offset` | `trap_prior_mem` | `near_miss` | `unmatched` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a1_none` | **37/80 (46.2%)** | 19/40 (47.5%) | 18/40 (45.0%) | 75.0% | 100.0% | 56.2% | 11.54 | ¥1.31 | 30 | 0 | 3 | 7 |
| `a2_rules` | **64/80 (80.0%)** | 33/40 (82.5%) | 31/40 (77.5%) | 98.8% | 100.0% | 98.8% | 12.50 | ¥1.65 | 1 | 0 | 7 | 8 |
| `a3_rules_notrunc` | **63/80 (78.8%)** | 36/40 (90.0%) | 27/40 (67.5%) | 98.8% | 10.0% | 100.0% | 11.64 | ¥1.35 | 0 | 0 | 7 | 7 |
| `a4_tool` | **43/80 (53.8%)** | 23/40 (57.5%) | 20/40 (50.0%) | 100.0% | 50.0% | 63.7% | 9.76 | ¥1.20 | 26 | 0 | 6 | 5 |
| `a5_rules_tool` | **66/80 (82.5%)** | 34/40 (85.0%) | 32/40 (80.0%) | 100.0% | 80.0% | 98.8% | 10.72 | ¥1.26 | 0 | 0 | 5 | 6 |
| `a6_tool_with_rule` | **56/80 (70.0%)** | 25/40 (62.5%) | 31/40 (77.5%) | 98.8% | 67.5% | 85.0% | 9.46 | ¥1.28 | 12 | 0 | 3 | 6 |
| `a7_active_calib_tool` | **67/80 (83.8%)** | 36/40 (90.0%) | 31/40 (77.5%) | 100.0% | 85.0% | 95.0% | 9.51 | ¥1.09 | 5 | 0 | 4 | 4 |

#### 2. Paired Contrasts (Exact McNemar + 10,000-Resample Paired Bootstrap 95% CI)

| Contrast | Stratum | Δ Pass Rate | 95% Bootstrap CI | Discordant (a_only / b_only) | Exact McNemar p |
|---|---|---:|---|---:|---:|
| `primary_tool_vs_rules` | Overall (N=80) | -26.2 pp | [-40.0, -12.5] pp | 7 / 28 | `0.00051` |
| `mech_notrunc_vs_rules` | Overall (N=80) | -1.2 pp | [-13.8, +11.2] pp | 13 / 14 | `1.00000` |
| `mech_tool_vs_notrunc` | Overall (N=80) | -25.0 pp | [-38.8, -11.2] pp | 9 / 29 | `0.00166` |
| `both_vs_tool` | Overall (N=80) | +28.7 pp | [+16.2, +41.2] pp | 28 / 5 | `0.00007` |
| `both_vs_rules` | Overall (N=80) | +2.5 pp | [-10.0, +15.0] pp | 14 / 12 | `0.84502` |
| `both_vs_none` | Overall (N=80) | +36.2 pp | [+25.0, +47.5] pp | 31 / 2 | `0.00000` |
| `rules_vs_none` | Overall (N=80) | +33.8 pp | [+21.2, +46.2] pp | 32 / 5 | `0.00001` |
| `e1_active_vs_both` | Overall (N=80) | +1.2 pp | [-10.0, +12.5] pp | 11 / 10 | `1.00000` |
| `e1_toolrule_vs_both` | Overall (N=80) | -12.5 pp | [-25.0, +0.0] pp | 9 / 19 | `0.08716` |
| `e1_active_vs_rules` | Overall (N=80) | +3.8 pp | [-7.5, +15.0] pp | 13 / 10 | `0.67764` |
| `e1_active_vs_passive` | Overall (N=80) | +30.0 pp | [+18.8, +41.2] pp | 27 / 3 | `0.00001` |
| `e1_active_vs_none` | Overall (N=80) | +37.5 pp | [+25.0, +48.8] pp | 33 / 3 | `0.00000` |
| `e1_toolrule_vs_rules` | Overall (N=80) | -10.0 pp | [-22.5, +2.5] pp | 9 / 17 | `0.16864` |
| `e1_toolrule_vs_passive` | Overall (N=80) | +16.2 pp | [+3.8, +28.7] pp | 21 / 8 | `0.02412` |
| `e1_active_vs_toolrule` | Overall (N=80) | +13.8 pp | [+2.5, +25.0] pp | 16 / 5 | `0.02660` |
| `primary_tool_vs_rules` | Native PB05 (N=40) | -25.0 pp | [-42.5, -10.0] pp | 2 / 12 | `0.01294` |
| `mech_notrunc_vs_rules` | Native PB05 (N=40) | +7.5 pp | [-7.5, +22.5] pp | 7 / 4 | `0.54883` |
| `mech_tool_vs_notrunc` | Native PB05 (N=40) | -32.5 pp | [-50.0, -12.5] pp | 3 / 16 | `0.00443` |
| `both_vs_tool` | Native PB05 (N=40) | +27.5 pp | [+10.0, +45.0] pp | 14 / 3 | `0.01273` |
| `both_vs_rules` | Native PB05 (N=40) | +2.5 pp | [-12.5, +20.0] pp | 6 / 5 | `1.00000` |
| `both_vs_none` | Native PB05 (N=40) | +37.5 pp | [+22.5, +55.0] pp | 16 / 1 | `0.00028` |
| `rules_vs_none` | Native PB05 (N=40) | +35.0 pp | [+20.0, +52.5] pp | 15 / 1 | `0.00052` |
| `e1_active_vs_both` | Native PB05 (N=40) | +5.0 pp | [-10.0, +20.0] pp | 6 / 4 | `0.75391` |
| `e1_toolrule_vs_both` | Native PB05 (N=40) | -22.5 pp | [-42.5, -5.0] pp | 4 / 13 | `0.04904` |
| `e1_active_vs_rules` | Native PB05 (N=40) | +7.5 pp | [-7.5, +22.5] pp | 6 / 3 | `0.50781` |
| `e1_active_vs_passive` | Native PB05 (N=40) | +32.5 pp | [+17.5, +50.0] pp | 14 / 1 | `0.00098` |
| `e1_active_vs_none` | Native PB05 (N=40) | +42.5 pp | [+25.0, +60.0] pp | 18 / 1 | `0.00008` |
| `e1_toolrule_vs_rules` | Native PB05 (N=40) | -20.0 pp | [-35.0, -5.0] pp | 2 / 10 | `0.03857` |
| `e1_toolrule_vs_passive` | Native PB05 (N=40) | +5.0 pp | [-12.5, +22.5] pp | 7 / 5 | `0.77441` |
| `e1_active_vs_toolrule` | Native PB05 (N=40) | +27.5 pp | [+12.5, +42.5] pp | 12 / 1 | `0.00342` |
| `primary_tool_vs_rules` | Metamorphic Probe (N=40) | -27.5 pp | [-47.5, -7.5] pp | 5 / 16 | `0.02660` |
| `mech_notrunc_vs_rules` | Metamorphic Probe (N=40) | -10.0 pp | [-30.0, +10.0] pp | 6 / 10 | `0.45450` |
| `mech_tool_vs_notrunc` | Metamorphic Probe (N=40) | -17.5 pp | [-37.5, +2.5] pp | 6 / 13 | `0.16707` |
| `both_vs_tool` | Metamorphic Probe (N=40) | +30.0 pp | [+12.5, +47.5] pp | 14 / 2 | `0.00418` |
| `both_vs_rules` | Metamorphic Probe (N=40) | +2.5 pp | [-15.0, +22.5] pp | 8 / 7 | `1.00000` |
| `both_vs_none` | Metamorphic Probe (N=40) | +35.0 pp | [+20.0, +52.5] pp | 15 / 1 | `0.00052` |
| `rules_vs_none` | Metamorphic Probe (N=40) | +32.5 pp | [+12.5, +52.5] pp | 17 / 4 | `0.00720` |
| `e1_active_vs_both` | Metamorphic Probe (N=40) | -2.5 pp | [-17.5, +12.5] pp | 5 / 6 | `1.00000` |
| `e1_toolrule_vs_both` | Metamorphic Probe (N=40) | -2.5 pp | [-17.5, +12.5] pp | 5 / 6 | `1.00000` |
| `e1_active_vs_rules` | Metamorphic Probe (N=40) | +0.0 pp | [-17.5, +17.5] pp | 7 / 7 | `1.00000` |
| `e1_active_vs_passive` | Metamorphic Probe (N=40) | +27.5 pp | [+10.0, +45.0] pp | 13 / 2 | `0.00739` |
| `e1_active_vs_none` | Metamorphic Probe (N=40) | +32.5 pp | [+15.0, +50.0] pp | 15 / 2 | `0.00235` |
| `e1_toolrule_vs_rules` | Metamorphic Probe (N=40) | +0.0 pp | [-17.5, +17.5] pp | 7 / 7 | `1.00000` |
| `e1_toolrule_vs_passive` | Metamorphic Probe (N=40) | +27.5 pp | [+10.0, +45.0] pp | 14 / 3 | `0.01273` |
| `e1_active_vs_toolrule` | Metamorphic Probe (N=40) | +0.0 pp | [-12.5, +15.0] pp | 4 / 4 | `1.00000` |

- **Runner Single-Cell Summary (descriptive/pilot)**: `PILOT_SINGLE_CELL: INCONCLUSIVE (e1_active_vs_both, diff=+1.2pp, ni_p=0.06446)`
- **Reported Contrast (post-hoc pilot / single-cell, `e1_active_vs_both`)**: `+1.2 pp` (95% CI `[-10.0, +12.5] pp`), exact McNemar `p = 1.00000`, NI one-sided `p = 0.06446` (`δ = 7.5 pp`), TOST `p = 0.13906`.

#### 3. 4-City Breakdown (20 paired instances per city)

| City | `a1_none` | `a2_rules` | `a3_rules_notrunc` | `a4_tool` | `a5_rules_tool` | `a6_tool_with_rule` | `a7_active_calib_tool` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `berlin` | 10/20 (50.0%) | 16/20 (80.0%) | 19/20 (95.0%) | 9/20 (45.0%) | 18/20 (90.0%) | 15/20 (75.0%) | 20/20 (100.0%) |
| `helsinki` | 11/20 (55.0%) | 14/20 (70.0%) | 14/20 (70.0%) | 14/20 (70.0%) | 19/20 (95.0%) | 14/20 (70.0%) | 15/20 (75.0%) |
| `melbourne` | 8/20 (40.0%) | 17/20 (85.0%) | 16/20 (80.0%) | 9/20 (45.0%) | 17/20 (85.0%) | 14/20 (70.0%) | 16/20 (80.0%) |
| `vienna` | 8/20 (40.0%) | 17/20 (85.0%) | 14/20 (70.0%) | 11/20 (55.0%) | 12/20 (60.0%) | 13/20 (65.0%) | 16/20 (80.0%) |

- **Metamorphic `trap_prior_memorization` counts by arm**: `{"a1_none": 0, "a2_rules": 0, "a3_rules_notrunc": 0, "a4_tool": 0, "a5_rules_tool": 0, "a6_tool_with_rule": 0, "a7_active_calib_tool": 0}`
