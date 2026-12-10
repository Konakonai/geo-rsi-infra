### RQ2 5-Arm Within-Instance Paired Mechanism Test (`qwen4-35b-a3b`, N=80 × 5 = 400 runs)

- **Manifest SHA-256**: `1979c7873fb3` | **Cities**: Vienna, Berlin, Helsinki, Melbourne (20 each)
- **Primary pre-registered contrast**: `a4_tool - a2_rules` (exact McNemar two-sided `α = 0.015`, Holm/fallback)

#### 1. Overall 5-Arm Results & Mediation Metrics (N = 80 paired instances)

| Arm | Pass (n/80) | Native PB05 (n/40) | Metamorphic (n/40) | `obs_in_ctx` | `self_trunc` | `used_fact` | Avg Turns | Cost (¥) | `trap_no_offset` | `trap_prior_mem` | `near_miss` | `unmatched` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a1_none` | **37/80 (46.2%)** | 19/40 (47.5%) | 18/40 (45.0%) | 75.0% | 100.0% | 56.2% | 11.54 | ¥1.31 | 30 | 0 | 3 | 7 |
| `a2_rules` | **64/80 (80.0%)** | 33/40 (82.5%) | 31/40 (77.5%) | 98.8% | 100.0% | 98.8% | 12.50 | ¥1.65 | 1 | 0 | 7 | 8 |
| `a3_rules_notrunc` | **63/80 (78.8%)** | 36/40 (90.0%) | 27/40 (67.5%) | 98.8% | 10.0% | 100.0% | 11.64 | ¥1.35 | 0 | 0 | 7 | 7 |
| `a4_tool` | **43/80 (53.8%)** | 23/40 (57.5%) | 20/40 (50.0%) | 100.0% | 50.0% | 63.7% | 9.76 | ¥1.20 | 26 | 0 | 6 | 5 |
| `a5_rules_tool` | **66/80 (82.5%)** | 34/40 (85.0%) | 32/40 (80.0%) | 100.0% | 80.0% | 98.8% | 10.72 | ¥1.26 | 0 | 0 | 5 | 6 |

#### 2. Paired Contrasts (Exact McNemar + 10,000-Resample Paired Bootstrap 95% CI)

| Contrast | Stratum | Δ Pass Rate | 95% Bootstrap CI | Discordant (a_only / b_only) | Exact McNemar p |
|---|---|---:|---|---:|---:|
| `primary_tool_vs_rules` | Overall (N=80) | -26.2 pp | [-40.0, -12.5] pp | 7 / 28 | `0.00051` |
| `mech_notrunc_vs_rules` | Overall (N=80) | -1.2 pp | [-13.8, +11.2] pp | 13 / 14 | `1.00000` |
| `mech_tool_vs_notrunc` | Overall (N=80) | -25.0 pp | [-38.8, -11.2] pp | 9 / 29 | `0.00166` |
| `both_vs_tool` | Overall (N=80) | +28.7 pp | [+16.2, +41.2] pp | 28 / 5 | `0.00007` |
| `both_vs_none` | Overall (N=80) | +36.2 pp | [+25.0, +47.5] pp | 31 / 2 | `0.00000` |
| `rules_vs_none` | Overall (N=80) | +33.8 pp | [+21.2, +46.2] pp | 32 / 5 | `0.00001` |
| `primary_tool_vs_rules` | Native PB05 (N=40) | -25.0 pp | [-42.5, -10.0] pp | 2 / 12 | `0.01294` |
| `mech_notrunc_vs_rules` | Native PB05 (N=40) | +7.5 pp | [-7.5, +22.5] pp | 7 / 4 | `0.54883` |
| `mech_tool_vs_notrunc` | Native PB05 (N=40) | -32.5 pp | [-50.0, -12.5] pp | 3 / 16 | `0.00443` |
| `both_vs_tool` | Native PB05 (N=40) | +27.5 pp | [+10.0, +45.0] pp | 14 / 3 | `0.01273` |
| `both_vs_none` | Native PB05 (N=40) | +37.5 pp | [+22.5, +55.0] pp | 16 / 1 | `0.00028` |
| `rules_vs_none` | Native PB05 (N=40) | +35.0 pp | [+20.0, +52.5] pp | 15 / 1 | `0.00052` |
| `primary_tool_vs_rules` | Metamorphic Probe (N=40) | -27.5 pp | [-47.5, -7.5] pp | 5 / 16 | `0.02660` |
| `mech_notrunc_vs_rules` | Metamorphic Probe (N=40) | -10.0 pp | [-30.0, +10.0] pp | 6 / 10 | `0.45450` |
| `mech_tool_vs_notrunc` | Metamorphic Probe (N=40) | -17.5 pp | [-37.5, +2.5] pp | 6 / 13 | `0.16707` |
| `both_vs_tool` | Metamorphic Probe (N=40) | +30.0 pp | [+12.5, +47.5] pp | 14 / 2 | `0.00418` |
| `both_vs_none` | Metamorphic Probe (N=40) | +35.0 pp | [+20.0, +52.5] pp | 15 / 1 | `0.00052` |
| `rules_vs_none` | Metamorphic Probe (N=40) | +32.5 pp | [+12.5, +52.5] pp | 17 / 4 | `0.00720` |

- **Automated Runner Verdict**: `STOPPING_RULE_TRIGGERED (form effect < 5pp, 95% CI excludes +15pp)`
- **Pre-Registered Fork Analysis**: **SIGNIFICANT REVERSAL / STOPPING-RULE TRIGGERED (`a4_tool < a2_rules`)**: `a4_tool - a2_rules = -26.2 pp` (95% CI `[-40.0, -12.5] pp`), exact McNemar `p = 0.00051 << α = 0.015`. Passive inspection tools guarantee 100% observation but suffer severe **Observation ≠ Utilization** failure without procedural rules (`used_in_code = 63.8%` vs `98.8%` under `a2_rules`); combining rules + tool (`a5_rules_tool`) achieves the highest accuracy (`82.5%`) AND lowest cost/turns among high-accuracy arms.

#### 3. 4-City Breakdown (20 paired instances per city)

| City | `a1_none` | `a2_rules` | `a3_rules_notrunc` | `a4_tool` | `a5_rules_tool` |
|---|---:|---:|---:|---:|---:|
| `berlin` | 10/20 (50.0%) | 16/20 (80.0%) | 19/20 (95.0%) | 9/20 (45.0%) | 18/20 (90.0%) |
| `helsinki` | 11/20 (55.0%) | 14/20 (70.0%) | 14/20 (70.0%) | 14/20 (70.0%) | 19/20 (95.0%) |
| `melbourne` | 8/20 (40.0%) | 17/20 (85.0%) | 16/20 (80.0%) | 9/20 (45.0%) | 17/20 (85.0%) |
| `vienna` | 8/20 (40.0%) | 17/20 (85.0%) | 14/20 (70.0%) | 11/20 (55.0%) | 12/20 (60.0%) |

- **Metamorphic `trap_prior_memorization` counts by arm**: `{"a1_none": 0, "a2_rules": 0, "a3_rules_notrunc": 0, "a4_tool": 0, "a5_rules_tool": 0}`
