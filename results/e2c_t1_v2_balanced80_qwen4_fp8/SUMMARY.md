### RQ2 4-Arm Within-Instance Paired Mechanism Test (`qwen4-35b-a3b`, N=80 × 4 = 320 runs)

- **Manifest SHA-256**: `d715201b3865` | **Cities**: Vienna, Berlin, Helsinki, Melbourne (20 each)
- **Note**: Week-1 / E1 / E2 runs are pre-registration pilot/diagnostic data (not confirmatory).

#### 1. Overall 4-Arm Results & Mediation Metrics (N = 80 paired instances)

| Arm | Pass (n/80) | Native PB05 (n/40) | Metamorphic (n/40) | `obs_in_ctx` | `self_trunc` | `used_fact` | Avg Turns | Cost (¥) | `trap_no_offset` | `trap_prior_mem` | `near_miss` | `unmatched` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a1_none` | **64/80 (80.0%)** | 36/40 (90.0%) | 28/40 (70.0%) | 95.0% | 100.0% | 86.2% | 12.16 | ¥0.00 | 10 | 0 | 2 | 4 |
| `a2_rules` | **67/80 (83.8%)** | 36/40 (90.0%) | 31/40 (77.5%) | 100.0% | 100.0% | 98.8% | 11.44 | ¥0.00 | 1 | 0 | 3 | 8 |
| `a7_active_calib_tool` | **68/80 (85.0%)** | 35/40 (87.5%) | 33/40 (82.5%) | 100.0% | 98.8% | 95.0% | 10.31 | ¥0.00 | 2 | 0 | 2 | 7 |
| `a8_active_rules_tool` | **72/80 (90.0%)** | 36/40 (90.0%) | 36/40 (90.0%) | 100.0% | 100.0% | 100.0% | 10.29 | ¥0.00 | 0 | 0 | 4 | 4 |

#### 2. Paired Contrasts (Exact McNemar + 10,000-Resample Paired Bootstrap 95% CI)

| Contrast | Stratum | Δ Pass Rate | 95% Bootstrap CI | Discordant (a_only / b_only) | Exact McNemar p |
|---|---|---:|---|---:|---:|
| `rules_vs_none` | Overall (N=80) | +3.8 pp | [-7.5, +15.0] pp | 12 / 9 | `0.66362` |
| `e1_active_vs_rules` | Overall (N=80) | +1.2 pp | [-10.0, +12.5] pp | 10 / 9 | `1.00000` |
| `e1_active_vs_none` | Overall (N=80) | +5.0 pp | [-5.0, +15.0] pp | 11 / 7 | `0.48068` |
| `e1_actrules_vs_rules` | Overall (N=80) | +6.2 pp | [-3.8, +17.5] pp | 12 / 7 | `0.35928` |
| `e1_actrules_vs_active` | Overall (N=80) | +5.0 pp | [-6.2, +16.2] pp | 12 / 8 | `0.50345` |
| `rules_vs_none` | Native PB05 (N=40) | +0.0 pp | [-12.5, +15.0] pp | 4 / 4 | `1.00000` |
| `e1_active_vs_rules` | Native PB05 (N=40) | -2.5 pp | [-15.0, +10.0] pp | 3 / 4 | `1.00000` |
| `e1_active_vs_none` | Native PB05 (N=40) | -2.5 pp | [-15.0, +10.0] pp | 3 / 4 | `1.00000` |
| `e1_actrules_vs_rules` | Native PB05 (N=40) | +0.0 pp | [-12.5, +12.5] pp | 4 / 4 | `1.00000` |
| `e1_actrules_vs_active` | Native PB05 (N=40) | +2.5 pp | [-12.5, +17.5] pp | 5 / 4 | `1.00000` |
| `rules_vs_none` | Metamorphic Probe (N=40) | +7.5 pp | [-10.0, +25.0] pp | 8 / 5 | `0.58105` |
| `e1_active_vs_rules` | Metamorphic Probe (N=40) | +5.0 pp | [-12.5, +22.5] pp | 7 / 5 | `0.77441` |
| `e1_active_vs_none` | Metamorphic Probe (N=40) | +12.5 pp | [-2.5, +27.5] pp | 8 / 3 | `0.22656` |
| `e1_actrules_vs_rules` | Metamorphic Probe (N=40) | +12.5 pp | [-2.5, +30.0] pp | 8 / 3 | `0.22656` |
| `e1_actrules_vs_active` | Metamorphic Probe (N=40) | +7.5 pp | [-7.5, +25.0] pp | 7 / 4 | `0.54883` |

- **Runner Single-Cell Summary (descriptive/pilot)**: `PILOT_SINGLE_CELL: INCONCLUSIVE (e1_active_vs_rules, diff=+1.2pp, ni_p=0.05520)`
- **Reported Contrast (post-hoc pilot / single-cell, `e1_active_vs_rules`)**: `+1.2 pp` (95% CI `[-10.0, +12.5] pp`), exact McNemar `p = 1.00000`, NI one-sided `p = 0.05520` (`δ = 7.5 pp`), TOST `p = 0.12709`.

#### 3. 4-City Breakdown (20 paired instances per city)

| City | `a1_none` | `a2_rules` | `a7_active_calib_tool` | `a8_active_rules_tool` |
|---|---:|---:|---:|---:|
| `berlin` | 15/20 (75.0%) | 17/20 (85.0%) | 18/20 (90.0%) | 17/20 (85.0%) |
| `helsinki` | 17/20 (85.0%) | 16/20 (80.0%) | 16/20 (80.0%) | 19/20 (95.0%) |
| `melbourne` | 17/20 (85.0%) | 18/20 (90.0%) | 19/20 (95.0%) | 20/20 (100.0%) |
| `vienna` | 15/20 (75.0%) | 16/20 (80.0%) | 15/20 (75.0%) | 16/20 (80.0%) |

- **Metamorphic `trap_prior_memorization` counts by arm**: `{"a1_none": 0, "a2_rules": 0, "a7_active_calib_tool": 0, "a8_active_rules_tool": 0}`
