### RQ2 2-Arm Within-Instance Paired Mechanism Test (`qwen4-35b-a3b`, N=80 × 2 = 160 runs)

- **Manifest SHA-256**: `1979c7873fb3` | **Cities**: Vienna, Berlin, Helsinki, Melbourne (20 each)
- **Note**: Week-1 / E1 / E2 runs are pre-registration pilot/diagnostic data (not confirmatory).

#### 1. Overall 2-Arm Results & Mediation Metrics (N = 80 paired instances)

| Arm | Pass (n/80) | Native PB05 (n/40) | Metamorphic (n/40) | `obs_in_ctx` | `self_trunc` | `used_fact` | Avg Turns | Cost (¥) | `trap_no_offset` | `trap_prior_mem` | `near_miss` | `unmatched` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a1_none` | **55/80 (68.8%)** | 31/40 (77.5%) | 24/40 (60.0%) | 86.2% | 98.8% | 73.8% | 10.94 | ¥0.00 | 12 | 0 | 1 | 8 |
| `a2_rules` | **70/80 (87.5%)** | 36/40 (90.0%) | 34/40 (85.0%) | 100.0% | 100.0% | 95.0% | 11.34 | ¥0.00 | 2 | 0 | 5 | 3 |

#### 2. Paired Contrasts (Exact McNemar + 10,000-Resample Paired Bootstrap 95% CI)

| Contrast | Stratum | Δ Pass Rate | 95% Bootstrap CI | Discordant (a_only / b_only) | Exact McNemar p |
|---|---|---:|---|---:|---:|
| `rules_vs_none` | Overall (N=80) | +18.8 pp | [+6.2, +31.2] pp | 23 / 8 | `0.01067` |
| `rules_vs_none` | Native PB05 (N=40) | +12.5 pp | [-5.0, +30.0] pp | 9 / 4 | `0.26685` |
| `rules_vs_none` | Metamorphic Probe (N=40) | +25.0 pp | [+5.0, +45.0] pp | 14 / 4 | `0.03088` |

- **Runner Single-Cell Summary (descriptive/pilot)**: `PILOT_SINGLE_CELL: SUPERIORITY_A_OVER_B (rules_vs_none, p=0.01067)`
- **Reported Contrast (post-hoc pilot / single-cell, `rules_vs_none`)**: `+18.8 pp` (95% CI `[+6.2, +31.2] pp`), exact McNemar `p = 0.01067`, NI one-sided `p = 0.00004` (`δ = 7.5 pp`), TOST `p = 0.95396`.

#### 3. 4-City Breakdown (20 paired instances per city)

| City | `a1_none` | `a2_rules` |
|---|---:|---:|
| `berlin` | 16/20 (80.0%) | 17/20 (85.0%) |
| `helsinki` | 15/20 (75.0%) | 16/20 (80.0%) |
| `melbourne` | 13/20 (65.0%) | 18/20 (90.0%) |
| `vienna` | 11/20 (55.0%) | 19/20 (95.0%) |

- **Metamorphic `trap_prior_memorization` counts by arm**: `{"a1_none": 0, "a2_rules": 0}`
