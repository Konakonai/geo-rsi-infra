# 已停用的脚本

这些脚本的工作已经做完，不再使用，留着是为了说明早期结果和接口试跑是怎么来的。没有任何预注册文件固定它们的哈希值，正式实验的代码也不依赖它们。从仓库根目录运行，例如 `python3 scripts/archive/eval_models.py --help`。

| 脚本 | 当时的用途 | 结果 |
| --- | --- | --- |
| `run_suite.py` | 最早的 62 次单题对照 | `results/m0_baseline_native` 等，见[结果索引](../../results/README.md) |
| `meta_reflect.py` | 让模型读失败记录、写一段改进提示 | `policies/meta_rsi_v1.txt` |
| `report_viewer.py` | 生成早期自我进化试验的网页 | [evolution_report.html](../../docs/archive/evolution_report.html) |
| `eval_models.py` | 用同一批题比较不同模型，校准难度 | `results/proto15_gemini38_flash` 等 |
| `analyze_phase3.py` | 整理 2026-12-10 前后的五种条件比较和难度校准 | `results/rq2_t1_qwen4_paired80` 等 |
| `run_helium_baseline_trial.py` | 大模型扩展选型：试跑 Gemini Helium 的基线 | `results/helium_baseline_trial` |
| `run_deepseek1017_baseline_trial.py` | 同上，试跑 DeepSeek V4.1 Flash 1017 的基线 | `results/deepseek1017_baseline_trial` |
| `run_deepseek1017_accept.py` | 同上，16 次不计分的接口验收 | `results/deepseek1017_accept` |

后三个脚本会调用付费接口。
