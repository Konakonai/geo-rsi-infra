# 结果目录索引

最终结论和数字见 [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md)，名称的含义见[名称对照表](../docs/GLOSSARY.md)。目录名被冻结文件和校验脚本引用，不能改。

逐步的原始运行记录体积大，不在仓库里。

## 正式结果

| 目录 | 研究 |
| --- | --- |
| [e3_stage1_plan_a](e3_stage1_plan_a/) | 自我进化先导 |
| [rq2_confirmatory](rq2_confirmatory/) | 主实验 |
| [rq2_gemini_ceiling](rq2_gemini_ceiling/) | 前沿模型对照 |
| [rq2_p2a](rq2_p2a/) | 使用提示实验 |
| [p2b_pilot](p2b_pilot/)、[rq2_p2b_confirmatory](rq2_p2b_confirmatory/) | 新任务族实验的筛选和正式运行 |
| [rq2_p3](rq2_p3/)、[rq2_p3_n_v2](rq2_p3_n_v2/) | 作者来源实验，后者是重做的路网题 |
| [rq2_v3_scale](rq2_v3_scale/) | 大模型扩展 |
| [rq2_v3_depth](rq2_v3_depth/) | 工具深浅对照 |

## 核查报告

| 文件 | 内容 |
| --- | --- |
| [independent_reference_verification.json](independent_reference_verification.json)、[independent_reference_verification_p2b_p3.json](independent_reference_verification_p2b_p3.json) | 用另一套求解程序核对参考答案 |
| [audit_task_reuse_spatial_iou.json](audit_task_reuse_spatial_iou.json) | 题目有没有重复 |
| [audit_invocation_v2_summary.json](audit_invocation_v2_summary.json) | 修正后的工具调用统计 |
| [review_remediation_report.json](review_remediation_report.json)、[review2_remediation_report.json](review2_remediation_report.json)、[review3_remediation_report.json](review3_remediation_report.json) | 历次审稿意见的补算，含六族汇总、分模型回本题数、题型敏感性与机制复核 |
| [transit_spring_shortcut_audit.json](transit_spring_shortcut_audit.json) | 哪些公交题能用错误算法做对，去掉后结果怎么变 |
| [transit_equivalent_origins_audit.json](transit_equivalent_origins_audit.json) | 工具深浅对照的公交题能不能绕开规则做对，模型有没有这样做 |

## 先导和准备工作

只用来校准题目、选模型或选任务族，不作为结论的证据。

| 目录 | 内容 |
| --- | --- |
| [rq2_pilot_v0_qwen4](rq2_pilot_v0_qwen4/)、[rq2_pilot_retry_v1](rq2_pilot_retry_v1/)、[rq2_pilot_retry_v2](rq2_pilot_retry_v2/) | 主实验之前的三轮先导 |
| [p2b_npi_pred_v1](p2b_npi_pred_v1/)、[p2b_npi_attempt2](p2b_npi_attempt2/) | 让其他模型盲写脚本来预测工具在哪些族上占优，两轮校准都失败 |
| [p2b_adoption](p2b_adoption/) | 改用先导题上的工具调用率来预测 |
| [rq2_p3_frontier_authoring](rq2_p3_frontier_authoring/) | 前沿模型第一版的文字和工具 |
| [rq2_p3_self_authoring_matrix_interim.json](rq2_p3_self_authoring_matrix_interim.json) | 自编工具的中期统计，最终版在 `rq2_p3/` |
| [helium_baseline_trial](helium_baseline_trial/)、[deepseek1017_baseline_trial](deepseek1017_baseline_trial/)、[deepseek1017_accept](deepseek1017_accept/) | 大模型扩展的选型试跑和接口验收 |

## 更早的探索

2026-12-10 前后的小规模试验，环境和题目不统一，不能与正式结果比较。经过见[原始台账](../docs/archive/EXPERIMENTS_LEDGER_2026-12-24.md) §1 到 §7。

| 目录 | 内容 |
| --- | --- |
| [m0_baseline_native](m0_baseline_native/)、[e0_bwrap_baseline](e0_bwrap_baseline/)、[e1_meta_rsi_v1](e1_meta_rsi_v1/)、[e2_meta_rsi_toolkit](e2_meta_rsi_toolkit/)、[e3_toolkit_only](e3_toolkit_only/) | 62 次单题对照 |
| [evo_v1](evo_v1/) | 54 次多轮自我进化 |
| [rq2_t1_qwen4_paired80](rq2_t1_qwen4_paired80/)、[e1_t1_qwen4_7arm](e1_t1_qwen4_7arm/) | 五种条件的比较，以及补到七种条件的版本 |
| [e2_colab_fp8_bridge](e2_colab_fp8_bridge/)、[e2c_t1_v2_balanced80_qwen4_fp8](e2c_t1_v2_balanced80_qwen4_fp8/) | 从商用接口换到自建服务时的核对 |
| [proto15_gemini38_flash](proto15_gemini38_flash/)、[g4_proto15_qwen4_r3](g4_proto15_qwen4_r3/)、[e4_v2_hard8_gemini38_flash](e4_v2_hard8_gemini38_flash/)、[e4_v2_hard8_qwen4_fp8](e4_v2_hard8_qwen4_fp8/) | 题目难度校准 |
