# 文档索引

## 在用的文档

| 文档 | 内容 |
| --- | --- |
| [../README.md](../README.md) | 项目介绍，面向外部读者（英文） |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 全部实验的最终结果 |
| [RESEARCH_PLAN.md](RESEARCH_PLAN.md) | 研究问题、剩余工作、论文写作约束、相关工作 |
| [GLOSSARY.md](GLOSSARY.md) | 名称与代号对照表 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 评测代码与沙箱的设计（英文） |
| [TOOLING_QUICKREF.md](TOOLING_QUICKREF.md) | 运行实验时的操作要点和已知的坑（英文） |
| [BENCHMARK_AUDIT.md](BENCHMARK_AUDIT.md) | 对现有 GIS 智能体基准的核查 |
| [DATA_LICENSES.md](DATA_LICENSES.md) | 数据来源与许可 |

维护时的约定：

- 正文用[名称对照表](GLOSSARY.md)里的名称，不用代号。
- 每个结果数字只在 EXPERIMENTS.md 写一次，其他文档链接过去。README 只引用最主要的几个。
- 结果有修正时直接改正文，经过记到 [DEVIATIONS.md](../prereg/DEVIATIONS.md)。已撤回的表述和被整族替换的旧题不留在正文里；需要对照时仅并列预注册计分与事后敏感性（例如洪水题边界重判）。

## 冻结的记录，不能修改

预注册的可信度依赖这些文件保持原样，所以里面的代号也保留。

- 预注册和研究方案：[RQ2_SPEC_V0.md](RQ2_SPEC_V0.md)、[E3_PLAN_V1.md](E3_PLAN_V1.md)、[PREREG_V1.md](PREREG_V1.md)、[PREREG_V2A.md](PREREG_V2A.md)、[PREREG_V2B.md](PREREG_V2B.md)、[P3_PLAN_V1.md](P3_PLAN_V1.md)、[P3_PLAN_V1_2_N_AMENDMENT.md](P3_PLAN_V1_2_N_AMENDMENT.md)、[PREREG_V3_SCALE.md](PREREG_V3_SCALE.md)、[PREREG_V3_DEPTH.md](PREREG_V3_DEPTH.md)
- 偏离记录，只能在末尾追加：[prereg/DEVIATIONS.md](../prereg/DEVIATIONS.md)

## 历史材料

写作当时的记录，其中的数字和计划可能已经过时，以 EXPERIMENTS.md 为准。

- [archive/EXPERIMENTS_LEDGER_2026-12-24.md](archive/EXPERIMENTS_LEDGER_2026-12-24.md)：按时间记录的完整实验台账。冻结文件里引用的“EXPERIMENTS §x.x”指这份。
- [archive/WEEK1_PIVOT_MEMO.md](archive/WEEK1_PIVOT_MEMO.md)、[archive/WEEK1_POSTMORTEM_PLAN.md](archive/WEEK1_POSTMORTEM_PLAN.md)：2026-12-10 前后的转向讨论。
- [learning-notes/](learning-notes/)：各阶段的学习笔记。
- [FREEHAND_NOTES.md](FREEHAND_NOTES.md)：Freehand 论文的阅读笔记。
- [gemini-review/](gemini-review/)：早期的外部审查和答复，部分代码注释会引用。
