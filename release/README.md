# 发布材料

这个目录里的程序把仓库内容打成可以公开的包。投会议和投期刊用同一套内容，匿名版只在双盲评审时需要。

| 产物 | 内容 | 用途 |
| --- | --- | --- |
| `<名称>-dataset/` | 888 道题、8,672 次运行的结果、91 份规则文字和工具、Croissant 元数据、许可证、自检程序 | 上传到 Hugging Face、Zenodo 等数据平台 |
| `<名称>-code.zip` | 智能体循环、沙箱、题目生成器、评分、分析程序、预注册文件和归档结果 | 公开代码仓库，或作为期刊的补充材料 |
| 名称带 `-anonymous` 的两份 | 内容相同，去掉了作者、账号、仓库名和提交号等身份信息 | 双盲评审 |

包里没有逐步运行记录、内部工作笔记和早期试跑。代码包的 README 写明了这一点。

## 重新打包

需要三样不在仓库里的东西：

- `--pools`：七组题目所在的目录，每组一个子目录。程序会核对整组文件的哈希，和研究里用的不一致就停止。
- `--sources`：生成题目用的四个城市的数据缓存，即 `benchmarks/.cache/cities`。
- `--authored`：前沿模型和 30B 模型写的工具，即 `runs/rq2_p3_artifacts` 和 `runs/rq2_p3_n_v2_artifacts`。

```bash
python -B release/build_release.py --pools POOLS --sources benchmarks/.cache/cities \
  --authored runs/rq2_p3_artifacts runs/rq2_p3_n_v2_artifacts --out OUT --ref main
python -B release/build_release.py ...同上... --anonymous
```

代码包取自 `--ref` 指定的提交，不会带上没提交的改动。同样的输入会得到逐字节相同的包。匿名版打完后会自动扫描身份信息，包括压缩包里面的文件，发现任何一处就报错。

## 发布前要做的事

1. 定下数据集名称、作者署名和版本号，用 `--name`、`--creator`、`--version`、`--date` 传入。现在的 `gis-rules-or-tools` 是暂用名。
2. 先在平台上建好数据集，拿到地址，再用 `--dataset-url` 重新打包。Croissant 的在线检查器要求每个文件都有完整网址。
3. 上传后用平台自己的或会议指定的 Croissant 检查器再查一遍。
4. 双盲评审时，用不带身份信息的账号上传匿名版，论文里只放匿名版的链接。原仓库是公开的，不要在投稿里提到它。
5. 换一台没登录的电脑，按两份 README 从头走一遍。

## 文件

| 文件 | 作用 |
| --- | --- |
| [build_release.py](build_release.py) | 打包入口 |
| [tables.py](tables.py) | 生成题目、运行和工具三张表，并核对数量与哈希 |
| [croissant.py](croissant.py) | 生成 Croissant 元数据，含 Responsible AI 字段 |
| [anonymize.py](anonymize.py) | 替换身份信息，更新被引用的哈希，扫描结果 |
| [verify.py](verify.py) | 随数据集发布的自检和评分程序，只用标准库 |
| [templates/](templates/) | 两份 README、许可证说明和匿名化说明的模板 |

测试在 [tests/test_release.py](../tests/test_release.py)。
