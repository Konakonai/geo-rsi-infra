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

- `--pools`：放七组题目的目录，准备方法见下一节。程序会核对每组全部文件的哈希，和研究里用的不一致就停止。
- `--sources`：生成题目用的四个城市的数据缓存，即 `benchmarks/.cache/cities`。
- `--authored`：前沿模型和 30B 模型写的工具，即 `runs/rq2_p3_artifacts` 和 `runs/rq2_p3_n_v2_artifacts`。

### 准备七组题目

`--pools` 下面要有七个子目录，名字固定，可以是符号链接：

| 子目录 | 题数 | 在实验电脑上的位置 | 重新生成时用的标签 |
| --- | ---: | --- | --- |
| `rq2_rns_confirmatory` | 300 | `benchmarks/` 下同名目录 | `prereg-v1` |
| `rq2_p2a_confirmatory` | 90 | 同上 | `prereg-v2a` |
| `rq2_p2b_pilot` | 60 | 同上 | `p2b-pred-v1` |
| `rq2_p2b_confirmatory` | 150 | 同上 | `prereg-v2b` |
| `rq2_p3_eval` | 120 | 同上 | `p3-plan-v1` |
| `rq2_p3_n_v2_eval` | 40 | 同上 | `p3-plan-v1.2` |
| `rq2_v3_depth_formal` | 128 | 工具深浅对照工作树里的 `runs/rq2_v3_depth/instances_formal` | `prereg-v3-depth` |

```bash
mkdir -p POOLS
for p in rq2_rns_confirmatory rq2_p2a_confirmatory rq2_p2b_pilot rq2_p2b_confirmatory rq2_p3_eval rq2_p3_n_v2_eval; do
  ln -s "$PWD/benchmarks/$p" POOLS/
done
ln -s "$PWD/.work/depth-study/runs/rq2_v3_depth/instances_formal" POOLS/rq2_v3_depth_formal
```

- 不用改动原目录。最后一组里多出的 `blind_check_receipt.json` 是揭盲前检查留下的回执，不属于题目，程序会跳过它；仓库的 `results/rq2_v3_depth/` 里有一份。
- 原目录不在时，最简单的办法是把已经打好的通用版数据集里 `data/` 下的全部 zip 解压到 `POOLS/`，得到的就是这七个目录。
- 要重新生成的话，必须在表里对应标签的提交上做。在 main 上生成会得到不同的题，因为生成器会避开台账里已经用过的地点。工具深浅对照那组生成后，还要用 `results/rq2_v3_depth/` 里的 `instances_manifest.json`（改名为 `manifest.json`）和 `generation_receipt.json` 覆盖新生成的同名文件，这两份记录了当时的发布编号、时间和环境。

### 打包

```bash
python -B release/build_release.py --pools POOLS --sources benchmarks/.cache/cities \
  --authored runs/rq2_p3_artifacts runs/rq2_p3_n_v2_artifacts --out OUT --ref main
python -B release/build_release.py ...同上... --anonymous
```

代码包取自 `--ref` 指定的提交，不会带上没提交的改动。同样的输入会得到逐字节相同的包。匿名版打完后会自动扫描身份信息，包括压缩包里面的文件，发现任何一处就报错。匿名代码包里的 `ANONYMIZATION.md` 列出每个改过的文件，以及它在通用版和匿名版里的哈希。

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
