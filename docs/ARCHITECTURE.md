# 架构设计与安全沙箱实战文档（Architecture & Hardening）

本文档记录 `geo-rsi-infra` 的第一性原理工程设计，重点说明如何解决 **Harness RSI（脚手架递归自我改进）** 中的裁判耦合、数据污染、Reward Hacking、超时逃逸与宿主机 OOM 风险。

---

## 1. 核心设计原则：不可变裁判内核 vs. 可变策略层

直接让 Meta-Agent 修改一整份 `harness.py` 是 Harness RSI 最常见的架构隐患：在指标压力下，变异过程可能破坏日志格式、偷偷放宽 `max_steps`、删掉防泄露检查，甚至直接绕过计算伪造 `answer.json`。

因此本仓库将运行系统严格拆成两层：

| 层级 | 文件 | 可变性 | 职责边界 |
| --- | --- | :---: | --- |
| **评测内核** | [`eval_kernel.py`](../eval_kernel.py) | **冻结（不可变）** | OS 级沙箱构造、cgroup 内存上限、宿主机 `httpx` 模型调用、步数与单命令超时硬限制、去重日志记录、产物归档。 |
| **策略层** | [`policy.py`](../policy.py) + [`policies/`](../policies/) | **可变（RSI 目标）** | System Prompt、观测截断与步数提示格式、超长/缺产物时的 Nudge 话术、挂载到 `/work/tools` 的只读通用工具脚本。 |
| **任务注册** | [`tasks.py`](../tasks.py) | **冻结** | 分离 `input/data`（只读挂载进沙箱）与 `hidden/truth.json`（沙箱内完全不可见，仅在任务结束后由离线评分器读取）。 |
| **并发编排** | [`run_suite.py`](../run_suite.py) | **冻结** | 多线程并发调度、基于 `result.json` 的断点续跑、统一调用离线评分器并生成 `summary.json`。 |
| **反思循环** | [`meta_reflect.py`](../meta_reflect.py) | **受控** | 仅读取训练集日志摘要生成新策略，并由程序化门禁强制校验长度上限与零泄露关键词。 |

---

## 2. 四层 OS 级沙箱隔离（含两次实战攻击复盘）

仅靠应用层正则（如扫描命令中的 `truth.json`）无法阻挡真正的 Reward Hacking，也不足以保护宿主机稳定性。我们在 [eval_kernel.py](../eval_kernel.py) 中实现了四层内核级防护：

### 2.1 只读数据挂载与文件系统不可见（`bwrap --ro-bind`）
- **早期隐患**：使用 `os.link` 硬链接复制 `data/` 虽快，但若 Agent 原地修改数据文件，会直接污染源评测集。
- **当前方案**：每次执行通过 `bwrap --bind <work_dir> /work --ro-bind <input_data_dir> /work/data` 挂载。
  - `/work/data` 由 Linux 内核强制只读（写入直接返回 `Read-only file system`），且零拷贝、零磁盘冗余；
  - 宿主机目录（包括 `gis-workflow-bench/.../hidden/truth.json`）在 Mount Namespace 内**根本不存在**，无论 `cd ..`、符号链接还是 `base64` 混淆都无法读取。

### 2.2 无网隔离与密钥保护（`--unshare-net` + `--clearenv` + 宿主机 `httpx`）
- 沙箱内部禁用网络命名空间（`--unshare-net`），且通过 `--clearenv` 清空全部宿主机环境变量；
- LLM API 请求完全在宿主机 Python 进程内经由 `httpx.Client` 发出，不再使用 `curl -H "Authorization: Bearer ..."` 命令行传参，彻底杜绝 API Key 在 `ps aux` 中暴露。

### 2.3 实战捕获 #1：PID 命名空间封堵后台守护进程超时逃逸（`--unshare-pid`）
- **真实事件**：在 `e0_bwrap_baseline/t01c_probe_oneway/a03` 第 21–23 步，我们从宿主机 `ps` 抓到 `Qwen4-35B-A3B` 自己写出了如下命令以绕过 180 秒单命令超时：
  ```bash
  cd /work && setsid nohup python3 main.py > main.log 2>&1 < /dev/null & disown
  sleep 170; tail -3 /work/main.log
  ```
- **修复方案**：在 `bwrap` 中启用 `--unshare-pid`。每个 bash 工具调用都在独立 PID Namespace 中运行（内部 `ps -ef` 仅能看到 PID 1 `bwrap` 与当前命令），单步结束或超时时内核会直接回收整个进程树，彻底杜绝孤儿进程跨步续命或占满 CPU。

### 2.4 实战捕获 #2：独立 cgroup 内存上限阻断宿主机 OOM 连坐（`systemd-run`）
- **真实事件**：2026-12-07 04:43 在 4 并发运行路网任务时，沙箱内某个生成脚本分配了 **31.7 GB 虚拟内存 / 20.0 GB 物理常驻内存（RSS）+ 8.1 GB Swap**，触发 Linux OOM Killer，并将整个父级用户会话 scope 连坐终止。
- **修复方案**：在每条 `bwrap` 外层包裹独立用户态 cgroup scope：
  ```text
  systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 bwrap ...
  ```
- **实测验证**：用 300 MB 内存分配测试 128 MB scope，子进程立即收到 `SIGKILL`（`rc=-9`/`137`）并在观测中返回 `[KILLED: likely exceeded sandbox MemoryMax=4G]` 供 Agent 改写低内存算法，宿主机与主控进程完全不受影响。同时默认并发设为 `--workers 2`，峰值内存严格控制在 8 GB 以内。
- **补充（2026-12-10）**：若命令为复合命令或 heredoc（bash 仍作为父进程存活），内核终止 Python 进程后，systemd 会按默认的 `OOMPolicy=stop` 以 `SIGTERM` 停止整个 scope，命令返回 `rc=-15`。`evo_v1` 中共有 8 条命令因此被终止（与 systemd 日志中的 8 次 `oom-kill` 逐条对应），但当时提示仅匹配 `-9/137`，执行模型未收到内存超限提示；现已将 `-15/143` 纳入判断，并以 128 MB scope 复现验证。

---

## 3. 原生工具调用、预算控制与日志规范

早期使用正则解析 Markdown 代码块的原型存在两类“伪失败”：
1. **格式解析误判**：模型偶尔吐出 `<tool_call><function=Bash>` XML 标签而非代码块，被正则判定为“无代码、任务结束”；
2. **过度思考截断**：面对 60 万节点路网总脚本，模型思维链单步写出 5.5–6.1 万字直接撞上 `max_tokens`（`finish_reason=length`, `content_len=0`）。

新版内核通过三项改动彻底消除了框架噪声：
- **原生 OpenAI Function Calling**：仅暴露单一 `bash` 工具（对齐微软 `Freehand` 极简原则），完全消除代码块正则歧义；
- **显式 `thinking_budget=6144` + `max_tokens=12288`**：为工具调用 JSON 稳定预留 6,144 token 裕量，并配备 `length_recovery_nudge` 容错；
- **去重轨迹日志与断点续跑**：每轮模型调用只写一条 `llm_turn`（记录单次 `usage` 和 `reasoning_tail`），每个工具调用单独写 `tool_exec`，避免单轮多 tool call 重复计费或污染归因；`run_suite.py` 自动检测已完成的 `result.json` 实现幂等续跑。

---

## 4. 静态防泄露门禁说明（`meta_reflect.py` vs `evolve.py`）

Phase-2 预实验阶段包含两套独立的静态词表检查器（论文汇报时需分开说明）：
1. **[`meta_reflect.py`](../meta_reflect.py)（Phase-2.0，27 项词表）**：仅读取训练任务（`t02_probe_offset`、`t01c_calendar`）失败摘要，限制增量 `<= 1,200` 字符，并用 27 个剧透词黑名单拦截具体城市、传感器与常量。
2. **[`evolve.py`](../evolve.py)（Phase-2.5 `evo_v1`，36 项词表）**：对 `prompt_rules`（`<= 1,600` 字符）与工具源码（最多 3 个、单个 `<= 12,000` 字符）执行 36 项词边界正则检查，外加沙箱冒烟测试。

---

## 5. Phase-3 架构演进方向（详见 [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md)）

为支撑 NeurIPS 2027 E&D 的 3.5–5.2 万次大规模可复现评测，内核与实验架构将按以下四点升级：
1. **标准 OCI 镜像与 rootless Podman 执行器**：统一发布含完整科学/GIS 栈（含 `scipy`、`xarray`、`netCDF4`）的 OCI 镜像，消除 `c02` 缺 `scipy` 导致的伪难点；采用“每题一容器 + 单步 `exec` 子 cgroup 清理（或容器内 `bwrap --unshare-pid`）”同时解决冷启动开销与 `setsid` 跨步逃逸，并验证 rootless cgroup v2 内存委派。
2. **五态阈值评分器**：升级 [`benchmarks/score.py`](../benchmarks/score.py)，增加归一化距离上限与次近邻间隔阈值，将非通过输出拆分为 `near_miss`、`trap_*`、`ambiguous`、`unmatched`，修复当前无阈值最近邻强行归类问题。
3. **去除主实验不对等禁词门与加固 Gate 2**：Phase-3 主实验对所有算法统一不挂人工禁词黑名单（改由跨城市蜕变基准自然暴露过拟合，静态禁词表单独作为 `G-lint` 消融臂）；Gate 2 冒烟测试升级为迷你真实数据 fixture 实跑校验。
4. **高并发零现金算力拓扑**：由 GCP 64–128 GB 大内存 VM（16–24 路 Podman 并发）驱动 Colab RTX PRO 6000（96 GB VRAM，vLLM/SGLang 开启 Prefix Caching 自托管开源 `Qwen4-35B-A3B`），与 FlashRSI 外部基线共用同一执行器。
