# `geo-rsi-infra` 本地工具链速查手册（`fish` 语法版）

> **实验红线提醒（必读）**：
> - **RQ2 确认性主实验与 E3 / RQ1 开源进化运行**必须 **100% 锁定在自托管 Colab G4（RTX PRO 6000 96 GB）vLLM + 本机统一 rootless Podman 4 GB 沙箱**（零现金支出，锁定同一 HF commit SHA + `vllm==0.35.0` + 同一 OCI 镜像），**严禁与百炼等商用云 API 混跑**（E2a 实测同权重跨服务端偏差达 `+22.5 pp`）。
> - **`gemini-api` CLI 与 `gcloud` / Vertex AI** 仅用于可选的**闭源天花板描述性对照**（如 `google/gemini-3.8-flash`）或**文献深研、图表审计与辅助分析**，绝不混入开源确认性对比臂。
> - 本仓库用户交互 Shell 为 **`fish`**，以下所有终端命令均采用原生 `fish` 语法（使用 `set -gx` / `set -e` / `env`，绝不使用 `export` / `unset`）。

---

## 1. `colab` CLI 与 Colab G4（96 GB）vLLM 推理栈

### 1.1 会话生命周期管理（`colab` CLI）

```fish
# 0. 检查当前鉴权与活跃会话（无头 Agent 推荐加全局 --auth=adc 在子命令前）
colab sessions
colab --auth=adc sessions

# 若 ADC 报 401/403，一次性补齐 GCP + Colaboratory 四个必需 scope（需浏览器授权）：
gcloud auth application-default login \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

# 1. 创建命名 G4（RTX PRO 6000 Blackwell 96 GB）会话（务必显式传 -s 命名！）
colab --auth=adc new -s g4_rq2 --gpu G4

# 2. 上传启动脚本并在远端执行（注意：交互式 repl/裸 ssh 仅供人工，Agent 请用 exec 或 ssh -- CMD）
colab --auth=adc upload -s g4_rq2 colab/serve_qwen4_local.sh /content/serve_qwen4_local.sh
colab --auth=adc ssh -s g4_rq2 -- 'chmod +x /content/serve_qwen4_local.sh && nvidia-smi -L'
echo 'import torch; print(torch.cuda.get_device_name(0))' | colab --auth=adc exec -s g4_rq2

# 3. 跑完任务后务必释放会话，避免空烧 Compute Units（12.35 CU/hr）！
colab --auth=adc stop -s g4_rq2
```

### 1.2 原生加密端口转发隧道（`colab ssh --proxy-mode`）

彻底替代易触发 429 限流的 `trycloudflare`，将远端 G4 的 `127.0.0.1:8000` 映射至本机 `127.0.0.1:18000`：

```fish
# 前台保持或由后台任务托管（断连零丢档，所有轨迹状态均落盘本机 runs/）
ssh -N -L 127.0.0.1:18000:127.0.0.1:8000 \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ProxyCommand="colab --auth=adc ssh --proxy-mode -s g4_rq2" \
    root@colab

# 新开终端验证本机隧道连通性（替换 <BEARER_KEY> 为 /content/logs/serve_ready.json 中的 key，未设 key 则省略 -H）
timeout 10 curl -sf http://127.0.0.1:18000/v1/models
```

### 1.3 锁定 `vllm==0.35.0` 的三款开源模型标准启动命令（G4 `sm_120`）

在远端 G4 `/content/venv_vllm` 中统一固定稳定版 **`vllm==0.35.0`**（2026-12-08 发布，原生内置 `qwen4` / `muse_glimmer` / `gemma4` 解析器，无需浮动 nightly）：

```fish
# 远端安装稳定版 vLLM 0.35.0（通过 colab ssh -- 在远端执行）
colab --auth=adc ssh -s g4_rq2 -- 'uv venv /content/venv_vllm --python 3.12 && uv pip install --python /content/venv_vllm/bin/python "vllm==0.35.0"'
```

- **Model 1（主力 MoE）：`Qwen/Qwen4-35B-A3B-FP8`**（56.03 GiB，客户端采样固定 `temperature=0.2`；也可直接运行 `colab/serve_qwen4_local.sh`）
  ```fish
  vllm serve Qwen/Qwen4-35B-A3B-FP8 \
      --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
      --served-model-name qwen4-35b-a3b \
      --host 127.0.0.1 --port 8000 \
      --trust-remote-code --language-model-only \
      --tensor-parallel-size 1 --max-model-len 131072 --gpu-memory-utilization 0.90 \
      --disable-flashinfer-autotune --kv-cache-dtype fp8 \
      --enable-prefix-caching --enable-auto-tool-choice \
      --tool-call-parser qwen4 --reasoning-parser qwen4 --max-num-seqs 32
  ```

- **Model 2 首选（异构稠密）：`RedHatAI/Muse-Glimmer-30B-FP8-block`**（Meta 血统 29.6B Dense，32.03 GiB；客户端全臂统一 `temperature=1.0, top_p=0.95, top_k=64` + `--system-suffix "Reasoning strength: high"`）
  > **Blackwell `sm_120` 必避坑**：`vLLM #51884`（FP32 block scale 断言崩溃）仍未合入修复，**必须显式关闭 DeepGEMM**；且必须同时把 `image` 与 `video` 设为 `0` 才能彻底卸载视觉塔！
  ```fish
  env VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 \
      vllm serve RedHatAI/Muse-Glimmer-30B-FP8-block \
          --revision 982206fc1cded1d2347d400c26149f51e9ab098e \
          --served-model-name muse-glimmer-30b-fp8 \
          --host 127.0.0.1 --port 8000 \
          --tensor-parallel-size 1 --max-model-len 65536 --gpu-memory-utilization 0.90 \
          --enable-prefix-caching --enable-auto-tool-choice \
          --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
          --limit-mm-per-prompt '{"image": 0, "video": 0}' --generation-config auto
  ```
  *(注：若测试加速变体 `nvidia/Muse-Glimmer-30B-NVFP4`，其内置 `generation_config.json` 默认 `do_sample: false`，必须额外追加 `--override-generation-config '{"do_sample":true,"temperature":1.0,"top_p":0.95,"top_k":64}'` 防止静默退化为贪心解码。)*

- **Model 2 技术替补：`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`**（Google 血统 MoE 26B/3.8B 激活，26.67 GiB；注意该权重无音频塔，切勿在 `--limit-mm-per-prompt` 中传 `"audio": 0`）
  ```fish
  vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
      --revision 24225d6fc3613bb4367d1b48953d2c35722c9135 \
      --served-model-name gemma4-26b-a4b-fp8 \
      --host 127.0.0.1 --port 8000 \
      --tensor-parallel-size 1 --max-model-len 65536 --gpu-memory-utilization 0.90 \
      --enable-prefix-caching --enable-auto-tool-choice \
      --tool-call-parser gemma4 --reasoning-parser gemma4 \
      --chat-template examples/tool_chat_template_gemma4.jinja \
      --default-chat-template-kwargs '{"enable_thinking": true}' \
      --limit-mm-per-prompt '{"image": 0, "video": 0}' --generation-config auto
  ```

---

## 2. 本机 Rootless Podman 4 GB 沙箱与 Nix GIS Python

所有代码执行均隔离在无网、只读挂载数据、单容器 4 GB 内存硬上限的 rootless Podman 镜像 `localhost/geo-rsi-sandbox:v1` 中；宿主机侧测试与统计脚本统一使用包含完整 GIS 依赖的 Nix Python 环境。

```fish
# 1. 定义本机 Nix GIS Python 快捷变量（含 geopandas/rasterio/scipy/pyproj/networkx 等）
set -gx NIX_GIS_PY /nix/store/hpmkh1724akn227hdb88g842kjqsdzh9-python3-3.14.10-env/bin/python3

# 2. 运行全套 6 个核心回归测试集（每次修改 runner / 工具 / 生成器后必跑）
for t in tests/test_rq2_runner.py tests/test_evolve_clean.py tests/test_podman_sandbox.py \
         tests/test_rq2_tools.py tests/test_e3_decision.py tests/test_rq2_confirmatory.py
    timeout 120 $NIX_GIS_PY $t; or break
end

# 3. 锁定 Podman OCI 4 GB 沙箱运行评测（连接本机转发的 18000 端口，8 并发）
set -gx GEO_RSI_SANDBOX_MODE podman
set -gx GEO_RSI_OCI_IMAGE localhost/geo-rsi-sandbox:v1
set -gx GEO_RSI_API_URL http://127.0.0.1:18000/v1/chat/completions

# 4. 在无网 OCI 容器内确定性生成基准题池（确保与评测环境字节级一致）
timeout 180 podman run --rm --network=none -v "$PWD:/repo" -w /repo \
    localhost/geo-rsi-sandbox:v1 python3 benchmarks/gen_rq2_rns.py --mode retry
```

---

## 3. `gcloud` / Vertex AI 闭源天花板对照通道

当 `api_base_url` 指向 `aiplatform.googleapis.com`（或显式传 `--api-style vertex`）且未设置静态 `GEO_RSI_API_KEY` 时，`eval_kernel.py` 会自动调用 `gcloud auth print-access-token` 获取 OAuth 令牌，并在后台线程安全地每 **45 分钟（2700s）** 自动续期，长跑不断流：

```fish
# 1. 确保未被旧的静态 API Key 环境变量覆盖，验证 gcloud ADC 令牌可用
set -e GEO_RSI_API_KEY
gcloud config set project gen-lang-client-0280760265
timeout 15 gcloud auth print-access-token >/dev/null; and echo "Vertex ADC OK"

# 2. 调用 Vertex AI OpenAI 兼容端点跑闭源参考基线（项目：gen-lang-client-0280760265）
set -lx VERTEX_URL "https://aiplatform.googleapis.com/v1/projects/gen-lang-client-0280760265/locations/global/endpoints/openapi/chat/completions"

timeout 3600 $NIX_GIS_PY rq2_runner.py \
    --api-style vertex \
    --api-url $VERTEX_URL \
    --model google/gemini-3.8-flash \
    --workers 4
```

---

## 4. `gemini-api` CLI（深研检索、多模态审图与辅助交互）

本机已安装官方 Interactions CLI：`/etc/profiles/per-user/lilya/bin/gemini-api`（配置文件位于 `~/.config/gemini-api/config.yaml`，默认模型 `gemini-4-neon`）。

> **鉴权优先级陷阱**：环境变量 `GEMINI_API_KEY` 会**强制覆盖**系统 Keychain（`[keyring]`）里保存的有效凭据！调用前务必先跑 `whoami` 确认来源；若被失效环境变量覆盖，在 `fish` 中执行 `set -e GEMINI_API_KEY` 即可恢复读取 Keyring。

```fish
set -lx GAPI /etc/profiles/per-user/lilya/bin/gemini-api

# 1. 第一步必查鉴权状态（确认 --api-key 显示 [keyring] 且无意外环境变量覆盖）
set -e GEMINI_API_KEY
$GAPI whoami

# 2. 零开销预览请求结构体（不发网络请求、不扣额度）
$GAPI generate "总结 PEP-495 fold 属性对夏令时算术的影响" --dry-run -o json

# 3. 单次非流式文本生成 + JSON 结构化输出 / 管道输入（适合脚本消费，务必加 --stdin）
$GAPI generate "列出 GTFS frequencies.txt exact_times=1 的边界定义" --stream=false -o json
cat docs/RQ2_SPEC_V0.md | timeout 120 $GAPI generate "检查 O1-O6 是否有遗漏" --stdin --stream=false

# 4. 多模态理解（审阅论文图表 PNG、PDF 或日志文本，使用 -i 可重复传多个文件）
timeout 120 $GAPI analyze "检查这张图的误差棒与图例字号是否符合 NeurIPS 规范" -i figure_draft.png --stream=false

# 5. 生成论文架构示意图草稿（默认使用 gemini-nano-banana-3）
timeout 120 $GAPI image "Clean academic schematic comparing prose prompt channel vs executable tool channel" --dry-run

# 6. 后台启动 Deep Research 托管智能体做文献/基线调研（异步返回 interaction ID，绝不阻塞终端）
$GAPI agent run "Survey 2025-2026 executable tool vs prompt evolution benchmarks in GIS and scientific computing" \
    --agent deep-research-preview-04-2026 --background -o json
# 随后用返回的 ID 查询进度与拉取报告：
# $GAPI agent status <INTERACTION_ID> -o json
```
