# `geo-rsi-infra` 本地工具链速查手册（`fish` 语法版）

> **实验红线提醒（必读）**：
> - **RQ2 确认性主实验与 E3 / RQ1 开源进化运行**必须 **100% 锁定在自托管 Colab G4（RTX PRO 6000 96 GB）vLLM + 本机统一 rootless Podman 4 GB 沙箱**（零现金支出，锁定同一 HF commit SHA + `vllm==0.35.0rc1.dev910+g807e9d0be` + 同一 OCI 镜像），**严禁与百炼等商用云 API 混跑**（E2a 实测同权重跨服务端偏差达 `+22.5 pp`）。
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

# 1. 创建命名 G4（RTX PRO 6000 Blackwell 96 GB）会话（务必显式传 -s 命名，无头调用加 </dev/null 防 OAuth 阻塞！）
timeout 75 colab new -s g4_rq2_conf_qwen4 --gpu G4 </dev/null

# 2. 上传参数化服务脚本（gemma4 需同时上传锁定聊天模板）并在远端校验 GPU
colab upload -s g4_rq2_conf_qwen4 colab/serve_model_local.sh /content/serve_model_local.sh </dev/null
colab ssh -s g4_rq2_conf_qwen4 -- 'chmod +x /content/serve_model_local.sh && nvidia-smi --query-gpu=name,memory.total --format=csv' </dev/null

# 3. 跑完任务后先停隧道再停会话（防止自动重连循环触发 colab ssh 自动创建孤儿 CPU 会话），并核验零空烧
timeout 45 colab stop -s g4_rq2_conf_qwen4 </dev/null
timeout 20 colab sessions </dev/null; and timeout 20 colab usage </dev/null
```

### 1.2 原生加密端口转发隧道（`colab ssh --proxy-mode`）

彻底替代易触发 429 限流的 `trycloudflare`，将远端 G4 的 `127.0.0.1:8000` 映射至本机 `127.0.0.1:18000`：

```fish
# 前台保持或由后台任务托管（断连零丢档，所有轨迹状态均落盘本机 runs/）
ssh -N -L 127.0.0.1:18000:127.0.0.1:8000 \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o ProxyCommand="colab ssh --proxy-mode -s g4_rq2_conf_qwen4 --force" \
    root@colab

# 新开终端验证本机隧道连通性（将 /content/logs/serve_ready.json 中的 api_key 写入 chmod 600 文件）
set -gx GEO_RSI_API_KEY (cat .work/g4_conf_qwen4_api_key)
timeout 15 curl -sf -H "Authorization: Bearer $GEO_RSI_API_KEY" http://127.0.0.1:18000/v1/models
```

### 1.3 锁定 `vllm==0.35.0rc1.dev910+g807e9d0be` 的开源模型标准配置（G4 `sm_120`）

生产与确认性实验统一通过 `colab/serve_model_local.sh <qwen4|gemma4>` 安装锁定 wheel **`vllm==0.35.0rc1.dev910+g807e9d0be`** 并启动 `127.0.0.1:8000`（带随机 Bearer Key 与 `/content/logs/serve_ready.json` 溯源输出）：

- **Model 1（确认性主力 MoE）：`Qwen/Qwen4-35B-A3B-FP8`**（`96ea0a8503cae69ab63ba4710bce595e50d2998e`，`max_model_len=131072`，`max_num_seqs=32`，客户端 `temperature=0.2`）
- **Model 2（确认性异构 MoE）：`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`**（`24225d6fc3613bb4367d1b48953d2c35722c9135`，`max_model_len=65536`，`max_num_seqs=24`，客户端 `temperature=1.0, top_p=0.95, top_k=64`）。**必须上传本地锁定模板 `colab/tool_chat_template_gemma4.jinja`** 到 `/content/tool_chat_template_gemma4.jinja`（脚本强制校验 SHA-256 `afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927`；切勿在 `--limit-mm-per-prompt` 中传 `"audio": 0`）。
- **已淘汰候选：`RedHatAI/Muse-Glimmer-30B-FP8-block`**（Stage 3 实测吞吐仅 `27.8 rph`，未通过 `>= 60 rph` 门控，由 `gemma4` 80.4 rph 替代；如复现历史实验，Blackwell `sm_120` 仍需 `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0`）。

### 1.4 Colab G4 实测费率、Stage 6 实证基准与安全重试策略

- **Stage 6 确认性实测 CU 与吞吐基准（`3,600/3,600` 全量完成，`0` `transport_error`，`12.35 CU/hr`）**：
  - **`qwen4`（`R/N/S` 共 `1,800` rollouts + 冷启动）**：实耗 **`91.16 CU`**（**`0.051 CU/rollout`**），实测吞吐 **`163–330 rph`**（`R: 323.6`, `N: 330.0`, `S: 162.9 rph`）。
  - **`gemma4`（`R/N/S` 共 `1,800` rollouts + 原地热切 + 24h 回收重配冷启动）**：实耗 **`228.06 CU`**（**`0.127 CU/rollout`**），实测吞吐 **`87–129 rph`**（`R: 115.8`, `N: 129.1`, `S: ~87 rph`）。
  - **两模型合计**：**`319.22 CU / 3,600 = 0.089 CU/rollout`**（账号余额 `764.95 -> 445.73 CU`，净余 `445.73 CU`）。
- **单账号 1 台 G4 并发硬上限（`HTTP 412 Precondition Failed`）**：Stage 6 实测在已有 1 台活跃 G4 时尝试分配第 2 台 G4 会立刻返回 `HTTP 412 Precondition Failed`（非 503 容量不足）。因此多模型长跑应优先采用 **§1.6 温机原地热切（Warm-VM Hot-Swap）**，切勿先停机再重新抢 G4。
- **24 小时 Colab Pro+ VM 整点硬回收机制**：Stage 6 实测单台 G4 VM（`g4_rq2_conf_qwen4`，`2026-12-15 12:01:31Z` 创建）在满 **24 小时整点**（`2026-12-16 12:01:42Z`）被远端强制回收断开。挂载 `colab/watchdog_vllm.sh` 后于 **15 秒内**干净中止 runner（`WD_RC=10, RUNNER_RC=143`），**写入 `0` 条 `transport_error`**（`0` 次人工清洗）。**注意**：VM 停机或被回收时必须立即 `kill` 本地自动重连 SSH 隧道循环，否则 `colab ssh --proxy-mode -s <sess>` 在找不到旧会话时会自动创建一个默认 CPU 标准会话。
- **G4 / H100 共享 GPU 容量池**：实测当 Colab 后端对 `POST /tun/m/assign?variant=GPU&accelerator=G4` 返回 30.5s HTML `HTTP 503 Service Unavailable` 时，`--gpu H100` 同样 503（两者共享上游 GPU 配额池，切 H100 无法绕过 G4 容量紧张且单价更高，确认性阶段一律只用 `--gpu G4`）。
- **0-CU 账号/通道健康诊断**：区分"上游 GPU 池饱和"与"账号/OAuth/Tunnel 异常"时，先运行 `colab test-public-api` 并做一次 0-CU CPU 探针，测完立刻停止：
  ```fish
  timeout 20 colab test-public-api </dev/null
  timeout 20 colab usage </dev/null
  # 0-CU CPU 连通性探针（确认 200 OK 后立即释放）
  timeout 45 colab new -s diag_cpu </dev/null; and timeout 30 colab stop -s diag_cpu </dev/null
  timeout 20 colab sessions </dev/null
  ```
- **安全重试节奏（防触发 `outcome=5` 限流）**：
  - 短窗口试探（< 1 小时）：**`120–180s` 随机抖动**。
  - 跨小时 / 过夜等待：**`180–300s` 随机抖动**（严禁紧密循环高频请求，避免触发 Colab `outcome=5` 账号级冷却）。
  - 每次 `colab new` 失败或超时后，必须立刻执行 `timeout 20 colab sessions </dev/null` 确认未产生孤儿会话。

### 1.5 `mihomo` 运行时临时切线（仅内存读取密钥，绝不落盘）

当需要临时排查区域出口对 Colab 的影响时，通过本机 `mihomo` REST API（`127.0.0.1:9090`）查询与切换 `Google` 策略组。**严禁修改 `/run/mihomo/config.yaml`，严禁在终端、日志或命令参数中打印/写入 `secret`**；切换前必须先测延迟，探针失败后立刻切回默认节点 `US Fixed IP`（注意：`TR-URnetwork` 实测 `504` 不可用，切勿选中）：

```fish
# 1. 只读检查 Google 策略组当前节点与候选节点延迟（密钥仅在 Python 内存中读取）
python3 -c '
import json, re, subprocess, urllib.parse, urllib.request
cfg = subprocess.check_output(["sudo", "-n", "cat", "/run/mihomo/config.yaml"], text=True)
secret = re.search(r"^\s*secret\s*:\s*[\x27\"]?([^\x27\"\n#]+)[\x27\"]?", cfg, re.M).group(1).strip()
hdr = {"Authorization": f"Bearer {secret}"}
def get(p):
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:9090{p}", headers=hdr), timeout=10) as r:
        return json.loads(r.read().decode())
g = get("/proxies/Google")
print("Google.now =", g.get("now"), "all =", g.get("all"))
for node in ("US Fixed IP", "JP-Azure"):
    q = urllib.parse.quote(node, safe="")
    print(node, get(f"/proxies/{q}/delay?timeout=5000&url=https://www.gstatic.com/generate_204"))
'

# 2. 临时切至 JP-Azure 探针并在失败时自动恢复 US Fixed IP（fish 封装示例）
python3 -c '
import json, re, subprocess, urllib.parse, urllib.request
cfg = subprocess.check_output(["sudo", "-n", "cat", "/run/mihomo/config.yaml"], text=True)
secret = re.search(r"^\s*secret\s*:\s*[\x27\"]?([^\x27\"\n#]+)[\x27\"]?", cfg, re.M).group(1).strip()
hdr = {"Authorization": f"Bearer {secret}", "Content-Type": "application/json"}
def req(m, p, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:9090{p}", data=(json.dumps(body).encode() if body else None), headers=hdr, method=m)
    with urllib.request.urlopen(r, timeout=10) as resp:
        raw = resp.read().decode()
        return resp.status, (json.loads(raw) if raw else {})
st, d = req("GET", "/proxies/" + urllib.parse.quote("JP-Azure", safe="") + "/delay?timeout=5000&url=https://www.gstatic.com/generate_204")
assert "delay" in d, f"JP-Azure unhealthy: {st} {d}"
req("PUT", "/proxies/Google", {"name": "JP-Azure"})
rc = 1
try:
    rc = subprocess.run(["timeout", "75", "colab", "new", "-s", "g4_rq2_conf_qwen4", "--gpu", "G4"], stdin=subprocess.DEVNULL).returncode
finally:
    if rc != 0:
        req("PUT", "/proxies/Google", {"name": "US Fixed IP"})
        print("Restored Google -> US Fixed IP")
'
```

### 1.6 温机原地热切（Warm-VM In-Place Hot-Swap：`qwen4 -> gemma4`）与双 G4 备注

由于 Colab 账号实测受 **`HTTP 412 Precondition Failed` 单 G4 并发上限**制约，顺序切换模型时**绝不销毁已抢到的活体 G4 VM**，直接原地热切（Stage 6 实测 `qwen4 -> gemma4` 仅耗时 **`3m 36s`**，零 503 重分配风险，复用已安装的锁定 `venv_vllm`）：

```fish
# 0. 宿主机仓库洁净预检（确认性运行严禁 --allow-dirty）
git status --porcelain --untracked-files=no

# 1. 在活体 G4 会话上停止旧 vLLM，确认显存归 0 且 /content 磁盘空间充裕（>= 50 GB）
set -l SESS g4_rq2_conf_qwen4
timeout 30 colab ssh -s $SESS -- 'pkill -f "vllm serve" || true; sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader; df -h /content' </dev/null

# 2. 上传锁定 Gemma 4 聊天模板并在远端校验 SHA-256（防模板漂移）
timeout 45 colab upload -s $SESS colab/tool_chat_template_gemma4.jinja /content/tool_chat_template_gemma4.jinja </dev/null
timeout 30 colab ssh -s $SESS -- 'sha256sum /content/tool_chat_template_gemma4.jinja' </dev/null
# 期望值：afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927

# 3. 后台原地启动新模型 profile（复用 /content/venv_vllm），等待 SERVE_READY
timeout 30 colab ssh -s $SESS -- 'nohup bash /content/serve_model_local.sh gemma4 >/content/logs/boot_gemma4.out 2>&1 </dev/null &' </dev/null
timeout 30 colab ssh -s $SESS -- 'cat /content/logs/status_serve' </dev/null

# 4. 拉取 serve_ready.json，提取新 Bearer Key 落盘 chmod 600，并将脱敏溯源写入 runs/
timeout 45 colab download -s $SESS /content/logs/serve_ready.json .work/serve_ready_tmp.json </dev/null
python3 -c '
import json, os, pathlib
d = json.loads(pathlib.Path(".work/serve_ready_tmp.json").read_text())
key = d.pop("api_key")
kp = pathlib.Path(".work/g4_conf_gemma4_api_key")
kp.write_text(key + "\n"); os.chmod(kp, 0o600)
pathlib.Path("runs/rq2_confirmatory/serve_provenance_gemma4.json").write_text(json.dumps(d, indent=2) + "\n")
print("Hot-swap provenance saved; sha256 =", d.get("chat_template_sha256"))
'
rm -f .work/serve_ready_tmp.json

# 5. 使用新 Key 验证现有 :18000 隧道已切至 gemma4-26b-a4b-fp8（无需重建 SSH 隧道）
set -gx GEO_RSI_API_KEY (cat .work/g4_conf_gemma4_api_key)
printf 'header = "Authorization: Bearer %s"\n' $GEO_RSI_API_KEY | timeout 15 curl -fsS -K - http://127.0.0.1:18000/v1/models

# 6. 跑完所有家族后：先 kill 隧道进程，再立刻释放 Colab VM 并核验零残余
timeout 45 colab stop -s $SESS </dev/null
timeout 20 colab sessions </dev/null; and timeout 20 colab usage </dev/null
```

> **注（24h 窗口提醒）**：若单台 VM 累计运行接近 24 小时，待 `watchdog_vllm.sh` 捕获回收中止后，按 §1.1 清理孤儿 Podman 容器、停止重连循环、重新 `colab new -s g4_rq2_conf_gemma4 --gpu G4 </dev/null` 并校验新 `serve_ready.json` 与既有 `serve_provenance_gemma4.json` 逐字段一致后直接断点续跑（`CACHED` 自动跳过已完成 rollout）。

### 1.7 P3 外部 vLLM 看门狗与 P4 `transport_error` 子类排查

- **P3 隧道看门狗（`colab/watchdog_vllm.sh`）**：`run_rq2_confirmatory.py` 冻结代码在隧道彻底断连时会做 `3 × 3` 重试（约 `41–44s/job`）并落盘 `attempt_retries_used=2` 的 `transport_error`。启动 runner 时并行挂载看门狗，连续 `2` 次 `/v1/models` 非 200 探针即 `SIGTERM`（10s 未退则 `SIGKILL`）终止 runner 并以退出码 `10` 返回，防止排空任务队列：
  ```fish
  set -lx GEO_RSI_API_KEY (cat .work/g4_conf_qwen4_api_key)

  # 后台启动确认性 runner 并捕获其 PID（fish 使用 $last_pid）
  $NIX_GIS_PY run_rq2_confirmatory.py \
      --profile qwen4 --families R --workers 12 \
      --api-base-url http://127.0.0.1:18000/v1/chat/completions --api-style vllm \
      > .work/conf_qwen4_R.log 2>&1 &
  set -l RUNNER_PID $last_pid

  # 挂载 P3 看门狗（15s 轮询，连续 2 次失败终止 runner 并返回码 10；runner 正常结束则返回 0）
  colab/watchdog_vllm.sh \
      --url http://127.0.0.1:18000/v1/models \
      --pid $RUNNER_PID \
      --api-key-env GEO_RSI_API_KEY \
      --interval 15 --max-fails 2 --timeout 10
  set -l WD_STATUS $status
  echo "watchdog_status=$WD_STATUS (0=runner_exited, 10=tunnel_aborted)"
  ```
- **P4 按臂统计 `transport_error` 子类（`connect_error` / `read_timeout` / `http_5xx` / `other`）**：在确认性目录或 pilot 目录上盲审运行健康度（不读通过率），同时检查 `result.json` 与 `log.jsonl` 中的异常原文及 `llm_turns==0` 计数：
  ```fish
  # 将目标目录替换为 runs/rq2_confirmatory/qwen4/S 或 runs/rq2_pilot_retry_v2/qwen4/S
  set -l TARGET_DIR runs/rq2_confirmatory/qwen4/S
  python3 -c '
  import collections, json, pathlib, sys
  root = pathlib.Path(sys.argv[1])
  tab = collections.defaultdict(collections.Counter)
  for rf in sorted(root.glob("*/*/result.json")):
      arm = rf.parent.parent.name
      d = json.loads(rf.read_text(encoding="utf-8"))
      term = d.get("termination", "")
      if term not in ("transport_error", "api_error"):
          continue
      err = str(d.get("error") or "")
      lf = rf.parent / "log.jsonl"
      if not err and lf.exists():
          for line in lf.read_text(encoding="utf-8").splitlines():
              rec = json.loads(line)
              if rec.get("event") in ("transport_error", "api_error") and rec.get("error"):
                  err = str(rec["error"])
      low = err.lower()
      if any(k in low for k in ("connecterror", "connection refused", "connection reset", "remoteprotocolerror")):
          sub = "connect_error"
      elif any(k in low for k in ("readtimeout", "timed out", "timeout")):
          sub = "read_timeout"
      elif any(k in low for k in ("http 5", "500", "502", "503", "504", "overloaded", "rate", "429")):
          sub = "http_5xx"
      else:
          sub = "other"
      tab[arm][sub] += 1
      if int(d.get("llm_turns") or 0) == 0:
          tab[arm]["llm_turns_0"] += 1
  for arm in sorted(tab):
      print(arm, dict(tab[arm]))
  ' $TARGET_DIR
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
