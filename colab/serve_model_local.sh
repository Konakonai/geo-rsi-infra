#!/usr/bin/env bash
# Parameterized Stateless Colab G4 (RTX PRO 6000 96 GB, sm_120) vLLM Server.
# Supports MODEL_PROFILE=qwen4|muse30b|gemma4 (env var or $1), pinned to vllm==0.35.0rc1.dev910+g807e9d0be.
# Binds strictly to 127.0.0.1:8000 with Bearer auth for native `colab ssh --proxy-mode`:
#   ssh -N -L 127.0.0.1:18000:127.0.0.1:8000 -o ProxyCommand="colab ssh --proxy-mode -s <sess>" root@colab
# Outputs /content/logs/serve_ready.json and writes SERVE_READY to /content/logs/status_serve.
set -euo pipefail

MODEL_PROFILE="${1:-${MODEL_PROFILE:-qwen4}}"
TARGET_VLLM_VER="${VLLM_VERSION:-0.35.0rc1.dev910+g807e9d0be}"
VLLM_WHEEL_URL="${VLLM_WHEEL_URL:-https://wheels.vllm.ai/807e9d0be300ded3a7f648eed0f603242e075d9f/vllm-0.35.0rc1.dev910%2Bg807e9d0be-cp311-abi3-manylinux_2_28_x86_64.whl}"

L=/content/logs
mkdir -p "$L"
exec > >(tee -a "$L/serve_local_${MODEL_PROFILE}.log") 2>&1
fail() {
  echo "== ERROR: $*"
  echo "SERVE_FAILED ${MODEL_PROFILE} $(date -u +%T)" > "$L/status_serve"
  exit 1
}
trap 'echo "SERVE_FAILED ${MODEL_PROFILE} $(date -u +%T)" > "$L/status_serve"' ERR
cd /content

API_KEY="${VLLM_API_KEY:-$(python3 -c 'import secrets; print("sk-geo-" + secrets.token_hex(16))')}"

echo "== Hardware check (profile=${MODEL_PROFILE}) $(date -u +%T)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
pip install -q uv

CUR_VLLM_VER=""
if [ -x /content/venv_vllm/bin/python ]; then
  CUR_VLLM_VER=$(/content/venv_vllm/bin/python -c "import vllm; print(vllm.__version__)" 2>/dev/null || true)
fi
if [ "$CUR_VLLM_VER" != "$TARGET_VLLM_VER" ] || [ ! -x /content/venv_vllm/bin/vllm ]; then
  echo "== Installing pinned vLLM ${TARGET_VLLM_VER} (was: ${CUR_VLLM_VER:-none}) $(date -u +%T)"
  if [ ! -x /content/venv_vllm/bin/python ]; then
    uv venv -q /content/venv_vllm --python 3.12
  fi
  if [ -n "$VLLM_WHEEL_URL" ]; then
    uv pip install -q --python /content/venv_vllm/bin/python \
      --prerelease=allow --index-strategy unsafe-best-match \
      "$VLLM_WHEEL_URL" \
      --extra-index-url https://wheels.vllm.ai/807e9d0be300ded3a7f648eed0f603242e075d9f
  else
    uv pip install -q --python /content/venv_vllm/bin/python "vllm==${TARGET_VLLM_VER}"
  fi
fi

VLLM_VER=$(/content/venv_vllm/bin/python -c "import vllm; print(vllm.__version__)")
echo "== Active vLLM version: ${VLLM_VER}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHAT_TEMPLATE_SHA256=""
PROFILE_ARGS=()
case "$MODEL_PROFILE" in
  qwen4)
    REPO="${MODEL_REPO:-Qwen/Qwen4-35B-A3B-FP8}"
    REVISION="${MODEL_REVISION:-96ea0a8503cae69ab63ba4710bce595e50d2998e}"
    SERVED_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
    EFF_MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
    EFF_MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
    PROFILE_ARGS=(
      --trust-remote-code
      --language-model-only
      --kv-cache-dtype fp8
      --disable-flashinfer-autotune
      --max-model-len "$EFF_MAX_MODEL_LEN"
      --tool-call-parser qwen4
      --reasoning-parser qwen4
      --max-num-seqs "$EFF_MAX_NUM_SEQS"
    )
    ;;
  muse30b)
    REPO="${MODEL_REPO:-RedHatAI/Muse-Glimmer-30B-FP8-block}"
    REVISION="${MODEL_REVISION:-982206fc1cded1d2347d400c26149f51e9ab098e}"
    SERVED_NAME="${SERVED_MODEL_NAME:-muse-glimmer-30b-fp8}"
    EFF_MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
    EFF_MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
    # Mandatory on Blackwell sm_120 (vLLM #51884 FP32 block-scale assert)
    export VLLM_USE_DEEP_GEMM=0
    export VLLM_MOE_USE_DEEP_GEMM=0
    PROFILE_ARGS=(
      --max-model-len "$EFF_MAX_MODEL_LEN"
      --disable-flashinfer-autotune
      --attention-backend FLASHINFER
      --tool-call-parser muse_glimmer
      --reasoning-parser muse_glimmer
      --limit-mm-per-prompt '{"image": 0, "video": 0}'
      --generation-config auto
      --max-num-seqs "$EFF_MAX_NUM_SEQS"
    )
    ;;
  gemma4)
    REPO="${MODEL_REPO:-RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic}"
    REVISION="${MODEL_REVISION:-24225d6fc3613bb4367d1b48953d2c35722c9135}"
    SERVED_NAME="${SERVED_MODEL_NAME:-gemma4-26b-a4b-fp8}"
    EFF_MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
    EFF_MAX_NUM_SEQS="${MAX_NUM_SEQS:-24}"
    EXPECTED_TMPL_SHA="afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927"
    CHAT_TEMPLATE_PATH=""
    for cand in "${GEMMA4_CHAT_TEMPLATE:-}" "$SCRIPT_DIR/tool_chat_template_gemma4.jinja" "/content/tool_chat_template_gemma4.jinja"; do
      if [ -n "$cand" ] && [ -s "$cand" ]; then
        CHAT_TEMPLATE_PATH="$cand"
        break
      fi
    done
    if [ -z "$CHAT_TEMPLATE_PATH" ]; then
      CHAT_TEMPLATE_PATH="$L/tool_chat_template_gemma4.jinja"
      echo "== Fetching pinned tool_chat_template_gemma4.jinja (vLLM commit 807e9d0be) $(date -u +%T)"
      curl -fsSL --max-time 30 \
        "https://raw.githubusercontent.com/vllm-project/vllm/807e9d0be300ded3a7f648eed0f603242e075d9f/examples/tool_chat_template_gemma4.jinja" \
        -o "$CHAT_TEMPLATE_PATH"
    fi
    if [ ! -s "$CHAT_TEMPLATE_PATH" ]; then
      fail "missing Gemma 4 chat template at $CHAT_TEMPLATE_PATH"
    fi
    CHAT_TEMPLATE_SHA256=$(sha256sum "$CHAT_TEMPLATE_PATH" | awk '{print $1}')
    if [ "$CHAT_TEMPLATE_SHA256" != "$EXPECTED_TMPL_SHA" ]; then
      fail "Gemma 4 chat template SHA-256 mismatch: got $CHAT_TEMPLATE_SHA256 expected $EXPECTED_TMPL_SHA"
    fi
    echo "== Verified Gemma 4 chat template: $CHAT_TEMPLATE_PATH (sha256=$CHAT_TEMPLATE_SHA256)"
    PROFILE_ARGS=(
      --max-model-len "$EFF_MAX_MODEL_LEN"
      --disable-flashinfer-autotune
      --attention-backend FLASHINFER
      --tool-call-parser gemma4
      --reasoning-parser gemma4
      --chat-template "$CHAT_TEMPLATE_PATH"
      --default-chat-template-kwargs '{"enable_thinking": true}'
      --limit-mm-per-prompt '{"image": 0, "video": 0}'
      --generation-config auto
      --max-num-seqs "$EFF_MAX_NUM_SEQS"
    )
    ;;
  *)
    echo "ERROR: unknown MODEL_PROFILE='${MODEL_PROFILE}' (expected: qwen4 | muse30b | gemma4)" >&2
    exit 2
    ;;
esac

echo "== Ensuring pinned weights ${REPO}@${REVISION} cached $(date -u +%T)"
HF_REV=$(/content/venv_vllm/bin/python - "$REPO" "$REVISION" <<'PY' | tee -a "$L/weights.log" | grep '^WEIGHTS_REV=' | tail -n 1 | cut -d= -f2
import sys
from huggingface_hub import HfApi, snapshot_download

repo, rev = sys.argv[1], sys.argv[2]
snapshot_download(repo, revision=rev)
try:
    resolved = HfApi().model_info(repo, revision=rev).sha or rev
except Exception:
    resolved = rev
print("WEIGHTS_REV=" + str(resolved))
PY
)

pkill -f 'vllm serve' 2>/dev/null || true
sleep 1

echo "== Starting vllm serve ${REPO}@${HF_REV} (profile=${MODEL_PROFILE}, served=${SERVED_NAME}, bearer auth) $(date -u +%T)"
export PATH="/content/venv_vllm/bin:$PATH"
nohup setsid vllm serve "$REPO" \
  --revision "$REVISION" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port 8000 \
  --api-key "$API_KEY" \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  "${PROFILE_ARGS[@]}" \
  < /dev/null > "$L/vllm.log" 2>&1 &
echo $! > "$L/vllm.pid"

READY=0
for _ in $(seq 1 180); do
  if curl -sf --max-time 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models > /dev/null; then
    echo "== vLLM READY locally at $(date -u +%T)"
    READY=1
    break
  fi
  if ! kill -0 "$(cat "$L/vllm.pid")" 2>/dev/null; then
    tail -50 "$L/vllm.log"
    fail "vLLM exited early!"
  fi
  sleep 5
done

if [ "$READY" -ne 1 ]; then
  tail -50 "$L/vllm.log"
  fail "vLLM did not become ready within 900s"
fi

curl -sf --max-time 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models | head -c 400
echo ""

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)
python3 - "$MODEL_PROFILE" "$API_KEY" "$SERVED_NAME" "$REPO" "$HF_REV" "$VLLM_VER" "$GPU_NAME" "$EFF_MAX_MODEL_LEN" "$EFF_MAX_NUM_SEQS" "$CHAT_TEMPLATE_SHA256" <<'PY'
import json, sys
from pathlib import Path
tmpl_sha = sys.argv[10] or None
Path('/content/logs/serve_ready.json').write_text(json.dumps({
    "profile": sys.argv[1],
    "api_key": sys.argv[2],
    "model": sys.argv[3],
    "repo": sys.argv[4],
    "hf_revision": sys.argv[5],
    "vllm_version": sys.argv[6],
    "gpu_name": sys.argv[7],
    "max_model_len": int(sys.argv[8]),
    "max_num_seqs": int(sys.argv[9]),
    "chat_template_sha256": tmpl_sha,
    "remote_url": "http://127.0.0.1:8000/v1/chat/completions",
}, indent=2) + "\n")
PY
echo "SERVE_READY ${MODEL_PROFILE} $(date -u +%T)" > "$L/status_serve"
