#!/usr/bin/env bash
# Stateless Colab G4 (RTX PRO 6000 96 GB) vLLM Server for native `colab ssh --proxy-mode` forwarding.
# Binds strictly to 127.0.0.1:8000 with Bearer auth; controller forwards via:
#   ssh -N -L 127.0.0.1:18000:127.0.0.1:8000 -o ProxyCommand="colab ssh --proxy-mode -s <sess>" root@colab
# Outputs /content/logs/serve_ready.json and writes SERVE_READY to /content/logs/status_serve.
set -euo pipefail
L=/content/logs
mkdir -p "$L"
exec > >(tee -a "$L/serve_local.log") 2>&1
trap 'echo "SERVE_FAILED $(date -u +%T)" > "$L/status_serve"' ERR
cd /content

REPO="${QWEN_REPO:-Qwen/Qwen4-35B-A3B-FP8}"
SERVED_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
API_KEY="${VLLM_API_KEY:-$(python3 -c 'import secrets; print("sk-geo-" + secrets.token_hex(16))')}"

echo "== Hardware check $(date -u +%T)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
pip install -q uv

if [ ! -x /content/venv_vllm/bin/vllm ]; then
  echo "== Installing vLLM nightly (Qwen4 day-0 support) $(date -u +%T)"
  uv venv -q /content/venv_vllm --python 3.12
  uv pip install -q --python /content/venv_vllm/bin/python --pre -U vllm \
    --extra-index-url https://wheels.vllm.ai/nightly
fi

echo "== Ensuring weights $REPO cached $(date -u +%T)"
HF_REV=$(/content/venv_vllm/bin/python -c "
from huggingface_hub import snapshot_download, HfApi
p = snapshot_download('$REPO')
try:
    rev = HfApi().model_info('$REPO').sha
except Exception:
    rev = 'unknown'
print('WEIGHTS_REV=' + str(rev))
" | tee -a "$L/weights.log" | grep '^WEIGHTS_REV=' | tail -n 1 | cut -d= -f2)

pkill -f 'vllm serve' 2>/dev/null || true
sleep 1

echo "== Starting vllm serve $REPO (rev=$HF_REV, LM-only, fp8 KV, bearer auth) $(date -u +%T)"
export PATH="/content/venv_vllm/bin:$PATH"
nohup setsid vllm serve "$REPO" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port 8000 \
  --api-key "$API_KEY" \
  --trust-remote-code \
  --language-model-only \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --disable-flashinfer-autotune \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --max-num-seqs 32 \
  < /dev/null > "$L/vllm.log" 2>&1 &
echo $! > "$L/vllm.pid"

for i in $(seq 1 180); do
  if curl -sf -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models > /dev/null; then
    echo "== vLLM READY locally at $(date -u +%T)"
    break
  fi
  if ! kill -0 "$(cat "$L/vllm.pid")" 2>/dev/null; then
    echo "== vLLM exited early!"
    tail -50 "$L/vllm.log"
    exit 1
  fi
  sleep 5
done

curl -sf -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models | head -c 300
echo ""

VLLM_VER=$(/content/venv_vllm/bin/python -c "import vllm; print(vllm.__version__)")
python3 - "$API_KEY" "$SERVED_NAME" "$REPO" "$HF_REV" "$VLLM_VER" <<'PY'
import json, sys
from pathlib import Path
Path('/content/logs/serve_ready.json').write_text(json.dumps({
    "api_key": sys.argv[1],
    "model": sys.argv[2],
    "repo": sys.argv[3],
    "hf_revision": sys.argv[4],
    "vllm_version": sys.argv[5],
    "remote_url": "http://127.0.0.1:8000/v1/chat/completions",
}, indent=2) + "\n")
PY
echo "SERVE_READY $(date -u +%T)" > "$L/status_serve"
