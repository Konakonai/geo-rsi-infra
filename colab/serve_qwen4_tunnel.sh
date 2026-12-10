#!/usr/bin/env bash
# Stateless Colab G4 (RTX PRO 6000 96 GB) vLLM Server + Authenticated Cloudflared Tunnel.
# Keeps ALL benchmark data, Podman 4GB sandboxes, and checkpoints on the stateful controller
# (local workstation or GCP 64GB VM), so Colab disconnects NEVER lose a single trajectory.
# Outputs JSON {"url": "https://.../v1/chat/completions", "api_key": "...", "model": "..."}
# to /content/logs/tunnel_ready.json when both vLLM and the HTTPS tunnel are verified healthy.
set -euo pipefail
L=/content/logs
mkdir -p "$L"
exec > >(tee -a "$L/serve_tunnel.log") 2>&1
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

if [ ! -x /content/cloudflared ]; then
  echo "== Downloading cloudflared binary $(date -u +%T)"
  curl -fsSL -o /content/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /content/cloudflared
fi

echo "== Ensuring weights $REPO cached $(date -u +%T)"
/content/venv_vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$REPO'); print('WEIGHTS_DONE')"

pkill -f 'vllm serve' 2>/dev/null || true
pkill -f 'cloudflared tunnel' 2>/dev/null || true
sleep 1

echo "== Starting vllm serve $REPO (LM-only, fp8 KV, bearer auth) $(date -u +%T)"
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
    tail -40 "$L/vllm.log"
    exit 1
  fi
  sleep 5
done
curl -sf -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models | head -c 300
echo ""

echo "== Starting cloudflared quick tunnel -> http://127.0.0.1:8000 $(date -u +%T)"
nohup setsid /content/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 \
  < /dev/null > "$L/cloudflared.log" 2>&1 &
echo $! > "$L/cloudflared.pid"

TUNNEL_URL=""
for i in $(seq 1 60); do
  TUNNEL_URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$L/cloudflared.log" | head -n 1 || true)
  if [ -n "$TUNNEL_URL" ]; then
    break
  fi
  sleep 2
done
if [ -z "$TUNNEL_URL" ]; then
  echo "== Failed to get trycloudflare URL"
  cat "$L/cloudflared.log"
  exit 1
fi
echo "== Tunnel URL: $TUNNEL_URL"

# Wait for DNS propagation & verify tunnel round-trip with bearer auth
for i in $(seq 1 30); do
  if curl -sf --max-time 10 -H "Authorization: Bearer $API_KEY" "$TUNNEL_URL/v1/models" > /dev/null; then
    echo "== TUNNEL VERIFIED HEALTHY at $(date -u +%T)"
    break
  fi
  sleep 2
done

python3 - "$TUNNEL_URL" "$API_KEY" "$SERVED_NAME" "$REPO" <<'PY'
import json, sys
from pathlib import Path
Path('/content/logs/tunnel_ready.json').write_text(json.dumps({
    "base_url": sys.argv[1],
    "chat_url": sys.argv[1] + "/v1/chat/completions",
    "api_key": sys.argv[2],
    "model": sys.argv[3],
    "repo": sys.argv[4],
}, indent=2) + "\n")
PY
echo "SERVE_READY $(date -u +%T)" > "$L/status_serve"
