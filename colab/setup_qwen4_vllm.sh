#!/usr/bin/env bash
# Set up a Colab G4 (RTX PRO 6000 96 GB) VM for geo-rsi-infra and serve Qwen/Qwen4-35B-A3B-FP8 via vLLM.
# Designed to be started detached so it survives `colab exec` timeouts.
# Progress: /content/logs/setup.log; status: SETUP_DONE / SETUP_FAILED in /content/logs/status_setup.
set -euo pipefail
L=/content/logs
mkdir -p "$L"
exec > >(tee -a "$L/setup.log") 2>&1
trap 'echo "SETUP_FAILED $(date -u +%T)" > "$L/status_setup"' ERR
cd /content

REPO="${QWEN_REPO:-Qwen/Qwen4-35B-A3B-FP8}"
SERVED_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"

echo "== Hardware check $(date -u +%T)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h /content | tail -1
nproc
free -g | head -2
which bwrap || true
pip install -q uv

echo "== Installing vLLM nightly (Qwen4 day-0 support) $(date -u +%T)"
uv venv -q /content/venv_vllm --python 3.12
uv pip install -q --python /content/venv_vllm/bin/python --pre -U vllm \
  --extra-index-url https://wheels.vllm.ai/nightly
/content/venv_vllm/bin/python -c "import vllm, transformers, torch; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)"

echo "== Downloading weights $REPO in background $(date -u +%T)"
nohup /content/venv_vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$REPO'); print('WEIGHTS_DONE')" \
  > "$L/weights.log" 2>&1 &
WPID=$!

echo "== Installing GIS sandbox venv (with scipy, rasterio, xarray, netCDF4) $(date -u +%T)"
uv venv -q /content/venv_gis --python 3.12
uv pip install -q --python /content/venv_gis/bin/python \
  geopandas shapely pyproj pyogrio rasterio pandas numpy scipy networkx matplotlib httpx xarray netCDF4
/content/venv_gis/bin/python -c "import geopandas, rasterio, scipy, xarray, httpx; print('GIS venv OK: scipy', scipy.__version__, 'rasterio', rasterio.__version__)"

wait "$WPID"
tail -5 "$L/weights.log"
grep -q WEIGHTS_DONE "$L/weights.log"

start_vllm() {
  local kv_dtype="$1"
  echo "== Starting vllm serve $REPO (kv_cache_dtype=$kv_dtype) $(date -u +%T)"
  export PATH="/content/venv_vllm/bin:$PATH"
  export CUDA_HOME=/usr/local/cuda
  nohup setsid vllm serve "$REPO" \
    --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port 8000 \
    --trust-remote-code \
    --language-model-only \
    --enable-prefix-caching \
    --tensor-parallel-size 1 \
    --max-model-len 131072 \
    --gpu-memory-utilization 0.90 \
    --disable-flashinfer-autotune \
    --kv-cache-dtype "$kv_dtype" \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --max-num-seqs 32 \
    < /dev/null > "$L/vllm.log" 2>&1 &
  echo $! > "$L/vllm.pid"
  for _ in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/v1/models > /dev/null; then
      echo "== vLLM READY (kv=$kv_dtype) $(date -u +%T)"
      return 0
    fi
    if ! kill -0 "$(cat "$L/vllm.pid")" 2> /dev/null; then
      echo "== vLLM exited early with kv=$kv_dtype"
      tail -40 "$L/vllm.log"
      return 1
    fi
    sleep 5
  done
  return 1
}

if start_vllm nvfp4; then
  echo "SETUP_DONE nvfp4 $(date -u +%T)" > "$L/status_setup"
  exit 0
fi

echo "== Retrying vLLM with kv_cache_dtype=fp8 fallback $(date -u +%T)"
if start_vllm fp8; then
  echo "SETUP_DONE fp8 $(date -u +%T)" > "$L/status_setup"
  exit 0
fi

echo "== Retrying vLLM with minimal flags (auto kv) $(date -u +%T)"
export PATH="/content/venv_vllm/bin:$PATH"
nohup setsid vllm serve "$REPO" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --max-num-seqs 32 \
  < /dev/null > "$L/vllm.log" 2>&1 &
echo $! > "$L/vllm.pid"
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models > /dev/null; then
    echo "== vLLM READY (auto kv) $(date -u +%T)"
    echo "SETUP_DONE auto $(date -u +%T)" > "$L/status_setup"
    exit 0
  fi
  if ! kill -0 "$(cat "$L/vllm.pid")" 2> /dev/null; then
    tail -50 "$L/vllm.log"
    echo "SETUP_FAILED $(date -u +%T)" > "$L/status_setup"
    exit 1
  fi
  sleep 5
done
echo "SETUP_FAILED timeout $(date -u +%T)" > "$L/status_setup"
exit 1
