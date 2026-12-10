#!/usr/bin/env bash
# Launch the 400-run RQ2 paired benchmark detached on Colab G4 VM against localhost vLLM.
# Usage: bash colab/run_rq2_remote.sh [workers] [limit]
set -uo pipefail
WORKERS="${1:-16}"
LIMIT="${2:-}"
L=/content/logs
mkdir -p "$L"
cd /content/geo_rsi

export GEO_RSI_PYTHON_BIN="/content/venv_gis/bin"
export GEO_RSI_API_URL="http://127.0.0.1:8000/v1/chat/completions"
export GEO_RSI_API_STYLE="vllm"
export GEO_RSI_API_KEY="EMPTY"
export GEO_RSI_SANDBOX_MODE="auto"

EXTRA_ARGS=""
if [ -n "$LIMIT" ]; then
  EXTRA_ARGS="--limit $LIMIT"
fi

echo $$ > "$L/rq2.pid"
/content/venv_gis/bin/python rq2_runner.py \
  --instances-dir /content/geo_rsi/benchmarks/rq2_t1_paired80 \
  --out-dir /content/geo_rsi/runs/rq2_t1_qwen4_paired80 \
  --model qwen4-35b-a3b \
  --workers "$WORKERS" \
  --max-steps 20 \
  --api-base-url "http://127.0.0.1:8000/v1/chat/completions" \
  --api-style vllm \
  $EXTRA_ARGS > "$L/rq2.log" 2>&1
RC=$?
echo "EXIT $RC $(date -u +%T)" > "$L/status_rq2"
exit $RC
