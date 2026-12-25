#!/usr/bin/env bash
# Week-1 Colab G4 (RTX PRO 6000 96 GB) high-ROI experiment suite on local vLLM Qwen/Qwen4-35B-A3B-FP8.
# Runs detached after setup_qwen4_vllm.sh finishes.
# Outputs compact tarball at /content/g4_week1_results.tar.gz and writes SUITE_DONE to /content/logs/status_suite.
set -euo pipefail
L=/content/logs
mkdir -p "$L"
exec > >(tee -a "$L/suite.log") 2>&1
trap 'echo "SUITE_FAILED $(date -u +%T)" > "$L/status_suite"' ERR

cd /content/geo-rsi-infra
export GEO_RSI_API_URL="http://127.0.0.1:8000/v1/chat/completions"
export GEO_RSI_API_STYLE="vllm"
export GEO_RSI_API_KEY="EMPTY"
export GEO_RSI_SANDBOX_MODE="auto"
export GEO_RSI_PYTHON_BIN="/content/venv_gis/bin"
PY="/content/venv_gis/bin/python"

echo "== Verify vLLM endpoint health $(date -u +%T)"
curl -sf http://127.0.0.1:8000/v1/models | head -c 400
echo ""

echo "== 1/3: Qwen4-35B-A3B-FP8 baseline on Week-2 15-task prototype (3 repeats = 45 runs, 16 workers) $(date -u +%T)"
"$PY" scripts/archive/eval_models.py \
  --instances-dir benchmarks/week2_proto15 \
  --out-dir runs/g4_proto15_qwen4_r3 \
  --model qwen4-35b-a3b \
  --repeats 3 \
  --workers 16 \
  --max-steps 25 \
  --api-base-url "$GEO_RSI_API_URL" \
  --api-style vllm

echo "== 2/3: Clean v2 RQ1 smoke pilot — evolve-tools (seed 1, 5 rounds, 4-city T1 split) $(date -u +%T)"
TRAIN_CASES="t1_001_vie_nat,t1_002_vie_nat,t1_003_vie_nat,t1_011_vie_prb,t1_012_vie_prb,t1_013_vie_prb,t1_021_ber_nat,t1_022_ber_nat,t1_023_ber_nat,t1_031_ber_prb,t1_032_ber_prb,t1_033_ber_prb"
SEL_CASES="t1_004_vie_nat,t1_005_vie_nat,t1_006_vie_nat,t1_014_vie_prb,t1_015_vie_prb,t1_016_vie_prb,t1_024_ber_nat,t1_025_ber_nat,t1_026_ber_nat,t1_034_ber_prb,t1_035_ber_prb,t1_036_ber_prb"
HELDOUT_CASES="t1_041_hel_nat,t1_042_hel_nat,t1_043_hel_nat,t1_044_hel_nat,t1_051_hel_prb,t1_052_hel_prb,t1_053_hel_prb,t1_054_hel_prb,t1_061_mel_nat,t1_062_mel_nat,t1_063_mel_nat,t1_064_mel_nat,t1_071_mel_prb,t1_072_mel_prb,t1_073_mel_prb,t1_074_mel_prb"

"$PY" evolve.py \
  --exp rq1_pilot_tools_s1 \
  --mode tools \
  --rounds 5 \
  --cases-dir benchmarks/rq2_t1_paired80 \
  --train-cases "$TRAIN_CASES" \
  --selection-cases "$SEL_CASES" \
  --heldout-cases "$HELDOUT_CASES" \
  --train-attempts 2 \
  --selection-attempts 2 \
  --heldout-attempts 3 \
  --workers 16 \
  --model qwen4-35b-a3b \
  --api-base-url "$GEO_RSI_API_URL" \
  --api-style vllm

echo "== 3/3: Clean v2 RQ1 smoke pilot — evolve-prompt (seed 1, 5 rounds, 4-city T1 split) $(date -u +%T)"
"$PY" evolve.py \
  --exp rq1_pilot_prompt_s1 \
  --mode prompt \
  --rounds 5 \
  --cases-dir benchmarks/rq2_t1_paired80 \
  --train-cases "$TRAIN_CASES" \
  --selection-cases "$SEL_CASES" \
  --heldout-cases "$HELDOUT_CASES" \
  --train-attempts 2 \
  --selection-attempts 2 \
  --heldout-attempts 3 \
  --workers 16 \
  --model qwen4-35b-a3b \
  --api-base-url "$GEO_RSI_API_URL" \
  --api-style vllm

echo "== Packing results tarball $(date -u +%T)"
tar -czf /content/g4_week1_results.tar.gz \
  runs/g4_proto15_qwen4_r3/config.json \
  runs/g4_proto15_qwen4_r3/summary.json \
  runs/g4_proto15_qwen4_r3/records.json \
  evolution/rq1_pilot_tools_s1/config.json \
  evolution/rq1_pilot_tools_s1/lineage.json \
  evolution/rq1_pilot_tools_s1/rsi_tax.json \
  evolution/rq1_pilot_tools_s1/gen_*/genome.json \
  evolution/rq1_pilot_tools_s1/gen_*/diff_from_parent.patch \
  evolution/rq1_pilot_tools_s1/gen_*/tools \
  evolution/rq1_pilot_prompt_s1/config.json \
  evolution/rq1_pilot_prompt_s1/lineage.json \
  evolution/rq1_pilot_prompt_s1/rsi_tax.json \
  evolution/rq1_pilot_prompt_s1/gen_*/genome.json \
  evolution/rq1_pilot_prompt_s1/gen_*/diff_from_parent.patch \
  2>/dev/null || tar -czf /content/g4_week1_results.tar.gz runs/g4_proto15_qwen4_r3 evolution/rq1_pilot_tools_s1 evolution/rq1_pilot_prompt_s1

ls -lh /content/g4_week1_results.tar.gz
echo "SUITE_DONE $(date -u +%T)" > "$L/status_suite"
