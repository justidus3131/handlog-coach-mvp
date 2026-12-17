#!/usr/bin/env bash
set -euo pipefail

# Launch local Gemma-4-31B-IT-NVFP4 via vLLM on port 8001 for Unified HandLog Coach mode.
# Uses --no-enable-flashinfer-autotune to prevent startup OOM on 48GB GPU (~38.6 GiB steady VRAM).

MODEL_DIR="${1:-/home/mgame/llm/models/Gemma-4-31B-IT-NVFP4}"
PORT="${2:-8001}"
GPU_UTIL="${3:-0.8}"
VLLM_ENV="/home/mgame/miniforge3/envs/vllm-py311"

export PATH="${VLLM_ENV}/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="${VLLM_ENV}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "${VLLM_ENV}/bin/vllm" serve "${MODEL_DIR}" \
  --served-model-name gemma-4 \
  --quantization nvfp4 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --no-enable-flashinfer-autotune \
  --host 127.0.0.1 \
  --port "${PORT}"
