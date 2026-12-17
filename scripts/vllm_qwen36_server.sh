#!/usr/bin/env bash
set -euo pipefail

# Launch local nvidia/Qwen3.6-35B-A3B-NVFP4 via vLLM on port 8001 for Unified HandLog Coach mode.
# Native multimodal MoE (35B total / 3B active, vision + FP8 attn + W4A16_NVFP4 experts).

MODEL_DIR="${1:-/home/mgame/llm/models/Qwen3.6-35B-A3B-NVFP4}"
PORT="${2:-8001}"
GPU_UTIL="${3:-0.78}"
VLLM_ENV="/home/mgame/miniforge3/envs/vllm-py311"

export PATH="${VLLM_ENV}/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="${VLLM_ENV}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/home/mgame/ax_project/scripts/vllm_compat${PYTHONPATH:+:$PYTHONPATH}"

exec "${VLLM_ENV}/bin/vllm" serve "${MODEL_DIR}" \
  --served-model-name qwen3.6 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --no-enable-flashinfer-autotune \
  --host 127.0.0.1 \
  --port "${PORT}"
