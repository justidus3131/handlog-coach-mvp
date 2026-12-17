#!/usr/bin/env bash
# Launch local OpenAI-compatible vLLM server for Tier 3 (30B MoE VLM) on RTX PRO 5000 (48GB) / GB10 (128GB)
# Usage:
#   RTX PRO 5000 (48GB, alongside Tier 2 on port 8001 at 0.20 util):
#     ./scripts/vllm_tier3_server.sh Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 8002 0.68
#   GB10 (128GB unified memory):
#     ./scripts/vllm_tier3_server.sh Qwen/Qwen3.5-35B-A3B 8002 0.65

set -euo pipefail

MODEL="${1:-Qwen/Qwen3-VL-30B-A3B-Instruct-FP8}"
PORT="${2:-8002}"
GPU_UTIL="${3:-0.68}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VLLM_BIN="${PROJECT_ROOT}/.venv-vllm/bin/vllm"

if [[ ! -x "${VLLM_BIN}" ]]; then
  echo "ERROR: ${VLLM_BIN} not found. Install with:"
  echo "  uv venv .venv-vllm --python 3.12 && uv pip install --python .venv-vllm/bin/python vllm qwen-vl-utils"
  exit 1
fi

echo "[HandLog vLLM Tier 3] Serving ${MODEL} on http://127.0.0.1:${PORT}/v1 (gpu_util=${GPU_UTIL}, prefix_caching=ON)"
exec "${VLLM_BIN}" serve "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"image": 4}' \
  --enable-prefix-caching \
  --dtype auto
