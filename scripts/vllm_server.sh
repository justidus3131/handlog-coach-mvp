#!/usr/bin/env bash
# Launch local OpenAI-compatible vLLM server for Tier 2 (2B VLM) on RTX PRO 5000 / GB10
# Usage:
#   ./scripts/vllm_server.sh Qwen/Qwen3-VL-2B-Instruct 8001 0.25
#   ./scripts/vllm_server.sh nvidia/Cosmos-Reason2-2B 8001 0.25

set -euo pipefail

MODEL="${1:-Qwen/Qwen3-VL-2B-Instruct}"
PORT="${2:-8001}"
GPU_UTIL="${3:-0.25}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VLLM_BIN="${PROJECT_ROOT}/.venv-vllm/bin/vllm"

if [[ ! -x "${VLLM_BIN}" ]]; then
  echo "ERROR: ${VLLM_BIN} not found. Install with:"
  echo "  uv venv .venv-vllm --python 3.12 && uv pip install --python .venv-vllm/bin/python vllm qwen-vl-utils"
  exit 1
fi

echo "[HandLog vLLM] Serving ${MODEL} on http://127.0.0.1:${PORT}/v1 (gpu_util=${GPU_UTIL}, prefix_caching=ON)"
exec "${VLLM_BIN}" serve "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --max-model-len 4096 \
  --limit-mm-per-prompt '{"image": 4}' \
  --enable-prefix-caching \
  --dtype auto
