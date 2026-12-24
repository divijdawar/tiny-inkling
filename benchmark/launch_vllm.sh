#!/usr/bin/env bash
# Launch Inkling-2-Mini with vLLM using RTX 4090 (24 GB VRAM) friendly defaults.
# Usage:
#   ./benchmark/launch_vllm.sh
#   MAX_LEN=16384 PORT=8000 ./benchmark/launch_vllm.sh

set -euo pipefail

MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
PORT="${PORT:-8000}"
TP="${TP:-1}"
MAX_LEN="${MAX_LEN:-32768}"
GPU_MEM="${GPU_MEM:-0.90}"

ARGS=(
  serve "$MODEL"
  --host 0.0.0.0
  --port "$PORT"
  --tensor-parallel-size "$TP"
  --max-model-len "$MAX_LEN"
  --gpu-memory-utilization "$GPU_MEM"
  --reasoning-parser inkling
  --tool-call-parser inkling
  --enable-auto-tool-choice
)

exec vllm "${ARGS[@]}" "$@"
