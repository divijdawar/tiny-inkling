#!/usr/bin/env bash
# Launch Inkling-2-Mini with SGLang using RTX 4090 (24 GB VRAM) friendly defaults.
# Usage:
#   ./benchmark/launch_sglang.sh
#   MAX_LEN=16384 PORT=30000 ./benchmark/launch_sglang.sh
#   EXTRA_ARGS="--attention-backend fa4 --bf16-gemm-backend torch" ./benchmark/launch_sglang.sh

set -euo pipefail

MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
PORT="${PORT:-30000}"
TP="${TP:-1}"
MAX_LEN="${MAX_LEN:-32768}"
MEM_FRAC="${MEM_FRAC:-0.90}"

ARGS=(
  -m sglang.launch_server
  --model-path "$MODEL"
  --served-model-name "$MODEL"
  --host 0.0.0.0
  --port "$PORT"
  --tp "$TP"
  --context-length "$MAX_LEN"
  --mem-fraction-static "$MEM_FRAC"
  --dtype bfloat16
)

if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  ARGS+=($EXTRA_ARGS)
fi

exec python3 "${ARGS[@]}" "$@"
