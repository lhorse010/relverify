#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/mnt/ssd/user/models/RoboFAC-7B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-RoboFAC-7B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"

if ! python -c "import vllm" >/dev/null 2>&1; then
  cat >&2 <<'EOF'
[error] Python cannot import vllm in the current environment.

Activate a vLLM environment first, for example:
  source /home/user/openpi/.venv_vllm/bin/activate

Then rerun this script.
EOF
  exit 1
fi

exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
