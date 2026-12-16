#!/usr/bin/env bash
# Launch the RUA-JEV real-time voice manipulation demo server (OnePass-RUA-4B-Preview).
# Every setting can be overridden through the environment variables below.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL="${ONEPASS_MODEL:-Argo-RUA/OnePass-RUA-4B-Preview}"  # Hub id or local directory
WHISPER_MODEL="${ONEPASS_WHISPER_MODEL:-openai/whisper-small}"
SIM_PYTHON="${ONEPASS_SIM_PYTHON:-python3}"
SIM_ROOT="${ONEPASS_SIM_ROOT:-}"
HOST="${ONEPASS_HOST:-0.0.0.0}"
PORT="${ONEPASS_PORT:-8765}"
MUJOCO_GL="${MUJOCO_GL:-osmesa}"

python3 -m onepass_demo.server \
  --host "$HOST" \
  --port "$PORT" \
  --model "$MODEL" \
  --whisper-model "$WHISPER_MODEL" \
  --sim-python "$SIM_PYTHON" \
  --sim-root "$SIM_ROOT" \
  --mujoco-gl "$MUJOCO_GL"
