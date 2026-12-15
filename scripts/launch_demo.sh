#!/usr/bin/env bash
# Launch the RUA-JEV real-time voice manipulation demo server (OnePass-RUA-4B-Preview)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BASE_MODEL="${ONEPASS_BASE_MODEL:-Qwen/Qwen3.5-4B}"
CKPT_PATH="${ONEPASS_DEMO_CKPT:-$ROOT_DIR/checkpoints/onepass_rua_4b_preview.pt}"
WHISPER_MODEL="${ONEPASS_WHISPER_MODEL:-openai/whisper-small}"
SIM_PYTHON="${ONEPASS_SIM_PYTHON:-python3}"
SIM_ROOT="${ONEPASS_SIM_ROOT:-}"
HOST="${ONEPASS_HOST:-0.0.0.0}"
PORT="${ONEPASS_PORT:-8765}"
MUJOCO_GL="${MUJOCO_GL:-osmesa}"

python3 -m onepass_demo.server \
  --host "$HOST" \
  --port "$PORT" \
  --base-model "$BASE_MODEL" \
  --ckpt-path "$CKPT_PATH" \
  --whisper-model "$WHISPER_MODEL" \
  --sim-python "$SIM_PYTHON" \
  --sim-root "$SIM_ROOT" \
  --mujoco-gl "$MUJOCO_GL"
