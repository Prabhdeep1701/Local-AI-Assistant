#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# ── Config ──────────────────────────────────────────────────────────────────
PYTHON="python3.12"
VENV_DIR="$ROOT/.venv"
MODELS_DIR="$ROOT/voice_assistant/models"
PIPER_DIR="$MODELS_DIR/piper"
WHISPER_DIR="$MODELS_DIR/whisper-small"

# Model download URLs (fallbacks if not already present)
LLM_URL="${LLM_URL:-https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
LLM_FILE="$MODELS_DIR/llm.gguf"

PIPER_VOICE="${PIPER_VOICE:-en_US-lessac-medium}"
PIPER_ONNX_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
PIPER_JSON_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"

# ── Helpers ──────────────────────────────────────────────────────────────────
info()  { printf "\033[36m%s\033[0m\n" "• $*"; }
ok()    { printf "\033[32m  ✓ %s\033[0m\n" "$*"; }
warn()  { printf "\033[33m  ! %s\033[0m\n" "$*"; }
err()   { printf "\033[31m  ✗ %s\033[0m\n" "$*"; exit 1; }
header(){ printf "\n\033[1;36m═══ %s ═══\033[0m\n\n" "$*"; }

cleanup() {
  if [ -n "${SERVER_PID:-}" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# ── Checks ───────────────────────────────────────────────────────────────────
header "Pre-flight checks"

if ! command -v "$PYTHON" &>/dev/null; then
  err "Python 3.12 not found. Install it via 'brew install python@3.12' or from python.org"
fi
ok "Python $($PYTHON --version)"

if ! command -v pip3 &>/dev/null; then
  err "pip3 not found"
fi
ok "pip3 available"

# ── Virtualenv ───────────────────────────────────────────────────────────────
header "Virtual environment"

if [ ! -f "$VENV_DIR/bin/activate" ]; then
  info "Creating virtualenv …"
  "$PYTHON" -m venv "$VENV_DIR"
  ok "Created .venv"
else
  ok ".venv already exists"
fi

source "$VENV_DIR/bin/activate"

# ── Dependencies ─────────────────────────────────────────────────────────────
header "Python dependencies"

info "Installing pip dependencies …"
pip install --quiet --upgrade pip
pip install --quiet -r "$ROOT/voice_assistant/requirements.txt"
pip install --quiet python-multipart

ok "Dependencies installed"

# ── Models ───────────────────────────────────────────────────────────────────
header "Model downloads"

mkdir -p "$MODELS_DIR" "$PIPER_DIR" "$WHISPER_DIR"

# LLM
if [ -f "$LLM_FILE" ] && [ -s "$LLM_FILE" ]; then
  ok "LLM model exists ($(ls -lh "$LLM_FILE" | awk '{print $5}'))"
else
  info "Downloading LLM model (~1.1 GB). This will take a while …"
  info "URL: $LLM_URL"
  curl -L --progress-bar -o "$LLM_FILE" "$LLM_URL"
  ok "LLM model downloaded"
fi

# Piper TTS voice
if [ -f "$PIPER_DIR/$PIPER_VOICE.onnx" ] && [ -s "$PIPER_DIR/$PIPER_VOICE.onnx" ]; then
  ok "Piper voice model exists"
else
  info "Downloading Piper voice model ($PIPER_VOICE) …"
  curl -L --progress-bar -o "$PIPER_DIR/$PIPER_VOICE.onnx" "$PIPER_ONNX_URL"
  curl -L --progress-bar -o "$PIPER_DIR/$PIPER_VOICE.onnx.json" "$PIPER_JSON_URL"
  ok "Piper voice model downloaded"
fi

# Whisper (pre-cache via huggingface hub)
if [ -f "$WHISPER_DIR/model.safetensors" ] && [ -s "$WHISPER_DIR/model.safetensors" ]; then
  ok "Whisper model exists"
else
  info "Pre-caching Whisper model (faster-whisper will download on first run) …"
  info "You can skip this — the model will auto-download when the server starts."
  python -c "
from faster_whisper import WhisperModel
print('  Pre-caching whisper-small…')
WhisperModel('Systran/faster-whisper-small', device='cpu', compute_type='int8')
" 2>&1 | tail -1
  if [ -f "$WHISPER_DIR/model.safetensors" ]; then
    ok "Whisper model cached"
  else
    warn "Whisper model will be auto-downloaded on first server start"
  fi
fi

# ── Start ────────────────────────────────────────────────────────────────────
header "Launch"

info "Starting web server on http://0.0.0.0:8000 …"
echo ""
uvicorn voice_assistant.web:app --host 0.0.0.0 --port 8000
