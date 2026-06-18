from pathlib import Path

# Configuration for the local voice assistant
BASE = Path(__file__).parent

# Audio
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SECONDS = 0.5
SILENCE_THRESHOLD = 0.01  # RMS threshold for silence detection (adjustable)
SILENCE_SECONDS_TO_END = 0.7

# STT model (faster-whisper)
# Use a Hugging Face repo id so faster-whisper can fetch the correct CTranslate2 format.
FWHISPER_MODEL = "Systran/faster-whisper-small"
FWHISPER_LOCAL_DIR = str(BASE / "models" / "whisper-small")

# LLM (gguf) model path used by llama-cpp-python
LLM_MODEL_PATH = str(BASE / "models" / "llm.gguf")
LLM_N_CTX = 2048
LLM_TEMPERATURE = 0.9
LLM_MAX_TOKENS = 1000000000
LLM_N_THREADS = 4

# Piper TTS
PIPER_BINARY = str(BASE.parent / ".venv" / "bin" / "piper")  # Prefer project venv piper
PIPER_MODEL_DIR = str(BASE / "models" / "piper")

# Wakeword
WAKE_WORD = "hey aura"

# Runtime tuning
STREAM_TTS_EVERY_TOKENS = 40
