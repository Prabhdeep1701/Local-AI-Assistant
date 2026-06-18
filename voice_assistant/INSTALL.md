Prerequisites
- macOS (Apple Silicon M1/M2/M3)
- Python 3.12
- Command-line tools (build-essential via Xcode)

1) Create virtualenv and install Python deps

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r voice_assistant/requirements.txt
```

2) Install Piper (TTS)
- Follow Piper build instructions: https://github.com/rhasspy/piper
- After building, ensure `piper` binary is available (update `voice_assistant/config.py` PIPER_BINARY if different).

3) Models

- Speech-to-text (faster-whisper): download a whisper-medium or whisper-small model and place under `voice_assistant/models/whisper-medium/`.
  Example: use OpenAI Whisper or community converted checkpoints. Faster-whisper supports the standard whisper weights.

- LLM (GGUF for llama-cpp-python): download a GGUF model and place as `voice_assistant/models/llm.gguf`.
  Examples:
  - Qwen2.5 3B Instruct Q4_K_M (search on Hugging Face): https://huggingface.co/qwen/Qwen-2.5-3B-Instruct
  - Gemma 3 4B (search on Hugging Face / MosaicML): https://huggingface.co/mosaicml/gemma-3-4b
  Note: convert to GGUF if needed using llama.cpp conversion tools.

- Piper models: put Piper voice files under `voice_assistant/models/piper/` per Piper docs.

4) Tuning
- Update `voice_assistant/config.py` with the exact model paths and `PIPER_BINARY` if necessary.

5) Run

```bash
source .venv/bin/activate
python -m voice_assistant.main
```

Notes
- All components run fully offline.
- For very low-RAM setups (8GB), use smaller LLM quantized GGUF models (Q4_K_M / Q4) and small whisper models.
- Adjust `SILENCE_THRESHOLD` in `voice_assistant/config.py` for reliable VAD on your microphone.
