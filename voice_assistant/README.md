# AURA-1 — Local Offline Voice AI Assistant

macOS Apple Silicon voice assistant with STT (Whisper), LLM (GGUF), and TTS (Piper). Runs fully offline.

## Quick start

```bash
bash setup.sh
```

This will install dependencies, download models (if missing), and start the web server on `http://localhost:8000`.

## Manual setup

See [INSTALL.md](voice_assistant/INSTALL.md).

## Usage

- **Web UI**: Open `http://localhost:8000` in a browser
- **Text**: Type a message and press Enter
- **Voice**: Click the microphone button to record
- **CLI**: Run `python -m voice_assistant.main` for the terminal-based assistant with wakeword detection

## Structure

```
setup.sh                  # One-click setup & launch
voice_assistant/
 ├── web.py               # FastAPI web server
 ├── web/static/          # Frontend (HTML/CSS/JS)
 ├── main.py              # Terminal-based voice assistant
 ├── stt.py               # Speech-to-text (faster-whisper)
 ├── llm.py               # LLM inference (llama-cpp-python)
 ├── tts.py               # Text-to-speech (Piper)
 ├── wakeword.py          # Wakeword detection
 ├── config.py            # Configuration
 └── models/              # Downloaded models (gitignored)
```
