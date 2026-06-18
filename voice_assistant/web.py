import asyncio
import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


BASE = Path(__file__).parent
WEB_DIR = BASE / "web"
STATIC_DIR = WEB_DIR / "static"
STATIC_AUDIO_DIR = STATIC_DIR / "audio"
STATIC_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

CONVERSATIONS_FILE = WEB_DIR / "conversations.json"

app = FastAPI()
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_llm = None
_tts = None
_stt_model = None

async def get_llm():
    global _llm
    if _llm is None:
        from .llm import LocalLLM
        _llm = LocalLLM()
    return _llm

def get_tts():
    global _tts
    if _tts is None:
        from .tts import PiperTTS
        _tts = PiperTTS()
    return _tts

def get_stt():
    global _stt_model
    if _stt_model is None:
        from faster_whisper import WhisperModel
        from . import config
        local_dir = Path(config.FWHISPER_LOCAL_DIR)
        has_ctranslate2 = local_dir.is_dir() and (local_dir / "model.bin").exists()
        source = str(local_dir) if has_ctranslate2 else config.FWHISPER_MODEL
        _stt_model = WhisperModel(source, device="cpu", compute_type="int8")
    return _stt_model


# ── Conversation store ──────────────────────────────────────────────────────

def _load_convs() -> list:
    if CONVERSATIONS_FILE.exists():
        try:
            return json.loads(CONVERSATIONS_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            return []
    return []

def _save_convs(convs: list):
    CONVERSATIONS_FILE.write_text(json.dumps(convs, indent=2))

def _next_id(convs: list) -> int:
    return (max(c["id"] for c in convs) + 1) if convs else 1

def _store_conversation(messages: list[dict], title: str = None):
    convs = _load_convs()
    cid = _next_id(convs)
    if not title:
        first_user = next((m for m in messages if m["role"] == "user"), None)
        title = (first_user["text"][:50] + "…") if first_user and len(first_user["text"]) > 50 else (first_user["text"] or "Conversation")
    conv = {
        "id": cid,
        "title": title,
        "preview": messages[-1]["text"][:80] + "…" if len(messages[-1]["text"]) > 80 else messages[-1]["text"],
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "status": "completed",
        "messages": messages,
    }
    convs.insert(0, conv)
    _save_convs(convs)
    return conv


# ── Routes ──────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/favicon.ico")
async def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)


@app.post("/api/text")
async def text_endpoint(payload: dict):
    text = (payload or {}).get("text", "").strip()
    if not text:
        return JSONResponse({"error": "no text provided"}, status_code=400)

    try:
        llm = await get_llm()
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    try:
        tts_backend = get_tts()
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    llm.append_user(text)

    buffer = []
    stop_event = asyncio.Event()

    def on_token(tok: str):
        buffer.append(tok)

    try:
        await llm.generate_stream(on_token, stop_event)
    except Exception as e:
        return JSONResponse({"error": f"LLM generation failed: {e}"}, status_code=500)

    response_text = "".join(buffer).strip()
    llm.append_assistant(response_text)

    if not response_text:
        return JSONResponse({"error": "LLM produced no response text", "text": response_text}, status_code=500)

    fname = f"{uuid.uuid4().hex}.wav"
    out_path = STATIC_AUDIO_DIR / fname
    try:
        await tts_backend.synthesize_to_wav(response_text, str(out_path))
        audio_url = f"/static/audio/{fname}"
    except Exception as e:
        return JSONResponse({"error": f"TTS failed: {e}", "text": response_text}, status_code=500)

    messages = [
        {"role": "user", "text": text},
        {"role": "assistant", "text": response_text},
    ]
    _store_conversation(messages, title=text[:50])

    return {"text": response_text, "audio_url": audio_url}


@app.post("/api/voice")
async def voice_endpoint(audio: UploadFile = File(...)):
    try:
        stt = get_stt()
    except RuntimeError as e:
        return JSONResponse({"error": f"STT backend unavailable: {e}"}, status_code=503)

    try:
        llm = await get_llm()
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    try:
        tts_backend = get_tts()
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    tmp = STATIC_AUDIO_DIR / f"rec_{uuid.uuid4().hex}.wav"
    try:
        raw = await audio.read()
        tmp.write_bytes(raw)
    except Exception as e:
        return JSONResponse({"error": f"Failed to read audio: {e}"}, status_code=400)

    tmp2 = STATIC_AUDIO_DIR / f"rec_{uuid.uuid4().hex}.wav"
    try:
        import soundfile as sf
        data, sr = sf.read(str(tmp))
        sf.write(str(tmp2), data, sr)
        tmp.unlink(missing_ok=True)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return JSONResponse({"error": f"Audio conversion failed: {e}"}, status_code=500)

    try:
        segments, _ = stt.transcribe(str(tmp2), beam_size=3)
        transcript = "".join(seg.text for seg in segments).strip()
        tmp2.unlink(missing_ok=True)
    except Exception as e:
        tmp2.unlink(missing_ok=True)
        return JSONResponse({"error": f"Transcription failed: {e}"}, status_code=500)

    if not transcript:
        return JSONResponse({"error": "No speech detected", "transcript": ""}, status_code=400)

    llm.append_user(transcript)
    buffer = []
    stop_event = asyncio.Event()

    def on_token(tok: str):
        buffer.append(tok)

    try:
        await llm.generate_stream(on_token, stop_event)
    except Exception as e:
        return JSONResponse({"error": f"LLM generation failed: {e}", "transcript": transcript}, status_code=500)

    response_text = "".join(buffer).strip()
    llm.append_assistant(response_text)

    audio_url = None
    if response_text:
        fname = f"{uuid.uuid4().hex}.wav"
        out_path = STATIC_AUDIO_DIR / fname
        try:
            await tts_backend.synthesize_to_wav(response_text, str(out_path))
            audio_url = f"/static/audio/{fname}"
        except Exception:
            pass

    messages = [
        {"role": "user", "text": transcript},
        {"role": "assistant", "text": response_text},
    ]
    _store_conversation(messages, title=transcript[:50])

    return {"transcript": transcript, "text": response_text, "audio_url": audio_url}


@app.get("/api/conversations")
async def list_conversations():
    return _load_convs()


@app.get("/api/conversations/{conv_id:int}")
async def get_conversation(conv_id: int):
    convs = _load_convs()
    for c in convs:
        if c["id"] == conv_id:
            return c
    return JSONResponse({"error": "conversation not found"}, status_code=404)


@app.delete("/api/conversations/{conv_id:int}")
async def delete_conversation(conv_id: int):
    convs = _load_convs()
    new = [c for c in convs if c["id"] != conv_id]
    if len(new) == len(convs):
        return JSONResponse({"error": "conversation not found"}, status_code=404)
    _save_convs(new)
    return {"ok": True}
