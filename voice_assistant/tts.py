import asyncio
import tempfile
import os
import wave
from pathlib import Path
from typing import Optional

from piper import PiperVoice, SynthesisConfig

from . import config


class PiperTTS:
    def __init__(self, piper_bin: Optional[str] = None, model_dir: Optional[str] = None):
        self.piper_bin = piper_bin or config.PIPER_BINARY
        self.model_dir = model_dir or config.PIPER_MODEL_DIR
        self._proc = None
        self._voice = None

    def _resolve_model_path(self) -> str:
        model_path = Path(self.model_dir)
        if model_path.is_file():
            return str(model_path)

        if model_path.is_dir():
            candidates = sorted(model_path.glob("*.onnx"))
            if candidates:
                return str(candidates[0])

        raise FileNotFoundError(
            f"No Piper model found in {self.model_dir}. Download a .onnx voice model into that folder."
        )

    def _resolve_config_path(self) -> str:
        model_path = Path(self._resolve_model_path())
        config_path = Path(f"{model_path}.json")
        if config_path.exists():
            return str(config_path)
        raise FileNotFoundError(f"No Piper config found for model {model_path}.")

    def _get_voice(self) -> PiperVoice:
        if self._voice is None:
            self._voice = PiperVoice.load(
                self._resolve_model_path(),
                config_path=self._resolve_config_path(),
            )
        return self._voice

    async def synthesize_to_wav(self, text: str, out_wav: str) -> str:
        text = (text or "").strip()
        if not text:
            raise RuntimeError("No text provided for TTS")

        voice = self._get_voice()
        syn_config = SynthesisConfig()

        wav_path = Path(out_wav)
        wav_path.parent.mkdir(parents=True, exist_ok=True)

        def _write_wav() -> None:
            with wave.open(str(wav_path), "wb") as wav_file:
                wav_params_set = False
                chunks_written = 0
                for i, audio_chunk in enumerate(voice.synthesize(text, syn_config)):
                    if not wav_params_set:
                        wav_file.setframerate(audio_chunk.sample_rate)
                        wav_file.setsampwidth(audio_chunk.sample_width)
                        wav_file.setnchannels(audio_chunk.sample_channels)
                        wav_params_set = True

                    wav_file.writeframes(audio_chunk.audio_int16_bytes)
                    chunks_written += 1

                if chunks_written == 0:
                    raise RuntimeError("Piper produced no audio chunks")

        await asyncio.to_thread(_write_wav)

        if not wav_path.exists() or wav_path.stat().st_size == 0:
            raise RuntimeError("Piper produced empty output")

        with wave.open(str(wav_path), "rb") as wav_file:
            if wav_file.getnchannels() <= 0:
                raise RuntimeError("Piper produced invalid WAV")

        return str(wav_path)

    import asyncio
import os
import tempfile
from typing import Optional


async def speak(self, text: str, out_wav: Optional[str] = None):
    # Create a temp wav and synthesize via the Piper Python API.
    if not out_wav:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()  # explicitly close before Piper writes to it
        out_wav = tmp.name

    try:
        await self.synthesize_to_wav(text, out_wav)
    except Exception as e:
        raise RuntimeError(f"Piper synthesis failed: {e}")

    # Validate the output file before attempting playback
    if not os.path.exists(out_wav) or os.path.getsize(out_wav) == 0:
        raise RuntimeError("Piper produced an empty or missing WAV file")

    # Play using afplay (macOS builtin) — fully async, no polling loop
    try:
        play = await asyncio.create_subprocess_exec(
            "/usr/bin/afplay", out_wav,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._proc = play
        await play.wait()
    except FileNotFoundError:
        raise RuntimeError("afplay not found — are you on macOS? Check /usr/bin/afplay exists.")
    except Exception as e:
        raise RuntimeError(f"Playback failed: {e}")
    finally:
        # Always clean up the temp file
        try:
            os.remove(out_wav)
        except Exception:
            pass

    def stop(self):
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
