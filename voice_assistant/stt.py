import asyncio
import tempfile
import json
import threading
import time
from queue import Queue
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from faster_whisper import WhisperModel
from . import config


class SpeechRecognizer:
    def __init__(self, out_queue: Queue):
        self.sample_rate = config.SAMPLE_RATE
        self.channels = config.CHANNELS
        self.chunk_seconds = config.CHUNK_SECONDS
        self.chunk_frames = int(self.sample_rate * self.chunk_seconds)
        self.silence_threshold = config.SILENCE_THRESHOLD
        self.silence_seconds_to_end = config.SILENCE_SECONDS_TO_END
        self.out_queue = out_queue

        self._buf = []
        self._listening = False
        self._running = False

        # Load faster-whisper model in background thread (cpu, low memory).
        # Only use a local directory when it already contains a converted CTranslate2 model.
        local_dir = Path(config.FWHISPER_LOCAL_DIR)
        has_ctranslate2_files = local_dir.is_dir() and (local_dir / "model.bin").exists()
        model_source = str(local_dir) if has_ctranslate2_files else config.FWHISPER_MODEL
        self.model = WhisperModel(model_source, device="cpu", compute_type="int8")

    def start(self):
        self._running = True
        t = threading.Thread(target=self._capture_loop, daemon=True)
        t.start()

    def stop(self):
        self._running = False

    def _capture_loop(self):
        def callback(indata, frames, time_info, status):
            if not self._running:
                raise sd.CallbackStop
            if frames == 0:
                return
            samples = indata.copy().reshape(-1)
            self._buf.append(samples)

        with sd.InputStream(channels=1, samplerate=self.sample_rate, callback=callback):
            silence_start = None
            while self._running:
                if not self._buf:
                    time.sleep(0.01)
                    continue

                # join buffered audio into a chunk
                audio = np.concatenate(self._buf)
                self._buf.clear()

                # measure RMS
                rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))
                if rms > self.silence_threshold:
                    # user is speaking -> accumulate until silence
                    frames = [audio]
                    silence_start = None
                    while True:
                        time.sleep(self.chunk_seconds)
                        if not self._running:
                            break
                        # collect whatever is in buffer
                        if self._buf:
                            frames.append(np.concatenate(self._buf))
                            self._buf.clear()
                        # compute recent RMS
                        recent = frames[-1]
                        recent_rms = float(np.sqrt(np.mean(np.square(recent.astype(np.float32)))))
                        if recent_rms <= self.silence_threshold:
                            if silence_start is None:
                                silence_start = time.time()
                            elif time.time() - silence_start >= self.silence_seconds_to_end:
                                break
                        else:
                            silence_start = None

                    full = np.concatenate(frames)
                    # write to temp file and transcribe in background
                    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                    sf.write(tmp.name, full, self.sample_rate)
                    threading.Thread(target=self._transcribe_file, args=(tmp.name,), daemon=True).start()

    def _transcribe_file(self, wav_path: str):
        # Use faster-whisper to transcribe the chunk (blocking, run in thread)
        segments, info = self.model.transcribe(wav_path, beam_size=3)
        text = "".join([seg.text for seg in segments])
        message = {"text": text, "wav": wav_path}
        self.out_queue.put(message)


if __name__ == "__main__":
    from queue import Queue

    q = Queue()
    sr = SpeechRecognizer(q)
    sr.start()
    print("Listening (press Ctrl-C to stop)")
    try:
        while True:
            if not q.empty():
                print(q.get())
            time.sleep(0.1)
    except KeyboardInterrupt:
        sr.stop()
