import asyncio
import signal
import time
from queue import Queue
from pathlib import Path

from .stt import SpeechRecognizer
from .llm import LocalLLM
from .tts import PiperTTS
from .wakeword import is_wakeword
from . import config


class VoiceAssistant:
    def __init__(self):
        self.queue = Queue()
        self.sr = SpeechRecognizer(self.queue)
        self.llm = LocalLLM()
        self.tts = PiperTTS()

        self.loop = asyncio.get_event_loop()
        self.awake = False
        self.session_history = []
        self.tts_task = None
        self.tts_stop_event = asyncio.Event()

    def start(self):
        self.sr.start()
        try:
            self.loop.run_until_complete(self._run())
        except KeyboardInterrupt:
            pass
        finally:
            self.sr.stop()

    async def _run(self):
        # hook signals
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(sig, lambda: asyncio.create_task(self._shutdown()))

        print("Assistant ready — say 'Hey Wraith' to wake")

        while True:
            # non-blocking check queue
            if not self.queue.empty():
                msg = self.queue.get()
                text = msg.get("text", "").strip()
                if not text:
                    continue

                # check wakeword
                if not self.awake:
                    if is_wakeword(text):
                        self.awake = True
                        print("Wake word detected — listening for command")
                        continue
                    else:
                        continue

                # If awake, append to conversation and send to LLM
                print(f"User: {text}")
                self.session_history.append({"role": "user", "content": text})
                self.llm.append_user(text)

                # Prepare for streaming generation + TTS
                self.tts_stop_event.clear()

                # ensure any playing audio can be interrupted by setting stop
                if self.tts_task and not self.tts_task.done():
                    # if assistant was speaking, stop it
                    self.tts.stop()

                buffer = []

                def on_token(tok: str):
                    buffer.append(tok)
                    # stream to console
                    print(tok, end="", flush=True)

                # start generation (blocking via await)
                await self.llm.generate_stream(on_token, self.tts_stop_event)
                print()
                response_text = "".join(buffer).strip()
                self.session_history.append({"role": "assistant", "content": response_text})
                self.llm.append_assistant(response_text)

                # speak response asynchronously
                try:
                    await self.tts.speak(response_text)
                except Exception as e:
                    print(f"TTS failed: {e}")

                # stay awake for short time to allow follow-ups
                await asyncio.sleep(1.0)
                self.awake = False

            else:
                await asyncio.sleep(0.05)

    async def _shutdown(self):
        print("Shutting down")
        self.sr.stop()
        try:
            self.tts.stop()
        except Exception:
            pass
        for task in asyncio.all_tasks(self.loop):
            task.cancel()
        await asyncio.sleep(0.1)
        self.loop.stop()


def main():
    va = VoiceAssistant()
    va.start()


if __name__ == "__main__":
    main()
