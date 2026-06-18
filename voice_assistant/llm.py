import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List

from llama_cpp import Llama
from . import config


class LocalLLM:
    def __init__(self, model_path: str = None):
        path = model_path or config.LLM_MODEL_PATH
        # Keep model loaded in memory
        self.client = Llama(model_path=path, n_ctx=config.LLM_N_CTX, n_threads=config.LLM_N_THREADS)
        self.history: List[dict] = []
        self._executor = ThreadPoolExecutor(max_workers=1)

    def append_user(self, text: str):
        self.history.append({"role": "user", "content": text})

    def append_assistant(self, text: str):
        self.history.append({"role": "assistant", "content": text})

    def _build_prompt(self) -> str:
        # Simple conversation template
        conv = []
        for m in self.history:
            if m["role"] == "user":
                conv.append("User: " + m["content"])
            else:
                conv.append("Assistant: " + m["content"])
        conv.append("Assistant:")
        return "\n".join(conv)

    def _build_messages(self) -> List[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self.history]

    async def generate_stream(self, on_token: Callable[[str], None], stop_event: asyncio.Event):
        messages = self._build_messages()

        def _sync_gen():
            response = self.client.create_chat_completion(
                messages=messages,
                max_tokens=config.LLM_MAX_TOKENS,
                temperature=config.LLM_TEMPERATURE,
                stream=False,
            )

            if not isinstance(response, dict):
                raise RuntimeError(f"Unexpected LLM response type: {type(response)!r}")

            choices = response.get("choices") or []
            if not choices:
                raise RuntimeError("LLM returned no choices")

            message = choices[0].get("message") or {}
            content = message.get("content") or choices[0].get("text") or ""
            content = content.strip()
            if not content:
                raise RuntimeError("LLM returned empty content")

            return [content]

        loop = asyncio.get_running_loop()
        tokens = await loop.run_in_executor(self._executor, lambda: list(_sync_gen()))
        if not tokens:
            raise RuntimeError("LLM produced no tokens")

        for token in tokens:
            if stop_event.is_set():
                break
            on_token(token)
