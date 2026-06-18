from . import config


def is_wakeword(text: str) -> bool:
    if not text:
        return False
    return config.WAKE_WORD.lower() in text.lower()
