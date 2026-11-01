"""
voice/config.py
---------------
Configuration settings for the Speech-to-Text (STT) and Text-to-Speech (TTS) subsystem.
Settings can be overridden via environment variables or .env file.
"""

import os
from typing import Optional


def _get_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("true", "1", "yes", "on")


def _get_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


# ── Speech-to-Text (faster-whisper) ─────────────────────────────────────────
# Model size: "tiny", "base", "small", "medium", "large-v3"
# "base" provides an ideal balance of transcription accuracy, speed (~0.3s), and low RAM (~150MB).
WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "base")

# Device: "cpu" or "cuda"
WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "cpu")

# Compute type: "int8", "float16", "float32"
# "int8" is the fastest, lowest memory option for CPU execution.
WHISPER_COMPUTE_TYPE: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# Optional fixed language code (e.g. "en", "hi", "mr", "fr"). None = auto-detect.
WHISPER_LANGUAGE: Optional[str] = os.getenv("WHISPER_LANGUAGE") or None


# ── Text-to-Speech (pyttsx3) ────────────────────────────────────────────────
# Master toggle for spoken responses
TTS_ENABLED: bool = _get_bool("TTS_ENABLED", True)

# Speech rate (words per minute, default ~180 is natural and conversational)
TTS_RATE: int = _get_int("TTS_RATE", 180)

# Volume (0.0 to 1.0)
TTS_VOLUME: float = _get_float("TTS_VOLUME", 1.0)

# Optional voice ID (system-specific string)
TTS_VOICE_ID: Optional[str] = os.getenv("TTS_VOICE_ID") or None

# Maximum words spoken per response (prevents excessively long speech)
TTS_MAX_SPOKEN_WORDS: int = _get_int("TTS_MAX_SPOKEN_WORDS", 120)
