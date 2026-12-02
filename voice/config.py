"""
voice/config.py
---------------
Configuration settings for the Speech-to-Text (STT) subsystem.
Settings can be overridden via environment variables or .env file.
"""

import os
from typing import Optional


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
