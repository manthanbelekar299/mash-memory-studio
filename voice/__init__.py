"""
voice package
-------------
Speech-to-Text (STT) subsystem for MASH AI Memory Studio.
"""

from voice.config import (
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_MODEL_SIZE,
)
from voice.stt import get_whisper_model, is_stt_available, transcribe_audio
from voice.voice_service import execute_voice_turn, transcribe_and_validate

__all__ = [
    "WHISPER_MODEL_SIZE",
    "WHISPER_DEVICE",
    "WHISPER_COMPUTE_TYPE",
    "WHISPER_LANGUAGE",
    "transcribe_audio",
    "is_stt_available",
    "get_whisper_model",
    "transcribe_and_validate",
    "execute_voice_turn",
]
