"""
voice package
-------------
Speech-to-Text (STT) and Text-to-Speech (TTS) subsystem for MASH AI Memory Studio.
"""

from voice.config import (
    TTS_ENABLED,
    TTS_RATE,
    TTS_VOLUME,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_MODEL_SIZE,
)
from voice.stt import get_whisper_model, is_stt_available, transcribe_audio
from voice.tts import (
    clean_text_for_speech,
    is_tts_enabled,
    set_tts_enabled,
    speak_text,
    synthesize_to_bytes,
    synthesize_to_file,
)
from voice.voice_service import execute_voice_turn, transcribe_and_validate

__all__ = [
    "WHISPER_MODEL_SIZE",
    "WHISPER_DEVICE",
    "WHISPER_COMPUTE_TYPE",
    "WHISPER_LANGUAGE",
    "TTS_ENABLED",
    "TTS_RATE",
    "TTS_VOLUME",
    "transcribe_audio",
    "is_stt_available",
    "get_whisper_model",
    "speak_text",
    "synthesize_to_file",
    "synthesize_to_bytes",
    "is_tts_enabled",
    "set_tts_enabled",
    "clean_text_for_speech",
    "transcribe_and_validate",
    "execute_voice_turn",
]
