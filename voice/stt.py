"""
voice/stt.py
------------
Local Speech-to-Text (STT) implementation using faster-whisper.

Features:
- Lazy singleton model loader: caches the Whisper model in memory across requests.
- Local inference by default (CPU/GPU configurable, int8 quantized).
- Multilingual recognition with automatic language detection.
- Built-in Voice Activity Detection (VAD) to filter background silence.
- Graceful error handling for empty audio, silence, or missing dependencies.
- Safe temporary file cleanup.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
import threading
from typing import Any, BinaryIO, Optional

from voice.config import (
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_MODEL_SIZE,
)

logger = logging.getLogger(__name__)

# Global singleton lock and instance
_model_lock = threading.Lock()
_whisper_instance: Any = None
_model_load_error: Optional[str] = None


def get_whisper_model() -> Any:
    """
    Get or initialize the cached WhisperModel singleton.
    Avoids re-loading the neural network weights on every transcription request.
    """
    global _whisper_instance, _model_load_error

    if _whisper_instance is not None:
        return _whisper_instance

    with _model_lock:
        if _whisper_instance is not None:
            return _whisper_instance

        try:
            from faster_whisper import WhisperModel

            logger.info(
                "Loading faster-whisper model (size=%s, device=%s, compute_type=%s)...",
                WHISPER_MODEL_SIZE,
                WHISPER_DEVICE,
                WHISPER_COMPUTE_TYPE,
            )
            _whisper_instance = WhisperModel(
                WHISPER_MODEL_SIZE,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
            )
            _model_load_error = None
            logger.info("faster-whisper model '%s' loaded successfully.", WHISPER_MODEL_SIZE)
            return _whisper_instance
        except Exception as exc:
            _model_load_error = str(exc)
            logger.error("Failed to load faster-whisper model: %s", exc)
            raise


def is_stt_available() -> tuple[bool, str]:
    """Check if faster-whisper is installed and the model can be loaded."""
    try:
        get_whisper_model()
        return True, ""
    except Exception as exc:
        return False, str(exc)


def transcribe_audio(
    audio_source: str | bytes | BinaryIO,
    language: Optional[str] = None,
    filename_hint: Optional[str] = None,
) -> dict[str, Any]:
    """
    Transcribe audio from a file path, raw bytes, or file-like stream.

    Returns:
        dict with keys:
            success (bool): Whether transcription succeeded with non-empty text.
            text (str): Recognized transcript.
            language (str): Detected or specified language code (e.g. 'en').
            language_probability (float): Confidence of language detection.
            duration (float): Audio duration in seconds.
            error (str): Error message if success is False.
    """
    temp_file_to_clean: Optional[str] = None

    try:
        # 1. Resolve audio file path
        if isinstance(audio_source, str):
            if not os.path.exists(audio_source) or os.path.getsize(audio_source) == 0:
                return {
                    "success": False,
                    "text": "",
                    "language": "",
                    "language_probability": 0.0,
                    "duration": 0.0,
                    "error": "Audio file does not exist or is empty.",
                }
            audio_path = audio_source
        elif isinstance(audio_source, (bytes, bytearray)):
            if len(audio_source) < 100:  # Minimum valid audio container size
                return {
                    "success": False,
                    "text": "",
                    "language": "",
                    "language_probability": 0.0,
                    "duration": 0.0,
                    "error": "Empty audio recording - no speech detected.",
                }
            # Determine appropriate suffix from hint
            suffix = ".wav"
            if filename_hint:
                ext = os.path.splitext(filename_hint)[1].lower()
                if ext in (".webm", ".ogg", ".mp3", ".wav", ".m4a", ".mp4"):
                    suffix = ext

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_source)
                tmp.flush()
                audio_path = tmp.name
                temp_file_to_clean = audio_path
        elif hasattr(audio_source, "read"):
            content = audio_source.read()
            if not content or len(content) < 100:
                return {
                    "success": False,
                    "text": "",
                    "language": "",
                    "language_probability": 0.0,
                    "duration": 0.0,
                    "error": "Empty audio stream - no speech detected.",
                }
            suffix = ".wav"
            if filename_hint:
                ext = os.path.splitext(filename_hint)[1].lower()
                if ext in (".webm", ".ogg", ".mp3", ".wav", ".m4a", ".mp4"):
                    suffix = ext

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp.flush()
                audio_path = tmp.name
                temp_file_to_clean = audio_path
        else:
            return {
                "success": False,
                "text": "",
                "language": "",
                "language_probability": 0.0,
                "duration": 0.0,
                "error": "Unsupported audio source format.",
            }

        # 2. Transcribe with faster-whisper
        model = get_whisper_model()
        target_lang = language or WHISPER_LANGUAGE

        segments, info = model.transcribe(
            audio_path,
            language=target_lang,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        recognized_parts = []
        for segment in segments:
            seg_text = segment.text.strip()
            if seg_text:
                recognized_parts.append(seg_text)

        full_text = " ".join(recognized_parts).strip()

        if not full_text:
            return {
                "success": False,
                "text": "",
                "language": getattr(info, "language", "") or "",
                "language_probability": round(getattr(info, "language_probability", 0.0), 3),
                "duration": round(getattr(info, "duration", 0.0), 2),
                "error": "No audible speech recognized in the recording.",
            }

        return {
            "success": True,
            "text": full_text,
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "duration": round(info.duration, 2),
            "error": "",
        }

    except Exception as exc:
        logger.error("Speech-to-Text transcription failed: %s", exc)
        return {
            "success": False,
            "text": "",
            "language": "",
            "language_probability": 0.0,
            "duration": 0.0,
            "error": f"Transcription error: {exc}",
        }
    finally:
        # 3. Clean up temporary audio file securely
        if temp_file_to_clean and os.path.exists(temp_file_to_clean):
            try:
                os.remove(temp_file_to_clean)
            except OSError:
                pass
