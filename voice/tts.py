"""
voice/tts.py
------------
Local Text-to-Speech (TTS) implementation using pyttsx3.

Features:
- Thread-safe audio playback and file synthesis using threading locks.
- Windows COM / SAPI5 initialization safety.
- Intelligent text preprocessing (strips code blocks, markdown tags, URLs, and JSON artifacts).
- Spoken response length throttling: keeps long text intact in UI while speaking a natural concise portion.
- Enable/disable spoken responses toggle at runtime.
- Generates speech both for direct local speaker output and for HTTP audio streaming.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
from typing import Any, Optional

from voice.config import (
    TTS_ENABLED,
    TTS_MAX_SPOKEN_WORDS,
    TTS_RATE,
    TTS_VOICE_ID,
    TTS_VOLUME,
)

logger = logging.getLogger(__name__)

# Global runtime state and synchronization lock
_tts_lock = threading.Lock()
_runtime_tts_enabled: bool = TTS_ENABLED


def is_tts_enabled() -> bool:
    """Check if Text-to-Speech output is currently enabled."""
    return _runtime_tts_enabled


def set_tts_enabled(enabled: bool) -> None:
    """Dynamically enable or disable spoken audio output."""
    global _runtime_tts_enabled
    _runtime_tts_enabled = bool(enabled)
    logger.info("Text-to-Speech output set to: %s", _runtime_tts_enabled)


def clean_text_for_speech(text: str, max_words: int = TTS_MAX_SPOKEN_WORDS) -> str:
    """
    Format raw assistant markdown text for natural, pleasant speech synthesis.
    Strips code fences, HTML, markdown formatting, debug traces, and limits length.
    """
    if not text:
        return ""

    s = text.strip()

    # 1. Remove markdown code fences and their contents
    s = re.sub(r"```[\s\S]*?```", " Code snippet omitted. ", s)

    # 2. Remove inline code
    s = re.sub(r"`[^`]+`", "", s)

    # 3. Replace Markdown links [text](url) -> text before stripping raw URLs
    s = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", s)

    # 4. Remove standalone URLs
    s = re.sub(r"https?://\S+", "", s)

    # 5. Remove HTML tags
    s = re.sub(r"<[^>]+>", " ", s)

    # 6. Remove Markdown headings, bullets, asterisks, hash symbols
    s = re.sub(r"^[#*>\-\+]+\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"[*_~]+", "", s)

    # 7. Collapse multiple spaces and newlines
    s = re.sub(r"\s+", " ", s).strip()

    # 8. Limit length to avoid uncomfortable long speech
    words = s.split()
    if len(words) > max_words:
        # Try to find a sentence boundary before max_words
        truncated_text = " ".join(words[:max_words])
        last_period = max(truncated_text.rfind("."), truncated_text.rfind("!"), truncated_text.rfind("?"))
        if last_period > int(len(truncated_text) * 0.6):
            s = truncated_text[:last_period + 1]
        else:
            s = truncated_text + "..."

    return s.strip()


def _get_engine():
    """Create and configure a fresh pyttsx3 engine instance."""
    import pyttsx3

    # On Windows, initialize COM on the active thread if available
    try:
        import pythoncom
        pythoncom.CoInitialize()
    except Exception:
        pass

    engine = pyttsx3.init()
    try:
        engine.setProperty("rate", TTS_RATE)
        engine.setProperty("volume", TTS_VOLUME)
        if TTS_VOICE_ID:
            engine.setProperty("voice", TTS_VOICE_ID)
    except Exception as exc:
        logger.warning("Could not set custom voice properties: %s", exc)

    return engine


def speak_text(text: str, wait: bool = False) -> dict[str, Any]:
    """
    Speak text through local system speakers/audio output.

    Args:
        text: The text to speak.
        wait: Whether to block until speech finishes.

    Returns:
        dict: {"success": bool, "spoken": bool, "text_spoken": str, "error": str}
    """
    if not is_tts_enabled():
        return {
            "success": True,
            "spoken": False,
            "text_spoken": "",
            "error": "TTS is currently disabled by user preference.",
        }

    clean_text = clean_text_for_speech(text)
    if not clean_text:
        return {
            "success": True,
            "spoken": False,
            "text_spoken": "",
            "error": "Text is empty after cleaning for speech.",
        }

    def _worker():
        with _tts_lock:
            try:
                engine = _get_engine()
                engine.say(clean_text)
                engine.runAndWait()
            except Exception as exc:
                logger.error("pyttsx3 speech playback failed: %s", exc)

    if wait:
        _worker()
    else:
        thread = threading.Thread(target=_worker, daemon=True, name="TTS-Speak-Worker")
        thread.start()

    return {
        "success": True,
        "spoken": True,
        "text_spoken": clean_text,
        "error": "",
    }


def synthesize_to_file(text: str, output_path: str) -> dict[str, Any]:
    """
    Synthesize text to a WAV audio file on disk.

    Returns:
        dict: {"success": bool, "output_path": str, "error": str}
    """
    clean_text = clean_text_for_speech(text)
    if not clean_text:
        return {
            "success": False,
            "output_path": "",
            "error": "No text to synthesize.",
        }

    with _tts_lock:
        try:
            engine = _get_engine()
            engine.save_to_file(clean_text, output_path)
            engine.runAndWait()

            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return {
                    "success": True,
                    "output_path": output_path,
                    "error": "",
                }
            return {
                "success": False,
                "output_path": "",
                "error": "Synthesized file was not created or is empty.",
            }
        except Exception as exc:
            logger.error("TTS file synthesis failed: %s", exc)
            return {
                "success": False,
                "output_path": "",
                "error": str(exc),
            }


def synthesize_to_bytes(text: str) -> tuple[bytes | None, str]:
    """
    Synthesize text and return the raw WAV audio bytes.
    Useful for streaming audio to browsers or REST clients.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp_path = tmp.name

    try:
        res = synthesize_to_file(text, tmp_path)
        if not res["success"]:
            return None, res["error"]

        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()

        return audio_bytes, ""
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
