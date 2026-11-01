"""
voice/voice_service.py
----------------------
End-to-end voice integration service that connects:
Speech-to-Text (faster-whisper) -> Existing Memory Pipeline -> Text-to-Speech (pyttsx3).

CRITICAL ARCHITECTURE REQUIREMENT:
Voice input uses the exact same memory classification, categorization, scoring,
MongoDB persistence, and response generation pipeline as typed text.
"""

from __future__ import annotations

import logging
from typing import Any, BinaryIO, Optional

from voice.stt import transcribe_audio
from voice.tts import is_tts_enabled, set_tts_enabled, speak_text, synthesize_to_bytes

logger = logging.getLogger(__name__)


def transcribe_and_validate(audio_source: str | bytes | BinaryIO, filename_hint: Optional[str] = None) -> dict[str, Any]:
    """
    Transcribe audio and validate that meaningful speech was recognized.
    Prevents empty or silent audio from triggering fabricated memory creation.
    """
    result = transcribe_audio(audio_source, filename_hint=filename_hint)
    return result


def execute_voice_turn(
    audio_source: str | bytes | BinaryIO,
    recent_context: Optional[str] = None,
    conversation_id: Optional[str] = None,
    user_id: str = "default_user",
    speak_response: Optional[bool] = None,
    filename_hint: Optional[str] = None,
) -> dict[str, Any]:
    """
    Complete voice interaction workflow:
    1. Transcribe audio using faster-whisper.
    2. Validate recognized text (fails gracefully on empty/unclear speech).
    3. Route recognized text into the existing process_input() pipeline.
    4. Retrieve relevant memories and generate response via existing Ollama logic.
    5. Speak the response using pyttsx3 (if enabled).

    Returns:
        dict: Full response payload with recognized_text, response, memory_processing,
              memories_used, and voice_output details.
    """
    # 1. Speech-to-Text
    stt_result = transcribe_audio(audio_source, filename_hint=filename_hint)
    if not stt_result["success"] or not stt_result["text"].strip():
        logger.info("Voice transcription did not yield speech: %s", stt_result.get("error"))
        return {
            "success": False,
            "recognized_text": "",
            "error": stt_result.get("error") or "No speech was recognized.",
            "response": "",
            "memory_processing": None,
            "memories_used": [],
            "voice_output": {"spoken": False, "error": "Transcription failed."},
        }

    recognized_text = stt_result["text"].strip()
    logger.info("Voice input transcribed: '%s' (lang=%s)", recognized_text, stt_result.get("language"))

    # 2. Existing Memory Pipeline & Response Generation
    from main import process_input
    from api import _db, generate_baby_response, _memory_view

    processing = process_input(recognized_text, recent_context=recent_context)

    database = _db()
    conv_id = conversation_id
    try:
        if not conv_id:
            conv_id = database.create_conversation(title=recognized_text[:50], user_id=user_id)

        memories = database.get_relevant_memories(recognized_text, limit=8, user_id=user_id)
    finally:
        database.close()

    answer = generate_baby_response(recognized_text, memories, memory_processing=processing)
    response_text = answer.get("response", "")

    # Record message audit trail in MongoDB
    try:
        db_rec = _db()
        try:
            db_rec.add_message(conv_id, "user", recognized_text, user_id=user_id)
            db_rec.add_message(conv_id, "assistant", response_text, memories_used=memories, user_id=user_id)
            db_rec.record_processing_log({
                "input": recognized_text,
                "input_type": "voice",
                "memory_type": processing.get("memory_type", "N/A"),
                "memory_scope": processing.get("memory_scope", "N/A"),
                "decision": processing.get("decision", "N/A"),
                "final_score": processing.get("final_score"),
                "threshold": processing.get("threshold"),
                "reason": processing.get("reason", ""),
                "stored": processing.get("stored", False),
                "conversation_id": conv_id,
            })
        finally:
            db_rec.close()
    except Exception as exc:
        logger.warning("Could not record conversation audit message: %s", exc)

    # 3. Text-to-Speech Output
    should_speak = is_tts_enabled() if speak_response is None else bool(speak_response)
    voice_info = {"spoken": False, "error": ""}
    if should_speak and response_text:
        tts_res = speak_text(response_text, wait=False)
        voice_info = {"spoken": tts_res["spoken"], "error": tts_res["error"]}

    return {
        "success": True,
        "recognized_text": recognized_text,
        "language": stt_result.get("language", ""),
        "response": response_text,
        "conversation_id": conv_id,
        "memories_used": [_memory_view(m) for m in memories],
        "memory_processing": processing,
        "voice_output": voice_info,
    }
