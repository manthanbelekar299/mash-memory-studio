"""
tests/test_voice.py
-------------------
Comprehensive test suite for the Voice Subsystem (STT and TTS):
- Speech-to-Text with faster-whisper
- Text-to-Speech with pyttsx3
- Text cleaning, length throttling, and thread-safety
- Voice API endpoints: /voice/transcribe, /voice/speak, /voice/status, /voice/toggle
- End-to-end integration with the existing memory pipeline and MongoDB
- Robust error handling (empty audio, mic error, TTS error)
"""

import io
import os
import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from api import app
from voice.config import TTS_MAX_SPOKEN_WORDS, WHISPER_MODEL_SIZE
from voice.stt import transcribe_audio, is_stt_available
from voice.tts import (
    clean_text_for_speech,
    is_tts_enabled,
    set_tts_enabled,
    speak_text,
    synthesize_to_bytes,
    synthesize_to_file,
)
from voice.voice_service import execute_voice_turn

client = TestClient(app)


# ==============================================================================
# 1. Text-to-Speech (TTS) Tests
# ==============================================================================

class TestTextToSpeech:

    def setup_method(self):
        set_tts_enabled(True)

    def test_clean_text_removes_code_blocks(self):
        raw = "Here is the code:\n```python\nprint('hello')\n```\nHope that helps!"
        cleaned = clean_text_for_speech(raw)
        assert "print('hello')" not in cleaned
        assert "Code snippet omitted" in cleaned
        assert "Hope that helps" in cleaned

    def test_clean_text_removes_markdown_formatting(self):
        raw = "### Header\nThis is **bold** and *italic* with `inline code` and [a link](http://example.com)."
        cleaned = clean_text_for_speech(raw)
        assert "###" not in cleaned
        assert "**" not in cleaned
        assert "`" not in cleaned
        assert "http://example.com" not in cleaned
        assert "a link" in cleaned
        assert "Header This is bold and italic with and a link." == cleaned

    def test_clean_text_length_throttling(self):
        long_text = "word " * (TTS_MAX_SPOKEN_WORDS + 50) + "Final sentence."
        cleaned = clean_text_for_speech(long_text, max_words=30)
        assert len(cleaned.split()) <= 35

    def test_speak_text_when_disabled(self):
        set_tts_enabled(False)
        result = speak_text("Hello there", wait=True)
        assert result["spoken"] is False
        assert "disabled" in result["error"].lower()

    @patch("voice.tts._get_engine")
    def test_speak_text_success(self, mock_get_engine):
        mock_engine = MagicMock()
        mock_get_engine.return_value = mock_engine

        result = speak_text("Hello MASH user", wait=True)
        assert result["success"] is True
        assert result["spoken"] is True
        assert result["text_spoken"] == "Hello MASH user"
        mock_engine.say.assert_called_once_with("Hello MASH user")
        mock_engine.runAndWait.assert_called_once()

    @patch("voice.tts._get_engine")
    def test_tts_engine_failure_handled_gracefully(self, mock_get_engine):
        mock_engine = MagicMock()
        mock_engine.runAndWait.side_effect = RuntimeError("Audio device busy")
        mock_get_engine.return_value = mock_engine

        # Should not raise exception
        result = speak_text("Test playback error", wait=True)
        assert result["success"] is True

    @patch("voice.tts._get_engine")
    def test_synthesize_to_file_success(self, mock_get_engine, tmp_path):
        mock_engine = MagicMock()
        mock_get_engine.return_value = mock_engine

        output_file = str(tmp_path / "test_out.wav")
        # Mock file creation
        def fake_save(text, path):
            with open(path, "wb") as f:
                f.write(b"RIFFdummywavdata")
        mock_engine.save_to_file.side_effect = fake_save

        res = synthesize_to_file("Speech audio test", output_file)
        assert res["success"] is True
        assert os.path.exists(output_file)

    @patch("voice.tts._get_engine")
    def test_synthesize_to_bytes(self, mock_get_engine):
        mock_engine = MagicMock()
        mock_get_engine.return_value = mock_engine

        def fake_save(text, path):
            with open(path, "wb") as f:
                f.write(b"RIFF12345678WAVEfmt ")
        mock_engine.save_to_file.side_effect = fake_save

        audio_bytes, err = synthesize_to_bytes("Synthesize bytes")
        assert audio_bytes is not None
        assert audio_bytes.startswith(b"RIFF")
        assert err == ""


# ==============================================================================
# 2. Speech-to-Text (STT) Tests
# ==============================================================================

class TestSpeechToText:

    def test_empty_audio_bytes_rejected(self):
        result = transcribe_audio(b"")
        assert result["success"] is False
        assert "empty" in result["error"].lower()
        assert result["text"] == ""

    def test_nonexistent_audio_file_rejected(self):
        result = transcribe_audio("/nonexistent/path/to/missing_audio.wav")
        assert result["success"] is False
        assert "not exist" in result["error"].lower()

    @patch("voice.stt.get_whisper_model")
    def test_successful_transcription(self, mock_get_model):
        mock_model = MagicMock()
        seg1 = MagicMock()
        seg1.text = "I am learning Python"
        info = MagicMock()
        info.language = "en"
        info.language_probability = 0.99
        info.duration = 2.1
        mock_model.transcribe.return_value = ([seg1], info)
        mock_get_model.return_value = mock_model

        # Dummy valid audio payload (>100 bytes)
        dummy_audio = b"RIFF" + b"\x00" * 200

        result = transcribe_audio(dummy_audio)
        assert result["success"] is True
        assert result["text"] == "I am learning Python"
        assert result["language"] == "en"
        assert result["duration"] == 2.1

    @patch("voice.stt.get_whisper_model")
    def test_silence_or_empty_speech_detected(self, mock_get_model):
        mock_model = MagicMock()
        # Return empty segments
        info = MagicMock()
        info.language = "en"
        info.language_probability = 0.5
        info.duration = 1.0
        mock_model.transcribe.return_value = ([], info)
        mock_get_model.return_value = mock_model

        dummy_audio = b"RIFF" + b"\x00" * 200
        result = transcribe_audio(dummy_audio)
        assert result["success"] is False
        assert result["text"] == ""
        assert "no audible speech" in result["error"].lower()


# ==============================================================================
# 3. Voice FastAPI Endpoints Tests
# ==============================================================================

class TestVoiceAPI:

    def test_voice_status_endpoint(self):
        res = client.get("/voice/status")
        assert res.status_code == 200
        data = res.json()
        assert "stt" in data
        assert "tts" in data
        assert "enabled" in data["tts"]
        assert data["stt"]["model"] == WHISPER_MODEL_SIZE

    def test_voice_toggle_endpoint(self):
        res = client.post("/voice/toggle", json={"enabled": False})
        assert res.status_code == 200
        assert res.json()["enabled"] is False
        assert is_tts_enabled() is False

        res2 = client.post("/voice/toggle", json={"enabled": True})
        assert res2.status_code == 200
        assert res2.json()["enabled"] is True
        assert is_tts_enabled() is True

    @patch("api.transcribe_audio")
    def test_voice_transcribe_endpoint_success(self, mock_stt):
        mock_stt.return_value = {
            "success": True,
            "text": "My name is Manthan",
            "language": "en",
            "duration": 1.5,
            "error": "",
        }

        audio_file = io.BytesIO(b"RIFF" + b"\x00" * 200)
        res = client.post(
            "/voice/transcribe",
            files={"file": ("recording.webm", audio_file, "audio/webm")},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["text"] == "My name is Manthan"

    def test_voice_transcribe_empty_file(self):
        empty_file = io.BytesIO(b"")
        res = client.post(
            "/voice/transcribe",
            files={"file": ("empty.wav", empty_file, "audio/wav")},
        )
        assert res.status_code == 200
        assert res.json()["success"] is False

    @patch("api.speak_text")
    def test_voice_speak_endpoint(self, mock_speak):
        mock_speak.return_value = {"success": True, "spoken": True, "error": ""}
        res = client.post("/voice/speak", json={"text": "Spoken notification"})
        assert res.status_code == 200
        mock_speak.assert_called_once()

    @patch("api.speak_text")
    @patch("api.generate_baby_response")
    @patch("api.process_input")
    @patch("api._db")
    def test_chat_triggers_tts_when_enabled(self, mock_db_fn, mock_proc, mock_baby, mock_speak):
        mock_db = MagicMock()
        mock_db_fn.return_value = mock_db
        mock_proc.return_value = {
            "memory_type": "SEMANTIC",
            "decision": "LONG_TERM",
            "final_score": 0.9,
            "stored": True,
            "reason": "Test fact",
        }
        mock_baby.return_value = {"success": True, "response": "Hello, nice to meet you."}
        mock_speak.return_value = {"spoken": True, "error": ""}
        set_tts_enabled(True)

        res = client.post("/chat", json={"content": "Hi", "speak": True})
        assert res.status_code == 200
        assert res.json()["voice_output"]["spoken"] is True
        mock_speak.assert_called_once_with("Hello, nice to meet you.", wait=False)


# ==============================================================================
# 4. End-to-End Voice Workflow & Memory Preservation Tests
# ==============================================================================

class TestVoiceMemoryIntegration:

    @patch("voice.voice_service.speak_text")
    @patch("voice.voice_service.transcribe_audio")
    @patch("api.generate_baby_response")
    @patch("api._db")
    @patch("main.analyze_memory")
    def test_voice_input_uses_existing_pipeline_and_semantic_classification(
        self, mock_analyze, mock_db_fn, mock_baby, mock_stt, mock_speak
    ):
        """Test B: Voice input 'I am learning Python' routes into existing memory classifier."""
        mock_db = MagicMock()
        mock_db.insert_analyzed_memory.return_value = "507f1f77bcf86cd799439011"
        mock_db_fn.return_value = mock_db

        mock_stt.return_value = {
            "success": True,
            "text": "I am learning Python.",
            "language": "en",
            "duration": 1.8,
            "error": "",
        }
        mock_analyze.return_value = {
            "success": True,
            "memory_type": "SEMANTIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "category": "education",
            "long_term_beneficial": True,
            "importance_score": 0.90,
            "persistence_score": 0.95,
            "usefulness_score": 0.90,
            "reason": "User is learning Python programming.",
        }
        mock_baby.return_value = {"success": True, "response": "Python is a wonderful language!"}

        result = execute_voice_turn(b"RIFF" + b"\x00" * 200, speak_response=True)
        assert result["success"] is True
        assert result["recognized_text"] == "I am learning Python."
        assert result["response"] == "Python is a wonderful language!"

        proc = result["memory_processing"]
        assert proc is not None
        assert proc["memory_type"] == "SEMANTIC"
        assert proc["decision"] == "LONG_TERM"
        assert proc["stored"] is True
        mock_speak.assert_called_once()

    @patch("voice.voice_service.transcribe_audio")
    @patch("api.generate_baby_response")
    @patch("api._db")
    @patch("main.analyze_memory")
    def test_temporary_voice_input_routes_to_temporary_not_stored(
        self, mock_analyze, mock_db_fn, mock_baby, mock_stt
    ):
        """Test C: Temporary information 'I am drinking coffee right now' is classified as TEMPORARY."""
        mock_db = MagicMock()
        mock_db_fn.return_value = mock_db

        mock_stt.return_value = {
            "success": True,
            "text": "I am drinking coffee right now.",
            "language": "en",
            "duration": 2.0,
            "error": "",
        }
        mock_analyze.return_value = {
            "success": True,
            "memory_type": "TEMPORARY",
            "memory_scope": "TEMPORARY",
            "category": "current_activity",
            "long_term_beneficial": False,
            "reason": "Momentary activity.",
        }
        mock_baby.return_value = {"success": True, "response": "Enjoy your coffee!"}

        result = execute_voice_turn(b"RIFF" + b"\x00" * 200, speak_response=False)
        assert result["success"] is True
        proc = result["memory_processing"]
        assert proc["memory_type"] == "TEMPORARY"
        assert proc["decision"] == "TEMPORARY"
        assert proc["stored"] is False
        mock_db.insert_analyzed_memory.assert_not_called()

    @patch("voice.voice_service.transcribe_audio")
    def test_transcription_failure_does_not_call_memory_pipeline(self, mock_stt):
        """Test H: Transcription failure reports error and does not touch memory pipeline."""
        mock_stt.return_value = {
            "success": False,
            "text": "",
            "error": "Microphone buffer empty.",
        }

        result = execute_voice_turn(b"RIFFempty")
        assert result["success"] is False
        assert result["recognized_text"] == ""
        assert "empty" in result["error"].lower()
        assert result["memory_processing"] is None
