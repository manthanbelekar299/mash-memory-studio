"""
tests/test_voice.py
-------------------
Comprehensive test suite for the Voice Subsystem (Speech-to-Text):
- Speech-to-Text with faster-whisper
- Voice API endpoints: /voice/transcribe, /voice/status
- End-to-end integration with the existing memory pipeline and MongoDB
- Robust error handling (empty audio, silence, transcription error)
"""

import io
import os
import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from api import app
from voice.config import WHISPER_MODEL_SIZE
from voice.stt import transcribe_audio
from voice.voice_service import execute_voice_turn

client = TestClient(app)


# ==============================================================================
# 1. Speech-to-Text (STT) Tests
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
# 2. Voice FastAPI Endpoints Tests
# ==============================================================================

class TestVoiceAPI:

    def test_voice_status_endpoint(self):
        res = client.get("/voice/status")
        assert res.status_code == 200
        data = res.json()
        assert "stt" in data
        assert "tts" not in data
        assert data["stt"]["model"] == WHISPER_MODEL_SIZE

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

    @patch("api.generate_baby_response")
    @patch("api.process_input")
    @patch("api._db")
    def test_chat_response_excludes_tts_voice_output(self, mock_db_fn, mock_proc, mock_baby):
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

        res = client.post("/chat", json={"content": "Hi"})
        assert res.status_code == 200
        assert "voice_output" not in res.json()


# ==============================================================================
# 3. End-to-End Voice Workflow & Memory Preservation Tests
# ==============================================================================

class TestVoiceMemoryIntegration:

    @patch("voice.voice_service.transcribe_audio")
    @patch("api.generate_baby_response")
    @patch("api._db")
    @patch("main.MemoryDatabase")
    @patch("main.analyze_memory")
    def test_voice_input_uses_existing_pipeline_and_semantic_classification(
        self, mock_analyze, mock_main_db_cls, mock_db_fn, mock_baby, mock_stt
    ):
        """Voice input 'I am learning Python' routes into existing memory classifier."""
        mock_db = MagicMock()
        mock_db.insert_analyzed_memory.return_value = "507f1f77bcf86cd799439011"
        mock_db.detect_contradiction.return_value = None
        mock_db_fn.return_value = mock_db
        mock_main_db_cls.return_value = mock_db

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

        result = execute_voice_turn(b"RIFF" + b"\x00" * 200)
        assert result["success"] is True
        assert result["recognized_text"] == "I am learning Python."
        assert result["response"] == "Python is a wonderful language!"

        proc = result["memory_processing"]
        assert proc is not None
        assert proc["memory_type"] == "SEMANTIC"
        assert proc["decision"] == "LONG_TERM"
        assert proc["stored"] is True

    @patch("voice.voice_service.transcribe_audio")
    @patch("api.generate_baby_response")
    @patch("api._db")
    @patch("main.analyze_memory")
    def test_temporary_voice_input_routes_to_temporary_not_stored(
        self, mock_analyze, mock_db_fn, mock_baby, mock_stt
    ):
        """Temporary information 'I am drinking coffee right now' is classified as TEMPORARY."""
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

        result = execute_voice_turn(b"RIFF" + b"\x00" * 200)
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
