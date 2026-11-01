"""tests/test_ollama_client.py — Unit tests for ai/ollama_client.py"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ai.ollama_client import (
    _coerce_score,
    _extract_json,
    analyze_memory,
    check_ollama_connection,
    classify_memory,
    generate_baby_response,
    validate_memory_analysis,
)


class TestScoreCoercion:

    def test_valid_float(self):
        score, err = _coerce_score(0.85, "test")
        assert score == 0.85
        assert err == ""

    def test_valid_integer(self):
        score, err = _coerce_score(1, "test")
        assert score == 1.0
        assert err == ""

    def test_boolean_rejected(self):
        score, err = _coerce_score(True, "test")
        assert score is None
        assert "must be numeric, got boolean" in err

    def test_out_of_bounds_high(self):
        score, err = _coerce_score(1.5, "test")
        assert score is None
        assert "between 0.0 and 1.0" in err

    def test_out_of_bounds_low(self):
        score, err = _coerce_score(-0.1, "test")
        assert score is None
        assert "between 0.0 and 1.0" in err

    def test_non_numeric_string(self):
        score, err = _coerce_score("abc", "test")
        assert score is None
        assert "not numeric" in err


class TestExtractJson:

    def test_clean_json(self):
        res = _extract_json('{"key": "value"}')
        assert res == {"key": "value"}

    def test_markdown_code_fenced(self):
        raw = "```json\n{\"memory_type\": \"SEMANTIC\"}\n```"
        res = _extract_json(raw)
        assert res == {"memory_type": "SEMANTIC"}

    def test_embedded_in_explanatory_prose(self):
        raw = 'Here is the analysis:\n{"memory_type": "EPISODIC", "reason": "event"}\nHope this helps.'
        res = _extract_json(raw)
        assert res == {"memory_type": "EPISODIC", "reason": "event"}

    def test_empty_or_none(self):
        assert _extract_json("") is None
        assert _extract_json(None) is None

    def test_invalid_json(self):
        assert _extract_json("not json at all") is None


class TestValidateMemoryAnalysis:

    def test_valid_temporary_analysis(self):
        data = {
            "memory_type": "OTHER",
            "memory_scope": "TEMPORARY",
            "long_term_beneficial": False,
            "reason": "Current transient comment",
        }
        val, err = validate_memory_analysis(data)
        assert err == ""
        assert val is not None
        assert val["memory_scope"] == "TEMPORARY"

    def test_valid_long_term_analysis(self):
        data = {
            "memory_type": "SEMANTIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "importance_score": 0.9,
            "persistence_score": 0.95,
            "usefulness_score": 0.85,
            "reason": "Durable preference",
        }
        val, err = validate_memory_analysis(data)
        assert err == ""
        assert val is not None
        assert val["importance_score"] == 0.9

    def test_missing_scores_for_long_term(self):
        data = {
            "memory_type": "SEMANTIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "reason": "Durable preference",
        }
        val, err = validate_memory_analysis(data)
        assert val is None
        assert "Missing required score field" in err

    def test_invalid_memory_type(self):
        data = {
            "memory_type": "UNKNOWN_TYPE",
            "memory_scope": "TEMPORARY",
            "long_term_beneficial": False,
            "reason": "comment",
        }
        val, err = validate_memory_analysis(data)
        assert val is None
        assert "'memory_type' must be one of" in err


class TestAnalyzeMemory:

    def test_empty_input_returns_failure(self):
        res = analyze_memory("")
        assert res["success"] is False
        assert "Empty input" in res["error"]

    @patch("ai.ollama_client._chat_json")
    def test_successful_analysis(self, mock_chat):
        mock_chat.return_value = {
            "message": {
                "content": '{"memory_type": "SEMANTIC", "memory_scope": "POTENTIAL_LONG_TERM", "long_term_beneficial": true, "importance_score": 0.9, "persistence_score": 0.9, "usefulness_score": 0.9, "reason": "User name"}'
            }
        }
        res = analyze_memory("My name is Alice")
        assert res["success"] is True
        assert res["memory_type"] == "SEMANTIC"

    @patch("ai.ollama_client._chat_json")
    def test_ollama_exception_handling(self, mock_chat):
        mock_chat.side_effect = Exception("Ollama server unreachable")
        res = analyze_memory("Test statement")
        assert res["success"] is False
        assert "Ollama server unreachable" in res["error"]


class TestGenerateBabyResponse:

    @patch("ai.ollama_client._get_client")
    def test_generate_response_with_memory_context(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.return_value = {"message": {"content": "Your favorite color is green."}}
        mock_get_client.return_value = mock_client

        memories = [{"memory_type": "SEMANTIC", "memory_text": "Favorite color is green"}]
        res = generate_baby_response("What is my favorite color?", memories)
        assert res["success"] is True
        assert res["response"] == "Your favorite color is green."

    @patch("ai.ollama_client._get_client")
    def test_generate_response_handles_error(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.side_effect = Exception("Model timeout")
        mock_get_client.return_value = mock_client

        res = generate_baby_response("Hello", [])
        assert res["success"] is False
        assert "Model timeout" in res["error"]


class TestCheckOllamaConnection:

    @patch("ai.ollama_client._get_client")
    def test_model_found(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.list.return_value = {
            "models": [{"model": "llama3.2:latest"}, {"model": "other:7b"}]
        }
        mock_get_client.return_value = mock_client

        with patch("ai.ollama_client.OLLAMA_MODEL", "llama3.2:latest"):
            res = check_ollama_connection()
            assert res["connected"] is True
            assert res["model_found"] is True

    @patch("ai.ollama_client._get_client")
    def test_connection_error(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.list.side_effect = Exception("Connection refused")
        mock_get_client.return_value = mock_client

        res = check_ollama_connection()
        assert res["connected"] is False
        assert res["model_found"] is False
