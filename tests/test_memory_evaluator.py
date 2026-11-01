"""tests/test_memory_evaluator.py — Unit tests for memory_evaluator.py"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from memory_evaluator import (
    LONG_TERM_THRESHOLD,
    _validate_score,
    _validate_threshold,
    build_memory_document,
    calculate_final_score,
    make_memory_decision,
)


class TestValidateScore:

    def test_valid_floats(self):
        assert _validate_score(0.0, "s") == 0.0
        assert _validate_score(1.0, "s") == 1.0
        assert _validate_score(0.75, "s") == 0.75

    def test_bool_raises(self):
        with pytest.raises(ValueError, match="must be numeric, got boolean"):
            _validate_score(True, "s")
        with pytest.raises(ValueError, match="must be numeric, got boolean"):
            _validate_score(False, "s")

    def test_out_of_range(self):
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            _validate_score(1.1, "s")
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            _validate_score(-0.01, "s")

    def test_non_numeric(self):
        with pytest.raises(ValueError, match="must be numeric"):
            _validate_score("not_a_number", "s")


class TestCalculateFinalScore:

    def test_weighted_sum(self):
        score = calculate_final_score(1.0, 1.0, 1.0)
        assert score == 1.0

        score_zero = calculate_final_score(0.0, 0.0, 0.0)
        assert score_zero == 0.0

        expected = round(0.8 * 0.35 + 0.6 * 0.35 + 0.9 * 0.30, 4)
        assert calculate_final_score(0.8, 0.6, 0.9) == expected


class TestMakeMemoryDecision:

    def test_temporary_scope_skips_scoring(self):
        analysis = {
            "memory_type": "OTHER",
            "memory_scope": "TEMPORARY",
            "long_term_beneficial": False,
            "reason": "Current transient comment",
        }
        res = make_memory_decision(analysis)
        assert res["decision"] == "TEMPORARY"
        assert res["scoring_skipped"] is True
        assert res["final_score"] is None
        assert res["is_longterm"] is False

    def test_potential_long_term_meets_threshold(self):
        analysis = {
            "memory_type": "SEMANTIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "importance_score": 0.85,
            "persistence_score": 0.85,
            "usefulness_score": 0.85,
            "reason": "Stable preference",
        }
        res = make_memory_decision(analysis, threshold=0.70)
        assert res["decision"] == "LONG_TERM"
        assert res["is_longterm"] is True
        assert res["scoring_skipped"] is False
        assert res["final_score"] == 0.85

    def test_potential_long_term_below_threshold(self):
        analysis = {
            "memory_type": "EPISODIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "importance_score": 0.4,
            "persistence_score": 0.4,
            "usefulness_score": 0.4,
            "reason": "Minor event",
        }
        res = make_memory_decision(analysis, threshold=0.70)
        assert res["decision"] == "TEMPORARY"
        assert res["is_longterm"] is False
        assert res["final_score"] == 0.4

    def test_invalid_scope_raises(self):
        analysis = {
            "memory_type": "SEMANTIC",
            "memory_scope": "INVALID_SCOPE",
            "long_term_beneficial": True,
        }
        with pytest.raises(ValueError, match="memory_scope must be TEMPORARY or POTENTIAL_LONG_TERM"):
            make_memory_decision(analysis)


class TestBuildMemoryDocument:

    def test_build_long_term_document(self):
        analysis = {
            "memory_type": "SEMANTIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "importance_score": 0.9,
            "persistence_score": 0.9,
            "usefulness_score": 0.9,
            "reason": "Knowledge",
            "category": "preferences",
        }
        decision = {
            "decision": "LONG_TERM",
            "is_longterm": True,
            "final_score": 0.9,
            "reason": "Met threshold",
        }
        doc = build_memory_document("User likes Python", analysis, decision, user_id="user42")
        assert doc["memory_text"] == "User likes Python"
        assert doc["memory"] == "User likes Python"
        assert doc["memory_type"] == "SEMANTIC"
        assert doc["decision"] == "LONG_TERM"
        assert doc["retention_status"] == "long_term"
        assert doc["user_id"] == "user42"
        assert doc["final_score"] == 0.9
        assert "created_at" in doc

    def test_build_temporary_document(self):
        analysis = {
            "memory_type": "OTHER",
            "memory_scope": "TEMPORARY",
            "long_term_beneficial": False,
            "reason": "Chat greeting",
        }
        decision = {
            "decision": "TEMPORARY",
            "is_longterm": False,
            "final_score": None,
            "reason": "Temporary context",
        }
        doc = build_memory_document("Hello there", analysis, decision)
        assert doc["memory_text"] == "Hello there"
        assert doc["decision"] == "TEMPORARY"
        assert doc["retention_status"] == "temporary"
        assert doc["is_longterm"] is False
        assert "final_score" not in doc
