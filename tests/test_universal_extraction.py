"""tests/test_universal_extraction.py
------------------------------------
Comprehensive tests for Universal Memory Extraction, Atomic Segmentation,
and Flexible Classification in the Hybrid Agentic Memory System.
"""

import os
import sys
from unittest.mock import MagicMock, patch
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ai.ollama_client import (
    _extract_json,
    _normalize_type_and_intention,
    _validate_single_candidate,
    analyze_memory,
    validate_memory_analysis,
)
from database.mongodb import MemoryDatabase
from main import process_input
from memory_evaluator import build_memory_document, make_memory_decision


class TestAtomicSegmentationValidation:
    """Test segmentation of compound sentences into independent atomic candidates."""

    def test_multi_fact_compound_payload_validation(self):
        payload = {
            "extracted_memories": [
                {
                    "candidate_text": "My name is Manthan",
                    "memory_type": "SEMANTIC",
                    "category": "personal_identity",
                    "sub_type": "name",
                    "memory_scope": "POTENTIAL_LONG_TERM",
                    "long_term_beneficial": True,
                    "is_intention": False,
                    "importance_score": 0.95,
                    "persistence_score": 0.99,
                    "usefulness_score": 0.95,
                    "reason": "User identity",
                },
                {
                    "candidate_text": "I like cricket",
                    "memory_type": "PREFERENCES",
                    "category": "hobbies",
                    "sub_type": "sports",
                    "memory_scope": "POTENTIAL_LONG_TERM",
                    "long_term_beneficial": True,
                    "is_intention": False,
                    "importance_score": 0.8,
                    "persistence_score": 0.9,
                    "usefulness_score": 0.8,
                    "reason": "Personal hobby",
                },
                {
                    "candidate_text": "I bought a phone yesterday",
                    "memory_type": "EPISODIC",
                    "category": "life_events",
                    "sub_type": "purchase",
                    "memory_scope": "POTENTIAL_LONG_TERM",
                    "long_term_beneficial": True,
                    "is_intention": False,
                    "importance_score": 0.75,
                    "persistence_score": 0.85,
                    "usefulness_score": 0.75,
                    "reason": "Past purchase event",
                },
                {
                    "candidate_text": "I plan to learn Python",
                    "memory_type": "INTENTIONS",
                    "category": "future_intention",
                    "sub_type": "learning_goal",
                    "memory_scope": "POTENTIAL_LONG_TERM",
                    "long_term_beneficial": True,
                    "is_intention": True,
                    "importance_score": 0.9,
                    "persistence_score": 0.95,
                    "usefulness_score": 0.9,
                    "reason": "Future learning intention",
                },
            ]
        }

        validated, err = validate_memory_analysis(payload)
        assert err == ""
        assert validated is not None
        memories = validated["extracted_memories"]
        assert len(memories) == 4

        # Candidate 1: Name
        assert memories[0]["memory_type"] == "SEMANTIC"
        assert memories[0]["category"] == "personal_identity"
        assert memories[0]["is_intention"] is False

        # Candidate 2: Preference normalized from PREFERENCES to SEMANTIC
        assert memories[1]["memory_type"] == "SEMANTIC"
        assert memories[1]["category"] == "hobbies"

        # Candidate 3: Event
        assert memories[2]["memory_type"] == "EPISODIC"
        assert memories[2]["is_intention"] is False

        # Candidate 4: Future intention normalized from INTENTIONS to EPISODIC with is_intention=True
        assert memories[3]["memory_type"] == "EPISODIC"
        assert memories[3]["is_intention"] is True
        assert memories[3]["category"] == "future_intention"

    def test_json_list_wrapped_automatically(self):
        raw = """[
            {"candidate_text": "I live in Nagpur", "memory_type": "SEMANTIC", "category": "location"}
        ]"""
        extracted = _extract_json(raw)
        assert extracted is not None
        assert "extracted_memories" in extracted
        assert len(extracted["extracted_memories"]) == 1


class TestTypeAndIntentionNormalization:
    """Test flexible category and memory type normalization."""

    def test_intention_mapping(self):
        mem_type, is_intent, cat = _normalize_type_and_intention("INTENTIONS", False, "career")
        assert mem_type == "EPISODIC"
        assert is_intent is True
        assert cat == "career"

    def test_goal_category_triggers_intention(self):
        mem_type, is_intent, cat = _normalize_type_and_intention("EPISODIC", False, "future_intention")
        assert mem_type == "EPISODIC"
        assert is_intent is True

    def test_procedural_mapping(self):
        mem_type, is_intent, cat = _normalize_type_and_intention("INSTRUCTIONS", False, "deployment")
        assert mem_type == "PROCEDURAL"
        assert is_intent is False

    def test_semantic_mapping(self):
        mem_type, is_intent, cat = _normalize_type_and_intention("FACTS", False, "technology")
        assert mem_type == "SEMANTIC"
        assert is_intent is False


class TestPipelineIndependentEvaluation:
    """Test that each candidate is scored and stored independently."""

    @patch("main.MemoryDatabase")
    @patch("main.analyze_memory")
    def test_compound_input_independent_decisions(self, mock_analyze, mock_db_class):
        mock_analyze.return_value = {
            "success": True,
            "extracted_memories": [
                {
                    "candidate_text": "My name is Manthan",
                    "memory_type": "SEMANTIC",
                    "category": "personal_identity",
                    "memory_scope": "POTENTIAL_LONG_TERM",
                    "long_term_beneficial": True,
                    "importance_score": 0.95,
                    "persistence_score": 0.95,
                    "usefulness_score": 0.95,
                    "reason": "Name",
                },
                {
                    "candidate_text": "I am feeling cold right now",
                    "memory_type": "OTHER",
                    "category": "temporary_context",
                    "memory_scope": "TEMPORARY",
                    "long_term_beneficial": False,
                    "reason": "Momentary comment",
                },
            ],
            "model_used": "llama3.2:latest",
            "error": "",
        }

        mock_db = MagicMock()
        mock_db.insert_analyzed_memory.return_value = "id_manthan_123"
        mock_db_class.return_value = mock_db

        result = process_input("My name is Manthan and I am feeling cold right now")

        assert result["pipeline_complete"] is True
        assert result["extracted_count"] == 2
        assert len(result["memories"]) == 2

        # First candidate: LONG_TERM and stored
        mem1 = result["memories"][0]
        assert mem1["decision"] == "LONG_TERM"
        assert mem1["stored"] is True
        assert mem1["mongodb_status"] == "STORED"

        # Second candidate: TEMPORARY, not stored
        mem2 = result["memories"][1]
        assert mem2["decision"] == "TEMPORARY"
        assert mem2["stored"] is False
        assert mem2["mongodb_status"] == "NOT STORED"


class TestContradictionAndIntentionFulfillment:
    """Test contradiction resolution and future intention fulfillment."""

    def test_detect_location_contradiction(self):
        db = MemoryDatabase()
        db._collection = MagicMock()
        db._client = MagicMock()
        from bson import ObjectId
        old_id = ObjectId()
        mock_find = MagicMock()
        mock_find.limit.return_value = [
            {"_id": old_id, "memory_text": "I live in Nagpur", "retention_status": "long_term"}
        ]
        db._collection.find = MagicMock(return_value=mock_find)

        conflict = db.detect_contradiction("I live in Mumbai")
        assert conflict is not None
        assert conflict["_id"] == old_id

    def test_detect_tech_stack_contradiction(self):
        db = MemoryDatabase()
        db._collection = MagicMock()
        db._client = MagicMock()
        from bson import ObjectId
        old_id = ObjectId()
        mock_find = MagicMock()
        mock_find.limit.return_value = [
            {"_id": old_id, "memory_text": "My project uses Python", "retention_status": "long_term"}
        ]
        db._collection.find = MagicMock(return_value=mock_find)

        conflict = db.detect_contradiction("My project uses Rust")
        assert conflict is not None
        assert conflict["_id"] == old_id

    def test_detect_intention_fulfillment(self):
        db = MemoryDatabase()
        db._collection = MagicMock()
        db._client = MagicMock()
        from bson import ObjectId
        old_id = ObjectId()
        mock_find = MagicMock()
        mock_find.limit.return_value = [
            {
                "_id": old_id,
                "memory_text": "I plan to buy a car next year",
                "is_intention": True,
                "category": "future_intention",
                "retention_status": "long_term",
            }
        ]
        db._collection.find = MagicMock(return_value=mock_find)

        # User reports they bought a car
        fulfilled = db.detect_contradiction("I bought a car yesterday")
        assert fulfilled is not None
        assert fulfilled["_id"] == old_id


class TestDocumentBuildingMetadata:
    """Test that build_memory_document preserves flexible category and intention fields."""

    def test_metadata_fields_preserved(self):
        analysis = {
            "memory_type": "EPISODIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "category": "future_intention",
            "sub_type": "learning_goal",
            "is_intention": True,
            "long_term_beneficial": True,
            "importance_score": 0.9,
            "persistence_score": 0.95,
            "usefulness_score": 0.9,
            "reason": "Learning goal",
        }
        decision = {
            "decision": "LONG_TERM",
            "is_longterm": True,
            "final_score": 0.9175,
            "reason": "Passed threshold",
        }
        doc = build_memory_document("I plan to learn Python", analysis, decision)
        assert doc["candidate_text"] == "I plan to learn Python"
        assert doc["memory_type"] == "EPISODIC"
        assert doc["category"] == "future_intention"
        assert doc["sub_type"] == "learning_goal"
        assert doc["is_intention"] is True
        assert doc["decision"] == "LONG_TERM"
        assert doc["final_score"] == 0.9175
