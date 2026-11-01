"""tests/test_api.py — Comprehensive tests for FastAPI endpoints in api.py"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from api import app

client = TestClient(app)


class TestHealthEndpoint:

    @patch("api.check_mongodb_connection")
    @patch("api.check_ollama_connection")
    def test_health_healthy(self, mock_ollama, mock_mongo):
        mock_ollama.return_value = {"connected": True, "model_found": True, "model_used": "llama3.2:latest", "error": ""}
        mock_mongo.return_value = {"connected": True, "uri": "mongodb://localhost:27017/", "db_name": "agentic_memory", "error": ""}

        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["ollama"]["status"] == "connected"
        assert data["mongodb"]["status"] == "connected"

    @patch("api.check_mongodb_connection")
    @patch("api.check_ollama_connection")
    def test_health_degraded(self, mock_ollama, mock_mongo):
        mock_ollama.return_value = {"connected": True, "model_found": True, "model_used": "llama3.2:latest", "error": ""}
        mock_mongo.return_value = {"connected": False, "uri": "mongodb://localhost:27017/", "db_name": "agentic_memory", "error": "Refused"}

        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "degraded"
        assert data["mongodb"]["status"] == "disconnected"


class TestMemoryProcessEndpoint:

    @patch("api.process_input")
    def test_process_success(self, mock_process):
        mock_process.return_value = {
            "input": "I like Python",
            "pipeline_complete": True,
            "analysis_success": True,
            "memory_type": "SEMANTIC",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "decision": "LONG_TERM",
            "final_score": 0.95,
            "stored": True,
        }
        res = client.post("/memory/process", json={"content": "I like Python"})
        assert res.status_code == 200
        assert res.json()["decision"] == "LONG_TERM"

    @patch("api.process_input")
    def test_process_failure_returns_502(self, mock_process):
        mock_process.return_value = {
            "input": "fail",
            "pipeline_complete": False,
            "analysis_success": False,
            "reason": "Ollama timed out",
        }
        res = client.post("/memory/process", json={"content": "fail"})
        assert res.status_code == 502
        assert "Ollama timed out" in res.json()["detail"]


class TestChatEndpoint:

    @patch("api.generate_baby_response")
    @patch("api._db")
    @patch("api.process_input")
    def test_chat_success(self, mock_process, mock_get_db, mock_generate):
        mock_process.return_value = {"analysis_success": True, "memory_type": "OTHER", "decision": "TEMPORARY"}
        mock_db = MagicMock()
        mock_db.create_conversation.return_value = "conv_1"
        mock_db.get_relevant_memories.return_value = [
            {"_id": "m1", "memory_text": "Alice likes Python", "memory_type": "SEMANTIC"}
        ]
        mock_db.get_messages.return_value = []
        mock_get_db.return_value = mock_db
        mock_generate.return_value = {"success": True, "response": "Hello Alice, I know you like Python."}

        res = client.post("/chat", json={"content": "What language do I like?", "user_id": "alice"})
        assert res.status_code == 200
        data = res.json()
        assert data["response"] == "Hello Alice, I know you like Python."
        assert len(data["memories_used"]) == 1


class TestMemoriesCRUD:

    @patch("api._db")
    def test_create_memory_longterm(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.insert_analyzed_memory.return_value = "new_mem_1"
        mock_db.get_memory_by_id.return_value = {
            "_id": "new_mem_1",
            "memory_text": "Alice is a software engineer",
            "memory_type": "SEMANTIC",
            "importance_score": 0.9,
            "persistence_score": 0.9,
            "usefulness_score": 0.9,
            "final_score": 0.9,
            "retention_status": "long_term",
        }
        mock_get_db.return_value = mock_db

        payload = {
            "content": "Alice is a software engineer",
            "memory_type": "SEMANTIC",
            "importance_score": 0.9,
            "persistence_score": 0.9,
            "usefulness_score": 0.9,
            "reason": "Profession info",
        }
        res = client.post("/memories", json=payload)
        assert res.status_code == 201
        data = res.json()
        assert data["id"] == "new_mem_1"
        assert data["content"] == "Alice is a software engineer"

    @patch("api._db")
    def test_get_memories_list(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.get_all_memories.return_value = [
            {"_id": "m1", "memory_text": "Memory 1", "memory_type": "SEMANTIC"}
        ]
        mock_get_db.return_value = mock_db

        res = client.get("/memories")
        assert res.status_code == 200
        assert res.json()["count"] == 1

    @patch("api._db")
    def test_get_memory_by_id(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.get_memory_by_id.return_value = {
            "_id": "m1", "memory_text": "Found it", "memory_type": "EPISODIC"
        }
        mock_get_db.return_value = mock_db

        res = client.get("/memories/m1")
        assert res.status_code == 200
        assert res.json()["content"] == "Found it"

    @patch("api._db")
    def test_get_memory_by_id_not_found(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.get_memory_by_id.return_value = None
        mock_get_db.return_value = mock_db

        res = client.get("/memories/unknown_id")
        assert res.status_code == 404

    @patch("api._db")
    def test_update_memory_endpoint(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.update_memory.return_value = {
            "_id": "m1", "memory_text": "Updated text", "memory_type": "SEMANTIC"
        }
        mock_get_db.return_value = mock_db

        res = client.put("/memories/m1", json={"memory_text": "Updated text"})
        assert res.status_code == 200
        assert res.json()["content"] == "Updated text"

    @patch("api._db")
    def test_delete_memory_endpoint(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.delete_memory.return_value = True
        mock_get_db.return_value = mock_db

        res = client.delete("/memories/m1")
        assert res.status_code == 200
        assert res.json()["success"] is True


class TestOtherEndpoints:

    @patch("api._db")
    def test_get_graph(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.get_graph.return_value = {"nodes": [{"id": "1", "label": "A"}], "edges": []}
        mock_get_db.return_value = mock_db

        res = client.get("/memory/graph")
        assert res.status_code == 200
        assert len(res.json()["nodes"]) == 1

    @patch("api._db")
    def test_get_memory_kind_episodic(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.get_memories_by_type.return_value = [
            {"_id": "e1", "memory_text": "Event 1", "memory_type": "EPISODIC"}
        ]
        mock_get_db.return_value = mock_db

        res = client.get("/memory/episodic")
        assert res.status_code == 200
        assert res.json()["count"] == 1

    def test_get_memory_kind_invalid(self):
        res = client.get("/memory/invalid_kind")
        assert res.status_code == 404

    @patch("api._db")
    def test_conversations_flow(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.create_conversation.return_value = "new_cid"
        mock_db.get_conversations.return_value = [{"_id": "new_cid", "title": "My Conv"}]
        mock_db.get_messages.return_value = [{"_id": "msg1", "content": "Hi"}]
        mock_get_db.return_value = mock_db

        create_res = client.post("/conversations", json={"title": "My Conv", "user_id": "user1"})
        assert create_res.status_code == 200
        assert create_res.json()["conversation_id"] == "new_cid"

        list_res = client.get("/conversations")
        assert list_res.status_code == 200
        assert list_res.json()["count"] == 1

        msgs_res = client.get("/conversations/new_cid/messages")
        assert msgs_res.status_code == 200
        assert msgs_res.json()["count"] == 1

    @patch("api._db")
    def test_projects_and_documents(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.insert_collection_document.return_value = "doc_id_1"
        mock_db.get_collection_documents.return_value = [{"_id": "doc_id_1", "title": "Doc 1"}]
        mock_get_db.return_value = mock_db

        post_proj = client.post("/projects", json={"title": "Doc 1"})
        assert post_proj.status_code == 201

        get_proj = client.get("/projects")
        assert get_proj.status_code == 200
        assert get_proj.json()["count"] == 1

    @patch("api._db")
    def test_analytics_endpoint(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.get_memory_statistics.return_value = {"total_memories": 10, "semantic": 6}
        mock_get_db.return_value = mock_db

        res = client.get("/analytics")
        assert res.status_code == 200
        assert res.json()["total_memories"] == 10
