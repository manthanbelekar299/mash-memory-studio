"""tests/test_local_store.py — Tests for persistent SQLite fallback storage."""

import os
import sys
from unittest.mock import patch

from pymongo.errors import ConnectionFailure

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from database.local_store import LocalMongoClient
from database.mongodb import MemoryDatabase


class TestLocalFallbackPersistence:

    def test_sqlite_store_persists_across_reopen(self, tmp_path, monkeypatch):
        db_file = str(tmp_path / "mash_test.db")
        monkeypatch.setenv("LOCAL_DB_PATH", db_file)

        with patch("database.mongodb.MongoClient", side_effect=ConnectionFailure("down")):
            db = MemoryDatabase(uri="mongodb://localhost:27017/", allow_local_fallback=True)
            db.connect()
            assert db.is_connected is True
            assert db._using_local_fallback is True

            mem_id = db.insert_analyzed_memory({
                "memory_text": "I prefer Python and FastAPI for backend APIs.",
                "memory_type": "SEMANTIC",
                "long_term_beneficial": True,
                "importance_score": 0.9,
                "persistence_score": 0.95,
                "usefulness_score": 0.9,
                "final_score": 0.9175,
                "decision": "LONG_TERM",
                "reason": "Durable technical preference.",
                "category": "technical",
            })
            temp_id = db.insert_temporary_memory({
                "memory_text": "Drinking coffee right now.",
                "reason": "Transient activity.",
            })
            cid = db.create_conversation("Session 1")
            db.add_message(cid, "user", "Hello")
            db.record_processing_log({"input": "Hello", "decision": "LONG_TERM", "stored": True})
            proj_id = db.insert_collection_document("projects", {"title": "MASH", "category": "AI"})
            assert proj_id
            db.close()

            # Reopen fresh MemoryDatabase and confirm data persisted on disk
            db2 = MemoryDatabase(uri="mongodb://localhost:27017/", allow_local_fallback=True)
            db2.connect()
            fetched = db2.get_memory_by_id(mem_id)
            assert fetched is not None
            assert fetched["memory_text"] == "I prefer Python and FastAPI for backend APIs."
            assert len(db2.get_relevant_memories("Python backend", limit=5)) == 1
            assert len(db2.get_temporary_memories(limit=5)) == 1
            assert len(db2.get_messages(cid)) == 1
            assert len(db2.get_processing_logs(limit=5)) == 1
            assert len(db2.get_collection_documents("projects")) == 1
            stats = db2.get_memory_statistics()
            assert stats["total_memories"] == 1
            assert stats["semantic"] == 1
            assert stats["temporary"] == 1
            assert db2.delete_memory(temp_id) is True
            assert db2.update_memory(mem_id, {"category": "stack"})["category"] == "stack"
            db2.close()

    def test_local_client_upsert_relationship(self, tmp_path):
        client = LocalMongoClient(db_path=str(tmp_path / "rel.db"))
        col = client["agentic_memory"]["relationships"]
        col.update_one(
            {"source": "a", "target": "b"},
            {"$set": {"relationship": "related"}, "$setOnInsert": {"created_at": "2026-01-01"}},
            upsert=True,
        )
        col.update_one(
            {"source": "a", "target": "b"},
            {"$set": {"relationship": "supersedes"}, "$setOnInsert": {"created_at": "2026-99-99"}},
            upsert=True,
        )
        rows = list(col.find({"source": "a"}))
        assert len(rows) == 1
        assert rows[0]["relationship"] == "supersedes"
        assert rows[0]["created_at"] == "2026-01-01"
        client.close()
