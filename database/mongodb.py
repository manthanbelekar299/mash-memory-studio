"""
database/mongodb.py
────────────────────
MongoDB persistence layer for the Hybrid Agentic Memory System.

Responsibilities:
    - Connect to MongoDB (URI from MONGODB_URI env var).
    - Insert, retrieve, update, and delete memory documents.
    - Query by memory_type.
    - Retrieve relevant previous memories for LLM context.

Database  : agentic_memory  (configurable via MONGODB_DB env var)
Collection: memories

Current document schema:
    {
        "memory_text"            : str,
        "memory"                 : str  (legacy alias for retrieval helpers),
        "memory_type"            : "SEMANTIC" | "EPISODIC" | "PROCEDURAL" | "OTHER",
        "long_term_beneficial"   : bool,
        "importance_score"       : float,
        "persistence_score"      : float,
        "usefulness_score"       : float,
        "final_score"            : float,
        "decision"               : "LONG_TERM",
        "reason"                 : str,
        "created_at"             : str  (ISO-8601)
    }

Environment variables:
    MONGODB_URI  — connection URI (default: mongodb://localhost:27017/)
    MONGODB_DB   — database name  (default: agentic_memory)
    MONGODB_COLLECTION — collection name (default: memories)
"""

import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from pymongo import MongoClient, TEXT, DESCENDING, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import (
    ConnectionFailure,
    OperationFailure,
    ServerSelectionTimeoutError,
)

from database.local_store import LocalMongoClient

_REAL_MONGO_CLIENT = MongoClient
_MONGO_DOWN_CACHE: dict[str, float] = {}
_MONGO_RETRY_COOLDOWN_SECONDS = 15.0

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
# MONGODB_DB is retained for compatibility; DATABASE is the deployment-facing
# spelling documented for Atlas and hosted environments.
MONGODB_DB: str = os.getenv("MONGODB_DATABASE", os.getenv("MONGODB_DB", "agentic_memory"))
COLLECTION_NAME: str = os.getenv("MONGODB_COLLECTION", "memories")

VALID_MEMORY_TYPES = {"SEMANTIC", "EPISODIC", "PROCEDURAL", "TEMPORARY", "OTHER"}


def is_local_fallback_enabled(uri: Optional[str] = None) -> bool:
    """Return True when local SQLite fallback is allowed for unreachable local MongoDB."""
    mode = os.getenv("MONGODB_LOCAL_FALLBACK", "true").strip().lower()
    if mode in {"0", "false", "no", "off"}:
        return False
    if mode == "force":
        return True
    target_uri = (uri or MONGODB_URI).lower()
    return "localhost" in target_uri or "127.0.0.1" in target_uri


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------

class MemoryDatabase:
    """
    Manages the connection to MongoDB and all memory CRUD operations.

    Usage (preferred):
        db = MemoryDatabase()
        db.connect()
        db.insert_memory(...)
        db.close()

    Or use as a context manager:
        with MemoryDatabase() as db:
            db.insert_memory(...)
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        db_name: Optional[str] = None,
        allow_local_fallback: Optional[bool] = None,
    ) -> None:
        self._uri = uri or MONGODB_URI
        self._db_name = db_name or MONGODB_DB
        self._allow_local_fallback = allow_local_fallback
        self._using_local_fallback = False
        self._client: Optional[MongoClient] = None
        self._collection: Optional[Collection] = None
        self._temporary_collection: Optional[Collection] = None
        self._conversations_collection: Optional[Collection] = None
        self._messages_collection: Optional[Collection] = None
        self._relationships_collection: Optional[Collection] = None
        self._logs_collection: Optional[Collection] = None

    # ── Context manager ────────────────────────────────────────────────────

    def __enter__(self) -> "MemoryDatabase":
        self.connect()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ── Connection ─────────────────────────────────────────────────────────

    def _bind_collections(self, db: object) -> None:
        self._collection = db[COLLECTION_NAME]
        self._temporary_collection = db["temporary_memories"]
        self._conversations_collection = db["conversations"]
        self._messages_collection = db["messages"]
        self._relationships_collection = db["relationships"]
        self._logs_collection = db["processing_logs"]

    def _connect_local_fallback(self) -> None:
        self._client = LocalMongoClient()
        self._using_local_fallback = True
        self._bind_collections(self._client[self._db_name])
        self._ensure_indexes()
        logger.warning(
            "MongoDB unreachable (%s); using persistent local SQLite store for %s.",
            self._uri,
            self._db_name,
        )

    def _fallback_allowed(self) -> bool:
        if self._allow_local_fallback is not None:
            return bool(self._allow_local_fallback)
        return is_local_fallback_enabled(self._uri)

    def connect(self) -> None:
        """
        Connect to MongoDB and initialise the collections and indexes.

        Falls back to the persistent SQLite local store when local MongoDB
        is unreachable and fallback is enabled.

        Raises
        ------
        ConnectionFailure
            If MongoDB is unreachable and local fallback is disabled.
        """
        unpatched_client = MongoClient is _REAL_MONGO_CLIENT
        last_down = _MONGO_DOWN_CACHE.get(self._uri, 0.0)
        if (
            unpatched_client
            and self._fallback_allowed()
            and (time.monotonic() - last_down) < _MONGO_RETRY_COOLDOWN_SECONDS
        ):
            self._connect_local_fallback()
            return

        is_local = "localhost" in self._uri.lower() or "127.0.0.1" in self._uri.lower()
        timeout_ms = 400 if (unpatched_client and is_local) else 2000

        try:
            self._client = MongoClient(
                self._uri,
                serverSelectionTimeoutMS=timeout_ms,
            )
            self._client.admin.command("ping")
            _MONGO_DOWN_CACHE.pop(self._uri, None)
            self._using_local_fallback = False
            self._bind_collections(self._client[self._db_name])
            self._ensure_indexes()
            logger.info("Connected to MongoDB: %s / %s", self._uri, self._db_name)
        except (ConnectionFailure, ServerSelectionTimeoutError) as exc:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
            if unpatched_client:
                _MONGO_DOWN_CACHE[self._uri] = time.monotonic()
            if self._fallback_allowed():
                self._connect_local_fallback()
                return
            logger.error("MongoDB connection failed: %s", exc)
            raise

    def close(self) -> None:
        """Close the MongoDB connection."""
        if self._client:
            self._client.close()
            self._client = None
            self._using_local_fallback = False
            self._collection = None
            self._temporary_collection = None
            self._conversations_collection = None
            self._messages_collection = None
            self._relationships_collection = None
            self._logs_collection = None
            logger.info("MongoDB connection closed.")

    @property
    def is_connected(self) -> bool:
        return self._collection is not None

    def _ensure_indexes(self) -> None:
        """Create indexes for efficient querying."""
        try:
            if self._collection is not None:
                # Index on memory_type for filtered queries
                self._collection.create_index("memory_type")
                # Index on created_at for chronological retrieval
                self._collection.create_index([("created_at", DESCENDING)])
                # Index on retention status
                self._collection.create_index("retention_status")
                # Index on user_id
                self._collection.create_index("user_id")
                # Index on normalized text for duplicate detection
                self._collection.create_index("normalized_text")
                # Text index for relevant-memory retrieval.
                self._collection.create_index(
                    [("memory_text", TEXT), ("memory", TEXT), ("category", TEXT)],
                    name="memory_text_index",
                )
            if self._temporary_collection is not None:
                self._temporary_collection.create_index([("expires_at_date", 1)], expireAfterSeconds=0)
                self._temporary_collection.create_index([("created_at", DESCENDING)])
            if self._conversations_collection is not None:
                self._conversations_collection.create_index("user_id")
                self._conversations_collection.create_index([("created_at", DESCENDING)])
            if self._messages_collection is not None:
                self._messages_collection.create_index("conversation_id")
                self._messages_collection.create_index([("created_at", 1)])
            if self._relationships_collection is not None:
                self._relationships_collection.create_index([("source", 1), ("target", 1)])
            if self._logs_collection is not None:
                self._logs_collection.create_index([("created_at", DESCENDING)])
            logger.debug("MongoDB indexes ensured.")
        except OperationFailure as exc:
            # Non-fatal — log and continue
            logger.warning("Could not create indexes: %s", exc)

    def _require_connection(self) -> None:
        if not self.is_connected:
            raise RuntimeError(
                "Not connected to MongoDB. Call connect() first."
            )

    @staticmethod
    def _validate_score(value: object, field_name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{field_name} must be numeric, got boolean.")
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must be numeric.") from exc
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"{field_name} must be between 0.0 and 1.0.")
        return round(score, 4)

    def _normalize_analysis_document(self, document: dict) -> dict:
        """Validate and normalize a new-architecture memory document."""
        if not isinstance(document, dict):
            raise ValueError("Memory document must be a dict.")

        memory_value = document.get("memory_text") or document.get("memory")
        if not isinstance(memory_value, str):
            raise ValueError("memory_text is required and must be a string.")
        memory_text = memory_value.strip()
        if not memory_text:
            raise ValueError("memory_text is required.")

        memory_type = (document.get("memory_type") or "").strip().upper()
        if memory_type not in VALID_MEMORY_TYPES:
            raise ValueError(
                f"Invalid memory_type: {memory_type!r}. "
                f"Must be one of {VALID_MEMORY_TYPES}."
            )

        long_term_beneficial = document.get("long_term_beneficial")
        if not isinstance(long_term_beneficial, bool):
            raise ValueError("long_term_beneficial must be a boolean.")

        decision = (document.get("decision") or "").strip().upper()
        if decision != "LONG_TERM":
            raise ValueError("Only LONG_TERM memories may be inserted.")

        reason = document.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string.")

        normalized = dict(document)
        normalized["memory_text"] = memory_text
        normalized["memory"] = memory_text
        normalized["memory_type"] = memory_type
        normalized["long_term_beneficial"] = long_term_beneficial
        normalized["importance_score"] = self._validate_score(
            document.get("importance_score"), "importance_score"
        )
        normalized["persistence_score"] = self._validate_score(
            document.get("persistence_score"), "persistence_score"
        )
        normalized["usefulness_score"] = self._validate_score(
            document.get("usefulness_score"), "usefulness_score"
        )
        normalized["final_score"] = self._validate_score(
            document.get("final_score"), "final_score"
        )
        normalized["decision"] = decision
        normalized["reason"] = reason.strip()
        now = datetime.now(timezone.utc).isoformat()
        normalized.setdefault("user_id", document.get("user_id", "default_user"))
        normalized.setdefault("conversation_id", document.get("conversation_id", "default_conversation"))
        normalized.setdefault("category", document.get("category", "general"))
        normalized.setdefault("sub_type", document.get("sub_type", normalized["category"]))
        normalized.setdefault("is_intention", bool(document.get("is_intention", False)))
        normalized.setdefault("candidate_text", memory_text)
        normalized.setdefault("retention_status", "long_term")
        normalized.setdefault("is_longterm", True)
        normalized.setdefault("created_at", now)
        normalized.setdefault("updated_at", now)
        normalized.setdefault("last_accessed", now)
        normalized.setdefault("access_count", 1)
        normalized.setdefault("related_memory_ids", list(document.get("related_memory_ids") or []))
        normalized.setdefault("contradicts_memory_id", document.get("contradicts_memory_id", None))
        normalized.setdefault("source", document.get("source", "user_message"))
        # Used for deterministic duplicate detection without asking the LLM to
        # decide whether two records are the same fact.
        normalized["normalized_text"] = " ".join(memory_text.casefold().split())
        return normalized

    def _normalize_temporary_document(self, document: dict) -> dict:
        """Validate and normalize a temporary/session memory document with explicit expiration."""
        if not isinstance(document, dict):
            raise ValueError("Temporary memory document must be a dict.")

        memory_value = document.get("memory_text") or document.get("memory") or document.get("content")
        if not isinstance(memory_value, str) or not memory_value.strip():
            raise ValueError("memory_text is required.")
        memory_text = memory_value.strip()

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        from datetime import timedelta
        ttl_hours = int(os.getenv("TEMPORARY_MEMORY_TTL_HOURS", "24"))
        expires_dt = now_dt + timedelta(hours=ttl_hours)
        expires_at = expires_dt.isoformat()

        memory_type = (document.get("memory_type") or "TEMPORARY").strip().upper()
        if memory_type not in VALID_MEMORY_TYPES:
            memory_type = "TEMPORARY"

        importance = 0.0
        if "importance_score" in document and document["importance_score"] is not None:
            try:
                importance = self._validate_score(document["importance_score"], "importance_score")
            except Exception:
                importance = 0.0

        normalized = {
            "memory_text": memory_text,
            "memory": memory_text,
            "memory_type": memory_type,
            "category": document.get("category", "transient_activity"),
            "long_term_beneficial": False,
            "importance_score": importance,
            "persistence_score": 0.0,
            "usefulness_score": 0.0,
            "final_score": 0.0,
            "decision": "TEMPORARY",
            "retention_status": "temporary",
            "is_longterm": False,
            "reason": document.get("reason", "Temporary conversational context."),
            "user_id": document.get("user_id", "default_user"),
            "conversation_id": document.get("conversation_id", "default_conversation"),
            "created_at": document.get("created_at", now),
            "updated_at": document.get("updated_at", now),
            "last_accessed": now,
            "access_count": 1,
            "expires_at": expires_at,
            "expires_at_date": expires_dt,
            "normalized_text": " ".join(memory_text.casefold().split()),
            "source": document.get("source", "user_message"),
            "related_memory_ids": list(document.get("related_memory_ids") or []),
            "contradicts_memory_id": None,
        }
        return normalized

    # ── Insert ─────────────────────────────────────────────────────────────

    def detect_contradiction(
        self,
        memory_text: str,
        category: str = "",
        user_id: str = "default_user",
    ) -> Optional[dict]:
        """
        Check if memory_text updates or contradicts an existing active memory.
        Returns the conflicting existing document if detected, else None.
        """
        self._require_connection()
        if not memory_text or not memory_text.strip():
            return None

        query: dict = {
            "retention_status": {"$in": ["long_term", "retained", "LONG_TERM"]},
        }
        if user_id:
            query["user_id"] = user_id

        try:
            cursor = self._collection.find(query).limit(100)
            text_lower = memory_text.casefold()

            patterns = [
                (r"\b(?:my name is|my name's|call me|i am called)\s+([a-z\s]+)", "identity"),
                (r"\b(?:i live in|i moved to|my city is|i reside in)\s+([a-z\s]+)", "location"),
                (r"\b(?:i work as|my job is|my role is|i am a)\s+([a-z\s]+)", "role"),
                (r"\b(?:i prefer|my favorite|my favourite)\s+([a-z\s]+)", "preference"),
                (r"\b(?:my project uses|our stack is|we use)\s+([a-z\s]+)", "tech_choice"),
            ]

            docs = list(cursor)
            for pattern, group_name in patterns:
                match = re.search(pattern, text_lower)
                if match:
                    val = match.group(1).strip()
                    for doc in docs:
                        doc_text = (doc.get("memory_text") or doc.get("memory", "")).casefold()
                        doc_match = re.search(pattern, doc_text)
                        if doc_match:
                            doc_val = doc_match.group(1).strip()
                            if val != doc_val:
                                return doc
                    break

            # Intention fulfillment / completion check:
            # If new statement is a past event/achievement that fulfills an existing future intention:
            completion_patterns = [
                (r"\b(?:i bought|i purchased|got a|bought a)\s+([a-z0-9\s]+)", r"\b(?:plan to buy|will buy|planning to buy|want to buy)\s+([a-z0-9\s]+)"),
                (r"\b(?:completed|finished|shipped)\s+([a-z0-9\s]+)", r"\b(?:plan to finish|plan to complete|will finish|will complete)\s+([a-z0-9\s]+)"),
                (r"\b(?:learned|mastered)\s+([a-z0-9\s]+)", r"\b(?:plan to learn|will learn|learning)\s+([a-z0-9\s]+)"),
            ]
            for comp_pat, intent_pat in completion_patterns:
                comp_match = re.search(comp_pat, text_lower)
                if comp_match:
                    comp_target = comp_match.group(1).strip()
                    for doc in docs:
                        doc_text = (doc.get("memory_text") or doc.get("memory", "")).casefold()
                        if doc.get("is_intention") or "plan" in doc_text or "will" in doc_text:
                            intent_match = re.search(intent_pat, doc_text)
                            if intent_match:
                                intent_target = intent_match.group(1).strip()
                                if any(word in comp_target for word in intent_target.split() if len(word) > 2) or \
                                   any(word in intent_target for word in comp_target.split() if len(word) > 2):
                                    return doc
        except Exception as exc:
            logger.debug("Contradiction check failed: %s", exc)

        return None

    def supersede_memory(self, old_id: str, new_id: str) -> bool:
        """Mark an older memory as superseded by a newer correction while preserving history."""
        self._require_connection()
        try:
            now = datetime.now(timezone.utc).isoformat()
            result = self._collection.update_one(
                {"_id": ObjectId(old_id)},
                {"$set": {
                    "retention_status": "superseded",
                    "superseded_by": str(new_id),
                    "updated_at": now,
                }}
            )
            return result.modified_count > 0
        except Exception as exc:
            logger.error("Error superseding memory %s: %s", old_id, exc)
            return False

    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relationship: str = "related",
        confidence: float = 1.0,
    ) -> bool:
        """Insert or update a semantic relationship edge between two memories."""
        self._require_connection()
        col = self._relationships_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["relationships"]
        if col is None:
            return False
        try:
            now = datetime.now(timezone.utc).isoformat()
            col.update_one(
                {"source": str(source_id), "target": str(target_id)},
                {"$set": {
                    "source": str(source_id),
                    "target": str(target_id),
                    "relationship": relationship,
                    "confidence": float(confidence),
                    "updated_at": now,
                }, "$setOnInsert": {"created_at": now}},
                upsert=True,
            )
            return True
        except Exception as exc:
            logger.error("Error adding relationship (%s -> %s): %s", source_id, target_id, exc)
            return False

    def insert_temporary_memory(self, document: dict) -> str:
        """Insert a temporary memory with explicit expiration (TTL)."""
        self._require_connection()
        col = self._temporary_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["temporary_memories"]
        if col is None:
            col = self._collection
        normalized = self._normalize_temporary_document(document)
        result = col.insert_one(normalized)
        inserted_id = str(result.inserted_id)
        logger.info("Temporary memory inserted: id=%s", inserted_id)
        return inserted_id

    def get_temporary_memories(self, limit: int = 50, user_id: Optional[str] = None) -> list[dict]:
        """Retrieve active temporary memories, excluding expired entries."""
        self._require_connection()
        col = self._temporary_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["temporary_memories"]
        if col is None:
            col = self._collection
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            query: dict = {
                "$or": [
                    {"expires_at": {"$gt": now_iso}},
                    {"expires_at": None},
                ]
            }
            if user_id:
                query["user_id"] = user_id
            cursor = col.find(query).sort("created_at", DESCENDING).limit(limit)
            docs = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                docs.append(doc)
            return docs
        except Exception as exc:
            logger.error("Error retrieving temporary memories: %s", exc)
            return []

    def record_processing_log(self, log_entry: dict) -> str:
        """Record a memory processing and routing audit log."""
        self._require_connection()
        col = self._logs_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["processing_logs"]
        if col is None:
            return ""
        try:
            entry = dict(log_entry)
            entry.setdefault("created_at", datetime.now(timezone.utc).isoformat())
            result = col.insert_one(entry)
            return str(result.inserted_id)
        except Exception as exc:
            logger.debug("Failed to record processing log: %s", exc)
            return ""

    def get_processing_logs(self, limit: int = 100) -> list[dict]:
        """Retrieve recent processing and classification audit logs."""
        self._require_connection()
        col = self._logs_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["processing_logs"]
        if col is None:
            return []
        try:
            cursor = col.find().sort("created_at", DESCENDING).limit(limit)
            docs = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                docs.append(doc)
            return docs
        except Exception as exc:
            logger.error("Error retrieving processing logs: %s", exc)
            return []

    def create_conversation(self, title: str = "New Conversation", user_id: str = "default_user") -> str:
        """Create a new conversational session."""
        self._require_connection()
        col = self._conversations_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["conversations"]
        if col is None:
            return "conv_" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        now = datetime.now(timezone.utc).isoformat()
        doc = {
            "title": title.strip() or "New Conversation",
            "user_id": user_id,
            "created_at": now,
            "updated_at": now,
        }
        result = col.insert_one(doc)
        return str(result.inserted_id)

    def get_conversations(self, user_id: str = "default_user", limit: int = 50) -> list[dict]:
        """Retrieve conversation sessions for a user."""
        self._require_connection()
        col = self._conversations_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["conversations"]
        if col is None:
            return []
        try:
            query = {"user_id": user_id} if user_id else {}
            cursor = col.find(query).sort("updated_at", DESCENDING).limit(limit)
            docs = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                docs.append(doc)
            return docs
        except Exception as exc:
            logger.error("Error getting conversations: %s", exc)
            return []

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        memories_used: Optional[list] = None,
        user_id: str = "default_user",
    ) -> str:
        """Append a chat message to conversation history."""
        self._require_connection()
        col = self._messages_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["messages"]
        if col is None:
            return ""
        now = datetime.now(timezone.utc).isoformat()
        doc = {
            "conversation_id": str(conversation_id),
            "role": role,
            "content": content,
            "memories_used": memories_used or [],
            "user_id": user_id,
            "created_at": now,
        }
        result = col.insert_one(doc)
        if self._conversations_collection is not None:
            try:
                self._conversations_collection.update_one(
                    {"_id": ObjectId(conversation_id)},
                    {"$set": {"updated_at": now}}
                )
            except Exception:
                pass
        return str(result.inserted_id)

    def get_messages(self, conversation_id: str, limit: int = 100) -> list[dict]:
        """Retrieve ordered chat messages for a conversation."""
        self._require_connection()
        col = self._messages_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["messages"]
        if col is None:
            return []
        try:
            cursor = col.find({"conversation_id": str(conversation_id)}).sort("created_at", 1).limit(limit)
            docs = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                docs.append(doc)
            return docs
        except Exception as exc:
            logger.error("Error getting messages: %s", exc)
            return []

    def insert_analyzed_memory(self, document: dict) -> str:
        """
        Insert a validated long-term memory analysis document.

        The caller should already have validated Ollama output and made the
        Python threshold decision. This method validates again at the storage
        boundary to avoid inserting malformed data.
        """
        self._require_connection()
        normalized = self._normalize_analysis_document(document)

        try:
            # 1. Exact Duplicate Detection
            duplicate = self._collection.find_one(
                {"normalized_text": normalized["normalized_text"]}
            )
            if duplicate:
                now = datetime.now(timezone.utc).isoformat()
                self._collection.update_one(
                    {"_id": duplicate["_id"]},
                    {
                        "$set": {"updated_at": now, "last_accessed": now},
                        "$inc": {"access_count": 1},
                    },
                )
                return str(duplicate["_id"])

            # 2. Contradiction / Supersede Detection
            old_id = None
            conflicting = self.detect_contradiction(
                normalized["memory_text"],
                category=normalized.get("category", ""),
                user_id=normalized.get("user_id", "default_user"),
            )
            if conflicting and "_id" in conflicting:
                old_id = str(conflicting["_id"])
                normalized["contradicts_memory_id"] = old_id
                if old_id not in normalized.get("related_memory_ids", []):
                    normalized["related_memory_ids"].append(old_id)

            # 3. Insert new memory
            result = self._collection.insert_one(normalized)
            inserted_id = str(result.inserted_id)

            # 4. If contradictory, mark old memory as superseded and link relationship
            if conflicting and "_id" in conflicting:
                self.supersede_memory(old_id, inserted_id)
                self.add_relationship(inserted_id, old_id, "supersedes")

            # 5. Record any additional relationships
            for related_id in normalized.get("related_memory_ids", []):
                if related_id != old_id:
                    self.add_relationship(inserted_id, str(related_id), "related")

            logger.info(
                "Memory inserted: id=%s type=%s",
                inserted_id,
                normalized["memory_type"],
            )
            return inserted_id
        except Exception as exc:
            logger.error("Failed to insert memory: %s", exc)
            raise

    def get_graph(self, limit: int = 250) -> dict:
        """Build a graph solely from persisted memories and relationships."""
        self._require_connection()
        memories = self.get_all_memories(limit=limit)
        nodes = []
        edges = []
        node_ids = set()
        for memory in memories:
            memory_id = memory["_id"]
            node_ids.add(memory_id)
            nodes.append({
                "id": memory_id,
                "label": memory.get("memory_text", "")[:80],
                "type": (memory.get("memory_type") or "memory").lower(),
                "status": memory.get("retention_status", "long_term"),
            })
            for related_id in memory.get("related_memory_ids", []):
                edges.append({"source": memory_id, "target": str(related_id), "relationship": "related"})

        if self._temporary_collection is not None:
            try:
                for temp_mem in self.get_temporary_memories(limit=max(1, limit // 4)):
                    tid = temp_mem["_id"]
                    if tid not in node_ids:
                        node_ids.add(tid)
                        nodes.append({
                            "id": tid,
                            "label": temp_mem.get("memory_text", "")[:80],
                            "type": "temporary",
                            "status": "temporary",
                        })
            except Exception:
                pass

        # Load persisted relationships
        rel_col = self._relationships_collection
        if rel_col is None and self._client is not None:
            rel_col = self._client[self._db_name]["relationships"]
        if rel_col is not None:
            try:
                for relation in rel_col.find().limit(limit):
                    source, target = relation.get("source"), relation.get("target")
                    if source and target:
                        edges.append({"source": str(source), "target": str(target),
                                      "relationship": relation.get("relationship", "related")})
            except Exception:
                pass

        # Deduplicate edges
        unique_edges = []
        seen_edges = set()
        for edge in edges:
            edge_key = (edge["source"], edge["target"], edge["relationship"])
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                unique_edges.append(edge)

        return {"nodes": nodes, "edges": unique_edges}

    def insert_memory(
        self,
        memory: str,
        memory_type: str,
        context_score: float,
        importance_score: float,
        persistence_score: float,
        confidence_score: float,
        reason: str,
    ) -> str:
        """
        Insert a new memory document using the legacy helper signature.

        Parameters
        ----------
        memory            : str   — the original user statement
        memory_type       : str   — SEMANTIC | EPISODIC | PROCEDURAL
        context_score     : float
        importance_score  : float
        persistence_score : float
        confidence_score  : float — LLM classification confidence
        reason            : str   — LLM explanation

        Returns
        -------
        str — the inserted document's _id as a string

        Raises
        ------
        ValueError   — invalid memory_type
        RuntimeError — not connected
        """
        usefulness_score = self._validate_score(confidence_score, "confidence_score")
        final_score = round(
            self._validate_score(importance_score, "importance_score") * 0.35
            + self._validate_score(persistence_score, "persistence_score") * 0.35
            + usefulness_score * 0.30,
            4,
        )

        document = {
            "memory_text": memory,
            "memory": memory,
            "memory_type": memory_type,
            "long_term_beneficial": True,
            "context_score": round(float(context_score), 4),
            "importance_score": importance_score,
            "persistence_score": persistence_score,
            "usefulness_score": usefulness_score,
            "confidence_score": usefulness_score,
            "final_score": final_score,
            "decision": "LONG_TERM",
            "reason": reason,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return self.insert_analyzed_memory(document)

    # ── Retrieve ───────────────────────────────────────────────────────────

    def get_memory_by_id(self, memory_id: str) -> Optional[dict]:
        """Retrieve a single memory document by its string _id."""
        self._require_connection()
        try:
            doc = self._collection.find_one({"_id": ObjectId(memory_id)})
            if doc:
                doc["_id"] = str(doc["_id"])
            return doc
        except Exception as exc:
            logger.error("Error retrieving memory %s: %s", memory_id, exc)
            return None

    def get_memories_by_type(
        self,
        memory_type: str,
        limit: int = 50,
    ) -> list[dict]:
        """
        Retrieve memories filtered by memory_type, most recent first.

        Parameters
        ----------
        memory_type : str — SEMANTIC | EPISODIC | PROCEDURAL
        limit       : int — maximum number of results (default 50)
        """
        self._require_connection()
        memory_type_upper = (memory_type or "").strip().upper()
        if memory_type_upper not in VALID_MEMORY_TYPES:
            raise ValueError(f"Invalid memory_type: {memory_type!r}")

        try:
            cursor = (
                self._collection
                .find({"memory_type": memory_type_upper})
                .sort("created_at", DESCENDING)
                .limit(limit)
            )
            docs = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                docs.append(doc)
            return docs
        except Exception as exc:
            logger.error("Error querying by type %s: %s", memory_type_upper, exc)
            return []

    def get_all_memories(self, limit: int = 100) -> list[dict]:
        """Retrieve all memories, most recent first."""
        self._require_connection()
        try:
            cursor = (
                self._collection
                .find()
                .sort("created_at", DESCENDING)
                .limit(limit)
            )
            docs = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                docs.append(doc)
            return docs
        except Exception as exc:
            logger.error("Error retrieving all memories: %s", exc)
            return []

    def get_relevant_memories(
        self,
        query: str,
        limit: int = 5,
        user_id: Optional[str] = None,
        include_temporary: bool = True,
        fallback_to_recent: bool = False,
    ) -> list[dict]:
        """
        Retrieve the most relevant previous memories for a given query
        string, using MongoDB's full-text search index and keyword fallback.

        Excludes superseded memories and expired temporary memories.
        Only a limited number of memories are returned to avoid sending
        excessive context to the LLM.

        Parameters
        ----------
        query : str — the current user statement
        limit : int — maximum memories to return (default 5)
        user_id : str, optional — filter to user
        include_temporary : bool — whether to include active temporary context
        fallback_to_recent : bool — whether to return recent memories if no match

        Returns
        -------
        list[dict] — matching memory documents (empty list on failure)
        """
        self._require_connection()

        if not query or not query.strip():
            return []

        base_filter: dict = {
            "retention_status": {"$ne": "superseded"},
        }
        if user_id:
            base_filter["user_id"] = user_id

        results: list[dict] = []
        seen_ids = set()

        # 1. MongoDB Full-Text Search
        try:
            cursor = (
                self._collection
                .find(
                    {"$text": {"$search": query}, **base_filter},
                    {"score": {"$meta": "textScore"}},
                )
                .sort([("score", {"$meta": "textScore"})])
                .limit(limit)
            )
            for doc in cursor:
                if isinstance(doc, dict):
                    doc_id = str(doc.get("_id", ""))
                    doc["_id"] = doc_id
                    if doc_id and doc_id not in seen_ids:
                        results.append(doc)
                        seen_ids.add(doc_id)

            if results:
                logger.debug("Found %d relevant memories via text search.", len(results))
        except Exception as exc:
            logger.warning("Text search failed, falling back: %s", exc)

        # 2. Keyword fallback if text search returned fewer results than limit
        if len(results) < limit:
            stopwords = {"what", "where", "when", "how", "who", "which", "is", "are", "was", "were", "the", "a", "an", "i", "my", "you", "your", "do", "does", "did", "tell", "me", "about"}
            keywords = [w for w in re.findall(r"\b[a-zA-Z0-9_-]+\b", query.lower()) if w not in stopwords and len(w) > 2]
            if keywords:
                try:
                    regex_queries = [{"memory_text": {"$regex": re.escape(kw), "$options": "i"}} for kw in keywords[:3]]
                    kw_cursor = (
                        self._collection
                        .find({"$or": regex_queries, **base_filter})
                        .sort("created_at", DESCENDING)
                        .limit(limit - len(results))
                    )
                    for doc in kw_cursor:
                        if isinstance(doc, dict):
                            doc_id = str(doc.get("_id", ""))
                            doc["_id"] = doc_id
                            if doc_id and doc_id not in seen_ids:
                                results.append(doc)
                                seen_ids.add(doc_id)
                except Exception as exc:
                    logger.debug("Keyword fallback failed: %s", exc)

        # 3. Fallback: only return recent memories if query is an open-ended recall question
        # or if caller explicitly requested fallback_to_recent
        is_general_recall = bool(re.search(
            r"\b(what do you (know|remember)|who am i|tell me about me|show (my|all) memories|my memories|what are my memories)\b",
            query.lower(),
        ))
        if not results and (fallback_to_recent or is_general_recall):
            try:
                cursor = (
                    self._collection
                    .find(base_filter)
                    .sort("created_at", DESCENDING)
                    .limit(limit)
                )
                for doc in cursor:
                    if isinstance(doc, dict):
                        doc_id = str(doc.get("_id", ""))
                        doc["_id"] = doc_id
                        if doc_id and doc_id not in seen_ids:
                            results.append(doc)
                            seen_ids.add(doc_id)
            except Exception as exc:
                logger.error("Fallback retrieval failed: %s", exc)

        return results

    # ── Update ─────────────────────────────────────────────────────────────

    def update_memory(self, memory_id: str, updates: dict) -> Optional[dict]:
        """
        Update an existing memory document by its string _id.

        Parameters
        ----------
        memory_id : str — MongoDB ObjectId string
        updates   : dict — dictionary of fields to update

        Returns
        -------
        Optional[dict] — updated document if found and updated, None otherwise
        """
        self._require_connection()
        if not memory_id or not isinstance(updates, dict) or not updates:
            return None

        try:
            oid = ObjectId(memory_id)
        except Exception as exc:
            logger.error("Invalid ObjectId %s: %s", memory_id, exc)
            return None

        # Build clean update dictionary
        set_fields: dict = {}
        for key, value in updates.items():
            if key in {"_id", "id"}:
                continue
            if key in {"importance_score", "persistence_score", "usefulness_score", "confidence_score"}:
                try:
                    set_fields[key] = self._validate_score(value, key)
                except ValueError as err:
                    logger.warning("Invalid score in update_memory: %s", err)
                    continue
            elif key == "memory_text":
                if isinstance(value, str) and value.strip():
                    text = value.strip()
                    set_fields["memory_text"] = text
                    set_fields["memory"] = text
                    set_fields["normalized_text"] = " ".join(text.casefold().split())
            elif key == "memory_type":
                if isinstance(value, str) and value.strip().upper() in VALID_MEMORY_TYPES:
                    set_fields["memory_type"] = value.strip().upper()
            else:
                set_fields[key] = value

        if not set_fields:
            return self.get_memory_by_id(memory_id)

        now = datetime.now(timezone.utc).isoformat()
        set_fields["updated_at"] = now

        target_col = self._collection
        doc = target_col.find_one({"_id": oid})
        if not doc and self._temporary_collection is not None:
            target_col = self._temporary_collection
            doc = target_col.find_one({"_id": oid})
        if not doc:
            return None

        imp = set_fields.get("importance_score", doc.get("importance_score"))
        per = set_fields.get("persistence_score", doc.get("persistence_score"))
        use = set_fields.get("usefulness_score", doc.get("usefulness_score", doc.get("confidence_score")))
        if imp is not None and per is not None and use is not None:
            try:
                set_fields["final_score"] = round(float(imp) * 0.35 + float(per) * 0.35 + float(use) * 0.30, 4)
            except Exception:
                pass

        try:
            updated_doc = target_col.find_one_and_update(
                {"_id": oid},
                {"$set": set_fields},
                return_document=ReturnDocument.AFTER,
            )
            if updated_doc:
                updated_doc["_id"] = str(updated_doc["_id"])
            return updated_doc
        except Exception as exc:
            logger.error("Failed to update memory %s: %s", memory_id, exc)
            return None

    # ── Delete ─────────────────────────────────────────────────────────────

    def delete_memory(self, memory_id: str) -> bool:
        """
        Delete a memory document by its string _id.

        Returns True if the document was deleted, False otherwise.
        """
        self._require_connection()
        try:
            oid = ObjectId(memory_id)
            result = self._collection.delete_one({"_id": oid})
            deleted = result.deleted_count > 0
            if not deleted and self._temporary_collection is not None:
                temp_result = self._temporary_collection.delete_one({"_id": oid})
                deleted = temp_result.deleted_count > 0
            if deleted:
                logger.info("Memory deleted: id=%s", memory_id)
            else:
                logger.warning("Memory not found for deletion: id=%s", memory_id)
            return deleted
        except Exception as exc:
            logger.error("Error deleting memory %s: %s", memory_id, exc)
            return False

    def delete_all_memories(self) -> int:
        """Delete all memories. Returns the count of deleted documents."""
        self._require_connection()
        try:
            result = self._collection.delete_many({})
            logger.info("Deleted %d memories.", result.deleted_count)
            return result.deleted_count
        except Exception as exc:
            logger.error("Error deleting all memories: %s", exc)
            return 0

    # ── Count & Statistics ──────────────────────────────────────────────────

    def count_memories(self, memory_type: Optional[str] = None) -> int:
        """Count stored memories, optionally filtered by type."""
        self._require_connection()
        query = {}
        if memory_type:
            memory_type_upper = memory_type.upper()
            if memory_type_upper == "TEMPORARY" and self._temporary_collection is not None:
                try:
                    return self._temporary_collection.count_documents({})
                except Exception:
                    pass
            query["memory_type"] = memory_type_upper
        try:
            return self._collection.count_documents(query)
        except Exception as exc:
            logger.error("Error counting memories: %s", exc)
            return 0

    def get_memory_statistics(self, user_id: Optional[str] = None) -> dict:
        """Return comprehensive memory statistics and category counts."""
        self._require_connection()
        base_query: dict = {"user_id": user_id} if user_id else {}
        try:
            total = self._collection.count_documents({**base_query, "retention_status": {"$ne": "superseded"}})
            semantic = self._collection.count_documents({**base_query, "memory_type": "SEMANTIC", "retention_status": {"$ne": "superseded"}})
            episodic = self._collection.count_documents({**base_query, "memory_type": "EPISODIC", "retention_status": {"$ne": "superseded"}})
            procedural = self._collection.count_documents({**base_query, "memory_type": "PROCEDURAL", "retention_status": {"$ne": "superseded"}})
            superseded = self._collection.count_documents({**base_query, "retention_status": "superseded"})

            temp_count = 0
            col = self._temporary_collection
            if col is None and self._client is not None:
                col = self._client[self._db_name]["temporary_memories"]
            if col is not None:
                try:
                    now_iso = datetime.now(timezone.utc).isoformat()
                    temp_count = col.count_documents({**base_query, "$or": [{"expires_at": {"$gt": now_iso}}, {"expires_at": None}]})
                except Exception:
                    pass

            avg_imp = avg_pers = avg_use = avg_final = 0.0
            try:
                docs = list(self._collection.find({**base_query, "retention_status": {"$ne": "superseded"}}).limit(500))
                imps = [float(d["importance_score"]) for d in docs if isinstance(d, dict) and d.get("importance_score") is not None]
                pers = [float(d["persistence_score"]) for d in docs if isinstance(d, dict) and d.get("persistence_score") is not None]
                uses = [float(d.get("usefulness_score", d.get("confidence_score"))) for d in docs if isinstance(d, dict) and (d.get("usefulness_score") is not None or d.get("confidence_score") is not None)]
                fins = [float(d["final_score"]) for d in docs if isinstance(d, dict) and d.get("final_score") is not None]
                if imps:
                    avg_imp = round(sum(imps) / len(imps), 2)
                if pers:
                    avg_pers = round(sum(pers) / len(pers), 2)
                if uses:
                    avg_use = round(sum(uses) / len(uses), 2)
                if fins:
                    avg_final = round(sum(fins) / len(fins), 2)
            except Exception:
                pass

            return {
                "total_memories": total,
                "semantic": semantic,
                "episodic": episodic,
                "procedural": procedural,
                "temporary": temp_count,
                "long_term": total,
                "superseded": superseded,
                "avg_importance": avg_imp,
                "avg_persistence": avg_pers,
                "avg_usefulness": avg_use,
                "avg_final_score": avg_final,
            }
        except Exception as exc:
            logger.error("Error computing memory statistics: %s", exc)
            return {
                "total_memories": 0, "semantic": 0, "episodic": 0,
                "procedural": 0, "temporary": 0, "long_term": 0, "superseded": 0
            }

    # ── Collections & Documents ─────────────────────────────────────────────

    def get_collection_documents(self, collection_name: str, limit: int = 100) -> list[dict]:
        """
        Retrieve documents from an arbitrary database collection (e.g., 'projects', 'documents').

        Parameters
        ----------
        collection_name : str — name of the collection to query
        limit           : int — maximum number of records to return (default 100)

        Returns
        -------
        list[dict] — list of documents with stringified _id
        """
        self._require_connection()
        if not collection_name or not isinstance(collection_name, str):
            return []

        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "", collection_name.strip())
        if not safe_name:
            return []

        try:
            col = self._client[self._db_name][safe_name]
            cursor = col.find().sort("created_at", DESCENDING).limit(limit)
            docs = []
            for doc in cursor:
                if isinstance(doc, dict):
                    doc["_id"] = str(doc.get("_id", ""))
                    docs.append(doc)
            return docs
        except Exception as exc:
            try:
                col = self._client[self._db_name][safe_name]
                cursor = col.find().limit(limit)
                docs = []
                for doc in cursor:
                    if isinstance(doc, dict):
                        doc["_id"] = str(doc.get("_id", ""))
                        docs.append(doc)
                return docs
            except Exception as inner_exc:
                logger.error("Error retrieving documents from %s: %s", safe_name, inner_exc)
                return []

    def insert_collection_document(self, collection_name: str, document: dict) -> str:
        """
        Insert a document into an arbitrary database collection (e.g., 'projects', 'documents').
        """
        self._require_connection()
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "", collection_name.strip())
        if not safe_name or not isinstance(document, dict):
            raise ValueError("Invalid collection name or document.")
        col = self._client[self._db_name][safe_name]
        doc = dict(document)
        now = datetime.now(timezone.utc).isoformat()
        doc.setdefault("created_at", now)
        doc.setdefault("updated_at", now)
        result = col.insert_one(doc)
        return str(result.inserted_id)


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

def check_mongodb_connection(
    uri: Optional[str] = None,
    db_name: Optional[str] = None,
) -> dict:
    """
    Check whether MongoDB is reachable.

    Returns
    -------
    dict with keys:
        connected : bool
        uri       : str
        db_name   : str
        error     : str
    """
    _uri = uri or MONGODB_URI
    _db = db_name or MONGODB_DB
    is_local = "localhost" in _uri.lower() or "127.0.0.1" in _uri.lower()
    timeout_ms = 400 if (MongoClient is _REAL_MONGO_CLIENT and is_local) else 2000
    try:
        client = MongoClient(_uri, serverSelectionTimeoutMS=timeout_ms)
        client.admin.command("ping")
        client.close()
        return {"connected": True, "uri": _uri, "db_name": _db, "error": ""}
    except Exception as exc:
        return {"connected": False, "uri": _uri, "db_name": _db, "error": str(exc)}
