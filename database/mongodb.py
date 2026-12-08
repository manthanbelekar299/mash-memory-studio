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

import hashlib
import hmac
import logging
import os
import re
import secrets
import time
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from bson import ObjectId
from pymongo import MongoClient, TEXT, DESCENDING, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import (
    ConnectionFailure,
    OperationFailure,
    ServerSelectionTimeoutError,
)

from database.local_store import LocalMongoClient, get_default_local_db_path

_REAL_MONGO_CLIENT = MongoClient
_MONGO_DOWN_CACHE: dict[str, float] = {}
_MONGO_RETRY_COOLDOWN_SECONDS = 15.0
_SHARED_MONGO_CLIENTS: dict[str, MongoClient] = {}
_SHARED_MONGO_VERIFIED: dict[str, float] = {}
_SHARED_INDEXED_DBS: set[tuple[str, str]] = set()
_SHARED_LOCAL_CLIENTS: dict[str, LocalMongoClient] = {}
_PING_CACHE_SECONDS = 30.0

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
        self._client_is_shared = False
        self._client: Optional[MongoClient] = None
        self._collection: Optional[Collection] = None
        self._temporary_collection: Optional[Collection] = None
        self._conversations_collection: Optional[Collection] = None
        self._messages_collection: Optional[Collection] = None
        self._relationships_collection: Optional[Collection] = None
        self._logs_collection: Optional[Collection] = None
        self._users_collection: Optional[Collection] = None
        self._sessions_collection: Optional[Collection] = None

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
        self._users_collection = db["users"]
        self._sessions_collection = db["sessions"]

    def _connect_local_fallback(self) -> None:
        db_path = get_default_local_db_path()
        client = _SHARED_LOCAL_CLIENTS.get(db_path)
        if client is None:
            client = LocalMongoClient(db_path=db_path)
            _SHARED_LOCAL_CLIENTS[db_path] = client
        self._client = client
        self._client_is_shared = True
        self._using_local_fallback = True
        self._bind_collections(self._client[self._db_name])
        db_key = (f"local://{db_path}", self._db_name)
        if db_key not in _SHARED_INDEXED_DBS:
            self._ensure_indexes()
            _SHARED_INDEXED_DBS.add(db_key)
        logger.debug(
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
        timeout_ms = 400 if (unpatched_client and is_local) else 5000

        try:
            if unpatched_client:
                pooled = _SHARED_MONGO_CLIENTS.get(self._uri)
                if pooled is None:
                    pooled = MongoClient(
                        self._uri,
                        serverSelectionTimeoutMS=timeout_ms,
                    )
                    _SHARED_MONGO_CLIENTS[self._uri] = pooled
                self._client = pooled
                self._client_is_shared = True
                now_mono = time.monotonic()
                if (now_mono - _SHARED_MONGO_VERIFIED.get(self._uri, 0.0)) >= _PING_CACHE_SECONDS:
                    self._client.admin.command("ping")
                    _SHARED_MONGO_VERIFIED[self._uri] = now_mono
            else:
                self._client = MongoClient(
                    self._uri,
                    serverSelectionTimeoutMS=timeout_ms,
                )
                self._client_is_shared = False
                self._client.admin.command("ping")

            _MONGO_DOWN_CACHE.pop(self._uri, None)
            self._using_local_fallback = False
            self._bind_collections(self._client[self._db_name])

            db_key = (self._uri, self._db_name)
            if not unpatched_client or db_key not in _SHARED_INDEXED_DBS:
                self._ensure_indexes()
                if unpatched_client:
                    _SHARED_INDEXED_DBS.add(db_key)
            logger.debug("Connected to MongoDB: %s / %s", self._uri, self._db_name)
        except (ConnectionFailure, ServerSelectionTimeoutError) as exc:
            if unpatched_client:
                _SHARED_MONGO_CLIENTS.pop(self._uri, None)
                _SHARED_MONGO_VERIFIED.pop(self._uri, None)
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
            self._client_is_shared = False
            if unpatched_client:
                _MONGO_DOWN_CACHE[self._uri] = time.monotonic()
            if self._fallback_allowed():
                self._connect_local_fallback()
                return
            logger.error("MongoDB connection failed: %s", exc)
            raise

    def close(self) -> None:
        """Close the MongoDB connection (or release handle if using shared connection pool)."""
        if self._client:
            if not self._client_is_shared:
                self._client.close()
            self._client = None
            self._client_is_shared = False
            self._using_local_fallback = False
            self._collection = None
            self._temporary_collection = None
            self._conversations_collection = None
            self._messages_collection = None
            self._relationships_collection = None
            self._logs_collection = None
            self._users_collection = None
            self._sessions_collection = None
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
            if self._users_collection is not None:
                self._users_collection.create_index("username_lower")
                self._users_collection.create_index("user_id")
            if self._sessions_collection is not None:
                self._sessions_collection.create_index("token")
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
        """Retrieve non-empty conversation sessions for a user."""
        self._require_connection()
        col = self._conversations_collection
        if col is None and self._client is not None:
            col = self._client[self._db_name]["conversations"]
        if col is None:
            return []
        msg_col = self._messages_collection
        if msg_col is None and self._client is not None:
            msg_col = self._client[self._db_name]["messages"]
        try:
            query = {"user_id": user_id} if user_id else {}
            cursor = col.find(query).sort("updated_at", DESCENDING).limit(limit * 2)
            docs = []
            for doc in cursor:
                cid = str(doc["_id"])
                if msg_col is not None:
                    try:
                        if msg_col.find_one({"conversation_id": cid}) is None:
                            continue
                    except Exception:
                        pass
                doc["_id"] = cid
                docs.append(doc)
                if len(docs) >= limit:
                    break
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
                from ai.ollama_client import generate_conversation_title

                update_fields: dict = {"updated_at": now}
                filt = (
                    {"_id": ObjectId(conversation_id)}
                    if ObjectId.is_valid(conversation_id)
                    else {"_id": conversation_id}
                )
                if role == "user":
                    existing = self._conversations_collection.find_one(filt)
                    cur_title = str((existing or {}).get("title") or "").strip().lower()
                    greetings = {
                        "", "new conversation", "untitled chat",
                        "hi", "hii", "hello", "hey", "heyy", "yo",
                        "ok", "okay", "thanks", "thank you",
                    }
                    cleaned = (content or "").strip()
                    if cur_title in greetings and cleaned.lower() not in greetings and len(cleaned) > 2:
                        smart_title = generate_conversation_title(cleaned)
                        if smart_title and smart_title.lower() != "new conversation":
                            update_fields["title"] = smart_title
                self._conversations_collection.update_one(filt, {"$set": update_fields})
            except Exception:
                pass
        return str(result.inserted_id)

    def update_conversation_title(self, conversation_id: str, title: str) -> Optional[dict]:
        """Rename a conversation and return the updated document."""
        self._require_connection()
        conv_col = self._conversations_collection
        if conv_col is None and self._client is not None:
            conv_col = self._client[self._db_name]["conversations"]
        if conv_col is None or not conversation_id:
            return None

        cleaned = (title or "").strip()[:120]
        if not cleaned:
            return None

        try:
            now = datetime.now(timezone.utc).isoformat()
            filt = (
                {"_id": ObjectId(conversation_id)}
                if ObjectId.is_valid(conversation_id)
                else {"_id": conversation_id}
            )
            conv_col.update_one(filt, {"$set": {"title": cleaned, "updated_at": now}})
            doc = conv_col.find_one(filt)
            if isinstance(doc, dict):
                doc["_id"] = str(doc["_id"])
                return doc
        except Exception as exc:
            logger.error("Error renaming conversation %s: %s", conversation_id, exc)
        return None

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and all its messages."""
        self._require_connection()
        conv_col = self._conversations_collection
        if conv_col is None and self._client is not None:
            conv_col = self._client[self._db_name]["conversations"]
        msg_col = self._messages_collection
        if msg_col is None and self._client is not None:
            msg_col = self._client[self._db_name]["messages"]

        deleted = False
        if conv_col is not None:
            try:
                filt = {"_id": ObjectId(conversation_id)} if ObjectId.is_valid(conversation_id) else {"_id": conversation_id}
                res = conv_col.delete_one(filt)
                deleted = res.deleted_count > 0
            except Exception as exc:
                logger.error("Error deleting conversation: %s", exc)
        if msg_col is not None:
            try:
                msg_col.delete_many({"conversation_id": str(conversation_id)})
            except Exception:
                pass
        return deleted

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
            # 1. Exact Duplicate Detection (scoped per user_id)
            duplicate = self._collection.find_one(
                {
                    "normalized_text": normalized["normalized_text"],
                    "user_id": normalized.get("user_id", "default_user"),
                }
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

    @staticmethod
    def _format_time_span(seconds: float) -> str:
        """Format a duration in seconds into concise human text (e.g. '24 hrs', '2 days')."""
        secs = max(0, int(round(abs(seconds))))
        if secs < 60:
            return "just now"
        mins = secs // 60
        if mins < 60:
            return f"{mins} min" if mins == 1 else f"{mins} mins"
        hours = secs / 3600.0
        if hours < 48:
            hrs_int = max(1, int(round(hours)))
            return "1 hr" if hrs_int == 1 else f"{hrs_int} hrs"
        days = int(secs // 86400)
        rem_hrs = int(round((secs % 86400) / 3600.0))
        if days <= 7 and rem_hrs > 0:
            return f"{days}d {rem_hrs}h"
        return "1 day" if days == 1 else f"{days} days"

    @classmethod
    def _compute_temporal_span(
        cls,
        created_at_raw: Optional[object],
        event_date_str: Optional[str] = None,
        event_time_str: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> dict:
        """Compute 'Set X ago' and forward countdown (e.g. '24 hrs left') for a memory."""
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)

        created_dt: Optional[datetime] = None
        if isinstance(created_at_raw, datetime):
            created_dt = created_at_raw if created_at_raw.tzinfo is not None else created_at_raw.replace(tzinfo=current.tzinfo)
        elif isinstance(created_at_raw, str) and created_at_raw.strip():
            try:
                parsed = datetime.fromisoformat(created_at_raw.strip().replace("Z", "+00:00"))
                created_dt = parsed.astimezone(current.tzinfo) if parsed.tzinfo is not None else parsed.replace(tzinfo=current.tzinfo)
            except Exception:
                created_dt = None

        set_ago_label = "Set recently"
        if created_dt is not None:
            elapsed = (current - created_dt).total_seconds()
            if elapsed < 60:
                set_ago_label = "Set just now"
            else:
                set_ago_label = f"Set {cls._format_time_span(elapsed)} ago"

        time_left_label = ""
        if isinstance(event_date_str, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", event_date_str.strip()):
            try:
                ev_d = date.fromisoformat(event_date_str.strip())
                target_hour, target_min = current.hour, current.minute
                if isinstance(event_time_str, str) and event_time_str.strip():
                    et = event_time_str.strip().lower()
                    m_hm = re.match(r"^(\d{1,2}):(\d{2})$", et)
                    if m_hm:
                        target_hour = max(0, min(23, int(m_hm.group(1))))
                        target_min = max(0, min(59, int(m_hm.group(2))))
                    elif "morning" in et:
                        target_hour, target_min = 9, 0
                    elif "afternoon" in et:
                        target_hour, target_min = 14, 0
                    elif "evening" in et:
                        target_hour, target_min = 18, 0
                    elif "night" in et:
                        target_hour, target_min = 20, 0
                elif created_dt is not None:
                    local_created = created_dt.astimezone(current.tzinfo)
                    target_hour, target_min = local_created.hour, local_created.minute

                target_dt = datetime(ev_d.year, ev_d.month, ev_d.day, target_hour, target_min, tzinfo=current.tzinfo)
                diff = (target_dt - current).total_seconds()
                if diff >= 60:
                    time_left_label = f"{cls._format_time_span(diff)} left"
                elif diff >= 0:
                    time_left_label = "Due now"
                else:
                    time_left_label = f"Passed {cls._format_time_span(abs(diff))} ago"
            except Exception:
                pass

        return {
            "set_ago_label": set_ago_label,
            "time_left_label": time_left_label,
        }

    def get_graph(self, limit: int = 250, user_id: Optional[str] = None) -> dict:
        """Build a graph solely from persisted memories and relationships."""
        from ai.ollama_client import extract_temporal_metadata

        self._require_connection()
        memories = self.get_all_memories(limit=limit, user_id=user_id)
        now_local = datetime.now().astimezone()
        nodes = []
        edges = []
        node_ids = set()
        for memory in memories:
            memory_id = memory["_id"]
            node_ids.add(memory_id)
            mem_text = memory.get("memory_text", "")[:120]
            ev_date = memory.get("event_date")
            ev_time = memory.get("event_time")
            if not ev_date and re.search(r"\b(?:tomorrow|tommorw|tomorow|today|tonight|exam|test|deadline|meeting|interview)\b", mem_text, re.I):
                inferred = extract_temporal_metadata(mem_text, now=now_local)
                ev_date = inferred.get("event_date")
                ev_time = ev_time or inferred.get("event_time")
            span = self._compute_temporal_span(memory.get("created_at"), ev_date, ev_time, now=now_local)
            nodes.append({
                "id": memory_id,
                "label": mem_text,
                "type": (memory.get("memory_type") or "memory").lower(),
                "category": (memory.get("category") or "").strip().lower(),
                "status": memory.get("retention_status", "long_term"),
                "importance": memory.get("importance_score", 0.8),
                "short_description": memory.get("short_description", ""),
                "created_at": memory.get("created_at", ""),
                "event_date": ev_date,
                "event_time": ev_time,
                "set_ago_label": span["set_ago_label"],
                "time_left_label": span["time_left_label"],
            })
            for related_id in memory.get("related_memory_ids", []):
                edges.append({"source": memory_id, "target": str(related_id), "relationship": "related"})

        if self._temporary_collection is not None:
            try:
                for temp_mem in self.get_temporary_memories(limit=max(1, limit // 4), user_id=user_id):
                    tid = temp_mem["_id"]
                    if tid not in node_ids:
                        node_ids.add(tid)
                        span = self._compute_temporal_span(temp_mem.get("created_at"), temp_mem.get("event_date"), temp_mem.get("event_time"), now=now_local)
                        nodes.append({
                            "id": tid,
                            "label": temp_mem.get("memory_text", "")[:120],
                            "type": "temporary",
                            "category": (temp_mem.get("category") or "").strip().lower(),
                            "status": "temporary",
                            "importance": temp_mem.get("importance_score", 0.5),
                            "short_description": temp_mem.get("short_description", ""),
                            "created_at": temp_mem.get("created_at", ""),
                            "event_date": temp_mem.get("event_date"),
                            "event_time": temp_mem.get("event_time"),
                            "set_ago_label": span["set_ago_label"],
                            "time_left_label": span["time_left_label"],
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
                        if user_id and (str(source) not in node_ids or str(target) not in node_ids):
                            continue
                        edges.append({"source": str(source), "target": str(target),
                                      "relationship": relation.get("relationship", "related")})
            except Exception:
                pass

        # Synthesize semantic similarity links between memories in the same topic domain or sharing key concepts
        domain_patterns = [
            ("Anime & Media", re.compile(r"\b(?:anime|character|manga|naruto|sasuke|goku|luffy|gojo|sukuna|zoro|itachi|tanjiro|demon slayer|one piece|dragon ball|attack on titan|death note|jujutsu|movie|film|series|show|song|music|singer|band|actor|actress|game|gaming|marvel|dc|comic|cartoon)\b", re.I)),
            ("Food & Dining", re.compile(r"\b(?:food|momos|momo|chicken|pizza|burger|pasta|biryani|coffee|tea|drink|cuisine|dish|eat|eating|snack|meal|restaurant|sweet)\b", re.I)),
            ("Tech & Coding", re.compile(r"\b(?:python|fastapi|mongodb|javascript|typescript|react|node|code|coding|cooding|programming|developer|software|backend|frontend|api|database|sql|ai|ml|numpy|pandas|java|html|css)\b", re.I)),
            ("Study & Exams", re.compile(r"\b(?:exam|gate|study|studying|science|physics|chemistry|biology|photosynthesis|phtosynthesis|math|maths|subject|subjects|college|university|school|homework|assignment|quiz|test|midterm|viva)\b", re.I)),
            ("Identity", re.compile(r"\b(?:personal_identity|identity|name is|my name|call me|live in|lives in|nagpur|city|home|age|birthday|family)\b", re.I)),
            ("Schedule", re.compile(r"\b(?:upcoming_event|tomorrow|tommorw|tomorow|today|tonight|interview|meeting|appointment|flight|trip|travel|deadline|reminder|checklist|docs)\b", re.I)),
        ]
        stop_kw = {"user", "users", "favorite", "favourite", "prefers", "prefer", "like", "likes", "have", "having", "study", "studying", "about", "that", "this", "with", "from", "your", "name", "tomorrow", "today"}

        def _node_domain(nd: dict) -> str:
            blob = f"{nd.get('label', '')} {nd.get('category', '')}".lower()
            for dom_name, pat in domain_patterns:
                if pat.search(blob):
                    return dom_name
            return ""

        def _node_kws(nd: dict) -> set[str]:
            words = re.findall(r"[a-zA-Z0-9]+", (nd.get("label") or "").lower())
            return {w[:5] if len(w) > 5 else w for w in words if len(w) >= 4 and w not in stop_kw}

        domains = [_node_domain(nd) for nd in nodes]
        kw_sets = [_node_kws(nd) for nd in nodes]
        for idx, nd in enumerate(nodes):
            if domains[idx]:
                nd["topic"] = domains[idx]

        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                rel = None
                if domains[i] and domains[i] == domains[j]:
                    rel = domains[i].lower().replace(" & ", "_")
                else:
                    shared = kw_sets[i] & kw_sets[j]
                    if shared:
                        rel = sorted(shared)[0]
                if rel:
                    edges.append({"source": nodes[i]["id"], "target": nodes[j]["id"], "relationship": rel})

        # Connect personal identity node (e.g. "Manthan") as hub to each distinct cluster representative
        identity_idxs = [
            idx for idx, nd in enumerate(nodes)
            if domains[idx] == "Identity" or nd.get("category") in {"personal_identity", "identity", "name"}
        ]
        if identity_idxs and len(nodes) > 1:
            hub_idx = identity_idxs[0]
            hub_id = nodes[hub_idx]["id"]
            linked_domains: set[str] = set()
            for idx, nd in enumerate(nodes):
                if idx == hub_idx:
                    continue
                dom = domains[idx] or nd.get("category") or nd["id"]
                if dom not in linked_domains:
                    linked_domains.add(dom)
                    edges.append({"source": hub_id, "target": nd["id"], "relationship": "profile", "strength": "hub"})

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
            oid = ObjectId(memory_id)
            doc = self._collection.find_one({"_id": oid})
            if not doc and self._temporary_collection is not None:
                doc = self._temporary_collection.find_one({"_id": oid})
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
        user_id: Optional[str] = None,
    ) -> list[dict]:
        """
        Retrieve memories filtered by memory_type, most recent first.

        Parameters
        ----------
        memory_type : str — SEMANTIC | EPISODIC | PROCEDURAL
        limit       : int — maximum number of results (default 50)
        user_id     : str, optional — filter to a specific user
        """
        self._require_connection()
        memory_type_upper = (memory_type or "").strip().upper()
        if memory_type_upper not in VALID_MEMORY_TYPES:
            raise ValueError(f"Invalid memory_type: {memory_type!r}")

        try:
            query: dict = {"memory_type": memory_type_upper}
            if user_id:
                query["user_id"] = user_id
            cursor = (
                self._collection
                .find(query)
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

    def get_all_memories(self, limit: int = 100, user_id: Optional[str] = None) -> list[dict]:
        """Retrieve all memories, most recent first."""
        self._require_connection()
        try:
            query: dict = {"user_id": user_id} if user_id else {}
            cursor = (
                self._collection
                .find(query)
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

    def get_assistant_context(
        self,
        user_id: Optional[str] = "default_user",
        now: Optional[datetime] = None,
        limit: int = 60,
    ) -> dict:
        """Build personal profile + time-aware upcoming reminders for proactive assistant replies & briefing."""
        from ai.ollama_client import extract_temporal_metadata, get_local_time_context

        self._require_connection()
        current = now or datetime.now().astimezone()
        today = current.date()
        time_ctx = get_local_time_context(current)

        docs: list[dict] = []
        try:
            query: dict = {"retention_status": {"$ne": "superseded"}}
            if user_id and user_id != "default_user":
                query["user_id"] = {"$in": [user_id, "default_user"]}
            cursor = (
                self._collection
                .find(query)
                .sort("created_at", DESCENDING)
                .limit(limit)
            )
            for doc in cursor:
                if isinstance(doc, dict):
                    doc["_id"] = str(doc.get("_id", ""))
                    docs.append(doc)
        except Exception as exc:
            logger.debug("Error loading assistant context: %s", exc)

        user_name: Optional[str] = None
        profile_facts: list[dict] = []
        upcoming_events: list[dict] = []
        seen_profile: set[str] = set()
        seen_events: set[str] = set()

        profile_cats = {
            "personal_identity", "identity", "name", "location", "education",
            "profession", "preferences", "hobbies", "interests", "tech_interests",
            "relationship", "relationships", "general_fact", "goals",
        }
        event_cues = re.compile(
            r"\b(?:exam|test|quiz|midterm|viva|interview|meeting|appointment|"
            r"deadline|submission|flight|train|trip|tomorrow|tommorw|tomorow|today|tonight|todo|to-do|reminder)\b",
            re.IGNORECASE,
        )
        pref_or_identity_re = re.compile(
            r"\b(?:fav[a-z]*|prefers?|likes?|loves?|dislikes?|enjoy[a-z]*|fond\s+of|obsessed\s+with|"
            r"best\s+(?:friend|character|anime|movie|food|color|colour|show|song|game)|"
            r"name\s+is|lives?\s+in|hobb(?:y|ies))\b",
            re.IGNORECASE,
        )
        action_intent_re = re.compile(
            r"\b(?:plan\s+to|need\s+to|have\s+to|must|going\s+to|will\s+(?:study|prepare|pack|submit|finish|buy|attend)|"
            r"prepare|study|pack|submit|finish|remind)\b",
            re.IGNORECASE,
        )

        for doc in docs:
            text = str(doc.get("memory_text") or doc.get("memory") or "").strip()
            if not text:
                continue
            cat = str(doc.get("category") or "").lower()
            mtype = str(doc.get("memory_type") or "").upper()
            is_static_pref = bool(pref_or_identity_re.search(text)) and not bool(action_intent_re.search(text)) and not bool(event_cues.search(text))

            if not user_name:
                m_name = re.search(
                    r"(?:user'?s?\s+name\s+is|my\s+name\s+is|call\s+me)\s+([A-Za-z][A-Za-z\s]{1,24})",
                    text,
                    re.IGNORECASE,
                )
                if m_name:
                    user_name = m_name.group(1).strip().rstrip(".,!?")
                elif cat in {"personal_identity", "identity", "name"} and re.match(r"^[A-Z][a-z]{1,20}$", text):
                    user_name = text

            # Determine event_date explicitly or by interpreting relative dates from created_at
            ev_date_str = doc.get("event_date")
            ev_time = doc.get("event_time")
            is_time_sensitive = bool(doc.get("is_time_sensitive"))
            if not ev_date_str and event_cues.search(text):
                ref_dt = current
                created_raw = doc.get("created_at")
                if isinstance(created_raw, str) and created_raw:
                    try:
                        parsed_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                        if parsed_dt.tzinfo is not None:
                            ref_dt = parsed_dt.astimezone(current.tzinfo)
                        else:
                            ref_dt = parsed_dt
                    except Exception:
                        pass
                inferred = extract_temporal_metadata(text, now=ref_dt)
                ev_date_str = inferred.get("event_date")
                ev_time = ev_time or inferred.get("event_time")
                if ev_date_str:
                    is_time_sensitive = True

            is_upcoming = False
            priority = 9
            timing_badge = ""
            days_until: Optional[int] = None

            if isinstance(ev_date_str, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", ev_date_str) and not is_static_pref:
                try:
                    ev_d = date.fromisoformat(ev_date_str)
                    delta = (ev_d - today).days
                    days_until = delta
                    if delta >= 0:
                        is_upcoming = True
                        if delta == 0:
                            timing_badge = "TODAY"
                            priority = 0
                        elif delta == 1:
                            timing_badge = "TOMORROW"
                            priority = 1
                        elif delta <= 7:
                            timing_badge = f"IN {delta} DAYS ({ev_d.strftime('%a')})"
                            priority = 2
                        else:
                            timing_badge = ev_d.strftime("%b %d").replace(" 0", " ")
                            priority = 3
                except Exception:
                    pass
            elif (not is_static_pref) and (
                cat in {"task", "todo", "reminder"}
                or doc.get("source") == "todo_rail"
                or event_cues.search(text)
                or (
                    (doc.get("is_intention") or cat in {"upcoming_event", "future_intention", "goal"})
                    and action_intent_re.search(text)
                )
            ):
                is_upcoming = True
                timing_badge = "UPCOMING"
                priority = 4

            if is_upcoming and text.lower() not in seen_events:
                seen_events.add(text.lower())
                span = self._compute_temporal_span(
                    doc.get("created_at"),
                    ev_date_str,
                    ev_time,
                    now=current,
                )
                upcoming_events.append({
                    "id": doc.get("_id", ""),
                    "memory_text": text,
                    "category": cat or "upcoming_event",
                    "memory_type": mtype or "EPISODIC",
                    "created_at": doc.get("created_at", ""),
                    "event_date": ev_date_str,
                    "event_time": ev_time,
                    "timing_badge": timing_badge,
                    "set_ago_label": span["set_ago_label"],
                    "time_left_label": span["time_left_label"],
                    "days_until": days_until,
                    "priority": priority,
                    "is_time_sensitive": is_time_sensitive or bool(ev_date_str),
                })
            elif (is_static_pref or cat in profile_cats or mtype == "SEMANTIC") and text.lower() not in seen_profile:
                seen_profile.add(text.lower())
                profile_facts.append({
                    "id": doc.get("_id", ""),
                    "memory_text": text,
                    "category": cat or "general",
                    "memory_type": mtype or "SEMANTIC",
                })

        upcoming_events.sort(key=lambda item: (item.get("priority", 9), item.get("event_date") or "9999-99-99"))

        return {
            "time_context": time_ctx,
            "user_name": user_name,
            "profile_facts": profile_facts[:10],
            "upcoming_events": upcoming_events[:8],
            "total_memories": len(docs),
        }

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
                    if "short_description" not in updates:
                        set_fields["short_description"] = ""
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
                rel_col = self._relationships_collection
                if rel_col is None and self._client is not None:
                    rel_col = self._client[self._db_name]["relationships"]
                if rel_col is not None:
                    try:
                        rel_col.delete_many({"$or": [{"source": str(memory_id)}, {"target": str(memory_id)}]})
                    except Exception:
                        pass
                logger.info("Memory deleted: id=%s", memory_id)
            else:
                logger.warning("Memory not found for deletion: id=%s", memory_id)
            return deleted
        except Exception as exc:
            logger.error("Error deleting memory %s: %s", memory_id, exc)
            return False

    def delete_memories(self, memory_ids: list[str]) -> int:
        """Delete multiple memory documents and clean up any connected relationship edges."""
        self._require_connection()
        deleted_count = 0
        for mid in memory_ids:
            if mid and self.delete_memory(str(mid)):
                deleted_count += 1
        return deleted_count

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

    # ── User Authentication & Session Credentials ───────────────────────────

    @staticmethod
    def _hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
        """Hash password with PBKDF2-HMAC-SHA256 and a random per-user salt."""
        use_salt = salt or secrets.token_hex(16)
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            use_salt.encode("utf-8"),
            120_000,
        ).hex()
        return use_salt, digest

    @classmethod
    def _verify_password(cls, password: str, salt: str, expected_hash: str) -> bool:
        if not salt or not expected_hash:
            return False
        _, candidate = cls._hash_password(password, salt=salt)
        return hmac.compare_digest(candidate, expected_hash)

    @staticmethod
    def _public_user_view(doc: dict) -> dict:
        return {
            "id": str(doc.get("_id", "")),
            "username": str(doc.get("username") or ""),
            "display_name": str(doc.get("display_name") or doc.get("username") or ""),
            "user_id": str(doc.get("user_id") or "default_user"),
            "created_at": str(doc.get("created_at") or ""),
        }

    def _create_session_token(self, user_doc: dict) -> str:
        sessions_col = self._sessions_collection
        if sessions_col is None and self._client is not None:
            sessions_col = self._client[self._db_name]["sessions"]
        token = secrets.token_urlsafe(32)
        if sessions_col is not None:
            now = datetime.now(timezone.utc).isoformat()
            sessions_col.insert_one({
                "token": token,
                "user_id": str(user_doc.get("user_id") or "default_user"),
                "username": str(user_doc.get("username") or ""),
                "username_lower": str(user_doc.get("username_lower") or ""),
                "display_name": str(user_doc.get("display_name") or user_doc.get("username") or ""),
                "created_at": now,
            })
        return token

    def register_user(self, username: str, password: str, display_name: str = "") -> dict:
        """Create a new user account with salted PBKDF2 password hash and issue a session token."""
        self._require_connection()
        users_col = self._users_collection
        if users_col is None and self._client is not None:
            users_col = self._client[self._db_name]["users"]
        if users_col is None:
            raise RuntimeError("Users collection unavailable.")

        clean_username = re.sub(r"\s+", "", (username or "").strip())
        if len(clean_username) < 2:
            raise ValueError("Username must be at least 2 characters.")
        if len(clean_username) > 60:
            raise ValueError("Username must be 60 characters or fewer.")
        if not password or len(password) < 4:
            raise ValueError("Password must be at least 4 characters.")

        username_lower = clean_username.casefold()
        existing = users_col.find_one({"username_lower": username_lower})
        if existing:
            raise ValueError("Username already exists. Please sign in instead.")

        slug = re.sub(r"[^a-z0-9_]", "", username_lower)[:16] or "user"
        user_id = f"u_{slug}_{secrets.token_hex(3)}"
        salt, pw_hash = self._hash_password(password)
        now = datetime.now(timezone.utc).isoformat()
        clean_display = (display_name or "").strip()[:80] or clean_username

        doc = {
            "username": clean_username,
            "username_lower": username_lower,
            "display_name": clean_display,
            "user_id": user_id,
            "password_salt": salt,
            "password_hash": pw_hash,
            "created_at": now,
            "updated_at": now,
        }
        res = users_col.insert_one(doc)
        doc["_id"] = res.inserted_id
        token = self._create_session_token(doc)
        return {"user": self._public_user_view(doc), "token": token}

    def authenticate_user(self, username: str, password: str) -> Optional[dict]:
        """Verify username and password credentials and return user info + session token."""
        self._require_connection()
        users_col = self._users_collection
        if users_col is None and self._client is not None:
            users_col = self._client[self._db_name]["users"]
        if users_col is None:
            return None

        clean_username = re.sub(r"\s+", "", (username or "").strip())
        if not clean_username or not password:
            return None

        user_doc = users_col.find_one({"username_lower": clean_username.casefold()})
        if not user_doc:
            return None

        if not self._verify_password(
            password,
            str(user_doc.get("password_salt") or ""),
            str(user_doc.get("password_hash") or ""),
        ):
            return None

        token = self._create_session_token(user_doc)
        return {"user": self._public_user_view(user_doc), "token": token}

    def get_user_by_token(self, token: str) -> Optional[dict]:
        """Resolve an active bearer session token back to its public user profile."""
        self._require_connection()
        clean_token = (token or "").strip()
        if not clean_token:
            return None
        sessions_col = self._sessions_collection
        if sessions_col is None and self._client is not None:
            sessions_col = self._client[self._db_name]["sessions"]
        if sessions_col is None:
            return None
        sess = sessions_col.find_one({"token": clean_token})
        if not sess:
            return None
        users_col = self._users_collection
        if users_col is None and self._client is not None:
            users_col = self._client[self._db_name]["users"]
        if users_col is not None and sess.get("user_id"):
            user_doc = users_col.find_one({"user_id": sess["user_id"]})
            if user_doc:
                return self._public_user_view(user_doc)
        return {
            "id": str(sess.get("_id", "")),
            "username": str(sess.get("username") or ""),
            "display_name": str(sess.get("display_name") or sess.get("username") or ""),
            "user_id": str(sess.get("user_id") or "default_user"),
            "created_at": str(sess.get("created_at") or ""),
        }

    def logout_token(self, token: str) -> bool:
        """Invalidate a session token."""
        self._require_connection()
        clean_token = (token or "").strip()
        if not clean_token:
            return False
        sessions_col = self._sessions_collection
        if sessions_col is None and self._client is not None:
            sessions_col = self._client[self._db_name]["sessions"]
        if sessions_col is None:
            return False
        res = sessions_col.delete_one({"token": clean_token})
        return res.deleted_count > 0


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
    safe_uri = re.sub(r"(://[^:/@]+:)[^@]+(@)", r"\1***\2", _uri)
    is_local = "localhost" in _uri.lower() or "127.0.0.1" in _uri.lower()
    unpatched = MongoClient is _REAL_MONGO_CLIENT
    timeout_ms = 400 if (unpatched and is_local) else 5000
    try:
        if unpatched:
            pooled = _SHARED_MONGO_CLIENTS.get(_uri)
            if pooled is not None and (time.monotonic() - _SHARED_MONGO_VERIFIED.get(_uri, 0.0)) < _PING_CACHE_SECONDS:
                return {"connected": True, "uri": safe_uri, "db_name": _db, "error": ""}
            if pooled is None:
                pooled = MongoClient(_uri, serverSelectionTimeoutMS=timeout_ms)
                _SHARED_MONGO_CLIENTS[_uri] = pooled
            pooled.admin.command("ping")
            _SHARED_MONGO_VERIFIED[_uri] = time.monotonic()
            return {"connected": True, "uri": safe_uri, "db_name": _db, "error": ""}

        client = MongoClient(_uri, serverSelectionTimeoutMS=timeout_ms)
        client.admin.command("ping")
        client.close()
        return {"connected": True, "uri": safe_uri, "db_name": _db, "error": ""}
    except Exception as exc:
        if unpatched:
            _SHARED_MONGO_CLIENTS.pop(_uri, None)
            _SHARED_MONGO_VERIFIED.pop(_uri, None)
        return {"connected": False, "uri": safe_uri, "db_name": _db, "error": str(exc)}
