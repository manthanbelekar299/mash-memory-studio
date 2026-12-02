"""
database/local_store.py
-----------------------
Persistent SQLite-backed MongoDB-compatible local storage fallback.

Used automatically by MemoryDatabase when a local MongoDB server is not
reachable on localhost:27017, ensuring full persistence across restarts without
demo data or external daemon dependencies.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from bson import ObjectId
from pymongo import DESCENDING, ReturnDocument


def get_default_local_db_path() -> str:
    """Return a writable local database path outside cloud-synced folders."""
    override = os.getenv("LOCAL_DB_PATH", "").strip()
    if override:
        return override
    base_dir = os.getenv("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".mash")
    return os.path.join(base_dir, "MASH", "local_memory.db")


def _encode_value(value: Any) -> Any:
    if isinstance(value, ObjectId):
        return {"__oid__": str(value)}
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return {"__dt__": dt.isoformat()}
    if isinstance(value, dict):
        return {str(k): _encode_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode_value(v) for v in value]
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value.keys()) == {"__oid__"}:
            return ObjectId(value["__oid__"])
        if set(value.keys()) == {"__dt__"}:
            return datetime.fromisoformat(value["__dt__"])
        return {k: _decode_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_value(v) for v in value]
    return value


def _serialize_doc(doc: dict[str, Any]) -> str:
    return json.dumps(_encode_value(doc), ensure_ascii=False)


def _deserialize_doc(raw: str) -> dict[str, Any]:
    return _decode_value(json.loads(raw))


@dataclass
class InsertOneResult:
    inserted_id: Any


@dataclass
class UpdateResult:
    matched_count: int
    modified_count: int
    upserted_id: Any = None


@dataclass
class DeleteResult:
    deleted_count: int


def _text_search_score(doc: dict[str, Any], search_query: str) -> float:
    tokens = [t for t in re.findall(r"\b\w+\b", (search_query or "").casefold()) if len(t) > 1]
    if not tokens:
        return 0.0
    haystack_parts = [
        str(doc.get("memory_text") or ""),
        str(doc.get("memory") or ""),
        str(doc.get("category") or ""),
        str(doc.get("reason") or ""),
        str(doc.get("candidate_text") or ""),
    ]
    haystack = " ".join(haystack_parts).casefold()
    score = 0.0
    for token in tokens:
        if token in haystack:
            score += 1.0 + haystack.count(token) * 0.25
    return score


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, ObjectId) or isinstance(b, ObjectId):
        return str(a) == str(b)
    return a == b


def _match_field_condition(doc_val: Any, cond: Any) -> bool:
    if isinstance(cond, dict) and any(k.startswith("$") for k in cond):
        for op, target in cond.items():
            if op == "$ne":
                if _values_equal(doc_val, target):
                    return False
            elif op == "$in":
                if not isinstance(target, (list, tuple, set)):
                    return False
                if not any(_values_equal(doc_val, item) for item in target):
                    return False
            elif op == "$gt":
                if doc_val is None or target is None:
                    return False
                try:
                    if not (doc_val > target):
                        return False
                except TypeError:
                    if not (str(doc_val) > str(target)):
                        return False
            elif op == "$gte":
                if doc_val is None or target is None:
                    return False
                try:
                    if not (doc_val >= target):
                        return False
                except TypeError:
                    if not (str(doc_val) >= str(target)):
                        return False
            elif op == "$lt":
                if doc_val is None or target is None:
                    return False
                try:
                    if not (doc_val < target):
                        return False
                except TypeError:
                    if not (str(doc_val) < str(target)):
                        return False
            elif op == "$lte":
                if doc_val is None or target is None:
                    return False
                try:
                    if not (doc_val <= target):
                        return False
                except TypeError:
                    if not (str(doc_val) <= str(target)):
                        return False
            elif op == "$regex":
                flags = re.IGNORECASE if "i" in str(cond.get("$options", "")).lower() else 0
                if doc_val is None or not re.search(str(target), str(doc_val), flags):
                    return False
            elif op == "$options":
                continue
        return True
    return _values_equal(doc_val, cond)


def _match_filter(doc: dict[str, Any], filt: Optional[dict[str, Any]]) -> tuple[bool, float]:
    if not filt:
        return True, 0.0

    text_score = 0.0
    for key, val in filt.items():
        if key == "$or":
            if not isinstance(val, list) or not val:
                return False, 0.0
            matched_or = False
            for sub in val:
                ok, sub_score = _match_filter(doc, sub)
                if ok:
                    matched_or = True
                    text_score = max(text_score, sub_score)
                    break
            if not matched_or:
                return False, 0.0
        elif key == "$and":
            if not isinstance(val, list):
                return False, 0.0
            for sub in val:
                ok, sub_score = _match_filter(doc, sub)
                if not ok:
                    return False, 0.0
                text_score += sub_score
        elif key == "$text":
            search = val.get("$search", "") if isinstance(val, dict) else ""
            score = _text_search_score(doc, search)
            if score <= 0:
                return False, 0.0
            text_score += score
        else:
            if not _match_field_condition(doc.get(key), val):
                return False, 0.0
    return True, text_score


def _sort_key_value(doc: dict[str, Any], key: str) -> tuple[int, str]:
    val = doc.get(key)
    if val is None:
        return (0, "")
    if isinstance(val, (int, float)):
        return (1, f"{val:020.6f}")
    if isinstance(val, datetime):
        return (1, val.isoformat())
    return (1, str(val))


class LocalCursor:
    """Minimal pymongo-compatible cursor for local collection queries."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, key_or_list: Any, direction: Optional[int] = None) -> "LocalCursor":
        if isinstance(key_or_list, list):
            specs = list(key_or_list)
        else:
            specs = [(key_or_list, 1 if direction is None else direction)]

        for key, dir_val in reversed(specs):
            is_meta = isinstance(dir_val, dict) and dir_val.get("$meta") == "textScore"
            reverse = is_meta or dir_val == DESCENDING or dir_val == -1
            self._docs.sort(key=lambda d, k=key: _sort_key_value(d, k), reverse=reverse)
        return self

    def limit(self, count: int) -> "LocalCursor":
        if count and count > 0:
            self._docs = self._docs[:count]
        return self

    def __iter__(self):
        return iter(self._docs)

    def __len__(self) -> int:
        return len(self._docs)


class LocalCollection:
    """SQLite-persisted document collection mirroring pymongo.Collection methods."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock, full_name: str) -> None:
        self._conn = conn
        self._lock = lock
        self._name = full_name

    def _load_all(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_json FROM mash_documents WHERE collection = ?",
                (self._name,),
            ).fetchall()
        docs: list[dict[str, Any]] = []
        for (raw,) in rows:
            try:
                docs.append(_deserialize_doc(raw))
            except Exception:
                continue
        return docs

    def _save_doc(self, doc: dict[str, Any]) -> None:
        doc_id = str(doc["_id"])
        raw = _serialize_doc(doc)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO mash_documents (collection, doc_id, doc_json)
                VALUES (?, ?, ?)
                ON CONFLICT(collection, doc_id) DO UPDATE SET doc_json = excluded.doc_json
                """,
                (self._name, doc_id, raw),
            )
            self._conn.commit()

    def _delete_by_ids(self, doc_ids: list[str]) -> int:
        if not doc_ids:
            return 0
        with self._lock:
            cur = self._conn.executemany(
                "DELETE FROM mash_documents WHERE collection = ? AND doc_id = ?",
                [(self._name, did) for did in doc_ids],
            )
            self._conn.commit()
            return cur.rowcount or len(doc_ids)

    def create_index(self, *args: Any, **kwargs: Any) -> str:
        return kwargs.get("name", "local_index")

    def insert_one(self, document: dict[str, Any]) -> InsertOneResult:
        doc = copy.deepcopy(document)
        if "_id" not in doc or doc["_id"] is None:
            doc["_id"] = ObjectId()
        elif isinstance(doc["_id"], str) and ObjectId.is_valid(doc["_id"]):
            doc["_id"] = ObjectId(doc["_id"])
        self._save_doc(doc)
        return InsertOneResult(inserted_id=doc["_id"])

    def find(
        self,
        filter: Optional[dict[str, Any]] = None,
        projection: Optional[dict[str, Any]] = None,
    ) -> LocalCursor:
        include_text_score = bool(
            isinstance(projection, dict)
            and isinstance(projection.get("score"), dict)
            and projection["score"].get("$meta") == "textScore"
        )
        matched: list[dict[str, Any]] = []
        for doc in self._load_all():
            ok, score = _match_filter(doc, filter)
            if ok:
                item = copy.deepcopy(doc)
                if include_text_score:
                    item["score"] = score
                matched.append(item)
        return LocalCursor(matched)

    def find_one(self, filter: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        for doc in self._load_all():
            ok, _ = _match_filter(doc, filter)
            if ok:
                return copy.deepcopy(doc)
        return None

    def count_documents(self, filter: Optional[dict[str, Any]] = None) -> int:
        count = 0
        for doc in self._load_all():
            ok, _ = _match_filter(doc, filter)
            if ok:
                count += 1
        return count

    @staticmethod
    def _apply_update(doc: dict[str, Any], update: dict[str, Any], is_insert: bool = False) -> dict[str, Any]:
        updated = copy.deepcopy(doc)
        if "$set" in update and isinstance(update["$set"], dict):
            for k, v in update["$set"].items():
                updated[k] = copy.deepcopy(v)
        if "$inc" in update and isinstance(update["$inc"], dict):
            for k, delta in update["$inc"].items():
                updated[k] = (updated.get(k) or 0) + delta
        if is_insert and "$setOnInsert" in update and isinstance(update["$setOnInsert"], dict):
            for k, v in update["$setOnInsert"].items():
                updated.setdefault(k, copy.deepcopy(v))
        return updated

    def update_one(
        self,
        filter: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
    ) -> UpdateResult:
        target = self.find_one(filter)
        if target is not None:
            new_doc = self._apply_update(target, update, is_insert=False)
            self._save_doc(new_doc)
            return UpdateResult(matched_count=1, modified_count=1)

        if upsert:
            base: dict[str, Any] = {"_id": ObjectId()}
            for k, v in (filter or {}).items():
                if not k.startswith("$") and not isinstance(v, dict):
                    base[k] = copy.deepcopy(v)
            new_doc = self._apply_update(base, update, is_insert=True)
            self._save_doc(new_doc)
            return UpdateResult(matched_count=0, modified_count=0, upserted_id=new_doc["_id"])

        return UpdateResult(matched_count=0, modified_count=0)

    def find_one_and_update(
        self,
        filter: dict[str, Any],
        update: dict[str, Any],
        return_document: Any = ReturnDocument.BEFORE,
    ) -> Optional[dict[str, Any]]:
        target = self.find_one(filter)
        if target is None:
            return None
        new_doc = self._apply_update(target, update, is_insert=False)
        self._save_doc(new_doc)
        if return_document == ReturnDocument.AFTER or return_document is True:
            return copy.deepcopy(new_doc)
        return copy.deepcopy(target)

    def delete_one(self, filter: dict[str, Any]) -> DeleteResult:
        target = self.find_one(filter)
        if target is None:
            return DeleteResult(deleted_count=0)
        self._delete_by_ids([str(target["_id"])])
        return DeleteResult(deleted_count=1)

    def delete_many(self, filter: Optional[dict[str, Any]] = None) -> DeleteResult:
        ids_to_delete = [
            str(doc["_id"])
            for doc in self._load_all()
            if _match_filter(doc, filter)[0]
        ]
        if not ids_to_delete:
            return DeleteResult(deleted_count=0)
        deleted = self._delete_by_ids(ids_to_delete)
        return DeleteResult(deleted_count=deleted)


class LocalDatabase:
    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock, db_name: str) -> None:
        self._conn = conn
        self._lock = lock
        self._db_name = db_name

    def __getitem__(self, collection_name: str) -> LocalCollection:
        return LocalCollection(self._conn, self._lock, f"{self._db_name}.{collection_name}")

    def command(self, cmd: str) -> dict[str, Any]:
        if cmd == "ping":
            return {"ok": 1}
        return {"ok": 1}


class LocalMongoClient:
    """Thread-safe SQLite-backed drop-in replacement for MongoClient."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._db_path = db_path or get_default_local_db_path()
        parent = os.path.dirname(self._db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=15.0)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mash_documents (
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    doc_json TEXT NOT NULL,
                    PRIMARY KEY (collection, doc_id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_mash_collection ON mash_documents(collection)"
            )
            self._conn.commit()
        self.admin = LocalDatabase(self._conn, self._lock, "admin")

    def __getitem__(self, db_name: str) -> LocalDatabase:
        return LocalDatabase(self._conn, self._lock, db_name)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
