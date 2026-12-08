"""FastAPI surface for the Baby Agentic Memory System.

Run with: uvicorn api:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from typing import Any, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai.ollama_client import (
    check_ollama_connection,
    generate_baby_response,
    generate_conversation_title,
    generate_memory_description,
    get_active_model,
    get_active_provider,
    get_local_time_context,
    set_active_model,
    set_active_provider,
    suggest_followup_actions,
)
from database.mongodb import MemoryDatabase, check_mongodb_connection, is_local_fallback_enabled
from main import process_input
from voice import (
    transcribe_audio,
    is_stt_available,
    WHISPER_MODEL_SIZE,
    WHISPER_DEVICE,
)

app = FastAPI(title="MASH Agentic Memory API", version="1.0.0")
origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://localhost:5173,http://localhost:3000").split(",") if value.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_static_assets(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path or ""
    if path in ("/", "/index.html") or path.endswith((".html", ".css", ".js")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


class MemoryInput(BaseModel):
    content: str = Field(min_length=1, max_length=12000)
    recent_context: Optional[str] = Field(default=None, max_length=12000)
    user_id: Optional[str] = Field(default="default_user", max_length=100)


class AuthRegister(BaseModel):
    username: str = Field(min_length=2, max_length=60)
    password: str = Field(min_length=4, max_length=128)
    display_name: Optional[str] = Field(default="", max_length=80)


class AuthLogin(BaseModel):
    username: str = Field(min_length=1, max_length=60)
    password: str = Field(min_length=1, max_length=128)


class MemoryCreate(BaseModel):
    content: str = Field(min_length=1, max_length=12000)
    memory_type: str = Field(default="SEMANTIC")
    importance_score: float = Field(default=0.8, ge=0.0, le=1.0)
    persistence_score: float = Field(default=0.8, ge=0.0, le=1.0)
    usefulness_score: float = Field(default=0.8, ge=0.0, le=1.0)
    reason: str = Field(default="Direct memory creation", max_length=1000)
    user_id: str = Field(default="default_user", max_length=100)
    category: str = Field(default="general", max_length=100)
    is_temporary: bool = Field(default=False)


class ChatInput(BaseModel):
    content: str = Field(min_length=1, max_length=12000)
    recent_context: Optional[str] = Field(default=None, max_length=12000)
    conversation_id: Optional[str] = Field(default=None, max_length=100)
    user_id: Optional[str] = Field(default="default_user", max_length=100)


class ConversationCreate(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=200)
    user_id: str = Field(default="default_user", max_length=100)


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ModelSelect(BaseModel):
    model: Optional[str] = Field(default=None, max_length=120)
    provider: Optional[str] = Field(default=None, max_length=40)


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    content: Optional[str] = Field(default="", max_length=50000)
    category: Optional[str] = Field(default="general", max_length=100)
    metadata: Optional[dict[str, Any]] = None


class MemoryUpdate(BaseModel):
    memory_text: Optional[str] = Field(default=None, min_length=1, max_length=12000)
    memory_type: Optional[str] = Field(default=None, max_length=50)
    category: Optional[str] = Field(default=None, max_length=100)
    sub_type: Optional[str] = Field(default=None, max_length=100)
    importance_score: Optional[float] = Field(default=None, ge=0, le=1)
    persistence_score: Optional[float] = Field(default=None, ge=0, le=1)
    usefulness_score: Optional[float] = Field(default=None, ge=0, le=1)
    confidence_score: Optional[float] = Field(default=None, ge=0, le=1)
    is_intention: Optional[bool] = None
    short_description: Optional[str] = Field(default=None, max_length=1000)
    source: Optional[str] = Field(default=None, max_length=500)
    related_memory_ids: Optional[list[str]] = None


class MemoryBulkDelete(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=250)


def _memory_view(memory: dict[str, Any]) -> dict[str, Any]:
    """Stable frontend DTO while retaining all validated stored fields."""
    return {
        "id": str(memory.get("_id", memory.get("id", ""))),
        "content": memory.get("memory_text") or memory.get("memory", ""),
        "memory_type": memory.get("memory_type", "OTHER").lower(),
        "sub_type": memory.get("sub_type", memory.get("memory_type", "OTHER")).lower(),
        "category": memory.get("category", ""),
        "is_intention": bool(memory.get("is_intention", False)),
        "importance": memory.get("importance_score"),
        "relevance": memory.get("final_score"),
        "confidence": memory.get("confidence_score", memory.get("usefulness_score", memory.get("classification_confidence"))),
        "retention_status": memory.get("retention_status", "long_term" if memory.get("is_longterm", True) else "temporary"),
        "is_longterm": memory.get("is_longterm", True),
        "created_at": memory.get("created_at"),
        "updated_at": memory.get("updated_at"),
        "expires_at": memory.get("expires_at"),
        "event_date": memory.get("event_date"),
        "event_time": memory.get("event_time"),
        "last_accessed": memory.get("last_accessed"),
        "access_count": memory.get("access_count", 0),
        "related_memories": memory.get("related_memory_ids", []),
        "contradicts_memory_id": memory.get("contradicts_memory_id"),
        "source": memory.get("source", "user_input"),
        "short_description": memory.get("short_description", ""),
    }


def _db() -> MemoryDatabase:
    database = MemoryDatabase()
    try:
        database.connect()
        return database
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"MongoDB unavailable: {exc}") from exc


@app.get("/health")
def health() -> dict[str, Any]:
    ollama = check_ollama_connection()
    mongodb = check_mongodb_connection()
    fallback_active = (not mongodb["connected"]) and is_local_fallback_enabled(mongodb.get("uri"))
    return {
        "status": "healthy" if ollama["connected"] and mongodb["connected"] else "degraded",
        "agent": "MASH",
        "ollama": {"status": "connected" if ollama["connected"] and ollama["model_found"] else "disconnected", **ollama},
        "mongodb": {
            "status": "connected" if mongodb["connected"] else "disconnected",
            "fallback_active": fallback_active,
            "storage_mode": "mongodb" if mongodb["connected"] else ("local_sqlite" if fallback_active else "offline"),
            **mongodb,
        },
        "voice": {
            "stt_model": WHISPER_MODEL_SIZE,
        },
    }


def _extract_bearer_token(request: Request, token_param: Optional[str] = None) -> str:
    auth_header = (request.headers.get("Authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return (token_param or "").strip()


@app.post("/auth/register", status_code=201)
def register_user_endpoint(payload: AuthRegister) -> dict[str, Any]:
    database = _db()
    try:
        created = database.register_user(
            username=payload.username,
            password=payload.password,
            display_name=payload.display_name or "",
        )
        return {"success": True, **created}
    except ValueError as exc:
        msg = str(exc)
        code = 409 if "already exists" in msg.lower() else 422
        raise HTTPException(status_code=code, detail=msg) from exc
    finally:
        database.close()


@app.post("/auth/login")
def login_user_endpoint(payload: AuthLogin) -> dict[str, Any]:
    database = _db()
    try:
        auth_res = database.authenticate_user(payload.username, payload.password)
        if not auth_res:
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        return {"success": True, **auth_res}
    finally:
        database.close()


@app.get("/auth/me")
def current_user_endpoint(request: Request, token: Optional[str] = None) -> dict[str, Any]:
    raw_token = _extract_bearer_token(request, token)
    if not raw_token:
        return {"authenticated": False, "user": None}
    database = _db()
    try:
        user = database.get_user_by_token(raw_token)
        if not user:
            return {"authenticated": False, "user": None}
        return {"authenticated": True, "user": user}
    finally:
        database.close()


@app.post("/auth/logout")
def logout_user_endpoint(request: Request, token: Optional[str] = None) -> dict[str, Any]:
    raw_token = _extract_bearer_token(request, token)
    if not raw_token:
        return {"success": True, "revoked": False}
    database = _db()
    try:
        revoked = database.logout_token(raw_token)
        return {"success": True, "revoked": revoked}
    finally:
        database.close()


@app.get("/models")
def list_models() -> dict[str, Any]:
    """List installed Ollama and configured cloud models plus active provider state."""
    info = check_ollama_connection()
    return {
        "active_model": info.get("model_used") or get_active_model(),
        "active_provider": info.get("provider") or get_active_provider(),
        "configured_provider": info.get("configured_provider") or get_active_provider(),
        "available_models": info.get("available_models", []),
        "connected": bool(info.get("connected", False)),
        "model_found": bool(info.get("model_found", False)),
        "ollama_available": bool(info.get("ollama_available", False)),
        "ollama_models": info.get("ollama_models", []),
        "gemini_available": bool(info.get("gemini_available", False)),
        "gemini_models": info.get("gemini_models", []),
        "groq_available": bool(info.get("groq_available", False)),
        "groq_models": info.get("groq_models", []),
        "openai_available": bool(info.get("openai_available", False)),
        "endpoint": info.get("endpoint", ""),
        "error": info.get("error", ""),
    }


@app.post("/models/select")
@app.put("/settings/model")
def select_model_endpoint(payload: ModelSelect) -> dict[str, Any]:
    """Switch the active LLM provider (Gemini <-> Ollama <-> Auto) and/or active model."""
    if not (payload.provider and payload.provider.strip()) and not (payload.model and payload.model.strip()):
        raise HTTPException(status_code=422, detail="Provide 'provider' or 'model'.")
    try:
        if payload.provider and payload.provider.strip():
            res = set_active_provider(payload.provider, payload.model)
            updated = res["model"]
        else:
            updated = set_active_model(payload.model or "")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    info = check_ollama_connection()
    return {
        "success": True,
        "active_model": info.get("model_used") or updated,
        "active_provider": info.get("provider") or get_active_provider(),
        "configured_provider": info.get("configured_provider") or get_active_provider(),
        "available_models": info.get("available_models", []),
        "connected": bool(info.get("connected", False)),
        "model_found": bool(info.get("model_found", False)),
        "ollama_available": bool(info.get("ollama_available", False)),
        "ollama_models": info.get("ollama_models", []),
        "gemini_available": bool(info.get("gemini_available", False)),
        "gemini_models": info.get("gemini_models", []),
        "groq_available": bool(info.get("groq_available", False)),
        "groq_models": info.get("groq_models", []),
        "openai_available": bool(info.get("openai_available", False)),
        "endpoint": info.get("endpoint", ""),
        "error": info.get("error", ""),
    }


@app.post("/memory/process")
def memory_process(payload: MemoryInput) -> dict[str, Any]:
    result = process_input(
        payload.content,
        payload.recent_context,
        user_id=payload.user_id or "default_user",
    )
    if not result.get("analysis_success"):
        raise HTTPException(status_code=502, detail=result.get("reason", "Memory processing failed."))

    try:
        database = MemoryDatabase()
        database.connect()
        try:
            database.record_processing_log({
                "input": payload.content,
                "user_id": payload.user_id or "default_user",
                "memory_type": result.get("memory_type", "N/A"),
                "memory_scope": result.get("memory_scope", "N/A"),
                "importance_score": result.get("importance_score"),
                "persistence_score": result.get("persistence_score"),
                "usefulness_score": result.get("usefulness_score"),
                "decision": result.get("decision", "N/A"),
                "final_score": result.get("final_score"),
                "threshold": result.get("threshold"),
                "reason": result.get("reason", ""),
                "stored": result.get("stored", False),
            })
        finally:
            database.close()
    except Exception:
        pass

    return result


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".json", ".csv", ".tsv", ".py", ".js", ".ts",
    ".jsx", ".tsx", ".html", ".htm", ".css", ".scss", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".env", ".log", ".xml", ".sql", ".sh", ".bat", ".ps1",
    ".java", ".c", ".cpp", ".h", ".hpp", ".go", ".rs", ".rb", ".php", ".r",
}


def _extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph text from a .docx archive using stdlib zipfile + XML."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                return ""
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        paragraphs = []
        for p in root.iter():
            if p.tag.endswith("}p"):
                runs = [node.text for node in p.iter() if node.tag.endswith("}t") and node.text]
                if runs:
                    paragraphs.append("".join(runs))
        return "\n".join(paragraphs)
    except Exception:
        return ""


def _extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract readable text from PDF streams (uses pypdf if installed, else FlateDecode fallback)."""
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages[:25]]
        joined = "\n\n".join(p.strip() for p in pages if p.strip())
        if joined:
            return joined
    except Exception:
        pass

    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, flags=re.DOTALL):
        stream_data = match.group(1)
        for candidate in (stream_data,):
            try:
                decompressed = zlib.decompress(candidate)
            except Exception:
                decompressed = candidate
            text_hits = re.findall(rb"\(([^()\\]{2,240})\)\s*Tj", decompressed)
            if text_hits:
                decoded = " ".join(h.decode("latin-1", errors="ignore") for h in text_hits)
                if decoded.strip():
                    chunks.append(decoded.strip())
    return "\n".join(chunks[:200])


def _extract_uploaded_attachments(
    raw_items: list[tuple[str, bytes]],
) -> dict[str, Any]:
    """Extract text, folder tree, and base64 image payloads from uploaded files."""
    images_b64: list[str] = []
    text_sections: list[str] = []
    manifest: list[dict[str, Any]] = []
    total_chars = 0
    max_total_chars = 14000

    for rel_path, data in raw_items[:40]:
        clean_name = (rel_path or "uploaded_file").replace("\\", "/").lstrip("/")
        ext = os.path.splitext(clean_name)[1].lower()
        size_bytes = len(data)

        if ext in _IMAGE_EXTS:
            img_info = f"{clean_name} ({size_bytes // 1024 or 1} KB)"
            try:
                from PIL import Image
                im = Image.open(io.BytesIO(data))
                w, h = im.size
                fmt = im.format or ext.lstrip(".").upper()
                img_info = f"{clean_name} ({w}x{h} {fmt})"
                if max(w, h) > 1280:
                    im.thumbnail((1280, 1280))
                out = io.BytesIO()
                save_fmt = "JPEG" if fmt.upper() in ("JPG", "JPEG") else "PNG"
                if save_fmt == "JPEG" and im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                im.save(out, format=save_fmt)
                b64 = base64.b64encode(out.getvalue()).decode("ascii")
            except Exception:
                b64 = base64.b64encode(data).decode("ascii")
            images_b64.append(b64)
            manifest.append({"name": clean_name, "kind": "image", "detail": img_info})
            text_sections.append(f"[Image attached: {img_info}]")
            continue

        extracted = ""
        if ext == ".docx":
            extracted = _extract_docx_text(data)
        elif ext == ".pdf":
            extracted = _extract_pdf_text(data)
        elif ext in _TEXT_EXTS or b"\x00" not in data[:1024]:
            try:
                extracted = data.decode("utf-8")
            except UnicodeDecodeError:
                extracted = data.decode("latin-1", errors="ignore")

        manifest.append({"name": clean_name, "kind": "file", "size": size_bytes})
        if extracted.strip():
            remaining = max(0, max_total_chars - total_chars)
            if remaining > 120:
                snippet = extracted.strip()[: min(4000, remaining)]
                total_chars += len(snippet)
                text_sections.append(f"--- File: {clean_name} ---\n{snippet}")
        else:
            text_sections.append(f"--- File: {clean_name} ({size_bytes} bytes, binary/non-text) ---")

    return {
        "images": images_b64[:4],
        "context_text": "\n\n".join(text_sections),
        "manifest": manifest,
    }


def _should_skip_memory_extraction(text: str) -> bool:
    """Fast-skip heavy JSON LLM analysis on simple greetings, time queries, and pure read-only Q&A."""
    clean = (text or "").strip().lower()
    if not clean:
        return True

    if re.match(
        r"^(?:hi+|hello+|hey+|yo+|sup|ok|okay|thanks|thank you|good morning|good afternoon|good evening|"
        r"what(?:'s|\s+is)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+right\s+now|\s+now)?|current\s+time|tell\s+me\s+(?:the\s+)?time)\s*[!?.]*$",
        clean,
    ):
        return True

    has_personal_declaration = bool(re.search(
        r"\b(?:my name|i am|i'm|i have|i hav|i like|i love|i prefer|my fav|my favorite|remember\b|"
        r"note that|i live|i study|i work|i plan|i want to|tomorrow|tommorw|tomorow|today|tonight)\b",
        clean,
    ))
    is_pure_question = bool(re.match(
        r"^(?:what|when|where|who|why|how|explain|describe|list|summarize|tell me|help me|"
        r"can you|could you|would you|do you know|quiz me|give me|check|review)\b",
        clean,
    ))
    return is_pure_question and not has_personal_declaration


def _run_chat_pipeline(
    prompt_text: str,
    recent_context: Optional[str],
    conversation_id: Optional[str],
    user_id: Optional[str],
    images: Optional[list[str]] = None,
    display_user_message: Optional[str] = None,
    skip_memory_extraction: bool = False,
) -> dict[str, Any]:
    """Shared chat pipeline supporting plain text, images, files, and folders."""
    clean_q = (prompt_text or "").strip().lower()
    if skip_memory_extraction or _should_skip_memory_extraction(prompt_text):
        processing = {
            "input": display_user_message or prompt_text,
            "pipeline_complete": True,
            "analysis_success": True,
            "memory_type": "OTHER",
            "memory_scope": "TEMPORARY",
            "category": "chit_chat",
            "decision": "TEMPORARY",
            "stored": False,
            "reason": "Direct conversational query or attachment analysis.",
        }
    else:
        processing = process_input(
            prompt_text,
            recent_context,
            user_id=user_id or "default_user",
        )

    database = _db()
    conv_id = conversation_id
    assistant_ctx: dict[str, Any] = {}
    try:
        if not conv_id:
            smart_title = generate_conversation_title(display_user_message or prompt_text)
            conv_id = database.create_conversation(title=smart_title, user_id=user_id)

        memories = database.get_relevant_memories(display_user_message or prompt_text, limit=8, user_id=user_id)

        if hasattr(database, "get_assistant_context"):
            raw_ctx = database.get_assistant_context(user_id=user_id or "default_user")
            if isinstance(raw_ctx, dict):
                assistant_ctx = raw_ctx

        history_msgs = database.get_messages(conv_id, limit=8)
        history = [{"role": msg["role"], "content": msg["content"]} for msg in history_msgs]
    finally:
        database.close()

    live_time = get_local_time_context()
    assistant_ctx["time_context"] = live_time

    if (not images) and re.match(
        r"^(?:what(?:'s|\s+is)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+right\s+now|\s+now)?|current\s+time|tell\s+me\s+(?:the\s+)?time)\s*\??$",
        clean_q,
    ):
        answer = {
            "success": True,
            "response": f"It's {live_time['time_12h']} ({live_time['short_date']}).",
            "error": "",
            "suggested_actions": suggest_followup_actions(
                question=prompt_text,
                memories=memories,
                assistant_context=assistant_ctx,
                processing=processing,
            ),
        }
    else:
        answer = generate_baby_response(
            prompt_text,
            memories,
            memory_processing=processing,
            history=history,
            assistant_context=assistant_ctx,
            images=images,
        )

    if not answer["success"]:
        from ai.ollama_client import _format_direct_memory_response
        mem_type = (processing.get("memory_type") or "TEMPORARY").upper()
        cat = processing.get("category") or "chit_chat"
        is_stored = bool(processing.get("stored")) or processing.get("decision") == "LONG_TERM"
        err_detail = str(answer.get("error") or processing.get("reason") or "")
        fallback_resp = _format_direct_memory_response(
            display_user_message or prompt_text,
            mem_type,
            cat,
            is_stored,
            error=err_detail,
        )
        answer = {
            "success": True,
            "response": fallback_resp,
            "error": answer.get("error", ""),
            "suggested_actions": suggest_followup_actions(
                question=prompt_text,
                memories=memories,
                assistant_context=assistant_ctx,
                processing=processing,
            ),
        }

    stored_user_text = display_user_message or prompt_text
    try:
        db_rec = _db()
        try:
            db_rec.add_message(conv_id, "user", stored_user_text, user_id=user_id)
            db_rec.add_message(conv_id, "assistant", answer["response"], memories_used=memories, user_id=user_id)
            db_rec.record_processing_log({
                "input": stored_user_text[:400],
                "memory_type": processing.get("memory_type", "N/A"),
                "memory_scope": processing.get("memory_scope", "N/A"),
                "importance_score": processing.get("importance_score"),
                "persistence_score": processing.get("persistence_score"),
                "usefulness_score": processing.get("usefulness_score"),
                "decision": processing.get("decision", "N/A"),
                "final_score": processing.get("final_score"),
                "threshold": processing.get("threshold"),
                "reason": processing.get("reason", ""),
                "stored": processing.get("stored", False),
                "conversation_id": conv_id,
            })
        finally:
            db_rec.close()
    except Exception:
        pass

    suggested_actions = answer.get("suggested_actions")
    if not isinstance(suggested_actions, list):
        suggested_actions = suggest_followup_actions(
            question=prompt_text,
            memories=memories,
            assistant_context=assistant_ctx,
            processing=processing,
        )

    return {
        "agent": "MASH",
        "response": answer["response"],
        "conversation_id": conv_id,
        "memories_used": [_memory_view(memory) for memory in memories],
        "memory_processing": processing,
        "suggested_actions": suggested_actions,
    }


@app.post("/chat")
def chat(payload: ChatInput) -> dict[str, Any]:
    return _run_chat_pipeline(
        prompt_text=payload.content,
        recent_context=payload.recent_context,
        conversation_id=payload.conversation_id,
        user_id=payload.user_id,
    )


@app.post("/chat/multimodal")
async def chat_multimodal(
    content: str = Form(default=""),
    conversation_id: Optional[str] = Form(default=None),
    user_id: str = Form(default="default_user"),
    relative_paths: str = Form(default="[]"),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    """Accept uploaded images, documents, or folder contents alongside a chat prompt."""
    try:
        parsed_paths = json.loads(relative_paths) if relative_paths else []
        if not isinstance(parsed_paths, list):
            parsed_paths = []
    except Exception:
        parsed_paths = []

    raw_items: list[tuple[str, bytes]] = []
    for idx, uf in enumerate(files[:40]):
        data = await uf.read()
        if len(data) > 10 * 1024 * 1024:
            continue
        rel = str(parsed_paths[idx]) if idx < len(parsed_paths) and parsed_paths[idx] else (uf.filename or f"file_{idx + 1}")
        raw_items.append((rel, data))

    extracted = _extract_uploaded_attachments(raw_items)
    user_prompt = (content or "").strip() or "Please review and summarize the attached files/images."

    manifest = extracted["manifest"]
    file_names = [m["name"] for m in manifest]
    summary_tag = ""
    if manifest:
        if len(manifest) == 1:
            summary_tag = f"[Attached: {file_names[0]}]"
        else:
            summary_tag = f"[Attached {len(manifest)} items: {', '.join(file_names[:4])}{'...' if len(file_names) > 4 else ''}]"

    display_msg = f"{summary_tag}\n{user_prompt}".strip() if summary_tag else user_prompt
    combined_prompt = user_prompt
    if extracted["context_text"]:
        combined_prompt = f"{user_prompt}\n\nAttached Context:\n{extracted['context_text']}"

    result = _run_chat_pipeline(
        prompt_text=combined_prompt,
        recent_context=None,
        conversation_id=conversation_id or None,
        user_id=user_id,
        images=extracted["images"] or None,
        display_user_message=display_msg,
        skip_memory_extraction=True,
    )
    result["attachments"] = manifest
    return result


# ── Voice Endpoints (STT) ─────────────────────────────────────────────────────

@app.post("/voice/transcribe")
async def voice_transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    Transcribe microphone recording using faster-whisper.
    Returns recognized text so the user can review or send it to the chat pipeline.
    """
    content = await file.read()
    if not content or len(content) < 100:
        return {
            "success": False,
            "text": "",
            "error": "No audio data received or recording too short.",
        }

    res = transcribe_audio(content, filename_hint=file.filename or "recording.webm")
    return res


@app.get("/voice/status")
def voice_status() -> dict[str, Any]:
    """Check voice subsystem status: faster-whisper availability."""
    stt_ok, stt_err = is_stt_available()
    return {
        "stt": {
            "available": stt_ok,
            "model": WHISPER_MODEL_SIZE,
            "device": WHISPER_DEVICE,
            "error": stt_err,
        },
    }


@app.post("/memories", status_code=201)
def create_memory(payload: MemoryCreate) -> dict[str, Any]:
    database = _db()
    try:
        is_temp = bool(payload.is_temporary) or payload.memory_type.strip().upper() == "TEMPORARY"
        final_score = round(payload.importance_score * 0.35 + payload.persistence_score * 0.35 + payload.usefulness_score * 0.30, 4)
        doc = {
            "memory_text": payload.content,
            "memory": payload.content,
            "memory_type": payload.memory_type.upper(),
            "category": payload.category,
            "importance_score": payload.importance_score,
            "persistence_score": payload.persistence_score,
            "usefulness_score": payload.usefulness_score,
            "confidence_score": payload.usefulness_score,
            "final_score": final_score,
            "decision": "TEMPORARY" if is_temp else "LONG_TERM",
            "long_term_beneficial": not is_temp,
            "reason": payload.reason,
            "user_id": payload.user_id,
        }
        if is_temp:
            inserted_id = database.insert_temporary_memory(doc)
            doc["_id"] = inserted_id
            return _memory_view(doc)
        else:
            inserted_id = database.insert_analyzed_memory(doc)
            created = database.get_memory_by_id(inserted_id)
            return _memory_view(created) if created else {"id": inserted_id, "content": payload.content, "status": "created"}
    finally:
        database.close()


@app.get("/memories")
def memories(
    type: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    user_id: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=250),
) -> dict[str, Any]:
    database = _db()
    try:
        if type and type.lower() not in {"long_term", "semantic", "episodic", "procedural", "temporary", "other"}:
            raise HTTPException(status_code=422, detail="Unsupported memory type.")

        clean_uid = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None

        if search:
            records = database.get_relevant_memories(search, limit=limit, user_id=clean_uid)
        elif type and type.lower() == "temporary":
            records = database.get_temporary_memories(limit=limit, user_id=clean_uid)
        elif type and type.lower() not in {"long_term", "temporary"}:
            records = database.get_memories_by_type(type, limit, user_id=clean_uid)
        else:
            records = database.get_all_memories(limit, user_id=clean_uid)

        if status and status.lower() != "all":
            records = [r for r in records if (r.get("retention_status") or "").lower() == status.lower()]

        return {"items": [_memory_view(record) for record in records], "count": len(records)}
    finally:
        database.close()


@app.get("/memories/search")
def search_memories(q: str = Query(min_length=1), limit: int = Query(default=8, ge=1, le=50)) -> dict[str, Any]:
    database = _db()
    try:
        records = database.get_relevant_memories(q, limit)
        return {"items": [_memory_view(record) for record in records], "count": len(records)}
    finally:
        database.close()


@app.get("/memories/{memory_id}")
def memory_by_id(memory_id: str) -> dict[str, Any]:
    database = _db()
    try:
        memory = database.get_memory_by_id(memory_id)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found.")
        return _memory_view(memory)
    finally:
        database.close()


@app.put("/memories/{memory_id}")
@app.patch("/memories/{memory_id}")
def update_memory_endpoint(memory_id: str, payload: MemoryUpdate) -> dict[str, Any]:
    database = _db()
    try:
        updates = payload.model_dump(exclude_none=True) if hasattr(payload, "model_dump") else payload.dict(exclude_none=True)
        memory = database.update_memory(memory_id, updates)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found or could not be updated.")
        return _memory_view(memory)
    finally:
        database.close()


@app.get("/memories/{memory_id}/describe")
def describe_memory_endpoint(
    memory_id: str,
    refresh: bool = Query(default=False),
) -> dict[str, Any]:
    database = _db()
    try:
        memory = database.get_memory_by_id(memory_id)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found.")

        cached = str(memory.get("short_description") or "").strip()
        span = database._compute_temporal_span(
            memory.get("created_at"),
            memory.get("event_date"),
            memory.get("event_time"),
        )
        if cached and not refresh:
            return {
                "id": memory_id,
                "description": cached,
                "cached": True,
                "set_ago_label": span["set_ago_label"],
                "time_left_label": span["time_left_label"],
            }

        related_labels: list[str] = []
        topic = ""
        try:
            graph = database.get_graph(limit=120)
            nodes_map = {str(n.get("id")): n for n in graph.get("nodes", [])}
            self_node = nodes_map.get(str(memory_id), {})
            topic = str(self_node.get("topic") or "")
            if self_node:
                span["set_ago_label"] = self_node.get("set_ago_label") or span["set_ago_label"]
                span["time_left_label"] = self_node.get("time_left_label") or span["time_left_label"]
            for edge in graph.get("edges", []):
                s = str(edge.get("source"))
                t = str(edge.get("target"))
                other_id = t if s == str(memory_id) else (s if t == str(memory_id) else "")
                if other_id and other_id in nodes_map:
                    lbl = str(nodes_map[other_id].get("label") or "").strip()
                    if lbl and lbl not in related_labels:
                        related_labels.append(lbl)
                    if len(related_labels) >= 3:
                        break
        except Exception:
            pass

        mem_text = str(memory.get("memory_text") or memory.get("memory") or "").strip()
        desc = generate_memory_description(
            memory_text=mem_text,
            category=str(memory.get("category") or ""),
            memory_type=str(memory.get("memory_type") or ""),
            topic=topic,
            related_labels=related_labels,
        )
        if desc:
            try:
                database.update_memory(memory_id, {"short_description": desc})
            except Exception:
                pass
        return {
            "id": memory_id,
            "description": desc,
            "cached": False,
            "set_ago_label": span["set_ago_label"],
            "time_left_label": span["time_left_label"],
        }
    finally:
        database.close()


@app.delete("/memories/{memory_id}")
def delete_memory_endpoint(memory_id: str) -> dict[str, Any]:
    database = _db()
    try:
        deleted = database.delete_memory(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found or could not be deleted.")
        return {"success": True, "deleted_id": memory_id, "message": "Memory deleted successfully."}
    finally:
        database.close()


@app.post("/memories/bulk-delete")
def bulk_delete_memories_endpoint(payload: MemoryBulkDelete) -> dict[str, Any]:
    database = _db()
    try:
        clean_ids = [str(mid).strip() for mid in payload.ids if str(mid).strip()]
        if hasattr(database, "delete_memories"):
            deleted_count = database.delete_memories(clean_ids)
        else:
            deleted_count = sum(1 for mid in clean_ids if database.delete_memory(mid))
        return {
            "success": True,
            "deleted_count": deleted_count,
            "requested_count": len(clean_ids),
        }
    finally:
        database.close()


@app.get("/memory/graph")
def memory_graph(
    limit: int = Query(default=250, ge=1, le=500),
    user_id: Optional[str] = None,
) -> dict[str, Any]:
    database = _db()
    try:
        clean_uid = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
        return database.get_graph(limit, user_id=clean_uid)
    finally:
        database.close()


@app.get("/memory/{kind}")
def memory_kind(
    kind: str,
    limit: int = Query(default=100, ge=1, le=250),
    user_id: Optional[str] = None,
) -> dict[str, Any]:
    if kind.lower() not in {"episodic", "semantic", "temporary", "procedural"}:
        raise HTTPException(status_code=404, detail="Unknown memory category.")
    return memories(type=kind, user_id=user_id, limit=limit)


@app.get("/conversations")
def list_conversations(user_id: str = "default_user", limit: int = Query(default=50, ge=1, le=100)) -> dict[str, Any]:
    database = _db()
    try:
        items = database.get_conversations(user_id=user_id, limit=limit)
        return {"items": items, "count": len(items)}
    finally:
        database.close()


@app.post("/conversations")
def create_conversation_endpoint(payload: ConversationCreate) -> dict[str, Any]:
    database = _db()
    try:
        cid = database.create_conversation(title=payload.title, user_id=payload.user_id)
        return {"conversation_id": cid, "title": payload.title, "user_id": payload.user_id}
    finally:
        database.close()


@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(conversation_id: str, limit: int = Query(default=100, ge=1, le=250)) -> dict[str, Any]:
    database = _db()
    try:
        msgs = database.get_messages(conversation_id, limit=limit)
        return {"items": msgs, "count": len(msgs)}
    finally:
        database.close()


@app.patch("/conversations/{conversation_id}")
@app.put("/conversations/{conversation_id}")
def rename_conversation_endpoint(conversation_id: str, payload: ConversationUpdate) -> dict[str, Any]:
    database = _db()
    try:
        updated = database.update_conversation_title(conversation_id, payload.title)
        if not updated:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"success": True, "conversation": updated}
    finally:
        database.close()


@app.delete("/conversations/{conversation_id}")
def delete_conversation_endpoint(conversation_id: str) -> dict[str, Any]:
    database = _db()
    try:
        deleted = database.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"success": True, "deleted_id": conversation_id}
    finally:
        database.close()


@app.get("/assistant/briefing")
def assistant_briefing(
    user_id: str = "default_user",
    display_name: Optional[str] = None,
) -> dict[str, Any]:
    """Return personalized, time-aware home briefing grounded in user profile and upcoming reminders."""
    database = _db()
    try:
        raw_ctx = database.get_assistant_context(user_id=user_id) if hasattr(database, "get_assistant_context") else {}
        ctx = raw_ctx if isinstance(raw_ctx, dict) else {}
    finally:
        database.close()

    time_ctx = ctx.get("time_context") or get_local_time_context()
    resolved_name = (display_name or "").strip() or ctx.get("user_name")
    if resolved_name and resolved_name.lower() == "guest":
        resolved_name = None

    if resolved_name:
        greeting_options = [
            f"Welcome back, {resolved_name}",
            f"Hey {resolved_name} — what are we tackling?",
            f"Ready when you are, {resolved_name}",
            f"Good to see you, {resolved_name}",
            f"What's on your mind, {resolved_name}?",
            f"Hi {resolved_name} — how can I assist?",
        ]
    else:
        greeting_options = [
            "Welcome back — how can I help?",
            "What are we working on today?",
            "Ready when you are.",
            "What's on your mind?",
            "How can I assist you?",
        ]
    greeting = random.choice(greeting_options)

    upcoming = ctx.get("upcoming_events") or []
    profile_facts = ctx.get("profile_facts") or []

    if upcoming:
        top = upcoming[0]
        badge = top.get("timing_badge") or "Upcoming"
        ev_text = top.get("memory_text") or ""
        headline = f"{badge}: {ev_text}"
        subtitle = "I have your schedule and profile in mind — ask anything or use a quick option below."
    elif profile_facts:
        headline = ""
        subtitle = "I remember your profile, preferences, and goals. What would you like to focus on?"
    else:
        headline = ""
        subtitle = "Tell me about your schedule, goals, or preferences — I'll keep track and help you stay prepared."

    ctx_for_actions = {**ctx, "user_name": resolved_name}
    suggested_options = suggest_followup_actions(assistant_context=ctx_for_actions)

    return {
        "greeting": greeting,
        "greeting_options": greeting_options,
        "headline": headline,
        "subtitle": subtitle,
        "time_context": time_ctx,
        "user_name": resolved_name,
        "upcoming_events": upcoming,
        "profile_facts": profile_facts,
        "suggested_options": suggested_options,
    }


@app.get("/processing/logs")
def get_processing_audit_logs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    database = _db()
    try:
        logs = database.get_processing_logs(limit=limit)
        return {"items": logs, "count": len(logs)}
    finally:
        database.close()


@app.get("/projects")
def projects() -> dict[str, Any]:
    database = _db()
    try:
        records = database.get_collection_documents("projects")
        return {"items": records, "count": len(records)}
    finally:
        database.close()


@app.post("/projects", status_code=201)
def create_project(payload: DocumentCreate) -> dict[str, Any]:
    database = _db()
    try:
        data = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
        pid = database.insert_collection_document("projects", data)
        return {"id": pid, "status": "created", "collection": "projects", **data}
    finally:
        database.close()


@app.get("/documents")
def documents() -> dict[str, Any]:
    database = _db()
    try:
        records = database.get_collection_documents("documents")
        return {"items": records, "count": len(records)}
    finally:
        database.close()


@app.post("/documents", status_code=201)
def create_document(payload: DocumentCreate) -> dict[str, Any]:
    database = _db()
    try:
        data = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
        did = database.insert_collection_document("documents", data)
        return {"id": did, "status": "created", "collection": "documents", **data}
    finally:
        database.close()


@app.get("/analytics")
def analytics(user_id: Optional[str] = None) -> dict[str, Any]:
    database = _db()
    try:
        clean_uid = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
        return database.get_memory_statistics(user_id=clean_uid)
    finally:
        database.close()


static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static_root")

