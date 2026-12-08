"""Streamlit interface for the real Baby Agentic Memory System.

The UI intentionally calls the existing pipeline and MongoDB abstraction; it
does not keep demo memories or reimplement scoring/classification.
"""
from __future__ import annotations

import re
import socket
import threading
import time
from datetime import datetime, timezone
import base64
from pathlib import Path
from typing import Any, Callable

import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from ai.ollama_client import check_ollama_connection, generate_baby_response
from database.mongodb import MemoryDatabase, check_mongodb_connection, is_local_fallback_enabled
from main import process_input
import streamlit.components.v1 as components
from bubble_graph import get_bubble_rope_html
from alexa_orb_component import get_alexa_orb_html

# Ensure the FastAPI backend is running on port 8000 so the Modern Studio is always live
def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def _ensure_api_running():
    if not _is_port_in_use(8000):
        try:
            import uvicorn
            from api import app as fastapi_app
            server_thread = threading.Thread(
                target=uvicorn.run,
                args=(fastapi_app,),
                kwargs={"host": "127.0.0.1", "port": 8000, "log_level": "warning"},
                daemon=True
            )
            server_thread.start()
            time.sleep(0.8)
        except Exception:
            pass

_ensure_api_running()

st.set_page_config(
    page_title="MASH • Modern AI Memory Studio",
    page_icon="🟣",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Check if legacy view requested via ?legacy=true
query_params = st.query_params
show_legacy = query_params.get("legacy", "false").lower() in ("true", "1")

if not show_legacy:
    # Completely replace default Streamlit dashboard chrome with the Modern AI Memory Studio matching target UI
    st.markdown("""<style>
        header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"], footer, #MainMenu {
            display: none !important;
        }
        .stApp {
            background: #050711 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }
        .main .block-container {
            padding: 0 !important;
            margin: 0 !important;
            max-width: 100vw !important;
            width: 100vw !important;
            height: 100vh !important;
            overflow: hidden !important;
        }
        iframe {
            border: none !important;
            width: 100vw !important;
            height: 100vh !important;
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            bottom: 0 !important;
            z-index: 999999 !important;
        }
    </style>""", unsafe_allow_html=True)

    components.iframe("http://127.0.0.1:8000/?v=24", height=1000, scrolling=False)
    st.stop()

# ---------------------------------------------------------------------------
# Legacy Fallback Streamlit Components (Preserved for backwards-compatibility)
# ---------------------------------------------------------------------------
def _run_db(operation: Callable[[MemoryDatabase], Any]) -> Any:
    database = MemoryDatabase()
    try:
        database.connect()
        return operation(database)
    finally:
        database.close()


def _memory_content(memory: dict[str, Any]) -> str:
    return str(memory.get("memory_text") or memory.get("memory") or "")


def _id(memory: dict[str, Any]) -> str:
    return str(memory.get("_id") or memory.get("id") or "")


def _record_log(content: str, result: dict[str, Any]) -> None:
    st.session_state.processing_logs.insert(0, {
        "timestamp": datetime.now(timezone.utc).isoformat(), "input": content,
        "memory_type": result.get("memory_type", "N/A"),
        "memory_scope": result.get("memory_scope", "N/A"),
        "importance": result.get("importance_score"), "persistence": result.get("persistence_score"),
        "usefulness": result.get("usefulness_score"), "final_score": result.get("final_score"),
        "threshold": result.get("threshold"), "decision": result.get("decision", "NOT ANALYZED"),
        "storage": result.get("mongodb_status", "NOT ATTEMPTED"), "reason": result.get("reason", ""),
    })


if "processing_logs" not in st.session_state:
    st.session_state.processing_logs = []
if "temporary_context" not in st.session_state:
    st.session_state.temporary_context = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "session_memories" not in st.session_state:
    st.session_state.session_memories = []


def _search_session_memories(query: str, limit: int = 8) -> list[dict[str, Any]]:
    words = [w.casefold() for w in re.findall(r"\b\w+\b", query) if len(w) > 2]
    stopwords = {"what", "where", "when", "how", "who", "which", "the", "are", "you", "tell", "about", "your", "my"}
    keywords = [w for w in words if w not in stopwords]
    matched = []
    for mem in reversed(st.session_state.session_memories):
        text = _memory_content(mem).casefold()
        if any(kw in text for kw in keywords) or not keywords:
            matched.append(mem)
        if len(matched) >= limit:
            break
    if not matched:
        matched = list(reversed(st.session_state.session_memories))[:limit]
    return matched

with st.sidebar:
    st.markdown("## 🟣 MASH")
    st.caption("AGENTIC MEMORY SYSTEM")
    page = st.radio("Navigate", ["AI Agent", "Memory Graph", "Long-Term Memory", "Semantic Memory", "Episodic Memory", "Temporary Memory", "Projects", "Documents", "Analytics", "Processing Logs", "Settings"], label_visibility="collapsed")
    st.divider()
    health_ollama, health_mongo = check_ollama_connection(), check_mongodb_connection()
    db_ready = health_mongo["connected"] or is_local_fallback_enabled(health_mongo.get("uri"))
    mongo_badge = "CONNECTED" if health_mongo["connected"] else ("LOCAL VAULT" if db_ready else "DISCONNECTED")
    st.markdown(f"Ollama: <span class={'status-ok' if health_ollama['connected'] and health_ollama['model_found'] else 'status-bad'}>{'CONNECTED' if health_ollama['connected'] and health_ollama['model_found'] else 'DISCONNECTED'}</span>", unsafe_allow_html=True)
    st.markdown(f"MongoDB: <span class={'status-ok' if db_ready else 'status-bad'}>{mongo_badge}</span>", unsafe_allow_html=True)


def show_memories(memory_type: str | None, title: str) -> None:
    st.title(title)
    records = []
    if db_ready:
        try:
            records = _run_db(lambda db: db.get_memories_by_type(memory_type, 250) if memory_type else db.get_all_memories(250))
            st.caption(f"{len(records)} persistent record(s)")
        except Exception:
            records = [m for m in st.session_state.session_memories if not memory_type or m.get("memory_type") == memory_type]
            st.caption(f"{len(records)} session memory record(s)")
    else:
        st.info("💡 Database is offline. Displaying memories retained during the current session:")
        records = [m for m in st.session_state.session_memories if not memory_type or m.get("memory_type") == memory_type]
        st.caption(f"{len(records)} session record(s)")

    query = st.text_input("Search memories", key=f"search_{memory_type or 'all'}").casefold().strip()
    records = [m for m in records if not query or query in _memory_content(m).casefold()]
    if not records:
        st.info("No memories match this view.")
        return
    for memory in records:
        with st.expander(f"{memory.get('memory_type', 'MEMORY')} · {_memory_content(memory)[:90]}"):
            st.write(_memory_content(memory))
            st.json({key: value for key, value in memory.items() if key not in {"memory", "memory_text", "normalized_text"}}, expanded=False)


def _show_collections(collection_name: str, title: str) -> None:
    st.title(title)
    with st.form(f"add_{collection_name}"):
        doc_title = st.text_input("Title")
        doc_category = st.text_input("Category", value="general")
        doc_content = st.text_area("Content")
        if st.form_submit_button(f"Add to {title}") and doc_title.strip():
            if db_ready:
                _run_db(lambda db: db.insert_collection_document(collection_name, {
                    "title": doc_title.strip(),
                    "category": doc_category.strip() or "general",
                    "content": doc_content.strip(),
                }))
                st.success("Saved to database.")
                st.rerun()
            else:
                st.warning("Database is disconnected.")

    items = _run_db(lambda db: db.get_collection_documents(collection_name, 100)) if db_ready else []
    if not items:
        st.info(f"No records in {title}.")
        return
    for item in items:
        with st.expander(f"{item.get('title', 'Untitled')} · {item.get('category', 'general')}"):
            st.write(item.get("content", ""))


if page == "AI Agent":
    st.title("MASH • AI Memory Agent")
    components.html(get_alexa_orb_html("idle"), height=280)
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Message MASH..."):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        processing = process_input(prompt)
        _record_log(prompt, processing)
        if not processing.get("stored"):
            st.session_state.session_memories.append({
                "memory_text": prompt,
                "memory_type": processing.get("memory_type", "TEMPORARY"),
                "final_score": processing.get("final_score"),
                "decision": processing.get("decision", "TEMPORARY"),
            })

        memories = []
        if db_ready:
            try:
                memories = _run_db(lambda db: db.get_relevant_memories(prompt, limit=8))
            except Exception:
                memories = _search_session_memories(prompt, limit=8)
        else:
            memories = _search_session_memories(prompt, limit=8)

        answer = generate_baby_response(prompt, memories, memory_processing=processing)
        reply = answer.get("response") or processing.get("reason", "Processed.")
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.write(reply)
            st.caption(f"Type: {processing.get('memory_type', 'N/A')} | Decision: {processing.get('decision', 'N/A')} | Score: {processing.get('final_score')}")
elif page == "Memory Graph":
    st.title("Dynamic Memory Graph")
    graph = _run_db(lambda db: db.get_graph(250)) if db_ready else {"nodes": [], "edges": []}
    if not graph.get("nodes"):
        st.info("No graph nodes stored yet. Chat with MASH to populate your memory graph.")
    components.html(get_bubble_rope_html(graph.get("nodes", []), graph.get("edges", [])), height=660)
elif page == "Long-Term Memory":
    show_memories(None, "Long-Term Memory")
elif page == "Semantic Memory":
    show_memories("SEMANTIC", "Semantic Memory")
elif page == "Episodic Memory":
    show_memories("EPISODIC", "Episodic Memory")
elif page == "Temporary Memory":
    st.title("Temporary Memory")
    temp_records = _run_db(lambda db: db.get_temporary_memories(250)) if db_ready else st.session_state.temporary_context
    if not temp_records:
        st.info("No active temporary memories.")
    for item in temp_records:
        with st.expander(_memory_content(item)[:90] or "Temporary Memory"):
            st.write(_memory_content(item))
            st.json(item, expanded=False)
elif page == "Projects":
    _show_collections("projects", "Projects")
elif page == "Documents":
    _show_collections("documents", "Documents")
elif page == "Analytics":
    st.title("Memory Analytics")
    if db_ready:
        stats = _run_db(lambda db: db.get_memory_statistics())
        cols = st.columns(4)
        cols[0].metric("Long-Term", stats.get("total_memories", 0))
        cols[1].metric("Semantic", stats.get("semantic", 0))
        cols[2].metric("Episodic", stats.get("episodic", 0))
        cols[3].metric("Procedural", stats.get("procedural", 0))
        st.json(stats)
    else:
        st.info("Database is disconnected.")
elif page == "Processing Logs":
    st.title("Processing Logs")
    logs = _run_db(lambda db: db.get_processing_logs(100)) if db_ready else st.session_state.processing_logs
    if not logs:
        st.info("No processing logs recorded yet.")
    else:
        st.dataframe(logs, use_container_width=True)
elif page == "Settings":
    st.title("System Settings")
    st.json({
        "ollama": health_ollama,
        "mongodb": health_mongo,
        "modern_studio_url": "http://127.0.0.1:8000",
        "legacy_streamlit_url": "http://localhost:8501/?legacy=true",
    })
