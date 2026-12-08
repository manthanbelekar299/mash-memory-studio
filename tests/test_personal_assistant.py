"""Unit tests for time-aware personal assistant context, briefing, and ChatGPT-style titling."""

from datetime import datetime, timezone
import os
import sys
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ai.ollama_client import (
    extract_temporal_metadata,
    generate_baby_response,
    generate_conversation_title,
    suggest_followup_actions,
)
from api import app
from database.mongodb import MemoryDatabase

client = TestClient(app)


class TestTemporalAndTitling:

    def test_extract_temporal_tomorrow_handles_typo(self):
        ref = datetime(2026, 12, 3, 13, 25, tzinfo=timezone.utc)
        meta = extract_temporal_metadata("i have an exam tommorw at 9 am", now=ref)
        assert meta["event_date"] == "2026-12-04"
        assert meta["event_label"] == "tomorrow"
        assert meta["event_time"] == "9:00 AM"
        assert meta["is_time_sensitive"] is True

    def test_generate_conversation_title_concise_chatgpt_style(self):
        assert generate_conversation_title("hi") == "New Conversation"
        assert generate_conversation_title("yo") == "New Conversation"
        assert generate_conversation_title("i have an exam tommorw") == "Exam Prep"
        assert generate_conversation_title("my name is manthan") == "Manthan"
        assert generate_conversation_title("do you know my name ?") == "Profile Recall"
        assert generate_conversation_title("i like chicken momos") == "Chicken Momos"
        assert len(generate_conversation_title("i wanna learn about phtosynthesis").split()) <= 2

    def test_suggest_followup_actions_for_exam(self):
        actions = suggest_followup_actions(question="I have an exam tomorrow")
        labels = [a["label"].lower() for a in actions]
        assert any("review" in lbl for lbl in labels)
        assert any("docs" in lbl or "leaving" in lbl for lbl in labels)


class TestPersonalAssistantResponse:

    @patch("ai.ollama_client._get_client")
    def test_generate_response_injects_time_profile_events_and_history(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.return_value = {
            "message": {
                "content": "Got it, Manthan — I'll keep tomorrow's exam in mind. Want to do a quick review or check the documents you need before leaving?"
            }
        }
        mock_get_client.return_value = mock_client

        history = [
            {"role": "user", "content": "Hi MASH"},
            {"role": "assistant", "content": "Hi Manthan! How can I help?"},
        ]
        assistant_ctx = {
            "time_context": {
                "date": "2026-12-03",
                "weekday": "Thursday",
                "day_period": "afternoon",
                "readable": "Thursday, December 3, 2026 at 1:25 PM",
            },
            "user_name": "Manthan",
            "profile_facts": [{"memory_text": "User's name is Manthan"}],
            "upcoming_events": [
                {"memory_text": "User has an exam", "timing_badge": "TOMORROW", "event_date": "2026-12-04"}
            ],
        }

        res = generate_baby_response(
            "I have an exam tomorrow",
            memories=[],
            history=history,
            assistant_context=assistant_ctx,
        )
        assert res["success"] is True
        assert res["suggested_actions"]

        sent_messages = mock_client.chat.call_args.kwargs["messages"]
        assert sent_messages[0]["role"] == "system"
        assert "2026-12-03" in sent_messages[0]["content"]
        assert "Manthan" in sent_messages[0]["content"]
        assert "TOMORROW" in sent_messages[0]["content"]
        assert any(m["role"] == "assistant" and "Hi Manthan!" in m["content"] for m in sent_messages)


class TestAssistantDatabaseContextAndAPI:

    def test_get_assistant_context_separates_profile_and_upcoming_events(self):
        db = MemoryDatabase()
        mock_col = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value = mock_cursor
        mock_cursor.limit.return_value = [
            {
                "_id": "m1",
                "memory_text": "User's name is Manthan",
                "memory_type": "SEMANTIC",
                "category": "personal_identity",
                "created_at": "2026-12-02T10:00:00+00:00",
            },
            {
                "_id": "m2",
                "memory_text": "User has an exam tomorrow",
                "memory_type": "EPISODIC",
                "category": "upcoming_event",
                "is_intention": True,
                "created_at": "2026-12-03T09:00:00+00:00",
            },
        ]
        mock_col.find.return_value = mock_cursor
        db._collection = mock_col

        ctx = db.get_assistant_context(
            user_id="default_user",
            now=datetime(2026, 12, 3, 13, 30, tzinfo=timezone.utc),
        )
        assert ctx["user_name"] == "Manthan"
        assert len(ctx["upcoming_events"]) == 1
        assert ctx["upcoming_events"][0]["timing_badge"] == "TOMORROW"
        assert ctx["upcoming_events"][0]["event_date"] == "2026-12-04"
        assert any("Manthan" in p["memory_text"] for p in ctx["profile_facts"])

    @patch("api._db")
    def test_assistant_briefing_and_rename_endpoints(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.get_assistant_context.return_value = {
            "time_context": {
                "date": "2026-12-03",
                "short_date": "Thu, Dec 3",
                "time_12h": "1:30 PM",
                "day_period": "afternoon",
            },
            "user_name": "Manthan",
            "profile_facts": [{"memory_text": "User's name is Manthan"}],
            "upcoming_events": [
                {"memory_text": "User has an exam", "timing_badge": "TOMORROW", "event_date": "2026-12-04"}
            ],
        }
        mock_db.update_conversation_title.return_value = {"_id": "c1", "title": "Renamed Topic"}
        mock_get_db.return_value = mock_db

        res = client.get("/assistant/briefing?user_id=default_user")
        assert res.status_code == 200
        body = res.json()
        assert "Manthan" in body["greeting"]
        assert len(body.get("greeting_options", [])) >= 4
        assert len(body["upcoming_events"]) == 1
        assert any("review" in opt["label"].lower() for opt in body["suggested_options"])

        rename_res = client.patch("/conversations/c1", json={"title": "Renamed Topic"})
        assert rename_res.status_code == 200
        assert rename_res.json()["conversation"]["title"] == "Renamed Topic"

    @patch("api._db")
    def test_bulk_delete_memories_endpoint(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.delete_memories.return_value = 3
        mock_get_db.return_value = mock_db

        res = client.post("/memories/bulk-delete", json={"ids": ["m1", "m2", "m3"]})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["deleted_count"] == 3
        mock_db.delete_memories.assert_called_once_with(["m1", "m2", "m3"])


class TestModelConfigurationEndpoints:

    @patch("api.check_ollama_connection")
    def test_list_models_endpoint(self, mock_check):
        mock_check.return_value = {
            "connected": True,
            "model_found": True,
            "model_used": "llama3.2:latest",
            "available_models": ["llama3.2:latest", "gemma4:12b"],
            "error": "",
        }
        res = client.get("/models")
        assert res.status_code == 200
        data = res.json()
        assert data["active_model"] == "llama3.2:latest"
        assert "gemma4:12b" in data["available_models"]

    @patch("api.check_ollama_connection")
    @patch("api.set_active_model")
    def test_select_model_endpoint(self, mock_set, mock_check):
        mock_set.return_value = "gemma4:12b"
        mock_check.return_value = {
            "connected": True,
            "model_found": True,
            "model_used": "gemma4:12b",
            "available_models": ["llama3.2:latest", "gemma4:12b"],
            "error": "",
        }
        res = client.post("/models/select", json={"model": "gemma4:12b"})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["active_model"] == "gemma4:12b"
        mock_set.assert_called_once_with("gemma4:12b")


class TestGreetingGuardFastPathAndMultimodal:

    def test_sanitize_time_greeting_fixes_night_hallucination(self):
        from ai.ollama_client import _sanitize_time_greeting
        assert "Good evening" in _sanitize_time_greeting("Good morning, Manthan!", "night")
        assert "good evening" in _sanitize_time_greeting("Hi! good afternoon today.", "evening")

    def test_should_skip_memory_extraction_logic(self):
        from api import _should_skip_memory_extraction
        assert _should_skip_memory_extraction("hi") is True
        assert _should_skip_memory_extraction("what time is it?") is True
        assert _should_skip_memory_extraction("explain photosynthesis") is True
        assert _should_skip_memory_extraction("My name is Manthan") is False
        assert _should_skip_memory_extraction("I have an exam tomorrow") is False

    @patch("api.generate_baby_response")
    @patch("api._db")
    def test_multimodal_endpoint_files_images_and_folder_paths(self, mock_get_db, mock_gen):
        import io, json
        from PIL import Image

        mock_db = MagicMock()
        mock_db.create_conversation.return_value = "conv_mm_1"
        mock_db.get_relevant_memories.return_value = []
        mock_db.get_messages.return_value = []
        mock_get_db.return_value = mock_db
        mock_gen.return_value = {"success": True, "response": "Reviewed your folder notes and image.", "suggested_actions": []}

        buf = io.BytesIO()
        Image.new("RGB", (20, 20), (10, 20, 30)).save(buf, format="PNG")
        buf.seek(0)

        res = client.post(
            "/chat/multimodal",
            data={
                "content": "Summarize these files",
                "user_id": "Manthan",
                "relative_paths": json.dumps(["notes/readme.txt", "notes/chart.png"]),
            },
            files=[
                ("files", ("readme.txt", b"Important study notes for physics", "text/plain")),
                ("files", ("chart.png", buf.getvalue(), "image/png")),
            ],
        )
        assert res.status_code == 200
        body = res.json()
        assert body["conversation_id"] == "conv_mm_1"
        assert len(body["attachments"]) == 2
        assert mock_gen.call_args.kwargs["images"]
        assert "Important study notes for physics" in mock_gen.call_args.args[0]


class TestPreferencesVsTodoAndSemanticGraphClustering:

    def test_validate_single_candidate_keeps_favorites_out_of_intentions(self):
        from ai.ollama_client import _validate_single_candidate

        res_anime, reason_anime = _validate_single_candidate({
            "candidate_text": "User's favorite anime is Naruto",
            "memory_type": "EPISODIC",
            "category": "goal",
            "is_intention": True,
        })
        assert res_anime is not None, reason_anime
        assert res_anime["memory_type"] == "SEMANTIC"
        assert res_anime["is_intention"] is False
        assert res_anime["category"] == "preferences"

        res_char, reason_char = _validate_single_candidate({
            "candidate_text": "My favorite character is Itachi",
            "memory_type": "INTENTION",
            "category": "task",
            "is_intention": True,
        })
        assert res_char is not None, reason_char
        assert res_char["memory_type"] == "SEMANTIC"
        assert res_char["is_intention"] is False
        assert res_char["category"] == "preferences"

    def test_assistant_context_routes_favorites_to_profile_not_todo(self):
        db = MemoryDatabase()
        mock_col = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value = mock_cursor
        mock_cursor.limit.return_value = [
            {
                "_id": "m1",
                "user_id": "Manthan",
                "memory_text": "My favorite character is Gojo",
                "memory_type": "SEMANTIC",
                "category": "goal",
                "is_intention": True,
                "created_at": "2026-12-07T10:00:00+00:00",
            },
            {
                "_id": "m2",
                "user_id": "Manthan",
                "memory_text": "My favorite anime is Jujutsu Kaisen",
                "memory_type": "EPISODIC",
                "category": "goal",
                "is_intention": True,
                "created_at": "2026-12-07T10:01:00+00:00",
            },
            {
                "_id": "m3",
                "user_id": "Manthan",
                "memory_text": "I have an exam tomorrow",
                "memory_type": "INTENTION",
                "category": "exam",
                "is_intention": True,
                "created_at": "2026-12-07T10:02:00+00:00",
            },
        ]
        mock_col.find.return_value = mock_cursor
        db._collection = mock_col

        ctx = db.get_assistant_context(
            "Manthan",
            now=datetime(2026, 12, 7, 13, 30, tzinfo=timezone.utc),
        )
        upcoming_texts = [e["memory_text"] for e in ctx["upcoming_events"]]
        profile_texts = [p["memory_text"] for p in ctx["profile_facts"]]

        assert "I have an exam tomorrow" in upcoming_texts
        assert "My favorite character is Gojo" not in upcoming_texts
        assert "My favorite anime is Jujutsu Kaisen" not in upcoming_texts
        assert "My favorite character is Gojo" in profile_texts
        assert "My favorite anime is Jujutsu Kaisen" in profile_texts

    def test_get_graph_clusters_similar_topics_and_separates_unrelated(self):
        db = MemoryDatabase()
        db._collection = MagicMock()
        db._temporary_collection = None
        db._relationships_collection = None
        db._client = None
        db.get_all_memories = MagicMock(return_value=[
            {
                "_id": "m_anime",
                "memory_text": "User's favorite anime is Naruto",
                "memory_type": "SEMANTIC",
                "category": "preferences",
            },
            {
                "_id": "m_char",
                "memory_text": "User's favorite character is Itachi",
                "memory_type": "SEMANTIC",
                "category": "preferences",
            },
            {
                "_id": "m_food",
                "memory_text": "User likes chicken momos",
                "memory_type": "SEMANTIC",
                "category": "preferences",
            },
        ])

        graph = db.get_graph(limit=50)
        nodes_by_id = {n["id"]: n for n in graph["nodes"]}

        assert nodes_by_id["m_anime"]["topic"] == "Anime & Media"
        assert nodes_by_id["m_char"]["topic"] == "Anime & Media"
        assert nodes_by_id["m_food"]["topic"] == "Food & Dining"

        edge_pairs = {frozenset((e["source"], e["target"])) for e in graph["edges"]}
        assert frozenset(("m_anime", "m_char")) in edge_pairs
        assert frozenset(("m_anime", "m_food")) not in edge_pairs
        assert frozenset(("m_char", "m_food")) not in edge_pairs


class TestMemoryEditAndNodeDescription:

    @patch("api._db")
    def test_put_and_patch_memory_update_type_text_and_category(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.update_memory.return_value = {
            "_id": "m_edit_1",
            "memory_text": "User's favorite anime is One Piece",
            "memory_type": "SEMANTIC",
            "category": "anime",
            "importance_score": 0.9,
            "final_score": 0.88,
            "short_description": "",
        }
        mock_get_db.return_value = mock_db

        res = client.put(
            "/memories/m_edit_1",
            json={
                "memory_text": "User's favorite anime is One Piece",
                "memory_type": "SEMANTIC",
                "category": "anime",
                "importance_score": 0.9,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["content"] == "User's favorite anime is One Piece"
        assert body["memory_type"] == "semantic"
        assert body["category"] == "anime"
        assert mock_db.update_memory.call_args.args[1]["memory_type"] == "SEMANTIC"

        res_patch = client.patch(
            "/memories/m_edit_1",
            json={"memory_text": "User's favorite anime is One Piece"},
        )
        assert res_patch.status_code == 200

    @patch("api.generate_memory_description")
    @patch("api._db")
    def test_describe_memory_generates_caches_and_returns_short_description(self, mock_get_db, mock_desc):
        mock_db = MagicMock()
        mock_db.get_memory_by_id.return_value = {
            "_id": "m_itachi",
            "memory_text": "User's favorite character is Itachi",
            "memory_type": "SEMANTIC",
            "category": "preferences",
            "short_description": "",
        }
        mock_db.get_graph.return_value = {
            "nodes": [
                {"id": "m_itachi", "label": "User's favorite character is Itachi", "topic": "Anime & Media"},
                {"id": "m_naruto", "label": "User's favorite anime is Naruto", "topic": "Anime & Media"},
            ],
            "edges": [{"source": "m_itachi", "target": "m_naruto", "relationship": "anime_media"}],
        }
        mock_get_db.return_value = mock_db
        mock_desc.return_value = (
            "Itachi Uchiha is a major character from the Naruto anime series, "
            "saved here as one of your Anime & Media favorites."
        )

        res = client.get("/memories/m_itachi/describe")
        assert res.status_code == 200
        data = res.json()
        assert data["cached"] is False
        assert "Itachi Uchiha" in data["description"]
        mock_db.update_memory.assert_called_once_with(
            "m_itachi",
            {"short_description": data["description"]},
        )

        # Second call with cached description skips regeneration
        mock_db.get_memory_by_id.return_value["short_description"] = data["description"]
        res_cached = client.get("/memories/m_itachi/describe")
        assert res_cached.status_code == 200
        assert res_cached.json()["cached"] is True
        assert mock_desc.call_count == 1

    def test_misspelled_favromomos_never_enters_todo(self):
        from ai.ollama_client import _validate_single_candidate

        cand, reason = _validate_single_candidate({
            "candidate_text": "my favromomos is chicken momos",
            "memory_type": "EPISODIC",
            "category": "upcoming_event",
            "is_intention": True,
        })
        assert cand is not None, reason
        assert cand["memory_type"] == "SEMANTIC"
        assert cand["is_intention"] is False
        assert cand["category"] == "preferences"

        db = MemoryDatabase()
        mock_col = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value = mock_cursor
        mock_cursor.limit.return_value = [
            {
                "_id": "m_favro",
                "user_id": "Manthan",
                "memory_text": "my favromomos",
                "memory_type": "EPISODIC",
                "category": "upcoming_event",
                "is_intention": True,
                "created_at": "2026-12-07T10:00:00+00:00",
            },
            {
                "_id": "m_todo_manual",
                "user_id": "Manthan",
                "memory_text": "Buy notebooks",
                "memory_type": "EPISODIC",
                "category": "todo",
                "is_intention": True,
                "created_at": "2026-12-07T10:01:00+00:00",
            },
        ]
        mock_col.find.return_value = mock_cursor
        db._collection = mock_col

        ctx = db.get_assistant_context(
            "Manthan",
            now=datetime(2026, 12, 7, 13, 30, tzinfo=timezone.utc),
        )
        upcoming_texts = [e["memory_text"] for e in ctx["upcoming_events"]]
        profile_texts = [p["memory_text"] for p in ctx["profile_facts"]]
        assert "my favromomos" not in upcoming_texts
        assert "my favromomos" in profile_texts
        assert "Buy notebooks" in upcoming_texts

    def test_temporal_span_computes_set_ago_and_24hrs_left(self):
        db = MemoryDatabase()
        mock_col = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value = mock_cursor
        mock_cursor.limit.return_value = [
            {
                "_id": "m_exam",
                "user_id": "Manthan",
                "memory_text": "I have an exam tomorrow",
                "memory_type": "EPISODIC",
                "category": "upcoming_event",
                "is_intention": True,
                "created_at": "2026-12-07T10:00:00+00:00",
            },
        ]
        mock_col.find.return_value = mock_cursor
        db._collection = mock_col

        ctx = db.get_assistant_context(
            "Manthan",
            now=datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc),
        )
        assert len(ctx["upcoming_events"]) == 1
        ev = ctx["upcoming_events"][0]
        assert ev["set_ago_label"] == "Set just now"
        assert ev["time_left_label"] == "24 hrs left"

        # Verify get_graph handles temporal exam nodes cleanly without NameError
        db._temporary_collection = None
        db._relationships_collection = None
        db._client = None
        db.get_all_memories = MagicMock(return_value=[
            {
                "_id": "m_exam",
                "memory_text": "I have an exam tomorrow",
                "memory_type": "EPISODIC",
                "category": "upcoming_event",
                "created_at": datetime.now().astimezone().isoformat(),
            }
        ])
        graph = db.get_graph(limit=20)
        assert len(graph["nodes"]) == 1
        assert graph["nodes"][0]["event_date"] is not None
        assert graph["nodes"][0]["time_left_label"] != ""

    def test_get_graph_connects_identity_hub_to_clusters(self):
        db = MemoryDatabase()
        db._collection = MagicMock()
        db._temporary_collection = None
        db._relationships_collection = None
        db._client = None
        db.get_all_memories = MagicMock(return_value=[
            {"_id": "m_id", "memory_text": "Manthan", "memory_type": "SEMANTIC", "category": "personal_identity"},
            {"_id": "m_food", "memory_text": "i like chicken momos", "memory_type": "SEMANTIC", "category": "preferences"},
            {"_id": "m_tech", "memory_text": "my fav language is python", "memory_type": "SEMANTIC", "category": "preferences"},
            {"_id": "m_exam1", "memory_text": "i have an exam tomorrow", "memory_type": "EPISODIC", "category": "event"},
            {"_id": "m_exam2", "memory_text": "User is studying for the exam.", "memory_type": "EPISODIC", "category": "upcoming_event"},
        ])

        graph = db.get_graph(limit=50)
        edge_pairs = {frozenset((e["source"], e["target"])) for e in graph["edges"]}
        assert frozenset(("m_exam1", "m_exam2")) in edge_pairs
        assert frozenset(("m_id", "m_food")) in edge_pairs
        assert frozenset(("m_id", "m_tech")) in edge_pairs
        assert frozenset(("m_id", "m_exam1")) in edge_pairs


class TestCloudLLMFallback:

    @patch.dict("os.environ", {"GROQ_API_KEY": "gsk_test_123", "LLM_PROVIDER": "auto"}, clear=False)
    @patch("ai.ollama_client._get_client")
    def test_check_ollama_connection_falls_back_to_groq_when_ollama_offline(self, mock_get_client):
        from ai.ollama_client import check_ollama_connection

        mock_client = MagicMock()
        mock_client.list.side_effect = ConnectionError("Ollama offline")
        mock_get_client.return_value = mock_client

        info = check_ollama_connection()
        assert info["connected"] is True
        assert info["model_found"] is True
        assert info["provider"] == "groq"
        assert "groq:" in info["model_used"]

    @patch.dict("os.environ", {"GROQ_API_KEY": "gsk_test_123", "LLM_PROVIDER": "auto"}, clear=False)
    @patch("ai.ollama_client.requests.post")
    @patch("ai.ollama_client._get_client")
    def test_chat_json_uses_groq_when_ollama_unreachable(self, mock_get_client, mock_post):
        from ai.ollama_client import _chat_json

        mock_client = MagicMock()
        mock_client.chat.side_effect = ConnectionError("Connection refused")
        mock_get_client.return_value = mock_client

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": '{"extracted_memories": []}'}}]
        }
        mock_post.return_value = mock_resp

        res = _chat_json([{"role": "user", "content": "hi"}])
        assert res["provider"] == "groq"
        assert res["message"]["content"] == '{"extracted_memories": []}'
        assert mock_post.call_args.kwargs["json"]["response_format"] == {"type": "json_object"}

    @patch.dict("os.environ", {"GEMINI_API_KEY": "gem_test_456", "GROQ_API_KEY": "", "LLM_PROVIDER": "auto"}, clear=False)
    @patch("ai.ollama_client.requests.post")
    @patch("ai.ollama_client._get_client")
    def test_generate_baby_response_uses_gemini_multimodal_when_ollama_offline(self, mock_get_client, mock_post):
        from ai.ollama_client import generate_baby_response
        from database.mongodb import check_mongodb_connection

        mock_client = MagicMock()
        mock_client.chat.side_effect = ConnectionError("Connection refused")
        mock_get_client.return_value = mock_client

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Hello Manthan! That chart shows physics notes."}]}}]
        }
        mock_post.return_value = mock_resp

        out = generate_baby_response("Describe this image", images=["AAAA"])
        assert out["success"] is True
        assert "physics notes" in out["response"]
        sent_payload = mock_post.call_args.kwargs["json"]
        assert "contents" in sent_payload
        assert sent_payload["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
        assert any(
            any("inlineData" in p for p in c.get("parts", []))
            for c in sent_payload["contents"]
        )

        # Also verify MongoDB URI credentials are masked in /health helper
        sample_pw = "dummy_test_val"
        sample_uri = f"mongodb+srv://testuser:{sample_pw}@cluster.example.invalid/"
        masked = check_mongodb_connection(uri=sample_uri)
        assert sample_pw not in masked["uri"]
        assert "***" in masked["uri"]


class TestAuthAndProviderSwitcher:

    def test_auth_register_login_me_logout_cycle(self, tmp_path):
        from database.local_store import LocalMongoClient

        local_client = LocalMongoClient(db_path=str(tmp_path / "auth_test.db"))
        mock_db = MemoryDatabase()
        mock_db._client = local_client
        mock_db._bind_collections(local_client["test_db"])

        with patch("api._db", return_value=mock_db):
            with patch.object(mock_db, "close", lambda: None):
                reg = client.post("/auth/register", json={
                    "username": "manthan299",
                    "password": "mysecretpassword",
                    "display_name": "Manthan",
                })
                assert reg.status_code == 201
                reg_data = reg.json()
                assert reg_data["success"] is True
                assert reg_data["user"]["username"] == "manthan299"
                assert reg_data["user"]["display_name"] == "Manthan"
                token = reg_data["token"]
                uid = reg_data["user"]["user_id"]
                assert uid.startswith("u_manthan299_")

                # Duplicate username must fail with 409
                dup = client.post("/auth/register", json={
                    "username": "Manthan299",
                    "password": "anotherpassword",
                })
                assert dup.status_code == 409

                # Wrong password must fail with 401
                bad_login = client.post("/auth/login", json={
                    "username": "manthan299",
                    "password": "wrongpassword",
                })
                assert bad_login.status_code == 401

                # Valid login returns fresh session token for same user_id
                good_login = client.post("/auth/login", json={
                    "username": "manthan299",
                    "password": "mysecretpassword",
                })
                assert good_login.status_code == 200
                login_token = good_login.json()["token"]
                assert good_login.json()["user"]["user_id"] == uid

                # /auth/me resolves bearer token
                me = client.get("/auth/me", headers={"Authorization": f"Bearer {login_token}"})
                assert me.status_code == 200
                assert me.json()["authenticated"] is True
                assert me.json()["user"]["username"] == "manthan299"

                # /auth/logout invalidates the token
                out = client.post("/auth/logout", headers={"Authorization": f"Bearer {login_token}"})
                assert out.status_code == 200
                assert out.json()["revoked"] is True

                me_after = client.get("/auth/me", headers={"Authorization": f"Bearer {login_token}"})
                assert me_after.status_code == 200
                assert me_after.json()["authenticated"] is False

                # Original token still valid until logged out
                me_first = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
                assert me_first.json()["authenticated"] is True

    def test_memories_and_graph_isolate_by_user_id(self, tmp_path):
        from database.local_store import LocalMongoClient

        local_client = LocalMongoClient(db_path=str(tmp_path / "iso_test.db"))
        mock_db = MemoryDatabase()
        mock_db._client = local_client
        mock_db._bind_collections(local_client["test_db"])

        mock_db.insert_analyzed_memory({
            "memory_text": "Alice loves watercolor painting",
            "memory_type": "SEMANTIC",
            "long_term_beneficial": True,
            "importance_score": 0.9,
            "persistence_score": 0.9,
            "usefulness_score": 0.9,
            "final_score": 0.9,
            "decision": "LONG_TERM",
            "reason": "Identity preference",
            "user_id": "u_alice",
        })
        mock_db.insert_analyzed_memory({
            "memory_text": "Bob has a GATE exam tomorrow",
            "memory_type": "EPISODIC",
            "long_term_beneficial": True,
            "importance_score": 0.9,
            "persistence_score": 0.9,
            "usefulness_score": 0.9,
            "final_score": 0.9,
            "decision": "LONG_TERM",
            "reason": "Upcoming schedule",
            "user_id": "u_bob",
        })

        with patch("api._db", return_value=mock_db):
            with patch.object(mock_db, "close", lambda: None):
                res_alice = client.get("/memories", params={"user_id": "u_alice"})
                assert res_alice.status_code == 200
                assert res_alice.json()["count"] == 1
                assert "Alice" in res_alice.json()["items"][0]["content"]

                graph_bob = client.get("/memory/graph", params={"user_id": "u_bob"})
                assert graph_bob.status_code == 200
                labels = [n["label"] for n in graph_bob.json()["nodes"]]
                assert len(labels) == 1
                assert "Bob" in labels[0]

                stats_alice = client.get("/analytics", params={"user_id": "u_alice"})
                assert stats_alice.status_code == 200
                assert stats_alice.json()["total_memories"] == 1

    @patch.dict("os.environ", {"GEMINI_API_KEY": "gem_test_key", "LLM_PROVIDER": "auto"}, clear=False)
    @patch("ai.ollama_client._get_client")
    @patch("ai.ollama_client._persist_env_updates")
    def test_models_select_switches_between_ollama_and_gemini(self, _mock_persist, mock_get_client):
        mock_client = MagicMock()
        mock_client.list.return_value = {"models": [{"name": "llama3.2:latest"}, {"name": "qwen2.5:7b"}]}
        mock_get_client.return_value = mock_client

        info_res = client.get("/models")
        assert info_res.status_code == 200
        info = info_res.json()
        assert info["ollama_available"] is True
        assert info["gemini_available"] is True
        assert "llama3.2:latest" in info["ollama_models"]

        # Switch explicitly to Google Gemini
        sw_gem = client.post("/models/select", json={"provider": "gemini", "model": "gemini-2.5-flash"})
        assert sw_gem.status_code == 200
        gem_data = sw_gem.json()
        assert gem_data["active_provider"] == "gemini"
        assert gem_data["configured_provider"] == "gemini"
        assert "gemini-2.5-flash" in gem_data["active_model"]

        # Switch back to Local Ollama on this PC
        sw_oll = client.post("/models/select", json={"provider": "ollama", "model": "llama3.2:latest"})
        assert sw_oll.status_code == 200
        oll_data = sw_oll.json()
        assert oll_data["active_provider"] == "ollama"
        assert oll_data["configured_provider"] == "ollama"
        assert oll_data["active_model"] == "llama3.2:latest"

    @patch.dict("os.environ", {"GROQ_API_KEY": "gsk_test_123", "GROQ_MODEL": "llama-3.3-70b-versatile", "GEMINI_API_KEY": "", "LLM_PROVIDER": "auto"}, clear=False)
    @patch("ai.ollama_client.requests.get")
    @patch("ai.ollama_client.requests.post")
    @patch("ai.ollama_client._get_client")
    def test_groq_404_discovers_available_model_automatically(self, mock_get_client, mock_post, mock_get):
        from ai.ollama_client import _chat_json

        mock_client = MagicMock()
        mock_client.chat.side_effect = ConnectionError("Ollama offline")
        mock_get_client.return_value = mock_client

        err_resp = MagicMock()
        err_resp.status_code = 404
        err_resp.text = '{"error":{"message":"The model `llama-3.3-70b-versatile` does not exist or you do not have access to it."}}'

        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.text = "{}"
        ok_resp.json.return_value = {
            "choices": [{"message": {"content": '{"extracted_memories": []}'}}]
        }
        mock_post.side_effect = [err_resp, ok_resp]

        models_resp = MagicMock()
        models_resp.status_code = 200
        models_resp.json.return_value = {
            "data": [
                {"id": "whisper-large-v3"},
                {"id": "llama-3.1-8b-instant"},
            ]
        }
        mock_get.return_value = models_resp

        res = _chat_json([{"role": "user", "content": "my fav movie is interstellar"}])
        assert res["provider"] == "groq"
        assert res["model"] == "llama-3.1-8b-instant"
        assert os.environ.get("GROQ_MODEL") == "llama-3.1-8b-instant"






