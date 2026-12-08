"""
ai/ollama_client.py
-------------------
Ollama integration for structured memory analysis.

The main memory pipeline asks Ollama to analyze every non-empty user input and
return JSON with:
    memory_type, memory_scope, long_term_beneficial, reason

Only POTENTIAL_LONG_TERM responses may include scoring fields. Python validates
that JSON before any final-score calculation or MongoDB storage happens.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import logging
import os
import re
import time
from typing import Any

import ollama
import requests

logger = logging.getLogger(__name__)

_ORIG_REQUESTS_POST = requests.post
_ORIG_REQUESTS_GET = requests.get
_HTTP_SESSION = requests.Session()
_OLLAMA_OFFLINE_CACHE: dict[str, float] = {}
_OLLAMA_OFFLINE_TTL_SECONDS = 45.0

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_HOST", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
VALID_LLM_PROVIDERS = {"auto", "ollama", "gemini", "groq", "openai"}

VALID_MEMORY_TYPES = {"SEMANTIC", "EPISODIC", "PROCEDURAL", "TEMPORARY", "OTHER"}
VALID_MEMORY_SCOPES = {"TEMPORARY", "POTENTIAL_LONG_TERM"}
REQUIRED_ROUTING_FIELDS = {
    "memory_type",
    "memory_scope",
    "long_term_beneficial",
    "reason",
}
REQUIRED_SCORE_FIELDS = {
    "importance_score",
    "persistence_score",
    "usefulness_score",
}

SYSTEM_MEMORY_ANALYSIS_PROMPT = """\
You are the universal memory analyzer for a Hybrid Agentic Memory System.
Analyze every user statement using semantic understanding. Do not use keyword matching or memorized example phrases.
Your job is to extract, segment, and classify EVERY distinct piece of meaningful information from user statements based on semantic understanding.

Extract atomic memory candidates from the user statement.
- Normalize every candidate into a clean, concise third-person statement with proper spelling/capitalization (never store a bare single word like "Manthan" or raw typo-filled lowercase text; write "User's name is Manthan", "User's favorite language is Python", "User is studying for the GATE exam").
- Support short sentences ("My name is Manthan", "I like cricket", "Nagpur").
- Support compound statements with multiple facts ("I am Manthan, I like cricket, I bought a phone yesterday, and I plan to learn Python") -> split into separate atomic candidates.
- Support long, informal, misspelled, or multilingual statements.
- Recognize:
  1. Personal identity (name, profession, education, skills, languages)
  2. Preferences and habits (food, hobbies, tools, communication style, likes/dislikes)
  3. Locations and relationships (residence, work, family, colleagues)
  4. Events and experiences (past activities, purchases, milestones, decisions)
  5. Future intentions and goals (planned purchases, career goals, learning objectives)
  6. Procedural knowledge (instructions, workflows, technical steps, methods)
  7. Semantic knowledge (facts, project requirements, concepts)
  8. Work and project context (project names, technologies, status, bugs, tasks)
  9. Temporary context (immediate status, transient condition)

Standard Memory Types:
- SEMANTIC: stable facts, user identity, preferences, relationships, project context, durable knowledge.
- EPISODIC: past events, experiences, activities, purchases tied to a time or context.
- PROCEDURAL: reusable instructions, workflows, methods, steps, how-to guides.
- TEMPORARY: transient conditions, momentary context, current session-only remarks.
- OTHER: general questions, chit-chat greetings, commands without lasting information.

For Future Intentions, Scheduled Events, and Deadlines (e.g. plans to buy something, exams tomorrow, appointments, deadlines, trips):
- Set memory_type to EPISODIC.
- Set is_intention to true (do not treat intentions or upcoming events as completed past events).
- Set category to "upcoming_event" if it has a target date/time (e.g. tomorrow, Friday, tonight, next week), or "future_intention" / "goal" for general plans.
- Include "event_date" in ISO YYYY-MM-DD format resolved against the Current Local Date provided in the prompt, and optional "event_time" if mentioned (e.g. "09:00", "morning", "evening").
- Mark upcoming scheduled events (exams, interviews, meetings, deadlines, trips) as POTENTIAL_LONG_TERM with high importance_score (>= 0.85) and usefulness_score (>= 0.90).

Memory Scopes:
- POTENTIAL_LONG_TERM: facts, preferences, events, upcoming deadlines/exams/appointments, intentions, procedures, project context that may be useful in future conversations.
- TEMPORARY: transient remarks, momentary context, general questions.

Scores (only for POTENTIAL_LONG_TERM, between 0.0 and 1.0):
- importance_score: intrinsic value of the information.
- persistence_score: stability and durability over time.
- usefulness_score: future conversation usefulness.

Return valid JSON with an array of "extracted_memories":
{
  "extracted_memories": [
    {
      "candidate_text": "Normalized atomic statement (e.g. User's name is Manthan)",
      "memory_type": "SEMANTIC",
      "category": "personal_identity",
      "sub_type": "identity",
      "memory_scope": "POTENTIAL_LONG_TERM",
      "long_term_beneficial": true,
      "is_intention": false,
      "event_date": "YYYY-MM-DD or null",
      "event_time": "optional time/period or null",
      "importance_score": 0.95,
      "persistence_score": 0.99,
      "usefulness_score": 0.95,
      "reason": "Clear explanation of what this memory represents."
    }
  ]
}
If the input contains no lasting memory (e.g. greetings or questions):
{
  "extracted_memories": [
    {
      "candidate_text": "Input text",
      "memory_type": "OTHER",
      "category": "chit_chat",
      "sub_type": "conversational",
      "memory_scope": "TEMPORARY",
      "long_term_beneficial": false,
      "is_intention": false,
      "reason": "Brief reason."
    }
  ]
}
Return JSON only. Do not include markdown or explanations outside the JSON.
"""


def get_local_time_context(now: datetime | None = None) -> dict[str, Any]:
    """Return local wall-clock metadata for prompts, temporal parsing, and briefings."""
    current = now or datetime.now().astimezone()
    hour = current.hour
    if 5 <= hour < 12:
        day_period = "morning"
    elif 12 <= hour < 17:
        day_period = "afternoon"
    elif 17 <= hour < 22:
        day_period = "evening"
    else:
        day_period = "night"

    return {
        "date": current.strftime("%Y-%m-%d"),
        "weekday": current.strftime("%A"),
        "short_date": current.strftime("%a, %b %d").replace(" 0", " "),
        "time_24h": current.strftime("%H:%M"),
        "time_12h": current.strftime("%I:%M %p").lstrip("0"),
        "day_period": day_period,
        "readable": f"{current.strftime('%A, %B %d, %Y')} at {current.strftime('%I:%M %p').lstrip('0')}".replace(" 0", " "),
        "iso": current.isoformat(),
    }


_WEEKDAY_MAP = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}


def extract_temporal_metadata(text: str, now: datetime | None = None) -> dict[str, Any]:
    """Resolve relative and clock time expressions in natural user text into ISO event metadata."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {}

    current = now or datetime.now().astimezone()
    lower = cleaned.lower()

    event_date: str | None = None
    event_label: str | None = None
    event_time: str | None = None

    if re.search(r"\bday\s+after\s+tomorrow\b", lower):
        target = current.date() + timedelta(days=2)
        event_date = target.isoformat()
        event_label = "day after tomorrow"
    elif re.search(r"\b(?:tomorrow|tommorw|tommorow|tomorow|tmrw|tmw)\b", lower):
        target = current.date() + timedelta(days=1)
        event_date = target.isoformat()
        event_label = "tomorrow"
    elif re.search(r"\b(?:today|tonight|this evening|this afternoon|this morning)\b", lower):
        event_date = current.date().isoformat()
        if "tonight" in lower:
            event_label = "tonight"
            event_time = "tonight"
        elif "this morning" in lower:
            event_label = "today"
            event_time = "morning"
        elif "this afternoon" in lower:
            event_label = "today"
            event_time = "afternoon"
        elif "this evening" in lower:
            event_label = "today"
            event_time = "evening"
        else:
            event_label = "today"
    else:
        in_days_match = re.search(r"\bin\s+(\d{1,2})\s+days?\b", lower)
        if in_days_match:
            days = int(in_days_match.group(1))
            target = current.date() + timedelta(days=days)
            event_date = target.isoformat()
            event_label = f"in {days} day{'s' if days != 1 else ''}"
        elif re.search(r"\bnext\s+week\b", lower):
            target = current.date() + timedelta(days=7)
            event_date = target.isoformat()
            event_label = "next week"
        else:
            wd_match = re.search(
                r"\b(?:(next|this|on)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
                lower,
            )
            if wd_match and not re.search(r"\b(?:last|yesterday|ago)\b", lower):
                modifier = (wd_match.group(1) or "").strip()
                target_wd = _WEEKDAY_MAP[wd_match.group(2)]
                delta = (target_wd - current.weekday()) % 7
                if delta == 0 and modifier == "next":
                    delta = 7
                elif delta == 0:
                    delta = 7 if current.hour >= 20 else 0
                target = current.date() + timedelta(days=delta)
                event_date = target.isoformat()
                event_label = target.strftime("%A")

    time_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lower)
    if time_match:
        hour_str = time_match.group(1)
        min_str = time_match.group(2) or "00"
        ampm = time_match.group(3).upper()
        event_time = f"{hour_str}:{min_str} {ampm}"
    elif not event_time:
        for period in ("morning", "afternoon", "evening", "night"):
            if re.search(rf"\b{period}\b", lower):
                event_time = period
                break

    if not event_date and not event_time:
        return {}

    return {
        "event_date": event_date,
        "event_time": event_time,
        "event_label": event_label,
        "is_time_sensitive": bool(event_date),
    }


def _get_client() -> ollama.Client:
    """Build an Ollama client from environment configuration."""
    return ollama.Client(host=OLLAMA_BASE_URL)


_ORIG_GET_CLIENT = _get_client


def _post_http(url: str, *, headers: dict[str, str] | None = None, json: Any = None, timeout: int = 30) -> Any:
    """Reuse keep-alive HTTPS connections while staying transparent to requests.post mocks."""
    if requests.post is _ORIG_REQUESTS_POST:
        return _HTTP_SESSION.post(url, headers=headers, json=json, timeout=timeout)
    return requests.post(url, headers=headers, json=json, timeout=timeout)


def _get_http(url: str, *, headers: dict[str, str] | None = None, timeout: int = 5) -> Any:
    """Reuse keep-alive HTTPS connections while staying transparent to requests.get mocks."""
    if requests.get is _ORIG_REQUESTS_GET:
        return _HTTP_SESSION.get(url, headers=headers, timeout=timeout)
    return requests.get(url, headers=headers, timeout=timeout)


def _ollama_recently_offline() -> bool:
    if _get_client is not _ORIG_GET_CLIENT:
        return False
    last_down = _OLLAMA_OFFLINE_CACHE.get(OLLAMA_BASE_URL, 0.0)
    return (time.monotonic() - last_down) < _OLLAMA_OFFLINE_TTL_SECONDS


def _mark_ollama_offline() -> None:
    if _get_client is _ORIG_GET_CLIENT:
        _OLLAMA_OFFLINE_CACHE[OLLAMA_BASE_URL] = time.monotonic()


def _clear_ollama_offline() -> None:
    _OLLAMA_OFFLINE_CACHE.pop(OLLAMA_BASE_URL, None)


def _get_cloud_llm_config() -> dict[str, str] | None:
    """
    Resolve an optional 24/7 cloud LLM backend (Groq, Google Gemini, or OpenAI-compatible).
    Returns None if no cloud API key is configured.
    """
    preferred = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    if preferred == "ollama":
        return None

    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    candidates: dict[str, dict[str, str]] = {}
    if groq_key:
        candidates["groq"] = {
            "provider": "groq",
            "api_key": groq_key,
            "url": (os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1/chat/completions").strip(),
            "model": (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip(),
        }
    if gemini_key:
        candidates["gemini"] = {
            "provider": "gemini",
            "api_key": gemini_key,
            "url": (os.getenv("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").strip(),
            "model": (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip(),
        }
    if openai_key:
        base = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        candidates["openai"] = {
            "provider": "openai",
            "api_key": openai_key,
            "url": url,
            "model": (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip(),
        }

    if preferred in candidates:
        return candidates[preferred]
    for name in ("groq", "gemini", "openai"):
        if name in candidates:
            return candidates[name]
    return None


def _convert_messages_for_cloud(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Ollama-style messages (including optional `images` base64 list) to OpenAI chat format."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = str(msg.get("content") or "")
        imgs = msg.get("images") or []
        if imgs:
            parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
            for img in imgs:
                raw_b64 = str(img or "").strip()
                if not raw_b64:
                    continue
                if raw_b64.startswith("data:"):
                    img_url = raw_b64
                else:
                    img_url = f"data:image/jpeg;base64,{raw_b64}"
                parts.append({"type": "image_url", "image_url": {"url": img_url}})
            converted.append({"role": role, "content": parts})
        else:
            converted.append({"role": role, "content": content})
    return converted


def _call_gemini_native(
    cfg: dict[str, str],
    messages: list[dict[str, Any]],
    *,
    json_mode: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    timeout: int = 30,
) -> dict[str, Any]:
    """Call Google Gemini's native generateContent REST API directly (disabling thinking tokens)."""
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user").lower()
        text = str(msg.get("content") or "").strip()
        imgs = msg.get("images") or []
        if role == "system":
            if text:
                system_parts.append({"text": text})
            continue
        gem_role = "model" if role == "assistant" else "user"
        parts: list[dict[str, Any]] = []
        if text:
            parts.append({"text": text})
        for img in imgs:
            raw_b64 = str(img or "").strip()
            if not raw_b64:
                continue
            mime = "image/jpeg"
            if raw_b64.startswith("data:"):
                header, _, b64_data = raw_b64.partition(",")
                if ";" in header and ":" in header:
                    mime = header.split(":", 1)[1].split(";", 1)[0] or "image/jpeg"
                raw_b64 = b64_data
            parts.append({"inlineData": {"mimeType": mime, "data": raw_b64}})
        if parts:
            contents.append({"role": gem_role, "parts": parts})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Hello"}]})

    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max(1024, max_tokens),
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    base_payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
    if system_parts:
        base_payload["systemInstruction"] = {"parts": system_parts}

    candidate_models: list[str] = []
    for m in (cfg["model"], "gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"):
        cleaned_m = m.replace("models/", "").strip()
        if cleaned_m and cleaned_m not in candidate_models:
            candidate_models.append(cleaned_m)

    last_err = ""
    for model_name in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={cfg['api_key']}"
        payload = json.loads(json.dumps(base_payload))
        if "2.5" in model_name:
            payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}

        resp = _post_http(url, headers={"Content-Type": "application/json"}, json=payload, timeout=timeout)
        if resp.status_code == 400 and "thinkingConfig" in payload["generationConfig"]:
            payload["generationConfig"].pop("thinkingConfig", None)
            resp = _post_http(url, headers={"Content-Type": "application/json"}, json=payload, timeout=timeout)

        if resp.status_code == 404:
            last_err = f"HTTP 404 for {model_name}"
            continue
        if resp.status_code >= 400:
            last_err = f"gemini API HTTP {resp.status_code}: {resp.text[:250]}"
            if resp.status_code in (429, 503):
                continue
            raise RuntimeError(last_err)

        data = resp.json()
        cands = data.get("candidates") or []
        parts_out: list[str] = []
        if cands and isinstance(cands[0], dict):
            c_content = cands[0].get("content") or {}
            for part in c_content.get("parts") or []:
                if isinstance(part, dict) and part.get("text"):
                    parts_out.append(str(part["text"]))
        content = "".join(parts_out).strip()
        if content:
            return {"message": {"content": content}, "provider": "gemini", "model": model_name}
        last_err = f"Empty response from {model_name}: {str(data)[:200]}"

    raise RuntimeError(last_err or "Gemini API failed to return a response.")


_GROQ_PREFERRED_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]


def _fetch_groq_models(api_key: str, chat_url: str = "") -> list[str]:
    """Query Groq's /models endpoint to discover active chat models accessible to api_key."""
    base = (chat_url or "https://api.groq.com/openai/v1/chat/completions").strip()
    if base.endswith("/chat/completions"):
        models_url = base[: -len("/chat/completions")] + "/models"
    else:
        models_url = base.rstrip("/") + "/models"

    try:
        resp = _get_http(
            models_url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=5,
        )
        if resp.status_code >= 400:
            return []
        payload = resp.json()
        raw_items = payload.get("data") or []
        excluded = ("whisper", "tts", "guard", "safeguard", "embed", "moderation")
        active_ids: list[str] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "").strip()
            if not mid:
                continue
            low = mid.lower()
            if any(tok in low for tok in excluded):
                continue
            if mid not in active_ids:
                active_ids.append(mid)

        ordered: list[str] = [m for m in _GROQ_PREFERRED_MODELS if m in active_ids]
        for mid in active_ids:
            if mid not in ordered:
                ordered.append(mid)
        return ordered
    except Exception:
        return []


def _call_openai_compat_chat(
    cfg: dict[str, str],
    messages: list[dict[str, Any]],
    *,
    json_mode: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 512,
    timeout: int = 30,
) -> dict[str, Any]:
    """Invoke OpenAI-compatible cloud endpoint (Groq/OpenAI) with automatic model fallback on 404."""
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    converted_messages = _convert_messages_for_cloud(messages)
    candidate_models: list[str] = [cfg["model"]]
    discovered_loaded = False
    last_err = ""
    idx = 0

    while idx < len(candidate_models):
        model_name = candidate_models[idx]
        idx += 1

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": converted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = _post_http(cfg["url"], headers=headers, json=payload, timeout=timeout)
        body_low = (resp.text or "").lower()
        is_model_err = resp.status_code == 404 or (
            resp.status_code == 400
            and any(tok in body_low for tok in ("does not exist", "do not have access", "decommissioned", "model_not_found"))
        )

        if resp.status_code >= 400 and json_mode and not is_model_err:
            # Retry once without response_format in case endpoint rejects json_object
            payload_plain = {k: v for k, v in payload.items() if k != "response_format"}
            resp = _post_http(cfg["url"], headers=headers, json=payload_plain, timeout=timeout)
            body_low = (resp.text or "").lower()
            is_model_err = resp.status_code == 404 or (
                resp.status_code == 400
                and any(tok in body_low for tok in ("does not exist", "do not have access", "decommissioned", "model_not_found"))
            )

        if resp.status_code >= 400:
            last_err = f"{cfg['provider']} API HTTP {resp.status_code}: {resp.text[:250]}"
            if is_model_err or resp.status_code in (429, 503):
                if cfg["provider"] == "groq" and not discovered_loaded:
                    discovered_loaded = True
                    for m in _fetch_groq_models(cfg["api_key"], cfg["url"]) + _GROQ_PREFERRED_MODELS:
                        if m and m not in candidate_models:
                            candidate_models.append(m)
                continue
            raise RuntimeError(last_err)

        data = resp.json()
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
        if cfg["provider"] == "groq" and model_name != cfg["model"]:
            os.environ["GROQ_MODEL"] = model_name
        return {"message": {"content": content}, "provider": cfg["provider"], "model": model_name}

    raise RuntimeError(last_err or f"{cfg['provider']} API failed across available models.")


def _call_cloud_chat(
    messages: list[dict[str, Any]],
    *,
    json_mode: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 512,
    timeout: int = 30,
) -> dict[str, Any]:
    """Invoke configured cloud LLM (Groq / Gemini / OpenAI-compatible) and return Ollama-shaped response."""
    cfg = _get_cloud_llm_config()
    if not cfg:
        raise RuntimeError("No cloud LLM API key configured (set GROQ_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY).")

    preferred = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    if preferred in {"groq", "gemini", "openai"}:
        configs = [cfg]
    else:
        configs = []
        groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
        gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if groq_key:
            configs.append({
                "provider": "groq",
                "api_key": groq_key,
                "url": (os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1/chat/completions").strip(),
                "model": (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip(),
            })
        if gemini_key:
            configs.append({
                "provider": "gemini",
                "api_key": gemini_key,
                "url": (os.getenv("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").strip(),
                "model": (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip(),
            })
        if openai_key:
            base = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
            url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            configs.append({
                "provider": "openai",
                "api_key": openai_key,
                "url": url,
                "model": (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip(),
            })

    last_exc: Exception | None = None
    for candidate_cfg in configs:
        try:
            if candidate_cfg["provider"] == "gemini" and not (os.getenv("GEMINI_BASE_URL") or "").strip():
                return _call_gemini_native(
                    candidate_cfg,
                    messages,
                    json_mode=json_mode,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
            return _call_openai_compat_chat(
                candidate_cfg,
                messages,
                json_mode=json_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        except Exception as exc:
            last_exc = exc
            continue

    raise last_exc or RuntimeError("Cloud LLM request failed.")


def _build_messages(
    statement: str,
    recent_context: str | None = None,
    now: datetime | None = None,
) -> list[dict[str, str]]:
    """Build the chat messages sent to Ollama with current local time context."""
    time_ctx = get_local_time_context(now)
    user_content = (
        f"Current local date & time: {time_ctx['readable']} (ISO date: {time_ctx['date']})\n\n"
        f'User statement:\n"{statement}"'
    )
    if recent_context:
        user_content = (
            f"Current local date & time: {time_ctx['readable']} (ISO date: {time_ctx['date']})\n\n"
            "Recent conversation context:\n"
            f"{recent_context.strip()}\n\n"
            f'User statement:\n"{statement}"'
        )

    return [
        {"role": "system", "content": SYSTEM_MEMORY_ANALYSIS_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _extract_json(text: str | None) -> dict[str, Any] | None:
    """
    Extract a JSON object or array from an LLM response.

    JSON-only output is required, but this tolerates common wrapper text so one
    bad response does not crash the application.
    """
    if not text:
        return None

    candidates = [text.strip()]
    without_fences = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "")
    candidates.append(without_fences.strip())

    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if first_obj != -1 and last_obj != -1 and last_obj > first_obj:
        candidates.append(text[first_obj:last_obj + 1].strip())

    first_arr = text.find("[")
    last_arr = text.rfind("]")
    if first_arr != -1 and last_arr != -1 and last_arr > first_arr:
        candidates.append(text[first_arr:last_arr + 1].strip())

    # Truncation repair 1: If text starts an object with extracted_memories list that was cut off
    if "extracted_memories" in text:
        last_item_brace = text.rfind("}")
        if last_item_brace != -1:
            repaired = text[:last_item_brace + 1].rstrip().rstrip(",")
            if "]" not in repaired[repaired.rfind("}"):]:
                repaired += "\n  ]"
            if not repaired.endswith("}"):
                repaired += "\n}"
            f_brace = repaired.find("{")
            if f_brace != -1:
                candidates.append(repaired[f_brace:].strip())

    # Truncation repair 2: If text has an unclosed array '['
    if "[" in text and "]" not in text[text.rfind("["):]:
        last_item_brace = text.rfind("}")
        if last_item_brace != -1:
            repaired = text[:last_item_brace + 1].rstrip().rstrip(",") + "\n]"
            f_arr = repaired.find("[")
            if f_arr != -1:
                candidates.append(repaired[f_arr:].strip())

    decoder = json.JSONDecoder()
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
            if isinstance(parsed, list):
                return {"extracted_memories": parsed}
        except json.JSONDecodeError:
            try:
                parsed, _ = decoder.raw_decode(candidate)
                if isinstance(parsed, dict):
                    return parsed
                if isinstance(parsed, list):
                    return {"extracted_memories": parsed}
            except json.JSONDecodeError:
                continue

    # Fallback: scan for any complete candidate objects in text
    extracted_candidates = []
    for match in re.finditer(r'\{[^{}]*"(?:candidate_text|memory_text)"[^{}]*\}', text, flags=re.DOTALL):
        try:
            item = json.loads(match.group(0))
            if isinstance(item, dict) and ("candidate_text" in item or "memory_text" in item or "memory_type" in item):
                extracted_candidates.append(item)
        except Exception:
            pass

    if extracted_candidates:
        return {"extracted_memories": extracted_candidates}

    return None


def _coerce_score(value: Any, field_name: str) -> tuple[float | None, str]:
    """Validate and normalize one score field."""
    if isinstance(value, bool):
        return None, f"'{field_name}' must be numeric, got boolean."
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None, f"'{field_name}' is not numeric: {value!r}"

    if not 0.0 <= score <= 1.0:
        return None, f"'{field_name}' must be between 0.0 and 1.0, got {score}."

    return round(score, 4), ""


def _normalize_type_and_intention(
    raw_type: str,
    is_intention: bool = False,
    category: str = "",
) -> tuple[str, bool, str]:
    """Normalize free-form LLM memory type variations to canonical types."""
    cleaned_type = (raw_type or "").strip().upper()
    cat_lower = (category or "").strip().lower()

    if (
        is_intention
        or cat_lower in {"future_intention", "goal", "intention", "plans", "plan"}
        or cleaned_type in {"INTENTION", "INTENTIONS", "GOAL", "GOALS"}
    ):
        return "EPISODIC", True, category or "future_intention"

    mapping = {
        "SEMANTIC": "SEMANTIC",
        "PREFERENCE": "SEMANTIC",
        "PREFERENCES": "SEMANTIC",
        "FACT": "SEMANTIC",
        "FACTS": "SEMANTIC",
        "IDENTITY": "SEMANTIC",
        "KNOWLEDGE": "SEMANTIC",
        "RELATIONSHIP": "SEMANTIC",
        "RELATIONSHIPS": "SEMANTIC",
        "LOCATION": "SEMANTIC",
        "LOCATIONS": "SEMANTIC",
        "EPISODIC": "EPISODIC",
        "EVENT": "EPISODIC",
        "EVENTS": "EPISODIC",
        "EXPERIENCE": "EPISODIC",
        "EXPERIENCES": "EPISODIC",
        "ACTIVITY": "EPISODIC",
        "PURCHASE": "EPISODIC",
        "MILESTONE": "EPISODIC",
        "PROCEDURAL": "PROCEDURAL",
        "INSTRUCTION": "PROCEDURAL",
        "INSTRUCTIONS": "PROCEDURAL",
        "WORKFLOW": "PROCEDURAL",
        "METHOD": "PROCEDURAL",
        "STEP": "PROCEDURAL",
        "STEPS": "PROCEDURAL",
        "TROUBLESHOOTING": "PROCEDURAL",
        "TEMPORARY": "TEMPORARY",
        "TRANSIENT": "TEMPORARY",
        "SHORT_TERM": "TEMPORARY",
        "CURRENT_ACTIVITY": "TEMPORARY",
        "OTHER": "OTHER",
        "QUESTION": "OTHER",
        "GREETING": "OTHER",
        "CHIT_CHAT": "OTHER",
    }
    normalized = mapping.get(cleaned_type, cleaned_type)
    return normalized, False, category


def _validate_single_candidate(
    candidate: dict[str, Any],
    fallback_text: str = "",
) -> tuple[dict[str, Any] | None, str]:
    """Validate and normalize one atomic memory candidate extracted from user input."""
    if not isinstance(candidate, dict):
        return None, "Candidate is not a dictionary."

    cand_text = str(
        candidate.get("candidate_text")
        or candidate.get("memory_text")
        or candidate.get("content")
        or fallback_text
    ).strip()

    raw_type = str(candidate.get("memory_type", "OTHER")).strip()
    is_intention = bool(candidate.get("is_intention", False))
    raw_cat = str(candidate.get("category", "")).strip()
    norm_type, is_intention, default_cat = _normalize_type_and_intention(raw_type, is_intention, raw_cat)
    category = raw_cat or default_cat or "general"
    sub_type = str(candidate.get("sub_type") or category).strip()

    if norm_type not in VALID_MEMORY_TYPES:
        norm_type = "OTHER"

    # Guard: favorites (including common typos like favro/favt/favromomos), likes, hobbies, and identity facts
    # are SEMANTIC preferences, never To-Do intentions
    pref_re = re.compile(
        r"\b(?:fav[a-z]*|prefers?|likes?|loves?|dislikes?|enjoy[a-z]*|fond\s+of|obsessed\s+with|"
        r"best\s+(?:friend|character|anime|food|movie|show|song|game|color|colour)|"
        r"name\s+is|lives?\s+in|hobb(?:y|ies))\b",
        re.IGNORECASE,
    )
    sched_re = re.compile(
        r"\b(?:tomorrow|tommorw|tomorow|today|tonight|exam|test|quiz|deadline|meeting|interview|"
        r"appointment|flight|train|trip|remind|plan\s+to|going\s+to|need\s+to|have\s+to|will\s+)\b",
        re.IGNORECASE,
    )
    if pref_re.search(cand_text) and not sched_re.search(cand_text):
        norm_type = "SEMANTIC"
        is_intention = False
        if category.lower() in {"future_intention", "goal", "upcoming_event", "general", "event", "task", "todo", "reminder"}:
            category = "preferences"

    raw_scope = str(candidate.get("memory_scope") or "").strip().upper()
    if (
        raw_scope in ("TEMPORARY", "POTENTIAL_SHORT_TERM")
        and not candidate.get("long_term_beneficial", False)
        and norm_type in ("TEMPORARY", "OTHER")
    ):
        memory_scope = "TEMPORARY"
        long_term_beneficial = False
    elif norm_type in ("SEMANTIC", "EPISODIC", "PROCEDURAL") or candidate.get("importance_score") is not None:
        memory_scope = "POTENTIAL_LONG_TERM"
        long_term_beneficial = bool(candidate.get("long_term_beneficial", True))
    else:
        memory_scope = "TEMPORARY"
        long_term_beneficial = False

    reason = str(candidate.get("reason") or f"Analyzed {category} memory.").strip()

    normalized: dict[str, Any] = {
        "candidate_text": cand_text,
        "memory_text": cand_text,
        "memory_type": norm_type,
        "memory_scope": memory_scope,
        "category": category,
        "sub_type": sub_type,
        "is_intention": is_intention,
        "long_term_beneficial": long_term_beneficial,
        "reason": reason,
    }

    raw_event_date = candidate.get("event_date")
    if isinstance(raw_event_date, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", raw_event_date.strip()):
        normalized["event_date"] = raw_event_date.strip()
        normalized["is_time_sensitive"] = True
    raw_event_time = candidate.get("event_time")
    if isinstance(raw_event_time, str) and raw_event_time.strip() and raw_event_time.strip().lower() != "null":
        normalized["event_time"] = raw_event_time.strip()
    if candidate.get("event_label"):
        normalized["event_label"] = str(candidate["event_label"]).strip()
    if candidate.get("is_time_sensitive"):
        normalized["is_time_sensitive"] = True

    if memory_scope == "TEMPORARY":
        return normalized, ""

    # Validate or assign sensible defaults for score fields
    score_defaults = {
        "importance_score": 0.85,
        "persistence_score": 0.90 if norm_type == "SEMANTIC" else 0.85,
        "usefulness_score": 0.85,
    }
    for field, default_val in score_defaults.items():
        if field in candidate and candidate[field] is not None:
            score, err = _coerce_score(candidate[field], field)
            normalized[field] = default_val if err else score
        else:
            normalized[field] = default_val

    return normalized, ""


def validate_memory_analysis(data: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """
    Validate Ollama's structured memory-analysis JSON.

    Supports both multi-candidate arrays ("extracted_memories") and legacy
    single-candidate score/scope objects. Returns (validated_data, error).
    """
    if not isinstance(data, dict):
        return None, "Response is not a JSON object."

    # If payload explicitly has extracted_memories list
    if "extracted_memories" in data and isinstance(data["extracted_memories"], list):
        raw_list = data["extracted_memories"]
        if not raw_list:
            return None, "extracted_memories list is empty."
        validated_candidates = []
        for item in raw_list:
            if isinstance(item, dict):
                val_item, _ = _validate_single_candidate(item)
                if val_item:
                    validated_candidates.append(val_item)
        if not validated_candidates:
            return None, "No valid memory candidates in extracted_memories."

        # Pick primary candidate: first POTENTIAL_LONG_TERM candidate, or first candidate
        primary = next(
            (c for c in validated_candidates if c.get("memory_scope") == "POTENTIAL_LONG_TERM"),
            validated_candidates[0],
        )
        result: dict[str, Any] = {
            "extracted_memories": validated_candidates,
            "memory_type": primary["memory_type"],
            "memory_scope": primary["memory_scope"],
            "long_term_beneficial": primary["long_term_beneficial"],
            "reason": primary["reason"],
            "category": primary.get("category", "general"),
            "sub_type": primary.get("sub_type", "general"),
            "is_intention": primary.get("is_intention", False),
        }
        if primary["memory_scope"] == "POTENTIAL_LONG_TERM":
            result["importance_score"] = primary["importance_score"]
            result["persistence_score"] = primary["persistence_score"]
            result["usefulness_score"] = primary["usefulness_score"]
        return result, ""

    # Legacy single-candidate validation logic (for unit tests and direct callers)
    missing = sorted((REQUIRED_ROUTING_FIELDS - {"memory_scope"}) - set(data))
    if missing:
        return None, f"Missing required field(s): {', '.join(missing)}."

    memory_type = data.get("memory_type")
    if not isinstance(memory_type, str) or not memory_type.strip():
        return None, "'memory_type' is missing or not a string."
    memory_type = memory_type.strip().upper()
    if memory_type not in VALID_MEMORY_TYPES:
        return None, (
            f"'memory_type' must be one of {sorted(VALID_MEMORY_TYPES)}, "
            f"got {memory_type!r}."
        )

    memory_scope = data.get("memory_scope")
    if memory_scope is None and REQUIRED_SCORE_FIELDS.issubset(data):
        memory_scope = "POTENTIAL_LONG_TERM"
    if not isinstance(memory_scope, str) or not memory_scope.strip():
        return None, "'memory_scope' is missing or not a string."
    memory_scope = memory_scope.strip().upper()
    if memory_scope not in VALID_MEMORY_SCOPES:
        return None, (
            f"'memory_scope' must be one of {sorted(VALID_MEMORY_SCOPES)}, "
            f"got {memory_scope!r}."
        )

    long_term_beneficial = data.get("long_term_beneficial")
    if not isinstance(long_term_beneficial, bool):
        return None, "'long_term_beneficial' must be a boolean."

    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, "'reason' must be a non-empty string."

    category = str(data.get("category", "general")).strip()
    sub_type = str(data.get("sub_type", category)).strip()
    is_intention = bool(data.get("is_intention", False))

    normalized: dict[str, Any] = {
        "memory_type": memory_type,
        "memory_scope": memory_scope,
        "category": category,
        "sub_type": sub_type,
        "is_intention": is_intention,
        "long_term_beneficial": long_term_beneficial,
        "reason": reason.strip(),
    }

    if memory_scope == "TEMPORARY":
        cand = dict(normalized)
        cand["candidate_text"] = data.get("candidate_text", "")
        cand["memory_text"] = cand["candidate_text"]
        normalized["extracted_memories"] = [cand]
        return normalized, ""

    missing_scores = sorted(REQUIRED_SCORE_FIELDS - set(data))
    if missing_scores:
        return None, f"Missing required score field(s): {', '.join(missing_scores)}."

    for field_name in ("importance_score", "persistence_score", "usefulness_score"):
        score, error = _coerce_score(data.get(field_name), field_name)
        if error:
            return None, error
        normalized[field_name] = score

    cand = dict(normalized)
    cand["candidate_text"] = data.get("candidate_text", "")
    cand["memory_text"] = cand["candidate_text"]
    normalized["extracted_memories"] = [cand]
    return normalized, ""


def _validate_response(data: dict[str, Any]) -> tuple[bool, str]:
    """
    Backward-compatible validation helper used by tests and older imports.

    It now validates the full structured memory-analysis response.
    """
    _, error = validate_memory_analysis(data)
    return error == "", error


def _read_response_content(response: Any) -> str:
    """Read message.content from dict-like or object-like Ollama responses."""
    if isinstance(response, dict):
        message = response.get("message", {})
        if isinstance(message, dict):
            return str(message.get("content", "") or "")
        return str(getattr(message, "content", "") or "")

    message = getattr(response, "message", None)
    if isinstance(message, dict):
        return str(message.get("content", "") or "")
    return str(getattr(message, "content", "") or "")


def _chat_json(messages: list[dict[str, str]]) -> Any:
    """
    Call Ollama using JSON response mode when supported, falling back to configured
    24/7 cloud LLM (Groq / Gemini / OpenAI) if Ollama is unreachable.
    """
    opts = {"temperature": 0.0, "num_predict": 384, "num_ctx": 2048}
    preferred = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    if preferred not in {"groq", "gemini", "openai"} and not (
        _ollama_recently_offline() and _get_cloud_llm_config() is not None
    ):
        try:
            client = _get_client()
            try:
                res = client.chat(
                    model=OLLAMA_MODEL,
                    messages=messages,
                    format="json",
                    options=opts,
                    keep_alive="15m",
                )
            except TypeError:
                try:
                    res = client.chat(
                        model=OLLAMA_MODEL,
                        messages=messages,
                        format="json",
                        options=opts,
                    )
                except TypeError:
                    res = client.chat(
                        model=OLLAMA_MODEL,
                        messages=messages,
                        options=opts,
                    )
            _clear_ollama_offline()
            return res
        except Exception as ollama_exc:
            _mark_ollama_offline()
            if _get_cloud_llm_config() is None:
                raise
            logger.info("Ollama unavailable (%s); using cloud LLM fallback for JSON analysis.", ollama_exc)

    return _call_cloud_chat(messages, json_mode=True, temperature=0.0, max_tokens=512)


def _heuristic_semantic_fallback(statement: str) -> dict[str, Any]:
    """
    Intelligent heuristic extractor used if Ollama response is truncated or malformed.
    Ensures user facts are NEVER lost and memory classification is always successful.
    """
    text = (statement or "").strip()
    if not text:
        return {}

    candidates: list[dict[str, Any]] = []

    name_match = re.search(r"\b(?:my name is|i am|i'm|call me)\s+([A-Z][a-zA-Z]+)", text, re.IGNORECASE)
    if name_match:
        name = name_match.group(1).strip()
        candidates.append({
            "candidate_text": f"User's name is {name}",
            "memory_text": f"User's name is {name}",
            "memory_type": "SEMANTIC",
            "category": "personal_identity",
            "sub_type": "name",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "is_intention": False,
            "importance_score": 0.95,
            "persistence_score": 0.99,
            "usefulness_score": 0.95,
            "reason": f"User introduced their name as {name}."
        })

    loc_match = re.search(r"\b(?:living in|residing in|from|located in|live in)\s+([A-Za-z\s,]+?)(?:\.|$|,|\band\b)", text, re.IGNORECASE)
    if loc_match:
        loc = loc_match.group(1).strip()
        candidates.append({
            "candidate_text": f"User lives in {loc}",
            "memory_text": f"User lives in {loc}",
            "memory_type": "SEMANTIC",
            "category": "location",
            "sub_type": "residence",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "is_intention": False,
            "importance_score": 0.85,
            "persistence_score": 0.95,
            "usefulness_score": 0.85,
            "reason": f"User's location is {loc}."
        })

    edu_match = re.search(r"\b(?:(?:computer science|software engineering|engineering|college|university)\s+student|(?:i am a|i'm a)\s+([A-Za-z\s]+?student))\b", text, re.IGNORECASE)
    if edu_match:
        edu = edu_match.group(0).strip()
        candidates.append({
            "candidate_text": f"User is a {edu}",
            "memory_text": f"User is a {edu}",
            "memory_type": "SEMANTIC",
            "category": "personal_identity",
            "sub_type": "education",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "is_intention": False,
            "importance_score": 0.90,
            "persistence_score": 0.95,
            "usefulness_score": 0.90,
            "reason": f"User's education/profession is {edu}."
        })

    interests_match = re.search(r"\b(?:interested in|passionate about|interests include)\s+([^.]+?)(?:\.|$|\band\b\s+i|\bi\s+enjoy)", text, re.IGNORECASE)
    if interests_match:
        intr = interests_match.group(1).strip()
        candidates.append({
            "candidate_text": f"User is interested in {intr}",
            "memory_text": f"User is interested in {intr}",
            "memory_type": "SEMANTIC",
            "category": "interests",
            "sub_type": "tech_interests",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "is_intention": False,
            "importance_score": 0.85,
            "persistence_score": 0.90,
            "usefulness_score": 0.85,
            "reason": f"User is interested in {intr}."
        })

    goals_match = re.search(r"\b(?:i want to|plan to|aim to|goal is to|hope to)\s+([^.]+)", text, re.IGNORECASE)
    if goals_match:
        goal = goals_match.group(1).strip()
        candidates.append({
            "candidate_text": f"User goal: {goal}",
            "memory_text": f"User goal: {goal}",
            "memory_type": "EPISODIC",
            "category": "goals",
            "sub_type": "future_intention",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "is_intention": True,
            "importance_score": 0.90,
            "persistence_score": 0.90,
            "usefulness_score": 0.90,
            "reason": f"User future goal: {goal}."
        })

    if not candidates:
        parts = [p.strip() for p in re.split(r"[.;\n]", text) if len(p.strip()) > 5]
        for part in parts:
            is_goal = bool(re.search(r"\b(want|plan|goal|aim|hope|will)\b", part, re.IGNORECASE))
            candidates.append({
                "candidate_text": part,
                "memory_text": part,
                "memory_type": "EPISODIC" if is_goal else "SEMANTIC",
                "category": "goals" if is_goal else "general_fact",
                "sub_type": "future_intention" if is_goal else "fact",
                "memory_scope": "POTENTIAL_LONG_TERM",
                "long_term_beneficial": True,
                "is_intention": is_goal,
                "importance_score": 0.85,
                "persistence_score": 0.90,
                "usefulness_score": 0.85,
                "reason": "Extracted persistent user information."
            })

    if not candidates:
        candidates.append({
            "candidate_text": text,
            "memory_text": text,
            "memory_type": "SEMANTIC",
            "category": "general",
            "sub_type": "statement",
            "memory_scope": "POTENTIAL_LONG_TERM",
            "long_term_beneficial": True,
            "is_intention": False,
            "importance_score": 0.85,
            "persistence_score": 0.90,
            "usefulness_score": 0.85,
            "reason": "Extracted user statement."
        })

    return {"extracted_memories": candidates}


def analyze_memory(statement: str, recent_context: str | None = None) -> dict[str, Any]:
    """
    Analyze a user statement with Ollama and return validated structured data.

    Supports atomic segmentation for multi-fact sentences and universal memory extraction.
    On failure, success is False and no fabricated memory fields are returned.
    """
    text = (statement or "").strip()
    if not text:
        return {
            "success": False,
            "model_used": OLLAMA_MODEL,
            "error": "Empty input - nothing to analyze.",
            "reason": "Empty input - nothing to analyze.",
        }

    messages = _build_messages(text, recent_context)

    try:
        response = _chat_json(messages)
        raw_content = _read_response_content(response)
        logger.debug("Ollama raw memory analysis response: %s", raw_content)
    except Exception as exc:
        logger.error("LLM memory analysis failed: %s", exc)
        cloud = _get_cloud_llm_config()
        reason_msg = (
            f"Could not communicate with {cloud['provider']} ({exc})"
            if cloud
            else "Could not communicate with Ollama."
        )
        return {
            "success": False,
            "model_used": f"{cloud['provider']}:{cloud['model']}" if cloud else OLLAMA_MODEL,
            "error": str(exc),
            "reason": reason_msg,
        }

    data = _extract_json(raw_content)
    if data is None:
        return {
            "success": False,
            "model_used": OLLAMA_MODEL,
            "error": f"Malformed or non-JSON Ollama response: {raw_content[:200]}",
            "reason": "Ollama returned malformed or non-JSON output.",
        }

    validated, validation_error = validate_memory_analysis(data)
    if validation_error:
        return {
            "success": False,
            "model_used": OLLAMA_MODEL,
            "error": validation_error,
            "reason": "Ollama returned invalid memory analysis JSON.",
        }

    # Ensure candidate_text and temporal metadata are populated reliably
    statement_temporal = extract_temporal_metadata(text)
    is_question_input = text.endswith("?") or bool(
        re.match(r"^(?:what|when|where|who|why|how|do|did|does|can|could|would|should|is|are)\b", text.lower())
    )
    for mem in validated.get("extracted_memories", []):
        if not mem.get("candidate_text"):
            mem["candidate_text"] = text
        if not mem.get("memory_text"):
            mem["memory_text"] = mem["candidate_text"]

        cand_temporal = extract_temporal_metadata(mem["candidate_text"]) or statement_temporal
        if cand_temporal and not is_question_input:
            if not mem.get("event_date") and cand_temporal.get("event_date"):
                mem["event_date"] = cand_temporal["event_date"]
            if not mem.get("event_time") and cand_temporal.get("event_time"):
                mem["event_time"] = cand_temporal["event_time"]
            if not mem.get("event_label") and cand_temporal.get("event_label"):
                mem["event_label"] = cand_temporal["event_label"]
            if mem.get("event_date"):
                mem["is_time_sensitive"] = True
                # Preserve upcoming events/commitments so temporary filter doesn't drop an exam/meeting tomorrow
                if mem.get("memory_scope") == "TEMPORARY":
                    mem["memory_type"] = "EPISODIC"
                    mem["category"] = "upcoming_event"
                    mem["sub_type"] = "scheduled_event"
                    mem["memory_scope"] = "POTENTIAL_LONG_TERM"
                    mem["long_term_beneficial"] = True
                    mem["is_intention"] = True
                    mem["importance_score"] = max(float(mem.get("importance_score") or 0.85), 0.85)
                    mem["persistence_score"] = max(float(mem.get("persistence_score") or 0.78), 0.78)
                    mem["usefulness_score"] = max(float(mem.get("usefulness_score") or 0.92), 0.92)
                if "event_date" not in validated:
                    validated["event_date"] = mem["event_date"]
                    validated["is_time_sensitive"] = True
                    if mem.get("event_time"):
                        validated["event_time"] = mem["event_time"]
                    if mem.get("event_label"):
                        validated["event_label"] = mem["event_label"]
                    validated["memory_type"] = mem["memory_type"]
                    validated["memory_scope"] = mem["memory_scope"]
                    validated["long_term_beneficial"] = mem["long_term_beneficial"]
                    validated["category"] = mem.get("category", "upcoming_event")
                    validated["is_intention"] = mem.get("is_intention", True)
                    for sc in ("importance_score", "persistence_score", "usefulness_score"):
                        if sc in mem:
                            validated[sc] = mem[sc]

    return {
        "success": True,
        **validated,
        "model_used": OLLAMA_MODEL,
        "error": "",
    }


def classify_memory(
    statement: str,
    relevant_memories: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Compatibility wrapper for the old classification-only API.

    The main pipeline no longer uses this function. It delegates to
    analyze_memory so older callers still route through Ollama first.
    """
    context = None
    if relevant_memories:
        context = "\n".join(
            f"- [{memory.get('memory_type', 'OTHER')}] "
            f"{memory.get('memory_text') or memory.get('memory', '')}"
            for memory in relevant_memories[:5]
        )

    analysis = analyze_memory(statement, recent_context=context)
    if not analysis["success"]:
        return {
            "success": False,
            "memory_type": None,
            "confidence": None,
            "reason": analysis.get("reason", ""),
            "model_used": OLLAMA_MODEL,
            "error": analysis.get("error", ""),
        }

    if analysis["memory_scope"] == "POTENTIAL_LONG_TERM":
        confidence = round(
            (
                analysis["importance_score"]
                + analysis["persistence_score"]
                + analysis["usefulness_score"]
            ) / 3,
            4,
        )
    else:
        confidence = 0.0
    return {
        "success": True,
        "memory_type": analysis["memory_type"],
        "confidence": confidence,
        "reason": analysis["reason"],
        "model_used": OLLAMA_MODEL,
        "error": "",
    }


def get_active_provider() -> str:
    """Return configured LLM provider mode ('auto', 'ollama', 'gemini', 'groq', or 'openai')."""
    raw = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    return raw if raw in VALID_LLM_PROVIDERS else "auto"


def _persist_env_updates(updates: dict[str, str]) -> None:
    """Persist runtime environment overrides into local .env when writable."""
    if not updates:
        return
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    try:
        remaining = dict(updates)
        lines: list[str] = []
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as fh:
                for line in fh.readlines():
                    matched_key = None
                    for key in list(remaining.keys()):
                        if re.match(rf"^\s*{re.escape(key)}\s*=", line):
                            matched_key = key
                            break
                    if matched_key:
                        lines.append(f"{matched_key}={remaining.pop(matched_key)}\n")
                    else:
                        lines.append(line)
        for key, val in remaining.items():
            lines.append(f"{key}={val}\n")
        with open(env_path, "w", encoding="utf-8") as fh:
            fh.writelines(lines)
    except Exception as exc:
        logger.debug("Could not persist env updates to .env: %s", exc)


def probe_local_ollama() -> dict[str, Any]:
    """Check whether a local/configured Ollama daemon is currently reachable."""
    if _ollama_recently_offline():
        return {"available": False, "models": [], "error": "Ollama unreachable (cached)."}
    try:
        models_response = _get_client().list()
        if isinstance(models_response, dict):
            models = models_response.get("models", [])
        else:
            models = getattr(models_response, "models", [])

        available: list[str] = []
        for model in models:
            if isinstance(model, dict):
                name = model.get("model") or model.get("name")
            else:
                name = getattr(model, "model", None) or getattr(model, "name", None)
            if name:
                available.append(str(name))
        _clear_ollama_offline()
        return {"available": True, "models": available, "error": ""}
    except Exception as exc:
        _mark_ollama_offline()
        return {"available": False, "models": [], "error": str(exc)}


def get_provider_capabilities() -> dict[str, Any]:
    """Return available local/cloud LLM providers and curated model options."""
    gemini_key = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    groq_key = bool((os.getenv("GROQ_API_KEY") or "").strip())
    openai_key = bool((os.getenv("OPENAI_API_KEY") or "").strip())

    gemini_cur = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()
    gemini_models = []
    for m in (gemini_cur, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"):
        if m and m not in gemini_models:
            gemini_models.append(m)

    groq_cur = (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip()
    groq_models = []
    for m in (groq_cur, *_GROQ_PREFERRED_MODELS):
        if m and m not in groq_models:
            groq_models.append(m)

    openai_cur = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    openai_models = []
    for m in (openai_cur, "gpt-4o-mini", "gpt-4o"):
        if m and m not in openai_models:
            openai_models.append(m)

    return {
        "gemini_available": gemini_key,
        "gemini_models": gemini_models,
        "groq_available": groq_key,
        "groq_models": groq_models,
        "openai_available": openai_key,
        "openai_models": openai_models,
    }


def check_ollama_connection() -> dict[str, Any]:
    """
    Check active LLM provider status (Ollama local daemon and/or configured cloud LLMs).
    """
    configured = get_active_provider()
    caps = get_provider_capabilities()
    ollama_probe = probe_local_ollama()
    ollama_available = bool(ollama_probe["available"])
    ollama_models = list(ollama_probe["models"])

    base_meta = {
        "configured_provider": configured,
        "ollama_available": ollama_available,
        "ollama_models": ollama_models,
        "gemini_available": caps["gemini_available"],
        "gemini_models": caps["gemini_models"],
        "groq_available": caps["groq_available"],
        "groq_models": caps["groq_models"],
        "openai_available": caps["openai_available"],
        "openai_models": caps["openai_models"],
    }

    if configured in {"gemini", "groq", "openai"}:
        cloud = _get_cloud_llm_config()
        if cloud and cloud.get("provider") == configured:
            model_list = caps.get(f"{configured}_models") or [cloud["model"]]
            return {
                "connected": True,
                "model_found": True,
                "model_used": f"{cloud['provider']}:{cloud['model']}",
                "available_models": model_list,
                "provider": cloud["provider"],
                "endpoint": "Cloud API",
                "error": "",
                **base_meta,
            }
        return {
            "connected": False,
            "model_found": False,
            "model_used": f"{configured}:unconfigured",
            "available_models": caps.get(f"{configured}_models") or [],
            "provider": configured,
            "endpoint": "Cloud API",
            "error": f"{configured.upper()} API key is not configured.",
            **base_meta,
        }

    if configured == "ollama":
        model_found = OLLAMA_MODEL in ollama_models
        return {
            "connected": ollama_available,
            "model_found": model_found,
            "model_used": OLLAMA_MODEL,
            "available_models": ollama_models,
            "provider": "ollama",
            "endpoint": OLLAMA_BASE_URL,
            "error": (
                ("" if model_found else f"Model '{OLLAMA_MODEL}' not in {ollama_models}")
                if ollama_available
                else ollama_probe["error"]
            ),
            **base_meta,
        }

    # configured == "auto": prefer Ollama if running on this machine, otherwise fallback to cloud
    if ollama_available:
        model_found = OLLAMA_MODEL in ollama_models
        return {
            "connected": True,
            "model_found": model_found,
            "model_used": OLLAMA_MODEL,
            "available_models": ollama_models,
            "provider": "ollama",
            "endpoint": OLLAMA_BASE_URL,
            "error": "" if model_found else f"Model '{OLLAMA_MODEL}' not in {ollama_models}",
            **base_meta,
        }

    cloud = _get_cloud_llm_config()
    if cloud:
        c_prov = cloud["provider"]
        return {
            "connected": True,
            "model_found": True,
            "model_used": f"{c_prov}:{cloud['model']}",
            "available_models": caps.get(f"{c_prov}_models") or [cloud["model"]],
            "provider": c_prov,
            "endpoint": "Cloud API",
            "error": "",
            **base_meta,
        }

    return {
        "connected": False,
        "model_found": False,
        "model_used": OLLAMA_MODEL,
        "available_models": [],
        "provider": "ollama",
        "endpoint": OLLAMA_BASE_URL,
        "error": ollama_probe["error"],
        **base_meta,
    }


def get_active_model() -> str:
    """Return the currently active model name."""
    configured = get_active_provider()
    if configured in {"gemini", "groq", "openai"}:
        cloud = _get_cloud_llm_config()
        if cloud:
            return f"{cloud['provider']}:{cloud['model']}"
    return OLLAMA_MODEL


def set_active_provider(
    provider: str,
    model_name: str | None = None,
    persist_env: bool = True,
) -> dict[str, str]:
    """Switch active LLM provider ('auto' | 'ollama' | 'gemini' | 'groq' | 'openai') and optional model."""
    global OLLAMA_MODEL
    clean_prov = (provider or "auto").strip().lower()
    if clean_prov not in VALID_LLM_PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'. Must be one of {sorted(VALID_LLM_PROVIDERS)}.")

    env_updates: dict[str, str] = {"LLM_PROVIDER": clean_prov}
    os.environ["LLM_PROVIDER"] = clean_prov

    clean_model = (model_name or "").strip()
    if ":" in clean_model and clean_model.split(":", 1)[0].lower() in {"gemini", "groq", "openai", "ollama"}:
        clean_model = clean_model.split(":", 1)[1].strip()

    if clean_model:
        target_prov = clean_prov
        if target_prov == "auto":
            if clean_model.lower().startswith("gemini"):
                target_prov = "gemini"
            elif clean_model.lower().startswith("gpt"):
                target_prov = "openai"
            else:
                target_prov = "ollama"

        if target_prov == "gemini":
            os.environ["GEMINI_MODEL"] = clean_model
            env_updates["GEMINI_MODEL"] = clean_model
        elif target_prov == "groq":
            os.environ["GROQ_MODEL"] = clean_model
            env_updates["GROQ_MODEL"] = clean_model
        elif target_prov == "openai":
            os.environ["OPENAI_MODEL"] = clean_model
            env_updates["OPENAI_MODEL"] = clean_model
        else:
            OLLAMA_MODEL = clean_model
            os.environ["OLLAMA_MODEL"] = clean_model
            env_updates["OLLAMA_MODEL"] = clean_model

    if persist_env:
        _persist_env_updates(env_updates)

    return {"provider": clean_prov, "model": get_active_model()}


def set_active_model(model_name: str, persist_env: bool = True) -> str:
    """Switch the active Ollama (or prefixed cloud) model at runtime and optionally persist it to .env."""
    global OLLAMA_MODEL
    cleaned = (model_name or "").strip()
    if not cleaned:
        raise ValueError("Model name cannot be empty.")

    if ":" in cleaned and cleaned.split(":", 1)[0].lower() in {"gemini", "groq", "openai"}:
        prov, mod = cleaned.split(":", 1)
        res = set_active_provider(prov.lower(), mod.strip(), persist_env=persist_env)
        return res["model"]

    if cleaned.lower().startswith("gemini-"):
        res = set_active_provider("gemini", cleaned, persist_env=persist_env)
        return res["model"]

    OLLAMA_MODEL = cleaned
    os.environ["OLLAMA_MODEL"] = cleaned

    if persist_env:
        _persist_env_updates({"OLLAMA_MODEL": cleaned})

    return OLLAMA_MODEL


def _format_direct_memory_response(
    question: str,
    mem_type: str,
    category_str: str,
    is_stored: bool,
    error: str = "",
) -> str:
    """Format a clean, concise fallback response when LLM generation failed or returned empty."""
    clean_input = question.strip().strip('"').strip("'")
    if is_stored:
        return f'Got it — memory updated with "{clean_input}".'
    if error and clean_input.lower().strip(" ?!.,") not in _GREETING_SET:
        short_err = re.sub(r"\s+", " ", error).strip()[:160]
        return f"AI model error: {short_err}"
    return "Hey! How can I help you today?"


_GREETING_SET = {
    "", "hi", "hii", "hiii", "hello", "hey", "heyy", "yo", "sup",
    "ok", "okay", "k", "thanks", "thank you", "thx", "bye", "good morning",
    "good afternoon", "good evening", "good night",
}


_TOPIC_TYPOS = {
    "phtosynthesis": "photosynthesis",
    "tommorw": "tomorrow",
    "tommorow": "tomorrow",
    "tomorow": "tomorrow",
    "cooding": "coding",
    "favoritecooding": "favorite coding",
    "explainme": "explain",
    "hav": "have",
    "wanna": "want to",
    "fav": "favorite",
}

_TOPIC_STOPWORDS = {
    "a", "an", "the", "my", "me", "i", "im", "i'm", "you", "your", "we", "our", "user", "users", "user's",
    "is", "am", "are", "was", "were", "be", "been", "to", "for", "of", "in", "on", "at", "by", "from", "with",
    "about", "that", "this", "these", "those", "and", "or", "but", "so", "if", "as", "into", "it", "its",
    "do", "does", "did", "can", "could", "would", "should", "will", "shall", "may", "might",
    "please", "yes", "no", "ok", "okay", "hey", "hi", "hello", "yo",
    "tell", "know", "remember", "note", "ask", "explain", "describe", "help", "teach", "show", "give", "list", "all",
    "want", "wants", "need", "needs", "have", "has", "had", "like", "likes", "love", "loves",
    "prefer", "prefers", "favorite", "favourite", "name", "call", "called", "live", "lives", "living",
    "study", "studying", "learn", "learning", "plan", "planning", "goal", "goals",
    "today", "tomorrow", "tonight", "yesterday", "right", "now", "just", "very", "more", "elaborate", "answer",
}


def _normalize_topic_words(text: str) -> list[str]:
    cleaned = text.lower()
    for wrong, right in _TOPIC_TYPOS.items():
        cleaned = re.sub(rf"\b{re.escape(wrong)}\b", right, cleaned)
    tokens = re.findall(r"[a-zA-Z0-9]+", cleaned)
    meaningful = [t for t in tokens if t not in _TOPIC_STOPWORDS and len(t) > 1]
    if not meaningful:
        meaningful = [t for t in tokens if len(t) > 1]
    return meaningful


def _format_one_or_two_words(tokens: list[str], fallback: str = "Topic") -> str:
    if not tokens:
        return fallback
    acronyms = {"ai", "ml", "cs", "db", "api", "ui", "ux", "sql", "gate", "pdf", "id"}
    picked = tokens[:2]
    formatted = [
        w.upper() if w.lower() in acronyms else ("NumPy" if w.lower() == "numpy" else ("FastAPI" if w.lower() == "fastapi" else w.capitalize()))
        for w in picked
    ]
    return " ".join(formatted)


def generate_conversation_title(
    user_message: str,
    assistant_response: str | None = None,
) -> str:
    """Generate a strict 1-2 word ChatGPT-style topic label from user text."""
    raw = re.sub(r"\s+", " ", (user_message or "").strip())
    if not raw:
        return "New Conversation"

    lower = raw.lower().strip(" ?!.,;:\"'")
    if lower in _GREETING_SET or len(lower) <= 2:
        return "New Conversation"

    # High-signal 1-2 word topic titles
    if re.search(r"\b(?:gate)\b", lower):
        return "GATE Exam"
    if re.search(r"\b(?:exam|test|quiz|midterm|final|viva)\b", lower):
        return "Exam Prep"
    if re.search(r"\b(?:interview|screening)\b", lower):
        return "Interview Prep"
    if re.search(r"\b(?:meeting|standup|sync|presentation)\b", lower):
        return "Meeting Prep"
    if re.search(r"\b(?:flight|trip|travel|train|bus|vacation|docs|documents|checklist)\b", lower):
        return "Travel Docs"
    if re.search(r"\b(?:deadline|assignment|homework|submission)\b", lower):
        return "Deadlines"
    if re.search(r"\b(?:doctor|dentist|appointment|hospital|clinic)\b", lower):
        return "Appointment"
    if re.search(r"\b(?:do you know my|what do you remember|who am i|about me|my memories)\b", lower):
        return "Profile Recall"

    tokens = _normalize_topic_words(lower)
    return _format_one_or_two_words(tokens, fallback="Chat Topic")


def suggest_followup_actions(
    question: str = "",
    memories: list[dict[str, Any]] | None = None,
    assistant_context: dict[str, Any] | None = None,
    processing: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build helpful, practical assistant action options relevant to upcoming events & context."""
    memories = memories or []
    ctx = assistant_context or {}
    upcoming = ctx.get("upcoming_events") or []

    combined_texts = [question or ""]
    for item in upcoming[:4]:
        combined_texts.append(str(item.get("memory_text") or item.get("text") or ""))
    for item in memories[:5]:
        combined_texts.append(str(item.get("memory_text") or item.get("memory") or ""))
    blob = " ".join(combined_texts).lower()

    if re.search(r"\b(?:exam|test|quiz|midterm|final|viva|gate)\b", blob):
        return [
            {
                "label": "Quick topic review",
                "prompt": "Help me do a focused quick review of the most important concepts for my exam.",
            },
            {
                "label": "Docs & essentials before leaving",
                "prompt": "List all necessary documents, ID, stationery, and items I should check and pack before leaving the house for my exam.",
            },
            {
                "label": "Quiz me (5 questions)",
                "prompt": "Ask me 5 quick practice questions to test my readiness.",
            },
            {
                "label": "Tonight's prep & morning plan",
                "prompt": "Help me plan tonight's final revision, sleep, and morning routine before heading out.",
            },
        ]

    if re.search(r"\b(?:interview|viva|presentation)\b", blob):
        return [
            {
                "label": "Review key talking points",
                "prompt": "Help me review and sharpen my main talking points and introductions.",
            },
            {
                "label": "Docs & setup checklist",
                "prompt": "Check what documents, resume copies, links, or essentials I should prepare before it starts.",
            },
            {
                "label": "Mock practice questions",
                "prompt": "Ask me 3 realistic practice questions I might be asked.",
            },
        ]

    if re.search(r"\b(?:flight|train|trip|travel|bus)\b", blob):
        return [
            {
                "label": "Docs & packing checklist",
                "prompt": "Make a checklist of tickets, ID documents, chargers, and essentials to check before leaving home.",
            },
            {
                "label": "Departure timeline",
                "prompt": "Help me plan when to leave home and double-check travel timing.",
            },
        ]

    if re.search(r"\b(?:meeting|appointment|doctor|dentist|deadline|assignment|submission)\b", blob):
        return [
            {
                "label": "Review agenda & prep",
                "prompt": "Help me review what I need to prepare and bring for my upcoming schedule.",
            },
            {
                "label": "Checklist before leaving",
                "prompt": "Give me a quick checklist of necessary documents and things to carry before leaving home.",
            },
        ]

    # Personalized default options grounded in profile
    user_name = ctx.get("user_name")
    if user_name:
        return [
            {
                "label": "What's on my schedule?",
                "prompt": "What upcoming tasks, goals, or reminders do you know about for me right now?",
            },
            {
                "label": "Plan my day",
                "prompt": "Knowing my background and current goals, help me prioritize what I should focus on next.",
            },
            {
                "label": "What do you know about me?",
                "prompt": "Summarize what you understand about me, my preferences, and my goals so far.",
            },
        ]

    return [
        {
            "label": "Tell MASH about your schedule",
            "prompt": "I want to tell you about an upcoming event or goal so you can help me stay prepared.",
        },
        {
            "label": "Save a preference",
            "prompt": "Remember my preferences so you can tailor suggestions to me.",
        },
        {
            "label": "What do you remember?",
            "prompt": "What do you know about me so far?",
        },
    ]


def _sanitize_time_greeting(text: str, day_period: str) -> str:
    """Prevent small local LLMs from emitting 'Good morning' at night or evening."""
    if not text:
        return text
    if day_period in ("evening", "night"):
        text = re.sub(r"\bGood\s+(?:morning|afternoon)\b", "Good evening", text)
        text = re.sub(r"\bgood\s+(?:morning|afternoon)\b", "good evening", text)
    elif day_period == "afternoon":
        text = re.sub(r"\bGood\s+morning\b", "Good afternoon", text)
        text = re.sub(r"\bgood\s+morning\b", "good afternoon", text)
    elif day_period == "morning":
        text = re.sub(r"\bGood\s+(?:evening|night)\b", "Good morning", text)
        text = re.sub(r"\bgood\s+(?:evening|night)\b", "good morning", text)
    return text


def _call_chat_with_options(
    client: Any,
    messages: list[dict[str, Any]],
    temperature: float = 0.35,
    max_tokens: int = 420,
) -> Any:
    """Invoke Ollama chat with warm keep_alive & bounded generation, falling back to cloud LLM if configured."""
    opts = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 3072}
    preferred = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    if (
        preferred not in {"groq", "gemini", "openai"}
        and client is not None
        and not (_ollama_recently_offline() and _get_cloud_llm_config() is not None)
    ):
        try:
            try:
                res = client.chat(
                    model=OLLAMA_MODEL,
                    messages=messages,
                    options=opts,
                    keep_alive="15m",
                )
            except TypeError:
                res = client.chat(model=OLLAMA_MODEL, messages=messages)
            _clear_ollama_offline()
            return res
        except Exception as ollama_exc:
            _mark_ollama_offline()
            if _get_cloud_llm_config() is None:
                raise
            logger.info("Ollama chat unreachable (%s); routing to cloud LLM fallback.", ollama_exc)

    return _call_cloud_chat(messages, json_mode=False, temperature=temperature, max_tokens=max_tokens)


def generate_baby_response(
    question: str,
    memories: list[dict[str, Any]] | None = None,
    memory_processing: dict[str, Any] | None = None,
    history: list[dict[str, str]] | None = None,
    assistant_context: dict[str, Any] | None = None,
    images: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a fast, natural, time-aware Personal Assistant MASH response grounded in memories & history."""
    memories = memories or []
    proc = memory_processing or {}
    ctx = assistant_context if isinstance(assistant_context, dict) else {}
    time_ctx = ctx.get("time_context") or get_local_time_context()
    day_period = str(time_ctx.get("day_period") or "day").lower()

    mem_type = (proc.get("memory_type") or "TEMPORARY").upper()
    decision = (proc.get("decision") or ("LONG_TERM" if proc.get("stored") else "TEMPORARY")).upper()
    is_stored = bool(proc.get("stored", False) or decision == "LONG_TERM")

    categories: list[str] = []
    if proc.get("category"):
        categories.append(str(proc["category"]))
    for cand in proc.get("candidate_results") or proc.get("memories") or []:
        cat = cand.get("category") or cand.get("sub_type")
        if cat and cat not in categories:
            categories.append(str(cat))
    category_str = ", ".join(categories) if categories else (proc.get("sub_type") or "chit_chat")

    upcoming_events = ctx.get("upcoming_events") or []
    profile_facts = ctx.get("profile_facts") or []

    seen_texts: set[str] = set()
    upcoming_lines: list[str] = []
    for ev in upcoming_events[:5]:
        ev_text = str(ev.get("memory_text") or ev.get("text") or "").strip()
        if not ev_text:
            continue
        seen_texts.add(ev_text.lower())
        badge = ev.get("timing_badge") or ev.get("event_date") or "UPCOMING"
        ev_time = f" ({ev['event_time']})" if ev.get("event_time") else ""
        upcoming_lines.append(f"- [{badge}{ev_time}] {ev_text}")

    profile_lines: list[str] = []
    for pf in profile_facts[:6]:
        pf_text = str(pf.get("memory_text") or pf.get("text") or "").strip()
        if pf_text and pf_text.lower() not in seen_texts:
            seen_texts.add(pf_text.lower())
            profile_lines.append(f"- {pf_text}")

    context_lines: list[str] = []
    for memory in memories[:6]:
        m_t = memory.get("memory_type") or "MEMORY"
        m_c = memory.get("category") or "general"
        m_text = str(memory.get("memory_text") or memory.get("memory") or "").strip()
        if m_text and m_text.lower() not in seen_texts:
            seen_texts.add(m_text.lower())
            ev_date = memory.get("event_date")
            date_tag = f" [date: {ev_date}]" if ev_date else ""
            context_lines.append(f"- [{m_t}] ({m_c}){date_tag} {m_text}")

    user_name = ctx.get("user_name")
    name_note = f"The user's name is {user_name}." if user_name else "You do not know the user's name yet unless listed below."

    greeting_guard = (
        "It is currently evening/night — NEVER say 'Good morning' or 'Good afternoon'; just say 'Hi' or 'Hey'."
        if day_period in ("evening", "night")
        else f"Current period is {day_period} — do NOT use a mismatched greeting like 'Good morning' in the afternoon/night."
    )

    system_prompt = (
        "You are MASH, a concise, intelligent Personal AI Assistant with persistent memory.\n"
        f"Silent Background Clock (DO NOT mention or recite the date/time unless the user explicitly asks for it): "
        f"{time_ctx.get('readable')} | ISO {time_ctx.get('date')} | Period: {day_period}.\n"
        f"{name_note}\n\n"
        "STRICT INSTRUCTIONS:\n"
        "1. Be direct, natural, and concise (1 to 3 clear sentences unless the user asks for detail or file/folder analysis).\n"
        "2. NEVER state or repeat the current time or date unless the user specifically asks what time or date it is.\n"
        f"3. {greeting_guard}\n"
        "4. NEVER mention 'temporary memory', 'temporary session context', 'not permanently stored', or scoring internals.\n"
        "5. If the user shares an upcoming event or deadline (e.g., exam tomorrow, interview, trip, deadline), confirm it clearly and proactively suggest 2-3 practical next steps (like a quick review or checking needed documents before leaving).\n"
        "6. When answering questions about stored facts, files, or folders, answer accurately from the context provided. If a detail is genuinely missing, say 'I don't have that recorded yet.'\n"
    )

    if proc and is_stored:
        saved_date_note = f" | Scheduled for: {proc['event_date']}" if proc.get("event_date") else ""
        system_prompt += (
            f"\nNew Long-Term Memory Saved From This Message:\n"
            f"- Memory Type: {mem_type} ({category_str}){saved_date_note}\n"
        )

    if profile_lines:
        system_prompt += "\nKnown User Profile & Preferences:\n" + "\n".join(profile_lines) + "\n"

    if upcoming_lines:
        system_prompt += "\nUpcoming & Time-Sensitive Reminders (Relative To Today):\n" + "\n".join(upcoming_lines) + "\n"

    if context_lines:
        system_prompt += "\nRelevant Stored Memories From Vault:\n" + "\n".join(context_lines) + "\n"

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if history:
        for turn in history[-6:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    user_msg: dict[str, Any] = {"role": "user", "content": question}
    if images:
        user_msg["images"] = images
    messages.append(user_msg)

    suggested_actions = suggest_followup_actions(
        question=question,
        memories=memories,
        assistant_context=ctx,
        processing=proc,
    )

    vision_fallback_note = ""
    try:
        client = _get_client()
        try:
            response = _call_chat_with_options(client, messages)
        except Exception as img_exc:
            if images and any(tok in str(img_exc).lower() for tok in ("multimodal", "vision", "image", "400")):
                # Active Ollama model is text-only; retry cleanly with metadata text only
                fallback_msgs = [dict(m) for m in messages]
                fallback_msgs[-1] = {"role": "user", "content": question}
                response = _call_chat_with_options(client, fallback_msgs)
                vision_fallback_note = (
                    f"\n\n*(Note: Active model `{OLLAMA_MODEL}` is text-only and cannot read raw image pixels yet — "
                    "pull/select a vision model such as `llama3.2-vision` or `llava` in Settings for full visual inspection.)*"
                )
            else:
                raise

        answer = _read_response_content(response).strip()
        if not answer:
            answer = _format_direct_memory_response(question, mem_type, category_str, is_stored)
        answer = _sanitize_time_greeting(answer, day_period) + vision_fallback_note
        return {
            "success": True,
            "response": answer,
            "error": "",
            "suggested_actions": suggested_actions,
        }
    except Exception as exc:
        logger.error("Ollama chat failed: %s", exc)
        return {"success": False, "response": "", "error": str(exc)}


def _build_fallback_memory_description(
    memory_text: str,
    category: str = "",
    memory_type: str = "",
    topic: str = "",
    related_labels: list[str] | None = None,
) -> str:
    """Build a crisp deterministic 1-2 sentence description when Ollama is unavailable."""
    clean = re.sub(r"\s+", " ", (memory_text or "").strip())
    if not clean:
        return "Stored memory node with no text details available."

    kind_map = {
        "SEMANTIC": "long-term fact or preference",
        "EPISODIC": "event or experience",
        "PROCEDURAL": "step-by-step workflow or rule",
        "TEMPORARY": "short-term note",
    }
    kind_desc = kind_map.get((memory_type or "").strip().upper(), "stored memory")
    area = (topic or category or "general context").replace("_", " ").strip()

    sentence1 = clean if clean.endswith((".", "!", "?")) else f"{clean}."
    sentence2 = f"Tracked as a {kind_desc} under {area}"
    rel_clean = [str(r).strip() for r in (related_labels or []) if str(r).strip()][:2]
    if rel_clean:
        sentence2 += f", related to {', '.join(rel_clean)}"
    sentence2 += "."
    return f"{sentence1} {sentence2}"


def generate_memory_description(
    memory_text: str,
    category: str = "",
    memory_type: str = "",
    topic: str = "",
    related_labels: list[str] | None = None,
) -> str:
    """
    Generate a concise 1-2 sentence description explaining what the memory topic
    is and how it relates to the user's stored context. Falls back cleanly offline.
    """
    clean = re.sub(r"\s+", " ", (memory_text or "").strip())
    if not clean:
        return "Stored memory node with no text details available."

    rel_text = ", ".join(str(r).strip() for r in (related_labels or []) if str(r).strip()[:80])
    prompt_user = (
        f"Memory statement: {clean}\n"
        f"Topic domain: {topic or category or 'General'}\n"
        f"Memory type: {(memory_type or 'SEMANTIC').upper()}\n"
    )
    if rel_text:
        prompt_user += f"Connected memories: {rel_text}\n"
    prompt_user += (
        "\nWrite a clear, informative 1-2 sentence short description about what this thing/subject is "
        "and what it represents in the user's memory. Plain text only, max 45 words, no bullet points."
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You write concise, helpful 1-2 sentence encyclopedia/context descriptions for nodes in a "
                "personal memory graph. Explain briefly what the named subject/entity/task is, plus its role "
                "for the user. Keep it under 45 words, plain text, no markdown."
            ),
        },
        {"role": "user", "content": prompt_user},
    ]

    try:
        preferred = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
        client = None if preferred in {"groq", "gemini", "openai"} else _get_client()
        opts = {"temperature": 0.2, "num_predict": 110, "num_ctx": 1536}
        if client is not None:
            try:
                try:
                    response = client.chat(
                        model=OLLAMA_MODEL,
                        messages=messages,
                        options=opts,
                        keep_alive="15m",
                        think=False,
                    )
                except TypeError:
                    try:
                        response = client.chat(
                            model=OLLAMA_MODEL,
                            messages=messages,
                            options=opts,
                            keep_alive="15m",
                        )
                    except TypeError:
                        response = client.chat(model=OLLAMA_MODEL, messages=messages)
            except Exception:
                if _get_cloud_llm_config() is None:
                    raise
                response = _call_cloud_chat(messages, json_mode=False, temperature=0.2, max_tokens=110)
        else:
            response = _call_cloud_chat(messages, json_mode=False, temperature=0.2, max_tokens=110)

        desc = _read_response_content(response).strip()
        desc = re.sub(r"\s+", " ", desc).strip(' "\'')
        if desc and len(desc) >= 12:
            return desc
    except Exception as exc:
        logger.debug("Falling back for memory description: %s", exc)

    return _build_fallback_memory_description(
        memory_text=clean,
        category=category,
        memory_type=memory_type,
        topic=topic,
        related_labels=related_labels,
    )
