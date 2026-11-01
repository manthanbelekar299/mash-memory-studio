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

import json
import logging
import os
import re
from typing import Any

import ollama

logger = logging.getLogger(__name__)

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_HOST", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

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

For Future Intentions and Goals (e.g. plans to buy something, goals to learn something):
- Set memory_type to EPISODIC.
- Set is_intention to true (do not treat intentions as completed past events).
- Set category to "future_intention" or "goal".

Memory Scopes:
- POTENTIAL_LONG_TERM: facts, preferences, events, intentions, procedures, project context that may be useful in future conversations.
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


def _get_client() -> ollama.Client:
    """Build an Ollama client from environment configuration."""
    return ollama.Client(host=OLLAMA_BASE_URL)


def _build_messages(statement: str, recent_context: str | None = None) -> list[dict[str, str]]:
    """Build the chat messages sent to Ollama."""
    user_content = f'User statement:\n"{statement}"'
    if recent_context:
        user_content = (
            "Recent conversation context:\n"
            f"{recent_context.strip()}\n\n"
            f"{user_content}"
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
    Call Ollama using JSON response mode when supported.

    Older Ollama clients may not accept the format argument, so a TypeError
    falls back to a normal chat call while preserving the JSON-only prompt.
    """
    client = _get_client()
    try:
        return client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            format="json",
            options={"temperature": 0.0, "num_predict": 2048},
        )
    except TypeError:
        return client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={"temperature": 0.0, "num_predict": 2048},
        )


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
        logger.error("Ollama memory analysis failed: %s", exc)
        return {
            "success": False,
            "model_used": OLLAMA_MODEL,
            "error": str(exc),
            "reason": "Could not communicate with Ollama.",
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

    # Ensure candidate_text is populated with statement fallback if empty
    for mem in validated.get("extracted_memories", []):
        if not mem.get("candidate_text"):
            mem["candidate_text"] = text
        if not mem.get("memory_text"):
            mem["memory_text"] = mem["candidate_text"]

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


def check_ollama_connection() -> dict[str, Any]:
    """
    Check whether Ollama is reachable and whether the configured model exists.
    """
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

        model_found = OLLAMA_MODEL in available
        return {
            "connected": True,
            "model_found": model_found,
            "model_used": OLLAMA_MODEL,
            "available_models": available,
            "error": "" if model_found else f"Model '{OLLAMA_MODEL}' not in {available}",
        }
    except Exception as exc:
        return {
            "connected": False,
            "model_found": False,
            "model_used": OLLAMA_MODEL,
            "available_models": [],
            "error": str(exc),
        }


def _format_direct_memory_response(
    question: str,
    mem_type: str,
    category_str: str,
    is_stored: bool,
) -> str:
    """Format a clean, concise memory response focusing strictly on input, memory type, and category."""
    clean_input = question.strip().strip('"').strip("'")
    if is_stored:
        return f'Recorded "{clean_input}" into Persistent Long-Term Memory as {mem_type} memory (Category: {category_str}).'
    return f'Noted "{clean_input}" as {mem_type} Memory (Category: {category_str}) in temporary session context.'


def generate_baby_response(
    question: str,
    memories: list[dict[str, Any]] | None = None,
    memory_processing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a concise MASH response focused strictly on the input, memory type, and category.

    Eliminates extraneous disclaimers, apologies, and off-topic context.
    """
    memories = memories or []
    proc = memory_processing or {}

    mem_type = (proc.get("memory_type") or "TEMPORARY").upper()
    decision = (proc.get("decision") or ("LONG_TERM" if proc.get("stored") else "TEMPORARY")).upper()
    is_stored = proc.get("stored", False) or decision == "LONG_TERM"

    categories: list[str] = []
    if proc.get("category"):
        categories.append(str(proc["category"]))
    for cand in proc.get("candidate_results") or proc.get("memories") or []:
        cat = cand.get("category") or cand.get("sub_type")
        if cat and cat not in categories:
            categories.append(str(cat))
    category_str = ", ".join(categories) if categories else (proc.get("sub_type") or "chit_chat")
    storage_desc = "Stored in Persistent Long-Term Memory" if is_stored else "Temporary session context (not permanently stored)"

    context_lines: list[str] = []
    for memory in memories[:5]:
        m_t = memory.get("memory_type") or "MEMORY"
        m_c = memory.get("category") or "general"
        m_text = memory.get("memory_text") or memory.get("memory") or ""
        if m_text:
            context_lines.append(f"- [{m_t}] (Category: {m_c}) {m_text}")

    system_prompt = (
        "You are MASH, an intelligent AI Memory Studio assistant.\n"
        "Your role is to respond directly to the user, strictly focusing on the given input, its classified memory type, and its category.\n\n"
        "STRICT INSTRUCTIONS:\n"
        "1. DO NOT TELL EXTRA: Never give disclaimers, apologies, or excuses about missing context. "
        "Never say 'I don't have relevant memory context', 'My knowledge is focused on...', or discuss unrelated topics.\n"
        "2. Keep your response concise, clear, and direct (1 to 2 sentences maximum).\n"
        "3. When the user provides input or a statement:\n"
        "   - Acknowledge the input directly.\n"
        "   - Explicitly mention its Memory Type (e.g., TEMPORARY, SEMANTIC, EPISODIC, PROCEDURAL) and Category.\n"
        "   - Clearly note whether it is stored in persistent memory or kept as temporary session context.\n"
        "4. When the user asks a question:\n"
        "   - Answer directly using relevant recalled memories if available, noting the memory type and category.\n"
        "   - If no relevant memory exists, reply simply in one short sentence: 'I don't have that recorded in your memories yet.'\n"
    )

    if proc:
        system_prompt += (
            f"\nCurrent Input Memory Classification:\n"
            f"- Given Input: \"{question}\"\n"
            f"- Memory Type: {mem_type}\n"
            f"- Category: {category_str}\n"
            f"- Storage Status: {storage_desc}\n"
        )

    if context_lines:
        system_prompt += f"\nRelevant Stored Memories From Vault:\n" + "\n".join(context_lines) + "\n"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    try:
        response = _get_client().chat(model=OLLAMA_MODEL, messages=messages)
        answer = _read_response_content(response).strip()
        if not answer:
            answer = _format_direct_memory_response(question, mem_type, category_str, is_stored)
        return {"success": True, "response": answer, "error": ""}
    except Exception as exc:
        logger.error("Ollama chat failed: %s", exc)
        return {"success": False, "response": "", "error": str(exc)}
