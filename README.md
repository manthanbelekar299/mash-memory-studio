# BABY — Hybrid Agentic Memory System

BABY combines a Streamlit interface, FastAPI service, Ollama analysis, and
MongoDB persistence. The UI has no demo memories: all memory views query the
real database and all chat input uses the existing validated memory pipeline.

## Architecture

```text
Streamlit / FastAPI → main.process_input → Ollama structured analysis
                                   ↓                 ↓
                            Python validation → deterministic score/threshold
                                   ↓
                         MongoDB long-term memory → retrieval → Baby response
```

Ollama output is parsed and validated for schema, required fields, types, and
score ranges. Python owns the decision: `importance * 0.35 + persistence *
0.35 + usefulness * 0.30`, compared with `LONGTERM_THRESHOLD` (default 0.70).

## Entry points and structure

- `main.py`: CLI and authoritative memory-processing pipeline.
- `api.py`: FastAPI app (`api:app`).
- `streamlit_app.py`: Streamlit application.
- `ai/ollama_client.py`: Ollama validation and grounded Baby response.
- `database/mongodb.py`: database, retrieval, duplicate prevention, CRUD, graph.
- `memory_evaluator.py`: deterministic final decision.

`context_analysis.py`, `importance_analysis.py`, `persistence_analysis.py`,
and `memory_types/memory_type_analyzer.py` are legacy/experimental helpers.
They are retained for compatibility and tests; the live pipeline uses the
validated Ollama analysis plus `memory_evaluator.py`.

## Setup and configuration

```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Set `.env` without committing it:

```dotenv
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:latest
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DATABASE=agentic_memory
LONGTERM_THRESHOLD=0.70
CORS_ORIGINS=http://localhost:8501,http://localhost:5173
```

`MONGODB_URI` supports a MongoDB Atlas `mongodb+srv://...` URI. The repository
contains `database/mongosh-2.12.0-x64.msi`, an installer—not a MongoDB server or
data directory. Do not manipulate MongoDB data files manually.

## Run locally

Terminal 1:

```powershell
ollama serve
```

Terminal 2: start your installed MongoDB service or an existing configured
`mongod` instance. This repository has no database data directory, so it has no
safe project-specific `--dbpath` command.

Terminal 3 (FastAPI & Modern InEx Studio Web UI):

`powershell
.\\.venv\\Scripts\\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
`
Open http://127.0.0.1:8000 to launch the **InEx Studio Cosmic Glow Interface** (exact layout with celestial glowing halo hero, interactive ambient audio scrubber, agent chat, memory graph, memory vault, and telemetry).

Terminal 4 (Streamlit UI):

`powershell
.\\.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py
`

## UI and API

Streamlit includes Chat, Memory Graph, Long-Term, Semantic, Episodic, and
session-only Temporary Memory, Projects, Documents, Analytics, Processing Logs,
and health/settings. Graph data and relationships are fetched from MongoDB;
temporary context and logs are truthfully labelled as current session only.

FastAPI provides:
- Health & Status: `GET /health`
- Memory Processing: `POST /memory/process`
- Grounded Chat: `POST /chat`
- Memories CRUD: `GET /memories`, `POST /memories`, `GET /memories/search`, `GET /memories/{id}`, `PUT /memories/{id}`, `DELETE /memories/{id}`
- Memory Graph: `GET /memory/graph`
- Memory Categories: `GET /memory/episodic`, `GET /memory/semantic`, `GET /memory/temporary`, `GET /memory/procedural`
- Conversations: `GET /conversations`, `POST /conversations`, `GET /conversations/{id}/messages`
- Processing Audit Trail: `GET /processing/logs`
- Collections: `GET /projects`, `POST /projects`, `GET /documents`, `POST /documents`
- Analytics: `GET /analytics`

## Voice Subsystem (Speech-to-Text)

MASH includes local Speech-to-Text voice input:

- **Speech-to-Text (STT)**: Uses `faster-whisper` (default model `base`, `int8` quantization on CPU) to transcribe speech from microphone recordings. Audio is processed completely locally; empty/silent audio is handled safely without triggering memory fabrication.
- **Review Before Submit**: Voice input populates the message composer so users can review or edit recognized transcripts before submitting to the existing memory classification pipeline.

### Voice Endpoints
- `POST /voice/transcribe`: Transcribes microphone audio recording via `faster-whisper`.
- `GET /voice/status`: Returns STT engine availability and configuration.

### Voice Configuration (.env)
```dotenv
WHISPER_MODEL_SIZE=base
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
```

## Pre-Deployment Verification

Run the single-command pre-deployment verification runner to test every subsystem end-to-end:

```powershell
.\.venv\Scripts\python.exe verify_deployment.py
# Or using the PowerShell script:
.\test_and_deploy.ps1
```

This automated runner checks:
1. Environment & configuration (`.env`).
2. Python source compilation on all core modules.
3. Full automated pytest suite (162 tests).
4. Service connectivity for Ollama & MongoDB.
5. Live memory pipeline routing (Long-Term vs Temporary).
6. Live grounded Baby chat generation.
7. FastAPI endpoint health & status codes.
8. Streamlit theme and configuration.

## Testing and deployment

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

For cloud deployment, Streamlit Cloud cannot reach a local MongoDB or Ollama
server. Use MongoDB Atlas plus a reachable hosted Ollama-compatible/LLM endpoint,
provide variables through deployment secrets, and set CORS to the deployed
origin. Live deployment tests are not faked.

