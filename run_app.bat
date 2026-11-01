@echo off
echo ========================================================
echo   Starting MASH Agentic Memory System
echo ========================================================
echo.
echo Choose an option:
echo 1) Start Web App / REST API (FastAPI - Port 8000)
echo 2) Start Streamlit Dashboard (Port 8501)
echo 3) Start Both Services
echo 4) Run Terminal CLI Chat
echo 5) Run System Verification Tests
echo.
set /p choice="Enter choice [1-5]: "

if "%choice%"=="1" (
    .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
)
if "%choice%"=="2" (
    .\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8501
)
if "%choice%"=="3" (
    start "MASH Web API (8000)" cmd /k ".\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload"
    start "MASH Streamlit (8501)" cmd /k ".\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8501"
    start http://127.0.0.1:8000
    start http://localhost:8501
)
if "%choice%"=="4" (
    .\.venv\Scripts\python.exe main.py
)
if "%choice%"=="5" (
    .\.venv\Scripts\python.exe verify_deployment.py
)
