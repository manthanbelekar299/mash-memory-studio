param(
    [ValidateSet("web", "streamlit", "both", "cli", "test")]
    [string]$Mode = "web"
)

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  MASH Agentic Memory System Launcher" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

switch ($Mode) {
    "web" {
        Write-Host "Starting Web Application & REST API on http://127.0.0.1:8000 ..." -ForegroundColor Green
        .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
    }
    "streamlit" {
        Write-Host "Starting Streamlit Dashboard on http://localhost:8501 ..." -ForegroundColor Green
        .\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8501
    }
    "both" {
        Write-Host "Starting both Web API (8000) and Streamlit (8501) in separate windows..." -ForegroundColor Green
        Start-Process cmd.exe -ArgumentList '/k', '.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload'
        Start-Process cmd.exe -ArgumentList '/k', '.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8501'
        Start-Process "http://127.0.0.1:8000"
    }
    "cli" {
        .\.venv\Scripts\python.exe main.py
    }
    "test" {
        .\.venv\Scripts\python.exe verify_deployment.py
    }
}
