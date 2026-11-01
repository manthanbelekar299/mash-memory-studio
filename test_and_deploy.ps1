# Hybrid Agentic Memory System (BABY) — Pre-Deployment Verification Script
# Run this script before deploying to verify the entire system end-to-end.

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Starting BABY Pre-Deployment System Verification...     " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

.\.venv\Scripts\python.exe verify_deployment.py
