@echo off
setlocal
cd /d "%~dp0"

set "ARG=%~1"
if "%ARG%"=="" goto one_click
if /i "%ARG%"=="all" set "MODE=both" & goto launch_bg
if /i "%ARG%"=="both" set "MODE=both" & goto launch_bg
if /i "%ARG%"=="3" set "MODE=both" & goto launch_bg
if /i "%ARG%"=="web" set "MODE=web" & goto launch_bg
if /i "%ARG%"=="1" set "MODE=web" & goto launch_bg
if /i "%ARG%"=="streamlit" set "MODE=streamlit" & goto launch_bg
if /i "%ARG%"=="2" set "MODE=streamlit" & goto launch_bg
if /i "%ARG%"=="cli" set "MODE=cli" & goto launch_fg
if /i "%ARG%"=="4" set "MODE=cli" & goto launch_fg
if /i "%ARG%"=="test" set "MODE=test" & goto launch_fg
if /i "%ARG%"=="5" set "MODE=test" & goto launch_fg
if /i "%ARG%"=="status" set "MODE=status" & goto launch_fg
if /i "%ARG%"=="stop" set "MODE=stop" & goto launch_fg
if /i "%ARG%"=="menu" goto show_menu

echo Unknown option "%ARG%". Launching Full MASH Stack...
:one_click
set "MODE=both"

:launch_bg
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_app.ps1" -Mode %MODE% -Background
if errorlevel 1 (
    echo.
    echo [ERROR] MASH launcher encountered an error.
    pause
    exit /b 1
)
exit /b 0

:launch_fg
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_app.ps1" -Mode %MODE%
if errorlevel 1 (
    if /i not "%MODE%"=="status" pause
)
exit /b %errorlevel%

:show_menu
echo ========================================================
echo   Starting MASH Agentic Memory System
echo ========================================================
echo.
echo Choose an option:
echo 1) Start Web App / REST API (FastAPI - Port 8000)
echo 2) Start Streamlit Dashboard (Port 8501)
echo 3) Start Both Services (Full Stack - Default)
echo 4) Run Terminal CLI Chat
echo 5) Run System Verification Tests
echo 6) Show Service Status
echo 7) Stop All MASH Services
echo.
set /p choice="Enter choice [1-7]: "

if "%choice%"=="" set "MODE=both" & goto launch_bg
if "%choice%"=="1" set "MODE=web" & goto launch_bg
if "%choice%"=="2" set "MODE=streamlit" & goto launch_bg
if "%choice%"=="3" set "MODE=both" & goto launch_bg
if "%choice%"=="4" set "MODE=cli" & goto launch_fg
if "%choice%"=="5" set "MODE=test" & goto launch_fg
if "%choice%"=="6" set "MODE=status" & goto launch_fg
if "%choice%"=="7" set "MODE=stop" & goto launch_fg
echo Invalid choice.
pause
exit /b 1
