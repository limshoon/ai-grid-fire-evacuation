@echo off
setlocal
set "PROJECT_DIR=%~dp0grida_floorplan_engine_share"
set "VENV_PYTHON=%PROJECT_DIR%\.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo The virtual environment is missing. Run setup_windows.ps1 first.
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"
echo GRIDA is starting at http://127.0.0.1:5001
"%VENV_PYTHON%" web_app.py
