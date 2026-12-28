@echo off
cd /d "%~dp0"
set PYTHONPATH=%CD%;%CD%\src\common
set MLFLOW_DISABLE_AGENT_HINT=1

if exist "venv\Scripts\pythonw.exe" (
    start "" "venv\Scripts\pythonw.exe" "src\common\launcher_ui.py" %*
) else if exist "venv\Scripts\python.exe" (
    start "" "venv\Scripts\python.exe" "src\common\launcher_ui.py" %*
) else (
    python "src\common\launcher_ui.py" %*
)
