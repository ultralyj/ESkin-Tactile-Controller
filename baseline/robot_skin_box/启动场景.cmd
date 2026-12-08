@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_scene.py
) else if exist "..\.venv-skin\Scripts\python.exe" (
    "..\.venv-skin\Scripts\python.exe" run_scene.py
) else (
    py run_scene.py
)
if errorlevel 1 pause
