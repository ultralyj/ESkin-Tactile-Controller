@echo off
setlocal
cd /d "%~dp0"
if exist "..\.venv-skin\Scripts\python.exe" (
    "..\.venv-skin\Scripts\python.exe" skin_demo.py
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" skin_demo.py
) else (
    py skin_demo.py
)
if errorlevel 1 pause
