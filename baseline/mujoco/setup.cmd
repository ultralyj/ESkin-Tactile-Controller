@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import tkinter, mujoco, numpy; mujoco.MjModel.from_xml_path('scene.xml')"
if errorlevel 1 goto failed
echo Setup complete.
pause
exit /b 0
:failed
echo Setup failed. Check that 64-bit Python 3.12 with Tk and the Python launcher are installed, and that pip can reach the package index.
pause
exit /b 1
