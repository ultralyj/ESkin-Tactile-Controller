@echo off
setlocal
cd /d "%~dp0"
if exist "..\..\..\run_python.cmd" (
  call "..\..\..\run_python.cmd" run.py %*
) else (
  py run.py %*
)
set "run_status=%errorlevel%"
if not "%run_status%"=="0" pause
exit /b %run_status%
