@echo off
setlocal
cd /d "%~dp0"
call "..\..\run_python.cmd" run.py %*
set "run_status=%errorlevel%"
if not "%run_status%"=="0" if "%~1"=="" pause
exit /b %run_status%
