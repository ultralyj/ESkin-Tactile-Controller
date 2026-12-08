@echo off
setlocal
rem Baseline action launcher v1.0
for %%P in ("%~dp0.venv-skin\Scripts\python.exe" "%~dp0mujoco\.venv\Scripts\python.exe") do (
    if exist "%%~P" (
        "%%~P" -B -c "import mujoco, numpy" >nul 2>&1
        if not errorlevel 1 (
            set "action_python=%%~P"
            goto run_action
        )
    )
)
py -B %*
exit /b %errorlevel%

:run_action
"%action_python%" -B %*
exit /b %errorlevel%
