@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" toolkit.py %*
) else (
  py -3.12 toolkit.py %*
)
exit /b %errorlevel%
