@echo off
setlocal
cd /d "%~dp0\.."
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_MODULE_LOADING=LAZY
set HF_HUB_OFFLINE=1

if defined LOCALDRAW_PYTHON (
  set "PY=%LOCALDRAW_PYTHON%"
) else if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
) else (
  set "PY=python"
)

"%PY%" -Bu core\server.py %*
if errorlevel 1 pause
