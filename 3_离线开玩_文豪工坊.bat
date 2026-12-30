@echo off
setlocal
cd /d "%~dp0"

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"

set "TMP=%REPO_DIR%\.work\tmp"
set "TEMP=%REPO_DIR%\.work\tmp"
set "TORCH_HOME=%REPO_DIR%\.work\torch_cache"
set "TORCHINDUCTOR_CACHE_DIR=%REPO_DIR%\.work\cache\torchinductor"
set "HF_HOME=%REPO_DIR%\.work\hf_home"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONUTF8=1"

if not exist ".work\tmp" mkdir ".work\tmp"
if not exist ".work\torch_cache" mkdir ".work\torch_cache"
if not exist ".work\cache\torchinductor" mkdir ".work\cache\torchinductor"
if not exist ".work\hf_home" mkdir ".work\hf_home"

if not defined PYTHON_EXE (
    if exist ".venv\Scripts\python.exe" (
        set "PYTHON_EXE=.venv\Scripts\python.exe"
    ) else (
        set "PYTHON_EXE=python"
    )
)

echo ========================================================
echo   world-lit-nanochat Literary Atelier WebUI (mid_01b)
echo   100%% offline - read-only weights - zero C-drive writes
echo   Tip: Close via UI Exit button or press Ctrl+C here.
echo   Override Python with: set PYTHON_EXE=path\to\python.exe
echo ========================================================
echo.

"%PYTHON_EXE%" -u "app\server.py" --host 127.0.0.1 --port 8765 --open-browser

echo.
echo Exit code: %ERRORLEVEL%
pause
