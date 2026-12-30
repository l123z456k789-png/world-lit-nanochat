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
if not exist ".work\logs" mkdir ".work\logs"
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
echo   world-lit-nanochat mid_01b offline training (3.0 ep)
echo   VRAM safe: bs=4 x ga=8 (32768 tok/step)
echo   Log file : .work\logs\train_mid_01b.log
echo   Tip      : Press Ctrl+C anytime to save and pause.
echo ========================================================
echo.

"%PYTHON_EXE%" -u "train\train_pretrain.py" --tier mid_01b --epochs 3.0 --device-batch-size 4 --grad-accum-steps 8 --ckpt-interval-min 25 --tokens-bin ".work\train_tokens.bin" --val-tokens-bin ".work\val_tokens.bin" --tokenizer-json ".work\tokenizer_16k\tokenizer.json" --diary-path "docs\evolution_diary.md" --log-file ".work\logs\train_mid_01b.log" --confirm-formal-train

echo.
echo Exit code: %ERRORLEVEL%
pause
