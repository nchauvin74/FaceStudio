@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\hf.exe" (
    call Setup.cmd || exit /b 1
)
echo Gradium Phonon 6.8M is for noncommercial use under CC BY-NC 4.0.
echo Accept the model terms with your own Hugging Face account at
echo https://huggingface.co/gradium/phonon-6.8m-en
echo Enter your read token only at the local Hugging Face prompt.
".venv\Scripts\python.exe" -c "from huggingface_hub import get_token; raise SystemExit(0 if get_token() else 1)"
if errorlevel 1 (
    ".venv\Scripts\hf.exe" auth login || exit /b 1
)
call "Setup Scan.cmd" --require-6m
