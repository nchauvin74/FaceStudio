@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    call Setup.cmd || exit /b 1
)
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :failed
".venv\Scripts\python.exe" -X utf8 -u -m studio.scan_setup %* || goto :failed
echo Scan models ready. Reopen Face Studio to use the new voice.
exit /b 0
:failed
pause
exit /b 1
