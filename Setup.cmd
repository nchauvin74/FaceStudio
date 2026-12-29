@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>&1 || goto :nouv
if not exist ".venv\Scripts\python.exe" (
    uv venv --python 3.13 .venv || goto :failed
)
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :failed
.venv\Scripts\python.exe -X utf8 -m studio.assets || goto :failed
.venv\Scripts\python.exe -X utf8 -m studio.scan_setup || goto :failed
echo Face Studio is ready. Open Face Studio.cmd to start.
exit /b 0
:nouv
echo Install uv from https://docs.astral.sh/uv/ and run Setup.cmd again.
:failed
echo Setup did not finish.
pause
exit /b 1
