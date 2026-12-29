@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call Setup.cmd || exit /b 1
echo Optional third-party renderer from 2600th/dlss5-video-player v0.30.0.
echo Includes a community-modified, unsigned NVIDIA runtime. Close Face Studio first.
.venv\Scripts\python.exe -u -X utf8 -m studio.dlss_assets || goto :failed
exit /b 0
:failed
echo DLSS 5 setup did not finish.
pause
exit /b 1
