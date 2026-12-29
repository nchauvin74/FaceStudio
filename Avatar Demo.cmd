@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    call Setup.cmd || exit /b 1
)
if not exist "assets\example.npz" (
    echo Building a demo avatar from Google's second synthetic clip. This runs once.
    ".venv\Scripts\python.exe" -X utf8 -u -m studio.assets --avatar-demo || goto :failed
    ".venv\Scripts\python.exe" -X utf8 -u create_avatar.py --video "assets\portrait.mp4" --output "assets\example.npz" || goto :failed
)
call "Face Studio.cmd" --demo --avatar "assets\example.npz"
exit /b %errorlevel%
:failed
pause
exit /b 1
