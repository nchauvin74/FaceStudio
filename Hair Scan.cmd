@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    echo Drag a saved Face Studio .npz profile onto Hair Scan.cmd to update its hair.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    call Setup.cmd || exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u guided_scan.py --hair "%~f1"
if errorlevel 1 pause
