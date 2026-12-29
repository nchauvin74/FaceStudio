@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Lib\site-packages\winrt\windows\media\capture\__init__.py" (
    call Setup.cmd || exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u guided_scan.py --detail
if errorlevel 1 pause
