@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto :setup
if not exist ".venv\Lib\site-packages\ptts\__init__.py" goto :setup
if not exist ".venv\Lib\site-packages\callable_lipsync\__init__.py" goto :setup
if not exist ".venv\Lib\site-packages\pytinyasr\__init__.py" goto :setup
if not exist ".venv\Lib\site-packages\winrt\windows\media\capture\__init__.py" goto :setup
goto :run
:setup
call Setup.cmd || exit /b 1
:run
start "" ".venv\Scripts\pythonw.exe" -X utf8 app.py %*
