@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    call "Face Studio.cmd" --conversation
) else (
    call "Face Studio.cmd" --conversation --avatar "%~f1"
)
