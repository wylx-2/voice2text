@echo off
setlocal
set "TOOL_DIR=%~dp0"
if "%TOOL_DIR:~-1%"=="\" set "TOOL_DIR=%TOOL_DIR:~0,-1%"
set "PYTHONPATH=%TOOL_DIR%"
start "" pythonw -X utf8 -m src.gui
endlocal
