@echo off
chcp 65001 >nul
setlocal
set "TOOL_DIR=%~dp0"
if "%TOOL_DIR:~-1%"=="\" set "TOOL_DIR=%TOOL_DIR:~0,-1%"
set "PYTHONPATH=%TOOL_DIR%"
python -X utf8 -m src.pack_portable
echo.
pause
endlocal
