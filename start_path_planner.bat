@echo off
setlocal DisableDelayedExpansion
title Path Planner
set "PLANNER_START=%~dp0start_path_planner.ps1"
set "PS_EXEC=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%ProgramFiles%\PowerShell\7\pwsh.exe" set "PS_EXEC=%ProgramFiles%\PowerShell\7\pwsh.exe"

"%PS_EXEC%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%PLANNER_START%" %*
set "PLANNER_EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%PLANNER_EXIT_CODE%"=="0" echo [ERROR] Path Planner exited with code %PLANNER_EXIT_CODE%. See the message above.
pause
exit /b %PLANNER_EXIT_CODE%
