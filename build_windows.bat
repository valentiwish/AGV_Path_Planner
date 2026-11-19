@echo off
setlocal
title Build AGV Path Planner for Windows
set "SCRIPT=%~dp0packaging\build_windows.ps1"
set "PS_EXEC=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%ProgramFiles%\PowerShell\7\pwsh.exe" set "PS_EXEC=%ProgramFiles%\PowerShell\7\pwsh.exe"
"%PS_EXEC%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
set "RESULT=%ERRORLEVEL%"
echo.
if not "%RESULT%"=="0" echo [ERROR] Packaging failed with exit code %RESULT%.
pause
exit /b %RESULT%
