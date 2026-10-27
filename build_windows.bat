@echo off
setlocal
chcp 65001 >nul
title Build AGV Path Planner for Windows
set "SCRIPT=%~dp0packaging\build_windows.ps1"
if not exist "%SCRIPT%" (
    echo [ERROR] Build script not found: "%SCRIPT%"
    pause
    exit /b 1
)
set "PS_EXEC=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%ProgramFiles%\PowerShell\7\pwsh.exe" set "PS_EXEC=%ProgramFiles%\PowerShell\7\pwsh.exe"
"%PS_EXEC%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%"
set "RESULT=%ERRORLEVEL%"
echo.
if "%RESULT%"=="0" (
    echo [SUCCESS] Windows package: D:\Deploy\AGV_Path_Planner
    echo [SUCCESS] ZIP: D:\Deploy\AGV_Path_Planner_Windows.zip
) else (
    echo [ERROR] Packaging failed with exit code %RESULT%. Existing published packages were not intentionally overwritten.
)
echo.
pause
exit /b %RESULT%
