@echo off
setlocal
title Path Planner

pushd "%~dp0"
if errorlevel 1 goto directory_error

if not exist "%~dp0setup_environment.ps1" goto missing_setup
if not exist "%~dp0start_path_planner.ps1" goto missing_script
if not exist "%~dp0configs\runtime_config.json" goto missing_config

rem Changes below apply only to this launcher and its child processes.
set "PATH=%~dp0.venv\Scripts;%PATH%"
set "PYTHONUTF8=1"
set "PATH_PLANNER_START_SCRIPT=%~dp0start_path_planner.ps1"
set "PATH_PLANNER_SETUP_SCRIPT=%~dp0setup_environment.ps1"
set "PLANNER_POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%ProgramFiles%\PowerShell\7\pwsh.exe" set "PLANNER_POWERSHELL=%ProgramFiles%\PowerShell\7\pwsh.exe"

echo Starting Path Planner...
echo Config: "%~dp0configs\runtime_config.json"
echo Keep this window open while the service is running.
echo Press Ctrl+C to stop the service.
echo.

"%PLANNER_POWERSHELL%" -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "& $env:PATH_PLANNER_SETUP_SCRIPT; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; & $env:PATH_PLANNER_START_SCRIPT; exit $LASTEXITCODE"
set "PLANNER_EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%PLANNER_EXIT_CODE%"=="0" echo [ERROR] Path Planner exited with code %PLANNER_EXIT_CODE%. See the message above.
if "%PLANNER_EXIT_CODE%"=="0" echo Path Planner has stopped.
popd
pause
exit /b %PLANNER_EXIT_CODE%

:missing_setup
echo [ERROR] Missing environment setup script: "%~dp0setup_environment.ps1"
goto startup_error

:missing_script
echo [ERROR] Missing startup script: "%~dp0start_path_planner.ps1"
goto startup_error

:missing_config
echo [ERROR] Missing configuration: "%~dp0configs\runtime_config.json"
goto startup_error

:startup_error
popd
pause
exit /b 1

:directory_error
echo [ERROR] Cannot open the project directory: "%~dp0"
pause
exit /b 1
