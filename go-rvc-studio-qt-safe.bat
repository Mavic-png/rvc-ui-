@echo off
cd /d "%~dp0"
set "RVC_CUDA_GRAPH=0"
set "PY="
if exist "runtime\python.exe" set "PY=%~dp0runtime\python.exe"
if "%PY%"=="" if exist "..\runtime\python.exe" if exist "..\configs" set "PY=%~dp0..\runtime\python.exe"
if "%PY%"=="" where python >nul 2>&1 && set "PY=python"
if "%PY%"=="" goto NO_PY

if exist "%~dp0tools\launcher.py" goto USE_LAUNCHER
"%PY%" -X utf8 "%~dp0rvc_studio_qt.py"
set "RC=%errorlevel%"
if not "%RC%"=="0" pause
exit /b %RC%

:USE_LAUNCHER
"%PY%" -X utf8 "%~dp0tools\launcher.py" --safe %*
set "RC=%errorlevel%"
if not "%RC%"=="0" pause
exit /b %RC%

:NO_PY
echo [RVC Studio Safe Mode] Python not found. Put all files in the RVC root folder (next to runtime, assets, configs).
pause
exit /b 1
