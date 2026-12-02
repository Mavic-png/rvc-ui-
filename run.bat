@echo off
cd /d "%~dp0"
set "PY="
set "PYW="
if exist "runtime\python.exe" set "PY=%~dp0runtime\python.exe"
if exist "runtime\pythonw.exe" set "PYW=%~dp0runtime\pythonw.exe"
if "%PY%"=="" if exist "..\runtime\python.exe" if exist "..\configs" set "PY=%~dp0..\runtime\python.exe"
if "%PYW%"=="" if exist "..\runtime\pythonw.exe" if exist "..\configs" set "PYW=%~dp0..\runtime\pythonw.exe"
if "%PY%"=="" where python >nul 2>&1 && set "PY=python"
if "%PY%"=="" goto NO_PY

if exist "%~dp0tools\launcher.py" goto USE_LAUNCHER
if not "%PYW%"=="" start "" "%PYW%" -X utf8 "%~dp0rvc_studio_qt.py" & exit /b 0
"%PY%" -X utf8 "%~dp0rvc_studio_qt.py"
set "RC=%errorlevel%"
if not "%RC%"=="0" pause
exit /b %RC%

:USE_LAUNCHER
"%PY%" -X utf8 "%~dp0tools\launcher.py" %*
set "RC=%errorlevel%"
if not "%RC%"=="0" pause
exit /b %RC%

:NO_PY
echo [RVC Studio] Python not found. Put all files in the RVC root folder (next to runtime, assets, configs).
pause
exit /b 1
