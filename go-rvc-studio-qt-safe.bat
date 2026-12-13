@echo off
cd /d "%~dp0" >nul 2>&1
set "RVC_CUDA_GRAPH=0"
set "PY="
if not "%RVC_DIR%"=="" if exist "%RVC_DIR%\runtime\python.exe" set "PY=%RVC_DIR%\runtime\python.exe"
if "%PY%"=="" if exist "%~dp0runtime\python.exe" set "PY=%~dp0runtime\python.exe"
if "%PY%"=="" if exist "%~dp0..\runtime\python.exe" if exist "%~dp0..\configs" set "PY=%~dp0..\runtime\python.exe"
if "%PY%"=="" for /f "delims=" %%I in ('where python 2^>nul') do call :TRY_SYS_PY "%%~I"
if "%PY%"=="" goto NO_PY

if exist "%~dp0tools\launcher.py" goto USE_LAUNCHER
echo [RVC Studio Safe Mode] Python: %PY%
"%PY%" -X utf8 "%~dp0rvc_studio_qt.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [RVC Studio Safe Mode] Exited with code %RC%. See rvc_studio_qt_error.log for details.
    pause
    exit /b 1
)
exit /b 0

:USE_LAUNCHER
echo [RVC Studio Safe Mode] Python: %PY%
"%PY%" -X utf8 "%~dp0tools\launcher.py" --safe %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [RVC Studio Safe Mode] Exited with code %RC%. See rvc_studio_qt_error.log for details.
    pause
    exit /b 1
)
exit /b 0

:TRY_SYS_PY
if not "%PY%"=="" exit /b 0
echo "%~1" | findstr /i "WindowsApps" >nul && exit /b 0
"%~1" -c "import sys" >nul 2>&1 && set "PY=%~1"
exit /b 0

:NO_PY
echo [RVC Studio Safe Mode] Python not found. Put all files in the RVC root folder (next to runtime, assets, configs).
pause
exit /b 1
