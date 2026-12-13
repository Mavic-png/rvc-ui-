@echo off
cd /d "%~dp0" >nul 2>&1
set "PY="
set "PYW="
if not "%RVC_DIR%"=="" if exist "%RVC_DIR%\runtime\python.exe" (
    set "PY=%RVC_DIR%\runtime\python.exe"
    if exist "%RVC_DIR%\runtime\pythonw.exe" set "PYW=%RVC_DIR%\runtime\pythonw.exe"
)
if "%PY%"=="" if exist "%~dp0runtime\python.exe" (
    set "PY=%~dp0runtime\python.exe"
    if exist "%~dp0runtime\pythonw.exe" set "PYW=%~dp0runtime\pythonw.exe"
)
if "%PY%"=="" if exist "%~dp0..\runtime\python.exe" if exist "%~dp0..\configs" (
    set "PY=%~dp0..\runtime\python.exe"
    if exist "%~dp0..\runtime\pythonw.exe" set "PYW=%~dp0..\runtime\pythonw.exe"
)
if "%PY%"=="" for /f "delims=" %%I in ('where python 2^>nul') do call :TRY_SYS_PY "%%~I"
if "%PY%"=="" goto NO_PY

if exist "%~dp0tools\launcher.py" goto USE_LAUNCHER
if not "%PYW%"=="" (
    start "" "%PYW%" -X utf8 "%~dp0rvc_studio_qt.py" %*
    exit /b 0
)
"%PY%" -X utf8 "%~dp0rvc_studio_qt.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [RVC Studio] Exited with code %RC%. See rvc_studio_qt_error.log for details.
    pause
    exit /b 1
)
exit /b 0

:USE_LAUNCHER
"%PY%" -X utf8 "%~dp0tools\launcher.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [RVC Studio] Exited with code %RC%. See rvc_studio_qt_error.log for details.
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
echo [RVC Studio] Python not found. Put all files in the RVC root folder (next to runtime, assets, configs).
pause
exit /b 1
