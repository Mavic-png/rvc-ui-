@echo off
setlocal
cd /d "%~dp0"

set "VENV=.venv-exe-build"
set "BPY=%VENV%\Scripts\python.exe"

if exist "%BPY%" goto HAVE_VENV
echo [build] Creating build virtual environment...
where python >nul 2>&1
if %errorlevel% neq 0 goto NO_PYTHON
python -m venv "%VENV%"
if %errorlevel% neq 0 exit /b 1
:HAVE_VENV

if "%PIP_INDEX%"=="" set "PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple"
"%BPY%" -c "import PyInstaller" >nul 2>&1
if %errorlevel% equ 0 goto HAVE_PYINSTALLER
echo [build] Installing PyInstaller...
"%BPY%" -m pip install --no-input --disable-pip-version-check pyinstaller -i "%PIP_INDEX%"
if %errorlevel% equ 0 goto HAVE_PYINSTALLER
"%BPY%" -m pip install --no-input --disable-pip-version-check pyinstaller
if %errorlevel% neq 0 exit /b 1
:HAVE_PYINSTALLER

if not exist "rvc_studio.ico" goto NO_ICON
if not exist "tools\exe_launcher.py" goto NO_LAUNCHER

"%BPY%" -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name "RVC Studio" ^
    --icon "%~dp0rvc_studio.ico" ^
    --distpath "%~dp0dist" ^
    --workpath "%~dp0build\exe_launcher" ^
    --specpath "%~dp0build\exe_launcher" ^
    "%~dp0tools\exe_launcher.py"
if %errorlevel% neq 0 exit /b 1

if not exist "dist\RVC Studio.exe" goto NO_OUTPUT
echo.
echo [build] OK: dist\RVC Studio.exe
echo [build] Copy it to your RVC root folder and double-click to launch (same as run.bat).
exit /b 0

:NO_PYTHON
echo [build] Python not found in PATH. Install Python 3.8+ and retry.
exit /b 1

:NO_ICON
echo [build] rvc_studio.ico not found.
exit /b 1

:NO_LAUNCHER
echo [build] tools\exe_launcher.py not found.
exit /b 1

:NO_OUTPUT
echo [build] Build output missing: dist\RVC Studio.exe
exit /b 1
