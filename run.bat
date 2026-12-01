@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY="
set "PYW="
if exist "runtime\python.exe" (
    set "PY=%~dp0runtime\python.exe"
    if exist "runtime\pythonw.exe" set "PYW=%~dp0runtime\pythonw.exe"
) else if exist "..\runtime\python.exe" if exist "..\configs" (
    set "PY=%~dp0..\runtime\python.exe"
    if exist "..\runtime\pythonw.exe" set "PYW=%~dp0..\runtime\pythonw.exe"
) else (
    where python >nul 2>&1 && set "PY=python"
)

if "%PY%"=="" (
    echo [RVC Studio] 未找到 RVC 内置 runtime\python.exe，也未检测到系统 Python。
    echo 请确认已将全部文件平铺放进原版 RVC 根目录（与 runtime、assets、configs 同级）。
    pause
    exit /b 1
)

if not exist "configs" if not exist "..\configs" (
    echo [RVC Studio] 警告：当前目录与上一级目录均未找到原版 RVC 的 configs 文件夹。
    echo 请将本软件文件直接覆盖放入原版 RVC 根目录（不要放进空目录）。
    pause
    exit /b 1
)

"%PY%" -c "import PySide6" >nul 2>&1
if errorlevel 1 (
    echo [RVC Studio] 检测到当前 RVC 运行环境尚未安装 PySide6，正在自动安装...
    echo              目标解释器：%PY%
    "%PY%" -m pip install PySide6 -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    if errorlevel 1 (
        echo [RVC Studio] 镜像源安装失败，正在尝试官方 PyPI 源...
        "%PY%" -m pip install PySide6
    )
    "%PY%" -c "import PySide6" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo [RVC Studio] PySide6 自动安装失败，请检查网络后在 RVC 根目录手动执行：
        echo   "%PY%" -m pip install PySide6
        pause
        exit /b 1
    )
)

if not "%PYW%"=="" (
    start "" "%PYW%" -X utf8 "%~dp0rvc_studio_qt.py"
) else (
    "%PY%" -X utf8 "%~dp0rvc_studio_qt.py"
    if errorlevel 1 pause
)
