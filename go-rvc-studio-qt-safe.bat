@echo off
rem Safe mode & diagnostic console: disables CUDA Graph and keeps stderr visible on crash.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "RVC_CUDA_GRAPH=0"

set "PY="
if exist "runtime\python.exe" (
    set "PY=%~dp0runtime\python.exe"
) else if exist "..\runtime\python.exe" if exist "..\configs" (
    set "PY=%~dp0..\runtime\python.exe"
) else (
    where python >nul 2>&1 && set "PY=python"
)

if "%PY%"=="" (
    echo [RVC Studio 安全模式] 未找到 RVC 内置 runtime\python.exe 或系统 Python。
    echo 请确认已将全部文件平铺放进原版 RVC 根目录（与 runtime、assets、configs 同级）。
    pause
    exit /b 1
)

if not exist "configs" if not exist "..\configs" (
    echo [RVC Studio 安全模式] 未找到原版 RVC 的 configs 目录，请将文件平铺放进原版 RVC 根目录。
    pause
    exit /b 1
)

"%PY%" -c "import PySide6" >nul 2>&1
if errorlevel 1 (
    echo [RVC Studio 安全模式] 检测到当前环境缺少 PySide6，正在自动安装到：%PY%
    "%PY%" -m pip install PySide6 -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    if errorlevel 1 "%PY%" -m pip install PySide6
)

echo [RVC Studio 安全模式] 正在启动（已关闭 CUDA Graph，保留报错窗口便于排查）...
"%PY%" -X utf8 "%~dp0rvc_studio_qt.py"
if errorlevel 1 (
    echo.
    echo [RVC Studio 安全模式] 启动或运行异常退出，完整日志见 rvc_studio_qt_error.log
    pause
)
