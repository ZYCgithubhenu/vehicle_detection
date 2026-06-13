@echo off
chcp 65001 >nul
title 车辆检测系统

echo ============================================================
echo   车辆检测系统 - 一键启动
echo ============================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

pip show fastapi >nul 2>&1
if errorlevel 1 (
    echo 正在安装依赖...
    pip install -r requirements.txt
)

echo 正在启动服务...
echo 浏览器将自动打开 http://localhost:8000
echo 按 Ctrl+C 停止服务
echo.

python -m web.launch

pause
