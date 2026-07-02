@echo off
setlocal EnableExtensions

chcp 65001 >nul

cd /d "%~dp0"

echo ============================================================
echo ProductGen - One Click Start
echo Root: %CD%
echo ============================================================
echo.

if not exist "start_project.bat" (
    echo [ERROR] start_project.bat not found in:
    echo %CD%
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found:
    echo   .venv\Scripts\python.exe
    echo.
    echo Create it first:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist ".env" (
    echo [ERROR] .env not found.
    echo.
    echo Create it from .env.example and fill your API keys:
    echo   copy .env.example .env
    echo.
    pause
    exit /b 1
)

echo Starting project...
echo.
call "%~dp0start_project.bat"
