@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

set "ROOT=%CD%"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
set "ENV_FILE=%ROOT%\.env"
set "APP_HOST=127.0.0.1"
set "APP_PORT=8000"
set "START_STRICT=0"
set "PHYSICAL_BASE_URL="

if /I "%~1"=="--dry-run" (
    set "DRY_RUN=1"
) else (
    set "DRY_RUN=0"
)

echo ============================================================
echo Product image generation demo startup
echo Project: %ROOT%
echo ============================================================
echo.

if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment Python was not found:
    echo         %PYTHON%
    echo.
    echo Create it first, for example:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "%ENV_FILE%" (
    echo [ERROR] .env was not found.
    echo.
    echo Copy .env.example to .env and fill in required API keys/settings.
    echo.
    pause
    exit /b 1
)

for /f "usebackq tokens=1,* delims==" %%A in ("%ENV_FILE%") do (
    set "KEY=%%A"
    set "VALUE=%%B"
    if /I "!KEY!"=="HOST" set "APP_HOST=!VALUE!"
    if /I "!KEY!"=="PORT" set "APP_PORT=!VALUE!"
    if /I "!KEY!"=="PHYSICAL_PIPELINE_REQUIRED" if /I "!VALUE!"=="true" set "START_STRICT=1"
    if /I "!KEY!"=="GENERATION_BACKEND" if /I "!VALUE!"=="physical" set "START_STRICT=1"
    if /I "!KEY!"=="PHYSICAL_PIPELINE_BASE_URL" set "PHYSICAL_BASE_URL=!VALUE!"
)

if "%APP_HOST%"=="0.0.0.0" set "BROWSER_HOST=127.0.0.1"
if not "%APP_HOST%"=="0.0.0.0" set "BROWSER_HOST=%APP_HOST%"

if not "%PHYSICAL_BASE_URL%"=="" (
    echo %PHYSICAL_BASE_URL% | findstr /I /C:"127.0.0.1:9001" /C:"localhost:9001" >nul
    if errorlevel 1 set "START_STRICT=0"
)

echo Python: %PYTHON%
echo Main app: http://%BROWSER_HOST%:%APP_PORT%
if "%START_STRICT%"=="1" (
    echo Strict diffusion service: enabled by .env
) else (
    echo Strict diffusion service: not started by this script
)
echo.

if "%DRY_RUN%"=="1" (
    echo Dry run complete.
    exit /b 0
)

if "%START_STRICT%"=="1" (
    echo Starting strict diffusion service window...
    start "Strict Diffusion Service" cmd /k "cd /d ^"%ROOT%^" && ^"%PYTHON%^" -m uvicorn backend.strict_diffusion_service:app --host 127.0.0.1 --port 9001"
    timeout /t 3 /nobreak >nul
)

echo Starting main FastAPI app window...
start "ProductGen Main App" cmd /k "cd /d ^"%ROOT%^" && ^"%PYTHON%^" -m uvicorn backend.main:app --host %APP_HOST% --port %APP_PORT%"

timeout /t 3 /nobreak >nul
start "" "http://%BROWSER_HOST%:%APP_PORT%"

echo Startup commands have been launched.
echo Close the opened command windows to stop the services.
echo.
pause
