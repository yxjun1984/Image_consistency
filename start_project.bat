@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

set "ROOT=%CD%"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
set "ENV_FILE=%ROOT%\.env"
set "APP_HOST=127.0.0.1"
set "APP_PORT=8000"
set "BROWSER_HOST=127.0.0.1"
set "HEALTH_URL=http://%BROWSER_HOST%:%APP_PORT%/api/health"
set "APP_URL=http://%BROWSER_HOST%:%APP_PORT%/"
set "OUT_LOG=%ROOT%\uvicorn.8000.out.log"
set "ERR_LOG=%ROOT%\uvicorn.8000.err.log"
set "STRICT_HOST=127.0.0.1"
set "STRICT_PORT=9001"
set "STRICT_HEALTH_URL=http://%STRICT_HOST%:%STRICT_PORT%/v1/health"
set "STRICT_OUT_LOG=%ROOT%\uvicorn.9001.out.log"
set "STRICT_ERR_LOG=%ROOT%\uvicorn.9001.err.log"
set "START_STRICT=0"
set "STRICT_ALREADY_RUNNING=0"
set "PHYSICAL_BASE_URL="

echo ============================================================
echo ProductGen one-click startup
echo Project: %ROOT%
echo ============================================================
echo.

if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment Python was not found:
    echo         %PYTHON%
    echo.
    echo Create it first:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "%ENV_FILE%" (
    echo [ERROR] .env was not found.
    echo Copy .env.example to .env and fill in required settings.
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
    if /I "!KEY!"=="SEGMENTATION_BACKEND" if /I "!VALUE!"=="physical" set "START_STRICT=1"
    if /I "!KEY!"=="CONTROL_BACKEND" if /I "!VALUE!"=="physical" set "START_STRICT=1"
    if /I "!KEY!"=="PHYSICAL_PIPELINE_BASE_URL" set "PHYSICAL_BASE_URL=!VALUE!"
)

if not "%PHYSICAL_BASE_URL%"=="" (
    echo %PHYSICAL_BASE_URL% | findstr /I /C:"127.0.0.1:%STRICT_PORT%" /C:"localhost:%STRICT_PORT%" >nul
    if errorlevel 1 set "START_STRICT=0"
)

if "%APP_HOST%"=="0.0.0.0" (
    set "BROWSER_HOST=127.0.0.1"
) else (
    set "BROWSER_HOST=%APP_HOST%"
)

set "HEALTH_URL=http://%BROWSER_HOST%:%APP_PORT%/api/health"
set "APP_URL=http://%BROWSER_HOST%:%APP_PORT%/"

echo Python: %PYTHON%
echo URL:    %APP_URL%
echo Logs:   %OUT_LOG%
echo         %ERR_LOG%
if "%START_STRICT%"=="1" (
    echo Strict service: %STRICT_HEALTH_URL%
    echo Strict logs:    %STRICT_OUT_LOG%
    echo                 %STRICT_ERR_LOG%
) else (
    echo Strict service: not started by this script
)
echo.

echo Checking for an existing service on port %APP_PORT%...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ports = Get-NetTCPConnection -LocalPort %APP_PORT% -State Listen -ErrorAction SilentlyContinue; foreach ($p in $ports) { try { Stop-Process -Id $p.OwningProcess -Force -ErrorAction Stop; Write-Host ('Stopped old process PID ' + $p.OwningProcess) } catch { Write-Host ('Could not stop PID ' + $p.OwningProcess + ': ' + $_.Exception.Message) } }"

if "%START_STRICT%"=="1" (
    echo Checking strict service health...
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "try { $r=Invoke-WebRequest -UseBasicParsing '%STRICT_HEALTH_URL%' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1"
    if not errorlevel 1 (
        set "STRICT_ALREADY_RUNNING=1"
        echo Reusing existing strict service on port %STRICT_PORT%.
    )
)

if "%START_STRICT%"=="1" if not "!STRICT_ALREADY_RUNNING!"=="1" (
    echo Checking for an existing strict service on port %STRICT_PORT%...
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "$ports = Get-NetTCPConnection -LocalPort %STRICT_PORT% -State Listen -ErrorAction SilentlyContinue; foreach ($p in $ports) { try { Stop-Process -Id $p.OwningProcess -Force -ErrorAction Stop; Write-Host ('Stopped old strict PID ' + $p.OwningProcess) } catch { Write-Host ('Could not stop strict PID ' + $p.OwningProcess + ': ' + $_.Exception.Message) } }"
)

if exist "%OUT_LOG%" del /f /q "%OUT_LOG%" >nul 2>nul
if exist "%ERR_LOG%" del /f /q "%ERR_LOG%" >nul 2>nul
if not "!STRICT_ALREADY_RUNNING!"=="1" (
    if exist "%STRICT_OUT_LOG%" del /f /q "%STRICT_OUT_LOG%" >nul 2>nul
    if exist "%STRICT_ERR_LOG%" del /f /q "%STRICT_ERR_LOG%" >nul 2>nul
)

if "%START_STRICT%"=="1" if not "!STRICT_ALREADY_RUNNING!"=="1" (
    echo Starting strict physical pipeline service...
    start "ProductGen Strict Service" /MIN cmd /k ""%PYTHON%" -m uvicorn backend.strict_diffusion_service:app --host %STRICT_HOST% --port %STRICT_PORT% 1>"%STRICT_OUT_LOG%" 2>"%STRICT_ERR_LOG%""

    echo Waiting for strict service port...
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "$ok=$false; for ($i=1; $i -le 45; $i++) { $c=Get-NetTCPConnection -LocalPort %STRICT_PORT% -State Listen -ErrorAction SilentlyContinue; if ($c) { $ok=$true; break }; Start-Sleep -Seconds 1 }; if (-not $ok) { exit 1 }"

    if errorlevel 1 (
        echo.
        echo [ERROR] Strict service did not start listening.
        echo Open this log:
        echo   %STRICT_ERR_LOG%
        echo Or run manually:
        echo   "%PYTHON%" -m uvicorn backend.strict_diffusion_service:app --host %STRICT_HOST% --port %STRICT_PORT%
        echo.
        pause
        exit /b 1
    )
)

echo Starting FastAPI app...
start "ProductGen Main App" /MIN cmd /k ""%PYTHON%" -m uvicorn backend.main:app --host %APP_HOST% --port %APP_PORT% 1>"%OUT_LOG%" 2>"%ERR_LOG%""

echo Waiting for server health check...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$url='%HEALTH_URL%'; $ok=$false; for ($i=1; $i -le 30; $i++) { try { $r=Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok=$true; break } } catch { Start-Sleep -Seconds 1 } }; if (-not $ok) { exit 1 }"

if errorlevel 1 (
    echo.
    echo [ERROR] Server did not become healthy.
    echo Try running this manually to see the error:
    echo   "%PYTHON%" -m uvicorn backend.main:app --host %APP_HOST% --port %APP_PORT%
    echo.
    pause
    exit /b 1
)

echo Server is ready.
echo Opening browser: %APP_URL%
start "" "%APP_URL%"
echo.
echo Keep the "ProductGen Main App" window open while using the site.
echo Close that window to stop the service.
echo.
pause
