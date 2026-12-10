@echo off
setlocal enabledelayedexpansion
title CCTV Vision AI

REM ============================================================
REM  CCTV Vision AI - launcher
REM
REM  Activates the prepared virtual environment and starts the
REM  local Streamlit application on 127.0.0.1 only.
REM  Works offline. No administrator rights required.
REM  Paths containing spaces are handled.
REM
REM  Port conflicts are handled safely: this script never kills a
REM  process it did not start. If the preferred port is taken it
REM  starts on the next free port instead.
REM ============================================================

cd /d "%~dp0"
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"

set "VENV_PY=%APP_DIR%\.venv\Scripts\python.exe"
set "BIND_HOST=127.0.0.1"
set "FIRST_PORT=8501"

echo.
echo ============================================================
echo   CCTV Vision AI - Intelligent Surveillance ^& Incident Analysis
echo ============================================================

REM ---------- prerequisites ----------
if not exist "%VENV_PY%" (
    echo.
    echo [ERROR] The virtual environment is missing.
    echo.
    echo   Run setup.bat first to install dependencies.
    echo.
    pause
    exit /b 1
)

if not exist "%APP_DIR%\app.py" (
    echo [ERROR] app.py not found in "%APP_DIR%".
    pause
    exit /b 1
)

REM ---------- locate the original research assets (one level up) ----------
if not exist "%APP_DIR%\..\TASK-1 T_ID20_IMMEDIATE_EVIDENCE_CAPTURE" (
    echo.
    echo [WARN] The original internship folders were not found one level above
    echo        this application directory:
    echo          "%APP_DIR%\.."
    echo.
    echo        The application will start, but checkpoint verification and
    echo        historical browsing will report the files as missing.
    echo.
)

REM ---------- pick a free port (never terminate anything) ----------
REM  netstat reports every LISTENING socket; we test candidate ports in order
REM  and use the first one that nobody is listening on. No process is killed,
REM  so an unrelated service on 8501 is left untouched.
echo [1/2] Looking for a free port starting at %FIRST_PORT% ...
call :pick_port %FIRST_PORT%
if not defined PORT (
    echo.
    echo [ERROR] No free port found in the range %FIRST_PORT%-%FIRST_PORT%+19.
    echo.
    echo   Close some applications, or edit FIRST_PORT in run.bat.
    echo.
    pause
    exit /b 1
)
if not "%PORT%"=="%FIRST_PORT%" (
    echo       Port %FIRST_PORT% is already in use by another program.
    echo       Starting on port %PORT% instead. Nothing was terminated.
) else (
    echo       Using port %PORT%.
)

REM ---------- device note ----------
echo [2/2] Starting the server ...
"%VENV_PY%" -c "import torch; print('      Device: CUDA available' if torch.cuda.is_available() else '      Device: CPU (no CUDA device detected)')" 2>nul

echo.
echo   URL: http://%BIND_HOST%:%PORT%
echo   Bound to %BIND_HOST% only - not reachable from the network.
echo   Close this window or press Ctrl+C to stop the server.
echo ============================================================
echo.

REM ---------- launch ----------
start "" "http://%BIND_HOST%:%PORT%"
"%VENV_PY%" -m streamlit run "%APP_DIR%\app.py" ^
    --server.port %PORT% ^
    --server.address %BIND_HOST% ^
    --server.headless true ^
    --browser.gatherUsageStats false

set "EXITCODE=%ERRORLEVEL%"
echo.
if not "%EXITCODE%"=="0" (
    echo [ERROR] The application exited with code %EXITCODE%.
    echo.
    echo   Diagnostics:
    echo     .venv\Scripts\python.exe scripts\verify_environment.py
    echo     .venv\Scripts\python.exe scripts\inspect_checkpoints.py
    echo.
    echo   If the port was taken, run.bat automatically tries the next one.
    echo   If startup still fails, check the messages above.
    echo.
) else (
    echo Application stopped.
)
pause
endlocal
exit /b 0


REM ============================================================
REM  :pick_port  <start_port>
REM  Sets PORT to the first port in [start, start+19] with no
REM  LISTENING socket. Reads netstat output only - nothing is
REM  terminated, and no elevated rights are needed.
REM  A LISTENING socket is matched as  ":<port> " followed by more
REM  fields, which avoids matching a local port that is merely in
REM  a TIME_WAIT/ESTABLISHED state on a different purpose.
REM ============================================================
:pick_port
set "CAND=%~1"
set "LAST="
for /l %%I in (1,1,20) do (
    if not defined LAST (
        netstat -ano -p TCP 2>nul | findstr /r /c:":!CAND! .*LISTENING" >nul 2>&1
        if errorlevel 1 (
            set "PORT=!CAND!"
            set "LAST=1"
        ) else (
            set /a CAND=!CAND!+1
        )
    )
)
exit /b 0
