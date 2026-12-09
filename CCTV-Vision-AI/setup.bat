@echo off
setlocal enabledelayedexpansion
title CCTV Vision AI - Setup

REM ============================================================
REM  CCTV Vision AI - first-time setup
REM
REM  Creates a local virtual environment, installs the pinned
REM  dependencies, verifies both trained checkpoints and prints
REM  a clear READY / NOT READY verdict.
REM
REM  Requires Python 3.11. The pinned scientific stack (numpy 2.4,
REM  pandas 3.1, scikit-learn 1.9, pillow 13, streamlit 1.68)
REM  publishes no wheels for Python 3.10, so 3.10 will fail.
REM
REM  Internet is needed for THIS step only. After it completes,
REM  run.bat works with networking disabled.
REM ============================================================

cd /d "%~dp0"
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"

echo.
echo ============================================================
echo   CCTV Vision AI - Intelligent Surveillance ^& Incident Analysis
echo   Setup
echo ============================================================
echo   Project directory: "%APP_DIR%"
echo.

REM ---------- locate a usable Python ----------
set "PY_CMD="
where py >nul 2>&1
if not errorlevel 1 (
    py -3.11 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=py -3.11"
    ) else (
        py -3 -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,11) else 1)" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -3"
    )
)
if not defined PY_CMD (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [ERROR] Python was not found on this system.
    echo.
    echo   Install Python 3.10 or 3.11 from https://www.python.org/downloads/
    echo   During installation, tick "Add python.exe to PATH".
    echo   Then run this file again.
    echo.
    pause
    exit /b 1
)

echo [1/6] Checking Python version...
%PY_CMD% -c "import sys; v=sys.version_info; print('      Python %d.%d.%d  ->  %s' % (v[0],v[1],v[2],sys.executable)); sys.exit(0 if v[:2]==(3,11) else 1)"
if errorlevel 1 (
    echo.
    echo [ERROR] Python 3.11 is required.
    echo.
    echo         The pinned scientific stack has no Python 3.10 wheels,
    echo         and Python 3.12+ is untested with torch 2.3.1.
    echo.
    echo         Install Python 3.11 from:
    echo           https://www.python.org/downloads/release/python-3119/
    echo         During installation tick "Add python.exe to PATH".
    echo.
    pause
    exit /b 1
)

REM ---------- virtual environment ----------
echo.
echo [2/6] Preparing the virtual environment...
if exist ".venv\Scripts\python.exe" (
    echo       Existing .venv found - reusing it.
) else (
    echo       Creating .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo.
        echo [ERROR] Could not create the virtual environment.
        echo         On Debian/Ubuntu this needs the python3-venv package;
        echo         on Windows, check that your Python install includes venv.
        echo.
        pause
        exit /b 1
    )
)

set "VENV_PY=%APP_DIR%\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment interpreter missing at "%VENV_PY%"
    pause
    exit /b 1
)

REM ---------- dependencies ----------
echo.
echo [3/6] Upgrading pip...
"%VENV_PY%" -m pip install --upgrade pip --quiet
if errorlevel 1 (
    echo [WARN] pip upgrade failed - continuing with the existing version.
)

echo.
echo [4/6] Installing dependencies (this can take several minutes)...
echo       Torch is installed from the default index; a CUDA-capable build
echo       will use the GPU automatically, otherwise CPU is used.
echo.
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Dependency installation failed.
    echo.
    echo   Common causes:
    echo     - no internet connection during setup
    echo     - a proxy or firewall blocking pypi.org
    echo     - a Python version newer than the pinned packages support
    echo.
    echo   Try again, or install manually:
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

REM ---------- verify ----------
echo.
echo [5/6] Verifying the environment and both trained checkpoints...
"%VENV_PY%" scripts\verify_environment.py
if errorlevel 1 (
    echo.
    echo [ERROR] Environment verification failed - see the output above.
    echo         The application will not launch until this passes.
    echo.
    pause
    exit /b 1
)

echo.
echo [6/6] Setup complete.
echo.
echo ============================================================
echo   READY
echo.
echo   Start the application with:   run.bat
echo   Then open:                    http://localhost:8501
echo.
echo   This installation now works without internet access.
echo ============================================================
echo.
pause
endlocal
