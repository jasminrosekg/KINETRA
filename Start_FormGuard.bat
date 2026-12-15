@echo off
setlocal
cd /d "%~dp0"
title FormGuard AI

:: Clean up incomplete .venv from any previous failed setup
if exist ".venv" if not exist ".venv\Scripts\python.exe" (
    rmdir /s /q ".venv"
)

set "READY_PY="
set "READY_ARGS="
set "FALLBACK_PY="
set "FALLBACK_ARGS="

:: 1. Reuse existing valid project .venv first
if exist ".venv\Scripts\python.exe" call :try_python ".venv\Scripts\python.exe"

:: 2. Check Windows py launcher across registered Python 3 versions
call :try_python "py" "-3"
for %%V in (3.14 3.13 3.12 3.11 3.10 3.9) do (
    call :try_python "py" "-%%V"
)

:: 3. Query Windows Registry (same method VS Code uses to locate Python)
call :check_reg "HKCU\Software\Python\PythonCore"
call :check_reg "HKLM\Software\Python\PythonCore"
call :check_reg "HKLM\Software\WOW6432Node\Python\PythonCore"

:: 4. Check all python / python3.x executables on PATH (including Store installs, skipping MSYS2)
for %%E in (python python3 python3.14 python3.13 python3.12 python3.11 python3.10 python3.9) do (
    for /f "delims=" %%P in ('where %%E 2^>nul') do call :try_python "%%~fP"
)

:: 5. Check standard & custom folders on C: and D:
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*" "%LOCALAPPDATA%\Python\pythoncore-3.*") do (
    if exist "%%~fD\python.exe" call :try_python "%%~fD\python.exe"
)
if exist "%LOCALAPPDATA%\Python\bin\python.exe" call :try_python "%LOCALAPPDATA%\Python\bin\python.exe"
for /d %%D in ("C:\Python3*" "D:\Python3*" "D:\Apps\Python3*" "D:\Software\Python3*" "%ProgramFiles%\Python3*" "D:\Program Files\Python3*") do (
    if exist "%%~fD\python.exe" call :try_python "%%~fD\python.exe"
)
for /d %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\anaconda3" "D:\miniconda3" "D:\anaconda3") do (
    if exist "%%~fD\python.exe" call :try_python "%%~fD\python.exe"
)

if defined READY_PY goto :ensure_adaption

if not defined FALLBACK_PY (
    echo [ERROR] Native Windows Python 3.9+ with pip was not found.
    echo Install Python from https://www.python.org/downloads/ and run this file again.
    pause
    exit /b 1
)

echo Using native Python: "%FALLBACK_PY%" %FALLBACK_ARGS%
echo Setting up isolated Python environment ^(.venv^)...
"%FALLBACK_PY%" %FALLBACK_ARGS% -m venv .venv >nul 2>nul

if exist ".venv\Scripts\python.exe" (
    set "READY_PY=.venv\Scripts\python.exe"
    set "READY_ARGS="
    set "PIP_EXTRA="
) else (
    set "READY_PY=%FALLBACK_PY%"
    set "READY_ARGS=%FALLBACK_ARGS%"
    set "PIP_EXTRA=--user"
)

echo Installing required libraries (first-time setup)...
"%READY_PY%" %READY_ARGS% -m pip install %PIP_EXTRA% --upgrade pip --quiet
"%READY_PY%" %READY_ARGS% -m pip install %PIP_EXTRA% opencv-python mediapipe numpy adaption
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check internet connection and try again.
    pause
    exit /b 1
)

:ensure_adaption
"%READY_PY%" %READY_ARGS% -c "import adaption" >nul 2>nul
if errorlevel 1 (
    echo Installing Adaption AI SDK...
    "%READY_PY%" %READY_ARGS% -m pip install --quiet adaption >nul 2>nul
)

echo Launching FormGuard AI with: "%READY_PY%" %READY_ARGS%
echo Open http://localhost:8000 in your browser if it does not open automatically.
"%READY_PY%" %READY_ARGS% formguard.py
pause
exit /b 0

:check_reg
if defined READY_PY goto :eof
for /f "tokens=2*" %%A in ('reg query "%~1" /s /v ExecutablePath 2^>nul ^| findstr /i "ExecutablePath"') do (
    if exist "%%~B" call :try_python "%%~B"
)
for /f "tokens=2*" %%A in ('reg query "%~1" /s /ve 2^>nul ^| findstr /i "REG_SZ"') do (
    if exist "%%~B\python.exe" call :try_python "%%~B\python.exe"
)
goto :eof

:try_python
if defined READY_PY goto :eof
set "CAND=%~1"
set "CARGS=%~2"
"%CAND%" %CARGS% -c "import sys; exe=sys.executable.lower(); assert sys.version_info >= (3,9) and 'msys' not in exe and 'mingw' not in exe and 'cygwin' not in exe" >nul 2>nul
if errorlevel 1 goto :eof

"%CAND%" %CARGS% -c "import cv2, mediapipe, numpy" >nul 2>nul
if not errorlevel 1 (
    set "READY_PY=%CAND%"
    set "READY_ARGS=%CARGS%"
    goto :eof
)

if not defined FALLBACK_PY (
    "%CAND%" %CARGS% -c "import pip" >nul 2>nul
    if not errorlevel 1 (
        set "FALLBACK_PY=%CAND%"
        set "FALLBACK_ARGS=%CARGS%"
    )
)
goto :eof