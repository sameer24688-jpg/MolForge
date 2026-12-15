@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Launch the MolForge Streamlit workbench from the developer virtualenv.
rem It opens in the default browser at http://localhost:8501.

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo No virtual environment found at .venv\
    echo.
    echo Create it and install the app first:
    echo   uv venv .venv --python 3.12
    echo   uv pip install -e .
    pause
    exit /b 1
)

echo [MolForge] Starting the Streamlit workbench at http://localhost:8501 ...
"%~dp0.venv\Scripts\python.exe" -m rdkitai.cli gui
set EXITCODE=%ERRORLEVEL%
if %EXITCODE% neq 0 (
    echo.
    echo MolForge exited with code %EXITCODE%.
    pause
)
exit /b %EXITCODE%
