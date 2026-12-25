@echo off
setlocal
set "PY_EXE=%~dp0engine\ComfyUI\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo Free ^& Local AI Studio engine is not installed yet!
    echo Run INSTALL_1CLICK.bat first ^(or follow the piece-by-piece instructions in README.md^).
    pause
    exit /b 1
)
"%PY_EXE%" "%~dp0app\server.py" --open-browser %*
if errorlevel 1 (
    echo.
    echo [ERROR] Studio server exited with an error. Review the message above.
    pause
    exit /b 1
)
endlocal
