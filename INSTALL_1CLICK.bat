@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "UNATTENDED=0"
set "PACK_ARG="
set "CUDA_ARG=auto"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--unattended" (
    set "UNATTENDED=1"
    if "!PACK_ARG!"=="" set "PACK_ARG=auto"
    shift
    goto parse_args
)
if /I "%~1"=="--no-pause" (
    set "UNATTENDED=1"
    shift
    goto parse_args
)
if /I "%~1"=="--pack" (
    set "PACK_ARG=%~2"
    set "UNATTENDED=1"
    shift
    shift
    goto parse_args
)
if /I "%~1"=="--cuda" (
    set "CUDA_ARG=%~2"
    shift
    shift
    goto parse_args
)
if /I "%~1"=="--help" (
    echo Usage: INSTALL_1CLICK.bat [--unattended] [--pack auto^|recommended^|recommended-illustrious^|light^|image-only^|image-illustrious^|video-14b^|video-5b^|skip] [--cuda auto^|cu130^|cu128^|cu126^|cu124^|cpu]
    exit /b 0
)
shift
goto parse_args
:args_done

echo ============================================================================
echo   GRAPHLESS - 1-CLICK WINDOWS INSTALLER (FREE, LOCAL ^& UNCENSORED)
echo   Image Gen (SDXL / Illustrious) + Pose/Depth ControlNet + Video Gen (Wan 2.2)
echo ============================================================================
echo.

set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\uv;%LOCALAPPDATA%\Microsoft\WinGet\Links;C:\Program Files\Git\cmd;%LOCALAPPDATA%\Programs\Git\cmd;%PATH%"

where git >nul 2>&1
if errorlevel 1 (
    where winget >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Git is not installed and winget was not found. Install Git from https://git-scm.com/
        if "!UNATTENDED!"=="0" pause
        exit /b 1
    )
    echo [INFO] Installing Git via winget...
    winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
)

where uv >nul 2>&1
if errorlevel 1 (
    where winget >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] uv is not installed and winget was not found. Install uv from https://docs.astral.sh/uv/
        if "!UNATTENDED!"=="0" pause
        exit /b 1
    )
    echo [INFO] Installing uv package manager via winget...
    winget install --id astral-sh.uv -e --source winget --accept-package-agreements --accept-source-agreements
)

set "UV_EXE="
for %%U in (
    "uv"
    "%USERPROFILE%\.local\bin\uv.exe"
    "%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe"
    "%LOCALAPPDATA%\uv\uv.exe"
    "%USERPROFILE%\.cargo\bin\uv.exe"
) do (
    if "!UV_EXE!"=="" (
        where %%U >nul 2>&1 && set "UV_EXE=%%~U"
        if exist "%%~U" set "UV_EXE=%%~U"
    )
)

if "!UV_EXE!"=="" (
    echo [ERROR] Could not locate uv after installation. Open a new terminal or install uv via: winget install --id astral-sh.uv -e
    if "!UNATTENDED!"=="0" pause
    exit /b 1
)

echo [Step 1/3] Setting up ComfyUI engine + isolated CUDA Python environment (--cuda !CUDA_ARG!)...
"!UV_EXE!" run --python 3.12 scripts\install_engine.py --cuda !CUDA_ARG!
if errorlevel 1 (
    echo [ERROR] Engine install failed. Check internet connection, Git, and NVIDIA drivers.
    if "!UNATTENDED!"=="0" pause
    exit /b 1
)

set "VENV_PY=%~dp0engine\ComfyUI\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Python virtual environment was not created at %VENV_PY%
    if "!UNATTENDED!"=="0" pause
    exit /b 1
)

if not "!PACK_ARG!"=="" (
    if /I "!PACK_ARG!"=="skip" (
        echo [Step 2/3] Skipping model downloads as requested ^(--pack skip^).
        goto verify_step
    )
    echo [Step 2/3] Downloading model pack: !PACK_ARG! ...
    "%VENV_PY%" scripts\download_models.py --pack !PACK_ARG!
    if errorlevel 1 (
        echo [ERROR] Model download interrupted or failed. Re-run INSTALL_1CLICK.bat to resume ^(verified files are skipped^).
        if "!UNATTENDED!"=="0" pause
        exit /b 1
    )
    goto verify_step
)

echo.
echo [Step 2/3] Detecting your GPU, VRAM, System RAM, and free disk space...
"%VENV_PY%" scripts\download_models.py --recommend
set "DEF_CHOICE=6"
for /f "usebackq delims=" %%R in (`"%VENV_PY%" scripts\download_models.py --recommend-choice`) do set "DEF_CHOICE=%%R"
echo.
echo Choose which model pack to download from HuggingFace:
echo   [1] Recommended Full Pack (SDXL Base + ControlNet Pose/Depth + Wan 2.2 14B I2V) [~44.7 GB, 16GB+ VRAM ^& 32GB+ RAM]
echo   [2] Uncensored Anime Full Pack (Illustrious-XL + ControlNet + Wan 2.2 14B I2V) [~44.7 GB, 16GB+ VRAM ^& 32GB+ RAM]
echo   [3] Video Upgrade Only (Wan 2.2 14B I2V + LightX2V 4-Step) [~35.4 GB, 16GB+ VRAM ^& 32GB+ RAM]
echo   [4] Lightweight / 12GB VRAM Pack (SDXL Base + ControlNet + Wan 2.2 5B TI2V) [~26.1 GB, 12GB+ VRAM ^& 16GB+ RAM]
echo   [5] Image + ControlNet Only (No Video Models) [~9.2 GB, 8GB+ VRAM]
echo   [6] Skip downloads for now (I will bring or link my own checkpoints / LoRAs)
echo.
:ask_pack_choice
set "CHOICE="
set /p "CHOICE=Enter choice [1-6] (hardware default !DEF_CHOICE!): "
if "!CHOICE!"=="" set "CHOICE=!DEF_CHOICE!"

if "!CHOICE!"=="1" (
    "%VENV_PY%" scripts\download_models.py --pack recommended
) else if "!CHOICE!"=="2" (
    "%VENV_PY%" scripts\download_models.py --pack recommended-illustrious
) else if "!CHOICE!"=="3" (
    "%VENV_PY%" scripts\download_models.py --pack video-14b
) else if "!CHOICE!"=="4" (
    "%VENV_PY%" scripts\download_models.py --pack light
) else if "!CHOICE!"=="5" (
    "%VENV_PY%" scripts\download_models.py --pack image-only
) else if "!CHOICE!"=="6" (
    echo Skipping model download.
) else (
    echo [WARN] Invalid selection "!CHOICE!". Please enter a number from 1 to 6.
    goto ask_pack_choice
)
if errorlevel 1 (
    echo [ERROR] Model download interrupted or failed. Re-run INSTALL_1CLICK.bat to resume ^(already-verified files are skipped^).
    pause
    exit /b 1
)

:verify_step
echo.
echo [Step 3/3] Running post-install self-test...
"%VENV_PY%" app\server.py --self-test
if errorlevel 1 (
    echo [ERROR] Post-install self-test reported an issue.
    if "!UNATTENDED!"=="0" pause
    exit /b 1
)

echo.
echo [SUCCESS] Setup complete! Run LAUNCH_STUDIO.bat anytime to open http://127.0.0.1:7865.
if "!UNATTENDED!"=="0" pause
endlocal
