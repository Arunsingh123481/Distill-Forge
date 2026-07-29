@echo off
setlocal EnableExtensions

pushd "%~dp0" >nul
set "DF_LAUNCH_NO_BROWSER=0"
set "DF_LAUNCH_OFFLINE=0"
set "DF_LAUNCH_WITH_TRAINING=0"
if not defined DF_HOST set "DF_HOST=127.0.0.1"
if not defined DF_PORT set "DF_PORT=8000"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--no-browser" (
    set "DF_LAUNCH_NO_BROWSER=1"
    shift
    goto parse_args
)
if /I "%~1"=="--offline" (
    set "DF_LAUNCH_OFFLINE=1"
    shift
    goto parse_args
)
if /I "%~1"=="--with-training" (
    set "DF_LAUNCH_WITH_TRAINING=1"
    shift
    goto parse_args
)
if /I "%~1"=="--host" (
    if "%~2"=="" goto missing_value
    set "DF_HOST=%~2"
    shift
    shift
    goto parse_args
)
if /I "%~1"=="--port" (
    if "%~2"=="" goto missing_value
    set "DF_PORT=%~2"
    shift
    shift
    goto parse_args
)
if /I "%~1"=="--help" goto help
echo [Distill Forge] Unknown option: %~1
echo Run start_distill_forge.bat --help for usage.
goto fail

:missing_value
echo [Distill Forge] Missing value after %~1.
goto fail

:args_done
set "DF_VENV_DIR=%CD%\.venv"
set "DF_VENV_PY=%CD%\.venv\Scripts\python.exe"

if not exist "%DF_VENV_PY%" (
    call :create_project_venv
    if errorlevel 1 goto fail
) else (
    "%DF_VENV_PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if errorlevel 1 (
        echo [Distill Forge] The existing .venv is invalid. Rebuilding it...
        rmdir /s /q "%DF_VENV_DIR%"
        if exist "%DF_VENV_DIR%" (
            echo [Distill Forge] Could not remove the invalid .venv.
            goto fail
        )
        call :create_project_venv
        if errorlevel 1 goto fail
    )
)

"%DF_VENV_PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
    echo [Distill Forge] Python 3.10 or newer is required inside .venv.
    goto fail
)

if "%DF_LAUNCH_OFFLINE%"=="1" (
    set "DF_OFFLINE=1"
    set "HF_HUB_OFFLINE=1"
    set "TRANSFORMERS_OFFLINE=1"
    echo [Distill Forge] Offline mode enabled; dependency downloads are disabled.
) else (
    echo [Distill Forge] Checking the workspace runtime...
    "%DF_VENV_PY%" -c "import fastapi, multipart, pydantic, uvicorn" >nul 2>nul
    if errorlevel 1 (
        echo [Distill Forge] Installing workspace dependencies into .venv...
        "%DF_VENV_PY%" -m pip install --disable-pip-version-check -r "%CD%\requirements.txt"
        if errorlevel 1 goto dependency_fail
    )
)

"%DF_VENV_PY%" -c "import fastapi, multipart, pydantic, uvicorn" >nul 2>nul
if errorlevel 1 (
    echo [Distill Forge] Workspace dependencies are missing from .venv.
    if "%DF_LAUNCH_OFFLINE%"=="1" echo Re-run without --offline once to install them.
    goto fail
)

if "%DF_LAUNCH_WITH_TRAINING%"=="1" (
    echo [Distill Forge] Checking the optional LoRA training runtime...
    "%DF_VENV_PY%" -c "import accelerate, peft, safetensors, sentencepiece, torch, transformers" >nul 2>nul
    if errorlevel 1 (
        if "%DF_LAUNCH_OFFLINE%"=="1" (
            echo [Distill Forge] Training dependencies are unavailable in offline mode.
            echo Re-run once with --with-training and without --offline.
            goto fail
        )
        echo [Distill Forge] Installing optional training dependencies into .venv...
        "%DF_VENV_PY%" -m pip install --disable-pip-version-check -r "%CD%\requirements-training.txt"
        if errorlevel 1 goto dependency_fail
    )
)

"%DF_VENV_PY%" -c "import os,socket,sys; host=os.environ['DF_HOST']; port=int(os.environ['DF_PORT']); s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); exec('try:\n s.bind((host,port))\nexcept OSError as exc:\n print(exc)\n sys.exit(1)\nfinally:\n s.close()')"
if errorlevel 1 (
    echo [Distill Forge] Port %DF_PORT% on %DF_HOST% is already in use.
    echo Stop the process using that port or pass --port with another port.
    goto fail
)

set "DF_OPEN_HOST=%DF_HOST%"
if "%DF_OPEN_HOST%"=="0.0.0.0" set "DF_OPEN_HOST=127.0.0.1"
if "%DF_OPEN_HOST%"=="::" set "DF_OPEN_HOST=127.0.0.1"
set "DF_WORKSPACE_URL=http://%DF_OPEN_HOST%:%DF_PORT%/"

if "%DF_LAUNCH_NO_BROWSER%"=="0" (
    start "Distill Forge browser helper" /min powershell.exe -NoProfile -WindowStyle Hidden -Command "$u='%DF_WORKSPACE_URL%'; for ($i=0; $i -lt 120; $i++) { try { $r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 $u; if ($r.StatusCode -lt 500) { Start-Process $u; exit 0 } } catch {}; Start-Sleep -Milliseconds 250 }; exit 1"
)

echo.
echo [Distill Forge] Main workspace: %DF_WORKSPACE_URL%
echo [Distill Forge] Press Ctrl+C to stop.
echo.
"%DF_VENV_PY%" -m uvicorn app.main:app --host "%DF_HOST%" --port "%DF_PORT%"
set "DF_EXIT_CODE=%ERRORLEVEL%"
popd >nul
exit /b %DF_EXIT_CODE%

:create_project_venv
echo [Distill Forge] Creating project-local Python environment...
set "DF_BOOTSTRAP_PY="
set "DF_BOOTSTRAP_ARGS="

where py >nul 2>nul
if not errorlevel 1 (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "DF_BOOTSTRAP_PY=py"
        set "DF_BOOTSTRAP_ARGS=-3"
    )
)

if not defined DF_BOOTSTRAP_PY (
    where python >nul 2>nul
    if not errorlevel 1 (
        python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
        if not errorlevel 1 set "DF_BOOTSTRAP_PY=python"
    )
)

set "DF_CODEX_PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not defined DF_BOOTSTRAP_PY if exist "%DF_CODEX_PY%" (
    "%DF_CODEX_PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "DF_BOOTSTRAP_PY=%DF_CODEX_PY%"
)

if not defined DF_BOOTSTRAP_PY (
    echo [Distill Forge] Python 3.10 or newer could not be located.
    echo Install Python from python.org, then open a new terminal and try again.
    exit /b 1
)

"%DF_BOOTSTRAP_PY%" %DF_BOOTSTRAP_ARGS% -m venv "%DF_VENV_DIR%"
if errorlevel 1 (
    echo [Distill Forge] Could not create .venv with the discovered Python runtime.
    exit /b 1
)
exit /b 0

:dependency_fail
echo [Distill Forge] Dependency installation failed.
goto fail

:help
echo Usage: start_distill_forge.bat [options]
echo.
echo   --no-browser     Do not open the main workspace automatically.
echo   --offline        Disable dependency downloads and model network access.
echo   --with-training  Install/check the optional real LoRA training stack.
echo   --host HOST      Bind address. Default: DF_HOST or 127.0.0.1.
echo   --port PORT      Bind port. Default: DF_PORT or 8000.
echo   --help            Show this help.
popd >nul
exit /b 0

:fail
popd >nul
exit /b 1
