@echo off
setlocal
cd /d "%~dp0.."
set "ILARIA_RVC_DESKTOP_LAUNCHER=1"
set "USE_LIBUV=0"
if exist "runtime-py310\.cuda-verified" (
    if exist "runtime-py310\Scripts\python.exe" (
        "runtime-py310\Scripts\python.exe" "%~dp0studio.py" %*
        exit /b %errorlevel%
    )
)
if not exist "runtime\python.exe" (
    echo Bundled Python runtime is missing in app\runtime.
    pause
    exit /b 1
)
"runtime\python.exe" "%~dp0studio.py" %*
if errorlevel 1 pause
exit /b %errorlevel%
