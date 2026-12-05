@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0..\runtime\python.exe"
if not exist "%PYTHON%" (
    echo Bundled Python runtime not found at "%PYTHON%".
    pause
    exit /b 1
)

if not exist "%~dp0dependencies\qt\PySide6" (
    echo Installing PySide6-Essentials into app\desktop\dependencies\qt...
    "%PYTHON%" -m pip install --no-input --only-binary=:all: --target "%~dp0dependencies\qt" -r "%~dp0requirements-desktop.txt"
    if errorlevel 1 (
        echo Failed to install PySide6-Essentials.
        pause
        exit /b 1
    )
)

set "CSC=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" (
    echo C# compiler not found at "%CSC%".
    pause
    exit /b 1
)

echo Compiling Ilaria RVC.exe...
"%CSC%" /nologo /target:winexe /optimize+ /win32icon:"%~dp0assets\icon.ico" /out:"%~dp0..\..\Ilaria RVC.exe" /r:System.Windows.Forms.dll "%~dp0Launcher.cs"
if errorlevel 1 (
    echo Failed to compile Ilaria RVC.exe.
    pause
    exit /b 1
)
echo Done: "%~dp0..\..\Ilaria RVC.exe"
exit /b 0
