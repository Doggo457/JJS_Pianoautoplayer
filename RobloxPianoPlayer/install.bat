@echo off
echo ================================
echo  Roblox Piano Player - Installer
echo ================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python not found. Downloading Python installer...
    echo.

    :: Download Python installer using PowerShell
    powershell -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.13.2/python-3.13.2-amd64.exe' -OutFile '%TEMP%\python_installer.exe'"

    if not exist "%TEMP%\python_installer.exe" (
        echo ERROR: Failed to download Python installer.
        echo Please install Python manually from https://www.python.org/downloads/
        pause
        exit /b 1
    )

    echo Running Python installer...
    echo IMPORTANT: Make sure "Add Python to PATH" is checked!
    echo.
    "%TEMP%\python_installer.exe" InstallAllUsers=0 PrependPath=1 Include_test=0

    :: Refresh PATH
    set "PATH=%LOCALAPPDATA%\Programs\Python\Python313;%LOCALAPPDATA%\Programs\Python\Python313\Scripts;%PATH%"

    python --version >nul 2>&1
    if %errorlevel% neq 0 (
        echo ERROR: Python still not found after install.
        echo Please restart your computer and run this installer again.
        pause
        exit /b 1
    )

    echo Python installed successfully!
    echo.
)

python --version

echo.
echo Installing dependencies...
pip install mido pynput numpy librosa soundfile
echo.

if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies.
    pause
    exit /b 1
)

:: Create songs folder
if not exist "%~dp0songs" mkdir "%~dp0songs"

echo.
echo ================================
echo  Done! To run the piano player:
echo.
echo  1. Put your MIDI/MP3 files in the "songs" folder
echo  2. Double-click "play.bat"
echo ================================
pause
