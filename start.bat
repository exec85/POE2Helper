@echo off
setlocal
cd /d "%~dp0"

call :detect_python
if errorlevel 1 (
  call :install_python_312
  if errorlevel 1 (
    pause
    exit /b 1
  )
  call :detect_python
)
if errorlevel 1 (
  echo Python 3.12 installation finished, but Python could not be found.
  echo Close this window and run start.bat again. If it still fails, install Python 3.12 manually.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PYTHON_CMD% -m venv .venv
  if errorlevel 1 (
    echo Failed to create virtual environment. Please use Python 3.11 or 3.12.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
  echo Failed to upgrade pip.
  pause
  exit /b 1
)

pip install -r requirements.txt
if errorlevel 1 (
  echo Failed to install requirements. See README.md Troubleshooting.
  pause
  exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" -m grid_sorter.app
exit /b %ERRORLEVEL%

:detect_python
set "PYTHON_CMD="
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PYTHON_CMD=py -3.12"
if not "%PYTHON_CMD%"=="" exit /b 0

py -3.11 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PYTHON_CMD=py -3.11"
if not "%PYTHON_CMD%"=="" exit /b 0

if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
  set "PYTHON_CMD=%LocalAppData%\Programs\Python\Python312\python.exe"
  exit /b 0
)

if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
  set "PYTHON_CMD=%LocalAppData%\Programs\Python\Python311\python.exe"
  exit /b 0
)

python -c "import sys; raise SystemExit(0 if sys.version_info[:2] in [(3,11),(3,12)] else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PYTHON_CMD=python"
  exit /b 0
)

exit /b 1

:install_python_312
set "PYTHON_VERSION=3.12.10"
set "PYTHON_INSTALLER=python-%PYTHON_VERSION%-amd64.exe"
set "PYTHON_URL=https://www.python.org/ftp/python/%PYTHON_VERSION%/%PYTHON_INSTALLER%"
set "DOWNLOAD_DIR=%TEMP%\POE2Helper"
set "DOWNLOAD_PATH=%DOWNLOAD_DIR%\%PYTHON_INSTALLER%"

echo Python 3.11 or 3.12 was not found.
echo Found Python versions:
py -0p 2>nul
echo.
echo Downloading Python %PYTHON_VERSION% from python.org...
if not exist "%DOWNLOAD_DIR%" mkdir "%DOWNLOAD_DIR%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri '%PYTHON_URL%' -OutFile '%DOWNLOAD_PATH%'"
if errorlevel 1 (
  echo Download failed. Install Python 3.12 manually from https://www.python.org/downloads/windows/
  exit /b 1
)

echo Installing Python %PYTHON_VERSION% for the current user...
"%DOWNLOAD_PATH%" /quiet InstallAllUsers=0 Include_launcher=1 Include_pip=1 Include_tcltk=1 PrependPath=0 SimpleInstall=1
if errorlevel 1 (
  echo Python installer failed. Install Python 3.12 manually from https://www.python.org/downloads/windows/
  exit /b 1
)
exit /b 0
