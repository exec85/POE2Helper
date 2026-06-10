@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run start.bat first.
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"
start "" ".venv\Scripts\pythonw.exe" -m grid_sorter.app
exit /b %ERRORLEVEL%
