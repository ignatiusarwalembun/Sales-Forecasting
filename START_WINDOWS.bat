@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul
  if errorlevel 1 (python -m venv .venv) else (py -m venv .venv)
  if errorlevel 1 (echo Could not create virtual environment. Install Python 3.11 or 3.12. & pause & exit /b 1)
)
".venv\Scripts\python.exe" -c "import lightgbm,pandas,numpy,sklearn,joblib,openpyxl" >nul 2>nul
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (pause & exit /b 1)
)
".venv\Scripts\python.exe" app.py
pause
