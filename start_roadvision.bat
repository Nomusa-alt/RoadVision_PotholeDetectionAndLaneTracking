@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" roadvision_app.py
) else (
  py -3.12 roadvision_app.py
)
if errorlevel 1 pause
