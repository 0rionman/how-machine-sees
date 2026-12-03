@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 exit /b 1
set PIP_NO_INDEX=0
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
echo Ready. Run start_app.bat.
pause
