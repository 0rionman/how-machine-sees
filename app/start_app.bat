@echo off
cd /d "%~dp0"
powershell -NoProfile -Command "try { $r = Invoke-WebRequest 'http://127.0.0.1:8501/_stcore/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://localhost:8501'; exit 0 } } catch {}; exit 1"
if not errorlevel 1 exit /b 0
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_app.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
