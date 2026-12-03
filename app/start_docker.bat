@echo off
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (
  echo Start Docker Desktop and wait for Engine running.
  pause
  exit /b 1
)
docker build -t how-machine-sees:2026-12-03 .
if errorlevel 1 (
  pause
  exit /b 1
)
powershell -NoProfile -Command "$image = docker inspect --format '{{.Config.Image}}' how-machine-sees-demo 2>$null; if ($LASTEXITCODE -eq 0) { if ($image -notlike 'how-machine-sees:*') { Write-Error 'Container name belongs to another application'; exit 1 }; docker stop how-machine-sees-demo >$null; docker rm how-machine-sees-demo >$null }; exit 0"
if errorlevel 1 exit /b 1
echo Open http://localhost:8502
docker run --rm --name how-machine-sees-demo -p 127.0.0.1:8502:8501 how-machine-sees:2026-12-03
pause
