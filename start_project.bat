@echo off
setlocal
cd /d "%~dp0"
set "APP_URL=http://127.0.0.1:8501"

rem Reuse a healthy server instead of creating duplicate Streamlit processes.
powershell -NoProfile -Command "try { $r=Invoke-WebRequest -Uri '%APP_URL%/_stcore/health' -TimeoutSec 2 -UseBasicParsing; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>nul
if errorlevel 1 (
    start "Smart Crop Mapping Streamlit server" "%CD%\.venv\Scripts\python.exe" -m streamlit run "%CD%\streamlit_app.py" --server.address 127.0.0.1 --server.port 8501 --server.headless true
)

rem Wait up to 60 seconds for the local app to answer before opening the browser.
powershell -NoProfile -Command "$deadline=(Get-Date).AddSeconds(60); do { try { $r=Invoke-WebRequest -Uri '%APP_URL%/_stcore/health' -TimeoutSec 2 -UseBasicParsing; if ($r.StatusCode -eq 200) { Start-Process '%APP_URL%'; exit 0 } } catch {}; Start-Sleep -Seconds 1 } while ((Get-Date) -lt $deadline); exit 1"
if errorlevel 1 (
    echo Smart Crop Mapping did not start. Check the Streamlit server window for an error.
    pause
)
endlocal
