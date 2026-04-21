@echo off
echo ================================================
echo   AquaWatch Danube — Starting Dashboard
echo ================================================
echo.
echo Open your browser at: http://localhost:5050
echo Press Ctrl+C to stop.
echo.
cd /d "%~dp0"
python app.py
pause
