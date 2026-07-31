@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo First run on this computer - setting up Python environment...
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
)

if not exist "hand_landmarker.task" (
    echo Downloading the AI hand model...
    powershell -Command "Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile 'hand_landmarker.task'"
)

".venv\Scripts\python.exe" hand_tracker.py > run_log.txt 2>&1
type run_log.txt
echo.
pause
