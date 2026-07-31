#!/usr/bin/env bash
cd "$(dirname "$0")"

if [ ! -f ".venv/bin/python" ]; then
    echo "First run on this computer - setting up Python environment..."
    python3 -m venv .venv
    .venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
fi

if [ ! -f "hand_landmarker.task" ]; then
    echo "Downloading the AI hand model..."
    curl -L -o hand_landmarker.task "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
fi

.venv/bin/python hand_tracker.py
