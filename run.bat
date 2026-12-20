@echo off
cd /d "%~dp0"
echo Starting KneeKinematics 2D Biomechanical Analysis Workstation at http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" app.py --host 127.0.0.1 --port 8000
